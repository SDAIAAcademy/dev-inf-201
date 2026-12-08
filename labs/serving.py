"""Serving and load generation for the DEV-INF-201 labs.

As a program it serves one model over HTTP on 127.0.0.1, with optional dynamic batching:

    uv run python serving.py --model reader --port 8701 --max-batch 8 --max-wait-ms 5

    POST /read   {"boxes": [[64 counts from 0 to 16], ...]}   -> {"digits": [...]}
    POST /order  {"rows": [[24 digits], ...]}                 -> {"rows": [[24 digits], ...]}
    GET  /health                                              -> settings of this server

As a module it starts that program in a separate process (Server) and sends it load (load),
so the load generator never shares an interpreter with the model it measures.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- the server program
def build_app(args):
    import importlib.util

    import numpy as np
    import torch
    from fastapi import FastAPI

    sys.path.insert(0, str(HERE))
    import mlsys_lab as U

    torch.set_num_threads(args.threads)
    app = FastAPI()
    pool = ThreadPoolExecutor(max_workers=1)
    info = {"model": args.model, "max_batch": args.max_batch, "max_wait_ms": args.max_wait_ms,
            "threads": args.threads, "cache": args.cache, "fallback": False, "batches": 0, "items": 0}

    if args.model == "reader":
        model = U.BoxNet(args.width)
        state = Path(args.weights) if args.weights else None
        if state and state.exists():
            model.load_state_dict(torch.load(state, map_location="cpu"))
        else:
            model = U.baseline(args.width)
        model.eval()

        def run(items):
            x = U.to_crops(np.asarray(items, dtype=np.uint8).reshape(-1, 8, 8))
            with torch.inference_mode():
                return model(x).argmax(1).tolist()
    else:
        model = U.baseline_decoder()
        gen = U.generate_nocache
        if args.cache == "on":
            if args.generate:
                path, name = args.generate.rsplit(":", 1)
                spec = importlib.util.spec_from_file_location("participant_generate", path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                gen = getattr(mod, name)
            else:
                gen = U.fallback.kv_generate
                info["fallback"] = True

        def run(items):
            read = torch.tensor(items, dtype=torch.long)
            with torch.inference_mode():
                return gen(model, U.prompt_of(read), read.shape[1]).tolist()

    queue: asyncio.Queue = asyncio.Queue()

    async def batcher():
        loop = asyncio.get_running_loop()
        while True:
            first = await queue.get()
            batch = [first]
            deadline = loop.time() + args.max_wait_ms / 1000
            while len(batch) < args.max_batch:
                left = deadline - loop.time()
                if left <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(queue.get(), left))
                except asyncio.TimeoutError:
                    break
            items = [it for b in batch for it in b[0]]
            try:
                out = await loop.run_in_executor(pool, run, items)
            except Exception as e:  # pass the error to every waiting request
                for _, fut in batch:
                    fut.set_exception(e)
                continue
            info["batches"] += 1
            info["items"] += len(items)
            k = 0
            for its, fut in batch:
                fut.set_result(out[k:k + len(its)])
                k += len(its)

    @app.on_event("startup")
    async def start():
        app.state.batcher = asyncio.create_task(batcher())

    async def submit(items):
        fut = asyncio.get_running_loop().create_future()
        await queue.put((items, fut))
        return await fut

    @app.get("/health")
    async def health():
        return info

    @app.post("/read")
    async def read(body: dict):
        return {"digits": await submit(body["boxes"])}

    @app.post("/order")
    async def order(body: dict):
        return {"rows": await submit(body["rows"])}

    return app


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=["reader", "decoder"], default="reader")
    p.add_argument("--port", type=int, default=8701)
    p.add_argument("--max-batch", type=int, default=1)
    p.add_argument("--max-wait-ms", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=1, help="framework threads for the model")
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--weights", default="", help="a state dict of the box reader to serve")
    p.add_argument("--cache", choices=["on", "off"], default="off", help="key-value cache for the decoder")
    p.add_argument("--generate", default="", help="file.py:function, a cached generate to serve")
    args = p.parse_args(argv)
    import uvicorn

    app = build_app(args)
    print(f"READY {args.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


# ---------------------------------------------------------------- the client side
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """Start serving.py in its own process; stop it on exit, whatever happens.

        with Server(model="reader", max_batch=8, max_wait_ms=5) as srv:
            res = load(srv.url + "/read", payloads, ...)
    """

    def __init__(self, timeout=180, **opts):
        self.opts, self.timeout = opts, timeout
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.proc = None

    def __enter__(self):
        import httpx

        cmd = [sys.executable, str(HERE / "serving.py"), "--port", str(self.port)]
        for k, v in self.opts.items():
            cmd += [f"--{k.replace('_', '-')}", str(v)]
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        self.proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            if self.proc.poll() is not None:
                raise RuntimeError("the server stopped: " + self.proc.stderr.read().decode(errors="replace")[-800:])
            try:
                self.health = httpx.get(self.url + "/health", timeout=1).json()
                return self
            except Exception:
                time.sleep(0.3)
        self.__exit__(None, None, None)
        raise TimeoutError("the server did not answer in time")

    def info(self):
        import httpx

        return httpx.get(self.url + "/health", timeout=5).json()

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.proc and self.proc.stderr:
            self.proc.stderr.close()
        return False


async def _load(url, payloads, mode, concurrency, rate, n, seed, timeout):
    import httpx
    import numpy as np

    lat, errors, starts = [], 0, []
    limits = httpx.Limits(max_connections=max(64, concurrency))
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        async def one(i):
            nonlocal errors
            t = time.perf_counter()
            try:
                resp = await client.post(url, json=payloads[i % len(payloads)])
                resp.raise_for_status()
                lat.append(time.perf_counter() - t)
            except Exception:
                errors += 1

        t0 = time.perf_counter()
        if mode == "closed":  # each of `concurrency` clients sends its next request when the last returns
            counter = iter(range(n))

            async def client_loop():
                for i in counter:
                    await one(i)

            await asyncio.gather(*(client_loop() for _ in range(concurrency)))
        else:  # open loop: Poisson arrivals at `rate` per second, whatever the server does
            gaps = np.random.default_rng(seed).exponential(1 / rate, n)
            tasks, due = [], t0
            for i in range(n):
                due += gaps[i]
                await asyncio.sleep(max(0.0, due - time.perf_counter()))
                tasks.append(asyncio.create_task(one(i)))
            await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
    return lat, errors, wall


def load(url, payloads, mode="closed", concurrency=1, rate=None, n=200, seed=2027, timeout=30.0) -> dict:
    """Send n requests and return latencies (s), errors, wall time and throughput.

    Runs its own event loop in a thread, so it works in a script and in a notebook alike."""
    out = {}

    def target():
        out["res"] = asyncio.run(_load(url, payloads, mode, concurrency, rate, n, seed, timeout))

    th = threading.Thread(target=target)
    th.start()
    th.join()
    lat, errors, wall = out["res"]
    return {"latencies": lat, "errors": errors, "wall_s": wall, "throughput_rps": len(lat) / wall,
            "mode": mode, "concurrency": concurrency, "rate": rate, "n": n}


if __name__ == "__main__":
    main()
