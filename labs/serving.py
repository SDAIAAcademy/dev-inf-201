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
import atexit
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
            "threads": args.threads, "cache": args.cache, "fallback": False, "batches": 0, "items": 0, "busy_s": 0.0}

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
            t_run = time.perf_counter()
            try:
                out = await loop.run_in_executor(pool, run, items)
            except Exception as e:  # pass the error to every waiting request
                for _, fut in batch:
                    fut.set_exception(e)
                continue
            info["busy_s"] += time.perf_counter() - t_run  # time the model was working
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
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", timeout_keep_alive=120)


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
        atexit.register(self.__exit__, None, None, None)  # stopped even if a later cell fails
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


def load(url, payloads, mode="closed", concurrency=1, rate=None, n=200, seed=2027, timeout=30.0) -> dict:
    """Send n requests and return latencies (s), errors, wall time and throughput.

    closed: `concurrency` clients, each sending its next request when its last one returns.
    open:   requests due at Poisson arrival times at `rate` per second, whatever the server does;
            a pool of client threads sends them, and each latency is counted from the moment the
            request was due, so a request that waited for a free client thread counts that wait.
    Every client thread keeps one connection open (keep-alive). Plain threads and the standard
    library's HTTP client: they work the same in a script and in a notebook."""
    import http.client
    import queue
    from urllib.parse import urlsplit

    import numpy as np

    u = urlsplit(url)
    bodies = [json.dumps(p).encode() for p in payloads]
    headers = {"Content-Type": "application/json"}
    lat, errors, lock = [], [0], threading.Lock()

    def send(conn, i):
        conn.request("POST", u.path, bodies[i % len(bodies)], headers)
        resp = conn.getresponse()
        resp.read()
        if resp.status != 200:
            raise RuntimeError(f"status {resp.status}")

    def connect():
        return http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)

    def attempt(conn, i, since):
        for retry in (False, True):  # a kept-alive connection the server has closed is opened again, once
            try:
                send(conn, i)
                with lock:
                    lat.append(time.perf_counter() - since)
                return conn
            except (http.client.RemoteDisconnected, ConnectionError) if not retry else Exception:
                conn.close()
                conn = connect()
            except Exception:
                break
        with lock:
            errors[0] += 1
        conn.close()
        return connect()

    t0 = time.perf_counter()
    if mode == "closed":
        counter = iter(range(n))

        def client():
            conn = connect()
            while True:
                with lock:
                    i = next(counter, None)
                if i is None:
                    break
                conn = attempt(conn, i, time.perf_counter())
            conn.close()

        threads = [threading.Thread(target=client) for _ in range(concurrency)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    else:
        due_q: queue.Queue = queue.Queue()

        def client():
            conn = connect()
            while (job := due_q.get()) is not None:
                conn = attempt(conn, *job)
            conn.close()

        threads = [threading.Thread(target=client) for _ in range(max(concurrency, min(n, 64)))]
        for th in threads:
            th.start()
        gaps = np.random.default_rng(seed).exponential(1 / rate, n)
        due = time.perf_counter()
        for i in range(n):
            due += gaps[i]
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            due_q.put((i, due))
        for _ in threads:
            due_q.put(None)
        for th in threads:
            th.join()
    wall = time.perf_counter() - t0
    return {"latencies": lat, "errors": errors[0], "wall_s": wall, "throughput_rps": len(lat) / wall,
            "mode": mode, "concurrency": concurrency, "rate": rate, "n": n}


if __name__ == "__main__":
    main()
