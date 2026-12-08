# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11", "fastapi>=0.115", "uvicorn>=0.34", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 4.2 · Serve a small transformer with batching and a key-value cache, and load-test it
#
# Day 4 · Session 2 (Dynamic batching and key-value caching) · 45 min · the entry's lab line,
# **graded** · **AI-off for task 3** (your cache arithmetic is your own), then **AI-tutor**: an
# assistant may explain an error or an idea; it does not write your code.
#
# The row-order model is a small decoder-only transformer: it reads a row of 24 box readings in
# the order the scanner read them and writes them out, one token at a time, in the record's
# order. Generating without a cache re-reads the whole sequence for every new token. You add a
# key-value cache, prove the output unchanged, size the cache by hand and check it, serve your
# cached model with dynamic batching, and load-test three batching settings, five runs each. The
# run log and your generate file are the graded evidence.
#
# **Tasks**
# - [ ] 1 · Generate without a cache and time each token (6 min)
# - [ ] 2 · Add the key-value cache and prove the output unchanged (12 min)
# - [ ] 3 · Cache memory per request, by hand and measured (6 min)
# - [ ] 4 · Serve with dynamic batching (9 min)
# - [ ] 5 · Load-test three batching settings, five runs each (12 min)
# - [ ] ✱ Stretch · Cap the batch by cache memory instead of by request count

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/dev-inf-201.git"
    if not Path("/content/dev-inf-201").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/dev-inf-201"], check=True)
    os.chdir("/content/dev-inf-201/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("_tools").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import inspect, time
import numpy as np
import torch
import mlsys_lab as U
import serving as S

print(U.machine())
torch.set_num_threads(min(4, os.cpu_count() or 1))
model = U.baseline_decoder()  # the reference row-order model, trained once with a fixed seed and cached
print(U.row_accuracy(model, n=U.pick(256, 64)))
read, rec = U.make_rows(64, seed=U.SEED + 7)  # a fixed set of rows for every measurement below
prompt = U.prompt_of(read)                     # 24 readings and a separator: 25 tokens
print("parameters:", U.n_params(model), "| layers", len(model.blocks), "| width", model.d, "| heads", model.heads)

# %% [markdown]
# ## 1 · Without a cache
#
# `U.generate_nocache` calls the model on the whole sequence for each new token. ✏️ **Exercise** ·
# Generate `n_new` tokens for `prompt` greedily, the same way, and return the time of each step in
# milliseconds (one model call per step).

# %%
@torch.no_grad()
def token_times(model, prompt, n_new):
    # BEGIN SOLUTION
    seq, times = prompt, []
    for _ in range(n_new):
        t = time.perf_counter()
        nxt = model(seq)[:, -1].argmax(-1, keepdim=True)
        times.append(1e3 * (time.perf_counter() - t))
        seq = torch.cat([seq, nxt], 1)
    return times
    # END SOLUTION

# %%
try:
    steps = token_times(model, prompt[:8], U.ROW)
except NotImplementedError:
    U.used_fallback("token_times")
    steps, seq = [], prompt[:8]
    with torch.no_grad():
        for _ in range(U.ROW):
            t = time.perf_counter(); nxt = model(seq)[:, -1].argmax(-1, keepdim=True)
            steps.append(1e3 * (time.perf_counter() - t)); seq = torch.cat([seq, nxt], 1)
print("ms per step, first five:", U.r(steps[:5], 3), "| last five:", U.r(steps[-5:], 3))

# %% [markdown]
# Each step re-reads every earlier token: step k does work for 25 + k positions, and the
# attention part grows with the square of the length. The keys and values of the earlier tokens
# never change, so they can be kept.
#
# ## 2 · The key-value cache
#
# ✏️ **Exercise** · Write `kv_generate`: one pass over the prompt that keeps each layer's keys and
# values, then one token at a time, computing the new token's query, key and value only and
# attending over the kept keys and values. Use the model's parts: `model.embed(tokens, start)`,
# and for each block `b`: `b.ln1`, `b.qkv`, `b.split`, `b.attend(q, k, v, causal)`, `b.ln2`,
# `b.mlp`; then `model.ln` and `model.out`. The prompt pass is causal; a single new token may see
# everything before it. If `cache_out` is a list, append each layer's final `(keys, values)` to
# it. Keep the function self-contained (only `torch` and its arguments): task 4 serves it from a
# file.

# %%
def kv_generate(model, prompt, n_new, cache_out=None):
    # BEGIN SOLUTION
    with torch.no_grad():
        caches = [None] * len(model.blocks)
        x, start, out = model.embed(prompt), 0, []
        for step in range(n_new):
            for i, b in enumerate(model.blocks):
                q, k, v = (b.split(t) for t in b.qkv(b.ln1(x)).chunk(3, dim=-1))
                if caches[i] is not None:
                    k = torch.cat([caches[i][0], k], 2)
                    v = torch.cat([caches[i][1], v], 2)
                caches[i] = (k, v)
                x = x + b.attend(q, k, v, causal=(step == 0))
                x = x + b.mlp(b.ln2(x))
            nxt = model.out(model.ln(x[:, -1:])).argmax(-1)
            out.append(nxt)
            start += x.shape[1]
            x = model.embed(nxt, start)
        if cache_out is not None:
            cache_out.extend(caches)
        return torch.cat(out, 1)
    # END SOLUTION

# %%
try:
    kv_generate(model, prompt[:2], 2)
    gen, MINE = kv_generate, True
except NotImplementedError:
    U.used_fallback("kv_generate")
    gen, MINE = U.fallback.kv_generate, False
check_read, check_rec = U.make_rows(U.pick(256, 64), seed=U.SEED + 11)
same = bool((gen(model, U.prompt_of(check_read), U.ROW) == U.generate_nocache(model, U.prompt_of(check_read), U.ROW)).all())
print("output unchanged on", len(check_read), "rows:", same)
assert same, "the cached generation must give exactly the tokens of the uncached one"

timing = []
for b in (1, 8):
    for name, g in (("no cache", U.generate_nocache), ("cache", gen)):
        t = U.timeit(lambda: g(model, prompt[:b], U.ROW), warmup=2, reps=U.pick(15, 5))
        timing.append({"batch": b, "generate": name, "ms_per_row": 1e3 * np.median(t) / b, "ms_per_call": 1e3 * np.median(t)})
U.table(timing)

# %% [markdown]
# ## 3 · Cache memory, by hand and measured
#
# 🚫 **AI-off.** ✏️ **Exercise** · Return the bytes of the cache at the end of generation, by hand:
# every layer keeps keys and values for every position that went through it, for every row of
# the batch, `model.d` numbers each, 4 bytes per number. Which positions went through the layers?
# (The last generated token is returned, never fed back.)

# %%
def cache_bytes(model, batch, prompt_len, n_new, bytes_per=4):
    # BEGIN SOLUTION
    positions = prompt_len + n_new - 1
    return 2 * len(model.blocks) * batch * positions * model.d * bytes_per
    # END SOLUTION

# %%
kept = []
gen(model, prompt[:8], U.ROW, cache_out=kept)
measured = U.tensors_bytes(t for kv in kept for t in kv)
try:
    by_hand = cache_bytes(model, 8, prompt.shape[1], U.ROW)
except NotImplementedError:
    U.used_fallback("cache_bytes")
    by_hand = 2 * len(model.blocks) * 8 * (prompt.shape[1] + U.ROW - 1) * model.d * 4
print(f"cache for 8 rows: by hand {by_hand} bytes, measured {measured} bytes, {U.r(measured / 8 / 1024, 3)} KiB per row")

# %% [markdown]
# ## 4 · Serve it with dynamic batching
#
# The server (`serving.py`) runs in its own process and loads your `kv_generate` from a file.
# Its batcher waits up to `max_wait_ms` after the first request for others, up to `max_batch`
# rows, and runs them as one batch. ✏️ **Exercise** · Write the file: a line importing `torch`,
# then the source of your function (`inspect.getsource`), and return its path.

# %%
def write_generate(fn, path):
    # BEGIN SOLUTION
    path = Path(path)
    path.write_text("import torch\n\n\n" + inspect.getsource(fn), encoding="utf-8")
    return path
    # END SOLUTION

# %%
serve_opts = {"model": "decoder", "cache": "on", "threads": min(4, os.cpu_count() or 1)}
if MINE:
    try:
        gen_file = write_generate(kv_generate, U.WORK / "my_generate.py")
    except NotImplementedError:
        U.used_fallback("write_generate")
        gen_file = U.WORK / "my_generate.py"
        gen_file.write_text("import torch\n\n\n" + inspect.getsource(kv_generate), encoding="utf-8")
    serve_opts["generate"] = f"{gen_file.as_posix()}:kv_generate"
PAYLOADS = [{"rows": [row.tolist()]} for row in read]  # one row per request, fixed
with S.Server(**serve_opts, max_batch=8, max_wait_ms=5) as srv:
    import httpx
    got = httpx.post(srv.url + "/order", json={"rows": read[:16].tolist()}, timeout=60).json()["rows"]
    served = srv.info()
print("served output matches the record order:", got == rec[:16].tolist(), "| server used the course's fallback:", served["fallback"])

# %% [markdown]
# ## 5 · Load test: three batching settings, five runs each
#
# Eight clients in a closed loop, one row per request, fixed rows, warm-up first. ✏️ **Exercise** ·
# For one server, send a warm-up of 20 requests, then `runs` measured runs of `n` requests, and
# return one row per run: p50 and p99 in milliseconds, throughput in rows per second, and the
# mean batch the server formed in that run (items over batches, from `srv.info()` before and
# after).

# %%
SETTINGS = [{"max_batch": 1, "max_wait_ms": 0}, {"max_batch": 8, "max_wait_ms": 2}, {"max_batch": 8, "max_wait_ms": 10}]
CLIENTS, N, RUNS = 8, U.pick(160, 48), 5

def load_test(srv, payloads, runs, n, clients):
    # BEGIN SOLUTION
    S.load(srv.url + "/order", payloads, mode="closed", concurrency=clients, n=20)
    rows = []
    for k in range(runs):
        a = srv.info()
        res = S.load(srv.url + "/order", payloads, mode="closed", concurrency=clients, n=n)
        b = srv.info()
        lat = 1e3 * np.asarray(res["latencies"])
        rows.append({"run": k + 1, "p50_ms": float(np.percentile(lat, 50)), "p99_ms": float(np.percentile(lat, 99)),
                     "throughput_rps": res["throughput_rps"], "errors": res["errors"],
                     "mean_batch": (b["items"] - a["items"]) / max(1, b["batches"] - a["batches"])})
    return rows
    # END SOLUTION

# %%
results = []
for st in SETTINGS:
    with S.Server(**serve_opts, **st) as srv:
        try:
            runs = load_test(srv, PAYLOADS, RUNS, N, CLIENTS)
        except NotImplementedError:
            if "load_test" not in U.FALLBACKS:
                U.used_fallback("load_test")
            S.load(srv.url + "/order", PAYLOADS, concurrency=CLIENTS, n=20)
            runs = []
            for k in range(RUNS):
                a = srv.info(); res = S.load(srv.url + "/order", PAYLOADS, concurrency=CLIENTS, n=N); b = srv.info()
                s = U.stats(res["latencies"])
                runs.append({"run": k + 1, "p50_ms": s["median_ms"], "p99_ms": s["p99_ms"], "throughput_rps": res["throughput_rps"],
                             "errors": res["errors"], "mean_batch": (b["items"] - a["items"]) / max(1, b["batches"] - a["batches"])})
        info = srv.info()
    p50, p99, thr = (np.array([r_[k] for r_ in runs]) for k in ("p50_ms", "p99_ms", "throughput_rps"))
    results.append({**st, "p50_ms": float(np.median(p50)), "p99_ms": float(np.median(p99)), "p99_range_ms": float(np.ptp(p99)),
                    "rows_per_s": float(np.median(thr)), "rows_per_s_cv": float(thr.std() / thr.mean()),
                    "mean_batch": float(np.median([r_["mean_batch"] for r_ in runs])), "errors": int(sum(r_["errors"] for r_ in runs)),
                    "runs": runs, "fallback_generate": info["fallback"]})
U.table(results, ["max_batch", "max_wait_ms", "p50_ms", "p99_ms", "p99_range_ms", "rows_per_s", "rows_per_s_cv", "mean_batch", "errors"])

# %% [markdown]
# The dashboard asks for p99 at most 250 ms with eight clients. ✏️ **Exercise** · Return the
# setting with the highest median throughput among those whose median p99 meets the budget and
# that had no errors (None if none does).

# %%
P99_BUDGET_MS = 250

def choose(results, budget_ms):
    # BEGIN SOLUTION
    ok = [x for x in results if x["p99_ms"] <= budget_ms and x["errors"] == 0]
    if not ok:
        return None
    best = max(ok, key=lambda x: x["rows_per_s"])
    return {"max_batch": best["max_batch"], "max_wait_ms": best["max_wait_ms"]}
    # END SOLUTION

try:
    chosen = choose(results, P99_BUDGET_MS)
except NotImplementedError:
    U.used_fallback("choose")
    ok = [x for x in results if x["p99_ms"] <= P99_BUDGET_MS and x["errors"] == 0]
    best = max(ok, key=lambda x: x["rows_per_s"]) if ok else None
    chosen = {"max_batch": best["max_batch"], "max_wait_ms": best["max_wait_ms"]} if best else None
print("chosen setting:", chosen)
U.save_log("lab4_2_serving", {"own_generate_served": MINE, "output_unchanged_rows": len(check_read) if same else 0,
                              "step_ms_nocache": steps, "generate_timing": timing,
                              "cache_bytes_8_rows": {"by_hand": by_hand, "measured": measured},
                              "load": {"clients": CLIENTS, "requests_per_run": N, "runs": RUNS, "loop": "closed",
                                       "rows_per_request": 1, "warmup_requests": 20, "server_threads": serve_opts["threads"]},
                              "results": results, "p99_budget_ms": P99_BUDGET_MS, "chosen": chosen})

# %% [markdown]
# Machine-dependent: every time here depends on this machine and on what else was running.
#
# ## ✱ Stretch · Cap the batch by memory
#
# A server for long sequences cannot take a fixed number of requests per batch: each one's cache
# grows with its length. Using your `cache_bytes`, compute the largest batch that fits a cache
# budget of 2 MiB for rows of 24, and of 240 readings. What would a server have to know about each
# request to batch by memory?
#
# ## Check yourself
#
# 1. Why did the time per step grow without the cache, and stay nearly flat with it?
#    <details><summary>Answer</summary>Without a cache, step k recomputes every earlier position; with it, a step computes one position and reads the kept keys and values, so only the attention read grows, slowly.</details>
# 2. Your cache came out a little smaller than 2 · layers · batch · (prompt + new) · width · 4. Why?
#    <details><summary>Answer</summary>The last generated token is returned and never fed back through the layers, so its keys and values are never computed: the cache holds prompt + new − 1 positions.</details>
# 3. A longer batching wait raised throughput but also p50. When is it worth it?
#    <details><summary>Answer</summary>When the requirement is met with the longer wait and throughput (cost per row) matters; under a tight latency budget, or at low traffic where batches never fill, a short wait or none is better. The budget decides, with the five-run medians as evidence.</details>
#
# ## Carry forward
#
# `artifacts/lab4_2_serving.json` and `artifacts/my_generate.py` are the graded evidence: keep
# them with one sentence on the setting you chose and the spread you saw between runs.
