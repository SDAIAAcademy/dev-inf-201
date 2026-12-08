# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11", "fastapi>=0.115", "uvicorn>=0.34", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 3.4 · A benchmark you can defend
#
# Day 3 · Session 4 (Benchmark hygiene and percentiles) · 40 min · an addition to the entry's lab
# lines · **AI-tutor**: an assistant may explain an error or an idea; it does not write your code.
#
# The box reader is served over HTTP on this machine (in its own process, on 127.0.0.1). Someone
# has already "benchmarked" it. You run their benchmark twice and see why its number cannot be
# trusted, then fix it step by step: warm-up, fixed inputs, many repetitions, percentiles instead
# of the mean, five runs to see the spread, and the conditions written down.
#
# **Tasks**
# - [ ] 1 · Run the naive benchmark twice and compare (6 min)
# - [ ] 2 · Add warm-up and fixed inputs (8 min)
# - [ ] 3 · Repeat and report percentiles, not the mean (8 min)
# - [ ] 4 · Five runs: the spread between runs (10 min)
# - [ ] 5 · Write the benchmark report with its conditions (8 min)
# - [ ] ✱ Stretch · Start a background load during one run and see which statistic moves first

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

import time
import numpy as np
import httpx
import mlsys_lab as U
import serving as S

print(U.machine())
U.baseline()  # make sure the reference box reader is trained and cached before the server loads it
boxes = U.load_boxes()
RAW = boxes["raw_test"]  # what a scanner sends: 8 x 8 counts from 0 to 16
N = U.pick(300, 80)       # requests per measured run

def naive_benchmark(url, n=20):
    """The benchmark as first written. Read it: what is wrong with it?"""
    total = 0.0
    for i in range(n):
        k = np.random.randint(1, 33)  # a different number of boxes every time
        payload = {"boxes": np.random.randint(0, 17, (k, 64)).tolist()}  # random noise, not boxes
        t = time.time()
        httpx.post(url + "/read", json=payload)  # a new connection for every request
        total += time.time() - t
    return 1e3 * total / n  # the mean, first request included

# %% [markdown]
# ## 1 · The naive benchmark, twice
#
# Each run starts a fresh server, as a colleague would after a restart.

# %%
naive = []
for run in range(2):
    with S.Server(model="reader") as srv:
        naive.append(naive_benchmark(srv.url))
print("naive benchmark, mean ms:", [U.r(v, 3) for v in naive])

# %% [markdown]
# List what is wrong before you go on: the first request pays for the server's first call; every
# request opens a new connection; the batch size changes from one request to the next; the input
# is noise; one mean of twenty numbers hides everything else.
#
# ## 2 · Warm-up and fixed inputs
#
# ✏️ **Exercise** · Send `warmup` requests and throw their times away, then send `n` requests with
# `S.load` (closed loop, one client: each request waits for the previous one) and return its
# result. The payloads are fixed: real test boxes, one box per request, always the same list.

# %%
PAYLOADS = [{"boxes": [RAW[i].reshape(-1).tolist()]} for i in range(64)]

def fair_run(url, payloads, n, warmup=50):
    # BEGIN SOLUTION
    S.load(url + "/read", payloads, mode="closed", concurrency=1, n=warmup)
    return S.load(url + "/read", payloads, mode="closed", concurrency=1, n=n)
    # END SOLUTION

def run_once(url):
    try:
        return fair_run(url, PAYLOADS, N)
    except NotImplementedError:
        if "fair_run" not in U.FALLBACKS:
            U.used_fallback("fair_run")
        S.load(url + "/read", PAYLOADS, n=50)
        return S.load(url + "/read", PAYLOADS, n=N)

# %% [markdown]
# ## 3 · Percentiles, not the mean
#
# A latency distribution has a long right tail: the mean is pulled by a few slow requests and says
# nothing about them. ✏️ **Exercise** · Return the median (p50), 90th and 99th percentiles, the
# mean and the standard deviation in milliseconds, and the throughput in requests per second.

# %%
def summarise(res):
    # BEGIN SOLUTION
    a = 1e3 * np.asarray(res["latencies"])
    return {"p50_ms": float(np.percentile(a, 50)), "p90_ms": float(np.percentile(a, 90)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "std_ms": float(a.std()),
            "throughput_rps": res["throughput_rps"], "errors": res["errors"]}
    # END SOLUTION

def summary(res):
    try:
        return summarise(res)
    except NotImplementedError:
        if "summarise" not in U.FALLBACKS:
            U.used_fallback("summarise")
        s = U.stats(res["latencies"])
        return {"p50_ms": s["median_ms"], "p90_ms": s["p90_ms"], "p99_ms": s["p99_ms"], "mean_ms": s["mean_ms"],
                "std_ms": s["std_ms"], "throughput_rps": res["throughput_rps"], "errors": res["errors"]}

# %%
with S.Server(model="reader") as srv:
    first = summary(run_once(srv.url))
U.table([first])
print(f"p99 / p50 = {U.r(first['p99_ms'] / first['p50_ms'], 3)}")

# %% [markdown]
# ## 4 · Five runs
#
# One run is one sample of the machine's state. Five runs, each on a fresh server, show how much
# the result moves between runs. ✏️ **Exercise** · From five summaries, return the median of the
# p50s and of the p99s, their spread (largest minus smallest) and the coefficient of variation of
# the p50s (standard deviation over mean).

# %%
def between_runs(summaries):
    # BEGIN SOLUTION
    p50 = np.array([s["p50_ms"] for s in summaries])
    p99 = np.array([s["p99_ms"] for s in summaries])
    return {"p50_median_ms": float(np.median(p50)), "p50_spread_ms": float(p50.max() - p50.min()),
            "p99_median_ms": float(np.median(p99)), "p99_spread_ms": float(p99.max() - p99.min()),
            "p50_cv": float(p50.std() / p50.mean())}
    # END SOLUTION

# %%
runs = []
for k in range(5):
    with S.Server(model="reader") as srv:
        runs.append({"run": k + 1, **summary(run_once(srv.url))})
        settings = srv.info()
U.table(runs)
try:
    spread = between_runs(runs)
except NotImplementedError:
    U.used_fallback("between_runs")
    p50 = np.array([s["p50_ms"] for s in runs]); p99 = np.array([s["p99_ms"] for s in runs])
    spread = {"p50_median_ms": float(np.median(p50)), "p50_spread_ms": float(np.ptp(p50)),
              "p99_median_ms": float(np.median(p99)), "p99_spread_ms": float(np.ptp(p99)), "p50_cv": float(p50.std() / p50.mean())}
U.table([spread])

# %% [markdown]
# ## 5 · The report and its conditions
#
# A number without its conditions cannot be checked or repeated. ✏️ **Exercise** · Return the
# conditions of your benchmark: what served the model (from the server's settings), how the load
# was sent, what the inputs were, how many warm-up and measured requests, how many runs, and what
# else was running on the machine (write it yourself).

# %%
def conditions(settings):
    # BEGIN SOLUTION
    return {"server": {k: settings[k] for k in ("model", "max_batch", "max_wait_ms", "threads")},
            "client": "closed loop, one client, a kept-alive connection, same machine (127.0.0.1)",
            "inputs": "64 fixed test boxes, one box per request, in the same order every run",
            "warmup_requests": 50, "measured_requests": N, "runs": 5, "fresh_server_per_run": True,
            "else_running": "describe here: other notebooks, a browser, other users of this machine"}
    # END SOLUTION

try:
    cond = conditions(settings)
except NotImplementedError:
    U.used_fallback("conditions")
    cond = {"server": settings, "warmup_requests": 50, "measured_requests": N, "runs": 5}
report = {"what": "served box reader, one box per request", "conditions": cond, "naive_benchmark_ms": naive,
          "runs": runs, "between_runs": spread}
U.save_log("lab3_4_benchmark", report)

# %% [markdown]
# ## ✱ Stretch · A noisy neighbour
#
# Start a background job that keeps the processors busy (for example a large matrix multiply in a
# loop in another notebook) and repeat one run. Which moves first and most: p50, p99 or the
# throughput?
#
# ## Check yourself
#
# 1. Why did the two naive runs disagree?
#    <details><summary>Answer</summary>Each mixed the first, slow call of a fresh server with connection set-up and with batches of random sizes; twenty requests and a mean let any one of those dominate.</details>
# 2. Your p99 is several times your p50. Which one does a user notice?
#    <details><summary>Answer</summary>Both, differently: p50 is the usual experience, p99 the slow one in a hundred, which every busy user meets often. A requirement on latency should name the percentile.</details>
# 3. Your five p50s differ by a tenth. Can you claim a change that makes p50 5% faster?
#    <details><summary>Answer</summary>Not from one run each: the change is smaller than the spread between runs. Measure several runs of both and compare the spreads, or reduce the noise first.</details>
#
# ## Carry forward
#
# The same method, with more clients and an open loop, is the load test of Lab 4.2 and of the
# capstone's benchmark report.
