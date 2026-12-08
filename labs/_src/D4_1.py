# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11", "fastapi>=0.115", "uvicorn>=0.34", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 4.1 · Find the knee
#
# Day 4 · Session 1 (Latency budgets and queueing under load) · 40 min · an addition to the
# entry's lab lines · **AI-tutor**: an assistant may explain an error or an idea; it does not
# write your code.
#
# The box reader is served on this machine (its own process, 127.0.0.1, one request at a time).
# You measure how long one request takes, check Little's law, then send requests at four arrival
# rates in an open loop, as scanners would, and watch the 99th percentile. A small queue
# simulation predicts the same curve. Last, you split an end-to-end latency budget and choose the
# highest arrival rate that keeps the server's share inside it.
#
# **Tasks**
# - [ ] 1 · Measure service time with one client (6 min)
# - [ ] 2 · Capacity and utilisation from Little's law (7 min)
# - [ ] 3 · Open-loop load at four rates (12 min)
# - [ ] 4 · Compare with a queue simulation (8 min)
# - [ ] 5 · Split the latency budget and choose a safe rate (7 min)
# - [ ] ✱ Stretch · Serve with two model threads and see how the knee moves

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

import numpy as np
import mlsys_lab as U
import serving as S

print(U.machine())
U.baseline()  # the reference box reader, trained once and cached, so the server starts quickly
RAW = U.load_boxes()["raw_test"]
PAYLOADS = [{"boxes": [RAW[i].reshape(-1).tolist()]} for i in range(64)]  # fixed: one real box each
N = U.pick(600, 150)  # requests per measurement

# %% [markdown]
# ## 1 · Service time
#
# With one client and nothing else in the queue, a request waits for nothing: its latency is the
# server's work plus the round trip on this machine. ✏️ **Exercise** · Send 30 warm-up
# requests, then `n` measured ones, closed loop with one client, and return the latencies in
# seconds as a NumPy array.

# %%
def service_times(url, payloads, n):
    # BEGIN SOLUTION
    S.load(url + "/read", payloads, mode="closed", concurrency=1, n=30)
    res = S.load(url + "/read", payloads, mode="closed", concurrency=1, n=n)
    return np.asarray(res["latencies"])
    # END SOLUTION

# %% [markdown]
# Capacity is the most this server can complete per second. One over the one-client latency is
# a guess at it, but under load each request costs the server more than alone (its HTTP work and
# its model compete for the same interpreter), so measure capacity directly: keep the server's
# queue full with eight closed-loop clients and read the throughput. The server's effective
# service time is one over that capacity.

# %%
srv = S.Server(model="reader", max_batch=1, threads=1).__enter__()  # stopped at the end of the lab
try:
    SERVICE = service_times(srv.url, PAYLOADS, N)
except NotImplementedError:
    U.used_fallback("service_times")
    S.load(srv.url + "/read", PAYLOADS, n=30)
    SERVICE = np.asarray(S.load(srv.url + "/read", PAYLOADS, n=N)["latencies"])
print("one client:", U.stats(SERVICE))
CAPACITY = S.load(srv.url + "/read", PAYLOADS, mode="closed", concurrency=8, n=2 * N)["throughput_rps"]
s_eff = 1 / CAPACITY  # the server's effective service time under load
print(f"one over the one-client mean: {U.r(1 / SERVICE.mean(), 3)} per second; "
      f"measured capacity: {U.r(CAPACITY, 3)} per second (effective service time {U.r(1e3 * s_eff, 3)} ms)")

# %% [markdown]
# ## 2 · Little's law
#
# In any stable system, the average number of requests inside it equals the rate they complete
# times the average time each spends inside: L = X · R. ✏️ **Exercise** · From the result of a
# closed-loop run with `c` clients, return X (throughput, per second), R (mean latency, seconds),
# L = X · R, and the utilisation X / `capacity` (the share of its capacity in use).

# %%
def littles_law(res, capacity):
    # BEGIN SOLUTION
    X = res["throughput_rps"]
    R = float(np.mean(res["latencies"]))
    return {"clients": res["concurrency"], "X_rps": X, "R_ms": 1e3 * R, "L": X * R, "utilisation": X / capacity}
    # END SOLUTION

# %%
little = []
for c in (1, 4):
    before = srv.info()
    res = S.load(srv.url + "/read", PAYLOADS, mode="closed", concurrency=c, n=N)
    model_busy = (srv.info()["busy_s"] - before["busy_s"]) / res["wall_s"]  # share of the time the model itself ran
    try:
        little.append(littles_law(res, CAPACITY))
    except NotImplementedError:
        if "littles_law" not in U.FALLBACKS:
            U.used_fallback("littles_law")
        R = float(np.mean(res["latencies"]))
        little.append({"clients": c, "X_rps": res["throughput_rps"], "R_ms": 1e3 * R,
                       "L": res["throughput_rps"] * R, "utilisation": res["throughput_rps"] / CAPACITY})
    little[-1]["model_busy"] = model_busy
U.table(little)

# %% [markdown]
# With four clients, L should be close to 4: every client always has one request inside. Did the
# throughput grow four times? Where did the extra latency come from? The last column, read from
# the server's own counter, is the share of the time its model was running: the rest of each
# request is the HTTP work around the model, and with one client part of it is the client's.
#
# ## 3 · Open loop at four rates
#
# Scanners do not wait for the previous answer: requests arrive on their own clock. On a shared
# machine one run's p99 can be set by a single stall, so each rate gets three runs. ✏️
# **Exercise** · For each arrival rate, make `runs` runs of `n` requests in an open loop
# (`mode="open"`, `rate=...`, a different `seed` each run; arrivals are random, Poisson) and
# return one row per rate with the rate, the utilisation rate / `capacity`, the median over the
# runs of p50 and of p99 in milliseconds, the largest p99, the achieved throughput (median) and
# the errors (all runs).

# %%
RATES = [U.r(f * CAPACITY, 3) for f in (0.3, 0.6, 0.85, 1.0)]

def sweep(url, payloads, rates, n, capacity, runs=3):
    # BEGIN SOLUTION
    rows = []
    for lam in rates:
        p50, p99, thr, err = [], [], [], 0
        for k in range(runs):
            res = S.load(url + "/read", payloads, mode="open", rate=lam, n=n, seed=U.SEED + k)
            a = 1e3 * np.asarray(res["latencies"])
            p50.append(np.percentile(a, 50)); p99.append(np.percentile(a, 99))
            thr.append(res["throughput_rps"]); err += res["errors"]
        rows.append({"rate_rps": lam, "utilisation": lam / capacity, "p50_ms": float(np.median(p50)),
                     "p99_ms": float(np.median(p99)), "p99_max_ms": float(np.max(p99)),
                     "achieved_rps": float(np.median(thr)), "errors": err})
    return rows
    # END SOLUTION

# %%
try:
    measured = sweep(srv.url, PAYLOADS, RATES, N, CAPACITY)
except NotImplementedError:
    U.used_fallback("sweep")
    measured = []
    for lam in RATES:
        runs = [S.load(srv.url + "/read", PAYLOADS, mode="open", rate=lam, n=N, seed=U.SEED + k) for k in range(3)]
        st = [U.stats(x["latencies"]) for x in runs]
        measured.append({"rate_rps": lam, "utilisation": lam / CAPACITY, "p50_ms": float(np.median([x["median_ms"] for x in st])),
                         "p99_ms": float(np.median([x["p99_ms"] for x in st])), "p99_max_ms": max(x["p99_ms"] for x in st),
                         "achieved_rps": float(np.median([x["throughput_rps"] for x in runs])), "errors": sum(x["errors"] for x in runs)})
U.table(measured)

# %% [markdown]
# ## 4 · A queue simulation
#
# One server, random arrivals, service times drawn from your one-client latencies rescaled to the
# effective service time (their spread, the server's mean under load): the response time
# of request i is its wait plus its service, and the wait follows one line (Lindley's recursion):
# wait[i] = max(0, wait[i-1] + service[i-1] - gap[i]). ✏️ **Exercise** · Simulate `n` requests at
# `rate` per second and return p50 and p99 of the response time in milliseconds. Use many requests
# (the default) so the 99th percentile holds still.

# %%
def simulate(service_s, rate, n=20000, seed=U.SEED):
    # BEGIN SOLUTION
    g = np.random.default_rng(seed)
    gaps = g.exponential(1 / rate, n)
    serv = g.choice(np.asarray(service_s), n)
    resp = np.empty(n)
    wait = 0.0
    for i in range(n):
        if i:
            wait = max(0.0, wait + serv[i - 1] - gaps[i])
        resp[i] = wait + serv[i]
    return {"p50_ms": 1e3 * float(np.percentile(resp, 50)), "p99_ms": 1e3 * float(np.percentile(resp, 99))}
    # END SOLUTION

# %%
SIM_SERVICE = SERVICE * (s_eff / SERVICE.mean())  # the measured spread, at the mean the server has under load
predicted = []
for lam in RATES:
    try:
        p = simulate(SIM_SERVICE, lam)
    except NotImplementedError:
        if "simulate" not in U.FALLBACKS:
            U.used_fallback("simulate")
        g = np.random.default_rng(U.SEED); n = 20000
        gaps, serv = g.exponential(1 / lam, n), g.choice(SIM_SERVICE, n)
        resp, wait = np.empty(n), 0.0
        for i in range(n):
            wait = max(0.0, wait + serv[i - 1] - gaps[i]) if i else 0.0
            resp[i] = wait + serv[i]
        p = {"p50_ms": 1e3 * float(np.percentile(resp, 50)), "p99_ms": 1e3 * float(np.percentile(resp, 99))}
    predicted.append({"rate_rps": lam, "utilisation": lam / CAPACITY, "sim_p50_ms": p["p50_ms"], "sim_p99_ms": p["p99_ms"]})
U.table([{**m, **{k: v for k, v in p.items() if k.startswith("sim")}} for m, p in zip(measured, predicted)],
        ["rate_rps", "utilisation", "p50_ms", "sim_p50_ms", "p99_ms", "sim_p99_ms"])

plt = U.pyplot()
fig, ax = plt.subplots(figsize=(6.4, 3.8))
u = [m["utilisation"] for m in measured]
ax.plot(u, [m["p99_ms"] for m in measured], "o-", color="#e4572e", label="measured p99")
ax.plot(u, [m["p50_ms"] for m in measured], "o-", color="#1f6f8b", label="measured p50")
ax.plot(u, [p["sim_p99_ms"] for p in predicted], "x--", color="#e4572e", label="simulated p99")
ax.plot(u, [p["sim_p50_ms"] for p in predicted], "x--", color="#1f6f8b", label="simulated p50")
ax.set_xlabel("utilisation (arrival rate x mean service time)"); ax.set_ylabel("latency, ms"); ax.set_yscale("log")
ax.legend(); fig.tight_layout(); fig.savefig(U.WORK / "lab4_1_knee.png", dpi=120)

# %% [markdown]
# ## 5 · The budget and a safe rate
#
# The operations dashboard needs a box read within 100 ms end to end, at the 99th percentile. The
# scanner hand-off and the network take up to 40 ms of that (stated by the scanning-station
# technician), so the server's share is what is left. ✏️ **Exercise** · Return the server's
# budget and the highest measured rate whose median p99 fits inside it with no errors, counting up from
# the lowest rate and stopping at the first that fails (None if the lowest fails): a rate above a
# failure is not safe, even if one run happened to pass there.

# %%
END_TO_END_MS, OTHER_MS = 100, 40

def safe_rate(rows, end_to_end_ms, other_ms):
    # BEGIN SOLUTION
    budget = end_to_end_ms - other_ms
    safe = None
    for m in sorted(rows, key=lambda m: m["rate_rps"]):
        if m["p99_ms"] > budget or m["errors"]:
            break
        safe = m["rate_rps"]
    return {"server_budget_ms": budget, "safe_rate_rps": safe}
    # END SOLUTION

# %%
try:
    choice = safe_rate(measured, END_TO_END_MS, OTHER_MS)
except NotImplementedError:
    U.used_fallback("safe_rate")
    safe = None
    for m in sorted(measured, key=lambda m: m["rate_rps"]):
        if m["p99_ms"] > END_TO_END_MS - OTHER_MS or m["errors"]:
            break
        safe = m["rate_rps"]
    choice = {"server_budget_ms": END_TO_END_MS - OTHER_MS, "safe_rate_rps": safe}
print(choice)
srv.__exit__(None, None, None)  # stop the server
U.save_log("lab4_1_knee", {"service": U.stats(SERVICE), "capacity_rps": CAPACITY, "little": little,
                           "measured": measured, "simulated": predicted, "choice": choice,
                           "server": {"model": "reader", "max_batch": 1, "threads": 1},
                           "load": f"open loop, Poisson arrivals, three runs of {N} requests per rate, one box per request"})

# %% [markdown]
# Machine-dependent: your service time, capacity and knee depend on this machine and on what else
# it was doing. The shape does not: flat at low utilisation, then a sharp rise as it nears one.
#
# ## ✱ Stretch · Two model threads
#
# Start a second server with `threads=2` and repeat the sweep at the same rates. Does the knee
# move right? By as much as you expected?
#
# ## Check yourself
#
# 1. With four closed-loop clients, throughput hardly grew but latency did. Why?
#    <details><summary>Answer</summary>The server serves one request at a time; it was already nearly busy with one client. The other clients' requests wait in its queue, so each request's time grows by the waits, as Little's law says: L is 4, X is the same, so R is about four times larger.</details>
# 2. Why does p99 rise long before p50 as the rate grows?
#    <details><summary>Answer</summary>Arrivals are random: bursts come even at moderate load, and the requests behind a burst wait. The tail feels the bursts first; the median only moves when waiting becomes common.</details>
# 3. Your simulation and your measurement disagree at some rates. Name two reasons.
#    <details><summary>Answer</summary>The simulation assumes the capacity you measured once, while a shared machine's capacity moves as other work starts and stops; and the spread of service times came from one-client latencies, which include the client's side of the round trip. A p99 from a few hundred requests also moves from run to run, which is why each rate had three runs.</details>
# 4. In one run, p99 at a middle rate came out higher than at a faster rate. What do you do?
#    <details><summary>Answer</summary>Treat it as noise until shown otherwise: repeat the sweep (Lab 3.4's five runs) and do not call the faster rate safe because one run passed there. The safe rate stops at the first rate that fails.</details>
#
# ## Carry forward
#
# The safe rate and its budget go into the hand-off sheet of Lab 4.3 and the capstone memo: a
# served model's requirement is a latency at a percentile at a stated rate, never a latency alone.
