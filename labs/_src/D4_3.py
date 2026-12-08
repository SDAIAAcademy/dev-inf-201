# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11", "fastapi>=0.115", "uvicorn>=0.34", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 4.3 · Joules per box
#
# Day 4 · Session 3 (Energy per inference; hand-off to DEV-OPS-201) · 40 min · an addition to the
# entry's lab lines · **AI-tutor**: an assistant may explain an error or an idea; it does not
# write your code.
#
# Energy is power times time. You measure the busy time per box for three variants of the box
# reader at two batch sizes, read a power counter if this machine gives you one or state a power
# assumption if it does not, and estimate the energy per 1,000 boxes with a range, not a single
# number. Last, you write the hand-off sheet the operations team needs to run the service.
#
# **Tasks**
# - [ ] 1 · Busy time per box at two batch sizes (8 min)
# - [ ] 2 · Power: read a counter or state an assumption (7 min)
# - [ ] 3 · Energy per 1,000 boxes for three variants (10 min)
# - [ ] 4 · Put a range on the estimate (7 min)
# - [ ] 5 · Hand-off sheet for the operations team (8 min)
# - [ ] ✱ Stretch · On the notebook GPU, read the board power while the batch runs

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
import torch
import mlsys_lab as U
import serving as S

THREADS = min(4, os.cpu_count() or 1)
torch.set_num_threads(THREADS)
print(U.machine())
d = U.load_boxes()
Xte, yte = d["Xtest"], d["ytest"]
ref = U.baseline()
VARIANTS = {
    "E-1 reference": ref,
    "E-2 half width": U.baseline(0.5),
    "E-3 simulated 8-bit": U.QuantisedBoxNet(ref, d["Xval"]),
}
for name, m in VARIANTS.items():
    print(name, "accuracy", U.evaluate(m, Xte, yte)["acc"])

# %% [markdown]
# ## 1 · Busy time per box
#
# ✏️ **Exercise** · Time the model on a fixed batch of `batch` test boxes (warm-up first, many
# repetitions, no gradients) and return the 25th, 50th and 75th percentiles of the time per box,
# in seconds. The spread between the quartiles is part of the range of task 4.

# %%
def time_per_box(model, X, batch, reps):
    # BEGIN SOLUTION
    xb = X[:batch]
    with torch.inference_mode():
        t = U.timeit(lambda: model(xb), warmup=5, reps=reps) / batch
    return {"p25_s": float(np.percentile(t, 25)), "p50_s": float(np.percentile(t, 50)), "p75_s": float(np.percentile(t, 75))}
    # END SOLUTION

# %%
REPS = U.pick(60, 15)
busy = []
for name, m in VARIANTS.items():
    for batch in (1, 64):
        try:
            t = time_per_box(m, Xte, batch, REPS)
        except NotImplementedError:
            if "time_per_box" not in U.FALLBACKS:
                U.used_fallback("time_per_box")
            with torch.inference_mode():
                s = U.timeit(lambda: m(Xte[:batch]), warmup=5, reps=REPS) / batch
            t = {f"p{q}_s": float(np.percentile(s, q)) for q in (25, 50, 75)}
        busy.append({"variant": name, "batch": batch, **t})
U.table([{"variant": b["variant"], "batch": b["batch"], **{k.replace("_s", "_ms"): 1e3 * v for k, v in b.items() if k.endswith("_s")}} for b in busy])

# %% [markdown]
# ## 2 · Power
#
# Some machines expose an energy counter to an ordinary user (on Linux, the processor package
# counter under `/sys/class/powercap`, often for administrators only); most laptops running
# Windows or macOS do not. `U.power_counter()` returns a reader if there is one. With a counter
# you measure the power while the model is busy and while the machine idles; without one you
# state an assumption, with a low and a high value, and its source.
#
# ✏️ **Exercise** · Return the power to use, as `{"busy_w": (low, high), "idle_w": (low, high),
# "source": ...}`. With a counter, measure each once over `seconds` (busy: run the reference at
# batch 64 in a loop; idle: sleep) and use a ±10% band around each reading; without one, return
# the stated assumption unchanged.

# %%
ASSUMPTION = {"busy_w": (15.0, 45.0), "idle_w": (3.0, 8.0),
              "source": "assumption for a laptop-class target (LP-1): round figures for the whole processor package, not measured"}

def power(counter, busy_fn, seconds=3.0):
    # BEGIN SOLUTION
    if counter is None:
        return dict(ASSUMPTION)

    def watts(fn):
        j0, t0 = counter(), time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            fn()
        return (counter() - j0) / (time.perf_counter() - t0)

    b, i = watts(busy_fn), watts(lambda: time.sleep(0.05))
    return {"busy_w": (0.9 * b, 1.1 * b), "idle_w": (0.9 * i, 1.1 * i), "source": "package energy counter, measured"}
    # END SOLUTION

# %%
counter = U.power_counter()
print("energy counter on this machine:", "yes" if counter else "no")
with torch.inference_mode():
    try:
        P = power(counter, lambda: ref(Xte[:64]))
    except NotImplementedError:
        U.used_fallback("power")
        P = dict(ASSUMPTION)
print(P)

# %% [markdown]
# ## 3 · Energy per 1,000 boxes
#
# Two views. The **whole-machine** energy charges the box reader with all the power drawn while it
# runs; the **incremental** energy charges it only with what it adds above idle, which is what a
# machine already switched on for other work really costs. ✏️ **Exercise** · For one row of
# `busy`, return the low and high joules per 1,000 boxes in both views: low uses the 25th
# percentile time and the low power, high the 75th percentile time and the high power
# (incremental: busy minus idle, low with high idle, high with low idle).

# %%
def energy_per_1000(row, P):
    # BEGIN SOLUTION
    (b_lo, b_hi), (i_lo, i_hi) = P["busy_w"], P["idle_w"]
    t_lo, t_hi = 1000 * row["p25_s"], 1000 * row["p75_s"]
    return {"whole_J_low": t_lo * b_lo, "whole_J_high": t_hi * b_hi,
            "incr_J_low": t_lo * max(0.0, b_lo - i_hi), "incr_J_high": t_hi * (b_hi - i_lo)}
    # END SOLUTION

# %%
energy = []
for row in busy:
    try:
        e = energy_per_1000(row, P)
    except NotImplementedError:
        if "energy_per_1000" not in U.FALLBACKS:
            U.used_fallback("energy_per_1000")
        (b_lo, b_hi), (i_lo, i_hi) = P["busy_w"], P["idle_w"]
        e = {"whole_J_low": 1000 * row["p25_s"] * b_lo, "whole_J_high": 1000 * row["p75_s"] * b_hi,
             "incr_J_low": 1000 * row["p25_s"] * max(0.0, b_lo - i_hi), "incr_J_high": 1000 * row["p75_s"] * (b_hi - i_lo)}
    energy.append({"variant": row["variant"], "batch": row["batch"], **e})
U.table(energy)

# %% [markdown]
# ## 4 · The range
#
# A range is honest only if you know where it comes from. ✏️ **Exercise** · For one row of
# `energy` and its `busy` row, return the ratio high over low of the whole-machine estimate, the
# part of it that comes from time (p75 over p25) and the part from power (high over low), and
# name which one dominates.

# %%
def range_parts(e, row, P):
    # BEGIN SOLUTION
    time_part = row["p75_s"] / row["p25_s"]
    power_part = P["busy_w"][1] / P["busy_w"][0]
    return {"whole_ratio": e["whole_J_high"] / e["whole_J_low"], "from_time": time_part, "from_power": power_part,
            "dominant": "power" if power_part >= time_part else "time"}
    # END SOLUTION

# %%
parts = []
for e, row in zip(energy, busy):
    try:
        p = range_parts(e, row, P)
    except NotImplementedError:
        if "range_parts" not in U.FALLBACKS:
            U.used_fallback("range_parts")
        tp, pp = row["p75_s"] / row["p25_s"], P["busy_w"][1] / P["busy_w"][0]
        p = {"whole_ratio": e["whole_J_high"] / e["whole_J_low"], "from_time": tp, "from_power": pp,
             "dominant": "power" if pp >= tp else "time"}
    parts.append({"variant": e["variant"], "batch": e["batch"], **p})
U.table(parts)

# %% [markdown]
# ## 5 · The hand-off sheet
#
# Operations (DEV-OPS-201) will run the service: containers, health checks, monitoring and
# rollout are theirs. What they need from you is what you measured and the limits you measured it
# under. First a short measurement of the served reference, as it would run at the scanning
# station: one model thread, eight boxes per batch at most, a short wait.

# %%
SERVE = {"model": "reader", "max_batch": 8, "max_wait_ms": 2, "threads": 1}
RAW = d["raw_test"]
PAYLOADS = [{"boxes": [RAW[i].reshape(-1).tolist()]} for i in range(64)]
with S.Server(**SERVE) as srv:
    S.load(srv.url + "/read", PAYLOADS, concurrency=4, n=40)
    res = S.load(srv.url + "/read", PAYLOADS, concurrency=4, n=U.pick(400, 100))
served = {**U.stats(res["latencies"]), "throughput_rps": res["throughput_rps"], "errors": res["errors"],
          "load": "closed loop, 4 clients, one box per request"}
ev = U.evaluate(ref, Xte, yte)
print(served)

# %% [markdown]
# ✏️ **Exercise** · Return the hand-off sheet as a dictionary with these sections: `service` (how
# to start it: the command line and the settings), `model` (variant, stored size, overall
# accuracy and the weakest digit with its accuracy), `measured` (p50, p99, throughput and the load
# they were measured under), `energy` (the reference's range per 1,000 boxes at batch 64, whole and
# incremental, with the power source), `watch` (the signals operations should alert on, each with
# a threshold), `limits` (what was not measured), and `roles` (who measured, who accepts and
# operates, who runs the station: three different roles).

# %%
def handoff(serve, ev, served, energy_row, P):
    # BEGIN SOLUTION
    worst = int(np.nanargmin(ev["per_class"]))
    return {
        "service": {"command": "python serving.py --model reader --max-batch {max_batch} --max-wait-ms {max_wait_ms} --threads {threads}".format(**serve),
                    "health": "GET /health", "endpoint": "POST /read", "settings": serve},
        "model": {"variant": "E-1 reference", "stored_bytes": U.state_bytes(ref), "accuracy": ev["acc"],
                  "weakest_digit": worst, "weakest_digit_accuracy": ev["per_class"][worst]},
        "measured": {k: served[k] for k in ("median_ms", "p99_ms", "throughput_rps", "load")},
        "energy": {"J_per_1000_whole": (energy_row["whole_J_low"], energy_row["whole_J_high"]),
                   "J_per_1000_incremental": (energy_row["incr_J_low"], energy_row["incr_J_high"]), "power": P["source"]},
        "watch": {"p99_ms_above": 2 * served["p99_ms"], "error_rate_above": 0.01,
                  "accuracy_on_weekly_audit_below": ev["acc"] - 0.02, "weakest_digit_audit_below": ev["per_class"][worst] - 0.05},
        "limits": ["measured on one machine, shared with other work", "the single-board target only through the one-thread stand-in",
                   "energy from an assumption unless a counter was read", "no long-run (soak) test"],
        "roles": {"measured_by": "ML systems engineer", "accepts_and_operates": "operations lead",
                  "runs_the_station": "scanning-station technician"},
    }
    # END SOLUTION

# %%
ref_row = next(e for e in energy if e["variant"] == "E-1 reference" and e["batch"] == 64)
try:
    sheet = handoff(SERVE, ev, served, ref_row, P)
except NotImplementedError:
    U.used_fallback("handoff")
    sheet = {"service": SERVE, "measured": served, "energy": ref_row, "roles": "write them yourself"}
U.save_log("lab4_3_energy", {"threads": THREADS, "busy": busy, "power": P, "energy_per_1000": energy,
                             "range_parts": parts, "handoff": sheet})
lines = ["# Hand-off sheet: the box reader service", ""]
for section, body in U.r(sheet).items():
    lines.append(f"## {section}")
    items = body.items() if isinstance(body, dict) else enumerate(body if isinstance(body, list) else [body], 1)
    lines += [f"- {k}: {v}" for k, v in items] + [""]
(U.WORK / "lab4_3_handoff.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

# %% [markdown]
# Machine-dependent: the times, and the power if you read a counter, depend on this machine and
# on what else was running.
#
# ## ✱ Stretch · Board power on the notebook GPU
#
# On a CUDA runtime, `torch.cuda.power_draw()` returns the board's power in milliwatts. Run the
# reference at batch 256 in a loop for ten seconds and read it every half second: how far is the
# busy reading from the board's idle reading?
#
# ## Check yourself
#
# 1. Batch 64 used less energy per box than batch 1. Why?
#    <details><summary>Answer</summary>Energy follows busy time; at batch 1 the fixed cost of each call (Day 2) dominates the time per box, and the machine draws power through all of it.</details>
# 2. The simulated 8-bit variant saved little or no energy against the reference here, and cost more at batch 1. Does 8-bit not save energy?
#    <details><summary>Answer</summary>Not in general: this variant is simulated, its arithmetic still runs in float32 with extra rounding steps. With integer kernels on a target that has them, 8-bit cuts both time and data moved. Say which you measured.</details>
# 3. Which number goes in a memo: whole-machine or incremental?
#    <details><summary>Answer</summary>Both, labelled: incremental for a machine that is on anyway, whole-machine when the machine exists only for this service. Give the range and its source, never one number alone.</details>
#
# ## Carry forward
#
# The capstone memo carries an energy estimate like this one, with its range and its source, and
# the hand-off sheet is what DEV-OPS-201 starts from.
