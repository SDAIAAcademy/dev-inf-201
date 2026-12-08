# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 1.3 · Predict, then profile, a training step
#
# Day 1 · Session 3 (Finding the binding constraint first) · 45 min · the entry's lab line,
# **graded** · **AI-off for task 1** (your first estimates are your own), then **AI-tutor**.
#
# First you estimate: three described workloads on coded targets, then one training step of the
# box reader on this machine. Then you measure: you profile ten training steps with labelled
# regions and split the step time into data loading, compute and memory traffic. The profile
# report you save at the end is the lab's graded evidence, with your explanation of the gap.
#
# **Tasks**
# - [ ] 1 · Estimate sheet for three described workloads, AI-off: first attempt (12 min)
# - [ ] 2 · Estimate this machine's training step from operations and roofs (6 min)
# - [ ] 3 · Profile ten steps with labelled regions (8 min)
# - [ ] 4 · Split operator time into compute-bound and memory-bound (9 min)
# - [ ] 5 · Write the profile report and explain the gap (10 min)
# - [ ] ✱ Stretch · Record the same steps with a sampling profiler (py-spy) and compare what it sees with the framework's profiler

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
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function
import mlsys_lab as U

print(U.machine())

# %% [markdown]
# ## 1 · The estimate sheet (AI-off, first attempt)
#
# Three workloads of the field survey contractor, with the figures you need. For each, estimate
# the time of every resource it uses, take the largest as the first-order estimate, and name what
# binds it: **data** (the input cannot arrive faster), **algorithm** (the way the work is split
# into calls, or the amount of work chosen, sets the time) or **machine** (a roof of the hardware:
# say which). Close any assistant. Compare with `solutions/D1_3.ipynb` only after your attempt: a
# first-order estimate within a factor of two of the reference is the aim.
#
# | | W-1 · batch read at the station | W-2 · re-read an archive at the office | W-3 · row ordering, one call per token |
# |---|---|---|---|
# | Target | SB-1: 30 GFLOP/s, 4 GB/s | LP-1: 400 GFLOP/s, 50 GB/s | NB-1: 8,000 GFLOP/s, 300 GB/s |
# | Items | 60,000 boxes, batch 64 | 400,000 boxes, batch 256 | 10,000 rows of 24 boxes, batch 1 |
# | Work per item | 20 MFLOP; 0.4 MB of activation traffic | 20 MFLOP; 0.4 MB of activation traffic | 24 calls of 0.2 MFLOP and 0.4 MB each |
# | Input | 4 KB per box from a storage card at 20 MB/s | 4 KB per box from a network share at 12 MB/s | already in memory |
# | Fixed cost per framework call | negligible at this batch | negligible at this batch | 0.15 ms |

# %%
WORKLOADS = {
    "W-1": {"items": 60_000, "flops": 20e6, "bytes_moved": 0.4e6, "bytes_in": 4e3, "io_Bps": 20e6,
            "peak_flops": 30e9, "bw_Bps": 4e9, "calls": 0, "call_s": 0.0},
    "W-2": {"items": 400_000, "flops": 20e6, "bytes_moved": 0.4e6, "bytes_in": 4e3, "io_Bps": 12e6,
            "peak_flops": 400e9, "bw_Bps": 50e9, "calls": 0, "call_s": 0.0},
    "W-3": {"items": 10_000 * 24, "flops": 0.2e6, "bytes_moved": 0.4e6, "bytes_in": 0.0, "io_Bps": 1.0,
            "peak_flops": 8000e9, "bw_Bps": 300e9, "calls": 10_000 * 24, "call_s": 0.15e-3},
}

def estimate_sheet(workloads):
    """Return {code: {"estimate_s": seconds, "binds": "data" | "algorithm" | "machine (compute)" | "machine (memory)"}}."""
    # BEGIN SOLUTION
    out = {}
    for k, w in workloads.items():
        t = {"data": w["items"] * w["bytes_in"] / w["io_Bps"],
             "compute": w["items"] * w["flops"] / w["peak_flops"],
             "memory": w["items"] * w["bytes_moved"] / w["bw_Bps"],
             "per-call cost": w["calls"] * w["call_s"]}
        name = max(t, key=t.get)
        binds = {"data": "data", "per-call cost": "algorithm"}.get(name, f"machine ({name})")
        out[k] = {"estimate_s": t[name], "binds": binds, **{f"{n}_s": v for n, v in t.items()}}
    return out
    # END SOLUTION

# %%
try:
    sheet = estimate_sheet(WORKLOADS)
except NotImplementedError:
    U.used_fallback("estimate_sheet")
    sheet = U.fallback.estimate_sheet(WORKLOADS)
U.table([{"workload": k, **v} for k, v in sheet.items()])

# %% [markdown]
# ## 2 · Estimate one training step here
#
# Count the operations of one training step of the box reader at batch 64 (forward, loss and
# backward), measure this machine's compute roof, and estimate the step at that roof.
# ✏️ **Exercise** · Return the estimated step time in milliseconds.

# %%
model = U.BoxNet()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
BATCH = 64
xb = torch.randn(BATCH, 1, U.SIZE, U.SIZE)
yb = torch.randint(0, 10, (BATCH,))

def step_flops():
    loss = F.cross_entropy(model(xb), yb)
    loss.backward()

flops_step = U.count_flops(step_flops)
model.zero_grad(set_to_none=True)
PEAK = U.measure_peak_flops(U.pick(1536, 768))
print(f"one training step: {U.r(flops_step / 1e9)} GFLOP · compute roof here: {PEAK} GFLOP/s")

def estimate_step_ms(flops, peak_gflops):
    # BEGIN SOLUTION
    return 1e3 * flops / (peak_gflops * 1e9)
    # END SOLUTION

# %%
try:
    est_ms = estimate_step_ms(flops_step, PEAK)
except NotImplementedError:
    U.used_fallback("estimate_step_ms")
    est_ms = 1e3 * flops_step / (PEAK * 1e9)
print(f"estimate at the compute roof: {U.r(est_ms, 3)} ms per step")

# %% [markdown]
# ## 3 · Profile ten steps
#
# The supplied loader is the one the contractor first wrote (`U.SlowBoxes`). Label four regions
# with `record_function`: `data`, `forward`, `backward`, `optimizer`. Two warm-up steps run
# before the profiler starts. ✏️ **Exercise** · Complete the training step with the four labels.

# %%
loader = torch.utils.data.DataLoader(U.SlowBoxes("train"), batch_size=BATCH, shuffle=True,
                                     generator=torch.Generator().manual_seed(U.SEED))
STEPS = U.pick(10, 5)

def profiled_steps(n):
    it = iter(loader)
    for _ in range(n):
        # BEGIN SOLUTION
        with record_function("data"):
            x, y = next(it)
        with record_function("forward"):
            loss = F.cross_entropy(model(x), y)
        with record_function("backward"):
            opt.zero_grad(set_to_none=True)
            loss.backward()
        with record_function("optimizer"):
            opt.step()
        # END SOLUTION

# %%
import time

try:
    profiled_steps(2)  # warm-up
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        profiled_steps(STEPS)
    wall_ms = 1e3 * (time.perf_counter() - t0) / STEPS
except NotImplementedError:
    U.used_fallback("profiled_steps")
    prof, wall_ms = U.fallback.profile_steps(model, opt, loader, STEPS)
prof.export_chrome_trace(str(U.WORK / "lab1_3_trace.json"))  # open in a trace viewer; not committed
ev = prof.key_averages()
regions = {e.key: e.cpu_time_total / 1e3 / STEPS for e in ev if e.key in ("data", "forward", "backward", "optimizer")}
U.table([{"region": k, "ms_per_step": v, "share": v / wall_ms} for k, v in regions.items()])
print(f"wall time per step (profiler on): {U.r(wall_ms, 3)} ms")
assert set(regions) == {"data", "forward", "backward", "optimizer"}, regions

# %% [markdown]
# ## 4 · Compute-bound or memory-bound operators
#
# Convolutions and matrix multiplies do many operations per byte: count them as **compute**.
# Element-wise operations, pooling, copies and the optimiser's updates move bytes and do little
# arithmetic: count them as **memory traffic**. ✏️ **Exercise** · Classify an operator name.

# %%
def classify(op_name):
    # BEGIN SOLUTION
    return "compute" if any(s in op_name for s in ("conv", "mm", "matmul", "linear", "mkldnn")) else "memory"
    # END SOLUTION

# %%
def inside(e, region):
    p = e.cpu_parent
    while p is not None:
        if p.name == region:
            return True
        p = p.cpu_parent
    return False

# operators of the model only: those run inside the data region belong to data loading
ops = [e for e in prof.events() if e.name.startswith("aten::") and not inside(e, "data")]
try:
    kinds = [classify(e.name) for e in ops]
except NotImplementedError:
    U.used_fallback("classify")
    kinds = [U.fallback.classify(e.name) for e in ops]
split = {"compute": 0.0, "memory": 0.0}
per_op = {}
for e, kind in zip(ops, kinds):
    split[kind] += e.self_cpu_time_total / 1e3 / STEPS
    per_op[e.name] = per_op.get(e.name, 0.0) + e.self_cpu_time_total / 1e3 / STEPS
top = sorted(per_op.items(), key=lambda kv: -kv[1])[:8]
U.table([{"operator": k, "ms_per_step": v} for k, v in top])
print({k: f"{U.r(v, 3)} ms" for k, v in split.items()})

# %% [markdown]
# ## 5 · The profile report
#
# Data loading is the `data` region. Compute and memory traffic are the operator times inside the
# other regions; what is left is the framework's and Python's own time. Write two or three
# sentences in `gap_sentences`: why the measured step differs from your estimate, and what binds this step.

# %%
data_ms = regions["data"]
report = {
    "batch": BATCH, "steps": STEPS, "estimate_ms": est_ms, "measured_ms": wall_ms,
    "measured_over_estimate": wall_ms / est_ms,
    "data_loading_ms": data_ms,
    "compute_ms": split["compute"],
    "memory_traffic_ms": split["memory"],
    "other_ms": max(0.0, wall_ms - data_ms - split["compute"] - split["memory"]),
}
report["shares"] = {k: report[k + "_ms"] / wall_ms for k in ("data_loading", "compute", "memory_traffic", "other")}
def gap_sentences(report):
    # BEGIN SOLUTION
    return ("The estimate assumed every operation at the compute roof. The step waits mostly for the "
            "loader, which decodes and resizes every box in Python, so data binds this step; of the "
            "model's own time, the compute-heavy operators run below the compute roof at this small size.")
    # END SOLUTION

try:
    GAP = gap_sentences(report)
except NotImplementedError:
    GAP = "not written yet"
report["gap_explained"] = GAP
U.table([{"part": k, "ms": report[k + "_ms"], "share": v} for k, v in report["shares"].items()])
U.save_log("lab1_3_profile_report", {"estimate_sheet": sheet, "profile": report})

# %% [markdown]
# ## Check yourself
#
# 1. Which of the three workloads would a faster processor not speed up?
#    <details><summary>Answer</summary>W-2 (data binds: the network share) and W-3 (the per-call cost binds). Only W-1 is limited by a roof of the machine.</details>
# 2. In your profile, what share of the step is data loading, and what would you change first?
#    <details><summary>Answer</summary>Read your report. With the supplied loader, data loading is usually the largest part: fix the loader before touching the model (Lab 2.4 does it).</details>
# 3. Why is the measured step slower than the estimate even without the data region?
#    <details><summary>Answer</summary>Memory-bound operators, the optimiser's updates and the framework's own overhead are not in an estimate made at the compute roof.</details>
#
# ## Carry forward
#
# `artifacts/lab1_3_profile_report.json` is the graded evidence: keep it, with the trace, in your
# course repository. Lab 2.4 fixes the loader you profiled here.
