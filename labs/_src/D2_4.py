# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 2.4 · Feed the step
#
# Day 2 · Session 4 (Input pipelines and data loading) · 40 min · an addition to the entry's lab
# lines · **AI-tutor**: an assistant may explain an error or an idea; it does not write your code.
#
# In Lab 1.3 the profile showed the box reader's training step waiting for its loader. Here you
# measure the wait, then fix the loader three ways: decode every box once, move the random shift
# from each box to the whole batch, and add worker processes that prepare batches while the model
# trains. After each fix you table the step time and the share of it spent waiting for data.
#
# **Tasks**
# - [ ] 1 · Measure data wait against compute per step (8 min)
# - [ ] 2 · Decode once and cache (8 min)
# - [ ] 3 · Move the transform to the batch (8 min)
# - [ ] 4 · Add worker processes and prefetching (8 min)
# - [ ] 5 · Table the step time and the data share after each fix (8 min)
# - [ ] ✱ Stretch · Find the number of workers after which the step time stops falling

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
import torch
import torch.nn.functional as F
import mlsys_lab as U

print(U.machine())
BATCH, STEPS = 64, U.pick(12, 5)
slow = U.SlowBoxes("train")  # the loader as first written: PNG bytes, decoded and shifted in Python per box
y_all = torch.tensor([lab for _, lab in slow.items])
print(f"{len(slow)} training boxes · batch {BATCH} · {STEPS} timed steps per measurement")

def new_model():
    torch.manual_seed(U.SEED)
    m = U.BoxNet()
    return m, torch.optim.Adam(m.parameters(), lr=3e-3)

def train_step(m, o, x, y):
    loss = F.cross_entropy(m(x), y)
    o.zero_grad(set_to_none=True)
    loss.backward()
    o.step()

warm_m, warm_o = new_model()
for _ in range(3):  # the first steps set up the framework's kernels: keep them out of every measurement
    train_step(warm_m, warm_o, torch.rand(BATCH, 1, U.SIZE, U.SIZE), torch.randint(0, 10, (BATCH,)))

# %% [markdown]
# ## 1 · How long does the step wait?
#
# ✏️ **Exercise** · Run `n` training steps from a batch iterator. Time the wait for each batch
# (`next(it)`) and the training step separately, and return the two averages in milliseconds.
# `prepare` is applied to each batch after it arrives (no change for now).

# %%
def timed_steps(batches, n, prepare=lambda x: x):
    m, o = new_model()
    it = iter(batches)
    # BEGIN SOLUTION
    data_s = compute_s = 0.0
    for _ in range(n):
        t0 = time.perf_counter()
        x, y = next(it)
        x = prepare(x)
        t1 = time.perf_counter()
        train_step(m, o, x, y)
        t2 = time.perf_counter()
        data_s, compute_s = data_s + t1 - t0, compute_s + t2 - t1
    return 1e3 * data_s / n, 1e3 * compute_s / n
    # END SOLUTION

def measure(name, batches, prepare=lambda x: x):
    try:
        data_ms, compute_ms = timed_steps(batches, STEPS, prepare)
    except NotImplementedError:
        if "timed_steps" not in U.FALLBACKS:
            U.used_fallback("timed_steps")
        m, o = new_model()
        it, data_ms, compute_ms = iter(batches), 0.0, 0.0
        for _ in range(STEPS):
            t0 = time.perf_counter(); x, y = next(it); x = prepare(x); t1 = time.perf_counter()
            train_step(m, o, x, y); t2 = time.perf_counter()
            data_ms, compute_ms = data_ms + 1e3 * (t1 - t0) / STEPS, compute_ms + 1e3 * (t2 - t1) / STEPS
    step = data_ms + compute_ms
    return {"pipeline": name, "data_ms": data_ms, "compute_ms": compute_ms, "step_ms": step, "data_share": data_ms / step}

def loader(ds, **kw):
    return torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True,
                                       generator=torch.Generator().manual_seed(U.SEED), **kw)

results = [measure("as first written", loader(slow))]
U.table(results)

# %% [markdown]
# ## 2 · Decode once
#
# Every epoch decodes the same PNG bytes again. ✏️ **Exercise** · Decode every box once, without
# the random shift, and return one tensor of shape (boxes, 1, side, side). Use
# `U.SlowBoxes("train", augment=False)` to decode.

# %%
def decode_once():
    # BEGIN SOLUTION
    plain = U.SlowBoxes("train", augment=False)
    return torch.stack([plain[k][0] for k in range(len(plain))])
    # END SOLUTION

# %%
t = time.perf_counter()
try:
    X_all = decode_once()
except NotImplementedError:
    U.used_fallback("decode_once")
    plain = U.SlowBoxes("train", augment=False)
    X_all = torch.stack([plain[k][0] for k in range(len(plain))])
print(f"decoded {len(X_all)} boxes once in {U.r(time.perf_counter() - t, 3)} s · shape {tuple(X_all.shape)}")
cached = U.TensorBoxes(X_all, y_all)
results.append(measure("decoded once (no shift yet)", loader(cached)))
U.table(results)

# %% [markdown]
# ## 3 · Move the transform to the batch
#
# The cached boxes have lost their random one-pixel shift. Put it back, once per batch, with
# tensor operations instead of Python loops. ✏️ **Exercise** · Shift each box of a batch by -1, 0
# or +1 pixel in each direction (chosen at random per box), repeating the edge pixels. Hint:
# `F.pad(x, (1, 1, 1, 1), mode="replicate")`, then cut a window per box.

# %%
step_no = [0]

def shift_batch(x):
    step_no[0] += 1
    g = torch.Generator().manual_seed(U.SEED + step_no[0])
    # BEGIN SOLUTION
    n, s = x.shape[0], x.shape[-1]
    pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
    dx, dy = torch.randint(0, 3, (n,), generator=g), torch.randint(0, 3, (n,), generator=g)
    rows = (dy.view(n, 1) + torch.arange(s)).view(n, 1, s, 1).expand(n, 1, s, s + 2)
    cols = (dx.view(n, 1) + torch.arange(s)).view(n, 1, 1, s).expand(n, 1, s, s)
    return pad.gather(2, rows).gather(3, cols)
    # END SOLUTION

def prepare_shift(x):
    try:
        return shift_batch(x)
    except NotImplementedError:
        if "shift_batch" not in U.FALLBACKS:
            U.used_fallback("shift_batch")
        return U.shift_boxes(x, U.SEED + step_no[0])

# %%
sample = prepare_shift(X_all[:8])
assert sample.shape == X_all[:8].shape and not torch.equal(sample, X_all[:8])
results.append(measure("decoded once, shift per batch", loader(cached), prepare_shift))
U.table(results)

# %% [markdown]
# ## 4 · Worker processes and prefetching
#
# A loader with workers prepares the next batches in other processes while the model trains.
# Workers help most when each box is expensive to prepare, so try them on the loader as first
# written. On Windows and macOS each worker starts a fresh Python; `U.worker_safe()` keeps a script
# from re-running itself in each worker, as a notebook already does. ✏️ **Exercise** · Return a
# loader over `ds` with `workers` worker processes, two batches prefetched per worker and the
# workers kept alive between epochs.

# %%
def worker_loader(ds, workers):
    # BEGIN SOLUTION
    return loader(ds, num_workers=workers, prefetch_factor=2, persistent_workers=True)
    # END SOLUTION

# %%
WORKERS = min(4, max(2, (os.cpu_count() or 2) // 2))
try:
    wl = worker_loader(slow, WORKERS)
except NotImplementedError:
    U.used_fallback("worker_loader")
    wl = loader(slow, num_workers=WORKERS, prefetch_factor=2, persistent_workers=True)
with U.worker_safe():
    t = time.perf_counter()
    it = iter(wl)
    next(it)  # starting the workers is paid once; do not count it in the step time
    print(f"{WORKERS} workers started in {U.r(time.perf_counter() - t, 3)} s")
    results.append(measure(f"as first written, {WORKERS} workers", it))
    del it, wl
U.table(results)

# %% [markdown]
# ## 5 · The table after each fix
#
# ✏️ **Exercise** · Return the speed-up of each pipeline's step over the first one.

# %%
def speedups(results):
    # BEGIN SOLUTION
    base = results[0]["step_ms"]
    return [base / r_["step_ms"] for r_ in results]
    # END SOLUTION

# %%
try:
    sp = speedups(results)
except NotImplementedError:
    U.used_fallback("speedups")
    sp = [results[0]["step_ms"] / r_["step_ms"] for r_ in results]
for r_, s_ in zip(results, sp):
    r_["speedup"] = s_
U.table(results)
U.save_log("lab2_4_pipeline", {"batch": BATCH, "steps": STEPS, "workers": WORKERS, "pipelines": results,
                               "note": "times depend on the machine and on what else runs on it"})

# %% [markdown]
# ## ✱ Stretch · How many workers?
#
# Repeat task 4 with 1, 2, 4 and 8 workers (no more than your logical processors). Plot the step
# time against the workers and find where it stops falling. What else is now the limit?
#
# ## Check yourself
#
# 1. After decoding once, what is left of the data share, and why is it not zero?
#    <details><summary>Answer</summary>Picking the boxes of a batch and stacking them into one tensor still costs time on the same process, but it is small next to the training step.</details>
# 2. Why do workers help the loader as first written much more than the cached one?
#    <details><summary>Answer</summary>Workers hide work that runs per box. The first loader does milliseconds of Python per box, so spreading it over processes helps; the cached loader does almost nothing per box, and the cost of moving batches between processes can outweigh the gain. Workers also share the processors with the training step: on a laptop the compute time per step can rise.</details>
# 3. Which fix would you make first on the scanning station's single-board computer, and why?
#    <details><summary>Answer</summary>Decode once (and shift per batch): it removes work instead of spreading it over processors that a small board does not have.</details>
#
# ## Carry forward
#
# Day 3 shrinks the model itself; with the loader fixed, the step is now bound by the model, which
# is what compression and faster kernels can change.
