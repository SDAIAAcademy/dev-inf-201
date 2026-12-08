# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 2.2 · A memory budget by hand, then measured
#
# Day 2 · Session 2 (Training memory) · 40 min · an addition to the entry's lab lines ·
# **AI-off for tasks 1 and 2** (your first budget is your own), then **AI-tutor**.
#
# Training memory has four terms: the weights, their gradients, the optimiser's state and the
# activations autograd saves for the backward pass. You write the budget of the box reader by
# hand, then measure the peak of one training step at three batch sizes and read the cost of one
# more box from the slope.
#
# The memory meter (`U.MemoryMeter`) follows every tensor the framework creates and frees on the
# processor. It measures what the framework allocates, not what the operating system reports for
# the whole process, so the numbers are the same on every laptop.
#
# **Tasks**
# - [ ] 1 · Budget weights, gradients and optimiser state, AI-off: first attempt (8 min)
# - [ ] 2 · Budget saved activations layer by layer, AI-off: first attempt (10 min)
# - [ ] 3 · Measure peak memory at three batch sizes (8 min)
# - [ ] 4 · Fit peak memory against batch size and read the slope (7 min)
# - [ ] 5 · Explain each gap between budget and measurement (7 min)
# - [ ] ✱ Stretch · Compare the peak with plain gradient descent, with momentum and with Adam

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
import mlsys_lab as U

print(U.machine())
boxes = U.load_boxes()
model = U.BoxNet()  # width 1; the training split is enough for three batch sizes
c1, c2, c3 = model.conv1.out_channels, model.conv2.out_channels, model.conv3.out_channels
P = U.n_params(model)
print(f"box reader: {P:,} parameters; channels {c1}, {c2}, {c3}; boxes {U.SIZE} x {U.SIZE}")

# %% [markdown]
# ## 1 · Weights, gradients and optimiser state (AI-off)
#
# Everything is stored in float32 (4 bytes). Adam keeps two numbers per parameter (a running mean
# and a running mean of squares). ✏️ **Exercise** · Return the three terms in bytes.

# %%
def static_budget(n_params):
    # BEGIN SOLUTION
    return {"weights": 4 * n_params, "gradients": 4 * n_params, "optimiser": 2 * 4 * n_params}
    # END SOLUTION

# %%
try:
    static = static_budget(P)
except NotImplementedError:
    U.used_fallback("static_budget")
    static = {k: v for k, v in U.fallback.budget(model, 1).items() if k != "activations"}
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
F.cross_entropy(model(boxes["Xtrain"][:8]), boxes["ytrain"][:8]).backward()
opt.step()  # Adam creates its state at the first step
measured_static = {"weights": U.state_bytes(model), "gradients": U.tensors_bytes(p.grad for p in model.parameters()),
                   "optimiser": U.optimizer_bytes(opt)}
U.table([{"term": k, "budget_MiB": static[k] / 2**20, "measured_MiB": measured_static[k] / 2**20} for k in static])
opt.zero_grad(set_to_none=True)

# %% [markdown]
# ## 2 · Saved activations, layer by layer (AI-off)
#
# For one box of side s, write what autograd keeps (Lab 1.4 showed you how to see it):
#
# | Layer | Keeps | Numbers per box |
# |---|---|---|
# | conv1 | its input, for the weight gradient | 1 x s x s |
# | ReLU after conv1 | its output (also conv2's input: count it once) | c1 x s x s |
# | ReLU after conv2 | its output (also the pool's input) | c2 x s x s |
# | max-pool 1 | its output, and the position of each maximum as an 8-byte integer | c2 x (s/2)² each |
# | ReLU after conv3 | its output | c3 x (s/2)² |
# | max-pool 2 | its output, and the positions (8 bytes) | c3 x (s/4)² each |
# | head | the ReLU output and the softmax output | 64 + 10 |
#
# ✏️ **Exercise** · Return the bytes saved for a batch (float32 values; the positions are 8 bytes).

# %%
def activation_budget(batch, size, c1, c2, c3):
    # BEGIN SOLUTION
    s, h, q = size * size, (size // 2) ** 2, (size // 4) ** 2
    values = s + c1 * s + c2 * s + c2 * h + c3 * h + c3 * q + 64 + 10
    positions = c2 * h + c3 * q
    return batch * (4 * values + 8 * positions)
    # END SOLUTION

# %%
def act_budget(batch):
    try:
        return activation_budget(batch, U.SIZE, c1, c2, c3)
    except NotImplementedError:
        U.used_fallback("activation_budget")
        return U.fallback.budget(model, batch)["activations"]

per_box_budget = act_budget(1)
seen = U.fallback.saved_bytes(model, boxes["Xtrain"][:64].clone(), boxes["ytrain"][:64]) / 64
print(f"budget: {U.r(per_box_budget / 1024, 4)} KiB per box · autograd's own count: {U.r(seen / 1024, 4)} KiB per box")
assert abs(per_box_budget / seen - 1) < 0.05, "your budget should be within 5% of what autograd saves"

# %% [markdown]
# ## 3 · Measure the peak of one step at three batch sizes
#
# ✏️ **Exercise** · Run one full training step (forward, loss, backward, optimiser step) inside a
# `U.MemoryMeter(static_bytes=...)` and return the meter. Set the gradients to `None` before the
# backward pass so that they are created, and counted, inside the meter.

# %%
def measure_step(model, opt, xb, yb, static_bytes):
    # BEGIN SOLUTION
    opt.zero_grad(set_to_none=True)
    with U.MemoryMeter(static_bytes=static_bytes) as meter:
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    return meter
    # END SOLUTION

# %%
STATIC = measured_static["weights"] + measured_static["optimiser"]
BATCHES = (32, 64, 128)
peaks = []
for bs in BATCHES:
    xb, yb = boxes["Xtrain"][:bs].clone(), boxes["ytrain"][:bs]
    try:
        meter = measure_step(model, opt, xb, yb, STATIC)
    except NotImplementedError:
        U.used_fallback("measure_step")
        opt.zero_grad(set_to_none=True)
        with U.MemoryMeter(static_bytes=STATIC) as meter:
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        opt.zero_grad(set_to_none=True)
    peaks.append(meter.static + meter.peak)
budget_rows = [{"batch": bs, "budget_MiB": (sum(static.values()) + act_budget(bs)) / 2**20,
                "measured_peak_MiB": pk / 2**20} for bs, pk in zip(BATCHES, peaks)]
U.table(budget_rows)

# %% [markdown]
# ## 4 · The slope is the cost of one more box
#
# ✏️ **Exercise** · Fit a straight line through (batch, peak bytes) and return the slope (bytes per
# box) and the intercept (bytes).

# %%
def fit_line(batches, peaks):
    # BEGIN SOLUTION
    slope, intercept = np.polyfit(np.asarray(batches, float), np.asarray(peaks, float), 1)
    return slope, intercept
    # END SOLUTION

# %%
try:
    slope, intercept = fit_line(BATCHES, peaks)
except NotImplementedError:
    U.used_fallback("fit_line")
    slope, intercept = np.polyfit(np.asarray(BATCHES, float), np.asarray(peaks, float), 1)
print(f"measured: {U.r(slope / 1024, 4)} KiB per box, intercept {U.r(intercept / 2**20, 3)} MiB")
print(f"budget:   {U.r(per_box_budget / 1024, 4)} KiB per box saved, static terms {U.r(sum(static.values()) / 2**20, 3)} MiB")
print(f"measured slope / saved per box = {U.r(slope / per_box_budget, 3)}")

# %% [markdown]
# ## 5 · Explain each gap
#
# The measured slope is larger than what autograd saves per box, and the intercept differs from the
# static terms. Write two or three sentences in `gap_sentences`: what the peak contains beyond the
# saved activations, and why.

# %%
def gap_sentences(slope, per_box_budget):
    # BEGIN SOLUTION
    return ("The peak comes during the backward pass, when the saved activations still exist and the "
            "gradients of the largest activations (after conv2) are being made: those are extra tensors "
            "the size of an activation, so the cost per box is above what is saved. The intercept is the "
            "weights and Adam's state, plus the gradients of the weights, which are made during the step.")
    # END SOLUTION

try:
    GAP = gap_sentences(slope, per_box_budget)
except NotImplementedError:
    GAP = "not written yet"
print(GAP)
U.save_log("lab2_2_budget", {"static_budget": static, "static_measured": measured_static,
                             "saved_per_box_budget": per_box_budget, "saved_per_box_autograd": seen,
                             "peaks": budget_rows, "slope_bytes_per_box": slope, "intercept_bytes": intercept,
                             "gap_explained": GAP})

# %% [markdown]
# ## ✱ Stretch · The optimiser's share
#
# Measure the peak at batch 64 with `torch.optim.SGD(lr=...)`, with `SGD(momentum=0.9)` and with
# Adam. Predict the difference first: zero, one and two extra numbers per parameter.
#
# ## Check yourself
#
# 1. Which term grows with the batch, and which do not?
#    <details><summary>Answer</summary>Saved activations (and the gradients of activations during the backward pass) grow with the batch. Weights, their gradients and the optimiser's state do not.</details>
# 2. Why does max-pooling cost more memory than its output alone?
#    <details><summary>Answer</summary>It also keeps the position of each maximum, as an 8-byte integer, so that the backward pass knows where to send each gradient.</details>
# 3. Your peak at batch 128 is about twice the peak at batch 64 minus a constant. What is the constant?
#    <details><summary>Answer</summary>The terms that do not depend on the batch: weights, Adam's state and the weight gradients made during the step.</details>
#
# ## Carry forward
#
# Lab 2.3 starts from a budget table like yours for a wider box reader that does not fit its limit.
