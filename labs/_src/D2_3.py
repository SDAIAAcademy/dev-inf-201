# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 2.3 · Fit a training run into a fixed memory limit
#
# Day 2 · Session 3 (Mixed precision and activation checkpointing) · 45 min · the entry's lab
# line, **graded** · **AI-off for task 2** (your budget table is your own), then **AI-tutor**.
#
# The contractor wants a wider box reader (width 2: twice the channels) trained at batch 256 on a
# device with a fixed memory limit. It does not fit. You read the out-of-memory report, budget the
# step, apply mixed precision and activation checkpointing, measure what each costs in time and
# loss, and train under the limit. The run log you save at the end is the graded evidence, with
# your budget table.
#
# The limit is enforced by the course's memory meter on the processor (`U.MemoryMeter(limit_mib)`):
# it raises an out-of-memory error the moment live tensors pass the limit, as a device would. The
# lab runs on the processor on purpose, so the numbers are the same on every laptop and on Colab;
# only the times depend on the machine.
#
# **Tasks**
# - [ ] 1 · Run the target configuration and read the out-of-memory report (5 min)
# - [ ] 2 · Budget table: which term to cut, AI-off: first attempt (8 min)
# - [ ] 3 · Mixed precision: measure peak, time and loss (10 min)
# - [ ] 4 · Checkpoint the convolution blocks and measure again (10 min)
# - [ ] 5 · Train under the limit and save the run log (12 min)
# - [ ] ✱ Stretch · Keep an effective batch of 256 with gradient accumulation at batch 64 and compare the peak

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
from torch.utils.checkpoint import checkpoint
import mlsys_lab as U

print(U.machine())
WIDTH, BATCH = 2.0, 256
LIMIT_MIB = U.pick(140, 36)  # the device's memory limit for this lab (quick mode uses smaller boxes)
boxes = U.load_boxes()
xb, yb = boxes["Xtrain"][:BATCH].clone(), boxes["ytrain"][:BATCH]

def fresh():
    """The wide box reader and its optimiser, always from the same starting weights."""
    torch.manual_seed(U.SEED)
    m = U.BoxNet(WIDTH)
    o = torch.optim.Adam(m.parameters(), lr=1e-3)
    F.cross_entropy(m(xb[:4]), yb[:4]).backward()
    o.step()  # Adam's state exists from here on
    o.zero_grad(set_to_none=True)
    return m, o

model, opt = fresh()
STATIC = U.state_bytes(model) + U.optimizer_bytes(opt)
print(f"wide box reader: {U.n_params(model):,} parameters · batch {BATCH} · limit {LIMIT_MIB} MiB")

# %% [markdown]
# ## 1 · The target configuration
#
# Run one plain float32 training step under the limit and read the report.

# %%
def plain_forward(m, x):
    return m(x)

def one_step(m, o, forward, amp=False, limit=None):
    """One training step under the meter; returns (meter, loss, seconds)."""
    o.zero_grad(set_to_none=True)
    t = time.perf_counter()
    with U.MemoryMeter(limit_mib=limit, static_bytes=STATIC) as meter:
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            out = forward(m, xb)
        loss = F.cross_entropy(out.float(), yb)
        loss.backward()
        o.step()
    o.zero_grad(set_to_none=True)
    return meter, float(loss.detach()), time.perf_counter() - t

try:
    one_step(model, opt, plain_forward, limit=LIMIT_MIB)
    print("it fits?")
except U.MemoryLimitError as e:
    print("MemoryLimitError:", e)

# %% [markdown]
# ## 2 · The budget table (AI-off)
#
# Use what you wrote in Lab 2.2. ✏️ **Exercise** · Return one row per term (`weights`,
# `gradients`, `optimiser`, `activations`) with its MiB, for the wide box reader at batch 256
# in float32, and the name of the term to cut.

# %%
def budget_table(m, batch):
    # BEGIN SOLUTION
    P = U.n_params(m)
    c1, c2, c3 = m.conv1.out_channels, m.conv2.out_channels, m.conv3.out_channels
    s, h, q = U.SIZE**2, (U.SIZE // 2) ** 2, (U.SIZE // 4) ** 2
    acts = batch * (4 * (s + c1 * s + c2 * s + c2 * h + c3 * h + c3 * q + 74) + 8 * (c2 * h + c3 * q))
    terms = {"weights": 4 * P, "gradients": 4 * P, "optimiser": 8 * P, "activations": acts}
    rows = [{"term": k, "MiB": v / 2**20} for k, v in terms.items()]
    return rows, max(terms, key=terms.get)
    # END SOLUTION

# %%
try:
    table, cut = budget_table(model, BATCH)
except NotImplementedError:
    U.used_fallback("budget_table")
    b = U.fallback.budget(model, BATCH)
    table, cut = [{"term": k, "MiB": v / 2**20} for k, v in b.items()], max(b, key=b.get)
U.table(table)
print("term to cut:", cut, "· budget total", U.r(sum(r_["MiB"] for r_ in table), 4), "MiB against a limit of", LIMIT_MIB)

# %% [markdown]
# ## 3 · Mixed precision
#
# `torch.autocast` runs the convolutions and linear layers in bfloat16 on the processor (float16
# or bfloat16 on a GPU), so the activations they produce and save take two bytes instead of four.
# The weights stay in float32. `one_step(..., amp=True)` already does this; your task is to
# measure it. ✏️ **Exercise** · Return a row with the peak (MiB), the step time (s) and the loss,
# for a given forward function and precision, starting from the same weights each time.

# %%
def measure(name, forward, amp):
    # BEGIN SOLUTION
    m, o = fresh()
    meter, loss, secs = one_step(m, o, forward, amp=amp)
    return {"config": name, "peak_MiB": meter.peak_mib, "step_s": secs, "loss": loss}
    # END SOLUTION

def safe_measure(name, forward, amp):
    try:
        return measure(name, forward, amp)
    except NotImplementedError:
        U.used_fallback("measure")
        m, o = fresh()
        meter, loss, secs = one_step(m, o, forward, amp=amp)
        return {"config": name, "peak_MiB": meter.peak_mib, "step_s": secs, "loss": loss}

# %%
rows = [safe_measure("float32", plain_forward, False), safe_measure("bfloat16 autocast", plain_forward, True)]
U.table(rows)

# %% [markdown]
# ## 4 · Activation checkpointing
#
# A checkpointed segment keeps only its input; the backward pass runs the segment again to get
# what it needs. One big segment barely helps here: rebuilding it during the backward pass brings
# all its activations back at once. Cut finer. ✏️ **Exercise** · Write the forward pass with
# three checkpointed segments: conv1 and its ReLU; conv2, its ReLU and the pool; conv3, its ReLU
# and the pool. The head runs normally. Use `checkpoint(fn, *args, use_reentrant=False)`.

# %%
def head(m, h):
    return m.fc2(F.relu(m.fc1(torch.flatten(h, 1))))

def forward_ckpt(m, x):
    # BEGIN SOLUTION
    h = checkpoint(lambda t: F.relu(m.conv1(t)), x, use_reentrant=False)
    h = checkpoint(lambda t: F.max_pool2d(F.relu(m.conv2(t)), 2), h, use_reentrant=False)
    h = checkpoint(lambda t: F.max_pool2d(F.relu(m.conv3(t)), 2), h, use_reentrant=False)
    return head(m, h)
    # END SOLUTION

def ckpt_forward(m, x):
    try:
        return forward_ckpt(m, x)
    except NotImplementedError:
        if "forward_ckpt" not in U.FALLBACKS:
            U.used_fallback("forward_ckpt")
        h = x
        for seg in (lambda t: F.relu(m.conv1(t)), lambda t: F.max_pool2d(F.relu(m.conv2(t)), 2),
                    lambda t: F.max_pool2d(F.relu(m.conv3(t)), 2)):
            h = checkpoint(seg, h, use_reentrant=False)
        return head(m, h)

# %%
m0, _ = fresh()
with torch.no_grad():
    assert torch.allclose(ckpt_forward(m0, xb[:8]), m0(xb[:8]), atol=1e-5), "same result as the plain forward"
rows += [safe_measure("checkpointed", ckpt_forward, False), safe_measure("bfloat16 + checkpointed", ckpt_forward, True)]
for row in rows:
    row["fits"] = row["peak_MiB"] <= LIMIT_MIB
U.table(rows)

# %% [markdown]
# ## 5 · Train under the limit
#
# Choose the configuration that fits, train for a few steps under the limit, and save the run log.
# A step that passes the limit stops the run with an out-of-memory error, so a finished log is the
# proof. ✏️ **Exercise** · Return the name of the configuration you choose from your table.

# %%
def choose(rows):
    # BEGIN SOLUTION
    return "bfloat16 + checkpointed"  # the only one under the limit here
    # END SOLUTION

# %%
try:
    CHOICE = choose(rows)
except NotImplementedError:
    U.used_fallback("choose")
    CHOICE = min((r_ for r_ in rows if r_["fits"]), key=lambda r_: r_["step_s"])["config"]
setup = {"float32": (plain_forward, False), "bfloat16 autocast": (plain_forward, True),
         "checkpointed": (ckpt_forward, False), "bfloat16 + checkpointed": (ckpt_forward, True)}[CHOICE]
model, opt = fresh()
g = torch.Generator().manual_seed(U.SEED)
log = []
for step in range(U.pick(6, 3)):
    j = torch.randperm(len(boxes["ytrain"]), generator=g)[:BATCH]
    xb, yb = boxes["Xtrain"][j].clone(), boxes["ytrain"][j]
    meter, loss, secs = one_step(model, opt, setup[0], amp=setup[1], limit=LIMIT_MIB)
    log.append({"step": step + 1, "peak_MiB": meter.peak_mib, "loss": loss, "step_s": secs})
    print({k: U.r(v) for k, v in log[-1].items()})
acc = U.evaluate(model, boxes["Xval"], boxes["yval"])["acc"]
run_log = {"model": f"box reader, width {WIDTH}", "batch": BATCH, "limit_MiB": LIMIT_MIB, "budget": table,
           "configurations": rows, "choice": CHOICE, "steps": log,
           "max_peak_MiB": max(s["peak_MiB"] for s in log), "val_acc_after_steps": acc}
U.save_log("lab2_3_run_log", run_log)
assert run_log["max_peak_MiB"] <= LIMIT_MIB

# %% [markdown]
# ## ✱ Stretch · Gradient accumulation
#
# Keep the effective batch at 256 with four micro-batches of 64: call `backward()` on each
# micro-batch's loss divided by four, and `opt.step()` once. Measure the peak in float32 and
# compare it with your choice. What does it cost, and what does it not change?
#
# ## Check yourself
#
# 1. Why does checkpointing the whole feature extractor as one segment barely lower the peak?
#    <details><summary>Answer</summary>During the backward pass the segment is run again in full, so all its activations exist at once again, plus their gradients: the peak moves but hardly falls. Finer segments rebuild one layer at a time.</details>
# 2. Mixed precision lowered the peak. What did it cost on your machine, and would it cost the same on a GPU?
#    <details><summary>Answer</summary>Read your table. A processor without fast bfloat16 kernels runs the step much slower; a GPU with half-precision units usually runs it faster. The price depends on the target.</details>
# 3. What does a finished run log prove, and what does it not?
#    <details><summary>Answer</summary>It proves every step stayed under the limit for this model, batch and configuration. It does not prove the final accuracy is the same as in float32: a few steps say nothing about convergence.</details>
#
# ## Carry forward
#
# `artifacts/lab2_3_run_log.json` and your budget table are the graded evidence: keep them in
# your course repository with a sentence on the price of your choice.
