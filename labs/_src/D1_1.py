# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 1.1 · Place the box reader on five targets
#
# Day 1 · Session 1 (Deployment paradigms from data centre to microcontroller) · 40 min ·
# an addition to the entry's lab lines · **AI-tutor**: an assistant may explain an error or an
# idea; it does not write your code.
#
# The field survey contractor reads every handwritten digit box of its tally sheets with a small
# classifier, the box reader. Before anyone asks "how fast", you ask "where can it run at all":
# you count what the model holds and what one box costs, check it against five coded targets, and
# then measure it on your own laptop.
#
# **Tasks**
# - [ ] 1 · Count parameters and bytes at three number formats (6 min)
# - [ ] 2 · Count the operations of one box with the framework's counter (7 min)
# - [ ] 3 · Check memory fit on the five targets (8 min)
# - [ ] 4 · Bound the time per box on each target (10 min)
# - [ ] 5 · Measure on this laptop and compare with the bound (9 min)
# - [ ] ✱ Stretch · Repeat the five-target table for the wide box reader and name the first target it no longer fits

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

import torch
import mlsys_lab as U

print(U.machine())
model = U.baseline()          # the supplied reference state: trained with a fixed seed, then cached
boxes = U.load_boxes()
print("box crop:", tuple(boxes["Xtest"].shape[1:]), "· held-out boxes:", len(boxes["ytest"]))

# %% [markdown]
# The five targets, with round figures that stand for a class of device, not for any product.
# `peak` is float32 GFLOP/s, `bw` is memory bandwidth in GB/s, `mem` is the memory free for the
# model in MiB, `watts` is a typical draw under load.

# %%
U.table([{"code": k, **v} for k, v in U.TARGETS.items()])

# %% [markdown]
# ## 1 · Parameters and bytes
#
# ✏️ **Exercise** · Return the bytes the model's weights take when every parameter is stored in
# `bytes_per_param` bytes (4 for float32, 2 for float16 or bfloat16, 1 for 8-bit integers).

# %%
def weight_bytes(model, bytes_per_param):
    # BEGIN SOLUTION
    return sum(p.numel() for p in model.parameters()) * bytes_per_param
    # END SOLUTION

# %%
try:
    wb = {name: weight_bytes(model, b) for name, b in (("float32", 4), ("bfloat16", 2), ("int8", 1))}
except NotImplementedError:
    U.used_fallback("weight_bytes")
    wb = {name: U.n_params(model) * b for name, b in (("float32", 4), ("bfloat16", 2), ("int8", 1))}
assert wb["float32"] == 4 * U.n_params(model), "four bytes for every parameter in float32"
print("parameters:", U.n_params(model))
print({k: f"{U.r(v / 2**20)} MiB" for k, v in wb.items()})

# %% [markdown]
# ## 2 · Operations per box
#
# The framework can count the floating-point operations of a call (a multiply and an add count
# as two). ✏️ **Exercise** · Return the operations of reading **one** box.

# %%
x1 = boxes["Xtest"][:1]

def flops_per_box(model, x1):
    # BEGIN SOLUTION
    with torch.no_grad():
        return U.count_flops(lambda: model(x1))
    # END SOLUTION

# %%
try:
    fpb = flops_per_box(model, x1)
except NotImplementedError:
    U.used_fallback("flops_per_box")
    with torch.no_grad():
        fpb = U.count_flops(lambda: model(x1))
assert fpb > 1e6, "a box should cost millions of operations, not thousands"
print(f"one box: {U.r(fpb / 1e6)} MFLOP")

# %% [markdown]
# ## 3 · Does it fit?
#
# At batch 1 the largest moment is when one layer's input and output both exist. The cell below
# measures every layer's activation size with forward hooks. ✏️ **Exercise** · Write `fits`: a
# target holds the model when float32 weights plus the largest input-and-output pair fit in `mem`.

# %%
acts = []
hooks = [m.register_forward_hook(lambda m, i, o: acts.append((i[0].numel() + o.numel()) * 4))
         for m in (model.conv1, model.conv2, model.conv3, model.fc1, model.fc2)]
with torch.no_grad():
    model(x1)
for h in hooks:
    h.remove()
act_peak = max(acts)
print(f"largest input-and-output pair: {U.r(act_peak / 2**20)} MiB")

def fits(target, weight_bytes_, act_bytes):
    # BEGIN SOLUTION
    return (weight_bytes_ + act_bytes) / 2**20 <= target["mem"]
    # END SOLUTION

# %%
try:
    fit = {k: fits(t, wb["float32"], act_peak) for k, t in U.TARGETS.items()}
except NotImplementedError:
    U.used_fallback("fits")
    fit = {k: (wb["float32"] + act_peak) / 2**20 <= t["mem"] for k, t in U.TARGETS.items()}
assert fit["LP-1"] and not fit["MC-1"], "the laptop holds it; 256 KiB of microcontroller memory does not"
print(fit)

# %% [markdown]
# ## 4 · A lower bound on the time per box
#
# No target can read a box faster than its compute allows (operations / peak) or faster than it
# can stream the weights once (bytes / bandwidth). ✏️ **Exercise** · Return the larger of the two,
# in milliseconds, for a target.

# %%
def bound_ms(target, flops, bytes_moved):
    # BEGIN SOLUTION
    t_compute = flops / (target["peak"] * 1e9)
    t_memory = bytes_moved / (target["bw"] * 1e9)
    return 1e3 * max(t_compute, t_memory)
    # END SOLUTION

# %%
rows = []
for k, t in U.TARGETS.items():
    try:
        b = bound_ms(t, fpb, wb["float32"])
    except NotImplementedError:
        U.used_fallback("bound_ms")
        b = 1e3 * max(fpb / (t["peak"] * 1e9), wb["float32"] / (t["bw"] * 1e9))
    rows.append({"target": k, "fits": fit[k], "bound_ms": b, "boxes_per_s_at_bound": 1e3 / b})
U.table(rows)
assert rows[0]["bound_ms"] < rows[2]["bound_ms"] < rows[3]["bound_ms"], "faster targets give smaller bounds"

# %% [markdown]
# ## 5 · Measure it here
#
# Time one box at a time, after a warm-up, and compare the median with the LP-1 bound. The
# measurement is of **this** machine, which is not LP-1: the ratio tells you how far from any
# roof a batch of one runs.

# %%
torch.set_num_threads(max(1, torch.get_num_threads()))
with torch.inference_mode():
    t = U.timeit(lambda: model(x1), warmup=10, reps=U.pick(200, 50))
s = U.stats(t)
lp = next(x for x in rows if x["target"] == "LP-1")["bound_ms"]
print(s)
print(f"measured median / LP-1 bound = {U.r(s['median_ms'] / lp, 3)}")
U.save_log("lab1_1_targets", {"flops_per_box_M": fpb / 1e6, "weights_MiB": wb["float32"] / 2**20,
                              "bounds": rows, "measured": s})

# %% [markdown]
# **Look at** the ratio. A bound computed from peaks is a floor. At batch 1 a small model spends
# most of its time in the framework's fixed cost per operator, which no peak figure includes. You
# meet that cost again on Day 2.
#
# ## Check yourself
#
# 1. Which target fails on memory, and by how much?
#    <details><summary>Answer</summary>MC-1: about a megabyte of float32 weights against 256 KiB. Even 8-bit weights do not fit.</details>
# 2. On SB-1, which bound is larger at batch 1, compute or weight streaming?
#    <details><summary>Answer</summary>Read your table: compare operations / peak with bytes / bandwidth for SB-1. The larger one is the bound.</details>
# 3. Why is the measured time on your laptop far above the LP-1 bound?
#    <details><summary>Answer</summary>The bound assumes every operation runs at peak. A batch of one has little work per operator call, so fixed costs (dispatch, memory allocation, thread start-up) dominate.</details>
#
# ## Carry forward
#
# Your numbers are in `artifacts/lab1_1_targets.json`. Lab 1.2 replaces the round LP-1 figures
# with roofs measured on your own machine.
