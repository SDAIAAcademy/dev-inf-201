# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 3.2 · Quantise, prune and distil the classifier and plot the Pareto frontier
#
# Day 3 · Session 2 (Pruning and distillation, with the accuracy cost measured) · 45 min · the
# entry's lab line, **graded** · **AI-tutor**: an assistant may explain an error or an idea; it
# does not write your code.
#
# You build four variants of the box reader (8-bit, magnitude-pruned, channel-pruned and a
# distilled half-width student), measure each one's overall and per-digit accuracy, its size and
# its latency, and plot accuracy against size and against latency. The variants that no other
# variant beats on both axes form the Pareto frontier. The run log and the chart you save at the
# end are the graded evidence.
#
# **Tasks**
# - [ ] 1 · Baseline: accuracy, per class, size and latency (6 min)
# - [ ] 2 · 8-bit post-training quantisation with calibration (8 min)
# - [ ] 3 · Prune by magnitude and by channel, then fine-tune (10 min)
# - [ ] 4 · Distil a half-width student (9 min)
# - [ ] 5 · Pareto chart and per-class table (12 min)
# - [ ] ✱ Stretch · Combine channel pruning with 8-bit weights and place the result on the chart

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

import copy
import torch
import torch.nn.functional as F
import mlsys_lab as U

print(U.machine())
torch.set_num_threads(min(4, torch.get_num_threads()))  # a fixed thread count makes latencies comparable
boxes = U.load_boxes()
Xtr, ytr, Xte, yte = boxes["Xtrain"], boxes["ytrain"], boxes["Xtest"], boxes["ytest"]
teacher = U.baseline().eval()
EPOCHS = U.pick(12, 4)
variants = []  # one row per variant: the evidence of this lab

# %% [markdown]
# ## 1 · Measure a variant
#
# ✏️ **Exercise** · Return one row for a model: overall accuracy, per-digit accuracy, the size in
# KB that you are given, the median latency of one box (batch 1) and the time per box in a batch
# of 64, both in milliseconds. Use `U.evaluate` and `U.timeit`, and run without gradients.

# %%
X1, X64 = Xte[:1].clone(), Xte[:64].clone()

def measure(name, model, size_bytes):
    model.eval()
    # BEGIN SOLUTION
    ev = U.evaluate(model, Xte, yte)
    with torch.no_grad():
        t1 = U.stats(U.timeit(lambda: model(X1), warmup=5, reps=U.pick(100, 30)))["median_ms"]
        t64 = U.stats(U.timeit(lambda: model(X64), warmup=3, reps=U.pick(30, 10)))["median_ms"] / 64
    return {"variant": name, "acc": ev["acc"], "per_class": ev["per_class"], "size_KB": size_bytes / 1024,
            "ms_batch1": t1, "ms_per_box_batch64": t64}
    # END SOLUTION

def add(name, model, size_bytes):
    try:
        row = measure(name, model, size_bytes)
    except NotImplementedError:
        if "measure" not in U.FALLBACKS:
            U.used_fallback("measure")
        ev = U.evaluate(model, Xte, yte)
        with torch.no_grad():
            t1 = U.stats(U.timeit(lambda: model(X1), 5, U.pick(100, 30)))["median_ms"]
            t64 = U.stats(U.timeit(lambda: model(X64), 3, U.pick(30, 10)))["median_ms"] / 64
        row = {"variant": name, "acc": ev["acc"], "per_class": ev["per_class"], "size_KB": size_bytes / 1024,
               "ms_batch1": t1, "ms_per_box_batch64": t64}
    variants.append(row)
    U.table([{k: v for k, v in row.items() if k != "per_class"}])

add("V0 reference, float32", teacher, U.state_bytes(teacher))

# %% [markdown]
# ## 2 · 8-bit post-training quantisation
#
# `U.QuantisedBoxNet` is the course's version of the quantiser you wrote in Lab 3.1: 8-bit weights
# per output channel, 8-bit activations over calibrated ranges, simulated in float32. ✏️ **Exercise**
# · Choose the calibration boxes (from the validation split, never the test split) and the
# method, and return the quantised model.

# %%
def make_int8(model):
    # BEGIN SOLUTION
    return U.QuantisedBoxNet(model, boxes["Xval"][:128], method="percentile", pct=99.9)
    # END SOLUTION

try:
    v1 = make_int8(teacher)
except NotImplementedError:
    U.used_fallback("make_int8")
    v1 = U.QuantisedBoxNet(teacher, boxes["Xval"][:128])
add("V1 8-bit weights and activations", v1, v1.stored_bytes())

# %% [markdown]
# ## 3 · Pruning
#
# **Magnitude pruning** sets the smallest weights to zero, wherever they are. ✏️ **Exercise** ·
# Return a mask (1 keep, 0 remove) for the weight of every layer in `U.LAYERS`, removing the
# `amount` share of all weights with the smallest absolute value (one threshold for the whole
# model).

# %%
def magnitude_masks(model, amount):
    # BEGIN SOLUTION
    allw = torch.cat([getattr(model, k).weight.detach().abs().flatten() for k in U.LAYERS])
    thr = allw.kthvalue(max(1, int(amount * allw.numel()))).values
    return {k: (getattr(model, k).weight.detach().abs() > thr).float() for k in U.LAYERS}
    # END SOLUTION

def finetune(model, masks=None, epochs=2, lr=1e-3):
    """A short fine-tune; with masks, removed weights stay at zero after every step."""
    g = torch.Generator().manual_seed(U.SEED)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(ytr), generator=g)
        for i in range(0, len(perm), 64):
            j = perm[i:i + 64]
            loss = F.cross_entropy(model(Xtr[j]), ytr[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if masks:
                with torch.no_grad():
                    for k, mk in masks.items():
                        getattr(model, k).weight.mul_(mk)
    return model.eval()

AMOUNT = 0.9
v2 = copy.deepcopy(teacher)
try:
    masks = magnitude_masks(v2, AMOUNT)
except NotImplementedError:
    U.used_fallback("magnitude_masks")
    allw = torch.cat([getattr(v2, k).weight.detach().abs().flatten() for k in U.LAYERS])
    thr = allw.kthvalue(int(AMOUNT * allw.numel())).values
    masks = {k: (getattr(v2, k).weight.detach().abs() > thr).float() for k in U.LAYERS}
with torch.no_grad():
    for k, mk in masks.items():
        getattr(v2, k).weight.mul_(mk)
print("pruned, before fine-tuning:", U.evaluate(v2, Xte, yte)["acc"])
finetune(v2, masks)
kept = sum(int(mk.sum()) for mk in masks.values())
total = sum(mk.numel() for mk in masks.values())
biases = sum(getattr(v2, k).bias.numel() for k in U.LAYERS)
sparse_bytes = 4 * kept + total // 8 + 4 * biases  # kept values, a one-bit mask, the biases
add(f"V2 magnitude-pruned {int(AMOUNT * 100)}%", v2, sparse_bytes)

# %% [markdown]
# **Channel pruning** removes whole output channels of each convolution, so the model really gets
# smaller and its kernels do less work. ✏️ **Exercise** · Keep the `keep` share of output
# channels of conv1, conv2 and conv3 with the largest L1 norm, and return a smaller `U.BoxNet`
# with those weights copied in (the next layer keeps only the matching input channels; fc1 keeps
# the matching columns).

# %%
def channel_prune(model, keep):
    # BEGIN SOLUTION
    convs = ("conv1", "conv2", "conv3")
    k = [max(1, int(round(getattr(model, c).out_channels * keep))) for c in convs]
    idx = [getattr(model, c).weight.detach().abs().sum((1, 2, 3)).argsort(descending=True)[:kk].sort().values
           for c, kk in zip(convs, k)]
    small = U.BoxNet(channels=tuple(k))
    q = (U.SIZE // 4) ** 2
    cols = (idx[2].view(-1, 1) * q + torch.arange(q)).flatten()
    with torch.no_grad():
        small.conv1.weight.copy_(model.conv1.weight[idx[0]]); small.conv1.bias.copy_(model.conv1.bias[idx[0]])
        small.conv2.weight.copy_(model.conv2.weight[idx[1]][:, idx[0]]); small.conv2.bias.copy_(model.conv2.bias[idx[1]])
        small.conv3.weight.copy_(model.conv3.weight[idx[2]][:, idx[1]]); small.conv3.bias.copy_(model.conv3.bias[idx[2]])
        small.fc1.weight.copy_(model.fc1.weight[:, cols]); small.fc1.bias.copy_(model.fc1.bias)
        small.fc2.load_state_dict(model.fc2.state_dict())
    return small
    # END SOLUTION

try:
    v3 = channel_prune(teacher, 0.5)
    U.evaluate(v3, Xte[:8], yte[:8])  # it runs
except NotImplementedError:
    U.used_fallback("channel_prune")
    torch.manual_seed(U.SEED)
    v3 = U.BoxNet(0.5)  # the fallback starts from scratch: a fresh half-width model
    finetune(v3, epochs=EPOCHS, lr=3e-3)
print("channel-pruned, before fine-tuning:", U.evaluate(v3, Xte, yte)["acc"])
finetune(v3, epochs=3)
add("V3 channel-pruned to half", v3, U.state_bytes(v3))

# %% [markdown]
# ## 4 · Distillation
#
# A half-width student learns from the teacher's softened outputs as well as from the labels.
# Softmax with a temperature T > 1 spreads the probabilities, so the student also learns which
# wrong digits the teacher found plausible. The teacher's outputs for the training boxes are
# computed once (`TL`). ✏️ **Exercise** · Return the distillation loss for a batch:
# a x T² x KL(teacher soft || student soft) + (1 - a) x cross-entropy with the labels, with T = 2 and
# a = 0.5. `idx` are the positions of the batch in the training split.

# %%
with torch.no_grad():
    TL = teacher(Xtr)

def kd_loss(out, y, idx, T=2.0, a=0.5):
    # BEGIN SOLUTION
    soft = F.kl_div(F.log_softmax(out / T, 1), F.softmax(TL[idx] / T, 1), reduction="batchmean")
    return a * T * T * soft + (1 - a) * F.cross_entropy(out, y)
    # END SOLUTION

# %%
torch.manual_seed(U.SEED)  # the student and its control start from the same weights
student = U.BoxNet(0.5)
try:
    kd_loss(student(Xtr[:4]), ytr[:4], torch.arange(4))
    loss_fn = kd_loss
except NotImplementedError:
    U.used_fallback("kd_loss")
    loss_fn = lambda out, y, idx, T=2.0, a=0.5: a * T * T * F.kl_div(F.log_softmax(out / T, 1), F.softmax(TL[idx] / T, 1), reduction="batchmean") + (1 - a) * F.cross_entropy(out, y)
U.train(student, Xtr, ytr, epochs=EPOCHS, loss_fn=loss_fn)
add("V4 half-width student, distilled", student, U.state_bytes(student))
torch.manual_seed(U.SEED)
alone = U.BoxNet(0.5)
U.train(alone, Xtr, ytr, epochs=EPOCHS)
control = U.evaluate(alone, Xte, yte)
print(f"control: the same student trained alone reaches {control['acc']} (digit 8: {control['per_class'][8]})")

# %% [markdown]
# ## 5 · The Pareto frontier
#
# A variant is on the frontier if no other variant is at least as small (or as fast) **and** at
# least as accurate, and strictly better on one of the two. ✏️ **Exercise** · Return the names of
# the variants on the frontier for a given cost key (`"size_KB"` or `"ms_per_box_batch64"`).

# %%
def pareto(rows, cost):
    # BEGIN SOLUTION
    front = []
    for a in rows:
        beaten = any(b[cost] <= a[cost] and b["acc"] >= a["acc"] and (b[cost] < a[cost] or b["acc"] > a["acc"])
                     for b in rows if b is not a)
        if not beaten:
            front.append(a["variant"])
    return front
    # END SOLUTION

# %%
fronts = {}
for cost in ("size_KB", "ms_per_box_batch64"):
    try:
        fronts[cost] = pareto(variants, cost)
    except NotImplementedError:
        if "pareto" not in U.FALLBACKS:
            U.used_fallback("pareto")
        fronts[cost] = [a["variant"] for a in variants if not any(
            b[cost] <= a[cost] and b["acc"] >= a["acc"] and (b[cost] < a[cost] or b["acc"] > a["acc"]) for b in variants if b is not a)]
print("frontier by size:", fronts["size_KB"])
print("frontier by time per box:", fronts["ms_per_box_batch64"])
U.table([{"variant": v["variant"], **{f"digit_{d}": v["per_class"][d] for d in range(10)}} for v in variants])

plt = U.pyplot()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, cost, label in ((axes[0], "size_KB", "size (KB, log scale)"), (axes[1], "ms_per_box_batch64", "ms per box at batch 64")):
    for v in variants:
        on = v["variant"] in fronts[cost]
        ax.scatter(v[cost], v["acc"], s=60, color="#e4572e" if on else "#1f6f8b")
        ax.annotate(v["variant"].split()[0], (v[cost], v["acc"]), textcoords="offset points", xytext=(5, 4))
    ax.set_xlabel(label); ax.set_ylabel("test accuracy")
axes[0].set_xscale("log")
fig.suptitle("Box reader variants (frontier in orange)")
fig.tight_layout(); fig.savefig(U.WORK / "lab3_2_pareto.png", dpi=120)
U.save_log("lab3_2_pareto", {"variants": variants, "frontier": fronts, "student_alone": control,
                             "test_boxes": len(yte), "test_boxes_per_digit": U.evaluate(teacher, Xte, yte)["n_per_class"]})

# %% [markdown]
# ## ✱ Stretch · Prune, then quantise
#
# Apply `U.QuantisedBoxNet` to your channel-pruned model and add it to the chart. Is it on the
# frontier by size? By time?
#
# ## Check yourself
#
# 1. Magnitude pruning removed most weights. Why did the time per box not fall?
#    <details><summary>Answer</summary>The zeros are still stored and multiplied by dense kernels. Only sparse kernels or hardware that skips zeros turn unstructured sparsity into speed; channel pruning removes work the dense kernels actually do.</details>
# 2. Which digit should you look at first in the per-digit table, and why?
#    <details><summary>Answer</summary>The 8s: the training split keeps only about a third of them and the test set has few, so a compressed model's losses show up there first, in steps of about 2% per box.</details>
# 3. Did distillation beat the same student trained alone? What does that tell you?
#    <details><summary>Answer</summary>Read your control. On this small, easy data the student trained alone is often as good; distillation pays most when the student is much smaller than the teacher or the labels are scarce. Without the control you could not tell.</details>
# 4. V3 and V4 have exactly the same shape. Why can their times differ in your table?
#    <details><summary>Answer</summary>Because the machine was doing other things while you measured. Same shape means the same work; a difference between them is the noise of your measurement, and a frontier drawn from one run can change on the next. Lab 3.4 measures that spread.</details>
#
# ## Carry forward
#
# `artifacts/lab3_2_pareto.json` and `artifacts/lab3_2_pareto.png` are the graded evidence: keep
# them with one sentence naming the variant you would ship to the single-board computer, and why.
