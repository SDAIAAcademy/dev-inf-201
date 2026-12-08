# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 3.1 · Quantise by hand
#
# Day 3 · Session 1 (Numerical formats and post-training quantisation with calibration) · 40 min ·
# an addition to the entry's lab lines · **AI-tutor**: an assistant may explain an error or an
# idea; it does not write your code.
#
# Quantisation stores numbers in fewer bits: an integer and a scale. You round one tensor to four
# formats, quantise the box reader's weights with one scale per tensor and one per output channel,
# calibrate the ranges of its activations two ways, and measure what the quantised box reader gets
# right, overall and digit by digit.
#
# The quantisation here is **simulated**: the integers are turned back into float32 before the
# arithmetic, so you see exactly the accuracy an 8-bit model would have, but not its speed. Speed
# needs integer kernels on the target (Day 3, session 2 and DEV-INF-303).
#
# **Tasks**
# - [ ] 1 · Round one tensor to four formats and read the error (7 min)
# - [ ] 2 · Per-tensor against per-channel 8-bit weights (8 min)
# - [ ] 3 · Calibrate activation ranges: min-max against percentile (9 min)
# - [ ] 4 · Quantise the box reader and measure overall and per-class accuracy (9 min)
# - [ ] 5 · How many calibration boxes are enough (7 min)
# - [ ] ✱ Stretch · Try 4-bit weights and find the layer that loses most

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
import mlsys_lab as U

print(U.machine())
boxes = U.load_boxes()
model = U.baseline().eval()  # the reference box reader
base = U.evaluate(model, boxes["Xtest"], boxes["ytest"])
print("reference accuracy:", base["acc"], "· per digit:", base["per_class"])

# %% [markdown]
# ## 1 · One tensor, four formats
#
# Take the weights of `conv2`. Half-precision formats are a cast. For integers, symmetric
# quantisation uses one scale for the whole tensor: scale = max |x| / (2^(b-1) - 1); store
# round(x / scale), clipped to ±(2^(b-1) - 1); read back integer x scale. ✏️ **Exercise** · Return
# the tensor after a round trip through b-bit integers.

# %%
def fake_quant(x, bits):
    # BEGIN SOLUTION
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().max() / qmax
    return (x / scale).round().clamp(-qmax, qmax) * scale
    # END SOLUTION

# %%
w = model.conv2.weight.detach()

def fq(x, bits):
    try:
        return fake_quant(x, bits)
    except NotImplementedError:
        if "fake_quant" not in U.FALLBACKS:
            U.used_fallback("fake_quant")
        return U.fallback.fake_quant(x, bits)

trips = {"float16": (w.half().float(), 2), "bfloat16": (w.bfloat16().float(), 2), "int8": (fq(w, 8), 1), "int4": (fq(w, 4), 0.5)}
rows = [{"format": k, "bytes_per_number": b, "max_error": float((v - w).abs().max()),
         "error_vs_largest": float((v - w).abs().max() / w.abs().max())} for k, (v, b) in trips.items()]
U.table(rows)

# %% [markdown]
# ## 2 · One scale per tensor, or one per output channel
#
# Output channels of a layer can have very different ranges; one scale for all wastes levels on
# the small ones. ✏️ **Exercise** · Quantise a weight tensor symmetrically with one scale per
# output channel (the first dimension) when `per_channel` is true, else one scale for the tensor.

# %%
def quant_weight(w, bits, per_channel):
    # BEGIN SOLUTION
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        amax = w.abs().reshape(w.shape[0], -1).max(1).values
        scale = (amax / qmax).reshape(-1, *([1] * (w.dim() - 1)))
    else:
        scale = w.abs().max() / qmax
    return (w / scale).round().clamp(-qmax, qmax) * scale
    # END SOLUTION

def qw(w, bits, per_channel):
    try:
        return quant_weight(w, bits, per_channel)
    except NotImplementedError:
        if "quant_weight" not in U.FALLBACKS:
            U.used_fallback("quant_weight")
        return U.fallback.quant_weight(w, bits, per_channel)

# %%
rel = lambda a, b: float((a - b).norm() / b.norm())
rows = []
for name in U.LAYERS:
    wl = getattr(model, name).weight.detach()
    spread = wl.abs().reshape(wl.shape[0], -1).max(1).values
    rows.append({"layer": name, "largest/smallest channel range": float(spread.max() / spread.min()),
                 "error_per_tensor": rel(qw(wl, 8, False), wl), "error_per_channel": rel(qw(wl, 8, True), wl)})
U.table(rows)

# %% [markdown]
# ## 3 · Calibrate the activation ranges
#
# Weights are known in advance; activations depend on the input. Run a few **calibration boxes**
# from the validation split through the model, record the input of every layer, and choose a
# range to keep. Min-max keeps everything, so one extreme value stretches the range; a percentile
# clips the rare extremes. ✏️ **Exercise** · Return (low, high): the minimum and maximum, or the
# `100 - pct` and `pct` percentiles of the values.

# %%
def calib_range(x, method, pct=99.9):
    # BEGIN SOLUTION
    x = x.flatten().float()
    if method == "minmax":
        return float(x.min()), float(x.max())
    if x.numel() > 2_000_000:
        x = x[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(U.SEED))[:2_000_000]]
    return float(torch.quantile(x, (100 - pct) / 100)), float(torch.quantile(x, pct / 100))
    # END SOLUTION

def cr(x, method, pct=99.9):
    try:
        return calib_range(x, method, pct)
    except NotImplementedError:
        if "calib_range" not in U.FALLBACKS:
            U.used_fallback("calib_range")
        return U.fallback.calib_range(x, method, pct)

# %%
CALIB = boxes["Xval"][:128]
acts = U.layer_inputs(model, CALIB)
ranges = {m: {k: cr(v, m) for k, v in acts.items()} for m in ("minmax", "percentile")}
U.table([{"layer": k, "minmax_high": ranges["minmax"][k][1], "percentile_high": ranges["percentile"][k][1],
          "values": acts[k].numel()} for k in U.LAYERS])

# %% [markdown]
# ## 4 · Quantise the box reader
#
# After a ReLU, activations are not symmetric around zero, so they use an **asymmetric** scheme:
# 2^b levels spread over [low, high] (widened to include 0), with a **zero point** so that 0 is
# exact. scale = (high - low) / (2^b - 1); zero = round(-low / scale); q = clip(round(x / scale) +
# zero, 0, 2^b - 1); read back (q - zero) x scale. ✏️ **Exercise** · Write it.

# %%
def quant_act(x, lo, hi, bits=8):
    # BEGIN SOLUTION
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    levels = 2**bits - 1
    scale = (hi - lo) / levels
    zero = round(-lo / scale)
    q = (x / scale + zero).round().clamp(0, levels)
    return (q - zero) * scale
    # END SOLUTION

def qa(x, lo, hi, bits=8):
    try:
        return quant_act(x, lo, hi, bits)
    except NotImplementedError:
        if "quant_act" not in U.FALLBACKS:
            U.used_fallback("quant_act")
        return U.fallback.quant_act(x, lo, hi, bits)

# %%
def quantised(model, rng, bits=8, act_bits=None):
    """Weights per channel, activations over the calibrated ranges; returns a callable model."""
    act_bits = act_bits or bits
    mq = copy.deepcopy(model).eval()
    with torch.no_grad():
        for name in U.LAYERS:
            layer = getattr(mq, name)
            layer.weight.copy_(qw(layer.weight, bits, True))

    class Q(torch.nn.Module):
        def forward(self, x):
            return U.forward_with(mq, x, lambda k, t: qa(t, *rng[k], bits=act_bits))

    return Q()

results = []
for method in ("minmax", "percentile"):
    ev = U.evaluate(quantised(model, ranges[method]), boxes["Xtest"], boxes["ytest"])
    results.append({"variant": f"8-bit, {method}", "acc": ev["acc"], "worst_digit": int(torch.tensor(ev["per_class"]).argmin()),
                    "worst_digit_acc": min(ev["per_class"]), "digit_8": ev["per_class"][8]})
results.insert(0, {"variant": "float32 reference", "acc": base["acc"], "worst_digit": int(torch.tensor(base["per_class"]).argmin()),
                   "worst_digit_acc": min(base["per_class"]), "digit_8": base["per_class"][8]})
U.table(results)

# %% [markdown]
# Read the per-digit columns, not only the overall accuracy: the training split keeps only about a
# third of the 8s, and a change that costs the rare class little in the overall number can cost
# it a lot on its own. Read them with their resolution too: one test box is worth about 0.2% of
# the overall accuracy, but one box of a single digit is worth about 2% of that digit's accuracy.
#
# ## 5 · How many calibration boxes?
#
# The table repeats the calibration with 8-bit activations and with 4-bit activations, where the
# range matters more. ✏️ **Exercise** · Given rows of (boxes, accuracy), return the smallest number
# of calibration boxes whose accuracy is within `tol` of the best row.

# %%
def enough(rows, tol):
    # BEGIN SOLUTION
    best = max(r_["acc"] for r_ in rows)
    return min(r_["boxes"] for r_ in rows if r_["acc"] >= best - tol)
    # END SOLUTION

# %%
POOL = torch.cat([boxes["Xval"], boxes["Xtrain"]])  # never the test boxes
ONE_BOX = 1 / len(boxes["ytest"])  # the accuracy one test box is worth
calib_rows, n_enough = [], {}
for act_bits in (8, 4):
    rows_b = []
    for n in (2, 8, 32, 128, 512):
        a = U.layer_inputs(model, POOL[:n])
        rng = {k: cr(v, "percentile") for k, v in a.items()}
        ev = U.evaluate(quantised(model, rng, act_bits=act_bits), boxes["Xtest"], boxes["ytest"])
        rows_b.append({"activation_bits": act_bits, "boxes": n, "acc": ev["acc"], "digit_8": ev["per_class"][8]})
    try:
        n_enough[act_bits] = enough(rows_b, ONE_BOX)
    except NotImplementedError:
        if "enough" not in U.FALLBACKS:
            U.used_fallback("enough")
        best = max(r_["acc"] for r_ in rows_b)
        n_enough[act_bits] = min(r_["boxes"] for r_ in rows_b if r_["acc"] >= best - ONE_BOX)
    calib_rows += rows_b
U.table(calib_rows)
print(f"one test box is worth {U.r(100 * ONE_BOX, 2)}% of the overall accuracy")
print("calibration boxes within one test box of the best:", n_enough)
U.save_log("lab3_1_quantise", {"formats": rows, "variants": results, "calibration": calib_rows, "enough": n_enough})

# %% [markdown]
# ## ✱ Stretch · 4 bits
#
# Call `quantised(model, ranges["percentile"], bits=4)` and read the per-digit accuracy. Then keep
# 8 bits everywhere except one layer at a time and find the layer that loses most.
#
# ## Check yourself
#
# 1. Why does one scale per output channel lose less than one scale per tensor?
#    <details><summary>Answer</summary>Each channel's own largest value sets its scale, so a channel with small weights still uses all 255 levels instead of a handful.</details>
# 2. Your 8-bit box reader is about as accurate as float32. Is it faster?
#    <details><summary>Answer</summary>Not here: the quantisation is simulated and the arithmetic is still float32. It is four times smaller to store and to move; speed needs integer kernels on the target.</details>
# 3. Why calibrate on validation boxes and not on the test boxes?
#    <details><summary>Answer</summary>Calibration is a choice made from data, like training; tuning it on the test split makes the reported accuracy optimistic.</details>
# 4. Two calibration settings differ by 0.2% overall. Is one better?
#    <details><summary>Answer</summary>Not on this evidence: 0.2% is one test box. A difference smaller than a few boxes is within the noise of the test set; say so in a report instead of ranking the settings.</details>
#
# ## Carry forward
#
# Lab 3.2 uses the course's version of this quantiser (`U.QuantisedBoxNet`) as one of its
# variants, beside pruned and distilled ones.
