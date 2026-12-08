# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 1.4 · Inside one training step
#
# Day 1 · Session 4 (Tensors, operators and automatic differentiation) · 40 min · an addition to
# the entry's lab lines · **AI-tutor**: an assistant may explain an error or an idea; it does not
# write your code.
#
# A framework turns each call into operators on tensors and records a graph for the backward pass.
# You look at what a tensor is in memory, walk the graph of one loss, count what the backward pass
# costs against the forward pass, list what autograd keeps for it, and write one backward yourself.
#
# **Tasks**
# - [ ] 1 · Views, strides and copies (6 min)
# - [ ] 2 · Walk the graph of one loss (7 min)
# - [ ] 3 · Forward and backward operations per layer (8 min)
# - [ ] 4 · What autograd saves, layer by layer (9 min)
# - [ ] 5 · Write the backward of a linear layer and check it (10 min)
# - [ ] ✱ Stretch · Check your linear backward against finite differences in double precision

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
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
import mlsys_lab as U

print(U.machine())
model = U.BoxNet()
boxes = U.load_boxes()
xb, yb = boxes["Xtrain"][:64].clone(), boxes["ytrain"][:64]  # a copy: a slice would keep the whole split alive

# %% [markdown]
# ## 1 · Views, strides and copies
#
# A tensor is a block of storage plus a shape and strides (how many elements to step for each
# dimension). A transpose is a **view**: same storage, new strides. ✏️ **Exercise** · Return
# `True` when `b` shares storage with `a`.

# %%
a = torch.arange(12.0).reshape(3, 4)
views = {"transpose": a.t(), "slice": a[:, 1:3], "contiguous transpose": a.t().contiguous(), "reshape": a.reshape(4, 3)}

def shares_storage(a, b):
    # BEGIN SOLUTION
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    # END SOLUTION

# %%
rows = []
for k, b in views.items():
    try:
        same = shares_storage(a, b)
    except NotImplementedError:
        U.used_fallback("shares_storage")
        same = a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    rows.append({"tensor": k, "shape": tuple(b.shape), "strides": b.stride(), "contiguous": b.is_contiguous(), "view": same})
U.table(rows)
assert [x["view"] for x in rows] == [True, True, False, True]

# %% [markdown]
# ## 2 · The graph of one loss
#
# Each result remembers the function that made it (`grad_fn`) and, through `next_functions`, the
# functions before it. ✏️ **Exercise** · Walk back from the loss and return the names of every
# node once.

# %%
loss = F.cross_entropy(model(xb), yb)

def graph_nodes(fn):
    # BEGIN SOLUTION
    seen, stack, names = set(), [fn], []
    while stack:
        f = stack.pop()
        if f is None or f in seen:
            continue
        seen.add(f)
        names.append(type(f).__name__)
        stack.extend(nf for nf, _ in f.next_functions)
    return names
    # END SOLUTION

# %%
try:
    nodes = graph_nodes(loss.grad_fn)
except NotImplementedError:
    U.used_fallback("graph_nodes")
    nodes = U.fallback.graph_nodes(loss.grad_fn)
print(len(nodes), "nodes; kinds:", sorted(set(nodes)))
assert "ConvolutionBackward0" in nodes and sum(n == "AccumulateGrad" for n in nodes) == len(list(model.parameters()))

# %% [markdown]
# ## 3 · Forward and backward operations per layer
#
# The counter records operations per module. Count the forward pass and the backward pass
# separately. ✏️ **Exercise** · Return {layer: (forward_flops, backward_flops)} for the five layers.

# %%
LAYERS = ["conv1", "conv2", "conv3", "fc1", "fc2"]

def per_layer_flops(model, xb, yb):
    # BEGIN SOLUTION
    model.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as fwd:  # forward only
        F.cross_entropy(model(xb), yb)
    with FlopCounterMode(display=False) as both:  # forward, then backward
        F.cross_entropy(model(xb), yb).backward()
    f, fb = fwd.get_flop_counts(), both.get_flop_counts()
    total = lambda d, k: sum(d.get(f"BoxNet.{k}", {}).values())
    return {k: (total(f, k), total(fb, k) - total(f, k)) for k in LAYERS}
    # END SOLUTION

# %%
try:
    fl = per_layer_flops(model, xb, yb)
except NotImplementedError:
    U.used_fallback("per_layer_flops")
    fl = U.fallback.per_layer_flops(model, xb, yb, LAYERS)
U.table([{"layer": k, "forward_MFLOP": f / 1e6, "backward_MFLOP": b / 1e6, "ratio": b / f} for k, (f, b) in fl.items()])
tot_f, tot_b = sum(f for f, _ in fl.values()), sum(b for _, b in fl.values())
print(f"backward / forward over the model: {U.r(tot_b / tot_f, 3)}")
assert 1.5 < tot_b / tot_f <= 2.01, "the backward pass does about twice the forward pass's work"

# %% [markdown]
# **Look at** `conv1`: its backward ratio is lower. The first layer needs no gradient for its
# input (the box), so autograd skips that half.
#
# ## 4 · What autograd keeps
#
# `saved_tensors_hooks` sees every tensor autograd saves for the backward pass. ✏️ **Exercise** ·
# Count the bytes saved, without counting the same storage twice (a ReLU's output and the next
# layer's input are one tensor).

# %%
def saved_bytes(model, xb, yb):
    # BEGIN SOLUTION
    seen = {}

    def pack(t):
        st = t.untyped_storage()
        seen[st.data_ptr()] = st.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = F.cross_entropy(model(xb), yb)
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    return sum(n for k, n in seen.items() if k not in params)
    # END SOLUTION

# %%
rows = []
for bs in (16, 32, 64):
    try:
        sb = saved_bytes(model, boxes["Xtrain"][:bs].clone(), boxes["ytrain"][:bs])
    except NotImplementedError:
        U.used_fallback("saved_bytes")
        sb = U.fallback.saved_bytes(model, boxes["Xtrain"][:bs].clone(), boxes["ytrain"][:bs])
    rows.append({"batch": bs, "saved_MiB": sb / 2**20, "per_box_KiB": sb / bs / 2**10})
U.table(rows)
assert abs(rows[2]["saved_MiB"] / rows[0]["saved_MiB"] - 4) < 0.2, "saved activations grow with the batch"

# %% [markdown]
# ## 5 · The backward of a linear layer
#
# For `out = x @ W.T + b` and an incoming gradient `g` (same shape as `out`), write the three
# gradients. ✏️ **Exercise** · Return `(grad_x, grad_W, grad_b)`.

# %%
def linear_backward(x, W, b, g):
    # BEGIN SOLUTION
    return g @ W, g.t() @ x, g.sum(0)
    # END SOLUTION

# %%
torch.manual_seed(U.SEED)
x = torch.randn(8, 5, requires_grad=True)
lin = torch.nn.Linear(5, 3)
g = torch.randn(8, 3)
lin(x).backward(g)
try:
    gx, gW, gb = linear_backward(x.detach(), lin.weight.detach(), lin.bias.detach(), g)
except NotImplementedError:
    U.used_fallback("linear_backward")
    gx, gW, gb = g @ lin.weight.detach(), g.t() @ x.detach(), g.sum(0)
ok = all(torch.allclose(m, a_, atol=1e-5) for m, a_ in ((gx, x.grad), (gW, lin.weight.grad), (gb, lin.bias.grad)))
print("matches autograd:", ok)
assert ok
U.save_log("lab1_4_graph", {"nodes": len(nodes), "backward_over_forward": tot_b / tot_f, "saved": rows})

# %% [markdown]
# ## Check yourself
#
# 1. Why does the backward pass of a layer cost about twice its forward pass?
#    <details><summary>Answer</summary>It computes two products of the same size as the forward one: the gradient for the input and the gradient for the weights.</details>
# 2. What decides how much memory autograd keeps between forward and backward?
#    <details><summary>Answer</summary>The tensors each operator needs for its gradient (inputs or outputs), so the batch size times the activation size per box, summed over layers.</details>
# 3. A transpose is free; `.contiguous()` after it is not. Why?
#    <details><summary>Answer</summary>The transpose only changes strides; `.contiguous()` copies the data into a new storage in the new order.</details>
#
# ## Carry forward
#
# Saved activations per box are the term Lab 2.2 budgets and Lab 2.3 cuts.
