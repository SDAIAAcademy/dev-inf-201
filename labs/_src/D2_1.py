# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 2.1 · Eager overhead and a captured graph
#
# Day 2 · Session 1 (Eager execution, graph capture and compilation) · 40 min · an addition to
# the entry's lab lines · **AI-tutor**: an assistant may explain an error or an idea; it does not
# write your code.
#
# In eager mode every operator call goes through Python and the framework's dispatcher before any
# arithmetic starts. You measure that fixed cost, remove most of it for many small calls by
# batching them, capture the box reader as a graph, and time a compiled version: the first call
# and the steady state.
#
# **Tasks**
# - [ ] 1 · Time one operator at twelve sizes and find the overhead floor (8 min)
# - [ ] 2 · Batch many small calls into one (7 min)
# - [ ] 3 · Capture the box reader as a graph and list its operators (8 min)
# - [ ] 4 · Compile, then time the first call and the steady state (10 min)
# - [ ] 5 · Name the regime of each measurement (7 min)
# - [ ] ✱ Stretch · Count the graph breaks when a Python condition depends on a tensor value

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
import mlsys_lab as U

print(U.machine())
model = U.baseline().eval()  # the reference box reader, trained once and cached

# %% [markdown]
# ## 1 · The overhead floor
#
# `torch.add` on two vectors of n numbers reads 8n bytes and writes 4n. Below some size the time
# does not depend on n at all: that flat part is the fixed cost of one eager call.
# ✏️ **Exercise** · From the measured rows, return the floor (median of the three smallest sizes,
# in microseconds) and the first size whose time is more than twice the floor.

# %%
SIZES = [4**k for k in range(U.pick(12, 10))]
rows = []
for n in SIZES:
    a, b = torch.randn(n), torch.randn(n)
    s = U.stats(U.timeit(lambda: torch.add(a, b), warmup=10, reps=U.pick(100, 30)))
    rows.append({"n": n, "us": s["median_ms"] * 1e3, "p90_us": s["p90_ms"] * 1e3})

def overhead_floor(rows):
    # BEGIN SOLUTION
    import statistics
    floor = statistics.median(r["us"] for r in rows[:3])
    cross = next((r["n"] for r in rows if r["us"] > 2 * floor), None)
    return floor, cross
    # END SOLUTION

# %%
try:
    floor_us, cross_n = overhead_floor(rows)
except NotImplementedError:
    U.used_fallback("overhead_floor")
    floor_us = sorted(r["us"] for r in rows[:3])[1]
    cross_n = next((r["n"] for r in rows if r["us"] > 2 * floor_us), None)
U.table(rows)
print(f"overhead floor: {U.r(floor_us, 3)} us per call; time doubles from n = {cross_n}")
assert 0.2 < floor_us < 200, "an eager call costs microseconds"

# %% [markdown]
# ## 2 · Batch many small calls into one
#
# The contractor's first code multiplied 512 small 8 x 8 blocks one by one. ✏️ **Exercise** ·
# Return the same 512 products with one call.

# %%
torch.manual_seed(U.SEED)
As, Bs = torch.randn(512, 8, 8), torch.randn(512, 8, 8)

def one_by_one(As, Bs):
    return torch.stack([A @ B for A, B in zip(As, Bs)])

def batched(As, Bs):
    # BEGIN SOLUTION
    return torch.bmm(As, Bs)
    # END SOLUTION

# %%
try:
    out = batched(As, Bs)
    fn = batched
except NotImplementedError:
    U.used_fallback("batched")
    fn = lambda A, B: torch.bmm(A, B)
    out = fn(As, Bs)
assert torch.allclose(out, one_by_one(As, Bs), atol=1e-5)
t_loop = U.stats(U.timeit(lambda: one_by_one(As, Bs), 2, U.pick(20, 5)))
t_batch = U.stats(U.timeit(lambda: fn(As, Bs), 2, U.pick(20, 5)))
U.table([{"way": "one by one", **t_loop}, {"way": "one batched call", **t_batch}], ["way", "median_ms", "p90_ms"])
print(f"speed-up: {U.r(t_loop['median_ms'] / t_batch['median_ms'], 3)} x; 512 calls x {U.r(floor_us, 3)} us = "
      f"{U.r(512 * floor_us / 1e3, 3)} ms of overhead alone")

# %% [markdown]
# ## 3 · Capture the box reader as a graph
#
# `torch.export` runs the model once with a sample input and records every operator it calls as a
# graph, with no Python left in between. ✏️ **Exercise** · Return the operator names of the graph
# in order (the target of every `call_function` node, as a string).

# %%
sample = torch.randn(1, 1, U.SIZE, U.SIZE)
exported = torch.export.export(model, (sample,))

def graph_ops(exported):
    # BEGIN SOLUTION
    return [str(n.target) for n in exported.graph.nodes if n.op == "call_function"]
    # END SOLUTION

# %%
try:
    ops = graph_ops(exported)
except NotImplementedError:
    U.used_fallback("graph_ops")
    ops = [str(n.target) for n in exported.graph.nodes if n.op == "call_function"]
print(len(ops), "operators:", ", ".join(o.replace("aten.", "").split(".")[0] for o in ops))
assert sum("conv2d" in o for o in ops) == 3

# %% [markdown]
# ## 4 · Compile: the first call and the steady state
#
# A compiler turns the captured graph into fused kernels. The first call pays for capture and
# compilation; later calls may be faster. The default backend needs a C++ compiler. Where there is
# none (a Windows laptop without build tools, for example), the lab uses the `aot_eager` backend,
# which captures the graph and runs it eagerly: it shows the first-call cost but fuses nothing.
# ✏️ **Exercise** · Return the first-call time in seconds and the steady-state statistics.

# %%
CC = U.compiler()
BACKEND = "inductor" if CC else "aot_eager"
print("C++ compiler:", CC or "none found", "· compile backend:", BACKEND)
torch._dynamo.reset()
compiled = torch.compile(model, backend=BACKEND)

def first_and_steady(fn, x, reps):
    # BEGIN SOLUTION
    t = time.perf_counter()
    with torch.no_grad():
        fn(x)
    first = time.perf_counter() - t
    with torch.no_grad():
        steady = U.stats(U.timeit(lambda: fn(x), warmup=3, reps=reps))
    return first, steady
    # END SOLUTION

# %%
results = []
for batch in (1, 64):
    x = torch.randn(batch, 1, U.SIZE, U.SIZE)
    torch._dynamo.reset()
    compiled = torch.compile(model, backend=BACKEND)
    try:
        first_s, steady = first_and_steady(compiled, x, U.pick(50, 10))
    except NotImplementedError:
        U.used_fallback("first_and_steady")
        t = time.perf_counter()
        with torch.no_grad():
            compiled(x)
        first_s = time.perf_counter() - t
        with torch.no_grad():
            steady = U.stats(U.timeit(lambda: compiled(x), 3, U.pick(50, 10)))
    with torch.no_grad():
        eager = U.stats(U.timeit(lambda: model(x), 3, U.pick(50, 10)))
    results.append({"batch": batch, "first_call_s": first_s, "compiled_median_ms": steady["median_ms"],
                    "eager_median_ms": eager["median_ms"], "compiled_over_eager": steady["median_ms"] / eager["median_ms"]})
U.table(results)

# %% [markdown]
# ## 5 · Name the regime
#
# For each size in task 1, the achieved bandwidth is 12n bytes divided by the time. ✏️
# **Exercise** · Return `"overhead"` while the time is under twice the floor, otherwise
# `"memory traffic"` (an addition does one operation per 12 bytes: it is never compute-bound).

# %%
def regime(us, floor_us):
    # BEGIN SOLUTION
    return "overhead" if us < 2 * floor_us else "memory traffic"
    # END SOLUTION

# %%
for row in rows:
    try:
        row["regime"] = regime(row["us"], floor_us)
    except NotImplementedError:
        U.used_fallback("regime")
        row["regime"] = "overhead" if row["us"] < 2 * floor_us else "memory traffic"
    row["achieved_GBs"] = 12 * row["n"] / (row["us"] * 1e-6) / 1e9
U.table(rows, ["n", "us", "achieved_GBs", "regime"])
U.save_log("lab2_1_overhead", {"floor_us": floor_us, "doubles_from_n": cross_n, "sizes": rows,
                               "batched_speedup": t_loop["median_ms"] / t_batch["median_ms"],
                               "compile_backend": BACKEND, "compile": results, "graph_ops": len(ops)})

# %% [markdown]
# ## ✱ Stretch · Graph breaks
#
# `torch._dynamo.explain(f)(x)` reports how many graphs and graph breaks a function produces. Write
# a function with `if x.sum() > 0:` inside and count its breaks; then rewrite it with
# `torch.where` and count again.
#
# ## Check yourself
#
# 1. Your batch-1 box reader runs in about 2 ms. Is that time arithmetic or overhead?
#    <details><summary>Answer</summary>Mostly overhead and small kernels: twelve operators at batch 1 do little arithmetic each, so the fixed cost per call and the per-call setup dominate. Batching or a fused graph helps; a faster arithmetic unit does not.</details>
# 2. Why can the first compiled call take seconds?
#    <details><summary>Answer</summary>It captures the graph, optimises it and (with a C++ backend) generates and builds kernels. Later calls reuse the result while the input shapes and types stay the same.</details>
# 3. Why does the `aot_eager` backend not speed anything up?
#    <details><summary>Answer</summary>It captures the graph but runs the same eager kernels: no fusion, no generated code. It is a check that capture works, not an optimisation.</details>
#
# ## Carry forward
#
# The floor you measured is the per-call cost in every estimate that has many small calls: Lab 4.2
# meets it again when a transformer generates one token per call.
