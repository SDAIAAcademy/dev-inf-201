# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "numba>=0.61", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 3.3 · Speed up a matrix multiply by vectorising, tiling and compiling
#
# Day 3 · Session 3 (Vectorisation, tiling and operator fusion) · 40 min · the entry's lab line,
# **graded** · **AI-tutor**: an assistant may explain an error or an idea; it does not write your
# code.
#
# The box reader's fully connected layer is a matrix multiply. You write it five ways, from Python
# loops to a compiled, reordered and tiled kernel, and place each on your own roofline in
# operations per second. Then you fuse the bias and the activation into the multiply and measure
# the memory traffic it saves. The run log you save at the end is the graded evidence.
#
# The compiler is Numba, a just-in-time compiler for Python and NumPy code. Its first call to a
# function compiles it, so every timing here warms up first.
#
# **Tasks**
# - [ ] 1 · The naive loop and its operations per second (6 min)
# - [ ] 2 · Vectorise the inner loop (7 min)
# - [ ] 3 · Compile with a just-in-time compiler and reorder the loops (8 min)
# - [ ] 4 · Tile for the cache and choose the tile size (11 min)
# - [ ] 5 · Fuse bias and activation into one pass (8 min)
# - [ ] ✱ Stretch · Run the tiles in parallel with the compiler's parallel loop and compare with the vendor library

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
from numba import njit
import mlsys_lab as U

print(U.machine())
rng = np.random.default_rng(U.SEED)
NT = U.pick(2048, 768)  # the large size of task 4
AT, BT = rng.random((NT, NT), dtype=np.float32), rng.random((NT, NT), dtype=np.float32)
t_vendor = U.timeit(lambda: AT @ BT, warmup=2, reps=U.pick(7, 3)).min()
PEAK = U.r(2 * NT**3 / t_vendor / 1e9, 3)  # the vendor library's best run: your practical compute roof
BW = U.measure_bandwidth(U.pick(256, 64))  # GB/s: your bandwidth roof
print(f"roofs on this machine: {PEAK} GFLOP/s (vendor matrix multiply, best of the runs), {BW} GB/s")
ladder = []  # one row per version: the evidence of this lab

def record(version, n, seconds):
    gflops = 2 * n**3 / seconds / 1e9
    ladder.append({"version": version, "n": n, "ms": 1e3 * seconds, "GFLOP/s": gflops, "share_of_peak": gflops / PEAK})
    U.table(ladder[-1:])

# %% [markdown]
# ## 1 · The naive loop
#
# ✏️ **Exercise** · Multiply two n x n float32 arrays with three Python loops: for every i and j,
# add up A[i, k] x B[k, j] over k.

# %%
def matmul_loops(A, B):
    n, m, p = A.shape[0], A.shape[1], B.shape[1]
    C = np.zeros((n, p), dtype=np.float32)
    # BEGIN SOLUTION
    for i in range(n):
        for j in range(p):
            s = 0.0
            for k in range(m):
                s += A[i, k] * B[k, j]
            C[i, j] = s
    # END SOLUTION
    return C

# %%
N0 = U.pick(64, 32)
A0, B0 = rng.random((N0, N0), dtype=np.float32), rng.random((N0, N0), dtype=np.float32)
try:
    t = time.perf_counter(); C0 = matmul_loops(A0, B0); secs = time.perf_counter() - t
    assert np.allclose(C0, A0 @ B0, rtol=1e-4)
except NotImplementedError:
    U.used_fallback("matmul_loops")
    secs = np.nan
record("1 Python loops", N0, secs)

# %% [markdown]
# ## 2 · Vectorise the inner loop
#
# The innermost loop is a dot product of a row of A and a column of B. ✏️ **Exercise** · Replace it
# with one NumPy call, keeping the two outer loops.

# %%
def matmul_vec_inner(A, B):
    n, p = A.shape[0], B.shape[1]
    C = np.zeros((n, p), dtype=np.float32)
    # BEGIN SOLUTION
    for i in range(n):
        for j in range(p):
            C[i, j] = A[i, :] @ B[:, j]
    # END SOLUTION
    return C

# %%
try:
    t = time.perf_counter(); C1 = matmul_vec_inner(A0, B0); secs = time.perf_counter() - t
    assert np.allclose(C1, A0 @ B0, rtol=1e-4)
except NotImplementedError:
    U.used_fallback("matmul_vec_inner")
    secs = np.nan
record("2 inner loop vectorised", N0, secs)

# %% [markdown]
# ## 3 · Compile, then reorder
#
# Numba compiles the loops of task 1 to machine code (`ijk` below). In that order the inner loop
# walks down a column of B, a stride of a whole row each step. Swap the two inner loops (`ikj`):
# the inner loop then runs along a row of B and a row of C, one element after the next, which the
# caches and the vector units like. ✏️ **Exercise** · Write the `ikj` version.

# %%
@njit(cache=False)
def matmul_ijk(A, B, C):
    n, m, p = A.shape[0], A.shape[1], B.shape[1]
    for i in range(n):
        for j in range(p):
            s = np.float32(0.0)
            for k in range(m):
                s += A[i, k] * B[k, j]
            C[i, j] = s

@njit(cache=False)
def matmul_ikj(A, B, C):
    n, m, p = A.shape[0], A.shape[1], B.shape[1]
    C[:, :] = 0.0
    # BEGIN SOLUTION
    for i in range(n):
        for k in range(m):
            a = A[i, k]
            for j in range(p):
                C[i, j] += a * B[k, j]
    # END SOLUTION

def time_kernel(kernel, A, B, *extra, reps=None):
    C = np.zeros((A.shape[0], B.shape[1]), dtype=np.float32)
    t = time.perf_counter(); kernel(A, B, C, *extra); first = time.perf_counter() - t  # includes compiling
    s = U.stats(U.timeit(lambda: kernel(A, B, C, *extra), warmup=1, reps=reps or U.pick(7, 3)))
    assert np.allclose(C, A @ B, rtol=1e-3, atol=1e-2), "wrong product"
    return first, s["median_ms"] / 1e3

# %%
N = U.pick(512, 256)
A, B = rng.random((N, N), dtype=np.float32), rng.random((N, N), dtype=np.float32)
first, secs = time_kernel(matmul_ijk, A, B)
print(f"first call of ijk, with compilation: {U.r(first, 3)} s")
record("3a compiled, ijk", N, secs)
try:
    first, secs = time_kernel(matmul_ikj, A, B)
except NotImplementedError:
    U.used_fallback("matmul_ikj")
    secs = np.nan
except AssertionError:
    print("your ikj kernel gives a wrong product")
    secs = np.nan
record("3b compiled, ikj", N, secs)

# %% [markdown]
# ## 4 · Tile for the cache
#
# For large n, a row of B no longer stays in the cache until it is used again. Tiling cuts the
# loops into blocks of T x T so that the blocks of A, B and C in use fit in the cache, and each
# loaded number is reused T times. ✏️ **Exercise** · Write the tiled `ikj` multiply: loop over
# tiles of i, k and j, and inside a tile run the `ikj` loops. Two details decide whether the
# compiler can use the vector units: compute each tile's end once (`min(j0 + T, p)`, which also
# handles the last, partial tile) rather than inside the inner loop, and let the inner loop run over
# row slices (`B[k, j0:j1]` and `C[i, j0:j1]`) from index 0.

# %%
@njit(cache=False)
def matmul_tiled(A, B, C, T):
    n, m, p = A.shape[0], A.shape[1], B.shape[1]
    C[:, :] = 0.0
    # BEGIN SOLUTION
    for i0 in range(0, n, T):
        i1 = min(i0 + T, n)
        for k0 in range(0, m, T):
            k1 = min(k0 + T, m)
            for j0 in range(0, p, T):
                j1 = min(j0 + T, p)
                for i in range(i0, i1):
                    Ci = C[i, j0:j1]
                    for k in range(k0, k1):
                        a = A[i, k]
                        Bk = B[k, j0:j1]
                        for j in range(j1 - j0):
                            Ci[j] += a * Bk[j]
    # END SOLUTION

# %%
try:
    _, secs_ikj = time_kernel(matmul_ikj, AT, BT, reps=U.pick(3, 2))
except (NotImplementedError, AssertionError):
    secs_ikj = np.nan
record("4a compiled, ikj, large", NT, secs_ikj)
tiles = []
try:
    for T in (16, 32, 64, 128, 256):
        _, s_ = time_kernel(matmul_tiled, AT, BT, T, reps=U.pick(3, 2))
        tiles.append({"tile": T, "ms": 1e3 * s_, "GFLOP/s": 2 * NT**3 / s_ / 1e9})
    U.table(tiles)
    best = min(tiles, key=lambda r_: r_["ms"])
    record(f"4b compiled, tiled T={best['tile']}", NT, best["ms"] / 1e3)
except NotImplementedError:
    U.used_fallback("matmul_tiled")
    best = {"tile": None}
record("vendor library (NumPy @), best run", NT, t_vendor)

# %% [markdown]
# ## 5 · Fuse bias and activation
#
# A layer is relu(X W + b). Done as three kernels, the output is written, read and written again,
# read and written again. Fused, each output row gets its bias and ReLU while it is still in the
# cache, and is written once. The shape below is the head of a layer with a large output and a
# short inner dimension, where that traffic matters. ✏️ **Exercise** · Write the fused kernel.

# %%
@njit(cache=False)
def linear_ikj(X, W, Y):
    n, m, p = X.shape[0], X.shape[1], W.shape[1]
    Y[:, :] = 0.0
    for i in range(n):
        for k in range(m):
            a = X[i, k]
            for j in range(p):
                Y[i, j] += a * W[k, j]

@njit(cache=False)
def add_bias(Y, b):
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] += b[j]

@njit(cache=False)
def relu_inplace(Y):
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = max(Y[i, j], np.float32(0.0))

def unfused(X, W, b, Y):
    linear_ikj(X, W, Y); add_bias(Y, b); relu_inplace(Y)

@njit(cache=False)
def linear_relu_fused(X, W, b, Y):
    n, m, p = X.shape[0], X.shape[1], W.shape[1]
    row = np.empty(p, dtype=np.float32)
    # BEGIN SOLUTION
    for i in range(n):
        for j in range(p):
            row[j] = b[j]
        for k in range(m):
            a = X[i, k]
            for j in range(p):
                row[j] += a * W[k, j]
        for j in range(p):
            Y[i, j] = max(row[j], np.float32(0.0))
    # END SOLUTION

# %%
NX, MX, PX = U.pick(4096, 1024), 16, U.pick(1024, 512)
X = rng.random((NX, MX), dtype=np.float32) - 0.5
Wl = rng.random((MX, PX), dtype=np.float32) - 0.5
bl = rng.random(PX, dtype=np.float32) - 0.5
Y = np.empty((NX, PX), dtype=np.float32)
ref = np.maximum(X @ Wl + bl, 0)
t_unfused = U.stats(U.timeit(lambda: unfused(X, Wl, bl, Y), warmup=1, reps=U.pick(9, 3)))["median_ms"]
assert np.allclose(Y, ref, atol=1e-4)
try:
    t_fused = U.stats(U.timeit(lambda: linear_relu_fused(X, Wl, bl, Y), warmup=1, reps=U.pick(9, 3)))["median_ms"]
    assert np.allclose(Y, ref, atol=1e-4), "the fused kernel gives a different result"
except NotImplementedError:
    U.used_fallback("linear_relu_fused")
    t_fused = np.nan
out_bytes = NX * PX * 4
saved = 4 * out_bytes  # bias pass and ReLU pass each read and write the output once more
fusion = {"shape": [NX, MX, PX], "unfused_ms": t_unfused, "fused_ms": t_fused, "output_MB": out_bytes / 1e6,
          "traffic_saved_MB": saved / 1e6, "saved_at_bandwidth_ms": 1e3 * saved / (BW * 1e9)}
U.table([fusion])

# %%
plt = U.pyplot()
fig, ax = plt.subplots(figsize=(7, 3.5))
names = [r_["version"] for r_ in ladder]
ax.barh(names, [r_["GFLOP/s"] for r_ in ladder], color="#1f6f8b")
ax.axvline(PEAK, color="#e4572e", ls="--", label=f"measured compute roof {PEAK} GFLOP/s")
ax.set_xscale("log"); ax.set_xlabel("GFLOP/s (log scale)"); ax.invert_yaxis(); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(U.WORK / "lab3_3_ladder.png", dpi=120)
U.save_log("lab3_3_matmul", {"compute_roof_gflops": PEAK, "bandwidth_gbs": BW, "ladder": ladder,
                             "tiles": tiles, "best_tile": best["tile"], "fusion": fusion})

# %% [markdown]
# ## ✱ Stretch · Parallel tiles
#
# Copy `matmul_tiled`, decorate it with `@njit(parallel=True)`, and replace the outer tile loop's
# `range` with `numba.prange`. Each thread then owns its own rows of C. Compare with the vendor
# library: what is still missing?
#
# ## Check yourself
#
# 1. Why is the `ikj` order faster than `ijk` once compiled?
#    <details><summary>Answer</summary>Its inner loop reads B and writes C one element after the next along a row, so every cache line fetched is used in full and the compiler can use the vector units; `ijk` jumps a whole row of B at each step.</details>
# 2. Why does tiling matter more at a large n than at a small one?
#    <details><summary>Answer</summary>At a small n the whole of B fits in the cache, so it is reused anyway; at a large n it does not, and without tiles each number is fetched from memory many times.</details>
# 3. What is the vendor library doing that your tiled kernel is not?
#    <details><summary>Answer</summary>Several levels of tiling tuned to each cache, explicit vector instructions, packing the tiles into contiguous buffers, and all the processor's cores.</details>
#
# ## Carry forward
#
# `artifacts/lab3_3_matmul.json` and `artifacts/lab3_3_ladder.png` are the graded evidence: keep
# them in your course repository with one sentence per step saying why it got faster, or did not.
