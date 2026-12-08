# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11"]
# ///
# %% [markdown]
# # Lab 1.2 · Measure your roofs and place three kernels
#
# Day 1 · Session 2 (Roofline model and arithmetic intensity) · 40 min · an addition to the
# entry's lab lines · **AI-off for task 3** (your first roofline estimate is your own), then
# **AI-tutor**.
#
# A roofline has two roofs: how fast the machine computes and how fast it moves data. You measure
# both on your own machine, work out by hand how many operations three kernels do per byte, predict
# their times, then time them and put all three on your own roofline.
#
# **Tasks**
# - [ ] 1 · Measure the bandwidth roof (7 min)
# - [ ] 2 · Measure the compute roof (7 min)
# - [ ] 3 · Arithmetic intensity of three kernels by hand, AI-off: first attempt (8 min)
# - [ ] 4 · Predict, then time, each kernel (10 min)
# - [ ] 5 · Plot your roofline with the three points (8 min)
# - [ ] ✱ Stretch · Find the vector length at which the copy falls out of the cache and the bandwidth drops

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
import mlsys_lab as U

print(U.machine())

# %% [markdown]
# ## 1 · The bandwidth roof
#
# Copying an array much larger than the caches reads every byte once and writes every byte once.
# ✏️ **Exercise** · Time `np.copyto(b, a)` with `U.timeit` and return the bandwidth in GB/s
# (count the bytes read **and** written; use the median time).

# %%
MIB = U.pick(512, 128)
a = np.ones(MIB * 2**20 // 8)
b = np.empty_like(a)

def bandwidth_gbs(a, b):
    # BEGIN SOLUTION
    t = U.timeit(lambda: np.copyto(b, a), warmup=2, reps=7)
    return 2 * a.nbytes / np.median(t) / 1e9
    # END SOLUTION

# %%
try:
    BW = bandwidth_gbs(a, b)
except NotImplementedError:
    U.used_fallback("bandwidth_gbs")
    BW = U.measure_bandwidth(MIB)
assert 0.5 < BW < 2000, BW
print(f"bandwidth roof: {U.r(BW, 3)} GB/s  (machine-dependent; other programs lower it)")
del a, b

# %% [markdown]
# ## 2 · The compute roof
#
# A large float32 matrix multiply in the vendor library is the closest Python gets to the peak.
# ✏️ **Exercise** · Time `A @ B` for two n x n float32 matrices and return GFLOP/s (an n x n
# multiply does 2n³ operations).

# %%
N = U.pick(2048, 1024)
rng = np.random.default_rng(U.SEED)
A = rng.random((N, N), dtype=np.float32)
B = rng.random((N, N), dtype=np.float32)

def compute_gflops(A, B):
    # BEGIN SOLUTION
    t = U.timeit(lambda: A @ B, warmup=2, reps=7)
    n = A.shape[0]
    return 2 * n**3 / np.median(t) / 1e9
    # END SOLUTION

# %%
try:
    PEAK = compute_gflops(A, B)
except NotImplementedError:
    U.used_fallback("compute_gflops")
    PEAK = U.measure_peak_flops(N)
assert 1 < PEAK < 1e6, PEAK
print(f"compute roof: {U.r(PEAK, 3)} GFLOP/s · ridge point: {U.r(PEAK / BW, 3)} FLOP per byte")

# %% [markdown]
# ## 3 · Arithmetic intensity by hand (AI-off, first attempt)
#
# For each kernel write the operations it must do and the bytes it must move at the least (every
# input read once, every output written once; float32 is 4 bytes). Close any assistant for this
# task. Compare with `solutions/D1_2.ipynb` only after your first attempt.
#
# | Kernel | Sizes |
# |---|---|
# | vector add `c = a + b` | vectors of n = 2²³ |
# | matrix-vector `y = M @ v` | M is m x m, m = 4096 |
# | matrix-matrix `C = P @ Q` | all m x m, m = 1024 |

# %%
n_vec, m_mv, m_mm = 2**23, 4096, 1024

def intensity_sheet():
    """Return {kernel: (flops, bytes)} for the three kernels."""
    # BEGIN SOLUTION
    return {
        "vector add": (n_vec, 3 * 4 * n_vec),
        "matrix-vector": (2 * m_mv**2, 4 * (m_mv**2 + 2 * m_mv)),
        "matrix-matrix": (2 * m_mm**3, 4 * 3 * m_mm**2),
    }
    # END SOLUTION

# %%
try:
    sheet = intensity_sheet()
except NotImplementedError:
    U.used_fallback("intensity_sheet")
    sheet = U.fallback.intensity_sheet(n_vec, m_mv, m_mm)
for k, (f, by) in sheet.items():
    print(f"{k:14s} intensity {U.r(f / by, 3)} FLOP/byte")

# %% [markdown]
# ## 4 · Predict, then time
#
# The roofline says a kernel takes at least `max(flops / peak, bytes / bandwidth)`. Predict each
# kernel's time from **your** roofs, then time it.

# %%
va, vb, vc = (np.ones(n_vec, dtype=np.float32) for _ in range(3))
M, v = rng.random((m_mv, m_mv), dtype=np.float32), rng.random(m_mv, dtype=np.float32)
P, Q = rng.random((m_mm, m_mm), dtype=np.float32), rng.random((m_mm, m_mm), dtype=np.float32)
kernels = {"vector add": lambda: np.add(va, vb, out=vc), "matrix-vector": lambda: M @ v, "matrix-matrix": lambda: P @ Q}

rows = []
for k, fn in kernels.items():
    f, by = sheet[k]
    pred = max(f / (PEAK * 1e9), by / (BW * 1e9))
    meas = float(np.median(U.timeit(fn, warmup=3, reps=U.pick(15, 7))))
    rows.append({"kernel": k, "intensity": f / by, "bound": "memory" if f / by < PEAK / BW else "compute",
                 "predicted_ms": 1e3 * pred, "measured_ms": 1e3 * meas, "measured/predicted": meas / pred,
                 "achieved_GFLOPs": f / meas / 1e9})
U.table(rows)
assert rows[0]["bound"] == "memory" and rows[2]["bound"] == "compute"

# %% [markdown]
# ## 5 · Your roofline
#
# Plot attainable GFLOP/s = min(peak, bandwidth x intensity) on log axes, then each kernel at its
# intensity and its achieved GFLOP/s.

# %%
plt = U.pyplot()
x = np.logspace(-2, 3, 200)
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(x, np.minimum(PEAK, BW * x), color="black", label="roofline (measured)")
for row in rows:
    ax.scatter(row["intensity"], row["achieved_GFLOPs"], s=50, label=row["kernel"])
ax.set_xlabel("arithmetic intensity (FLOP per byte)")
ax.set_ylabel("GFLOP/s")
ax.legend()
ax.set_title("This machine's roofline")
fig.tight_layout()
fig.savefig(U.WORK / "lab1_2_roofline.png", dpi=120)
U.save_log("lab1_2_roofs", {"bandwidth_GBs": BW, "peak_GFLOPs": PEAK, "kernels": rows})

# %% [markdown]
# **Look at** where each point sits under its roof. A kernel below the slanted roof is limited by
# memory; a kernel below the flat roof is limited by compute. The distance from the roof is what an
# optimisation can still win.
#
# ## Check yourself
#
# 1. Your ridge point is peak / bandwidth. What does a kernel need to reach the flat roof?
#    <details><summary>Answer</summary>An arithmetic intensity above the ridge point: more operations per byte moved than the machine's compute-to-bandwidth ratio.</details>
# 2. Doubling the length of the vector add: what happens to its intensity, and to its time?
#    <details><summary>Answer</summary>Intensity stays the same (one operation per twelve bytes); time doubles, because it is memory-bound.</details>
# 3. Why is the matrix-matrix point below the flat roof even though it is compute-bound?
#    <details><summary>Answer</summary>The roof is what the library reaches at a larger size; at this size part of the time goes to start-up and edges. Compute-bound says which roof limits it, not that it reaches it.</details>
#
# ## Carry forward
#
# Your two roofs are in `artifacts/lab1_2_roofs.json`. Lab 1.3 uses roofs measured the same way to
# estimate a training step.
