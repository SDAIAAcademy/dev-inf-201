"""Shared helpers of the DEV-INF-201 labs (imported as U).

The case: the field survey contractor (fictional, unnamed) reads handwritten digit boxes on
scanned tally sheets with a small classifier, the box reader, and re-orders rows of readings
with a small decoder-only transformer, the row-order model.

Data: the UCI Optical Recognition of Handwritten Digits data (Alpaydin and Kaynak, CC BY 4.0),
in the copy that ships with scikit-learn (1,797 boxes of 8x8 counts from 0 to 16). Nothing is
downloaded and nothing of it is committed. The rows of the row-order model are synthetic.

Quick mode: DINF_QUICK=1 makes every lab small enough for a few minutes on a laptop CPU.
Work files go to labs/artifacts/ (or DINF_WORK); git ignores them.
"""
from __future__ import annotations

import io
import json
import math
import os
import platform
import re
import statistics
import sys
import time
import weakref
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QUICK = os.environ.get("DINF_QUICK") == "1"
LABS = Path(__file__).resolve().parent
WORK = Path(os.environ.get("DINF_WORK", LABS / "artifacts"))
WORK.mkdir(parents=True, exist_ok=True)
SEED = 2027
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FALLBACKS: list[str] = []


def pick(full, quick):
    """The full value, or the small one in quick mode."""
    return quick if QUICK else full


SIZE = pick(32, 16)  # side of a box crop in pixels


def r(x, digits=4):
    """Round to a few significant digits, so no printed or saved number carries a long digit run."""
    if x is None or isinstance(x, (str, bool, int, np.integer)):
        return int(x) if isinstance(x, np.integer) else x
    if isinstance(x, (list, tuple)):
        return [r(v, digits) for v in x]
    if isinstance(x, dict):
        return {k: r(v, digits) for k, v in x.items()}
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, max(0, digits - 1 - int(math.floor(math.log10(abs(x))))))


def used_fallback(name: str):
    """Record that a safety net supplied the course's version of an exercise."""
    FALLBACKS.append(name)
    print(f"[fallback] the course's version of '{name}' was used; your run log records it")


def machine() -> dict:
    """What this run ran on, without vendor strings: what a benchmark report must state."""
    arch = platform.machine().lower()
    arch = {"amd64": "x86-64", "x86_64": "x86-64", "aarch64": "arm64"}.get(arch, arch)
    info = {
        "os": platform.system(),
        "arch": arch,
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": torch.__version__.split("+")[0],
        "accelerator": "cuda" if torch.cuda.is_available() else "none",
        "quick_mode": QUICK,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["accelerator_memory_gib"] = r(p.total_memory / 2**30, 3)
    return info


def compiler() -> str | None:
    """The C++ compiler the default compile backend would use, or None (it then fails at the first call)."""
    import shutil

    names = ("cl",) if platform.system() == "Windows" else (os.environ.get("CXX", ""), "g++", "clang++", "c++")
    for n in names:
        if n and shutil.which(n):
            return Path(shutil.which(n)).name
    return None


def pyplot():
    """matplotlib.pyplot, drawing inline in a notebook and to files only when run as a script."""
    import matplotlib

    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


TARGETS = {
    # Round, illustrative figures for five classes of target; not the figures of any product.
    # peak: float32 GFLOP/s; bw: GB/s; mem: MiB free for the model; watts: typical draw under load
    "DC-1": {"kind": "data-centre accelerator", "peak": 60000, "bw": 2000, "mem": 40000, "watts": 400},
    "NB-1": {"kind": "free notebook GPU", "peak": 8000, "bw": 300, "mem": 15000, "watts": 70},
    "LP-1": {"kind": "laptop CPU", "peak": 400, "bw": 50, "mem": 4000, "watts": 30},
    "SB-1": {"kind": "single-board computer", "peak": 30, "bw": 4, "mem": 1000, "watts": 6},
    "MC-1": {"kind": "microcontroller", "peak": 0.2, "bw": 0.2, "mem": 0.25, "watts": 0.1},
}


def table(rows, cols=None):
    """Print a list of dicts as an aligned text table (numbers rounded)."""
    rows = [r(dict(x)) for x in rows]
    cols = cols or list(rows[0])
    w = {c: max(len(str(c)), *(len(str(x.get(c, ""))) for x in rows)) for c in cols}
    print("  ".join(str(c).ljust(w[c]) for c in cols))
    for x in rows:
        print("  ".join(str(x.get(c, "")).ljust(w[c]) for c in cols))


def save_log(name: str, record: dict) -> Path:
    """Write a run log (JSON, numbers rounded) to the work folder and return its path."""
    rec = {"machine": machine(), "fallbacks_used": sorted(set(FALLBACKS)), **record}
    path = WORK / f"{name}.json"
    path.write_text(json.dumps(r(rec), indent=2), encoding="utf-8")
    print("run log written:", path.relative_to(LABS).as_posix() if path.is_relative_to(LABS) else path.name)
    return path


def export_trace(prof, name: str) -> Path:
    """Export a profiler trace to the work folder. The profiler writes the file's full path into the
    trace ("traceName"); this keeps only the file name, so a trace can be committed safely."""
    path = WORK / name
    prof.export_chrome_trace(str(path))
    text = path.read_text(encoding="utf-8")
    text = re.sub(r'"traceName":\s*"[^"]*"', json.dumps({"traceName": path.name})[1:-1], text)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- data: the digit boxes
def _digits():
    from sklearn.datasets import load_digits

    d = load_digits()
    return d.images.astype(np.uint8), d.target.astype(np.int64)


MINORITY = 8          # the digit the training split keeps only about a third of (planted)
MINORITY_KEEP = 0.35


def split_indices():
    """Fixed stratified split: 30% test (held out), 10% validation, the rest for training,
    of which the minority digit keeps about a third."""
    _, y = _digits()
    rng = np.random.default_rng(SEED)
    tr, va, te = [], [], []
    for c in range(10):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_te, n_va = round(0.3 * len(idx)), round(0.1 * len(idx))
        te += idx[:n_te].tolist()
        va += idx[n_te:n_te + n_va].tolist()
        rest = idx[n_te + n_va:]
        if c == MINORITY:
            rest = rest[: round(MINORITY_KEEP * len(rest))]
        tr += rest.tolist()
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))


def to_crops(raw: np.ndarray, size: int | None = None) -> torch.Tensor:
    """8x8 counts (0..16) to float crops of size x size in [0, 1], one channel."""
    size = size or SIZE
    x = torch.tensor(raw, dtype=torch.float32).unsqueeze(1) / 16.0
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def load_boxes(size: int | None = None) -> dict:
    """The three splits as tensors, plus the raw 8x8 counts of the test boxes (what a scanner sends)."""
    raw, y = _digits()
    tr, va, te = split_indices()
    out = {}
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        out["X" + name] = to_crops(raw[idx], size)
        out["y" + name] = torch.tensor(y[idx])
    out["raw_test"] = raw[te]
    return out


class SlowBoxes(torch.utils.data.Dataset):
    """The box loader as first written (planted): every box is kept as PNG bytes and decoded,
    resized and shifted in Python each time it is read."""

    def __init__(self, split="train", size=None, augment=True):
        from PIL import Image

        raw, y = _digits()
        idx = dict(zip(("train", "val", "test"), split_indices()))[split]
        self.size, self.augment = size or SIZE, augment
        self.items = []
        for i in idx:
            buf = io.BytesIO()
            Image.fromarray((raw[i] * 15).astype(np.uint8)).save(buf, format="PNG")
            self.items.append((buf.getvalue(), int(y[i])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        from PIL import Image

        png, label = self.items[k]
        img = Image.open(io.BytesIO(png)).convert("L").resize((self.size, self.size), Image.BILINEAR)
        rows = [[img.getpixel((c, r_)) / 240.0 for c in range(self.size)] for r_ in range(self.size)]
        if self.augment:  # a one-pixel shift, written as Python loops
            g = np.random.default_rng(SEED + k)
            dx, dy = int(g.integers(-1, 2)), int(g.integers(-1, 2))
            rows = [[rows[min(max(r_ - dy, 0), self.size - 1)][min(max(c - dx, 0), self.size - 1)]
                     for c in range(self.size)] for r_ in range(self.size)]
        return torch.tensor(rows, dtype=torch.float32).unsqueeze(0), label


class TensorBoxes(torch.utils.data.Dataset):
    """Boxes decoded once and kept as one tensor."""

    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, k):
        return self.X[k], int(self.y[k])


class worker_safe:
    """Worker processes on Windows and macOS start a fresh interpreter that re-runs the main script.
    Inside this block they do not, as in a notebook: data loader workers then only import this
    module. Use it around any loop over a DataLoader with num_workers > 0 when a lab runs as a script."""

    def __enter__(self):
        main = sys.modules.get("__main__")
        self._file = main.__dict__.pop("__file__", None) if main is not None else None
        return self

    def __exit__(self, *exc):
        if self._file is not None:
            sys.modules["__main__"].__file__ = self._file
        return False


def shift_boxes(x: torch.Tensor, seed: int) -> torch.Tensor:
    """The course's batch version of the one-pixel shift (used by the safety net of Lab 2.4)."""
    g = torch.Generator().manual_seed(seed)
    n, s = x.shape[0], x.shape[-1]
    pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
    dx, dy = torch.randint(0, 3, (n,), generator=g), torch.randint(0, 3, (n,), generator=g)
    rows = (dy.view(n, 1) + torch.arange(s).view(1, s)).view(n, 1, s, 1).expand(n, 1, s, s + 2)
    pad = pad.gather(2, rows)
    cols = (dx.view(n, 1) + torch.arange(s).view(1, s)).view(n, 1, 1, s).expand(n, 1, s, s)
    return pad.gather(3, cols)


# ---------------------------------------------------------------- the box reader
class BoxNet(nn.Module):
    """The box reader: three convolutions and a two-layer head. width scales every layer."""

    def __init__(self, width: float = 1.0, size: int | None = None, channels: tuple | None = None):
        super().__init__()
        size = size or SIZE
        c1, c2, c3 = channels or tuple(max(1, int(round(k * width))) for k in (16, 32, 64))
        self.width = width
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * (size // 4) ** 2, 64)
        self.fc2 = nn.Linear(64, 10)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.conv2(F.relu(self.conv1(x)))), 2)
        return F.max_pool2d(F.relu(self.conv3(x)), 2)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(torch.flatten(self.features(x), 1))))


LAYERS = ("conv1", "conv2", "conv3", "fc1", "fc2")


def forward_with(model, x, at_input):
    """BoxNet's forward pass with at_input(layer_name, tensor) applied to the input of every layer:
    the plumbing for recording activations (calibration) and for simulated quantisation."""
    m = model
    h = F.relu(m.conv1(at_input("conv1", x)))
    h = F.max_pool2d(F.relu(m.conv2(at_input("conv2", h))), 2)
    h = F.max_pool2d(F.relu(m.conv3(at_input("conv3", h))), 2)
    h = F.relu(m.fc1(at_input("fc1", torch.flatten(h, 1))))
    return m.fc2(at_input("fc2", h))


def layer_inputs(model, X, bs=256) -> dict:
    """The input of every layer for the boxes X, concatenated: what calibration looks at."""
    seen = {k: [] for k in LAYERS}

    def rec(name, t):
        seen[name].append(t.detach())
        return t

    with torch.no_grad():
        for i in range(0, len(X), bs):
            forward_with(model, X[i:i + bs], rec)
    return {k: torch.cat(v) for k, v in seen.items()}


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def train(model, X, y, epochs=3, bs=64, lr=3e-3, seed=SEED, loss_fn=None, log_every=0):
    """A plain training loop with a fixed seed; returns the loss of each epoch.
    loss_fn(out, y, idx), if given, replaces cross-entropy; idx are the positions of the batch in X."""
    torch.manual_seed(seed)
    model.to(DEVICE).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(len(y), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(y), bs):
            j = perm[i:i + bs]
            xb, yb = X[j].to(DEVICE), y[j].to(DEVICE)
            out = model(xb)
            loss = loss_fn(out, yb, j) if loss_fn else F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, n = tot + loss.item() * len(j), n + len(j)
        losses.append(tot / n)
        if log_every and (ep + 1) % log_every == 0:
            print(f"epoch {ep + 1}: loss {r(tot / n)}")
    model.eval()
    return losses


def baseline(width: float = 1.0, epochs: int | None = None) -> BoxNet:
    """The supplied reference state: the box reader trained with a fixed seed (cached)."""
    epochs = epochs or pick(12, 4)
    path = WORK / f"boxnet_w{width}_s{SIZE}_e{epochs}.pt"
    torch.manual_seed(SEED)  # the initial weights too: the framework seeds each new process differently
    model = BoxNet(width)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model.eval()
    d = load_boxes()
    t = time.perf_counter()
    train(model, d["Xtrain"], d["ytrain"], epochs=epochs)
    torch.save(model.cpu().state_dict(), path)
    print(f"trained the reference box reader (width {width}, {epochs} epochs) in {r(time.perf_counter() - t, 3)} s")
    return model.cpu().eval()


@torch.no_grad()
def evaluate(model, X, y, bs=256) -> dict:
    """Overall and per-class accuracy, with the number of boxes per class."""
    model.eval()
    dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    pred = torch.cat([model(X[i:i + bs].to(dev)).argmax(1).cpu() for i in range(0, len(y), bs)])
    per, n = [], []
    for c in range(10):
        m = y == c
        n.append(int(m.sum()))
        per.append(float((pred[m] == c).float().mean()) if m.any() else float("nan"))
    return {"acc": r(float((pred == y).float().mean())), "per_class": r(per), "n_per_class": n}


def state_bytes(model) -> int:
    """Bytes of the tensors in a model's state dict, as stored."""
    return sum(t.numel() * t.element_size() for t in model.state_dict().values() if torch.is_tensor(t))


class QuantisedBoxNet(nn.Module):
    """The course's simulated 8-bit box reader: weights stored as 8-bit integers per output channel and
    turned back into float32 at load time; activations rounded to 8 bits over calibrated ranges.
    Simulated means the arithmetic still runs in float32: smaller to store, not faster here."""

    def __init__(self, model, calib_X, method="percentile", pct=99.9, bits=8):
        super().__init__()
        import copy

        self.m = copy.deepcopy(model).eval()
        self.bits = bits
        with torch.no_grad():
            for name in LAYERS:
                layer = getattr(self.m, name)
                layer.weight.copy_(fallback.quant_weight(layer.weight, bits, per_channel=True))
        acts = layer_inputs(model, calib_X)
        self.ranges = {k: fallback.calib_range(v, method, pct) for k, v in acts.items()}

    def forward(self, x):
        return forward_with(self.m, x, lambda k, t: fallback.quant_act(t, *self.ranges[k], bits=self.bits))

    def stored_bytes(self):
        """8-bit weights, float32 biases and one float32 scale per output channel."""
        n = 0
        for name in LAYERS:
            layer = getattr(self.m, name)
            n += layer.weight.numel() * self.bits // 8 + layer.bias.numel() * 4 + layer.weight.shape[0] * 4
        return n


# ---------------------------------------------------------------- measurement
class MemoryLimitError(RuntimeError):
    pass


class MemoryMeter:
    """Live tensor memory during a block of code.

    On a CPU it follows every tensor the framework creates and frees (a dispatch mode), so it
    measures what the framework allocates, not what the operating system reports. On a CUDA
    device (device="cuda") it reads the allocator's own counters. static_bytes counts tensors that
    already exist (weights, optimiser state). With limit_mib set it raises MemoryLimitError, the
    course's stand-in for running out of memory on the target."""

    def __init__(self, limit_mib: float | None = None, static_bytes: int = 0, device: str = "cpu"):
        self.limit = None if limit_mib is None else limit_mib * 2**20
        self.static = static_bytes
        self.cuda = device == "cuda"
        self.cur = self.peak = 0
        self._mode = None

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self._base = torch.cuda.memory_allocated()
            return self
        from torch.utils._python_dispatch import TorchDispatchMode

        meter = self

        class _Mode(TorchDispatchMode):
            live: dict = {}

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                for o in (out if isinstance(out, (tuple, list)) else [out]):
                    if isinstance(o, torch.Tensor):
                        meter._add(o)
                return out

        self._live = {}
        self._mode = _Mode()
        self._mode.__enter__()
        return self

    def _add(self, t):
        st = t.untyped_storage()
        key, n = st.data_ptr(), st.nbytes()
        if n == 0 or key in self._live:
            return
        self._live[key] = n
        self.cur += n
        if self.cur > self.peak:
            self.peak = self.cur
            if self.limit is not None and self.static + self.peak > self.limit:
                raise MemoryLimitError(
                    f"out of memory: {r((self.static + self.peak) / 2**20, 3)} MiB needed, limit {r(self.limit / 2**20, 3)} MiB")

        def free(k=key, n=n, live=self._live):
            if live.pop(k, None) is not None:
                self.cur -= n

        weakref.finalize(st, free)

    def __exit__(self, *exc):
        if self.cuda:
            torch.cuda.synchronize()
            self.peak = torch.cuda.max_memory_allocated() - self._base
            if self.limit is not None and exc[0] is None and self.static + self.peak > self.limit:
                raise MemoryLimitError(f"out of memory: {r((self.static + self.peak) / 2**20, 3)} MiB needed")
            return False
        self._mode.__exit__(*exc)
        return False

    @property
    def peak_mib(self):
        return r((self.static + self.peak) / 2**20, 4)


def tensors_bytes(tensors) -> int:
    seen, total = set(), 0
    for t in tensors:
        st = t.untyped_storage()
        if st.data_ptr() not in seen:
            seen.add(st.data_ptr())
            total += st.nbytes()
    return total


def optimizer_bytes(opt) -> int:
    return tensors_bytes(v for s in opt.state.values() for v in s.values() if torch.is_tensor(v) and v.dim() > 0)


def count_flops(fn) -> int:
    """Floating-point operations of one call, counted by the framework (multiply and add count as two)."""
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops())


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def timeit(fn, warmup: int = 5, reps: int = 50) -> np.ndarray:
    """Seconds per call: warm-up calls first, then reps timed calls."""
    for _ in range(warmup):
        fn()
    sync()
    out = np.empty(reps)
    for i in range(reps):
        t = time.perf_counter()
        fn()
        sync()
        out[i] = time.perf_counter() - t
    return out


def stats(samples) -> dict:
    """Median, 90th and 99th percentile, mean and spread of a sample of times (in milliseconds)."""
    a = np.asarray(samples, dtype=float) * 1e3
    return r({"n": int(a.size), "median_ms": float(np.median(a)), "p90_ms": float(np.percentile(a, 90)),
              "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "std_ms": float(a.std())})


def measure_bandwidth(mib: int | None = None, reps: int = 7) -> float:
    """Sustained memory bandwidth in GB/s: copy an array far larger than the caches (read + write)."""
    mib = mib or pick(512, 128)
    a = np.ones(mib * 2**20 // 8)
    b = np.empty_like(a)
    t = timeit(lambda: np.copyto(b, a), warmup=2, reps=reps)
    return r(2 * a.nbytes / np.median(t) / 1e9, 3)


def measure_peak_flops(n: int | None = None, reps: int = 7) -> float:
    """Sustained compute in GFLOP/s: a large float32 matrix multiply in the vendor library."""
    n = n or pick(2048, 1024)
    a = np.random.default_rng(SEED).random((n, n), dtype=np.float32)
    b = a.T.copy()
    t = timeit(lambda: a @ b, warmup=2, reps=reps)
    return r(2 * n**3 / np.median(t) / 1e9, 3)


def power_counter():
    """A package energy counter this user can read, as a function returning joules, or None.

    Linux exposes the processor's running energy total under /sys/class/powercap (often readable
    only by an administrator); Windows and macOS give an ordinary user no such counter. Without
    one, state a power assumption with a range instead."""
    base = Path("/sys/class/powercap")
    for f in sorted(base.glob("*:0/energy_uj")) if base.exists() else []:
        try:
            int(f.read_text())
        except (OSError, ValueError):
            continue
        return lambda f=f: int(f.read_text()) / 1e6
    return None


# ---------------------------------------------------------------- the row-order model
DIGITS, SEP, PAD = 10, 10, 11
VOCAB = 12
ROW = 24  # boxes in one sheet row


def make_rows(n: int, seed: int = SEED, row: int = ROW):
    """Synthetic rows: n rows of digit readings, and the row in record order (reversed)."""
    g = torch.Generator().manual_seed(seed)
    read = torch.randint(0, DIGITS, (n, row), generator=g)
    return read, read.flip(1)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def split(self, t):  # (B, T, d) -> (B, heads, T, d/heads)
        B, T, d = t.shape
        return t.view(B, T, self.heads, d // self.heads).transpose(1, 2)

    def attend(self, q, k, v, causal):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        B, H, T, hd = o.shape
        return self.proj(o.transpose(1, 2).reshape(B, T, H * hd))

    def forward(self, x):
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        x = x + self.attend(self.split(q), self.split(k), self.split(v), causal=True)
        return x + self.mlp(self.ln2(x))


class TinyDecoder(nn.Module):
    """The row-order model: a small decoder-only transformer. forward() reads a whole sequence;
    it keeps no cache."""

    def __init__(self, d=64, heads=4, layers=2, max_len=2 * ROW + 1):
        super().__init__()
        self.d, self.heads, self.max_len = d, heads, max_len
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, VOCAB)

    def embed(self, tokens, start=0):
        pos = torch.arange(start, start + tokens.shape[1], device=tokens.device)
        return self.tok(tokens) + self.pos(pos)

    def forward(self, tokens):
        x = self.embed(tokens)
        for b in self.blocks:
            x = b(x)
        return self.out(self.ln(x))


def prompt_of(read):
    return torch.cat([read, torch.full((read.shape[0], 1), SEP)], 1)


@torch.no_grad()
def generate_nocache(model, prompt, n_new):
    """Greedy generation that re-reads the whole sequence for every new token."""
    seq = prompt
    for _ in range(n_new):
        nxt = model(seq)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], 1)
    return seq[:, prompt.shape[1]:]


def baseline_decoder(steps: int | None = None) -> TinyDecoder:
    """The supplied reference state of the row-order model, trained with a fixed seed (cached)."""
    steps = steps or pick(1200, 300)
    path = WORK / f"decoder_{steps}.pt"
    torch.manual_seed(SEED)  # the initial weights too: the framework seeds each new process differently
    model = TinyDecoder()
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model.eval()
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    t = time.perf_counter()
    for s in range(steps):
        read, rec = make_rows(64, seed=SEED + 1 + s)
        seq = torch.cat([prompt_of(read), rec], 1)
        logits = model(seq[:, :-1])
        loss = F.cross_entropy(logits[:, ROW:].reshape(-1, VOCAB), seq[:, ROW + 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    torch.save(model.state_dict(), path)
    print(f"trained the reference row-order model ({steps} steps) in {r(time.perf_counter() - t, 3)} s")
    return model.eval()


def row_accuracy(model, n=256, seed=SEED + 99, gen=None) -> dict:
    """Share of rows put in record order without a single wrong box, and share of boxes right."""
    read, rec = make_rows(n, seed=seed)
    out = (gen or generate_nocache)(model, prompt_of(read), ROW)
    return {"rows": r(float((out == rec).all(1).float().mean())), "boxes": r(float((out == rec).float().mean()))}


# ---------------------------------------------------------------- fallbacks for the safety nets
class fallback:
    """The course's versions of a few exercises, used only when a participant's cell raises
    NotImplementedError, so the later cells still run. Each use is recorded in the run log."""

    @staticmethod
    def intensity_sheet(n_vec, m_mv, m_mm):
        return {"vector add": (n_vec, 12 * n_vec), "matrix-vector": (2 * m_mv**2, 4 * (m_mv**2 + 2 * m_mv)),
                "matrix-matrix": (2 * m_mm**3, 12 * m_mm**2)}

    @staticmethod
    def estimate_sheet(workloads):
        """Time per resource and the binding one, for the described workloads of Lab 1.3."""
        out = {}
        for k, w in workloads.items():
            t = {"data": w["items"] * w["bytes_in"] / w["io_Bps"],
                 "compute": w["items"] * w["flops"] / w["peak_flops"],
                 "memory": w["items"] * w["bytes_moved"] / w["bw_Bps"],
                 "per-call cost": w["calls"] * w["call_s"]}
            name = max(t, key=t.get)
            out[k] = {"estimate_s": t[name], "binds": {"data": "data", "per-call cost": "algorithm"}.get(name, "machine (" + name + ")")}
        return out

    @staticmethod
    def profile_steps(model, opt, loader, n):
        from torch.profiler import ProfilerActivity, profile, record_function

        def steps(k):
            it = iter(loader)
            for _ in range(k):
                with record_function("data"):
                    x, y = next(it)
                with record_function("forward"):
                    loss = F.cross_entropy(model(x), y)
                with record_function("backward"):
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                with record_function("optimizer"):
                    opt.step()

        steps(2)
        t0 = time.perf_counter()
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            steps(n)
        return prof, 1e3 * (time.perf_counter() - t0) / n

    @staticmethod
    def graph_nodes(fn):
        seen, stack, names = set(), [fn], []
        while stack:
            f = stack.pop()
            if f is None or f in seen:
                continue
            seen.add(f)
            names.append(type(f).__name__)
            stack.extend(nf for nf, _ in f.next_functions)
        return names

    @staticmethod
    def per_layer_flops(model, xb, yb, layers):
        from torch.utils.flop_counter import FlopCounterMode

        model.zero_grad(set_to_none=True)
        with FlopCounterMode(display=False) as fwd:  # forward only
            F.cross_entropy(model(xb), yb)
        with FlopCounterMode(display=False) as both:  # forward, then backward
            F.cross_entropy(model(xb), yb).backward()
        f, fb = fwd.get_flop_counts(), both.get_flop_counts()
        tot = lambda d, k: sum(d.get(f"{type(model).__name__}.{k}", {}).values())
        return {k: (tot(f, k), tot(fb, k) - tot(f, k)) for k in layers}

    @staticmethod
    def saved_bytes(model, xb, yb):
        seen = {}

        def pack(t):
            st = t.untyped_storage()
            seen[st.data_ptr()] = st.nbytes()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            F.cross_entropy(model(xb), yb)
        params = {p.untyped_storage().data_ptr() for p in model.parameters()}
        return sum(n for k, n in seen.items() if k not in params)

    @staticmethod
    def classify(op):
        return "compute" if any(s in op for s in ("conv", "mm", "matmul", "linear", "mkldnn")) else "memory"

    @staticmethod
    def budget(model, batch, opt_slots=2, bytes_per=4, size=None):
        """Weights, gradients, optimiser state and the activations autograd saves for BoxNet, in bytes."""
        size = size or SIZE
        P = n_params(model)
        c1, c2, c3 = model.conv1.out_channels, model.conv2.out_channels, model.conv3.out_channels
        s, h, q = size * size, (size // 2) ** 2, (size // 4) ** 2
        kept = 1 * s + c1 * s + c2 * s + c2 * h + c3 * h + c3 * q + 64 + 10  # input, ReLU outputs, pool outputs, head
        index = c2 * h + c3 * q  # where each maximum came from, 8-byte integers
        acts = batch * (kept * bytes_per + index * 8)
        return {"weights": P * 4, "gradients": P * 4, "optimiser": opt_slots * P * 4, "activations": acts}

    @staticmethod
    def fake_quant(x, bits):
        """Symmetric, one scale for the whole tensor: round to integers in [-(2^(b-1)-1), 2^(b-1)-1]."""
        qmax = 2 ** (bits - 1) - 1
        scale = x.abs().max().clamp_min(1e-12) / qmax
        return (x / scale).round().clamp(-qmax, qmax) * scale

    @staticmethod
    def quant_weight(w, bits, per_channel):
        """Symmetric weight quantisation, one scale per output channel or one for the tensor."""
        qmax = 2 ** (bits - 1) - 1
        if per_channel:
            amax = w.abs().reshape(w.shape[0], -1).max(1).values.clamp_min(1e-12)
            scale = (amax / qmax).reshape(-1, *([1] * (w.dim() - 1)))
        else:
            scale = w.abs().max().clamp_min(1e-12) / qmax
        return (w / scale).round().clamp(-qmax, qmax) * scale

    @staticmethod
    def calib_range(x, method, pct=99.9):
        """The range kept for an activation: its minimum and maximum, or percentiles of its values."""
        x = x.flatten().float()
        if method == "minmax":
            return float(x.min()), float(x.max())
        if x.numel() > 2_000_000:
            x = x[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(SEED))[:2_000_000]]
        return float(torch.quantile(x, (100 - pct) / 100)), float(torch.quantile(x, pct / 100))

    @staticmethod
    def quant_act(x, lo, hi, bits=8):
        """Asymmetric activation quantisation over [lo, hi] with a zero point."""
        lo, hi = min(lo, 0.0), max(hi, 0.0)
        levels = 2**bits - 1
        scale = max(hi - lo, 1e-12) / levels
        zero = round(-lo / scale)
        q = (x / scale + zero).round().clamp(0, levels)
        return (q - zero) * scale

    @staticmethod
    def kv_generate(model, prompt, n_new, cache_out=None):
        """Greedy generation with a key-value cache: the prompt once, then one token at a time.
        If cache_out is a list, the final (keys, values) of each layer are appended to it."""
        with torch.no_grad():
            caches = [None] * len(model.blocks)
            x, start, out = model.embed(prompt), 0, []
            for step in range(n_new):
                for i, b in enumerate(model.blocks):
                    q, k, v = (b.split(t) for t in b.qkv(b.ln1(x)).chunk(3, dim=-1))
                    if caches[i] is not None:
                        k = torch.cat([caches[i][0], k], 2)
                        v = torch.cat([caches[i][1], v], 2)
                    caches[i] = (k, v)
                    x = x + b.attend(q, k, v, causal=(step == 0))
                    x = x + b.mlp(b.ln2(x))
                nxt = model.out(model.ln(x[:, -1:])).argmax(-1)
                out.append(nxt)
                start += x.shape[1]
                x = model.embed(nxt, start)
            if cache_out is not None:
                cache_out.extend(caches)
            return torch.cat(out, 1)
