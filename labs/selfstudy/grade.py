"""Auto-grader of the self-study modules M1 to M3.

Each check draws fresh random inputs at run time and compares the participant's functions with
an independent oracle: the framework's automatic differentiation, a measurement of real tensors
and optimisers, NumPy, or a property any correct answer must have. No answer is stored here and
nothing expected is printed: a check prints its name and whether it passed.

    import grade
    grade.m1(globals())   # at the end of M1.ipynb; m2 and m3 likewise
"""
from __future__ import annotations

import math

import numpy as np


def _run(module, checks, ns):
    passed = 0
    print(f"Module {module}: {len(checks)} checks, random inputs drawn now")
    for name, fn in checks:
        try:
            ok = bool(fn(ns))
            why = "" if ok else " (does not hold)"
        except NotImplementedError:
            ok, why = False, " (not written yet)"
        except Exception as e:  # report the kind of error, not a value
            ok, why = False, f" (raised {type(e).__name__})"
        passed += ok
        print(f"  [{'pass' if ok else 'FAIL'}] {name}{why}")
    score = passed / len(checks)
    print(f"Module {module}: {passed} of {len(checks)} checks passed ({round(100 * score)}%)")
    return {"module": module, "passed": passed, "checks": len(checks), "score": score}


def _rng():
    return np.random.default_rng()  # fresh entropy every run: nothing to memorise


# ---------------------------------------------------------------- M1: a tensor with gradients
def _m1_grad_case(ns, build):
    """Run the same expression with the participant's Tensor and with torch; compare gradients."""
    import torch

    T = ns["Tensor"]
    xs_np, f_mine, f_torch = build(_rng())
    mine = [T(x.copy()) for x in xs_np]
    ns["backward"](f_mine(ns, mine))
    ref = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs_np]
    f_torch(ref).backward()
    return all(np.allclose(m.grad, r.grad.numpy(), rtol=1e-6, atol=1e-9) for m, r in zip(mine, ref))


def _m1_checks():
    def add_mul(ns):
        def build(g):
            a, b = g.normal(size=(3, 4)), g.normal(size=(3, 4))
            return ([a, b], lambda ns, t: ns["total"](ns["mul"](ns["add"](t[0], t[1]), t[1])),
                    lambda t: ((t[0] + t[1]) * t[1]).sum())
        return _m1_grad_case(ns, build)

    def reuse(ns):
        def build(g):
            a = g.normal(size=(5,))
            return ([a], lambda ns, t: ns["total"](ns["mul"](t[0], ns["mul"](t[0], t[0]))),
                    lambda t: (t[0] * t[0] * t[0]).sum())
        return _m1_grad_case(ns, build)

    def matmul(ns):
        def build(g):
            n, k, m = (int(v) for v in g.integers(2, 7, 3))
            a, b = g.normal(size=(n, k)), g.normal(size=(k, m))
            return ([a, b], lambda ns, t: ns["total"](ns["matmul"](t[0], t[1])), lambda t: (t[0] @ t[1]).sum())
        return _m1_grad_case(ns, build)

    def relu_chain(ns):
        def build(g):
            x, w1, w2 = g.normal(size=(4, 6)), g.normal(size=(6, 5)), g.normal(size=(5, 3))
            return ([x, w1, w2],
                    lambda ns, t: ns["total"](ns["matmul"](ns["relu"](ns["matmul"](t[0], t[1])), t[2])),
                    lambda t: (((t[0] @ t[1]).clamp(min=0)) @ t[2]).sum())
        return _m1_grad_case(ns, build)

    def diamond(ns):
        def build(g):
            x, w = g.normal(size=(3, 3)), g.normal(size=(3, 3))
            def mine(ns, t):
                h = ns["matmul"](t[0], t[1])
                return ns["total"](ns["mul"](ns["add"](h, ns["relu"](h)), h))
            return ([x, w], mine, lambda t: (((t[0] @ t[1]) + (t[0] @ t[1]).clamp(min=0)) * (t[0] @ t[1])).sum())
        return _m1_grad_case(ns, build)

    def training(ns):
        losses = ns["train_linear"](ns["Xd"], ns["Yd"])
        return len(losses) >= 10 and all(math.isfinite(v) for v in losses) and losses[-1] < 0.8 * losses[0]

    return [("addition and multiplication: gradients match autograd", add_mul),
            ("a tensor used several times: contributions add up", reuse),
            ("matrix multiply: gradients of both inputs", matmul),
            ("ReLU in a two-layer chain: every gradient", relu_chain),
            ("a graph with shared branches: backward order", diamond),
            ("training: finite losses that fall", training)]


def m1(ns):
    return _run("M1", _m1_checks(), ns)


# ---------------------------------------------------------------- M2: memory and roofline calculators
def _m2_checks():
    import torch
    from torch import nn

    def forward_time(ns):
        from torch.utils.flop_counter import FlopCounterMode

        g = _rng()
        sizes = [int(v) for v in g.integers(4, 400, int(g.integers(3, 6)))]
        batch = int(g.integers(1, 300))
        peak, bw = 10 ** g.uniform(10, 13), 10 ** g.uniform(9, 11)
        layers = [nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])]
        r = ns["mlp_forward_time"](sizes, batch, peak, bw, 4)
        if len(r["layers"]) != len(layers):
            return False
        x, total = torch.randn(batch, sizes[0]), 0.0
        for lay, mine in zip(layers, r["layers"]):
            with FlopCounterMode(display=False) as fc, torch.no_grad():
                y = lay(x)
            moved = sum(t.untyped_storage().nbytes() for t in (x, lay.weight, lay.bias, y))  # measured tensors
            tc, tm = mine["flops"] / peak, mine["bytes"] / bw
            if mine["flops"] != fc.get_total_flops() or mine["bytes"] != moved:
                return False
            if mine["bound"] != ("compute" if tc >= tm else "memory"):
                return False
            total += max(tc, tm)
            x = y
        return math.isclose(r["time_s"], total, rel_tol=1e-9)

    def intensity(ns):
        from torch.utils.flop_counter import FlopCounterMode

        g = _rng()
        for _ in range(3):
            m, k, n = (int(v) for v in g.integers(8, 200, 3))
            A, B = torch.randn(m, k), torch.randn(k, n)
            with FlopCounterMode(display=False) as fc:
                C = A @ B
            moved = sum(t.untyped_storage().nbytes() for t in (A, B, C))  # each tensor once, measured
            r = ns["matmul_intensity"](m, k, n, 4)
            if not (r["flops"] == fc.get_total_flops() and r["bytes"] == moved
                    and math.isclose(r["intensity"], r["flops"] / r["bytes"], rel_tol=1e-9)):
                return False
        return True

    def params(ns):
        g = _rng()
        for _ in range(5):
            sizes = [int(v) for v in g.integers(2, 300, int(g.integers(2, 6)))]
            layers = [nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])]
            if ns["mlp_params"](sizes) != sum(p.numel() for l in layers for p in l.parameters()):
                return False
        return True

    def measure_saved(a, b, c, batch):
        model = nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, c))
        params = {p.untyped_storage().data_ptr() for p in model.parameters()}
        kept = {}

        def pack(t):
            st = t.untyped_storage()
            if st.data_ptr() not in params:
                kept[st.data_ptr()] = st.nbytes()
            return t

        x, y = torch.randn(batch, a), torch.randint(0, c, (batch,))
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss = nn.functional.cross_entropy(model(x), y)
        return sum(kept.values())

    def saved(ns):
        g = _rng()
        a, b, c = (int(v) for v in g.integers(5, 300, 3))
        batch = int(g.integers(2, 200))
        measured = measure_saved(a, b, c, batch)
        return abs(ns["saved_activation_bytes"](a, b, c, batch) - measured) <= 0.01 * measured + 16

    def measure_static(a, b, c, make):
        model = nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, c))
        opt = make(model.parameters())
        model(torch.randn(4, a)).sum().backward()
        opt.step()
        w = sum(p.untyped_storage().nbytes() for p in model.parameters())
        gr = sum(p.grad.untyped_storage().nbytes() for p in model.parameters())
        st = sum(v.untyped_storage().nbytes() for s in opt.state.values() for v in s.values()
                 if torch.is_tensor(v) and v.dim() > 0)
        return w + gr + st

    def fits(ns):
        g = _rng()
        a, b, c = (int(v) for v in g.integers(16, 300, 3))
        per = measure_saved(a, b, c, 2) - measure_saved(a, b, c, 1)  # activation bytes per sample, measured
        for name, make in (("sgd", lambda p: torch.optim.SGD(p, lr=0.1)),
                           ("momentum", lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9)),
                           ("adam", lambda p: torch.optim.Adam(p, lr=0.1))):
            static = measure_static(a, b, c, make)
            limit = static + int(g.integers(0, 500)) * per + int(g.integers(0, per))
            want = (limit - static) // per
            if ns["max_batch"](limit, a, b, c, name) != want:
                return False
        tiny = measure_static(a, b, c, lambda p: torch.optim.Adam(p, lr=0.1)) // 2
        return ns["max_batch"](tiny, a, b, c, "adam") == 0

    return [("perceptron forward time: operations and bytes per layer, the binding roof", forward_time),
            ("matrix multiply: operations counted by the framework, bytes of the real tensors", intensity),
            ("parameters of random perceptrons", params),
            ("activations kept for the backward pass, measured with saved-tensor hooks", saved),
            ("largest batch under a limit, three optimisers, against measured memory", fits)]


def m2(ns):
    return _run("M2", _m2_checks(), ns)


# ---------------------------------------------------------------- M3: integer arithmetic and percentiles
def _m3_checks():
    def pack(ns):
        g = _rng()
        for n in (int(g.integers(1, 50)) * 2, int(g.integers(1, 50)) * 2 + 1):
            q = g.integers(0, 16, n)
            p = ns["pack4"](q)
            if p.dtype != np.uint8 or p.size != (n + 1) // 2:
                return False
            if not np.array_equal(np.asarray(ns["unpack4"](p, n)), q):
                return False
        lo_first = ns["pack4"](np.array([1, 0]))
        return int(lo_first[0]) == 1  # the first number sits in the low four bits

    def int8mm(ns):
        g = _rng()
        m, k, n = (int(v) for v in g.integers(4, 64, 3))
        k = max(k, 512)  # long rows: an 8-bit or 16-bit accumulator would overflow
        A, B = g.normal(size=(m, k)) * g.uniform(0.1, 10), g.normal(size=(k, n)) * g.uniform(0.1, 10)
        r = ns["int8_matmul"](A, B)
        if r["qA"].dtype != np.int8 or r["qB"].dtype != np.int8:
            return False
        if not np.issubdtype(np.asarray(r["acc"]).dtype, np.integer):
            return False
        exact = r["qA"].astype(np.int64) @ r["qB"].astype(np.int64)
        if not np.array_equal(np.asarray(r["acc"], dtype=np.int64), exact):  # no overflow, truly integer
            return False
        ref = A @ B
        return np.abs(r["C"] - ref).max() <= 0.03 * np.abs(ref).max()

    def pct(ns):
        g = _rng()
        for _ in range(20):
            s = g.lognormal(1.0, 0.8, int(g.integers(1, 400)))
            p = float(g.uniform(0, 100))
            if not math.isclose(ns["percentile"](s, p), float(np.percentile(s, p)), rel_tol=1e-9, abs_tol=1e-12):
                return False
        return True

    def compare(ns):
        g = _rng()
        a = list(g.uniform(9, 11, 5))
        shift = float(g.uniform(3, 5))
        overlap = list(np.array(a) + float(g.uniform(0.1, 0.9)) * (max(a) - min(a)))  # ranges still overlap
        return (ns["faster"](a, list(np.array(a) + shift)) == "a"
                and ns["faster"](list(np.array(a) + shift), a) == "b"
                and ns["faster"](a, overlap) is None)

    def boot(ns):
        g = _rng()
        f = ns["p99_interval"]
        small, big = g.lognormal(1.5, 0.6, 200), g.lognormal(1.5, 0.6, 5000)
        lo1, hi1 = f(small, 300, 5)
        lo2, hi2 = f(big, 300, 5)
        again = f(small, 300, 5)
        return (lo1 <= np.percentile(small, 99) <= hi1 and lo2 <= np.percentile(big, 99) <= hi2
                and (hi2 - lo2) < (hi1 - lo1) and tuple(again) == (lo1, hi1))

    return [("4-bit packing: half the bytes, exact round trip", pack),
            ("8-bit multiply: int8 inputs, exact integer accumulation, close to float", int8mm),
            ("percentile: equal to NumPy's on random samples", pct),
            ("comparing five runs: a claim only when the ranges separate", compare),
            ("p99 interval: covers the sample p99, narrows with more data, repeatable", boot)]


def m3(ns):
    return _run("M3", _m3_checks(), ns)
