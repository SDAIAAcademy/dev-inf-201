# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.9", "numpy>=2", "scikit-learn>=1.6", "matplotlib>=3.9", "pillow>=11", "fastapi>=0.115", "uvicorn>=0.34", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 4.4 · Ship, restrict or hold
#
# Day 4 · Session 4 (Two targets and a ship, restrict or hold decision) · 40 min · an addition to
# the entry's lab lines · **AI-tutor**: an assistant may explain an error or an idea; it does not
# write your code.
#
# Practice for the capstone on the other model: the row-order model, not the box reader. The
# operations lead's practice requirement sheet becomes a set of tests; a supplied results table
# for two coded targets is checked against it; each row gets ship, restrict or hold with its
# reason; you then measure the one-thread stand-in for the single-board target on this machine and
# decide again, and plan your capstone measurements.
#
# **Tasks**
# - [ ] 1 · Read the requirement sheet as tests (6 min)
# - [ ] 2 · Check the supplied results table against it (10 min)
# - [ ] 3 · Ship, restrict or hold for each target, with the reason (8 min)
# - [ ] 4 · Run the one-thread stand-in for a second target (8 min)
# - [ ] 5 · Plan your capstone measurements (8 min)
# - [ ] ✱ Stretch · Name the one measurement that would turn a hold into a ship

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
import torch
import mlsys_lab as U
import serving as S

print(U.machine())

# %% [markdown]
# ## 1 · The requirement sheet as tests
#
# The practice sheet, owned by the operations lead. A **must** decides ship, restrict or hold; a
# **should** is reported in the memo but does not decide. R-2 names a lower rate the service may
# be restricted to if the full rate fails.

# %%
REQUIREMENTS = [
    {"id": "R-1", "kind": "must", "what": "rows put in record order without one wrong box, on 256 held-out rows",
     "metric": "row_acc", "op": ">=", "value": 0.99},
    {"id": "R-2", "kind": "must", "what": "p99 latency at 20 rows per second, open loop (may restrict to 10 per second)",
     "metric": "p99_ms_at_20", "op": "<=", "value": 150, "restrict_metric": "p99_ms_at_10", "restrict_to": "at most 10 rows per second"},
    {"id": "R-3", "kind": "must", "what": "peak tensor memory of the model and its generation for 8 rows, MiB",
     "metric": "peak_mib", "op": "<=", "value": 4},
    {"id": "R-4", "kind": "should", "what": "energy per 1,000 rows, high end of the range",
     "metric": "J_per_1000_high", "op": "<=", "value": 100},
]

# %% [markdown]
# ✏️ **Exercise** · Test one requirement against a measured value: return whether it passes and the
# margin (how far inside the limit, positive when it passes, in the metric's unit).

# %%
def test(req, value):
    # BEGIN SOLUTION
    margin = value - req["value"] if req["op"] == ">=" else req["value"] - value
    return {"id": req["id"], "pass": margin >= 0, "margin": margin}
    # END SOLUTION

# %%
try:
    print(test(REQUIREMENTS[0], 0.995), test(REQUIREMENTS[1], 180))
except NotImplementedError:
    U.used_fallback("test")

def run_test(req, value):
    try:
        return test(req, value)
    except NotImplementedError:
        m = value - req["value"] if req["op"] == ">=" else req["value"] - value
        return {"id": req["id"], "pass": m >= 0, "margin": m}

# %% [markdown]
# ## 2 · The supplied results table
#
# Practice figures, written for this exercise in the shape of real results (not measured on your
# machine): the row-order model D-1 on the laptop CPU (LP-1) and on the single-board computer
# (SB-1), and a lighter variant D-2 on SB-1. ✏️ **Exercise** · Check every row against every
# requirement and return, for each row, its label and the list of test results.

# %%
RESULTS = [
    {"row": "D-1 on LP-1", "row_acc": 0.996, "p99_ms_at_20": 62, "p99_ms_at_10": 41, "peak_mib": 1.6, "J_per_1000_high": 80},
    {"row": "D-1 on SB-1", "row_acc": 0.996, "p99_ms_at_20": 310, "p99_ms_at_10": 140, "peak_mib": 1.6, "J_per_1000_high": 95},
    {"row": "D-2 on SB-1", "row_acc": 0.971, "p99_ms_at_20": 120, "p99_ms_at_10": 85, "peak_mib": 0.9, "J_per_1000_high": 55},
]

def check_all(results, reqs):
    # BEGIN SOLUTION
    return [{"row": res["row"], "tests": [run_test(q, res[q["metric"]]) for q in reqs]} for res in results]
    # END SOLUTION

# %%
try:
    checks = check_all(RESULTS, REQUIREMENTS)
except NotImplementedError:
    U.used_fallback("check_all")
    checks = [{"row": res["row"], "tests": [run_test(q, res[q["metric"]]) for q in REQUIREMENTS]} for res in RESULTS]
U.table([{"row": c["row"], **{t["id"]: ("pass" if t["pass"] else "FAIL") for t in c["tests"]}} for c in checks])

# %% [markdown]
# ## 3 · Ship, restrict or hold
#
# ✏️ **Exercise** · Decide for one row. **Ship** if every must passes. **Restrict** if the only
# must that fails has a restriction and the row passes it at the restricted level (R-2 at 10 rows
# per second): say the restriction. **Hold** otherwise. Return the decision, the reason in one
# sentence, and the shoulds that failed (the memo reports them).

# %%
def decide(result, tests, reqs):
    # BEGIN SOLUTION
    by_id = {q["id"]: q for q in reqs}
    failed = [t["id"] for t in tests if not t["pass"] and by_id[t["id"]]["kind"] == "must"]
    shoulds = [t["id"] for t in tests if not t["pass"] and by_id[t["id"]]["kind"] == "should"]
    if not failed:
        return {"decision": "ship", "reason": "every must passes", "should_failed": shoulds}
    if len(failed) == 1 and "restrict_metric" in by_id[failed[0]]:
        q = by_id[failed[0]]
        if run_test({**q, "metric": q["restrict_metric"]}, result[q["restrict_metric"]])["pass"]:
            return {"decision": "restrict", "reason": f"{q['id']} fails at the full rate and passes {q['restrict_to']}",
                    "restriction": q["restrict_to"], "should_failed": shoulds}
    return {"decision": "hold", "reason": "must failed with no restriction that fixes it: " + ", ".join(failed),
            "should_failed": shoulds}
    # END SOLUTION

# %%
def run_decide(result, tests):
    try:
        return decide(result, tests, REQUIREMENTS)
    except NotImplementedError:
        if "decide" not in U.FALLBACKS:
            U.used_fallback("decide")
        return {"decision": "not decided", "reason": "write decide() first", "should_failed": []}

decisions = [{"row": res["row"], **run_decide(res, c["tests"])} for res, c in zip(RESULTS, checks)]
U.table(decisions, ["row", "decision", "reason"])

# %% [markdown]
# ## 4 · The one-thread stand-in, measured here
#
# No single-board computer here: the course's stand-in is this machine limited to one model
# thread, with the memory meter. It is slower than a laptop, not a faithful single-board computer:
# say so wherever you use it. This lab serves the course's cached generate (not yours from Lab
# 4.2), so it stands alone.

# %%
torch.set_num_threads(1)
model = U.baseline_decoder()
row_acc = U.row_accuracy(model, n=256, gen=U.fallback.kv_generate)["rows"]
read, rec = U.make_rows(8, seed=U.SEED + 21)
with U.MemoryMeter(static_bytes=U.state_bytes(model)) as mm:
    U.fallback.kv_generate(model, U.prompt_of(read), U.ROW)
read64, _ = U.make_rows(64, seed=U.SEED + 7)
PAYLOADS = [{"rows": [row.tolist()]} for row in read64]
N = U.pick(200, 60)
p99 = {}
with S.Server(model="decoder", cache="on", threads=1, max_batch=8, max_wait_ms=2) as srv:
    S.load(srv.url + "/order", PAYLOADS, concurrency=2, n=20)
    for rate in (20, 10):
        res = S.load(srv.url + "/order", PAYLOADS, mode="open", rate=rate, n=N)
        p99[rate] = U.stats(res["latencies"])["p99_ms"] if not res["errors"] else float("inf")
standin = {"row": "D-1 on the SB-1 stand-in (this machine, one thread)", "row_acc": row_acc, "p99_ms_at_20": p99[20],
           "p99_ms_at_10": p99[10], "peak_mib": mm.peak_mib, "J_per_1000_high": None}
print(standin)

# %% [markdown]
# Energy was not measured here (Lab 4.3 shows how): R-4 is a should, so the decision can stand
# without it, and the memo says it is missing.

# %%
tests = [run_test(q, standin[q["metric"]]) for q in REQUIREMENTS if standin[q["metric"]] is not None]
measured_decision = {"row": standin["row"], **run_decide(standin, tests), "not_measured": ["R-4"]}
print(measured_decision)

# %% [markdown]
# The memo. The engineer recommends; the operations lead, who owns the requirement sheet,
# decides and signs. The engineer who measured does not also approve.

# %%
memo = ["# Ship, restrict or hold: the row-order model (practice)", "",
        "Recommended by: the ML systems engineer. Decision: the operations lead (to sign).", "",
        "| Row | Recommendation | Reason |", "|---|---|---|"]
memo += [f"| {x['row']} | {x['decision']} | {x['reason']} |" for x in decisions + [measured_decision]]
memo += ["", "Limits: the results table holds practice figures; the stand-in is this machine on one thread, "
         "not a single-board computer; energy was not measured on the stand-in."]
(U.WORK / "lab4_4_memo.md").write_text("\n".join(memo), encoding="utf-8")
print("\n".join(memo))

# %% [markdown]
# ## 5 · Plan your capstone measurements
#
# ✏️ **Exercise** · Return your plan for the capstone (labs/capstone/BRIEF.md): for each of your
# two targets, the estimate you will make first, the measurements (with the number of runs) and
# the run logs you will commit; and the per-class accuracy you will report. Your plan, your words.

# %%
def capstone_plan():
    # BEGIN SOLUTION
    return {
        "targets": {
            "LP-1 laptop CPU": {"estimate_first": "roofline time per box at batch 1 and 64, memory of weights and activations",
                                "measure": ["profiled step summary", "p50, p99, throughput: 5 runs, open loop at the required rate",
                                            "peak memory", "busy time per box for energy"],
                                "logs": ["benchmark run logs", "profiler summary"]},
            "SB-1 stand-in, one thread": {"estimate_first": "the same, with SB-1's figures, and the gap to the stand-in said",
                                          "measure": ["p50, p99, throughput: 5 runs at the required rate", "peak memory with the meter"],
                                          "logs": ["benchmark run logs"]},
        },
        "accuracy": "overall and per digit on the held-out test split, before and after each compression step",
        "energy": "range per 1,000 boxes with its source",
    }
    # END SOLUTION

try:
    plan = capstone_plan()
except NotImplementedError:
    U.used_fallback("capstone_plan")
    plan = None
U.save_log("lab4_4_decision", {"requirements": REQUIREMENTS, "practice_results": RESULTS, "checks": checks,
                               "decisions": decisions, "standin": standin, "standin_decision": measured_decision,
                               "plan": plan})

# %% [markdown]
# Machine-dependent: the stand-in's latencies depend on this machine and on what else it was
# doing; repeat the open-loop runs (five, as in Lab 3.4) before you trust a restrict.
#
# ## ✱ Stretch · From hold to ship
#
# For the row you held, name the one measurement or change that could turn it into a ship, and
# what result it would need.
#
# ## Check yourself
#
# 1. D-2 on SB-1 is faster and smaller than D-1 there. Why hold it?
#    <details><summary>Answer</summary>It fails a must on accuracy, and no restriction of rate or load fixes accuracy. A faster wrong answer is not a service.</details>
# 2. D-1 on SB-1 fails R-2 at 20 rows per second. Why is restrict, not hold, the answer?
#    <details><summary>Answer</summary>The sheet allows a restriction for R-2 and the row meets it at 10 rows per second: the service can run with a rate cap that operations enforces, and the memo says so.</details>
# 3. Why does the engineer who measured not sign the decision?
#    <details><summary>Answer</summary>Segregation of duties: the person who produced the evidence should not also be the one who accepts it. The operations lead owns the requirement and the risk, and decides.</details>
#
# ## Carry forward
#
# The capstone asks for the same on the box reader: the requirement sheet in `labs/capstone/`,
# two targets, the evidence, and a memo you defend in ten minutes.
