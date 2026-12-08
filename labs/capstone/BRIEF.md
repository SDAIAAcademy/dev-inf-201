# Capstone brief: one model, two targets, one decision

DEV-INF-201 · individual · AI-full, defended live · 40% of the course mark, plus the oral defence (10%)

## The request

The field survey contractor's operations lead wants the box reader served for the scanning
station and the office. Your job, as the ML systems engineer, is to take one model (the box
reader, or a variant of it you made and measured) to **two targets**, measure it against the
requirement sheet ([REQUIREMENTS.md](REQUIREMENTS.md)), and recommend **ship, restrict or hold**
for each target in a one-page memo. The operations lead decides; you recommend and defend.

## The two targets

1. **LP-1, the laptop CPU**: your own laptop. Required.
2. One of:
   - **NB-1, the free notebook GPU** (a hosted notebook with a free GPU; availability and GPU type
     vary, so record what you got);
   - **SB-1, a single-board computer**, if your trainer provides one.

If neither second target is available to you, agree it with your trainer and use the course's
stand-in (this laptop on one model thread, with the memory meter). The memo must then say that
the stand-in is not the board, and what that leaves unknown. The rubric is the same.

## What to do

1. **Estimate first.** For each target: a roofline time per box at batch 1 and at your serving
   batch, and a memory estimate (weights, activations, any cache). Commit the estimate before
   you measure.
2. **Profile.** A profiler summary of inference (and, if you retrain, of one training step):
   where the time goes. Commit the summary or the trace. The framework writes the file's full path into a
   trace; `mlsys_lab.export_trace` keeps only the file name, so use it (or remove the path) before
   you commit one.
3. **Compress or accelerate, and measure.** At least one choice from the course (quantisation,
   pruning, distillation, batching, compilation, a faster kernel), with overall and per-digit
   accuracy before and after, and its size and latency.
4. **Serve and benchmark.** On each target: warm-up, fixed inputs, p50 and p99 latency and
   throughput at the requirement's rate, open loop, **five runs**, the spread between runs and the
   conditions written down ([BENCHMARK_TEMPLATE.md](BENCHMARK_TEMPLATE.md)).
5. **Energy.** Joules per 1,000 boxes on each target, as a range, with the source of the power
   figure (a counter or a stated assumption), whole-machine and incremental.
6. **Decide.** The memo ([MEMO_TEMPLATE.md](MEMO_TEMPLATE.md)): ship, restrict or hold for each
   target, the evidence per requirement, the limits, what would change the answer, and who
   recommends and who decides (two different roles).

## What to submit

A link to a **public GitHub repository** before the capstone day, with:

| Path | What |
|---|---|
| `README.md` | What the repository is, and **one command per benchmark** to re-run it |
| `estimates/` | The estimate sheet for each target, committed before the measurements |
| `profiles/` | Profiler summaries or traces |
| `logs/` | The run logs (JSON) of every benchmark, accuracy and energy run |
| `REPORT.md` | The benchmark report |
| `MEMO.md` | The decision memo |

Data: the public digits (UCI Optical Recognition of Handwritten Digits, CC BY 4.0, through
scikit-learn), loaded at run time. Do not commit the data. You may copy the course's helpers
(`labs/mlsys_lab.py`, `labs/serving.py`); say so in your README.

**The live re-run.** In the defence the assessor names one benchmark of your repository and you
re-run it. Make each benchmark runnable with one command in about two minutes (a shorter run of
the same method is fine; say how it differs) and rehearse it.

## AI policy

AI-full: an assistant may write code and text with you. You must be able to explain every line
of the memo and every number in it, and re-run any benchmark on request: the defence is the
check.

## The defence: ten minutes

- **Five minutes of talk:** the decision per target and the evidence that carries it.
- **Five minutes with the assessor:** one benchmark re-run live, chosen by the assessor, and
  questions on its result and on your memo.

## How it is marked

| Criterion | Weight |
|---|---|
| The requirement sheet is met, or the gap is measured, on both targets: latency, memory and accuracy against each line | 25 |
| Benchmark method: warm-up, fixed inputs, repetitions, median and 99th percentile, throughput, variance over five runs, conditions stated | 20 |
| Compression or acceleration choices, each measured, with overall and per-class accuracy before and after | 20 |
| Estimate before measurement: a roofline and memory estimate for each target, with the gap explained | 15 |
| Decision memo: ship, restrict or hold per target, energy estimate, limits stated honestly | 20 |

The capstone is 40% of the course mark and you need at least 60% on it to pass the course. The
oral defence is marked on its own (10%).
