<!-- academy:title -->
# Machine Learning Systems on One Machine

أنظمة تعلم الآلة على جهاز واحد

AI Engineering Track · SDAIA Academy · DEV-INF-201 · Level 200

Estimate, then measure, then optimise one model's time and memory on a single machine, and serve it to a stated requirement

Participants follow one small model from data to a served endpoint on a single machine and account for its time and memory. They estimate a workload with simple performance models, profile training and inference, fit a run into a memory limit, compress and accelerate the model, benchmark it honestly and serve it under load. Labs use a laptop CPU, a free notebook GPU and public data.

**Format:** Intensive: 4 teaching days and a capstone day, with guided pre-work and a tracked follow-up task

**Course page:** https://sdaiaacademy.github.io/dev-inf-201/
<!-- /academy:title -->

## Outcomes

| | Outcomes | Level | Evidence |
|---|---|---|---|
| LO1 | Compute a first-order time estimate with the roofline model and identify whether data, algorithm or machine binds the workload, given three described workloads with hardware figures | Applied | an estimate sheet naming each binding constraint, within a factor of two of the reference |
| LO2 | Measure where time goes in a training step and explain the gap from the estimate, given a small image classifier on a public dataset | Applied | a profile report splitting step time into data loading, compute and memory traffic |
| LO3 | Compute a training memory budget and apply mixed precision and activation checkpointing to fit a memory limit, given a model that runs out of memory at the target batch size | Applied | a budget table and a run log with peak memory under the limit |
| LO4 | Apply quantisation, pruning and distillation and measure accuracy, size and latency for each variant, given the trained classifier and a held-out test set | Applied | a Pareto chart of at least four variants with overall and per-class accuracy |
| LO5 | Prepare a fair benchmark with warm-up, repetitions, fixed inputs and latency percentiles, given a served model and a load generator | Applied | a benchmark report with median and 99th-percentile latency, throughput and variance over five runs |
| LO6 | Deliver a served model that meets a stated requirement on two hardware targets and defend a ship, restrict or hold decision, given a requirement sheet for latency, memory and accuracy | Performance | a repository, a benchmark report and a decision memo defended live |

<!-- academy:units -->
## Units

| Unit | Title | Sessions | Slides |
|---|---|---|---|
| Day 1 | Estimates first | Deployment paradigms from data centre to microcontroller; Roofline model and arithmetic intensity; Finding the binding constraint first; Tensors, operators and automatic differentiation | [`slides/day1.html`](slides/day1.html) |
| Day 2 | Frameworks and training | Eager execution, graph capture and compilation; Training memory; Mixed precision and activation checkpointing; Input pipelines and data loading | [`slides/day2.html`](slides/day2.html) |
| Day 3 | Compression, acceleration and honest benchmarks | Numerical formats and post-training quantisation with calibration; Pruning and distillation, with the accuracy cost measured; Vectorisation, tiling and operator fusion; Benchmark hygiene and percentiles | [`slides/day3.html`](slides/day3.html) |
| Day 4 | Serving and the decision | Latency budgets and queueing under load; Dynamic batching and key-value caching; Energy per inference; hand-off to DEV-OPS-201; Two targets and a ship, restrict or hold decision | [`slides/day4.html`](slides/day4.html) |
| Capstone | Capstone: one model, two targets, one decision |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**REPLACE: the name of the fictional organisation every lab works on.** REPLACE: two sentences on the case study and its synthetic data

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | Place the box reader on five targets | [`D1_1.ipynb`](labs/D1_1.ipynb) |
| 1.2 | Day 1 · Session 2 | Measure your roofs and place three kernels | [`D1_2.ipynb`](labs/D1_2.ipynb) |
| 1.3 | Day 1 · Session 3 | Predict, then profile, a training step | [`D1_3.ipynb`](labs/D1_3.ipynb) |
| 1.4 | Day 1 · Session 4 | Inside one training step | [`D1_4.ipynb`](labs/D1_4.ipynb) |
| 2.1 | Day 2 · Session 1 | Eager overhead and a captured graph | [`D2_1.ipynb`](labs/D2_1.ipynb) |
| 2.2 | Day 2 · Session 2 | A memory budget by hand, then measured | [`D2_2.ipynb`](labs/D2_2.ipynb) |
| 2.3 | Day 2 · Session 3 | Fit a training run into a fixed memory limit | [`D2_3.ipynb`](labs/D2_3.ipynb) |
| 2.4 | Day 2 · Session 4 | Feed the step | [`D2_4.ipynb`](labs/D2_4.ipynb) |
| 3.1 | Day 3 · Session 1 | Quantise by hand | [`D3_1.ipynb`](labs/D3_1.ipynb) |
| 3.2 | Day 3 · Session 2 | Quantise, prune and distil the classifier and plot the Pareto frontier | [`D3_2.ipynb`](labs/D3_2.ipynb) |
| 3.3 | Day 3 · Session 3 | Speed up a matrix multiply by vectorising, tiling and compiling | [`D3_3.ipynb`](labs/D3_3.ipynb) |
| 3.4 | Day 3 · Session 4 | A benchmark you can defend | [`D3_4.ipynb`](labs/D3_4.ipynb) |
| 4.1 | Day 4 · Session 1 | Find the knee | [`D4_1.ipynb`](labs/D4_1.ipynb) |
| 4.2 | Day 4 · Session 2 | Serve a small transformer with batching and a key-value cache, and load-test it | [`D4_2.ipynb`](labs/D4_2.ipynb) |
| 4.3 | Day 4 · Session 3 | Joules per box | [`D4_3.ipynb`](labs/D4_3.ipynb) |
| 4.4 | Day 4 · Session 4 | Ship, restrict or hold | [`D4_4.ipynb`](labs/D4_4.ipynb) |
<!-- /academy:labs -->

## Capstone

One model taken to two targets (laptop CPU, free notebook GPU or a provided single-board computer), with a benchmark report and a ship, restrict or hold memo, defended in ten minutes

**Submission:** REPLACE: what participants submit and how: a public repository link, or a shared folder for a course without code

## Prerequisites

- FND-PRG-101 Python Programming for Data and AI
- FND-AIC-101 How Machine Learning Works
- Writes Python with array libraries from a terminal and a notebook
- Has trained a small neural network in a deep learning framework
- Explains processors, memory hierarchy and accelerators at the level of FND-PRG-105
- Linear algebra and probability at the level of FND-MTH-101 and FND-MTH-103

<!-- academy:tools -->
## Tools

Each line is a capability; the examples are interchangeable.

- **Deep learning framework:** PyTorch, JAX
- **From-scratch framework modules for self-study:** TinyTorch, the Academy's auto-graded notebooks
- **Analytical performance modelling:** MLSys·im, a roofline spreadsheet
- **Profiling:** the framework's profiler, py-spy, Linux perf
- **Serving and load generation:** FastAPI, Locust, k6
<!-- /academy:tools -->

<!-- academy:sources -->
## Sources

- REPLACE: every source the course cites, with its address, in course.json under "sources"; this list is written from there
<!-- /academy:sources -->
