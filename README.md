<!-- academy:title -->
# Machine Learning Systems on One Machine

أنظمة تعلم الآلة على جهاز واحد

AI Engineering Track · SDAIA Academy · DEV-INF-201 · Level 200

REPLACE: one line under the title: what participants can do after the course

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
| Day 1 | REPLACE: the theme of this unit, in a few words | REPLACE: the title of Session 1; REPLACE: the title of Session 2; REPLACE: the title of Session 3; REPLACE: the title of Session 4 | [`slides/day1.html`](slides/day1.html) |
| Day 2 | REPLACE: the theme of this unit, in a few words | REPLACE: the title of Session 1; REPLACE: the title of Session 2; REPLACE: the title of Session 3; REPLACE: the title of Session 4 | [`slides/day2.html`](slides/day2.html) |
| Day 3 | REPLACE: the theme of this unit, in a few words | REPLACE: the title of Session 1; REPLACE: the title of Session 2; REPLACE: the title of Session 3; REPLACE: the title of Session 4 | [`slides/day3.html`](slides/day3.html) |
| Day 4 | REPLACE: the theme of this unit, in a few words | REPLACE: the title of Session 1; REPLACE: the title of Session 2; REPLACE: the title of Session 3; REPLACE: the title of Session 4 | [`slides/day4.html`](slides/day4.html) |
| Capstone | Capstone project presentations |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**REPLACE: the name of the fictional organisation every lab works on.** REPLACE: two sentences on the case study and its synthetic data

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | REPLACE: what participants build in lab 1.1 | [`D1_1.ipynb`](labs/D1_1.ipynb) |
| 1.2 | Day 1 · Session 2 | REPLACE: what participants build in lab 1.2 | [`D1_2.ipynb`](labs/D1_2.ipynb) |
| 1.3 | Day 1 · Session 3 | REPLACE: what participants build in lab 1.3 | [`D1_3.ipynb`](labs/D1_3.ipynb) |
| 1.4 | Day 1 · Session 4 | REPLACE: what participants build in lab 1.4 | [`D1_4.ipynb`](labs/D1_4.ipynb) |
| 2.1 | Day 2 · Session 1 | REPLACE: what participants build in lab 2.1 | [`D2_1.ipynb`](labs/D2_1.ipynb) |
| 2.2 | Day 2 · Session 2 | REPLACE: what participants build in lab 2.2 | [`D2_2.ipynb`](labs/D2_2.ipynb) |
| 2.3 | Day 2 · Session 3 | REPLACE: what participants build in lab 2.3 | [`D2_3.ipynb`](labs/D2_3.ipynb) |
| 2.4 | Day 2 · Session 4 | REPLACE: what participants build in lab 2.4 | [`D2_4.ipynb`](labs/D2_4.ipynb) |
| 3.1 | Day 3 · Session 1 | REPLACE: what participants build in lab 3.1 | [`D3_1.ipynb`](labs/D3_1.ipynb) |
| 3.2 | Day 3 · Session 2 | REPLACE: what participants build in lab 3.2 | [`D3_2.ipynb`](labs/D3_2.ipynb) |
| 3.3 | Day 3 · Session 3 | REPLACE: what participants build in lab 3.3 | [`D3_3.ipynb`](labs/D3_3.ipynb) |
| 3.4 | Day 3 · Session 4 | REPLACE: what participants build in lab 3.4 | [`D3_4.ipynb`](labs/D3_4.ipynb) |
| 4.1 | Day 4 · Session 1 | REPLACE: what participants build in lab 4.1 | [`D4_1.ipynb`](labs/D4_1.ipynb) |
| 4.2 | Day 4 · Session 2 | REPLACE: what participants build in lab 4.2 | [`D4_2.ipynb`](labs/D4_2.ipynb) |
| 4.3 | Day 4 · Session 3 | REPLACE: what participants build in lab 4.3 | [`D4_3.ipynb`](labs/D4_3.ipynb) |
| 4.4 | Day 4 · Session 4 | REPLACE: what participants build in lab 4.4 | [`D4_4.ipynb`](labs/D4_4.ipynb) |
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
