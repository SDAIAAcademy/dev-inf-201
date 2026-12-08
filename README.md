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

The whole course follows one case: **the field survey contractor (fictional)**, a private
contractor that runs paper-based field counts in one unnamed region. Enumerators write counts in
digit boxes on tally sheets. **The box reader**, a small classifier, reads each scanned box on the
office laptop and at the scanning station; **the row-order model**, a small decoder-only
transformer, puts a row of readings back in record order for the operations dashboard.

The contractor, its region and its people have no names. Hardware targets are codes (`LP-1` the
laptop, `NB-1` the free notebook GPU, `SB-1` the single-board computer, and `MC-1` and `DC-1` on
Day 1), and so are workloads (`W-`), requirements (`R-` in the labs, `C-` in the capstone),
variants (`E-`) and decisions (`D-`). People appear only as roles: the ML systems engineer, the
operations lead and the scanning-station technician.

The boxes are public data: the UCI Optical Recognition of Handwritten Digits (CC BY 4.0), in the
copy of 1,797 boxes that ships with scikit-learn. They are loaded at run time and never committed.
The course's training split keeps only about a third of the 8s, so that compression has a minority
class to hurt. The rows of the row-order model are synthetic, made from a fixed seed. Nothing
is downloaded and no lab calls a model over an API.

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

**Submission:** Individual. A public GitHub repository link: one model (the box reader or a
variant of it) taken to two targets, the laptop CPU and either the free notebook GPU or a provided
single-board computer, with the estimate for each target, committed profiler summaries and run
logs, a benchmark report (median and 99th-percentile latency, throughput and variance over five
runs, the conditions stated) and a ship, restrict or hold memo with an energy estimate and
per-class accuracy. The defence is ten minutes: five of talk, then five in which the assessor names
one benchmark of the repository to re-run live and asks about its result.

The brief, the requirement sheet (`C-1` to `C-6`) and the templates for the report and the memo
are in [labs/capstone/](labs/capstone/BRIEF.md). If a participant has neither a notebook GPU nor a
board, the course's stand-in for `SB-1` (the laptop on one model thread, with the course's memory
meter) is accepted with the trainer's agreement, and the memo must say that the stand-in is not
the board.

### Capstone rubric

The entry names a five-criterion rubric and leaves the criteria and weights open; the course sets
them. Each criterion is marked once, on its own evidence: a missing per-class table is marked under
the third criterion only, a missing energy range under the fifth only.

| Criterion | Weight | Marked on |
|---|---|---|
| The requirement sheet is met, or the gap is measured, on both targets: latency, memory and accuracy against each line | 25 | the report's line-by-line table for `C-1` to `C-5` on both targets |
| Benchmark method: warm-up, fixed inputs, repetitions, median and 99th percentile, throughput, variance over five runs, conditions stated | 20 | the benchmark logs and the report's method section |
| Compression or acceleration choices, each measured, with overall and per-class accuracy before and after | 20 | the variants' logs and the per-digit table |
| Estimate before measurement: a roofline and memory estimate for each target, with the gap explained | 15 | the estimate sheets, committed before the first measurement (the commit history shows it) |
| Decision memo: ship, restrict or hold per target, energy estimate, limits stated honestly | 20 | `MEMO.md`, including `C-6` and the two roles |

The capstone is marked out of 100 and weighs 40% of the course mark. The oral defence is the
entry's separate 10% and is not a rubric criterion; the course marks it out of 10: 4 for the live
re-run (the same command and method, the result read against the reported spread), 3 for the
answer on the requirement that decided the constrained target, and 3 for the answer on the gap
between estimate and measurement. The mark bands are in the trainer pack.

## Prerequisites

- FND-PRG-101 Python Programming for Data and AI
- FND-AIC-101 How Machine Learning Works
- Writes Python with array libraries from a terminal and a notebook
- Has trained a small neural network in a deep learning framework
- Explains processors, memory hierarchy and accelerators at the level of FND-PRG-105
- Linear algebra and probability at the level of FND-MTH-101 and FND-MTH-103

## Hours

The entry's hours, minute by minute: instruction 9 h (540 min), lab 11 h (660), guided self-study
8 h (480), assessment 2 h (120), capstone 6 h (360); 36 h in all.

| Part | Minutes | Plan |
|---|---|---|
| Instruction | 540 | 135 a teaching day: the `data-minutes` of each day's slides add up to 135 (`node academy.mjs check` verifies them) |
| Labs | 660 | 165 a teaching day: Day 1 40 + 40 + 45 + 40; Day 2 40 + 40 + 45 + 40; Day 3 40 + 45 + 40 + 40; Day 4 40 + 45 + 40 + 40 |
| Guided self-study | 480 | pre-work 120 (set up and run a first cell 20, module M1 70, reading on rooflines and the memory hierarchy 30); after Day 1 45 (stretch items and the day's practice questions); module M2 60 after Day 2; module M3 60 after Day 3; capstone plan 45; the tracked follow-up task 150 |
| Assessment | 120 | the supervised AI-off check, two parts of 60: Part A before Day 2, Part B before Day 4 |
| Capstone | 360 | tracked build 120, between Day 4 and the capstone day; capstone day 240: opening 10, final preparation 40, twelve defences of 10 with 2-minute changeovers 144, review 26, follow-up brief 20 |

Each teaching day is 300 minutes of class time (135 + 165), breaks not included. The capstone day
plan assumes a cohort of twelve; with fewer participants the time goes to the review.

## Assessment

As the catalog entry sets it:

- Supervised estimation check without AI assistance (15%)
- Graded labs and auto-graded modules (35%)
- Capstone on a five-criterion rubric (40%)
- Oral defence (10%)

**Passing:** 70% overall, with at least 60% on the capstone and on the supervised check

**Authenticity:** Committed profiler traces and run logs, and a live defence in which the participant re-runs a benchmark the assessor selects

**Certificate:** completion with assessed work

The entry leaves the split of the 35% open; the course sets it:

| Item | Weight | Marked on |
|---|---|---|
| Lab 1.3 Predict, then profile, a training step | 5% | the run log and the estimate sheet |
| Lab 2.3 Fit a training run into a fixed memory limit | 5% | the run log and the budget table |
| Lab 3.2 Quantise, prune and distil the classifier and plot the Pareto frontier | 5% | the run log, the Pareto chart and the per-class table |
| Lab 3.3 Speed up a matrix multiply by vectorising, tiling and compiling | 5% | the run log and the ladder chart |
| Lab 4.2 Serve a small transformer with batching and a key-value cache, and load-test it | 5% | the run log and the participant's own `artifacts/my_generate.py` |
| Module M1 A tensor with gradients | 3% | the auto-grader's share of checks passed |
| Module M2 Memory and roofline calculators | 3% | the auto-grader's share of checks passed |
| Module M3 Integer arithmetic and percentiles | 4% | the auto-grader's share of checks passed |

The graded labs are the entry's five lab lines; the other eleven labs are additions and are not
graded. Each graded lab is marked out of 5: 3 for the run log, shared equally over its exercises,
where an exercise done by the course's safety net earns nothing (the run log records every safety
net used); 2 for the participant's answer when the trainer asks them, in class, to explain one
step of their own code. `assessments/bank.json` holds 49 practice questions, six to eleven for each
outcome; they are not part of the grade.

**How module marks are collected.** The participant sends their own module notebook by the
deadline. The trainer runs it from the top with the course's `labs/selfstudy/grade.py`, which
draws fresh random inputs on every run and compares the participant's functions with independent
oracles (the framework's automatic differentiation, measured tensors and optimisers, NumPy). The
mark is the share of checks passed on the trainer's run, times the module's weight. Participants
may run the grader as often as they like before they send it: it prints only pass or FAIL per
check, never an expected value.

**What a copied solution earns.** The lab solutions are public in `labs/solutions/`, and the
safety nets in `labs/mlsys_lab.py` (`fallback`) hold the same code for many exercises, Lab 4.2's
key-value cache among them. The run log records only the exercises that were left unwritten, so a
participant who pastes a solution into the exercise cells gets a clean run log. Nothing in the log
tells a pasted solution from the participant's own. A copy therefore earns the run log's 3 of 5
points in every graded lab: 15% of the course mark over the five labs. Two things stand against
copying. The other 2 points of each graded lab (10% of the course mark) are for explaining, in
class, one step of the participant's own code. The items a copy cannot help with, the supervised
check, the capstone with its live re-run and the oral defence, carry 65% of the mark, with a 60%
floor on the check and on the capstone.

The module solutions are not public (they are in the trainer pack), and the grader stores no
answer. Its oracles are code, though: those of M2's last two tasks (saved activations, largest
batch) measure the answer and could be pasted as one, and M3's percentile check passes a call to
`np.percentile`, which the module forbids. The trainer reads those three functions in each
notebook a participant sends.

## AI policy

As the catalog entry sets it: AI-off for the supervised check and first attempts at memory and
roofline estimates. AI-tutor in labs and self-study modules. AI-full in the capstone, defended
live.

The first attempts at memory and roofline estimates are marked 🚫 **AI-off** in the labs: Lab 1.2
task 3 (arithmetic intensity by hand), Lab 1.3 task 1 (the estimate sheet), Lab 2.2 tasks 1 and 2
(the memory budget), Lab 2.3 task 2 (the budget table) and Lab 4.2 task 3 (the cache's bytes).
Everything else in the labs and modules is AI-tutor: an assistant may explain an error or an idea;
it does not write the code.

## Responsible use

As the catalog entry sets it: Covers the cost of compression to minority classes, energy per inference and honest reporting of limits: participants report per-class accuracy before and after quantisation, and the capstone memo states its energy estimate. All data is public.

Lab 3.1 quantises the box reader and reports per-digit accuracy before and after, with the
resolution of one box per digit; Lab 3.2 puts the per-class table beside the Pareto chart for every
variant. The training split keeps only about a third of the 8s, so the minority class is there to
be hurt. Lab 4.3 measures joules per 1,000 boxes as a range, from a power counter where the system
has one and otherwise from a stated assumption, and says which. The capstone's requirement `C-6`
and the memo template ask for the energy estimate with its source, and the memo's limits section
asks what the evidence does not show. The digits are public (CC BY 4.0); the rows are synthetic.

## Self-study modules

The entry's "auto-graded notebooks" are three modules in [labs/selfstudy/](labs/selfstudy/), each
AI-tutor, auto-graded by `grade.py`:

- **M1 A tensor with gradients** (pre-work, 70 min): a tensor class with addition,
  multiplication, matrix product, ReLU, a sum, backward, and a linear model trained with it.
- **M2 Memory and roofline calculators** (after Day 2, 60 min): a roofline time for a perceptron,
  the intensity of a matrix product, parameter counts, saved activations and the largest batch
  that fits.
- **M3 Integer arithmetic and percentiles** (after Day 3, 60 min): 4-bit packing, an 8-bit matrix
  product with a 32-bit accumulator, percentiles, a comparison of two timing samples and a
  bootstrap interval for p99.

TinyTorch, the other example the entry names, is optional further reading: its material is under a
non-commercial licence, so the course links to it and reuses none of it.

## What is not written, and what did not run

- **Written, not public: the supervised check.** Parts A and B with their key are in the trainer
  pack. The practice bank is not the paper and shares no problem with it.
- **Not written: graded-lab variants.** The five graded labs are marked on the published
  notebooks; see *Assessment* for what stands against copying.
- **Not written: a capstone reference solution.** The requirement sheet was calibrated against
  the reference box reader; the calibration script and its run are in the trainer pack.
- **Ran end to end:** all sixteen solution notebooks, in full mode, and all sixteen participant
  notebooks (exercises not done, so the safety nets ran), on Windows (x86-64) with 14 logical CPUs,
  Python 3.12 and the framework on the processor; the three module solutions against the grader
  (all checks pass). Timings in run logs come from a machine shared with other work and are
  labelled machine-dependent.
- **Not run: anything on a GPU.** The CUDA branches of the helpers (allocator counters, mixed
  precision in float16, board power in Lab 4.3's stretch item) were not run: the build machine has
  no GPU.
- **Not run: the compiler's default backend.** The build machine has no C++ compiler, so Lab 2.1
  ran with the capture-only `aot_eager` backend; the `inductor` branch did not run.
- **Not run: the power counter branch.** Lab 4.3 reads `/sys/class/powercap` on Linux where it
  exists; the build machine is Windows, so the lab ran on the stated power assumption.
- **Not run: Google Colab.** The first cell's clone-and-install branch and the serving labs'
  server process on Colab were not run there.
- **Not run: a real single-board computer.** `SB-1` in the labs is the stand-in described above.

## Trainer pack

Kept outside this repository, so that what is marked stays private: the supervised check (Parts A
and B) with its key and a check that its numbers appear nowhere in the public material; the mark
bands of the capstone rubric and the oral defence; the calibration script and run of the
capstone's requirement sheet; and the solutions of modules M1 to M3. Ask the course owner for it.

## This course's own choices

Where the entry is silent, the course decides; these are its own rules, not the entry's:

- The case, its coded targets and roles, and the planted minority class.
- Sixteen sessions from the entry's fourteen topics: "Training memory and mixed precision" is
  taught as two sessions (training memory; mixed precision and activation checkpointing), and
  Day 4 adds a session on two targets and the ship, restrict or hold decision, which prepares the
  capstone. "Tensors, operators and automatic differentiation" is taught on Day 1 and "Benchmark
  hygiene and percentiles" on Day 3, so that each day has four sessions. The day titles are the
  course's own.
- Labs of 40 or 45 minutes, not the usual 25: the entry's 11 hours of lab spread over sixteen
  sessions.
- Labs 1.1, 1.2, 1.4, 2.1, 2.2, 2.4, 3.1, 3.4, 4.1, 4.3 and 4.4 are additions to the entry's lab
  lines and say so in their summaries.
- The capstone rubric's criteria and weights, the oral defence's marks, the split of the 35% over
  five labs and three modules, and the marking of a graded lab (3 for the run log, 2 for the
  explanation).
- The defence's ten minutes split five and five.
- The stand-in for the single-board computer (the laptop on one model thread with the course's
  memory meter) and the course's memory meter on the processor (the CUDA allocator's counters on a
  GPU).
- The load generator in `labs/serving.py` is the course's own (threads and keep-alive
  connections); Locust and k6 are the entry's tool examples, named in Day 4's notes and not required.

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

### Performance models and estimates

- [Williams, Waterman and Patterson, Roofline: an insightful visual performance model for multicore architectures, Communications of the ACM 52(4), 2009](https://doi.org/10.1145/1498765.1498785)
- [MLSys·im, the analytical modelling tool of the Machine Learning Systems book](https://mlsysbook.ai/mlsysim/)
- [Machine Learning Systems (open book) and its TinyTorch modules (further reading; non-commercial licence, not reused here)](https://mlsysbook.ai/)
- [TinyTorch, build-it-yourself framework modules](https://mlsysbook.ai/tinytorch/)

### Frameworks, profiling and compilation

- [PyTorch 2.15 documentation: torch.profiler](https://docs.pytorch.org/docs/2.15/profiler.html)
- [PyTorch 2.15 documentation: automatic mixed precision](https://docs.pytorch.org/docs/2.15/amp.html)
- [PyTorch 2.15 documentation: activation checkpointing](https://docs.pytorch.org/docs/2.15/checkpoint.html)
- [PyTorch 2.15 documentation: autograd mechanics and saved tensor hooks](https://docs.pytorch.org/docs/2.15/notes/autograd.html)
- [PyTorch 2.15 documentation: torch.utils.data (loader workers, Windows note)](https://docs.pytorch.org/docs/2.15/data.html)
- [PyTorch tutorial: introduction to torch.compile](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
- [torchao, the framework's quantisation and sparsity library](https://docs.pytorch.org/ao/stable/index.html)
- [JAX documentation](https://docs.jax.dev/en/latest/)
- [Numba: a five-minute guide](https://numba.readthedocs.io/en/stable/user/5minguide.html)
- [py-spy, a sampling profiler for Python](https://github.com/benfred/py-spy)
- [Linux perf wiki](https://perfwiki.github.io/main/)

### Memory, compression and acceleration

- [Micikevicius and others, Mixed Precision Training, ICLR 2018 (arXiv 1710.03740)](https://arxiv.org/abs/1710.03740)
- [Chen and others, Training Deep Nets with Sublinear Memory Cost (arXiv 1604.06174)](https://arxiv.org/abs/1604.06174)
- [Jacob and others, Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference (arXiv 1712.05877)](https://arxiv.org/abs/1712.05877)
- [Han and others, Learning both Weights and Connections for Efficient Neural Networks (arXiv 1506.02626)](https://arxiv.org/abs/1506.02626)
- [Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network (arXiv 1503.02531)](https://arxiv.org/abs/1503.02531)

### Benchmarks, queueing and serving

- [MLPerf Inference rules (MLCommons inference policies)](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
- [Little, A Proof for the Queuing Formula: L = λW, Operations Research 9(3), 1961 (cited from its publisher's record; full text not opened)](https://doi.org/10.1287/opre.9.3.383)
- [Dean and Barroso, The Tail at Scale, Communications of the ACM 56(2), 2013 (cited from its abstract page; full text not opened)](https://research.google/pubs/the-tail-at-scale/)
- [Yu and others, Orca: A Distributed Serving System for Transformer-Based Generative Models, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Kwon and others, Efficient Memory Management for Large Language Model Serving with PagedAttention (arXiv 2309.06180)](https://arxiv.org/abs/2309.06180)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Locust, load testing in Python](https://locust.io/)
- [Grafana k6 documentation](https://grafana.com/docs/k6/latest/)

### Energy

- [Luccioni, Jernite and Strubell, Power Hungry Processing: Watts Driving the Cost of AI Deployment? (arXiv 2311.16863)](https://arxiv.org/abs/2311.16863)
- [Linux kernel documentation: the power capping framework (powercap, energy_uj)](https://docs.kernel.org/power/powercap/powercap.html)

### Data and platforms

- [Alpaydin and Kaynak, Optical Recognition of Handwritten Digits, UCI Machine Learning Repository (CC BY 4.0)](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
- [scikit-learn: load_digits, the bundled copy of the UCI digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [Google Colab FAQ (free GPU availability and limits)](https://research.google.com/colaboratory/faq.html)
<!-- /academy:sources -->
