---
course: "Machine Learning Systems on One Machine"
code: "DEV-INF-201"
version: "2027.1.0"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-inf-201/index.html"
---

# Machine Learning Systems on One Machine

أنظمة تعلم الآلة على جهاز واحد

AI Engineering Track · 4 teaching days + capstone day · 36 hours · Level 200

Estimate, then measure, then optimise one model's time and memory on a single machine, and serve it to a stated requirement

Participants follow one small model from data to a served endpoint on a single machine and account for its time and memory. They estimate a workload with simple performance models, profile training and inference, fit a run into a memory limit, compress and accelerate the model, benchmark it honestly and serve it under load. Labs use a laptop CPU, a free notebook GPU and public data.

**Who it is for:** Practitioners. Machine learning, MLOps and platform engineers and solution architects who run models on single machines, shared accelerator clusters, data centres or devices.

**Format:** Intensive: 4 teaching days and a capstone day, with guided pre-work and a tracked follow-up task

## The case study

**The field survey contractor (fictional).** A private contractor that runs paper-based field counts in one unnamed region: enumerators write counts in digit boxes on tally sheets, and a small classifier, the box reader, reads each scanned box on the office laptop and on a single-board computer at the scanning station; a small decoder-only transformer, the row-order model, re-orders rows of readings for the operations dashboard. The boxes are public data (the UCI handwritten digits that ship with scikit-learn, CC BY 4.0, loaded at run time and never committed) and the rows are synthetic; the company, its region, targets and people have no names, only roles and codes.

## The course

### Day 1: Estimates first

Slides: https://sdaiaacademy.github.io/dev-inf-201/slides/day1.md

- **Session 1: Deployment paradigms from data centre to microcontroller**
  - Compare five deployment targets by memory, compute, bandwidth and power
  - Compute a model's weight and activation memory and check it fits a target
  - Bound the time per prediction from compute alone and compare it with a measurement
  - [Lab 1.1: Place the box reader on five targets (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D1_1.ipynb)
- **Session 2: Roofline model and arithmetic intensity**
  - Measure a machine's compute roof and bandwidth roof
  - Compute the arithmetic intensity of a kernel by hand
  - Predict a kernel's time from the roofline and check it
  - [Lab 1.2: Measure your roofs and place three kernels (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D1_2.ipynb)
- **Session 3: Finding the binding constraint first**
  - Name whether data, algorithm or machine binds a described workload
  - Profile a training step with labelled regions
  - Split step time into data loading, compute and memory traffic and explain the gap from the estimate
  - [Lab 1.3: Predict, then profile, a training step (45 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D1_3.ipynb)
- **Session 4: Tensors, operators and automatic differentiation**
  - Read a tensor's shape, strides and storage and tell a view from a copy
  - Count the operations of a backward pass against its forward pass
  - Measure what automatic differentiation keeps for the backward pass
  - [Lab 1.4: Inside one training step (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D1_4.ipynb)

### Day 2: Frameworks and training

Slides: https://sdaiaacademy.github.io/dev-inf-201/slides/day2.md

- **Session 1: Eager execution, graph capture and compilation**
  - Measure the fixed cost of one eager operator call
  - Capture a model as a graph and list its operators
  - Measure the first-call cost and the steady-state effect of compilation
  - [Lab 2.1: Eager overhead and a captured graph (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D2_1.ipynb)
- **Session 2: Training memory**
  - Budget the memory of weights, gradients and optimiser state
  - Budget the activations saved for the backward pass
  - Measure peak memory at three batch sizes and explain each gap
  - [Lab 2.2: A memory budget by hand, then measured (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D2_2.ipynb)
- **Session 3: Mixed precision and activation checkpointing**
  - Apply mixed precision and measure memory, time and loss
  - Apply activation checkpointing and choose where to cut the segments
  - Fit a training run under a fixed memory limit with a run log to prove it
  - [Lab 2.3: Fit a training run into a fixed memory limit (45 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D2_3.ipynb)
- **Session 4: Input pipelines and data loading**
  - Measure how much of a step waits for data
  - Remove per-item work by decoding once and transforming whole batches
  - Add worker processes and prefetching and find where they stop helping
  - [Lab 2.4: Feed the step (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D2_4.ipynb)

### Day 3: Compression, acceleration and honest benchmarks

Slides: https://sdaiaacademy.github.io/dev-inf-201/slides/day3.md

- **Session 1: Numerical formats and post-training quantisation with calibration**
  - Compare the range and rounding error of four number formats
  - Quantise weights per tensor and per channel and measure the error
  - Calibrate activation ranges and measure the accuracy of a quantised model
  - [Lab 3.1: Quantise by hand (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D3_1.ipynb)
- **Session 2: Pruning and distillation, with the accuracy cost measured**
  - Prune by magnitude and by channel and fine-tune briefly
  - Distil a smaller student from the box reader
  - Plot accuracy against size and latency and read the Pareto frontier with per-class accuracy
  - [Lab 3.2: Quantise, prune and distil the classifier and plot the Pareto frontier (45 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D3_2.ipynb)
- **Session 3: Vectorisation, tiling and operator fusion**
  - Measure a matrix multiply as written loops and as vectorised code
  - Reorder and tile the loops of a compiled multiply for the cache
  - Fuse an activation into one pass and measure the memory traffic saved
  - [Lab 3.3: Speed up a matrix multiply by vectorising, tiling and compiling (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D3_3.ipynb)
- **Session 4: Benchmark hygiene and percentiles**
  - Find what an unfair benchmark gets wrong
  - Measure latency percentiles with warm-up and fixed inputs
  - Report run-to-run variance over five runs with the conditions of the run
  - [Lab 3.4: A benchmark you can defend (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D3_4.ipynb)

### Day 4: Serving and the decision

Slides: https://sdaiaacademy.github.io/dev-inf-201/slides/day4.md

- **Session 1: Latency budgets and queueing under load**
  - Relate arrival rate, service time and waiting with Little's law
  - Measure latency percentiles under open-loop load at rising rates
  - Split an end-to-end latency budget and choose a safe arrival rate
  - [Lab 4.1: Find the knee (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D4_1.ipynb)
- **Session 2: Dynamic batching and key-value caching**
  - Implement a key-value cache for a small decoder and prove its output unchanged
  - Compute the cache's memory per request by hand and check it
  - Load-test a decoder served with dynamic batching and report median and 99th-percentile latency, throughput and variance over five runs
  - [Lab 4.2: Serve a small transformer with batching and a key-value cache, and load-test it (45 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D4_2.ipynb)
- **Session 3: Energy per inference; hand-off to DEV-OPS-201**
  - Estimate energy per thousand predictions from busy time and power
  - State the uncertainty of an energy estimate
  - Prepare a hand-off sheet for the operations team
  - [Lab 4.3: Joules per box (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D4_3.ipynb)
- **Session 4: Two targets and a ship, restrict or hold decision**
  - Turn a requirement sheet into pass or fail tests
  - Decide ship, restrict or hold for each target with the evidence
  - Plan the capstone measurements on two targets
  - [Lab 4.4: Ship, restrict or hold (40 min)](https://sdaiaacademy.github.io/dev-inf-201/labs/D4_4.ipynb)

### Capstone: Capstone: one model, two targets, one decision

Slides: https://sdaiaacademy.github.io/dev-inf-201/slides/capstone.md

## Capstone

One model taken to two targets (laptop CPU, free notebook GPU or a provided single-board computer), with a benchmark report and a ship, restrict or hold memo, defended in ten minutes

**What you submit:** Individual. A public GitHub repository link: one model (the box reader or a variant of it) taken to two targets, the laptop CPU and either the free notebook GPU or a provided single-board computer, with the estimate for each target, committed profiler summaries and run logs, a benchmark report (median and 99th-percentile latency, throughput and variance over five runs, the conditions stated) and a ship, restrict or hold memo with an energy estimate and per-class accuracy. The brief and the requirement sheet are in labs/capstone/. The defence is ten minutes: five of talk, then five in which the assessor names one benchmark of the repository to re-run live and asks about its result.

**Rubric:**

- The requirement sheet is met, or the gap is measured, on both targets: latency, memory and accuracy against each line: 25%
- Benchmark method: warm-up, fixed inputs, repetitions, median and 99th percentile, throughput, variance over five runs, conditions stated: 20%
- Compression or acceleration choices, each measured, with overall and per-class accuracy before and after: 20%
- Estimate before measurement: a roofline and memory estimate for each target, with the gap explained: 15%
- Decision memo: ship, restrict or hold per target, energy estimate, limits stated honestly: 20%

## Outcomes

- **LO1** Compute a first-order time estimate with the roofline model and identify whether data, algorithm or machine binds the workload, given three described workloads with hardware figures (Applied) Evidence: an estimate sheet naming each binding constraint, within a factor of two of the reference
- **LO2** Measure where time goes in a training step and explain the gap from the estimate, given a small image classifier on a public dataset (Applied) Evidence: a profile report splitting step time into data loading, compute and memory traffic
- **LO3** Compute a training memory budget and apply mixed precision and activation checkpointing to fit a memory limit, given a model that runs out of memory at the target batch size (Applied) Evidence: a budget table and a run log with peak memory under the limit
- **LO4** Apply quantisation, pruning and distillation and measure accuracy, size and latency for each variant, given the trained classifier and a held-out test set (Applied) Evidence: a Pareto chart of at least four variants with overall and per-class accuracy
- **LO5** Prepare a fair benchmark with warm-up, repetitions, fixed inputs and latency percentiles, given a served model and a load generator (Applied) Evidence: a benchmark report with median and 99th-percentile latency, throughput and variance over five runs
- **LO6** Deliver a served model that meets a stated requirement on two hardware targets and defend a ship, restrict or hold decision, given a requirement sheet for latency, memory and accuracy (Performance) Evidence: a repository, a benchmark report and a decision memo defended live

## Tools

- **Deep learning framework:** PyTorch, JAX
- **From-scratch framework modules for self-study:** TinyTorch, the Academy's auto-graded notebooks
- **Analytical performance modelling:** MLSys·im, a roofline spreadsheet
- **Profiling:** the framework's profiler, py-spy, Linux perf
- **Serving and load generation:** FastAPI, Locust, k6

## Prerequisites

- FND-PRG-101 Python Programming for Data and AI
- FND-AIC-101 How Machine Learning Works
- Writes Python with array libraries from a terminal and a notebook
- Has trained a small neural network in a deep learning framework
- Explains processors, memory hierarchy and accelerators at the level of FND-PRG-105
- Linear algebra and probability at the level of FND-MTH-101 and FND-MTH-103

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

---

SDAIA Academy · AI Engineering Track · Machine Learning Systems on One Machine

Course version 2027.1.0 · engine 1.0.0 · built 2026-12-08 · commit 6c5328c
