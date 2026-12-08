---
course: "Machine Learning Systems on One Machine"
code: "DEV-INF-201"
version: "2027.1.0"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-inf-201/"
---

# Machine Learning Systems on One Machine

Estimate, then measure, then optimise one model's time and memory on a single machine, and serve it to a stated requirement

Participants follow one small model from data to a served endpoint on a single machine and account for its time and memory. They estimate a workload with simple performance models, profile training and inference, fit a run into a memory limit, compress and accelerate the model, benchmark it honestly and serve it under load. Labs use a laptop CPU, a free notebook GPU and public data.

- **Audience:** Practitioners. Machine learning, MLOps and platform engineers and solution architects who run models on single machines, shared accelerator clusters, data centres or devices.
- **Prerequisites:** FND-PRG-101 Python Programming for Data and AI; FND-AIC-101 How Machine Learning Works; Writes Python with array libraries from a terminal and a notebook; Has trained a small neural network in a deep learning framework; Explains processors, memory hierarchy and accelerators at the level of FND-PRG-105; Linear algebra and probability at the level of FND-MTH-101 and FND-MTH-103
- **Case study:** The field survey contractor (fictional): A private contractor that runs paper-based field counts in one unnamed region: enumerators write counts in digit boxes on tally sheets, and a small classifier, the box reader, reads each scanned box on the office laptop and on a single-board computer at the scanning station; a small decoder-only transformer, the row-order model, re-orders rows of readings for the operations dashboard. The boxes are public data (the UCI handwritten digits that ship with scikit-learn, CC BY 4.0, loaded at run time and never committed) and the rows are synthetic; the company, its region, targets and people have no names, only roles and codes.

## Outcomes

- LO1 (Applied): Compute a first-order time estimate with the roofline model and identify whether data, algorithm or machine binds the workload, given three described workloads with hardware figures
- LO2 (Applied): Measure where time goes in a training step and explain the gap from the estimate, given a small image classifier on a public dataset
- LO3 (Applied): Compute a training memory budget and apply mixed precision and activation checkpointing to fit a memory limit, given a model that runs out of memory at the target batch size
- LO4 (Applied): Apply quantisation, pruning and distillation and measure accuracy, size and latency for each variant, given the trained classifier and a held-out test set
- LO5 (Applied): Prepare a fair benchmark with warm-up, repetitions, fixed inputs and latency percentiles, given a served model and a load generator
- LO6 (Performance): Deliver a served model that meets a stated requirement on two hardware targets and defend a ship, restrict or hold decision, given a requirement sheet for latency, memory and accuracy

## Day 1: Estimates first

Five targets, two roofs, one training step predicted and then profiled

#### [day1#title] Estimates first

*SDAIA Academy · Machine Learning Systems on One Machine*

Day 1: Five targets, two roofs, one training step predicted and then profiled

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DEV-INF-201

#### [day1#four-days-one-model] Four days follow one small model from data to a served endpoint; the fifth defends it

*The course at a glance*

- **Day 1 · Estimate.** Targets, the roofline, the binding constraint, what a training step is made of.
- **Day 2 · Train.** Overhead and compilation, the memory budget, mixed precision, the input pipeline.
- **Day 3 · Shrink.** Quantisation, pruning, distillation, faster kernels, a benchmark you can defend.
- **Day 4 · Serve.** Queues, batching, a key-value cache, energy, a ship, restrict or hold decision.

> **Capstone day.** One model taken to two targets, with a benchmark report and a ship, restrict or hold memo, defended in ten minutes.

#### [day1#ai-policy] Your first estimates are your own; then an assistant may tutor; the capstone is open

*How this course uses AI*

- **AI off.** The supervised estimation check, and your first attempt at every roofline and memory estimate (marked in the labs).
- **AI tutor.** In the labs and the self-study modules an assistant may explain an error or an idea. It does not write your solution.
- **AI full.** In the capstone any tool is allowed, and you defend every number live.

#### [day1#the-survey-contractor] A field survey contractor reads handwritten digit boxes on scanned tally sheets

*One case all week*

Enumerators write counts in boxes on paper. The sheets are scanned, and a small classifier, the box reader, reads every box.

- **The box reader.** Three convolutions and a small head; it must run on the office laptop and on a single-board computer at the scanning station.
- **The row-order model.** A small decoder-only transformer that re-orders a row of readings; served on Day 4.
- **Public data.** The UCI handwritten digits that ship with scikit-learn stand in for the scanned boxes.

#### [day1#setup-check] Clone, sync, run the first cell

*Lab environment*

1. Colab: open Lab 1.1 from the course page; the first cell clones the repository and installs the serving packages.
2. Laptop: clone, then `uv sync` in `labs/`. The first sync downloads the framework once.
3. No model key and no model download: every model is trained by the labs in seconds to minutes.

```bash
# file: terminal (laptop option)
git clone https://github.com/SDAIAAcademy/dev-inf-201
cd dev-inf-201/labs
uv sync
uv run jupyter lab
```

#### [day1#agenda] Estimates first

*Today*

- **Session 1 · Deployment paradigms from data centre to microcontroller**: The same model meets five targets; memory, compute, bandwidth and power decide where it can run
- **Session 2 · Roofline model and arithmetic intensity**: Two roofs, measured, and the arithmetic intensity that says which one a kernel hits
- **Session 3 · Finding the binding constraint first**: Data, algorithm or machine: estimate first, then profile one step and explain the gap
- **Session 4 · Tensors, operators and automatic differentiation**: What a framework builds when you call a layer, and what the backward pass costs and keeps

### Session 1: Deployment paradigms from data centre to microcontroller

#### [day1#s1] Deployment paradigms from data centre to microcontroller

*Session 1*

- Compare five deployment targets by memory, compute, bandwidth and power
- Compute a model's weight and activation memory and check it fits a target
- Bound the time per prediction from compute alone and compare it with a measurement

#### [day1#one-model-many-homes] The same model can live in a data centre, a laptop or a sensor, and each home changes the question

*Deployment paradigms*

1. **Cloud** Shared accelerators; pay per hour; the network sits between user and model
2. **Edge** A laptop or a single-board computer next to the work; no network needed
3. **Tiny** A microcontroller in a device; kilobytes of memory, milliwatts of power

- Moving right gives privacy, no network wait and low cost per prediction.
- Moving right takes away memory, compute and the freedom to update.

#### [day1#five-targets] Five classes of target span six orders of magnitude in compute and memory

*Orders of magnitude*

| Target | GFLOP/s | GB/s | Memory | Watts |
| --- | --- | --- | --- | --- |
| **DC-1** Data-centre accelerator | 60,000 | 2,000 | 40 GB | 400 |
| **NB-1** Free notebook GPU | 8,000 | 300 | 15 GB | 70 |
| **LP-1** Laptop CPU | 400 | 50 | 4 GB | 30 |
| **SB-1** Single-board computer | 30 | 4 | 1 GB | 6 |
| **MC-1** Microcontroller | 0.2 | 0.2 | 256 KB | 0.1 |

Peak compute, memory bandwidth, memory for the model and power. Round, illustrative figures for a class of device; not the figures of any product. The labs use this sheet.

#### [day1#fit-before-speed] Ask whether it fits before asking how fast it runs

*The first question*

- **Weights.** Parameters x bytes per number. Read once per batch.
- **Activations.** At inference, only the layer running now: its input and its output.
- **The runtime.** The framework itself, buffers, the operating system: often larger than a small model.

- **A parallel example.** A detector with 5 million parameters in float32 holds 20 MB of weights. Its largest layer at batch 1 reads a 2 MB input and writes a 2 MB output. It fits a 1 GB board easily, and no microcontroller with 512 KB.

#### [day1#bytes-per-number] Halving the bytes per number halves the weights, and often the time to move them

*Number formats*

| Item | Value |
| --- | --- |
| float32 | 4 bytes |
| float16, bfloat16 | 2 bytes |
| int8 | 1 byte |
| int4 | half a byte |

> **Smaller is not automatically faster.** A format is fast only where the target has a kernel for it: Day 3 measures this.

#### [day1#lower-bound] No target finishes faster than its compute or its memory allows

*The first estimate*

**t ≥ max( W / P , Q / B )** W operations, P peak compute; Q bytes moved, B bandwidth

At batch 1 every weight is read for one prediction, so Q is at least the weights.

- **The parallel detector on SB-1.** 2 GFLOP per image / 30 GFLOP/s = 67 ms. 20 MB of weights / 4 GB/s = 5 ms. The bound is 67 ms, set by compute: about 15 images a second at the very best.

> **A floor, not a forecast.** Real code adds fixed costs the bound leaves out.

#### [day1#what-limits-each] Each home has a limit that the table does not show

*Beyond the numbers*

- **Data centre, notebook GPU.** Cost per hour, a queue for the accelerator, a network between the user and the model; free notebook GPUs come and go.
- **Laptop, single-board computer.** Shared with everything else running, heat that throttles the clock, no accelerator or a small one.
- **Microcontroller.** No operating system to speak of, kilobytes of memory, integer arithmetic, an update means reflashing.

#### [day1#hierarchy-recap] Every byte a kernel uses comes from somewhere slower than the arithmetic unit

*Recap from FND-PRG-105*

1. **Registers** Used at the speed of arithmetic
2. **Caches** Kilobytes to megabytes; fast if the data is reused soon
3. **Main memory** Gigabytes; the bandwidth roof of this week
4. **Storage, network** Where data loading waits

#### [day1#check-fit-first] Where can this model run at all?

*Checkpoint*

**Question:** A keyword spotter has 300,000 parameters in float32. Its largest layer at batch 1 needs 0.5 MB for input and output together. Which targets of the sheet can hold it?

- A. All five, since 300,000 is a small number
- B. DC-1, NB-1, LP-1 and SB-1, but not MC-1
- C. Only DC-1 and LP-1
- D. Only DC-1 and NB-1, which have accelerators

#### [day1#lab-1-1] Place the box reader on five targets

Lab 1.1 · 40 min

Addition to the entry's lab lines. Count the box reader's parameters and operations, check which of five coded targets can hold it, bound its time per box on each, then measure it on your laptop.

[D1_1.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D1_1.ipynb)

- [ ] Count parameters and bytes at three number formats (6 min)
- [ ] Count the operations of one box with the framework's counter (7 min)
- [ ] Check memory fit on the five targets (8 min)
- [ ] Bound the time per box on each target (10 min)
- [ ] Measure on this laptop and compare with the bound (9 min)
- [ ] ✱ Stretch: Repeat the five-target table for the wide box reader and name the first target it no longer fits

### Session 2: Roofline model and arithmetic intensity

#### [day1#s2] Roofline model and arithmetic intensity

*Session 2*

- Measure a machine's compute roof and bandwidth roof
- Compute the arithmetic intensity of a kernel by hand
- Predict a kernel's time from the roofline and check it

#### [day1#two-roofs] Attainable speed is the lower of two roofs: compute, or bandwidth times intensity

*The roofline model*

**attainable = min( P , B x I )** P peak operations per second · B bytes per second · I operations per byte

- **Arithmetic intensity** I is a property of the kernel and its data reuse, not of the machine.
- Below the ridge point P / B, a kernel waits for memory; above it, for arithmetic.
- The model ignores everything else on purpose: that is why it is quick to use.

#### [day1#intensity-by-hand] Count the operations, count the bytes at the least, divide

*A worked example*

| Dot product of two float32 vectors, length n |  |
| --- | --- |
| Operations: one multiply and one add per element | 2n |
| Bytes read: two vectors of 4 bytes | 8n |
| Bytes written: one number | 4 |
| Intensity | 0.25 |

- **Rules for the count.** Every input read once, every output written once: the least traffic the algorithm allows. A real kernel can only move more.

> **Bytes, not elements.** Halving the format doubles the intensity of the same kernel.

#### [day1#ridge-point] The ridge point says how many operations per byte a kernel needs to keep the machine busy

*One number per machine*

- **8** LP-1: 400 / 50 FLOP per byte
- **27** NB-1: 8,000 / 300 FLOP per byte
- **30** DC-1: 60,000 / 2,000 FLOP per byte

Accelerators raise compute faster than bandwidth, so the same kernel can be compute-bound on a laptop and memory-bound on a GPU.

#### [day1#roofline-picture] Distance below the roof is what an optimisation can still win

*Reading a roofline*

Figure: An illustrative machine, not a measurement. Lab 1.2 draws yours.

#### [day1#measured-roofs] Measure your roofs: a datasheet peak is a promise under ideal conditions

*Stated against measured*

- **Bandwidth roof.** Copy an array much larger than the caches; count bytes read and written; take the median of several runs.
- **Compute roof.** A large matrix multiply in the vendor library; 2n³ operations; the median again.

> **On a shared machine both roofs move.** Record what else was running, and measure again before you compare.

#### [day1#reuse-changes-bytes] Reuse in the cache raises the intensity a kernel actually achieves

*The same work, different bytes*

- A matrix product reads each input n times in the textbook loop order, or close to once with blocking.
- Larger batches reuse each weight for more items: intensity grows with the batch.
- Fusing two element-wise operations reads and writes the data once instead of twice.

> **Optimising is often raising intensity.** Day 2 fuses, Day 3 tiles, Day 4 batches.

#### [day1#whole-model-roofline] A model is a sequence of kernels; estimate each, then add the times

*From kernels to a model*

| Layer, with its work | Compute, ms | Memory, ms |
| --- | --- | --- |
| Early convolutions<br>1.2 GFLOP, 60 MB | 40 | 15 |
| Late convolutions<br>0.7 GFLOP, 12 MB | 23 | 3 |
| Head<br>0.1 GFLOP, 16 MB of weights | 3 | 4 |

The parallel detector on SB-1 (30 GFLOP/s, 4 GB/s). Each layer takes the larger of its two times: 40 + 23 + 4 = 67 ms. The head is memory-bound even though the model as a whole is not.

#### [day1#roofline-leaves-out] The roofline leaves out everything that is not arithmetic or memory traffic

*Honest limits*

- **Fixed costs.** Each framework call, each kernel launch, each Python line: dominant for small work.
- **Waiting for data.** Disks, networks and decoding feed the model; the roofline starts once the data is in memory.
- **Imbalance.** Threads idle at a barrier, a single slow layer, a queue in front of a server.

> **So estimate first, then measure.** The gap between them names what the model left out.

#### [day1#check-roofline] What limits this kernel?

*Checkpoint*

**Question:** A kernel does 6 operations per byte it moves. On a machine of 300 GFLOP/s and 25 GB/s, which roof limits it, and what speed can it reach at most?

- A. Compute; 300 GFLOP/s
- B. Memory; about 4 GFLOP/s
- C. Neither; 12 GFLOP/s at the ridge point
- D. Memory; 150 GFLOP/s

#### [day1#lab-1-2] Measure your roofs and place three kernels

Lab 1.2 · 40 min

Addition to the entry's lab lines. Measure this machine's bandwidth and compute roofs, work out the arithmetic intensity of three kernels by hand, predict their times and place them on your roofline.

[D1_2.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D1_2.ipynb)

- [ ] Measure the bandwidth roof (7 min)
- [ ] Measure the compute roof (7 min)
- [ ] Arithmetic intensity of three kernels by hand (AI-off: first attempt) (8 min)
- [ ] Predict, then time, each kernel (10 min)
- [ ] Plot your roofline with the three points (8 min)
- [ ] ✱ Stretch: Find the vector length at which the copy falls out of the cache and the bandwidth drops

### Session 3: Finding the binding constraint first

#### [day1#s3] Finding the binding constraint first

*Session 3*

- Name whether data, algorithm or machine binds a described workload
- Profile a training step with labelled regions
- Split step time into data loading, compute and memory traffic and explain the gap from the estimate

#### [day1#three-binders] Data, algorithm or machine: one of them sets the time, and fixing the others wins nothing

*Find the binding constraint first*

- **Data.** The input cannot arrive faster: storage, network, decoding, augmentation.
- **Algorithm.** The work chosen, or the way it is cut into calls, sets the time: redundant work, a batch of one, many tiny calls.
- **Machine.** The work is fed and efficient; a roof of the hardware sets the time. Say which roof: compute or memory.

> **The classic mistake.** Buying a faster accelerator for a job that waits on its input.

#### [day1#estimate-sheet] Estimate the time of every resource, take the largest, name it

*A first-order estimate*

1. **Data** items x bytes in / input rate
2. **Compute** items x operations / peak
3. **Memory** items x bytes moved / bandwidth
4. **Calls** calls x fixed cost per call

A first-order estimate within a factor of two is useful: it tells you where to look, and whether a result is plausible.

#### [day1#parallel-estimate] Thumbnails of 30,000 scanned sheets on LP-1 wait for the disk, not the processor

*A worked example*

| Resource | Working | Seconds |
| --- | --- | --- |
| Data | 30,000 x 2 MB / 150 MB/s | 400 |
| Compute | 30,000 x 0.5 GFLOP / 400 GFLOP/s | 38 |
| Memory | 30,000 x 40 MB / 50 GB/s | 24 |
| Calls | 30,000 x 1 ms | 30 |

Estimate: about 400 s, bound by data. A faster processor changes nothing; a faster disk, or reading each sheet at lower resolution, does.

#### [day1#profile-with-labels] Label the regions of a step, then let the profiler fill them in

*Measure where time goes*

```python
# file: python · a parallel example: one evaluation step
from torch.profiler import profile, record_function, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(10):
        with record_function("load"):
            x, y = next(batches)
        with record_function("predict"):
            out = net(x)
        with record_function("score"):
            hits += (out.argmax(1) == y).sum()
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=8))
prof.export_chrome_trace("trace.json")
```

#### [day1#compute-or-traffic] Sort operators into compute-heavy and traffic-heavy, then compare the totals

*Reading the operator table*

- **Compute-heavy.** Convolutions and matrix multiplies, forward and backward: many operations per byte.
- **Traffic-heavy.** Activations, pooling, normalisation, copies, additions and the optimiser's updates: a few operations per byte.

> **What remains is overhead.** Step time minus data minus both operator totals is the framework's and Python's own time.

#### [day1#two-kinds-of-profiler] A framework profiler sees operators; a sampling profiler sees Python; a system profiler sees the hardware

*Tools*

| Kind | Examples | Best for |
| --- | --- | --- |
| Framework profiler | the framework's own profiler | Operator times, shapes, memory, traces |
| Sampling profiler | py-spy | Python functions, a running process, without changing code |
| System profiler | Linux perf | Hardware counters: cache misses, instructions per cycle |

#### [day1#gap-is-information] A large gap between estimate and measurement is a finding, not an error

*Estimate against measurement*

- **Measured far above the estimate:** something the estimate left out binds; the profile says what.
- **Measured below the estimate:** the estimate double-counted, or the work was cached or skipped.
- Write the gap down with its explanation: that sentence is what the profile report is for.

#### [day1#check-binding] What binds this job?

*Checkpoint*

**Question:** A job reads 1,000 sheets. Each sheet arrives over a link at 5 MB per second and is 1 MB. Each sheet costs 2 GFLOP on a target of 100 GFLOP/s. Which statement is right?

- A. Data binds: about 200 s of transfer against 20 s of compute
- B. Machine binds: 2 GFLOP is far more than 1 MB
- C. Algorithm binds: one call per sheet is too many calls
- D. Data binds: about 5,000 s of transfer

#### [day1#lab-1-3] Predict, then profile, a training step

Lab 1.3 · 45 min

From the entry's lab lines: fill an estimate sheet for three described workloads, estimate one training step of the box reader here, then profile it and split step time into data loading, compute and memory traffic.

[D1_3.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D1_3.ipynb)

- [ ] Estimate sheet for three described workloads (AI-off: first attempt) (12 min)
- [ ] Estimate this machine's training step from operations and roofs (6 min)
- [ ] Profile ten steps with labelled regions (8 min)
- [ ] Split operator time into compute-bound and memory-bound (9 min)
- [ ] Write the profile report and explain the gap (10 min)
- [ ] ✱ Stretch: Record the same steps with a sampling profiler (py-spy) and compare what it sees with the framework's profiler

### Session 4: Tensors, operators and automatic differentiation

#### [day1#s4] Tensors, operators and automatic differentiation

*Session 4*

- Read a tensor's shape, strides and storage and tell a view from a copy
- Count the operations of a backward pass against its forward pass
- Measure what automatic differentiation keeps for the backward pass

#### [day1#tensor-storage-strides] A tensor is a block of storage plus a shape and strides

*What a tensor is*

```python
# file: python
a = torch.arange(6.0).reshape(2, 3)
a.stride()          # (3, 1)
b = a.t()           # a view: same storage
b.stride()          # (1, 3)
b.is_contiguous()   # False
c = b.contiguous()  # a copy, in the new order
```

- A view changes shape and strides, never the data.
- Many kernels want contiguous memory and copy first.
- A copy costs traffic; a view costs nothing.

#### [day1#slice-keeps-storage] A small slice of a large tensor keeps the whole storage alive

*A memory trap*

- `big[:64]` is a view: while it lives, all of `big` stays in memory.
- Saving that slice, or keeping it in a list of results, keeps the whole block.
- `.clone()` makes a small tensor of its own.

> **Seen in this course's own labs.** A memory count jumped by the size of the whole training split until the input slice was cloned.

#### [day1#operators-dispatch] Every operator call passes through the framework before any arithmetic starts

*From a call to a kernel*

1. **Python** your line: `F.relu(x)`
2. **Dispatch** pick the kernel for this device, format and shape; record for autograd
3. **Allocate** memory for the output
4. **Kernel** the arithmetic itself

> **A fixed cost per call.** Microseconds each; it matters when the kernel itself is small. Day 2 measures it.

#### [day1#graph-autograd-records] The forward pass records a graph; the backward pass walks it in reverse

*Automatic differentiation*

```python
# file: python · a parallel example
w = torch.randn(3, requires_grad=True)
y = (w * 2).sum()
y.grad_fn                 # SumBackward0
y.grad_fn.next_functions  # ((MulBackward0, 0),)
y.backward()
w.grad                    # tensor([2., 2., 2.])
```

- Each result knows the function that made it.
- Leaves that need gradients end in `AccumulateGrad`.
- The graph is rebuilt on every forward pass in eager mode.

#### [day1#backward-twice-forward] A backward pass costs about twice the forward pass, so a training step costs about three

*The cost of learning*

- **A linear layer, 512 to 256, batch 64.** Forward: 2 x 64 x 512 x 256 = 16.8 MFLOP. Backward: one product of that size for the input's gradient, one for the weights' gradient: 33.6 MFLOP.

**≈ 3 x** forward operations per training step

#### [day1#what-autograd-saves] Autograd keeps what each operator needs for its gradient until the backward pass uses it

*Memory between the passes*

- A multiply keeps both inputs; a ReLU keeps its output; a max-pool keeps where each maximum came from.
- These saved activations grow with the batch: twice the batch, twice the memory.
- `torch.autograd.graph.saved_tensors_hooks` lets you see, or move, every saved tensor.

> **The largest term of training memory.** Day 2 budgets it, then cuts it with mixed precision and checkpointing.

#### [day1#chain-rule-one-op] Each operator's backward turns the gradient of its output into gradients of its inputs

*Writing a backward by hand*

- **Element-wise product y = a · b.** Given g = dL/dy: dL/da = g · b and dL/db = g · a. Both inputs must be saved: that is why a multiply keeps them.

```python
# file: python · check it against autograd
a = torch.randn(5, requires_grad=True)
b = torch.randn(5, requires_grad=True)
g = torch.randn(5)
(a * b).backward(g)
torch.allclose(a.grad, g * b)   # True
```

#### [day1#from-scratch] Building a framework piece by piece is the fastest way to stop treating it as magic

*Guided self-study*

- **The Academy's auto-graded modules.** M1 before Day 1: a tensor with gradients. M2 after Day 2: memory and roofline calculators. M3 after Day 3: integer arithmetic and percentiles. Each ends with a grader that tests properties.
- **TinyTorch.** An open set of build-it-yourself modules that accompanies the Machine Learning Systems book, from tensors to serving.

#### [day1#check-autograd] What happens to the training step?

*Checkpoint*

**Question:** You double the batch of a convolutional network and change nothing else. What happens to the memory autograd saves for the backward pass, and to the operations per training step?

- A. Saved memory stays the same; operations double
- B. Saved memory doubles; operations stay the same
- C. Both roughly double
- D. Both roughly quadruple

#### [day1#lab-1-4] Inside one training step

Lab 1.4 · 40 min

Addition to the entry's lab lines. Walk the graph of one loss, count forward and backward operations per layer, list what autograd saves for the backward pass, and write the backward of a linear layer.

[D1_4.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D1_4.ipynb)

- [ ] Views, strides and copies (6 min)
- [ ] Walk the graph of one loss (7 min)
- [ ] Forward and backward operations per layer (8 min)
- [ ] What autograd saves, layer by layer (9 min)
- [ ] Write the backward of a linear layer and check it (10 min)
- [ ] ✱ Stretch: Check your linear backward against finite differences in double precision

#### [day1#wrap-up] Three things to keep from today

*Day 1 · what to keep*

- **Fit, then bound.** Memory decides where a model can run; max(operations / peak, bytes / bandwidth) is the floor of its time.
- **Name the binder.** Data, algorithm or machine. Only a machine-bound job gets faster on a faster machine.
- **Estimate, then measure.** The gap between the two is the finding. A labelled profile says where it is.

#### [day1#next] Tomorrow: overhead, memory and the input pipeline

*Before Day 2*

- Finish any stretch item and the Day 1 practice questions (45 minutes of guided self-study).
- Keep `labs/artifacts/lab1_3_profile_report.json` and your trace summary: they are graded.
- Part A of the supervised estimation check opens Day 2: AI-off, roofline and the binding constraint.

## Day 2: Frameworks and training

Overhead, memory, precision and the input pipeline of one training run

#### [day2#title] Frameworks and training

*SDAIA Academy · Machine Learning Systems on One Machine*

Day 2: Overhead, memory, precision and the input pipeline of one training run

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DEV-INF-201

#### [day2#day1-recap] Yesterday we estimated, then measured; today we change what the framework does

*From Day 1*

- **Fit, then bound.** Memory decides where a model runs; the roofline gives the floor of its time.
- **Name the binder.** Data, algorithm or machine: only one of them is worth fixing first.
- **A step is operators.** Each call is dispatched, each backward costs about twice its forward, and autograd keeps activations.

> **Today.** The cost of a call, the memory of a step, two ways to cut it, and the loader that feeds it.

#### [day2#agenda] Frameworks and training

*Today*

- **Session 1 · Eager execution, graph capture and compilation**: Each eager call pays a fixed cost; capturing a graph and compiling it removes some of that cost and fuses work
- **Session 2 · Training memory**: Weights, gradients, optimiser state and saved activations: a budget by hand, then measured
- **Session 3 · Mixed precision and activation checkpointing**: Two ways to cut activation memory, each with a price in time or accuracy
- **Session 4 · Input pipelines and data loading**: A step waits for data more often than people think; decode once, transform in batches, load in parallel

### Session 1: Eager execution, graph capture and compilation

#### [day2#s1] Eager execution, graph capture and compilation

*Session 1*

- Measure the fixed cost of one eager operator call
- Capture a model as a graph and list its operators
- Measure the first-call cost and the steady-state effect of compilation

#### [day2#eager-call-path] In eager mode every operator call pays a fixed cost before its arithmetic starts

*Eager execution*

1. **Python** the line runs; arguments are checked
2. **Dispatcher** device, format and autograd decide the kernel
3. **Allocation** an output tensor is made
4. **Kernel** the arithmetic, then back to Python

- The first three steps cost microseconds whatever the size of the tensor.
- Eager mode is easy to debug because each line runs at once; that is also why it cannot plan ahead.

#### [day2#overhead-regime] Small work in many calls is bound by overhead, not by either roof

*When overhead wins*

- **A parallel example.** A layer normalisation written as six element-wise calls on 4,096 numbers. Arithmetic: about 25,000 operations, a fraction of a microsecond at 100 GFLOP/s. Overhead: 6 calls x 10 µs = 60 µs. The roofline predicts nothing useful here.

- Typical cases: batch-1 inference, many tiny layers, a token generated per call.
- Three remedies: **batch** the work, **fuse** the calls, **capture** the graph so Python is not in the loop.

> **Third regime.** Day 1 had compute and memory traffic; below a certain size the fixed cost per call is the binder.

#### [day2#batch-small-calls] One call over a batch replaces a thousand calls over single items

*Remedy one*

```python
# file: python · a parallel example: 1,000 dot products
W = torch.randn(1000, 16); v = torch.randn(16)

slow = torch.stack([w @ v for w in W])   # 1,000 calls
fast = W @ v                              # one call, same numbers
torch.allclose(slow, fast)                # True
```

At 10 µs per call the loop pays about 10 ms of overhead for 32,000 operations; the single call pays it once.

#### [day2#graph-capture] Capturing a graph records every operator once, so the framework can plan the whole step

*Remedy two*

- `torch.export` runs the model once on a sample input and returns a graph of operators.
- A graph has no Python between operators: it can be fused, planned for memory, saved and run elsewhere.
- Capture fails or splits where Python decides on a tensor's value.

- **What a graph lets you do.** Fuse neighbouring element-wise operators; reuse buffers whose lifetimes do not overlap; hand the graph to a device runtime (DEV-INF-303 goes there).

#### [day2#compile-pipeline] A compiler turns the captured graph into fused kernels, and the first call pays for it

*Remedy three*

1. **Capture** Python bytecode to a graph
2. **Backward graph** traced ahead of time for training
3. **Code generation** fused C++ or GPU kernels

- The first call compiles: seconds to minutes. Later calls reuse the result while shapes and types stay the same.
- The default backend needs a C++ compiler on the processor; without one it fails at the first call.

#### [day2#fusion-bytes] Fusing element-wise operators reads and writes the data once instead of once per operator

*Why fusion pays*

| relu(x \* w + b) on 10 million numbers | Bytes moved | At 25 GB/s |
| --- | --- | --- |
| Three kernels: multiply, add, ReLU | 240 MB | 9.6 ms |
| One fused kernel | 80 MB | 3.2 ms |

Each unfused kernel reads 40 MB and writes 40 MB. Fusion raises the arithmetic intensity of the same work, and removes two calls.

#### [day2#graph-breaks] A Python decision on a tensor's value splits the graph in two

*Where capture stops*

```python
# file: python · a parallel example
def clip(x):
    if x.abs().max() > 5:      # Python needs the value: graph break
        x = x.clamp(-5, 5)
    return x

def clip_traced(x):
    return x.clamp(-5, 5)      # same result, no break
```

- Also breaks: `.item()`, printing a tensor, calls into libraries the compiler cannot see.
- New input shapes can trigger a new compilation.

#### [day2#compile-honest] Report the first call and the steady state separately, and name the backend

*Honest reporting*

- **First call.** Capture and compilation. It matters for a short job, a server that scales from zero, or a shape that keeps changing.
- **Steady state.** After warm-up, the median of many calls. It matters for a long run or a busy server.

> **Compiled is not always faster.** At a tiny batch the capture machinery can cost more than it saves: measure both.

#### [day2#check-overhead] What does fusing the graph change?

*Checkpoint*

**Question:** A model runs 40 small operators per prediction at batch 1. Each call costs about 10 µs of fixed overhead and 2 µs of arithmetic. A compiler captures the graph and fuses it into 8 kernels. What happens to the steady-state time?

- A. Nothing: the arithmetic is the same
- B. It halves, because fused kernels do half the arithmetic
- C. It falls from about 480 µs to about 160 µs: fewer calls, same arithmetic
- D. The first call becomes faster than the steady state

#### [day2#lab-2-1] Eager overhead and a captured graph

Lab 2.1 · 40 min

Addition to the entry's lab lines. Find the size below which an operator call is pure overhead, batch small calls into one, capture the box reader as a graph, and compile it where a compiler is available.

[D2_1.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D2_1.ipynb)

- [ ] Time one operator at twelve sizes and find the overhead floor (8 min)
- [ ] Batch many small calls into one (7 min)
- [ ] Capture the box reader as a graph and list its operators (8 min)
- [ ] Compile, then time the first call and the steady state (10 min)
- [ ] Name the regime of each measurement (7 min)
- [ ] ✱ Stretch: Count the graph breaks when a Python condition depends on a tensor value

### Session 2: Training memory

#### [day2#s2] Training memory

*Session 2*

- Budget the memory of weights, gradients and optimiser state
- Budget the activations saved for the backward pass
- Measure peak memory at three batch sizes and explain each gap

#### [day2#four-terms] Training memory has four terms, and only one of them grows with the batch

*Training memory*

- **Weights.** Parameters x bytes per number.
- **Gradients.** One per parameter, made in the backward pass.
- **Optimiser state.** Zero to two numbers per parameter.
- **Activations.** What autograd keeps, per sample, times the batch.

> **And the framework.** Workspace for kernels, the allocator's cache, the runtime itself: measured, not budgeted.

#### [day2#recap-loading-memory] Loading a model needs its parameters times the bytes per number; training needs much more

*Recap from FND-PRG-105*

- **4 x P** bytes to hold P float32 weights for inference
- **16 x P + A** float32 training with Adam: weights, gradients, two optimiser numbers, plus activations A

#### [day2#optimiser-state] The optimiser you choose sets how many extra numbers each parameter carries

*Optimiser state*

| Optimiser | Numbers per parameter | 10 M parameters, float32 |
| --- | --- | --- |
| Plain gradient descent | 0 | 0 MB |
| With momentum | 1 | 40 MB |
| Adam | 2 | 80 MB |

Adam keeps a running mean of the gradient and of its square. Its state appears at the first step, not when the optimiser is created.

#### [day2#what-is-saved] Each layer keeps what its own gradient formula needs

*Activations*

| Layer | Keeps for the backward pass |
| --- | --- |
| Convolution, linear | its input, for the weight gradient |
| ReLU | its output, to know where it was positive |
| Max-pooling | its output and the position of each maximum (8-byte integers) |
| Softmax with cross-entropy | the probabilities |
| Batch normalisation | its input and per-channel statistics |

A tensor kept by two layers (a ReLU's output that is the next convolution's input) is stored once.

#### [day2#activations-dominate] For a convolutional network the activations usually dwarf the weights

*Which term dominates*

- **A parallel example.** A first convolution with 32 channels on 128 x 128 images keeps 32 x 128 x 128 x 4 bytes = 2 MB per image for its ReLU alone. At batch 64 that is 128 MB, from a layer with under 1,000 weights.

- Activations scale with batch x image area x channels.
- Weights scale with channels squared and do not see the image size.
- Early layers at full resolution are the expensive ones.

#### [day2#peak-in-backward] The peak comes early in the backward pass, when activations and their gradients coexist

*When the peak happens*

| Item | Value |
| --- | --- |
| start of step | 160 MB |
| end of forward | 416 MB |
| early backward | 480 MB |
| after the step | 160 MB |

Parallel example: 10 M parameters with Adam (160 MB) and 2 MB of saved activations per sample at batch 128.

#### [day2#batch-from-limit] Peak memory is a straight line in the batch: the slope is the cost of one more sample

*From a budget to a batch size*

**peak ≈ static + b x per-sample** measure at three batch sizes, fit the line, read both numbers

- Largest batch under a limit L: (L - static) / per-sample, minus headroom.
- The measured slope is larger than the saved activations per sample: it includes the backward working set.

#### [day2#measure-memory] Measure what the framework allocates, not what the operating system reports

*How to measure*

- **On a GPU.** The allocator's peak counter after a reset; reserved memory is larger than allocated.
- **On a processor.** The process size includes the runtime and libraries; the profiler's memory option or a tensor meter counts tensors.
- **In this course.** `U.MemoryMeter` follows every tensor made and freed, and can enforce a limit.

#### [day2#budget-worked] Write the budget as a table, then compare it with one measured step

*A worked budget*

| Parallel example: 10 M parameters, Adam, batch 128 | MB |
| --- | --- |
| Weights, float32 | 40 |
| Gradients | 40 |
| Optimiser state, two numbers per parameter | 80 |
| Saved activations, 2 MB per sample | 256 |
| Budget | 416 |

The measured peak will be higher; the difference is what the budget left out, and it should be explained, not ignored.

#### [day2#allocator-headroom] Leave headroom: allocators cache and fragment memory

*The allocator*

- A caching allocator keeps freed blocks for reuse, so reserved memory exceeds what tensors use.
- Blocks of awkward sizes leave gaps no new tensor fits: the run fails before the sum reaches the limit.
- Plan for the measured peak plus a margin, not the budget.

#### [day2#memory-levers] Every way to cut training memory attacks one of the four terms

*The menu*

- **Activations:** smaller micro-batches, mixed precision, checkpointing.
- **Optimiser state:** a lighter optimiser or lower-precision state.

- **Weights and gradients:** lower precision, or spread over devices.
- **Everything:** move to a target with more memory.

#### [day2#check-memory] What is the training budget?

*Checkpoint*

**Question:** A network of 5 million parameters is trained with Adam in float32 at batch 32. It saves 1.5 MB of activations per sample. Counting weights, gradients, optimiser state and saved activations, what is its budget?

- A. 128 MB
- B. 88 MB
- C. 68 MB
- D. 176 MB

#### [day2#lab-2-2] A memory budget by hand, then measured

Lab 2.2 · 40 min

Addition to the entry's lab lines. Write the training memory budget of the box reader by hand, measure peak memory at three batch sizes, and read the activation cost per box from the slope.

[D2_2.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D2_2.ipynb)

- [ ] Budget weights, gradients and optimiser state (AI-off: first attempt) (8 min)
- [ ] Budget saved activations layer by layer (AI-off: first attempt) (10 min)
- [ ] Measure peak memory at three batch sizes (8 min)
- [ ] Fit peak memory against batch size and read the slope (7 min)
- [ ] Explain each gap between budget and measurement (7 min)
- [ ] ✱ Stretch: Compare the peak with plain gradient descent, with momentum and with Adam

### Session 3: Mixed precision and activation checkpointing

#### [day2#s3] Mixed precision and activation checkpointing

*Session 3*

- Apply mixed precision and measure memory, time and loss
- Apply activation checkpointing and choose where to cut the segments
- Fit a training run under a fixed memory limit with a run log to prove it

#### [day2#debrief-2-2] Your budget matched what autograd saves; the peak was higher, and that gap is the backward pass

*Debrief of Lab 2.2*

- The slope per box was above the saved bytes per box: gradients of activations exist during the backward pass.
- The intercept was above weights plus Adam's state: the weight gradients are made inside the step.
- Most first budgets missed the pooling positions.

#### [day2#training-formats] Half precision halves the bytes; float16 also shrinks the range, bfloat16 keeps it

*Formats for training*

| Format | Exponent bits | Fraction bits | Largest value |
| --- | --- | --- | --- |
| float32 | 8 | 23 | 3.4 x 10³⁸ |
| float16 | 5 | 10 | 65,504 |
| bfloat16 | 8 | 7 | 3.4 x 10³⁸ |

float16 keeps more digits but cannot hold very small or very large numbers; bfloat16 keeps float32's range with fewer digits.

#### [day2#autocast] Autocast runs the heavy operators in half precision and keeps the sensitive ones in float32

*Mixed precision*

```python
# file: python · a parallel example: a two-layer network
net = torch.nn.Sequential(torch.nn.Linear(512, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10))
with torch.autocast("cpu", dtype=torch.bfloat16):   # "cuda" with float16 or bfloat16 on a GPU
    out = net(x)                                      # linear layers run in bfloat16
loss = F.cross_entropy(out.float(), y)               # the loss in float32
loss.backward()                                       # weights and their gradients stay float32
```

- Saved activations of the half-precision operators take two bytes, not four.
- Weights stay in float32 (the master copy); the optimiser updates them in float32.

#### [day2#loss-scaling] Scaling the loss keeps small float16 gradients from becoming zero

*float16 and small gradients*

1. **Multiply** the loss by a large factor S
2. **Backward** gradients are S times larger: no underflow
3. **Divide** by S before the update; skip a step on overflow

- A gradient scaler adjusts S during training.
- bfloat16 has float32's range and usually needs no scaling.

#### [day2#precision-price] Mixed precision is faster only where the target has fast half-precision units

*Speed depends on the target*

- **A GPU with half-precision units.** Matrix units run float16 and bfloat16 several times faster than float32, and half the bytes move: usually faster and smaller.
- **A processor without them.** The operators may convert and run slower paths: smaller, and possibly much slower. Measure before choosing.

> **Accuracy.** Usually unchanged with bfloat16 or a loss scaler; check the loss curve against float32 on a short run.

#### [day2#checkpointing-idea] Checkpointing keeps only a segment's input and recomputes the rest during the backward pass

*Activation checkpointing*

- It trades compute for memory: about one extra forward pass, so a step costs about a third more.
- With n layers cut into √n segments, the memory for activations grows like √n instead of n.

**≈ 4 / 3** time of a step with one extra forward (forward 1, backward 2, recompute 1)

#### [day2#where-to-cut] During the backward pass a segment is rebuilt whole, so the largest segment sets the peak

*Segment size*

- **A parallel example.** Four layers keep 8, 4, 2 and 1 MB per sample. One segment over all four: during the backward pass all 15 MB come back at once, plus their gradients. Four segments: at most 8 MB is rebuilt at a time.

- Cut where activations are largest.
- Too fine a cut stores many segment inputs; too coarse a cut barely lowers the peak.

#### [day2#checkpoint-code] Wrap each segment in a checkpoint call; the result is the same, the memory is not

*In code*

```python
# file: python · a parallel example
from torch.utils.checkpoint import checkpoint

def forward(x):
    h = checkpoint(block_a, x, use_reentrant=False)
    h = checkpoint(block_b, h, use_reentrant=False)
    return head(h)                     # small: no checkpoint
```

#### [day2#accumulation] Gradient accumulation keeps the effective batch and shrinks the peak

*The other activation lever*

- Run k micro-batches, call backward on each loss divided by k, then step once.
- The peak follows the micro-batch; the gradient is the same as the full batch's (batch normalisation aside).
- The price: k smaller calls use the machine less well.

#### [day2#choose-lever] Each lever saves a different term at a different price

*Choosing a lever*

| Lever | Saves | Costs |
| --- | --- | --- |
| Mixed precision | about half the activations | time that depends on the target; a scaler with float16 |
| Checkpointing | activations inside segments | about one extra forward pass |
| Accumulation | activations, by the micro-batch | smaller, less efficient calls |
| Lighter optimiser | one or two numbers per parameter | possibly slower convergence |

#### [day2#check-precision] Why did the float16 run stop learning?

*Checkpoint*

**Question:** A run in float16 on a GPU shows many gradients of exactly zero in the early layers, and its loss stops falling; the same run in float32 trains. What is the first fix?

- A. Checkpoint the early layers
- B. Raise the learning rate
- C. Switch the optimiser to plain gradient descent
- D. Scale the loss before the backward pass with a gradient scaler, or train in bfloat16

#### [day2#lab-2-3] Fit a training run into a fixed memory limit

Lab 2.3 · 45 min

From the entry's lab lines: the wide box reader runs out of a 140 MiB limit at batch 256; budget it, apply mixed precision and checkpointing, and train under the limit with a run log.

[D2_3.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D2_3.ipynb)

- [ ] Run the target configuration and read the out-of-memory report (5 min)
- [ ] Budget table: which term to cut (AI-off: first attempt) (8 min)
- [ ] Mixed precision: measure peak, time and loss (10 min)
- [ ] Checkpoint the convolution blocks and measure again (10 min)
- [ ] Train under the limit and save the run log (12 min)
- [ ] ✱ Stretch: Keep an effective batch of 256 with gradient accumulation at batch 64 and compare the peak

### Session 4: Input pipelines and data loading

#### [day2#s4] Input pipelines and data loading

*Session 4*

- Measure how much of a step waits for data
- Remove per-item work by decoding once and transforming whole batches
- Add worker processes and prefetching and find where they stop helping

#### [day2#debrief-2-3] Only the two levers together fitted, and each had a price you measured

*Debrief of Lab 2.3*

- Checkpointing alone barely moved the peak until the segments were small.
- Mixed precision cut the activations but changed the step time, by a factor that depends on the machine.
- The run log proves the limit held, step by step; it does not prove the final accuracy.

#### [day2#pipeline-stages] Every batch passes five stages before the model sees it, and any of them can bind

*Input pipelines*

1. **Read** storage or network
2. **Decode** image or text format
3. **Transform** resize, shift, normalise
4. **Collate** items into a batch
5. **Transfer** to the device

While the model waits, the processor or the accelerator is idle: a busy loader with an idle model is Day 1's data binder.

#### [day2#per-item-work] Work done per item, every epoch, is the first thing to remove

*Fix one*

- **Decode once:** keep decoded arrays in memory or in a file read without decoding.
- **Few large files:** one read of a large shard beats thousands of small file opens.
- **No Python loops per pixel:** an array operation does the same work in one call.

> **Not everything can be cached.** Random augmentation must differ per epoch: cache the decoded input, apply the random part later.

#### [day2#batch-transforms] A transform written for the whole batch costs one call instead of one per item

*Fix two*

```python
# file: python · a parallel example: random horizontal flips
def flip_batch(x, g):                       # x: (batch, channels, height, width)
    flip = torch.rand(x.shape[0], generator=g) < 0.5
    x = x.clone()
    x[flip] = x[flip].flip(-1)              # one call for all the flipped images
    return x
```

Batch transforms can also run on the accelerator, after the transfer, where they are almost free.

#### [day2#workers-prefetch] Worker processes prepare the next batches while the model trains on this one

*Fix three*

| Setting | What it does |
| --- | --- |
| `num_workers` | processes that load batches; 0 loads in the main process |
| `prefetch_factor` | batches each worker prepares ahead (2 by default) |
| `persistent_workers` | keep workers between epochs instead of starting them again |
| `pin_memory` | page-locked memory for faster copies to a GPU |

On Windows and macOS each worker starts a fresh Python: dataset code must be importable, and a script's main code goes under `if __name__ == "__main__":`.

#### [day2#overlap] With enough workers the step takes the longer of loading and computing, not their sum

*Overlap*

**t ≈ max( c , d / w )** c compute per step · d loading per batch in one process · w workers

- **A parallel example.** Compute 30 ms, loading 90 ms per batch. No workers: 120 ms. Two workers: max(30, 45) = 45 ms. Three: 30 ms. A fourth adds nothing.

#### [day2#how-many-workers] Add workers until the model binds, then stop

*Diminishing returns*

- Each worker costs memory (its own copy of the dataset object) and a start-up time.
- Moving a batch between processes costs a copy: for cheap items it can exceed the work saved.
- Workers compete with the training step for the same cores.

> **Rule.** Fix the per-item work first; then add workers and measure the data share of the step.

#### [day2#transfer-stage] On a GPU, copy batches from page-locked memory and let the copy overlap the compute

*The last stage*

```python
# file: python · a parallel example
loader = DataLoader(ds, batch_size=128, num_workers=4, pin_memory=True)
for x, y in loader:
    x = x.to("cuda", non_blocking=True)   # the copy can overlap work already queued
    y = y.to("cuda", non_blocking=True)
    x = augment_on_gpu(x)                 # batch transforms after the transfer
```

- Copy compact data (8-bit images) and convert to float on the device: a quarter of the bytes.

#### [day2#data-share] Measure the wait for each batch separately from the step, and track its share

*The metric*

```python
# file: python · the pattern
t0 = time.perf_counter(); x, y = next(it)
t1 = time.perf_counter(); train_step(x, y)
t2 = time.perf_counter()     # data share = (t1 - t0) / (t2 - t0)
```

#### [day2#pipeline-estimate] Estimate the pipeline before you buy a faster model

*A worked example*

| An image job, one epoch | Seconds |
| --- | --- |
| Decode 200,000 images at 4 ms each, one process | 800 |
| The model's steps | 300 |
| Decode with 4 workers, overlapped | max(300, 200) = 300 |

Before the fix the data binds; after it the model binds, and only then is a faster model worth anything.

#### [day2#check-pipeline] What step time can workers reach?

*Checkpoint*

**Question:** A training step computes for 50 ms. Loading a batch takes 200 ms in the main process. With 4 workers and prefetching, on a machine with cores to spare, what step time do you expect at best?

- A. 250 ms
- B. About 50 ms
- C. About 12.5 ms
- D. About 62 ms

#### [day2#lab-2-4] Feed the step

Lab 2.4 · 40 min

Addition to the entry's lab lines. Measure how long the box reader's training step waits for the supplied box loader, then decode once, transform in batches and add workers, and table the step time after each fix.

[D2_4.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D2_4.ipynb)

- [ ] Measure data wait against compute per step (8 min)
- [ ] Decode once and cache (8 min)
- [ ] Move the transform to the batch (8 min)
- [ ] Add worker processes and prefetching (8 min)
- [ ] Table the step time and the data share after each fix (8 min)
- [ ] ✱ Stretch: Find the number of workers after which the step time stops falling

#### [day2#wrap-up] Three things to keep from today

*Day 2 · what to keep*

- **Calls cost.** Below a size, the fixed cost per call binds: batch, fuse, capture.
- **Budget, then cut.** Four terms; activations grow with the batch; the peak is in the backward pass.
- **Feed the step.** Remove per-item work first, then overlap loading with compute.

#### [day2#next] Tomorrow: smaller formats, fewer weights, faster kernels and a benchmark you can defend

*Before Day 3*

- Self-study module M2 (60 minutes): memory and roofline calculators, with an auto-grader.
- Keep `labs/artifacts/lab2_3_run_log.json` and your budget table: they are graded.
- Day 3 starts from the trained box reader; nothing to prepare.

## Day 3: Compression, acceleration and honest benchmarks

Smaller formats, fewer weights, faster kernels, and a benchmark you can defend

#### [day3#title] Compression, acceleration and honest benchmarks

*SDAIA Academy · Machine Learning Systems on One Machine*

Day 3: Smaller formats, fewer weights, faster kernels, and a benchmark you can defend

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DEV-INF-201

#### [day3#day2-recap] Yesterday the framework; today the model's size and the kernels' speed

*From Day 2*

- **Calls cost.** Below a size, the fixed cost per call binds.
- **Memory is a budget.** Four terms; the peak is in the backward pass.
- **Feed the step.** Per-item work first, then overlap.

> **Today.** Fewer bits, fewer weights, a smaller student, faster loops, and numbers you can defend.

#### [day3#agenda] Compression, acceleration and honest benchmarks

*Today*

- **Session 1 · Numerical formats and post-training quantisation with calibration**: Fewer bits per number: scales, zero points, per-channel weights and calibrated activation ranges
- **Session 2 · Pruning and distillation, with the accuracy cost measured**: Remove weights or train a smaller student, then measure what each variant costs and gains
- **Session 3 · Vectorisation, tiling and operator fusion**: The same multiply, made faster by using the vector units, the caches and one pass over memory
- **Session 4 · Benchmark hygiene and percentiles**: Warm-up, fixed inputs, repetitions, percentiles, five runs and the conditions written down

### Session 1: Numerical formats and post-training quantisation with calibration

#### [day3#s1] Numerical formats and post-training quantisation with calibration

*Session 1*

- Compare the range and rounding error of four number formats
- Quantise weights per tensor and per channel and measure the error
- Calibrate activation ranges and measure the accuracy of a quantised model

#### [day3#why-fewer-bits] Fewer bits per number make a model smaller, cheaper to move and, on the right target, faster

*Quantisation*

- **Size.** 8-bit weights are a quarter of float32: a model fits a smaller target.
- **Traffic.** A memory-bound layer moves a quarter of the bytes.
- **Arithmetic.** Integer units are faster and use less energy, where the target has them.

> **The price.** Rounding error, which may cost accuracy, and more on some classes than others.

#### [day3#integer-and-scale] A quantised number is an integer and a scale: real value = scale x (integer - zero point)

*The mapping*

**x ≈ s · (q - z)** q an 8-bit integer · s a float scale · z the integer that stands for 0

- To store: q = round(x / s) + z, clipped to the integer range.
- The scale and the zero point are shared by a whole tensor, or by one channel.

#### [day3#symmetric-asymmetric] Weights centred on zero use a symmetric range; activations after a ReLU need a zero point

*Two schemes*

- **Symmetric, for weights.** z = 0; s = max |x| / 127. Integers from -127 to 127.
- **Asymmetric, for activations.** A parallel example: a range of [-0.5, 1.5] in 8 bits gives s = 2 / 255 ≈ 0.0078 and z = round(0.5 / 0.0078) = 64.

#### [day3#range-sets-error] The rounding error is at most half a step, and the range sets the step

*Rounding error*

**|error| ≤ s / 2** for values inside the range; values outside are clipped

- **One outlier.** Values in [-1, 1] plus a single 20: the symmetric scale goes from 1/127 to 20/127, and every ordinary value is rounded 20 times more coarsely.

#### [day3#per-channel] One scale per output channel keeps small channels from losing their precision

*Granularity*

- Channels of one layer can differ by a factor of ten in their largest weight.
- With one scale for the tensor, a small channel uses a handful of the 255 levels.
- Per-channel scales cost one extra number per channel, and integer kernels support them for weights.

> **Activations** usually keep one range per tensor: they change with every input.

#### [day3#calibration] Calibration runs representative inputs through the model and chooses each activation's range

*Post-training calibration*

1. **Run** a few hundred validation inputs
2. **Record** each layer's input values
3. **Choose** min-max, a percentile, or the range that loses least information

Calibrate on validation data, never on the test set: calibration is a choice learned from data.

#### [day3#simulated-integer] Simulated quantisation measures the accuracy; integer kernels on the target bring the speed

*Accuracy now, speed on the target*

- **Simulated.** Round to integers and back to float before each layer. Exact accuracy of the quantised model; no speed-up.
- **Integer-only inference.** Integer multiplies with 32-bit accumulation and a rescale between layers, on hardware that has fast integer units.

#### [day3#per-class-cost] An average can stay flat while a rare class loses, so report accuracy per class with its resolution

*Who pays*

- A rare class has few test examples: each one moves its accuracy a lot.
- Compression errors are not spread evenly: classes near a decision boundary go first.

- **A parallel example.** 2,000 test images, 40 of a rare class. One error is 0.05% overall and 2.5% for the rare class. Four errors there are invisible overall and a 10-point drop for that class.

#### [day3#ptq-qat] When post-training quantisation loses too much, train with the rounding in the loop

*Beyond post-training*

- Quantisation-aware training simulates the rounding during fine-tuning, so the weights adapt.
- It is the usual route below 8 bits, or for models sensitive to one layer.
- Or keep the sensitive layer in higher precision: mixed-precision quantisation.

#### [day3#check-quant] What is the scale, and the largest rounding error?

*Checkpoint*

**Question:** The weights of a layer lie between -0.8 and 0.8. They are quantised to 8 bits, symmetrically, with one scale for the tensor. What are the scale and the largest rounding error for a weight inside the range?

- A. Scale 0.8 / 255 ≈ 0.0031, error ≈ 0.0016
- B. Scale ≈ 0.0063, error ≈ 0.0063
- C. Scale 1.6 / 127 ≈ 0.0126, error ≈ 0.0063
- D. Scale 0.8 / 127 ≈ 0.0063, error ≈ 0.0031

#### [day3#lab-3-1] Quantise by hand

Lab 3.1 · 40 min

Addition to the entry's lab lines. Round one tensor to four formats, quantise the box reader's weights per tensor and per channel, calibrate activation ranges two ways, and measure overall and per-class accuracy of the quantised model.

[D3_1.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D3_1.ipynb)

- [ ] Round one tensor to four formats and read the error (7 min)
- [ ] Per-tensor against per-channel 8-bit weights (8 min)
- [ ] Calibrate activation ranges: min-max against percentile (9 min)
- [ ] Quantise the box reader and measure overall and per-class accuracy (9 min)
- [ ] How many calibration boxes are enough (7 min)
- [ ] ✱ Stretch: Try 4-bit weights and find the layer that loses most

### Session 2: Pruning and distillation, with the accuracy cost measured

#### [day3#s2] Pruning and distillation, with the accuracy cost measured

*Session 2*

- Prune by magnitude and by channel and fine-tune briefly
- Distil a smaller student from the box reader
- Plot accuracy against size and latency and read the Pareto frontier with per-class accuracy

#### [day3#debrief-3-1] Eight bits cost the box reader almost nothing; the differences you saw were mostly one box

*Debrief of Lab 3.1*

- Per-channel scales cut the weight error most where channel ranges differed most.
- Calibration settings moved the accuracy by about one test box: not a ranking.
- Even 4-bit weights moved single digits by a box or so, and one box is not a trend.

#### [day3#magnitude-pruning] Removing the smallest weights, then fine-tuning, often keeps the accuracy

*Unstructured pruning*

- Set the weights with the smallest magnitude to zero, one threshold for the model or per layer.
- Fine-tune briefly with the removed weights held at zero.
- Repeat in steps for high sparsity.

**9x · 13x** fewer weights in two image networks, without accuracy loss, in the original study

#### [day3#sparse-not-faster] Scattered zeros make a file smaller, but dense kernels still multiply them

*The catch*

- **Size.** Store only the kept values and where they are: smaller, if sparsity is high enough to pay for the positions.
- **Speed.** Needs sparse kernels or hardware with a fixed sparsity pattern; ordinary dense multiplies do the same work.

#### [day3#channel-pruning] Removing whole channels makes every kernel smaller, so the model really gets faster

*Structured pruning*

1. **Score** each output channel, for example by the L1 norm of its weights
2. **Remove** the weakest channels and the matching inputs of the next layer
3. **Fine-tune** the smaller dense model

#### [day3#fine-tune] Accuracy drops at the cut and comes back with a short fine-tune

*Recovering*

- Measure before and after fine-tuning: the drop says how much the removed weights mattered.
- Use a lower learning rate than for training from scratch.
- Keep the removed weights at zero after every step, or they grow back.

#### [day3#distillation] A small student learns from the teacher's softened outputs as well as from the labels

*Distillation*

**L = a·T²·KL + (1 - a)·CE** KL between the teacher's and the student's softmax at temperature T > 1, which spreads the probabilities; T² keeps the gradients in scale; CE on the labels

The soft outputs say which wrong answers the teacher found plausible: information the labels do not carry.

#### [day3#control] Compare the distilled student with the same student trained alone, or you cannot credit distillation

*A fair comparison*

- **Without a control.** "The student reaches 96%": is that the teacher's doing, or would the small model reach it anyway?
- **With a control.** Same architecture, same epochs, same seed, labels only. The difference is distillation's effect, within the noise.

#### [day3#pareto] A variant is on the Pareto frontier when no other is both cheaper and at least as accurate

*The frontier*

| Parallel example | Size, MB | Accuracy | Frontier |
| --- | --- | --- | --- |
| A | 40 | 0.95 | yes |
| B | 10 | 0.94 | yes |
| C | 12 | 0.93 | no: B is smaller and better |
| D | 5 | 0.90 | yes |

#### [day3#per-class-frontier] A variant on the frontier can still fail one class: check the requirement per class

*After the frontier*

- Read the frontier for candidates, then the per-class table for the decision.
- A requirement can name a floor per class, not only an average.

#### [day3#compression-for-target] Choose the compression by what binds on the target

*Which tool for which target*

| Binds on the target | Try first |
| --- | --- |
| Memory or storage | 8-bit weights, magnitude pruning with sparse storage |
| Compute | Channel pruning, a smaller student |
| Fixed cost per call | Neither: batch or fuse (Day 2) |

#### [day3#check-pruning] Why is the pruned model no faster?

*Checkpoint*

**Question:** A team prunes 80% of a model's weights by magnitude, fine-tunes it and keeps its accuracy. Stored in a sparse format, its file is three times smaller, but its latency on the laptop is unchanged. Why?

- A. Fine-tuning brought the removed weights back
- B. Dense kernels still multiply the zeros; only removing whole channels, or sparse kernels, cut the work
- C. Sparse files are slower to load, which cancels the gain
- D. Pruning affects training, not inference

#### [day3#lab-3-2] Quantise, prune and distil the classifier and plot the Pareto frontier

Lab 3.2 · 45 min

From the entry's lab lines: build at least four variants of the box reader (8-bit, magnitude-pruned, channel-pruned, distilled), measure overall and per-class accuracy, size and latency for each, and plot the Pareto frontier.

[D3_2.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D3_2.ipynb)

- [ ] Baseline: accuracy, per class, size and latency (6 min)
- [ ] 8-bit post-training quantisation with calibration (8 min)
- [ ] Prune by magnitude and by channel, then fine-tune (10 min)
- [ ] Distil a half-width student (9 min)
- [ ] Pareto chart and per-class table (12 min)
- [ ] ✱ Stretch: Combine channel pruning with 8-bit weights and place the result on the chart

### Session 3: Vectorisation, tiling and operator fusion

#### [day3#s3] Vectorisation, tiling and operator fusion

*Session 3*

- Measure a matrix multiply as written loops and as vectorised code
- Reorder and tile the loops of a compiled multiply for the cache
- Fuse an activation into one pass and measure the memory traffic saved

#### [day3#debrief-3-2] Size and speed gave different frontiers, and only fewer channels made the box reader faster

*Debrief of Lab 3.2*

- 8-bit and magnitude pruning won on size, not on time.
- Channel pruning and the student won on time per box.
- Did distillation beat the student trained alone? Read the control.

#### [day3#matmul-intensity] A matrix multiply does 2n³ operations on 3n² numbers, so it can be compute-bound

*The kernel of most models*

**I = n / 6** operations per byte for n x n float32, each number read or written once

- **A parallel example.** n = 600: 432 MFLOP on 4.3 MB, an intensity of 100. Far above a laptop's ridge point, if the code reuses what it loads.

#### [day3#python-loops] A Python loop pays the interpreter on every multiply-add

*Where the time goes*

- Each iteration looks up objects, checks types and boxes the result: tens of nanoseconds or more.
- The arithmetic itself would take a fraction of a nanosecond.
- Vectorising moves the loop into compiled code: one call does many multiply-adds.

> **Same idea as Day 2.** A fixed cost per operation, paid in a loop, binds.

#### [day3#vector-units] A vector unit applies one instruction to several numbers at once

*Inside one core*

- A 256-bit register holds 8 float32 numbers; a fused multiply-add does 16 operations per instruction.
- Compilers use vector instructions when the inner loop walks memory in order with no surprises.

- **What helps the compiler.** Contiguous access, loop bounds known before the loop, no branches inside it, no Python objects.

#### [day3#loop-order] The same loops in another order read memory in sequence and run many times faster

*Memory order*

```python
# file: python · a parallel example: summing a matrix
for i in range(n):          # row by row: consecutive addresses
    for j in range(n):
        s += M[i, j]

for j in range(n):          # column by column: a jump of a whole row each step
    for i in range(n):
        s += M[i, j]
```

Memory arrives in 64-byte lines: walking a row uses all 16 numbers of each line; walking a column uses one.

#### [day3#jit] A just-in-time compiler turns typed Python loops into machine code at the first call

*Just-in-time compilation*

```python
# file: python · a parallel example
from numba import njit

@njit
def dot(a, b):
    s = 0.0
    for i in range(a.shape[0]):
        s += a[i] * b[i]
    return s                     # first call compiles for these types; later calls run machine code
```

#### [day3#tiling] Tiling cuts the loops into blocks that fit the cache, so each number loaded is reused many times

*Tiling*

- Work on T x T blocks of A, B and C at a time.
- Each number of a block is reused T times while it is in the cache.
- Choose T so the three blocks fit: 3 x T² x 4 bytes below the cache size.

- **A parallel example.** A 48 KB first-level cache: 3 x T² x 4 ≤ 48 KB gives T ≤ 64. Measure around that value: the best tile also depends on the vector width and the other cache levels.

#### [day3#parallel-threads] Giving each core its own rows of C uses every core without locks

*More cores*

- Split the outer loop over threads; each thread writes different rows.
- The speed-up stops at the slowest shared resource: memory bandwidth, or the cores the rest of the machine uses.

#### [day3#fusion-epilogue] Applying the bias and activation while each output is still in the cache saves whole passes over memory

*Operator fusion*

- **Three kernels.** Multiply writes the output; the bias pass reads and writes it; the ReLU pass reads and writes it again.
- **One fused kernel.** Each output row gets its bias and ReLU before it is written once.

The saving is 4 x the output's bytes of traffic; it matters when the output is large and the multiply is short.

#### [day3#predict-each-rung] Before each rung of the ladder, say what it removes and what will bind next

*Estimate first, again*

| Rung | Removes | Binds next |
| --- | --- | --- |
| Vectorise | the interpreter per operation | calls and memory order |
| Compile, reorder | Python entirely; strided reads | cache misses at large n |
| Tile | repeated reads from memory | vector use, one core |
| Fuse | extra passes over the output | the multiply itself |

#### [day3#vendor-library] A tuned library does everything at once: several levels of tiles, packing, vector kernels, all cores

*Why the library wins*

- Use the library for a plain multiply; you rarely beat it.
- Write a kernel when you need something the library does not do: a fusion, a shape it handles badly, a target it does not support.

> **Report in GFLOP/s.** Placing each version against the measured roof shows how much is left.

#### [day3#check-tiling] Which tile size fits?

*Checkpoint*

**Question:** Tiles of T x T float32 numbers from A, B and C must fit together in a 256 KB cache. What is the largest power of two for T?

- A. 256
- B. 64
- C. 128
- D. 512

#### [day3#lab-3-3] Speed up a matrix multiply by vectorising, tiling and compiling

Lab 3.3 · 40 min

From the entry's lab lines: take a matrix multiply from Python loops to vectorised, compiled, reordered and tiled versions, place each on your roofline in operations per second, and fuse bias and activation into one pass.

[D3_3.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D3_3.ipynb)

- [ ] The naive loop and its operations per second (6 min)
- [ ] Vectorise the inner loop (7 min)
- [ ] Compile with a just-in-time compiler and reorder the loops (8 min)
- [ ] Tile for the cache and choose the tile size (11 min)
- [ ] Fuse bias and activation into one pass (8 min)
- [ ] ✱ Stretch: Run the tiles in parallel with the compiler's parallel loop and compare with the vendor library

### Session 4: Benchmark hygiene and percentiles

#### [day3#s4] Benchmark hygiene and percentiles

*Session 4*

- Find what an unfair benchmark gets wrong
- Measure latency percentiles with warm-up and fixed inputs
- Report run-to-run variance over five runs with the conditions of the run

#### [day3#debrief-3-3] Each rung of the ladder removed one obstacle, and the library still stood above them all

*Debrief of Lab 3.3*

- Leaving Python and reading memory in order gave the largest jumps.
- Tiling paid only when the matrices outgrew the cache.
- Fusion saved traffic you could compute in advance.

#### [day3#benchmarks-lie] Most wrong performance claims come from a handful of avoidable mistakes

*Benchmark hygiene*

- Timing the first call.
- Different inputs in each run.
- Too few repetitions.

- Reporting only the mean.
- One run, on a busy machine.
- No record of the conditions.

#### [day3#warm-up] The first calls pay for things the steady state does not: discard them

*Warm-up*

- Compilation and kernel selection.
- Allocations and cold caches.
- A new connection, a server's first request.

- **But report it.** The cold start is a real cost for a job that starts often. Measure it separately and say which one a number is.

#### [day3#fixed-inputs] Use the same realistic inputs, in the same order, for every run you compare

*Fixed inputs*

- Random noise is not a realistic input: some models take different paths on it.
- A changing batch size changes the work per request.
- A fixed set from the test data, with a seed, makes runs comparable and repeatable.

#### [day3#percentiles] Latency has a long tail: report the median and a high percentile, not the mean

*Percentiles*

| Item | Value |
| --- | --- |
| p50 | 8 ms |
| mean | 10 ms |
| p90 | 14 ms |
| p99 | 40 ms |

A parallel example. The mean sits above the median and says nothing about the one request in a hundred that takes five times as long.

#### [day3#how-many-samples] A high percentile needs many samples: p99 of a hundred requests is one request

*Repetitions*

- With 100 samples, p99 is set by the slowest one or two.
- Thousands of samples give a p99 that holds still.
- Industry rules fix both a minimum count and a minimum duration.

#### [day3#closed-open] A closed loop waits for each answer; an open loop sends on its own clock, as real users do

*How load is sent*

- **Closed loop.** N clients, each sending its next request when the last returns. Measures service time; hides queueing, because a slow server slows the clients down.
- **Open loop.** Requests arrive at a set rate whatever the server does. Shows queueing and the knee; Day 4 uses it.

#### [day3#run-to-run] Repeat the whole benchmark five times; a claimed change must be larger than the spread

*Variance between runs*

**CV = σ / μ** coefficient of variation of a statistic across runs

- Each run on a fresh process: one run is one sample of the machine's state.
- Report the median of the runs and their range.

#### [day3#conditions] A benchmark report states the conditions, so that someone else can repeat it

*The conditions*

- Machine, system, versions, threads.
- Server settings: batch, wait, model variant.

- Client: loop type, clients or rate, inputs, warm-up, counts.
- What else was running; power mode.

#### [day3#industry-scenarios] Public inference benchmarks fix the scenario, the percentile and the minimum run

*How the industry does it*

| Scenario | Load | Reported |
| --- | --- | --- |
| Single stream | one query at a time | 90th-percentile latency |
| Server | Poisson arrivals at a target rate | queries per second under a 99th-percentile bound |

#### [day3#check-benchmark] What can you claim?

*Checkpoint*

**Question:** Version X had a p50 of 10.2 ms in one run; version Y had 9.8 ms in one run. Five earlier runs of X ranged from 9.5 to 11.0 ms. What can you claim?

- A. Nothing yet: the difference is smaller than X's spread between runs; run both several times
- B. Y is about 4% faster
- C. X is better, because its spread is known
- D. Y is also faster at p99

#### [day3#lab-3-4] A benchmark you can defend

Lab 3.4 · 40 min

Addition to the entry's lab lines. Run the supplied naive benchmark of the served box reader twice, then fix it with warm-up, fixed inputs, repetitions and percentiles, repeat it five times and write a benchmark report.

[D3_4.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D3_4.ipynb)

- [ ] Run the naive benchmark twice and compare (6 min)
- [ ] Add warm-up and fixed inputs (8 min)
- [ ] Repeat and report percentiles, not the mean (8 min)
- [ ] Five runs: the spread between runs (10 min)
- [ ] Write the benchmark report with its conditions (8 min)
- [ ] ✱ Stretch: Start a background load during one run and see which statistic moves first

#### [day3#wrap-up] Three things to keep from today

*Day 3 · what to keep*

- **Smaller is not faster.** Bits and zeros shrink storage; only less work, on kernels that use it, cuts time.
- **Feed the vector units.** Leave Python, read memory in order, tile for the cache, fuse the passes.
- **Defend the number.** Warm-up, fixed inputs, percentiles, five runs, the conditions written down.

#### [day3#next] Tomorrow: queues, batches, caches, energy and a ship, restrict or hold decision

*Before Day 4*

- Self-study module M3 (60 minutes): 4-bit packing, an 8-bit multiply and percentiles, with an auto-grader.
- Keep the run logs and charts of Labs 3.2 and 3.3: they are graded.
- Part B of the supervised estimation check is before Day 4: AI-off, memory and benchmarks.

## Day 4: Serving and the decision

Queues, batches, caches, energy, and a ship, restrict or hold decision

#### [day4#title] Serving and the decision

*SDAIA Academy · Machine Learning Systems on One Machine*

Day 4: Queues, batches, caches, energy, and a ship, restrict or hold decision

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · DEV-INF-201

#### [day4#day3-recap] Yesterday a smaller, faster model and a defensible benchmark; today a served one under load

*From Day 3*

- **Smaller is not faster.** Only less work, on kernels that use it, cuts time.
- **Feed the vector units.** Leave Python, read memory in order, tile, fuse.
- **Defend the number.** Warm-up, fixed inputs, percentiles, five runs, conditions.

> **Today.** Queues, batches, caches, energy, a hand-off, and ship, restrict or hold.

#### [day4#agenda] Serving and the decision

*Today*

- **Session 1 · Latency budgets and queueing under load**: Latency grows sharply as a server nears its capacity; budget the end-to-end time and stay below the knee
- **Session 2 · Dynamic batching and key-value caching**: Batching trades a short wait for throughput; a key-value cache stops a decoder re-reading what it has read
- **Session 3 · Energy per inference; hand-off to DEV-OPS-201**: Energy is power times time: estimate it per thousand boxes, state its uncertainty, and hand the service to operations
- **Session 4 · Two targets and a ship, restrict or hold decision**: A requirement sheet is a set of tests; two targets can get two different answers; the memo says why

### Session 1: Latency budgets and queueing under load

#### [day4#s1] Latency budgets and queueing under load

*Session 1*

- Relate arrival rate, service time and waiting with Little's law
- Measure latency percentiles under open-loop load at rising rates
- Split an end-to-end latency budget and choose a safe arrival rate

#### [day4#service-and-waiting] A request's latency is its service time plus the time it waits for the requests ahead of it

*Latency under load*

- **Service.** The work for this request: the model, the decoding, the reply. Days 1 to 3 made it smaller.
- **Waiting.** Zero with one client; it grows with the load, and it is the part that explodes.

> **What goes wrong.** A latency measured with one client is a service time. It says nothing about the latency at the dashboard's real traffic.

#### [day4#littles-law] Little's law: the number of requests inside equals the rate they arrive times the time each spends inside

*One law for any stable system*

**L = λ · W** L requests inside · λ arrivals per second · W seconds inside each

> **A parallel example.** 50 requests per second, each inside for 0.2 s on average: 10 requests are inside at any moment. If only 4 can be served at once, 6 are waiting.

#### [day4#utilisation] Utilisation is the arrival rate times the service time: the share of time the server is busy

*How busy*

**ρ = λ · S** capacity is 1 / S for a server that serves one request at a time; ρ must stay below 1

- At ρ ≥ 1 the queue grows without end: latency is set by how long you watch.
- A parallel example: service 4 ms, 150 requests per second: ρ = 0.6.

#### [day4#the-knee] Waiting grows slowly at first, then sharply as utilisation nears one

*The knee*

Mean time inside, in multiples of the service time, for one server with random arrivals and service times (W = S / (1 - ρ)):

| Item | Value |
| --- | --- |
| ρ 0.5 | 2 x |
| ρ 0.8 | 5 x |
| ρ 0.9 | 10 x |
| ρ 0.95 | 20 x |

> **Takeaway.** Going from 0.5 to 0.95 utilisation doubles the traffic and multiplies the latency by ten.

#### [day4#tail-first] Random arrivals come in bursts, so the 99th percentile rises long before the median

*The tail moves first*

- Even at moderate load, a burst of arrivals makes the requests behind it wait.
- The median moves only when waiting becomes common.
- A requirement names a percentile and a rate: "p99 at most X ms at Y requests per second".

> **What goes wrong.** A p99 from a few hundred requests moves between runs: repeat the sweep before you trust a rate.

#### [day4#open-loop-again] Measure a queue with an open loop, and count each latency from the moment the request was due

*Measuring a queue*

- **Closed loop hides the knee.** A slow server slows its clients, so fewer requests arrive and the queue never grows.
- **Due time, not send time.** A request the client sent late has already waited; counting from the due time keeps that wait.

#### [day4#fan-out] When one answer needs many calls, the rare slow call becomes the common case

*Tails at scale*

**1 - 0.99¹⁰⁰ ≈ 63%** of requests that each wait for 100 calls meet at least one call slower than its p99

Large services cannot remove all variability; they build tolerance to it, such as sending a second copy of a slow call.

#### [day4#budget-split] Split the end-to-end budget into parts, and give the server only what the other parts leave

*The latency budget*

| Part (a parallel example) | p99, ms |
| --- | --- |
| Capture and upload | 120 |
| Network | 30 |
| Server: queue and model | ? |
| End to end | 250 |

The server gets at most 100 ms. Percentiles do not add exactly; adding them is the safe side.

#### [day4#safe-rate] The safe rate is the highest measured rate whose p99 fits the server's budget, with every lower rate fitting too

*Choosing a rate*

- Stop at the first rate that fails: one lucky run above it proves nothing.
- Keep headroom for bursts and for a busier machine.
- A rate cap is a restriction operations can enforce: Session 4.

#### [day4#check-queue] Where is the queue?

*Checkpoint*

**Question:** A served model completes 120 requests per second and the mean latency is 50 ms. The server runs one request at a time, each in 6 ms. How many requests are inside the system on average, and what does that say?

- A. About 0.12: the server is mostly idle
- B. About 6: one is being served, so about five are waiting
- C. Exactly 1, since only one is served at a time
- D. 120, because every request of the second is inside

#### [day4#lab-4-1] Find the knee

Lab 4.1 · 40 min

Addition to the entry's lab lines. Measure the served box reader's service time, load it at four arrival rates in an open loop, compare the percentiles with a queue simulation, and choose the highest rate that keeps the 99th percentile inside the budget.

[D4_1.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D4_1.ipynb)

- [ ] Measure service time with one client (6 min)
- [ ] Capacity and utilisation from Little's law (7 min)
- [ ] Open-loop load at four rates (12 min)
- [ ] Compare with a queue simulation (8 min)
- [ ] Split the latency budget and choose a safe rate (7 min)
- [ ] ✱ Stretch: Serve with two model threads and see how the knee moves

### Session 2: Dynamic batching and key-value caching

#### [day4#s2] Dynamic batching and key-value caching

*Session 2*

- Implement a key-value cache for a small decoder and prove its output unchanged
- Compute the cache's memory per request by hand and check it
- Load-test a decoder served with dynamic batching and report median and 99th-percentile latency, throughput and variance over five runs

#### [day4#debrief-4-1] Little's law held, the knee showed, and a shared machine moved it while you measured

*Debrief of Lab 4.1*

- L = X · R came out at the number of clients in every closed-loop run.
- Median p99 rose gently, then sharply near capacity; single runs had stalls that only repeats exposed.
- The simulation drew the shape; the real knee came earlier when the machine got busier.
- The model ran for only part of each request: the rest was the HTTP work around it.

#### [day4#why-batch] Running several requests as one batch pays the fixed cost of a call once for all of them

*Dynamic batching*

- **Throughput rises.** The per-call overhead of Day 2 and the weights' reads are shared across the batch.
- **Latency may rise.** A request waits for others to arrive, and a bigger batch takes longer to run.

#### [day4#batching-window] A batcher takes the first request, waits a short window for others, and runs what it has

*How a batcher works*

1. **1 · First request** Starts the window
2. **2 · Collect** Until max_batch, or max_wait elapses
3. **3 · Run** One call; each reply goes back to its request

> **Two settings.** max_batch caps the work per call; max_wait caps the extra latency a request can pay.

#### [day4#batch-tradeoff] The requirement chooses the window: the widest that still meets the latency budget

*Choosing the window*

- Load-test each setting at the real traffic, five runs each.
- Among those that meet the budget, take the highest throughput.

#### [day4#decoding-steps] A decoder reads its prompt in one pass, then writes one token per step, each step reading all before it

*A decoder*

- **Prefill.** The whole prompt in one pass: many positions at once, compute-bound.
- **Decode.** One new position per step, attending to every earlier one: many small steps, overhead- and memory-bound.

The row-order model: 24 readings and a separator in, 24 readings out, in the record's order.

#### [day4#recompute] Without a cache, step k recomputes the keys and values of every earlier position

*Without a cache*

- A parallel example: a 100-token prompt and 100 new tokens cost 100 + 101 + ... + 199 position passes, about 15,000, against 200 with a cache.
- The keys and values of earlier positions never change: computing them again is waste.

#### [day4#kv-cache] Keep each layer's keys and values; each new step computes one position and attends over what was kept

*The key-value cache*

```
# file: python · a parallel example: one attention step with a cache
q, k, v = project(x_new)          # one new position
K = torch.cat([K_kept, k], dim=2)  # append, never recompute
V = torch.cat([V_kept, v], dim=2)
out = attention(q, K, V)           # the new query sees all
```

> **What goes wrong.** Masking: the prompt pass is causal; a single new token may see everything before it.

#### [day4#prove-unchanged] A cache must not change a single output token: prove it on many inputs before you time it

*An optimisation, not a change*

- Greedy decoding is deterministic: compare token by token with the uncached version.
- Only then compare the time.

#### [day4#cache-arithmetic] The cache holds two tensors per layer, one number per width per position kept, for every sequence in the batch

*Cache arithmetic*

**2 · layers · positions · width · bytes** per sequence; times the batch

> **A parallel example.** 12 layers, width 768, 1,024 positions, 2 bytes per number: 2 x 12 x 1,024 x 768 x 2 ≈ 36 MiB per sequence. A batch of 32 needs over 1 GiB.

#### [day4#beyond-batching] Large-model servers schedule per step and page the cache; DEV-INF-401 takes it from here

*Where this goes next*

- Iteration-level scheduling: a finished sequence leaves the batch and a new one joins at the next step.
- Paged cache memory: the cache in fixed blocks, so little of it is wasted.

#### [day4#check-batching] Which setting?

*Checkpoint*

**Question:** A served model must keep p99 under 200 ms. Five runs of each setting give these medians: no batching, p99 150 ms at 60 per second; batch 8 with a 5 ms wait, p99 180 ms at 140 per second; batch 16 with a 20 ms wait, p99 240 ms at 170 per second. Which setting do you choose?

- A. Batch 16: the highest throughput
- B. No batching: the lowest latency
- C. None yet: the differences are within noise
- D. Batch 8 with a 5 ms wait

#### [day4#lab-4-2] Serve a small transformer with batching and a key-value cache, and load-test it

Lab 4.2 · 45 min

From the entry's lab lines: add a key-value cache to the row-order model and prove its output unchanged, size the cache, serve the model with dynamic batching, and load-test three batching settings, five runs each.

[D4_2.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D4_2.ipynb)

- [ ] Generate without a cache and time each token (6 min)
- [ ] Add the key-value cache and prove the output unchanged (12 min)
- [ ] Cache memory per request, by hand and measured (6 min)
- [ ] Serve with dynamic batching (9 min)
- [ ] Load-test three batching settings, five runs each (12 min)
- [ ] ✱ Stretch: Cap the batch by cache memory instead of by request count

### Session 3: Energy per inference; hand-off to DEV-OPS-201

#### [day4#s3] Energy per inference; hand-off to DEV-OPS-201

*Session 3*

- Estimate energy per thousand predictions from busy time and power
- State the uncertainty of an energy estimate
- Prepare a hand-off sheet for the operations team

#### [day4#debrief-4-2] The cache kept every token and cut the time per row; with eight clients waiting, batching cut the queue

*Debrief of Lab 4.2*

- The cache holds prompt + new - 1 positions: the last token is returned, never fed back.
- The cache saved a similar factor at batch 1 and at batch 8; one timing on a busy machine can even reverse it, so compare medians.
- The five-run ranges decided between close settings.

#### [day4#energy-power-time] Energy is power times time, so an estimate needs both, per unit of useful work

*Energy*

**E = P · t** joules = watts x seconds · report joules per 1,000 boxes

> **A parallel example.** 20 W while busy, 2 ms of busy time per box: 40 mJ per box, 40 J per 1,000 boxes.

#### [day4#power-sources] Read a counter if the machine gives you one; otherwise state an assumption, with a range and its source

*Where the watts come from*

| Source | What it covers |
| --- | --- |
| Processor package counter (Linux powercap) | Processor and memory controller; often readable by administrators only |
| Accelerator board power (from the driver) | The board alone, not the host |
| A meter at the wall socket | The whole machine, idle included |
| A stated assumption | Whatever you say it covers, with low and high values |

#### [day4#whole-incremental] Whole-machine energy charges everything drawn while busy; incremental charges only what the work adds above idle

*Whose energy*

- **Whole machine.** The machine exists only for this service: its idle draw is the service's cost too.
- **Incremental.** The machine is on anyway: only busy minus idle is the service's cost.

> **What goes wrong.** Comparing one team's whole-machine figure with another's incremental figure.

#### [day4#batch-energy] Whatever cuts busy time per box cuts energy per box: batching, a smaller model, a kernel that skips work

*Less time, less energy*

- At batch 1 the fixed cost per call dominates, and the machine draws power through it.
- A variant that is smaller but not faster on this target saves storage, not energy.
- Finish fast and let the machine idle: lower power states save more than slow running.

#### [day4#energy-varies] Energy per inference varies by orders of magnitude between tasks; generating text costs far more than classifying

*Scale of the numbers*

- **Classification.** One forward pass per input, small output: the box reader's case.
- **Generation.** One pass per generated token, a growing cache: the row-order model's case, at a tiny scale.

#### [day4#energy-range] An energy estimate is a range: low time with low power, high time with high power, and the source of each

*Uncertainty*

- Time: the quartiles of the busy time per box, from repeated runs.
- Power: the counter's reading with a band, or the assumption's low and high.
- Say which part dominates the range: that is where better data would help.

#### [day4#target-energy] The roofline gives a lower bound on time per box on each target, and its power turns that into energy

*An estimate per target*

| A parallel example: 1 MFLOP per box | GFLOP/s | Watts | J per 1,000 |
| --- | --- | --- | --- |
| **LP-1** Laptop CPU | 400 | 30 | 0.075 |
| **SB-1** Single-board | 30 | 6 | 0.2 |
| **MC-1** Microcontroller | 0.2 | 0.1 | 0.5 |

A bound, not a forecast: measured energy at batch 1 is often far above it, because the call overhead is not in the roofline.

#### [day4#handoff-what] Operations runs the service; you hand over what you measured and the limits you measured it under

*Hand-off to DEV-OPS-201*

- **Theirs (DEV-OPS-201).** Containers, health checks, monitoring, rollout and rollback.
- **Yours, on one sheet.** The command and settings, the model and its weakest class, p50 and p99 at a stated load, the energy range, what was not measured.

#### [day4#watch-signals] Give operations each signal to watch with a threshold taken from your measurements

*Signals*

| Signal | Alert when |
| --- | --- |
| p99 latency | Well above the measured p99 at that load |
| Error rate | Above a stated share |
| Accuracy on a periodic audit sample | Below the measured accuracy minus a margin |
| The weakest class on the audit | Below its measured accuracy minus a margin |

#### [day4#handoff-roles] The engineer measures, the operations lead accepts and operates, the station technician runs it: three people

*Who does what*

- Whoever produced the evidence does not also accept it.
- The sheet names roles, not people, and each role signs its own part.

#### [day4#check-energy] Which estimate goes in the memo?

*Checkpoint*

**Question:** A model runs on a laptop that is on all day anyway. Busy time: 3 ms per item. No counter; assumed power 20 to 40 W busy, 4 to 6 W idle. What goes in the memo?

- A. Incremental 42 to 108 J per 1,000 items, from assumed power, with the whole-machine range beside it
- B. 90 J per 1,000 items
- C. Nothing: no counter, no estimate
- D. Whole-machine energy only: the safer figure

#### [day4#lab-4-3] Joules per box

Lab 4.3 · 40 min

Addition to the entry's lab lines. Measure the busy time per box at two batch sizes, read a power counter or state a power assumption, estimate energy per 1,000 boxes for three variants with a range, and write the hand-off sheet for operations.

[D4_3.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D4_3.ipynb)

- [ ] Busy time per box at two batch sizes (8 min)
- [ ] Power: read a counter or state an assumption (7 min)
- [ ] Energy per 1,000 boxes for three variants (10 min)
- [ ] Put a range on the estimate (7 min)
- [ ] Hand-off sheet for the operations team (8 min)
- [ ] ✱ Stretch: On the notebook GPU, read the board power while the batch runs

### Session 4: Two targets and a ship, restrict or hold decision

#### [day4#s4] Two targets and a ship, restrict or hold decision

*Session 4*

- Turn a requirement sheet into pass or fail tests
- Decide ship, restrict or hold for each target with the evidence
- Plan the capstone measurements on two targets

#### [day4#debrief-4-3] Batching cut the energy per box most, and the power assumption, not the timing, set the width of the range

*Debrief of Lab 4.3*

- Batch 64 used a fraction of batch 1's energy per box on every variant.
- The simulated 8-bit variant saved storage, not energy, on this machine.

#### [day4#requirement-sheet] A requirement sheet is a set of tests: a metric, a limit, the conditions, and whether it must or should pass

*The requirement sheet*

| A parallel example | Kind |
| --- | --- |
| Per-class accuracy at least 0.90 on the held-out set | must |
| p99 at most 80 ms at 30 requests per second, open loop | must |
| Peak memory at most 256 MiB | must |
| Energy at most 50 J per 1,000, high end | should |

#### [day4#two-targets] The same model can pass on one target and fail on another, so each target gets its own answer

*Two targets*

- **LP-1 laptop CPU.** Memory to spare, many cores: latency usually passes.
- **SB-1 single-board computer.** Little memory, slower cores: latency at the full rate may fail.

> **The stand-in.** Without the board, the course uses this machine on one thread with the memory meter. Slower than a laptop, not a faithful board: say so.

#### [day4#three-answers] Ship if every must passes; restrict if a stated limit makes it pass; hold if nothing does

*The decision*

- **Ship.** Every must passes, with the evidence.
- **Restrict.** Passes under a limit operations can enforce: a rate cap, one target only, a class sent to a person.
- **Hold.** A must fails and no restriction fixes it.

#### [day4#evidence] Each line of the sheet needs its own evidence, measured the way the course taught it

*Evidence per line*

- Latency: p50 and p99 at the stated rate, five runs, conditions written down.
- Accuracy: overall and per class, on the held-out split, before and after each change.
- Memory: the measured peak, beside the estimate made before.
- Energy: a range with its source.

#### [day4#memo-shape] One page: the answer per target first, then the evidence, the limits, and what would change the answer

*The memo*

1. **1 · Answer** Ship, restrict or hold, per target
2. **2 · Evidence** Each requirement: value, limit, pass
3. **3 · Limits** What was not measured; what would change it

#### [day4#who-decides] The engineer recommends; the owner of the requirement decides and signs

*Segregation of duties*

- The memo says "recommended by" and "decided by": two different roles.
- The engineer who measured does not also approve.

#### [day4#standin-honesty] A stand-in shows the direction of a result, not its size: state what it is wherever you use it

*Honest stand-ins*

- One thread on a laptop is not a single-board computer's core or memory system.
- A memory meter counts the framework's tensors, not the whole process.

#### [day4#capstone-brief] One model, two targets, a benchmark report and a ship, restrict or hold memo, defended in ten minutes

*The capstone*

- The box reader, or a variant of it, on LP-1 and on the notebook GPU or a provided board.
- Estimate first, then measure; five runs; per-class accuracy; an energy range.
- Five minutes of talk; five in which the assessor names one benchmark to re-run live, and asks.

- **Rubric.** Requirement on both targets 25 · benchmark method 20 · compression or acceleration measured 20 · estimate and gap 15 · memo with energy and limits 20

#### [day4#check-decision] Ship, restrict or hold?

*Checkpoint*

**Question:** On the board, a model meets the accuracy and memory musts. Its p99 is 130 ms at the required 40 requests per second, against a must of 100 ms; at 25 per second it is 85 ms. The sheet allows a rate cap. Energy, a should, was not measured.

- A. Ship: accuracy and memory pass
- B. Hold until energy is measured
- C. Restrict to at most 25 requests per second, and report energy as not measured
- D. Hold: a must failed

#### [day4#lab-4-4] Ship, restrict or hold

Lab 4.4 · 40 min

Addition to the entry's lab lines. Check a supplied results table for the row-order model on two coded targets against a practice requirement sheet, decide ship, restrict or hold for each, run the one-thread stand-in for a second target, and plan your capstone measurements.

[D4_4.ipynb](https://sdaiaacademy.github.io/dev-inf-201/labs/D4_4.ipynb)

- [ ] Read the requirement sheet as tests (6 min)
- [ ] Check the supplied results table against it (10 min)
- [ ] Ship, restrict or hold for each target, with the reason (8 min)
- [ ] Run the one-thread stand-in for a second target (8 min)
- [ ] Plan your capstone measurements (8 min)
- [ ] ✱ Stretch: Name the one measurement that would turn a hold into a ship

#### [day4#course-recap] Estimate, measure, change one thing, measure again, and decide with the evidence

*The course in one line*

- **Day 1.** Roofs and the binding constraint.
- **Day 2.** Overhead, memory, input.
- **Day 3.** Smaller, faster, defended.
- **Day 4.** Served, priced, decided.

#### [day4#wrap-up] Three things to keep from today

*Day 4 · what to keep*

- **Stay left of the knee.** A latency is a percentile at a rate; the tail rises first.
- **Share the call, keep the cache.** Batch within the budget; never recompute what was read.
- **Decide with ranges.** Energy and latency as ranges, a decision per target, signed by its owner.

#### [day4#next] Next: build the capstone on two targets, then defend it in ten minutes

*Before the capstone day*

- Tracked build (120 minutes): labs/capstone/BRIEF.md and the requirement sheet.
- Commit the run logs, the benchmark report and the memo; rehearse one live re-run.
- Keep the run log of Lab 4.2: it is graded.

## Capstone: Capstone: one model, two targets, one decision

Five minutes of talk, then five in which the assessor names a benchmark to re-run live

#### [capstone#title] Capstone: one model, two targets, one decision

*SDAIA Academy · Machine Learning Systems on One Machine*

Capstone: Five minutes of talk, then five in which the assessor names a benchmark to re-run live

AI Engineering Track · 4 teaching days + capstone day · 5 min talk and demo · 5 min Q&A · DEV-INF-201

#### [capstone#agenda] How the defences run

*Capstone day*

- **Opening and final preparation**: the rules, then a rehearsal of the talk and the live re-run
- **Twelve defences**: each one timed: a talk, then a live re-run and questions
- **Review and the follow-up task**: what the defences showed, then the task tracked after the course

#### [capstone#the-task] One model on two targets, measured against the sheet, and a decision per target that you defend

*The task, again*

- **The evidence.** Estimates committed first, profiler summaries, run logs, five-run benchmarks.
- **The report.** p50, p99, throughput and spread at the required rate, with the conditions.
- **The memo.** Ship, restrict or hold per target, energy as a range, limits, who decides.

#### [capstone#rubric] Five criteria, 100 points; the oral defence is marked on its own

*How the capstone is marked*

| Item | Value |
| --- | --- |
| Requirement sheet on both targets | 25 |
| Benchmark method | 20 |
| Compression or acceleration, measured | 20 |
| Estimate before measurement | 15 |
| Decision memo | 20 |

> **The pass rule.** At least 60% on the capstone, and 70% over the whole course.

#### [capstone#format] Ten minutes: five of talk, then five in which the assessor names a benchmark to re-run live

*Format*

- **Five minutes of talk.** The decision per target first, then the evidence that carries it, then the limits.
- **Five minutes with the assessor.** One benchmark from the repository, chosen by the assessor, re-run now; questions on its result and on the memo.

> **Peer notes.** After each defence, everyone writes one strength and one question.

#### [capstone#rerun-rules] The re-run is the authenticity check: the same command, the same method, a result inside the reported spread

*The live re-run*

- One command from the repository's README, about two minutes.
- Read the result aloud against the report: inside the range or not, and why.
- A shorter run of the same method is fine if the README says how it differs.

#### [capstone#running-order] Who defends when

*Running order*

| # | Participant | Second target |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |

| # | Participant | Second target |
| --- | --- | --- |
| 7 |  |  |
| 8 |  |  |
| 9 |  |  |
| 10 |  |  |
| 11 |  |  |
| 12 |  |  |

#### [capstone#final-prep] Final preparation · 40 minutes

*Before the first defence*

Rehearse the talk once, run every benchmark in your README once on this machine.

#### [capstone#now-presenting] Talk

*Now defending*

##### Re-run and questions

#### [capstone#review] What the defences showed

*Trainer review*

- **Strongest patterns.** What several repositories got right.
- **Common gaps.** What most would fix next.
- **One surprise.** A result nobody predicted.

#### [capstone#follow-up] Within a month: apply the method once to a model you work with, and send the memo

*The tracked follow-up task*

- Estimate first, then profile and benchmark it on the machine it runs on.
- Change one thing, measure again, with per-class or per-group results.
- A one-page memo: ship, restrict or hold, with the energy range and the limits.

#### [capstone#what-next] Where to go next

*After the course*

- **DEV-OPS-201:** run the service: containers, health checks, monitoring, rollout. Bring your hand-off sheet.
- **DEV-INF-302 to DEV-INF-304:** accelerators, device runtimes, energy on devices.
- **DEV-INF-401 and DEV-INF-402:** large-model serving and distributed training.

#### [capstone#thanks] Thank you

*SDAIA Academy*

Machine Learning Systems on One Machine
