---
course: "Machine Learning Systems on One Machine"
code: "DEV-INF-201"
version: "2027.1.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-inf-201/slides/day1.html"
---

# Machine Learning Systems on One Machine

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
