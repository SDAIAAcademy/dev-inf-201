---
course: "Machine Learning Systems on One Machine"
code: "DEV-INF-201"
version: "2027.1.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-inf-201/slides/day2.html"
---

# Machine Learning Systems on One Machine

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
