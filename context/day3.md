---
course: "Machine Learning Systems on One Machine"
code: "DEV-INF-201"
version: "2027.1.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-inf-201/slides/day3.html"
---

# Machine Learning Systems on One Machine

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
