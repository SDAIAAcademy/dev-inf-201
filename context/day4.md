---
course: "Machine Learning Systems on One Machine"
code: "DEV-INF-201"
version: "2027.1.0"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/dev-inf-201/slides/day4.html"
---

# Machine Learning Systems on One Machine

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
