# Benchmark write-up: the box reader on two targets

A template for the capstone's benchmark report. Replace every line in angle brackets. Every
number here comes from a run log in `logs/`.

## Conditions

| | LP-1 | <second target> |
|---|---|---|
| Machine | <operating system, architecture, logical processors, accelerator: from `U.machine()`> | <...> |
| Versions | <Python, framework> | <...> |
| Model | <variant, stored size, precision> | <...> |
| Server | <max batch, max wait, model threads> | <...> |
| Load | <open loop, rate, one box per request, fixed inputs, warm-up requests, measured requests> | <...> |
| Runs | five, each on a fresh server | <...> |
| What else was running | <write it down> | <...> |

## Results

| Target | Run | p50 ms | p99 ms | Throughput per s | Errors |
|---|---|---|---|---|---|
| LP-1 | 1 | | | | |
| ... | | | | | |

Between runs, per target: the median and the range of p50 and of p99, and the coefficient of
variation of p50.

## Estimate against measurement

| Target | Estimated time per box | Measured | Ratio | Why they differ |
|---|---|---|---|---|
| LP-1 | | | | |

## How to re-run each benchmark

One command per benchmark, as in the repository's README, and how long it takes.
