# Requirement sheet: the box reader service

Owner: the operations lead of the field survey contractor (fictional). The ML systems engineer
measures against it and recommends; the operations lead decides.

Each line is a test: a metric, a limit, the conditions, and whether it **must** or **should**
pass. A must decides ship, restrict or hold; a should is reported in the memo. Where a line names
an allowed restriction, a target that passes only under that restriction is a **restrict**.

| Id | Kind | Requirement | Conditions | Allowed restriction |
|---|---|---|---|---|
| C-1 | must | Overall accuracy at least 0.93 | The held-out test split of the course (seed 2027), all boxes | None |
| C-2 | must | Accuracy on every digit at least 0.80 | The same split, per digit | Boxes read as a failing digit are sent to a person for checking; name the digit |
| C-3 | must | p99 latency at most 50 ms at 100 boxes per second | Served over HTTP on the target, open loop with random arrivals, one box per request, fixed inputs, median of five runs | A rate cap of 50 boxes per second, if p99 is at most 50 ms there |
| C-4 | must | Peak memory at most 16 MiB on SB-1, 256 MiB on LP-1 and NB-1 | Weights plus the peak tensor memory of inference at your serving batch, measured with the course's meter or the device's allocator | None |
| C-5 | must | Stored model at most 0.5 MiB on SB-1 | The file the service loads | None |
| C-6 | should | Energy at most 30 J per 1,000 boxes, high end of the range | Incremental, at your serving batch, with the power source stated | Not applicable |

Report every line for both targets, including the lines that only constrain one of them (C-4
and C-5): a line that does not apply to a target is reported as "not applicable".
