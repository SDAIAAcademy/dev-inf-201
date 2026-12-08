# Decision memo: the box reader on two targets

One page. Written for the operations lead, who decides. Replace every line in angle brackets.

## 1 · Recommendation

| Target | Recommendation | In one sentence, why |
|---|---|---|
| LP-1 laptop CPU | <ship / restrict / hold> | <the requirement that decides it> |
| <NB-1 or SB-1, or the SB-1 stand-in> | <ship / restrict / hold> | <...> |

Restrictions, if any: <the limit, and who enforces it>

## 2 · Evidence per requirement

| Id | Target | Estimate (before) | Measured (median of five runs, range) | Limit | Pass |
|---|---|---|---|---|---|
| C-1 | LP-1 | <...> | <...> | at least 0.93 | <yes / no> |
| ... | | | | | |

The model: <variant and how it was made>, <stored size>. Per-digit accuracy before and after
each compression or acceleration step: <table or link to logs/>. The weakest digit: <digit,
accuracy>.

## 3 · Energy

<J per 1,000 boxes on each target, whole-machine and incremental, as ranges; the power source:
a counter or a stated assumption; which part of the range dominates>

## 4 · Limits and what would change the answer

- <what was not measured, and why>
- <where a stand-in was used, and what it leaves unknown>
- <the one measurement or change that would turn each restrict or hold into a ship>

## 5 · Roles

| Role | Part |
|---|---|
| ML systems engineer | Measured and recommends: <your role only; no names needed in a practice memo> |
| Operations lead | Decides and signs: <to sign> |
| Scanning-station technician | Runs the service at the station once decided |

The engineer who measured does not also approve the decision.
