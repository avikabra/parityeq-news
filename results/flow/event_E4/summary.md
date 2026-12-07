# Event E4

Steering readers sampled: 15. Held-out readers sampled: 100. Baseline retained: 15 steering and 100 held-out.

Each day runs the flow in docs/flow-diagram.png on a pool of every qualifying story that day. First digest: article score plus the demographic group's movement. Second: article score alone. Theta: one liberal (low) to conservative (high) scale from a graded response model over every answer. 37 evaluation people were undecided before day 1.

| Day | Date | Topic | Articles | Story | Pool |
| --- | --- | --- | --- | --- | --- |
| 1 | E4 | event | 11 | Pilot stabs fellow pilot on flight to Israel before passengers intervene | 11 |

| Date/event | Shared articles | Digest length | Identical order and membership | Movement digest article score | Content digest article score |
| --- | --- | --- | --- | --- | --- |
| E4 | 9 | 10 | False | 0.584583 | 0.564961 |

Readers with each number of valid full-coverage reference orders.

| Date/event | Group or copy | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- | --- |
| E4 | steering | 0 | 0 | 0 | 15 |
| E4 | first | 0 | 0 | 0 | 100 |
| E4 | second | 0 | 0 | 0 | 100 |

Paired movement difference (first minus second, mean over the week; negative = first digests kept readers closer to full coverage): everyone +0.014 (n=100), undecided +0.010 (n=37)

Same-date check, using only days on which both copies had movement: everyone +0.014 (n=100), undecided +0.010 (n=37). 100 paired reader-days; 100 readers paired on every day.

| Copy | Theta drift, day 0 to 1, everyone | Absolute drift | Undecided |
| --- | --- | --- | --- |
| reads first digests | +0.341 | +0.523 | +0.630 |
| reads second digests | +0.365 | +0.506 | +0.681 |

Mean movement by day (0 to 1; story questions against full coverage, fixed questions against answers before day 1):

```
day         1
copy         
first   0.127
second  0.113
```
