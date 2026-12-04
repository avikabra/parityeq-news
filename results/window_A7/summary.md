# ParityEQ News — feed results, Oct 4-7, 2026

Pool: 2000 articles ingested over 4 days. Each day's pool is ranked into a full feed per user.
Lean labels: 243 of 2000 articles (12%) carry an outlet's AllSides rating; the rest carry an article-level estimate from their own text (classifier cross-validated accuracy 58% on rated articles).
Tilt is measured on the political dimension only.
Objective J = L (lean imbalance, top 10) + R (claim repetition, top 100) + F (frame concentration, top 3),
minimised subject to a utility floor and a top-100 claim-coverage floor.

## User 1 — Policy & Economy (mean over 4 days)

| | L (top 10) | R (top 100) | F (top 3) | J | Utility kept |
| --- | --- | --- | --- | --- | --- |
| Before | 0.374 | 0.090 | 0.241 | 0.706 | 81.0% |
| Ours | 0.024 | 0.005 | 0.134 | 0.164 | 93.0% |

## User 2 — Health & Tech (mean over 4 days)

| | L (top 10) | R (top 100) | F (top 3) | J | Utility kept |
| --- | --- | --- | --- | --- | --- |
| Before | 0.297 | 0.114 | 0.218 | 0.630 | 64.7% |
| Ours | 0.036 | 0.005 | 0.134 | 0.174 | 93.3% |

## User 3 — Courts & Climate (mean over 4 days)

| | L (top 10) | R (top 100) | F (top 3) | J | Utility kept |
| --- | --- | --- | --- | --- | --- |
| Before | 0.313 | 0.105 | 0.252 | 0.670 | 76.3% |
| Ours | 0.015 | 0.005 | 0.133 | 0.153 | 93.3% |
