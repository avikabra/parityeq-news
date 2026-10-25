# ParityEQ News — feed results, Oct 1-3, 2026

Pool: 1500 articles ingested over 3 days. Each day's pool is ranked into a full feed per user.
Lean labels: 184 of 1500 articles (12%) carry an outlet's AllSides rating; the rest carry an article-level estimate from their own text (classifier cross-validated accuracy 52% on rated articles).
Tilt is measured on the political dimension only.
Objective J = L (lean imbalance, top 10) + R (claim repetition, top 100) + F (frame concentration, top 3),
minimised subject to a utility floor and a top-100 claim-coverage floor.

## User 1 — Policy & Economy (mean over 3 days)

| | L (top 10) | R (top 100) | F (top 3) | J | Utility kept |
| --- | --- | --- | --- | --- | --- |
| Before | 0.404 | 0.106 | 0.266 | 0.775 | 76.1% |
| Ours | 0.017 | 0.002 | 0.139 | 0.159 | 93.0% |

## User 2 — Health & Tech (mean over 3 days)

| | L (top 10) | R (top 100) | F (top 3) | J | Utility kept |
| --- | --- | --- | --- | --- | --- |
| Before | 0.315 | 0.166 | 0.240 | 0.722 | 65.2% |
| Ours | 0.053 | 0.014 | 0.138 | 0.205 | 92.9% |

## User 3 — Courts & Climate (mean over 3 days)

| | L (top 10) | R (top 100) | F (top 3) | J | Utility kept |
| --- | --- | --- | --- | --- | --- |
| Before | 0.373 | 0.119 | 0.266 | 0.757 | 71.7% |
| Ours | 0.017 | 0.006 | 0.145 | 0.168 | 92.9% |
