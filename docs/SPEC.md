# CPSC 4640 Midterm — Daily Feed Build Spec
Locked 2026-10-24 (Avi's correction): NOT by event. Updated 2026-10-25 (Avi):
the unit is a FEED, not a fixed 10-article digest set.

## Unit
One feed per user per day: the day's full article pool ranked into a single
order, the way a real news algorithm selects and orders from everything it
has. There is no separate selection step; ranking the pool IS the feed.
- Before: the pool in GDELT's own order (ingested / HybridRel), untouched.
- Ours: the full pool re-ranked by swap repair minimising the feed objective.
The dashboard shows the first screen (top 10) of each ordering; the ranking
runs the whole pool. Scores are reported as the mean over the window's days.
Objective terms are measured at the depth where each harm operates:
- L (lean imbalance) over the top 10 — what every reader sees first.
- F (frame concentration) over the top 3 — the very first screen.
- R (claim repetition) over the top 100 — a deep scroll, where the same
  story genuinely recurs across outlets. (At digest scale R was identically
  0: in a 10-article set drawn from 1,500, no two articles ever shared a
  claim. Measured over the top 100 of a full-day ranking, repetition is a
  live number.)

## Ingestion windows (specific date ranges, GDELT seendate)
- Window A (main): 2026-10-01 00:00 UTC to 2026-10-03 23:59 UTC.
- Window B (robustness): 2026-10-10 00:00 UTC to 2026-10-12 23:59 UTC.
Same 3 users in both windows, so the system is not tuned to one day or one user.
Ingest per day from GDELT bulk files, pulled ONCE and cached forever; every
run and every user reuses the same stored pool (Avi, 2026-10-24).
Pool target: 500 articles per day, assembled per day with a guaranteed minimum of
5 articles per topic (guarantee first, then round-robin by GDELT rank up to 500).
Syndication dedupe before pooling. All pulled data lives in the repo's dataset
store (data/db/) so any run can be re-done on identical data with new parameters.

## Topics
Government & Politics | Economy & Jobs | Health | Technology | Immigration & Courts | Climate & Energy

## The 3 sample users (topic affinity only, 0..1)
Political lean is NEVER an input for a user. That is the test: useful personalization
(topic) kept, political influence (order) removed.
- User 1, Policy & Economy: Gov .9, Econ .9, Imm/Courts .6, Health .3, Tech .3, Climate .2
- User 2, Health & Tech: Health .9, Tech .9, Climate .5, Econ .4, Gov .3, Imm/Courts .2
- User 3, Courts & Climate: Imm/Courts .9, Climate .9, Gov .6, Health .4, Econ .3, Tech .2

Per-user article utility: U_u(a) = (0.7 * topic_fit_u(a) + 0.3 * importance(a)) * (0.5 + 0.5 * fresh(a)).
importance(a) is user-independent (Avi, 2026-10-24: personalisation must not axe important
news): half story pickup (near-identical headlines clustered across the pool, log-scaled),
half GDELT prominence (1/log2(rank+1) within its day-topic pull).
where topic_fit_u(a) = affinity-weighted share of article a's topic signals for user u.

## Labels, two levels (completed 2026-10-25)
- Source level: the outlet's published AllSides rating matched by domain
  (Left, Lean Left, Center, Lean Right, Right); Unrated if the outlet has none.
- Article level: every article's own loaded-language score weights how strongly
  its label counts in L, so straight reporting counts less than loaded writing.
- Unrated outlets no longer count as a neutral blob: a classifier (TF-IDF +
  logistic regression) trained on the rated outlets' own article texts estimates
  each unrated article's lean from its content. Rated articles keep their
  outlet's label; unrated articles carry the estimate. Cross-validated accuracy
  on the rated articles is reported with every run.
- SCOPE FLAG: tilt is measured on the POLITICAL dimension only. The labels say
  nothing about any other kind of affiliation or bias. This flag appears on the
  dashboard and in the findings, not in a footnote.

## Freshness (newness)
age_h(a) = hours from article seendate to the end of its pool day.
fresh(a) = 2^(-age_h / 24)   (half-life 24h: 0h -> 1.00, 24h -> 0.50, 48h -> 0.25, 72h -> 0.13)
Freshness enters twice:
1. In U_u above, so a stale article can lose at most half its utility, never all of it.
2. As a reported metric: exposure-weighted freshness over the top 10.

## Objective (three elements, depth-matched)
J = L + R + F, equal weights, minimised by swap repair over the feed.
e(k) = 1 / log2(k+1). Optimisation runs over a band (top 150 by utility plus
the top 100 of each baseline order); articles below the band keep utility order.
- L: exposure-weighted lean imbalance over the top 10 vs the full day pool's
  lean shares (loaded-weighted, hybrid article-level labels). A feed cannot
  zero L by being label-homogeneous, because the target is the pool, not the feed.
- F: frame concentration in the top 3 (sum of squared frame shares),
  renormalised by the frame mass present; articles with no frame signal
  cannot dilute F toward 0.
- R: claim repetition over the top 100 (share of an article's core claims
  already seen above it).
Floors (guardrails, not extra terms): relevance over the top 10 >= the
utility order's top-10 relevance - 0.05 (utility kept is a first-screen
promise, so the floor binds where it is reported), AND a top-100 claim-coverage floor
(>= 95% of the utility order's top-100 coverage) so repair cannot win R by
burying claim-carrying articles below the fold.

## Why this objective (justification, empirical)
Each term names a distinct, separately observable harm, and the claim is
testable: every simpler ordering fails on at least one dimension while ours
holds all three at ~96%+ utility kept. Evidence shipped with the results:
1. Ablation: the full scores table (Before, Newest first, Utility sorted,
   Label balance, Random, Ours) x (L, R, F, J, utility kept), per user.
2. Sensitivity: each J weight perturbed +/-50% in turn; report whether the
   winner flips. Epsilon (utility floor) sweep in {0, .05, .10, .20, .40}.

## Evaluation (per user, per day, per ordering; reported as window means)
Orderings: Before (GDELT/ingested), Newest first, Utility sorted, Label balance,
Random (average of 200 shuffles), Swap repair (ours).
Metrics: L@10, R@100, F@3, J | utility kept (top 10) | exposure-weighted
freshness (top 10). No top-3 coverage column: at feed scale it carried no
information and has been dropped from the final tables (coverage survives
only as an optimisation floor at depth 100).
Cross-user summary: report the WORST user on L, R, F, not only the average.

## Known limits to state, not hide
AllSides labels missing for most outlets (about 12% of the Window A pool is
rated), which is why article-level estimates exist — and they are estimates:
classifier accuracy on rated articles is reported, not assumed.
TF-IDF claim matching misses paraphrases; loaded language and frames are word lists;
tilt is measured on the political dimension only; no stance, headline gap,
trust score, or hand-coding calibration yet.

## 11. Event view (preliminary, added Oct 25)

The same objective applied per story, for the reader who arrives by search rather than by feed. Events are identified from the stored fetched articles (headline + lede TF-IDF, cosine >= 0.5, connected components; exact-title duplicates dropped) — NOT by GDELT event IDs, which were not retained at ingestion. 22 events in Window A qualify (8+ articles after dedupe, diverse headlines). Each event is ranked twice: Before = GDELT mention order; Ours = the same swap repair with the reference lean distribution set to the event's own coverage, depths L at min(10, n), R over the whole event, F at top 3, relevance floor only. Each event also reports a median-account statistic (median article-level lean of its coverage, and of the top 3 before/after). Mean J 1.047 -> 0.881 across the 22 events; gains concentrate in smaller events and the two largest clusters do not improve (objective flat under the floor); one major story fragments across several clusters. Status: preliminary, not part of the headline feed results.
