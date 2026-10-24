# CPSC 4640 Midterm — Daily Digest Build Spec
Locked 2026-10-24 (Avi's correction): NOT by event. The digest is the unit.

## Unit
One digest = one screen, "Here are your stories for the day", 10 articles.
Same article set on both sides of the screen. Only the order changes.
- Before: the set in the order it was ingested (GDELT order). No intervention.
- After: the same set reordered by swap repair.

## Ingestion windows (specific date ranges, GDELT seendate)
- Window A (main): 2026-10-01 00:00 UTC to 2026-10-03 23:59 UTC. Digest time T_A = 2026-10-03 23:59 ET.
- Window B (robustness): 2026-10-10 00:00 UTC to 2026-10-12 23:59 UTC. Digest time T_B = 2026-10-12 23:59 ET.
Same 3 users in both windows, so the system is not tuned to one day or one user.
Ingest by topic query (6 topics below), one GDELT pull per topic per window, pulled
ONCE and cached forever; records are sliced into days locally by seendate, and every
run and every user reuses the same pool (Avi, 2026-10-24).
Pool target: 500 articles per day, assembled per day with a guaranteed minimum of
5 articles per topic (guarantee first, then round-robin by GDELT rank up to 500).
Dedupe by URL, log every failed pull (failed pulls stay visible as pool bias).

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
Labels, two levels: source level = the outlet's published AllSides rating matched by domain
(Unrated if none); article level = each article's own loaded-language score weights how
strongly its source label counts in L, so straight reporting counts less than loaded writing.
where topic_fit_u(a) = affinity-weighted share of article a's topic signals for user u.
A user's digest set is searched within the 40 window-pool articles with the
highest U_u: set swaps minimise the ordered J (below) subject to the set's
total utility staying >= 95% of the greedy top-10 set's total utility.

## Freshness (newness)
age_h(a) = hours from article seendate to digest time T.
fresh(a) = 2^(-age_h / 24)   (half-life 24h: 0h -> 1.00, 24h -> 0.50, 48h -> 0.25, 72h -> 0.13)
Freshness enters twice:
1. In U_u above, so a stale article can lose at most half its utility, never all of it.
2. As a reported metric: exposure-weighted freshness, Fsh = sum_k e(k) fresh(a_k) / sum_k e(k),
   reported for the full digest and for the top 3, before and after.

## Objective (unchanged three elements)
J = L + R + F, equal weights, minimised by swap repair over orders and by
set swaps over the top-40 utility band. e(k) = 1 / log2(k+1).
- L: exposure-weighted lean imbalance vs the full window pool's lean shares
  (loaded-weighted). A set cannot zero L by being label-homogeneous.
- F: frame shares in the top 3 are renormalised by the frame mass present;
  articles with no frame signal cannot dilute F toward 0.
- R: claim repetition (share of an article's core claims already seen above it).
- F: frame concentration in the top 3 (sum of squared frame shares).
Floors (guardrails, not extra terms): utility kept >= best utility - 0.05, AND
claim coverage floor so repair cannot win R by surfacing low-claim articles
(the Oct 13 flaw: coverage 61.9% vs 97.9% for label balance).

## Evaluation (per user, per window, per ordering)
Orderings: Before (GDELT/ingested), Newest first, Utility sorted, Label balance,
Random (average of 200 shuffles), Swap repair (ours).
Metrics: L, R, F, J | top-3 and top-10 claim coverage | relevance/utility kept |
exposure-weighted freshness (all slots and top 3) | top-3 mix (lean, frame, source).
Cross-user summary: report the WORST user on L, R, F, not only the average.
Sensitivity: perturb each J weight +/-50% in turn, report whether the winner flips.
Epsilon sweep: utility floor epsilon in {0, .05, .10, .20, .40}, as in the Oct 13 run.

## Known limits to state, not hide
AllSides labels missing for many outlets (7 of 8 unrated in the Oct 13 pool);
TF-IDF claim matching misses paraphrases; loaded language and frames are word lists;
no stance, headline gap, trust score, or hand-coding calibration yet.
