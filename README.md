# ParityEQ News

A minimum-bias daily news feed. CPSC 4640 (Algorithms and their Societal Implications),
Group 2: Avi Kabra, Snikitha Banda, Thomas Papavramidis.

**The unit is the feed, not a single event and not a fixed set of stories.**
Each day, the full pool of that day's articles is ranked into one feed per
reader, the way a real news algorithm selects and orders from everything it
has. The feed exists in two versions:

- **Before:** the pool in GDELT's own order (ingested / HybridRel). No intervention.
- **Ours:** the same pool re-ranked by our system.

**Scope: tilt is measured on the political dimension only.** The lean labels
say nothing about any other kind of affiliation or bias.

## Dataset store (audit and reruns)

Everything the pipeline pulls is kept in this repo under `data/db/`, so any
result can be audited and the algorithm re-run with different parameters on
the exact same data — no re-pulling, no drift:

- `data/db/window_<X>/bulk_candidates_<day>_partNN.csv` — every GDELT Mentions
  candidate for the window (URL, domain, first seen, mention count)
- `data/db/window_<X>/text/<hash>.json` — every fetched article (URL, title,
  full extracted text, fetch status)
- `data/db/window_<X>/gdelt_<hash>.json` — archived DOC API pulls, where used

`data/cache/` is the git-ignored working mirror of the same files.
`build_db.py` syncs cache → store and rebuilds `data/db/parityeq.sqlite`, a
local SQLite index over the store for audit queries (candidates, articles,
api_articles tables). The SQLite file itself is not pushed to GitHub (the
connector moves text only); it is rebuilt from the committed files with one
command. `run_digest.py --offline` re-runs the pipeline from the store with
no network.

## What the system does

1. **Ingest specific days.** For each day in the window (Window A: Oct 1-3,
   2026; Window B: Oct 10-12, 2026), GDELT Mentions bulk files give every
   candidate article; the most-mentioned are fetched, syndicated duplicates
   are dropped, and a pool of 500 is assembled per day (minimum 5 per topic,
   then round-robin by mention count).
2. **Score every article.** Loaded language, frame mix (Media Frames Corpus
   codebook), topic shares, claims, importance, and freshness.
3. **Label lean at two levels.** An article from a rated outlet carries that
   outlet's published AllSides rating, matched by domain. An article from an
   unrated outlet carries an estimate from its own text: a classifier
   (TF-IDF + logistic regression) trained on the rated outlets' articles.
   Each article's loaded-language score weights how strongly its label
   counts, so straight reporting counts less than loaded writing. Only about
   12% of the Window A pool is rated, so the estimates do most of the work —
   their cross-validated accuracy is reported with every run, not assumed.
4. **Personalise by topic only.** Three sample users differ only in topic
   affinity. Political lean is never an input for a user.
   `U = (0.7 x topic fit + 0.3 x importance) x (0.5 + 0.5 x fresh)`, where
   `fresh = 2^(-age in hours / 24)`, so a stale article can lose at most half
   its utility, never all of it. Importance is user-independent (story pickup
   across outlets plus GDELT prominence), so major stories reach every reader
   even when they sit outside that reader's topics.
5. **Rank the feed to minimise the objective.** `J = L + R + F`, equal
   weights, exposure `e(k) = 1 / log2(k+1)`, each term measured at the depth
   where that harm operates:
   - `L` lean imbalance over the top 10, vs the full day pool's lean shares
     (a feed cannot zero L by being label-homogeneous; the target is the pool)
   - `R` claim repetition over the top 100 (how much of an article a reader
     already saw higher up the feed)
   - `F` frame concentration in the top 3 (sum of squared frame shares,
     renormalised by the frame mass present)

   Swap repair minimises J over a band (top 150 by utility plus the top 100
   of each baseline order; the rest keep utility order), subject to two
   floors: relevance over the top 10 within 0.05 of the utility order's,
   and top-100 claim coverage at least 95% of the utility order's — so the
   repair cannot win on repetition by burying claim-carrying articles below
   the fold (the first prototype's Oct 13 flaw).

## Why this objective

Each term names a distinct harm, and the claim is empirical: every simpler
ordering fails on at least one dimension while ours holds all three at
~96%+ of the utility a pure relevance ranking would deliver. The results
ship the full ablation (all six orderings × all metrics, per user) and a
sensitivity check (each J weight perturbed ±50%, winner reported).

## Evaluation

Per user, per day, per ordering (Before, Newest first, Utility sorted, Label
balance, Random averaged over shuffles, Swap repair): L@10, R@100, F@3, J,
utility kept, exposure-weighted freshness (top 10). Reported numbers are
means over the window's days. There is no top-3 coverage column: at digest
scale it was identically zero or undefined and carried no information.

## Run it

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                     # test suite
python run_digest.py --synthetic        # fake pool, smoke test (legacy digest path)
python run_digest.py --window A         # Window A feeds (Oct 1-3, 2026)
python run_digest.py --window A --offline   # reuse cached pulls and texts
python run_digest.py --window B         # robustness window (Oct 10-12, 2026)
python build_site.py                    # rebuild the dashboard (site/index.html)
```

Results land in `results/<window>/`: per user, a scores CSV (window means),
a per-day scores CSV, the feed candidate band with every ordering's
positions, the full last-day feed, the ingested pool, and `summary.md`.
The dashboard is at https://parityeq-news.netlify.app/.
The synthetic results under `results/synthetic/` are a code smoke test only, not findings.

## Code

| File | What it does |
| --- | --- |
| `config_digest.py` | windows, topic queries, the 3 users, weights, floors, depths, freshness half-life |
| `parityeq/collect.py` | GDELT DOC API search (legacy path) and text download |
| `parityeq/bulk.py` | GDELT Mentions bulk ingestion and day-pool assembly |
| `parityeq/scoring.py` | loaded language, frames, topic shares |
| `parityeq/leanscore.py` | article-level lean estimates for unrated outlets |
| `parityeq/claims.py` | claim sentences and cross-article claim grouping |
| `parityeq/metrics.py` | L, R, F, J (digest and feed depths), coverage, relevance, freshness |
| `parityeq/ordering.py` | baseline orders, greedy coverage order, swap repair |
| `parityeq/digest.py` | pool preparation, per-user feeds and digests, all orderings and scores |
| `parityeq/store.py`, `build_db.py` | the dataset store and its SQLite index |
| `parityeq/screen.py` | the before/after screen (legacy synthetic path) |
| `run_digest.py` | runs everything |
| `build_site.py` | the results dashboard |

Design spec: `docs/SPEC.md`.

## Known problems

- AllSides labels are missing for most outlets (about 88% of the Window A
  pool), which is why article-level estimates exist — and they are
  estimates, with accuracy reported per run.
- Tilt is measured on the political dimension only.
- Claim matching is TF-IDF, which misses paraphrases and can chain distinct
  claims into one group through union-find. Embedding matching is wired as
  a flag, untested.
- Loaded language and frames are word lists for now. Stance per target,
  headline gap, trust scores, and hand-label calibration are not built yet.
- Everything is free by design: GDELT, AllSides lookups, open models run
  locally. No paid data source is used anywhere.
- Event view (preliminary): the same objective ranked within 22 single-story clusters from the stored articles (mean J 1.047 -> 0.881) — see `results/window_A/events.md`.
