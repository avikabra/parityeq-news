# ParityEQ News

A minimum-bias daily news digest. CPSC 4640 (Algorithms and their Societal Implications),
Group 2: Avi Kabra, Snikitha Banda, Thomas Papavramidis.

**The unit is the digest, not a single event.** Each morning a reader gets one screen:
"Here are your stories for the day." The screen exists in two versions, built from the
*same* articles with the *same* text. Only the order changes.

- **Before:** the articles in GDELT's own returned order (HybridRel relevance). No intervention.
- **After:** the same articles reordered by our system.

## Dataset store (audit and reruns)

Everything the pipeline pulls is kept in this repo under `data/db/`, so any
result can be audited and the algorithm re-run with different parameters on
the exact same data — no re-pulling, no drift:

- `data/db/window_<X>/bulk_candidates_<day>.csv` — every GDELT Mentions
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

1. **Ingest a specific date range.** GDELT is queried by topic over a fixed window
   (Window A: Oct 1-3, 2026; Window B: Oct 10-12, 2026), article text is downloaded,
   and every failed pull is logged rather than silently dropped.
2. **Score every article.** Outlet lean (AllSides, looked up by hand), loaded language,
   frame mix (Media Frames Corpus codebook), topic shares, claims, and freshness.
3. **Personalise by topic only.** Three sample users differ only in topic affinity.
   Political lean is never an input for a user. Each user's digest set is searched
   within the 40 pool articles with the highest utility for that user (step 4):
   `U = (0.7 x topic fit + 0.3 x importance) x (0.5 + 0.5 x fresh)`, where
   `fresh = 2^(-age in hours / 24)`, so a stale article can lose at most half
   its utility, never all of it. Importance is user-independent: story pickup
   across outlets plus GDELT prominence, so major stories reach every reader
   even when they sit outside that reader's topics.
4. **Choose the set and the order to minimise the objective.**
   `J = L + R + F` with equal weights, exposure `e(k) = 1 / log2(k+1)`. The set
   itself is searched, not just the order: within the user's top-40 by utility,
   set swaps exchange an in-set article for a band article whenever the ordered
   J falls, keeping the set's total utility at least 95% of the greedy top-10
   set's. A set chosen by utility alone can carry a frame and lean mix that no
   ordering can undo.
   - `L` lean imbalance: exposure-weighted lean shares vs the digest set's own shares
   - `R` claim repetition: how much of an article a reader already saw higher up
   - `F` frame concentration in the top 3 (sum of squared frame shares)

   Swap repair minimises J subject to two floors: utility kept (within 0.05 of the
   utility-sorted order) and top-3 claim coverage (at least 95% of what a greedy
   coverage order achieves). The coverage floor exists because the first prototype
   (Oct 13, 2026) won on repetition by surfacing low-claim articles and let top-3
   coverage fall to 61.9% while a label-balance order held 97.9%.

## Evaluation

Per user, per window, per ordering (Before, Newest first, Utility sorted, Label
balance, Random averaged over 200 shuffles, Swap repair): L, R, F, J, top-3 and
top-10 claim coverage, utility kept, exposure-weighted freshness overall and in
the top 3. The cross-user summary reports the *worst* of the three users on each
metric, not only the average.

## Run it

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                     # 9 tests
python run_digest.py --synthetic        # fake pool, smoke test of the whole pipeline
python run_digest.py --window A         # live ingestion, Window A (Oct 1-3, 2026)
python run_digest.py --window A --offline   # reuse cached pulls and texts
python run_digest.py --window B         # robustness window (Oct 10-12, 2026)
```

Results land in `results/<window>/`: one before/after screen (HTML) and one scores
CSV per user, the ingested pool, the fetch log, and `summary.md`.
The synthetic results under `results/synthetic/` are a code smoke test only, not findings.

## Code

| File | What it does |
| --- | --- |
| `config_digest.py` | windows, topic queries, the 3 users, weights, floors, freshness half-life |
| `parityeq/collect.py` | GDELT search and article text download (cached) |
| `parityeq/scoring.py` | outlet lean, loaded language, frames, topic shares |
| `parityeq/claims.py` | claim sentences and cross-article claim grouping |
| `parityeq/metrics.py` | L, R, F, J, coverage, relevance, freshness |
| `parityeq/ordering.py` | baseline orders, greedy coverage order, swap repair |
| `parityeq/digest.py` | pool preparation, per-user digest sets, all orderings and scores |
| `parityeq/screen.py` | the before/after digest screen (HTML) |
| `run_digest.py` | runs everything |

Design spec: `docs/SPEC.md`. The single-event prototype this builds on ran on
Oct 13, 2026 (Gilliam H-1B ruling; 8 articles, 26 core claims) and its numbers are
the baseline this build has to beat on coverage.

## Known problems

- AllSides labels are missing for many outlets (7 of 8 in the Oct 13 pool were
  unrated), so lean imbalance is only as good as the rated share of a digest.
- Claim matching is TF-IDF, which misses paraphrases and can chain distinct claims
  into one group through union-find. Embedding matching is wired as a flag, untested.
- Loaded language and frames are word lists for now. Stance per target, headline
  gap, trust scores, and hand-label calibration are not built yet.
- Everything is free by design: GDELT, AllSides / Media Bias-Fact Check lookups,
  open models run locally. No paid data source is used anywhere.
