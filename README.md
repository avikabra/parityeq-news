# ParityEQ News

A minimum-bias news ranker with simulated readers in its objective.
CPSC 4640 (Algorithms and their Societal Implications), Group 2: Avi Kabra,
Snikitha Banda, Thomas Papavramidis.

The project has two parts, both over seven days of news (October 1 to 7,
2026: Window A, then Window A7). The **daily feed** ranks each day's pool of
500 GDELT articles for each reader to minimize lean imbalance, claim
repetition, and frame concentration while protecting relevance. The **agent
swarm flow** (`docs/flow-diagram.png`) runs once a day: it picks a digest from
the day's stories and adds a movement score, how far a demographic group of
simulated readers moves after reading. A held-out evaluation group, on a
different model, reads the digest chosen with the movement score and the
digest chosen on article content alone, in two copies, and everyone carries
what they read into the next day.

Tilt is measured on the political dimension only; the lean labels describe
nothing beyond it.

## Layout

| Path | Contents |
| --- | --- |
| `config_digest.py` | All settings: windows, topics, readers, weights, floors, depths, swarm models and population shares |
| `parityeq/` | The library (table below) |
| `run_digest.py` | Daily feed: ingest, score, rank, and write results |
| `event_view.py` | Story clustering (used by the flow) and the single-story view of the feed objective |
| `rescore_sensitivity.py` | Re-scores a window's last-day feeds under perturbed objective weights |
| `make_questionnaire.py` | Optional: writes every story questionnaire the flow will use, for review |
| `run_flow.py` | The agent swarm flow: once on one event (`--event E4`), or once a day for seven days |
| `validate_panel.py`, `calibrate_panel.py` | Grade the lean sources (outlet labels, text classifier, language-model panel) |
| `build_db.py` | Syncs the working cache into `data/db/` and rebuilds the SQLite index |
| `build_site.py` | Rebuilds the dashboard at `site/index.html` |
| `data/db/` | The dataset store: every GDELT candidate and every fetched article, per window |
| `data/cache_llm/` | Cached language-model responses, keyed by prompt |
| `results/` | Feed outputs per window, flow outputs (`results/flow/`), and every paper table and figure (`results/paper/`) |
| `docs/` | Design spec, flow diagram and its script, literature review, ANES anchor questions, questionnaires |
| `report/` | The final report (LaTeX) and the midterm it builds on |

| Module | Role |
| --- | --- |
| `bulk.py`, `collect.py` | GDELT ingestion and text download |
| `store.py` | The dataset store and its SQLite index |
| `scoring.py` | Loaded language, frames, topic shares, outlet lean lookup |
| `leanscore.py` | Text-based lean estimate for unrated outlets |
| `claims.py` | Claim sentences and cross-article claim grouping |
| `metrics.py` | Lean imbalance, repetition, frame concentration, relevance, coverage |
| `ordering.py` | Baseline orderings and swap repair |
| `digest.py` | Utility, pool preparation, and per-reader feeds |
| `screen.py` | The before/after screen for the synthetic smoke test |
| `pools.py` | Hybrid lean labels for flow articles |
| `llm.py` | Local model calls through Ollama, cached on disk |
| `evaluators.py` | The language-model panel that `calibrate_panel.py` grades |
| `readers.py` | Simulated reader state and the reading step |
| `questionnaire.py` | Questionnaire generation and answering |
| `flow.py` | Simulated people, article and movement scores, digest search |
| `irt.py` | The graded response model that places every reader on one scale (theta) |
| `paper.py` | Writes LaTeX tables and figures to `results/paper/` |

## Run everything

Thomas's sequence, from a fresh clone:

```
git fetch && git checkout thesis-restructure && git pull
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# models for the flow (Ollama must be running: ollama serve)
ollama pull qwen3.5:4b          # demographic group
ollama pull phi4-mini           # evaluation group
ollama pull llama3.2:3b         # writes the story questionnaires
ollama pull nomic-embed-text    # article and claim embeddings

# 1. daily feed, seven days (no model calls; finished days are skipped)
python run_digest.py --window A --offline
python run_digest.py --window A7 --offline
python rescore_sensitivity.py --window A
python rescore_sensitivity.py --window A7

# 2. optional: write and review every story questionnaire first
python make_questionnaire.py --days 7

# 3. the flow on the single flydubai event (event level)
python run_flow.py --event E4

# 4. the flow, seven days (digest level)
python run_flow.py --days 7
```

`run_digest.py` writes the feed table (`feed_table.csv`, `feed_table.tex`) and
each day's pool by topic and lean label (`pool_composition.png`) to `results/paper/`.
`run_flow.py --event E4` writes `results/flow/event_E4/` and `results/paper/event_E4_*`.
`run_flow.py` checks Ollama and the four models first, prints its call
estimate, and writes `results/flow/` (digests, answers, movement, theta,
summary.md) plus each day's two digests as LaTeX tables and four figures
(theta drift by day, movement by day, distance from the midpoint before day 1,
and each reader's drift under one digest against the other) to
`results/paper/`.

For long full-coverage reads, set `PARITYEQ_TOKENIZER_DIR` to a directory
containing the official Qwen3.5-4B and Phi-4-mini-instruct tokenizer JSONs,
named `qwen-tokenizer.json` and `phi-tokenizer.json`, respectively. The driver
reserves space for the response and chooses a context that fits the input.
With no tokenizers configured, it uses a conservative byte count and stops
if that cannot guarantee the full feed fits.
[Qwen tokenizer](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/tokenizer.json) ·
[Phi tokenizer](https://huggingface.co/microsoft/Phi-4-mini-instruct/blob/main/tokenizer.json)

To distribute calls, set `PARITYEQ_OLLAMA_HOSTS` to comma-separated Ollama
URLs serving identical model digests. Optionally set `PARITYEQ_LONG_HOSTS` to
the workers that can serve contexts above 16,384 tokens. The study can use
`--workers` for simultaneous readers and `--swap-batch` for simultaneous
candidate orders. A positive `--reader-batch` checks an exact lower bound
between reader batches. The optional `--steering-readers` and
`--held-out-readers` select fixed subsets of the original cohorts. The two
weekly search limits, `--swaps-per-pass` and `--search-passes`, restrict
the movement search and also submit the content-only winner for comparison.
The run summary records the sample and any search limits used.

The seven-day run can overlap tomorrow's steering search with today's held-out
evaluation using `--pipeline-days`. With separate workers for long reads and
short questions, `--reference-workers N` overlaps the shuffled readings and
their questionnaires. The digest read alone updates each reader's state for
the following day. References are computed from the saved state before that
digest and joined back to the same reader, copy and date. The summary includes
the number of usable shuffled readings and a check limited to paired dates.
`--structured-held-out` uses the existing fixed-length answer format on the
first attempt for post-reading held-out questionnaires. The baseline and
steering questionnaires use the original retry sequence. Add
`--format-audit-readers N` to compare both formats on the same states from a
fixed, seeded subset. The summary and `format_validation.csv` report agreement.
`PARITYEQ_SHORT_HOSTS` can restrict short calls to a comma-separated worker
list. Optional JSON objects `PARITYEQ_MODEL_HOSTS` (model name to worker URLs)
and `PARITYEQ_HOST_SLOTS` (worker URL to relative capacity) control routing.

The December 6 event run used all 15 steering and 100 held-out readers and
searched to convergence. The seven-day run used the following study settings
with the same models and the committed story questionnaires.

```sh
python run_flow.py --days 7 --steering-readers 5 --held-out-readers 50 --swaps-per-pass 16 --search-passes 3 --structured-held-out --format-audit-readers 5
```

The distributed event run also used `--workers 50 --swap-batch 12 --reader-batch 4`.
The weekly run used `--workers 144 --swap-batch 16 --reader-batch 3` with
`--pipeline-days --reference-workers 60`.

The published weekly results are in [the weekly summary](results/flow/summary.md)
and the single-event results are in [the E4 summary](results/flow/event_E4/summary.md).
To replay the scored runs, extract [the response and embedding cache](results/flow/replay-cache.tar.gz)
from the root of a fresh checkout with `tar -xzf results/flow/replay-cache.tar.gz`.
Set up the models and tokenizers as above. Use `--swap-batch 1 --reader-batch 4`
for E4 and `--swap-batch 1 --reader-batch 3` with the weekly study settings
above. These settings score candidate swaps in order. A replay using only the
saved responses reproduced every row of the answers, digests, events, and
movement tables for both runs.

**Cost.** The flow makes about 12,000 fixed calls plus the digest searches.
On the stored pools the stub's searches simulated about 770 digests a day
at 30 calls each, so expect roughly 170,000 calls in all; at about 2 seconds a
call on a laptop that is about four days. Every call is cached in
`data/cache_llm/` (embeddings in `data/cache_llm/emb/`), so a stopped run
resumes where it left off and a rerun with the same inputs makes no new calls.

**Afterwards**, commit `results/` and `data/cache_llm/`. The cache is many
small files (each well under GitHub's 100 MB file limit), but the whole
folder can reach several hundred MB; if a push is rejected for size, zip
`data/cache_llm/` and share it outside git.

**5. Fill in the paper yourself.** Once both runs finish, replace the 6
results placeholders in `report/final.tex` with prose written from the run's
own files. The figures and digest tables fill in on their own once the files exist.

| Where in `final.tex` | What to write | Source |
|---|---|---|
| 4.1 Event ranking | Whether the flydubai movement and content digests hold different articles or only a different order; their article scores; $\Delta m_p$ for all held-out readers and for the undecided, with the number of readers in each | `results/flow/event_E4/summary.md` |
| 4.2 Daily digest ranking | Each day's stories and pool size; whether the 2 digests differ in articles or only order, with article scores; $\Delta m_p$ for all held-out readers and the undecided, with counts; signed and absolute $\theta$ drift of each copy | `results/flow/summary.md` |
| 5 Conclusion, Slot A (paragraph 1) | Whether the approach is effective, as a takeaway, not a restatement of numbers | the 2 results above |
| 5 Conclusion, Slot B (paragraph 2) | The phenomenon on the readers' side: whether selection and order move readers past the full coverage, whether that builds over the 7 days, and whether it concentrates among the undecided | the 2 results above |
| 5 Conclusion, Slot C (paragraph 3) | What Slots A and B imply for using a simulated population as a screen before deployment | the 2 results above |
| Abstract, last sentence | 1 sentence with the same finding | the 2 results above |

Write to the paper's rules: numerals for every number (never at the start of
a sentence), no em dashes, plain paragraphs under the existing headings, and
the same terms the paper already uses (steering group, held-out copies,
movement digest, content digest). Report a negative $\Delta m_p$ as the movement
digests keeping readers closer to full coverage, and say plainly if the result
is null or goes the other way. Compile from `report/` with `tectonic final.tex`
and check that no placeholder you filled still shows in red. Then commit
`report/final.tex` and `results/` on a new branch and open a pull request
into `main` (never push to `main` directly).

## Data

Everything the pipeline pulls lives under `data/db/`, so anyone can audit a
result or rerun it with new parameters on identical data. `data/cache/` is
the git-ignored working mirror, and `build_db.py` rebuilds
`data/db/parityeq.sqlite` from the committed files. All sources are free:
GDELT, AllSides ratings, and open models run locally.

## Known limits

- AllSides rates the outlets of about 12% of the Window A pool. The text
  classifier that labels the rest reaches 52% five-class accuracy, and the
  hybrid of the two reaches a weighted kappa of 0.19 on a 40-article
  reference set.
- The daily feed matches claims with TF-IDF, which misses paraphrases; the
  flow uses embeddings, whose thresholds are not yet calibrated. Loaded
  language and frames come from word lists.
- Simulated readers stand in for people only approximately. Their movement
  describes the model under a persona; a forecast of human response requires
  human data.
- Age and politics shares follow the 2020 Census and Gallup 2025 (rescaled);
  the knowledge and openness shares are assumptions.
