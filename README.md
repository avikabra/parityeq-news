# ParityEQ News

A minimum-bias news ranker with simulated readers in its objective.
CPSC 4640 (Algorithms and their Societal Implications), Group 2: Avi Kabra,
Snikitha Banda, Thomas Papavramidis.

The project has two parts. The **daily feed** ranks each day's pool of 500
GDELT articles for each reader to minimize lean imbalance, claim repetition,
and frame concentration while protecting relevance. The **agent swarm flow**
(`docs/flow-diagram.png`) picks a digest for one news event and adds a
movement score: how far a demographic group of simulated readers moves on
contested questions after reading. A held-out evaluation group, running on a
different model, then compares the digest chosen with the movement score
against the digest chosen on article content alone.

Tilt is measured on the political dimension only; the lean labels describe
nothing beyond it.

## Layout

| Path | Contents |
| --- | --- |
| `config_digest.py` | All settings: windows, topics, readers, weights, floors, depths, swarm models and population shares |
| `parityeq/` | The library (table below) |
| `run_digest.py` | Daily feed: ingest, score, rank, and write results |
| `event_view.py` | The feed objective applied within single-story clusters |
| `rescore_sensitivity.py` | Re-scores the finished feeds under perturbed objective weights |
| `make_questionnaire.py` | Writes the questionnaire for one event |
| `run_flow.py` | Agent swarm flow for one event |
| `validate_panel.py`, `calibrate_panel.py` | Grade the lean sources (outlet labels, text classifier, language-model panel) |
| `build_db.py` | Syncs the working cache into `data/db/` and rebuilds the SQLite index |
| `build_site.py` | Rebuilds the dashboard at `site/index.html` |
| `data/db/` | The dataset store: every GDELT candidate and every fetched article, per window |
| `data/cache_llm/` | Cached language-model responses, keyed by prompt |
| `results/` | Feed, event-view, and validation outputs per window |
| `docs/` | Design spec, flow diagram, literature review, questionnaire |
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
| `pools.py` | Loads one event's articles with hybrid lean labels |
| `llm.py` | Local model calls through Ollama, cached on disk |
| `evaluators.py` | The language-model panel that `calibrate_panel.py` grades |
| `readers.py` | Simulated reader state and the reading step |
| `questionnaire.py` | Questionnaire generation and answering |
| `flow.py` | Simulated people, article and movement scores, digest search |

## Run it

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# daily feed
python run_digest.py --synthetic                 # fake pool, smoke test
python run_digest.py --window A --offline        # Window A from the stored data
python event_view.py                             # single-story view
python rescore_sensitivity.py                    # weight sensitivity
python build_site.py                             # dashboard

# agent swarm flow (needs Ollama with the models named in config_digest.py)
python make_questionnaire.py --event-id E4 --window A --out docs/questionnaire_E4.json
python run_flow.py --window A --event-id E4 --questionnaire docs/questionnaire_E4.json
```

`run_flow.py` writes `results/flow/<window>_<event>.md` and a per-person CSV.
Every model call is cached in `data/cache_llm/`, so a rerun with the same
inputs makes no new calls.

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
- Claim matching uses TF-IDF and misses paraphrases. Loaded language and
  frames come from word lists.
- Simulated readers stand in for people only approximately. Their movement
  describes the model under a persona; a forecast of human response requires
  human data.
- The swarm's population shares in `config_digest.py` are placeholders.
