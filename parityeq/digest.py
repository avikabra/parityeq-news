"""Daily digest construction: one ingested pool, 3 sample users, before/after orders.

The digest is the unit. For each user we take the DIGEST_SIZE articles in the pool
with the highest per-user utility, then compare orderings of that same set:
  Before (ingested order), Newest first, Utility sorted, Label balance,
  Random (averaged), and Swap repair (ours).
Swap repair minimises J = L + R + F subject to a utility floor and a top-3
claim-coverage floor. Utility already carries freshness, so repair cannot win
by surfacing stale articles either.
"""
import numpy as np
import pandas as pd

import config_digest as C
from . import claims as claims_mod
from . import ordering, scoring
from .metrics import claim_coverage, relevance, score_order


def fresh_from_age(age_hours):
    return float(2.0 ** (-max(age_hours, 0.0) / C.FRESH_HALF_LIFE_HOURS))


def utility(topic_fit_u, fresh, importance=0.0):
    """U_u(a) = (0.7 * topic_fit_u(a) + 0.3 * importance(a)) * (0.5 + 0.5 * fresh(a)).

    Importance is user-independent, so a major story reaches every reader's
    digest even when it sits outside their personalisation."""
    return (C.PERSONAL_WEIGHT * topic_fit_u + C.IMPORTANCE_WEIGHT * importance) * (0.5 + 0.5 * fresh)


def article_importance(titles, ranks):
    """importance(a) in [0,1], the same for every user.

    Two signals, averaged per config: pickup = how many pool articles carry the
    same story (near-identical headlines, TF-IDF cosine >= 0.75, log-scaled);
    prominence = the article's GDELT rank within its (day, topic) pull,
    1/log2(rank + 1) so rank 1 = 1.0 and rank 15 = 0.25."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    n = len(titles)
    if n == 0:
        return np.zeros(0)
    ranks = np.maximum(np.asarray(ranks, dtype=float), 1.0)
    prominence = 1.0 / np.log2(ranks + 1.0)
    pickup = np.zeros(n)
    if n > 1:
        try:
            X = TfidfVectorizer(lowercase=True, ngram_range=(1, 2)).fit_transform(list(titles))
            sim = (X @ X.T).toarray()
            parent = list(range(n))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i in range(n):
                for j in range(i + 1, n):
                    if sim[i, j] >= 0.75:
                        parent[find(i)] = find(j)
            sizes = {}
            for i in range(n):
                sizes[find(i)] = sizes.get(find(i), 0) + 1
            biggest = max(sizes.values())
            if biggest > 1:
                pickup = np.array([np.log1p(sizes[find(i)]) / np.log1p(biggest) for i in range(n)])
        except ValueError:
            pickup = np.zeros(n)
    w = C.IMPORTANCE_PICKUP_SHARE
    return np.clip(w * pickup + (1 - w) * prominence, 0.0, 1.0)


def prepare_pool(articles, digest_time_epoch):
    """articles: DataFrame with title, text, domain, url, seendate_epoch, ingest_rank.
    Adds lean, loaded_language, main_frame, frame shares, topic shares, freshness."""
    articles = articles.reset_index(drop=True).copy()
    lean_table = scoring.load_lean_table(_lean_path())
    if "lean" not in articles.columns:
        looked = [scoring.lookup_lean(scoring.get_domain(u), lean_table) for u in articles["url"]]
        articles["lean"] = [x[0] for x in looked]
        articles["outlet"] = [x[1] for x in looked]
    elif "outlet" not in articles.columns:
        articles["outlet"] = articles["domain"]

    articles["age_hours"] = (digest_time_epoch - articles["seendate_epoch"]) / 3600.0
    articles["fresh"] = [fresh_from_age(h) for h in articles["age_hours"]]

    loaded = [scoring.loaded_language_score(t, x) for t, x in zip(articles["title"], articles["text"])]
    articles["loaded_language"] = [s for s, _ in loaded]

    frame_rows = [scoring.frame_shares(t, x) for t, x in zip(articles["title"], articles["text"])]
    articles["frame_shares"] = frame_rows
    articles["main_frame"] = [scoring.FRAMES[np.argmax([r[f] for f in scoring.FRAMES])]
                              if sum(r.values()) > 0 else "" for r in frame_rows]

    topic_rows = [scoring.topic_shares(t, x) for t, x in zip(articles["title"], articles["text"])]
    articles["topic_shares"] = topic_rows
    articles["main_topic"] = [max(r, key=r.get) if sum(r.values()) > 0 else "" for r in topic_rows]

    # User-independent importance (pickup across outlets + GDELT prominence).
    if "gdelt_rank" in articles.columns and articles["gdelt_rank"].notna().any():
        ranks = articles["gdelt_rank"].fillna(250).values
    else:
        ranks = np.argsort(np.argsort(articles["ingest_rank"].values)) + 1
    articles["importance"] = article_importance(articles["title"].tolist(), ranks)
    return articles


def _lean_path():
    from pathlib import Path
    return Path(__file__).resolve().parents[1] / "data" / "outlet_lean.csv"


def build_user_digest(articles, user, digest_size=None):
    """Returns (digest_df, pool, orders dict, scores DataFrame, extra info)."""
    digest_size = digest_size or C.DIGEST_SIZE
    aff = user["affinity"]
    fits = np.array([scoring.topic_fit_for_user(s, aff) for s in articles["topic_shares"]])
    imps = articles["importance"].values if "importance" in articles.columns else np.zeros(len(articles))
    utils = np.array([utility(f, fr, i) for f, fr, i in zip(fits, articles["fresh"], imps)])
    articles = articles.copy()
    articles["topic_fit_u"] = fits
    articles["utility_u"] = utils

    take = np.argsort(-utils, kind="stable")[:digest_size]
    digest = articles.iloc[take].reset_index(drop=True)

    # claims inside this digest set
    ids = list(range(len(digest)))
    thr = C.EMBEDDING_THRESHOLD if C.USE_EMBEDDINGS else C.CLAIM_THRESHOLD
    by_art, all_claims = claims_mod.group_claims(ids, digest["text"].tolist(), thr, C.USE_EMBEDDINGS)
    core = [c for c in all_claims if c["num_articles"] >= 2]
    col = {c["claim_id"]: j for j, c in enumerate(core)}
    has = np.zeros((len(digest), len(core)), dtype=bool)
    for a, cids in by_art.items():
        for cid in cids:
            if cid in col:
                has[a, col[cid]] = True
    weight = np.array([c["share_of_articles"] for c in core]) if core else np.zeros(0)
    digest["num_core_claims"] = has.sum(axis=1)

    frames = np.array([[r[f] for f in scoring.FRAMES] for r in digest["frame_shares"]])
    pool = {
        "lean": np.array([scoring.LEAN_LABELS.index(l) for l in digest["lean"]]),
        # Article-level lean input: how loaded this article's own language is (0..1).
        # It weights how strongly the article's (source-level) label counts in L.
        "loaded": np.clip(digest["loaded_language"].values, 0.0, 1.0),
        "rel": digest["utility_u"].values,
        "claims": has,
        "weight": weight,
        "frames": frames,
        "fresh": digest["fresh"].values,
    }

    # orders (indices into digest)
    before = list(np.argsort(digest["ingest_rank"].values, kind="stable"))
    newest = ordering.newest_first_times(digest["seendate_epoch"].values)
    by_utility = ordering.relevance_order(pool)
    label_bal = ordering.label_balance_order(
        digest.assign(gdelt_rank=digest["ingest_rank"]))
    greedy = ordering.greedy_coverage_order(pool) if len(core) else by_utility
    cov_floor = C.COVERAGE_FLOOR_FRAC * claim_coverage(pool, np.array(greedy), 3) if len(core) else None

    best_rel = relevance(pool, np.array(by_utility))
    floor = best_rel - C.EPS
    rng = np.random.default_rng(C.SEED)
    starts = {"utility": by_utility, "before": before}
    for s in range(C.RANDOM_STARTS):
        starts[f"random {s+1}"] = list(rng.permutation(len(digest)))
    results = {}
    for name, st in starts.items():
        results[name] = ordering.swap_repair(pool, st, C.WEIGHTS, C.TOP_M, floor,
                                             coverage_floor=cov_floor)
    ok = {k: v for k, v in results.items() if v[1]["feasible"]} or results
    best_start = min(ok, key=lambda k: ok[k][1]["J"])
    ours = ok[best_start][0]

    orders = {"Before (ingested order)": before, "Newest first": newest,
              "Utility sorted": by_utility, "Label balance": label_bal,
              "Swap repair (ours)": ours}

    rows = []
    for name, o in orders.items():
        rows.append({"ordering": name, **score_order(pool, np.array(o), C.WEIGHTS, C.TOP_M, best_rel)})
    rand = [score_order(pool, rng.permutation(len(digest)), C.WEIGHTS, C.TOP_M, best_rel)
            for _ in range(C.RANDOM_SHUFFLES)]
    rows.insert(4, {"ordering": f"Random (average of {C.RANDOM_SHUFFLES})",
                    **pd.DataFrame(rand).mean().to_dict()})
    scores = pd.DataFrame(rows).set_index("ordering")
    info = {"best_start": best_start, "coverage_floor": cov_floor,
            "n_claims_all": len(all_claims), "n_core_claims": len(core),
            "best_utility": best_rel}
    return digest, pool, orders, scores, info


def synthetic_pool(n_per_topic=6, seed=4640):
    """Fake pool across the 6 topics for checking the code without the internet.
    Articles repeat shared claim sentences inside a topic, lean and frames vary,
    timestamps spread across the window so freshness discriminates."""
    rng = np.random.default_rng(seed)
    topic_claims = {
        t: [f"The {t.lower()} report said measure {j} affects {100 + j} thousand people this year."
            for j in range(4)] for t in C.TOPICS}
    topic_words = {t: scoring.TOPIC_KEYWORDS[t] for t in C.TOPICS}
    leans = ["Left", "Lean Left", "Center", "Lean Right", "Right", "Unrated"]
    rows = []
    rank = 0
    base_epoch = 1759276800  # 2025-10-01T00:00Z placeholder, replaced by caller window epoch if set
    for t in C.TOPICS:
        words = topic_words[t]
        frame_names = list(scoring.FRAME_KEYWORDS)
        for j in range(n_per_topic):
            rank += 1
            others = rng.choice(topic_claims[t][1:], size=int(rng.integers(1, 3)), replace=False)
            claims = [topic_claims[t][0]] + list(others)
            body = []
            for c in claims:
                body.append(c)
                body.append("Officials discussed " + ", ".join(rng.choice(words, size=6)) + " on Tuesday.")
            frame = frame_names[rank % len(frame_names)]
            kw = scoring.FRAME_KEYWORDS[frame][:3]
            body.append(f"The discussion focused on {kw[0]}, {kw[1]} and {kw[2]} throughout the hearing.")
            text = " ".join(body * 6)
            rows.append({
                "title": f"{t}: update {j + 1} on new developments",
                "text": text, "domain": f"outlet{rank}.example.com",
                "url": f"https://outlet{rank}.example.com/story{rank}",
                "lean": leans[rank % len(leans)], "outlet": f"Outlet {rank}",
                "seendate_epoch": base_epoch + float(rng.integers(0, 72 * 3600)),
                "ingest_rank": rank,
            })
    return pd.DataFrame(rows)
