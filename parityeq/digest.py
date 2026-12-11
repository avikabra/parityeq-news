"""Daily digest construction: one ingested pool, 3 sample users, before/after orders.

The digest is the unit. For each user we search the digest SET within the
top-SET_BAND articles by per-user utility (set swaps minimising the ordered
objective, set utility kept >= 95% of the greedy set), then compare orderings
of that same set:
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
from .metrics import FeedObjective, claim_coverage, relevance, score_feed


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


def feed_band(day, user, day_end_epoch):
    """One user's optimisation band over a day's pool, as build_user_feed uses it.

    Returns (band_df, pool, baseline orders over the band, info) where info
    holds the full-day baseline orders, the band's day indices, and the claim
    counts."""
    day = day.reset_index(drop=True).copy()
    aff = user["affinity"]
    age_h = (day_end_epoch - day["seendate_epoch"].values) / 3600.0
    fresh = np.array([fresh_from_age(h) for h in age_h])
    fits = np.array([scoring.topic_fit_for_user(s, aff) for s in day["topic_shares"]])
    imps = day["importance"].values if "importance" in day.columns else np.zeros(len(day))
    utils = np.array([utility(f, fr, i) for f, fr, i in zip(fits, fresh, imps)])
    day["utility_u"] = utils
    day["fresh"] = fresh
    labels = day["lean_article"] if "lean_article" in day.columns else day["lean"]

    before_full = list(np.argsort(day["ingest_rank"].values, kind="stable"))
    newest_full = ordering.newest_first_times(day["seendate_epoch"].values)
    utility_full = list(np.argsort(-utils, kind="stable"))
    label_full = ordering.label_balance_order(
        day.assign(lean=labels, gdelt_rank=day["ingest_rank"]))

    band_set = set(utility_full[:C.FEED_BAND_UTILITY])
    for o in (before_full, newest_full, label_full):
        band_set.update(o[:100])
    band_idx = sorted(band_set, key=lambda i: -utils[i])[:220]
    band = day.iloc[band_idx].reset_index(drop=True)
    pos_in_band = {int(d): b for b, d in enumerate(band_idx)}

    thr = C.EMBEDDING_THRESHOLD if C.USE_EMBEDDINGS else C.CLAIM_THRESHOLD
    by_art, all_claims = claims_mod.group_claims(list(range(len(band))),
                                                 band["text"].tolist(), thr,
                                                 C.USE_EMBEDDINGS)
    core = [c for c in all_claims if c["num_articles"] >= 2]
    col = {c["claim_id"]: j for j, c in enumerate(core)}
    has = np.zeros((len(band), len(core)), dtype=bool)
    for a, cids in by_art.items():
        for cid in cids:
            if cid in col:
                has[a, col[cid]] = True
    weight = np.array([c["share_of_articles"] for c in core]) if core else np.zeros(0)
    band["num_core_claims"] = has.sum(axis=1)

    frames = np.array([[r[f] for f in scoring.FRAMES] for r in band["frame_shares"]])
    band_labels = band["lean_article"] if "lean_article" in band.columns else band["lean"]
    pool = {
        "lean": np.array([scoring.LEAN_LABELS.index(l) for l in band_labels]),
        "loaded": np.clip(band["loaded_language"].values, 0.0, 1.0),
        "rel": band["utility_u"].values,
        "claims": has,
        "weight": weight,
        "frames": frames,
        "fresh": band["fresh"].values,
    }
    w_day = 0.5 + 0.5 * np.clip(day["loaded_language"].values, 0.0, 1.0)
    counts = np.zeros(len(scoring.LEAN_LABELS))
    np.add.at(counts, [scoring.LEAN_LABELS.index(l) for l in labels], w_day)
    pool["lean_target"] = counts / counts.sum()

    def restrict(full):
        return [pos_in_band[int(i)] for i in full if int(i) in pos_in_band]

    orders = {"Before (ingested order)": restrict(before_full),
              "Newest first": restrict(newest_full),
              "Utility sorted": restrict(utility_full),
              "Label balance": restrict(label_full)}
    info = {"utility_full": utility_full, "band_idx": band_idx, "band_set": band_set,
            "n_claims_all": len(all_claims), "n_core_claims": len(core)}
    return band, pool, orders, info


def build_user_feed(day, user, day_end_epoch):
    """Rank ONE day's full pool into a feed for one user.

    The feed is the unit now (not a 10-article set): every article in the day
    pool gets a position. Optimisation runs over a band — the top
    FEED_BAND_UTILITY articles by utility plus the top 100 of each baseline
    order — with swap repair minimising the feed objective (L at the top
    L_DEPTH slots, R over the top R_DEPTH, F at the top 3) subject to the
    relevance floor and a coverage floor at depth R_DEPTH. Articles outside
    the band keep utility order below it. Lean uses the hybrid article-level
    labels (lean_article): the outlet's AllSides rating where one exists, a
    text-based estimate otherwise; L's target is the day pool's own mix of
    those labels.

    Returns (band_df, pool, orders over band, scores DataFrame, info,
    full feed as day indices)."""
    band, pool, orders, band_info = feed_band(day, user, day_end_epoch)
    util_band = list(np.argsort(-pool["rel"], kind="stable"))
    best_rel = relevance(pool, np.array(util_band[:C.L_DEPTH]))
    floor = best_rel - C.EPS
    cov_floor = None
    if pool["claims"].shape[1]:
        cov_floor = C.COVERAGE_FLOOR_FRAC * claim_coverage(pool, np.array(util_band), C.R_DEPTH)
    evaluator = FeedObjective(pool, C.WEIGHTS, C.L_DEPTH, C.R_DEPTH, C.TOP_M,
                              rel_floor=floor, cov_floor=cov_floor)
    ours_band, _ = ordering.swap_repair_fast(evaluator.cost, util_band,
                                             window=C.FEED_WINDOW, max_passes=40)
    # Verify the floors with the reference metrics; fall back if violated.
    if relevance(pool, np.array(ours_band[:C.L_DEPTH])) < floor - 1e-9 or (
            cov_floor is not None
            and claim_coverage(pool, np.array(ours_band), C.R_DEPTH) < cov_floor - 1e-9):
        ours_band = util_band

    orders["Swap repair (ours)"] = list(ours_band)
    best_rel10 = relevance(pool, np.array(util_band[:10]))
    best_rel100 = relevance(pool, np.array(util_band[:100]))
    rows = []
    for name, o in orders.items():
        rows.append({"ordering": name,
                     **score_feed(pool, np.array(o), C.WEIGHTS, C.L_DEPTH,
                                  C.R_DEPTH, C.TOP_M, best_rel10, best_rel100)})
    rng = np.random.default_rng(C.SEED)
    rand = [score_feed(pool, rng.permutation(len(band)), C.WEIGHTS, C.L_DEPTH,
                       C.R_DEPTH, C.TOP_M, best_rel10, best_rel100)
            for _ in range(50)]
    rows.insert(4, {"ordering": "Random (average of 200)", **pd.DataFrame(rand).mean().to_dict()})
    scores = pd.DataFrame(rows).set_index("ordering")
    ours_full = [int(band_info["band_idx"][b]) for b in ours_band] + \
                [int(i) for i in band_info["utility_full"] if int(i) not in band_info["band_set"]]
    info = {"n_claims_all": band_info["n_claims_all"], "n_core_claims": band_info["n_core_claims"],
            "coverage_floor": cov_floor, "band_size": len(band),
            "ours_J": evaluator.J(ours_band)}
    return band, pool, orders, scores, info, ours_full
