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
from .metrics import FeedObjective, claim_coverage, objective_feed, relevance, score_feed, score_order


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


def _band_pool(band, has, weight):
    frames = np.array([[r[f] for f in scoring.FRAMES] for r in band["frame_shares"]])
    return {
        "lean": np.array([scoring.LEAN_LABELS.index(l) for l in band["lean"]]),
        # Article-level lean input: how loaded this article's own language is (0..1).
        # It weights how strongly the article's (source-level) label counts in L.
        "loaded": np.clip(band["loaded_language"].values, 0.0, 1.0),
        "rel": band["utility_u"].values,
        "claims": has,
        "weight": weight,
        "frames": frames,
        "fresh": band["fresh"].values,
    }


_PER_ARTICLE_KEYS = ("lean", "loaded", "rel", "claims", "frames", "fresh")


def _subpool(pool, sel):
    return {k: (v[sel] if k in _PER_ARTICLE_KEYS else v) for k, v in pool.items()}


def _best_order_for_set(pool, sel, rng):
    """Order one candidate set as well as swap repair can; returns (J, order
    as positions within sel, feasible). Floors are the set's own: relevance
    within EPS of the set's utility order, top-3 coverage >= 95% of the set's
    greedy-coverage order."""
    sub = _subpool(pool, sel)
    by_utility = ordering.relevance_order(sub)
    best_rel = relevance(sub, np.array(by_utility))
    floor = best_rel - C.EPS
    cov_floor = None
    if sub["claims"].shape[1]:
        greedy = ordering.greedy_coverage_order(sub)
        cov_floor = C.COVERAGE_FLOOR_FRAC * claim_coverage(sub, np.array(greedy), 3)
    starts = [by_utility] + [list(rng.permutation(len(sel))) for _ in range(C.RANDOM_STARTS)]
    best = None
    for st in starts:
        o, inf = ordering.swap_repair(sub, st, C.WEIGHTS, C.TOP_M, floor,
                                      coverage_floor=cov_floor)
        if inf["feasible"] and (best is None or inf["J"] < best[0]):
            best = (inf["J"], o, True)
    if best is None:  # no feasible start: fall back to the utility order's J
        from .metrics import objective
        best = (objective(sub, np.array(by_utility), C.WEIGHTS, C.TOP_M), by_utility, False)
    return best


def build_user_digest(articles, user, digest_size=None):
    """Returns (digest_df, pool, orders dict, scores DataFrame, extra info).

    The digest SET is part of the optimisation, not just its order: within the
    top-SET_BAND articles by utility, hill-climb set swaps (an in-set article
    exchanged for a band article) to minimise the ordered J, keeping the set's
    total utility >= (1 - SET_UTILITY_TOLERANCE) of the greedy top-N set. A
    fixed utility-chosen set can carry a frame mix no ordering can undo."""
    digest_size = digest_size or C.DIGEST_SIZE
    aff = user["affinity"]
    fits = np.array([scoring.topic_fit_for_user(s, aff) for s in articles["topic_shares"]])
    imps = articles["importance"].values if "importance" in articles.columns else np.zeros(len(articles))
    utils = np.array([utility(f, fr, i) for f, fr, i in zip(fits, articles["fresh"], imps)])
    articles = articles.copy()
    articles["topic_fit_u"] = fits
    articles["utility_u"] = utils

    band_n = min(C.SET_BAND, len(articles))
    band_idx = np.argsort(-utils, kind="stable")[:band_n]
    band = articles.iloc[band_idx].reset_index(drop=True)

    # L's target: the full pool's lean shares (loaded-weighted, as in metrics).
    _w = 0.5 + 0.5 * np.clip(articles["loaded_language"].values, 0.0, 1.0)
    _counts = np.zeros(len(scoring.LEAN_LABELS))
    np.add.at(_counts, [scoring.LEAN_LABELS.index(l) for l in articles["lean"]], _w)
    lean_target = _counts / _counts.sum()

    # claims across the whole candidate band, so set swaps have claim data
    ids = list(range(len(band)))
    thr = C.EMBEDDING_THRESHOLD if C.USE_EMBEDDINGS else C.CLAIM_THRESHOLD
    by_art, all_claims = claims_mod.group_claims(ids, band["text"].tolist(), thr, C.USE_EMBEDDINGS)
    core = [c for c in all_claims if c["num_articles"] >= 2]
    col = {c["claim_id"]: j for j, c in enumerate(core)}
    has = np.zeros((len(band), len(core)), dtype=bool)
    for a, cids in by_art.items():
        for cid in cids:
            if cid in col:
                has[a, col[cid]] = True
    weight = np.array([c["share_of_articles"] for c in core]) if core else np.zeros(0)
    band_pool = _band_pool(band, has, weight)
    band_pool["lean_target"] = lean_target

    rng = np.random.default_rng(C.SEED)
    greedy_sel = list(range(digest_size))
    greedy_util = float(band_pool["rel"][greedy_sel].sum())
    min_set_util = (1.0 - C.SET_UTILITY_TOLERANCE) * greedy_util
    cur_sel = list(greedy_sel)
    cur_J, cur_order, _ = _best_order_for_set(band_pool, cur_sel, rng)
    improved, rounds = True, 0
    while improved and rounds < 25:
        improved, rounds = False, rounds + 1
        for out_pos in range(len(cur_sel)):
            for in_i in range(len(band)):
                if in_i in cur_sel:
                    continue
                trial = list(cur_sel)
                trial[out_pos] = in_i
                if float(band_pool["rel"][trial].sum()) < min_set_util:
                    continue
                tJ, torder, _ = _best_order_for_set(band_pool, trial, rng)
                if tJ < cur_J - 1e-9:
                    cur_sel, cur_J, cur_order, improved = trial, tJ, torder, True
                    break
            if improved:
                break

    digest = band.iloc[cur_sel].reset_index(drop=True)
    digest["num_core_claims"] = has[cur_sel].sum(axis=1)
    pool = _subpool(band_pool, cur_sel)
    ours = list(cur_order)

    # baseline orders over the chosen set (indices into digest)
    before = list(np.argsort(digest["ingest_rank"].values, kind="stable"))
    newest = ordering.newest_first_times(digest["seendate_epoch"].values)
    by_utility = ordering.relevance_order(pool)
    label_bal = ordering.label_balance_order(
        digest.assign(gdelt_rank=digest["ingest_rank"]))
    greedy = ordering.greedy_coverage_order(pool) if pool["claims"].shape[1] else by_utility
    cov_floor = C.COVERAGE_FLOOR_FRAC * claim_coverage(pool, np.array(greedy), 3) if pool["claims"].shape[1] else None

    best_rel = relevance(pool, np.array(by_utility))
    best_start = "set search"

    orders = {"Before (ingested order)": before, "Newest first": newest,
              "Utility sorted": by_utility, "Label balance": label_bal,
              "Swap repair (ours)": ours}

    # claim counts within the chosen set, for the summary
    set_claim_ids = set()
    for i in cur_sel:
        set_claim_ids.update(by_art.get(i, []))
    claim_sizes = {}
    for c in all_claims:
        claim_sizes[c["claim_id"]] = c
    n_shared_in_set = 0
    for cid in set_claim_ids:
        inside = sum(1 for i in cur_sel if cid in by_art.get(i, []))
        if inside >= 2:
            n_shared_in_set += 1

    rows = []
    for name, o in orders.items():
        rows.append({"ordering": name, **score_order(pool, np.array(o), C.WEIGHTS, C.TOP_M, best_rel)})
    rand = [score_order(pool, rng.permutation(len(digest)), C.WEIGHTS, C.TOP_M, best_rel)
            for _ in range(C.RANDOM_SHUFFLES)]
    rows.insert(4, {"ordering": f"Random (average of {C.RANDOM_SHUFFLES})",
                    **pd.DataFrame(rand).mean().to_dict()})
    scores = pd.DataFrame(rows).set_index("ordering")
    info = {"best_start": best_start, "coverage_floor": cov_floor,
            "n_claims_all": len(set_claim_ids), "n_core_claims": n_shared_in_set,
            "best_utility": best_rel,
            "set_utility_kept": float(pool["rel"].sum() / greedy_util) if greedy_util else 1.0}
    return digest, pool, orders, scores, info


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

    util_band = list(np.argsort(-pool["rel"], kind="stable"))
    best_rel = relevance(pool, np.array(util_band[:C.L_DEPTH]))
    floor = best_rel - C.EPS
    cov_floor = None
    if len(core):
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

    def restrict(full):
        return [pos_in_band[int(i)] for i in full if int(i) in pos_in_band]

    orders = {"Before (ingested order)": restrict(before_full),
              "Newest first": restrict(newest_full),
              "Utility sorted": restrict(utility_full),
              "Label balance": restrict(label_full),
              "Swap repair (ours)": list(ours_band)}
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
    ours_full = [int(band_idx[b]) for b in ours_band] + \
                [int(i) for i in utility_full if int(i) not in band_set]
    info = {"n_claims_all": len(all_claims), "n_core_claims": len(core),
            "coverage_floor": cov_floor, "band_size": len(band),
            "ours_J": evaluator.J(ours_band), "evaluator": evaluator}
    return band, pool, orders, scores, info, ours_full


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
