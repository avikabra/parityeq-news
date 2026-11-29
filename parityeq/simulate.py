"""The simulation loop (Nikita points 6, 7, 8).

One round is one day of pool. Per round, per reader:

1. The evaluator panel scores article traits once per article (frames,
   loaded language), cached across readers, policies and rounds. Lean
   comes from the hybrid (outlet rating, else TF-IDF estimate).
2. A shortlist is taken by static utility; the panel scores the shortlist
   against the reader's current state (relevance, new information,
   usefulness).
3. A state-dependent utility is built for every candidate: the static
   utility from the midterm pipeline, discounted by how much of the
   article's claims the reader has already seen, and blended with the
   panel's new-information score where the panel has scored the article.
   ALL policies consume this same utility vector, so the comparison is
   between policies, not between utility definitions.
4. The active policy orders the pool:
   - "utility": by state-dependent utility (the personalisation
     baseline).
   - "newest": newest first (the decided baseline).
   - "ours": swap repair minimising J = L + R + F with the hybrid's lean
     and the panel's frame traits, subject to the same relevance and
     coverage floors as the static pipeline.
5. The reader reads the top FEED_SIZE articles; its state updates.
6. Everything is logged: the order, the feed, J and its terms, the state
   diff, and panel disagreement encountered.

Scale discipline: local small models on CPU make full-pool panel scoring
impossible, so trait scoring runs only on the optimisation band and the
reader-relative scoring only on the shortlist. max_pool caps the pool per
round for pilots. These are parameters, and the run log records them.
"""
import numpy as np

import config_digest as C
from . import claims as claims_mod
from . import digest as digest_mod
from . import evaluators
from . import readers
from . import scoring
from .metrics import FeedObjective, claim_coverage, relevance, score_feed
from .ordering import swap_repair_fast

FEED_SIZE = 10
SHORTLIST = 25


def _static_utility(article, state, fresh, importance):
    shares = scoring.topic_shares(article.get("title", ""),
                                  article.get("text", ""))
    fit = scoring.topic_fit_for_user(shares, state["affinity"])
    return digest_mod.utility(fit, fresh, importance)


def _claim_groups(articles):
    thr = C.EMBEDDING_THRESHOLD if C.USE_EMBEDDINGS else C.CLAIM_THRESHOLD
    by_art, all_claims = claims_mod.group_claims(
        list(range(len(articles))), [a.get("text", "") for a in articles],
        thr, C.USE_EMBEDDINGS)
    core = [c for c in all_claims if c["num_articles"] >= 2]
    texts = {}
    for a, cids in by_art.items():
        idset = set(cids)
        texts[a] = [c["text"] for c in core if c["claim_id"] in idset]
    return core, texts


def run_round(articles, state, policy, day_end_epoch, trait_cache,
              shortlist=SHORTLIST, feed_size=FEED_SIZE, log=print):
    """One round. articles: list of dicts with title, text, url,
    seendate_epoch, ingest_rank. Returns (new_state, round_log)."""
    n = len(articles)
    core, claims_by_art = _claim_groups(articles)
    seen = set(state["seen_claims"])

    # Static utility and freshness for the whole pool (cheap, no LLM).
    day_start = min(a["seendate_epoch"] for a in articles)
    titles = [a.get("title", "") for a in articles]
    ranks = np.argsort(np.argsort([a.get("ingest_rank", i)
                                   for i, a in enumerate(articles)])) + 1
    imps = digest_mod.article_importance(titles, list(ranks))
    freshs, utils_static = [], []
    for i, a in enumerate(articles):
        age_h = (day_end_epoch - a["seendate_epoch"]) / 3600.0
        fr = digest_mod.fresh_from_age(age_h)
        freshs.append(fr)
        utils_static.append(_static_utility(a, state, fr, float(imps[i])))

    # Claim novelty per article: share of its core claims the reader has
    # not seen. Articles with no core claims get novelty 0.5 (unknown,
    # neither rewarded nor punished).
    novelty = []
    for i in range(n):
        cs = claims_by_art.get(i, [])
        if not cs:
            novelty.append(0.5)
        else:
            novelty.append(sum(1 for c in cs if c not in seen) / len(cs))

    # Shortlist by static utility; panel scores it against the state.
    short_idx = list(np.argsort(-np.array(utils_static))[:shortlist])
    panel_newinfo = {}
    disagreements = []
    for i in short_idx:
        got = evaluators.score_for_reader(articles[i], state, log=log)
        if got.get("new_information") is not None:
            panel_newinfo[i] = got["new_information"] / 10.0
        if got.get("disagreement") is not None:
            disagreements.append(got["disagreement"])

    # State-dependent utility for everyone: static utility discounted by
    # repetition, with the panel's new-information estimate blended in on
    # the shortlist (it sees framing and wording, not just claim overlap).
    utils = []
    for i in range(n):
        nov = novelty[i]
        if i in panel_newinfo:
            nov = 0.5 * nov + 0.5 * panel_newinfo[i]
        utils.append(utils_static[i] * (0.5 + 0.5 * nov))
    utils = np.array(utils)

    newest = list(np.argsort([-a["seendate_epoch"] for a in articles],
                             kind="stable"))
    util_order = list(np.argsort(-utils, kind="stable"))

    band_idx = list(dict.fromkeys(util_order[:C.FEED_BAND_UTILITY] +
                                  newest[:100]))[:220]
    band_pos = {art_i: b for b, art_i in enumerate(band_idx)}

    # Panel traits for the band only (cached across the whole run).
    for i in band_idx:
        key = articles[i].get("url") or str(i)
        if key not in trait_cache:
            trait_cache[key] = evaluators.score_article_traits(
                articles[i], log=log)

    order_full = util_order
    scores = None
    if policy == "newest":
        order_full = newest
    elif policy == "ours":
        order_full, scores = _ours_order(
            articles, band_idx, band_pos, utils, claims_by_art, core,
            trait_cache, freshs, util_order)
    elif policy != "utility":
        raise ValueError("unknown policy: " + policy)

    feed_idx = order_full[:feed_size]
    feed = [(articles[i], claims_by_art.get(i, [])) for i in feed_idx]
    new_state = readers.read_feed(state, feed, log=log)

    round_log = {
        "policy": policy,
        "pool_size": n,
        "n_core_claims": len(core),
        "feed_titles": [articles[i].get("title", "") for i in feed_idx],
        "claims_before": len(state["seen_claims"]),
        "claims_after": len(new_state["seen_claims"]),
        "beliefs_after": new_state["beliefs"],
        "panel_disagreement_mean": (float(np.mean(disagreements))
                                    if disagreements else None),
        "scores": scores,
    }
    return new_state, round_log


def _ours_order(articles, band_idx, band_pos, utils, claims_by_art, core,
                trait_cache, freshs, util_order):
    """Swap repair over the band, exactly as the static pipeline defines
    it, but with hybrid lean, panel frames/loaded language, and the
    state-dependent utility as relevance."""
    nb = len(band_idx)
    col = {c["claim_id"]: j for j, c in enumerate(core)}
    claim_text_to_id = {c["text"]: c["claim_id"] for c in core}
    has = np.zeros((nb, len(core)), dtype=bool)
    for b, i in enumerate(band_idx):
        for t in claims_by_art.get(i, []):
            cid = claim_text_to_id.get(t)
            if cid in col:
                has[b, col[cid]] = True
    weight = np.array([c["share_of_articles"] for c in core]) \
        if core else np.zeros(0)

    lean_idx, loaded, frames = [], [], []
    target_counts = np.zeros(len(scoring.LEAN_LABELS))
    for b, i in enumerate(band_idx):
        tr = trait_cache[articles[i].get("url") or str(i)]
        # Lean comes from the hybrid (outlet AllSides rating where one
        # exists, TF-IDF estimate otherwise) since 2026-11-13; the panel
        # failed validation as a lean judge twice. Its lean is only a
        # fallback for articles the hybrid never labeled.
        lab = articles[i].get("lean_article") or tr.get("lean") or "Center"
        if lab not in scoring.LEAN_LABELS or lab == "Unrated":
            lab = "Center"
        li = scoring.LEAN_LABELS.index(lab)
        lean_idx.append(li)
        ld = tr.get("loaded_language")
        ld = (ld / 10.0) if isinstance(ld, (int, float)) else 0.5
        loaded.append(ld)
        target_counts[li] += 0.5 + 0.5 * ld
        fv = np.zeros(len(scoring.FRAMES))
        fl = tr.get("frames") or []
        for f in fl:
            if f in scoring.FRAMES:
                fv[scoring.FRAMES.index(f)] += 1.0 / max(len(fl), 1)
        frames.append(fv)
    pool = {
        "lean": np.array(lean_idx),
        "loaded": np.clip(np.array(loaded), 0.0, 1.0),
        "rel": np.array([utils[i] for i in band_idx]),
        "claims": has,
        "weight": weight,
        "frames": np.array(frames),
        "fresh": np.array([freshs[i] for i in band_idx]),
        "lean_target": target_counts / target_counts.sum(),
    }
    util_band = list(np.argsort(-pool["rel"], kind="stable"))
    best_rel = relevance(pool, np.array(util_band[:C.L_DEPTH]))
    floor = best_rel - C.EPS
    cov_floor = None
    if len(core):
        cov_floor = C.COVERAGE_FLOOR_FRAC * claim_coverage(
            pool, np.array(util_band), C.R_DEPTH)
    evaluator = FeedObjective(pool, C.WEIGHTS, C.L_DEPTH, C.R_DEPTH,
                              C.TOP_M, rel_floor=floor, cov_floor=cov_floor)
    ours_band, _ = swap_repair_fast(evaluator.cost, util_band,
                                    window=C.FEED_WINDOW, max_passes=40)
    if relevance(pool, np.array(ours_band[:C.L_DEPTH])) < floor - 1e-9 or (
            cov_floor is not None and claim_coverage(
                pool, np.array(ours_band), C.R_DEPTH) < cov_floor - 1e-9):
        ours_band = util_band
    scores = score_feed(pool, np.array(ours_band), C.WEIGHTS, C.L_DEPTH,
                        C.R_DEPTH, C.TOP_M,
                        relevance(pool, np.array(util_band[:10])),
                        relevance(pool, np.array(util_band[:100])))
    in_band = set(band_idx)
    full = [band_idx[b] for b in ours_band] + \
        [i for i in util_order if i not in in_band]
    return full, scores


def run_simulation(pools_by_day, user, policy, day_end_epochs,
                   log=print):
    """pools_by_day: list of per-day article lists. Clones the same
    starting state the other policies get; the caller runs each policy
    separately over identical inputs. Returns the trajectory log."""
    state = readers.initial_state(user)
    trait_cache = {}
    trajectory = []
    for day, articles in enumerate(pools_by_day):
        state, rlog = run_round(articles, state, policy,
                                day_end_epochs[day], trait_cache, log=log)
        rlog["day"] = day
        trajectory.append(rlog)
        log("[sim] policy=" + policy + " day " + str(day) +
            " claims now " + str(len(state["seen_claims"])))
    return {"policy": policy, "user": user["name"],
            "trajectory": trajectory, "final_state": state}
