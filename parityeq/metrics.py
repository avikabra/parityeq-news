import numpy as np

from .scoring import LEAN_LABELS


def exposure(n):
    # e(k) = 1 / log2(k + 1) for slots k = 1..n
    k = np.arange(1, n + 1)
    return 1.0 / np.log2(k + 1)


def lean_imbalance(pool, order, target="pool"):
    """L = 1/2 * sum over groups |exposure share - target share|. 0 = perfectly balanced, 1 = worst.
    target="pool" compares to how common each group is in the pool,
    target="equal" compares to equal shares across the groups that are present.

    Article level: each article's exposure is weighted by w(a) = 0.5 + 0.5 * loaded(a),
    where loaded(a) is the article's own loaded-language score (0..1). A straight-news
    article therefore counts less toward lean exposure than a loaded article carrying
    the same source-level label. The pool target shares use the same weights."""
    n = len(order)
    e = exposure(n)
    if "loaded" in pool:
        w = 0.5 + 0.5 * np.clip(pool["loaded"], 0.0, 1.0)
    else:
        w = np.ones(n)
    ew = e * w[order]
    exposure_share = np.zeros(len(LEAN_LABELS))
    np.add.at(exposure_share, pool["lean"][order], ew)
    exposure_share /= ew.sum()

    if target == "pool" and "lean_target" in pool:
        # Target = the full day pool's lean shares (same loaded weighting),
        # supplied by the caller. A digest set cannot make L vanish by being
        # label-homogeneous: it is measured against the pool it was drawn from.
        target_share = np.asarray(pool["lean_target"], dtype=float)
    else:
        weighted_counts = np.zeros(len(LEAN_LABELS))
        np.add.at(weighted_counts, pool["lean"], w)
        if target == "equal":
            present = weighted_counts > 0
            target_share = present / present.sum()
        else:
            target_share = weighted_counts / weighted_counts.sum()
    return 0.5 * np.abs(exposure_share - target_share).sum()


def repeats_per_slot(pool, order):
    """For each slot: what fraction of that article's core claims the reader already saw above it."""
    claims_in_order = pool["claims"][order].astype(bool)
    seen_before = np.zeros_like(claims_in_order)
    if len(order) > 1:
        seen_before[1:] = np.logical_or.accumulate(claims_in_order, axis=0)[:-1]
    n_claims = claims_in_order.sum(axis=1)
    n_repeated = (claims_in_order & seen_before).sum(axis=1)
    return np.divide(n_repeated, n_claims, out=np.zeros(len(order)), where=n_claims > 0)


def repetition(pool, order, top=None):
    """R = exposure-weighted average of repeats_per_slot (optionally just the top few slots)."""
    r = repeats_per_slot(pool, order)
    e = exposure(len(order))
    if top:
        r = r[:top]
        e = e[:top]
    return float((e * r).sum() / e.sum())


def claim_coverage(pool, order, top=3):
    """Weighted share of the core claims a reader has seen after reading the top few articles."""
    if pool["weight"].sum() == 0:
        return float("nan")
    seen = pool["claims"][order[:top]].any(axis=0)
    return float((pool["weight"] * seen).sum() / pool["weight"].sum())


def frame_concentration(pool, order, m=3):
    """Q = sum of squared frame shares in the first m slots. 1 = only one frame, lower = more mixed.

    Shares are renormalised by the frame mass actually present in the top m:
    an article with no frame signal contributes no mass, so frameless articles
    cannot dilute Q toward 0 (the set search found exactly that exploit).
    If the top m carries no frame signal at all, Q = 1 (no evidence of mix)."""
    e = exposure(len(order))[:m]
    frames = pool["frames"][order[:m]]
    mass = frames.sum(axis=1)
    denom = float((e * mass).sum())
    if denom <= 0:
        return 1.0
    shares = (e[:, None] * frames).sum(axis=0) / denom
    return float((shares ** 2).sum())


def relevance(pool, order):
    """Exposure-weighted topic fit. Has to be weighted, otherwise reordering wouldn't change it."""
    e = exposure(len(order))
    return float((e * pool["rel"][order]).sum() / e.sum())


def objective(pool, order, weights, m):
    return (weights["L"] * lean_imbalance(pool, order)
            + weights["R"] * repetition(pool, order)
            + weights["F"] * frame_concentration(pool, order, m))


def score_order(pool, order, weights, m, best_relevance):
    order = np.asarray(order)
    rel = relevance(pool, order)
    return {
        "lean_imbalance": lean_imbalance(pool, order),
        "lean_imbalance_vs_equal": lean_imbalance(pool, order, target="equal"),
        "top3_claim_coverage": claim_coverage(pool, order, 3),
        "top3_repetition": repetition(pool, order, top=3),
        "repetition_all_slots": repetition(pool, order),
        "frame_concentration": frame_concentration(pool, order, m),
        "relevance": rel,
        "relevance_kept": rel / best_relevance if best_relevance else float("nan"),
        "objective_J": objective(pool, order, weights, m),
        "top10_claim_coverage": claim_coverage(pool, order, 10),
        "freshness": freshness(pool, order),
        "freshness_top3": freshness(pool, order, top=3),
    }


def freshness(pool, order, top=None):
    """Fsh = exposure-weighted mean of fresh(a) = 2^(-age_hours/24). 1 = all brand new."""
    if "fresh" not in pool:
        return float("nan")
    e = exposure(len(order))
    f = pool["fresh"][order]
    if top:
        e, f = e[:top], f[:top]
    return float((e * f).sum() / e.sum())
