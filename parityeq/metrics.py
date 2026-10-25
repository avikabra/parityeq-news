import numpy as np

from .scoring import LEAN_LABELS


def exposure(n):
    # e(k) = 1 / log2(k + 1) for slots k = 1..n
    k = np.arange(1, n + 1)
    return 1.0 / np.log2(k + 1)


def lean_imbalance(pool, order, target="pool", top=None):
    """L = 1/2 * sum over groups |exposure share - target share|. 0 = perfectly balanced, 1 = worst.
    target="pool" compares to how common each group is in the pool,
    target="equal" compares to equal shares across the groups that are present.
    top: measure over the first `top` slots only (exposure renormalised within
    the slice) — lean tilt is a top-of-feed harm.

    Article level: each article's exposure is weighted by w(a) = 0.5 + 0.5 * loaded(a),
    where loaded(a) is the article's own loaded-language score (0..1). A straight-news
    article therefore counts less toward lean exposure than a loaded article carrying
    the same source-level label. The pool target shares use the same weights."""
    if top is not None:
        order = order[:top]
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


def objective_feed(pool, order, weights, l_depth=10, r_depth=100, f_depth=3):
    """Feed objective: each term at the depth where that harm operates.
    Lean tilt over the top l_depth slots (what everyone sees first), claim
    repetition over the top r_depth (a deep scroll), frame concentration over
    the top f_depth."""
    return (weights["L"] * lean_imbalance(pool, order, top=l_depth)
            + weights["R"] * repetition(pool, order, top=r_depth)
            + weights["F"] * frame_concentration(pool, order, f_depth))


class FeedObjective:
    """Fast feed-objective evaluator over one band pool.

    Semantically identical to objective_feed + the relevance/coverage floor
    penalties, but built for the swap-repair inner loop: claim sets are
    Python-int bitmasks (bit_count instead of matrix accumulates) and every
    term touches only the slots it is measured on. A full cost evaluation is
    ~10 microseconds instead of ~0.5 ms, which is the difference between a
    30-minute window run and a one-minute one. Equivalence with
    objective_feed is locked by a test."""

    def __init__(self, pool, weights, l_depth=10, r_depth=100, f_depth=3,
                 rel_floor=None, cov_floor=None):
        self.w = weights
        self.l_depth, self.r_depth, self.f_depth = l_depth, r_depth, f_depth
        self.rel_floor, self.cov_floor = rel_floor, cov_floor
        self.lean = np.asarray(pool["lean"])
        loaded = np.clip(pool["loaded"], 0.0, 1.0) if "loaded" in pool else np.zeros(len(self.lean))
        self.w_lean = 0.5 + 0.5 * loaded
        self.rel = np.asarray(pool["rel"], dtype=float)
        self.frames = np.asarray(pool["frames"], dtype=float)
        self.frame_mass = self.frames.sum(axis=1)
        self.target = np.asarray(pool["lean_target"], dtype=float)
        has = np.asarray(pool["claims"], dtype=bool)
        self.masks = []
        for row in has:
            m = 0
            for j in np.flatnonzero(row):
                m |= 1 << int(j)
            self.masks.append(m)
        self.cnts = has.sum(axis=1)
        self.claim_weights = np.asarray(pool["weight"], dtype=float)
        self.total_claim_weight = float(self.claim_weights.sum())
        self.e10 = exposure(l_depth)
        self.e100 = exposure(r_depth)
        self.e3 = exposure(f_depth)

    def lean10(self, order):
        ew = self.e10 * self.w_lean[order[:self.l_depth]]
        shares = np.zeros(len(LEAN_LABELS))
        np.add.at(shares, self.lean[order[:self.l_depth]], ew)
        shares /= ew.sum()
        return 0.5 * float(np.abs(shares - self.target).sum())

    def repetition100(self, order):
        seen = 0
        num = 0.0
        den = 0.0
        for k, a in enumerate(order[:self.r_depth]):
            m = self.masks[a]
            c = self.cnts[a]
            if c:
                num += self.e100[k] * ((m & seen).bit_count() / c)
            den += self.e100[k]
            seen |= m
        return num / den if den else 0.0

    def frame3(self, order):
        idx = order[:self.f_depth]
        e = self.e3
        mass = self.frame_mass[idx]
        denom = float((e * mass).sum())
        if denom <= 0:
            return 1.0
        shares = (e[:, None] * self.frames[idx]).sum(axis=0) / denom
        return float((shares ** 2).sum())

    def relevance10(self, order):
        return float((self.e10 * self.rel[order[:self.l_depth]]).sum() / self.e10.sum())

    def coverage100(self, order):
        if self.total_claim_weight <= 0:
            return float("nan")
        seen = 0
        for a in order[:self.r_depth]:
            seen |= self.masks[a]
        got = 0.0
        while seen:
            b = seen & -seen
            got += self.claim_weights[b.bit_length() - 1]
            seen ^= b
        return got / self.total_claim_weight

    def J(self, order):
        return (self.w["L"] * self.lean10(order)
                + self.w["R"] * self.repetition100(order)
                + self.w["F"] * self.frame3(order))

    def cost(self, order):
        c = self.J(order)
        if self.rel_floor is not None:
            c += 100.0 * max(0.0, self.rel_floor - self.relevance10(order))
        if self.cov_floor is not None:
            cov = self.coverage100(order)
            if cov == cov:  # not NaN
                c += 100.0 * max(0.0, self.cov_floor - cov)
        return c


def score_feed(pool, order, weights, l_depth=10, r_depth=100, f_depth=3,
               best_rel_top10=None, best_rel_top100=None):
    order = np.asarray(order)
    rel10 = relevance(pool, order[:10])
    rel100 = relevance(pool, order[:100])
    return {
        "lean_imbalance": lean_imbalance(pool, order, top=l_depth),
        "repetition_top100": repetition(pool, order, top=r_depth),
        "frame_concentration": frame_concentration(pool, order, f_depth),
        "objective_J": objective_feed(pool, order, weights, l_depth, r_depth, f_depth),
        "freshness": freshness(pool, order, top=10),
        "relevance_kept": rel10 / best_rel_top10 if best_rel_top10 else float("nan"),
        "relevance_kept_100": rel100 / best_rel_top100 if best_rel_top100 else float("nan"),
        "top100_claim_coverage": claim_coverage(pool, order, 100),
    }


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
