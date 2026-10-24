import numpy as np

from .metrics import claim_coverage, objective, relevance
from .scoring import LEAN_SIDE


def gdelt_order(articles):
    return list(np.argsort(articles["gdelt_rank"].values, kind="stable"))


def newest_first(articles):
    return list(np.argsort(-articles["seen_time"].values, kind="stable"))


def relevance_order(pool):
    return list(np.argsort(-pool["rel"], kind="stable"))


def label_balance_order(articles):
    """Rotate left, center, right (by AllSides label), each side in GDELT order.
    Unrated outlets go at the end, like an AllSides story page."""
    side = articles["lean"].map(LEAN_SIDE).values
    by_gdelt = np.argsort(articles["gdelt_rank"].values, kind="stable")
    queues = {s: [i for i in by_gdelt if side[i] == s] for s in ["left", "center", "right", "unrated"]}

    order = []
    while queues["left"] or queues["center"] or queues["right"]:
        for s in ["left", "center", "right"]:
            if queues[s]:
                order.append(queues[s].pop(0))
    return order + queues["unrated"]


def swap_repair(pool, start, weights, m, min_relevance, window=None, max_passes=500, coverage_floor=None):
    """Our method. Each pass, try swapping every pair of articles and keep the single best swap.
    Stop when no swap lowers J. The relevance floor is enforced with a big penalty, so if we
    start from an order that breaks it (like a random one) the first swaps fix that.

    window: only try swaps where the first slot is in the top `window` (keeps it fast for big pools).
    """
    order = np.array(start)
    n = len(order)

    def cost(o):
        below_floor = max(0.0, min_relevance - relevance(pool, o))
        penalty = 100.0 * below_floor
        if coverage_floor is not None:
            penalty += 100.0 * max(0.0, coverage_floor - claim_coverage(pool, o, 3))
        return objective(pool, o, weights, m) + penalty

    current = cost(order)
    passes = 0
    for passes in range(1, max_passes + 1):
        best_cost = current
        best_swap = None
        for i in range(min(n - 1, window or n)):
            for j in range(i + 1, n):
                order[i], order[j] = order[j], order[i]
                c = cost(order)
                order[i], order[j] = order[j], order[i]   # undo
                if c < best_cost - 1e-12:
                    best_cost = c
                    best_swap = (i, j)
        if best_swap is None:
            break   # local optimum
        i, j = best_swap
        order[i], order[j] = order[j], order[i]
        current = best_cost

    feasible = relevance(pool, order) >= min_relevance - 1e-12
    info = {"passes": passes, "feasible": bool(feasible), "J": objective(pool, order, weights, m)}
    return list(order), info


def newest_first_times(times):
    """Order indices by timestamp descending (times = epoch seconds)."""
    return list(np.argsort(-np.asarray(times, dtype=float), kind="stable"))


def greedy_coverage_order(pool):
    """Order that greedily adds the article covering the most still-unseen core claims.
    Used only to set the coverage floor for swap repair, never shown to a reader."""
    n = len(pool["rel"])
    seen = np.zeros(pool["claims"].shape[1], dtype=bool)
    remaining = set(range(n))
    order = []
    while remaining:
        best, best_gain = None, -1.0
        for i in sorted(remaining):
            gain = float((pool["weight"] * pool["claims"][i] * ~seen).sum())
            if gain > best_gain:
                best, best_gain = i, gain
        order.append(best)
        seen |= pool["claims"][best]
        remaining.discard(best)
    return order
