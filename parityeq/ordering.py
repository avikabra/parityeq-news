import numpy as np

from .scoring import LEAN_SIDE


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


def swap_repair_fast(cost_fn, start, window=None, max_passes=500):
    """Steepest-descent swap repair driven by a single fast cost function
    (see metrics.FeedObjective). The caller
    verifies floors afterwards with the reference metrics."""
    order = list(start)
    n = len(order)
    current = cost_fn(order)
    passes = 0
    for passes in range(1, max_passes + 1):
        best_cost, best_swap = current, None
        for i in range(min(n - 1, window or n)):
            for j in range(i + 1, n):
                order[i], order[j] = order[j], order[i]
                c = cost_fn(order)
                order[i], order[j] = order[j], order[i]
                if c < best_cost - 1e-12:
                    best_cost, best_swap = c, (i, j)
        if best_swap is None:
            break
        i, j = best_swap
        order[i], order[j] = order[j], order[i]
        current = best_cost
    return order, {"passes": passes, "J": current}


def newest_first_times(times):
    """Order indices by timestamp descending (times = epoch seconds)."""
    return list(np.argsort(-np.asarray(times, dtype=float), kind="stable"))
