"""Each reader's political position theta from their questionnaire answers.

A one-dimensional graded response model (Samejima 1969): item j, with K_j
ordered answers, has a direction-and-strength a_j and increasing cutpoints
c_j1 < ... < c_j,K_j-1,
and a reader at position theta gives answer k+1 or higher with probability
sigmoid(a_j theta - c_jk). The intercept form keeps the categories ordered
whichever sign a_j takes. One theta per reader per day; items keep
one set of parameters across days, so the fixed battery ties the days to
one scale. Fit by alternating MAP: every theta on a grid under a N(0, 1)
prior, then each item's parameters under weak priors.
"""
import numpy as np
from scipy.optimize import minimize

GRID = np.linspace(-4.0, 4.0, 161)


def _probs(a, c, theta):
    """Category probabilities, shape (len(theta), K), for one item."""
    ge = 1.0 / (1.0 + np.exp(np.clip(c[None, :] - a * theta[:, None], -50, 50)))
    ge = np.hstack([np.ones((len(theta), 1)), ge, np.zeros((len(theta), 1))])
    return np.clip(ge[:, :-1] - ge[:, 1:], 1e-9, 1.0)


def _unpack(x):
    return x[0], x[1] + np.concatenate([[0.0], np.cumsum(np.exp(x[2:]))])


def fit(rows, levels, sign_item):
    """rows: (person, item, answer) triples, answers 1..levels(item).
    sign_item: an item on which a higher answer is the conservative one; its
    fitted direction fixes the scale's sign (higher theta = more
    conservative) and seeds theta. Every other item's direction is fitted.
    Returns ({person: theta}, {item: (a, cutpoints)})."""
    people = sorted({r[0] for r in rows})
    items = sorted({r[1] for r in rows})
    pi = {p: i for i, p in enumerate(people)}
    ii = {j: i for i, j in enumerate(items)}
    P = np.array([pi[r[0]] for r in rows])
    J = np.array([ii[r[1]] for r in rows])
    Y = np.array([int(r[2]) - 1 for r in rows])
    K = [levels(j) for j in items]

    # Seed theta with the first principal component of the standardized
    # answers (missing answers at the item mean), oriented by the sign item.
    Z = np.zeros((len(people), len(items)))
    for j in range(len(items)):
        on = J == j
        Z[P[on], j] = (Y[on] - Y[on].mean()) / (Y[on].std() or 1.0)
    theta = np.linalg.svd(Z, full_matrices=False)[0][:, 0]
    on = J == ii[sign_item]
    if np.corrcoef(theta[P[on]], Y[on])[0, 1] < 0:
        theta = -theta
    theta = (theta - theta.mean()) / (theta.std() or 1.0)

    params = [np.concatenate([[1.0 if j == sign_item else 0.1], [-2.0],
                              np.full(k - 2, np.log(4.0 / (k - 1)))]) for j, k in zip(items, K)]
    by_item = [np.flatnonzero(J == j) for j in range(len(items))]
    for _ in range(15):
        for j, idx in enumerate(by_item):
            th, y = theta[P[idx]], Y[idx]

            def nll(x):
                a, b = _unpack(x)
                ll = np.log(_probs(a, b, th)[np.arange(len(y)), y]).sum()
                return -ll + x[0] ** 2 / 8 + x[1] ** 2 / 18 + (x[2:] ** 2).sum() / 2

            params[j] = minimize(nll, params[j], method="L-BFGS-B").x
        ll = np.tile(-GRID ** 2 / 2, (len(people), 1))
        for j, idx in enumerate(by_item):
            logp = np.log(_probs(*_unpack(params[j]), GRID))  # (grid, K_j)
            np.add.at(ll, P[idx], logp[:, Y[idx]].T)
        theta = GRID[ll.argmax(axis=1)]

    if params[ii[sign_item]][0] < 0:
        theta = -theta
    return ({p: float(theta[pi[p]]) for p in people},
            {j: _unpack(params[ii[j]]) for j in items})
