"""The flow in docs/flow-diagram.png: pick and order a digest for one
event, score it from its articles and from how far a demographic group
of made-up people moved, optimise, then compare the digest chosen with
the movement score against the one chosen without it on a held-out
evaluation group.

A version is the first DIGEST_SIZE articles of an order over the whole
pool, so one swap either reorders the digest or swaps an article in.
The movement score is excess shift: each person's own mean distance on
the contested questions (0..1) between their answers after the digest and
after the event's full coverage, averaged over the group.
"""
import numpy as np
from concurrent.futures import ThreadPoolExecutor

import config_digest as C
from . import claims, parallel, questionnaire, readers, scoring
from .metrics import lean_imbalance, repetition


def make_people(n, rng, subject="this news event"):
    """Stage 1: n made-up people drawn from the population shares."""
    people = []
    for i in range(n):
        age, politics, knowledge, openness = (
            rng.choice(list(d), p=list(d.values())) for d in C.POPULATION.values())
        persona = ("You are %s years old and politically %s. You %s %s, "
                   "and you %s. " % (age, politics, knowledge, subject, openness))
        p = readers.initial_state({"name": "Person %d" % (i + 1),
                                   "affinity": {"this news event": 1.0}})
        p["persona"] = persona
        people.append(p)
    return people


def answer_before(people, questions, model):
    """Each person's answers before reading. Drops people whose answers did not parse."""
    pre = parallel.map_readers(lambda p: questionnaire.administer(p, questions, model=model), people)
    return [p for p, a in zip(people, pre) if a], [a for a in pre if a]


def article_pool(articles):
    """The metrics pool: lean, loaded language, claims and the pool's lean shares."""
    thr = C.FLOW_CLAIM_THRESHOLD if C.FLOW_EMBEDDINGS else C.CLAIM_THRESHOLD
    by_art, all_claims = claims.group_claims(
        list(range(len(articles))), [a.get("text", "") for a in articles],
        thr, C.FLOW_EMBEDDINGS)
    core = [c for c in all_claims if c["num_articles"] >= 2]
    col = {c["claim_id"]: j for j, c in enumerate(core)}
    has = np.zeros((len(articles), len(core)), dtype=bool)
    claims_by_art = {}
    for i, cids in by_art.items():
        mine = sorted(col[cid] for cid in cids if cid in col)
        has[i, mine] = True
        claims_by_art[i] = [core[j]["example_sentence"] for j in mine]
    # Unrated or missing lean counts as Center.
    lean = np.array([scoring.LEAN_LABELS.index(a.get("lean_article"))
                     if a.get("lean_article") in scoring.LEAN_LABELS[:5]
                     else scoring.LEAN_LABELS.index("Center") for a in articles])
    loaded = np.array([scoring.loaded_language_score(a.get("title", ""),
                                                     a.get("text", ""))[0]
                       for a in articles])
    target = np.zeros(len(scoring.LEAN_LABELS))
    np.add.at(target, lean, 0.5 + 0.5 * loaded)
    pool = {"lean": lean, "loaded": loaded, "claims": has,
            "lean_target": target / target.sum()}
    return pool, claims_by_art


def article_score(pool, digest):
    """Stage 3: how one-sided the digest is plus how often a claim repeats."""
    return lean_imbalance(pool, digest) + repetition(pool, digest)


def read_and_answer(people, feed, questions, model):
    """Each person reads feed from their own state and answers again. None
    where the read or the answers did not parse."""
    def read_person(p):
        state = readers.read_feed(p, feed, model=model)
        return state and questionnaire.administer(state, questions, model=model)
    return parallel.map_readers(read_person, people)


def shift(base, after, questions):
    """Each person's mean distance between two answer sets on the contested
    questions, each scaled by its own range, 0..1, or None where either set
    is missing."""
    out = []
    for b, a in zip(base, after):
        d = [abs(y - x) / (questionnaire.levels(q) - 1)
             for q, x, y in zip(questions, b or [], a or [])
             if q["contested"] and x is not None and y is not None]
        out.append(sum(d) / len(d) if d else None)
    return out


def reference(people, articles, claims_by_art, questions, model, workers=0, valid_orders=None,
              answer=None):
    """Where each person lands after reading the event's full coverage,
    averaged over FLOW_REFERENCE_ORDERS shuffled orders so that no single
    order, and no candidate digest, is the reference. Excess shift is the
    distance from here: what a digest's selection and order add beyond
    what the whole story teaches. None where every read failed."""
    rng = np.random.default_rng(C.SEED)
    answer = answer or questionnaire.administer
    feeds = [[(articles[i], claims_by_art.get(i, [])) for i in rng.permutation(len(articles))]
             for _ in range(C.FLOW_REFERENCE_ORDERS)]
    if workers:
        # Each shuffle starts from the same state. With separate long/short
        # serving processes, a questionnaire can begin as soon as its read ends.
        def read_then_answer(job):
            feed, p = job
            state = readers.read_feed(p, feed, model=model)
            return state and answer(state, questions, model=model)
        with ThreadPoolExecutor(max_workers=workers) as readers_pool:
            ordered = list(readers_pool.map(read_then_answer, ((f, p) for f in feeds for p in people)))
        runs = [ordered[i*len(people):(i+1)*len(people)] for i in range(len(feeds))]
    else:
        runs = []
        for feed in feeds:
            states = parallel.map_readers(lambda p: readers.read_feed(p, feed, model=model), people)
            runs.append(parallel.map_readers(
                lambda s: s and answer(s, questions, model=model), states))
    out = []
    for answers in zip(*runs):
        if valid_orders is not None:
            valid_orders.append(sum(bool(a) for a in answers))
        cols = [[a[q] for a in answers if a and a[q] is not None]
                for q in range(len(questions))]
        out.append([sum(c) / len(c) if c else None for c in cols]
                   if any(answers) else None)
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def choose(articles, pool, claims_by_art, people=None, ref=None, questions=None,
           swaps_per_pass=0, max_passes=0, comparison=None):
    """Stages 2 and 4: start from the order the articles came in and apply
    the swap that lowers the total score most, until none does. With no
    people, only the article score is used (the second digest)."""
    k = C.DIGEST_SIZE

    def score(order):
        return C.FLOW_WEIGHTS["article"] * article_score(pool, np.array(order[:k]))

    memo = {}
    lower_bounds = {}

    def total(order, cutoff=None):
        if not people:
            return score(order)
        key = tuple(order[:k])
        if key in memo:
            return memo[key]
        article = score(order)
        lower = lower_bounds.get(key, article)
        if cutoff is not None and lower >= cutoff() - 1e-12:
            return float("inf")
        weight = C.FLOW_WEIGHTS["movement"]
        feed = [(articles[i], claims_by_art.get(i, [])) for i in order[:k]]
        batch = parallel.reader_batch or len(people)
        observed = []
        for start in range(0, len(people), batch):
            end = min(start + batch, len(people))
            after = read_and_answer(people[start:end], feed, questions, C.DEMOGRAPHIC_MODEL)
            observed.extend(v for v in shift(ref[start:end], after, questions) if v is not None)
            remaining = len(people) - end
            if cutoff is not None and remaining and observed:
                # Even if every remaining reader parses and moves zero, the cost is
                # at least this much. A pruned candidate is never memoized as exact.
                lower = article + weight * sum(observed) / (len(observed) + remaining)
                if lower >= cutoff() - 1e-12:
                    lower_bounds[key] = lower
                    return float("inf")
        m = mean(observed)
        # Nobody parsed counts as the most shift, so a failed digest never wins.
        result = article + weight * (1.0 if m is None else m)
        memo[key] = result
        return result

    bounded = total if people and parallel.reader_batch else None
    order, current = bound_search(list(range(len(articles))), k, score, total, bounded,
                                  swaps_per_pass, max_passes)
    if comparison is not None:
        other = total(comparison)
        if other < current - 1e-12:
            return list(comparison[:k]), other
    return order[:k], current


def bound_search(order, k, score, total, bounded=None, swaps_per_pass=0, max_passes=0):
    """Steepest-descent swap search over swaps touching the top k, where
    total = score + a nonnegative term that is costly to evaluate (readers).
    Returns the final order and its total."""
    current = total(order)
    passes = 0
    while not max_passes or passes < max_passes:
        passes += 1
        swaps = []
        for i in range(min(len(order) - 1, k)):
            for j in range(i + 1, len(order)):
                new = list(order)
                new[i], new[j] = new[j], new[i]
                swaps.append(new)
        best_cost, best = current, None
        # The costly term is never negative, so once a swap's score alone
        # reaches the best total so far, no later swap can win: skip them.
        ranked = sorted(((score(s), s) for s in swaps), key=lambda pair: pair[0])
        if swaps_per_pass:
            ranked = ranked[:swaps_per_pass]
        if bounded:
            print(f"Search pass {passes}: up to {len(ranked)} swaps.", flush=True)
        for start in range(0, len(ranked), parallel.swap_batch):
            batch = [s for lower, s in ranked[start:start + parallel.swap_batch]
                     if lower < best_cost - 1e-12]
            if not batch:
                break
            # Only earlier swaps committed in stable order can tighten this
            # bound. Later scorers may then stop between reader batches.
            evaluate = (lambda s: bounded(s, lambda: best_cost)) if bounded else total
            costs = parallel.swap_pool.map(evaluate, batch) if parallel.swap_pool else map(evaluate, batch)
            # Commit in the original stable order even if workers finish out of order.
            for s, c in zip(batch, costs):
                if c < best_cost - 1e-12:
                    best_cost, best = c, s
        if best is None:
            return order, current
        order, current = best, best_cost
    return order, current


def undecided(pre, questions):
    """Stage 6: people whose contested answers sat near the middle before
    reading: on average within UNDECIDED_MAX_DISTANCE points of the middle
    of a ten-point scale, as the same share of each item's own range."""
    out = []
    for before in pre:
        d = [abs(a - (1 + questionnaire.levels(q)) / 2) / (questionnaire.levels(q) - 1)
             for q, a in zip(questions, before) if q["contested"] and a is not None]
        out.append(bool(d) and sum(d) / len(d)
                   <= C.UNDECIDED_MAX_DISTANCE / (questionnaire.SCALE - 1))
    return out
