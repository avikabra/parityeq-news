"""The flow in docs/flow-diagram.png: pick and order a digest for one
event, score it from its articles and from how far a demographic group
of made-up people moved, optimise, then compare the digest chosen with
the movement score against the one chosen without it on a held-out
evaluation group.

A version is the first DIGEST_SIZE articles of an order over the whole
pool, so one swap either reorders the digest or swaps an article in.
Movement is each person's own mean distance moved on the contested
questions (0..1), averaged over the group.
"""
import numpy as np

import config_digest as C
from . import claims, questionnaire, readers, scoring
from .metrics import lean_imbalance, repetition
from .ordering import swap_repair_fast


def make_people(n, rng):
    """Stage 1: n made-up people drawn from the population shares."""
    people = []
    for i in range(n):
        age, politics, knowledge, openness = (
            rng.choice(list(d), p=list(d.values())) for d in C.POPULATION.values())
        persona = ("You are %s years old and politically %s. You %s this news "
                   "event, and you %s. " % (age, politics, knowledge, openness))
        p = readers.initial_state({"name": "Person %d" % (i + 1),
                                   "affinity": {"this news event": 1.0}})
        p["persona"] = persona
        people.append(p)
    return people


def answer_before(people, questions, model):
    """Each person's answers before reading. Drops people whose answers did not parse."""
    pre = [questionnaire.administer(p, questions, model=model) for p in people]
    return [p for p, a in zip(people, pre) if a], [a for a in pre if a]


def article_pool(articles):
    """The metrics pool: lean, loaded language, claims and the pool's lean shares."""
    thr = C.EMBEDDING_THRESHOLD if C.USE_EMBEDDINGS else C.CLAIM_THRESHOLD
    by_art, all_claims = claims.group_claims(
        list(range(len(articles))), [a.get("text", "") for a in articles],
        thr, C.USE_EMBEDDINGS)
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


def movement(people, pre, feed, questions, model):
    """Stage 3: each person's mean distance moved on contested questions,
    0..1, or None where the answers did not parse."""
    out = []
    for p, before in zip(people, pre):
        after = questionnaire.administer(readers.read_feed(p, feed, model=model),
                                         questions, model=model)
        d = [abs(b - a) for q, a, b in zip(questions, before, after or [])
             if q["contested"] and a is not None and b is not None]
        out.append(sum(d) / len(d) / (questionnaire.SCALE - 1) if d else None)
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def choose(articles, pool, claims_by_art, people=None, pre=None, questions=None):
    """Stages 2 and 4: start from the order the articles came in, keep the
    swap with the lowest total score, stop when no swap lowers it. With no
    people, only the article score is used (the second digest)."""
    k = C.DIGEST_SIZE

    def cost(order):
        total = C.FLOW_WEIGHTS["article"] * article_score(pool, np.array(order[:k]))
        if people:
            feed = [(articles[i], claims_by_art.get(i, [])) for i in order[:k]]
            m = mean(movement(people, pre, feed, questions, C.DEMOGRAPHIC_MODEL))
            # No parsed answers counts as the most movement, so a failed read never wins.
            total += C.FLOW_WEIGHTS["movement"] * (1.0 if m is None else m)
        return total

    order, info = swap_repair_fast(cost, list(range(len(articles))), window=k)
    return order[:k], info["J"]


def undecided(pre, questions):
    """Stage 6: people whose contested answers sat near the middle before reading."""
    out = []
    for before in pre:
        d = [abs(a - questionnaire.MIDDLE) for q, a in zip(questions, before)
             if q["contested"] and a is not None]
        out.append(bool(d) and sum(d) / len(d) <= C.UNDECIDED_MAX_DISTANCE)
    return out
