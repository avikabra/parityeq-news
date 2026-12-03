"""Reader agents and their knowledge state (Nikita points 6, 7 and 9).

A reader agent is an LLM given a thin, factual persona (topic interests
and prior knowledge only — personas built from demographic caricatures
collapse into stereotypes, a failure the group flagged in October) plus a
structured knowledge state:

    state = {
        "affinity":    {topic: 0..1},                  # fixed interests
        "seen_claims": [claim, ...],                   # everything the
                                                       # reader has taken
                                                       # in, in order
        "beliefs":     {topic: {"text": str,
                                "confidence": 0..1}}, # what the reader
                                                       # currently holds,
                                                       # and how firmly
        "rounds":      int,
    }

The state is data, not prose in a prompt. The evaluator panel reads it to
score new information (an article is worth less once its claims are in
seen_claims — utility is relative to what the reader already knows), and
the reading step below is the only writer.

Reading step design: the model is shown the round's feed (headline plus
excerpt per article) and the claims the pipeline extracted from those
articles. It reports which of those claims it took in, and its updated
belief and confidence per topic the feed touched. Grounding the claim
uptake in the pipeline's extracted claims (rather than letting the model
invent what it learned) keeps seen_claims auditable against the pool.
"""
import copy

from . import llm

READER_SYSTEM = (
    "You are role-playing a specific news reader in a research "
    "simulation. Stay in character as that reader. Base everything only "
    "on what you are shown. Answer with a single JSON object and "
    "nothing else."
)

EXCERPT_CHARS = 700


def initial_state(user):
    """user: one of config_digest.USERS (topic affinity only)."""
    return {
        "name": user["name"],
        "affinity": dict(user["affinity"]),
        "seen_claims": [],
        "beliefs": {},
        "rounds": 0,
    }


def _feed_block(feed):
    """feed: list of (article, claims) pairs as shown to the reader."""
    parts = []
    for i, (article, claims) in enumerate(feed, 1):
        text = (article.get("text") or "").strip()[:EXCERPT_CHARS]
        parts.append("Article " + str(i) + ": " +
                     (article.get("title") or "").strip() + "\n" + text)
        if claims:
            parts.append("Claims in article " + str(i) + ": " +
                         " | ".join(claims))
    return "\n\n".join(parts)


def _beliefs_block(state):
    if not state["beliefs"]:
        return "(you have not formed beliefs on these topics yet)"
    return "\n".join(
        "- " + topic + ": " + b["text"] +
        " (confidence " + str(b["confidence"]) + ")"
        for topic, b in state["beliefs"].items())


def read_feed(state, feed, model=None, log=print):
    """The reader consumes one round's feed. Returns a NEW state, or None
    if the response did not parse.

    feed: list of (article, claims) pairs, in the order shown.
    """
    model = model or llm.READER_MODEL
    interests = ", ".join(
        t for t, a in sorted(state["affinity"].items(),
                             key=lambda kv: -kv[1]) if a >= 0.5)
    prompt = (
        state.get("persona", "") +
        "You are a news reader mainly interested in: " + interests + ".\n"
        "What you currently believe:\n" + _beliefs_block(state) + "\n\n"
        "Today's feed:\n\n" + _feed_block(feed) + "\n\n"
        "After reading, return JSON with exactly these keys:\n"
        '- "claims_learned": a list copying, word for word, the claims '
        "from the feed above that were NEW to you and that you now take "
        "to be established. Do not invent claims; copy only from the "
        "claims listed.\n"
        '- "beliefs": an object mapping each topic the feed touched to '
        '{"text": one or two sentences stating what you now believe '
        'about that topic, "confidence": a number 0 to 1}. Update a '
        "belief only where the feed gave you reason to; where it did, "
        "say what changed and set confidence to match how strong the "
        "evidence felt. Topics the feed did not touch must not appear."
    )
    got = llm.chat_json(model, prompt, system=READER_SYSTEM,
                        temperature=0.3, max_tokens=2048, log=log)
    if not got:
        return None
    new = copy.deepcopy(state)
    new["rounds"] = state["rounds"] + 1
    pool_claims = [c for _, claims in feed for c in claims]
    for c in got.get("claims_learned") or []:
        if c in pool_claims and c not in new["seen_claims"]:
            new["seen_claims"].append(c)
    for topic, b in (got.get("beliefs") or {}).items():
        if isinstance(b, dict) and b.get("text"):
            conf = b.get("confidence")
            conf = float(conf) if isinstance(conf, (int, float)) else 0.5
            new["beliefs"][topic] = {"text": str(b["text"]),
                                     "confidence": max(0.0, min(1.0, conf))}
    return new
