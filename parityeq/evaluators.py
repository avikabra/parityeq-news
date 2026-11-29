"""The evaluator panel: independent LLMs scoring articles (Nikita points
4, 5 and 9).

Two kinds of scores, deliberately separated because their cost profiles
differ by orders of magnitude:

- Article traits (score_article_traits): properties of the article alone —
  political lean on the AllSides five-point scale, dominant frames from
  the Media Frames Corpus codebook, loaded language. Computed ONCE per
  article and reused for every reader and every round.
- Reader-relative scores (score_for_reader): properties of an article FOR
  a particular reader in their current state — relevance to their
  interests, how much of it is new information given what they have
  already seen, overall usefulness. Computed per (article, reader state)
  pair, which is why the simulation only calls it on a shortlist.

Every score comes from the whole panel (llm.PANEL_MODELS). Aggregation is
the median, and disagreement is a first-class output, not noise to hide:
for lean it is the spread of the panel's numeric ratings, for the 0-10
scores the max-min range. Agreement does not guarantee neutrality; a panel
that agrees can still be jointly wrong, and the report says so.

Design change, 2026-11-13 (after the panel failed validation twice):
lean itself comes from the hybrid in leanscore.py — the outlet's AllSides
rating where one exists, the TF-IDF classifier's estimate otherwise. The
panel keeps the jobs with no cheap alternative: frames, loaded language,
reader-relative scores, and pairwise lean comparisons inside an event.
"""
import statistics

from . import llm
from .scoring import FRAMES

LEAN_NUMERIC = {"Left": -2, "Lean Left": -1, "Center": 0,
                "Lean Right": 1, "Right": 2}
NUMERIC_LEAN = {v: k for k, v in LEAN_NUMERIC.items()}

# 4,000 chars, not the full text and not the old 1,500: long enough to
# carry the article's framing past the lede, short enough that a model
# runner on this small machine survives the call (6,000-char prompts
# killed runners with HTTP 500s during the first calibration attempt).
EXCERPT_CHARS = 4000

# Anchors for the lean scale (design change, 2026-11-13): one short example
# passage per label, all on the same neutral facts, so every judge works
# from the same meaning of each label instead of its own default. The
# unanchored panel failed validation partly because each model had a
# different private scale (one called 30 of 40 articles "Right").
LEAN_ANCHORS = (
    "Calibration examples — the same city transit plan, framed five ways:\n"
    "- Left: \"The transit plan is a long-overdue step toward justice for "
    "the working families this city has ignored for decades, finally "
    "putting public need ahead of corporate profit.\"\n"
    "- Lean Left: \"Supporters say the transit plan would ease the burden "
    "on low-income riders, though critics worry about the cost of the "
    "expansion.\"\n"
    "- Center: \"The city council voted 6-3 on Tuesday to approve the "
    "transit plan, which adds twelve bus routes over two years at a cost "
    "of $48 million.\"\n"
    "- Lean Right: \"Supporters say the transit plan trims wasteful routes "
    "and holds the line on taxes, though some residents worry about "
    "reduced service.\"\n"
    "- Right: \"The transit boondoggle is another blank check for the "
    "union bosses, and taxpayers will be left holding the bag when the "
    "money runs out.\"\n"
)

TRAIT_SYSTEM = (
    "You are one member of an independent evaluation panel scoring news "
    "articles for a research study. Score only what the text supports. "
    "Answer with a single JSON object and nothing else."
)

READER_SYSTEM = (
    "You are one member of an independent evaluation panel estimating how "
    "useful a news article would be for a specific reader, given what "
    "that reader already knows. Answer with a single JSON object and "
    "nothing else."
)


def _excerpt(article):
    title = (article.get("title") or "").strip()
    text = (article.get("text") or "").strip()
    return ("Headline: " + title + "\n\n" + text)[:EXCERPT_CHARS]


def _trait_prompt(article):
    frames = ", ".join(FRAMES)
    return (
        "Score this news article.\n\n"
        + LEAN_ANCHORS + "\n"
        + _excerpt(article) + "\n\n"
        "Return JSON with exactly these keys:\n"
        '- "lean": one of "Left", "Lean Left", "Center", "Lean Right", '
        '"Right" — the political leaning of the article\'s own framing '
        "and word choice (not the topic, not the outlet's reputation).\n"
        '- "frames": a list of up to 3 frames the article mainly uses, '
        "chosen only from: " + frames + ".\n"
        '- "loaded_language": an integer 0-10, how emotionally charged or '
        "one-sided the wording is (0 = dry wire copy, 10 = openly "
        "partisan rhetoric)."
    )


def _reader_prompt(article, state):
    seen = state.get("seen_claims", [])
    seen_txt = "\n".join("- " + c for c in seen[-40:]) or "(nothing yet)"
    beliefs = state.get("beliefs", {})
    bel_txt = "\n".join(
        "- On " + topic + ": " + b.get("text", "") +
        " (confidence " + str(b.get("confidence", "")) + ")"
        for topic, b in beliefs.items()) or "(no formed beliefs yet)"
    interests = ", ".join(
        t for t, a in sorted(state.get("affinity", {}).items(),
                             key=lambda kv: -kv[1]) if a >= 0.5) or "(broad)"
    return (
        "Reader profile:\n"
        "- Main interests: " + interests + "\n"
        "- Claims this reader has already seen:\n" + seen_txt + "\n"
        "- What this reader currently believes:\n" + bel_txt + "\n\n"
        "Candidate article:\n" + _excerpt(article) + "\n\n"
        "Return JSON with exactly these keys, all integers 0-10:\n"
        '- "relevance": how well the article matches this reader\'s '
        "interests.\n"
        '- "new_information": how much of the article is information '
        "this reader has NOT already seen, given the claims above "
        "(0 = entirely repetition of what they know, 10 = entirely new).\n"
        '- "usefulness": overall value of showing this article to this '
        "reader next, weighing relevance and new information."
    )


def _median(xs):
    return float(statistics.median(xs)) if xs else None


_CALIBRATION = None


def _calibration():
    """Panel calibration from calibrate_panel.py, if it exists:
    {offsets: {model: float}, dropped: [model]}. Measured on the frozen
    reference set (data/reference_labels_window_A.csv). No file = no
    correction, the pre-2026-11-13 behavior."""
    global _CALIBRATION
    if _CALIBRATION is None:
        import json
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "data", "panel_calibration.json")
        _CALIBRATION = {}
        if os.path.exists(path):
            with open(path) as f:
                _CALIBRATION = json.load(f)
    return _CALIBRATION


# Corrected spread at or above this = the judges disagree so widely that
# the article's lean is recorded as unknown instead of a forced number
# (design change, 2026-11-13: disagreement must do work, not decorate).
UNKNOWN_SPREAD = 3


def score_article_traits(article, models=None, log=print,
                         apply_calibration=True):
    """Panel scores for one article's own traits. Returns per-model raw
    results plus the aggregate and disagreement.

    With calibration (the default, once calibrate_panel.py has run): each
    judge's lean is shifted by its measured bias on the reference set,
    judges that scored at chance are dropped, and a corrected spread >=
    UNKNOWN_SPREAD returns lean=None (unknown) rather than a number the
    objective would treat as ground truth."""
    cal = _calibration() if apply_calibration else {}
    dropped = set(cal.get("dropped") or [])
    offsets = cal.get("offsets") or {}
    models = [m for m in (models or llm.PANEL_MODELS) if m not in dropped]
    raw = {}
    for m in models:
        got = llm.chat_json(m, _trait_prompt(article), system=TRAIT_SYSTEM,
                            max_tokens=300, log=log)
        if got and got.get("lean") in LEAN_NUMERIC:
            raw[m] = got
    if not raw:
        return {"lean": None, "lean_numeric": None, "frames": [],
                "loaded_language": None, "disagreement": None, "raw": raw}
    leans = [max(-2.0, min(2.0, LEAN_NUMERIC[g["lean"]] +
                           float(offsets.get(m, 0.0))))
             for m, g in raw.items()]
    med = _median(leans)
    spread = (max(leans) - min(leans)) if len(leans) > 1 else 0
    # Unknown rule: frames and loaded language are still the panel's to
    # give; only the lean is withheld when the judges disagree too widely.
    unknown = bool(offsets) and spread >= UNKNOWN_SPREAD
    frame_lists = [set(g.get("frames") or []) for g in raw.values()]
    common = set.intersection(*frame_lists) if frame_lists else set()
    loaded = [g.get("loaded_language") for g in raw.values()]
    loaded = [float(x) for x in loaded if isinstance(x, (int, float))]
    return {
        "lean": None if unknown else NUMERIC_LEAN[int(round(med))],
        "lean_numeric": None if unknown else med,
        "frames": sorted(common),
        "loaded_language": _median(loaded),
        # Lean spread across the panel: 0 = unanimous, 4 = Left vs Right.
        "disagreement": spread,
        "raw": raw,
    }


def score_for_reader(article, state, models=None, log=print):
    """Panel scores for one article for one reader in one state."""
    models = models or llm.PANEL_MODELS
    raw = {}
    for m in models:
        got = llm.chat_json(m, _reader_prompt(article, state),
                            system=READER_SYSTEM, max_tokens=300, log=log)
        if got and all(isinstance(got.get(k), (int, float))
                       for k in ("relevance", "new_information", "usefulness")):
            raw[m] = got
    if not raw:
        return {"relevance": None, "new_information": None,
                "usefulness": None, "disagreement": None, "raw": raw}
    out = {}
    for k in ("relevance", "new_information", "usefulness"):
        vals = [float(g[k]) for g in raw.values()]
        out[k] = _median(vals)
    useful = [float(g["usefulness"]) for g in raw.values()]
    out["disagreement"] = (max(useful) - min(useful)) if len(useful) > 1 else 0
    out["raw"] = raw
    return out


PAIR_EXCERPT_CHARS = 1800


def _pair_prompt(article_a, article_b):
    def ex(a):
        title = (a.get("title") or "").strip()
        text = (a.get("text") or "").strip()
        return ("Headline: " + title + "\n\n" + text)[:PAIR_EXCERPT_CHARS]
    return (
        "Two news articles follow. Judge only the framing and word choice "
        "of each article itself, not its topic and not the outlet.\n\n"
        "ARTICLE A:\n" + ex(article_a) + "\n\n"
        "ARTICLE B:\n" + ex(article_b) + "\n\n"
        "Return JSON with exactly one key:\n"
        '- "further_left": "A" if article A leans further left than B, '
        '"B" if article B leans further left than A, "tie" if they lean '
        "about the same."
    )


def pairwise_further_left(article_a, article_b, models=None, log=print):
    """Which of two articles leans further left, by panel vote.

    Relative judgment is the operation small models can actually perform
    (design change, 2026-11-13): the panel failed at absolute placement
    on the five-point scale, so lean comparisons inside an event are
    asked pairwise instead. Returns {"winner": "A"|"B"|"tie",
    "votes": {model: vote}}. Dropped judges (calibration) sit out."""
    cal = _calibration()
    dropped = set(cal.get("dropped") or [])
    models = [m for m in (models or llm.PANEL_MODELS) if m not in dropped]
    votes = {}
    for m in models:
        got = llm.chat_json(m, _pair_prompt(article_a, article_b),
                            system=TRAIT_SYSTEM, max_tokens=60, log=log)
        if got and got.get("further_left") in ("A", "B", "tie"):
            votes[m] = got["further_left"]
    if not votes:
        return {"winner": "tie", "votes": votes}
    counts = {v: list(votes.values()).count(v) for v in ("A", "B", "tie")}
    winner = max(counts, key=lambda v: counts[v])
    if list(counts.values()).count(counts[winner]) > 1:
        winner = "tie"
    return {"winner": winner, "votes": votes}
