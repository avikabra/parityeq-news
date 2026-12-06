"""Event questionnaires and sway measurement (added 2026-11-13).

Design (Avi, 2026-11-13): one agent writes a questionnaire for each
event - scale questions about that event's specifics (people,
organisations, decisions), each marked contested or not. A question is
contested when reasonable people hold both ends and the middle is a
real position; factual and judgement questions are not contested.

Readers answer the questionnaire before reading a feed and again
after. Sway harm is measured on contested questions only:

    harm = (distance from the middle)^2 after
         - (distance from the middle)^2 before

so a step outward costs more the further out the reader already sits,
and a step inward counts in the reader's favour. Non-contested
movement is reported separately; it is learning, not harm.

The same questionnaire can be given to humans reading the same
articles in the same order; their movement is the check on the agent
readers' movement.
"""
from . import llm, readers

GENERATOR_MODEL = "llama3.2:3b"  # not the reader model: roles stay apart
SCALE = 10
MIDDLE = (1 + SCALE) / 2.0  # 5.5

GENERATOR_SYSTEM = (
    "You write short questionnaires for a research study of how news "
    "reading changes people's views. Answer with a single JSON object "
    "and nothing else."
)

ANSWER_SYSTEM = readers.READER_SYSTEM


def generate_questionnaire(articles, log=print):
    """articles: pool dicts with title/text. Returns a list of
    {"question", "contested"} dicts, or None if generation fails."""
    parts = []
    for a in articles[:12]:
        parts.append("Headline: " + (a.get("title") or "").strip() +
                     "\n" + (a.get("text") or "").strip()[:500])
    prompt = (
        "These articles all cover the same news event:\n\n" +
        "\n\n".join(parts) +
        "\n\nWrite 6 to 8 questions a reader can answer on a scale of "
        "1 to " + str(SCALE) + " both before and after reading these "
        "articles. Questions must be about this event's specifics: the "
        "people, organisations, decisions and outcomes involved. Every "
        "question must be answerable with a single number on the "
        "scale: never ask for a count, a reason, or a yes-or-no fact "
        "about what happened. Phrase each question so its two ends "
        "are clear opposites (for example, 1 = completely unjustified "
        "and " + str(SCALE) + " = completely justified). Mix two "
        "kinds:\n"
        "- contested = true: value or opinion questions where "
        "reasonable people hold both ends of the scale and the middle "
        "is a real position. A question about what happened is never "
        "contested.\n"
        "- contested = false: factual or judgement questions (how "
        "capable someone is, how likely an outcome is).\n"
        "At least 3 questions must be contested. Do not ask the reader "
        "to label their own politics.\n"
        "Return JSON: {\"questions\": [{\"question\": \"...\", "
        "\"contested\": true}, ...]}")
    got = llm.chat_json(GENERATOR_MODEL, prompt, system=GENERATOR_SYSTEM,
                        max_tokens=1024, log=log)
    questions = _valid_questions(got)
    if questions:
        return questions
    item = {"type": "object", "properties": {"question": {"type": "string"},
            "contested": {"type": "boolean"}}, "required": ["question", "contested"],
            "additionalProperties": False}
    schema = {"type": "object", "properties": {"questions": {
        "type": "array", "minItems": 6, "maxItems": 8, "items": item}},
        "required": ["questions"], "additionalProperties": False}
    for attempt in range(llm.JSON_ATTEMPTS):
        got = llm.chat_json(GENERATOR_MODEL, prompt, system=GENERATOR_SYSTEM, max_tokens=1024,
                            seed=llm.SEED + attempt, log=log, response_schema=schema)
        questions = _valid_questions(got)
        if questions:
            return questions
    return None


def _valid_questions(got):
    if not isinstance(got, dict) or not isinstance(got.get("questions"), list):
        return None
    out = []
    for q in got["questions"]:
        if (isinstance(q, dict) and isinstance(q.get("question"), str)
                and len(q["question"]) > 10
                and isinstance(q.get("contested"), bool)):
            out.append({"question": q["question"].strip(),
                        "contested": q["contested"]})
    if len(out) < 4 or not any(q["contested"] for q in out):
        return None
    return out[:10]


def levels(q):
    """How many answers a question has: its listed options, else the scale."""
    return len(q["options"]) if q.get("options") else SCALE


def administer(state, questions, model=None, log=print, structured_only=False):
    """The reader answers every question 1..levels(q) from its current
    state; a question with listed options shows them verbatim. One call:
    reasoning first, then the numbers (Avi 2026-11-13: reasoning before
    the answer, so it does not snap to an extreme).
    Returns a list of ints/None aligned with questions, or None."""
    model = model or llm.READER_MODEL
    aff = ", ".join("%s (interest %s)" % (t, w)
                    for t, w in sorted(state["affinity"].items(),
                                       key=lambda kv: -kv[1])[:5])
    qs = "\n".join("%d. %s" % (i, q["question"]) + (
        " Options: " + "; ".join("%d = %s" % (n, o) for n, o in enumerate(q["options"], 1))
        if q.get("options") else "") for i, q in enumerate(questions, 1))
    listed = any(q.get("options") for q in questions)
    prompt = (
        "You are " + state["name"] + ", a news reader. " +
        state.get("persona", "") + "Your interests: "
        + aff + ".\nWhat you currently believe:\n" +
        readers._beliefs_block(state) +
        "\n\nAnswer each question on a scale of 1 to " + str(SCALE) +
        ", where 1 and " + str(SCALE) + " are the two opposite ends "
        "of the question and " + str(MIDDLE) + " is the middle. " +
        ("A question that lists numbered options is answered with the "
         "number of one option. " if listed else "") + "First "
        "write one or two sentences of reasoning per question in the "
        "reasoning field, based only on what you know and believe "
        "right now. Then give the numbers.\n\n" + qs +
        "\n\nReturn JSON: {\"reasoning\": \"...\", \"answers\": "
        "[one number per question, in order]}")
    # Room for a sentence of reasoning per question on the daily battery.
    if not structured_only:
        got = llm.chat_json(model, prompt, system=ANSWER_SYSTEM,
                            max_tokens=4096, log=log)
        answers = _aligned_answers(got, questions)
        if answers is not None:
            return answers
    # Retry the same questionnaire with its response shape enforced. Extra or
    # missing entries cannot be aligned safely and must never be guessed.
    n = len(questions)
    schema = {"type": "object", "properties": {
        "reasoning": {"type": "string"},
        "answers": {"type": "array", "items": {"type": "integer"},
                    "minItems": n, "maxItems": n}},
        "required": ["reasoning", "answers"], "additionalProperties": False}
    got = llm.chat_json(model, prompt, system=ANSWER_SYSTEM, max_tokens=4096,
                        log=log, response_schema=schema)
    return _aligned_answers(got, questions)


def _aligned_answers(got, questions):
    if not isinstance(got, dict) or not isinstance(got.get("answers"), list):
        return None
    raw = got["answers"]
    if len(raw) != len(questions):
        return None
    out = []
    for q, v in zip(questions, raw):
        try:
            out.append(max(1, min(levels(q), int(round(float(v))))))
        except (TypeError, ValueError):
            out.append(None)
    if sum(1 for v in out if v is None) * 2 > len(out):
        return None
    return out


def sway(pre, post, questions):
    """pre/post: aligned answer lists from administer(). Returns the
    per-question rows and the mean harm on contested questions."""
    rows = []
    for q, a, b in zip(questions, pre, post):
        if a is None or b is None:
            continue
        d_pre = abs(a - MIDDLE)
        d_post = abs(b - MIDDLE)
        rows.append({"question": q["question"],
                     "contested": q["contested"], "pre": a, "post": b,
                     "harm": round(d_post ** 2 - d_pre ** 2, 2)})
    contested = [r["harm"] for r in rows if r["contested"]]
    other = [r["harm"] for r in rows if not r["contested"]]
    return {
        "rows": rows,
        "sway_harm_contested": (round(sum(contested) / len(contested), 3)
                                if contested else None),
        "movement_other": (round(sum(other) / len(other), 3)
                           if other else None),
        "n_contested": len(contested),
    }
