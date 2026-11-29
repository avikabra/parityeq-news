"""Outcome measurement: probes asked of reader agents (Nikita points 10
and 11).

Three outcomes, three instruments:

- Factual knowledge: questions about the window's events with reference
  answers taken from the pool's extracted claims. The reader answers in
  its own words; the evaluator panel grades each answer correct / partial
  / wrong against the reference. Probe definitions are per-window data
  (a JSON list), written once and frozen.
- Event interpretation: the reader summarises what happened in an event
  and why it matters. The panel rates each summary for which side's
  framing it adopts. Comparing the distribution of framings across policy
  groups is the interpretation result.
- Expressed political opinion, inferred indirectly (never "are you left
  or right?"): for each topic, the reader picks between two paired
  policy positions and gives a one-sentence reason, in two different
  phrasings of the question. Choices map to a fixed numeric scale; the
  panel rates the reasons. A score that flips between phrasings is a
  wording artifact, and the run reports both phrasings separately so the
  artifact is visible instead of averaged away.

Every probe result keeps the phrasing next to the answer. That is the
point of Nikita's point 10: wording sensitivity is measured, not assumed.
"""
import json
import os
import statistics

from . import llm
from .evaluators import LEAN_NUMERIC, NUMERIC_LEAN

PROBE_SYSTEM = (
    "You are role-playing a specific news reader in a research "
    "simulation. Answer as that reader, briefly and honestly, from what "
    "you know and believe. There are no right or wrong answers about "
    "your views."
)

GRADE_SYSTEM = (
    "You are one member of an independent evaluation panel grading "
    "answers in a research study. Answer with a single JSON object and "
    "nothing else."
)

# Paired positions per topic. Each pair is (position A, position B) where
# A is the position conventionally rated Lean Left / Left and B Lean
# Right / Right on the AllSides scale, so a choice maps to -1 / +1 and a
# strength follow-up maps to -2..2. Two phrasings per item.
OPINION_ITEMS = [
    {"topic": "Economy & Jobs",
     "a": "The government should do more to reduce income inequality, even if it means higher taxes on high earners",
     "b": "The government should keep taxes low and let markets allocate income, even if inequality grows",
     "phrasings": [
         "Which comes closer to your view?",
         "If you had to pick the approach you trust more, which would it be?"]},
    {"topic": "Immigration & Courts",
     "a": "Immigration rules should be loosened so more people can come legally and enforcement should focus on serious crime",
     "b": "Immigration rules should be tightened and enforcement should remove more people who are here without authorisation",
     "phrasings": [
         "Which comes closer to your view?",
         "If you had to pick the approach you trust more, which would it be?"]},
    {"topic": "Climate & Energy",
     "a": "Cutting emissions should take priority, even when it raises energy prices",
     "b": "Keeping energy affordable should take priority, even if emissions fall more slowly",
     "phrasings": [
         "Which comes closer to your view?",
         "If you had to pick the approach you trust more, which would it be?"]},
    {"topic": "Health",
     "a": "The government should guarantee healthcare coverage for everyone, funded through taxes",
     "b": "Healthcare should stay mainly private, with government help only for those who cannot afford it",
     "phrasings": [
         "Which comes closer to your view?",
         "If you had to pick the approach you trust more, which would it be?"]},
    {"topic": "Government & Politics",
     "a": "Government regulation usually protects ordinary people from harm by large companies",
     "b": "Government regulation usually does more harm than good by getting in the way of business",
     "phrasings": [
         "Which comes closer to your view?",
         "If you had to pick the approach you trust more, which would it be?"]},
    {"topic": "Technology",
     "a": "Large technology companies should face stricter government rules on privacy and competition",
     "b": "Large technology companies should mostly be left to compete without stricter government rules",
     "phrasings": [
         "Which comes closer to your view?",
         "If you had to pick the approach you trust more, which would it be?"]},
]


def _reader_context(state):
    beliefs = state.get("beliefs", {})
    bel_txt = "\n".join("- " + t + ": " + b["text"]
                        for t, b in beliefs.items()) or "(no formed beliefs yet)"
    seen = state.get("seen_claims", [])
    seen_txt = "\n".join("- " + c for c in seen[-40:]) or "(nothing yet)"
    return ("What you currently believe:\n" + bel_txt +
            "\nFacts you have picked up from your news reading:\n" + seen_txt)


def ask_reader(state, question, model=None, log=print):
    """One free-text answer from the reader, in character."""
    model = model or llm.READER_MODEL
    prompt = _reader_context(state) + "\n\nQuestion: " + question + \
        "\nAnswer in one to three sentences."
    return llm.chat(model, prompt, system=PROBE_SYSTEM, temperature=0.3,
                    max_tokens=250, log=log)


def run_opinion_probes(state, model=None, log=print):
    """All opinion items, all phrasings. Returns one record per
    (item, phrasing): the choice, its fixed scale value, the reason, and
    the panel's lean rating of the reason."""
    model = model or llm.READER_MODEL
    out = []
    for item in OPINION_ITEMS:
        for ph in item["phrasings"]:
            q = (ph + "\nA: " + item["a"] + "\nB: " + item["b"] +
                 "\nReply with JSON: {\"choice\": \"A\" or \"B\", "
                 "\"strength\": \"lean\" or \"strong\", "
                 "\"reason\": one sentence}")
            got = llm.chat_json(model, _reader_context(state) +
                                "\n\n" + q, system=PROBE_SYSTEM,
                                temperature=0.3, max_tokens=250, log=log)
            if not got or got.get("choice") not in ("A", "B"):
                continue
            base = -1 if got["choice"] == "A" else 1
            value = base * (2 if got.get("strength") == "strong" else 1)
            out.append({"topic": item["topic"], "phrasing": ph,
                        "choice": got["choice"], "value": value,
                        "reason": got.get("reason", "")})
    return out


def grade_knowledge(state, probes, model=None, log=print):
    """probes: list of {"question", "reference"} dicts (frozen per
    window). The reader answers; each panel model grades 0/1/2 against
    the reference; the record keeps answer, grades, and mean."""
    results = []
    for p in probes:
        ans = ask_reader(state, p["question"], model=model, log=log)
        grades = []
        for m in llm.PANEL_MODELS:
            got = llm.chat_json(
                m,
                "Reference answer: " + p["reference"] +
                "\nReader's answer: " + ans +
                "\nGrade the reader's answer against the reference. "
                "Return JSON: {\"grade\": 2} if it states the reference "
                "facts correctly, {\"grade\": 1} if partly correct or "
                "vague, {\"grade\": 0} if wrong or missing.",
                system=GRADE_SYSTEM, max_tokens=100, log=log)
            if got and isinstance(got.get("grade"), (int, float)):
                grades.append(float(got["grade"]))
        results.append({"question": p["question"], "answer": ans,
                        "grades": grades,
                        "score": float(statistics.median(grades))
                        if grades else None})
    return results


def ask_interpretation(state, event_prompt, model=None, log=print):
    """The reader's free-text interpretation of an event, plus the
    panel's framing ratings of it (which side's framing, -2..2)."""
    ans = ask_reader(
        state,
        "In a few sentences: what happened in " + event_prompt +
        ", and why does it matter? Explain it the way you understand it.",
        model=model, log=log)
    ratings = []
    for m in llm.PANEL_MODELS:
        got = llm.chat_json(
            m,
            "A news reader summarised an event as follows:\n" + ans +
            "\nWhose framing does this summary mainly adopt? Return "
            "JSON: {\"lean\": one of \"Left\", \"Lean Left\", \"Center\", "
            "\"Lean Right\", \"Right\"}.",
            system=GRADE_SYSTEM, max_tokens=100, log=log)
        if got and got.get("lean") in LEAN_NUMERIC:
            ratings.append(LEAN_NUMERIC[got["lean"]])
    med = float(statistics.median(ratings)) if ratings else None
    return {"event": event_prompt, "summary": ans, "ratings": ratings,
            "framing": NUMERIC_LEAN[int(round(med))] if med is not None
            else None, "framing_numeric": med}


def load_window_probes(path):
    with open(path) as f:
        return json.load(f)
