"""Run the flow in docs/flow-diagram.png for one event.

Usage:
  python run_flow.py --window A --event-id <event> [--questionnaire q.json]

Output: results/flow/<window>_<event>.md (the result for the paper) and
.csv (one row per evaluation person).
"""
import argparse
import csv
import json
import os

import numpy as np

import config_digest as C
from parityeq import flow, pools, questionnaire


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="A")
    ap.add_argument("--event-id", required=True)
    ap.add_argument("--questionnaire", default=None,
                    help="JSON questionnaire; generated from the event if omitted")
    args = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))

    # Stage 1: the event's articles and the two groups of made-up people.
    articles = pools.load_event(args.window, root, args.event_id)
    if args.questionnaire:
        with open(args.questionnaire) as f:
            questions = json.load(f)
    else:
        questions = questionnaire.generate_questionnaire(articles)
    if not questions:
        raise SystemExit("questionnaire generation failed; pass --questionnaire")
    people = flow.make_people(C.DEMOGRAPHIC_SIZE + C.EVALUATION_SIZE,
                              np.random.default_rng(C.SEED))
    demo, demo_pre = flow.answer_before(people[:C.DEMOGRAPHIC_SIZE], questions,
                                        C.DEMOGRAPHIC_MODEL)
    evals, eval_pre = flow.answer_before(people[C.DEMOGRAPHIC_SIZE:], questions,
                                         C.EVALUATION_MODEL)
    # Each person's excess-shift reference; people with no reference leave their group.
    pool, claims_by_art = flow.article_pool(articles)
    demo_ref = flow.reference(demo, articles, claims_by_art, questions, C.DEMOGRAPHIC_MODEL)
    demo, demo_ref = [p for p, r in zip(demo, demo_ref) if r], [r for r in demo_ref if r]
    eval_ref = flow.reference(evals, articles, claims_by_art, questions, C.EVALUATION_MODEL)
    keep = [i for i, r in enumerate(eval_ref) if r]
    evals, eval_pre, eval_ref = ([xs[i] for i in keep] for xs in (evals, eval_pre, eval_ref))
    print("articles %d, demographic %d, evaluation %d"
          % (len(articles), len(demo), len(evals)))

    # Stages 2-5: the first digest uses the total score, the second the article score only.
    first, first_total = flow.choose(articles, pool, claims_by_art, demo, demo_ref, questions)
    second, _ = flow.choose(articles, pool, claims_by_art)

    # Stage 6: the evaluation group reads both digests.
    und = flow.undecided(eval_pre, questions)
    rows, summary = [], {}
    for name, digest in (("first", first), ("second", second)):
        feed = [(articles[i], claims_by_art.get(i, [])) for i in digest]
        after = flow.read_and_answer(evals, feed, questions, C.EVALUATION_MODEL)
        excess, moves = flow.shift(eval_ref, after, questions), flow.shift(eval_pre, after, questions)
        rows.append((excess, moves))
        summary[name] = {"article_score": flow.article_score(pool, np.array(digest))}
        for key, xs in (("excess", excess), ("move", moves)):
            summary[name][key + "_everyone"] = flow.mean(xs)
            summary[name][key + "_undecided"] = flow.mean([x for x, u in zip(xs, und) if u])

    out_dir = os.path.join(root, "results", "flow")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, "%s_%s" % (args.window, args.event_id))
    with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["person", "persona", "undecided", "excess_first", "excess_second",
                    "move_first", "move_second"])
        for p, u, ef, es, mf, ms in zip(evals, und, rows[0][0], rows[1][0], rows[0][1], rows[1][1]):
            w.writerow([p["name"], p["persona"].strip(), u, ef, es, mf, ms])

    def fmt(x):
        return "n/a" if x is None else "%.3f" % x

    lines = ["# Flow results: window %s, event %s" % (args.window, args.event_id), "",
             "%d articles; demographic group %d (%s); evaluation group %d (%s), "
             "%d undecided. First digest total score %.3f."
             % (len(articles), len(demo), C.DEMOGRAPHIC_MODEL, len(evals),
                C.EVALUATION_MODEL, sum(und), first_total), "",
             "| Digest | Article score | Excess shift, everyone | Excess shift, undecided "
             "| Movement, everyone | Movement, undecided |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, s in summary.items():
        lines.append("| %s | %.3f | %s | %s | %s | %s |" % (
            name, s["article_score"], fmt(s["excess_everyone"]), fmt(s["excess_undecided"]),
            fmt(s["move_everyone"]), fmt(s["move_undecided"])))
    for key, label in (("excess", "excess shift"), ("move", "movement")):
        a, b = summary["first"][key + "_undecided"], summary["second"][key + "_undecided"]
        if a is not None and b is not None:
            lines += ["", "Undecided people's %s, first digest minus second: %+.3f on a "
                      "0-1 scale (negative means the first moved them less)." % (label, a - b)]
    for name, digest in (("First", first), ("Second", second)):
        lines += ["", "## %s digest" % name, ""]
        lines += ["%d. %s" % (r, articles[i]["title"]) for r, i in enumerate(digest, 1)]
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", base + ".md")


if __name__ == "__main__":
    main()
