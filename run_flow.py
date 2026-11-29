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
from parityeq import flow, questionnaire
from run_simulation import load_pools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="A")
    ap.add_argument("--event-id", required=True)
    ap.add_argument("--questionnaire", default=None,
                    help="JSON questionnaire; generated from the event if omitted")
    args = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))

    # Stage 1: the event's articles and the two groups of made-up people.
    articles = load_pools(args.window, root, None, args.event_id)[0][0]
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
    print("articles %d, demographic %d, evaluation %d"
          % (len(articles), len(demo), len(evals)))

    # Stages 2-5: the first digest uses the total score, the second the article score only.
    pool, claims_by_art = flow.article_pool(articles)
    first, first_total = flow.choose(articles, pool, claims_by_art, demo, demo_pre, questions)
    second, _ = flow.choose(articles, pool, claims_by_art)

    # Stage 6: the evaluation group reads both digests.
    und = flow.undecided(eval_pre, questions)
    rows, summary = [], {}
    for name, digest in (("first", first), ("second", second)):
        feed = [(articles[i], claims_by_art.get(i, [])) for i in digest]
        moves = flow.movement(evals, eval_pre, feed, questions, C.EVALUATION_MODEL)
        rows.append(moves)
        summary[name] = {
            "article_score": flow.article_score(pool, np.array(digest)),
            "everyone": flow.mean(moves),
            "undecided": flow.mean([m for m, u in zip(moves, und) if u]),
        }

    out_dir = os.path.join(root, "results", "flow")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, "%s_%s" % (args.window, args.event_id))
    with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["person", "persona", "undecided", "move_first", "move_second"])
        for p, u, a, b in zip(evals, und, *rows):
            w.writerow([p["name"], p["persona"].strip(), u, a, b])

    def fmt(x):
        return "n/a" if x is None else "%.3f" % x

    lines = ["# Flow results: window %s, event %s" % (args.window, args.event_id), "",
             "%d articles; demographic group %d (%s); evaluation group %d (%s), "
             "%d undecided. First digest total score %.3f."
             % (len(articles), len(demo), C.DEMOGRAPHIC_MODEL, len(evals),
                C.EVALUATION_MODEL, sum(und), first_total), "",
             "| Digest | Article score | Mean movement, everyone | Mean movement, undecided |",
             "| --- | --- | --- | --- |"]
    for name, s in summary.items():
        lines.append("| %s | %.3f | %s | %s |" % (name, s["article_score"],
                                                 fmt(s["everyone"]), fmt(s["undecided"])))
    a, b = summary["first"]["undecided"], summary["second"]["undecided"]
    if a is not None and b is not None:
        lines += ["", "Undecided people's movement, first digest minus second: %+.3f "
                  "on a 0-1 scale (negative means the first moved them less)." % (a - b)]
    for name, digest in (("First", first), ("Second", second)):
        lines += ["", "## %s digest" % name, ""]
        lines += ["%d. %s" % (r, articles[i]["title"]) for r, i in enumerate(digest, 1)]
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", base + ".md")


if __name__ == "__main__":
    main()
