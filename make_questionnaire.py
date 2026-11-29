#!/usr/bin/env python3
"""Generate the questionnaire for one event and save it as JSON.

Usage: python make_questionnaire.py --event-id E4 --window A \
           --out docs/questionnaire_E4.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_simulation
from parityeq import questionnaire


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="A")
    ap.add_argument("--event-id", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    pools, _ends = run_simulation.load_pools(args.window, root, 60,
                                             args.event_id)
    seen, articles = set(), []
    for pool in pools:
        for a in pool:
            if a["url"] not in seen:
                seen.add(a["url"])
                articles.append(a)
    print("event articles:", len(articles))
    qs = questionnaire.generate_questionnaire(articles)
    if qs is None:
        sys.exit("questionnaire generation failed")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(qs, f, indent=1, ensure_ascii=False)
    print("wrote", args.out)
    for q in qs:
        print(("contested " if q["contested"] else "other     ")
              + q["question"])


if __name__ == "__main__":
    main()
