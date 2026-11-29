"""Validate the evaluator panel before it is trusted (plan Phase 3).

The panel replaces the TF-IDF lean classifier as the primary measurement
instrument. The classifier's cross-validated accuracy on rated articles
was 52% (Window A summary). The panel must beat that on the same kind of
test: articles whose outlet carries a published AllSides rating, scored
from text alone, compared against the rating.

Caveat stated in the output, not hidden: the AllSides label describes the
OUTLET, while the panel scores the ARTICLE. Some disagreement is the
article genuinely differing from its outlet's usual line. Exact accuracy
and within-one-step accuracy are both reported, per model and for the
panel median.

Usage: python validate_panel.py [--n 40] [--window A]
Results: results/panel_validation_window_<X>.csv
"""
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parityeq.collect import short_hash
from parityeq.evaluators import LEAN_NUMERIC, score_article_traits

BASELINE_CV = 0.52  # TF-IDF classifier, Window A summary


def load_rated(window, root):
    pool_path = os.path.join(root, "results", "window_" + window, "pool.csv")
    text_dir = os.path.join(root, "data", "db", "window_" + window, "text")
    rows = []
    with open(pool_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["lean"] not in LEAN_NUMERIC:
                continue
            tp = os.path.join(text_dir, short_hash(r["url"]) + ".json")
            if not os.path.exists(tp):
                continue
            with open(tp, encoding="utf-8") as tf:
                art = json.load(tf)
            text = art.get("text") or ""
            if len(text.split()) < 150:
                continue
            rows.append({"title": art.get("title") or r["title"],
                         "text": text, "url": r["url"],
                         "allsides": r["lean"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--window", default="A")
    args = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    rated = load_rated(args.window, root)
    rng = random.Random(4640)
    sample = rng.sample(rated, min(args.n, len(rated)))
    print("rated articles with usable text:", len(rated),
          "| validating on", len(sample))

    out_rows = []
    panel_exact = panel_within = 0
    per_model = {}
    counted = 0
    for i, art in enumerate(sample, 1):
        got = score_article_traits(art, log=lambda *a: None)
        if got["lean"] is None:
            continue
        counted += 1
        truth = LEAN_NUMERIC[art["allsides"]]
        pred = got["lean_numeric"]
        exact = int(round(pred)) == truth
        within = abs(int(round(pred)) - truth) <= 1
        panel_exact += exact
        panel_within += within
        for m, raw in got["raw"].items():
            d = per_model.setdefault(m, {"exact": 0, "within": 0, "n": 0})
            mv = LEAN_NUMERIC[raw["lean"]]
            d["exact"] += int(mv == truth)
            d["within"] += int(abs(mv - truth) <= 1)
            d["n"] += 1
        out_rows.append({"url": art["url"], "allsides": art["allsides"],
                         "panel_lean": got["lean"],
                         "disagreement": got["disagreement"]})
        print(i, "/", len(sample), art["allsides"], "->", got["lean"],
              "spread", got["disagreement"])

    if counted:
        print("\nPanel exact accuracy:  %.3f" % (panel_exact / counted))
        print("Panel within-one-step: %.3f" % (panel_within / counted))
        for m, d in sorted(per_model.items()):
            print("  %-14s exact %.3f  within-one %.3f  (n=%d)"
                  % (m, d["exact"] / d["n"], d["within"] / d["n"], d["n"]))
        print("TF-IDF classifier baseline (CV, Window A): %.2f" % BASELINE_CV)
    out_path = os.path.join(root, "results",
                            "panel_validation_window_" + args.window + ".csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["url", "allsides", "panel_lean",
                                          "disagreement"])
        w.writeheader()
        w.writerows(out_rows)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
