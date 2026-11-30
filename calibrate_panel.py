"""Calibrate the panel and grade every lean instrument on the frozen
article-level reference set (design changes, 2026-11-13).

Why this exists: the panel failed validation twice against OUTLET labels
(7.5%, then 12.5%, vs the classifier's 52% on the same labels). That test
graded a different quantity than the panel measures and than the project
needs. The reference set (data/reference_labels_window_A.csv, see its
README) labels articles themselves. This script grades, on that one set:

- the hybrid lean the simulation now uses (outlet rating, else TF-IDF),
- the outlet rating alone, where one exists,
- the panel raw (anchored prompt, full text),
- the panel after calibration: per-judge bias offsets measured here,
  judges at chance dropped, wide-spread articles marked unknown,
- the majority-label baseline (predict the commonest label throughout).

It also tests pairwise lean comparison, the panel's remaining lean job.

Writes data/panel_calibration.json (consumed by evaluators.py) and
results/reference_validation_window_A.csv (the lean-accuracy figures
the report cites).

Usage: python calibrate_panel.py [--pairs 40]
"""
import argparse
import csv
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parityeq.collect import short_hash
from parityeq.evaluators import (LEAN_NUMERIC, NUMERIC_LEAN,
                                 pairwise_further_left, score_article_traits)

CHANCE = 0.20  # exact-match chance on a five-point scale
UNKNOWN_SPREAD = 3


def load_reference(root, window):
    key = {}
    with open(os.path.join(root, "data", "reference_sample_key.csv"),
              newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key[r["id"]] = r
    refs = {}
    with open(os.path.join(root, "data",
                           "reference_labels_window_" + window + ".csv"),
              newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            refs[r["id"]] = r["reference_lean"]
    text_dir = os.path.join(root, "data", "db", "window_" + window, "text")
    arts = {}
    for rid, row in key.items():
        tp = os.path.join(text_dir, short_hash(row["url"]) + ".json")
        with open(tp, encoding="utf-8") as tf:
            art = json.load(tf)
        arts[rid] = {"title": art.get("title") or "",
                     "text": art.get("text") or ""}
    return key, refs, arts


def grade(name, pairs):
    """pairs: list of (reference_label, predicted_label)."""
    pairs = [(r, p) for r, p in pairs if p]
    if not pairs:
        print("  %-18s n=0" % name)
        return
    exact = sum(1 for r, p in pairs if r == p) / len(pairs)
    within = sum(1 for r, p in pairs
                 if abs(LEAN_NUMERIC[r] - LEAN_NUMERIC[p]) <= 1) / len(pairs)
    print("  %-18s exact %.3f  within-one %.3f  (n=%d)"
          % (name, exact, within, len(pairs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="A")
    ap.add_argument("--pairs", type=int, default=40)
    args = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    key, refs, arts = load_reference(root, args.window)
    ids = sorted(refs)
    print("reference articles:", len(ids))

    raw_panel = {}   # id -> {model: lean label}
    for i, rid in enumerate(ids, 1):
        try:
            got = score_article_traits(arts[rid], log=lambda *a: None,
                                       apply_calibration=False)
            raw_panel[rid] = {m: g["lean"] for m, g in got["raw"].items()}
        except Exception as exc:  # one dead runner must not kill the run
            raw_panel[rid] = {}
            print("  scoring failed for", rid, ":", exc, flush=True)
        print(i, "/", len(ids), rid, refs[rid], "->", raw_panel[rid],
              flush=True)

    models = sorted({m for v in raw_panel.values() for m in v})
    offsets, dropped = {}, []
    for m in models:
        errs = [LEAN_NUMERIC[refs[rid]] - LEAN_NUMERIC[v[m]]
                for rid, v in raw_panel.items() if m in v]
        hits = sum(1 for rid, v in raw_panel.items()
                   if m in v and v[m] == refs[rid])
        n = sum(1 for v in raw_panel.values() if m in v)
        offsets[m] = round(statistics.mean(errs), 3) if errs else 0.0
        acc = hits / max(1, n)
        print("  judge %-14s exact %.3f  bias offset %+.3f  (n=%d)"
              % (m, acc, offsets[m], n))
        if acc <= CHANCE:
            dropped.append(m)
    print("  dropped judges (at chance):", dropped or "none")

    def panel_raw(rid):
        vals = [LEAN_NUMERIC[v] for v in raw_panel[rid].values()]
        return NUMERIC_LEAN[int(round(statistics.median(vals)))] if vals \
            else ""

    def panel_corrected(rid):
        vals = [max(-2.0, min(2.0, LEAN_NUMERIC[v] + offsets[m]))
                for m, v in raw_panel[rid].items() if m not in dropped]
        if not vals:
            return ""
        if len(vals) > 1 and (max(vals) - min(vals)) >= UNKNOWN_SPREAD:
            return ""  # unknown: judges disagree too widely
        return NUMERIC_LEAN[int(round(statistics.median(vals)))]

    print("\ngrades on the reference set:")
    grade("majority baseline",
          [(refs[r], "Center") for r in ids])
    grade("hybrid (lean_article)",
          [(refs[r], key[r]["lean_article"]) for r in ids])
    grade("outlet rating only",
          [(refs[r], key[r]["outlet_lean"]) for r in ids
           if key[r]["outlet_lean"] in LEAN_NUMERIC])
    grade("panel raw", [(refs[r], panel_raw(r)) for r in ids])
    grade("panel corrected",
          [(refs[r], panel_corrected(r)) for r in ids])
    scored = sum(1 for r in ids if panel_corrected(r))
    print("  panel corrected coverage: %d/%d articles scored, %d unknown"
          % (scored, len(ids), len(ids) - scored))

    cal_path = os.path.join(root, "data", "panel_calibration.json")
    with open(cal_path, "w") as f:
        json.dump({"offsets": offsets, "dropped": dropped,
                   "note": "Measured on data/reference_labels_window_A.csv "
                           "by calibrate_panel.py, 2026-11-13."}, f, indent=1)
    print("wrote", cal_path)

    out_path = os.path.join(root, "results",
                            "reference_validation_window_" + args.window
                            + ".csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "reference", "hybrid",
                                          "outlet", "panel_raw",
                                          "panel_corrected"])
        w.writeheader()
        for rid in ids:
            w.writerow({"id": rid, "reference": refs[rid],
                        "hybrid": key[rid]["lean_article"],
                        "outlet": key[rid]["outlet_lean"],
                        "panel_raw": panel_raw(rid),
                        "panel_corrected": panel_corrected(rid)})
    print("wrote", out_path)

    # Pairwise: can the panel at least say which of two articles leans
    # further left? Pairs drawn from the reference set, labels differing.
    rng = random.Random(4640)
    all_pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]
                 if refs[a] != refs[b]]
    rng.shuffle(all_pairs)
    chosen = all_pairs[:args.pairs]
    print("\npairwise test on", len(chosen), "pairs:")
    by_dist = {}
    for i, (a, b) in enumerate(chosen, 1):
        try:
            res = pairwise_further_left(arts[a], arts[b],
                                        log=lambda *x: None)
        except Exception as exc:
            print("  pairwise failed:", exc, flush=True)
            res = {"winner": "tie", "votes": {}}
        left_is_a = LEAN_NUMERIC[refs[a]] < LEAN_NUMERIC[refs[b]]
        correct = (res["winner"] == "A") == left_is_a \
            if res["winner"] in ("A", "B") else False
        dist = abs(LEAN_NUMERIC[refs[a]] - LEAN_NUMERIC[refs[b]])
        d = by_dist.setdefault(dist, [0, 0])
        d[0] += int(correct)
        d[1] += 1
        print(i, "/", len(chosen), a, refs[a], "vs", b, refs[b],
              "->", res["winner"], "correct" if correct else "WRONG",
              flush=True)
    for dist in sorted(by_dist):
        c, n = by_dist[dist]
        print("  label distance %d: %.3f (%d/%d)" % (dist, c / n, c, n))
    tc = sum(c for c, _ in by_dist.values())
    tn = sum(n for _, n in by_dist.values())
    if tn:
        print("  pairwise overall: %.3f (%d/%d)" % (tc / tn, tc, tn))


if __name__ == "__main__":
    main()
