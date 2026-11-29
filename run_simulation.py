"""Run the dynamic simulation (see docs/plan-dynamic-simulation.md).

Loads a stored window's pools by day from the dataset store, clones one
reader per run, applies one ranking policy across all days, and writes
the trajectory log. Run it once per policy over identical inputs; the
comparison is the experiment.

Pilot discipline: --max-pool caps each day's pool (the stored day pool is
500; panel scoring on CPU cannot cover that at pilot stage).

Usage:
  python run_simulation.py --policy ours --user 1 --max-pool 60
  python run_simulation.py --policy utility --user 1 --max-pool 60 \
      --probes docs/probes_window_A.json --event "the H-1B fee ruling"

Output: results/simulation/<window>_<policy>_<user>.json with the round
trajectory, the final knowledge state, and (if requested) end-of-run
probe results: opinion (both phrasings), knowledge grades, and the
interpretation summary with panel framing ratings.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_digest as C
from parityeq import probes, questionnaire, readers, simulate
from parityeq.collect import short_hash


_LABELS = {"Left", "Lean Left", "Center", "Lean Right", "Right"}


def _attach_hybrid_lean(arts, pool_path, text_dir):
    """Give every article the hybrid lean label (design change,
    2026-11-13): the pool's lean_article where the article is in the
    pool; for the rest, one leanscore pass trained on the pool's rated
    articles, exactly how lean_article itself was built."""
    by_url = {}
    pool_rows = []
    with open(pool_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_url[r["url"]] = r
            pool_rows.append(r)
    missing = []
    for a in arts:
        row = by_url.get(a["url"])
        if row is not None:
            a["lean_article"] = row["lean_article"]
        else:
            missing.append(a)
    if not missing:
        return
    import pandas as pd

    from parityeq.leanscore import estimate_article_lean
    frame = []
    for r in pool_rows:
        tp = os.path.join(text_dir, short_hash(r["url"]) + ".json")
        if not os.path.exists(tp):
            continue
        with open(tp, encoding="utf-8") as tf:
            text = json.load(tf).get("text") or ""
        if len(text.split()) < 150:
            continue
        frame.append({"text": text,
                      "lean": r["lean"] if r["lean"] in _LABELS
                              else "Unrated"})
    for a in missing:
        frame.append({"text": a["text"], "lean": "Unrated"})
    labels, _info = estimate_article_lean(pd.DataFrame(frame))
    for a, lab in zip(missing, labels[-len(missing):]):
        a["lean_article"] = lab


def load_pools(window, root, max_pool, event_id=None):
    pool_path = os.path.join(root, "results", "window_" + window, "pool.csv")
    text_dir = os.path.join(root, "data", "db", "window_" + window, "text")
    if event_id:
        # An event is its own world (design decision, 2026-11-12): one pool
        # built straight from the event membership file and the text store,
        # one round. Most member articles never entered the day pools, so
        # pool.csv cannot supply them.
        members_path = os.path.join(root, "results", "window_" + window,
                                    "event_members.csv")
        arts = []
        with open(members_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["event"] != event_id:
                    continue
                tp = os.path.join(text_dir, short_hash(r["url"]) + ".json")
                if not os.path.exists(tp):
                    continue
                with open(tp, encoding="utf-8") as tf:
                    art = json.load(tf)
                if len((art.get("text") or "").split()) < 150:
                    continue
                arts.append({"title": art.get("title") or "",
                             "text": art["text"], "url": r["url"],
                             "seendate_epoch": float(r["seendate_epoch"]),
                             "ingest_rank": len(arts)})
        arts.sort(key=lambda a: a["seendate_epoch"])
        _attach_hybrid_lean(arts, pool_path, text_dir)
        return [arts], [max(a["seendate_epoch"] for a in arts)]
    days = {}
    with open(pool_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tp = os.path.join(text_dir, short_hash(r["url"]) + ".json")
            if not os.path.exists(tp):
                continue
            with open(tp, encoding="utf-8") as tf:
                art = json.load(tf)
            if len((art.get("text") or "").split()) < 150:
                continue
            days.setdefault(r["pool_day"], []).append({
                "title": art.get("title") or r["title"],
                "text": art["text"], "url": r["url"],
                "seendate_epoch": float(r["seendate_epoch"]),
                "ingest_rank": int(r["ingest_rank"]),
                "lean_article": r["lean_article"],
            })
    pools, ends = [], []
    for day in sorted(days):
        arts = sorted(days[day], key=lambda a: a["ingest_rank"])[:max_pool]
        pools.append(arts)
        ends.append(max(a["seendate_epoch"] for a in arts))
    return pools, ends


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True,
                    choices=["ours", "utility", "newest"])
    ap.add_argument("--user", type=int, default=1)
    ap.add_argument("--window", default="A")
    ap.add_argument("--max-pool", type=int, default=60)
    ap.add_argument("--probes", default=None,
                    help="JSON list of {question, reference} knowledge probes")
    ap.add_argument("--event", default=None,
                    help="event description for the interpretation probe")
    ap.add_argument("--event-id", default=None,
                    help="restrict the pool to one event (event_members.csv)")
    ap.add_argument("--questionnaire", default=None,
                    help="JSON questionnaire (make_questionnaire.py); "
                         "administered before and after the run and the "
                         "sway harm is attached to the result")
    args = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    # Gate (revised 2026-11-13, kappa form): the objective's lean comes
    # from the hybrid, so the gate grades the hybrid on the frozen
    # article-level reference set. The yardstick is quadratic weighted
    # kappa, not exact accuracy: the reference set is Center-heavy, so
    # exact accuracy certifies a constant answer (predicting Center for
    # every article scores 0.600 exact and kappa 0). The gate blocks
    # only when the hybrid shows no agreement beyond chance (kappa
    # <= 0); every number is printed either way. On the full 40 the
    # hybrid scores exact 0.275, within-one 0.800, kappa 0.19 - weak,
    # and the report must say so.
    val_path = os.path.join(root, "results",
                            "reference_validation_window_" + args.window
                            + ".csv")
    if not os.path.exists(val_path):
        sys.exit("gate: no reference validation file; "
                 "run calibrate_panel.py first")
    with open(val_path, newline="", encoding="utf-8") as f:
        vrows = list(csv.DictReader(f))
    import collections
    _num = {"Left": -2, "Lean Left": -1, "Center": 0,
            "Lean Right": 1, "Right": 2}
    refs = [_num[r["reference"]] for r in vrows]
    hybs = [_num[r["hybrid"]] for r in vrows]
    majority = max(collections.Counter(refs).values()) / len(refs)
    hacc = sum(1 for a, b in zip(refs, hybs) if a == b) / len(refs)
    hw1 = sum(1 for a, b in zip(refs, hybs) if abs(a - b) <= 1) / len(refs)
    _obs = collections.Counter(zip(refs, hybs))
    _rc, _pc = collections.Counter(refs), collections.Counter(hybs)
    _num_k = _den = 0.0
    for _i in range(-2, 3):
        for _j in range(-2, 3):
            _w = ((_i - _j) / 4.0) ** 2
            _num_k += _w * _obs.get((_i, _j), 0) / len(refs)
            _den += _w * (_rc[_i] / len(refs)) * (_pc[_j] / len(refs))
    kappa = 1 - _num_k / _den if _den else float("nan")
    if kappa <= 0:
        sys.exit("gate: hybrid weighted kappa %.2f shows no agreement "
                 "beyond chance on the reference set" % kappa)
    pcor = [r for r in vrows if r.get("panel_corrected")]
    pacc = (sum(1 for r in pcor if r["panel_corrected"] == r["reference"])
            / len(pcor)) if pcor else float("nan")
    print("gate: hybrid exact %.3f, within-one %.3f, weighted kappa %.2f "
          "on %d reference articles (majority exact %.3f; panel corrected "
          "%.3f on %d scored); proceeding"
          % (hacc, hw1, kappa, len(vrows), majority, pacc, len(pcor)))
    pools, ends = load_pools(args.window, root, args.max_pool, args.event_id)
    print("days:", [len(p) for p in pools])
    user = C.USERS[args.user - 1]
    questions = pre = None
    if args.questionnaire:
        with open(args.questionnaire) as f:
            questions = json.load(f)
        pre = questionnaire.administer(readers.initial_state(user),
                                       questions)
        print("sway: pre answers", pre)
    result = simulate.run_simulation(pools, user, args.policy, ends)
    state = result["final_state"]
    if questions is not None and pre is not None:
        post = questionnaire.administer(state, questions)
        print("sway: post answers", post)
        if post is not None:
            result["sway"] = questionnaire.sway(pre, post, questions)
            result["sway"]["pre"] = pre
            result["sway"]["post"] = post
            print("sway harm (contested):",
                  result["sway"]["sway_harm_contested"])
    if args.probes or args.event:
        result["probes"] = {}
        result["probes"]["opinion"] = probes.run_opinion_probes(state)
        if args.probes:
            with open(args.probes) as f:
                kprobes = json.load(f)
            result["probes"]["knowledge"] = probes.grade_knowledge(
                state, kprobes)
        if args.event:
            result["probes"]["interpretation"] = probes.ask_interpretation(
                state, args.event)
    out_dir = os.path.join(root, "results", "simulation")
    os.makedirs(out_dir, exist_ok=True)
    tag = args.window + ("_" + args.event_id if args.event_id else "")
    out_path = os.path.join(
        out_dir, "%s_%s_user%d.json" % (tag, args.policy, args.user))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
