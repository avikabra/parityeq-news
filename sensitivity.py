"""Sensitivity of the feed objective (Window A, last day).

For each perturbation — each J weight x1.5 and x0.5 in turn, and the utility
floor epsilon in {0, 0.10, 0.20, 0.40} — rebuild every user's feed and check:
  1. Winner flip: under the perturbed objective, is "Ours" still the
     lowest-J ordering of the six?
  2. Robustness: scored under the BASELINE objective, does the perturbed
     build still beat Before, and what does it cost in baseline J?
Writes results/window_A/sensitivity.md. Offline: reuses the stored pool.
"""
import argparse
from datetime import datetime, timezone

import pandas as pd

import config_digest as C
from parityeq import digest as digest_mod
from parityeq import leanscore
from parityeq.metrics import score_feed
import run_digest

DAY = "2026-10-03"
BASE_W = dict(C.WEIGHTS)
BASE_EPS = C.EPS


def build_all(pool, weights, eps):
    C.WEIGHTS = weights
    C.EPS = eps
    day = pool[pool["pool_day"] == DAY]
    day_end = datetime.strptime(DAY, "%Y-%m-%d").replace(
        hour=23, minute=59, second=59, tzinfo=timezone.utc).timestamp()
    out = {}
    for user in C.USERS:
        band, bpool, orders, scores, info, _ = digest_mod.build_user_feed(day, user, day_end)
        # baseline-objective score of this build's Ours:
        util = sorted(range(len(band)), key=lambda b: -bpool["rel"][b])
        from parityeq.metrics import relevance
        br10 = relevance(bpool, util[:10])
        br100 = relevance(bpool, util[:100])
        ours_base = score_feed(bpool, orders["Swap repair (ours)"], BASE_W,
                               C.L_DEPTH, C.R_DEPTH, C.TOP_M, br10, br100)
        out[user["id"]] = (scores, ours_base)
    C.WEIGHTS = BASE_W
    C.EPS = BASE_EPS
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", default="user1,user2,user3")
    args = ap.parse_args()
    keep = set(args.users.split(","))

    articles, _ = run_digest.load_live_bulk("A", offline=True)
    w = C.WINDOWS["A"]
    pool = digest_mod.prepare_pool(articles, run_digest.epoch(w["digest_time_utc"]))
    labels, _ = leanscore.estimate_article_lean(pool)
    pool["lean_article"] = labels

    configs = [("baseline", BASE_W, BASE_EPS)]
    for k in ("L", "R", "F"):
        for f in (1.5, 0.5):
            ww = dict(BASE_W)
            ww[k] = BASE_W[k] * f
            configs.append((f"weight {k} x{f}", ww, BASE_EPS))
    for eps in (0.0, 0.10, 0.20, 0.40):
        configs.append((f"epsilon {eps}", BASE_W, eps))

    lines = [f"# Sensitivity — Window A, {DAY}", "",
             "| Config | User | Winner under this config | Ours J (this config) | "
             "Before J (this config) | Ours J (baseline scoring) | Utility kept |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, weights, eps in configs:
        res = build_all(pool, weights, eps)
        for uid, (scores, ours_base) in res.items():
            if uid not in keep:
                continue
            winner = scores["objective_J"].idxmin()
            flip = "" if winner == "Swap repair (ours)" else "  <-- FLIP"
            lines.append(
                f"| {name} | {uid} | {winner}{flip} | "
                f"{scores.loc['Swap repair (ours)', 'objective_J']:.3f} | "
                f"{scores.loc['Before (ingested order)', 'objective_J']:.3f} | "
                f"{ours_base['objective_J']:.3f} | {ours_base['relevance_kept']:.1%} |")
        print(f"done: {name}", flush=True)
    out = run_digest.HERE / "results" / "window_A" / "sensitivity.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
