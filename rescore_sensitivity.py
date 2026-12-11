"""Weight sensitivity by RE-SCORING (no rebuilds).

Reconstructs each user's last-day feed band and pool (the window's last day) exactly as
digest.feed_band does, takes the six finished orderings (Ours from the saved
positions file, baselines constructed directly), and re-scores all of them
under perturbed J weights (each term x1.5 and x0.5 in turn). Answers the
report's question — does the winner flip if the weights move? — in about a
minute instead of hours of rebuilds. Writes results/window_A/sensitivity.md.
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config_digest as C
from parityeq import digest as digest_mod
from parityeq import leanscore
from parityeq.metrics import objective_feed
import run_digest



def band_pool(day, user, day_end_epoch, results):
    """The user's feed band and pool, with the saved Swap repair order."""
    _, pool, orders, _ = digest_mod.feed_band(day, user, day_end_epoch)
    saved = pd.read_csv(results / f"{user['id']}_orders.csv")
    orders["Swap repair (ours)"] = list(np.argsort(saved["Swap repair (ours)"].values))
    return pool, orders


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="A", choices=list(C.WINDOWS))
    window = ap.parse_args().window
    results = run_digest.HERE / "results" / f"window_{window}"
    DAY = run_digest.window_days(C.WINDOWS[window])[-1][2]  # the saved feed is the last day's
    articles, _ = run_digest.load_live_bulk(window, offline=True)
    w = C.WINDOWS[window]
    pool_all = digest_mod.prepare_pool(articles, run_digest.epoch(w["digest_time_utc"]))
    labels, _ = leanscore.estimate_article_lean(pool_all)
    pool_all["lean_article"] = labels
    day = pool_all[pool_all["pool_day"] == DAY]
    day_end = datetime.strptime(DAY, "%Y-%m-%d").replace(
        hour=23, minute=59, second=59, tzinfo=timezone.utc).timestamp()

    configs = [("baseline (1, 1, 1)", dict(C.WEIGHTS))]
    for k in ("L", "R", "F"):
        for f in (1.5, 0.5):
            ww = dict(C.WEIGHTS)
            ww[k] = ww[k] * f
            configs.append((f"{k} x{f}", ww))

    lines = [f"# Sensitivity (re-scored, no rebuilds) — Window {window}, {DAY}", "",
             "Each finished ordering re-scored under perturbed J weights. "
             "A flip means a different ordering would have won under those weights.", "",
             "| Weights | User | Winner | Ours J | Before J | Utility J | Label balance J |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for user in C.USERS:
        pool, orders = band_pool(day, user, day_end, results)
        for name, weights in configs:
            js = {n: objective_feed(pool, np.array(o), weights, C.L_DEPTH, C.R_DEPTH, C.TOP_M)
                  for n, o in orders.items()}
            winner = min(js, key=js.get)
            flip = "" if winner == "Swap repair (ours)" else " <-- FLIP"
            lines.append(f"| {name} | {user['id']} | {winner}{flip} | "
                         f"{js['Swap repair (ours)']:.3f} | {js['Before (ingested order)']:.3f} | "
                         f"{js['Utility sorted']:.3f} | {js['Label balance']:.3f} |")
        print(f"done {user['id']}", flush=True)
    out = results / "sensitivity.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
