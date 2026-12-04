"""Weight sensitivity by RE-SCORING (no rebuilds).

Reconstructs each user's last-day feed band and pool (the window's last day) exactly as
build_user_feed does, takes the six finished orderings (Ours from the saved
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
from parityeq import leanscore, ordering, scoring
from parityeq import claims as claims_mod
from parityeq.metrics import objective_feed
import run_digest



def band_pool(day, user, day_end_epoch, results):
    """Mirror of the construction half of digest.build_user_feed."""
    day = day.reset_index(drop=True).copy()
    aff = user["affinity"]
    age_h = (day_end_epoch - day["seendate_epoch"].values) / 3600.0
    fresh = np.array([digest_mod.fresh_from_age(h) for h in age_h])
    fits = np.array([scoring.topic_fit_for_user(s, aff) for s in day["topic_shares"]])
    imps = day["importance"].values
    utils = np.array([digest_mod.utility(f, fr, i) for f, fr, i in zip(fits, fresh, imps)])
    day["utility_u"] = utils
    day["fresh"] = fresh
    labels = day["lean_article"]
    before_full = list(np.argsort(day["ingest_rank"].values, kind="stable"))
    newest_full = ordering.newest_first_times(day["seendate_epoch"].values)
    utility_full = list(np.argsort(-utils, kind="stable"))
    label_full = ordering.label_balance_order(day.assign(lean=labels, gdelt_rank=day["ingest_rank"]))
    band_set = set(utility_full[:C.FEED_BAND_UTILITY])
    for o in (before_full, newest_full, label_full):
        band_set.update(o[:100])
    band_idx = sorted(band_set, key=lambda i: -utils[i])[:220]
    band = day.iloc[band_idx].reset_index(drop=True)
    pos = {int(d): b for b, d in enumerate(band_idx)}
    thr = C.EMBEDDING_THRESHOLD if C.USE_EMBEDDINGS else C.CLAIM_THRESHOLD
    by_art, all_claims = claims_mod.group_claims(list(range(len(band))), band["text"].tolist(),
                                                 thr, C.USE_EMBEDDINGS)
    core = [c for c in all_claims if c["num_articles"] >= 2]
    col = {c["claim_id"]: j for j, c in enumerate(core)}
    has = np.zeros((len(band), len(core)), dtype=bool)
    for a, cids in by_art.items():
        for cid in cids:
            if cid in col:
                has[a, col[cid]] = True
    frames = np.array([[r[f] for f in scoring.FRAMES] for r in band["frame_shares"]])
    pool = {"lean": np.array([scoring.LEAN_LABELS.index(l) for l in band["lean_article"]]),
            "loaded": np.clip(band["loaded_language"].values, 0.0, 1.0),
            "rel": band["utility_u"].values, "claims": has,
            "weight": np.array([c["share_of_articles"] for c in core]) if core else np.zeros(0),
            "frames": frames, "fresh": band["fresh"].values}
    w_day = 0.5 + 0.5 * np.clip(day["loaded_language"].values, 0.0, 1.0)
    counts = np.zeros(len(scoring.LEAN_LABELS))
    np.add.at(counts, [scoring.LEAN_LABELS.index(l) for l in labels], w_day)
    pool["lean_target"] = counts / counts.sum()

    def restrict(full):
        return [pos[int(i)] for i in full if int(i) in pos]

    orders = {"Before (ingested order)": restrict(before_full),
              "Newest first": restrict(newest_full),
              "Utility sorted": restrict(utility_full),
              "Label balance": restrict(label_full)}
    saved = pd.read_csv(results / f"{user['id']}_orders.csv")
    ours_pos = saved["Swap repair (ours)"].values
    orders["Swap repair (ours)"] = list(np.argsort(ours_pos))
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
