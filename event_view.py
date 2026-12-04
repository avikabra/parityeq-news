"""Event view: the same objective, applied to one story at a time.

The feed ranks a whole day. A search page ranks one event. Both are ranked
lists drawn from a pool, so the same J (lean imbalance, claim repetition,
frame concentration) and the same swap repair apply — with the reference
distribution set to the event's own coverage instead of the day pool's.

Events are identified from the stored fetched articles only (no new
ingestion): TF-IDF over headline + lede, cosine >= 0.5, connected
components, keeping clusters with genuinely diverse headlines (identical
wire copies were already removed by the pipeline's syndication dedupe
spirit — here, exact-title duplicates inside an event are dropped).

Per event we also report the MEDIAN account: the median article-level lean
across the event's coverage, and the median lean of the top 3 a reader
meets first, before and after re-ranking.

Outputs: results/window_A/events.csv, event_orders.csv (top-3 events),
events.md.
"""
import glob
import json
import pickle
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

import config_digest as C
from parityeq import claims as claims_mod
from parityeq import digest as digest_mod
from parityeq import ordering, scoring
from parityeq.metrics import FeedObjective, frame_concentration, lean_imbalance, relevance, repetition

HERE = Path(__file__).parent
OUT = HERE / "results" / "window_A"
DIGEST_EPOCH = datetime(2026, 10, 4, 3, 59, 59, tzinfo=timezone.utc).timestamp()
LEAN_VALUE = {"Left": -2, "Lean Left": -1, "Center": 0, "Lean Right": 1, "Right": 2}
VALUE_LEAN = {-2: "Left", -1: "Lean Left", 0: "Center", 1: "Lean Right", 2: "Right"}


def load_fetched():
    cand = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(HERE / "data/cache/window_A/bulk_candidates_*.csv")))],
                     ignore_index=True)
    cand = cand.sort_values("mentions", ascending=False).drop_duplicates("url", keep="first")
    meta = cand.set_index("url")[["domain", "first_seen", "mentions"]].to_dict("index")
    rows = []
    for f in glob.glob(str(HERE / "data/cache/window_A/text/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if d.get("status") != "ok" or not d.get("title") or len(d.get("text") or "") <= 400:
            continue
        m = meta.get(d["url"])
        if m is None:
            continue
        seen = datetime.strptime(str(int(m["first_seen"])), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).timestamp()
        rows.append({"url": d["url"], "title": d["title"], "text": d["text"],
                     "domain": m["domain"], "mentions": int(m["mentions"]),
                     "seendate_epoch": seen})
    return pd.DataFrame(rows)


def story_labels(df, thr=0.5, embed=False):
    """Connected components of articles whose headline + first 60 words reach
    cosine thr (TF-IDF, or Ollama embeddings when embed): one label per story."""
    docs = [f"{t} {' '.join(x.split()[:60])}" for t, x in zip(df["title"], df["text"])]
    if embed:
        from parityeq import llm
        X = llm.embed(docs)
    else:
        X = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000).fit_transform(docs)
    M = sp.csr_matrix(((X @ X.T) >= thr).astype(np.int8))
    return sp.csgraph.connected_components(M, directed=False)[1]


def cluster_events(df, thr=0.5, min_size=8, embed=False):
    df = df.copy()
    df["event"] = story_labels(df, thr, embed)
    keep = []
    for lab, grp in df.groupby("event"):
        distinct = grp["title"].nunique()
        if min_size <= len(grp) <= 60 and distinct >= max(4, len(grp) // 3):
            keep.append(lab)
    return df[df["event"].isin(keep)]


def median_label(values):
    med = float(np.median(values))
    return VALUE_LEAN[int(round(med))], med


def main():
    df = load_fetched()
    print(f"fetched articles: {len(df)}", flush=True)
    df = cluster_events(df)
    print(f"articles in qualifying events: {len(df)} across {df['event'].nunique()} events", flush=True)

    # source lean + article-level estimates (classifier trained on the pool)
    table = scoring.load_lean_table(HERE / "data" / "outlet_lean.csv")
    looked = [scoring.lookup_lean(d, table) for d in df["domain"]]
    df["lean_source"] = [x[0] for x in looked]
    df["outlet"] = [x[1] for x in looked]
    blob = pickle.loads((HERE / "data/cache/prepared_window_A.pkl").read_bytes())
    pool = blob["articles"]
    rated = pool[pool["lean"] != "Unrated"]
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=5000,
                          min_df=2, sublinear_tf=True)
    Xp = vec.fit_transform(rated["text"].fillna(""))
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xp, rated["lean"].values)
    pred = clf.predict(vec.transform(df["text"].fillna("")))
    df["lean_article"] = [s if s != "Unrated" else p for s, p in zip(df["lean_source"], pred)]

    df["loaded_language"] = [scoring.loaded_language_score(t, x)[0] for t, x in zip(df["title"], df["text"])]
    df["frame_shares"] = [scoring.frame_shares(t, x) for t, x in zip(df["title"], df["text"])]
    age_h = (DIGEST_EPOCH - df["seendate_epoch"]) / 3600.0
    df["fresh"] = [digest_mod.fresh_from_age(h) for h in age_h]
    max_log = np.log1p(df["mentions"].max())
    df["rel"] = (np.log1p(df["mentions"]) / max_log) * (0.5 + 0.5 * df["fresh"])

    rows, showcase, showcase_candidates, members = [], [], [], []
    events = sorted(df.groupby("event"), key=lambda kv: -len(kv[1]))
    for rank, (lab, grp) in enumerate(events, start=1):
        grp = grp.sort_values("mentions", ascending=False)
        grp = grp.drop_duplicates(subset=["title"], keep="first").reset_index(drop=True)
        n = len(grp)
        if n < 5:
            continue
        thr_claims = C.CLAIM_THRESHOLD
        by_art, all_claims = claims_mod.group_claims(list(range(n)), grp["text"].tolist(), thr_claims, False)
        core = [c for c in all_claims if c["num_articles"] >= 2]
        col = {c["claim_id"]: j for j, c in enumerate(core)}
        has = np.zeros((n, len(core)), dtype=bool)
        for a, cids in by_art.items():
            for cid in cids:
                if cid in col:
                    has[a, col[cid]] = True
        frames = np.array([[r[f] for f in scoring.FRAMES] for r in grp["frame_shares"]])
        epool = {"lean": np.array([scoring.LEAN_LABELS.index(l) for l in grp["lean_article"]]),
                 "loaded": np.clip(grp["loaded_language"].values, 0.0, 1.0),
                 "rel": grp["rel"].values, "claims": has,
                 "weight": np.array([c["share_of_articles"] for c in core]) if core else np.zeros(0),
                 "frames": frames, "fresh": grp["fresh"].values}
        w = 0.5 + 0.5 * epool["loaded"]
        counts = np.zeros(len(scoring.LEAN_LABELS))
        np.add.at(counts, epool["lean"], w)
        epool["lean_target"] = counts / counts.sum()

        l_depth = min(10, n)
        before = list(range(n))  # mentions order, the untouched ranking
        floor = relevance(epool, np.array(before[:l_depth])) - C.EPS
        ev = FeedObjective(epool, C.WEIGHTS, l_depth, n, C.TOP_M, rel_floor=floor)
        ours, _ = ordering.swap_repair_fast(ev.cost, before, max_passes=60)

        def scores_for(order):
            o = np.array(order)
            return {"L": lean_imbalance(epool, o, top=l_depth),
                    "R": repetition(epool, o, top=n),
                    "F": frame_concentration(epool, o, C.TOP_M)}
        sb, so = scores_for(before), scores_for(ours)
        vals = np.array([LEAN_VALUE[l] for l in grp["lean_article"]])
        med_label, med_val = median_label(vals)
        top3_b, _ = median_label(vals[before[:3]])
        top3_o, _ = median_label(vals[ours[:3]])
        name = grp["title"].iloc[0]
        rows.append({"event": f"E{rank}", "name": name, "articles": n,
                     "distinct_headlines": int(grp["title"].nunique()),
                     "median_lean": med_label, "median_lean_value": round(med_val, 2),
                     "top3_median_before": top3_b, "top3_median_ours": top3_o,
                     "L_before": round(sb["L"], 3), "L_ours": round(so["L"], 3),
                     "R_before": round(sb["R"], 3), "R_ours": round(so["R"], 3),
                     "F_before": round(sb["F"], 3), "F_ours": round(so["F"], 3),
                     "J_before": round(sb["L"] + sb["R"] + sb["F"], 3),
                     "J_ours": round(so["L"] + so["R"] + so["F"], 3),
                     "utility_kept": round(relevance(epool, np.array(ours[:l_depth])) /
                                           relevance(epool, np.array(before[:l_depth])), 3)})
        for u, ep in zip(grp["url"], grp["seendate_epoch"]):
            members.append({"event": f"E{rank}", "url": u,
                            "seendate_epoch": float(ep)})
        if n >= 8:
            showcase_candidates.append((rows[-1]["J_before"] - rows[-1]["J_ours"],
                                        rank, grp, before, ours, name))
        print(f"E{rank}: n={n} J {rows[-1]['J_before']} -> {rows[-1]['J_ours']} | {name[:60]}", flush=True)

    # Showcase: the three clearest improvements among events with 8+ articles.
    showcase_candidates.sort(key=lambda t: -t[0])
    for _, rank, grp, before, ours, name in showcase_candidates[:3]:
        pos_b = {idx: i + 1 for i, idx in enumerate(before)}
        pos_o = {idx: i + 1 for i, idx in enumerate(ours)}
        for i in range(len(grp)):
            showcase.append({"event": f"E{rank}", "name": name,
                             "position_before": pos_b[i], "position_ours": pos_o[i],
                             "title": grp["title"].iloc[i], "domain": grp["domain"].iloc[i],
                             "outlet": grp["outlet"].iloc[i],
                             "lean": grp["lean_article"].iloc[i],
                             "lean_article": grp["lean_article"].iloc[i],
                             "seendate_epoch": grp["seendate_epoch"].iloc[i],
                             "url": grp["url"].iloc[i], "mentions": int(grp["mentions"].iloc[i])})

    ev_df = pd.DataFrame(rows)
    ev_df.to_csv(OUT / "events.csv", index=False)
    pd.DataFrame(members).to_csv(OUT / "event_members.csv", index=False)
    pd.DataFrame(showcase).to_csv(OUT / "event_orders.csv", index=False)
    lines = ["# Event view — Window A", "",
             "Same objective as the feed (L + R + F), applied per event; the reference "
             "distribution is the event's own coverage. Before = GDELT mention order.", "",
             "| Event | Articles | Median account | J before | J ours | Utility kept |",
             "| --- | --- | --- | --- | --- | --- |"]
    for _, r in ev_df.iterrows():
        lines.append(f"| {r['name'][:60]} | {r['articles']} | {r['median_lean']} | "
                     f"{r['J_before']:.3f} | {r['J_ours']:.3f} | {r['utility_kept']:.0%} |")
    (OUT / "events.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote events.csv ({len(ev_df)} events), event_orders.csv, events.md")


if __name__ == "__main__":
    main()
