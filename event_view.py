"""Story clustering for the flow.

Stories are identified from the stored fetched articles only (no new
ingestion): TF-IDF over headline + lede, cosine >= 0.5, connected
components, keeping clusters with genuinely diverse headlines. Exact-title
duplicates inside a story are dropped.

Output: results/window_A/event_members.csv (event id, url, first-seen epoch).
"""
import glob
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).parent
OUT = HERE / "results" / "window_A"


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


def main():
    df = load_fetched()
    print(f"fetched articles: {len(df)}", flush=True)
    df = cluster_events(df)
    print(f"articles in qualifying events: {len(df)} across {df['event'].nunique()} events", flush=True)

    members = []
    events = sorted(df.groupby("event"), key=lambda kv: -len(kv[1]))
    for rank, (lab, grp) in enumerate(events, start=1):
        grp = grp.sort_values("mentions", ascending=False)
        grp = grp.drop_duplicates(subset=["title"], keep="first").reset_index(drop=True)
        if len(grp) < 5:
            continue
        for u, ep in zip(grp["url"], grp["seendate_epoch"]):
            members.append({"event": f"E{rank}", "url": u,
                            "seendate_epoch": float(ep)})
    pd.DataFrame(members).to_csv(OUT / "event_members.csv", index=False)
    print(f"wrote event_members.csv ({len(members)} rows)")


if __name__ == "__main__":
    main()
