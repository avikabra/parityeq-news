"""Load one event's articles from the dataset store, each with its hybrid
lean label: the outlet's AllSides rating where the article is in the day
pool, a text-based estimate otherwise."""
import csv
import json
import os

from .collect import short_hash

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

    from .leanscore import estimate_article_lean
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


def load_event(window, root, event_id):
    """Every stored article of one event (event_members.csv) with at least
    150 words, oldest first. Most member articles never entered the day
    pools, so pool.csv cannot supply them."""
    pool_path = os.path.join(root, "results", "window_" + window, "pool.csv")
    text_dir = os.path.join(root, "data", "db", "window_" + window, "text")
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
    return arts
