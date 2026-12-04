"""Hybrid lean labels for articles from the dataset store: the outlet's
AllSides rating where the article is in the day pool, a text-based estimate
otherwise."""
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

