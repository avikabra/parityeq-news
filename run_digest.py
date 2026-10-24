# ParityEQ News — daily digest run.
#
#   python run_digest.py --synthetic            fake pool, checks the whole pipeline
#   python run_digest.py --window A             live GDELT ingestion for Window A (Oct 1-3, 2026)
#   python run_digest.py --window A --offline   reuse the cached GDELT pulls and article texts
#
# Results go in results/<window>/ : one before/after screen (HTML) and one scores CSV
# per user, plus summary.md with the cross-user table.

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config_digest as C
from parityeq import collect, digest as digest_mod, screen, scoring

HERE = Path(__file__).parent


def epoch(iso_z):
    return datetime.strptime(iso_z, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def clean_title(t):
    import re
    t = re.sub(r"\s+([,:;.!?%])", r"\1", t or "")
    t = re.sub(r"(\w)\s+-\s+(\w)", r"\1-\2", t)
    t = re.sub(r"(\d),\s+(\d)", r"\1,\2", t)
    return re.sub(r"\s+", " ", t).strip()


def window_days(w):
    """Split a window into (start, end, label) per calendar day (UTC, as GDELT stamps are)."""
    from datetime import timedelta
    start = datetime.strptime(w["start"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    end = datetime.strptime(w["end"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    days, d = [], start
    while d <= end:
        days.append((d.strftime("%Y%m%d%H%M%S"),
                     (d + timedelta(hours=23, minutes=59, seconds=59)).strftime("%Y%m%d%H%M%S"),
                     d.strftime("%Y-%m-%d")))
        d += timedelta(days=1)
    return days


def build_day_pool(by_topic, pool_size, min_per_topic):
    """Assemble one day's pool from {topic: [articles by GDELT rank]}.

    Guarantee first: every topic contributes at least min_per_topic articles.
    Then fill round-robin by rank across topics until the pool reaches
    pool_size (or candidates run out). An article found by several topics is
    included once, tagged with all of them.
    """
    topics_of = {}
    for topic, arts in by_topic.items():
        for a in arts:
            topics_of.setdefault(a["url"], []).append(topic)
    chosen, used = [], set()

    def take(a, topic):
        if a["url"] in used:
            return
        used.add(a["url"])
        a = dict(a)
        a["found_by_topics"] = topics_of[a["url"]]
        chosen.append(a)

    for topic, arts in by_topic.items():
        for a in arts[:min_per_topic]:
            take(a, topic)
    rank = min_per_topic
    while len(chosen) < pool_size:
        progressed = False
        for arts in by_topic.values():
            if rank < len(arts):
                progressed = True
                take(arts[rank], None)
                if len(chosen) >= pool_size:
                    break
        if not progressed:
            break
        rank += 1
    return chosen


def load_live(window_key, offline):
    """Pull each topic ONCE per window from GDELT (cached forever after), then
    slice the records into days locally by seendate and build a 500-article
    pool per day with >= 5 per topic. Every later run and every user reuses
    this same pool. (Per-day pulls were tried first: 18 requests against
    GDELT's rate limiter was far slower than 6 pulls + local slicing, with no
    change to the pool rules.)"""
    w = C.WINDOWS[window_key]
    cache = HERE / "data" / "cache" / f"window_{window_key}"
    import time
    days = window_days(w)
    day_label_of = {}
    for dstart, _, dlabel in days:
        day_label_of[dstart[:8]] = dlabel
    by_day_topic = {dlabel: {} for _, _, dlabel in days}
    fetches = 0
    for topic, query in C.TOPIC_QUERIES.items():
        cached = collect.gdelt_is_cached(cache, query, w["start"], w["end"], C.MAX_RECORDS_PER_QUERY)
        if not cached and fetches > 0:
            # GDELT rate-limits hard and the limiter escalates; pace real fetches.
            print(f"  pacing {C.QUERY_PACE_SECONDS}s before the next GDELT pull...", flush=True)
            time.sleep(C.QUERY_PACE_SECONDS)
        try:
            arts = collect.get_gdelt_articles(query, w["start"], w["end"], C.MAX_RECORDS_PER_QUERY,
                                              cache, C.USER_AGENT, C.GDELT_TIMEOUT)
        except Exception as e:
            if offline:
                print(f"  no cache for {topic}: {e}")
                continue
            raise
        if not cached:
            fetches += 1
        for a in arts:
            dlabel = day_label_of.get((a.get("seendate") or "")[:8])
            if dlabel is not None:
                by_day_topic[dlabel].setdefault(topic, []).append(a)
        print(f"  {topic}: {len(arts)} records pulled once for the window", flush=True)
    found, seen_urls = [], set()
    for _, _, dlabel in days:
        day_pool = build_day_pool(by_day_topic[dlabel], C.POOL_PER_DAY, C.MIN_PER_TOPIC_PER_DAY)
        for a in day_pool:
            if a["url"] in seen_urls:
                continue
            seen_urls.add(a["url"])
            a["pool_day"] = dlabel
            found.append(a)
        counts = {t: sum(1 for a in day_pool if t in a["found_by_topics"]) for t in by_day_topic[dlabel]}
        print(f"  {dlabel}: pool of {len(day_pool)} (target {C.POOL_PER_DAY}); per topic: {counts}", flush=True)
    if not found:
        sys.exit("GDELT returned nothing usable. Run once without --offline.")
    print(f"Downloading text for {len(found)} articles (cached after the first time)...", flush=True)
    texts, log = collect.download_texts(found, cache, C.USER_AGENT, C.TIMEOUT, C.DELAY, C.MIN_WORDS)
    rows = []
    for rank, a in enumerate(found, start=1):
        if a["url"] not in texts:
            continue
        seen = pd.to_datetime(a.get("seendate", ""), format="%Y%m%dT%H%M%SZ", errors="coerce", utc=True)
        rows.append({"title": clean_title(a.get("title", "")), "text": texts[a["url"]],
                     "domain": a.get("domain", ""), "url": a["url"],
                     "seendate_epoch": seen.timestamp() if pd.notna(seen) else np.nan,
                     "gdelt_rank": a.get("gdelt_rank"),
                     "pool_day": a.get("pool_day", ""), "ingest_rank": rank})
    df = pd.DataFrame(rows).dropna(subset=["seendate_epoch"])
    return df, log


def load_live_bulk(window_key, offline):
    """The efficient live path: GDELT 2.0 Mentions bulk files (96 slices/day,
    no API rate limit), dedupe by URL per day, fetch title+text ourselves,
    score topics from the text, then build the same 500/day pools with the
    same per-topic minimum. Pulls and texts are cached; nothing is fetched twice."""
    from parityeq import bulk
    w = C.WINDOWS[window_key]
    cache = HERE / "data" / "cache" / f"window_{window_key}"
    found, log_all = [], []
    for _, _, dlabel in window_days(w):
        if offline and not (cache / f"bulk_candidates_{dlabel}.csv").exists():
            print(f"  no bulk cache for {dlabel}, skipping (offline)")
            continue
        cands = bulk.download_day_candidates(dlabel, cache, C.USER_AGENT)
        chosen = bulk.select_for_download(cands, C.BULK_FETCH_PER_DAY, C.BULK_PER_DOMAIN_CAP)
        print(f"  {dlabel}: downloading text for {len(chosen)} candidate articles...", flush=True)
        texts, log = bulk.fetch_texts_concurrent([c["url"] for c in chosen], cache / "text",
                                                 C.USER_AGENT, C.TIMEOUT, C.MIN_WORDS)
        log_all += log
        cand_of = {c["url"]: c for c in chosen}
        # Syndication dedupe: the same wire story runs on dozens of clone and
        # affiliate domains under the same headline (sometimes plus a suffix).
        # One copy per story per day (the most-mentioned one).
        items = [{"url": url, "title": title or "", "text": text,
                  "mentions": int(cand_of[url]["mentions"])}
                 for url, (title, text) in texts.items()]
        kept, dropped = bulk.dedupe_syndicated(items)
        if dropped:
            print(f"  {dlabel}: dropped {dropped} syndicated duplicates (same story)", flush=True)
        by_topic = {}
        for it in kept:
            url, title, text = it["url"], it["title"], it["text"]
            shares = scoring.topic_shares(title or "", text)
            if sum(shares.values()) <= 0:
                continue  # no topic signal (non-English or off-brief): not pool material
            main = max(shares, key=shares.get)
            c = cand_of[url]
            by_topic.setdefault(main, []).append(
                {"url": url, "title": title or "", "text": text, "domain": c["domain"],
                 "seendate": c["first_seen"], "mentions": int(c["mentions"])})
        for topic, arts in by_topic.items():
            arts.sort(key=lambda a: (-a["mentions"], a["url"]))
            for i, a in enumerate(arts, start=1):
                a["gdelt_rank"] = i  # rank within topic by coverage (mentions)
        day_pool = build_day_pool(by_topic, C.POOL_PER_DAY, C.MIN_PER_TOPIC_PER_DAY)
        for a in day_pool:
            a["pool_day"] = dlabel
            found.append(a)
        counts = {t: sum(1 for a in day_pool if t in a["found_by_topics"]) for t in by_topic}
        print(f"  {dlabel}: pool of {len(day_pool)} (target {C.POOL_PER_DAY}); per topic: {counts}", flush=True)
    if not found:
        sys.exit("Bulk ingestion produced nothing usable.")
    rows = []
    for rank, a in enumerate(found, start=1):
        title = clean_title(a["title"]) or a["url"].rstrip("/").split("/")[-1].replace("-", " ")[:120]
        rows.append({"title": title, "text": a["text"], "domain": a["domain"], "url": a["url"],
                     "seendate_epoch": bulk.seen_epoch(a["seendate"]),
                     "gdelt_rank": a.get("gdelt_rank"), "pool_day": a.get("pool_day", ""),
                     "ingest_rank": rank})
    df = pd.DataFrame(rows).dropna(subset=["seendate_epoch"])
    return df, log_all


def load_synthetic():
    df = digest_mod.synthetic_pool()
    # spread the synthetic timestamps across Window A and set the digest time to its end
    start = epoch("2026-10-01T00:00:00Z")
    rng = np.random.default_rng(C.SEED)
    df["seendate_epoch"] = start + rng.integers(0, 72 * 3600, size=len(df)).astype(float)
    return df, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--api", action="store_true", help="use the rate-limited GDELT DOC API instead of bulk files")
    ap.add_argument("--window", default="A", choices=list(C.WINDOWS))
    args = ap.parse_args()

    w = C.WINDOWS[args.window]
    digest_epoch = epoch(w["digest_time_utc"])
    if args.synthetic:
        articles, log = load_synthetic()
        out = HERE / "results" / "synthetic"
    elif args.api:
        articles, log = load_live(args.window, args.offline)
        out = HERE / "results" / f"window_{args.window}"
    else:
        articles, log = load_live_bulk(args.window, args.offline)
        out = HERE / "results" / f"window_{args.window}"
    if len(articles) < C.DIGEST_SIZE:
        sys.exit(f"Only {len(articles)} usable articles, need at least {C.DIGEST_SIZE}.")
    out.mkdir(parents=True, exist_ok=True)
    if log:
        pd.DataFrame(log).to_csv(out / "fetch_log.csv", index=False)

    articles = digest_mod.prepare_pool(articles, digest_epoch)
    articles.drop(columns=["text"]).to_csv(out / "pool.csv", index=False)

    rated = int((articles["lean"] != "Unrated").sum()) if "lean" in articles.columns else 0
    summary_lines = [f"# ParityEQ News — digest results, {w['label']}",
                     "", f"Pool: {len(articles)} articles ingested. Digest time: {w['display_date']}, 11:59pm ET.",
                     f"Lean-rated articles: {rated} of {len(articles)} ({rated / max(len(articles), 1):.0%}); the rest are Unrated (no AllSides rating for the outlet).",
                     "Objective J = L (lean imbalance) + R (claim repetition) + F (frame concentration),",
                     "minimised subject to a utility floor (personal fit + user-independent importance, x freshness) and a top-3 coverage floor.", ""]
    worst = {}
    for user in C.USERS:
        dg, pool, orders, scores, info = digest_mod.build_user_digest(articles, user)
        dg.drop(columns=["text"]).to_csv(out / f"{user['id']}_digest.csv", index=False)
        # Per-ordering positions of the specific articles (1 = top slot).
        ord_df = dg[["title", "domain", "outlet", "lean", "seendate_epoch"]].copy()
        for name, o in orders.items():
            pos = {int(idx): rank + 1 for rank, idx in enumerate(o)}
            ord_df[name] = [pos[i] for i in range(len(dg))]
        ord_df.to_csv(out / f"{user['id']}_orders.csv", index=False)
        scores.round(4).to_csv(out / f"{user['id']}_scores.csv")
        screen.write_screen(out / f"{user['id']}_screen.html", user["name"], w["display_date"],
                            dg, orders, scores)
        b = scores.loc["Before (ingested order)"]
        o = scores.loc["Swap repair (ours)"]
        cov_b = f"{b['top3_claim_coverage']:.1%}" if pd.notna(b["top3_claim_coverage"]) else "n/a (no shared claims)"
        cov_o = f"{o['top3_claim_coverage']:.1%}" if pd.notna(o["top3_claim_coverage"]) else "n/a (no shared claims)"
        summary_lines += [f"## {user['name']}",
                          f"Claims in digest set: {info['n_claims_all']} total, {info['n_core_claims']} shared by 2+ articles. "
                          + (f"Coverage floor: {info['coverage_floor']:.3f}" if info["coverage_floor"] is not None else "No coverage floor (no shared claims)."),
                          "",
                          "| | L | R (all slots) | F | J | Coverage top 3 | Freshness |",
                          "| --- | --- | --- | --- | --- | --- | --- |",
                          f"| Before | {b['lean_imbalance']:.3f} | {b['repetition_all_slots']:.3f} | {b['frame_concentration']:.3f} | {b['objective_J']:.3f} | {cov_b} | {b['freshness']:.3f} |",
                          f"| Ours | {o['lean_imbalance']:.3f} | {o['repetition_all_slots']:.3f} | {o['frame_concentration']:.3f} | {o['objective_J']:.3f} | {cov_o} | {o['freshness']:.3f} |",
                          ""]
        for k in ["lean_imbalance", "top3_repetition", "frame_concentration", "objective_J"]:
            worst[k] = max(worst.get(k, 0.0), float(o[k]))
        print(f"{user['name']}: J before {b['objective_J']:.3f} -> ours {o['objective_J']:.3f} "
              f"(coverage top3 {o['top3_claim_coverage']:.1%}, utility kept {o['relevance_kept']:.1%})")
    summary_lines += ["## Worst user (ours)", "",
                      ", ".join(f"{k} = {v:.3f}" for k, v in worst.items()), ""]
    (out / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"\nScreens and tables in {out}")
    try:
        from parityeq import store
        copied = store.sync_cache_to_db(HERE)
        counts = store.build_sqlite(HERE)
        print(f"Dataset store updated: {copied} files synced; "
              f"{counts['candidates']:,} candidates, {counts['articles']:,} articles in data/db/")
    except Exception as exc:  # the store must never fail a completed run
        print(f"WARNING: dataset store sync failed: {exc}")


if __name__ == "__main__":
    main()
