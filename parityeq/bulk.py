"""GDELT bulk ingestion: the 15-minute Mentions files, not the DOC API.

The DOC API is rate-limited to roughly one request per 5 seconds per IP and
throttles harder under load; it is the wrong tool for pulling a whole day of
news. The raw Mentions files (data.gdeltproject.org/gdeltv2) are static files:
96 slices per day, ~4k web mentions per slice, no API limit. Each row gives a
URL, its source domain, and the mention time. We download the slices once,
keep the web mentions, dedupe by URL per day (counting mentions per URL as a
coverage signal), then fetch article title + text from the outlets ourselves.

Mentions columns (TSV): 1 GLOBALEVENTID, 2 EventTimeDate, 3 MentionTimeDate,
4 MentionType (1 = web), 5 MentionSourceName (domain), 6 MentionIdentifier (URL).
"""
import csv
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = "https://data.gdeltproject.org/gdeltv2"
SLICES_PER_DAY = 96  # one file every 15 minutes
BLOCKED_DOMAINS = {
    "youtube.com", "facebook.com", "twitter.com", "x.com", "instagram.com",
    "tiktok.com", "reddit.com", "pinterest.com", "linkedin.com", "twitch.tv",
    "vimeo.com", "dailymotion.com", "threads.net",
}


def _domain_blocked(domain):
    d = domain.lower()
    return any(d == b or d.endswith("." + b) for b in BLOCKED_DOMAINS)


def parse_mentions(lines):
    """Pure parser: TSV lines -> {url: {domain, first_seen, mentions}}."""
    out = {}
    for row in csv.reader(lines, delimiter="\t"):
        if len(row) < 6 or row[3] != "1":
            continue
        domain, url, seen = row[4].strip().lower(), row[5].strip(), row[2].strip()
        if not url.startswith("http") or _domain_blocked(domain):
            continue
        rec = out.get(url)
        if rec is None:
            out[url] = {"domain": domain, "first_seen": seen, "mentions": 1}
        else:
            rec["mentions"] += 1
            if seen < rec["first_seen"]:
                rec["first_seen"] = seen
    return out


def _slice_stamp(day_start, k):
    return (day_start + timedelta(minutes=15 * k)).strftime("%Y%m%d%H%M%S")


def _fetch_slice(stamp, user_agent, timeout=30):
    url = f"{BASE}/{stamp}.mentions.CSV.zip"
    r = requests.get(url, headers={"User-Agent": user_agent}, timeout=timeout)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = z.namelist()[0]
        text = z.read(name).decode("utf-8", errors="replace")
    return parse_mentions(io.StringIO(text))


def download_day_candidates(day_label, cache_dir, user_agent, workers=6):
    """All web mentions for one UTC day, deduped by URL. Cached as CSV:
    pulled once, reused forever (same rule as every other pull here)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = cache_dir / f"bulk_candidates_{day_label}.csv"
    if out_file.exists():
        with open(out_file, newline="") as f:
            return list(csv.DictReader(f))
    day_start = datetime.strptime(day_label, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    stamps = [_slice_stamp(day_start, k) for k in range(SLICES_PER_DAY)]
    merged = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(lambda s: _fetch_slice(s, user_agent), stamps):
            for url, rec in part.items():
                cur = merged.get(url)
                if cur is None:
                    merged[url] = dict(rec)
                else:
                    cur["mentions"] += rec["mentions"]
                    cur["first_seen"] = min(cur["first_seen"], rec["first_seen"])
    rows = [{"url": u, "domain": r["domain"], "first_seen": r["first_seen"],
             "mentions": r["mentions"]} for u, r in merged.items()]
    with open(out_file, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["url", "domain", "first_seen", "mentions"])
        w.writeheader()
        w.writerows(rows)
    print(f"  bulk {day_label}: {len(rows)} unique web URLs from {SLICES_PER_DAY} slices "
          f"in {time.time() - t0:.0f}s", flush=True)
    return rows


def seen_epoch(seen):
    dt = datetime.strptime(seen, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return dt.timestamp()


def select_for_download(candidates, per_day, per_domain_cap):
    """Most-mentioned first (coverage = importance), with a per-domain cap so
    one outlet cannot flood the day's downloads."""
    ranked = sorted(candidates, key=lambda r: (-int(r["mentions"]), r["url"]))
    chosen, per_domain = [], {}
    for r in ranked:
        if len(chosen) >= per_day:
            break
        d = r["domain"]
        if per_domain.get(d, 0) >= per_domain_cap:
            continue
        per_domain[d] = per_domain.get(d, 0) + 1
        chosen.append(r)
    return chosen


def _title_words(title):
    import re as _re
    return _re.sub(r"[^a-z0-9 ]", "", (title or "").lower()).split()


def dedupe_syndicated(items):
    """Collapse syndicated copies of the same story. items: list of dicts with
    url, title, text, mentions. Two items are the same story when their
    headlines are identical after normalisation, or when they share the same
    first five words and one headline's word set is at least 80% contained in
    the other's (the 'same headline plus a suffix' pattern aggregators use).
    Keeps the most-mentioned copy. Returns (kept, dropped_count)."""
    kept = []
    for it in sorted(items, key=lambda x: -int(x["mentions"])):
        words = _title_words(it["title"])
        wset = set(words)
        dup = False
        for k in kept:
            kwords = _title_words(k["title"])
            if words == kwords:
                dup = True
                break
            if len(words) >= 5 and len(kwords) >= 5 and words[:5] == kwords[:5]:
                inter = len(wset & set(kwords))
                if inter / max(1, min(len(wset), len(set(kwords)))) >= 0.8:
                    dup = True
                    break
        if not dup:
            kept.append(it)
    return kept, len(items) - len(kept)


def fetch_texts_concurrent(urls, text_dir, user_agent, timeout, min_words, workers=8):
    """Fetch title + text per URL with trafilatura's JSON output.
    Returns {url: (title, text)} for successes; every URL is cached on disk
    (including failures) so nothing is ever fetched twice."""
    import trafilatura

    text_dir = Path(text_dir)
    text_dir.mkdir(parents=True, exist_ok=True)
    from .collect import short_hash

    def one(url):
        cache_file = text_dir / (short_hash(url) + ".json")
        rec = None
        if cache_file.exists():
            try:
                rec = json.loads(cache_file.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                rec = None  # truncated by a killed run: refetch it
        if rec is None:
            rec = {"url": url, "status": None, "http": None, "text": "", "title": ""}
            try:
                r = requests.get(url, headers={"User-Agent": user_agent}, timeout=timeout)
                rec["http"] = r.status_code
                if r.status_code == 200 and r.text:
                    data = trafilatura.extract(r.text, output_format="json",
                                               with_metadata=True, include_comments=False)
                    if data:
                        parsed = json.loads(data)
                        rec["title"] = parsed.get("title") or ""
                        rec["text"] = parsed.get("text") or ""
                        rec["status"] = "ok" if len(rec["text"].split()) >= min_words else "too_short"
                    else:
                        rec["status"] = "extract_failed"
                else:
                    rec["status"] = "http_error"
            except requests.RequestException as e:
                rec["status"] = f"request_failed:{type(e).__name__}"
            tmp_file = cache_file.with_suffix(".tmp")
            tmp_file.write_text(json.dumps(rec), encoding="utf-8")
            tmp_file.replace(cache_file)  # atomic: a killed run never leaves a partial file
        if rec.get("status") == "ok":
            return url, (rec.get("title", ""), rec["text"]), rec
        return url, None, rec

    results, log = {}, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for url, got, rec in ex.map(one, urls):
            log.append(rec)
            if got:
                results[url] = got
    return results, log
