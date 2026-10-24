import hashlib
import json
import time
from pathlib import Path

import requests

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def short_hash(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def gdelt_cache_file(cache_dir, query, start, end, max_records):
    return Path(cache_dir) / ("gdelt_" + short_hash(query + start + end + str(max_records)) + ".json")


def gdelt_is_cached(cache_dir, query, start, end, max_records):
    """Articles are pulled once per (query, day range) and reused forever after."""
    return gdelt_cache_file(cache_dir, query, start, end, max_records).exists()


def get_gdelt_articles(query, start, end, max_records, cache_dir, user_agent, timeout):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = gdelt_cache_file(cache_dir, query, start, end, max_records)
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "maxrecords": max_records,
        "startdatetime": start,
        "enddatetime": end,
        "sort": "HybridRel",   # GDELT's own relevance ranking
    }

    last_response = ""
    for attempt, wait in enumerate([60, 180, 300, 600, 900], start=1):
        try:
            r = requests.get(GDELT_URL, params=params, headers={"User-Agent": user_agent}, timeout=timeout)
        except requests.RequestException as e:
            # GDELT is slow on broad queries; a timeout is worth retrying, not crashing on
            last_response = f"request failed: {e}"
            print(f"  GDELT request failed ({type(e).__name__}), waiting {wait}s (attempt {attempt} of 5)...")
            time.sleep(wait)
            continue
        last_response = f"HTTP {r.status_code}: {r.text[:200].strip()}"
        if r.status_code == 429 or "limit requests" in r.text.lower():
            print(f"  GDELT is rate limiting us, waiting {wait}s (attempt {attempt} of 5)...")
            time.sleep(wait)
            continue

        r.raise_for_status()
        try:
            data = r.json()
        except ValueError:
            raise RuntimeError("GDELT didn't return JSON, check the query. Response: " + r.text[:300])

        articles = data.get("articles", [])
        for i, a in enumerate(articles):
            a["gdelt_rank"] = i + 1
        cache_file.write_text(json.dumps(articles, indent=1), encoding="utf-8")
        return articles

    raise RuntimeError("GDELT kept refusing for ~4 minutes. Last response: " + last_response)


def download_texts(articles, cache_dir, user_agent, timeout, delay, min_words):
    """Returns ({url: text} for articles that worked, fetch log with one row per url)."""
    import trafilatura

    text_dir = Path(cache_dir) / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    texts = {}
    log = []

    for a in articles:
        url = a["url"]
        cache_file = text_dir / (short_hash(url) + ".json")

        if cache_file.exists():
            rec = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            rec = {"url": url, "status": None, "http": None, "text": ""}
            try:
                r = requests.get(url, headers={"User-Agent": user_agent}, timeout=timeout)
                rec["http"] = r.status_code
                if r.status_code >= 400:
                    rec["status"] = "http_error"
                else:
                    text = trafilatura.extract(r.content, include_comments=False, include_tables=False) or ""
                    rec["text"] = text
                    if not text:
                        rec["status"] = "empty"
                    elif len(text.split()) < min_words:
                        rec["status"] = "too_short"   # usually a paywall
                    else:
                        rec["status"] = "ok"
            except requests.RequestException as e:
                rec["status"] = "network_error"
                rec["error"] = str(e)[:200]
            cache_file.write_text(json.dumps(rec), encoding="utf-8")
            time.sleep(delay)

        log.append({
            "url": url,
            "domain": a.get("domain", ""),
            "status": rec["status"],
            "http": rec.get("http"),
            "words": len(rec.get("text", "").split()),
        })
        if rec["status"] == "ok":
            texts[url] = rec["text"]

    return texts, log
