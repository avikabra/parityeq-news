"""The dataset store: every pull and every fetched article, kept on disk.

data/cache/ is scratch. data/db/ is the durable local store, so the exact
dataset behind any result can be audited and the algorithm re-run with
different parameters on the same data. Neither is committed; a fresh clone
rebuilds both by running run_digest.py without --offline.

  data/db/window_A/bulk_candidates_<day>_partNN.csv   every GDELT Mentions
                                                      candidate
  data/db/window_A/text/<hash>.json            every fetched article (title+text)
  data/db/window_A/gdelt_<hash>.json           archived DOC API pulls, if any
  data/db/parityeq.sqlite                      local query index, rebuilt from
                                               the files above by build_db.py

Sync is a copy from cache to db; the SQLite is rebuilt from the db files.
"""
import csv
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path


PART_BYTES = 3_500_000


def short_hash(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def article_path(text_dir, url):
    """Where the fetched record for url lives in a text directory."""
    return Path(text_dir) / (short_hash(url) + ".json")


def load_article(text_dir, url):
    """The stored record for url (title, text, status), or None if never fetched."""
    p = article_path(text_dir, url)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _sync_candidates_csv(src, dst_dir):
    """Copy a bulk_candidates CSV into the store as ~3.5 MB part files
    (header repeated in each). Returns files written."""
    lines = src.read_bytes().split(b"\n")
    header, rows = lines[0], [ln for ln in lines[1:] if ln.strip()]
    parts, cur, cur_size = [], [header], len(header) + 1
    for ln in rows:
        if cur_size + len(ln) + 1 > PART_BYTES and len(cur) > 1:
            parts.append(cur)
            cur, cur_size = [header], len(header) + 1
        cur.append(ln)
        cur_size += len(ln) + 1
    parts.append(cur)
    written = 0
    for i, part in enumerate(parts, start=1):
        dst = dst_dir / f"{src.stem}_part{i:02d}.csv"
        data = b"\n".join(part) + b"\n"
        if not dst.exists() or dst.read_bytes() != data:
            dst.write_bytes(data)
            written += 1
    return written


def sync_cache_to_db(root):
    """Copy data/cache/<window>/** into data/db/<window>/ (newer wins).
    bulk_candidates CSVs are stored split into part files (see module docs)."""
    root = Path(root)
    cache_root, db_root = root / "data" / "cache", root / "data" / "db"
    copied = 0
    if not cache_root.exists():
        return 0
    for src in cache_root.rglob("*"):
        if src.is_dir() or src.suffix == ".tmp":
            continue
        dst = db_root / src.relative_to(cache_root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.name.startswith("bulk_candidates_") and src.suffix == ".csv":
            monolith = dst
            if monolith.exists():
                monolith.unlink()  # store holds parts, never the monolith
            copied += _sync_candidates_csv(src, dst.parent)
            continue
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
            shutil.copy2(src, dst)
            copied += 1
    return copied


def build_sqlite(root):
    """Rebuild data/db/parityeq.sqlite from the files in data/db/."""
    root = Path(root)
    db_root = root / "data" / "db"
    db_root.mkdir(parents=True, exist_ok=True)
    sqlite_path = db_root / "parityeq.sqlite"
    if sqlite_path.exists():
        sqlite_path.unlink()
    con = sqlite3.connect(sqlite_path)
    cur = con.cursor()
    cur.executescript("""
    CREATE TABLE candidates (window TEXT, day TEXT, url TEXT, domain TEXT,
                             first_seen TEXT, mentions INTEGER,
                             PRIMARY KEY (window, day, url));
    CREATE TABLE articles (window TEXT, url TEXT, title TEXT, text TEXT,
                           status TEXT, http INTEGER, words INTEGER,
                           PRIMARY KEY (window, url));
    CREATE TABLE api_articles (window TEXT, pull_file TEXT, rank INTEGER,
                               url TEXT, domain TEXT, title TEXT, seendate TEXT);
    CREATE INDEX idx_articles_url ON articles(url);
    CREATE INDEX idx_candidates_domain ON candidates(domain);
    """)
    counts = {"candidates": 0, "articles": 0, "api_articles": 0}
    for window_dir in sorted(p for p in db_root.iterdir() if p.is_dir()):
        window = window_dir.name.replace("window_", "")
        for f in sorted(window_dir.glob("bulk_candidates_*.csv")):
            day = f.stem.replace("bulk_candidates_", "")[:10]
            with open(f, newline="") as fh:
                rows = [(window, day, r["url"], r["domain"], r["first_seen"],
                         int(r["mentions"])) for r in csv.DictReader(fh)]
            cur.executemany("INSERT OR REPLACE INTO candidates VALUES (?,?,?,?,?,?)", rows)
            counts["candidates"] += len(rows)
        text_dir = window_dir / "text"
        if text_dir.exists():
            batch = []
            for f in sorted(text_dir.glob("*.json")):
                try:
                    rec = json.loads(f.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    continue
                text = rec.get("text") or ""
                batch.append((window, rec.get("url", ""), rec.get("title", ""),
                              text, rec.get("status"), rec.get("http"),
                              len(text.split())))
            cur.executemany("INSERT OR REPLACE INTO articles VALUES (?,?,?,?,?,?,?)", batch)
            counts["articles"] += len(batch)
        for f in sorted(window_dir.glob("gdelt_*.json")):
            try:
                arts = json.loads(f.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            rows = [(window, f.name, a.get("gdelt_rank"), a.get("url", ""),
                     a.get("domain", ""), a.get("title", ""), a.get("seendate", ""))
                    for a in arts]
            cur.executemany("INSERT INTO api_articles VALUES (?,?,?,?,?,?,?)", rows)
            counts["api_articles"] += len(rows)
    con.commit()
    con.close()
    return counts
