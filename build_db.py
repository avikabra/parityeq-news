"""Sync the working cache into the in-repo dataset store and rebuild the
local SQLite index. Run any time; also runs at the end of run_digest.py.

    .venv/bin/python build_db.py
"""
from pathlib import Path

from parityeq import store

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    copied = store.sync_cache_to_db(HERE)
    counts = store.build_sqlite(HERE)
    db_dir = HERE / "data" / "db"
    size = sum(f.stat().st_size for f in db_dir.rglob("*") if f.is_file())
    print(f"synced {copied} new/changed files into data/db/")
    print(f"store: {counts['candidates']:,} candidates, {counts['articles']:,} articles, "
          f"{counts['api_articles']:,} archived API articles; {size / 1e6:.1f} MB on disk")
    print(f"sqlite index: data/db/parityeq.sqlite")
