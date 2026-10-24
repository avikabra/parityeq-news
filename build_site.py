# Build the results site as ONE dashboard page: site/index.html.
#
#   python build_site.py
#
# For each results directory and each user the dashboard shows the scores for
# every ordering AND the ordering itself, article by article: the specific
# headlines in the exact slots each ordering puts them in. Before and Ours are
# shown first and highlighted; the baselines follow with their own article lists.

import csv
import html
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SITE = HERE / "site"

LABELS = {
    "synthetic": ("Pipeline demo (synthetic pool)", "Fake articles generated to check the code end to end. Not findings."),
    "window_A": ("Window A: Oct 1-3, 2026 (live)", "Live GDELT ingestion. Pool target: 500 articles per day, minimum 5 per topic per day, each (day, topic) pulled once and cached."),
    "window_B": ("Window B: Oct 10-12, 2026 (live)", "Live GDELT ingestion. Pool target: 500 articles per day, minimum 5 per topic per day, each (day, topic) pulled once and cached."),
}
USERS = {1: "User 1, Policy & Economy", 2: "User 2, Health & Tech", 3: "User 3, Courts & Climate"}
SCORE_COLS = [("ordering", "Ordering"), ("objective_J", "J"), ("lean_imbalance", "L"),
              ("repetition_all_slots", "R"), ("frame_concentration", "F"),
              ("top3_claim_coverage", "Top-3 coverage"), ("freshness", "Freshness"),
              ("relevance_kept", "Utility kept")]
ORDER_SHOW = ["Before (ingested order)", "Swap repair (ours)", "Newest first",
              "Utility sorted", "Label balance"]


def esc(s):
    return html.escape(str(s))


def fmt(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return esc(v)
    return f"{f:.3f}" if abs(f) < 10 else f"{f:.1f}"


def when(epoch_s):
    try:
        ts = float(epoch_s)
    except (TypeError, ValueError):
        return ""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%b %d, %H:%M UTC")


def read_csv(path):
    return list(csv.DictReader(open(path))) if path.exists() else []


def user_block(source, user_no):
    base = RESULTS / source
    scores = read_csv(base / f"user{user_no}_scores.csv")
    orders = read_csv(base / f"user{user_no}_orders.csv")
    digest = read_csv(base / f"user{user_no}_digest.csv")
    if not scores:
        return ""
    url_of = {(d["title"], d["domain"]): d.get("url", "") for d in digest}
    out = [f"<h3>{USERS[user_no]}</h3>"]
    out.append("<table class='scores'><tr>" + "".join(f"<th>{n}</th>" for _, n in SCORE_COLS) + "</tr>")
    for r in scores:
        cls = ' class="ours"' if r["ordering"].startswith("Swap repair") else ""
        out.append(f"<tr{cls}>" + "".join(f"<td>{fmt(r.get(k, ''))}</td>" for k, _ in SCORE_COLS) + "</tr>")
    out.append("</table>")

    if orders:
        before_pos = {r["title"] + "|" + r["domain"]: int(r["Before (ingested order)"])
                      for r in orders if r.get("Before (ingested order)")}
        out.append("<div class='orders'>")
        for name in ORDER_SHOW:
            if name not in orders[0]:
                continue
            ranked = sorted(orders, key=lambda r: int(r[name]))
            hl = " hl" if name.startswith(("Before", "Swap")) else ""
            out.append(f"<div class='ordercol{hl}'><h4>{esc(name)}</h4><ol>")
            for i, r in enumerate(ranked, start=1):
                key = r["title"] + "|" + r["domain"]
                move = ""
                if name.startswith("Swap") and key in before_pos and before_pos[key] != i:
                    d = before_pos[key] - i
                    move = f" <span class='move'>{'&#9650;' if d > 0 else '&#9660;'}{abs(d)}</span>"
                url = url_of.get((r["title"], r["domain"]), "")
                title = f"<a href='{esc(url)}'>{esc(r['title'])}</a>" if url else esc(r["title"])
                out.append(f"<li>{title}{move}<br><span class='meta'>{esc(r.get('outlet') or r['domain'])}"
                           f" &middot; {esc(r.get('lean', ''))} &middot; {when(r.get('seendate_epoch'))}</span></li>")
            out.append("</ol></div>")
        out.append("</div>")
        out.append("<p class='note'>Arrows in Ours show how far an article moved versus Before. "
                   "The Random row in the table is an average over 200 shuffles, so it has no single article list.</p>")
    return "\n".join(out)


def pool_line(source):
    md = RESULTS / source / "summary.md"
    if md.exists():
        for line in md.read_text().splitlines():
            if line.startswith("Pool:"):
                return esc(line)
    return ""


def main():
    SITE.mkdir(exist_ok=True)
    for old in SITE.glob("*"):
        if old.is_dir():
            import shutil
            shutil.rmtree(old)
        else:
            old.unlink()
    parts = ["""<!doctype html>
<html><head><meta charset="utf-8"><title>ParityEQ News — dashboard</title>
<style>
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 28px auto; max-width: 1240px; padding: 0 16px; color: #1a1a1a; }
h1 { font-size: 26px; margin-bottom: 4px; } .sub { color: #666; margin-bottom: 16px; }
table.scores { border-collapse: collapse; margin: 8px 0 14px; font-size: 14px; }
table.scores th, table.scores td { border: 1px solid #ddd; padding: 5px 9px; text-align: right; }
table.scores th:first-child, table.scores td:first-child { text-align: left; }
tr.ours { background: #fdf6e0; font-weight: 600; }
section { margin-bottom: 40px; } .note { color: #555; font-size: 13px; }
.orders { display: flex; gap: 14px; overflow-x: auto; padding-bottom: 6px; }
.ordercol { flex: 1 0 210px; background: #fafafa; border: 1px solid #e3e3e3; border-radius: 10px; padding: 10px 12px; }
.ordercol.hl { background: #fffdf4; border-color: #e6d48a; }
.ordercol h4 { margin: 2px 0 8px; font-size: 14px; }
.ordercol ol { margin: 0; padding-left: 20px; }
.ordercol li { font-size: 13px; margin-bottom: 9px; }
.ordercol .meta { color: #777; font-size: 11.5px; }
.move { color: #8a6d00; font-weight: 700; }
a { color: #14509e; text-decoration: none; } a:hover { text-decoration: underline; }
</style></head><body>
<h1>ParityEQ News — dashboard</h1>
<div class="sub">A minimum-bias daily news digest. CPSC 4640 Group 2: Avi Kabra, Snikitha Banda, Thomas Papavramidis.</div>
<p>For each reader, the digest is one screen of 10 stories for the day. <b>Before</b> is the order the
articles arrived in, with no intervention. <b>Ours</b> reorders the same 10 articles to minimise
J = L (lean imbalance) + R (claim repetition) + F (frame concentration in the top slots), subject to a
utility floor (topic fit &times; freshness, 24h half-life) and a top-3 claim coverage floor. Personalisation
chooses which stories a reader sees; it never chooses which side of a story they meet first.
Below, every ordering is shown with the specific articles it puts in each slot.</p>
<p>Code: <a href="https://github.com/avikabra/parityeq-news">github.com/avikabra/parityeq-news</a></p>
"""]
    for source in ["window_A", "window_B", "synthetic"]:
        if not (RESULTS / source).exists():
            continue
        title, note = LABELS.get(source, (source, ""))
        parts.append(f"<section><h2>{title}</h2><p class='note'>{note}</p><p class='note'>{pool_line(source)}</p>")
        for u in (1, 2, 3):
            parts.append(user_block(source, u))
        parts.append("</section>")
    parts.append("</body></html>")
    (SITE / "index.html").write_text("\n".join(parts))
    print("dashboard built:", SITE / "index.html")


if __name__ == "__main__":
    main()
