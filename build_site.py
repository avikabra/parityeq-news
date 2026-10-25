# Build the results site as ONE dashboard page: site/index.html.
#
#   python build_site.py
#
# For each results directory and each user the dashboard shows the scores for
# every ordering AND the ordering itself, article by article: the specific
# headlines in the exact slots each ordering puts them in. Before and Ours are
# shown first and highlighted; the baselines follow with their own article lists.
# Design: simple, sleek, rounded. White cards on a soft grey page, pill chips
# for lean labels, circular rank badges, one amber accent reserved for Ours.

import csv
import html
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SITE = HERE / "site"

LABELS = {
    "synthetic": ("Demo · synthetic data", "Before: pool order, untouched."),
    "window_A": ("Window A · Oct 1–3, 2026 · Live (GDELT)", "Before: GDELT's own order (HybridRel relevance), untouched."),
    "window_B": ("Window B · Oct 10–12, 2026 · Live (GDELT)", "Before: GDELT's own order (HybridRel relevance), untouched."),
}
USERS = {1: "User 1 · Policy & Economy", 2: "User 2 · Health & Tech", 3: "User 3 · Courts & Climate"}
SCORE_COLS = [("ordering", "Ordering"), ("objective_J", "Objective J"),
              ("lean_imbalance", "Lean imbalance"), ("repetition_all_slots", "Claim repetition"),
              ("frame_concentration", "Frame concentration"),
              ("freshness", "Freshness"),
              ("relevance_kept", "Utility kept")]
FEED_COLS = [("ordering", "Ordering"), ("objective_J", "Objective J"),
             ("lean_imbalance", "Lean imbalance · top 10"),
             ("repetition_top100", "Claim repetition · top 100"),
             ("frame_concentration", "Frame concentration · top 3"),
             ("freshness", "Freshness"), ("relevance_kept", "Utility kept")]
SCOPE_FLAG = "Scope: tilt is measured on the political dimension only."
LABELS_NOTE = ("Labels are two-level: an article from a rated outlet carries that outlet's published "
               "AllSides rating (Left, Lean Left, Center, Lean Right, Right), matched by domain. "
               "An article from an unrated outlet carries an estimate from its own text, from a "
               "classifier trained on the rated outlets' articles; each article's loaded-language "
               "score also weights how strongly its label counts in the lean imbalance.")
ORDER_SHOW = ["Before (ingested order)", "Swap repair (ours)", "Newest first",
              "Utility sorted", "Label balance"]
LEAN_CLASS = {"Left": "l-left", "Lean Left": "l-lleft", "Center": "l-center",
              "Lean Right": "l-lright", "Right": "l-right"}

CSS = """
:root { --ink:#16181d; --mut:#6b7280; --line:#e7e9ee; --bg:#f3f4f6; --card:#ffffff;
        --amber:#b8860b; --amber-bg:#fff8e6; --amber-line:#ecd28a; --radius:20px; }
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
       margin: 0; background: var(--bg); color: var(--ink); -webkit-font-smoothing: antialiased; }
.topbar { position: sticky; top: 0; z-index: 5; background: rgba(255,255,255,.85); backdrop-filter: blur(10px);
          border-bottom: 1px solid var(--line); }
.topbar .in { max-width: 1280px; margin: 0 auto; padding: 12px 20px; display: flex; align-items: center; gap: 14px; }
.logo { font-weight: 800; letter-spacing: -.02em; font-size: 17px; }
.logo span { color: var(--amber); }
.topbar .tag { color: var(--mut); font-size: 13px; }
.wrap { max-width: 1280px; margin: 0 auto; padding: 26px 20px 60px; }
.hero { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
        padding: 26px 28px; box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 10px 30px rgba(16,24,40,.05); }
.hero h1 { font-size: 27px; margin: 0 0 6px; letter-spacing: -.02em; }
.hero .sub { color: var(--mut); font-size: 14px; margin-bottom: 12px; }
.hero p { font-size: 14.5px; line-height: 1.55; margin: 8px 0; max-width: 880px; }
a { color: #14509e; text-decoration: none; } a:hover { text-decoration: underline; }
section.src { margin-top: 34px; }
section.src > h2 { font-size: 20px; letter-spacing: -.01em; margin: 0 0 4px; }
.note { color: var(--mut); font-size: 13px; margin: 2px 0; }
.usercard { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
            padding: 22px 24px; margin-top: 18px;
            box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 10px 30px rgba(16,24,40,.05); }
.usercard h3 { font-size: 17px; margin: 0 0 12px; letter-spacing: -.01em; }
.twrap { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; margin-bottom: 18px; }
table.scores { border-collapse: collapse; width: 100%; font-size: 13.5px; }
table.scores th, table.scores td { padding: 8px 12px; text-align: right; }
table.scores th { background: #f8f9fb; color: var(--mut); font-weight: 600; font-size: 12px;
                  text-transform: uppercase; letter-spacing: .04em; }
table.scores td:first-child, table.scores th:first-child { text-align: left; }
table.scores tr + tr td { border-top: 1px solid var(--line); }
table.scores tr.ours td { background: var(--amber-bg); font-weight: 650; }
.orders { display: flex; gap: 14px; overflow-x: auto; padding: 2px 2px 10px; }
.ordercol { flex: 1 0 218px; background: #fbfbfc; border: 1px solid var(--line); border-radius: 16px; padding: 14px 14px 6px; }
.ordercol.hl { background: #fffdf6; border-color: var(--amber-line); box-shadow: 0 0 0 1px var(--amber-line) inset; }
.ordercol h4 { margin: 0 0 10px; font-size: 13px; display: flex; align-items: center; gap: 8px; }
.pilltag { font-size: 10px; font-weight: 700; letter-spacing: .06em; padding: 2.5px 8px; border-radius: 999px;
           background: #eceef1; color: #4b5563; }
.ordercol.hl .pilltag { background: var(--amber); color: #fff; }
.art { display: flex; gap: 9px; padding: 8px 0; }
.art + .art { border-top: 1px solid var(--line); }
.rank { flex: 0 0 auto; width: 21px; height: 21px; border-radius: 50%; background: #eceef1; color: #4b5563;
        font-size: 11.5px; font-weight: 700; display: flex; align-items: center; justify-content: center; margin-top: 1px; }
.ordercol.hl .rank { background: #f3e3ae; color: #7a5b00; }
.art .t { font-size: 13px; line-height: 1.4; }
.meta { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; margin-top: 4px; }
.chip { font-size: 10.5px; font-weight: 600; padding: 2px 8px; border-radius: 999px; background: #eceef1; color: #4b5563; }
.chip.l-left { background: #dbe7ff; color: #1d4ed8; } .chip.l-lleft { background: #e3f0ff; color: #2563eb; }
.chip.l-center { background: #eceef1; color: #4b5563; }
.chip.l-lright { background: #ffedd5; color: #c2620a; } .chip.l-right { background: #ffe0d6; color: #c2410c; }
.chip.src { background: transparent; border: 1px solid var(--line); color: var(--mut); font-weight: 500; }
.chip.when { background: transparent; color: var(--mut); font-weight: 500; padding-left: 0; }
.move { font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 999px; }
.move.up { background: #e3f6e8; color: #15803d; } .move.dn { background: #fdeaea; color: #b91c1c; }
.chip.major { background: #16181d; color: #fff; }
.labels { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
          padding: 18px 24px; margin-top: 34px; font-size: 13.5px; line-height: 1.55; color: #374151; }
.flag { display: inline-block; background: #fff8e6; border: 1px solid #ecd28a; color: #7a5b00;
        font-weight: 650; font-size: 13px; padding: 6px 12px; border-radius: 999px; margin: 6px 0 2px; }
.labels b { color: var(--ink); }
"""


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
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%b %d, %H:%M")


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
    imp_of = {}
    for d in digest:
        try:
            imp_of[(d["title"], d["domain"])] = float(d.get("importance") or 0)
        except ValueError:
            pass
    cols = FEED_COLS if source != "synthetic" else SCORE_COLS
    out = [f"<div class='usercard'><h3>{USERS[user_no]}</h3>"]
    out.append("<div class='twrap'><table class='scores'><tr>" +
               "".join(f"<th>{n}</th>" for _, n in cols) + "</tr>")
    for r in scores:
        cls = ' class="ours"' if r["ordering"].startswith("Swap repair") else ""
        label = {"Swap repair (ours)": "Ours", "Before (ingested order)": "Before",
                 "Random (average of 200)": "Random (avg of 200)"}.get(r["ordering"], r["ordering"])
        cells = [f"<td>{esc(label)}</td>"] + [f"<td>{fmt(r.get(k, ''))}</td>" for k, _ in cols[1:]]
        out.append(f"<tr{cls}>" + "".join(cells) + "</tr>")
    out.append("</table></div>")

    if orders:
        before_pos = {r["title"] + "|" + r["domain"]: int(r["Before (ingested order)"])
                      for r in orders if r.get("Before (ingested order)")}
        out.append("<div class='orders'>")
        for name in ORDER_SHOW:
            if name not in orders[0]:
                continue
            ranked = sorted(orders, key=lambda r: int(r[name]))[:10]
            is_before, is_ours = name.startswith("Before"), name.startswith("Swap")
            hl = " hl" if is_ours else ""
            tag = "<span class='pilltag'>OURS</span>" if is_ours else \
                  ("<span class='pilltag'>BEFORE</span>" if is_before else "")
            short = {"Before (ingested order)": "Before", "Swap repair (ours)": "Ours"}.get(name, name)
            out.append(f"<div class='ordercol{hl}'><h4>{esc(short)} {tag}</h4>")
            for i, r in enumerate(ranked, start=1):
                key = r["title"] + "|" + r["domain"]
                move = ""
                if is_ours and key in before_pos and before_pos[key] != i:
                    d = before_pos[key] - i
                    move = (f"<span class='move up'>&#9650; {d}</span>" if d > 0
                            else f"<span class='move dn'>&#9660; {-d}</span>")
                url = url_of.get((r["title"], r["domain"]), "")
                title = f"<a href='{esc(url)}'>{esc(r['title'])}</a>" if url else esc(r["title"])
                lean = r.get("lean", "")
                chip = f"<span class='chip {LEAN_CLASS.get(lean, '')}'>{esc(lean)}</span>" if lean else ""
                major = ("<span class='chip major'>Major story</span>"
                         if imp_of.get((r["title"], r["domain"]), 0) >= 0.7 else "")
                out.append(
                    f"<div class='art'><span class='rank'>{i}</span><div><div class='t'>{title}</div>"
                    f"<div class='meta'><span class='chip src'>{esc(r.get('outlet') or r['domain'])}</span>"
                    f"{chip}{major}<span class='chip when'>{when(r.get('seendate_epoch'))} UTC</span>{move}</div></div></div>")
            out.append("</div>")
        out.append("</div>")
    out.append("</div>")
    return "\n".join(out)


def events_block(source):
    base = RESULTS / source
    events = read_csv(base / "events.csv")
    orders = read_csv(base / "event_orders.csv")
    if not events:
        return ""
    out = ["<div class='usercard'><h3>Event view · one story at a time</h3>"]
    out.append("<div class='twrap'><table class='scores'><tr><th>Event</th><th>Articles</th>"
               "<th>Median account</th><th>Objective J · Before</th><th>Objective J · Ours</th>"
               "<th>Utility kept</th></tr>")
    for r in events[:8]:
        name = esc(r["name"])
        if len(name) > 70:
            name = name[:67] + "..."
        out.append(f"<tr><td>{name}</td><td>{r['articles']}</td><td>{esc(r['median_lean'])}</td>"
                   f"<td>{fmt(r['J_before'])}</td><td>{fmt(r['J_ours'])}</td>"
                   f"<td>{float(r['utility_kept']):.0%}</td></tr>")
    out.append("</table></div>")
    if orders:
        by_event = {}
        for r in orders:
            by_event.setdefault(r["event"], []).append(r)
        for ev_id, rows_ in by_event.items():
            title = esc(rows_[0]["name"])
            if len(title) > 70:
                title = title[:67] + "..."
            out.append(f"<h3 style='margin-top:18px'>{title}</h3>")
            before_pos = {r["title"] + "|" + r["domain"]: int(r["position_before"]) for r in rows_}
            out.append("<div class='orders'>")
            for name, key in (("Before", "position_before"), ("Ours", "position_ours")):
                ranked = sorted(rows_, key=lambda r: int(r[key]))[:6]
                is_ours = name == "Ours"
                hl = " hl" if is_ours else ""
                tag = "<span class='pilltag'>OURS</span>" if is_ours else "<span class='pilltag'>BEFORE</span>"
                out.append(f"<div class='ordercol{hl}'><h4>{name} {tag}</h4>")
                for i, r in enumerate(ranked, start=1):
                    k = r["title"] + "|" + r["domain"]
                    move = ""
                    if is_ours and k in before_pos and before_pos[k] != i:
                        d = before_pos[k] - i
                        move = (f"<span class='move up'>&#9650; {d}</span>" if d > 0
                                else f"<span class='move dn'>&#9660; {-d}</span>")
                    url = r.get("url", "")
                    t = f"<a href='{esc(url)}'>{esc(r['title'])}</a>" if url else esc(r["title"])
                    lean = r.get("lean", "")
                    chip = f"<span class='chip {LEAN_CLASS.get(lean, '')}'>{esc(lean)}</span>" if lean else ""
                    out.append(
                        f"<div class='art'><span class='rank'>{i}</span><div><div class='t'>{t}</div>"
                        f"<div class='meta'><span class='chip src'>{esc(r.get('outlet') or r['domain'])}</span>"
                        f"{chip}<span class='chip when'>{when(r.get('seendate_epoch'))} UTC</span>{move}</div></div></div>")
                out.append("</div>")
            out.append("</div>")
    out.append("</div>")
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
    parts = [f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ParityEQ News — dashboard</title><style>{CSS}</style></head><body>
<div class="topbar"><div class="in"><div class="logo">Parity<span>EQ</span> News</div>
<div class="tag">Minimum-bias daily feed</div></div></div>
<div class="wrap">
<div class="hero">
<h1>ParityEQ News</h1>
<div class="sub">CPSC 4640 · Group 2 · Avi Kabra, Snikitha Banda, Thomas Papavramidis</div>
</div>
"""]
    for source in ["window_A", "window_B", "synthetic"]:
        if not (RESULTS / source).exists():
            continue
        title, note = LABELS.get(source, (source, ""))
        parts.append(f"<section class='src'><h2>{title}</h2><p class='note'>{note}</p><p class='note'>{pool_line(source)}</p>")
        if source != "synthetic":
            parts.append(f"<p class='flag'>{SCOPE_FLAG}</p>")
        for u in (1, 2, 3):
            parts.append(user_block(source, u))
        parts.append(events_block(source))
        parts.append("</section>")
    parts.append(f"<div class='labels'><b>Labels.</b> {LABELS_NOTE}</div>")
    parts.append("<p class='note' style='margin-top:14px'>Code: "
                 "<a href='https://github.com/avikabra/parityeq-news'>github.com/avikabra/parityeq-news</a></p>")
    parts.append("</div></body></html>")
    (SITE / "index.html").write_text("\n".join(parts))
    print("dashboard built:", SITE / "index.html")


if __name__ == "__main__":
    main()
