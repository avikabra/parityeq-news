# Build the static results site into site/ from whatever runs exist in results/.
#
#   python build_site.py
#
# One section per results directory. Synthetic is labelled as a pipeline demo,
# never as findings. Each user gets a full table across all six orderings plus
# a link to their before/after screen.

import csv
import html
import shutil
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SITE = HERE / "site"

LABELS = {
    "synthetic": ("Pipeline demo (synthetic pool)", "Fake articles generated to check the code end to end. Not findings."),
    "window_A": ("Window A: Oct 1-3, 2026 (live)", "Live GDELT ingestion, digest as of Oct 3, 11:59pm ET."),
    "window_B": ("Window B: Oct 10-12, 2026 (live)", "Live GDELT ingestion, digest as of Oct 12, 11:59pm ET."),
}

USERS = {1: "User 1, Policy & Economy", 2: "User 2, Health & Tech", 3: "User 3, Courts & Climate"}
COLS = [("ordering", "Ordering"), ("objective_J", "J"), ("lean_imbalance", "L"),
        ("repetition_all_slots", "R"), ("frame_concentration", "F"),
        ("top3_claim_coverage", "Top-3 coverage"), ("freshness", "Freshness"),
        ("relevance_kept", "Utility kept")]


def fmt(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return html.escape(str(v))
    return f"{f:.3f}" if abs(f) < 10 else f"{f:.1f}"


def user_block(source, user_no):
    scores = RESULTS / source / f"user{user_no}_scores.csv"
    if not scores.exists():
        return ""
    rows = list(csv.DictReader(open(scores)))
    out = [f"<h3>{USERS[user_no]}</h3>", "<table><tr>"]
    out += [f"<th>{name}</th>" for _, name in COLS]
    out.append("</tr>")
    for r in rows:
        cls = ' class="ours"' if r["ordering"].startswith("Swap repair") else ""
        out.append(f"<tr{cls}>")
        for key, _ in COLS:
            out.append(f"<td>{fmt(r.get(key, ''))}</td>")
        out.append("</tr>")
    out.append("</table>")
    screen = SITE / source / f"user{user_no}.html"
    if (RESULTS / source / f"user{user_no}_screen.html").exists():
        screen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RESULTS / source / f"user{user_no}_screen.html", screen)
        out.append(f'<p><a href="{source}/user{user_no}.html">See the before / after screen</a></p>')
    return "\n".join(out)


def main():
    if SITE.exists():
        shutil.rmtree(SITE)
    SITE.mkdir()
    parts = ["""<!doctype html>
<html><head><meta charset="utf-8"><title>ParityEQ News — results</title>
<style>
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 28px auto; max-width: 880px; padding: 0 16px; color: #1a1a1a; }
h1 { font-size: 26px; margin-bottom: 4px; } .sub { color: #666; margin-bottom: 20px; }
table { border-collapse: collapse; margin: 8px 0 4px; font-size: 14px; }
th, td { border: 1px solid #ddd; padding: 5px 9px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
tr.ours { background: #fdf6e0; font-weight: 600; }
section { margin-bottom: 36px; } .note { color: #555; font-size: 14px; }
</style></head><body>
<h1>ParityEQ News</h1>
<div class="sub">A minimum-bias daily news digest. CPSC 4640 Group 2: Avi Kabra, Snikitha Banda, Thomas Papavramidis.</div>
<p>For each reader, the digest is one screen of 10 stories for the day. <b>Before</b> is the order the
articles arrived in, with no intervention. <b>Ours</b> reorders the same 10 articles to minimise
J = L (lean imbalance) + R (claim repetition) + F (frame concentration in the top slots), subject to a
utility floor (topic fit &times; freshness, 24h half-life) and a top-3 claim coverage floor. Personalisation
chooses which stories a reader sees; it never chooses which side of a story they meet first.</p>
<p>Code: <a href="https://github.com/avikabra/parityeq-news">github.com/avikabra/parityeq-news</a></p>
"""]
    for source in ["window_A", "window_B", "synthetic"]:
        d = RESULTS / source
        if not d.exists():
            continue
        title, note = LABELS.get(source, (source, ""))
        parts.append(f'<section><h2>{title}</h2><p class="note">{note}</p>')
        for u in (1, 2, 3):
            parts.append(user_block(source, u))
        parts.append("</section>")
    parts.append("</body></html>")
    (SITE / "index.html").write_text("\n".join(parts))
    print("site built:", SITE / "index.html")


if __name__ == "__main__":
    main()
