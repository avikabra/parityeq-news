"""The before/after digest screen: one page per user, same articles both sides."""
import html


def _age_label(hours):
    if hours < 1:
        return "under 1h old"
    if hours < 48:
        return f"{hours:.0f}h old"
    return f"{hours / 24:.1f}d old"


def _card(rank, row):
    return (
        f'<div class="card"><div class="rank">{rank}</div><div>'
        f'<div class="title">{html.escape(str(row["title"]))}</div>'
        f'<div class="meta">{html.escape(str(row["outlet"]))} &middot; {html.escape(str(row["lean"]))}'
        f' &middot; {html.escape(str(row["main_topic"]))} &middot; {_age_label(float(row["age_hours"]))}'
        f' &middot; {int(row["num_core_claims"])} shared claims</div>'
        f'</div></div>')


def _column(title, digest, order):
    cards = "".join(_card(i + 1, digest.iloc[idx]) for i, idx in enumerate(order))
    return f'<div class="col"><h2>{html.escape(title)}</h2>{cards}</div>'


def _metric_table(scores):
    cols = [("L (lean imbalance)", "lean_imbalance"), ("R (repetition, top 3)", "top3_repetition"),
            ("F (frame concentration)", "frame_concentration"), ("J (objective)", "objective_J"),
            ("Coverage (top 3)", "top3_claim_coverage"), ("Coverage (top 10)", "top10_claim_coverage"),
            ("Utility kept", "relevance_kept"), ("Freshness", "freshness"),
            ("Freshness (top 3)", "freshness_top3")]
    head = "".join(f"<th>{html.escape(name)}</th>" for name, _ in cols)
    body = ""
    for name, row in scores.iterrows():
        def fmt(key):
            v = row[key]
            if v != v:  # NaN, e.g. no shared claims in this digest set
                return "<td>n/a</td>"
            return f"<td>{v:.1%}</td>" if key in ("top3_claim_coverage", "top10_claim_coverage") else f"<td>{v:.3f}</td>"
        cells = "".join(fmt(key) for _, key in cols)
        body += f"<tr><td class='oname'>{html.escape(str(name))}</td>{cells}</tr>"
    return (f'<table><tr><th>Ordering</th>{head}</tr>{body}</table>'
            '<p class="note">L, R, F and J: lower is better. Coverage, utility kept and freshness: '
            'higher is better. J = L + R + F, computed on the top slots with exposure '
            'e(k) = 1 / log2(k+1).</p>')


def write_screen(path, user_name, display_date, digest, orders, scores):
    before = _column("Before — as ingested, no ordering", digest, orders["Before (ingested order)"])
    after = _column("After — ParityEQ ordering", digest, orders["Swap repair (ours)"])
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>ParityEQ News — your digest</title>
<style>
body {{ font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 24px; color: #1a1a1a; }}
h1 {{ font-size: 22px; margin-bottom: 2px; }} .sub {{ color: #666; margin-bottom: 18px; }}
.cols {{ display: flex; gap: 20px; align-items: flex-start; }}
.col {{ flex: 1; background: #fafafa; border: 1px solid #e3e3e3; border-radius: 10px; padding: 14px; }}
.col h2 {{ font-size: 15px; margin-top: 0; }}
.card {{ display: flex; gap: 10px; background: #fff; border: 1px solid #e8e8e8; border-radius: 8px;
        padding: 9px 11px; margin-bottom: 8px; }}
.rank {{ font-weight: 700; color: #b98a1e; min-width: 20px; }}
.title {{ font-weight: 600; font-size: 14px; }} .meta {{ color: #777; font-size: 12px; margin-top: 2px; }}
table {{ border-collapse: collapse; margin-top: 20px; font-size: 12.5px; }}
th, td {{ border: 1px solid #ddd; padding: 5px 8px; text-align: right; }}
th {{ background: #f2f2f2; }} .oname {{ text-align: left; font-weight: 600; }} .note {{ color: #777; font-size: 12px; }}
</style></head><body>
<h1>Your stories for the day</h1>
<div class="sub">{html.escape(display_date)} &middot; digest for {html.escape(user_name)} &middot;
same {len(digest)} articles on both sides, only the order changes</div>
<div class="cols">{before}{after}</div>
{_metric_table(scores)}
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path
