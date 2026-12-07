"""Tables and figures for the paper and slides, written to results/paper/."""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "paper"
_ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}


def latex_table(df, name, wrap=None):
    """Write df as a LaTeX tabular (text columns left, numbers right)."""
    def cell(x):
        return "".join(_ESC.get(ch, ch) for ch in str(x))
    align = "".join("r" if df[c].dtype.kind in "if" else "l" for c in df.columns)
    env = "tabular"
    if wrap is not None:
        pos = df.columns.get_loc(wrap)
        align = align[:pos] + "X" + align[pos+1:]
        env = "tabularx"
    width = r"{\linewidth}" if wrap is not None else ""
    lines = [r"\begin{%s}%s{%s}" % (env, width, align), r"\hline",
             " & ".join(cell(c) for c in df.columns) + r" \\", r"\hline"]
    lines += [" & ".join(cell(x) for x in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\hline", r"\end{%s}" % env]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def event_ranking_table(digests, name):
    """List each selected article once and show its position in each digest."""
    ranks = digests.pivot(index="url", columns="digest", values="position")
    articles = digests.drop_duplicates("url").set_index("url")[["title", "outlet", "lean"]]
    table = ranks.join(articles).sort_values(["first", "second"])
    for col in ("first", "second"):
        table[col] = table[col].astype("Int64").astype("string").fillna("--")
    table = table.rename(columns={"first": "Movement", "second": "Content", "title": "Headline",
                                  "outlet": "Outlet", "lean": "Lean"}).fillna("")
    latex_table(table, name, wrap="Headline")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def save(fig, name):
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
