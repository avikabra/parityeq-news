"""The flow in docs/flow-diagram.png, run once a day for seven days.

Usage:
  python run_loop.py [--days 7]

Each day (Window A, then Window A7) is one pass of the flow. The day's
event is its largest story among the stored articles first seen that day.
The first digest minimizes the article score plus the demographic group's
movement; the second minimizes the article score alone. People carry what
they read into the next day: their beliefs, the claims they have seen,
which articles they opened, and the interests they rewrite from those.
The demographic group reads each day's first digest. The evaluation group
runs as two copies: one reads every first digest, the other every second.

Movement on the day's event questions is excess shift, the distance from
where the event's full coverage leaves the person. Movement on the fixed
ANES questions is distance from the person's own answers before day 1, so
it accumulates over the week. A graded response model turns every answer
into each person's position theta per day. Every model call is cached, so
a rerun after a crash replays finished work from the cache.

Output: results/loop/ (digests, answers, movement, events, theta, items,
summary.md).
"""
import argparse
import csv
import glob
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config_digest as C
from event_view import story_labels
from parityeq import flow, irt, questionnaire, readers
from parityeq.collect import short_hash
from parityeq.pools import _attach_hybrid_lean

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "loop"
ANCHOR_PATH = HERE / "docs" / "anchor_battery.json"
EVENT_PATH = HERE / "docs" / "loop_questionnaires.json"
# ANES 7-point liberal-conservative self-placement, higher = more conservative:
# the one item whose direction sets theta's sign. Every other direction is fitted.
SIGN_ITEM = "V241177"


def day_list(n):
    out = []
    for w in ("A", "A7"):
        cfg = C.WINDOWS[w]
        out += [(w, d.strftime("%Y-%m-%d"))
                for d in pd.date_range(cfg["start"][:8], cfg["end"][:8])]
    return out[:n]


def load_event(window, day):
    """Stage 1: the day's largest story among every stored article first seen
    that day (at least MIN_WORDS words, one copy per headline), oldest first,
    each with its hybrid lean label."""
    db = HERE / "data" / "db" / ("window_" + window)
    cand = pd.concat([pd.read_csv(f) for f in
                      sorted(glob.glob(str(db / ("bulk_candidates_%s_part*.csv" % day))))])
    cand = cand.sort_values("mentions", ascending=False).drop_duplicates("url")
    rows = []
    for url, seen in zip(cand["url"], cand["first_seen"]):
        path = db / "text" / (short_hash(url) + ".json")
        if not path.exists():
            continue
        a = json.loads(path.read_text())
        if a.get("status") != "ok" or not a.get("title") or \
                len((a.get("text") or "").split()) < C.MIN_WORDS:
            continue
        rows.append({"url": url, "title": a["title"], "text": a["text"],
                     "seendate_epoch": datetime.strptime(str(int(seen)), "%Y%m%d%H%M%S")
                     .replace(tzinfo=timezone.utc).timestamp()})
    df = pd.DataFrame(rows).drop_duplicates("title").reset_index(drop=True)
    labels = story_labels(df)
    biggest = pd.Series(labels).value_counts().sort_index().idxmax()  # ties: lowest label
    arts = df[labels == biggest].sort_values("seendate_epoch").to_dict("records")
    _attach_hybrid_lean(arts, str(HERE / "results" / ("window_" + window) / "pool.csv"),
                        str(db / "text"))
    return arts


def anchors():
    return [{"id": a["id"], "question": a["question"], "options": a["options"],
             "contested": True} for a in json.loads(ANCHOR_PATH.read_text())]


def event_questions(day, arts):
    """The day's event questionnaire, written once and kept in docs/."""
    store = json.loads(EVENT_PATH.read_text()) if EVENT_PATH.exists() else {}
    if day not in store:
        qs = questionnaire.generate_questionnaire(arts)
        if not qs:
            raise SystemExit("questionnaire generation failed for " + day)
        store[day] = {"event": arts[0]["title"], "questions": qs}
        EVENT_PATH.write_text(json.dumps(store, indent=1))
    return [dict(q, id="event|%s|%d" % (day, i))
            for i, q in enumerate(store[day]["questions"])]


def make_people(n, rng):
    """Stage 1's simulated people, each starting from one of the three USERS
    interest profiles, which they rewrite as they read."""
    people = flow.make_people(n, rng, subject="the news")
    for i, p in enumerate(people):
        p["affinity"] = dict(C.USERS[i % len(C.USERS)]["affinity"])
        top = sorted(p["affinity"], key=p["affinity"].get, reverse=True)
        p["interests_start"] = p["interests"] = (
            "You follow %s and %s most closely, and %s somewhat." % tuple(top[:3]))
    return people


def reference(people, start, arts, cba, qs, n_anchor, model):
    """Each person's reference answers: their own answers before day 1 on the
    fixed questions, and where the event's full coverage leaves them on the
    day's event questions."""
    full = flow.reference(people, arts, cba, qs, model)
    return [s + f[n_anchor:] if f else None for s, f in zip(start, full)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args()
    days = day_list(args.days)
    A = anchors()
    G, H = C.DEMOGRAPHIC_SIZE, C.EVALUATION_SIZE
    r = 2 * C.FLOW_REFERENCE_ORDERS
    per_day = 1 + r * G + 2 * (r + 2) * H
    print("model calls, before retries: about %d fixed (%d before day 1, %d per day), "
          "plus %d per digest the first search simulates (E4's search simulated 97)"
          % (G + H + args.days * per_day, G + H, per_day, 2 * G), flush=True)

    people = make_people(G + H, np.random.default_rng(C.SEED))
    demo, demo_start = flow.answer_before(people[:G], A, C.DEMOGRAPHIC_MODEL)
    evals, eval_start = flow.answer_before(people[G:], A, C.EVALUATION_MODEL)
    und = flow.undecided(eval_start, A)
    copies = {"first": list(evals), "second": list(evals)}
    answers = [(c, i, 0, q["id"], a) for c in copies for i, ans in enumerate(eval_start)
               for q, a in zip(A, ans) if a is not None]
    digests, moves, events = [], [], []
    for d, (window, day) in enumerate(days, start=1):
        arts = load_event(window, day)
        pool, cba = flow.article_pool(arts)
        qs = A + event_questions(day, arts)
        print("day %d (%s): %d articles, %s" % (d, day, len(arts), arts[0]["title"]), flush=True)

        # Stages 2-5: the two digests, from the demographic group's current state.
        ref = reference(demo, demo_start, arts, cba, qs, len(A), C.DEMOGRAPHIC_MODEL)
        keep = [i for i, x in enumerate(ref) if x]
        first, total = flow.choose(arts, pool, cba, [demo[i] for i in keep],
                                   [ref[i] for i in keep], qs)
        second, _ = flow.choose(arts, pool, cba)
        events.append((d, day, len(arts), arts[0]["title"], total))

        # Carry forward: the demographic group reads the first digest.
        feed = [(arts[i], cba.get(i, [])) for i in first]
        demo = [readers.read_feed(p, feed, model=C.DEMOGRAPHIC_MODEL) or p for p in demo]

        # Stage 6: each evaluation copy reads its digest from its own state.
        for name, digest in (("first", first), ("second", second)):
            digests += [(d, day, name, pos, arts[i]["title"], arts[i]["url"],
                         arts[i].get("lean_article")) for pos, i in enumerate(digest, 1)]
            feed = [(arts[i], cba.get(i, [])) for i in digest]
            cur = copies[name]
            ref = reference(cur, eval_start, arts, cba, qs, len(A), C.EVALUATION_MODEL)
            new = [readers.read_feed(p, feed, model=C.EVALUATION_MODEL) for p in cur]
            after = [s and questionnaire.administer(s, qs, model=C.EVALUATION_MODEL) for s in new]
            copies[name] = [s or p for s, p in zip(new, cur)]
            moves += [(name, i, d, m, u) for i, (m, u) in
                      enumerate(zip(flow.shift(ref, after, qs), und))]
            answers += [(name, i, d, q["id"], a) for i, ans in enumerate(after) if ans
                        for q, a in zip(qs, ans) if a is not None]
    write(answers, digests, moves, events, A, sum(und))


def write(answers, digests, moves, events, A, n_und):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows, header in (
            ("answers", answers, ["copy", "person", "day", "item", "answer"]),
            ("digests", digests, ["day", "date", "digest", "position", "title", "url", "lean"]),
            ("movement", moves, ["copy", "person", "day", "movement", "undecided"]),
            ("events", events, ["day", "date", "articles", "event", "first_total_score"])):
        with open(OUT / (name + ".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    levels = {q["id"]: questionnaire.levels(q) for q in A}
    theta, items = irt.fit([((c, p, d), j, x) for c, p, d, j, x in answers],
                           lambda j: levels.get(j, questionnaire.SCALE), SIGN_ITEM)
    th = pd.DataFrame([(c, p, d, t) for (c, p, d), t in theta.items()],
                      columns=["copy", "person", "day", "theta"])
    th.to_csv(OUT / "theta.csv", index=False)
    text = {q["id"]: q["question"] for q in A}
    if EVENT_PATH.exists():
        text.update({"event|%s|%d" % (day, i): q["question"]
                     for day, e in json.loads(EVENT_PATH.read_text()).items()
                     for i, q in enumerate(e["questions"])})
    pd.DataFrame([(j, text.get(j, ""), a) for j, (a, _) in items.items()],
                 columns=["item", "question", "a"]).to_csv(OUT / "items.csv", index=False)

    mv = pd.DataFrame(moves, columns=["copy", "person", "day", "movement", "undecided"])
    und = mv.groupby("person")["undecided"].first()
    wide = th.pivot_table(index=["copy", "person"], columns="day", values="theta")
    last = wide.columns.max()
    drift = (wide[last] - wide[0]).rename("drift").reset_index()
    drift["undecided"] = drift["person"].map(und)

    def fmt(x):
        return "n/a" if pd.isna(x) else "%+.3f" % x

    lines = ["# Seven-day flow", "",
             "Each day runs the flow in docs/flow-diagram.png on that day's largest story. "
             "First digest: article score plus the demographic group's movement. Second: "
             "article score alone. Theta: one liberal (low) to conservative (high) scale "
             "from a graded response model over every answer. %d evaluation people were "
             "undecided before day 1." % n_und, "",
             "| Day | Date | Articles | Event |", "| --- | --- | --- | --- |"]
    lines += ["| %d | %s | %d | %s |" % (d, day, n, t.replace("|", "/"))
              for d, day, n, t, _ in events]
    lines += ["", "| Copy | Theta drift, day 0 to %d, everyone | Undecided |" % last,
              "| --- | --- | --- |"]
    for name in ("first", "second"):
        x = drift[drift["copy"] == name]
        lines.append("| reads %s digests | %s | %s |" % (
            name, fmt(x["drift"].mean()), fmt(x.loc[x["undecided"] == True, "drift"].mean())))
    lines += ["", "Mean movement by day (0 to 1; event questions against full coverage, "
              "fixed questions against answers before day 1):", "", "```",
              mv.pivot_table(index="copy", columns="day", values="movement").round(3).to_string(),
              "```"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "summary.md")


if __name__ == "__main__":
    main()
