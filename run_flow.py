"""The flow in docs/flow-diagram.png, run once a day for seven days.

Usage:
  python run_flow.py [--days 7]      (--days 1 runs a single day)
  python run_flow.py --event E4      (one pass on a single event of Window A)

Each day (Window A, then Window A7) is one pass of the flow. The day's pool
is every qualifying story among the stored articles first seen that day, under
the event view's qualification rule, each tagged with its main topic.
The first digest minimizes the article score plus the demographic group's
movement; the second minimizes the article score alone. People carry what
they read into the next day: their beliefs, the claims they have seen,
which articles they opened, and the interests they rewrite from those.
The demographic group reads each day's first digest. The evaluation group
runs as two copies: one reads every first digest, the other every second.

Movement on the day's story questions is excess shift, the distance from
where the full coverage (the whole day's pool) leaves the person. Movement on the fixed
ANES questions is distance from the person's own answers before day 1, so
it accumulates over the week. A graded response model turns every answer
into each person's position theta per day. Every model call is cached, so
a rerun after a crash replays finished work from the cache.

With --event, the pool is that one event's stored articles (the event view's
results/window_A/event_members.csv) and the flow runs once.

Output: results/flow/ (digests, answers, movement, events, theta, items,
summary.md) and the flow's paper tables and figures in results/paper/
(flow_*), or results/flow/event_<id>/ and results/paper/event_* with --event.
"""
import argparse
import csv
import glob
import json
import re
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

import config_digest as C
from event_view import cluster_events
from parityeq import flow, irt, llm, questionnaire, readers, scoring
from parityeq.collect import short_hash
from parityeq.pools import _attach_hybrid_lean

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "flow"
PREFIX = "flow"  # file prefix for the paper outputs
ANCHOR_PATH = HERE / "docs" / "anchor_battery.json"
EVENT_PATH = HERE / "docs" / "loop_questionnaires.json"
# ANES 7-point liberal-conservative self-placement, higher = more conservative:
# the one item whose direction sets theta's sign. Every other direction is fitted.
SIGN_ITEM = "V241177"
# For the up-front estimate only: digests the first search simulates per day
# (the stub run on the real pools: 5,361 over seven days) and seconds per call of a
# 4B model on a laptop.
SEARCH_DIGESTS_PER_DAY = 770
SECONDS_PER_CALL = 2.0


def day_list(n):
    out = []
    for w in ("A", "A7"):
        cfg = C.WINDOWS[w]
        out += [(w, d.strftime("%Y-%m-%d"))
                for d in pd.date_range(cfg["start"][:8], cfg["end"][:8])]
    return out[:n]


def headline(title):
    """A headline without its outlet suffix (" | News Radio 101", " - ABC Columbia"),
    so one wire story rerun by many stations counts as one headline."""
    return re.split(r"\s+[|\u2013\u2014-]\s+", title)[0].strip().lower()


def load_day(window, day):
    """Stage 1: the day's pool. Every stored article first seen that day (at
    least MIN_WORDS words) is clustered into stories with the event view's rule
    (at least a third of the headlines distinct and at least four, then one copy
    per headline and at least five left; the event view's floor of 8 articles
    per story was set for three-day windows). Each story takes the topic most
    of its articles carry, and the pool is every qualifying story, oldest
    first, with hybrid lean labels. The result is cached in data/cache/loop/.
    Returns the pool and [(topic, story articles)], largest story first."""
    tag = "%s_%s_%s_%s" % (day, C.FLOW_EMBEDDINGS, C.FLOW_STORY_THRESHOLD, C.EMBED_MODEL)
    path = HERE / "data" / "cache" / "loop" / (tag.replace(":", "-") + ".pkl")
    if path.exists():
        return pd.read_pickle(path)
    db = HERE / "data" / "db" / ("window_" + window)
    cand = pd.concat([pd.read_csv(f) for f in
                      sorted(glob.glob(str(db / ("bulk_candidates_%s_part*.csv" % day))))])
    cand = cand.sort_values("mentions", ascending=False).drop_duplicates("url")
    rows = []
    for url, seen in zip(cand["url"], cand["first_seen"]):
        path_t = db / "text" / (short_hash(url) + ".json")
        if not path_t.exists():
            continue
        a = json.loads(path_t.read_text())
        if a.get("status") != "ok" or not a.get("title") or \
                len((a.get("text") or "").split()) < C.MIN_WORDS:
            continue
        rows.append({"url": url, "title": a["title"], "text": a["text"],
                     "key": headline(a["title"]),
                     "seendate_epoch": datetime.strptime(str(int(seen)), "%Y%m%d%H%M%S")
                     .replace(tzinfo=timezone.utc).timestamp()})
    df = pd.DataFrame(rows)
    # The event view counts distinct headlines on the title column; give it the
    # suffix-free headline so station reruns of one wire story count once.
    thr = C.FLOW_STORY_THRESHOLD if C.FLOW_EMBEDDINGS else 0.5
    ev = cluster_events(df.assign(title=df["key"]), thr, min_size=5, embed=C.FLOW_EMBEDDINGS)
    stories = []
    for _, grp in ev.groupby("event"):
        grp = df.loc[grp.index].drop_duplicates("key")  # rows are most-mentioned first
        mains = [max(sh, key=sh.get) for sh in
                 (scoring.topic_shares(t, x) for t, x in zip(grp["title"], grp["text"]))
                 if sum(sh.values()) > 0]
        if len(grp) >= 5 and mains:
            stories.append((Counter(mains).most_common(1)[0][0],
                            grp.sort_values("seendate_epoch").to_dict("records")))
    stories.sort(key=lambda ts: -len(ts[1]))
    arts = (pd.concat([pd.DataFrame(st) for _, st in stories]).drop_duplicates("key")
            .sort_values("seendate_epoch").to_dict("records"))
    _attach_hybrid_lean(arts, str(HERE / "results" / ("window_" + window) / "pool.csv"),
                        str(db / "text"))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((arts, stories), path)
    return arts, stories


def load_event(event_id):
    """A single event's pool: every stored Window A article of that event
    with at least MIN_WORDS words, oldest first, as one story."""
    db = HERE / "data" / "db" / "window_A"
    members = pd.read_csv(HERE / "results" / "window_A" / "event_members.csv")
    arts = []
    for url, seen in members.loc[members["event"] == event_id, ["url", "seendate_epoch"]].values:
        path_t = db / "text" / (short_hash(url) + ".json")
        if not path_t.exists():
            continue
        a = json.loads(path_t.read_text())
        if len((a.get("text") or "").split()) >= C.MIN_WORDS:
            arts.append({"url": url, "title": a.get("title") or "", "text": a["text"],
                         "key": headline(a.get("title") or ""), "seendate_epoch": float(seen)})
    if not arts:
        raise SystemExit("no stored articles for event " + event_id)
    arts.sort(key=lambda a: a["seendate_epoch"])
    _attach_hybrid_lean(arts, str(HERE / "results" / "window_A" / "pool.csv"), str(db / "text"))
    return arts, [("event", arts)]


def anchors():
    return [{"id": a["id"], "question": a["question"], "options": a["options"],
             "contested": True} for a in json.loads(ANCHOR_PATH.read_text())]


def story_questions(day, k, arts):
    """Story k's contested questions (at most three), written once and kept in docs/."""
    store = json.loads(EVENT_PATH.read_text()) if EVENT_PATH.exists() else {}
    key = "%s|%d" % (day, k)
    if key not in store:
        qs = questionnaire.generate_questionnaire(arts)
        if not qs:
            raise SystemExit("questionnaire generation failed for " + key)
        store[key] = {"event": arts[0]["title"], "questions": qs}
        EVENT_PATH.write_text(json.dumps(store, indent=1))
    return [dict(q, id="event|%s|%d" % (key, i))
            for i, q in enumerate(store[key]["questions"]) if q["contested"]][:3]


def preflight():
    """Stop early, with the fix, if Ollama is down or a model is missing."""
    try:
        with urllib.request.urlopen(llm.OLLAMA_HOST + "/api/tags", timeout=5) as r:
            have = {m["name"] for m in json.load(r)["models"]}
    except Exception:
        raise SystemExit("Ollama is not answering at %s. Start it with: ollama serve"
                         % llm.OLLAMA_HOST)
    need = [C.DEMOGRAPHIC_MODEL, C.EVALUATION_MODEL, questionnaire.GENERATOR_MODEL, C.EMBED_MODEL]
    missing = [m for m in need if m not in have and m + ":latest" not in have]
    if missing:
        raise SystemExit("Pull the missing models first:\n" +
                         "\n".join("  ollama pull " + m for m in missing))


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
    fixed questions, and where the full coverage (the day's whole pool) leaves
    them on the day's story questions."""
    full = flow.reference(people, arts, cba, qs, model)
    return [s + f[n_anchor:] if f else None for s, f in zip(start, full)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--event", help="run once on this Window A event (e.g. E4)")
    args = ap.parse_args()
    global OUT, PREFIX
    if args.event:
        args.days, OUT, PREFIX = 1, OUT / ("event_" + args.event), "event_" + args.event
    preflight()
    days = [("A", args.event)] if args.event else day_list(args.days)
    A = anchors()
    G, H = C.DEMOGRAPHIC_SIZE, C.EVALUATION_SIZE
    r = 2 * C.FLOW_REFERENCE_ORDERS
    per_day = 4 + r * G + 2 * (r + 2) * H  # about four stories' questionnaires a day
    fixed = G + H + args.days * per_day
    search = args.days * SEARCH_DIGESTS_PER_DAY * 2 * G
    print("model calls, before retries: about %d fixed (%d before day 1, %d per day) plus "
          "%d for the searches (about %d simulated digests a day at %d calls each). At about "
          "%.0f s a call that is roughly %.0f hours; finished calls replay from the cache."
          % (fixed, G + H, per_day, search, SEARCH_DIGESTS_PER_DAY, 2 * G,
             SECONDS_PER_CALL, (fixed + search) * SECONDS_PER_CALL / 3600), flush=True)

    people = make_people(G + H, np.random.default_rng(C.SEED))
    demo, demo_start = flow.answer_before(people[:G], A, C.DEMOGRAPHIC_MODEL)
    evals, eval_start = flow.answer_before(people[G:], A, C.EVALUATION_MODEL)
    und = flow.undecided(eval_start, A)
    copies = {"first": list(evals), "second": list(evals)}
    answers = [(c, i, 0, q["id"], a) for c in copies for i, ans in enumerate(eval_start)
               for q, a in zip(A, ans) if a is not None]
    digests, moves, events = [], [], []
    for d, (window, day) in enumerate(days, start=1):
        arts, stories = load_event(day) if args.event else load_day(window, day)
        pool, cba = flow.article_pool(arts)
        qs = A + [q for k, (_, story) in enumerate(stories) for q in story_questions(day, k, story)]
        print("day %d (%s): pool of %d articles from %d stories" % (d, day, len(arts), len(stories)),
              flush=True)
        for topic, story in stories:
            print("  %s: %d articles, %s" % (topic, len(story), story[0]["title"]), flush=True)

        # Stages 2-5: the two digests, from the demographic group's current state.
        ref = reference(demo, demo_start, arts, cba, qs, len(A), C.DEMOGRAPHIC_MODEL)
        keep = [i for i, x in enumerate(ref) if x]
        first, total = flow.choose(arts, pool, cba, [demo[i] for i in keep],
                                   [ref[i] for i in keep], qs)
        second, _ = flow.choose(arts, pool, cba)
        events += [(d, day, topic, len(story), story[0]["title"], len(arts), total)
                   for topic, story in stories]

        # Carry forward: the demographic group reads the first digest.
        feed = [(arts[i], cba.get(i, [])) for i in first]
        demo = [readers.read_feed(p, feed, model=C.DEMOGRAPHIC_MODEL) or p for p in demo]

        # Stage 6: each evaluation copy reads its digest from its own state.
        done = {}  # both copies reading the same digest from the same states: one set of calls
        for name, digest in (("first", first), ("second", second)):
            digests += [(d, day, name, pos, arts[i]["title"], urlparse(arts[i]["url"]).netloc,
                         arts[i]["url"], arts[i].get("lean_article"))
                        for pos, i in enumerate(digest, 1)]
            cur = copies[name]
            sig = (tuple(digest), json.dumps(cur, sort_keys=True, default=str))
            if sig not in done:
                feed = [(arts[i], cba.get(i, [])) for i in digest]
                ref = reference(cur, eval_start, arts, cba, qs, len(A), C.EVALUATION_MODEL)
                new = [readers.read_feed(p, feed, model=C.EVALUATION_MODEL) for p in cur]
                done[sig] = (ref, new, [s and questionnaire.administer(s, qs, model=C.EVALUATION_MODEL)
                                        for s in new])
            ref, new, after = done[sig]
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
            ("digests", digests, ["day", "date", "digest", "position", "title", "outlet", "url",
                                  "lean"]),
            ("movement", moves, ["copy", "person", "day", "movement", "undecided"]),
            ("events", events, ["day", "date", "topic", "articles", "story", "pool",
                                "first_total_score"])):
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
        text.update({"event|%s|%d" % (key, i): q["question"]
                     for key, e in json.loads(EVENT_PATH.read_text()).items()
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
             "Each day runs the flow in docs/flow-diagram.png on a pool of every qualifying "
             "story that day. "
             "First digest: article score plus the demographic group's movement. Second: "
             "article score alone. Theta: one liberal (low) to conservative (high) scale "
             "from a graded response model over every answer. %d evaluation people were "
             "undecided before day 1." % n_und, "",
             "| Day | Date | Topic | Articles | Story | Pool |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += ["| %d | %s | %s | %d | %s | %d |" % (d, day, tp, n, t.replace("|", "/"), pool)
              for d, day, tp, n, t, pool, _ in events]
    # Main outcome: each person's week-mean movement, copy 1 minus copy 2 (paired).
    pm = mv.pivot_table(index="person", columns="copy", values="movement", aggfunc="mean")
    dm = (pm["first"] - pm["second"]).dropna()
    dmu = dm[dm.index.map(und) == True]
    lines += ["", "Paired movement difference (first minus second, mean over the week; "
              "negative = first digests kept readers closer to full coverage): "
              "everyone %s (n=%d), undecided %s (n=%d)" % (fmt(dm.mean()), len(dm),
                                                            fmt(dmu.mean()), len(dmu))]
    lines += ["", "| Copy | Theta drift, day 0 to %d, everyone | Absolute drift | Undecided |"
              % last, "| --- | --- | --- | --- |"]
    for name in ("first", "second"):
        x = drift[drift["copy"] == name]
        lines.append("| reads %s digests | %s | %s | %s |" % (
            name, fmt(x["drift"].mean()), fmt(x["drift"].abs().mean()),
            fmt(x.loc[x["undecided"] == True, "drift"].mean())))
    lines += ["", "Mean movement by day (0 to 1; story questions against full coverage, "
              "fixed questions against answers before day 1):", "", "```",
              mv.pivot_table(index="copy", columns="day", values="movement").round(3).to_string(),
              "```"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "summary.md")
    paper_outputs(digests, answers, th, mv, levels)


def paper_outputs(digests, answers, th, mv, levels):
    """The flow's paper tables and figures, in results/paper/."""
    from parityeq import paper
    dg = pd.DataFrame(digests, columns=["day", "date", "digest", "position", "title", "outlet",
                                        "url", "lean"])
    for (d, name), x in dg.groupby(["day", "digest"]):
        paper.latex_table(x[["position", "title", "outlet", "lean"]].rename(columns=str.capitalize),
                          "%s_digest_day%d_%s.tex" % (PREFIX, d, name))
    und = mv.groupby("person")["undecided"].first()
    wide = th.pivot_table(index=["copy", "person"], columns="day", values="theta")
    drift = wide.sub(wide[0], axis=0).reset_index()
    drift["undecided"] = drift["person"].map(und)
    days = [c for c in wide.columns]
    label = {"first": "reads first digests", "second": "reads second digests"}

    fig, ax = paper.figure()
    for name, color in (("first", "#6a4c9c"), ("second", "#34495e")):
        x = drift[drift["copy"] == name]
        ax.plot(days, x[days].mean(), color=color, marker="o", label=label[name] + ", everyone")
        u = x[x["undecided"] == True]
        if len(u):
            ax.plot(days, u[days].mean(), color=color, ls="--", marker="o",
                    label=label[name] + ", undecided")
    ax.axhline(0, color="#a0aec0", lw=0.8)
    ax.set_xlabel("Day")
    ax.set_ylabel("Mean theta change since day 0")
    ax.legend(frameon=False, fontsize=8)
    paper.save(fig, PREFIX + "_theta_drift.png")

    fig, ax = paper.figure()
    for name, color in (("first", "#6a4c9c"), ("second", "#34495e")):
        m = mv[mv["copy"] == name].groupby("day")["movement"].mean()
        ax.plot(m.index, m.values, color=color, marker="o", label=label[name])
    ax.set_xlabel("Day")
    ax.set_ylabel("Mean movement (0 to 1)")
    ax.legend(frameon=False, fontsize=8)
    paper.save(fig, PREFIX + "_movement.png")

    a0 = pd.DataFrame(answers, columns=["copy", "person", "day", "item", "answer"])
    a0 = a0[(a0["copy"] == "first") & (a0["day"] == 0)].copy()
    k = a0["item"].map(lambda j: levels.get(j, questionnaire.SCALE))
    a0["dist"] = (a0["answer"] - (1 + k) / 2).abs() / (k - 1)
    fig, ax = paper.figure()
    ax.hist(a0.groupby("person")["dist"].mean(), bins=20, color="#2e7d32")
    ax.axvline(1 / 9, color="#b8860b", ls="--", label="undecided cutoff")
    ax.set_xlabel("Mean distance from the midpoint before day 1 (share of each scale)")
    ax.set_ylabel("Evaluation readers")
    ax.legend(frameon=False, fontsize=8)
    paper.save(fig, PREFIX + "_midpoint_hist.png")

    last = days[-1]
    pair = drift.pivot_table(index="person", columns="copy", values=last).dropna()
    fig, ax = paper.figure()
    ax.scatter(pair["first"], pair["second"], s=14, color="#34495e")
    lim = [min(pair.min().min(), 0), max(pair.max().max(), 0)]
    ax.plot(lim, lim, color="#a0aec0", lw=0.8)
    ax.set_xlabel("Theta change by day %d, reading first digests" % last)
    ax.set_ylabel("Theta change, reading second digests")
    paper.save(fig, PREFIX + "_drift_scatter.png")


if __name__ == "__main__":
    main()
