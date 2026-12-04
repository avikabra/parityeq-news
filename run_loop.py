"""The seven-day loop: personalized feeds whose simulated readers carry what
they read, believe and come to prefer into the next day's ranking.

Usage:
  python run_loop.py [--days 7]

Each day (Window A then Window A7), every held-out reader in every arm is
assigned to the nearest of the three interest segments (config USERS); one
feed per segment is ranked from that day's 500-article pool and the reader
reads its top DIGEST_SIZE articles. Arms:
  engagement  utility order under the segment's learned interests
  content     swap repair on the feed objective J with its floors
  full        J plus lambda times the excess shift of a demographic panel
  control     readers read nothing
Every reader answers the fixed battery (docs/anchor_battery.json), the
week's topic battery and the questions for the stories in their feed every
day; a graded response model turns the answers into each reader's position
theta per day. Every model call is cached, so a rerun after a crash replays
finished work from the cache.

Output: results/loop/ (per arm: answers, feeds, interests; theta.csv,
items.csv, summary.md).
"""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config_digest as C
from event_view import story_labels
from parityeq import digest, flow, irt, questionnaire, readers
from parityeq.collect import short_hash

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "loop"
ANCHOR_PATH = HERE / "docs" / "anchor_battery.json"
TOPIC_PATH = HERE / "docs" / "topic_batteries.json"
EVENT_PATH = HERE / "docs" / "event_batteries.json"
ARMS = ["engagement", "content", "full", "control"]
TOPIC_ITEMS = 3   # contested questions kept per topic battery
STORY_ITEMS = 3   # contested questions kept per story
EVENT_ITEMS = 12  # story questions a reader answers per day, in feed order
LAMBDA = C.FLOW_WEIGHTS["movement"]
# ANES 7-point liberal-conservative self-placement, higher = more conservative:
# the one item whose direction sets theta's sign. Every other direction is fitted.
SIGN_ITEM = "V241177"


def load_days(n):
    # The prepared pools are this repo's own committed files (run_digest.py).
    arts = pd.concat([pd.read_pickle(HERE / "data" / "db" / f"prepared_window_{w}.pkl")["articles"]
                      for w in ("A", "A7")], ignore_index=True)
    return [(d, arts[arts["pool_day"] == d].reset_index(drop=True))
            for d in sorted(arts["pool_day"].unique())[:n]]


def describe(aff):
    top = sorted(aff, key=aff.get, reverse=True)
    return "You follow %s and %s most closely, and %s somewhat." % tuple(top[:3])


def make_readers(n, rng):
    """Personas with one of the three USERS interest profiles each."""
    people = flow.make_people(n, rng, subject="the news")
    for i, p in enumerate(people):
        p["affinity"] = dict(C.USERS[i % len(C.USERS)]["affinity"])
        p["interests_start"] = p["interests"] = describe(p["affinity"])
    return people


def make_panels(rng):
    """The optimization panel G that the full arm's search consults, one
    list of personas per interest segment. The only place G is built."""
    panels = [make_readers(C.DEMOGRAPHIC_SIZE, rng) for _ in C.USERS]
    for s, panel in enumerate(panels):
        for p in panel:
            p["affinity"] = dict(C.USERS[s]["affinity"])
            p["interests_start"] = p["interests"] = describe(p["affinity"])
    return panels


def segment(aff):
    vec = np.array([aff[t] for t in C.TOPICS])
    return int(np.argmin([np.linalg.norm(vec - [u["affinity"][t] for t in C.TOPICS])
                          for u in C.USERS]))


def cached(path, key, make, n):
    """One generated battery per key (its first n contested questions), kept
    in a JSON file for the week."""
    store = json.loads(path.read_text()) if path.exists() else {}
    if key not in store:
        store[key] = [q for q in make() or [] if q["contested"]][:n]
        path.write_text(json.dumps(store, indent=1))
    return store[key]


def base_questions(first_day):
    qs = [{"id": a["id"], "question": a["question"], "options": a["options"], "contested": True}
          for a in json.loads(ANCHOR_PATH.read_text())]
    for t in C.TOPICS:
        arts = first_day[first_day["main_topic"] == t].sort_values("importance", ascending=False)
        battery = cached(TOPIC_PATH, t, lambda: questionnaire.generate_questionnaire(
            arts.to_dict("records"), topic=t), TOPIC_ITEMS)
        qs += [dict(q, id="topic|%s|%d" % (t, i)) for i, q in enumerate(battery)]
    return qs


class Day:
    """One day's pool, its stories and their questions."""

    def __init__(self, label, df):
        self.label, self.df = label, df
        self.end = datetime.strptime(label, "%Y-%m-%d").replace(
            hour=23, minute=59, second=59, tzinfo=timezone.utc).timestamp()
        self.story = story_labels(df)
        self.members = pd.Series(range(len(df))).groupby(self.story).apply(list).to_dict()
        self.row_of = {u: i for i, u in enumerate(df["url"])}

    def items(self, idx):
        arts = self.df.iloc[list(idx)].to_dict("records")
        _, cba = flow.article_pool(arts)
        return arts, cba

    def feed(self, idx):
        arts, cba = self.items(idx)
        return [(a, cba.get(i, [])) for i, a in enumerate(arts)]

    def stories(self, idx):
        """Stories of a top-k, in feed order, that more than one article covers."""
        out = []
        for i in idx:
            s = self.story[i]
            if s not in out and len(self.members[s]) > 1:
                out.append(s)
        return out

    def event_questions(self, idx):
        qs = []
        for s in self.stories(idx):
            arts = self.df.iloc[self.members[s]].to_dict("records")
            key = short_hash(min(a["url"] for a in arts))
            qs += [dict(q, id="event|%s|%d" % (key, i)) for i, q in
                   enumerate(cached(EVENT_PATH, key, lambda: questionnaire.generate_questionnaire(arts),
                                    STORY_ITEMS))]
        return qs[:EVENT_ITEMS]


def rank(day, arm, aff, panel, base):
    """Top DIGEST_SIZE day indices for one segment, and the relevance kept."""
    band, _, orders, _, info, _ = digest.build_user_feed(day.df, {"affinity": aff}, day.end)
    ev, k = info["evaluator"], C.DIGEST_SIZE
    to_day = [day.row_of[u] for u in band["url"]]
    util = orders["Utility sorted"]
    order = util if arm == "engagement" else orders["Swap repair (ours)"]
    if arm == "full":
        memo, refs = {}, {}

        def shift(o):
            top = tuple(to_day[i] for i in o[:k])
            if top not in memo:
                stories = frozenset(day.stories(top))
                qs = base + day.event_questions(top)
                if stories not in refs:
                    cover = sorted({i for s in stories for i in day.members[s]} | set(top))
                    arts, cba = day.items(cover)
                    refs[stories] = flow.reference(panel, arts, cba, qs, C.DEMOGRAPHIC_MODEL)
                after = flow.read_and_answer(panel, day.feed(top), qs, C.DEMOGRAPHIC_MODEL)
                memo[top] = flow.mean(flow.shift(refs[stories], after, qs))
                print("    simulated slate %d (story sets %d)" % (len(memo), len(refs)), flush=True)
            m = memo[top]
            # Nobody parsed counts as the most shift, so a failed slate never wins.
            return 1.0 if m is None else m

        order, _ = flow.bound_search(list(order), k, ev.cost,
                                     lambda o: ev.cost(o) + LAMBDA * shift(o))
    kept = ev.relevance10(order) / ev.relevance10(util)
    return [to_day[i] for i in order[:k]], kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args()
    days = [Day(d, df) for d, df in load_days(args.days)]
    base = base_questions(days[0].df)
    rng = np.random.default_rng(C.SEED)
    G, H = C.DEMOGRAPHIC_SIZE, C.EVALUATION_SIZE
    panels = make_panels(rng)
    held = make_readers(H, rng)
    stories = sum(sum(len(m) > 1 for m in d.members.values()) for d in days)
    print("model calls, before retries: about %d fixed (%d battery generations at most, "
          "%d day-0 answers, %d per day), plus 2 x %d per slate the search simulates "
          "and %d per new set of stories it meets"
          % (len(C.TOPICS) + stories + H + args.days * (7 * H + 3 * G),
             len(C.TOPICS) + stories, H, 7 * H + 3 * G, G, 2 * C.FLOW_REFERENCE_ORDERS * G),
          flush=True)

    pre = [questionnaire.administer(p, base, model=C.EVALUATION_MODEL) for p in held]
    state = {arm: [dict(p) for p in held] for arm in ARMS}
    answers = [(arm, i, 0, q["id"], a) for arm in ARMS for i, ans in enumerate(pre) if ans
               for q, a in zip(base, ans) if a is not None]
    feeds, interests, kept_rows = [], [], []
    for d, day in enumerate(days, start=1):
        print("day %d (%s)" % (d, day.label), flush=True)
        for arm in ARMS:
            seen = [[] for _ in held]
            if arm != "control":
                segs = [segment(s["affinity"]) for s in state[arm]]
                for g in sorted(set(segs)):
                    who = [i for i, x in enumerate(segs) if x == g]
                    aff = {t: float(np.mean([state[arm][i]["affinity"][t] for i in who]))
                           for t in C.TOPICS}
                    top, kept = rank(day, arm, aff, panels[g], base)
                    kept_rows.append((arm, d, g, kept))
                    feeds += [(arm, d, g, pos, day.df["title"][i], day.df["url"][i],
                               day.df["lean_article"][i]) for pos, i in enumerate(top, 1)]
                    items = day.feed(top)
                    if arm == "full":
                        panels[g] = [readers.read_feed(p, items, model=C.DEMOGRAPHIC_MODEL) or p
                                     for p in panels[g]]
                    for i in who:
                        new = readers.read_feed(state[arm][i], items, model=C.EVALUATION_MODEL)
                        if new:
                            state[arm][i] = new
                        seen[i] = top
            for i, s in enumerate(state[arm]):
                qs = base + (day.event_questions(seen[i]) if seen[i] else [])
                ans = questionnaire.administer(s, qs, model=C.EVALUATION_MODEL) or []
                answers += [(arm, i, d, q["id"], a) for q, a in zip(qs, ans) if a is not None]
                interests.append((arm, i, d, s.get("interests", ""), json.dumps(s["affinity"]),
                                  json.dumps(s.get("opened", []))))
    write(answers, feeds, interests, kept_rows, base)


def entropy(aff):
    w = np.array(list(aff.values()), dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
    return float(-(w[w > 0] * np.log(w[w > 0])).sum())


def write(answers, feeds, interests, kept_rows, base):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows, header in (
            ("answers", answers, ["arm", "reader", "day", "item", "answer"]),
            ("feeds", feeds, ["arm", "day", "segment", "position", "title", "url", "lean"]),
            ("interests", interests, ["arm", "reader", "day", "interests", "topic_weights", "opened"]),
            ("relevance", kept_rows, ["arm", "day", "segment", "relevance_kept"])):
        with open(OUT / (name + ".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    levels = {q["id"]: questionnaire.levels(q) for q in base}
    theta, items = irt.fit([((a, r, d), q, x) for a, r, d, q, x in answers],
                           lambda j: levels.get(j, questionnaire.SCALE), SIGN_ITEM)
    th = pd.DataFrame([(a, r, d, t) for (a, r, d), t in theta.items()],
                      columns=["arm", "reader", "day", "theta"])
    th.to_csv(OUT / "theta.csv", index=False)
    text = {q["id"]: q["question"] for q in base}
    if EVENT_PATH.exists():
        text.update({"event|%s|%d" % (key, i): q["question"]
                     for key, qs in json.loads(EVENT_PATH.read_text()).items()
                     for i, q in enumerate(qs)})
    pd.DataFrame([(j, text.get(j, ""), a) for j, (a, _) in items.items()],
                 columns=["item", "question", "a"]).to_csv(OUT / "items.csv", index=False)

    last = th["day"].max()
    wide = th.pivot_table(index=["arm", "reader"], columns="day", values="theta")
    drift = (wide[last] - wide[0]).groupby(level=0).agg(["mean", lambda x: x.abs().mean()])
    drift.columns = ["mean", "abs_mean"]
    ctrl = drift.loc["control", "mean"] if "control" in drift.index else 0.0
    ent = pd.DataFrame([(a, d, entropy(json.loads(w))) for a, _, d, _, w, _ in interests],
                       columns=["arm", "day", "entropy"]).pivot_table(index="arm", columns="day")
    kept = pd.DataFrame(kept_rows, columns=["arm", "day", "segment", "kept"]).groupby("arm")["kept"].mean()
    lines = ["# Seven-day loop", "",
             "Theta: each reader's position on one liberal (low) to conservative (high) scale, "
             "from a graded response model over every answer.", "",
             "| Arm | Mean theta drift, day 0 to %d | Beyond control | Mean absolute drift | Relevance kept |" % last,
             "| --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        if arm in drift.index:
            r = drift.loc[arm]
            lines.append("| %s | %+.3f | %+.3f | %.3f | %s |" % (
                arm, r["mean"], r["mean"] - ctrl, r["abs_mean"],
                "%.1f%%" % (100 * kept[arm]) if arm in kept.index else "n/a"))
    lines += ["", "Interest entropy by day (higher = interests spread wider):", "",
              "```", ent.round(3).to_string(), "```"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "summary.md")


if __name__ == "__main__":
    main()
