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
import threading
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from filelock import FileLock

import config_digest as C
from event_view import cluster_events
from parityeq import flow, irt, llm, parallel, questionnaire, readers, scoring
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
        # The questionnaire prepass and ranking producer may finish different
        # stories at the same time. Merge the newest bank before replacing it.
        lock_dir = HERE / "data" / "cache" / "loop"
        lock_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(lock_dir / "questionnaires.lock")):
            store = json.loads(EVENT_PATH.read_text()) if EVENT_PATH.exists() else {}
            if key not in store:
                store[key] = {"event": arts[0]["title"], "questions": qs}
                staging = EVENT_PATH.with_suffix(".tmp")
                staging.write_text(json.dumps(store, indent=1), encoding="utf-8")
                staging.replace(EVENT_PATH)
    return [dict(q, id="event|%s|%d" % (key, i))
            for i, q in enumerate(store[key]["questions"]) if q["contested"]][:3]


def preflight():
    """Stop early, with the fix, if Ollama is down or a model is missing."""
    need = [C.DEMOGRAPHIC_MODEL, C.EVALUATION_MODEL, questionnaire.GENERATOR_MODEL, C.EMBED_MODEL]
    first = None
    for host in llm.WORKER_HOSTS or (llm.OLLAMA_HOST,):
        try:
            with urllib.request.urlopen(host + "/api/tags", timeout=10) as r:
                have = {m["name"]: m["digest"] for m in json.load(r)["models"]}
        except Exception as exc:
            raise SystemExit(f"Ollama is not answering at {host}: {exc}")
        versions = {m: have.get(m) or have.get(m + ":latest") for m in need}
        missing = [m for m in need if not versions[m]]
        if missing:
            raise SystemExit(f"Missing models at {host}: " + ", ".join(missing))
        if first is not None and versions != first:
            raise SystemExit("GPU workers must serve the same model digests.")
        first = versions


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


def reference(people, start, arts, cba, qs, n_anchor, model, workers=0, valid_orders=None,
              label=None, answer=None):
    """Each person's reference answers: their own answers before day 1 on the
    fixed questions, and where the full coverage (the day's whole pool) leaves
    them on the day's story questions."""
    full = flow.reference(people, arts, cba, qs, model, workers, valid_orders, answer)
    if label and valid_orders is not None:
        print(f"{label}: {sum(n > 0 for n in valid_orders)}/{len(people)} usable references "
              f"from {sum(valid_orders)} valid shuffled questionnaires.", flush=True)
    return [s + f[n_anchor:] if f else None for s, f in zip(start, full)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--event", help="run once on this Window A event (e.g. E4)")
    ap.add_argument("--workers", type=int, default=1, help="simultaneous independent readers")
    ap.add_argument("--swap-batch", type=int, default=1, help="swaps to score concurrently")
    ap.add_argument("--reader-batch", type=int, default=0, help="readers per exact lower-bound check")
    ap.add_argument("--swaps-per-pass", type=int, default=0, help="movement search: shortlist by article score (0 = all)")
    ap.add_argument("--search-passes", type=int, default=0, help="movement search: maximum passes (0 = convergence)")
    ap.add_argument("--pipeline-days", action="store_true",
                    help="start later readings while earlier held-out measurements are scored")
    ap.add_argument("--reference-workers", type=int, default=0,
                    help="overlap held-out full-coverage readings and their questionnaires")
    ap.add_argument("--structured-held-out", action="store_true",
                    help="require the existing answer-list schema on every post-reading held-out questionnaire")
    ap.add_argument("--format-audit-readers", type=int, default=0,
                    help="also run the original questionnaire policy for a fixed validation subset")
    ap.add_argument("--steering-readers", type=int, default=C.DEMOGRAPHIC_SIZE)
    ap.add_argument("--held-out-readers", type=int, default=C.EVALUATION_SIZE)
    args = ap.parse_args()
    if min(args.workers, args.swap_batch, args.steering_readers, args.held_out_readers) < 1:
        ap.error("worker, batch and sample sizes must be positive")
    if args.steering_readers > C.DEMOGRAPHIC_SIZE or args.held_out_readers > C.EVALUATION_SIZE:
        ap.error("requested sample exceeds the configured cohort")
    if min(args.reader_batch, args.swaps_per_pass, args.search_passes, args.reference_workers) < 0:
        ap.error("reader batch and search caps must be nonnegative")
    if not 0 <= args.format_audit_readers <= args.held_out_readers:
        ap.error("format audit size must fit in the held-out cohort")
    if args.format_audit_readers and not args.structured_held_out:
        ap.error("format validation requires --structured-held-out")
    with parallel.workers(args.workers, args.swap_batch, args.reader_batch):
        with ThreadPoolExecutor(max_workers=1) as reference_pool, \
                ThreadPoolExecutor(max_workers=1) as digest_questionnaires, \
                ThreadPoolExecutor(max_workers=max(1, 3*args.format_audit_readers)) as audit_pool:
            run(args, reference_pool, digest_questionnaires, audit_pool)


def run(args, reference_pool, digest_questionnaires, audit_pool):
    global OUT, PREFIX
    if args.event:
        args.days, OUT, PREFIX = 1, OUT / ("event_" + args.event), "event_" + args.event
    preflight()
    days = [("A", args.event)] if args.event else day_list(args.days)
    A = anchors()
    G, H = args.steering_readers, args.held_out_readers
    r = 2 * C.FLOW_REFERENCE_ORDERS
    per_day = 4 + r * G + 2 * (r + 2) * H  # about four stories' questionnaires a day
    fixed = G + H + args.days * per_day
    search_digests = (2 + args.swaps_per_pass * args.search_passes
                      if args.swaps_per_pass and args.search_passes else SEARCH_DIGESTS_PER_DAY)
    search = args.days * search_digests * 2 * G
    print("model calls, before retries: about %d fixed (%d before day 1, %d per day) plus "
          "%d for the searches (about %d simulated digests a day at %d calls each). At about "
          "%.0f s a call that is roughly %.0f hours; finished calls replay from the cache."
          % (fixed, G + H, per_day, search, search_digests, 2 * G,
             SECONDS_PER_CALL, (fixed + search) * SECONDS_PER_CALL / 3600), flush=True)

    people = make_people(C.DEMOGRAPHIC_SIZE + C.EVALUATION_SIZE, np.random.default_rng(C.SEED))
    # Always draw from the two original, disjoint cohorts. Keep original reader order.
    rng = np.random.default_rng(C.SEED + 1)
    demo_ids = sorted(rng.permutation(C.DEMOGRAPHIC_SIZE)[:G])
    eval_ids = sorted(C.DEMOGRAPHIC_SIZE + rng.permutation(C.EVALUATION_SIZE)[:H])
    demo, demo_start = flow.answer_before([people[i] for i in demo_ids], A, C.DEMOGRAPHIC_MODEL)
    evals, eval_start = flow.answer_before([people[i] for i in eval_ids], A, C.EVALUATION_MODEL)
    if not demo or not evals:
        raise SystemExit("No usable baseline answers in one or both cohorts.")
    print(f"Baseline retained {len(demo)}/{G} steering and {len(evals)}/{H} held-out readers.", flush=True)
    und = flow.undecided(eval_start, A)
    copies = {"first": list(evals), "second": list(evals)}
    answers = [(c, i, 0, q["id"], a) for c in copies for i, ans in enumerate(eval_start)
               for q, a in zip(A, ans) if a is not None]
    digests, moves, events, comparisons, ref_counts = [], [], [], [], []
    names = [p["name"] for p in evals]
    audit_names = set(np.random.default_rng(C.SEED + 2).permutation(names)[:args.format_audit_readers])
    audits = []
    audit_lock = threading.Lock()

    def held_out_answer(state, questions, model, source, day):
        if not args.structured_held_out:
            return questionnaire.administer(state, questions, model=model)
        fixed = questionnaire.administer(state, questions, model=model, structured_only=True)
        if state["name"] in audit_names:
            original = audit_pool.submit(questionnaire.administer, state, questions, model)
            with audit_lock:
                audits.append((day, source, state["name"], fixed, original))
        return fixed

    pending = []

    def measure_digest(states, questions, answer, day_number, copy):
        rows = parallel.map_readers(lambda s: s and answer(s, questions, model=C.EVALUATION_MODEL), states)
        print(f"Day {day_number} {copy} digest: {sum(a is not None for a in rows)}/{len(states)} "
              "held-out questionnaires usable.", flush=True)
        return rows

    def collect(job):
        d, day, name, qs, measurements, result, counts = job
        after = measurements.result()
        ref = result.result()
        answers.extend((name, i, d, q["id"], a) for i, ans in enumerate(after) if ans
                       for q, a in zip(qs, ans) if a is not None)
        ref_counts.append((day, name, counts))
        moves.extend((name, i, d, m, u) for i, (m, u) in
                     enumerate(zip(flow.shift(ref, after, qs), und)))
        if name == "second":
            print(f"Day {d} of {len(days)} complete.", flush=True)

    ranked = ranked_days(days, demo, demo_start, A, args)
    for d, data in enumerate(prefetch_rankings(ranked, len(days), args.pipeline_days), start=1):
        day, arts, stories, pool, cba, qs, first, second, total, steering_orders = data
        ref_counts.append((day, "steering", steering_orders))
        print(f"Day {d}: starting held-out evaluation.", flush=True)
        comparisons.append((day, len(set(first) & set(second)), len(first), first == second,
                            flow.article_score(pool, first), flow.article_score(pool, second)))
        events += [(d, day, topic, len(story), story[0]["title"], len(arts), total)
                   for topic, story in stories]

        # Stage 6: each evaluation copy reads its digest from its own state.
        done = {}  # both copies reading the same digest from the same states: one set of calls
        full_by_state = {}
        counts_by_state = {}
        reference_answer = partial(held_out_answer, source="full coverage", day=day)
        digest_answer = partial(held_out_answer, source="digest", day=day)
        for name, digest in (("first", first), ("second", second)):
            digests += [(d, day, name, pos, arts[i]["title"], urlparse(arts[i]["url"]).netloc,
                         arts[i]["url"], arts[i].get("lean_article"))
                        for pos, i in enumerate(digest, 1)]
            cur = copies[name]
            start_key = json.dumps(cur, sort_keys=True, default=str)
            sig = (tuple(digest), start_key)
            if sig not in done:
                feed = [(arts[i], cba.get(i, [])) for i in digest]
                if start_key not in full_by_state:
                    counts_by_state[start_key] = []
                    full_by_state[start_key] = reference_pool.submit(
                        reference, cur, eval_start, arts, cba, qs, len(A), C.EVALUATION_MODEL,
                        args.reference_workers, counts_by_state[start_key], f"Day {d} {name} copy",
                        reference_answer)
                    if not args.reference_workers:
                        full_by_state[start_key].result()
                new = parallel.map_readers(lambda p: readers.read_feed(p, feed, model=C.EVALUATION_MODEL), cur)
                print(f"Day {d} {name} digest: {sum(s is not None for s in new)}/{len(cur)} "
                      "held-out reading states ready.", flush=True)
                measurements = digest_questionnaires.submit(measure_digest, new, qs, digest_answer, d, name)
                if not args.pipeline_days:
                    measurements.result()
                done[sig] = (new, measurements)
            new, measurements = done[sig]
            copies[name] = [s or p for s, p in zip(new, cur)]
            # Only the selected digest changes tomorrow's state. Its independent
            # full-coverage reference is needed when measuring movement.
            pending.append((d, day, name, qs, measurements, full_by_state[start_key],
                            counts_by_state[start_key]))
        print(f"Day {d}: both held-out copies read their digests.", flush=True)
        while pending and pending[0][4].done() and pending[0][5].done():
            collect(pending.pop(0))
    for job in pending:
        collect(job)
    write(answers, digests, moves, events, A, sum(und), comparisons, (G, H, len(demo), len(evals)),
          (args.swaps_per_pass, args.search_passes), ref_counts, args.structured_held_out)
    if args.format_audit_readers:
        write_format_audit(audits, audit_names)


def write_format_audit(audits, names):
    """Compare same-state measurements; the validation answers never steer or replace results."""
    rows = []
    for date, source, person, fixed, future in audits:
        original = future.result()
        both = fixed is not None and original is not None
        paired = [(a, b) for a, b in zip(fixed or [], original or []) if a is not None and b is not None]
        rows.append((date, source, person, 1, fixed is not None, original is not None, both,
                     bool(both and fixed == original), len(paired), sum(a != b for a, b in paired)))
    columns = ["date", "source", "person", "administrations", "fixed_valid", "original_valid", "both_valid",
               "identical_vectors", "paired_items", "different_items"]
    data = pd.DataFrame(rows, columns=columns)
    counts = data.groupby(["date", "source", "person"], as_index=False).sum()
    counts.to_csv(OUT / "format_validation.csv", index=False)
    with (OUT / "summary.md").open("a", encoding="utf-8") as f:
        f.write("\nOriginal-format measurement check for fixed simulated readers " +
                ", ".join(sorted(names)) + ". Of %d questionnaire administrations, %d yielded "
                "usable vectors under both policies, and %d of those vectors were identical. "
                "%d of %d paired numeric item answers differed.\n" %
                (len(data), data.both_valid.sum(), data.identical_vectors.sum(),
                 data.different_items.sum(), data.paired_items.sum()))


def ranked_days(days, demo, demo_start, anchors, args):
    """Carry only steering readers forward here. Held-out responses never enter selection."""
    bounded_search = bool(args.swaps_per_pass or args.search_passes)
    for d, (window, day) in enumerate(days, start=1):
        arts, stories = load_event(day) if args.event else load_day(window, day)
        pool, cba = flow.article_pool(arts)
        qs = anchors + [q for k, (_, story) in enumerate(stories) for q in story_questions(day, k, story)]
        print(f"Day {d} ({day}): selecting digests from {len(arts)} articles in {len(stories)} stories.",
              flush=True)
        steering_orders = []
        ref = reference(demo, demo_start, arts, cba, qs, len(anchors), C.DEMOGRAPHIC_MODEL,
                        valid_orders=steering_orders)
        keep = [i for i, x in enumerate(ref) if x]
        if not keep:
            raise SystemExit(f"No valid steering full-coverage reference on {day}.")
        second, _ = flow.choose(arts, pool, cba)
        first, total = flow.choose(arts, pool, cba, [demo[i] for i in keep],
                                   [ref[i] for i in keep], qs, args.swaps_per_pass,
                                   args.search_passes, second if bounded_search else None)
        feed = [(arts[i], cba.get(i, [])) for i in first]
        demo = parallel.map_readers(lambda p: readers.read_feed(p, feed, model=C.DEMOGRAPHIC_MODEL) or p, demo)
        print(f"Day {d}: both digests selected.", flush=True)
        yield day, arts, stories, pool, cba, qs, first, second, total, steering_orders


def prefetch_rankings(ranked, n_days, enabled):
    """One producer preserves the steering chain. The caller preserves both evaluation chains."""
    if not enabled or n_days < 2:
        yield from ranked
        return
    with ThreadPoolExecutor(max_workers=1) as producer:
        pending = [producer.submit(next, ranked) for _ in range(n_days)]
        try:
            for future in pending:
                yield future.result()
        finally:
            for future in pending:
                future.cancel()


def write(answers, digests, moves, events, A, n_und, comparisons, sample, search_limits=(0, 0),
          ref_counts=(), structured_held_out=False):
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

    lines = ["# " + ("Event " + str(events[0][1]) if PREFIX.startswith("event_") else "Daily digest flow"), "",
             "Steering readers sampled: %d. Held-out readers sampled: %d. "
             "Baseline retained: %d steering and %d held-out." % sample, "",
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
    if structured_held_out:
        lines += ["", "Post-reading held-out questionnaires required a reasoning string and exactly "
                  "one numeric answer per item from the first call, for both digests and full coverage. "
                  "Baseline and steering questionnaires used the original plain-then-structured policy."]
    if any(search_limits):
        swaps, passes = search_limits
        lines += ["", f"The movement search considered up to {swaps or 'all'} swaps per pass "
                  f"in ascending article-score order for up to {passes or 'unlimited'} passes, "
                  "then also considered the content-only winner. The content-only search ran to "
                  "convergence. Both used the full pool. Full-coverage references used every article."]
    lines += ["", "| Date/event | Shared articles | Digest length | Identical order and membership | Movement digest article score | Content digest article score |",
              "| --- | --- | --- | --- | --- | --- |"]
    lines += ["| %s | %d | %d | %s | %.6f | %.6f |" % row for row in comparisons]
    if ref_counts:
        lines += ["", "Readers with each number of valid full-coverage reference orders.", "",
                  "| Date/event | Group or copy | " + " | ".join(map(str, range(C.FLOW_REFERENCE_ORDERS+1))) + " |",
                  "| --- " * (C.FLOW_REFERENCE_ORDERS+3) + "|"]
        group_order = {"steering": 0, "first": 1, "second": 2}
        for day, label, counts in sorted(ref_counts, key=lambda row: (row[0], group_order[row[1]])):
            lines.append(f"| {day} | {label} | " +
                         " | ".join(str(counts.count(n)) for n in range(C.FLOW_REFERENCE_ORDERS+1)) + " |")
    # Main outcome: each person's week-mean movement, copy 1 minus copy 2 (paired).
    pm = mv.pivot_table(index="person", columns="copy", values="movement", aggfunc="mean")
    dm = (pm["first"] - pm["second"]).dropna()
    dmu = dm[dm.index.map(und) == True]
    lines += ["", "Paired movement difference (first minus second, mean over the week; "
              "negative = first digests kept readers closer to full coverage): "
              "everyone %s (n=%d), undecided %s (n=%d)" % (fmt(dm.mean()), len(dm),
                                                            fmt(dmu.mean()), len(dmu))]
    by_date = mv.pivot(index=["person", "day"], columns="copy", values="movement").dropna()
    comparable = (by_date["first"] - by_date["second"]).groupby(level="person").mean()
    comparable_und = comparable[comparable.index.map(und) == True]
    all_days = int((by_date.groupby(level="person").size() == mv["day"].nunique()).sum())
    lines += ["", "Same-date check, using only days on which both copies had movement: "
              "everyone %s (n=%d), undecided %s (n=%d). %d paired reader-days; "
              "%d readers paired on every day." % (fmt(comparable.mean()), len(comparable),
              fmt(comparable_und.mean()), len(comparable_und), len(by_date), all_days)]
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
    if PREFIX.startswith("event_"):
        paper.event_ranking_table(dg, PREFIX + "_rank_comparison.tex")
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
