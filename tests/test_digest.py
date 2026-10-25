# Sanity checks for the digest pipeline. Run with: python -m pytest -q
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config_digest as C
from parityeq.digest import build_user_digest, fresh_from_age, prepare_pool, synthetic_pool, utility
from parityeq.metrics import claim_coverage, exposure, frame_concentration, lean_imbalance, repeats_per_slot
from parityeq.ordering import swap_repair


def small_pool():
    return {
        "lean": np.array([0, 0, 4, 4]),
        "rel": np.array([1.0, 0.9, 0.8, 0.7]),
        "claims": np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool),
        "weight": np.array([0.5, 0.25, 0.25]),
        "frames": np.full((4, 2), 0.5),
        "fresh": np.array([1.0, 0.9, 0.8, 0.7]),
    }


def test_exposure():
    e = exposure(3)
    assert np.isclose(e[0], 1.0) and e[2] < e[1]


def test_alternating_is_more_balanced():
    pool = small_pool()
    assert lean_imbalance(pool, np.array([0, 2, 1, 3])) < lean_imbalance(pool, np.array([0, 1, 2, 3]))


def test_repeat_is_caught():
    assert list(repeats_per_slot(small_pool(), np.array([0, 1, 2, 3]))) == [0.0, 1.0, 0.0, 0.0]


def test_coverage():
    pool = small_pool()
    assert np.isclose(claim_coverage(pool, np.array([0, 2, 3, 1]), top=3), 1.0)


def test_one_frame_means_concentration_one():
    pool = small_pool()
    pool["frames"] = np.tile([1.0, 0.0], (4, 1))
    assert np.isclose(frame_concentration(pool, np.array([0, 1, 2, 3]), m=3), 1.0)


def test_swap_repair_respects_coverage_floor():
    pool = small_pool()
    order, info = swap_repair(pool, [0, 1, 2, 3], C.WEIGHTS, 3, 0.0, coverage_floor=1.0)
    assert claim_coverage(pool, np.array(order), 3) >= 1.0 - 1e-9


def test_freshness_half_life():
    assert np.isclose(fresh_from_age(0), 1.0)
    assert np.isclose(fresh_from_age(24), 0.5)
    assert np.isclose(fresh_from_age(72), 0.125)
    assert fresh_from_age(-5) == 1.0  # future timestamps clamp, never above 1


def test_utility_bounds():
    # U = (0.7 * fit + 0.3 * importance) * (0.5 + 0.5 * fresh)
    assert np.isclose(utility(0.8, 1.0), 0.56)          # no importance: personal part only
    assert np.isclose(utility(0.8, 0.0), 0.28)          # fully stale keeps half, never zero
    assert np.isclose(utility(0.0, 1.0, importance=1.0), 0.30)  # major story, zero personal fit: still surfaces
    assert utility(0.2, 1.0, importance=0.9) > utility(0.9, 1.0, importance=0.0) * 0.5


def test_importance_rewards_pickup_and_prominence():
    from parityeq.digest import article_importance
    titles = ["Senate passes the budget bill", "Senate passes the budget bill",
              "Senate passes the budget bill", "Local bakery wins a prize"]
    imp = article_importance(titles, ranks=[1, 2, 3, 1])
    assert imp[0] > imp[3]          # widely picked up + top ranked beats a lone story
    assert imp[3] > 0               # rank 1 still gives the lone story some prominence
    assert all(0.0 <= v <= 1.0 for v in imp)


def test_lean_imbalance_loaded_weighting():
    # Article level is real: with labels and order fixed, L changes depending on
    # WHICH articles carry the loaded language. Uniform loaded values must match
    # the unweighted metric exactly (weights cancel on both sides).
    base = small_pool()
    order = np.array([0, 1, 2, 3])
    uniform = dict(base, loaded=np.ones(4))
    assert np.isclose(lean_imbalance(base, order), lean_imbalance(uniform, order))
    top_loaded = dict(base, loaded=np.array([1.0, 1.0, 0.0, 0.0]))
    bottom_loaded = dict(base, loaded=np.array([0.0, 0.0, 1.0, 1.0]))
    assert not np.isclose(lean_imbalance(top_loaded, order), lean_imbalance(bottom_loaded, order))


def test_synthetic_digest_improves_J():
    from run_digest import epoch
    raw = synthetic_pool()
    # shift the fixture timestamps into Window A before preparing
    start = epoch("2026-10-01T00:00:00Z")
    rng = np.random.default_rng(C.SEED)
    raw["seendate_epoch"] = start + rng.integers(0, 72 * 3600, size=len(raw)).astype(float)
    pool_df = prepare_pool(raw, epoch(C.WINDOWS["A"]["digest_time_utc"]))
    for user in C.USERS:
        digest, pool, orders, scores, info = build_user_digest(pool_df, user)
        assert len(digest) == C.DIGEST_SIZE
        assert set(orders["Before (ingested order)"]) == set(orders["Swap repair (ours)"])
        assert scores.loc["Swap repair (ours)", "objective_J"] <= \
            scores.loc["Before (ingested order)", "objective_J"] + 1e-9
        if info["coverage_floor"] is not None:
            assert scores.loc["Swap repair (ours)", "top3_claim_coverage"] >= \
                info["coverage_floor"] - 1e-9


# --- Pool construction (Avi, 2026-10-24: pull once, 500/day, >= 5 per topic) ---

from run_digest import build_day_pool, window_days


def _arts(topic, n, base):
    return [{"url": f"{base}{i}", "title": f"{topic} story {i}", "gdelt_rank": i + 1}
            for i in range(n)]


def test_window_days_splits_three_days():
    days = window_days(C.WINDOWS["A"])
    assert [d[2] for d in days] == ["2026-10-01", "2026-10-02", "2026-10-03"]
    assert days[0][0] == "20261001000000" and days[0][1] == "20261001235959"


def test_day_pool_minimum_per_topic_and_cap():
    by_topic = {"Big": _arts("Big", 600, "b"), "Small": _arts("Small", 8, "s")}
    pool = build_day_pool(by_topic, pool_size=50, min_per_topic=5)
    assert len(pool) == 50
    counts = {}
    for a in pool:
        for t in a["found_by_topics"]:
            counts[t] = counts.get(t, 0) + 1
    assert counts["Small"] >= 5  # the small topic keeps its guaranteed minimum


def test_day_pool_includes_everything_when_below_cap():
    by_topic = {t: _arts(t, 10, t[0]) for t in ("A", "B", "C")}
    pool = build_day_pool(by_topic, pool_size=500, min_per_topic=5)
    assert len(pool) == 30
    assert all(len(a["found_by_topics"]) >= 1 for a in pool)


# --- Bulk ingestion (GDELT Mentions files) ---

from parityeq.bulk import parse_mentions, select_for_download


def test_parse_mentions_filters_and_counts():
    lines = [
        "1\t20261001000000\t20261001000000\t1\texample.com\thttps://example.com/story-a\t0",
        "2\t20261001000000\t20261001001500\t1\texample.com\thttps://example.com/story-a\t0",
        "3\t20261001000000\t20261001000000\t2\ttv.example.com\thttps://tv.example.com/x\t0",
        "4\t20261001000000\t20261001000000\t1\tyoutube.com\thttps://youtube.com/watch?v=1\t0",
        "5\t20261001000000\t20261001000000\t1\tnews.site\thttps://news.site/b\t0",
    ]
    out = parse_mentions(lines)
    assert set(out) == {"https://example.com/story-a", "https://news.site/b"}  # type!=1 and social excluded
    assert out["https://example.com/story-a"]["mentions"] == 2
    assert out["https://example.com/story-a"]["first_seen"] == "20261001000000"


def test_select_for_download_domain_cap():
    cands = [{"url": f"https://a.com/{i}", "domain": "a.com", "mentions": 10 - i,
              "first_seen": "20261001000000"} for i in range(6)]
    cands += [{"url": "https://b.com/1", "domain": "b.com", "mentions": 1,
               "first_seen": "20261001000000"}]
    chosen = select_for_download(cands, per_day=5, per_domain_cap=3)
    assert sum(1 for c in chosen if c["domain"] == "a.com") == 3
    assert chosen[-1]["domain"] == "b.com"


def test_dedupe_syndicated_suffix_variant():
    from parityeq import bulk
    items = [
        {"url": "u1", "title": "Prince Harry 'stuck after selling Royal Family stories and secrets'",
         "text": "x", "mentions": 10},
        {"url": "u2", "title": "Prince Harry 'stuck after selling Royal Family stories and secrets' - 'nothing else to do' - AOL",
         "text": "x", "mentions": 30},
        {"url": "u3", "title": "Prince Harry attends charity gala in London with Meghan",
         "text": "x", "mentions": 5},
        {"url": "u4", "title": "Senate passes budget bill after late night vote",
         "text": "x", "mentions": 7},
        {"url": "u5", "title": "Senate passes budget bill after late night vote",
         "text": "x", "mentions": 3},
    ]
    kept, dropped = bulk.dedupe_syndicated(items)
    urls = sorted(k["url"] for k in kept)
    assert urls == ["u2", "u3", "u4"], urls  # most-mentioned copy kept; distinct stories kept
    assert dropped == 2


def test_frame_concentration_frameless_articles_do_not_dilute():
    import numpy as np
    from parityeq import metrics
    # 16 frames; article A spreads evenly over 4 frames, B is frameless.
    A = np.zeros(16); A[:4] = 0.25
    B = np.zeros(16)
    pool = {"frames": np.array([A, B, A]), "claims": np.zeros((3, 0), dtype=bool),
            "weight": np.zeros(0), "lean": np.zeros(3, dtype=int),
            "rel": np.ones(3), "fresh": np.ones(3)}
    f_mixed = metrics.frame_concentration(pool, np.array([0, 2, 0]), 3)
    f_diluted = metrics.frame_concentration(pool, np.array([1, 1, 0]), 3)
    # frameless slots must not lower F: both reduce to A's own concentration
    assert abs(f_mixed - 4 * 0.25 ** 2) < 1e-9
    assert abs(f_diluted - 4 * 0.25 ** 2) < 1e-9
    # no frame signal at all -> worst case, never a free 0
    pool2 = dict(pool); pool2["frames"] = np.zeros((3, 16))
    assert metrics.frame_concentration(pool2, np.array([0, 1, 2]), 3) == 1.0


def test_lean_imbalance_against_pool_target():
    import numpy as np
    from parityeq import metrics
    from parityeq.scoring import LEAN_LABELS
    unrated = LEAN_LABELS.index("Unrated")
    # pool target: 50% Unrated, 50% Center
    target = np.zeros(len(LEAN_LABELS)); target[unrated] = 0.5
    target[LEAN_LABELS.index("Center")] = 0.5
    # a homogeneous all-Unrated set of 4 cannot score ~0 against this target
    pool = {"lean": np.array([unrated] * 4), "loaded": np.zeros(4),
            "claims": np.zeros((4, 0), dtype=bool), "weight": np.zeros(0),
            "frames": np.zeros((4, 16)), "rel": np.ones(4), "fresh": np.ones(4),
            "lean_target": target}
    L = metrics.lean_imbalance(pool, np.array([0, 1, 2, 3]))
    assert L > 0.4, L


def _feed_day(n_per_topic=6):
    import numpy as np
    import pandas as pd
    from parityeq import digest as dm
    pool = dm.synthetic_pool(n_per_topic=n_per_topic)
    pool = dm.prepare_pool(pool, 1759276800 + 72 * 3600)
    pool["pool_day"] = "2026-10-01"
    pool["lean_article"] = pool["lean"]
    return pool


def test_feed_ranks_full_pool_and_scores_depths():
    import config_digest as C
    from parityeq import digest as dm
    day = _feed_day()
    user = C.USERS[0]
    band, pool, orders, scores, info, full = dm.build_user_feed(day, user, 1759276800 + 72 * 3600)
    assert len(full) == len(day)                      # every article gets a feed position
    assert sorted(full) == list(range(len(day)))
    for name in ["Before (ingested order)", "Swap repair (ours)"]:
        assert name in scores.index
    ours = scores.loc["Swap repair (ours)"]
    before = scores.loc["Before (ingested order)"]
    assert ours["objective_J"] <= before["objective_J"] + 1e-9
    assert 0.0 <= ours["repetition_top100"] <= 1.0
    assert ours["relevance_kept"] > 0.7  # toy pool: exposure tail is heavy at n=36


def test_leanscore_falls_back_when_too_few_rated():
    import pandas as pd
    from parityeq import leanscore
    df = pd.DataFrame({"text": ["a b c"] * 10, "lean": ["Unrated"] * 9 + ["Center"]})
    labels, info = leanscore.estimate_article_lean(df)
    assert labels == list(df["lean"])
    assert info["n_rated"] == 1


def test_leanscore_trains_and_estimates_unrated():
    import pandas as pd
    from parityeq import leanscore
    rows = []
    for i in range(25):
        rows.append({"text": "senate vote tax policy republican conservative bill " * 3, "lean": "Lean Right"})
        rows.append({"text": "climate justice protest progressive democrat equity " * 3, "lean": "Lean Left"})
        rows.append({"text": "officials announced tuesday meeting schedule report " * 3, "lean": "Center"})
    for i in range(10):
        rows.append({"text": "senate vote tax policy republican conservative bill " * 3, "lean": "Unrated"})
    labels, info = leanscore.estimate_article_lean(pd.DataFrame(rows))
    assert info["cv_accuracy"] is not None
    assert all(l != "Unrated" for l in labels[-10:])


def test_feed_objective_matches_reference():
    import numpy as np
    from parityeq.metrics import FeedObjective, objective_feed
    rng = np.random.default_rng(7)
    n, nc = 60, 9
    pool = {
        "lean": rng.integers(0, 6, n),
        "loaded": rng.random(n),
        "rel": rng.random(n),
        "claims": rng.random((n, nc)) < 0.3,
        "weight": rng.random(nc) + 0.1,
        "frames": rng.random((n, 5)),
        "fresh": rng.random(n),
    }
    tgt = rng.random(6)
    pool["lean_target"] = tgt / tgt.sum()
    W = {"L": 1.0, "R": 1.0, "F": 1.0}
    ev = FeedObjective(pool, W, rel_floor=0.30, cov_floor=0.50)
    from parityeq.metrics import claim_coverage, relevance
    for _ in range(25):
        order = list(rng.permutation(n))
        assert abs(ev.J(order) - objective_feed(pool, np.array(order), W, 10, 100, 3)) < 1e-9
        assert abs(ev.relevance10(order) - relevance(pool, np.array(order[:10]))) < 1e-9
        assert abs(ev.coverage100(order) - claim_coverage(pool, np.array(order), 100)) < 1e-9
