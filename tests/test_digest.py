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
    assert np.isclose(utility(0.8, 1.0), 0.8)     # brand new keeps full topic fit
    assert np.isclose(utility(0.8, 0.0), 0.4)     # fully stale keeps half, never zero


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
