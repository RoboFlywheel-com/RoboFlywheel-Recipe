"""Generated-vector contracts for bounded local temporal verification."""

from functools import partial

import numpy as np

from recipe.common.media.dedup_verification import DedupVerificationConfig
from recipe.govern.stages.operators import embedding_dedup_verification as stage

CONFIG = stage._VerificationSearchConfig(DedupVerificationConfig(min_match_seconds=5).to_dict())
consensus_clocks = partial(stage._verification_consensus_clocks, config=CONFIG)
local_interval = partial(stage._verification_local_interval, config=CONFIG)
refine_and_localize = partial(stage._verification_refine_and_localize, config=CONFIG)
holdout_decision = partial(stage._verification_holdout_decision, config=CONFIG)
holdout_key = stage._verification_holdout_key
piecewise_proposals = partial(stage._verification_piecewise_proposals, config=CONFIG)
project = stage._verification_project_clock
project_clock = stage._verification_project_clock
local_options = partial(stage._verification_local_options, config=CONFIG)
diverse_intervals = stage._verification_diverse_intervals


def random_vectors(n):
    rng = np.random.default_rng(2048)
    v = rng.normal(size=(n, 512))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_consensus_handles_mismatches_without_relaxing_clock_bound():
    times = np.arange(20.0)
    v = random_vectors(20)
    other = v.copy()
    other[[3, 8, 15]] = other[[8, 15, 3]]
    a = dict(times=times, vectors=v, ranges=[(0, 20)])
    b = dict(times=times + 0.25, vectors=other, ranges=[(0.25, 20.25)])
    clocks = consensus_clocks(a, b)
    assert clocks
    assert any(abs(p["speed"] - 1) < 1e-06 and abs(p["offset"] - 0.25) < 1e-06 for p in clocks)
    assert all(p["fit_error"] <= 0.5 for p in clocks)


def test_local_copy_does_not_require_the_whole_window_to_match():
    times = np.arange(0.071, 20, 0.5)
    sims = np.full(len(times), 0.8)
    sims[12:29] = 0.98
    found = local_interval(times, times, sims)
    assert found is not None
    _, i, j, thirds = found
    assert times[j] - times[i] >= 5 and min(thirds) >= 0.9
    assert 12 <= i <= j <= 28


def test_short_cherry_picked_frame_cluster_cannot_confirm():
    times = np.arange(0.071, 20, 0.5)
    sims = np.full(len(times), 0.8)
    sims[5:14] = 0.99
    assert local_interval(times, times, sims) is None


def test_clock_refinement_is_a_proposal_not_a_final_confirmation():
    times = np.arange(0.071, 20, 0.5)
    frequencies = np.linspace(0.2, 3.0, 256)

    def features(t):
        x = t[:, None] * frequencies
        return np.concatenate([np.cos(x), np.sin(x)], axis=1) / 16

    a = dict(times=times, vectors=features(times))
    partner_times = np.arange(0.071, 20, 1 / 6)
    b = dict(times=partner_times, vectors=features(partner_times - 0.35))
    seed = dict(speed=1.0, offset=0.6, start=0, end=20)
    proposals = refine_and_localize(a, b, seed)
    assert proposals
    assert abs(proposals[0]["offset"] - 0.35) < 0.1
    assert "confirmed" not in proposals[0]


def test_independent_copy_and_nonunit_speed_confirm():
    t = np.arange(1 / 6, 8, 1 / 3)
    v = random_vectors(len(t))
    for speed in [0.8, 1, 1.1, 1.25]:
        a = dict(times=t, vectors=v)
        b = dict(times=t * speed + 7, vectors=v)
        assert holdout_decision(a, b, dict(speed=speed, offset=7))["confirmed"]


def test_unrelated_sequence_rejects_and_large_time_gap_is_not_bridged():
    t = np.arange(1 / 6, 8, 1 / 3)
    v = random_vectors(len(t))
    a = dict(times=t, vectors=v)
    b = dict(times=t, vectors=np.roll(v, 3, axis=0))
    assert not holdout_decision(a, b, dict(speed=1, offset=0))["confirmed"]
    keep = np.r_[np.arange(9), np.arange(15, len(t))]
    gap = dict(times=t[keep], vectors=v[keep])
    result = holdout_decision(gap, gap, dict(speed=1, offset=0))
    assert result["reason"] == "insufficient_contiguous_coverage"


def test_close_clocks_are_not_the_same_holdout():
    first = dict(speed=1.0, offset=0.0, start=0.0, end=20.0)
    shifted = dict(first, offset=1 / 30)
    longer = dict(first, end=21.0)
    assert holdout_key(first) != holdout_key(shifted)
    assert holdout_key(first) != holdout_key(longer)
    assert holdout_key(first) == holdout_key(dict(first))


def test_monotone_piecewise_clock_tracks_local_speed_changes():
    ta = np.arange(0.071, 20, 0.5)
    tb = np.arange(0.071, 20, 1 / 6)
    physical = np.linspace(0, 21, 20001)
    warped = physical + 0.6 * np.sin(2 * np.pi * physical / 8)
    frequency = np.linspace(0.5, 4, 256)

    def features(t):
        phase = t[:, None] * frequency
        return np.concatenate([np.cos(phase), np.sin(phase)], axis=1) / 16

    a = dict(times=ta, vectors=features(ta))
    b = dict(times=tb, vectors=features(np.interp(tb, warped, physical)))
    got = piecewise_proposals(a, b, dict(speed=1.0, offset=0.0, start=0.0, end=20.0))
    assert got
    p = got[0]
    sample = np.linspace(p["start"], p["end"], 50)
    expected = sample + 0.6 * np.sin(2 * np.pi * sample / 8)
    assert np.mean(np.abs(project(sample, p) - expected)) < 0.15
    assert min(p["local_speeds"]) >= 0.5 - 1e-06
    assert max(p["local_speeds"]) <= 2 + 1e-06
    assert "confirmed" not in p


def test_strong_later_copy_is_not_hidden_by_first_local_optimum():
    t = np.arange(0.071, 30, 0.5)
    sims = np.full(len(t), 0.8)
    sims[1:14] = 0.99
    sims[43:57] = 0.98
    found = local_options(t, t, sims)
    assert any(t[p[1]] < 5 for p in found)
    assert any(t[p[1]] > 20 for p in found)
    clocks = [
        dict(
            speed=1.0,
            offset=0.0,
            start=float(t[i]),
            end=float(t[j]),
            score=float(rank[0] + rank[1]),
        )
        for rank, i, j, _ in found
    ]
    selected = diverse_intervals(clocks)
    assert len(selected) == 2
    assert max(p["start"] for p in selected) - min(p["start"] for p in selected) > 15


def test_different_piecewise_maps_are_not_duplicate_holdouts():
    first = dict(speed=1.0, offset=0.0, start=0.0, end=10.0, knots_a=[0, 5, 10], knots_b=[0, 5, 10])
    other = dict(first, knots_b=[0, 5.5, 10])
    assert holdout_key(first) != holdout_key(other)


def test_piecewise_holdout_checks_real_clock_instead_of_average_slope():
    t = np.arange(1 / 12, 8, 1 / 6)
    p = dict(
        speed=1.0,
        offset=0.0,
        start=0.0,
        end=8.0,
        knots_a=[0, 2, 4, 6, 8],
        knots_b=[0, 1.2, 4, 6.8, 8],
    )
    v = random_vectors(len(t))
    a = dict(times=t, vectors=v)
    b = dict(times=project_clock(t, p), vectors=v)
    assert holdout_decision(a, b, p)["confirmed"]
    wrong = dict(b, times=b["times"] + 0.6)
    assert holdout_decision(a, wrong, p)["reason"] == "clock_error"
