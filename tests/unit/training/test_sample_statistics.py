from copy import deepcopy

import numpy as np
import pytest

from recipe.common.core.contracts import canonical_bytes
from recipe.common.core.errors import EpisodeDataError
from recipe.training.sample_statistics import (
    QUANTILE_CAPACITY,
    SampleStatistics,
    episode_statistics,
    frame_rank,
    validate_sample_statistics,
)


def fixture(number, count=19):
    row = {"dataset_id": "dataset", "episode_uid": f"ep-{number}", "frame_count": count}
    values = np.random.default_rng(number).normal(size=(count, 3))
    values[:, 2] = 0.75
    return row, {"state": values, "action": values * [3, 2, 1] + [9, -2, 0]}


def manifest(agg):
    return {
        "curator_library_schema": 3,
        "action_delta": agg.action_delta,
        "action_horizon": agg.action_horizon,
        "statistics_counts": agg.counts,
        "library_digest": "library",
        "source_id": "test",
        "dataset": "test",
        "selection_digest": "selected",
        "fields": {"state": {}, "action": {}},
        "state_dim": 3,
        "action_dim": 3,
        "frame_count": agg.frame_count,
        "episode_count": agg.episode_count,
    }


def test_all_real_frame_moments_quantiles_and_constants():
    agg = SampleStatistics()
    rows = [fixture(i) for i in range(4)]
    for row, arrays in rows:
        agg.add(episode_statistics(row, arrays), row)
    stats = agg.finish(manifest(agg))
    for role, name in (("state", "observation.state"), ("action", "action")):
        values = np.concatenate([v[role] for _, v in rows])
        assert stats[name]["count"] == [76] * 3
        for metric, expected in {
            "mean": values.mean(0),
            "std": values.std(0),
            "min": values.min(0),
            "max": values.max(0),
            "q01": np.quantile(values, 0.01, axis=0),
            "q99": np.quantile(values, 0.99, axis=0),
        }.items():
            np.testing.assert_allclose(stats[name][metric], expected, atol=1e-14)
        assert stats[name]["std"][2] == 0
    assert all(q["all_values"] for q in stats["_meta"]["quantiles"].values())


def test_bottom_k_is_global_not_equal_weight_per_episode_and_resume_is_deterministic():
    # Every episode exceeds K: returning all local rows instead of local bottom-k is observable.
    rows = [fixture(10, QUANTILE_CAPACITY + 17), fixture(20, QUANTILE_CAPACITY + 271)]
    completions = [episode_statistics(row, arrays) for row, arrays in rows]
    agg = SampleStatistics()
    for (row, _), p in zip(rows, completions, strict=True):
        agg.add(p, row)
        assert all(len(p.candidates) <= QUANTILE_CAPACITY for p in agg.populations.values())
    candidates = sorted(
        (frame_rank(r["dataset_id"], r["episode_uid"], i), r["dataset_id"], r["episode_uid"], i, 0)
        for r, _ in rows
        for i in range(r["frame_count"])
    )[:QUANTILE_CAPACITY]
    assert [
        c.key for c in sorted(agg.populations["action"].candidates, key=lambda c: c.key)
    ] == candidates
    stats = agg.finish(manifest(agg))
    values = {r["episode_uid"]: a for r, a in rows}
    picked = np.asarray([values[e]["action"][i] for _, _, e, i, _ in candidates])
    np.testing.assert_array_equal(stats["action"]["q01"], np.quantile(picked, 0.01, axis=0))
    assert not stats["_meta"]["quantiles"]["action"]["all_values"]
    # Worker completion order is irrelevant: finalization folds the fixed jobs order.
    restored = {p["episode_uid"]: p for p in reversed(completions)}
    second = SampleStatistics()
    for row, _ in rows:
        second.add(restored[row["episode_uid"]], row)
    assert canonical_bytes(stats) == canonical_bytes(second.finish(manifest(second)))


def test_hash_collisions_use_stable_frame_identity(monkeypatch):
    import recipe.training.sample_statistics as module

    monkeypatch.setattr(module, "frame_rank", lambda *args: "0" * 64)
    monkeypatch.setattr(module, "QUANTILE_CAPACITY", 4)
    agg = SampleStatistics()
    for number in (2, 1):
        row, arrays = fixture(number, 8)
        agg.add(episode_statistics(row, arrays), row)
    assert sorted(c.key[2:] for c in agg.populations["state"].candidates) == [
        ("ep-1", i, 0) for i in range(4)
    ]


@pytest.mark.parametrize(
    "fault", ["count", "semantics", "selection", "std", "quantile", "schema", "v2_mismatch"]
)
def test_stats_reject_mismatched_or_invalid_contract(fault):
    row, arrays = fixture(0)
    agg = SampleStatistics()
    agg.add(episode_statistics(row, arrays), row)
    stats = deepcopy(agg.finish(manifest(agg)))
    if fault == "count":
        stats["action"]["count"][0] += 1
    elif fault == "semantics":
        stats["_meta"]["fields"] = {}
    elif fault == "selection":
        stats["_meta"]["selection_digest"] = "wrong"
    elif fault == "std":
        stats["action"]["std"][0] = -1
    elif fault == "quantile":
        stats["action"]["q01"][0] = 1e9
    elif fault == "v2_mismatch":
        stats["_meta"]["schema_version"] = 2
    else:
        stats["_meta"]["schema_version"] = 1
    with pytest.raises(ValueError):
        validate_sample_statistics(stats, manifest(agg))


def test_partial_rejects_identity_count_and_nonfinite_values():
    row, arrays = fixture(0)
    partial = episode_statistics(row, arrays)
    partial["frame_count"] += 1
    with pytest.raises(ValueError, match="coverage"):
        SampleStatistics().add(partial, row)
    arrays["action"][0, 0] = np.nan
    with pytest.raises(EpisodeDataError, match="finite"):
        episode_statistics(row, arrays)


@pytest.mark.parametrize("frames,horizon", [(1, 1), (1, 50), (3, 1), (3, 50), (75, 50)])
def test_window_statistics_match_independent_valid_pairs(frames, horizon):
    row, arrays = fixture(41, frames)
    delta = {"reference": "window_start_state", "action_indices": [2, 0], "state_indices": [0, 1]}
    before = {key: value.copy() for key, value in arrays.items()}
    agg = SampleStatistics(action_delta=delta, action_horizon=horizon)
    partial = episode_statistics(row, arrays, action_delta=delta, action_horizon=horizon)
    agg.add(partial, row)
    stats = agg.finish(manifest(agg))
    expected = []
    for t in range(frames):
        for j in range(horizon):
            if t + j < frames:
                a = arrays["action"][t + j].copy()
                a[2] -= arrays["state"][t, 0]
                a[0] -= arrays["state"][t, 1]
                expected.append(a)
    values = np.asarray(expected)
    assert stats["action"]["count"] == [len(expected)] * 3
    assert stats["observation.state"]["count"] == [frames] * 3
    for metric, expected_value in {
        "mean": values.mean(0),
        "std": values.std(0),
        "min": values.min(0),
        "max": values.max(0),
        "q01": np.quantile(values, 0.01, axis=0),
        "q99": np.quantile(values, 0.99, axis=0),
    }.items():
        np.testing.assert_allclose(stats["action"][metric], expected_value, atol=1e-12)
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], before[key])
    assert (
        stats["_meta"]["counting"]["action"] == "valid_window_actions_without_padding_or_terminal"
    )
    from recipe.training.sample_statistics import validate_statistics_coverage

    validate_statistics_coverage(manifest(agg), [frames])
    wrong = manifest(agg)
    wrong["statistics_counts"]["action"] += 1
    with pytest.raises(ValueError, match="population"):
        validate_statistics_coverage(wrong, [frames])


def test_window_bottom_k_is_global_bounded_and_resume_is_deterministic(monkeypatch):
    import recipe.training.sample_statistics as module

    monkeypatch.setattr(module, "QUANTILE_CAPACITY", 17)
    delta = {"reference": "window_start_state", "action_indices": [0], "state_indices": [1]}
    rows = [fixture(1, 1030), fixture(2, 1070)]
    blocks = []
    compute = module.compute_statistics

    def observed(values, width):
        blocks.append(len(values))
        return compute(values, width)

    monkeypatch.setattr(module, "compute_statistics", observed)
    partials = [
        episode_statistics(row, arrays, action_delta=delta, action_horizon=50)
        for row, arrays in rows
    ]
    assert max(blocks) <= 1024
    agg = SampleStatistics(action_delta=delta, action_horizon=50)
    for (row, _), partial in zip(rows, partials, strict=True):
        agg.add(partial, row)
        assert all(len(p.candidates) <= 17 for p in agg.populations.values())
    keys = sorted(
        (
            module.window_rank(r["dataset_id"], r["episode_uid"], t, j),
            r["dataset_id"],
            r["episode_uid"],
            t,
            j,
        )
        for r, _ in rows
        for t in range(r["frame_count"])
        for j in range(min(50, r["frame_count"] - t))
    )[:17]
    assert [
        c.key for c in sorted(agg.populations["action"].candidates, key=lambda c: c.key)
    ] == keys
    source = {r["episode_uid"]: a for r, a in rows}
    values = []
    for _, _, episode, t, j in keys:
        a = source[episode]["action"][t + j].copy()
        a[0] -= source[episode]["state"][t, 1]
        values.append(a)
    stats = agg.finish(manifest(agg))
    np.testing.assert_array_equal(stats["action"]["q01"], np.quantile(values, 0.01, axis=0))
    restored = {p["episode_uid"]: p for p in reversed(partials)}
    resumed = SampleStatistics(action_delta=delta, action_horizon=50)
    for row, _ in rows:
        resumed.add(restored[row["episode_uid"]], row)
    assert canonical_bytes(stats) == canonical_bytes(resumed.finish(manifest(resumed)))
    bad = deepcopy(partials[0])
    bad["candidates"]["action"]["indices"][0] = [1029, 1]
    with pytest.raises(ValueError, match="candidate coverage"):
        SampleStatistics(action_delta=delta, action_horizon=50).add(bad, rows[0][0])
    with pytest.raises(ValueError, match="semantics"):
        SampleStatistics(action_delta=delta, action_horizon=49).add(partials[0], rows[0][0])
