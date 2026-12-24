from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event
from types import SimpleNamespace

import pytest
from tests.storage_fakes import FakeOssTransport
from tests.unit.training.test_sample_statistics import fixture, manifest

from recipe.common.core.contracts import canonical_bytes
from recipe.common.storage import ObjectArtifactStore, PosixArtifactStore, StorageScope, StoreSet
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.config import TransferStorageProfile
from recipe.common.storage.transfer import TransferBudget
from recipe.training import sample_selection as selection
from recipe.training import sample_statistics as stats


@pytest.mark.parametrize("reference", [None, "same_frame_state", "window_start_state"])
@pytest.mark.parametrize("horizon", [1, 50])
@pytest.mark.parametrize("capacity", [3, 19, 100000])
def test_preselection_preserves_exact_statistics(monkeypatch, reference, horizon, capacity):
    monkeypatch.setattr(stats, "QUANTILE_CAPACITY", capacity)
    delta = (
        None
        if reference is None
        else {
            "reference": reference,
            "action_indices": [2, 0],
            "state_indices": [1, 2],
        }
    )
    inputs = [fixture(i, n) for i, n in enumerate([1, 7, 19, 1031])]
    parts = [selection.select_positions([row], horizon, delta) for row, _ in inputs]
    merged = selection.merge_positions(reversed(parts), horizon, delta)
    direct = selection.select_positions([r for r, _ in inputs], horizon, delta)
    assert canonical_bytes(merged) == canonical_bytes(direct)
    plan = selection.SelectionPlan(merged, horizon, delta)
    old, new = [
        stats.SampleStatistics(action_delta=delta, action_horizon=horizon) for _ in range(2)
    ]
    candidates = dict.fromkeys(stats.ROLES, 0)
    for row, arrays in inputs:
        if reference == "same_frame_state":
            arrays["action"][:, [2, 0]] -= arrays["state"][:, [1, 2]]
        kwargs = {"action_delta": delta, "action_horizon": horizon}
        selected = plan.for_episode(row)
        previous = stats.episode_statistics(row, arrays, **kwargs)
        compact = stats.episode_statistics(row, arrays, **kwargs, selection=selected)
        assert previous["moments"] == compact["moments"]
        old.add(previous, row)
        new.add(compact, row, selection=selected)
        for role in stats.ROLES:
            candidates[role] += len(compact["candidates"][role]["indices"])
    assert canonical_bytes(old.finish(manifest(old))) == canonical_bytes(new.finish(manifest(new)))
    assert candidates == {r: min(n, capacity) for r, n in new.counts.items()}


def test_selection_ties_and_missing_duplicate_candidates(monkeypatch):
    monkeypatch.setattr(stats, "QUANTILE_CAPACITY", 4)
    monkeypatch.setattr(stats, "frame_rank", lambda *args: "0" * 64)
    monkeypatch.setattr(selection.PositionRanks, "frame", lambda *args: "0" * 64)
    inputs = [fixture(i, 8) for i in [2, 1]]
    plan = selection.SelectionPlan(
        selection.select_positions((r for r, _ in inputs), 1, None), 1, None
    )
    assert plan.for_episode(inputs[0][0])["positions"] == {"state": [], "action": []}
    row, arrays = inputs[1]
    selected = plan.for_episode(row)
    assert selected["positions"]["state"] == [[i, 0] for i in range(4)]
    partial = stats.episode_statistics(row, arrays, selection=selected)
    for fault in ("duplicate", "missing", "plan"):
        damaged = deepcopy(partial)
        if fault == "duplicate":
            damaged["candidates"]["state"]["indices"][1] = [0, 0]
        elif fault == "missing":
            damaged["candidates"]["state"]["indices"].pop()
        else:
            damaged["selection_digest"] = "f" * 64
        with pytest.raises(ValueError):
            stats.SampleStatistics().add(damaged, row, selection=selected)


@pytest.mark.parametrize("fault", ["rank", "count", "order", "duplicate", "offset"])
def test_selection_rejects_corrupt_partition(fault):
    row, _ = fixture(0, 8)
    value = selection.select_positions([row], 1, None)
    value = __import__("json").loads(canonical_bytes(value))
    if fault == "count":
        value["counts"]["state"] += 1
    elif fault == "rank":
        value["keys"]["state"][0][0] = "f" * 64
    elif fault == "offset":
        value["keys"]["state"][0][4] = 1
    elif fault == "duplicate":
        value["keys"]["state"][1] = value["keys"]["state"][0]
    else:
        value["keys"]["state"].reverse()
    with pytest.raises(ValueError):
        selection.validate_positions(value, 1, None)


@pytest.mark.parametrize("backend", ["posix", "oss"])
@pytest.mark.parametrize("budgeted", [False, True])
def test_hierarchical_partition_recovery_and_corruption(
    tmp_path, monkeypatch, backend, budgeted, request
):
    monkeypatch.setattr(stats, "QUANTILE_CAPACITY", 5)
    monkeypatch.setattr(selection, "PARTITION_EPISODES", 2)
    monkeypatch.setattr(selection, "REDUCTION_FAN_IN", 2)
    rows = [fixture(i, 9)[0] for i in range(9)]
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_bytes(b"".join(canonical_bytes({"row": r}) + b"\n" for r in rows))
    transport = FakeOssTransport()
    store = (
        PosixArtifactStore(tmp_path / "output", create=True, scope=StorageScope.CLUSTER_SHARED)
        if backend == "posix"
        else ObjectArtifactStore("oss://test/sample", transport=transport)
    )
    budget = TransferBudget(TransferStorageProfile()) if budgeted else None
    stores = StoreSet({"output": store}, transfer_budget=budget)
    request.addfinalizer(lambda: stores.close(wait=True))
    artifacts = TrainingArtifacts(stores, "output", tmp_path / "scratch")
    resources = SimpleNamespace(source_stores=lambda: stores)
    completed = []
    crash = True

    def execute(pipeline, tasks, **kwargs):
        for task in tasks:
            result = selection.SelectionStage(resources, "output").process(task)
            completed.append(task.key)
            if crash:
                raise RuntimeError("Driver stopped after partition publication")
            kwargs["commit"](result)

    monkeypatch.setattr(selection, "execute_sample_pipeline", execute)
    kwargs = dict(
        horizon=50,
        delta={"reference": "window_start_state", "action_indices": [0], "state_indices": [0]},
        prefix="library",
        artifacts=artifacts,
        resources=resources,
        store_name="output",
        environment={},
        assert_owned=lambda: None,
    )
    with pytest.raises(RuntimeError, match="Driver stopped"):
        selection.freeze_selection(jobs, **kwargs)
    crash = False
    plan = selection.freeze_selection(jobs, **kwargs)
    assert len(completed) == len(set(completed)) == 11  # 5 + 3 + 2 + 1
    assert canonical_bytes(plan.value) == canonical_bytes(
        selection.select_positions(rows, 50, kwargs["delta"])
    )
    monkeypatch.setattr(
        selection, "execute_sample_pipeline", lambda *a, **k: pytest.fail("resume started Ray")
    )
    assert selection.freeze_selection(jobs, **kwargs).digest == plan.digest
    original_jobs = jobs.read_bytes()
    changed = deepcopy(rows)
    changed[0]["frame_count"] += 1
    jobs.write_bytes(b"".join(canonical_bytes({"row": r}) + b"\n" for r in changed))
    with pytest.raises(ValueError, match="input/schema"):
        selection.freeze_selection(jobs, **kwargs)
    jobs.write_bytes(original_jobs)
    if backend == "posix":
        (tmp_path / "output/library/selection/v1/0/00000000/positions.json").write_bytes(b"corrupt")
    else:
        obj = transport.objects[("test", "sample/library/selection/v1/0/00000000/positions.json")]
        obj.payload = b"x" * len(obj.payload)
    with pytest.raises(ValueError, match="identity"):
        selection.freeze_selection(jobs, **kwargs)


def test_selection_rejects_mixed_worker_implementation():
    task = selection.SelectionTask("selection/0", {"implementation_digest": "old-worker"})
    with pytest.raises(ValueError, match="Worker implementation"):
        selection.SelectionStage(SimpleNamespace(), "output").process(task)


@pytest.mark.parametrize(
    "dataset,episode", [("数\\据", '"episode"'), ("data\nset", "ep"), ("😀", "\t\r")]
)
def test_rank_prefix_is_exact_canonical_json(dataset, episode):
    ranks = selection.PositionRanks(dataset, episode)
    for anchor in [0, 1, 1024, 123456789]:
        assert ranks.frame(anchor) == stats.frame_rank(dataset, episode, anchor)
        for offset in [0, 1, 49]:
            assert ranks.window(anchor, offset) == stats.window_rank(
                dataset, episode, anchor, offset
            )


@pytest.mark.parametrize("frames", [16, 17, 18])
def test_exact_capacity_boundary(monkeypatch, frames):
    monkeypatch.setattr(stats, "QUANTILE_CAPACITY", 17)
    row, arrays = fixture(0, frames)
    plan = selection.SelectionPlan(selection.select_positions([row], 1, None), 1, None)
    chosen = plan.for_episode(row)
    agg = stats.SampleStatistics()
    agg.add(stats.episode_statistics(row, arrays, selection=chosen), row, selection=chosen)
    result = agg.finish(manifest(agg))
    for quantile in result["_meta"]["quantiles"].values():
        assert quantile["sample_size"] == min(frames, 17)
        assert quantile["all_values"] is (frames <= 17)


def test_merge_checks_candidates_outside_the_final_bottom_k(monkeypatch):
    monkeypatch.setattr(stats, "QUANTILE_CAPACITY", 3)
    children = [selection.select_positions([fixture(i, 20)[0]], 50, None) for i in range(5)]
    expected = selection.merge_positions(children, 50, None)
    damaged = deepcopy(children)
    worst = max(range(len(damaged)), key=lambda i: damaged[i]["keys"]["state"][-1])
    key = list(damaged[worst]["keys"]["state"][-1])
    assert tuple(key) not in expected["keys"]["state"]
    key[3] += 1
    damaged[worst]["keys"]["state"][-1] = key
    with pytest.raises(ValueError, match="rank/order"):
        selection.merge_positions(iter(damaged), 50, None)


@pytest.mark.parametrize("role", ["state", "action"])
@pytest.mark.parametrize("fault", ["rank", "position_type", "count"])
def test_merge_fully_validates_a_child_with_no_eligible_prefix(monkeypatch, role, fault):
    monkeypatch.setattr(stats, "QUANTILE_CAPACITY", 1)
    children = [selection.select_positions([fixture(i, 8)[0]], 50, None) for i in range(4)]
    children.sort(key=lambda child: child["keys"]["state"][0])
    original = deepcopy(children)
    result = selection.merge_positions(iter(children), 50, None)
    assert result["counts"] == {"state": 32, "action": 32}
    assert result["keys"] == children[0]["keys"]
    assert children == original

    damaged = __import__("json").loads(canonical_bytes(children))
    child = damaged[-1]
    if fault == "rank":
        child["keys"][role][0][0] = "f" * 64
    elif fault == "position_type":
        child["keys"][role][0][3] = float(child["keys"][role][0][3])
    else:
        child["counts"][role] = 0
    with pytest.raises(ValueError):
        selection.merge_positions(iter(damaged), 50, None)


@pytest.mark.parametrize("budgeted", [False, True])
def test_selection_reads_close_input_after_draining_pending_checks(monkeypatch, budgeted):
    profile = {
        **TransferStorageProfile().to_dict(),
        "max_transfer_workers": 2,
        "max_pending_transfers": 2,
    }
    budget = TransferBudget(TransferStorageProfile(**profile)) if budgeted else None
    artifacts = SimpleNamespace(stores=SimpleNamespace(transfer_budget=budget))
    release, started, source_closed = Event(), Event(), Event()
    consumed = []

    def tasks():
        try:
            for i in range(4):
                consumed.append(i)
                yield selection.SelectionTask(str(i), {})
        finally:
            source_closed.set()

    def load(task, artifacts):
        if task.key == "1":
            started.set()
            assert release.wait(5)
        return None

    monkeypatch.setattr(selection, "load_selection_result", load)
    iterator = selection.load_selection_results(tasks(), artifacts)
    try:
        task, ref = next(iterator)
        assert task.key == "0" and ref is None
        if budgeted:
            assert started.wait(2)
            assert consumed == [0, 1]
            with ThreadPoolExecutor(max_workers=1) as pool:
                closed = pool.submit(iterator.close)
                try:
                    assert not source_closed.is_set()
                    assert not closed.done()
                finally:
                    release.set()
                closed.result(timeout=5)
            assert budget.snapshot().pending_transfers == 0
            assert budget.snapshot().peak_pending_transfers <= 2
        else:
            assert consumed == [0]
            iterator.close()
        assert source_closed.is_set()
    finally:
        release.set()
        iterator.close()
        if budget is not None:
            budget.close()
