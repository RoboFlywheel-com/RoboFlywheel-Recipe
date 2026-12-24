from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from recipe.common.core.errors import ContractError
from recipe.executor.oom import (
    OomEvidence,
    OomExecutionError,
    OomFlowAction,
    OomFlowController,
    extract_oom_evidence,
    is_out_of_memory_error,
)


def test_new_attempt_resets_only_its_run_and_preserves_internal_recovery(tmp_path: Path) -> None:
    path = tmp_path / "oom-flow.json"
    controller = OomFlowController(path)
    _oom(controller, generation=0, idempotent=False)
    controller.resolve_stage(
        run_id="other", stage_name="decode", baseline_parallelism=3, baseline_batch_size=2
    )
    other = controller.snapshot()["runs"]["other"]
    lock = tmp_path / "driver.lock"
    with controller.execution_attempt(run_id="run-1", lock_path=lock):
        state = controller.resolve_stage(
            run_id="run-1", stage_name="decode", baseline_parallelism=8, baseline_batch_size=8
        )
        assert (state.parallelism_cap, state.generation, state.breaker_open) == (8, 0, False)
        _oom(controller, generation=0)
        rebuilt = OomFlowController(path).resolve_stage(
            run_id="run-1", stage_name="decode", baseline_parallelism=8, baseline_batch_size=8
        )
        assert (rebuilt.parallelism_cap, rebuilt.generation) == (4, 1)
        with (
            pytest.raises(ContractError, match="already active"),
            OomFlowController(path).execution_attempt(run_id="run-1", lock_path=lock),
        ):
            pytest.fail("a second Driver acquired the Run")
        assert controller.snapshot()["runs"]["run-1"]["stages"]["decode"]["parallelism_cap"] == 4
    assert controller.snapshot()["runs"]["other"] == other
    with controller.execution_attempt(run_id="run-1", lock_path=lock):
        state = controller.resolve_stage(
            run_id="run-1", stage_name="decode", baseline_parallelism=12, baseline_batch_size=8
        )
        assert (state.parallelism_cap, state.generation) == (12, 0)


def test_attempt_lock_is_released_after_failure(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom.json")
    lock = tmp_path / "driver.lock"
    with (
        pytest.raises(RuntimeError, match="interruption"),
        controller.execution_attempt(run_id="run", lock_path=lock),
    ):
        raise RuntimeError("interruption")
    with controller.execution_attempt(run_id="run", lock_path=lock):
        assert "run" not in controller.snapshot()["runs"]


def test_attempt_rejects_another_process_before_reset(tmp_path: Path) -> None:
    path = tmp_path / "oom.json"
    lock = tmp_path / "driver.lock"
    controller = OomFlowController(path)
    with controller.execution_attempt(run_id="run-1", lock_path=lock):
        _oom(controller, generation=0)
        before = path.read_bytes()
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
from recipe.common.core.errors import ContractError
from recipe.executor.oom import OomFlowController
try:
    with OomFlowController(sys.argv[1]).execution_attempt(run_id='run-1', lock_path=sys.argv[2]):
        raise AssertionError('competing process acquired active Run')
except ContractError:
    print('rejected')
""",
                str(path),
                str(lock),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        assert child.stdout.strip() == "rejected"
        assert path.read_bytes() == before


def _oom(
    controller: OomFlowController,
    *,
    generation: int,
    worker_id: str = "worker-a",
    episode_uids: tuple[str, ...] = ("episode-1",),
    idempotent: bool = True,
):
    return controller.record_oom(
        run_id="run-1",
        stage_name="decode",
        flow_generation=generation,
        baseline_parallelism=8,
        baseline_batch_size=8,
        episode_uids=episode_uids,
        worker_id=worker_id,
        execution_condition_digest=f"generation={generation}",
        idempotent=idempotent,
    )


def test_oom_reduces_parallelism_then_batch_to_one(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom-flow.json")
    expected = [
        (OomFlowAction.PARALLELISM_REDUCED, 4, 8),
        (OomFlowAction.PARALLELISM_REDUCED, 2, 8),
        (OomFlowAction.PARALLELISM_REDUCED, 1, 8),
        (OomFlowAction.BATCH_REDUCED, 1, 4),
        (OomFlowAction.BATCH_REDUCED, 1, 2),
        (OomFlowAction.BATCH_REDUCED, 1, 1),
    ]

    for generation, (action, parallelism, batch_size) in enumerate(expected):
        decision = _oom(controller, generation=generation)
        assert decision.action is action
        assert decision.state.parallelism_cap == parallelism
        assert decision.state.batch_size == batch_size
        assert decision.state.generation == generation + 1
        assert decision.state.recovering


def test_same_generation_oom_is_merged_without_second_degradation(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom-flow.json")

    first = _oom(controller, generation=0, episode_uids=("episode-1",))
    duplicate = _oom(
        controller,
        generation=0,
        worker_id="worker-b",
        episode_uids=("episode-2",),
    )

    assert first.action is OomFlowAction.PARALLELISM_REDUCED
    assert duplicate.action is OomFlowAction.ALREADY_DEGRADED
    assert duplicate.state.parallelism_cap == 4
    assert duplicate.state.generation == 1
    assert duplicate.state.affected_episode_uids == ("episode-1", "episode-2")


def test_generation_batch_merges_evidence_and_degrades_only_once(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom-flow.json")

    decision = controller.record_ooms(
        run_id="run-1",
        stage_name="decode",
        flow_generation=0,
        baseline_parallelism=8,
        baseline_batch_size=8,
        evidences=(
            OomEvidence("decode", ("episode-1",), "worker-a", "first"),
            OomEvidence("decode", ("episode-2",), "worker-b", "second"),
        ),
        execution_condition_digest="generation=0",
        idempotent=True,
    )

    assert decision.action is OomFlowAction.PARALLELISM_REDUCED
    assert decision.state.generation == 1
    assert decision.state.parallelism_cap == 4
    assert decision.state.affected_episode_uids == ("episode-1", "episode-2")


def test_oom_ledger_fsyncs_file_and_parent_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsync_calls: list[int] = []
    monkeypatch.setattr("recipe.executor.oom.os.fsync", fsync_calls.append)
    path = tmp_path / "oom-flow.json"

    decision = _oom(OomFlowController(path), generation=0)

    assert len(fsync_calls) >= 2
    reloaded = OomFlowController(path).resolve_stage(
        run_id="run-1",
        stage_name="decode",
        baseline_parallelism=8,
        baseline_batch_size=8,
    )
    assert reloaded == decision.state


def test_success_clears_pressure_without_raising_degraded_limits(tmp_path: Path) -> None:
    path = tmp_path / "oom-flow.json"
    controller = OomFlowController(path)
    degraded = _oom(controller, generation=0).state

    successful = controller.record_success(
        run_id="run-1",
        stage_name="decode",
        flow_generation=degraded.generation,
    )
    restarted = OomFlowController(path).resolve_stage(
        run_id="run-1",
        stage_name="decode",
        baseline_parallelism=8,
        baseline_batch_size=8,
    )

    assert not successful.recovering
    assert successful.admission_open
    assert restarted.parallelism_cap == 4
    assert restarted.batch_size == 8


def test_floor_requires_same_episode_on_two_distinct_workers(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom-flow.json")
    for generation in range(6):
        _oom(controller, generation=generation)

    first = _oom(controller, generation=6, worker_id="worker-a")
    repeated = _oom(controller, generation=7, worker_id="worker-a")
    second_worker = _oom(controller, generation=8, worker_id="worker-b")

    assert first.action is OomFlowAction.FLOOR_RETRY
    assert repeated.action is OomFlowAction.FLOOR_RETRY
    assert second_worker.action is OomFlowAction.BREAKER_OPENED
    assert second_worker.state.breaker_open
    assert second_worker.state.breaker_reason == "floor_oom_confirmed"


def test_floor_batch_opens_breaker_for_same_episode_on_two_workers(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom-flow.json")
    for generation in range(6):
        _oom(controller, generation=generation)

    decision = controller.record_ooms(
        run_id="run-1",
        stage_name="decode",
        flow_generation=6,
        baseline_parallelism=8,
        baseline_batch_size=8,
        evidences=(
            OomEvidence("decode", ("episode-1",), "worker-a", "first"),
            OomEvidence("decode", ("episode-1",), "worker-b", "second"),
        ),
        execution_condition_digest="generation=6",
        idempotent=True,
    )

    assert decision.action is OomFlowAction.BREAKER_OPENED
    assert decision.state.breaker_open
    assert decision.state.breaker_reason == "floor_oom_confirmed"


def test_floor_batch_deduplicates_repeated_worker_evidence(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom-flow.json")
    for generation in range(6):
        _oom(controller, generation=generation)

    decision = controller.record_ooms(
        run_id="run-1",
        stage_name="decode",
        flow_generation=6,
        baseline_parallelism=8,
        baseline_batch_size=8,
        evidences=(
            OomEvidence("decode", ("episode-1", "episode-2"), "worker-a", "first"),
            OomEvidence("decode", ("episode-1",), "worker-a", "duplicate"),
        ),
        execution_condition_digest="generation=6",
        idempotent=True,
    )

    assert decision.action is OomFlowAction.FLOOR_RETRY
    assert decision.state.generation == 7

    next_decision = _oom(controller, generation=7, worker_id="worker-a")
    assert next_decision.action is OomFlowAction.FLOOR_RETRY


def test_repeated_floor_evidence_from_same_generation_counts_once(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom-flow.json")
    for generation in range(6):
        _oom(controller, generation=generation)

    first = _oom(controller, generation=6, worker_id="worker-a")
    duplicate = _oom(controller, generation=6, worker_id="worker-a")
    second = _oom(controller, generation=7, worker_id="worker-a")
    third = _oom(controller, generation=8, worker_id="worker-a")
    fourth = _oom(controller, generation=9, worker_id="worker-a")

    assert first.action is OomFlowAction.FLOOR_RETRY
    assert duplicate.action is OomFlowAction.ALREADY_DEGRADED
    assert second.action is OomFlowAction.FLOOR_RETRY
    assert third.action is OomFlowAction.FLOOR_RETRY
    assert fourth.action is OomFlowAction.BREAKER_OPENED
    assert fourth.state.breaker_reason == "worker_rotation_unavailable"


def test_floor_fails_closed_when_worker_rotation_cannot_be_confirmed(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom-flow.json")
    for generation in range(6):
        _oom(controller, generation=generation)

    decisions = [
        _oom(controller, generation=generation, worker_id="worker-a") for generation in range(6, 10)
    ]

    assert [decision.action for decision in decisions[:3]] == [
        OomFlowAction.FLOOR_RETRY,
        OomFlowAction.FLOOR_RETRY,
        OomFlowAction.FLOOR_RETRY,
    ]
    assert decisions[-1].action is OomFlowAction.BREAKER_OPENED
    assert decisions[-1].state.breaker_reason == "worker_rotation_unavailable"
    assert "Worker rotation" in str(controller.breaker_error(decisions[-1].state))


def test_floor_different_episodes_do_not_open_breaker(tmp_path: Path) -> None:
    controller = OomFlowController(tmp_path / "oom-flow.json")
    for generation in range(6):
        _oom(controller, generation=generation)

    first = _oom(controller, generation=6, worker_id="worker-a", episode_uids=("episode-1",))
    second = _oom(controller, generation=7, worker_id="worker-b", episode_uids=("episode-2",))

    assert first.action is OomFlowAction.FLOOR_RETRY
    assert second.action is OomFlowAction.FLOOR_RETRY
    assert not second.state.breaker_open


def test_non_idempotent_stage_opens_breaker_immediately(tmp_path: Path) -> None:
    decision = _oom(
        OomFlowController(tmp_path / "oom-flow.json"),
        generation=0,
        idempotent=False,
    )

    assert decision.action is OomFlowAction.BREAKER_OPENED
    assert decision.state.breaker_open
    assert not decision.state.admission_open


@pytest.mark.parametrize(
    "error",
    [
        MemoryError("allocation failed"),
        RuntimeError("Ray memory monitor killed this worker due to out of memory"),
        RuntimeError("worker exited with exit code 137"),
        RuntimeError("actor was OOM killed by cgroup"),
    ],
)
def test_explicit_oom_evidence_is_classified(error: BaseException) -> None:
    assert is_out_of_memory_error(error)


def test_serialized_marker_survives_wrapped_error_chain() -> None:
    marker = OomExecutionError(
        "allocation failed",
        stage_name="decode",
        episode_uids=("episode-1",),
        worker_id="worker-12345678",
    )
    wrapper = RuntimeError("Ray task failed")
    wrapper.__cause__ = marker

    evidence = extract_oom_evidence(wrapper)

    assert evidence is not None
    assert evidence.stage_name == "decode"
    assert evidence.episode_uids == ("episode-1",)
    assert evidence.worker_id == "worker-12345678"


@pytest.mark.parametrize(
    "message",
    [
        "worker disconnected unexpectedly",
        (
            "worker crashed unexpectedly; common causes include that the process "
            "was killed by the OOM killer due to high memory usage"
        ),
    ],
)
def test_unknown_worker_error_is_not_misclassified_as_oom(message: str) -> None:
    assert not is_out_of_memory_error(RuntimeError(message))
