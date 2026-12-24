from __future__ import annotations

import pytest

pytest.importorskip("ray")

from recipe.executor.ray_data.oom_generation import _OomGenerationCoordinatorImpl


def test_coordinator_aggregates_workers_and_deduplicates_repeated_report() -> None:
    coordinator = _OomGenerationCoordinatorImpl()

    coordinator.report(
        run_id="run-1",
        stage_name="fusion[decode+sample]",
        flow_generation=3,
        episode_uids=("episode-1",),
        worker_id="worker-a",
        message="first",
    )
    coordinator.report(
        run_id="run-1",
        stage_name="fusion[decode+sample]",
        flow_generation=3,
        episode_uids=("episode-1",),
        worker_id="worker-a",
        message="updated",
    )
    coordinator.report(
        run_id="run-1",
        stage_name="fusion[decode+sample]",
        flow_generation=3,
        episode_uids=("episode-2",),
        worker_id="worker-b",
        message="second",
    )

    snapshot = coordinator.snapshot(
        run_id="run-1",
        stage_name="fusion[decode+sample]",
        flow_generation=3,
    )

    assert snapshot["age_seconds"] is not None
    assert snapshot["reports"] == [
        {
            "episode_uids": ["episode-1"],
            "message": "updated",
            "stage_name": "fusion[decode+sample]",
            "worker_id": "worker-a",
        },
        {
            "episode_uids": ["episode-2"],
            "message": "second",
            "stage_name": "fusion[decode+sample]",
            "worker_id": "worker-b",
        },
    ]


def test_coordinator_isolates_and_discards_one_generation() -> None:
    coordinator = _OomGenerationCoordinatorImpl()
    for generation in (1, 2):
        coordinator.report(
            run_id="run-1",
            stage_name="decode",
            flow_generation=generation,
            episode_uids=(f"episode-{generation}",),
            worker_id=f"worker-{generation}",
            message="oom",
        )

    coordinator.discard(run_id="run-1", stage_name="decode", flow_generation=1)

    discarded = coordinator.snapshot(run_id="run-1", stage_name="decode", flow_generation=1)
    retained = coordinator.snapshot(run_id="run-1", stage_name="decode", flow_generation=2)
    assert discarded == {"age_seconds": None, "reports": []}
    assert len(retained["reports"]) == 1


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("run_id", "", ValueError),
        ("stage_name", "", ValueError),
        ("flow_generation", -1, ValueError),
        ("flow_generation", True, TypeError),
        ("worker_id", "", ValueError),
    ],
)
def test_coordinator_rejects_invalid_identity_fields(
    field: str,
    value: object,
    error: type[Exception],
) -> None:
    coordinator = _OomGenerationCoordinatorImpl()
    kwargs: dict[str, object] = {
        "run_id": "run-1",
        "stage_name": "decode",
        "flow_generation": 0,
        "episode_uids": ("episode-1",),
        "worker_id": "worker-a",
        "message": "oom",
    }
    kwargs[field] = value

    with pytest.raises(error):
        coordinator.report(**kwargs)  # type: ignore[arg-type]
