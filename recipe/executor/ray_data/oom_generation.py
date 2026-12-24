"""Ray-side aggregation for concurrent OOM evidence within one flow generation."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

try:
    import ray
except ImportError as error:  # pragma: no cover - guarded by the ray extra
    raise ImportError(
        "Ray Data support requires the 'ray' extra: pip install 'roboflywheel-recipe[ray]'"
    ) from error

from recipe.executor.oom import OomEvidence

_DEFAULT_DRAIN_TIMEOUT_SECONDS = 2.0
_DEFAULT_QUIET_PERIOD_SECONDS = 0.2
_DEFAULT_POLL_SECONDS = 0.05


@dataclass(frozen=True, slots=True)
class OomGenerationSnapshot:
    """Aggregated OOM evidence observed for one physical flow generation."""

    evidences: tuple[OomEvidence, ...]
    timed_out: bool


class _OomGenerationCoordinatorImpl:
    """Small zero-CPU actor used only on OOM paths, never on successful batches."""

    def __init__(self) -> None:
        self._reports: dict[
            tuple[str, str, int],
            dict[tuple[str, tuple[str, ...]], dict[str, object]],
        ] = {}
        self._last_updated: dict[tuple[str, str, int], float] = {}

    def report(
        self,
        *,
        run_id: str,
        stage_name: str,
        flow_generation: int,
        episode_uids: Sequence[str],
        worker_id: str,
        message: str,
    ) -> None:
        key = _key(run_id, stage_name, flow_generation)
        normalized_uids = tuple(dict.fromkeys(str(uid) for uid in episode_uids if str(uid)))
        normalized_worker = _non_empty(worker_id, "worker_id")
        reports = self._reports.setdefault(key, {})
        reports[(normalized_worker, normalized_uids)] = {
            "episode_uids": list(normalized_uids),
            "message": str(message),
            "stage_name": stage_name,
            "worker_id": normalized_worker,
        }
        self._last_updated[key] = time.monotonic()

    def snapshot(
        self,
        *,
        run_id: str,
        stage_name: str,
        flow_generation: int,
    ) -> dict[str, object]:
        key = _key(run_id, stage_name, flow_generation)
        reports = list(self._reports.get(key, {}).values())
        last_updated = self._last_updated.get(key)
        return {
            "age_seconds": None
            if last_updated is None
            else max(0.0, time.monotonic() - last_updated),
            "reports": reports,
        }

    def discard(
        self,
        *,
        run_id: str,
        stage_name: str,
        flow_generation: int,
    ) -> None:
        key = _key(run_id, stage_name, flow_generation)
        self._reports.pop(key, None)
        self._last_updated.pop(key, None)


_OomGenerationCoordinator = cast(
    Any,
    cast(Any, ray.remote)(num_cpus=0, max_concurrency=1)(_OomGenerationCoordinatorImpl),
)


def create_oom_generation_coordinator() -> Any:
    """Create a Driver-owned actor whose lifetime follows its returned handle."""

    return _OomGenerationCoordinator.remote()


def close_oom_generation_coordinator(actor: Any | None) -> None:
    if actor is None:
        return
    try:
        ray.kill(actor, no_restart=True)
    except Exception:
        # Teardown must not replace the pipeline result or its original failure.
        return


def report_oom_evidence(
    actor: Any | None,
    *,
    run_id: str,
    stage_name: str,
    flow_generation: int,
    evidence: OomEvidence,
) -> None:
    """Synchronously publish evidence so it survives the reporting Worker failure."""

    if actor is None:
        return
    ray.get(
        actor.report.remote(
            run_id=run_id,
            stage_name=stage_name,
            flow_generation=flow_generation,
            episode_uids=evidence.episode_uids,
            worker_id=evidence.worker_id,
            message=evidence.message,
        )
    )


def drain_oom_generation(
    actor: Any | None,
    *,
    run_id: str,
    stage_name: str,
    flow_generation: int,
    fallback: OomEvidence,
    timeout_seconds: float = _DEFAULT_DRAIN_TIMEOUT_SECONDS,
    quiet_period_seconds: float = _DEFAULT_QUIET_PERIOD_SECONDS,
    poll_seconds: float = _DEFAULT_POLL_SECONDS,
) -> OomGenerationSnapshot:
    """Wait for a bounded quiet period and return all reported generation evidence."""

    if actor is None:
        return OomGenerationSnapshot((fallback,), timed_out=False)
    report_oom_evidence(
        actor,
        run_id=run_id,
        stage_name=stage_name,
        flow_generation=flow_generation,
        evidence=fallback,
    )
    deadline = time.monotonic() + timeout_seconds
    timed_out = False
    raw: Mapping[str, object] = {}
    while True:
        raw = cast(
            Mapping[str, object],
            ray.get(
                actor.snapshot.remote(
                    run_id=run_id,
                    stage_name=stage_name,
                    flow_generation=flow_generation,
                )
            ),
        )
        age = raw.get("age_seconds")
        if (
            isinstance(age, (int, float))
            and not isinstance(age, bool)
            and float(age) >= quiet_period_seconds
        ):
            break
        if time.monotonic() >= deadline:
            timed_out = True
            break
        time.sleep(poll_seconds)

    reports = raw.get("reports", ())
    evidences: list[OomEvidence] = []
    if isinstance(reports, Sequence) and not isinstance(reports, (str, bytes, bytearray)):
        for report in reports:
            if not isinstance(report, Mapping):
                continue
            worker_id = report.get("worker_id")
            message = report.get("message")
            episode_uids = report.get("episode_uids", ())
            if not isinstance(worker_id, str) or not worker_id:
                continue
            if not isinstance(message, str):
                message = str(message)
            if not isinstance(episode_uids, Sequence) or isinstance(
                episode_uids, (str, bytes, bytearray)
            ):
                episode_uids = ()
            evidences.append(
                OomEvidence(
                    stage_name,
                    tuple(str(uid) for uid in episode_uids if str(uid)),
                    worker_id,
                    message,
                )
            )
    if not evidences:
        evidences.append(fallback)
    return OomGenerationSnapshot(tuple(evidences), timed_out=timed_out)


def discard_oom_generation(
    actor: Any | None,
    *,
    run_id: str,
    stage_name: str,
    flow_generation: int,
) -> None:
    if actor is None:
        return
    ray.get(
        actor.discard.remote(
            run_id=run_id,
            stage_name=stage_name,
            flow_generation=flow_generation,
        )
    )


def _key(run_id: str, stage_name: str, flow_generation: int) -> tuple[str, str, int]:
    if not isinstance(flow_generation, int) or isinstance(flow_generation, bool):
        raise TypeError("flow_generation must be an integer")
    if flow_generation < 0:
        raise ValueError("flow_generation must be non-negative")
    return (_non_empty(run_id, "run_id"), _non_empty(stage_name, "stage_name"), flow_generation)


def _non_empty(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field} must be non-empty")
    return normalized
