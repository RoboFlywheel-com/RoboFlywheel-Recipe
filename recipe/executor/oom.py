"""Driver-owned, persistent OOM flow-generation control."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast

from recipe.common.core.errors import ContractError, WorkerExecutionError
from recipe.common.utils.filesystem import fsync_directory as _fsync_directory

_SCHEMA_VERSION = "2"
_OOM_MARKER = "ROBOFLYWHEEL_OOM="
_OOM_PATTERN = re.compile(r"ROBOFLYWHEEL_OOM=(\{[^\n]*\})")
_MAX_FLOOR_ATTEMPTS_WITHOUT_WORKER_ROTATION = 4


class OomFlowAction(str, Enum):
    PARALLELISM_REDUCED = "parallelism_reduced"
    BATCH_REDUCED = "batch_reduced"
    FLOOR_RETRY = "floor_retry"
    ALREADY_DEGRADED = "already_degraded"
    BREAKER_OPENED = "breaker_opened"


class OomCircuitBreakerError(WorkerExecutionError):
    """Raised when safe OOM recovery has reached its deterministic floor."""


class OomExecutionError(RuntimeError):
    """Serializable worker-side OOM evidence consumed by the Driver controller."""

    def __init__(
        self,
        message: str,
        *,
        stage_name: str,
        episode_uids: Sequence[str] = (),
        worker_id: str | None = None,
    ) -> None:
        metadata = {
            "episode_uids": list(dict.fromkeys(str(uid) for uid in episode_uids if uid)),
            "stage_name": _non_empty(stage_name, "stage_name"),
            "worker_id": worker_id or current_worker_identity(),
        }
        self.stage_name = cast(str, metadata["stage_name"])
        self.episode_uids = tuple(cast(list[str], metadata["episode_uids"]))
        self.worker_id = cast(str, metadata["worker_id"])
        encoded = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        super().__init__(f"{message}; {_OOM_MARKER}{encoded}")


@dataclass(frozen=True, slots=True)
class OomEvidence:
    stage_name: str | None
    episode_uids: tuple[str, ...]
    worker_id: str
    message: str


@dataclass(frozen=True, slots=True)
class OomFlowState:
    run_id: str
    stage_name: str
    generation: int
    admission_open: bool
    parallelism_cap: int
    batch_size: int
    recovering: bool
    breaker_open: bool
    affected_episode_uids: tuple[str, ...]
    execution_condition_digest: str | None
    breaker_reason: str | None = None


@dataclass(frozen=True, slots=True)
class OomFlowDecision:
    action: OomFlowAction
    previous_generation: int
    state: OomFlowState


class OomFlowController:
    """Persist OOM degradation outside Ray Workers and merge each generation once."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve(strict=False)
        self.lock_path = self.path.with_suffix(f"{self.path.suffix}.lock")

    @contextmanager
    def execution_attempt(self, *, run_id: str, lock_path: str | Path) -> Iterator[None]:
        """Own one Driver attempt; earlier attempts cannot constrain its flow."""
        _non_empty(run_id, "run_id")
        owner_path = Path(lock_path).expanduser().resolve(strict=False)
        owner_path.parent.mkdir(parents=True, exist_ok=True)
        with owner_path.open("a+", encoding="utf-8") as owner:
            try:
                fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ContractError(
                    f"Driver execution already active for run_id={run_id!r}"
                ) from error
            try:
                with self._locked_document() as document:
                    _mapping(document, "runs", create=True).pop(run_id, None)
                yield
            finally:
                fcntl.flock(owner.fileno(), fcntl.LOCK_UN)

    def resolve_stage(
        self,
        *,
        run_id: str,
        stage_name: str,
        baseline_parallelism: int,
        baseline_batch_size: int,
        inherit_stage_names: Sequence[str] = (),
    ) -> OomFlowState:
        _validate_stage_inputs(run_id, stage_name, baseline_parallelism, baseline_batch_size)
        with self._locked_document() as document:
            record = self._stage_record(document, run_id=run_id, stage_name=stage_name, create=True)
            self._initialize_stage(
                record,
                baseline_parallelism=baseline_parallelism,
                baseline_batch_size=baseline_batch_size,
            )
            for inherited_name in inherit_stage_names:
                _non_empty(inherited_name, "inherited stage_name")
                if inherited_name == stage_name:
                    continue
                stages = document["runs"][run_id]["stages"]
                inherited = stages.get(inherited_name)
                if inherited is None:
                    continue
                state = self._state(run_id, inherited_name, inherited)
                record["parallelism_cap"] = min(record["parallelism_cap"], state.parallelism_cap)
                record["batch_size"] = min(record["batch_size"], state.batch_size)
                record["generation"] = max(record["generation"], state.generation)
                record["recovering"] = bool(record["recovering"]) or state.recovering
                record["active_pressure"] = bool(record["active_pressure"]) or bool(
                    inherited.get("active_pressure")
                )
                if state.breaker_open:
                    record["breaker_open"] = True
                    record["admission_open"] = False
                    record["breaker_reason"] = state.breaker_reason
                record["affected_episode_uids"] = sorted(
                    _string_list(record, "affected_episode_uids") | set(state.affected_episode_uids)
                )
                for key in (
                    "floor_episode_workers",
                    "floor_episode_attempts",
                    "floor_episode_last_generation",
                ):
                    target = _mapping(record, key, create=True)
                    source = _mapping(inherited, key)
                    for uid, value in source.items():
                        if key == "floor_episode_workers":
                            target[uid] = sorted(
                                _string_list(target, uid) | _string_list(source, uid)
                            )
                        else:
                            target[uid] = max(
                                _non_negative_int(target.get(uid, 0), key),
                                _non_negative_int(value, key),
                            )
            # A deployment may become more conservative between Driver restarts.
            record["parallelism_cap"] = min(
                _positive_int(record["parallelism_cap"], "parallelism_cap"),
                baseline_parallelism,
            )
            record["batch_size"] = min(
                _positive_int(record["batch_size"], "batch_size"), baseline_batch_size
            )
            return self._state(run_id, stage_name, record)

    def record_oom(
        self,
        *,
        run_id: str,
        stage_name: str,
        flow_generation: int,
        baseline_parallelism: int,
        baseline_batch_size: int,
        episode_uids: Sequence[str],
        worker_id: str,
        execution_condition_digest: str,
        idempotent: bool,
    ) -> OomFlowDecision:
        """Record one OOM through the generation-batch implementation."""

        return self.record_ooms(
            run_id=run_id,
            stage_name=stage_name,
            flow_generation=flow_generation,
            baseline_parallelism=baseline_parallelism,
            baseline_batch_size=baseline_batch_size,
            evidences=(
                OomEvidence(
                    stage_name=stage_name,
                    episode_uids=tuple(episode_uids),
                    worker_id=worker_id,
                    message="OOM evidence",
                ),
            ),
            execution_condition_digest=execution_condition_digest,
            idempotent=idempotent,
        )

    def record_ooms(
        self,
        *,
        run_id: str,
        stage_name: str,
        flow_generation: int,
        baseline_parallelism: int,
        baseline_batch_size: int,
        evidences: Sequence[OomEvidence],
        execution_condition_digest: str,
        idempotent: bool,
    ) -> OomFlowDecision:
        """Merge one generation's evidence and apply at most one degradation."""

        _validate_stage_inputs(run_id, stage_name, baseline_parallelism, baseline_batch_size)
        _non_negative_int(flow_generation, "flow_generation")
        _non_empty(execution_condition_digest, "execution_condition_digest")
        normalized_evidences = _deduplicate_evidences(
            _normalize_evidence(item, stage_name) for item in evidences
        )
        if not normalized_evidences:
            raise ValueError("evidences must not be empty")
        normalized_uids = tuple(
            dict.fromkeys(uid for evidence in normalized_evidences for uid in evidence.episode_uids)
        )
        with self._locked_document() as document:
            record = self._stage_record(document, run_id=run_id, stage_name=stage_name, create=True)
            self._initialize_stage(
                record,
                baseline_parallelism=baseline_parallelism,
                baseline_batch_size=baseline_batch_size,
            )
            current_generation = _non_negative_int(record["generation"], "generation")
            affected = _string_list(record, "affected_episode_uids")
            affected.update(normalized_uids)
            record["affected_episode_uids"] = sorted(affected)
            if bool(record.get("breaker_open", False)):
                return OomFlowDecision(
                    OomFlowAction.BREAKER_OPENED,
                    current_generation,
                    self._state(run_id, stage_name, record),
                )
            if flow_generation < current_generation:
                if _is_floor(record):
                    reason = _merge_floor_evidence(
                        record,
                        normalized_evidences,
                        flow_generation=flow_generation,
                    )
                    if reason is not None:
                        record["breaker_open"] = True
                        record["admission_open"] = False
                        record["breaker_reason"] = reason
                        return OomFlowDecision(
                            OomFlowAction.BREAKER_OPENED,
                            flow_generation,
                            self._state(run_id, stage_name, record),
                        )
                return OomFlowDecision(
                    OomFlowAction.ALREADY_DEGRADED,
                    flow_generation,
                    self._state(run_id, stage_name, record),
                )
            if flow_generation > current_generation:
                raise ValueError(
                    f"OOM event generation {flow_generation} is ahead of persisted generation "
                    f"{current_generation} for stage {stage_name!r}"
                )

            record["admission_open"] = False
            record["active_pressure"] = True
            record["last_condition_digest"] = execution_condition_digest
            if not idempotent:
                record["breaker_open"] = True
                record["breaker_reason"] = "non_idempotent_oom"
                return OomFlowDecision(
                    OomFlowAction.BREAKER_OPENED,
                    current_generation,
                    self._state(run_id, stage_name, record),
                )

            parallelism = _positive_int(record["parallelism_cap"], "parallelism_cap")
            batch_size = _positive_int(record["batch_size"], "batch_size")
            if parallelism > 1:
                record["parallelism_cap"] = math.ceil(parallelism / 2)
                action = OomFlowAction.PARALLELISM_REDUCED
            elif batch_size > 1:
                record["batch_size"] = math.ceil(batch_size / 2)
                action = OomFlowAction.BATCH_REDUCED
            else:
                reason = _merge_floor_evidence(
                    record,
                    normalized_evidences,
                    flow_generation=flow_generation,
                )
                if reason is not None:
                    record["breaker_open"] = True
                    record["breaker_reason"] = reason
                    action = OomFlowAction.BREAKER_OPENED
                else:
                    action = OomFlowAction.FLOOR_RETRY

            if action is not OomFlowAction.BREAKER_OPENED:
                record["generation"] = current_generation + 1
                record["admission_open"] = True
                record["recovering"] = True
            return OomFlowDecision(
                action,
                current_generation,
                self._state(run_id, stage_name, record),
            )

    def record_success(
        self,
        *,
        run_id: str,
        stage_name: str,
        flow_generation: int,
    ) -> OomFlowState:
        """Clear active pressure without raising the Run's degraded limits."""

        with self._locked_document() as document:
            record = self._stage_record(
                document, run_id=run_id, stage_name=stage_name, create=False
            )
            current = _non_negative_int(record["generation"], "generation")
            if flow_generation != current:
                return self._state(run_id, stage_name, record)
            record["active_pressure"] = False
            record["admission_open"] = not bool(record.get("breaker_open", False))
            record["recovering"] = False
            record["affected_episode_uids"] = []
            return self._state(run_id, stage_name, record)

    def snapshot(self) -> Mapping[str, object]:
        with self._locked_document(write=False) as document:
            return cast(dict[str, object], json.loads(json.dumps(document)))

    def breaker_error(self, state: OomFlowState) -> OomCircuitBreakerError:
        message = {
            "floor_oom_confirmed": (
                "OOM Stage circuit breaker is open after minimum flow failed on two workers"
            ),
            "worker_rotation_unavailable": (
                "OOM Stage circuit breaker is open because minimum-flow Worker rotation "
                "could not be established"
            ),
            "non_idempotent_oom": (
                "OOM Stage circuit breaker is open because the Stage is not replay-safe"
            ),
        }.get(state.breaker_reason or "", "OOM Stage circuit breaker is open")
        return OomCircuitBreakerError(
            message,
            backend_error_type="OutOfMemory",
            run_id=state.run_id,
            stage_names=(state.stage_name,),
            max_attempts=state.generation + 1,
        )

    @staticmethod
    def _initialize_stage(
        record: dict[str, Any], *, baseline_parallelism: int, baseline_batch_size: int
    ) -> None:
        record.setdefault("generation", 0)
        record.setdefault("admission_open", True)
        record.setdefault("parallelism_cap", baseline_parallelism)
        record.setdefault("batch_size", baseline_batch_size)
        record.setdefault("recovering", False)
        record.setdefault("breaker_open", False)
        record.setdefault("active_pressure", False)
        record.setdefault("affected_episode_uids", [])
        record.setdefault("floor_episode_workers", {})
        record.setdefault("floor_episode_attempts", {})
        record.setdefault("floor_episode_last_generation", {})
        record.setdefault("breaker_reason", None)
        record.setdefault("last_condition_digest", None)

    @staticmethod
    def _state(run_id: str, stage_name: str, record: Mapping[str, object]) -> OomFlowState:
        digest = record.get("last_condition_digest")
        if digest is not None and not isinstance(digest, str):
            raise ValueError("OOM flow last_condition_digest must be a string or null")
        breaker_reason = record.get("breaker_reason")
        if breaker_reason is not None and not isinstance(breaker_reason, str):
            raise ValueError("OOM flow breaker_reason must be a string or null")
        return OomFlowState(
            run_id=run_id,
            stage_name=stage_name,
            generation=_non_negative_int(record.get("generation"), "generation"),
            admission_open=bool(record.get("admission_open", False)),
            parallelism_cap=_positive_int(record.get("parallelism_cap"), "parallelism_cap"),
            batch_size=_positive_int(record.get("batch_size"), "batch_size"),
            recovering=bool(record.get("recovering", False)),
            breaker_open=bool(record.get("breaker_open", False)),
            affected_episode_uids=tuple(sorted(_string_list(record, "affected_episode_uids"))),
            execution_condition_digest=digest,
            breaker_reason=breaker_reason,
        )

    @staticmethod
    def _stage_record(
        document: dict[str, Any], *, run_id: str, stage_name: str, create: bool
    ) -> dict[str, Any]:
        runs = _mapping(document, "runs", create=create)
        run = _mapping(runs, run_id, create=create)
        stages = _mapping(run, "stages", create=create)
        return _mapping(stages, stage_name, create=create)

    @contextmanager
    def _locked_document(self, *, write: bool = True) -> Iterator[dict[str, Any]]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            document = self._read()
            try:
                yield document
                if write:
                    self._write(document)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": _SCHEMA_VERSION, "runs": {}}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError(f"invalid OOM flow ledger: {self.path}")
        _mapping(raw, "runs")
        return raw

    def _write(self, document: Mapping[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.write-{os.getpid()}")
        try:
            with temporary.open("w", encoding="utf-8") as writer:
                writer.write(
                    json.dumps(
                        document,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
                writer.write("\n")
                writer.flush()
                os.fsync(writer.fileno())
            os.replace(temporary, self.path)
            _fsync_directory(self.path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def current_worker_identity() -> str:
    """Return a stable Ray worker id when available, otherwise the process id."""

    try:
        import ray

        if ray.is_initialized():
            worker_id = ray.get_runtime_context().get_worker_id()
            if worker_id:
                return str(worker_id)
    except Exception:
        pass
    return f"pid:{os.getpid()}"


def extract_oom_evidence(error: BaseException) -> OomEvidence | None:
    """Extract explicit framework metadata or conservative OOM evidence from an error chain."""

    pending: list[BaseException] = [error]
    seen: set[int] = set()
    fallback: BaseException | None = None
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, OomExecutionError):
            return OomEvidence(
                current.stage_name,
                current.episode_uids,
                current.worker_id,
                str(current),
            )
        match = _OOM_PATTERN.search(str(current))
        if match is not None:
            try:
                metadata = json.loads(match.group(1))
                return OomEvidence(
                    metadata.get("stage_name"),
                    tuple(metadata.get("episode_uids", ())),
                    str(metadata.get("worker_id") or f"error:{type(current).__name__}"),
                    str(current),
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
        if fallback is None and _is_direct_oom(current):
            fallback = current
        for candidate in (
            current.__cause__,
            current.__context__,
            getattr(current, "cause", None),
        ):
            if isinstance(candidate, BaseException):
                pending.append(candidate)
    if fallback is None:
        return None
    return OomEvidence(None, (), _worker_identity_from_text(str(fallback)), str(fallback))


def is_out_of_memory_error(error: BaseException) -> bool:
    return extract_oom_evidence(error) is not None


def _is_direct_oom(error: BaseException) -> bool:
    type_name = type(error).__name__.lower()
    message = str(error).lower()
    if "outofmemory" in type_name or type_name == "memoryerror":
        return True
    if "out of memory" in message or "memory monitor killed" in message:
        return True
    if "oom" in message and ("cgroup" in message or "oom killed" in message):
        return True
    return "exit code 137" in message or "exit status 137" in message


def _worker_identity_from_text(message: str) -> str:
    for pattern in (
        r"worker(?:_id| id)[=: ]+([0-9a-fA-F-]{8,})",
        r"Worker ID: ([0-9a-fA-F-]{8,})",
        r"pid[=: ]+(\d+)",
    ):
        match = re.search(pattern, message, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return "unknown-worker"


def _normalize_evidence(evidence: OomEvidence, stage_name: str) -> OomEvidence:
    if not isinstance(evidence, OomEvidence):
        raise TypeError("evidences must contain OomEvidence values")
    worker_id = _non_empty(evidence.worker_id, "worker_id")
    episode_uids = tuple(dict.fromkeys(str(uid) for uid in evidence.episode_uids if str(uid)))
    return OomEvidence(stage_name, episode_uids, worker_id, str(evidence.message))


def _deduplicate_evidences(evidences: Iterator[OomEvidence]) -> tuple[OomEvidence, ...]:
    unique: dict[tuple[str, tuple[str, ...]], OomEvidence] = {}
    for evidence in evidences:
        key = (evidence.worker_id, tuple(sorted(evidence.episode_uids)))
        unique.setdefault(key, evidence)
    return tuple(unique.values())


def _is_floor(record: Mapping[str, object]) -> bool:
    return (
        _positive_int(record.get("parallelism_cap"), "parallelism_cap") == 1
        and _positive_int(record.get("batch_size"), "batch_size") == 1
    )


def _merge_floor_evidence(
    record: dict[str, Any],
    evidences: Sequence[OomEvidence],
    *,
    flow_generation: int,
) -> str | None:
    workers_by_episode = _mapping(record, "floor_episode_workers", create=True)
    attempts_by_episode = _mapping(record, "floor_episode_attempts", create=True)
    last_generation_by_episode = _mapping(record, "floor_episode_last_generation", create=True)
    breaker_reason: str | None = None
    for evidence in evidences:
        identities = evidence.episode_uids or ("<unknown-episode>",)
        for episode_uid in identities:
            workers = _string_list(workers_by_episode, episode_uid)
            workers.add(evidence.worker_id)
            workers_by_episode[episode_uid] = sorted(workers)
            attempts = _non_negative_int(
                attempts_by_episode.get(episode_uid, 0),
                f"floor_episode_attempts[{episode_uid!r}]",
            )
            last_generation = last_generation_by_episode.get(episode_uid)
            if last_generation is not None:
                last_generation = _non_negative_int(
                    last_generation,
                    f"floor_episode_last_generation[{episode_uid!r}]",
                )
            if last_generation is None or flow_generation > last_generation:
                attempts += 1
                attempts_by_episode[episode_uid] = attempts
                last_generation_by_episode[episode_uid] = flow_generation
            if len(workers) >= 2:
                breaker_reason = "floor_oom_confirmed"
            elif attempts >= _MAX_FLOOR_ATTEMPTS_WITHOUT_WORKER_ROTATION:
                breaker_reason = breaker_reason or "worker_rotation_unavailable"
    return breaker_reason


def _validate_stage_inputs(
    run_id: str, stage_name: str, baseline_parallelism: int, baseline_batch_size: int
) -> None:
    _non_empty(run_id, "run_id")
    _non_empty(stage_name, "stage_name")
    _positive_int(baseline_parallelism, "baseline_parallelism")
    _positive_int(baseline_batch_size, "baseline_batch_size")


def _mapping(parent: dict[str, Any], key: str, *, create: bool = False) -> dict[str, Any]:
    value = parent.get(key)
    if value is None and create:
        value = {}
        parent[key] = value
    if not isinstance(value, dict):
        raise ValueError(f"OOM flow field {key!r} must be a mapping")
    return value


def _string_list(parent: Mapping[str, object], key: str) -> set[str]:
    value = parent.get(key, [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"OOM flow field {key!r} must be a string list")
    return set(value)


def _positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"OOM flow {name} must be a positive integer")
    return value


def _non_negative_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"OOM flow {name} must be a non-negative integer")
    return value


def _non_empty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value
