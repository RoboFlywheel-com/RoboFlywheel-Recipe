"""Run identity, lifecycle, and compatibility checks for resumable checkpoints."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from recipe import __version__
from recipe.common.checkpoint._paths import checkpoint_run_directory
from recipe.common.core.contracts import canonical_bytes
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.models import DatasetManifest, EpisodeRef
from recipe.common.core.tasks import DatasetTaskPlan

RUN_CHECKPOINT_SCHEMA_VERSION = "5"
_RUN_RECORD_FILENAME = "run.json"
_RUN_RECORD_FILE_MODE = 0o644
if TYPE_CHECKING:
    from recipe.govern.pipeline.task_plan_store import TaskPlanSource


RunStatus = Literal["running", "incomplete", "finalized"]


@dataclass(frozen=True, slots=True)
class RunCheckpointRecord:
    """Stable identity and lifecycle state for one logical run."""

    run_id: str
    plan_fingerprint: str
    source_fingerprint: str
    status: RunStatus = "running"
    output_summary: dict[str, Any] | None = None
    result_protocol: str = "result-shard/v1"
    framework_version: str = __version__
    schema_version: str = RUN_CHECKPOINT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name, value in (
            ("run_id", self.run_id),
            ("plan_fingerprint", self.plan_fingerprint),
            ("source_fingerprint", self.source_fingerprint),
            ("framework_version", self.framework_version),
            ("schema_version", self.schema_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.status not in {"running", "incomplete", "finalized"}:
            raise ValueError("status must be 'running', 'incomplete', or 'finalized'")
        if self.schema_version != RUN_CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(f"unsupported run checkpoint schema_version {self.schema_version!r}")
        if self.result_protocol != "result-shard/v1":
            raise ValueError(f"unsupported checkpoint result protocol {self.result_protocol!r}")
        if self.status == "running" and self.output_summary is not None:
            raise ValueError("running checkpoint must not contain output_summary")
        if self.status == "finalized" and not isinstance(self.output_summary, Mapping):
            raise ValueError("finalized checkpoint requires output_summary")
        if (
            self.status == "incomplete"
            and self.output_summary is not None
            and not isinstance(self.output_summary, Mapping)
        ):
            raise ValueError("incomplete checkpoint output_summary must be a mapping")
        if self.output_summary is not None:
            try:
                copied = json.loads(
                    json.dumps(self.output_summary, ensure_ascii=False, allow_nan=False)
                )
            except (TypeError, ValueError) as error:
                raise ValueError("output_summary must contain JSON-compatible values") from error
            object.__setattr__(self, "output_summary", cast(dict[str, Any], copied))

    def to_dict(self) -> dict[str, object]:
        return {
            "framework_version": self.framework_version,
            "output_summary": deepcopy(self.output_summary),
            "plan_fingerprint": self.plan_fingerprint,
            "run_id": self.run_id,
            "result_protocol": self.result_protocol,
            "schema_version": self.schema_version,
            "source_fingerprint": self.source_fingerprint,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> RunCheckpointRecord:
        required = {
            "framework_version",
            "output_summary",
            "plan_fingerprint",
            "run_id",
            "result_protocol",
            "schema_version",
            "source_fingerprint",
            "status",
        }
        missing = sorted(required - set(raw))
        unknown = sorted(set(raw) - required)
        if missing or unknown:
            details = []
            if missing:
                details.append(f"missing fields: {', '.join(missing)}")
            if unknown:
                details.append(f"unknown fields: {', '.join(unknown)}")
            raise ValueError("; ".join(details))

        def string_field(name: str) -> str:
            value = raw.get(name)
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string")
            return value

        output_summary = raw.get("output_summary")
        if output_summary is not None and not isinstance(output_summary, Mapping):
            raise ValueError("output_summary must be an object or null")
        return cls(
            run_id=string_field("run_id"),
            result_protocol=string_field("result_protocol"),
            plan_fingerprint=string_field("plan_fingerprint"),
            source_fingerprint=string_field("source_fingerprint"),
            status=cast(RunStatus, string_field("status")),
            output_summary=(
                None if output_summary is None else cast(dict[str, Any], dict(output_summary))
            ),
            framework_version=string_field("framework_version"),
            schema_version=string_field("schema_version"),
        )


def _new_source_fingerprint_digest() -> Any:
    import hashlib

    digest = hashlib.sha256()
    digest.update(_canonical_json_line({"fingerprint_schema_version": "1"}))
    return digest


def _update_source_fingerprint_manifest(digest: Any, manifest: DatasetManifest) -> None:
    digest.update(_canonical_json_line({"manifest": manifest.to_dict()}))


def _update_source_fingerprint_ref(digest: Any, ref: EpisodeRef) -> None:
    digest.update(
        _canonical_json_line(
            {
                "episode_uid": ref.episode_uid,
                "frame_count": ref.frame_count,
                "source_ref": ref.source_ref.to_plan_dict(),
                "task_names": list(ref.task_names),
                **(
                    {"task_indices": list(ref.task_indices)} if ref.task_indices is not None else {}
                ),
            }
        )
    )


def compute_dataset_source_fingerprint(
    manifest: DatasetManifest,
    episode_refs: Iterable[EpisodeRef],
) -> str:
    """Compute one Dataset's legacy-compatible checkpoint source identity."""

    digest = _new_source_fingerprint_digest()
    _update_source_fingerprint_manifest(digest, manifest)
    for ref in episode_refs:
        _update_source_fingerprint_ref(digest, ref)
    return str(digest.hexdigest())


def compute_source_fingerprint(dataset_plans: Iterable[DatasetTaskPlan]) -> str:
    digest = _new_source_fingerprint_digest()
    for plan in sorted(dataset_plans, key=lambda item: item.manifest.dataset_id):
        _update_source_fingerprint_manifest(digest, plan.manifest)
        for ref in plan.episode_refs:
            _update_source_fingerprint_ref(digest, ref)
    return str(digest.hexdigest())


def compute_task_source_fingerprint(source: TaskPlanSource) -> str:
    """Compute source identity from ordered Tasks independent of physical segments."""

    manifests = tuple(sorted(source.manifests, key=lambda item: item.dataset_id))
    if len({item.dataset_id for item in manifests}) != len(manifests):
        raise DataInvariantError("Task source contains duplicate Dataset identities")
    digest = _new_source_fingerprint_digest()
    for manifest in manifests:
        _update_source_fingerprint_manifest(digest, manifest)
        observed = 0
        last_order = -1
        for task in source.iter_dataset_tasks(manifest):
            for ref in task.episode_refs:
                if (ref.source_ref.format_name, ref.source_ref.dataset_uri) != (
                    manifest.format_name,
                    manifest.dataset_uri,
                ) or ref.source_ref.source_order <= last_order:
                    raise DataInvariantError("Task source Dataset or source order differs")
                last_order = ref.source_ref.source_order
                _update_source_fingerprint_ref(digest, ref)
                observed += 1
        if observed != manifest.expected_episode_count:
            raise DataInvariantError("Task source Episode count differs from manifest")
    return str(digest.hexdigest())


def load_run_checkpoint(checkpoint_path: str | Path, *, run_id: str) -> RunCheckpointRecord | None:
    path = _run_checkpoint_path(checkpoint_path, run_id=run_id)
    return None if not path.exists() else _load_run_checkpoint(path)


def validate_run_plan(
    record: RunCheckpointRecord,
    *,
    run_id: str,
    plan_fingerprint: str,
    checkpoint_path: str | Path | None = None,
    result_protocol: str = "result-shard/v1",
) -> None:
    expected = {
        "run_id": run_id,
        "plan_fingerprint": plan_fingerprint,
        "framework_version": __version__,
        "schema_version": RUN_CHECKPOINT_SCHEMA_VERSION,
        "result_protocol": result_protocol,
    }
    mismatches = tuple(
        (name, getattr(record, name), value)
        for name, value in expected.items()
        if getattr(record, name) != value
    )
    if mismatches:
        raise ConfigurationError(
            _run_identity_mismatch_message(mismatches, checkpoint_path=checkpoint_path)
        )


def validate_run_checkpoint(checkpoint_path: str | Path, *, record: RunCheckpointRecord) -> bool:
    path = _run_checkpoint_path(checkpoint_path, run_id=record.run_id)
    if not path.exists():
        return False
    existing = _load_run_checkpoint(path)
    _validate_compatible_record(existing, expected=record, checkpoint_path=path)
    return True


def create_run_checkpoint(checkpoint_path: str | Path, *, record: RunCheckpointRecord) -> Path:
    if record.status != "running":
        raise ValueError("new run checkpoint must start in running status")
    path = _run_checkpoint_path(checkpoint_path, run_id=record.run_id)
    if path.exists():
        existing = _load_run_checkpoint(path)
        _validate_compatible_record(existing, expected=record, checkpoint_path=path)
        if existing.status == "incomplete":
            _write_json_atomically(path, record.to_dict(), exclusive=False)
        return path
    _write_json_atomically(path, record.to_dict(), exclusive=True)
    return path


def finalize_run_checkpoint(
    checkpoint_path: str | Path,
    *,
    record: RunCheckpointRecord,
    output_summary: Mapping[str, object],
) -> Path:
    path = _run_checkpoint_path(checkpoint_path, run_id=record.run_id)
    if not path.exists():
        raise DataInvariantError(f"run checkpoint does not exist: {path}")
    existing = _load_run_checkpoint(path)
    _validate_compatible_record(existing, expected=record, checkpoint_path=path)
    finalized = replace(record, status="finalized", output_summary=dict(output_summary))
    _write_json_atomically(path, finalized.to_dict(), exclusive=False)
    return path


def mark_run_checkpoint_incomplete(
    checkpoint_path: str | Path,
    *,
    record: RunCheckpointRecord,
    output_summary: Mapping[str, object] | None = None,
) -> Path:
    """Persist a resumable terminal state after Writer reconciliation fails."""

    path = _run_checkpoint_path(checkpoint_path, run_id=record.run_id)
    if not path.exists():
        raise DataInvariantError(f"run checkpoint does not exist: {path}")
    existing = _load_run_checkpoint(path)
    _validate_compatible_record(existing, expected=record, checkpoint_path=path)
    incomplete = replace(
        record,
        status="incomplete",
        output_summary=None if output_summary is None else dict(output_summary),
    )
    _write_json_atomically(path, incomplete.to_dict(), exclusive=False)
    return path


def _run_checkpoint_path(checkpoint_path: str | Path, *, run_id: str) -> Path:
    return checkpoint_run_directory(checkpoint_path, run_id=run_id) / _RUN_RECORD_FILENAME


def _validate_compatible_record(
    existing: RunCheckpointRecord,
    *,
    expected: RunCheckpointRecord,
    checkpoint_path: str | Path | None = None,
) -> None:
    fields = (
        "run_id",
        "plan_fingerprint",
        "source_fingerprint",
        "framework_version",
        "schema_version",
        "result_protocol",
    )
    mismatches = tuple(
        (name, getattr(existing, name), getattr(expected, name))
        for name in fields
        if getattr(existing, name) != getattr(expected, name)
    )
    if mismatches:
        raise ConfigurationError(
            _run_identity_mismatch_message(mismatches, checkpoint_path=checkpoint_path)
        )


def _run_identity_mismatch_message(
    mismatches: Iterable[tuple[str, object, object]],
    *,
    checkpoint_path: str | Path | None,
) -> str:
    meanings = {
        "run_id": "a different logical run was requested",
        "plan_fingerprint": (
            "the Recipe, Reader dataset path, component configuration, or execution plan changed"
        ),
        "source_fingerprint": "the frozen input datasets or Episode identities changed",
        "framework_version": "the checkpoint was created by a different framework version",
        "schema_version": "the checkpoint schema is incompatible with this framework",
        "result_protocol": "the checkpoint result storage protocol changed",
    }
    details = "; ".join(
        f"{name}: checkpoint={persisted!r}, current={current!r} (meaning: {meanings[name]})"
        for name, persisted, current in mismatches
    )
    location = "" if checkpoint_path is None else f" checkpoint_location={checkpoint_path!s};"
    return (
        "checkpoint cannot be resumed because immutable identity fields differ;"
        f"{location} {details}. Recovery: restore the original run inputs and plan, or use "
        "a new run_id/checkpoint directory. The existing checkpoint was not modified."
    )


def _load_run_checkpoint(path: Path) -> RunCheckpointRecord:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DataInvariantError(f"failed to read run checkpoint {path}: {error}") from error
    if not isinstance(raw, dict):
        raise DataInvariantError(f"run checkpoint must contain a JSON object: {path}")
    try:
        return RunCheckpointRecord.from_dict(raw)
    except (TypeError, ValueError) as error:
        raise DataInvariantError(f"invalid run checkpoint {path}: {error}") from error


def _canonical_json_line(value: Mapping[str, Any]) -> bytes:
    return canonical_bytes(value) + b"\n"


def _write_json_atomically(path: Path, payload: Mapping[str, Any], *, exclusive: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(
                payload,
                temporary_file,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            temporary_file.flush()
            os.chmod(temporary_file.name, _RUN_RECORD_FILE_MODE)
            os.fsync(temporary_file.fileno())
        if exclusive and path.exists():
            raise FileExistsError(path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
