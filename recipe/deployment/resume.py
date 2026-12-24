"""Compatibility checks and evidence for a changed Deployment on Run recovery."""

from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import Mapping
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError

# These settings affect an attempt's resources or cache lifecycle, not committed
# Task identity or the location and format of published artifacts.
_RESUME_MUTABLE_PREFIXES = (
    ("runtime", "multipass_schedule"),
    ("execution", "training_recovery"),
    ("runtime", "result_processing_memory_budget_mib"),
    ("runtime", "result_processing_memory_budget_bytes"),
    ("runtime", "plan_memory_budget_mib"),
    ("runtime", "checkpoint_lmdb_map_size_mib"),
    ("execution", "max_serialized_task_mib"),
    ("execution", "stage_overrides"),
    ("execution", "cooperative_tail"),
    ("storage", "catalog_max_size_mib"),
    ("runtime", "evidence"),
    ("runtime", "metrics"),
    ("runtime", "status_refresh_seconds"),
    ("runtime", "checkpoint", "lmdb_map_size_bytes"),
    ("runtime", "plan_store", "plan_memory_budget_bytes"),
    ("execution", "memory"),
    ("execution", "ray_data"),
    ("opensearch", "transport", "options", "query_workers"),
    ("opensearch", "transport", "options", "max_in_flight"),
    ("dedup_verification", "max_in_flight_requests"),
    ("storage", "transfer"),
    ("storage", "cache", "mode"),
    ("storage", "cache", "delete_concurrency"),
    ("storage", "catalog", "max_bytes"),
)


def record_compatible_deployment_resume(
    target: Path,
    requested: Mapping[str, object],
) -> None:
    """Keep the original snapshot and record a compatible effective attempt."""

    try:
        existing = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ConfigurationError(f"cannot read Deployment snapshot at {target}") from error
    if not isinstance(existing, Mapping):
        raise ConfigurationError(f"Deployment snapshot must be a mapping: {target}")
    from recipe.deployment.configuration import DeploymentProfile, effective_contract_versions

    for value in (existing, requested):
        if value.get("schema_version") == "3":
            DeploymentProfile.from_dict(value)
        else:
            DeploymentProfile.from_effective_dict(value)
    active_path = target.parent / "deployment-current.yaml"
    active = existing
    if active_path.exists():
        try:
            active = yaml.safe_load(active_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            raise ConfigurationError(f"cannot read active Deployment at {active_path}") from error
        if not isinstance(active, Mapping):
            raise ConfigurationError(f"active Deployment must be a mapping: {active_path}")
    previous_mode = _cache_mode(active)
    requested_mode = _cache_mode(requested)
    if previous_mode == "run_scoped" and requested_mode == "reusable":
        raise ConfigurationError(
            "Deployment cannot resume with run_scoped to reusable cache.mode change; "
            "an earlier attempt may have pending deletion"
        )

    def comparable(snapshot: Mapping[str, object]) -> Mapping[str, object]:
        if snapshot.get("schema_version") != "4":
            return snapshot
        return {
            **snapshot,
            "contract_versions": effective_contract_versions(
                snapshot.get("contract_versions"), snapshot.get("execution")
            ),
        }

    conflicts = tuple(
        ".".join(path)
        for path in _changed_paths(comparable(existing), comparable(requested))
        if not any(path[: len(prefix)] == prefix for prefix in _RESUME_MUTABLE_PREFIXES)
    )
    if conflicts:
        raise ConfigurationError(
            f"Deployment cannot resume with incompatible changes at {target}: "
            + ", ".join(conflicts[:8])
        )
    if existing == requested:
        if active_path.exists():
            _replace_atomic(
                active_path,
                yaml.safe_dump(dict(requested), sort_keys=True, allow_unicode=True).encode("utf-8"),
            )
        return
    payload = yaml.safe_dump(dict(requested), sort_keys=True, allow_unicode=True).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    resume_dir = target.parent / "deployment-resumes"
    resume_dir.mkdir(parents=True, exist_ok=True)
    snapshot = resume_dir / f"{digest}.yaml"
    _write_immutable(snapshot, payload)
    _replace_atomic(active_path, payload)


def _cache_mode(value: Mapping[str, object]) -> object:
    storage = value.get("storage")
    if not isinstance(storage, Mapping):
        return None
    cache = storage.get("cache")
    return cache.get("mode") if isinstance(cache, Mapping) else None


def _changed_paths(
    existing: object, requested: object, path: tuple[str, ...] = ()
) -> tuple[tuple[str, ...], ...]:
    if isinstance(existing, Mapping) and isinstance(requested, Mapping):
        changes: list[tuple[str, ...]] = []
        for key in sorted(set(existing) | set(requested)):
            child = (*path, str(key))
            if key not in existing or key not in requested:
                changes.append(child)
            else:
                changes.extend(_changed_paths(existing[key], requested[key], child))
        return tuple(changes)
    if existing != requested:
        return (path,)
    return ()


def _write_immutable(target: Path, payload: bytes) -> None:
    if target.exists():
        if target.read_bytes() != payload:
            raise ConfigurationError(f"Deployment resume snapshot differs: {target}")
        return
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError as error:
            if target.read_bytes() != payload:
                raise ConfigurationError(f"Deployment resume snapshot differs: {target}") from error
    finally:
        temporary.unlink(missing_ok=True)


def _replace_atomic(target: Path, payload: bytes) -> None:
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
