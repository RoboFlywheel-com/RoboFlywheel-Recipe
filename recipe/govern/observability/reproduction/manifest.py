"""Build and persist validated Reader-start reproduction manifests."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar, cast

from recipe.common.core.errors import CuratorError
from recipe.common.observability.evidence.identity import canonical_sha256
from recipe.common.observability.evidence.incidents.models import IncidentRecord
from recipe.common.observability.evidence.incidents.store import attach_repro_manifest
from recipe.common.observability.evidence.paths import EvidencePaths
from recipe.common.observability.evidence.run_models import RunEvidenceManifest
from recipe.govern.observability.reproduction.models import ReproManifest, ReproSafetyLimits
from recipe.govern.spec import GovernSpec


class ReproManifestError(ValueError):
    """Raised when trusted evidence cannot produce a valid reproduction manifest."""


_T = TypeVar("_T")


def create_repro_manifest(
    *,
    run_id: str,
    incident_id: str,
    paths: EvidencePaths,
    recipe_path: Path | None = None,
) -> ReproManifest:
    """Validate Run/Incident evidence, build a bounded manifest, and publish it last."""

    run_manifest = _load_object(paths.run_manifest_file, RunEvidenceManifest.from_dict)
    if run_manifest.run_id != run_id:
        raise ReproManifestError("run manifest run_id does not match requested run")
    incident_paths = paths.incident(incident_id)
    incident = _load_object(incident_paths.incident_file, IncidentRecord.from_dict)
    if incident.run_id != run_id or incident.incident_id != incident_id:
        raise ReproManifestError("incident identity does not match requested run/incident")
    if incident_paths.repro_manifest_file.is_file() and recipe_path is None:
        existing = load_repro_manifest(incident_paths.repro_manifest_file)
        if existing.original_run_id != run_id or existing.incident_id != incident_id:
            raise ReproManifestError("existing repro manifest identity does not match request")
        attach_repro_manifest(paths=incident_paths, manifest=existing.to_dict())
        return existing

    canonical_recipe = None
    if recipe_path is not None:
        recipe = GovernSpec.from_yaml(recipe_path)
        canonical_recipe = recipe.to_dict()
        if canonical_sha256(canonical_recipe) != run_manifest.plan.recipe_fingerprint:
            raise ReproManifestError("Recipe fingerprint does not match Run evidence")

    missing = set(run_manifest.missing)
    missing.update(incident.missing)
    if not incident.episode_samples:
        missing.add("episode_allowlist")
    if canonical_recipe is None:
        missing.add("canonical_recipe")
    for dataset in run_manifest.datasets:
        if dataset.artifact_checksum is None:
            missing.add(f"dataset_artifact_checksum:{dataset.dataset_id}")
    for episode in incident.episode_samples:
        if episode.artifact_checksum is None:
            missing.add(f"episode_artifact_checksum:{episode.episode_uid}")
    for field_name in (
        "batch_size",
        "parallelism",
        "in_flight",
        "flow_generation",
        "execution_condition_digest",
    ):
        if getattr(incident.load, field_name) is None:
            missing.add(f"load.{field_name}")

    observed_parallelism = incident.load.parallelism or incident.load.actor_pool_size or 1
    limits = ReproSafetyLimits(
        max_episodes=max(1, len(incident.episode_samples)),
        max_wall_time_seconds=900.0,
        max_parallelism=max(1, observed_parallelism),
        allow_gpu=any(stage.gpus > 0 for stage in run_manifest.plan.stages),
    )
    manifest = ReproManifest(
        original_run_id=run_id,
        incident_id=incident_id,
        created_at=_utc_now(),
        failure_signature=incident.failure_signature,
        expected_triggers=(incident.trigger,),
        expected_failure_signatures=(incident.failure_signature.value,),
        episode_allowlist=incident.episode_samples,
        code=run_manifest.code,
        plan=run_manifest.plan,
        datasets=run_manifest.datasets,
        deployment=run_manifest.deployment,
        load=incident.load,
        topology=incident.topology,
        canonical_recipe=canonical_recipe,
        replayable=bool(incident.episode_samples) and canonical_recipe is not None,
        safety_limits=limits,
        missing=tuple(sorted(missing)),
    )
    attach_repro_manifest(paths=incident_paths, manifest=manifest.to_dict())
    return manifest


def load_repro_manifest(path: Path) -> ReproManifest:
    return _load_object(path, ReproManifest.from_dict)


def _load_object(path: Path, loader: Callable[[Mapping[str, object]], _T]) -> _T:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ReproManifestError(f"cannot read evidence object {path}: {error}") from error
    if not isinstance(raw, Mapping) or any(not isinstance(key, str) for key in raw):
        raise ReproManifestError(f"evidence object must be a JSON object: {path}")
    try:
        return loader(cast(Mapping[str, object], raw))
    except (CuratorError, TypeError, ValueError) as error:
        raise ReproManifestError(f"invalid evidence object {path}: {error}") from error


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
