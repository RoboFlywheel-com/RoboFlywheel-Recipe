"""Publish component-owned Dataset reports without interpreting their business fields."""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe.common.core import ConfigurationError, ContractError, DatasetManifest
from recipe.common.storage import (
    ArtifactRef,
    OutputKind,
    OutputRouter,
    ProducerIdentity,
    ResolvedOutputTarget,
    StorageError,
    StorageRole,
    VerificationLevel,
)
from recipe.common.storage._io import compute_file_identity
from recipe.govern.governance.paths import join_dataset_uri
from recipe.govern.governance.schema import validate_governance_run_id


@dataclass(frozen=True)
class DatasetStageReport:
    filename: str
    payload: Mapping[str, Any]
    summary: Mapping[str, Any]


@dataclass(frozen=True)
class DatasetReportPublication:
    dataset_id: str
    source_dataset_uri: str
    stage_name: str
    artifact_ref: ArtifactRef
    summary: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "source_dataset_uri": self.source_dataset_uri,
            "stage_name": self.stage_name,
            "artifact_ref": self.artifact_ref.to_dict(),
            "summary": dict(self.summary),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DatasetReportPublication:
        if set(raw) != {
            "dataset_id",
            "source_dataset_uri",
            "stage_name",
            "artifact_ref",
            "summary",
        }:
            raise ValueError("invalid DatasetReportPublication fields")
        for key in ("dataset_id", "source_dataset_uri", "stage_name"):
            if not isinstance(raw[key], str) or not raw[key].strip():
                raise ValueError(f"DatasetReportPublication {key} must be non-empty")
        if not isinstance(raw["summary"], Mapping):
            raise ValueError("DatasetReportPublication summary must be a mapping")
        return cls(
            raw["dataset_id"],
            raw["source_dataset_uri"],
            raw["stage_name"],
            ArtifactRef.from_dict(raw["artifact_ref"]),
            dict(raw["summary"]),
        )


def commit_dataset_report_file(
    path: Path,
    *,
    target: ResolvedOutputTarget,
    manifest: DatasetManifest,
    run_id: str,
    stage_name: str,
    summary: Mapping[str, Any],
) -> DatasetReportPublication:
    location = target.store.parse_location(
        join_dataset_uri(
            target.root_uri, f"meta/roboflywheel/dataset-reports/{run_id}/{path.name}"
        ),
        role=StorageRole.GOVERNANCE,
    )
    ref = target.store.commit_file(
        path,
        location,
        compute_file_identity(path),
        kind="dataset_stage_report",
        producer=ProducerIdentity(
            run_id=run_id, stage_name=stage_name, task_id=manifest.dataset_id
        ),
    )
    verification = target.store.verify(ref, level=VerificationLevel.CONTENT)
    if not verification.valid:
        raise StorageError(
            f"Dataset report verification failed run_id={run_id} "
            f"dataset_id={manifest.dataset_id} stage={stage_name}: {verification.message}"
        )
    return DatasetReportPublication(
        manifest.dataset_id, manifest.dataset_uri, stage_name, ref, summary
    )


def publish_dataset_reports(
    *,
    reporters: Iterable[object],
    dataset_inputs: Iterable[tuple[DatasetManifest, Mapping[str, Any]]],
    router: OutputRouter | None,
    run_id: str,
    scratch_root: Path,
    include_dataset_outputs: bool = False,
) -> tuple[DatasetReportPublication, ...]:
    """Call optional ``build_dataset_report(manifest, results)`` hooks once per Dataset."""

    validate_governance_run_id(run_id)
    builders = [
        (getattr(reporter, "name", type(reporter).__name__), builder)
        for reporter in reporters
        if callable(builder := getattr(reporter, "build_dataset_report", None))
    ]
    if not builders:
        return ()
    published = []
    for manifest, results in dataset_inputs:
        for stage_name, builder in builders:
            report = builder(manifest, results)
            if report is None:
                continue
            if not isinstance(report, DatasetStageReport):
                raise ContractError(f"{stage_name} must return a DatasetStageReport or null")
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json", report.filename) is None:
                raise ContractError(f"{stage_name} Dataset report filename must be a JSON basename")
            if router is None:
                raise ConfigurationError(
                    "Dataset report publication requires explicit output stores"
                )
            target = router.resolve_dataset(
                OutputKind.GOVERNANCE,
                manifest.dataset_uri,
                run_id=run_id if include_dataset_outputs else None,
            )
            payload = (
                json.dumps(
                    dict(report.payload),
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode()
            summary = json.loads(json.dumps(dict(report.summary), allow_nan=False))
            scratch_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=scratch_root) as directory:
                path = Path(directory) / report.filename
                path.write_bytes(payload)
                published.append(
                    commit_dataset_report_file(
                        path,
                        target=target,
                        manifest=manifest,
                        run_id=run_id,
                        stage_name=stage_name,
                        summary=summary,
                    )
                )
    return tuple(published)
