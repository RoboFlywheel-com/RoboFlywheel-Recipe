"""Immutable publication of validated Dataset semantic mappings."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe.common.core import ConfigurationError, DatasetManifest
from recipe.common.storage import (
    ArtifactRef,
    OutputKind,
    OutputRouter,
    ProducerIdentity,
    StorageError,
    StorageRole,
    VerificationLevel,
)
from recipe.common.storage._io import compute_file_identity
from recipe.govern.governance.paths import join_dataset_uri
from recipe.govern.governance.schema import validate_governance_run_id


@dataclass(frozen=True)
class DatasetSemanticSchemaPublisher:
    router: OutputRouter
    run_id: str
    stage_name: str
    scratch_root: Path
    include_dataset_outputs: bool = False

    def __post_init__(self) -> None:
        validate_governance_run_id(self.run_id)

    def __call__(self, manifest: DatasetManifest, mapping: Mapping[str, Any]) -> ArtifactRef:
        target = self.router.resolve_dataset(
            OutputKind.GOVERNANCE,
            manifest.dataset_uri,
            run_id=self.run_id if self.include_dataset_outputs else None,
        )
        location = target.store.parse_location(
            join_dataset_uri(
                target.root_uri,
                f"meta/roboflywheel/semantic-parsing/{self.run_id}/schema.json",
            ),
            role=StorageRole.GOVERNANCE,
        )
        payload = (
            json.dumps(
                dict(mapping),
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        )
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.scratch_root) as directory:
            path = Path(directory) / "schema.json"
            path.write_text(payload, encoding="utf-8")
            ref = target.store.commit_file(
                path,
                location,
                compute_file_identity(path),
                kind="dataset_semantic_schema",
                producer=ProducerIdentity(
                    run_id=self.run_id, stage_name=self.stage_name, task_id=manifest.dataset_id
                ),
            )
        verification = target.store.verify(ref, level=VerificationLevel.IDENTITY)
        if not verification.valid:
            raise StorageError(
                f"semantic schema verification failed run_id={self.run_id} "
                f"dataset_id={manifest.dataset_id} stage={self.stage_name} "
                f"uri={location.uri}: {verification.message}"
            )
        return ref


def bind_semantic_schema_publication(
    stages: Iterable[object],
    *,
    router: OutputRouter | None,
    run_id: str,
    scratch_root: Path,
    include_dataset_outputs: bool,
) -> None:
    from recipe.govern.stages.datasets.semantic_parsing import DatasetSemanticParsingStage

    for stage in stages:
        if not isinstance(stage, DatasetSemanticParsingStage):
            continue
        if router is None:
            raise ConfigurationError("semantic schema publication requires explicit output stores")
        stage.bind_schema_publisher(
            DatasetSemanticSchemaPublisher(
                router=router,
                run_id=run_id,
                stage_name=stage.name,
                scratch_root=scratch_root,
                include_dataset_outputs=include_dataset_outputs,
            )
        )
