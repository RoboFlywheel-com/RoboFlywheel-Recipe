"""Completion-last binding of an external Provider to one Curator pass segment."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from recipe.common.core.errors import DataInvariantError
from recipe.common.observability.status.input_data import InputDataSummary
from recipe.executor.ray_data import ExecutionResult
from recipe.govern.pipeline.multipass._diagnostics import (
    collect_field_mismatches,
    format_field_mismatches,
)
from recipe.govern.pipeline.multipass.candidate_graph import (
    CandidateGraphProvider,
    CandidateGraphReference,
)
from recipe.govern.pipeline.multipass.models import canonical_json_bytes, digest_json
from recipe.govern.pipeline.multipass.pass1 import compute_frozen_source_identity
from recipe.govern.pipeline.multipass.planner import FrozenPlanIdentity
from recipe.govern.pipeline.multipass.provider import ProviderManifest, validate_provider_identity
from recipe.govern.pipeline.planning import ExecutionPlan, PipelineSegment
from recipe.govern.stages.readers import LeRobotReader

EXTERNAL_PROVIDER_COMPLETION_SCHEMA_VERSION = "1"
_EXTERNAL_PROVIDER_COMPLETION_FILENAME = "external-provider-completion.json"


@dataclass(frozen=True, slots=True)
class ExternalProviderSegmentCompletion:
    """Identity binding for a validated external Provider reference."""

    run_id: str
    segment: str
    execution_plan_fingerprint: str
    source_fingerprint: str
    dataset_catalog_digest: str
    episode_index_manifest_digest: str
    provider_reference_fingerprint: str
    provider_manifest_digest: str
    provider_run_id: str
    provider_segment: str
    status: str = "committed"
    schema_version: str = EXTERNAL_PROVIDER_COMPLETION_SCHEMA_VERSION
    completion_digest: str = ""

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "segment",
            "execution_plan_fingerprint",
            "source_fingerprint",
            "dataset_catalog_digest",
            "episode_index_manifest_digest",
            "provider_reference_fingerprint",
            "provider_manifest_digest",
            "provider_run_id",
            "provider_segment",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.status != "committed":
            raise ValueError("external Provider completion status must be 'committed'")
        if self.schema_version != EXTERNAL_PROVIDER_COMPLETION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported external Provider completion schema {self.schema_version!r}"
            )
        expected = self.compute_digest()
        if self.completion_digest and self.completion_digest != expected:
            raise ValueError(
                "external Provider completion digest does not match contents: "
                f"stored_completion_digest={self.completion_digest!r}, "
                f"computed_completion_digest={expected!r}"
            )
        object.__setattr__(self, "completion_digest", expected)

    def payload(self) -> dict[str, object]:
        return {
            "dataset_catalog_digest": self.dataset_catalog_digest,
            "episode_index_manifest_digest": self.episode_index_manifest_digest,
            "execution_plan_fingerprint": self.execution_plan_fingerprint,
            "provider_manifest_digest": self.provider_manifest_digest,
            "provider_reference_fingerprint": self.provider_reference_fingerprint,
            "provider_run_id": self.provider_run_id,
            "provider_segment": self.provider_segment,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "segment": self.segment,
            "source_fingerprint": self.source_fingerprint,
            "status": self.status,
        }

    def compute_digest(self) -> str:
        return digest_json(self.payload())

    def to_dict(self) -> dict[str, object]:
        return {**self.payload(), "completion_digest": self.completion_digest}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ExternalProviderSegmentCompletion:
        expected = {
            "completion_digest",
            "dataset_catalog_digest",
            "episode_index_manifest_digest",
            "execution_plan_fingerprint",
            "provider_manifest_digest",
            "provider_reference_fingerprint",
            "provider_run_id",
            "provider_segment",
            "run_id",
            "schema_version",
            "segment",
            "source_fingerprint",
            "status",
        }
        if set(raw) != expected:
            raise ValueError("invalid external Provider completion fields")
        try:
            return cls(**cast(dict[str, str], dict(raw)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid external Provider completion: {error}") from error


@dataclass(frozen=True, slots=True)
class ExternalProviderRunResult:
    """Validated external Provider plus the frozen source identity it covers."""

    run_id: str
    segment: str
    plan: ExecutionPlan
    source_fingerprint: str
    frozen_plan_identity: FrozenPlanIdentity
    provider_manifest: ProviderManifest
    completion: ExternalProviderSegmentCompletion
    execution: ExecutionResult
    resumed: bool
    input_data_summary: InputDataSummary | None = None


class CandidateGraphPass1Runner:
    """Bind an external candidate graph without executing a distributed Pass 1."""

    def run(
        self,
        *,
        reader: LeRobotReader,
        plan: ExecutionPlan,
        segment: PipelineSegment,
        reference: CandidateGraphReference,
        completion_directory: str | Path,
        run_id: str,
    ) -> tuple[ExternalProviderRunResult, CandidateGraphProvider]:
        frozen_plan = reader.freeze_task_plan()
        source_fingerprint, frozen_identity = compute_frozen_source_identity(frozen_plan)
        provider = CandidateGraphProvider(reference)
        manifest = validate_provider_identity(
            provider,
            source_fingerprint=source_fingerprint,
            dataset_catalog_digest=frozen_identity.dataset_catalog_digest,
            episode_index_manifest_digest=frozen_identity.episode_index_manifest_digest,
        )
        completion = ExternalProviderSegmentCompletion(
            run_id=run_id,
            segment=segment.name,
            execution_plan_fingerprint=plan.fingerprint,
            source_fingerprint=source_fingerprint,
            dataset_catalog_digest=frozen_identity.dataset_catalog_digest,
            episode_index_manifest_digest=frozen_identity.episode_index_manifest_digest,
            provider_reference_fingerprint=reference.fingerprint,
            provider_manifest_digest=manifest.manifest_digest,
            provider_run_id=manifest.run_id,
            provider_segment=manifest.segment,
        )
        path = (
            Path(completion_directory).expanduser().resolve()
            / _EXTERNAL_PROVIDER_COMPLETION_FILENAME
        )
        resumed = False
        if path.is_file():
            existing = _load_completion(path)
            if existing != completion:
                mismatches = collect_field_mismatches(
                    existing.payload(),
                    completion.payload(),
                )
                raise DataInvariantError(
                    "external Provider completion is incompatible with current input/plan and "
                    "cannot be resumed because immutable identity fields differ; "
                    f"completion_path={path}; "
                    + format_field_mismatches(
                        mismatches,
                        persisted_label="completion",
                        current_label="current_run",
                    )
                    + ". Recovery: restore the original input, plan, and Provider reference, "
                    "or use a new run_id and empty completion directory. Existing artifacts "
                    "were not modified."
                )
            completion = existing
            resumed = True
        else:
            _write_json_atomically(path, completion.to_dict())
        result = ExternalProviderRunResult(
            run_id=run_id,
            segment=segment.name,
            plan=plan,
            source_fingerprint=source_fingerprint,
            frozen_plan_identity=frozen_identity,
            provider_manifest=manifest,
            completion=completion,
            execution=ExecutionResult(
                outputs=(),
                failures=(),
                skipped=(),
                output_count=0,
                failure_count=0,
                skipped_count=0,
            ),
            resumed=resumed,
            input_data_summary=frozen_plan.input_data_summary,
        )
        return result, provider


def _load_completion(path: Path) -> ExternalProviderSegmentCompletion:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("completion must be an object")
        return ExternalProviderSegmentCompletion.from_dict(raw)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise DataInvariantError(
            f"failed to load external Provider completion {path}: {error}"
        ) from error


def _write_json_atomically(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_json_bytes(dict(payload)) + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
