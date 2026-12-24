"""Pass 1 projection and worker Sink for lightweight inline evidence."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest, Episode, GovernanceOutcome
from recipe.common.core.stage import Stage, StageRole
from recipe.common.core.tasks import EpisodeTask
from recipe.govern.pipeline.multipass.episode_state import capture_episode_state
from recipe.govern.pipeline.multipass.inline_provider import (
    InlineEvidenceAttempt,
    InlineEvidenceRecord,
    InlineEvidenceStore,
)
from recipe.govern.pipeline.multipass.models import canonical_json_bytes, digest_json
from recipe.govern.pipeline.multipass.provider import ProviderKind
from recipe.govern.pipeline.multipass.task_state import (
    Pass1TaskPayload,
    task_state_identity,
    validate_task_states,
)

INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME = "recipe.inline_evidence"
INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION = "1"


@dataclass(frozen=True, slots=True)
class InlineEvidenceProjection:
    """Explicit mapping from evidence names to exact ``Episode.metadata`` keys."""

    fields: Mapping[str, str]
    state_metadata_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.fields, Mapping) or not self.fields:
            raise ValueError("inline evidence fields must be a non-empty mapping")
        normalized: dict[str, str] = {}
        for evidence_name, metadata_key in self.fields.items():
            if not isinstance(evidence_name, str) or not evidence_name.strip():
                raise ValueError("inline evidence field names must be non-empty strings")
            if not isinstance(metadata_key, str) or not metadata_key.strip():
                raise ValueError("inline evidence metadata keys must be non-empty strings")
            normalized[evidence_name] = metadata_key
        object.__setattr__(self, "fields", dict(sorted(normalized.items())))
        if not isinstance(self.state_metadata_keys, (tuple, list)) or any(
            not isinstance(key, str) or not key.strip() for key in self.state_metadata_keys
        ):
            raise ValueError("state_metadata_keys must be a sequence of non-empty keys")
        if len(set(self.state_metadata_keys)) != len(self.state_metadata_keys):
            raise ValueError("state_metadata_keys must be unique")
        object.__setattr__(self, "state_metadata_keys", tuple(sorted(self.state_metadata_keys)))

    @property
    def provider_kind(self) -> ProviderKind:
        return ProviderKind.INLINE_EVIDENCE

    @property
    def payload_schema_name(self) -> str:
        return INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME

    @property
    def payload_schema_version(self) -> str:
        return INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION

    @property
    def fingerprint(self) -> str:
        return digest_json(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "fields": dict(self.fields),
            "type": "inline_evidence",
            **(
                {"state_metadata_keys": list(self.state_metadata_keys)}
                if self.state_metadata_keys
                else {}
            ),
        }

    def project(self, episode: Episode, *, dataset_id: str) -> InlineEvidenceRecord:
        """Project one Episode without consulting fields, media, or hidden metadata."""

        missing = [key for key in self.fields.values() if key not in episode.metadata]
        if missing:
            names = ", ".join(sorted(missing))
            raise DataInvariantError(
                "inline evidence projection is missing Episode.metadata keys: "
                f"episode_uid={episode.episode_uid}, keys={names}"
            )
        evidence = {
            evidence_name: episode.metadata[metadata_key]
            for evidence_name, metadata_key in self.fields.items()
        }
        try:
            normalized = canonical_json_bytes(evidence)
        except (TypeError, ValueError) as error:
            raise DataInvariantError(
                "inline evidence projection produced a non-finite JSON value: "
                f"episode_uid={episode.episode_uid}, error={error}"
            ) from error
        # The canonical round trip detaches evidence from mutable Episode metadata.
        projected = json.loads(normalized)
        return InlineEvidenceRecord(
            dataset_id=dataset_id,
            source_order=episode.source_ref.source_order,
            episode_uid=episode.episode_uid,
            evidence=projected,
        )


@dataclass(frozen=True, slots=True)
class _InlineEvidenceSinkProperties:
    deterministic: bool = False
    idempotent: bool = True
    has_side_effects: bool = True
    allows_retry: bool = True
    allows_task_skip: bool = False


class InlineEvidenceSink(Stage[EpisodeTask, InlineEvidenceAttempt | Pass1TaskPayload]):
    """Persist one immutable provider attempt for each stable EpisodeTask."""

    def __init__(
        self,
        *,
        store: InlineEvidenceStore,
        run_id: str,
        segment: str,
        projection: InlineEvidenceProjection,
        dataset_manifests: Iterable[DatasetManifest],
        capture_state: bool = False,
        dataset_ordinals: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(name=f"{segment}.inline_evidence", role=StageRole.SINK)
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(segment, str) or not segment.strip():
            raise ValueError("segment must be a non-empty string")
        manifests = tuple(dataset_manifests)
        if not manifests:
            raise ValueError("dataset_manifests must not be empty")
        catalog: dict[tuple[str, str], tuple[str, int]] = {}
        for dataset_ordinal, manifest in enumerate(manifests):
            key = (manifest.format_name, manifest.dataset_uri)
            identity = (
                manifest.dataset_id,
                dataset_ordinal
                if dataset_ordinals is None
                else dataset_ordinals[manifest.dataset_id],
            )
            existing = catalog.setdefault(key, identity)
            if existing != identity:
                raise ValueError(
                    "dataset_manifests contain a conflicting identity for the same source: "
                    f"format_name={manifest.format_name!r}, dataset_uri={manifest.dataset_uri!r}, "
                    f"first_dataset_id={existing[0]!r}, first_dataset_ordinal={existing[1]}, "
                    f"conflicting_dataset_id={identity[0]!r}, "
                    f"conflicting_dataset_ordinal={identity[1]}"
                )
        self.store = store
        self.capture_state = capture_state
        self.run_id = run_id
        self.segment = segment
        self.projection = projection
        self._dataset_catalog = catalog
        self.properties = _InlineEvidenceSinkProperties()
        self.result_validators: tuple[tuple[str, Callable[[Episode, object], object]], ...] = ()

    def process(self, task: EpisodeTask) -> InlineEvidenceAttempt | Pass1TaskPayload:
        for episode in task.episodes:
            for stage_name, validate in self.result_validators:
                outcome = next(
                    (
                        record.outcome
                        for record in reversed(episode.governance)
                        if record.stage_name == stage_name
                    ),
                    None,
                )
                if outcome is GovernanceOutcome.SKIPPED:
                    continue
                result = episode.metadata.get("operator_results", {}).get(stage_name)
                try:
                    validate(episode, result)
                except DataInvariantError as error:
                    raise DataInvariantError(
                        f"invalid Pass 1 result episode_uid={episode.episode_uid} "
                        f"stage={stage_name}: {error}"
                    ) from error
        first = task.episodes[0]
        dataset_key = (first.source_ref.format_name, first.source_ref.dataset_uri)
        dataset_identity = self._dataset_catalog.get(dataset_key)
        if dataset_identity is None:
            raise DataInvariantError(
                "inline evidence task references a dataset outside the frozen catalog: "
                f"task_id={task.task_id}, dataset_uri={first.source_ref.dataset_uri}"
            )
        dataset_id, dataset_ordinal = dataset_identity
        source_orders = tuple(episode.source_ref.source_order for episode in task.episodes)
        if any(
            current <= previous
            for previous, current in zip(source_orders, source_orders[1:], strict=False)
        ):
            raise DataInvariantError(
                "inline evidence task source_order values must be strictly ascending: "
                f"task_id={task.task_id}"
            )
        records = (
            self.projection.project(episode, dataset_id=dataset_id)
            if episode.is_active and episode.skip_remaining_stage is None
            else InlineEvidenceRecord(
                dataset_id=dataset_id,
                source_order=episode.source_ref.source_order,
                episode_uid=episode.episode_uid,
                evidence={},
            )
            for episode in task.episodes
        )
        logical_shard_id = build_logical_shard_id(
            dataset_ordinal=dataset_ordinal,
            source_order=first.source_ref.source_order,
            task_id=task.task_id,
        )
        if self.capture_state:
            states = []
            for episode in task.episodes:
                baseline = episode.metadata.pop("_multipass_baseline", None)
                if baseline is None:
                    raise DataInvariantError("Pass 1 state is missing its Reader baseline")
                states.append(
                    capture_episode_state(
                        episode, baseline, metadata_keys=self.projection.state_metadata_keys
                    )
                )
            validate_task_states(states)
            return Pass1TaskPayload(
                task_id=task.task_id,
                dataset_id=dataset_id,
                logical_shard_id=logical_shard_id,
                attempt_id=f"attempt-{uuid.uuid4().hex}",
                task_digest=task_state_identity(tuple(episode.ref for episode in task.episodes)),
                records=tuple(records),
                states=tuple(states),
            )
        return self.store.stage_attempt(
            run_id=self.run_id,
            segment=self.segment,
            logical_shard_id=logical_shard_id,
            attempt_id=f"attempt-{uuid.uuid4().hex}",
            records=records,
        )


def build_logical_shard_id(*, dataset_ordinal: int, source_order: int, task_id: str) -> str:
    """Keep manifest shard order aligned with the frozen dataset/source order."""

    return f"dataset-{dataset_ordinal:08d}-{source_order:020d}-{task_id}"
