"""Distributed Pass 2 source that expands committed selector shards into EpisodeRef tasks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.parse import unquote, urlsplit

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.stage import Stage, StageResources, StageRole
from recipe.common.core.tasks import EpisodeRefTask, EpisodeTask
from recipe.govern.pipeline.multipass.models import ControlShard, DecisionOutcome, Pass2PlanRecord
from recipe.govern.stages.lerobot_format import LeRobotV21Format
from recipe.govern.stages.readers.lerobot_v21 import LeRobotReader

if TYPE_CHECKING:
    from recipe.govern.pipeline.multipass.decision_transport import (
        DecisionShardReference,
        LocalDecisionShardReference,
    )
    from recipe.govern.pipeline.multipass.models import Pass2PlanManifest
    from recipe.govern.pipeline.multipass.state_transport import TaskStateReference
    from recipe.govern.pipeline.multipass.storage import CommittedControlStore


@dataclass(frozen=True, slots=True)
class Pass2PlanShardTask:
    """Small Driver-side descriptor for one committed Pass2Plan shard."""

    plan_uri: str
    logical_shard_id: str
    sha256: str
    row_count: int
    dataset_id: str
    first_source_order: int
    last_source_order: int
    excluded_episode_uids: tuple[str, ...] = ()
    pending_episode_uids: tuple[str, ...] = ()

    @property
    def episode_uids(self) -> tuple[str, ...]:
        """Control descriptors expand into Episode tasks at the source Stage."""
        return ()

    @classmethod
    def from_shard(cls, *, root: str | Path, shard: ControlShard) -> Pass2PlanShardTask:
        return cls(
            plan_uri=(Path(root) / shard.path).absolute().as_uri(),
            logical_shard_id=shard.logical_shard_id,
            sha256=shard.sha256,
            row_count=shard.row_count,
            dataset_id=shard.dataset_id,
            first_source_order=shard.first_source_order,
            last_source_order=shard.last_source_order,
        )

    def __post_init__(self) -> None:
        for name, value in (
            ("plan_uri", self.plan_uri),
            ("logical_shard_id", self.logical_shard_id),
            ("sha256", self.sha256),
            ("dataset_id", self.dataset_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if any(not uid.strip() for uid in self.excluded_episode_uids):
            raise ValueError("excluded_episode_uids must contain non-empty strings")
        if len(self.excluded_episode_uids) != len(set(self.excluded_episode_uids)):
            raise ValueError("excluded_episode_uids must not contain duplicates")
        if len(self.pending_episode_uids) != len(set(self.pending_episode_uids)):
            raise ValueError("pending_episode_uids must not contain duplicates")
        if set(self.pending_episode_uids) & set(self.excluded_episode_uids):
            raise ValueError("pending and excluded Episode identities must be disjoint")
        _require_non_negative_integer(self.row_count, "row_count")
        _require_non_negative_integer(self.first_source_order, "first_source_order")
        _require_non_negative_integer(self.last_source_order, "last_source_order")
        if self.row_count == 0:
            raise ValueError("row_count must be positive")
        if self.first_source_order > self.last_source_order:
            raise ValueError("first_source_order must not exceed last_source_order")


@dataclass(frozen=True, slots=True)
class Pass2EpisodeRefTask:
    """One stable pre-read Task carrying its explicit Pass 2 dispositions."""

    episode_refs: tuple[EpisodeRef, ...]
    plan_records: tuple[Pass2PlanRecord, ...]
    source_task_id: str = ""
    episode_positions: tuple[int, ...] = ()
    source_task_digest: str = ""
    episode_states: tuple[Mapping[str, object], ...] = ()
    dataset_operator_results: Mapping[str, object] = field(default_factory=dict)
    state_reference: TaskStateReference | None = None
    decision_shards: tuple[DecisionShardReference | LocalDecisionShardReference, ...] = ()
    task_id: str = field(init=False)

    def __post_init__(self) -> None:
        ref_task = EpisodeRefTask.from_refs(self.episode_refs)
        if len(self.plan_records) != len(self.episode_refs):
            raise DataInvariantError("Pass 2 Task must contain one disposition per EpisodeRef")
        for ref, record in zip(self.episode_refs, self.plan_records, strict=True):
            if (
                ref.episode_uid != record.episode_uid
                or ref.source_ref.source_order != record.source_order
            ):
                raise DataInvariantError("Pass 2 Task disposition does not match its EpisodeRef")
        object.__setattr__(self, "task_id", ref_task.task_id)
        if not self.source_task_id:
            object.__setattr__(self, "source_task_id", ref_task.task_id)
        if not self.episode_positions:
            object.__setattr__(self, "episode_positions", tuple(range(len(self.episode_refs))))
        if (
            len(self.episode_positions) != len(self.episode_refs)
            or any(
                isinstance(position, bool) or not isinstance(position, int) or position < 0
                for position in self.episode_positions
            )
            or len(set(self.episode_positions)) != len(self.episode_positions)
        ):
            raise DataInvariantError("Pass 2 Task has invalid original Episode positions")
        if self.episode_states and len(self.episode_states) != len(self.episode_refs):
            raise DataInvariantError("Pass 2 Task must carry one restored state per Episode")
        if self.state_reference is not None:
            reference = self.state_reference
            if self.episode_states or (
                reference.task_id,
                reference.source_task_id,
                reference.task_digest,
                reference.positions,
            ) != (
                self.task_id,
                self.source_task_id,
                self.source_task_digest,
                self.episode_positions,
            ):
                raise DataInvariantError("Pass 2 Task state reference differs from frozen identity")

    @property
    def episode_uids(self) -> tuple[str, ...]:
        return tuple(ref.episode_uid for ref in self.episode_refs)


class Pass2RefSource(Stage[Pass2PlanShardTask, Pass2EpisodeRefTask]):
    """Read full-coverage plan shards and reconstruct stable pre-read Tasks."""

    CONFIGURATION_STAGE_NAME = "pass2.ref_source"
    CONFIGURATION_RESOURCES = StageResources()

    def __init__(
        self,
        manifests: Mapping[str, DatasetManifest],
    ) -> None:
        super().__init__(
            name=self.CONFIGURATION_STAGE_NAME,
            role=StageRole.SOURCE,
            resources=self.CONFIGURATION_RESOURCES,
        )
        self.manifests = dict(manifests)
        self._plan_shards: dict[str, ControlShard] | None = None
        self._local_decisions: tuple[LocalDecisionShardReference, ...] = ()
        if not self.manifests:
            raise ValueError("Pass2RefSource requires at least one dataset manifest")
        if set(self.manifests) != {manifest.dataset_id for manifest in self.manifests.values()}:
            raise ValueError("Pass2RefSource manifest mapping keys must equal dataset_id")

    @classmethod
    def from_committed_plan(
        cls,
        manifests: Mapping[str, DatasetManifest],
        *,
        plan: Pass2PlanManifest,
        decisions_store: CommittedControlStore,
    ) -> Pass2RefSource:
        """Bind a local decision store for direct use with Pass2ReadAndSeedStage."""
        from recipe.govern.pipeline.multipass.decision_transport import LocalDecisionShardReference

        source = cls(manifests)
        decisions = decisions_store.load_decisions_manifest()
        if decisions.manifest_digest != plan.decisions_manifest_digest:
            raise DataInvariantError("decisions manifest differs from the bound Pass2Plan")
        source._plan_shards = {shard.logical_shard_id: shard for shard in plan.shards}
        source._local_decisions = tuple(
            LocalDecisionShardReference(index, shard, decisions_store)
            for index, shard in enumerate(decisions.shards)
        )
        return source

    def _decision_references(
        self, records: tuple[Pass2PlanRecord, ...]
    ) -> tuple[LocalDecisionShardReference, ...]:
        if self._plan_shards is None:
            # The distributed Runner publishes its own references after Task expansion.
            return ()
        indices = dict.fromkeys(row.decision_ref[0] for row in records if row.decision_ref)
        if any(index >= len(self._local_decisions) for index in indices):
            raise DataInvariantError("Pass 2 decision shard index exceeds its manifest")
        return tuple(self._local_decisions[index] for index in indices)

    def process(self, task: Pass2PlanShardTask) -> tuple[Pass2EpisodeRefTask, ...]:
        if self._plan_shards is not None:
            shard = self._plan_shards.get(task.logical_shard_id)
            if shard is None or shard.sha256 != task.sha256:
                raise DataInvariantError("Pass2Plan shard differs from the bound Pass2Plan")
        try:
            manifest = self.manifests[task.dataset_id]
        except KeyError as error:
            raise DataInvariantError(
                f"Pass2Plan references unknown dataset_id {task.dataset_id!r}"
            ) from error
        path = _local_path(task.plan_uri)
        try:
            payload = path.read_bytes()
        except OSError as error:
            raise DataInvariantError(f"failed to read Pass2Plan shard {path}: {error}") from error
        if hashlib.sha256(payload).hexdigest() != task.sha256:
            raise DataInvariantError(f"Pass2Plan shard digest mismatch: {path}")
        lines = payload.splitlines()
        if len(lines) != task.row_count:
            raise DataInvariantError(f"Pass2Plan shard row_count mismatch: {path}")

        dataset_format = LeRobotV21Format(_local_path(manifest.dataset_uri))
        info = dataset_format.load_info()
        emitted: list[Pass2EpisodeRefTask] = []
        task_refs: list[EpisodeRef] = []
        task_records: list[Pass2PlanRecord] = []
        current_source_task_id: str | None = None
        completed_source_task_ids: set[str] = set()
        excluded = set(task.excluded_episode_uids)
        observed_episode_uids: set[str] = set()
        previous_order: int | None = None
        first_record_order: int | None = None
        last_record_order: int | None = None

        def flush_source_task() -> None:
            if not task_refs:
                return
            assert current_source_task_id is not None
            reconstructed_task = EpisodeRefTask.from_refs(task_refs)
            if reconstructed_task.task_id != current_source_task_id:
                raise DataInvariantError(
                    "Pass2Plan source_task_id does not match the frozen Reader task"
                )
            pending = tuple(
                (position, ref, record)
                for position, (ref, record) in enumerate(zip(task_refs, task_records, strict=True))
                if ref.episode_uid not in excluded
            )
            if pending:
                from recipe.govern.pipeline.multipass.task_state import task_state_identity

                records = tuple(record for _, _, record in pending)
                emitted.append(
                    Pass2EpisodeRefTask(
                        episode_refs=tuple(ref for _, ref, _ in pending),
                        plan_records=records,
                        decision_shards=self._decision_references(records),
                        source_task_id=current_source_task_id,
                        episode_positions=tuple(position for position, _, _ in pending),
                        source_task_digest=task_state_identity(tuple(task_refs)),
                    )
                )
            completed_source_task_ids.add(current_source_task_id)
            task_refs.clear()
            task_records.clear()

        for line_number, line in enumerate(lines, start=1):
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("record must be a JSON object")
                record = Pass2PlanRecord.from_dict(cast(Mapping[str, object], raw))
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise DataInvariantError(
                    f"invalid Pass2Plan record {path}:{line_number}: {error}"
                ) from error
            if record.dataset_id != task.dataset_id:
                raise DataInvariantError("Pass2Plan shard contains a different dataset_id")
            if previous_order is not None and record.source_order <= previous_order:
                raise DataInvariantError("Pass2Plan shard source_order values must be ascending")
            previous_order = record.source_order
            if first_record_order is None:
                first_record_order = record.source_order
            last_record_order = record.source_order
            episode_index = (
                record.source_order
                if record.source_episode_index is None
                else record.source_episode_index
            )
            data_path = dataset_format.episode_data_path(episode_index, info=info)
            source_ref = SourceRef(
                format_name=manifest.format_name,
                dataset_uri=manifest.dataset_uri,
                episode_key=str(episode_index),
                source_order=record.source_order,
                data_path=data_path.relative_to(dataset_format.root).as_posix(),
                data_version=record.data_version,
                data_size_bytes=record.data_size_bytes,
                data_sha256=record.data_sha256,
            )
            reconstructed = EpisodeRef.from_source(
                source_ref,
                frame_count=record.frame_count,
                task_names=record.task_names,
                task_indices=record.task_indices,
            )
            if reconstructed.episode_uid != record.episode_uid:
                raise DataInvariantError(
                    f"Pass2Plan episode_uid mismatch for dataset={record.dataset_id} "
                    f"source_order={record.source_order}"
                )
            if record.source_task_id != current_source_task_id:
                flush_source_task()
                if record.source_task_id in completed_source_task_ids:
                    raise DataInvariantError(
                        "Pass2Plan source_task_id records must form one contiguous group"
                    )
                current_source_task_id = record.source_task_id
            task_refs.append(reconstructed)
            task_records.append(record)
            observed_episode_uids.add(reconstructed.episode_uid)

        flush_source_task()
        unknown_exclusions = excluded - observed_episode_uids
        if unknown_exclusions:
            raise DataInvariantError(
                "Pass2Plan shard excludes Episode IDs outside the shard: "
                + ", ".join(sorted(unknown_exclusions))
            )
        if first_record_order is not None and (
            first_record_order != task.first_source_order
            or last_record_order != task.last_source_order
        ):
            raise DataInvariantError("Pass2Plan shard source-order bounds do not match descriptor")
        return tuple(emitted)


class Pass2ReadAndSeedStage(Stage[Pass2EpisodeRefTask, EpisodeTask]):
    """Load Episodes and seed Converge outcomes before ordinary Pass 2 operators."""

    CONFIGURATION_STAGE_NAME = "pass2.read_and_seed"
    CONFIGURATION_RESOURCES = StageResources()

    def __init__(self, reader: LeRobotReader, *, decision_stage_name: str) -> None:
        if not decision_stage_name.strip():
            raise ValueError("decision_stage_name must not be empty")
        super().__init__(
            name=self.CONFIGURATION_STAGE_NAME,
            role=StageRole.PROCESSOR,
            resources=self.CONFIGURATION_RESOURCES,
        )
        self.reader = reader
        self.decision_stage_name = decision_stage_name

    def process(self, task: Pass2EpisodeRefTask) -> EpisodeTask:
        loaded = self.reader.read_episode_task(
            replace(
                EpisodeRefTask.from_refs(task.episode_refs),
                dataset_operator_results=dict(task.dataset_operator_results),
            )
        )
        if loaded.task_id != task.task_id:
            raise DataInvariantError("Pass 2 Reader changed task identity")
        if task.state_reference is not None:
            from recipe.govern.pipeline.multipass.episode_state import restore_episode_state

            targets = dict(zip(task.episode_positions, loaded.episodes, strict=True))
            for original_position, state in task.state_reference.iter_states():
                restore_episode_state(targets[original_position], state)
        from recipe.govern.pipeline.multipass.decision_transport import iter_task_outputs

        outputs = iter_task_outputs(task.plan_records, task.decision_shards)
        for position, (episode, record, row_outputs) in enumerate(
            zip(loaded.episodes, task.plan_records, outputs, strict=True)
        ):
            if task.episode_states or task.state_reference is not None:
                from recipe.govern.pipeline.multipass.episode_state import (
                    apply_converge_decision,
                    apply_converge_outputs,
                    restore_episode_state,
                )

                if task.episode_states:
                    restore_episode_state(episode, task.episode_states[position])
                apply_converge_outputs(
                    episode, stage_name=self.decision_stage_name, outputs=row_outputs
                )
                apply_converge_decision(
                    episode,
                    stage_name=self.decision_stage_name,
                    decision=record.decision,
                    reason_code=record.reason_code,
                )
            else:
                from recipe.govern.pipeline.multipass.episode_state import apply_converge_outputs

                apply_converge_outputs(
                    episode, stage_name=self.decision_stage_name, outputs=row_outputs
                )
                if record.decision is DecisionOutcome.KEEP:
                    episode.record_passed(self.decision_stage_name, record.reason_code)
                elif record.decision is DecisionOutcome.DROP:
                    episode.mark_filtered(self.decision_stage_name, record.reason_code)
                else:
                    episode.mark_failed(self.decision_stage_name, record.reason_code)
        return loaded


def _local_path(uri_or_path: str) -> Path:
    parsed = urlsplit(uri_or_path)
    if parsed.scheme in ("",):
        return Path(uri_or_path)
    if parsed.scheme == "file" and parsed.netloc in ("", "localhost"):
        return Path(unquote(parsed.path))
    raise DataInvariantError(f"Pass2RefSource currently requires local file URIs: {uri_or_path}")


def _require_non_negative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
