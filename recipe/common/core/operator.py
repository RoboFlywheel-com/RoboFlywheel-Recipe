"""Unified Operator contract built on the backend-independent Stage API."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
from abc import abstractmethod
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any

from recipe.common.core.conditional import StageExecutionRule, decision_message
from recipe.common.core.dataset_outputs import (
    DatasetOutputDescriptor,
    DatasetOutputFallback,
    DatasetOutputFallbackKind,
    DatasetOutputKind,
)
from recipe.common.core.errors import (
    ContractError,
    EpisodeDataError,
    EpisodeExecutionError,
    ExecutionContext,
    FailureCategory,
    FailurePolicy,
    PermanentEpisodeDataError,
    TaskStageFailureBudgetError,
)
from recipe.common.core.models import Episode, GovernanceOutcome, GovernanceRecord
from recipe.common.core.stage import Stage, StageResources, StageRole
from recipe.common.core.tasks import EpisodeTask
from recipe.common.storage import ArtifactStore
from recipe.common.storage.models import validate_relative_key


def _is_permanent_input_failure(record: GovernanceRecord) -> bool:
    # Persist this distinction in the governance fact so helpers and checkpoints
    # see it even when computation and budget evaluation run in different processes.
    if record.message is None or not record.message.startswith("{"):
        return False
    try:
        detail = json.loads(record.message)
    except ValueError:
        return False
    return (
        isinstance(detail, dict)
        and detail.get("category") == FailureCategory.EPISODE_DATA.value
        and detail.get("error_type") == PermanentEpisodeDataError.__name__
    )


def encode_operator_file(name: str, content: bytes) -> dict[str, object]:
    """Encode one verified binary file for transport through Episode metadata."""

    _validate_operator_file_name(name)
    if not isinstance(content, bytes):
        raise TypeError("operator file content must be bytes")
    return {
        "name": name,
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "content_base64": base64.b64encode(content).decode("ascii"),
    }


def decode_operator_file(record: Mapping[str, object]) -> bytes:
    """Decode and verify one binary operator file record."""

    if set(record) != {"name", "size_bytes", "sha256", "content_base64"}:
        raise ValueError("operator file record fields are invalid")
    name = record["name"]
    size = record["size_bytes"]
    digest = record["sha256"]
    encoded = record["content_base64"]
    if not isinstance(name, str):
        raise ValueError("operator file name must be a string")
    _validate_operator_file_name(name)
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError("operator file size_bytes must be non-negative")
    if not isinstance(digest, str) or not isinstance(encoded, str):
        raise ValueError("operator file identity fields must be strings")
    try:
        content = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("operator file base64 is invalid") from error
    if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("operator file identity does not match content")
    return content


def _validate_operator_file_name(name: str) -> None:
    if not isinstance(name, str) or "\0" in name:
        raise ValueError("operator file name must be a normalized relative path")
    try:
        validate_relative_key(name)
    except ValueError as error:
        raise ValueError("operator file name must be a normalized relative path") from error


def store_operator_result(
    episode: Episode,
    operator_name: str,
    result: Mapping[str, Any],
) -> None:
    """Store one JSON-safe result under its stable operator name."""

    try:
        normalized = json.loads(json.dumps(result, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("operator result must be JSON-serializable") from error

    results = episode.metadata.setdefault("operator_results", {})
    if not isinstance(results, dict):
        raise ContractError("episode metadata field 'operator_results' must be a mapping")
    results[operator_name] = normalized


def store_operator_artifact(
    episode: Episode,
    operator_name: str,
    payload: Mapping[str, Any],
    *,
    artifact_store: ArtifactStore | None = None,
) -> None:
    """Store one JSON-safe operator artifact payload for Writer materialization."""

    try:
        normalized = json.loads(json.dumps(payload, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("operator artifact must be JSON-serializable") from error

    if artifact_store is not None:
        from recipe.common.media._artifacts import publish_operator_manifest

        document = {
            **normalized,
            "schema_version": "1",
            "operator_name": operator_name,
            "episode_uid": episode.episode_uid,
            "source_ref": episode.source_ref.to_dict(),
            "result": episode.metadata.get("operator_results", {}).get(operator_name, {}),
        }
        record = publish_operator_manifest(document, artifact_store)
        normalized["manifest_ref"] = record["artifact_ref"]
    artifacts = episode.metadata.setdefault("operator_artifacts", {})
    if not isinstance(artifacts, dict):
        raise ContractError("episode metadata field 'operator_artifacts' must be a mapping")
    artifacts[operator_name] = normalized


@dataclass(frozen=True, slots=True)
class OperatorProperties:
    """Execution-relevant declarations required from every Operator."""

    deterministic: bool
    idempotent: bool
    has_side_effects: bool
    allows_retry: bool
    allows_task_skip: bool = False

    def __post_init__(self) -> None:
        values = (
            self.deterministic,
            self.idempotent,
            self.has_side_effects,
            self.allows_retry,
            self.allows_task_skip,
        )
        if any(not isinstance(value, bool) for value in values):
            raise TypeError("OperatorProperties fields must be booleans")
        if self.allows_retry and not self.idempotent:
            raise ValueError("an Operator may allow retry only when it is idempotent")


class Operator(Stage[EpisodeTask, EpisodeTask]):
    """Base class for all episode-level governance operators.

    The framework does not classify operators by business behavior. Subclasses
    mutate the unified Episode view and use its state methods to persist filter
    decisions. This wrapper isolates attributable ``EpisodeDataError`` failures,
    enforces inactive short-circuiting and exactly one governance record per
    stage, and records a passed result when the operator made no explicit
    decision.
    """

    MATERIALIZE_FILTERED = False

    def __init__(
        self,
        *,
        name: str,
        properties: OperatorProperties,
        resources: StageResources | None = None,
        batch_size: int = 1,
        is_resumable: bool = True,
        fusion_barrier: bool = False,
    ) -> None:
        super().__init__(
            name=name,
            role=StageRole.PROCESSOR,
            resources=resources,
            batch_size=batch_size,
            is_resumable=is_resumable,
            fusion_barrier=fusion_barrier,
        )
        self.properties = properties
        self._episode_iterator: Callable[[EpisodeTask], Iterator[Episode]] | None = None
        self.execution_rule: StageExecutionRule | None = None
        self._max_failed_episode_ratio: float | None = None

    @property
    def tolerates_episode_execution_errors(self) -> bool:
        return self._max_failed_episode_ratio is not None

    @contextmanager
    def episode_failure_budget(self, ratio: float | None) -> Iterator[None]:
        """Bind one attempt's policy; helpers inherit tolerance but never judge subsets."""
        FailurePolicy(max_failed_episode_ratio=ratio)
        previous = self._max_failed_episode_ratio
        self._max_failed_episode_ratio = ratio
        try:
            yield
        finally:
            self._max_failed_episode_ratio = previous

    def _execute_task(
        self,
        task: EpisodeTask,
        process: Any,
        *,
        parent: EpisodeTask,
        condition_skipped_count: int = 0,
    ) -> EpisodeTask:
        if self._max_failed_episode_ratio is None:
            return self.process(task) if process is None else process(self, task)
        eligible = {
            episode.episode_uid: len(episode.governance)
            for episode in task.episodes
            if episode.is_active
        }
        parent_refs = tuple(e.ref for e in task.episodes)
        result = self.process(task) if process is None else process(self, task)
        if (
            not isinstance(result, EpisodeTask)
            or tuple(e.ref for e in result.episodes) != parent_refs
        ):
            raise ContractError(f"stage={self.name}: budget requires complete parent Episodes")
        self._check_failure_budget(
            parent,
            result,
            eligible,
            condition_skipped_count=condition_skipped_count,
        )
        return result

    def _check_failure_budget(
        self,
        task: EpisodeTask,
        result: EpisodeTask,
        eligible: dict[str, int],
        *,
        condition_skipped_count: int = 0,
    ) -> None:
        ratio = self._max_failed_episode_ratio
        if ratio is None:
            return
        outcomes: dict[str, GovernanceOutcome] = {}
        permanent_input_failures = 0
        budgeted_failures: list[str] = []
        for episode in result.episodes:
            if episode.episode_uid not in eligible:
                continue
            records = episode.governance[eligible[episode.episode_uid] :]
            if len(records) != 1 or records[0].stage_name != self.name:
                raise ContractError(
                    f"stage={self.name} episode_uid={episode.episode_uid}: "
                    "budget requires exactly one current Stage outcome"
                )
            record = records[0]
            outcomes[episode.episode_uid] = record.outcome
            if record.outcome is GovernanceOutcome.FAILED:
                if _is_permanent_input_failure(record):
                    permanent_input_failures += 1
                else:
                    budgeted_failures.append(episode.episode_uid)
        failed = tuple(budgeted_failures)
        exceeded = Decimal(len(failed)) > Decimal(str(ratio)) * len(eligible)
        from recipe.common.observability import current_correlation_context

        correlation = current_correlation_context()
        logging.getLogger(__name__).info(
            "task_stage_failure_budget %s",
            json.dumps(
                {
                    "run_id": None if correlation is None else correlation.run_id,
                    "attempt": None if correlation is None else correlation.attempt,
                    "task_id": task.task_id,
                    "stage": self.name,
                    "eligible": len(eligible),
                    "failed": len(failed) + permanent_input_failures,
                    "budgeted_failed": len(failed),
                    "permanent_input_failed": permanent_input_failures,
                    "passed": sum(v is GovernanceOutcome.PASSED for v in outcomes.values()),
                    "filtered": sum(v is GovernanceOutcome.FILTERED for v in outcomes.values()),
                    "skipped": len(task.episodes)
                    - len(eligible)
                    + sum(v is GovernanceOutcome.SKIPPED for v in outcomes.values()),
                    "upstream_skipped": len(task.episodes)
                    - len(eligible)
                    - condition_skipped_count,
                    "condition_skipped": condition_skipped_count,
                    "ratio": len(failed) / len(eligible) if eligible else 0.0,
                    "threshold": ratio,
                    "budget_exceeded": exceeded,
                    "complete": True,
                },
                sort_keys=True,
            ),
        )
        if exceeded:
            raise TaskStageFailureBudgetError(
                context=ExecutionContext(
                    stage_name=self.name,
                    task_id=task.task_id,
                    run_id=None if correlation is None else correlation.run_id,
                ),
                eligible_count=len(eligible),
                failed_episode_uids=failed,
                threshold=ratio,
            )

    def process_task(self, task: EpisodeTask, *, process: Any = None) -> EpisodeTask:
        """Route before invoking even custom process implementations; retain all parents."""
        rule = self.execution_rule
        if rule is None:
            return self._execute_task(task, process, parent=task)
        eligible: list[Episode] = []
        condition_skipped_count = 0
        missing: dict[str, tuple[int, str]] = {}
        for episode in task.episodes:
            execute, evidence = rule.evaluate(episode, self.name)
            if execute:
                eligible.append(episode)
                if evidence is not None:
                    missing[episode.episode_uid] = (len(episode.governance), evidence)
            else:
                message = episode.governance[-1].message
                if (
                    message is not None
                    and json.loads(message).get("reason_code") == "condition_not_met"
                ):
                    condition_skipped_count += 1
                self.on_episode_skipped(episode)
        if not eligible:
            self._check_failure_budget(
                task, task, {}, condition_skipped_count=condition_skipped_count
            )
            return task
        eligible_uids = {e.episode_uid for e in eligible}
        carried: dict[str, Any] = {
            "episodes": tuple(eligible),
            "publication_results": tuple(
                p for p in task.publication_results if p.episode_uid in eligible_uids
            ),
        }
        if hasattr(task, "derivations"):
            carried["derivations"] = tuple(
                d for d in task.derivations if d.parent_episode_uid in eligible_uids
            )
        routed = task if len(eligible) == len(task.episodes) else replace(task, **carried)
        result = self._execute_task(
            routed,
            process,
            parent=task,
            condition_skipped_count=condition_skipped_count,
        )
        if not isinstance(result, EpisodeTask) or tuple(
            e.episode_uid for e in result.episodes
        ) != tuple(e.episode_uid for e in eligible):
            raise ContractError(
                f"stage={self.name}: conditional Operator must preserve parent Episodes"
            )
        if routed is not task:
            computed = {e.episode_uid: e for e in result.episodes}
            publications = {p.episode_uid: p for p in task.publication_results}
            publications.update((p.episode_uid, p) for p in result.publication_results)
            restored: dict[str, Any] = {
                "episodes": tuple(computed.get(e.episode_uid, e) for e in task.episodes),
                "publication_results": tuple(
                    publications[e.episode_uid]
                    for e in task.episodes
                    if e.episode_uid in publications
                ),
            }
            if hasattr(result, "derivations"):
                derivations = {
                    (d.parent_episode_uid, d.producer.name): d
                    for d in getattr(task, "derivations", ())
                }
                derivations.update(
                    ((d.parent_episode_uid, d.producer.name), d) for d in result.derivations
                )
                restored["derivations"] = tuple(derivations.values())
            result = replace(result, **restored)
        for episode in result.episodes:
            if episode.episode_uid not in missing:
                continue
            start, evidence = missing[episode.episode_uid]
            records = episode.governance[start:]
            if len(records) != 1 or records[0].stage_name != self.name:
                raise ContractError(f"stage={self.name}: missing-input run must record its outcome")
            episode.governance[start] = replace(
                records[0],
                message=decision_message(
                    "condition_input_missing",
                    decision=json.loads(evidence),
                    stage_message=records[0].message,
                ),
            )
        return result

    def on_episode_skipped(self, episode: Episode) -> None:
        """Discharge Stage-owned completion notifications without business computation."""

    @contextmanager
    def episode_iteration(
        self, iterator: Callable[[EpisodeTask], Iterator[Episode]]
    ) -> Iterator[None]:
        """Bind an attempt-local execution iterator without changing business semantics."""
        previous = self._episode_iterator
        self._episode_iterator = iterator
        try:
            yield
        finally:
            self._episode_iterator = previous

    def iter_episodes(self, task: EpisodeTask) -> Iterator[Episode]:
        """Iterate locally owned Episodes; the ordinary path remains a tuple iterator."""
        return (
            iter(task.episodes) if self._episode_iterator is None else self._episode_iterator(task)
        )

    def process(self, task: EpisodeTask) -> EpisodeTask:
        """Process active Episodes and retain inactive Episodes with skip facts."""

        if self._runtime_binding is not None and self._runtime_state != "ready":
            raise ContractError(f"stage={self.name}: model runtime must be ready before processing")
        for episode in self.iter_episodes(task):
            if not episode.is_active:
                self.on_episode_skipped(episode)
                if self.MATERIALIZE_FILTERED and episode.terminal_outcome.value == "filtered":
                    previous = set(episode.dataset_outputs)
                    self.process_episode(episode)
                    self._validate_dataset_outputs(episode, previous)
                    episode.record_skipped(
                        self.name, "materialized output; filter decision retained"
                    )
                    continue
                fallback_error = self._apply_dataset_output_fallbacks(episode)
                reason = "episode is inactive"
                if fallback_error is not None:
                    reason = f"{reason}; Dataset output fallback failed: {fallback_error}"
                episode.record_skipped(self.name, reason)
                continue

            previous_record_count = len(episode.governance)
            previous_output_keys = set(episode.dataset_outputs)
            try:
                self.process_episode(episode)
                self._validate_dataset_outputs(episode, previous_output_keys)
            except (EpisodeDataError, EpisodeExecutionError) as error:
                if isinstance(error, EpisodeExecutionError):
                    if not self.tolerates_episode_execution_errors:
                        raise
                    if (
                        error.context.episode_uid != episode.episode_uid
                        or error.context.stage_name != self.name
                    ):
                        raise ContractError(
                            "Episode execution error has conflicting identity"
                        ) from error
                new_records = episode.governance[previous_record_count:]
                if new_records or not episode.is_active:
                    raise ContractError(
                        f"operator {self.name!r} raised EpisodeDataError for episode "
                        f"{episode.episode_uid} after changing its governance state"
                    ) from error
                for key in set(episode.dataset_outputs) - previous_output_keys:
                    del episode.dataset_outputs[key]
                fallback_error = self._apply_dataset_output_fallbacks(episode)
                message = str(error).strip() or "episode data validation failed"
                if fallback_error is not None:
                    message = f"{message}; Dataset output fallback failed: {fallback_error}"
                if isinstance(error, EpisodeExecutionError):
                    message = json.dumps(
                        {
                            "category": error.category.value,
                            "error_type": type(error).__name__,
                            "message": message,
                        },
                        sort_keys=True,
                    )
                elif isinstance(error, PermanentEpisodeDataError):
                    message = json.dumps(
                        {
                            "category": FailureCategory.EPISODE_DATA.value,
                            "error_type": PermanentEpisodeDataError.__name__,
                            "message": message,
                        },
                        sort_keys=True,
                    )
                episode.mark_failed(self.name, message)
                continue
            new_records = episode.governance[previous_record_count:]
            if not new_records:
                if not episode.is_active:
                    raise ContractError(
                        f"operator {self.name!r} made episode {episode.episode_uid} inactive "
                        "without a governance record"
                    )
                episode.record_passed(self.name)
            elif len(new_records) != 1:
                raise ContractError(
                    f"operator {self.name!r} must record exactly one governance result "
                    f"for episode {episode.episode_uid}; recorded {len(new_records)}"
                )
            elif new_records[0].stage_name != self.name:
                raise ContractError(
                    f"operator {self.name!r} changed governance state without recording "
                    "its own stage name"
                )
        return task

    def _apply_dataset_output_fallbacks(self, episode: Episode) -> str | None:
        """Best-effort Stage-owned fallback without hiding the Episode failure fact."""

        errors: list[str] = []
        for descriptor in self.dataset_output_descriptors:
            if descriptor.key in episode.dataset_outputs:
                continue
            fallback = descriptor.fallback
            if fallback is None:
                if descriptor.required:
                    errors.append(f"{descriptor.key!r} has no fallback")
                continue
            try:
                self._set_fallback_output(episode, descriptor, fallback)
            except Exception as error:  # noqa: BLE001 - fallback failure is an Episode fact
                errors.append(f"{descriptor.key!r}: {error}")
        return "; ".join(errors) or None

    def _set_fallback_output(
        self,
        episode: Episode,
        descriptor: DatasetOutputDescriptor,
        fallback: DatasetOutputFallback,
    ) -> None:
        frame_count = episode.ref.frame_count
        if frame_count is None:
            raise ValueError("Episode frame_count is unavailable")
        if fallback.kind is DatasetOutputFallbackKind.CONSTANT:
            episode.set_dataset_output(
                descriptor.key,
                stage_name=self.name,
                value=[deepcopy(fallback.value) for _ in range(frame_count)],
                fallback=fallback,
            )
            return
        if descriptor.kind is DatasetOutputKind.MEDIA:
            source_key = next((key for key in fallback.source_keys if key in episode.media), None)
            if source_key is None:
                raise KeyError(f"none of source media keys {fallback.source_keys!r} exists")
            resolved = DatasetOutputFallback.source(source_key)
            episode.set_dataset_output(
                descriptor.key,
                stage_name=self.name,
                artifact_ref=episode.media[source_key].source_ref,
                fallback=resolved,
            )
            return
        source_key = next((key for key in fallback.source_keys if key in episode.fields), None)
        if source_key is None:
            raise KeyError(f"none of source field keys {fallback.source_keys!r} exists")
        values = list(episode.fields[source_key])
        if len(values) != frame_count:
            raise ValueError(
                f"source field {source_key!r} cardinality {len(values)} != {frame_count}"
            )
        resolved = DatasetOutputFallback.source(source_key)
        episode.set_dataset_output(
            descriptor.key,
            stage_name=self.name,
            value=values,
            fallback=resolved,
        )

    @property
    def dataset_output_descriptors(self) -> tuple[DatasetOutputDescriptor, ...]:
        value = getattr(self, "_registered_dataset_outputs", ())
        return tuple(value)

    def _validate_dataset_outputs(self, episode: Episode, previous_keys: set[str]) -> None:
        descriptors = {item.key: item for item in self.dataset_output_descriptors}
        produced = {
            key: output
            for key, output in episode.dataset_outputs.items()
            if key not in previous_keys
        }
        unexpected = sorted(set(produced) - set(descriptors))
        if unexpected:
            raise ContractError(
                f"Stage {self.name!r} produced undeclared Dataset output keys for Episode "
                f"{episode.episode_uid}: {unexpected}"
            )
        wrong_owner = sorted(
            key for key, output in produced.items() if output.stage_name != self.name
        )
        if wrong_owner:
            raise ContractError(
                f"Stage {self.name!r} produced Dataset outputs with conflicting producer "
                f"identity for Episode {episode.episode_uid}: {wrong_owner}"
            )
        missing = sorted(
            key
            for key, descriptor in descriptors.items()
            if descriptor.required and key not in produced
        )
        if missing:
            raise EpisodeDataError(
                f"Stage {self.name!r} omitted required Dataset outputs for Episode "
                f"{episode.episode_uid}: {missing}"
            )
        wrong_kind = sorted(
            key
            for key, output in produced.items()
            if output.is_media != (descriptors[key].kind is DatasetOutputKind.MEDIA)
        )
        if wrong_kind:
            raise EpisodeDataError(
                f"Stage {self.name!r} produced wrong Dataset output kind for Episode "
                f"{episode.episode_uid}: {wrong_kind}"
            )

    @abstractmethod
    def process_episode(self, episode: Episode) -> None:
        """Apply one operator to one active Episode in place."""
