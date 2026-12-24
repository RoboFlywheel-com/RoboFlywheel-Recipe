"""Dataset vector deduplication, process evidence and final reference publication."""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
import pickle
import re
import sqlite3
import struct
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from recipe.common.core import Episode, EpisodeRef
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media.dedup_verification import DedupVerificationConfig
from recipe.common.sorting import TrainingResources, external_sort
from recipe.common.storage import ArtifactRef, join_uri
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.governance.schema import (
    GovernanceEpisodeState,
    iter_verified_governance_rows,
    stream_governance_file,
)
from recipe.govern.pipeline.multipass.converge import ConvergeContract
from recipe.govern.pipeline.multipass.converge_execution import (
    ConvergeExecutionContext,
    ConvergeExecutionMode,
    ConvergePublicationContext,
    ReadWorkerBudgetExceeded,
    ReadWorkerFactory,
    plan_read_workers,
)
from recipe.govern.pipeline.multipass.inline_sink import (
    INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME,
    INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION,
)
from recipe.govern.pipeline.multipass.models import ConvergeOutputs, DecisionOutcome, DecisionRecord
from recipe.govern.pipeline.multipass.provider import ConvergeInputProvider, ProviderKind
from recipe.govern.pipeline.multipass.storage import CommittedControlStore
from recipe.govern.spec import PipelineOutputDeclaration, PipelineOutputs


def _json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def _integer(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise DataInvariantError(f"{name} must be a nonnegative integer")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise DataInvariantError(f"{name} must be a nonempty string")
    return value


def _validate_query_filter(raw: object) -> None:
    if raw is None:
        return
    if not isinstance(raw, Mapping):
        raise ConfigurationError("query_filter must be a typed condition mapping")
    for logic in ("all", "any"):
        if logic in raw:
            children = raw[logic]
            if set(raw) != {logic} or not isinstance(children, list) or not children:
                raise ConfigurationError("query_filter logical groups require nonempty conditions")
            for child in children:
                _validate_query_filter(child)
            return
    field, op, value = raw.get("field"), raw.get("op"), raw.get("value")
    if (
        set(raw) != {"field", "op", "value"}
        or not isinstance(field, str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", field)
    ):
        raise ConfigurationError("query_filter condition requires a valid field/op/value")
    if not isinstance(op, str) or op not in {
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "in",
        "not_in",
        "contains_any",
    }:
        raise ConfigurationError("query_filter has an unsupported operation")
    values = value if op in {"in", "not_in", "contains_any"} else [value]
    if not isinstance(values, list) or not values:
        raise ConfigurationError("query_filter set values must be a nonempty list")
    if any(type(item) not in (str, int, float, bool) for item in values):
        raise ConfigurationError("query_filter values must be typed finite scalars")
    try:
        _json(values)
    except ValueError as error:
        raise ConfigurationError("query_filter values must be finite") from error
    integer_fields = {"episode_index", "dedup_status", "duplicate_of_episode_index"}
    string_fields = {
        "dataset_path",
        "video_uri",
        "algorithm_id",
        "feature_key",
        "model_id",
        "model_revision",
    }
    if field in integer_fields and any(
        type(item) is not int or not -(2**63) <= item < 2**63 for item in values
    ):
        raise ConfigurationError(f"query_filter {field} requires INT64 values")
    if field in string_fields and (
        any(not isinstance(item, str) for item in values) or op not in {"eq", "ne", "in", "not_in"}
    ):
        raise ConfigurationError(f"query_filter {field} requires STRING equality conditions")
    if field == "is_ego" and (
        any(type(item) is not bool for item in values) or op not in {"eq", "ne", "in", "not_in"}
    ):
        raise ConfigurationError("query_filter is_ego requires boolean equality conditions")
    if field == "task_names" and (
        op != "contains_any" or any(not isinstance(item, str) for item in values)
    ):
        raise ConfigurationError("query_filter task_names requires contains_any string values")
    if op == "contains_any" and field in integer_fields | string_fields | {"is_ego"}:
        raise ConfigurationError("query_filter contains_any requires an array field")


@dataclass(frozen=True, slots=True)
class VectorReference:
    vector_id: str
    video_uri: str
    algorithm_id: str
    dataset_path: str
    episode_index: int
    feature_key: str

    def __post_init__(self) -> None:
        for name in ("vector_id", "video_uri", "algorithm_id", "dataset_path", "feature_key"):
            _string(getattr(self, name), name)
        _integer(self.episode_index, "episode_index")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> VectorReference:
        return cls(
            vector_id=_string(raw.get("vector_id"), "vector_id"),
            video_uri=_string(raw.get("video_uri"), "video_uri"),
            algorithm_id=_string(raw.get("algorithm_id"), "algorithm_id"),
            dataset_path=_string(raw.get("dataset_path"), "dataset_path"),
            episode_index=_integer(raw.get("episode_index"), "episode_index"),
            feature_key=_string(raw.get("feature_key"), "feature_key"),
        )

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class CandidateScope:
    """Logical restrictions; each backend implements its own physical filtering."""

    scope: Literal["dataset", "global", "both"]
    dataset_path: str
    episode_index: int
    query_filter: Mapping[str, object] | None = None
    earlier_only: bool = False
    same_feature_key: bool = False


@dataclass(frozen=True, slots=True)
class VectorCandidate:
    reference: VectorReference
    similarity: float

    def __post_init__(self) -> None:
        if type(self.similarity) not in (int, float) or not math.isfinite(self.similarity):
            raise DataInvariantError("candidate similarity must be finite")


@dataclass(frozen=True, slots=True)
class CandidateBatch:
    candidates: tuple[VectorCandidate, ...]
    exhausted: bool
    """True when this query has no omitted qualifying candidates in its search domain.

    This is not a claim of exact recall for an approximate index. False requires
    expansion or explicit incomplete retrieval; it cannot authorize a unique result.
    """


@dataclass(frozen=True, slots=True)
class DedupProjection:
    reference: VectorReference
    retained: bool
    representative_episode_index: int | None

    def __post_init__(self) -> None:
        index = self.representative_episode_index
        if type(self.retained) is not bool:
            raise ValueError("retained must be boolean")
        if index is not None and (type(index) is not int or index < 0 or self.retained):
            raise ValueError("only a dropped Episode may have a nonnegative representative")


class VectorSearchBackend(Protocol):
    """Independent implementations for OpenSearch and Faiss, with shared semantics."""

    @property
    def max_candidates(self) -> int: ...

    def bind_write_guard(self, guard: Callable[[], None]) -> None:
        """Check Dataset ownership immediately before each metadata mutation."""

    def configuration(self, parameters: Mapping[str, object]) -> Mapping[str, object]:
        """Resolve a producer's pure model parameters after backend binding."""

    def resolve_sources(
        self, sources: Iterable[tuple[str, str, int]], algorithm_id: str
    ) -> Iterator[VectorReference]:
        """Find current-algorithm vectors for the complete frozen media addresses."""

    def fetch(self, references: Sequence[VectorReference]) -> Mapping[str, Sequence[float]]:
        """Read validated embeddings; failures and damaged records are not cache misses."""

    def search(
        self,
        reference: VectorReference,
        *,
        scope: CandidateScope,
        minimum_similarity: float,
        limit: int,
    ) -> CandidateBatch:
        """Search the requested scope; Global includes filtered historical vectors."""

    def search_vector(
        self,
        reference: VectorReference,
        vector: Sequence[float],
        *,
        scope: CandidateScope,
        minimum_similarity: float,
        limit: int,
    ) -> CandidateBatch:
        """Search with an already fetched vector; all expansions reuse this value."""

    def publish(self, projections: Sequence[DedupProjection]) -> None:
        """Update only metadata and confirm visibility; retain the stored vectors."""


VectorBackendFactory = Callable[[Mapping[str, object]], VectorSearchBackend]


@component(
    name="dataset_embedding_dedup",
    kind=ComponentKind.CONVERGE_OP,
    inject=("vector_backend_factory", "dedup_verification", "source_stores_factory"),
)
class DatasetEmbeddingDedup:
    """Choose Dataset-local representatives and retain independent Global facts.

    Dataset representatives are selected from the Dataset scope's own keep set.
    Global drops do not alter that set or assert final selection eligibility.
    In evidence-only mode neither scope changes the Episode disposition or the
    vector store's dedup projection; incomplete retrieval stays explicit evidence.
    """

    implementation_revision = "5"

    execution_mode = ConvergeExecutionMode.DATASET_WORKER
    contract = ConvergeContract(
        provider_kind=ProviderKind.INLINE_EVIDENCE,
        payload_schema_name=INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME,
        payload_schema_version=INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION,
        partitioning="dataset",
        max_working_set_bytes=1024 * 1024 * 1024,
    )
    GOVERNANCE_OUTPUTS = PipelineOutputs(
        attributes=tuple(
            PipelineOutputDeclaration(
                key=name,
                physical_name=name,
                physical_type=GovernanceOutputType.STRING,
                catalog_visible=True,
            )
            for name in ("duplicate_state", "dedup_result_json")
        ),
        scores=tuple(
            PipelineOutputDeclaration(key=name, physical_name=name, catalog_visible=True)
            for name in ("dataset_max_similarity", "global_max_similarity")
        ),
    )

    @staticmethod
    def default_governance_outputs(parameters: Mapping[str, object]) -> PipelineOutputs:
        if parameters.get("result_mode", "final") == "candidates":
            return PipelineOutputs(
                attributes=(
                    PipelineOutputDeclaration(
                        key="dedup_candidates_json",
                        physical_name="dedup_candidates_json",
                        physical_type=GovernanceOutputType.STRING,
                        catalog_visible=False,
                        governance_visible=False,
                    ),
                )
            )
        return DatasetEmbeddingDedup.GOVERNANCE_OUTPUTS

    def decision_attribute_types(self) -> Mapping[str, Any]:
        """Physical Arrow schema for the canonical candidate envelope."""
        if self.result_mode != "candidates":
            return {}
        import pyarrow as pa

        text, integer, number = pa.string(), pa.int64(), pa.float64()
        reference = pa.struct(
            [
                ("vector_id", text),
                ("video_uri", text),
                ("algorithm_id", text),
                ("dataset_path", text),
                ("episode_index", integer),
                ("feature_key", text),
            ]
        )
        hit = pa.struct(
            [
                ("dataset_path", text),
                ("episode_index", integer),
                ("similarity", number),
                ("query_feature_key", text),
                ("feature_key", text),
                ("vector_id", text),
                ("_query_vector_id", text),
                ("_video_uri", text),
                ("_candidate_source_order", integer),
            ]
        )
        return {
            "dedup_candidates_json": pa.struct(
                [
                    ("schema_version", integer),
                    ("configuration_id", text),
                    ("dataset_id", text),
                    ("episode_uid", text),
                    ("source_order", integer),
                    ("references", pa.list_(reference)),
                    (
                        "observations",
                        pa.struct([("dataset", pa.list_(hit)), ("global", pa.list_(hit))]),
                    ),
                    ("max_similarity", pa.struct([("dataset", number), ("global", number)])),
                    ("complete", pa.struct([("dataset", pa.bool_()), ("global", pa.bool_())])),
                ]
            )
        }

    def candidates_configuration(self) -> dict[str, object]:
        if self.result_mode != "candidates":
            raise ConfigurationError("candidates_from must reference result_mode=candidates")
        return {
            "feature_from": self.feature_from,
            "producer_result_key": self._producer_result_key,
            "vector_configuration": self._candidate_vector_configuration,
            "model_parameters": self._verification_producer,
            "scope": self.scope,
            "thresholds": self.thresholds,
            "top_k": self.top_k,
            "global_evidence_top_k": self.global_evidence_top_k,
            "max_topk_bytes": self.max_topk_bytes,
            "query_filter": self.query_filter,
        }

    def candidates_configuration_id(self) -> str:
        return hashlib.sha256(_json(self.candidates_configuration()).encode()).hexdigest()

    def bind_governance_stage_name(self, name: str) -> None:
        self.name = name

    @staticmethod
    def validate_pipeline_configuration(
        *, parameters: Mapping[str, object], recipe: Any, index: int, registry: Any
    ) -> None:
        if parameters.get("result_mode", "final") != "candidates":
            return
        registrations = {item.name: item for item in registry.registrations()}
        address = f"pipeline.{index}.{recipe.pipeline[index].op}"
        aliases = {address, recipe.pipeline[index].op}
        if (
            sum(
                getattr(entry, "op", None) == recipe.pipeline[index].op for entry in recipe.pipeline
            )
            != 1
        ):
            aliases.discard(recipe.pipeline[index].op)
        consumers = []
        for consumer_index, entry in enumerate(recipe.pipeline[index + 1 :], index + 1):
            name = getattr(entry, "op", None) or entry.type
            registration = registrations[name]
            bindings = getattr(registration.component, "pipeline_input_bindings", None)
            if callable(bindings) and any(
                value in aliases
                for value in bindings(registration.bind_parameters(entry.parameters)).values()
            ):
                consumers.append(consumer_index)
        if len(consumers) != 1:
            raise ConfigurationError(
                "candidate output requires exactly one downstream verification consumer; "
                "add embedding_dedup_verification with candidates_from"
            )

    @staticmethod
    def required_multipass_schedule(parameters: Mapping[str, object]) -> str | None:
        return "all_pass1" if parameters.get("scope", "dataset") in ("global", "both") else None

    @property
    def requires_all_pass1(self) -> bool:
        return self.scope != "dataset"

    @staticmethod
    def validate_governance_outputs(
        *, parameters: Mapping[str, object], outputs: PipelineOutputs
    ) -> None:
        keys = {item.key for item in outputs.attributes}
        if parameters.get("result_mode", "final") == "candidates":
            if (
                keys != {"dedup_candidates_json"}
                or outputs.tags
                or outputs.scores
                or any(
                    item.catalog_visible or item.governance_visible for item in outputs.attributes
                )
            ):
                raise ConfigurationError(
                    "candidate output must be one internal dedup_candidates_json attribute"
                )
            return
        if parameters.get("evidence_only") is True and not {
            "duplicate_state",
            "dedup_result_json",
        }.issubset(keys):
            raise ConfigurationError(
                "evidence_only requires duplicate_state and dedup_result_json outputs"
            )
        if not outputs.is_empty and "dedup_result_json" not in keys:
            raise ConfigurationError("Dedup outputs must retain the dedup_result_json attribute")

    @staticmethod
    def validate_configuration(
        *,
        feature_from: str,
        similarity_threshold: float | None = None,
        scope: str = "dataset",
        dataset_similarity_threshold: float | None = None,
        global_similarity_threshold: float | None = None,
        view_match: str = "any_comparable",
        top_k: int = 10,
        global_evidence_top_k: int | None = None,
        max_topk_bytes: int | None = 65536,
        query_filter: Mapping[str, object] | None = None,
        evidence_only: bool = False,
        result_mode: str = "final",
        vector_backend_factory: VectorBackendFactory | None = None,
        dedup_verification: Mapping[str, object] | None = None,
        source_stores_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(feature_from, str) or not feature_from.strip():
            raise ConfigurationError("feature_from must name the preceding vector producer")
        if not isinstance(scope, str) or scope not in {"dataset", "global", "both"}:
            raise ConfigurationError("scope must be dataset, global or both")
        if result_mode not in {"final", "candidates"}:
            raise ConfigurationError("result_mode must be final or candidates")
        if result_mode == "candidates" and not evidence_only:
            raise ConfigurationError("candidate output requires evidence_only=true")
        if type(evidence_only) is not bool:
            raise ConfigurationError("evidence_only must be a boolean")
        for name, threshold in (
            ("similarity_threshold", similarity_threshold),
            ("dataset_similarity_threshold", dataset_similarity_threshold),
            ("global_similarity_threshold", global_similarity_threshold),
        ):
            if threshold is not None and (
                type(threshold) not in (int, float)
                or not math.isfinite(threshold)
                or not -1 <= threshold <= 1
            ):
                raise ConfigurationError(f"{name} must be finite in [-1, 1]")
        if similarity_threshold is not None and any(
            threshold is not None
            for threshold in (dataset_similarity_threshold, global_similarity_threshold)
        ):
            raise ConfigurationError(
                "similarity_threshold cannot be combined with scope thresholds"
            )
        if view_match != "any_comparable":
            raise ConfigurationError("view_match currently declares only any_comparable")
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ConfigurationError("top_k must be an integer in [1, 10]")
        if global_evidence_top_k is not None and (
            type(global_evidence_top_k) is not int or not 1 <= global_evidence_top_k <= 50
        ):
            raise ConfigurationError("global_evidence_top_k must be an integer in [1, 50]")
        if global_evidence_top_k is not None and (
            not evidence_only
            or scope == "dataset"
            or (similarity_threshold is None and global_similarity_threshold is None)
        ):
            raise ConfigurationError(
                "global_evidence_top_k requires evidence_only and an enabled Global threshold"
            )
        if max_topk_bytes is not None and (type(max_topk_bytes) is not int or max_topk_bytes <= 0):
            raise ConfigurationError("max_topk_bytes must be a positive integer or null")
        verification = DedupVerificationConfig.from_dict(
            {} if dedup_verification is None else dedup_verification
        )
        if verification.enabled and result_mode != "candidates":
            raise ConfigurationError(
                "video verification must run in a separate embedding_dedup_verification Stage; "
                "set result_mode=candidates and add its consumer"
            )
        if verification.enabled:
            for name in ("dataset", "global") if scope == "both" else (scope,):
                lower = (
                    dataset_similarity_threshold
                    if name == "dataset"
                    else global_similarity_threshold
                )
                lower = similarity_threshold if lower is None else lower
                if (
                    lower is not None
                    and verification.upper_threshold is not None
                    and verification.upper_threshold <= lower
                ):
                    raise ConfigurationError(
                        "dedup verification upper_threshold must exceed "
                        "each enabled similarity threshold"
                    )
        if source_stores_factory is not None and not callable(source_stores_factory):
            raise ConfigurationError("source_stores_factory must be callable")
        _validate_query_filter(query_filter)
        if vector_backend_factory is not None and not callable(vector_backend_factory):
            raise ConfigurationError("vector_backend_factory must be callable")

    def __init__(
        self,
        *,
        feature_from: str,
        similarity_threshold: float | None = None,
        scope: str = "dataset",
        dataset_similarity_threshold: float | None = None,
        global_similarity_threshold: float | None = None,
        view_match: str = "any_comparable",
        top_k: int = 10,
        global_evidence_top_k: int | None = None,
        max_topk_bytes: int | None = 65536,
        query_filter: Mapping[str, object] | None = None,
        evidence_only: bool = False,
        result_mode: str = "final",
        vector_backend_factory: VectorBackendFactory | None = None,
        dedup_verification: Mapping[str, object] | None = None,
        source_stores_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.validate_configuration(
            feature_from=feature_from,
            similarity_threshold=similarity_threshold,
            scope=scope,
            dataset_similarity_threshold=dataset_similarity_threshold,
            global_similarity_threshold=global_similarity_threshold,
            view_match=view_match,
            top_k=top_k,
            global_evidence_top_k=global_evidence_top_k,
            max_topk_bytes=max_topk_bytes,
            query_filter=query_filter,
            evidence_only=evidence_only,
            result_mode=result_mode,
            vector_backend_factory=vector_backend_factory,
            dedup_verification=dedup_verification,
            source_stores_factory=source_stores_factory,
        )
        self._verification_config = DedupVerificationConfig.from_dict(
            {} if dedup_verification is None else dedup_verification
        ).to_dict()
        self.result_mode = result_mode
        self._preserve_views = result_mode == "candidates"
        self._candidate_orders: dict[int, int] = {}
        self._candidate_vector_configuration: dict[str, object] = {}
        self._verification_producer: dict[str, object] = {}
        self._source_stores_factory = source_stores_factory
        self.feature_from = feature_from
        self._producer_result_key = feature_from
        self.scope = scope
        self.evidence_only = evidence_only
        if evidence_only:
            self.implementation_revision = "6"
        if self.result_mode == "candidates":
            self.implementation_revision = "8"
        self.global_evidence_top_k = global_evidence_top_k
        self.similarity_threshold = similarity_threshold
        self.thresholds = {
            "dataset": dataset_similarity_threshold
            if dataset_similarity_threshold is not None
            else similarity_threshold,
            "global": global_similarity_threshold
            if global_similarity_threshold is not None
            else similarity_threshold,
        }
        self.enabled_scopes = ("dataset", "global") if scope == "both" else (scope,)
        self.view_match = view_match
        self.top_k, self.max_topk_bytes, self.query_filter = top_k, max_topk_bytes, query_filter
        self._backend_factory = vector_backend_factory
        self._backend: VectorSearchBackend | None = None
        self._write_guard: Callable[[], None] | None = None
        self._context: ConvergeExecutionContext | None = None
        self._source_states: Iterable[tuple[EpisodeRef, Mapping[str, Any]]] = ()
        self._source_indices: dict[str, int] = {}
        self._inputs: ConvergeInputProvider | None = None
        self._configuration: dict[str, object] = {}
        self._reset_references: tuple[VectorReference, ...] = ()
        self._ordered_read_workers: Callable[..., Any] | None = None
        self._read_worker_capacity: Callable[[], int] = lambda: 1

    def bind_pipeline_inputs(self, inputs: Mapping[str, object]) -> None:
        producer = inputs.get(self.feature_from)
        resolver = getattr(producer, "vector_configuration", None)
        if not callable(resolver):
            raise ConfigurationError("feature_from must reference a preceding vector producer")
        self._configuration = json.loads(_json(resolver()))
        self._candidate_vector_configuration = json.loads(_json(self._configuration))
        if self.result_mode == "candidates":
            from recipe.govern.stages.operators.video_embedding import VideoEmbeddingOperator

            parameter_names = (
                "base_url",
                "api_key_env",
                "dimension",
                "model_id",
                "image_size",
                "timeout",
                "max_retries",
                "inference_batch_size",
            )
            if any(not hasattr(producer, name) for name in parameter_names):
                raise ConfigurationError(
                    "dedup verification requires the video producer's model parameters"
                )
            parameters = {name: getattr(producer, name) for name in parameter_names}
            try:
                VideoEmbeddingOperator.validate_configuration(**parameters)
                self._verification_producer = json.loads(_json(parameters))
            except (TypeError, ValueError) as error:
                raise ConfigurationError(
                    "dedup verification requires valid video producer model parameters"
                ) from error
        streams = self._configuration.get("streams")
        if (
            self.evidence_only
            and self.result_mode != "candidates"
            and isinstance(streams, list)
            and len(streams) > 1
        ):
            raise ConfigurationError("evidence_only requires exactly one vector view per Episode")
        self._producer_result_key = _string(
            getattr(producer, "name", self.feature_from), "producer result key"
        )
        validator = getattr(self._backend_factory, "validate_configuration", None)
        if callable(validator):
            validator(self._configuration, self.query_filter)

    def bind_execution_context(self, context: ConvergeExecutionContext) -> None:
        self._context = context

    def requires_shared_write_coordination(self) -> bool:
        if self.evidence_only:
            return False
        projects = getattr(self._backend_factory, "projects_dedup_status", None)
        return projects(self._configuration) if callable(projects) else True

    def bind_dataset_source_states(
        self, states: Iterable[tuple[EpisodeRef, Mapping[str, Any]]]
    ) -> None:
        self._source_states = states

    def bind_dataset_inputs(self, provider: ConvergeInputProvider) -> None:
        self._inputs = provider

    def bind_dataset_references(self, reset_references: Sequence[VectorReference]) -> None:
        self._reset_references = tuple(reset_references)

    def bind_write_guard(self, guard: Callable[[], None]) -> None:
        if not callable(guard):
            raise ConfigurationError("Dataset write guard must be callable")
        self._write_guard = guard

    def bind_ordered_read_workers(self, execute: Callable[..., Any]) -> None:
        self._ordered_read_workers = execute

    def bind_read_worker_capacity(self, capacity: Callable[[], int]) -> None:
        self._read_worker_capacity = capacity

    def _scratch(self) -> Path:
        if self._context is None:
            raise ConfigurationError("Dataset Converge requires its execution context")
        self._context.scratch_root.mkdir(parents=True, exist_ok=True)
        return self._context.scratch_root

    def _reports(
        self, raw: Mapping[str, object]
    ) -> tuple[dict[str, object], tuple[VectorReference, ...]]:
        evidence = raw.get("evidence")
        if not isinstance(evidence, Mapping):
            raise DataInvariantError("Converge requires an inline evidence mapping")
        result: object = evidence.get(self.feature_from)
        operators = evidence.get("operator_results")
        if result is None and isinstance(operators, Mapping):
            result = operators.get(self._producer_result_key, operators.get(self.feature_from))
        if result is None and len(evidence) == 1:
            only = next(iter(evidence.values()))
            if isinstance(only, Mapping) and "streams" in only:
                result = only
        return self._parse_producer_result(result)

    def pass1_result_validators(self) -> dict[str, Callable[[Episode, object], object]]:
        return {self._producer_result_key: self._validate_active_result}

    def _validate_active_result(self, episode: Episode, result: object) -> None:
        if episode.is_active and episode.skip_remaining_stage is None:
            self._parse_producer_result(result)

    def _parse_producer_result(
        self,
        result: object,
    ) -> tuple[dict[str, object], tuple[VectorReference, ...]]:
        if (
            not isinstance(result, Mapping)
            or type(result.get("result_schema_version")) is not int
            or result.get("result_schema_version") not in {2, 3}
            or (
                result.get("result_schema_version") == 3
                and result.get("output_mode") != "opensearch"
            )
            or result.get("success") is not True
            or result.get("output_mode") not in {"opensearch", "faiss"}
        ):
            raise DataInvariantError("Converge requires a complete V2/V3 vector producer result")
        streams = result.get("streams")
        if not isinstance(streams, list) or not streams:
            raise DataInvariantError("Converge vector producer has no successful streams")
        if self.evidence_only and self.result_mode != "candidates" and len(streams) != 1:
            raise DataInvariantError("evidence_only requires exactly one vector view per Episode")
        refs, bindings = [], []
        for stream in streams:
            descriptor = stream.get("vector_ref") if isinstance(stream, Mapping) else None
            if (
                not isinstance(descriptor, Mapping)
                or stream.get("success") is not True
                or (result["result_schema_version"] == 2 and stream.get("queryable") is not True)
            ):
                raise DataInvariantError("Converge cannot use incomplete vector streams")
            refs.append(VectorReference.from_dict(descriptor))
            bindings.append(
                {
                    key: descriptor[key]
                    for key in (
                        "backend",
                        "binding_id",
                        "service_generation",
                        "store_name",
                        "algorithm_id",
                    )
                    if key in descriptor
                }
            )
        if bindings[0].get("backend") not in {"opensearch", "faiss"} or any(
            item != bindings[0] for item in bindings
        ):
            raise DataInvariantError("vector streams disagree on backend or algorithm")
        if bindings[0].get("backend") != result["output_mode"] or bindings[0].get(
            "algorithm_id"
        ) != result.get("algorithm_id"):
            raise DataInvariantError(
                "vector stream references disagree with their producer identity"
            )
        if (
            len({ref.vector_id for ref in refs}) != len(refs)
            or len({(ref.dataset_path, ref.episode_index) for ref in refs}) != 1
        ):
            raise DataInvariantError(
                "vector streams have duplicate keys or conflicting Episode ownership"
            )
        return bindings[0], tuple(refs)

    def _records(self, provider: ConvergeInputProvider) -> Iterator[dict[str, Any]]:
        for shard in provider.manifest.shards:
            for record in provider.iter_records(shard):
                yield dict(record)

    def _prepare(self, provider: ConvergeInputProvider) -> VectorSearchBackend:
        configuration = dict(self._configuration)
        for raw in self._records(self._inputs or provider):
            if raw.get("evidence"):
                configuration.update(self._reports(raw)[0])
                break
        if self._backend is None:
            if self._backend_factory is None:
                raise ConfigurationError("Dataset dedup requires a vector backend binding")
            self._backend = self._backend_factory(configuration)
        backend = self._backend
        if not self.evidence_only and self._write_guard is not None:
            binder = getattr(backend, "bind_write_guard", None)
            if not callable(binder):
                raise ConfigurationError("Dataset backend does not support guarded metadata writes")
            binder(self._write_guard)
        configuration.update(backend.configuration(configuration))
        self._configuration = configuration
        if isinstance(backend, OpenSearchDedupBackend) and not backend.projects_dedup_status:
            return backend
        if self.evidence_only:
            # Keep the frozen source check from the projecting path without looking up
            # omitted media or issuing the metadata resets it previously depended on.
            self._source_indices = {
                ref.episode_uid: _integer(int(ref.source_ref.episode_key), "episode_index")
                for ref, _ in self._source_states
            }
            return backend
        reset: Iterable[VectorReference] = self._reset_references
        if not reset:
            algorithm_id = _string(configuration.get("algorithm_id"), "algorithm_id")

            def sources() -> Iterator[tuple[str, str, int]]:
                for ref, state in self._source_states:
                    index = _integer(int(ref.source_ref.episode_key), "episode_index")
                    self._source_indices[ref.episode_uid] = index
                    media = state.get("source_media")
                    if media is None and ref.source_ref.media_refs:
                        # Older committed state predates source_media; its plan carries the paths.
                        uris = (
                            join_uri(ref.source_ref.dataset_uri, path)
                            for path, _, _, _ in ref.source_ref.media_refs
                        )
                    elif isinstance(media, Mapping):
                        uris = (
                            ArtifactRef.from_dict(dict(value)).location.uri
                            for value in media.values()
                        )
                    else:
                        raise DataInvariantError(
                            f"missing committed source media for episode_uid={ref.episode_uid}"
                        )
                    for uri in uris:
                        yield uri, ref.source_ref.dataset_uri, index

            reset = backend.resolve_sources(sources(), algorithm_id)
        for reference in reset:
            backend.publish((DedupProjection(reference, False, None),))
        return backend

    def _evaluate(
        self,
        references: Sequence[VectorReference],
        reports: Sequence[CandidateBatch],
        call: Callable[..., CandidateBatch],
        members: Any,
        kept: Any,
        ceiling: int,
        first_kept: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        observations, complete = self._collect_candidates(
            references, reports, call, members, ceiling, first_kept
        )
        return self._adjudicate(references, observations, complete, kept)

    def _collect_candidates(
        self,
        references: Sequence[VectorReference],
        reports: Sequence[CandidateBatch],
        call: Callable[..., CandidateBatch],
        members: Any,
        ceiling: int,
        first_kept: int | None,
    ) -> tuple[dict[str, dict[tuple[str, int, str, str], dict[str, object]]], dict[str, bool]]:
        observations: dict[str, dict[tuple[str, int, str, str], dict[str, object]]] = {
            "dataset": {},
            "global": {},
        }
        complete = {name: True for name in self.enabled_scopes}
        initial_limit = min(100, ceiling)
        evidence_bytes = 0
        for ref, initial in zip(references, reports, strict=True):

            def record(
                batch: CandidateBatch,
                requested: str,
                earlier: bool = False,
                ref: VectorReference = ref,
                limit: int | None = None,
            ) -> None:
                nonlocal evidence_bytes
                if (
                    len(batch.candidates) > (ceiling if limit is None else limit)
                    or _candidate_bytes(batch) > self.contract.max_working_set_bytes
                ):
                    raise DataInvariantError("candidate response exceeded its count or byte budget")
                if type(batch.exhausted) is not bool:
                    raise DataInvariantError("backend candidate coverage is invalid")
                previous, seen = math.inf, set()
                for hit in batch.candidates:
                    candidate = hit.reference
                    local = candidate.dataset_path == ref.dataset_path
                    if (
                        candidate.algorithm_id != ref.algorithm_id
                        or candidate.vector_id in seen
                        or hit.similarity > previous
                        or not -1.00001 <= hit.similarity <= 1.00001
                        or (local and candidate.episode_index == ref.episode_index)
                        or (
                            (self.evidence_only or not local)
                            and candidate.feature_key != ref.feature_key
                        )
                        or (requested == "dataset" and not local)
                        or (requested == "global" and local)
                        or (earlier and candidate.episode_index >= ref.episode_index)
                    ):
                        raise DataInvariantError(
                            "backend returned invalid or out-of-scope candidates"
                        )
                    previous = hit.similarity
                    seen.add(candidate.vector_id)
                    name = "dataset" if local else "global"
                    if name not in self.enabled_scopes or (
                        local and candidate.episode_index not in members
                    ):
                        continue
                    match = _make_match(ref, hit)
                    if self._preserve_views:
                        match["similarity"] = float(hit.similarity)
                        match["_query_vector_id"] = ref.vector_id
                        match["_video_uri"] = candidate.video_uri
                    # A rejected view cannot hide another comparable view of this Episode.
                    key = (
                        candidate.dataset_path,
                        candidate.episode_index,
                        ref.vector_id if self._preserve_views else "",
                        candidate.vector_id if self._preserve_views else "",
                    )
                    old = observations[name].get(key)
                    if old is None or _match_order(match) < _match_order(old):
                        evidence_bytes += len(_json(match).encode())
                        if old is not None:
                            evidence_bytes -= len(_json(old).encode())
                        if evidence_bytes > self.contract.max_working_set_bytes:
                            raise DataInvariantError("candidate evidence exceeded its byte budget")
                        observations[name][key] = match

            def covered(
                batch: CandidateBatch,
                limit: int,
                name: str,
                threshold: float | None,
                ref: VectorReference = ref,
            ) -> bool:
                if batch.exhausted:
                    return True
                hits = [
                    hit
                    for hit in batch.candidates
                    if (hit.reference.dataset_path == ref.dataset_path) == (name == "dataset")
                    and (name != "dataset" or hit.reference.episode_index in members)
                ]
                if not hits:
                    return False
                report_covered = (
                    len({(hit.reference.dataset_path, hit.reference.episode_index) for hit in hits})
                    >= self.top_k
                )
                if threshold is None:
                    return report_covered
                if _scope_covered(batch, limit, threshold):
                    return True
                if self._preserve_views or not report_covered:
                    return False
                if name == "global":
                    return hits[0].similarity >= threshold
                return first_kept is None or any(
                    hit.reference.episode_index == first_kept and hit.similarity >= threshold
                    for hit in hits
                )

            record(initial, self.scope, limit=initial_limit)
            if len(initial.candidates) > initial_limit:
                raise DataInvariantError("backend candidate count exceeds its limit")
            batch, limit = initial, initial_limit
            thresholds = [self.thresholds[name] for name in self.enabled_scopes]
            relevant = [value for value in thresholds if value is not None]
            threshold = min(relevant) if relevant else None
            if (
                not batch.exhausted
                and len(batch.candidates) == limit
                and limit < ceiling
                and (
                    (threshold is not None and batch.candidates[-1].similarity >= threshold)
                    or (self.scope != "both" and not covered(batch, limit, self.scope, threshold))
                )
            ):
                limit = ceiling
                batch = call(ref, limit, self.scope, False)
                record(batch, self.scope, limit=limit)
            for name in self.enabled_scopes:
                threshold = self.thresholds[name]
                # A union tail below threshold covers both decisions, but an absent
                # scope still needs a directed query to observe its maximum score.
                observed = any(
                    (hit.reference.dataset_path == ref.dataset_path) == (name == "dataset")
                    and (name != "dataset" or hit.reference.episode_index in members)
                    for hit in batch.candidates
                )
                decision_covered = covered(batch, limit, name, threshold)
                scoped, scoped_limit = batch, limit
                if (
                    self.scope == "both"
                    and (not observed or not decision_covered)
                    and not batch.exhausted
                ):
                    scoped_limit = initial_limit
                    scoped = call(ref, scoped_limit, name, False)
                    record(scoped, name, limit=scoped_limit)
                    if (
                        not covered(scoped, scoped_limit, name, threshold)
                        and scoped_limit < ceiling
                    ):
                        scoped_limit = ceiling
                        scoped = call(ref, scoped_limit, name, False)
                        record(scoped, name, limit=scoped_limit)
                decision_covered = covered(scoped, scoped_limit, name, threshold)
                scoped_hits = [
                    hit
                    for hit in scoped.candidates
                    if (hit.reference.dataset_path == ref.dataset_path) == (name == "dataset")
                    and (name != "dataset" or hit.reference.episode_index in members)
                ]
                report_covered = scoped.exhausted or (
                    bool(scoped_hits)
                    and (
                        len(
                            {
                                (hit.reference.dataset_path, hit.reference.episode_index)
                                for hit in scoped_hits
                            }
                        )
                        >= self.top_k
                        or (
                            threshold is not None
                            and _scope_covered(scoped, scoped_limit, threshold)
                        )
                    )
                )
                if (
                    self.result_mode != "candidates"
                    and name == "dataset"
                    and threshold is not None
                    and not decision_covered
                ):
                    # The legacy representative lookup orders by numeric index.
                    # Candidate mode orders by frozen source_order instead, so
                    # an exhausted index-prefix cannot prove its coverage.
                    earlier = call(ref, ceiling, "dataset", True)
                    record(earlier, "dataset", True, limit=ceiling)
                    decision_covered = covered(earlier, ceiling, name, threshold)
                # Earlier-only exhaustion proves representative eligibility, but
                # cannot stand for unobserved later members' diagnostic maximum.
                decision_covered = decision_covered and report_covered
                if self.evidence_only and name == "global" and threshold is not None:
                    # The ordinary TopK decision shortcut does not prove that the
                    # larger evidence list saw every qualifying candidate. Do not
                    # change the retrieval plan just to fill the publication limit.
                    decision_covered = _scope_covered(scoped, scoped_limit, threshold)
                complete[name] = complete[name] and decision_covered
        return observations, complete

    def _adjudicate(
        self,
        references: Sequence[VectorReference],
        observations: dict[str, dict[tuple[str, int, str, str], dict[str, object]]],
        complete: dict[str, bool],
        kept: Any,
    ) -> dict[str, dict[str, Any]]:
        if self.result_mode == "candidates":
            candidates = {}
            for name in ("dataset", "global"):
                ordered = sorted(observations[name].values(), key=_match_order)
                # Immutable blocks require original index == source_order. Other
                # providers carry an explicit frozen index-to-order mapping.
                current_order = self._candidate_orders.get(
                    references[0].episode_index, references[0].episode_index
                )
                eligible = [
                    hit
                    for hit in ordered
                    if name != "dataset"
                    or (
                        self._candidate_orders.get(
                            int(cast(int, hit["episode_index"])),
                            int(cast(int, hit["episode_index"])),
                        )
                        < current_order
                    )
                ]
                for hit in eligible:
                    index = int(cast(int, hit["episode_index"]))
                    hit["_candidate_source_order"] = (
                        self._candidate_orders.get(index, index) if name == "dataset" else None
                    )
                candidates[name] = {
                    "decision": "keep",
                    "representative": None,
                    "matches": eligible,
                    "max_similarity": ordered[0]["similarity"] if ordered else None,
                    "retrieval_complete": complete.get(name, False),
                }
            return candidates
        nodes: dict[str, dict[str, Any]] = {}
        for name in ("dataset", "global"):
            threshold = self.thresholds[name]
            ordered = sorted(observations[name].values(), key=_match_order)
            enabled = name in self.enabled_scopes
            qualified = [
                hit
                for hit in ordered
                if threshold is None or float(cast(float, hit["similarity"])) >= threshold
            ]
            for hit in qualified:
                hit["verification"] = "skipped"
            representative = None
            verification = "disabled"
            eligible = [
                hit
                for hit in qualified
                if name == "global" or int(cast(int, hit["episode_index"])) in kept
            ]
            if enabled and threshold is not None and eligible:
                representative = (
                    min(eligible, key=lambda hit: int(cast(int, hit["episode_index"])))
                    if name == "dataset"
                    else eligible[0]
                )
            finished = complete.get(name, False)
            if not enabled:
                decision, reason = "undetermined", "not_enabled"
            elif not finished and (not (self.evidence_only) or representative is None):
                decision, reason = "undetermined", "retrieval_incomplete"
                representative = None
            elif threshold is None:
                decision, reason = "report_only", "report_only"
            elif representative is not None:
                decision = "drop"
                reason = (
                    "similar_to_retained_episode"
                    if name == "dataset"
                    else "similar_to_global_reference"
                )
            else:
                decision, reason = "keep", "unique"
            match_limit = (
                (self.global_evidence_top_k or self.top_k) if name == "global" else self.top_k
            )
            published = qualified[:match_limit]
            for hit in ordered:
                hit.pop("_query_vector_id", None)
                hit.pop("_video_uri", None)
            nodes[name] = {
                "similarity_threshold": threshold,
                "max_similarity": ordered[0]["similarity"] if ordered else None,
                "retrieval_complete": finished,
                "decision": decision,
                "reason_code": reason,
                "matches": published,
                "verification": verification,
                "representative": representative,
            }
            if self.evidence_only:
                nodes[name].update(
                    match_limit=match_limit, matches_truncated=len(qualified) > match_limit
                )
        nodes["global"]["scope_ref"] = {
            "mode": "live",
            "dataset_relation": "other_datasets",
            "excluded_dataset_path": references[0].dataset_path,
            "includes_current_batch": True,
            "query_filter": self.query_filter,
        }
        return nodes

    def _decision(
        self,
        dataset_id: str,
        source_order: int,
        episode_uid: str,
        references: Sequence[VectorReference],
        nodes: Mapping[str, Mapping[str, Any]],
        representative_uid: str | None,
    ) -> DecisionRecord:
        if self.result_mode == "candidates":
            payload = _json(
                {
                    "schema_version": 1,
                    "configuration_id": self.candidates_configuration_id(),
                    "dataset_id": dataset_id,
                    "episode_uid": episode_uid,
                    "source_order": source_order,
                    "references": [ref.to_dict() for ref in references],
                    "observations": {
                        name: nodes[name]["matches"] for name in ("dataset", "global")
                    },
                    "max_similarity": {
                        name: nodes[name]["max_similarity"] for name in ("dataset", "global")
                    },
                    "complete": {
                        name: nodes[name]["retrieval_complete"] for name in ("dataset", "global")
                    },
                }
            )
            if len(payload.encode()) > self.contract.max_working_set_bytes:
                raise DataInvariantError("candidate envelope exceeded its byte budget")
            return DecisionRecord(
                dataset_id=dataset_id,
                source_order=source_order,
                episode_uid=episode_uid,
                decision=DecisionOutcome.KEEP,
                reason_code="dedup_candidates",
                representative_uid=None,
                outputs=ConvergeOutputs(attributes=(("dedup_candidates_json", payload),)),
            )
        incomplete = any(nodes[name]["decision"] == "undetermined" for name in self.enabled_scopes)
        dropped = [name for name in self.enabled_scopes if nodes[name]["decision"] == "drop"]
        decision = (
            DecisionOutcome.FAILED
            if incomplete
            else DecisionOutcome.DROP
            if dropped
            else DecisionOutcome.KEEP
        )
        reason = (
            "retrieval_incomplete"
            if incomplete
            else nodes[dropped[0]]["reason_code"]
            if dropped
            else "report_only"
            if all(self.thresholds[name] is None for name in self.enabled_scopes)
            else "unique"
        )
        if self.evidence_only:
            decision = DecisionOutcome.KEEP
            reason = "dedup_evidence_only"
        return DecisionRecord(
            dataset_id=dataset_id,
            source_order=source_order,
            episode_uid=episode_uid,
            decision=decision,
            reason_code=reason,
            representative_uid=representative_uid,
            outputs=self._outputs(nodes, references),
        )

    def converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
        yield from self._converge(provider)

    def _converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
        backend = self._prepare(provider)
        if type(backend.max_candidates) is not int or backend.max_candidates <= 0:
            raise ConfigurationError("backend max_candidates must be a positive integer")
        if isinstance(backend, OpenSearchDedupBackend) and not backend.projects_dedup_status:
            yield from self._converge_immutable(provider, backend)
            return
        scratch = self._scratch()
        resources = TrainingResources(sort_budget_bytes=self.contract.max_working_set_bytes // 2)
        members = {self._reports(raw)[1][0].episode_index for raw in self._records(provider)}
        if self.result_mode == "candidates":
            self._candidate_orders = {
                self._reports(raw)[1][0].episode_index: _integer(
                    raw["source_order"], "source_order"
                )
                for raw in self._records(provider)
            }
        if len(members) != provider.manifest.coverage.expected_episode_count:
            raise DataInvariantError("selected Episodes have duplicate original episode indices")
        kept: dict[int, str] = {}

        def decorated() -> Iterator[dict[str, Any]]:
            for raw in self._records(provider):
                yield {**raw, "episode_index": self._reports(raw)[1][0].episode_index}

        def decisions() -> Iterator[dict[str, Any]]:
            for raw in external_sort(
                decorated(),
                key=lambda row: (row["episode_index"], row["episode_uid"]),
                scratch=scratch,
                resources=resources,
            ):
                binding, references = self._reports(raw)
                if any(
                    key in self._configuration and self._configuration[key] != value
                    for key, value in binding.items()
                ):
                    raise DataInvariantError(
                        "vector input changed its frozen backend configuration"
                    )
                index = references[0].episode_index
                if (
                    self._source_indices
                    and self._source_indices.get(str(raw["episode_uid"])) != index
                ):
                    raise DataInvariantError("vector source index differs from its frozen Episode")
                if (
                    self._context is not None
                    and references[0].dataset_path != self._context.dataset.dataset_uri
                ):
                    raise DataInvariantError("vector input is outside the frozen Dataset")
                vectors = backend.fetch(references)
                for reference in references:
                    if reference.vector_id not in vectors:
                        raise DataInvariantError("Dataset Converge is missing a required vector")

                def search(
                    ref: VectorReference,
                    limit: int,
                    scope: str,
                    earlier: bool,
                    vectors: Mapping[str, Sequence[float]] = vectors,
                ) -> CandidateBatch:
                    return backend.search_vector(
                        ref,
                        vectors[ref.vector_id],
                        scope=CandidateScope(
                            cast(Any, scope),
                            ref.dataset_path,
                            ref.episode_index,
                            self.query_filter,
                            earlier,
                            same_feature_key=self.evidence_only,
                        ),
                        minimum_similarity=-1.0,
                        limit=limit,
                    )

                reports = [
                    search(ref, min(100, backend.max_candidates), self.scope, False)
                    for ref in references
                ]
                nodes = self._evaluate(
                    references,
                    reports,
                    search,
                    members,
                    kept,
                    backend.max_candidates,
                    min(kept) if kept else None,
                )
                representative = nodes["dataset"]["representative"]
                uid = kept[representative["episode_index"]] if representative is not None else None
                # Local representative eligibility depends only on Dataset decisions.
                # A Global drop must not alter the deterministic Dataset keep set.
                if nodes["dataset"]["decision"] in {"keep", "report_only"}:
                    kept[index] = str(raw["episode_uid"])
                yield self._decision(
                    str(raw["dataset_id"]),
                    _integer(raw["source_order"], "source_order"),
                    str(raw["episode_uid"]),
                    references,
                    nodes,
                    uid,
                ).to_dict()

        for record in external_sort(
            decisions(),
            key=lambda row: (row["dataset_id"], row["source_order"], row["episode_uid"]),
            scratch=scratch,
            resources=resources,
        ):
            yield DecisionRecord.from_dict(record)

    def _immutable_blocks(
        self, provider: ConvergeInputProvider, block_size: int
    ) -> Iterator[tuple[_EpisodeQuery, ...]]:
        def ordered() -> Iterator[_EpisodeQuery]:
            for raw in self._records(provider):
                binding, refs = self._reports(raw)
                index = refs[0].episode_index
                if (
                    index != raw["source_order"]
                    or self._context is None
                    or refs[0].dataset_path != self._context.dataset.dataset_uri
                    or any(self._configuration.get(key) != value for key, value in binding.items())
                ):
                    raise DataInvariantError("ordered dedup input differs from its frozen source")
                yield _EpisodeQuery(str(raw["dataset_id"]), index, str(raw["episode_uid"]), refs)

        records = ordered()
        while block := tuple(islice(records, block_size)):
            yield block

    def _converge_immutable(
        self, provider: ConvergeInputProvider, backend: OpenSearchDedupBackend
    ) -> Iterator[DecisionRecord]:
        if self._backend_factory is None:
            raise ConfigurationError("immutable dedup requires a Worker-local backend factory")
        if self.top_k > backend.max_candidates:
            raise ConfigurationError("Dataset top_k exceeds the candidate budget")
        kept = _Membership()
        boundaries: list[int] = []
        last, member_count = -1, 0
        for raw in self._records(provider):
            _, refs = self._reports(raw)
            index = refs[0].episode_index
            if index <= last:
                raise DataInvariantError("immutable dedup requires increasing frozen source order")
            if index != last + 1 or not boundaries:
                boundaries.extend((index, index + 1))
            else:
                boundaries[-1] = index + 1
            last = index
            member_count += 1
        members = _FrozenMembership.from_boundaries(boundaries)
        del boundaries
        if member_count != provider.manifest.coverage.expected_episode_count:
            raise DataInvariantError("immutable dedup input coverage differs from the frozen plan")
        block_size = backend.client.query_block_size
        capacity = self._read_worker_capacity()
        plan = plan_read_workers(
            requested=backend.client.query_workers,
            capacity=capacity,
            block_count=(member_count + block_size - 1) // block_size,
            max_working_set_bytes=self.contract.max_working_set_bytes,
            replicated_bytes=members.memory_bytes,
        )
        width, block_bytes = plan.width, plan.block_bytes
        logging.getLogger(__name__).info(
            "Dataset query pool: episodes=%s blocks=%s workers=%s requested=%s "
            "cpu_capacity=%s working_set_bytes=%s block_bytes=%s",
            member_count,
            (member_count + block_size - 1) // block_size,
            width,
            backend.client.query_workers,
            capacity,
            self.contract.max_working_set_bytes,
            block_bytes,
        )
        if not width:
            return
        build = partial(
            _DedupReadWorker,
            self._backend_factory,
            self._configuration,
            query_filter=self.query_filter,
            top_k=min(100, backend.max_candidates),
            scope=self.scope,
            operation=DatasetEmbeddingDedup(
                feature_from=self.feature_from,
                scope=self.scope,
                dataset_similarity_threshold=self.thresholds["dataset"],
                global_similarity_threshold=self.thresholds["global"],
                top_k=self.top_k,
                query_filter=self.query_filter,
                evidence_only=self.evidence_only,
                result_mode=self.result_mode,
                dedup_verification=self._verification_config,
            ),
            members=members,
        )
        factory = ReadWorkerFactory(
            build, width, self.contract.max_working_set_bytes, members.memory_bytes
        )
        block_source = self._immutable_blocks(provider, backend.client.query_block_size)
        execute = self._ordered_read_workers or _local_read_workers
        first_kept = None
        with (
            tempfile.TemporaryDirectory(dir=self._scratch(), prefix="representatives-") as scratch,
            closing(sqlite3.connect(Path(scratch) / "retained.sqlite")) as lookup,
        ):
            lookup.executescript(
                "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;"
                "CREATE TABLE kept (idx INTEGER PRIMARY KEY, uid TEXT NOT NULL);"
            )
            results = execute(factory, block_source, width)
            try:
                for count, call in results:
                    for item, prepared in _read_prepared_pages(count, call):
                        nodes = self._evaluate(
                            item.references,
                            prepared.initial,
                            prepared.search,
                            members,
                            kept,
                            backend.max_candidates,
                            first_kept,
                        )
                        representative = nodes["dataset"]["representative"]
                        uid = None
                        if representative is not None:
                            row = lookup.execute(
                                "SELECT uid FROM kept WHERE idx = ?",
                                (representative["episode_index"],),
                            ).fetchone()
                            if row is None:
                                raise DataInvariantError("Dataset representative UID is missing")
                            uid = row[0]
                        if nodes["dataset"]["decision"] in {"keep", "report_only"}:
                            kept.add(item.index)
                            if first_kept is None:
                                first_kept = item.index
                            lookup.execute(
                                "INSERT INTO kept VALUES (?, ?)", (item.index, item.episode_uid)
                            )
                        yield self._decision(
                            item.dataset_id,
                            item.index,
                            item.episode_uid,
                            item.references,
                            nodes,
                            uid,
                        )
                    lookup.commit()
            finally:
                results.close()

    def _outputs(
        self,
        nodes: Mapping[str, Mapping[str, Any]],
        references: Sequence[VectorReference],
    ) -> ConvergeOutputs:
        incomplete = any(nodes[name]["decision"] == "undetermined" for name in self.enabled_scopes)
        dropped = [name for name in self.enabled_scopes if nodes[name]["decision"] == "drop"]
        state = (
            "unknown"
            if incomplete and (not self.evidence_only or not dropped)
            else "both"
            if len(dropped) == 2
            else dropped[0]
            if dropped
            else "none"
        )
        payload = _json(
            {
                "result_schema_version": 4 if self.evidence_only else 3,
                "algorithm_id": references[0].algorithm_id,
                "metric": "cosine",
                "enabled_scopes": self.enabled_scopes,
                **nodes,
            }
        )
        if self.max_topk_bytes is not None and len(payload.encode()) > self.max_topk_bytes:
            raise ConfigurationError("max_topk_bytes cannot hold complete dedup result evidence")
        selected = getattr(self, "_selected_governance_outputs", None)
        return ConvergeOutputs(
            attributes=tuple(
                (name, value)
                for name, value in (("duplicate_state", state), ("dedup_result_json", payload))
                if selected is None or ("attributes", name) in selected
            ),
            scores=tuple(
                (f"{name}_max_similarity", nodes[name]["max_similarity"])
                for name in self.enabled_scopes
                if nodes[name]["max_similarity"] is not None
                and (selected is None or ("scores", f"{name}_max_similarity") in selected)
            ),
        )

    def publish_dataset(self, context: ConvergePublicationContext) -> None:
        if self.evidence_only:
            return
        projects = getattr(self._backend_factory, "projects_dedup_status", None)
        if callable(projects) and not projects(self._configuration):
            return
        provider = self._inputs
        if provider is None:
            raise ConfigurationError("final projection requires the committed Pass 1 input binding")
        # Another Run may have published omitted views while this incomplete Run
        # was paused. Reapply the complete frozen membership before projecting
        # committed decisions; no candidate query or decision is recomputed.
        backend = self._prepare(provider)
        if isinstance(backend, OpenSearchDedupBackend) and not backend.projects_dedup_status:
            return
        indices = {
            str(raw["episode_uid"]): self._reports(raw)[1][0].episode_index
            for raw in self._records(provider)
            if raw.get("evidence")
        }
        decisions = CommittedControlStore(context.decisions_root).iter_decisions(context.decisions)
        for decision, row, raw in zip(
            decisions, self._published_rows(context), self._records(provider), strict=True
        ):
            if (decision.episode_uid, decision.source_order) != (
                row.episode_uid,
                row.source_ref.source_order,
            ) or (str(raw["episode_uid"]), raw["source_order"]) != (
                decision.episode_uid,
                decision.source_order,
            ):
                raise DataInvariantError("final projection membership differs from committed facts")
            if not raw.get("evidence"):
                continue
            _, references = self._reports(raw)
            retained = (
                decision.decision is DecisionOutcome.KEEP
                and row.episode_state is GovernanceEpisodeState.ACTIVE
            )
            representative_index = None
            if (
                decision.decision is DecisionOutcome.DROP
                and decision.representative_uid is not None
            ):
                representative_index = indices.get(decision.representative_uid)
                if representative_index is None:
                    raise DataInvariantError(
                        "committed representative is outside the frozen Dataset"
                    )
            backend.publish(
                tuple(DedupProjection(ref, retained, representative_index) for ref in references)
            )

    def _published_rows(self, context: ConvergePublicationContext) -> Iterator[Any]:
        for dataset in context.governance.datasets:
            refs = (
                dataset.part_artifact_refs
                if dataset.output_form == "sharded"
                else (dataset.artifact_ref,)
            )
            streams = []
            row_count = 0
            with tempfile.TemporaryDirectory(
                prefix="governance-", dir=self._scratch()
            ) as directory:
                for index, ref in enumerate(refs):
                    path = Path(directory) / str(index)
                    digest, count = hashlib.sha256(), 0
                    store = context.stores.require(dataset.store_name)
                    with (
                        store.open_reader(ref.location, expected_version=ref.version) as source,
                        path.open("wb") as output,
                    ):
                        while chunk := source.read(1024 * 1024):
                            digest.update(chunk)
                            count += len(chunk)
                            output.write(chunk)
                    if count != ref.size_bytes or digest.hexdigest() != ref.sha256:
                        raise DataInvariantError(
                            "published Governance artifact failed content verification"
                        )
                    metadata, rows = stream_governance_file(
                        path, storage_format=dataset.storage_format
                    )
                    identity = metadata.identity
                    if (identity.run_id, identity.dataset_id, identity.dataset_uri) != (
                        context.execution.run_id,
                        context.execution.dataset.dataset_id,
                        context.execution.dataset.dataset_uri,
                    ):
                        raise DataInvariantError(
                            "published Governance identity differs from the Dataset"
                        )
                    row_count += metadata.row_count
                    streams.append(iter_verified_governance_rows(metadata, rows))
                if row_count != dataset.row_count:
                    raise DataInvariantError(
                        "published Governance coverage differs from its completion"
                    )
                yield from heapq.merge(
                    *streams, key=lambda row: (row.source_ref.source_order, row.episode_uid)
                )


@dataclass(frozen=True)
class _EpisodeQuery:
    dataset_id: str
    index: int
    episode_uid: str
    references: tuple[VectorReference, ...]


class _Membership:
    """Index original Episode numbers, allocating bits only for populated pages."""

    _PAGE_BITS = 4096
    _DENSE_AT = 64

    def __init__(self) -> None:
        self._pages: dict[int, set[int] | bytearray] = {}

    def add(self, index: int) -> None:
        page_id, offset = divmod(index, self._PAGE_BITS)
        page = self._pages.get(page_id)
        if page is None:
            page = self._pages[page_id] = set()
        if isinstance(page, set):
            page.add(offset)
            if len(page) < self._DENSE_AT:
                return
            dense = bytearray(self._PAGE_BITS // 8)
            for position in page:
                dense[position // 8] |= 1 << (position % 8)
            self._pages[page_id] = dense
        else:
            page[offset // 8] |= 1 << (offset % 8)

    def __contains__(self, index: int) -> bool:
        page_id, offset = divmod(index, self._PAGE_BITS)
        page = self._pages.get(page_id)
        if page is None:
            return False
        if isinstance(page, set):
            return offset in page
        return bool(page[offset // 8] & (1 << (offset % 8)))


@dataclass(frozen=True, slots=True)
class _FrozenMembership:
    """Sorted half-open intervals encoded without per-index Python objects."""

    boundaries: bytes
    width: int

    @classmethod
    def from_boundaries(cls, values: Sequence[int]) -> _FrozenMembership:
        width = max(1, (max(values, default=0).bit_length() + 7) // 8)
        return cls(b"".join(value.to_bytes(width, "big") for value in values), width)

    @property
    def memory_bytes(self) -> int:
        return sys.getsizeof(self) + sys.getsizeof(self.boundaries) + sys.getsizeof(self.width)

    def __contains__(self, index: int) -> bool:
        if index < 0 or index.bit_length() > self.width * 8:
            return False
        value = index.to_bytes(self.width, "big")
        low, high = 0, len(self.boundaries) // self.width
        while low < high:
            middle = (low + high) // 2
            start = middle * self.width
            if self.boundaries[start : start + self.width] <= value:
                low = middle + 1
            else:
                high = middle
        return bool(low % 2)


@dataclass(frozen=True, slots=True)
class _PreparedQueries:
    initial: tuple[CandidateBatch, ...]
    supplements: Mapping[tuple[str, int, str, bool], CandidateBatch]

    def search(self, ref: VectorReference, limit: int, scope: str, earlier: bool) -> CandidateBatch:
        try:
            return self.supplements[(ref.vector_id, limit, scope, earlier)]
        except KeyError as error:
            raise DataInvariantError(
                "parallel retrieval omitted required candidate evidence"
            ) from error


def _query_memory_bytes(value: object) -> int:
    seen: set[int] = set()

    def size(item: object) -> int:
        if id(item) in seen:
            return 0
        seen.add(id(item))
        count = sys.getsizeof(item)
        if isinstance(item, Mapping):
            return count + sum(size(key) + size(val) for key, val in item.items())
        if isinstance(item, (tuple, list)):
            return count + sum(size(val) for val in item)
        if isinstance(
            item,
            (VectorReference, VectorCandidate, CandidateBatch, _PreparedQueries, _EpisodeQuery),
        ):
            return count + sum(size(getattr(item, name)) for name in item.__dataclass_fields__)
        return count

    return size(value)


class _DedupReadWorker:
    def __init__(
        self,
        factory: VectorBackendFactory,
        configuration: Mapping[str, object],
        query_filter: Mapping[str, object] | None,
        top_k: int,
        block_bytes: int,
        scope: str,
        operation: DatasetEmbeddingDedup,
        members: Any,
    ) -> None:
        backend = factory(configuration)
        if not isinstance(backend, OpenSearchDedupBackend) or backend.projects_dedup_status:
            raise ConfigurationError("immutable query Worker requires an immutable service binding")
        self.backend = backend
        self.query_filter = query_filter
        self.top_k = top_k
        self.scope = scope
        self.block_bytes = block_bytes
        self.vectors: dict[str, Sequence[float]] = {}
        self.operation = operation
        self.members = members
        self._prepared: Any = None
        self._files = ExitStack()

    def close(self) -> None:
        if self._prepared is not None:
            self._files.close()
            self._prepared = None
        self.vectors.clear()

    def prepare(self, block: Sequence[_EpisodeQuery]) -> int:
        self.close()
        try:
            return self._prepare(block)
        except BaseException:
            self.close()
            raise

    def _prepare(self, block: Sequence[_EpisodeQuery]) -> int:
        # Disposable, node-local read evidence. This is neither a checkpoint nor
        # a publication. Keep all ANN work parallel even when a block's responses
        # exceed one transfer page; the ordered consumer only reads completed pages.
        self._prepared = self._files.enter_context(tempfile.TemporaryFile())  # noqa: SIM115
        total_bytes = 0
        started = time.monotonic()
        counts: dict[str, int] = {}
        seconds: dict[str, float] = {}

        def retrieve(ref: VectorReference, limit: int, scope: str, earlier: bool) -> CandidateBatch:
            kind = "earlier" if earlier else f"{scope}_{limit}"
            before = time.monotonic()
            batch = self.search(ref, limit, earlier, scope)
            counts[kind] = counts.get(kind, 0) + 1
            seconds[kind] = seconds.get(kind, 0.0) + time.monotonic() - before
            return batch

        for item in block:
            prepared = self._prepare_episode(item, retrieve, counts, seconds)
            value = (item, prepared)
            # Reserve both the retained Python evidence and its wire representation.
            # Stream the trusted private spool directly, without a second payload copy.
            memory = _query_memory_bytes(value)
            if memory > self.block_bytes:
                raise ReadWorkerBudgetExceeded(
                    "Dataset query Episode exceeded its candidate byte budget"
                )
            offset = self._prepared.tell()
            self._prepared.write(b"\0" * 16)
            pickle.dump(value, self._prepared, protocol=pickle.HIGHEST_PROTOCOL)
            end = self._prepared.tell()
            length = end - offset - 16
            cost = memory + length
            if cost > self.block_bytes:
                raise ReadWorkerBudgetExceeded(
                    "Dataset query Episode exceeded its candidate byte budget"
                )
            self._prepared.seek(offset)
            self._prepared.write(struct.pack("!QQ", cost, length))
            self._prepared.seek(end)
            total_bytes += cost
            del value, prepared
        self._prepared.seek(0)
        self.vectors.clear()
        logging.getLogger(__name__).info(
            "dedup_query_block %s",
            _json(
                {
                    "dataset_id": block[0].dataset_id if block else None,
                    "episodes": len(block),
                    "candidate_bytes": total_bytes,
                    "elapsed_seconds": time.monotonic() - started,
                    "requests": counts,
                    "request_seconds": seconds,
                }
            ),
        )
        return len(block)

    def _prepare_episode(
        self,
        item: _EpisodeQuery,
        retrieve: Callable[..., CandidateBatch],
        counts: dict[str, int],
        seconds: dict[str, float],
    ) -> _PreparedQueries:
        used = 0
        self.vectors.clear()
        batches = []
        supplements: dict[tuple[str, int, str, bool], CandidateBatch] = {}
        vector_bytes = 0

        for ref in item.references:
            before = time.monotonic()
            vector = self.backend.fetch((ref,)).get(ref.vector_id)
            counts["fetch"] = counts.get("fetch", 0) + 1
            seconds["fetch"] = seconds.get("fetch", 0.0) + time.monotonic() - before
            if vector is None:
                raise DataInvariantError(f"Dataset query vector is missing: {ref.vector_id}")
            self.vectors[ref.vector_id] = vector
            vector_bytes += sys.getsizeof(vector) + sum(sys.getsizeof(v) for v in vector)
            batch = retrieve(ref, self.top_k, self.scope, False)
            used += _candidate_bytes(batch)
            if used + vector_bytes > self.block_bytes:
                raise ReadWorkerBudgetExceeded(
                    "Dataset query block exceeded its candidate byte budget"
                )
            batches.append(batch)

        def remember(
            ref: VectorReference,
            limit: int,
            scope: str,
            earlier: bool,
            supplements: dict[tuple[str, int, str, bool], CandidateBatch] = supplements,
            vector_bytes: int = vector_bytes,
        ) -> CandidateBatch:
            nonlocal used
            key = (ref.vector_id, limit, scope, earlier)
            if key not in supplements:
                batch = retrieve(ref, limit, scope, earlier)
                used += _candidate_bytes(batch)
                if used + vector_bytes > self.block_bytes:
                    raise ReadWorkerBudgetExceeded(
                        "Dataset query block exceeded its candidate byte budget"
                    )
                supplements[key] = batch
            return supplements[key]

        initial = tuple(batches)
        # An impossible anchor forces a superset of the ordered planner's
        # queries. Replay uses the actual first retained member, so additional
        # speculative responses cannot alter its representative decisions.
        self.operation._collect_candidates(
            item.references,
            initial,
            remember,
            self.members,
            self.backend.max_candidates,
            -1,
        )
        self.vectors.clear()
        return _PreparedQueries(initial, supplements)

    def read(self) -> list[tuple[_EpisodeQuery, _PreparedQueries]]:
        if self._prepared is None:
            raise DataInvariantError("Dataset query evidence is not prepared")
        page: list[tuple[_EpisodeQuery, _PreparedQueries]] = []
        used = 0
        while header := self._prepared.read(16):
            if len(header) != 16:
                raise DataInvariantError("truncated private query evidence header")
            cost, length = struct.unpack("!QQ", header)
            if page and used + cost > self.block_bytes:
                self._prepared.seek(-16, 1)
                break
            if cost > self.block_bytes or length > cost:
                raise DataInvariantError("private query evidence exceeds its byte budget")
            start = self._prepared.tell()
            page.append(pickle.load(self._prepared))
            if self._prepared.tell() - start != length:
                raise DataInvariantError("invalid private query evidence payload length")
            used += cost
        return page

    def search(
        self, reference: VectorReference, limit: int, earlier: bool, scope: str | None = None
    ) -> CandidateBatch:
        batch = self.backend.search_vector(
            reference,
            self.vectors[reference.vector_id],
            scope=CandidateScope(
                cast(Any, scope or self.scope),
                reference.dataset_path,
                reference.episode_index,
                self.query_filter,
                earlier,
                same_feature_key=self.operation.evidence_only,
            ),
            minimum_similarity=-1.0,
            limit=limit,
        )
        if _candidate_bytes(batch) > self.block_bytes:
            raise ReadWorkerBudgetExceeded(
                "Dataset query response exceeded its candidate byte budget"
            )
        return batch


def _local_read_workers(
    factory: Callable[[], _DedupReadWorker], blocks: Iterable[Sequence[_EpisodeQuery]], width: int
) -> Generator[tuple[Any, Callable[..., Any]], None, None]:
    if width != 1:
        raise ConfigurationError("parallel query blocks require a bound Converge Worker executor")
    worker = factory()
    try:
        for block in blocks:
            yield worker.prepare(block), lambda method, *args: getattr(worker, method)(*args)
    finally:
        worker.close()


def _read_prepared_pages(
    count: int, call: Callable[..., Any]
) -> Iterator[tuple[_EpisodeQuery, _PreparedQueries]]:
    received = 0
    while received < count:
        page = call("read")
        if not page or received + len(page) > count:
            raise DataInvariantError("prepared query evidence coverage differs from its block")
        yield from page
        received += len(page)


def _candidate_bytes(batch: CandidateBatch) -> int:
    return sum(
        len(_json((item.reference.to_dict(), item.similarity)).encode())
        for item in batch.candidates
    )


def _scope_covered(batch: CandidateBatch, limit: int, threshold: float | None) -> bool:
    return (
        batch.exhausted
        or (threshold is None and bool(batch.candidates))
        or (
            len(batch.candidates) == limit
            and bool(batch.candidates)
            and threshold is not None
            and batch.candidates[-1].similarity < threshold
        )
    )


def _make_match(reference: VectorReference, hit: VectorCandidate) -> dict[str, object]:
    candidate = hit.reference
    return {
        "dataset_path": candidate.dataset_path,
        "episode_index": candidate.episode_index,
        "similarity": hit.similarity,
        "query_feature_key": reference.feature_key,
        "feature_key": candidate.feature_key,
        "vector_id": candidate.vector_id,
    }


def _match_order(match: Mapping[str, object]) -> tuple[float, str, int, str, str, str]:
    return (
        -float(cast(float, match["similarity"])),
        str(match["dataset_path"]),
        cast(int, match["episode_index"]),
        str(match["vector_id"]),
        str(match.get("query_feature_key", "")),
        str(match.get("feature_key", "")),
    )


def _vector_identity(video_uri: str, algorithm_id: str) -> str:
    return (
        "vec_"
        + hashlib.sha256(
            _json({"video_uri": video_uri, "algorithm_id": algorithm_id}).encode()
        ).hexdigest()
    )


class OpenSearchDedupBackend:
    """Use the bound SDK client without owning service or execution transport."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self._write_guard: Callable[[], None] | None = None

    def bind_write_guard(self, guard: Callable[[], None]) -> None:
        self._write_guard = guard
        self.client.mutation_guard = guard

    @property
    def projects_dedup_status(self) -> bool:
        return bool(getattr(self.client, "supports_metadata_updates", True))

    @property
    def max_candidates(self) -> int:
        return cast(int, self.client.profile.max_candidates)

    def configuration(self, parameters: Mapping[str, object]) -> Mapping[str, object]:
        from recipe.govern.stages.operators.video_embedding import compute_algorithm_id

        return {
            "backend": "opensearch",
            "algorithm_id": compute_algorithm_id(
                parameters,
                profile=self.client.profile,
                preprocessing_context=self.client.preprocessing_context,
            ),
        }

    def fetch(self, references: Sequence[VectorReference]) -> Mapping[str, Sequence[float]]:
        documents = self.client.wait_for_documents([ref.vector_id for ref in references])
        return {
            ref.vector_id: self.client.validate_document(
                documents[ref.vector_id], self._expected(ref)
            )
            for ref in references
            if ref.vector_id in documents
        }

    def resolve_sources(
        self, sources: Iterable[tuple[str, str, int]], algorithm_id: str
    ) -> Iterator[VectorReference]:
        for uri, dataset, index in sources:
            vector_id = _vector_identity(uri, algorithm_id)
            doc = self.client.fetch([vector_id]).get(vector_id)
            if doc is None:
                continue
            reference = self._reference(doc)
            if (
                reference.video_uri,
                reference.algorithm_id,
                reference.dataset_path,
                reference.episode_index,
            ) != (uri, algorithm_id, dataset, index):
                raise DataInvariantError("stored vector conflicts with frozen source ownership")
            self.client.validate_document(doc, self._expected(reference))
            yield reference

    @staticmethod
    def _expected(reference: VectorReference) -> dict[str, object]:
        return {key: value for key, value in reference.to_dict().items() if key != "vector_id"}

    @staticmethod
    def _reference(document: Mapping[str, object]) -> VectorReference:
        fields = document.get("fields")
        if not isinstance(fields, Mapping) or fields.get("schema_version") != 2:
            raise DataInvariantError("OpenSearch returned invalid V2 vector metadata")
        reference = VectorReference.from_dict({**fields, "vector_id": document.get("id")})
        if reference.vector_id != _vector_identity(reference.video_uri, reference.algorithm_id):
            raise DataInvariantError("OpenSearch candidate vector key is inconsistent")
        return reference

    def search(
        self,
        reference: VectorReference,
        *,
        scope: CandidateScope,
        minimum_similarity: float,
        limit: int,
    ) -> CandidateBatch:
        vector = self.fetch((reference,)).get(reference.vector_id)
        if vector is None:
            raise DataInvariantError("Converge query vector is missing")
        return self.search_vector(
            reference, vector, scope=scope, minimum_similarity=minimum_similarity, limit=limit
        )

    def search_vector(
        self,
        reference: VectorReference,
        vector: Sequence[float],
        *,
        scope: CandidateScope,
        minimum_similarity: float,
        limit: int,
    ) -> CandidateBatch:
        from recipe.govern.stages.operators.opensearch_embedding_similarity import (
            compile_query_filter,
        )

        terms = [
            f"algorithm_id={_json(reference.algorithm_id)}",
            f"vector_id!={_json(reference.vector_id)}",
        ]
        dataset_term = f"dataset_path={_json(scope.dataset_path)}"
        global_term = f"dataset_path!={_json(scope.dataset_path)}"
        feature_term = f"feature_key={_json(reference.feature_key)}"
        if scope.same_feature_key:
            terms.append(feature_term)
        else:
            global_term += f" AND {feature_term}"
        if scope.scope == "dataset":
            terms.append(dataset_term)
        elif scope.scope == "global":
            terms.append(global_term)
        else:
            terms.append(f"({dataset_term} OR ({global_term}))")
        if scope.earlier_only:
            if scope.scope != "dataset":
                raise ConfigurationError("earlier_only requires Dataset scope")
            terms.append(f"episode_index<{scope.episode_index}")
        else:
            terms.append(
                f"(dataset_path!={_json(scope.dataset_path)} OR "
                f"episode_index!={scope.episode_index})"
            )
        expression = compile_query_filter(scope.query_filter, self.client.profile)
        if expression:
            terms.append(expression)
        filter_expression = " AND ".join(terms)
        hits = self.client.query(vector, filter_expression=filter_expression, top_k=limit)
        candidates = []
        for hit in hits:
            fields = hit.get("fields")
            if not isinstance(fields, Mapping):
                raise DataInvariantError("candidate has no vector fields")
            candidate = self._reference(hit)
            if (
                candidate.algorithm_id != reference.algorithm_id
                or (
                    (scope.same_feature_key or candidate.dataset_path != scope.dataset_path)
                    and candidate.feature_key != reference.feature_key
                )
                or candidate.vector_id == reference.vector_id
                or (
                    candidate.dataset_path == scope.dataset_path
                    and candidate.episode_index == reference.episode_index
                )
                or (scope.earlier_only and candidate.episode_index >= scope.episode_index)
                or (scope.scope == "dataset" and candidate.dataset_path != scope.dataset_path)
                or (scope.scope == "global" and candidate.dataset_path == scope.dataset_path)
            ):
                raise DataInvariantError("backend returned a candidate outside its requested scope")
            score = hit.get("score")
            if type(score) not in (int, float) or not math.isfinite(score):
                raise DataInvariantError("candidate has invalid similarity")
            candidates.append(VectorCandidate(candidate, float(score)))
        exhausted = len(hits) < limit or bool(
            candidates and candidates[-1].similarity < minimum_similarity
        )
        if not self.projects_dedup_status:
            if (
                len(hits) > limit
                or len({item.reference.vector_id for item in candidates}) != len(candidates)
                or any(not -1.00001 <= item.similarity <= 1.00001 for item in candidates)
                or any(
                    a.similarity < b.similarity
                    for a, b in zip(candidates, candidates[1:], strict=False)
                )
            ):
                raise DataInvariantError("immutable service returned invalid candidate ranking")
            exhausted = self.client.query_exhausted(
                filter_expression, returned=len(hits), limit=limit
            )
        return CandidateBatch(tuple(candidates), exhausted)

    def publish(self, projections: Sequence[DedupProjection]) -> None:
        for item in projections:
            updates = {
                "dedup_status": int(item.retained),
                "duplicate_of_episode_index": item.representative_episode_index,
            }
            if self._write_guard is not None:
                self._write_guard()
            self.client.update_metadata(item.reference.vector_id, updates)
            self.client.confirm_metadata(
                item.reference.vector_id, self._expected(item.reference), updates
            )
            if self._write_guard is not None:
                self._write_guard()


class FaissDedupBackend:
    """Adapt the reusable FlatIP assets to the same candidate and state semantics."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self._write_guard: Callable[[], None] | None = None
        self._snapshot: Any = None

    def bind_write_guard(self, guard: Callable[[], None]) -> None:
        self._write_guard = guard
        self.store.mutation_guard = guard

    @property
    def max_candidates(self) -> int:
        # FlatIP has no service-side candidate cap; finite index coverage stops
        # expansion before this platform sequence-size bound is reached.
        return sys.maxsize

    def configuration(self, parameters: Mapping[str, object]) -> Mapping[str, object]:
        from recipe.govern.stages.operators.video_embedding import compute_algorithm_id

        return {
            "backend": "faiss",
            "algorithm_id": compute_algorithm_id(
                parameters, preprocessing_context=getattr(self.store, "preprocessing_context", {})
            ),
        }

    def fetch(self, references: Sequence[VectorReference]) -> Mapping[str, Sequence[float]]:
        documents = self.store.fetch([ref.vector_id for ref in references])
        result = {}
        for ref in references:
            doc = documents.get(ref.vector_id)
            if doc is not None:
                if doc["id"] != ref.vector_id or any(
                    doc["fields"].get(k) != v for k, v in ref.to_dict().items() if k != "vector_id"
                ):
                    raise DataInvariantError("Faiss vector reference identity mismatch")
                result[ref.vector_id] = doc["vector"]
        return result

    def resolve_sources(
        self, sources: Iterable[tuple[str, str, int]], algorithm_id: str
    ) -> Iterator[VectorReference]:
        for uri, dataset, index in sources:
            vector_id = _vector_identity(uri, algorithm_id)
            doc = self.store.fetch([vector_id]).get(vector_id)
            if doc is None:
                continue
            reference = VectorReference.from_dict({**doc["fields"], "vector_id": doc["id"]})
            if (
                reference.video_uri,
                reference.algorithm_id,
                reference.dataset_path,
                reference.episode_index,
            ) != (uri, algorithm_id, dataset, index):
                raise DataInvariantError("Faiss source ownership conflicts with frozen input")
            yield reference

    def search(
        self,
        reference: VectorReference,
        *,
        scope: CandidateScope,
        minimum_similarity: float,
        limit: int,
    ) -> CandidateBatch:
        vector = self.fetch((reference,)).get(reference.vector_id)
        if vector is None:
            raise DataInvariantError("Converge Faiss query vector is missing")
        return self.search_vector(
            reference, vector, scope=scope, minimum_similarity=minimum_similarity, limit=limit
        )

    def search_vector(
        self,
        reference: VectorReference,
        vector: Sequence[float],
        *,
        scope: CandidateScope,
        minimum_similarity: float,
        limit: int,
    ) -> CandidateBatch:
        conditions: list[Mapping[str, object]] = []
        if scope.query_filter is not None:
            conditions.append(scope.query_filter)
        if scope.scope != "both":
            conditions.append(
                {
                    "field": "dataset_path",
                    "op": "eq" if scope.scope == "dataset" else "ne",
                    "value": scope.dataset_path,
                }
            )
        if scope.earlier_only:
            if scope.scope != "dataset":
                raise ConfigurationError("earlier_only requires Dataset scope")
            conditions.append({"field": "episode_index", "op": "lt", "value": scope.episode_index})
        else:
            conditions.append(
                {
                    "any": [
                        {"field": "dataset_path", "op": "ne", "value": scope.dataset_path},
                        {"field": "episode_index", "op": "ne", "value": scope.episode_index},
                    ]
                }
            )
        query_filter = {"all": conditions}
        arguments = {
            "algorithm_id": reference.algorithm_id,
            "feature_key": reference.feature_key,
            "exclude_ids": (reference.vector_id,),
            "limit": limit,
            "query_filter": query_filter,
        }
        if scope.scope == "dataset":
            if self._snapshot is None or self._snapshot.dataset_path != scope.dataset_path:
                self._snapshot = self.store.load_dataset_snapshot(scope.dataset_path)
            hits = self._snapshot.search(vector, **arguments)
        else:
            hits = self.store.search(vector, final_only=False, **arguments)
        candidates = tuple(
            VectorCandidate(
                VectorReference.from_dict({**hit["fields"], "vector_id": hit["id"]}),
                float(hit["score"]),
            )
            for hit in hits
        )
        exhausted = len(hits) < limit or bool(
            candidates and candidates[-1].similarity < minimum_similarity
        )
        return CandidateBatch(candidates, exhausted)

    def publish(self, projections: Sequence[DedupProjection]) -> None:
        self._snapshot = None
        for item in projections:
            updates = {
                "dedup_status": int(item.retained),
                "duplicate_of_episode_index": item.representative_episode_index,
            }
            with self.store.writing(item.reference.vector_id):
                if self._write_guard is not None:
                    self._write_guard()
                self.store.update_metadata(item.reference.vector_id, updates)
                doc = self.store.fetch([item.reference.vector_id]).get(item.reference.vector_id)
                if doc is None or any(doc["fields"].get(k) != v for k, v in updates.items()):
                    raise DataInvariantError("Faiss metadata publication is not visible")
                if self._write_guard is not None:
                    self._write_guard()
