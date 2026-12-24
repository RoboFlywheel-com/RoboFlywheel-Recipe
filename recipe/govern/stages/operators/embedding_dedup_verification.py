"""Episode-level temporal verification of committed vector candidate evidence."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from recipe.common.core import Episode, EpisodeRef
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import StageResources
from recipe.common.media.dedup_verification import DedupVerificationConfig, match_seconds_for_pair
from recipe.common.storage import ArtifactRef
from recipe.govern.stages.converge.dataset_embedding_dedup import (
    DatasetEmbeddingDedup,
    VectorReference,
    _json,
    _match_order,
)


@component(
    name="embedding_dedup_verification",
    kind=ComponentKind.OPERATOR,
    inject=("dedup_verification", "source_stores_factory"),
)
class EmbeddingDedupVerificationOperator(Operator):
    """Consume immutable candidates; each scope stops at its first direct proof.

    Candidates belong to a completed matching Dataset. Verification facts belong
    to the ordinary Episode Task, so scheduling, recovery and helpers share the
    normal Operator contract rather than a separate remote work pool.
    """

    implementation_revision = "7"
    GOVERNANCE_OUTPUTS = DatasetEmbeddingDedup.GOVERNANCE_OUTPUTS

    @staticmethod
    def pipeline_input_bindings(parameters: Mapping[str, object]) -> Mapping[str, str]:
        value = parameters.get("candidates_from")
        return {"candidates": value} if isinstance(value, str) else {}

    @staticmethod
    def validate_pipeline_configuration(
        *, parameters: Mapping[str, object], recipe: Any, index: int, registry: Any
    ) -> None:
        registrations = {item.name: item for item in registry.registrations()}
        matches = []
        for preceding_index, entry in enumerate(recipe.pipeline[:index]):
            name = getattr(entry, "op", None) or entry.type
            if parameters["candidates_from"] in {name, f"pipeline.{preceding_index}.{name}"}:
                matches.append((entry, registrations[name]))
        if len(matches) != 1:
            raise ConfigurationError("candidates_from must unambiguously name a preceding producer")
        producer, registration = matches[0]
        if not callable(getattr(registration.component, "candidates_configuration", None)) or (
            producer.parameters.get("result_mode", "final") != "candidates"
        ):
            raise ConfigurationError("candidates_from must reference result_mode=candidates")
        config = registration.bind_parameters(producer.parameters)
        policy = DedupVerificationConfig.from_dict(
            cast(Mapping[str, object], parameters.get("dedup_verification") or {})
        )
        for scope in (
            ("dataset", "global") if config.get("scope") == "both" else (config.get("scope"),)
        ):
            lower = config.get(f"{scope}_similarity_threshold")
            lower = config.get("similarity_threshold") if lower is None else lower
            if (
                policy.enabled
                and lower is not None
                and policy.upper_threshold is not None
                and policy.upper_threshold <= cast(float, lower)
            ):
                raise ConfigurationError(
                    "dedup verification upper_threshold must exceed each enabled threshold"
                )

    @staticmethod
    def validate_configuration(
        *,
        candidates_from: str,
        dedup_verification: Mapping[str, object] | None = None,
        source_stores_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(candidates_from, str) or not candidates_from.strip():
            raise ConfigurationError(
                "candidates_from must reference a preceding candidate producer"
            )
        DedupVerificationConfig.from_dict({} if dedup_verification is None else dedup_verification)
        if source_stores_factory is not None and not callable(source_stores_factory):
            raise ConfigurationError("source_stores_factory must be callable")

    @staticmethod
    def validate_governance_outputs(*, parameters: Mapping[str, object], outputs: Any) -> None:
        del parameters
        DatasetEmbeddingDedup.validate_governance_outputs(
            parameters={"evidence_only": True}, outputs=outputs
        )

    def __init__(
        self,
        *,
        candidates_from: str,
        dedup_verification: Mapping[str, object] | None = None,
        source_stores_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.validate_configuration(
            candidates_from=candidates_from,
            dedup_verification=dedup_verification,
            source_stores_factory=source_stores_factory,
        )
        super().__init__(
            name="embedding_dedup_verification",
            properties=OperatorProperties(
                deterministic=False, idempotent=True, has_side_effects=False, allows_retry=True
            ),
            resources=StageResources(cpus=1),
        )
        self.candidates_from = candidates_from
        self._candidate_stage = candidates_from
        self._policy = DedupVerificationConfig.from_dict(
            {} if dedup_verification is None else dedup_verification
        )
        self._source_stores_factory = source_stores_factory
        self._configuration: dict[str, Any] | None = None
        self._configuration_id: str | None = None
        self._assembler: DatasetEmbeddingDedup | None = None
        self._verifier: _EmbeddingSequenceVerifier | None = None

    def bind_pipeline_inputs(self, inputs: Mapping[str, object]) -> None:
        producer = inputs.get(self.candidates_from)
        resolver = getattr(producer, "candidates_configuration", None)
        if not callable(resolver):
            raise ConfigurationError("candidates_from must reference a candidate producer")
        configuration = json.loads(_json(resolver()))
        self._configuration = configuration
        self._configuration_id = hashlib.sha256(_json(configuration).encode()).hexdigest()
        self._candidate_stage = str(getattr(producer, "name", self.candidates_from))
        self._assembler = DatasetEmbeddingDedup(
            feature_from=configuration["feature_from"],
            scope=configuration["scope"],
            dataset_similarity_threshold=configuration["thresholds"]["dataset"],
            global_similarity_threshold=configuration["thresholds"]["global"],
            top_k=configuration["top_k"],
            global_evidence_top_k=configuration["global_evidence_top_k"],
            max_topk_bytes=configuration["max_topk_bytes"],
            query_filter=configuration["query_filter"],
            evidence_only=True,
        )
        if self._policy.enabled:
            for scope in self._assembler.enabled_scopes:
                lower = self._assembler.thresholds[scope]
                if (
                    lower is not None
                    and self._policy.upper_threshold is not None
                    and self._policy.upper_threshold <= lower
                ):
                    raise ConfigurationError(
                        "dedup verification upper_threshold must exceed each enabled threshold"
                    )
            if not configuration["model_parameters"]:
                raise ConfigurationError("candidate producer has no frozen embedding parameters")

    def close(self) -> None:
        if self._verifier is not None:
            self._verifier.close()
            self._verifier = None

    def process(self, task: Any) -> Any:
        try:
            return super().process(task)
        finally:
            # Task-local sessions are shared across its Episodes, including helper
            # subsets; compressed media never survives a completed/failed Task.
            self.close()

    def _candidate_input(self, episode: Episode) -> tuple[list[VectorReference], Any, Any, Any]:
        values = [
            item.value
            for item in episode.attributes
            if item.stage_name == self._candidate_stage and item.name == "dedup_candidates_json"
        ]
        if len(values) != 1 or not isinstance(values[0], str):
            raise DataInvariantError(
                "verification requires exactly one committed candidate attribute"
            )
        try:
            raw = json.loads(values[0])
        except ValueError as error:
            raise DataInvariantError("candidate evidence is not valid JSON") from error
        if (
            not isinstance(raw, dict)
            or set(raw)
            != {
                "schema_version",
                "configuration_id",
                "dataset_id",
                "episode_uid",
                "source_order",
                "references",
                "observations",
                "complete",
                "max_similarity",
            }
            or type(raw["schema_version"]) is not int
            or raw["schema_version"] != 1
            or raw["configuration_id"] != self._configuration_id
            or raw["episode_uid"] != episode.episode_uid
            or type(raw["source_order"]) is not int
            or raw["source_order"] != episode.source_ref.source_order
            or not isinstance(raw["dataset_id"], str)
            or not raw["dataset_id"]
            or not isinstance(raw["references"], list)
            or not raw["references"]
            or not isinstance(raw["observations"], dict)
            or set(raw["observations"]) != {"dataset", "global"}
            or not isinstance(raw["complete"], dict)
            or set(raw["complete"]) != {"dataset", "global"}
            or any(type(v) is not bool for v in raw["complete"].values())
        ):
            raise DataInvariantError("candidate evidence differs from the frozen input contract")
        if any(not isinstance(ref, dict) for ref in raw["references"]):
            raise DataInvariantError("candidate references must be objects")
        references = [VectorReference.from_dict(ref) for ref in raw["references"]]
        queries = {ref.vector_id: ref for ref in references}
        if len(queries) != len(references) or any(
            ref.dataset_path != episode.source_ref.dataset_uri
            or str(ref.episode_index) != episode.source_ref.episode_key
            or ref.algorithm_id != references[0].algorithm_id
            for ref in references
        ):
            raise DataInvariantError("candidate query identity differs from its Episode")
        for scope, matches in raw["observations"].items():
            if not isinstance(matches, list):
                raise DataInvariantError("candidate observations must be arrays")
            seen: set[tuple[str, str]] = set()
            for hit in matches:
                if not isinstance(hit, dict) or set(hit) != {
                    "dataset_path",
                    "episode_index",
                    "similarity",
                    "query_feature_key",
                    "feature_key",
                    "vector_id",
                    "_query_vector_id",
                    "_video_uri",
                    "_candidate_source_order",
                }:
                    raise DataInvariantError("candidate match has invalid fields")
                query = queries.get(hit["_query_vector_id"])
                if query is None:
                    raise DataInvariantError("candidate match refers to an unknown query")
                candidate = VectorReference(
                    vector_id=hit["vector_id"],
                    video_uri=hit["_video_uri"],
                    algorithm_id=query.algorithm_id,
                    dataset_path=hit["dataset_path"],
                    episode_index=hit["episode_index"],
                    feature_key=hit["feature_key"],
                )
                key = (query.vector_id, candidate.vector_id)
                similarity = hit["similarity"]
                if (
                    key in seen
                    or type(similarity) not in (int, float)
                    or not math.isfinite(similarity)
                    or not -1.00001 <= similarity <= 1.00001
                    or hit["query_feature_key"] != query.feature_key
                    or candidate.feature_key != query.feature_key
                    or (candidate.dataset_path == query.dataset_path) != (scope == "dataset")
                    or (
                        scope == "dataset"
                        and (
                            candidate.episode_index == query.episode_index
                            or type(hit["_candidate_source_order"]) is not int
                            or not 0 <= hit["_candidate_source_order"] < raw["source_order"]
                        )
                    )
                    or (scope == "global" and hit["_candidate_source_order"] is not None)
                ):
                    raise DataInvariantError("candidate match identity or scope is invalid")
                seen.add(key)
            if sorted(matches, key=_match_order) != matches:
                raise DataInvariantError("candidate matches are not in stable score order")
        maxima = raw["max_similarity"]
        if not isinstance(maxima, dict) or set(maxima) != {"dataset", "global"}:
            raise DataInvariantError("candidate maxima must name both scopes")
        for scope, value in maxima.items():
            if value is None and raw["observations"][scope]:
                raise DataInvariantError("nonempty candidates require a maximum")
            if value is not None and (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not -1.00001 <= value <= 1.00001
                or any(hit["similarity"] > value for hit in raw["observations"][scope])
            ):
                raise DataInvariantError("candidate maximum similarity is invalid")
        return references, raw["observations"], raw["complete"], maxima

    def process_episode(self, episode: Episode) -> None:
        if self._configuration is None or self._assembler is None:
            raise ConfigurationError("verification requires bound pipeline candidates")
        references, observations, complete, maxima = self._candidate_input(episode)
        robot = _robot_semantics(episode) if self._policy.enabled else None
        nodes: dict[str, dict[str, Any]] = {}
        queries = {ref.vector_id: ref for ref in references}
        for scope in ("dataset", "global"):
            threshold = self._assembler.thresholds[scope]
            enabled = scope in self._assembler.enabled_scopes
            ordered = observations[scope]
            qualified = [
                hit for hit in ordered if threshold is None or hit["similarity"] >= threshold
            ]
            for hit in qualified:
                hit["verification"] = "skipped"
            representative = None
            verification = "disabled"
            if enabled and threshold is not None:
                if self._policy.enabled:
                    verification = "exhausted" if qualified else "no_candidates"
                    for hit in qualified:
                        if (
                            robot is None
                            and self._policy.upper_threshold is not None
                            and hit["similarity"] >= self._policy.upper_threshold
                        ):
                            representative, verification = hit, "above_upper"
                            break
                        query = queries[hit["_query_vector_id"]]
                        candidate = VectorReference(
                            hit["vector_id"],
                            hit["_video_uri"],
                            query.algorithm_id,
                            hit["dataset_path"],
                            hit["episode_index"],
                            hit["feature_key"],
                        )
                        if self._verifier is None:
                            if self._source_stores_factory is None:
                                raise ConfigurationError(
                                    "verification requires a source stores factory"
                                )
                            self._verifier = _EmbeddingSequenceVerifier(
                                self._policy.to_dict(),
                                self._configuration["model_parameters"],
                                self._source_stores_factory,
                            )
                        try:
                            if robot is None:
                                result = self._verifier(query, candidate)
                            else:
                                result, evidence = self._verifier.verify_robot(
                                    query, candidate, robot
                                )
                                hit["action_evidence"] = evidence
                        except Exception as error:
                            from recipe.common.storage.errors import RetryableStorageError
                            from recipe.govern.stages.operators.video_embedding import (
                                _EmbeddingRequestError,
                                _temporary_transport_failure,
                            )

                            if not (
                                isinstance(error, (RetryableStorageError, _SpatialUnavailable))
                                or (isinstance(error, _EmbeddingRequestError) and error.temporary)
                                or _temporary_transport_failure(error)
                            ):
                                raise
                            logging.getLogger(__name__).warning(
                                "dedup verification transient failure: %s", type(error).__name__
                            )
                            hit["verification"] = verification = "error"
                            break
                        if result not in {"confirmed", "rejected"}:
                            raise DataInvariantError("invalid verification result")
                        hit["verification"] = result
                        if result == "confirmed":
                            representative, verification = hit, "confirmed"
                            break
                elif qualified:
                    representative = qualified[0]
            finished = complete[scope]
            if not enabled:
                decision, reason = "undetermined", "not_enabled"
            elif verification == "error":
                decision, reason = "undetermined", "verification_error"
            elif not finished and representative is None:
                decision, reason = "undetermined", "retrieval_incomplete"
            elif threshold is None:
                decision, reason = "report_only", "report_only"
            elif representative is not None:
                decision, reason = (
                    "drop",
                    (
                        "similar_to_retained_episode"
                        if scope == "dataset"
                        else "similar_to_global_reference"
                    ),
                )
            else:
                decision, reason = "keep", "unique"
            by_episode: dict[tuple[str, int], dict[str, Any]] = {}
            for hit in qualified:
                by_episode.setdefault((hit["dataset_path"], hit["episode_index"]), hit)
            if representative is not None:
                by_episode[(representative["dataset_path"], representative["episode_index"])] = (
                    representative
                )
            merged = sorted(by_episode.values(), key=_match_order)
            limit = (
                (self._assembler.global_evidence_top_k or self._assembler.top_k)
                if scope == "global"
                else self._assembler.top_k
            )
            published = merged[:limit]
            if representative is not None and representative not in published:
                published[-1:] = [representative]
            for hit in ordered:
                hit.pop("_query_vector_id")
                hit.pop("_video_uri")
                hit.pop("_candidate_source_order")
            nodes[scope] = {
                "similarity_threshold": threshold,
                "max_similarity": maxima[scope],
                "retrieval_complete": finished,
                "decision": decision,
                "reason_code": reason,
                "matches": published,
                "verification": verification,
                "representative": representative,
                "match_limit": limit,
                "matches_truncated": len(merged) > limit,
            }
        nodes["global"]["scope_ref"] = {
            "mode": "live",
            "dataset_relation": "other_datasets",
            "excluded_dataset_path": references[0].dataset_path,
            "includes_current_batch": True,
            "query_filter": self._assembler.query_filter,
        }
        outputs = self._assembler._outputs(nodes, references)
        selected = getattr(self, "_selected_governance_outputs", None)
        for name, value in outputs.attributes:
            if selected is None or ("attributes", name) in selected:
                episode.record_attribute(name, value, stage_name=self.name)
        for name, score in outputs.scores:
            if selected is None or ("scores", name) in selected:
                episode.record_score(name, score, stage_name=self.name)
        store_operator_result(
            episode, self.name, json.loads(cast(str, dict(outputs.attributes)["dedup_result_json"]))
        )


def _robot_semantics(episode: Episode) -> Mapping[str, Any] | None:
    """Unknown or egocentric inputs keep the original video verifier."""
    from recipe.govern.stages.operators._dataset_semantics import dataset_semantics

    meta = episode.metadata.get("dataset_operator_results") or {}
    report = meta.get("dataset_format_validation") or {}
    schema = dataset_semantics(episode) or {}
    if report.get("is_ego") or episode.metadata.get("is_ego") or schema.get("mano"):
        return None
    if report.get("is_simulation") or episode.metadata.get("is_simulation"):
        return schema
    # Human hand/wrist observations alone do not establish a robot source.
    for kind in ("arm_joint", "gripper", "ee_pose"):
        groups = schema.get(kind) or []
        if isinstance(groups, Mapping):
            groups = [groups]
        if any(isinstance(group, Mapping) and group.get("action") for group in groups):
            return schema
    if any(
        str(k).startswith(("actions.", "action.")) and "joint" in str(k).lower()
        for k in (episode.metadata.get("field_metadata") or {})
    ):
        return schema
    return None


@dataclass(frozen=True)
class _ActionLayout:
    dataset: str
    fps: float
    fields: tuple[tuple[str, int, int], ...]
    signature: str | None
    info: Any

    @property
    def columns(self) -> list[str]:
        return list(dict.fromkeys(name for name, _, _ in self.fields))


def _action_layout(
    dataset: str, raw: Mapping[str, Any], schema: Mapping[str, Any]
) -> _ActionLayout:
    from recipe.govern.stages.lerobot_format import LeRobotV21Format
    from recipe.govern.stages.semantic_mapping import flat_indices

    info = LeRobotV21Format(".")._parse_info(raw)
    if not info.fps or not math.isfinite(info.fps) or schema.get("mano"):
        raise ValueError("unusable action time base")
    fields: list[tuple[str, int, int]] = []
    identity = []
    for kind in ("arm_joint", "gripper", "hands"):
        groups = schema.get(kind) or []
        if isinstance(groups, Mapping):
            groups = [groups]
        for group in sorted(groups, key=lambda g: str(g.get("side"))):
            before = len(fields)
            for block in group.get("action", []):
                for entry in block["data"]:
                    name = entry["col_name"]
                    # Semantic groups may also contain observations or motor current.
                    if name.startswith(("observation.", "observations.")):
                        continue
                    feature = info.features[name]
                    shape = feature["shape"]
                    if len(shape) != 1 or type(shape[0]) is not int or not 0 < shape[0] <= 128:
                        raise ValueError("invalid action feature shape")
                    index = entry["col_arr_idx"]
                    if type(index) is int:
                        index = [index, index + 1]
                    elif len(index) == 1 and isinstance(index[0], list):
                        index = index[0]
                    indices = flat_indices({"shape": shape, "col_arr_idx": index})
                    fields.extend((name, j, shape[0]) for j in indices)
                    identity.append((kind, group.get("side"), name, indices, feature))
            if len(fields) == before:
                raise ValueError("incomplete action group")
        if kind == "arm_joint" and not fields:
            raise ValueError("missing joint actions")
    if len(fields) > 128 or len(set(fields)) != len(fields):
        raise ValueError("ambiguous action dimensions")
    # Never infer cross-dataset physical conventions from matching column widths.
    conventions = [
        raw.get(k) for k in ("robot_type", "action_unit", "control_mode", "reference_frame")
    ]
    signature = None
    if all(
        isinstance(v, str) and v.strip().lower() not in ("", "unknown") for v in conventions
    ) and all(x[-1].get("names") for x in identity):
        signature = _json([conventions, identity, info.fps])
    return _ActionLayout(dataset, info.fps, tuple(fields), signature, info)


def _action_bytes(sources: Any, dataset: str, relative: str, limit: int) -> bytes:
    from recipe.common.storage import StorageRole, join_uri

    uri = join_uri(dataset, relative)
    _, src = sources.select_for_uri(uri)
    location = src.parse_location(uri, role=StorageRole.ARTIFACT)
    with src.open_reader(location) as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("action input exceeds verification budget")
    return bytes(raw)


def _action_matrix(sources: Any, layout: _ActionLayout, reference: VectorReference) -> Any:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.common.storage import join_uri
    from recipe.govern.stages.lerobot_format import LeRobotV21Format

    fmt = LeRobotV21Format(".")
    idx = reference.episode_index
    video = fmt.episode_video_path(reference.feature_key, idx, info=layout.info)
    if join_uri(layout.dataset, video.as_posix()) != reference.video_uri:
        raise ValueError("action and video identities differ")
    path = fmt.episode_data_path(idx, info=layout.info).as_posix()
    if not path.endswith(".parquet"):
        raise ValueError("unsupported action format")
    raw = _action_bytes(sources, layout.dataset, path, 32 * 1024**2)
    with pq.ParquetFile(pa.BufferReader(raw)) as parquet:
        rows = parquet.metadata.num_rows
        if not 2 <= rows <= 120000 or rows * len(layout.fields) > 2**21:
            raise ValueError("unsupported trajectory size")
        if (
            sum(
                parquet.metadata.row_group(j).total_byte_size for j in range(parquet.num_row_groups)
            )
            > 128 * 1024**2
        ):
            raise ValueError("oversized episode")
        table = parquet.read(
            columns=[*layout.columns, "timestamp", "episode_index"], use_threads=False
        )
    if table.num_rows != rows or not np.all(table["episode_index"].to_numpy() == idx):
        raise ValueError("unbound action rows")
    times = table["timestamp"].to_numpy().astype(float)
    # Require a regular, complete clock. Do not bridge gaps or resample.
    if not np.isfinite(times).all() or not np.allclose(
        np.diff(times) * layout.fps, 1, rtol=0, atol=0.01
    ):
        raise ValueError("irregular action timestamps")
    arrays = {}
    for name, _, width in layout.fields:
        if name in arrays:
            continue
        values = table[name].combine_chunks()
        if values.null_count:
            raise ValueError("missing action values")
        if pa.types.is_list(values.type) or pa.types.is_large_list(values.type):
            if not np.all(values.value_lengths().to_numpy() == width):
                raise ValueError("inconsistent action shape")
            values = values.flatten()
        elif pa.types.is_fixed_size_list(values.type):
            values = values.flatten()
        if (
            values.null_count
            or not pa.types.is_floating(values.type)
            or len(values) != width * rows
        ):
            raise ValueError("unsupported action values")
        arrays[name] = values.to_numpy().reshape(rows, width)
    result = np.column_stack([arrays[name][:, j] for name, j, _ in layout.fields])
    if not np.isfinite(result).all():
        raise ValueError("non-finite action values")
    result[result == 0] = 0  # canonicalize signed zero for exact byte comparisons
    return result


def _compare_actions(a: Any, b: Any, fps: float, policy: Mapping[str, Any]) -> dict[str, Any]:
    """Exact, constant-offset matching only. Ambiguous evidence goes to video."""
    import numpy as np

    if a.dtype != b.dtype or a.shape[1:] != b.shape[1:]:
        return {"match": "fallback", "reason": "layout"}
    duration = match_seconds_for_pair(
        len(a) / fps,
        len(b) / fps,
        robot=True,
        min_match_seconds=policy.get("min_match_seconds"),
        min_match_fraction=policy.get("min_match_fraction"),
    )
    n = max(2, math.ceil(duration * fps - 1e-7))
    if n > min(len(a), len(b)):
        return {"match": "fallback", "reason": "short"}
    if np.array_equal(a, b):
        return {"match": "whole", "duration": len(a) / fps, "offset": 0.0}
    # Every n-frame copy contains a complete aligned block of floor(n/2)
    # frames. Search blocks in the other byte stream, then extend both ends.
    stride = a.dtype.itemsize * a.shape[1]
    block = max(1, n // 2)
    left, right = a.tobytes(), b.tobytes()
    # Cap repeated byte searches (including highly repetitive recordings).
    # This is a work limit, never a reason to reject a candidate.
    budget = 128 * 1024**2
    near = False
    for start in range(0, len(a) - block + 1, block):
        budget -= len(right)
        if budget < 0:
            return {"match": "fallback", "reason": "work_limit"}
        needle = left[start * stride : (start + block) * stride]
        pos = right.find(needle)
        while pos != -1:
            if pos % stride == 0:
                other = pos // stride
                lo, hi = 0, block
                while (
                    hi - lo < n
                    and start + lo > 0
                    and other + lo > 0
                    and np.array_equal(a[start + lo - 1], b[other + lo - 1])
                ):
                    lo -= 1
                while (
                    hi - lo < n
                    and start + hi < len(a)
                    and other + hi < len(b)
                    and np.array_equal(a[start + hi], b[other + hi])
                ):
                    hi += 1
                if hi - lo >= n:
                    return {
                        "match": "segment",
                        "duration": (hi - lo) / fps,
                        "offset": (other - start) / fps,
                        "start": (start + lo) / fps,
                    }
            budget -= len(needle)
            if budget < 0:
                return {"match": "fallback", "reason": "work_limit"}
            pos = right.find(needle, pos + 1)
        # A near anchor may be a numeric re-export. It can never confirm a copy.
        if not near and np.any(np.all(np.isclose(b, a[start], rtol=1e-5, atol=1e-6), axis=1)):
            near = True
    return {
        "match": "fallback" if near else "different",
        "reason": "near_anchor" if near else "no_common_anchor",
    }


class _ActionVerifier:
    """Keep just the current Episode's query in memory, shared across both scopes."""

    def __init__(self, sources: Any, policy: Mapping[str, Any]) -> None:
        self.sources = sources
        self.policy = policy
        self.query: VectorReference | None = None
        self.layout: _ActionLayout | None = None
        self.matrix: Any = None

    def compare(
        self, query: VectorReference, candidate: VectorReference, schema: Mapping[str, Any]
    ) -> dict[str, Any]:
        def metadata(dataset: str, name: str) -> Any:
            return json.loads(
                _action_bytes(self.sources, dataset, "meta/" + name + ".json", 2 * 1024**2)
            )

        try:
            if self.query != query:
                self.layout = _action_layout(
                    query.dataset_path, metadata(query.dataset_path, "info"), schema
                )
                self.query = query
                self.matrix = None
            layout = self.layout
            assert layout is not None
            other = layout
            if query.dataset_path != candidate.dataset_path:
                if layout.signature is None:
                    return {"match": "fallback", "reason": "unknown_conventions"}
                ds = candidate.dataset_path
                other = _action_layout(ds, metadata(ds, "info"), metadata(ds, "schema"))
                if other.signature != layout.signature:
                    return {"match": "fallback", "reason": "incompatible"}
            if self.matrix is None:
                self.matrix = _action_matrix(self.sources, layout, query)
            partner = _action_matrix(self.sources, other, candidate)
            return _compare_actions(self.matrix, partner, layout.fps, self.policy)
        except (
            FileNotFoundError,
            PermissionError,
            ImportError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            DataInvariantError,
        ) as error:
            return {"match": "fallback", "reason": type(error).__name__}


class _SpatialUnavailable(Exception):
    """A required spatial check could not be completed safely."""


ROWS, COLS = 12, 16
# A single noisy tile is insufficient evidence of a spatial conflict.
TILE_DIFF = 0.18
TOP5_DIFF = 0.20
MIN_TILES = 4
MIN_CONNECTED = 3
BINS = 5


@dataclass(frozen=True)
class SpatialEvidence:
    top5_diff: float
    diff_tiles: int
    largest_component: int

    @property
    def conflict(self) -> bool:
        return (
            self.top5_diff >= TOP5_DIFF
            and self.diff_tiles >= MIN_TILES
            and self.largest_component >= MIN_CONNECTED
        )


def _tiles(channel: Any) -> Any:
    h, w = channel.shape
    return (
        channel.reshape(ROWS, h // ROWS, COLS, w // COLS)
        .transpose(0, 2, 1, 3)
        .reshape(ROWS * COLS, -1)
    )


def _hist(values: Any, weights: Any, bins: int) -> Any:
    """Soft assignment avoids flips at quantization boundaries."""
    import numpy as np

    base = values.astype(np.int32)
    delta = values - base
    start = np.arange(len(values))[:, None] * bins

    def counts(idx: Any, mass: Any) -> Any:
        return np.bincount(
            (start + idx % bins).ravel(), weights=mass.ravel(), minlength=len(values) * bins
        ).reshape(-1, bins)

    return counts(base, weights * (1 - delta)) + counts(base + 1, weights * delta)


@dataclass(frozen=True)
class _Features:
    color: Any
    edges: Any
    mean: Any
    centered: Any
    variance: Any


def _features(rgb: Any, shape: tuple[int, int]) -> _Features:
    import cv2
    import numpy as np

    w, h = shape
    smooth = cv2.GaussianBlur(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), (3, 3), 0.8)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[:, :, 0]
    color = np.concatenate([_hist(_tiles(c) * (15 / 255), 1.0, 16) for c in cv2.split(lab)], axis=1)
    color /= color.sum(axis=1, keepdims=True)
    dx, dy = (cv2.Sobel(light, cv2.CV_32F, i, 1 - i, ksize=3) for i in (0, 1))
    mag, angle = cv2.cartToPolar(dx, dy)
    edges = _hist(_tiles(angle) * (8 / np.pi), _tiles(mag), 8)
    # Give flat tiles a baseline mass so noise has little directional evidence.
    edges += w * h / (ROWS * COLS)
    edges /= edges.sum(axis=1, keepdims=True)
    y = _tiles(light)
    mean = y.mean(axis=1)
    centered = y - mean[:, None]
    return _Features(color, edges, mean, centered, (centered**2).mean(axis=1))


def _compare(a: _Features, b: _Features) -> SpatialEvidence:
    import cv2
    import numpy as np

    color = np.abs(a.color - b.color).sum(axis=1) * 0.5
    edges = np.abs(a.edges - b.edges).sum(axis=1) * 0.5
    lum = (2 * a.mean * b.mean + 2.55**2) / (a.mean**2 + b.mean**2 + 2.55**2)
    structure = (2 * (a.centered * b.centered).mean(axis=1) + 7.65**2) / (
        a.variance + b.variance + 7.65**2
    )
    diff = 0.30 * color + 0.30 * edges + 0.40 * (1 - np.clip(lum * structure, 0, 1))
    mask = (diff >= TILE_DIFF).reshape(ROWS, COLS).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return SpatialEvidence(
        float(np.partition(diff, -5)[-5:].mean()),
        int(mask.sum()),
        int(stats[1:, cv2.CC_STAT_AREA].max(initial=0)),
    )


def _shape(a: Any, b: Any, n: int) -> tuple[int, int]:
    import numpy as np

    for rgb in (a, b):
        if (
            rgb.ndim != 4
            or rgb.dtype != np.uint8
            or rgb.shape[0] != n
            or rgb.shape[3] != 3
            or min(rgb.shape[1:3]) < 1
            or not n
        ):
            raise ValueError("expected one uint8 RGB image per timestamp")
    ratio = a.shape[2] / a.shape[1]
    if abs(ratio * b.shape[1] / b.shape[2] - 1) > 0.02:
        raise ValueError("incompatible frame aspect ratios")
    return max(COLS, round(320 * min(1, ratio) / COLS) * COLS), max(
        ROWS, round(320 * min(1, 1 / ratio) / ROWS) * ROWS
    )


def spatial_series(frames_a: Any, frames_b: Any) -> list[SpatialEvidence]:
    """Spatial diagnostics only. These measurements cannot establish a copy alone."""
    shape = _shape(frames_a, frames_b, len(frames_a))
    return [
        _compare(_features(a, shape), _features(b, shape))
        for a, b in zip(frames_a, frames_b, strict=True)
    ]


def summarize_spatial_conflicts(times: Any, series: list[SpatialEvidence]) -> dict[str, Any]:
    """Measure conflict persistence on one aligned clock without deciding duplication."""
    import numpy as np

    t = np.asarray(times, dtype=float)
    if (
        len(series) < 2
        or t.shape != (len(series),)
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("expected increasing PTS for spatial evidence")
    bins = np.minimum(((t - t[0]) / (t[-1] - t[0]) * BINS).astype(int), BINS - 1)
    flag = np.array([e.conflict for e in series])
    hits = np.bincount(bins[flag], minlength=BINS)
    return dict(
        frames=len(series),
        conflict_ratio=float(flag.mean()),
        by_bin=hits.tolist(),
        mean_top5=float(np.mean([e.top5_diff for e in series])),
        mean_diff_area=float(np.mean([e.diff_tiles for e in series]) / (ROWS * COLS)),
        max_connected=max(e.largest_component for e in series),
    )


def _aligned_spatial_diagnostics(
    path_a: Path, path_b: Path, times_a: Sequence[float], times_b: Sequence[float]
) -> dict[str, Any]:
    """Stream the confirmed frames from local media in PTS order with bounded RGB memory."""
    from collections.abc import Generator
    from contextlib import closing

    import av
    import cv2

    def frames(path: Path, times: Sequence[float]) -> Generator[Any, None, None]:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "NONE"
            origin = float((stream.start_time or 0) * stream.time_base)
            container.seek(
                int((times[0] + origin) / stream.time_base), stream=stream, backward=True
            )
            decoded = container.decode(video=0)
            for target in times:
                for frame in decoded:
                    if frame.time is None or frame.time - origin < target - 1e-6:
                        continue
                    if abs(frame.time - origin - target) > 1e-6:
                        raise ValueError("spatial evidence timestamp changed")
                    rgb = frame.to_ndarray(format="rgb24")
                    h, w = rgb.shape[:2]
                    size = (max(1, round(w * 320 / max(w, h))), max(1, round(h * 320 / max(w, h))))
                    yield cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                    break
                else:
                    raise ValueError("spatial evidence frame unavailable")

    with closing(frames(path_a, times_a)) as left, closing(frames(path_b, times_b)) as right:
        series = [spatial_series(a[None], b[None])[0] for a, b in zip(left, right, strict=True)]
    return summarize_spatial_conflicts(times_a, series)


class _VerificationSearchConfig:
    """Private numeric view of the public Deployment policy."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.fixed_speed = config.get("fixed_speed", False)
        self.coarse_threshold = config["coarse_similarity_threshold"]
        self.frame_threshold = config["frame_similarity_threshold"]
        self.min_seconds = config["min_match_seconds"]
        self.min_ratio = config["min_frame_ratio"]
        self.search_fps = config["search_fps"]
        self.search_partner_fps = config["search_partner_fps"]
        self.verification_fps = config["verification_fps"]
        self.clock_tolerance = config["max_alignment_error_seconds"]
        self.max_seed_clocks = config["max_seed_clocks"]
        self.max_holdouts = config["max_holdouts"]
        self.max_window = config["window_seconds"]
        self.max_piecewise_holdouts = config["max_piecewise_holdouts"]


def _verification_local_path(values: Any, config: Any) -> Any:
    import numpy as np

    values = np.asarray(values)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise DataInvariantError("verification needs a finite similarity matrix")
    background = np.maximum(np.median(values, axis=1)[:, None], np.median(values, axis=0)[None, :])
    reward = np.where(
        values >= config["coarse_similarity_threshold"],
        values - config["coarse_similarity_threshold"] + np.maximum(values - background, 0),
        -0.1,
    )
    n, m = values.shape
    scores = np.zeros((n + 1, m + 1))
    back = np.zeros((n + 1, m + 1), dtype=np.uint8)
    for diagonal in range(2, n + m + 1):
        rows = np.arange(max(1, diagonal - m), min(n, diagonal - 1) + 1)
        cols = diagonal - rows
        choices = np.stack(
            [
                scores[rows - 1, cols - 1],
                np.where(
                    rows > 1,
                    scores[np.maximum(rows - 2, 0), cols - 1] - config["gap_penalty"],
                    -np.inf,
                ),
                np.where(
                    cols > 1,
                    scores[rows - 1, np.maximum(cols - 2, 0)] - config["gap_penalty"],
                    -np.inf,
                ),
            ]
        )
        moves = choices.argmax(axis=0)
        gain = reward[rows - 1, cols - 1] + choices[moves, np.arange(len(rows))]
        positive = gain > 0
        scores[rows[positive], cols[positive]] = gain[positive]
        back[rows[positive], cols[positive]] = moves[positive] + 1
    i, j = np.unravel_index(int(scores.argmax()), scores.shape)
    best = float(scores[i, j])
    path = []
    while i and j and back[i, j]:
        path.append((i - 1, j - 1))
        move = back[i, j]
        i, j = (i - (2 if move == 2 else 1), j - (2 if move == 3 else 1))
    return (np.asarray(path[::-1], dtype=int).reshape(-1, 2), best)


def _verification_fit(path: Any, score: Any, a: Any, b: Any, ia: Any, ib: Any, config: Any) -> Any:
    import numpy as np

    if len(path) < 3:
        return None
    ta, tb = (a["times"][ia[path[:, 0]]], b["times"][ib[path[:, 1]]])
    if min(ta[-1] - ta[0], tb[-1] - tb[0]) + 1e-09 < config["min_match_seconds"]:
        return None
    if config.get("fixed_speed"):
        speed, offset = 1.0, float(np.median(tb - ta))
    else:
        speed, offset = np.linalg.lstsq(np.column_stack([ta, np.ones(len(ta))]), tb, rcond=None)[0]
    error = float(np.max(np.abs(tb - speed * ta - offset)))
    if not 0.5 <= speed <= 2 or error > config["max_alignment_error_seconds"]:
        return None
    return dict(
        speed=float(speed),
        offset=float(offset),
        score=score,
        start=float(ta[0]),
        end=float(ta[-1]),
        fit_error=error,
        path_frames=len(path),
    )


def _verification_proposals(a: Any, b: Any, config: Any) -> Any:
    import numpy as np

    found = []
    for start, end in a["ranges"]:
        ia = np.flatnonzero((a["times"] >= start) & (a["times"] < end))
        for st, en in b["ranges"]:
            ib = np.flatnonzero((b["times"] >= st) & (b["times"] < en))
            if min(len(ia), len(ib)) < 3:
                continue
            values = a["vectors"][ia] @ b["vectors"][ib].T
            matrix = values.copy()
            attempts = config["max_candidates"]
            for _ in range(attempts):
                path, score = _verification_local_path(matrix, config)
                if not len(path):
                    break
                fit = _verification_fit(path, score, a, b, ia, ib, config)
                if fit is not None:
                    found.append(fit)
                matrix[path[:, 0], path[:, 1]] = -1
    found.sort(key=lambda p: (-p["score"], p["start"], p["offset"]))
    distinct: list[dict[str, Any]] = []
    for p in found:
        duplicate = False
        for q in distinct:
            lo, hi = (max(p["start"], q["start"]), min(p["end"], q["end"]))
            if hi >= lo and all(
                abs((p["speed"] - q["speed"]) * t + p["offset"] - q["offset"])
                <= config["max_alignment_error_seconds"]
                for t in [lo, hi]
            ):
                duplicate = True
                break
        if not duplicate:
            distinct.append(p)
    found = distinct
    return found[: config["max_candidates"]]


def _verification_pair_proposals(a: Any, b: Any, config: Any) -> Any:
    out = [dict(p, direction="a_to_b") for p in _verification_proposals(a, b, config)]
    reverse = _verification_proposals(b, a, config)
    for p in reverse:
        out.append(
            dict(
                p,
                speed=1 / p["speed"],
                offset=-p["offset"] / p["speed"],
                start=p["speed"] * p["start"] + p["offset"],
                end=p["speed"] * p["end"] + p["offset"],
                direction="b_to_a",
            )
        )
    return sorted(out, key=lambda p: (-p["score"], p["start"], p["offset"], p["direction"]))


def _verification_coverage(targets: Any, step: Any, bounds: Any) -> Any:
    if not len(targets):
        return 0.0
    edges = sorted((max(bounds[0], t - step / 2), min(bounds[1], t + step / 2)) for t in targets)
    longest = 0.0
    left, right = edges[0]
    for lo, hi in edges[1:]:
        if lo <= right + 1e-07:
            right = max(right, hi)
        else:
            longest = max(longest, right - left)
            left, right = (lo, hi)
    return max(longest, right - left)


def _verification_initial_decision(a: Any, b: Any, p: Any, config: Any) -> Any:
    import numpy as np

    ta, tb = (a["times"], b["times"])
    if len(ta) < 3 or len(ta) != len(tb):
        return dict(confirmed=False, reason="insufficient_independent_frames", pairs=len(ta))
    if np.any(np.diff(ta) <= 0) or np.any(np.diff(tb) <= 0):
        return dict(confirmed=False, reason="nonmonotone_actual_pts", pairs=len(ta))
    speed, offset = (p["speed"], p["offset"])
    error = float(np.max(np.abs(tb - speed * ta - offset)))
    if error > config["max_alignment_error_seconds"]:
        return dict(confirmed=False, reason="clock_error", clock_error=error, pairs=len(ta))
    step = 1 / config["verification_fps"]
    ca = _verification_coverage(a["requested"], step, (p["start"], p["end"]))
    cb = _verification_coverage(
        b["requested"], step * speed, (p["start"] * speed + offset, p["end"] * speed + offset)
    )
    duration = min(ca, cb)
    if duration + 1e-07 < config["min_match_seconds"]:
        return dict(confirmed=False, reason="coverage_too_short", coverage=duration, pairs=len(ta))
    matrix = a["vectors"] @ b["vectors"].T
    aligned = np.diag(matrix)
    absolute = aligned >= config["frame_similarity_threshold"]
    passed = absolute
    thirds = [float(x.mean()) for x in np.array_split(passed, 3)]
    confirmed = all(x >= config["min_frame_ratio"] for x in thirds)
    return dict(
        confirmed=confirmed,
        reason="confirmed" if confirmed else "frame_sequence_failed",
        pairs=len(ta),
        coverage=duration,
        clock_error=error,
        thirds=thirds,
        absolute_pass_ratio=float(absolute.mean()),
        aligned_quantiles=np.quantile(aligned, [0, 0.1, 0.5, 0.9, 1]).tolist(),
    )


def _verification_holdout_key(proposal: Any) -> Any:
    """A nearby failed clock cannot substitute for a different decoded frame pair."""
    return tuple(round(float(proposal[k]), 9) for k in ["speed", "offset", "start", "end"]) + (
        tuple(round(float(v), 9) for v in proposal.get("knots_a", [])),
        tuple(round(float(v), 9) for v in proposal.get("knots_b", [])),
    )


def _verification_project_clock(times: Any, proposal: Any) -> Any:
    import numpy as np

    times = np.asarray(times, dtype=float)
    if "knots_a" in proposal:
        return np.interp(times, proposal["knots_a"], proposal["knots_b"])
    return times * proposal["speed"] + proposal["offset"]


def _verification_distinct_clocks(proposals: Any, tolerance: Any = 0.15, limit: Any = 6) -> Any:
    """Keep separate intervals; an equal clock does not subsume a disjoint clip."""
    output: list[Any] = []
    for p in sorted(proposals, key=lambda x: (-x["score"], x["start"], x["offset"])):
        duplicate = False
        for q in output:
            lo, hi = (max(p["start"], q["start"]), min(p["end"], q["end"]))
            common = max(0.0, hi - lo)
            overlap = common / max(p["end"] - p["start"] + q["end"] - q["start"] - common, 1e-09)
            if overlap >= 0.8 and all(
                abs((p["speed"] - q["speed"]) * t + p["offset"] - q["offset"]) <= tolerance
                for t in [lo, hi]
            ):
                duplicate = True
                break
        if not duplicate:
            output.append(p)
        if len(output) == limit:
            break
    return output


def _verification_consensus_clocks(a: Any, b: Any, config: Any) -> Any:
    """Hough seeds plus robust inlier fits instead of one all-or-nothing DP fit."""
    import numpy as np

    found = []
    for start, end in a["ranges"]:
        ia = np.flatnonzero((a["times"] >= start) & (a["times"] < end))
        for low, high in b["ranges"]:
            ib = np.flatnonzero((b["times"] >= low) & (b["times"] < high))
            if min(len(ia), len(ib)) < 4:
                continue
            values = a["vectors"][ia] @ b["vectors"][ib].T
            top_row = np.argsort(values, axis=1)[:, -3:]
            allowed = np.zeros_like(values, dtype=bool)
            np.put_along_axis(allowed, top_row, True, axis=1)
            rows, cols = np.where(allowed & (values >= config.coarse_threshold))
            if len(rows) < 4:
                continue
            ta, tb = (a["times"][ia[rows]], b["times"][ib[cols]])
            weights = values[rows, cols] - config.coarse_threshold + 0.005
            pivot = float((start + end) / 2)
            seeds = []
            for speed in [1.0] if config.fixed_speed else np.arange(0.5, 2.001, 0.025):
                bins = np.rint((tb - speed * (ta - pivot)) / 0.25).astype(int)
                unique, inverse = np.unique(bins, return_inverse=True)
                votes = np.bincount(inverse, weights=weights)
                for k in np.argsort(votes)[-2:]:
                    seeds.append((float(votes[k]), float(speed), unique[k] * 0.25 - speed * pivot))
            for _, speed, offset in sorted(seeds, reverse=True)[:24]:
                selected = np.empty(0, dtype=int)
                for _ in range(3):
                    residual = np.abs(tb - speed * ta - offset)
                    near = np.flatnonzero(residual <= config.clock_tolerance + 0.1)
                    selected_list = []
                    last_b = -np.inf
                    for row in sorted(set(rows[near])):
                        choices = near[rows[near] == row]
                        choices = choices[tb[choices] > last_b]
                        if not len(choices):
                            continue
                        best = choices[np.argmax(weights[choices] - 0.01 * residual[choices])]
                        selected_list.append(int(best))
                        last_b = tb[best]
                    selected = np.asarray(selected_list, dtype=int)
                    if len(selected) < 4:
                        break
                    t, u = (ta[selected], tb[selected])
                    if config.fixed_speed:
                        offset = float(np.median(u - t))
                        continue
                    scale = np.sqrt(weights[selected])
                    design = np.column_stack([t - pivot, np.ones(len(t))])
                    speed, shifted = np.linalg.lstsq(
                        design * scale[:, None], u * scale, rcond=None
                    )[0]
                    offset = shifted - speed * pivot
                if len(selected) < 4 or not 0.5 <= speed <= 2:
                    continue
                residual = np.abs(tb[selected] - speed * ta[selected] - offset)
                selected = selected[residual <= config.clock_tolerance]
                if len(selected) < 4:
                    continue
                t, u = (ta[selected], tb[selected])
                left, right = (float(t[0]), float(t[-1]))
                duration = min(right - left, float(u[-1] - u[0]))
                if duration + 1e-07 < config.min_seconds:
                    continue
                found.append(
                    dict(
                        speed=float(speed),
                        offset=float(offset),
                        start=left,
                        end=right,
                        score=float(weights[selected].sum()),
                        fit_error=float(np.max(np.abs(u - speed * t - offset))),
                        anchors=len(selected),
                        origin="robust_coarse",
                    )
                )
    return _verification_distinct_clocks(found, limit=config.max_seed_clocks)


def _verification_local_interval(
    times: Any, partner: Any, similarities: Any, config: Any, prefer_mean: Any = False
) -> Any:
    """Choose a search interval; a disjoint fresh holdout is still mandatory."""
    import numpy as np

    left, right = np.triu_indices(len(times), k=5)
    span_a, span_b = (times[right] - times[left], partner[right] - partner[left])
    span = np.minimum(span_a, span_b)
    eligible = (span + 1e-07 >= config.min_seconds) & (
        np.maximum(span_a, span_b) <= config.max_window
    )
    left, right, span = (left[eligible], right[eligible], span[eligible])
    if not len(left):
        return None
    count = right - left + 1
    n0, n1 = (count // 3 + (count % 3 > 0), count // 3 + (count % 3 > 1))
    prefix = np.r_[0, np.cumsum(similarities >= config.frame_threshold)]
    thirds = np.column_stack(
        [
            (prefix[left + n0] - prefix[left]) / n0,
            (prefix[left + n0 + n1] - prefix[left + n0]) / n1,
            (prefix[right + 1] - prefix[left + n0 + n1]) / (count - n0 - n1),
        ]
    )
    good = np.flatnonzero(np.min(thirds, axis=1) >= config.min_ratio)
    if not len(good):
        return None
    values = np.r_[0.0, np.cumsum(similarities)]
    means = (values[right + 1] - values[left]) / count
    order = (
        (times[left[good]], -span[good], -means[good])
        if prefer_mean
        else (times[left[good]], -means[good], -span[good])
    )
    k = good[np.lexsort(order)[0]]
    return (
        (float(span[k]), float(means[k]), -float(times[left[k]])),
        int(left[k]),
        int(right[k]),
        thirds[k].tolist(),
    )


def _verification_local_options(times: Any, partner: Any, similarities: Any, config: Any) -> Any:
    output: list[Any] = []
    first = _verification_local_interval(times, partner, similarities, config)
    strongest = _verification_local_interval(times, partner, similarities, config, prefer_mean=True)
    for option in [first, strongest]:
        if option is not None and (not any(option[1:3] == x[1:3] for x in output)):
            output.append(option)
    if strongest is not None:
        remaining = similarities.copy()
        remaining[strongest[1] : strongest[2] + 1] = -1
        second = _verification_local_interval(times, partner, remaining, config, prefer_mean=True)
        if second is not None and (not any(second[1:3] == x[1:3] for x in output)):
            output.append(second)
    return output


def _verification_diverse_intervals(choices: Any, limit: Any = 2) -> Any:
    ranked = _verification_distinct_clocks(choices, tolerance=0.03, limit=10000)
    if not ranked:
        return []
    selected = [ranked[0]]
    for p in ranked[1:]:
        lo = max(p["start"], selected[0]["start"])
        hi = min(p["end"], selected[0]["end"])
        common = max(0.0, hi - lo)
        union = p["end"] - p["start"] + selected[0]["end"] - selected[0]["start"] - common
        if common / max(union, 1e-09) < 0.55:
            selected.append(p)
            break
    for p in ranked[1:]:
        if len(selected) >= limit:
            break
        if p not in selected:
            selected.append(p)
    return selected[:limit]


def _verification_refine_and_localize(
    a: Any, b: Any, seed: Any, config: Any, adjust: Any = True
) -> Any:
    """Search dense-clock offsets and slopes; do not adjudicate on these frames."""
    import numpy as np

    ta, tb = (a["times"], b["times"])
    if min(len(ta), len(tb)) < 8:
        return []
    matrix = a["vectors"] @ b["vectors"].T
    pivot = (seed["start"] + seed["end"]) / 2
    speeds = seed["speed"] + np.arange(-0.1, 0.101, 0.01) if adjust else [seed["speed"]]
    shifts = np.arange(-0.6, 0.601, 0.05) if adjust else [0.0]
    choices = []
    for speed in speeds:
        if not 0.5 <= speed <= 2:
            continue
        for shift in shifts:
            offset = seed["offset"] + shift + (seed["speed"] - speed) * pivot
            predicted = speed * ta + offset
            right = np.searchsorted(tb, predicted).clip(0, len(tb) - 1)
            left = np.maximum(right - 1, 0)
            nearest = np.where(
                np.abs(tb[left] - predicted) <= np.abs(tb[right] - predicted), left, right
            )
            near = np.abs(tb[nearest] - predicted) <= 0.3
            similarities = matrix[np.arange(len(ta)), nearest].copy()
            similarities[~near] = -1
            for rank, i, j, thirds in _verification_local_options(
                ta, predicted, similarities, config
            ):
                temporal_residual = float(
                    np.mean(np.abs(tb[nearest[i : j + 1]] - predicted[i : j + 1]))
                )
                choices.append(
                    dict(
                        speed=float(speed),
                        offset=float(offset),
                        start=float(max(ta[0], ta[i] - 0.5 / config.search_fps)),
                        end=float(min(ta[-1], ta[j] + 0.5 / config.search_fps)),
                        score=float(rank[0] + rank[1] - 0.001 * temporal_residual),
                        search_thirds=thirds,
                        search_mean=float(np.mean(similarities[i : j + 1])),
                        search_temporal_residual=temporal_residual,
                        parent_clock=seed,
                        origin="refined_local" if adjust else "local_only",
                    )
                )
    return _verification_diverse_intervals(choices, limit=2)


def _verification_holdout_decision(a: Any, b: Any, proposal: Any, config: Any) -> Any:
    """Check only the untouched chronological pairs supplied by the runner."""
    import numpy as np

    ta, tb = (a["times"], b["times"])
    if min(len(ta), len(tb)) < 15 or len(ta) != len(tb):
        return dict(confirmed=False, reason="insufficient_independent_frames", pairs=len(ta))
    if np.any(np.diff(ta) <= 0) or np.any(np.diff(tb) <= 0):
        return dict(confirmed=False, reason="nonmonotone_actual_pts", pairs=len(ta))
    speed = proposal["speed"]
    expected = _verification_project_clock(ta, proposal)
    if np.any(np.diff(expected) <= 0):
        return dict(confirmed=False, reason="nonmonotone_projected_clock", pairs=len(ta))
    error = float(np.max(np.abs(tb - expected)))
    if error > config.clock_tolerance:
        return dict(confirmed=False, reason="clock_error", clock_error=error, pairs=len(ta))
    span = min(
        float(ta[-1] - ta[0]) + 1 / config.verification_fps,
        float(tb[-1] - tb[0]) + speed / config.verification_fps,
    )
    normalized_b_gaps = (
        np.diff(tb) / np.diff(expected) * np.diff(ta)
        if "knots_a" in proposal
        else np.diff(tb) / speed
    )
    gaps = max(float(np.diff(ta).max()), float(normalized_b_gaps.max()))
    if span + 1e-07 < config.min_seconds or gaps > 0.5 + 1e-7:
        return dict(
            confirmed=False,
            reason="insufficient_contiguous_coverage",
            pairs=len(ta),
            coverage=span,
            max_gap=gaps,
        )
    aligned = np.sum(a["vectors"] * b["vectors"], axis=1)
    passed = aligned >= config.frame_threshold
    thirds = [float(x.mean()) for x in np.array_split(passed, 3)]
    return dict(
        confirmed=min(thirds) >= config.min_ratio,
        reason="confirmed" if min(thirds) >= config.min_ratio else "frame_sequence_failed",
        pairs=len(ta),
        coverage=span,
        clock_error=error,
        max_gap=gaps,
        thirds=thirds,
        aligned_quantiles=np.quantile(aligned, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        absolute_pass_ratio=float(np.mean(passed)),
    )


def _verification_piecewise_proposals(a: Any, b: Any, seed: Any, config: Any) -> Any:
    """A single global line need not fit small local changes in playback speed."""
    import numpy as np

    ta, tb = (a["times"], b["times"])
    if min(len(ta), len(tb)) < 8:
        return []
    values = a["vectors"] @ b["vectors"].T
    matrix = values.copy()
    candidates = []
    for _ in range(3):
        n, m = matrix.shape
        reward = np.where(
            matrix >= config.coarse_threshold, matrix - config.coarse_threshold, -0.05
        )
        allowed = np.abs(tb[None, :] - (ta[:, None] * seed["speed"] + seed["offset"])) <= 1.5
        scores = np.zeros((n, m), dtype=float)
        back_a = np.zeros((n, m), dtype=np.int8)
        back_b = np.zeros((n, m), dtype=np.int8)
        for i in range(n):
            best = np.zeros(m)
            chosen_a = np.zeros(m, dtype=np.int8)
            chosen_b = np.zeros(m, dtype=np.int8)
            for di in [1, 2]:
                if i < di:
                    continue
                dt = ta[i] - ta[i - di]
                for dj in range(1, 13):
                    if m <= dj:
                        continue
                    slope = (tb[dj:] - tb[:-dj]) / dt
                    ok = (slope >= 0.5 - 1e-06) & (slope <= 2 + 1e-06)
                    gain = (
                        scores[i - di, :-dj]
                        - 0.005 * (di - 1)
                        - 0.002 * (slope - seed["speed"]) ** 2
                    )
                    take = ok & (gain > best[dj:])
                    js = np.flatnonzero(take) + dj
                    best[js] = gain[take]
                    chosen_a[js] = di
                    chosen_b[js] = dj
            current = best + reward[i]
            valid = (current > 0) & allowed[i]
            scores[i, valid] = current[valid]
            back_a[i, valid] = chosen_a[valid]
            back_b[i, valid] = chosen_b[valid]
        i, j = np.unravel_index(int(scores.argmax()), scores.shape)
        path = []
        while scores[i, j] > 0:
            path.append((i, j))
            di, dj = (int(back_a[i, j]), int(back_b[i, j]))
            if not di or not dj:
                break
            i -= di
            j -= dj
        path = np.asarray(path[::-1], dtype=int).reshape(-1, 2)
        if len(path) < 8:
            break
        qa, qb = (ta[path[:, 0]], tb[path[:, 1]])
        similarities = values[path[:, 0], path[:, 1]]
        for rank, left, right, thirds in _verification_local_options(qa, qb, similarities, config):
            left = max(0, left - 1)
            right = min(len(qa) - 1, right + 1)
            aa, bb = (qa[left : right + 1], qb[left : right + 1])
            speed = float((bb[-1] - bb[0]) / (aa[-1] - aa[0]))
            candidates.append(
                dict(
                    origin="piecewise_local",
                    start=float(aa[0]),
                    end=float(aa[-1]),
                    speed=speed,
                    offset=float(bb[0] - speed * aa[0]),
                    knots_a=aa.tolist(),
                    knots_b=bb.tolist(),
                    score=float(rank[0] + rank[1]),
                    search_thirds=thirds,
                    search_mean=float(similarities[left : right + 1].mean()),
                    parent_clock=seed,
                    local_speeds=(np.diff(bb) / np.diff(aa)).tolist(),
                )
            )
        matrix[path[:, 0], path[:, 1]] = -1
    return _verification_diverse_intervals(candidates, limit=2)


def _verification_grid(start: Any, end: Any, fps: Any, phase: Any = 0.071) -> Any:
    import numpy as np

    first = np.ceil((start - phase) * fps) / fps + phase
    return np.arange(first, end - 1e-08, 1 / fps)


def _verification_seeds_for(old: Any, robust: Any, ranges: Any, config: Any) -> Any:
    old = [dict(p, origin="previous_clock") for p in old]
    candidates = []
    for start, end in ranges:
        for pool in [old, robust]:
            group = [p for p in pool if p["start"] < end and p["end"] > start]
            candidates.extend(sorted(group, key=lambda p: -p["score"])[:1])
    candidates.extend(old + robust)
    output: list[Any] = []
    for p in candidates:
        if len(_verification_distinct_clocks(output + [p], limit=100)) > len(output):
            output.append(p)
        if len(output) >= config.max_seed_clocks:
            break
    return output


_VERIFICATION_VECTOR_BUDGET_BYTES = 64 * 1024 * 1024


class _EmbeddingSequenceVerifier:
    """Bounded per-Task media/vector cache; all decisions use frame embeddings.

    Compressed media are acquired through configured Sources. Only resized model
    inputs are held in RAM; neither original pixels nor a language judge decide
    copying. Cache lifetime is one Operator Task invocation, under immutable URI semantics.
    """

    def __init__(
        self,
        config: Mapping[str, object],
        producer: Mapping[str, object],
        source_stores_factory: Callable[[], Any],
    ) -> None:
        from collections import OrderedDict
        from threading import BoundedSemaphore, Lock, RLock

        self.config: dict[str, Any] = dict(config)
        self.producer: dict[str, Any] = dict(producer)
        self._stores_factory = source_stores_factory
        self._actions: _ActionVerifier | None = None
        self._require_spatial = False
        self._stores: Any = None
        self._client: Any = None
        self._cache: Any = OrderedDict()
        self._bytes = 0
        self._pinned_vector_bytes = 0
        self._frame_cache: Any = OrderedDict()
        self._frame_bytes = 0
        self._frame_lock = RLock()
        self._producer_identity = hashlib.sha256(_json(self.producer).encode()).hexdigest()
        self._request_width = int(self.config.get("max_in_flight_requests", 4))
        self._request_slots = BoundedSemaphore(self._request_width)
        self._call_lock = RLock()
        self._metrics_lock = Lock()
        self._metrics: dict[str, float] = {}
        self._request_pool: Any = None
        self._pair_pool: Any = None
        self._last_traces: list[dict[str, Any]] = []

    def _add_metrics(self, **values: float) -> None:
        with self._metrics_lock:
            for key, value in values.items():
                self._metrics[key] = self._metrics.get(key, 0.0) + value

    @staticmethod
    def _submit(pool: Any, function: Callable[..., Any], *args: Any) -> Any:
        from contextvars import copy_context

        # Model errors and timings must retain the caller's Run logging scope.
        return pool.submit(copy_context().run, function, *args)

    def _prepare_resources(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from recipe.govern.stages.operators.video_embedding import DashScopeEmbeddingClient

        if self._stores is None:
            self._stores = self._stores_factory()
        if self._client is None:
            self._client = DashScopeEmbeddingClient(
                **{
                    key: self.producer[key]
                    for key in (
                        "model_id",
                        "base_url",
                        "api_key_env",
                        "image_size",
                        "dimension",
                        "timeout",
                        "max_retries",
                    )
                }
            )
        if self._request_width > 1 and self._request_pool is None:
            self._request_pool = ThreadPoolExecutor(
                max_workers=self._request_width, thread_name_prefix="dedup-embedding"
            )
            self._pair_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dedup-video")

    def _trim_frame_cache(self) -> None:
        with self._frame_lock:
            while self._frame_cache and (
                self._bytes + self._pinned_vector_bytes + self._frame_bytes
                > _VERIFICATION_VECTOR_BUDGET_BYTES
            ):
                _, vector = self._frame_cache.popitem(last=False)
                self._frame_bytes -= vector.nbytes + 8

    def _drop_frame_cache(self, path: Path) -> None:
        with self._frame_lock:
            for key in list(self._frame_cache):
                if key[1] == str(path):
                    self._frame_bytes -= self._frame_cache.pop(key).nbytes + 8

    def _trim_cache(self) -> None:
        while self._cache and (
            self._bytes + self._pinned_vector_bytes > _VERIFICATION_VECTOR_BUDGET_BYTES
            or len(self._cache) > self.config["max_cached_videos"]
        ):
            _, old = self._cache.popitem(last=False)
            self._bytes -= old["vectors"].nbytes + old["times"].nbytes
            self._drop_frame_cache(old["path"])
            old["temporary"].cleanup()
        self._trim_frame_cache()

    def _remember(self, uri: str, item: dict[str, Any]) -> None:
        self._cache[uri] = item
        self._cache.move_to_end(uri)
        self._bytes += item["vectors"].nbytes + item["times"].nbytes

    def close(self) -> None:
        with self._call_lock:
            self._close()

    def _close(self) -> None:
        # No loader/request may still own a frame or use a media path at cleanup.
        for name in ("_pair_pool", "_request_pool"):
            pool = getattr(self, name)
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
                setattr(self, name, None)
        try:
            for item in self._cache.values():
                item["temporary"].cleanup()
        finally:
            self._cache.clear()
            self._bytes = 0
            self._pinned_vector_bytes = 0
            self._frame_cache.clear()
            self._frame_bytes = 0
            # Injected Sources belong to the resource provider and can be reused
            # by later Tasks in this Worker. Only our media and pools are owned.
            self._actions = None
            self._stores = None
            self._client = None

    def _video(self, reference: VectorReference) -> dict[str, Any]:
        self._prepare_resources()
        if reference.video_uri in self._cache:
            self._cache.move_to_end(reference.video_uri)
            return cast(dict[str, Any], self._cache[reference.video_uri])
        item = self._load_video(reference)
        self._remember(reference.video_uri, item)
        self._trim_cache()
        return item

    def _load_video(self, reference: VectorReference) -> dict[str, Any]:
        """Load an independently owned item; only the calling thread mutates the LRU."""
        import av
        import numpy as np

        from recipe.common.core.models import EpisodeMedia, SourceRef
        from recipe.common.media import MediaAccessor
        from recipe.common.media.store import LocalMediaFileStore
        from recipe.common.storage import ArtifactState, StorageRole

        uri = reference.video_uri
        sources = self._stores.source_set if hasattr(self._stores, "source_set") else self._stores
        _, source = sources.select_for_uri(uri)
        temporary = tempfile.TemporaryDirectory(prefix="dedup-verification-")
        try:
            episode = Episode(
                ref=EpisodeRef.from_source(
                    SourceRef(
                        format_name="video",
                        dataset_uri=reference.dataset_path,
                        episode_key=str(reference.episode_index),
                        source_order=reference.episode_index,
                    )
                ),
                media={
                    reference.feature_key: EpisodeMedia(
                        source_ref=ArtifactRef(
                            location=source.parse_location(uri, role=StorageRole.ARTIFACT),
                            kind="media",
                            size_bytes=0,
                            state=ArtifactState.PRESENT_UNVERIFIED,
                        )
                    )
                },
            )
            accessor = MediaAccessor(
                sources=sources,
                files=LocalMediaFileStore(
                    temporary.name,
                    store_id="dedup-verification",
                    node_id="local",
                ),
            )
            download_started = time.monotonic()
            with accessor.acquire(episode, reference.feature_key, source_only=True) as lease:
                self._add_metrics(download_seconds=time.monotonic() - download_started)
                path = lease.path
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    duration = (
                        float(stream.duration * stream.time_base)
                        if stream.duration is not None
                        else float(container.duration or 0) / av.time_base
                    )
                if not math.isfinite(duration) or duration <= 0:
                    raise DataInvariantError("verification video has no finite duration")
                width = min(duration, self.config["window_seconds"])
                ranges = sorted(
                    {
                        (max(0.0, min(duration - width, duration * p - width / 2)), width)
                        for p in (0.15, 0.5, 0.85)
                    }
                )
                ranges = [(start, start + width) for start, width in ranges]
                targets = sorted(
                    {
                        float(t)
                        for start, end in ranges
                        for t in np.arange(start, end, 1 / self.config["coarse_fps"])
                    }
                )
                times = self._probe_times(path, targets)
                valid = np.isfinite(times)
                sample = self._sample(path, np.asarray(targets)[valid], times[valid])
            item = {
                **sample,
                "path": path,
                "temporary": temporary,
                "ranges": ranges,
                "duration": duration,
            }
            return item
        except BaseException:
            temporary.cleanup()
            raise

    def _sample(
        self, path: Path, targets: Sequence[float], expected_times: Sequence[float] | None = None
    ) -> dict[str, Any]:
        from collections import deque
        from concurrent.futures import wait

        import av
        import numpy as np

        from recipe.govern.stages.operators.video_embedding import _resize_short_side

        frames, times, vectors = [], [], []
        pending: Any = deque()
        submitted: list[Any] = []
        decode_seconds = 0.0
        wait_seconds = 0.0

        def infer(images: Sequence[Any]) -> Any:
            began = time.monotonic()
            with self._metrics_lock:
                active = self._metrics.get("in_flight", 0.0) + 1
                self._metrics["in_flight"] = active
                self._metrics["peak_in_flight"] = max(
                    self._metrics.get("peak_in_flight", 0), active
                )
            try:
                batch = self._client(images)
                if len(batch) != len(images):
                    raise DataInvariantError("verification embedding count mismatch")
                return batch
            finally:
                with self._metrics_lock:
                    self._metrics["in_flight"] -= 1
                self._add_metrics(request_seconds=time.monotonic() - began, requests=1.0)

        def consume() -> None:
            nonlocal wait_seconds
            began = time.monotonic()
            try:
                vectors.extend(pending.popleft().result())
            finally:
                wait_seconds += time.monotonic() - began

        def submit(images: Sequence[Any]) -> None:
            nonlocal wait_seconds
            if self._request_pool is None:
                vectors.extend(infer(images))
                return
            began = time.monotonic()
            self._request_slots.acquire()
            wait_seconds += time.monotonic() - began
            try:
                future = self._submit(self._request_pool, infer, images)
            except BaseException:
                self._request_slots.release()
                raise
            future.add_done_callback(lambda _: self._request_slots.release())
            submitted.append(future)
            pending.append(future)
            if len(pending) >= self._request_width:
                consume()

        batch_size = min(10, int(self.producer.get("inference_batch_size", 8)))
        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "NONE"
                origin = float((stream.start_time or 0) * stream.time_base)
                for index, target in enumerate(targets):
                    decode_started = time.monotonic()
                    container.seek(
                        int((target + origin) / stream.time_base), stream=stream, backward=True
                    )
                    for frame in container.decode(video=0):
                        if frame.time is None or float(frame.time) - origin < target - 1e-6:
                            continue
                        actual = float(frame.time) - origin
                        if expected_times is not None and actual != expected_times[index]:
                            raise DataInvariantError(
                                "verification actual PTS changed after planning"
                            )
                        frames.append(
                            _resize_short_side(
                                frame.to_ndarray(format="rgb24"), self.producer["image_size"]
                            )
                        )
                        times.append(actual)
                        break
                    else:
                        raise DataInvariantError(
                            "verification could not decode a requested timestamp"
                        )
                    decode_seconds += time.monotonic() - decode_started
                    if len(frames) == batch_size:
                        submit(frames)
                        frames = []
                if frames:
                    submit(frames)
                while pending:
                    consume()
        finally:
            # Futures can finish out of order, but output always drains submission order.
            # Drain/cancel before returning media ownership to its caller on failure.
            for future in submitted:
                future.cancel()
            if submitted:
                wait(submitted)
            self._add_metrics(decode_seconds=decode_seconds, request_wait_seconds=wait_seconds)
        values = np.asarray(vectors, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != len(times) or not np.isfinite(values).all():
            raise DataInvariantError("verification embeddings are malformed")
        dimension = self.producer.get("dimension")
        if dimension is not None and values.shape[1] != dimension:
            raise DataInvariantError("verification embedding dimension mismatch")
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        if np.any(norm <= 0):
            raise DataInvariantError("verification embeddings contain a zero vector")
        return {"times": np.asarray(times), "vectors": values / norm}

    def _probe_times(self, path: Path, targets: Sequence[float]) -> Any:
        """Share decoding only among targets with the same backward-seek packet."""
        import av
        import numpy as np

        began = time.monotonic()
        times = np.full(len(targets), np.nan)
        seeks = decoded_frames = packet_probes = decode_passes = 0
        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "NONE"
                origin = float((stream.start_time or 0) * stream.time_base)
                duration = (
                    float(stream.duration * stream.time_base)
                    if stream.duration is not None
                    else float(container.duration or 0) / av.time_base
                )
                ordered = sorted(
                    (target, index)
                    for index, target in enumerate(targets)
                    if math.isfinite(target) and 0 <= target < duration
                )
                if not ordered:
                    return times
                groups: dict[tuple[Any, ...], list[tuple[float, int]]] = {}
                for target, index in ordered:
                    key: tuple[Any, ...] = ("target", index)
                    if len(ordered) > 1:
                        container.seek(
                            int((target + origin) / stream.time_base),
                            stream=stream,
                            backward=True,
                        )
                        seeks += 1
                        packet_probes += 1
                        packet = next((p for p in container.demux(stream) if p.size), None)
                        # Open GOP decoders may discard leading B frames after a
                        # seek. Continuous decoding across seek points changes PTS.
                        # File position identifies the exact decoder starting point;
                        # without it, keep an independent decode for that target.
                        if packet is not None and packet.pos is not None and packet.pos >= 0:
                            key = ("packet", packet.pos, packet.dts, packet.pts)
                    groups.setdefault(key, []).append((target, index))
                for group in groups.values():
                    container.seek(
                        int((group[0][0] + origin) / stream.time_base),
                        stream=stream,
                        backward=True,
                    )
                    seeks += 1
                    decode_passes += 1
                    frames = iter(container.decode(video=0))
                    actual = None
                    for target, index in group:
                        while actual is None or actual < target - 1e-6:
                            frame = next(frames, None)
                            if frame is None:
                                # The final timed frame may precede duration.
                                # Leave these targets NaN; never invent a PTS.
                                if actual is None:
                                    raise DataInvariantError(
                                        "verification could not decode a requested timestamp"
                                    )
                                break
                            decoded_frames += 1
                            if frame.time is not None:
                                actual = float(frame.time) - origin
                        else:
                            times[index] = actual
                            continue
                        break
            return times
        finally:
            self._add_metrics(
                pts_probe_seconds=time.monotonic() - began,
                pts_probe_seeks=float(seeks),
                pts_probe_decoded_frames=float(decoded_frames),
                pts_probe_targets=float(len(targets)),
                pts_probe_packet_probes=float(packet_probes),
                pts_probe_decode_passes=float(decode_passes),
            )

    def _sample_cached(
        self, path: Path, targets: Sequence[float], actual_times: Sequence[float]
    ) -> dict[str, Any]:
        """Reuse only holdout embeddings at exact PTS in this model/media scope."""
        import numpy as np

        keys = [(self._producer_identity, str(path), float(t)) for t in actual_times]
        values: list[Any] = []
        missing: list[int] = []
        with self._frame_lock:
            for index, key in enumerate(keys):
                value = self._frame_cache.get(key)
                values.append(value)
                if value is None:
                    missing.append(index)
                else:
                    self._frame_cache.move_to_end(key)
        self._add_metrics(
            frame_cache_hits=float(len(keys) - len(missing)), frame_cache_misses=float(len(missing))
        )
        if missing:
            # Admit only a complete sample after the existing finite/dimension/norm checks.
            sampled = self._sample(
                path, [targets[i] for i in missing], [actual_times[i] for i in missing]
            )
            with self._frame_lock:
                for index, vector in zip(missing, sampled["vectors"], strict=True):
                    value = vector.copy()
                    values[index] = value
                    prior = self._frame_cache.pop(keys[index], None)
                    if prior is not None:
                        self._frame_bytes -= prior.nbytes + 8
                    self._frame_cache[keys[index]] = value
                    self._frame_bytes += value.nbytes + 8
                self._trim_frame_cache()
        dimension = int(self.producer.get("dimension") or 0)
        return {
            "times": np.asarray(actual_times),
            "requested": np.asarray(targets),
            "vectors": np.stack(values) if values else np.empty((0, dimension), dtype=np.float32),
        }

    def _holdout_samples(
        self,
        a: Mapping[str, Any],
        b: Mapping[str, Any],
        targets: Any,
        partner: Any,
        *,
        proposal: Any = None,
        policy: Any = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from concurrent.futures import wait

        import numpy as np

        if self._pair_pool is None:
            ta, tb = self._probe_times(a["path"], targets), self._probe_times(b["path"], partner)
        else:
            fa = self._submit(self._pair_pool, self._probe_times, a["path"], targets)
            fb = self._submit(self._pair_pool, self._probe_times, b["path"], partner)
            try:
                ta, tb = fa.result(), fb.result()
            finally:
                wait((fa, fb))
        # Preserve the original paired mask, including cross-side rejection and ordering.
        valid = np.array(
            [
                not np.any(np.isclose(t, a["times"], rtol=0, atol=1e-6))
                and not np.any(np.isclose(u, b["times"], rtol=0, atol=1e-6))
                for t, u in zip(ta, tb, strict=True)
            ],
            dtype=bool,
        )
        last_a, last_b = -math.inf, -math.inf
        for index, (t, u) in enumerate(zip(ta, tb, strict=True)):
            if valid[index] and t > last_a and u > last_b:
                last_a, last_b = t, u
            else:
                valid[index] = False
        filtered = float(len(valid) - np.count_nonzero(valid))
        # Pair count and single-side model-frame count have intentionally distinct units.
        self._add_metrics(
            filtered_pairs_before_embedding=filtered, filtered_before_embedding=2 * filtered
        )
        targets, partner, ta, tb = targets[valid], partner[valid], ta[valid], tb[valid]
        if proposal is not None:
            dimension = int(self.producer.get("dimension") or 0)
            left = {"times": ta, "requested": targets, "vectors": np.zeros((len(ta), dimension))}
            right = {"times": tb, "requested": partner, "vectors": np.zeros((len(tb), dimension))}
            timing = _verification_initial_decision(left, right, proposal, policy)
            if timing["reason"] not in {"confirmed", "frame_sequence_failed"}:
                return left, right
        if len(ta) < 3:
            self._add_metrics(
                insufficient_pairs_before_embedding=float(len(ta)),
                filtered_before_embedding=float(2 * len(ta)),
            )
            dimension = int(self.producer.get("dimension") or 0)
            empty = {"times": np.array([]), "vectors": np.empty((0, dimension), dtype=np.float32)}
            return empty, empty
        if a["path"] == b["path"] and np.array_equal(ta, tb):
            sampled = self._sample_cached(a["path"], targets, ta)
            return sampled, sampled
        if self._pair_pool is None:
            return self._sample_cached(a["path"], targets, ta), self._sample_cached(
                b["path"], partner, tb
            )
        fa = self._submit(self._pair_pool, self._sample_cached, a["path"], targets, ta)
        fb = self._submit(self._pair_pool, self._sample_cached, b["path"], partner, tb)
        try:
            return fa.result(), fb.result()
        finally:
            wait((fa, fb))

    def _parallel(self, function: Callable[..., Any], jobs: Sequence[tuple[Any, ...]]) -> Any:
        from concurrent.futures import wait

        if self._pair_pool is None:
            return [function(*args) for args in jobs]
        futures = [self._submit(self._pair_pool, function, *args) for args in jobs]
        try:
            return [future.result() for future in futures]
        finally:
            wait(futures)

    def _dense_sample(self, item: Mapping[str, Any], targets: Any) -> Any:
        import numpy as np

        times = self._probe_times(item["path"], targets)
        valid = np.isfinite(times)
        return self._sample_cached(item["path"], np.asarray(targets)[valid], times[valid])

    def _independent_holdout(
        self, a: Any, b: Any, proposal: Any, searched: Any, config: _VerificationSearchConfig
    ) -> dict[str, Any]:
        """Resolve actual A first, project to B, then exclude every search PTS."""
        import numpy as np

        step = 1 / config.verification_fps
        targets = np.arange(proposal["start"] + step / 2, proposal["end"], step)
        partner = targets * proposal["speed"] + proposal["offset"]
        keep = (partner >= 0) & (partner < b["duration"])
        targets = targets[keep]
        original = targets.copy()
        ta = self._probe_times(a["path"], targets)
        partner = _verification_project_clock(ta, proposal)
        tb = self._probe_times(b["path"], partner)

        def validity() -> Any:
            valid = np.array(
                [
                    round(float(t), 6) not in searched[0] and round(float(u), 6) not in searched[1]
                    for t, u in zip(ta, tb, strict=True)
                ],
                dtype=bool,
            )
            last_a, last_b = -math.inf, -math.inf
            for i, (t, u) in enumerate(zip(ta, tb, strict=True)):
                if valid[i] and t > last_a and u > last_b:
                    last_a, last_b = t, u
                else:
                    valid[i] = False
            return valid

        valid = validity()
        original_collisions = int(np.sum(~valid))
        small, large = min(0.071, step * 0.32), min(0.113, step * 0.44)
        for jitter in (small, -small, large, -large):
            bad = np.flatnonzero(~valid)
            if not len(bad):
                break
            trial = original[bad] + jitter
            other = trial * proposal["speed"] + proposal["offset"]
            inside = (
                (trial >= proposal["start"])
                & (trial < proposal["end"])
                & (other >= 0)
                & (other < b["duration"])
            )
            bad, trial = bad[inside], trial[inside]
            actual_a = self._probe_times(a["path"], trial)
            projected = _verification_project_clock(actual_a, proposal)
            actual_b = self._probe_times(b["path"], projected)
            targets[bad], partner[bad] = trial, projected
            ta[bad], tb[bad] = actual_a, actual_b
            valid = validity()
        targets, partner, ta, tb = targets[valid], partner[valid], ta[valid], tb[valid]
        dimension = int(self.producer["dimension"])
        left = {"times": ta, "vectors": np.zeros((len(ta), dimension), dtype=np.float32)}
        right = {"times": tb, "vectors": np.zeros((len(tb), dimension), dtype=np.float32)}
        decision = _verification_holdout_decision(left, right, proposal, config)
        if decision["reason"] in {"confirmed", "frame_sequence_failed"}:
            left, right = self._parallel(
                self._sample_cached,
                [(a["path"], targets, ta), (b["path"], partner, tb)],
            )
            decision = _verification_holdout_decision(left, right, proposal, config)
            similarities = np.sum(left["vectors"] * right["vectors"], axis=1).tolist()
        else:
            similarities = []
        self._add_metrics(
            filtered_pairs_before_embedding=float(len(valid) - len(ta)),
            filtered_before_embedding=float(2 * (len(valid) - len(ta))),
        )
        return dict(
            proposal=proposal,
            **decision,
            actual_a=ta.tolist(),
            actual_b=tb.tolist(),
            similarities=similarities,
            independent_search_overlap=0,
            original_collisions=original_collisions,
            excluded_pairs=int(np.sum(~valid)),
        )

    def _record_trace(self, trace: dict[str, Any]) -> bool:
        self._last_traces.append(trace)
        self._add_metrics(holdout_attempts=1.0)
        logging.getLogger(__name__).info(
            "dedup verification alignment=%s",
            _json(
                {
                    key: value
                    for key, value in trace.items()
                    if key not in {"actual_a", "actual_b", "similarities"}
                }
            ),
        )
        return bool(trace["confirmed"])

    def _verify_sequences(self, a: Any, b: Any) -> str:
        """Bounded initial clocks, dense local refinements, then local speed paths."""
        import numpy as np

        self._last_traces = []
        # A cached query may be paired with candidates of different lengths.
        policy = dict(self.config, fixed_speed=self._require_spatial)
        policy["min_match_seconds"] = match_seconds_for_pair(
            a["duration"],
            b["duration"],
            robot=self._require_spatial,
            min_match_seconds=self.config.get("min_match_seconds"),
            min_match_fraction=self.config.get("min_match_fraction"),
        )
        config = _VerificationSearchConfig(policy)
        began = time.monotonic()
        initial = _verification_pair_proposals(a, b, policy)
        self._add_metrics(alignment_seconds=time.monotonic() - began)

        # The initial inexpensive pass is part of the accepted additive algorithm.
        # It is recomputed from these media, never inherited from historical labels.
        def accept(trace: dict[str, Any]) -> bool:
            if self._require_spatial and trace["confirmed"]:
                started = time.monotonic()
                try:
                    stats = _aligned_spatial_diagnostics(
                        a["path"], b["path"], trace["actual_a"], trace["actual_b"]
                    )
                except MemoryError:
                    raise
                except Exception as error:
                    raise _SpatialUnavailable("could not check spatial evidence") from error
                finally:
                    self._add_metrics(spatial_seconds=time.monotonic() - started)
                trace["spatial"] = stats
                if stats["conflict_ratio"] >= 0.50 and sum(n > 0 for n in stats["by_bin"]) >= 2:
                    trace.update(confirmed=False, reason="spatial_conflict")
            return self._record_trace(trace)

        initial_policy = {**policy, "verification_fps": min(3.0, config.verification_fps)}
        for proposal in initial:
            step = 1 / initial_policy["verification_fps"]
            targets = np.arange(proposal["start"] + step / 2, proposal["end"], step)
            partner = targets * proposal["speed"] + proposal["offset"]
            valid = (partner >= 0) & (partner < b["duration"])
            began = time.monotonic()
            left, right = self._holdout_samples(
                a, b, targets[valid], partner[valid], proposal=proposal, policy=initial_policy
            )
            self._add_metrics(holdout_seconds=time.monotonic() - began)
            decision = _verification_initial_decision(left, right, proposal, initial_policy)
            if decision["confirmed"] and (
                self._require_spatial or self.config.get("spatial_diagnostics")
            ):
                decision.update(actual_a=left["times"].tolist(), actual_b=right["times"].tolist())
            if accept(dict(proposal=proposal, phase="initial", **decision)):
                return "confirmed"
        began = time.monotonic()
        robust = _verification_consensus_clocks(a, b, config)
        seeds = _verification_seeds_for(initial, robust, a["ranges"], config)
        self._add_metrics(alignment_seconds=time.monotonic() - began)
        searched = [{round(float(t), 6) for t in item["times"]} for item in (a, b)]
        dense_banks, held_clocks = [], set()
        attempts = 0

        def confirm(proposal: Any) -> bool:
            held_clocks.add(_verification_holdout_key(proposal))
            began = time.monotonic()
            trace = self._independent_holdout(a, b, proposal, searched, config)
            self._add_metrics(holdout_seconds=time.monotonic() - began)
            return accept(trace)

        for seed in seeds:
            center = (seed["start"] + seed["end"]) / 2
            lo = max(
                0.0,
                min(
                    a["duration"] - min(config.max_window, a["duration"]),
                    center - config.max_window / 2,
                ),
            )
            hi = min(a["duration"], lo + config.max_window)
            low_b = max(0.0, lo * seed["speed"] + seed["offset"] - 0.8)
            high_b = min(b["duration"], hi * seed["speed"] + seed["offset"] + 0.8)
            ta = _verification_grid(lo, hi, config.search_fps)
            tb = _verification_grid(low_b, high_b, config.search_partner_fps)
            if min(len(ta), len(tb)) < 8:
                continue
            dense = self._parallel(self._dense_sample, [(a, ta), (b, tb)])
            dense_banks.append((seed, dense))
            self._pinned_vector_bytes += sum(v["times"].nbytes + v["vectors"].nbytes for v in dense)
            self._trim_frame_cache()
            for used, item in zip(searched, dense, strict=True):
                used.update(round(float(t), 6) for t in item["times"])
            for adjust in (False,) if config.fixed_speed else (False, True):
                began = time.monotonic()
                proposals = _verification_refine_and_localize(
                    dense[0], dense[1], seed, config, adjust=adjust
                )
                self._add_metrics(alignment_seconds=time.monotonic() - began)
                for proposal in proposals:
                    if _verification_holdout_key(proposal) in held_clocks:
                        continue
                    attempts += 1
                    if confirm(proposal):
                        return "confirmed"
                    if attempts >= config.max_holdouts:
                        break
                if attempts >= config.max_holdouts:
                    break
            if attempts >= config.max_holdouts:
                break
        if config.fixed_speed:
            return "rejected"
        warp_attempts = 0
        for seed, dense in dense_banks:
            began = time.monotonic()
            proposals = _verification_piecewise_proposals(dense[0], dense[1], seed, config)
            self._add_metrics(alignment_seconds=time.monotonic() - began)
            for proposal in proposals:
                if _verification_holdout_key(proposal) in held_clocks:
                    continue
                warp_attempts += 1
                if confirm(proposal):
                    return "confirmed"
                if warp_attempts >= config.max_piecewise_holdouts:
                    break
            if warp_attempts >= config.max_piecewise_holdouts:
                break
        return "rejected"

    def verify_robot(
        self, query: VectorReference, candidate: VectorReference, schema: Mapping[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Resolve comparable robot controls before allocating video or model resources."""
        with self._call_lock:
            if self._stores is None:
                self._stores = self._stores_factory()
            self._last_traces = []
            if self._actions is None:
                self._actions = _ActionVerifier(
                    getattr(self._stores, "source_set", self._stores), self.config
                )
            started = time.monotonic()
            evidence = self._actions.compare(query, candidate, schema)
            logging.getLogger(__name__).info(
                "dedup action query=%s candidate=%s seconds=%.3f evidence=%s",
                query.vector_id,
                candidate.vector_id,
                time.monotonic() - started,
                _json(evidence),
            )
            if evidence["match"] != "fallback":
                return ("rejected" if evidence["match"] == "different" else "confirmed"), evidence
            self._require_spatial = True
            try:
                verdict = self._verify_pair(query, candidate)
                checked = [t for t in self._last_traces if "spatial" in t]
                if checked:
                    evidence["conflict_ratio"] = checked[-1]["spatial"]["conflict_ratio"]
                    evidence["vetoed_windows"] = sum(
                        t.get("reason") == "spatial_conflict" for t in checked
                    )
                return verdict, evidence
            finally:
                self._require_spatial = False

    def __call__(self, query: VectorReference, candidate: VectorReference) -> str:
        with self._call_lock:
            return self._verify_pair(query, candidate)

    def _verify_pair(self, query: VectorReference, candidate: VectorReference) -> str:
        began = time.monotonic()
        self._metrics = {}
        self._prepare_resources()
        # Pin pair media outside the LRU until all parallel work has settled.
        items: dict[str, Any] = {}
        missing: list[VectorReference] = []
        for ref in (query, candidate):
            if ref.video_uri in items or any(r.video_uri == ref.video_uri for r in missing):
                continue
            if ref.video_uri in self._cache:
                item = self._cache.pop(ref.video_uri)
                self._bytes -= item["vectors"].nbytes + item["times"].nbytes
                items[ref.video_uri] = item
                self._add_metrics(cache_hits=1.0)
            else:
                missing.append(ref)
        result = "error"
        try:
            coarse_started = time.monotonic()
            try:
                if self._pair_pool is None:
                    for ref in missing:
                        items[ref.video_uri] = self._load_video(ref)
                else:
                    loads = [
                        (ref, self._submit(self._pair_pool, self._load_video, ref))
                        for ref in missing
                    ]
                    failure: BaseException | None = None
                    for ref, future in loads:
                        try:
                            items[ref.video_uri] = future.result()
                        except BaseException as error:
                            failure = failure or error
                    if failure is not None:
                        raise failure
                # The same pair must use the same alignment coordinates in either scope.
                left_uri, right_uri = sorted((query.video_uri, candidate.video_uri))
                a, b = items[left_uri], items[right_uri]
            finally:
                self._add_metrics(coarse_seconds=time.monotonic() - coarse_started)
            self._pinned_vector_bytes = sum(
                item["vectors"].nbytes + item["times"].nbytes for item in items.values()
            )
            self._trim_cache()
            result = self._verify_sequences(a, b)
            if (
                result == "confirmed"
                and not self._require_spatial
                and self.config.get("spatial_diagnostics")
            ):
                began = time.monotonic()
                try:
                    trace = self._last_traces[-1]
                    stats = _aligned_spatial_diagnostics(
                        a["path"], b["path"], trace["actual_a"], trace["actual_b"]
                    )
                    trace["spatial"] = stats
                    logging.getLogger(__name__).info(
                        "dedup spatial query=%s candidate=%s evidence=%s",
                        query.vector_id,
                        candidate.vector_id,
                        _json(stats),
                    )
                except (ValueError, OSError, RuntimeError, ImportError) as error:
                    # Observation failures must not turn a temporal match into a negative.
                    logging.getLogger(__name__).warning(
                        "dedup spatial unavailable query=%s candidate=%s error=%s",
                        query.vector_id,
                        candidate.vector_id,
                        type(error).__name__,
                    )
                    self._add_metrics(spatial_unavailable=1.0)
                finally:
                    self._add_metrics(spatial_seconds=time.monotonic() - began)
            return result
        except BaseException:
            result = "error"
            raise
        finally:
            # Restore candidate first, retaining the query across Dataset/Global checks.
            self._pinned_vector_bytes = 0
            for uri in dict.fromkeys((candidate.video_uri, query.video_uri)):
                if uri in items:
                    self._remember(uri, items[uri])
            self._trim_cache()
            logging.getLogger(__name__).info(
                "dedup verification query=%s candidate=%s result=%s seconds=%.3f metrics=%s",
                query.vector_id,
                candidate.vector_id,
                result,
                time.monotonic() - began,
                _json(self._metrics),
            )
