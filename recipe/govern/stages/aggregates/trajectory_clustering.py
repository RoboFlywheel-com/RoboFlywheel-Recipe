"""Task-grouped aidata DTW and FineVLA clustering over explicit source fields."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from importlib import import_module
from itertools import combinations
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast
from urllib.parse import quote, urlsplit

from recipe.common.core.aggregation import AggregateEpisodeRecord, DatasetAggregateTask
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.models import EpisodeActivity
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media._artifacts import materialize_input_file, publish_operator_files
from recipe.common.storage import ArtifactStore, StoreSet
from recipe.common.storage.models import validate_relative_key
from recipe.govern.stages.aggregates.base import DatasetAggregateStage

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True, slots=True)
class TrajectoryFieldRef:
    field: str
    start: int
    end: int

    @classmethod
    def from_raw(cls, value: Mapping[str, object], *, name: str) -> TrajectoryFieldRef:
        if not isinstance(value, Mapping) or set(value) != {"field", "start", "end"}:
            raise ConfigurationError(f"{name} must contain field, start, and end")
        field, start, end = value["field"], value["start"], value["end"]
        if not isinstance(field, str) or not field.strip():
            raise ConfigurationError(f"{name}.field must be a non-empty string")
        if not isinstance(start, int) or isinstance(start, bool) or start < 0:
            raise ConfigurationError(f"{name}.start must be a non-negative integer")
        if not isinstance(end, int) or isinstance(end, bool) or end <= start:
            raise ConfigurationError(f"{name}.end must be greater than start")
        return cls(field=field, start=start, end=end)

    def select(self, matrix: Any) -> Any:
        if matrix.ndim != 2 or self.end > matrix.shape[1]:
            raise DataInvariantError(f"trajectory field slice is invalid: {self.field}")
        return matrix[:, self.start : self.end]


@component(
    name="trajectory_clustering",
    kind=ComponentKind.AGGREGATE,
    inject=("artifact_store_factory", "source_stores_factory"),
)
class TrajectoryClusteringStage(DatasetAggregateStage):
    """Aggregate source trajectories without modifying episode activity."""

    @staticmethod
    def validate_configuration(
        *,
        arms: Mapping[str, Mapping[str, Mapping[str, object]]],
        group_by: str = "task_description",
        representation: str = "eef",
        side: str = "right",
        rotation_mode: Literal["quaternion", "euler", "axis_angle"] = "quaternion",
        euler_order: str = "xyz",
        w_pos: float = 1.0,
        w_rot: float = 1.0,
        w_grip: float = 0.5,
        window: int | None = None,
        normalize: bool = True,
        n_jobs: int = 1,
        cluster_method: str = "both",
        n_clusters: int = 0,
        recursive: bool = True,
        linkage_method: str = "average",
        max_depth: int = 3,
        min_cluster_size: int = 5,
        min_rel_gap: float = 0.3,
        visualization: bool = False,
    ) -> dict[str, dict[str, TrajectoryFieldRef]]:
        value: object
        for name, value, allowed in (
            ("group_by", group_by, ("task_description",)),
            ("representation", representation, ("eef", "joint")),
            ("side", side, ("left", "right", "both")),
            ("rotation_mode", rotation_mode, ("quaternion", "euler", "axis_angle")),
            ("cluster_method", cluster_method, ("hierarchical", "kmedoids", "both")),
            ("linkage_method", linkage_method, ("average", "complete", "single", "ward")),
        ):
            if value not in allowed:
                raise ConfigurationError(f"{name} must be one of {allowed}")
        if (
            not isinstance(euler_order, str)
            or re.fullmatch(r"[xyz]{3}|[XYZ]{3}", euler_order) is None
            or any(a == b for a, b in zip(euler_order, euler_order[1:], strict=False))
        ):
            raise ConfigurationError(
                "euler_order must contain three Euler axes with distinct adjacent axes"
            )
        for name, value, minimum in (
            ("n_jobs", n_jobs, 1),
            ("n_clusters", n_clusters, 0),
            ("max_depth", max_depth, 0),
            ("min_cluster_size", min_cluster_size, 1),
            ("window", window, 0),
        ):
            if name == "window" and value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ConfigurationError(f"{name} must be an integer >= {minimum}")
        for name, value in (
            ("normalize", normalize),
            ("recursive", recursive),
            ("visualization", visualization),
        ):
            if not isinstance(value, bool):
                raise ConfigurationError(f"{name} must be boolean")
        for name, value in (
            ("w_pos", w_pos),
            ("w_rot", w_rot),
            ("w_grip", w_grip),
            ("min_rel_gap", min_rel_gap),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ConfigurationError(f"{name} must be finite and non-negative")
        sides = ("left", "right") if side == "both" else (side,)
        if not isinstance(arms, Mapping) or set(arms) != set(sides):
            raise ConfigurationError(f"arms must contain exactly {sides}")
        names = (
            ("position_ref", "rotation_ref", "gripper_ref")
            if representation == "eef"
            else ("joint_ref", "gripper_ref")
        )
        parsed_arms = {}
        for arm, raw in arms.items():
            if not isinstance(raw, Mapping) or set(raw) != set(names):
                raise ConfigurationError(f"arms.{arm} must contain exactly {names}")
            refs = {
                name: TrajectoryFieldRef.from_raw(raw[name], name=f"arms.{arm}.{name}")
                for name in names
            }
            if representation == "eef":
                for name, width in (
                    ("position_ref", 3),
                    ("rotation_ref", 4 if rotation_mode == "quaternion" else 3),
                ):
                    if refs[name].end - refs[name].start != width:
                        raise ConfigurationError(
                            f"arms.{arm}.{name} must select {width} dimensions"
                        )
            parsed_arms[arm] = refs
        return parsed_arms

    def __init__(
        self,
        *,
        arms: Mapping[str, Mapping[str, Mapping[str, object]]],
        group_by: str = "task_description",
        representation: str = "eef",
        side: str = "right",
        rotation_mode: Literal["quaternion", "euler", "axis_angle"] = "quaternion",
        euler_order: str = "xyz",
        w_pos: float = 1.0,
        w_rot: float = 1.0,
        w_grip: float = 0.5,
        window: int | None = None,
        normalize: bool = True,
        n_jobs: int = 1,
        cluster_method: str = "both",
        n_clusters: int = 0,
        recursive: bool = True,
        linkage_method: str = "average",
        max_depth: int = 3,
        min_cluster_size: int = 5,
        min_rel_gap: float = 0.3,
        visualization: bool = False,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> None:
        parsed_arms = TrajectoryClusteringStage.validate_configuration(
            arms=arms,
            group_by=group_by,
            representation=representation,
            side=side,
            rotation_mode=rotation_mode,
            euler_order=euler_order,
            w_pos=w_pos,
            w_rot=w_rot,
            w_grip=w_grip,
            window=window,
            normalize=normalize,
            n_jobs=n_jobs,
            cluster_method=cluster_method,
            n_clusters=n_clusters,
            recursive=recursive,
            linkage_method=linkage_method,
            max_depth=max_depth,
            min_cluster_size=min_cluster_size,
            min_rel_gap=min_rel_gap,
            visualization=visualization,
        )
        super().__init__(name="trajectory_clustering")
        self.arms = parsed_arms
        self.representation = representation
        self.side = side
        self.rotation_mode = rotation_mode
        self.euler_order = euler_order
        self.w_pos, self.w_rot, self.w_grip = w_pos, w_rot, w_grip
        self.window, self.normalize, self.n_jobs = window, normalize, n_jobs
        self.cluster_method, self.n_clusters = cluster_method, n_clusters
        self.recursive, self.linkage_method = recursive, linkage_method
        self.max_depth, self.min_cluster_size, self.min_rel_gap = (
            max_depth,
            min_cluster_size,
            min_rel_gap,
        )
        self.visualization = visualization
        self._artifact_store_factory = artifact_store_factory
        self._source_stores_factory = source_stores_factory

    def setup(self) -> None:
        if self.visualization or self.linkage_method == "ward":
            _load_diversity(visualization=self.visualization)

    def aggregate(self, task: DatasetAggregateTask) -> Mapping[str, Any]:
        self.setup()
        try:
            import numpy as np

            import_module("scipy.cluster.hierarchy")

        except ImportError as error:
            raise ConfigurationError("trajectory_clustering requires the lerobot extra") from error

        stores = self._source_stores_factory() if self._source_stores_factory else None
        store = self._artifact_store_factory() if self._artifact_store_factory else None
        groups: dict[str, list[AggregateEpisodeRecord]] = defaultdict(list)
        diagnostics: list[dict[str, Any]] = []
        task_per_episode = []
        episode_governance: dict[str, dict[str, object]] = {}
        for record in task.episodes:
            description = record.task_description
            task_per_episode.append(
                {
                    **_identity(record),
                    "task_description": description,
                    "task_key": _task_key(description) if description else None,
                }
            )
            if record.activity is not EpisodeActivity.ACTIVE or not description:
                reason = (
                    record.terminal_outcome.value
                    if record.activity is not EpisodeActivity.ACTIVE
                    else "missing task_description"
                )
                diagnostics.append(
                    {**_identity(record), "task_description": description, "reason": reason}
                )
                episode_governance[record.episode_uid] = {
                    "attributes": {},
                    "scores": {},
                    "tags": ["trajectory_clustering_evaluated", "trajectory_clustering_skipped"],
                }
            else:
                groups[description].append(record)

        configs = {}
        for side, refs in self.arms.items():
            widths = [ref.end - ref.start for ref in refs.values()]
            position_width = widths[0]
            rotation_width = widths[1] if self.representation == "eef" else 0
            configs[side] = TrajectorySimilarityConfig(
                w_pos=self.w_pos,
                w_rot=self.w_rot,
                w_grip=self.w_grip,
                window=self.window,
                normalize=self.normalize,
                position_indices=tuple(range(position_width)),
                rotation_indices=tuple(range(position_width, position_width + rotation_width)),
                gripper_indices=tuple(range(position_width + rotation_width, sum(widths))),
                rotation_mode=self.rotation_mode,
                euler_order=self.euler_order,
            )

        summaries, skipped = [], []
        with tempfile.TemporaryDirectory(prefix="recipe-trajectory-clustering-") as temporary:
            root = Path(temporary)
            for description, records in sorted(groups.items()):
                key = _task_key(description)
                members, trajectories = [], []
                for record in records:
                    try:
                        loaded = self._load_trajectories(record, stores)
                    except (OSError, ValueError, TypeError, DataInvariantError) as error:
                        diagnostics.append(
                            {
                                **_identity(record),
                                "task_description": description,
                                "reason": str(error),
                            }
                        )
                        episode_governance[record.episode_uid] = {
                            "attributes": {},
                            "scores": {},
                            "tags": [
                                "trajectory_clustering_evaluated",
                                "trajectory_clustering_skipped",
                            ],
                        }
                        continue
                    members.append(record)
                    trajectories.append(loaded)
                if len(members) < 2:
                    for record in members:
                        episode_governance[record.episode_uid] = {
                            "attributes": {},
                            "scores": {},
                            "tags": [
                                "trajectory_clustering_evaluated",
                                "trajectory_clustering_skipped",
                            ],
                        }
                    skipped.append(
                        {
                            "task_description": description,
                            "task_key": key,
                            "episode_count": len(members),
                            "reason": "fewer than two valid trajectories",
                        }
                    )
                    continue
                ids = [record.source_ref.source_order for record in members]
                uids = [record.episode_uid for record in members]
                matrix = np.zeros((len(members), len(members)), dtype=np.float64)
                try:
                    for side, config in configs.items():
                        matrix += _distance_matrix(
                            [item[side] for item in trajectories], config, self.n_jobs
                        )
                    result = build_cluster_report(
                        matrix,
                        ids,
                        n_clusters=self.n_clusters or None,
                        cluster_method=self.cluster_method,
                        linkage_method=self.linkage_method,
                        recursive=self.recursive,
                        max_depth=self.max_depth,
                        min_cluster_size=self.min_cluster_size,
                        min_rel_gap=self.min_rel_gap,
                    )
                except (ValueError, DataInvariantError) as error:
                    raise DataInvariantError(
                        f"trajectory_clustering task {description!r} ({key}) "
                        f"in {task.manifest.dataset_uri}: {error}"
                    ) from error
                report = _public_report(result.report, members)
                report.update(
                    task_description=description,
                    task_key=key,
                    dataset_uri=task.manifest.dataset_uri,
                )
                _record_cluster_governance(
                    episode_governance,
                    members=members,
                    matrix=matrix,
                    result=result,
                    report=report,
                    task_key=key,
                )
                directory = root / key
                directory.mkdir()
                np.savez_compressed(
                    directory / "distance_matrix.npz",
                    distance_matrix=matrix,
                    episode_ids=np.asarray(ids),
                    episode_uids=np.asarray(uids),
                )
                _write_json(
                    directory / "distance_matrix.json",
                    {
                        "task_description": description,
                        "task_key": key,
                        "episode_ids": ids,
                        "episode_uids": uids,
                        "distance_matrix": matrix.tolist(),
                        "distance_stats": report["distance_stats"],
                    },
                )
                _write_json(directory / "cluster_results.json", report)
                cluster_counts = {
                    name: len(report[name]["clusters"])
                    for name in ("hierarchical", "kmedoids")
                    if name in report
                }
                if "n_leaf_clusters" in report:
                    cluster_counts["recursive"] = report["n_leaf_clusters"]
                summaries.append(
                    {
                        "task_description": description,
                        "task_key": key,
                        "episode_count": len(members),
                        "distance_stats": report["distance_stats"],
                        "cluster_counts": cluster_counts,
                        "representatives": report["cluster_representation"],
                    }
                )
                if self.visualization:
                    plot_distance_heatmap(
                        matrix, ids, result.primary_labels, directory / "distance_heatmap.png"
                    )
                    if result.linkage_matrix is not None:
                        plot_dendrogram(
                            result.linkage_matrix,
                            ids,
                            report["n_clusters"],
                            directory / "dendrogram.png",
                        )
                    if len(result.primary_labels):
                        plot_mds_embedding(
                            matrix, ids, result.primary_labels, directory / "mds_embedding.png"
                        )
            if not summaries:
                raise DataInvariantError(
                    f"trajectory_clustering: no valid task groups in {task.manifest.dataset_uri}; "
                    f"skipped={skipped}; diagnostics={diagnostics}"
                )
            _write_json(
                root / "task_per_episode.json",
                {"dataset_uri": task.manifest.dataset_uri, "episodes": task_per_episode},
            )
            try:
                artifacts = publish_operator_files(
                    {
                        path.relative_to(root).as_posix(): path
                        for path in root.rglob("*")
                        if path.is_file()
                    },
                    store,
                )
            except ValueError as error:
                raise ConfigurationError(
                    f"trajectory_clustering artifact publication: {error}"
                ) from error
        return {
            "success": True,
            "task_count": len(summaries),
            "episode_count": sum(item["episode_count"] for item in summaries),
            "tasks": summaries,
            "skipped_groups": skipped,
            "diagnostics": diagnostics,
            "episode_governance": episode_governance,
            "artifacts": artifacts,
        }

    def _load_trajectories(
        self, record: AggregateEpisodeRecord, stores: StoreSet | None
    ) -> dict[str, Any]:
        try:
            import numpy as np
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as error:
            raise ConfigurationError("trajectory_clustering requires the lerobot extra") from error
        source = record.source_ref
        if source.data_path is None:
            raise DataInvariantError("missing source_ref.data_path")
        relative = validate_relative_key(source.data_path)
        uri = (
            source.dataset_uri.rstrip("/")
            + "/"
            + (quote(relative, safe="/") if urlsplit(source.dataset_uri).scheme else relative)
        )
        fields = {ref.field for refs in self.arms.values() for ref in refs.values()}
        columns = {}
        for field in sorted(fields):
            candidates = [
                raw for raw, unified in record.source_to_episode_fields.items() if unified == field
            ]
            if len(candidates) > 1:
                raise DataInvariantError(f"ambiguous source mapping for {field}")
            columns[field] = candidates[0] if candidates else field
        with materialize_input_file(uri, stores) as path:
            table = pq.read_table(path, columns=sorted(set(columns.values())))
        arrays = {}
        for column in sorted(set(columns.values())):
            values = table[column]
            kind = values.type
            if not (
                pa.types.is_list(kind)
                or pa.types.is_large_list(kind)
                or pa.types.is_fixed_size_list(kind)
            ) or not (
                pa.types.is_integer(kind.value_type) or pa.types.is_floating(kind.value_type)
            ):
                raise DataInvariantError(f"trajectory column {column} must contain numeric lists")
            array = np.asarray(values.to_pylist(), dtype=np.float64)
            if array.ndim != 2 or not len(array) or not np.isfinite(array).all():
                raise DataInvariantError(
                    f"trajectory column {column} must be a non-empty finite 2D array"
                )
            arrays[column] = array
        trajectories = {}
        for side, refs in self.arms.items():
            parts = [ref.select(arrays[columns[ref.field]]) for ref in refs.values()]
            if len({len(part) for part in parts}) != 1:
                raise DataInvariantError(f"{side} trajectory component frame counts differ")
            trajectories[side] = np.concatenate(parts, axis=1)
        return trajectories


def _identity(record: AggregateEpisodeRecord) -> dict[str, Any]:
    return {"source_order": record.source_ref.source_order, "episode_uid": record.episode_uid}


def _task_key(description: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z._-]+", "-", description).strip("-._") or "task"
    digest = hashlib.sha256(description.encode("utf-8")).hexdigest()[:10]
    return f"{slug[:80]}-{digest}"


def _pair_distance(i: int, j: int, first: Any, second: Any, config: Any) -> tuple[int, int, float]:
    result = compute_trajectory_similarity(first, second, config)
    distance = result.normalized_distance
    if not result.valid or not math.isfinite(distance) or distance < 0:
        raise DataInvariantError(f"invalid DTW pair ({i}, {j}): {result.message}")
    return i, j, distance


def _distance_matrix(trajectories: list[Any], config: Any, n_jobs: int) -> Any:
    import numpy as np

    if len({trajectory.shape[1] for trajectory in trajectories}) != 1:
        raise DataInvariantError("canonical trajectory dimensions differ within task group")
    matrix = np.zeros((len(trajectories), len(trajectories)), dtype=np.float64)
    pairs = combinations(range(len(trajectories)), 2)
    if n_jobs == 1:
        for i, j in pairs:
            _, _, distance = _pair_distance(i, j, trajectories[i], trajectories[j], config)
            matrix[i, j] = matrix[j, i] = distance
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            # ponytail: O(N²) queued pairs; bound submissions if large groups exhaust memory.
            futures = [
                pool.submit(_pair_distance, i, j, trajectories[i], trajectories[j], config)
                for i, j in pairs
            ]
            for future in as_completed(futures):
                i, j, distance = future.result()
                matrix[i, j] = matrix[j, i] = distance
    return matrix


def _record_cluster_governance(
    patches: dict[str, dict[str, object]],
    *,
    members: list[AggregateEpisodeRecord],
    matrix: Any,
    result: Any,
    report: Mapping[str, Any],
    task_key: str,
) -> None:
    index_by_uid = {record.episode_uid: index for index, record in enumerate(members)}
    recursive_clusters = result.report.get("episode_to_cluster", {})
    labels = result.primary_labels.tolist()
    for index, record in enumerate(members):
        cluster = str(recursive_clusters.get(str(record.source_ref.source_order), labels[index]))
        representative: Mapping[str, Any] | None = None
        kmedoids = report.get("kmedoids")
        if isinstance(kmedoids, Mapping):
            clusters = kmedoids.get("clusters", {})
            details = clusters.get(cluster) if isinstance(clusters, Mapping) else None
            if isinstance(details, Mapping) and isinstance(details.get("medoid"), Mapping):
                representative = details["medoid"]
        if representative is None:
            representatives = report.get("cluster_representation", {})
            candidate = (
                representatives.get(cluster) if isinstance(representatives, Mapping) else None
            )
            if isinstance(candidate, Mapping):
                representative = candidate
        representative_uid = (
            representative.get("episode_uid") if representative is not None else None
        )
        representative_index = (
            index_by_uid.get(representative_uid) if isinstance(representative_uid, str) else None
        )
        tags = ["trajectory_clustering_evaluated", "trajectory_clustered"]
        if representative_uid == record.episode_uid:
            tags.append("trajectory_cluster_representative")
        patches[record.episode_uid] = {
            "attributes": {
                "trajectory_cluster_id": f"{task_key}:{cluster}",
            },
            "scores": (
                {}
                if representative_index is None
                else {
                    "trajectory_distance_to_representative": float(
                        matrix[index, representative_index]
                    )
                }
            ),
            "tags": tags,
        }


def _public_report(report: dict[str, Any], members: list[AggregateEpisodeRecord]) -> dict[str, Any]:
    identities = {record.source_ref.source_order: _identity(record) for record in members}
    public: dict[str, Any] = _finite_json(report)
    public["episodes"] = list(identities.values())
    # FineVLA's strings encode source orders, not source file paths.
    representatives = {
        cluster: identities[int(value.rsplit("/", 1)[-1])]
        for cluster, value in report.get("cluster_representation", {}).items()
    }
    if "kmedoids" in public:
        for cluster, details in public["kmedoids"]["clusters"].items():
            details["medoid"] = identities[details["medoid_episode"]]
            if "cluster_representation" not in report:
                representatives[cluster] = details["medoid"]
    public["cluster_representation"] = representatives
    return public


def _finite_json(value: Any) -> Any:
    """Serialize non-finite auto-k diagnostics only after core selection finishes."""
    if isinstance(value, dict):
        return {str(key): _finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False), encoding="utf-8"
    )


def _load_diversity(*, visualization: bool) -> tuple[Any, Any, Any]:
    try:
        mds = import_module("sklearn.manifold").MDS

        if not visualization:
            return None, None, mds
        matplotlib = import_module("matplotlib")

        matplotlib.use("Agg")
        plt = import_module("matplotlib.pyplot")
        sns = import_module("seaborn")
    except ImportError as error:
        raise ConfigurationError(
            "trajectory_clustering visualization/Ward requires the diversity extra"
        ) from error
    return plt, sns, mds


def plot_distance_heatmap(
    matrix: Any, episode_ids: list[int], labels: Any, output_path: Path
) -> None:
    import numpy as np

    plt, sns, _ = _load_diversity(visualization=True)
    order = np.argsort(labels) if len(labels) else np.arange(len(episode_ids))
    sorted_ids = [episode_ids[i] for i in order]
    fig, ax = plt.subplots(figsize=(12, 10))
    try:
        sns.heatmap(
            matrix[np.ix_(order, order)],
            ax=ax,
            cmap="YlOrRd",
            xticklabels=sorted_ids,
            yticklabels=sorted_ids,
        )
        ax.set(title="Trajectory DTW Distance Matrix", xlabel="Episode ID", ylabel="Episode ID")
        ticks = range(0, len(sorted_ids), max(1, len(sorted_ids) // 20))
        ax.set_xticks(ticks, [sorted_ids[i] for i in ticks], rotation=45, fontsize=7)
        ax.set_yticks(ticks, [sorted_ids[i] for i in ticks], fontsize=7)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)


def plot_dendrogram(
    linkage_matrix: Any, episode_ids: list[int], n_clusters: int, output_path: Path
) -> None:
    from scipy.cluster.hierarchy import dendrogram

    plt, _, _ = _load_diversity(visualization=True)
    fig, ax = plt.subplots(figsize=(max(14, len(episode_ids) * 0.2), 6))
    try:
        dendrogram(
            linkage_matrix,
            labels=[str(ep) for ep in episode_ids],
            color_threshold=linkage_matrix[-(n_clusters - 1), 2] if n_clusters > 1 else 0,
            leaf_rotation=90,
            leaf_font_size=7,
            ax=ax,
        )
        ax.set(
            title=f"Hierarchical Clustering Dendrogram (k={n_clusters})",
            xlabel="Episode ID",
            ylabel="Distance",
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)


def plot_mds_embedding(matrix: Any, episode_ids: list[int], labels: Any, output_path: Path) -> None:
    import numpy as np

    plt, _, mds = _load_diversity(visualization=True)
    coords = mds(
        n_components=2, dissimilarity="precomputed", random_state=42, normalized_stress="auto"
    ).fit_transform(matrix)
    fig, ax = plt.subplots(figsize=(10, 8))
    try:
        unique = np.unique(labels)
        cmap = plt.get_cmap("tab10", len(unique))
        for label in unique:
            mask = labels == label
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=[cmap(label - min(unique))],
                label=f"Cluster {label}",
                s=60,
                alpha=0.8,
                edgecolors="w",
                linewidth=0.5,
            )
            for index in np.flatnonzero(mask):
                ax.annotate(str(episode_ids[index]), coords[index], fontsize=6, alpha=0.7)
        ax.set(title="Trajectory MDS Embedding (2D)", xlabel="MDS-1", ylabel="MDS-2")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)


class HierarchicalResult(NamedTuple):
    labels: np.ndarray
    linkage_matrix: np.ndarray
    n_clusters: int
    auto_info: dict[str, Any]


class KMedoidsResult(NamedTuple):
    labels: np.ndarray
    medoid_indices: np.ndarray


class ClusterReportResult(NamedTuple):
    report: dict[str, Any]
    primary_labels: np.ndarray
    linkage_matrix: np.ndarray | None


def _validate_episode_ids(episode_ids: Sequence[int], count: int) -> list[int]:
    import numpy as np

    if len(episode_ids) != count:
        raise ValueError("episode IDs must match the distance matrix size")
    if any(isinstance(ep, (bool, np.bool_)) or not isinstance(ep, Integral) for ep in episode_ids):
        raise ValueError("episode IDs must be integer source orders")
    ids = [int(ep) for ep in episode_ids]
    if len(set(ids)) != count or any(ep < 0 for ep in ids):
        raise ValueError("episode IDs must be unique non-negative source orders")
    return ids


def _validate_matrix(dist_matrix: np.ndarray) -> np.ndarray:
    import numpy as np

    matrix = np.asarray(dist_matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not len(matrix):
        raise ValueError("distance matrix must be non-empty and square")
    if matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all():
        raise ValueError("distance matrix must contain finite real numbers")
    if np.any(matrix < 0):
        raise ValueError("distance matrix must be non-negative")
    if np.any(np.diag(matrix) != 0):
        raise ValueError("distance matrix must have a zero diagonal")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("distance matrix must be symmetric")
    return matrix


def _validate_count(value: object, name: str, minimum: int, maximum: int | None = None) -> None:
    import numpy as np

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(
            f"{name} must be an integer >= {minimum}"
            + (f" and <= {maximum}" if maximum is not None else "")
        )
    integer = cast(int, value)
    if integer < minimum or (maximum is not None and integer > maximum):
        raise ValueError(
            f"{name} must be an integer >= {minimum}"
            + (f" and <= {maximum}" if maximum is not None else "")
        )


def auto_select_k(
    linkage_matrix: np.ndarray, max_k: int = 10, min_k: int = 2
) -> tuple[int, dict[str, Any]]:
    """Select k from SciPy merge heights, preserving FineVLA gap diagnostics.

    This helper consumes linkage output; distance-matrix validation is performed
    by the clustering entry points before they create that linkage.
    """
    _validate_count(min_k, "min_k", 1)
    _validate_count(max_k, "max_k", 1)
    count = linkage_matrix.shape[0] + 1
    max_k = min(max_k, count - 1)
    if max_k < min_k:
        return min(min_k, count), {"note": "too few samples for auto-k"}
    heights = {
        k: float(linkage_matrix[count - k, 2])
        for k in range(min_k, max_k + 1)
        if 0 <= count - k < len(linkage_matrix)
    }
    gaps = {k: heights[k] - heights[k + 1] for k in heights if k + 1 in heights}
    relative = {
        k: gap / heights[k + 1] if heights[k + 1] > 1e-12 else float("inf")
        for k, gap in gaps.items()
    }
    if not relative:
        return min_k, {"note": "cannot compute gaps"}
    ranked = sorted(relative, key=lambda k: relative[k], reverse=True)
    best = relative[ranked[0]]
    second = relative[ranked[1]] if len(ranked) > 1 else 0.0
    confidence = best / second if second > 1e-12 else float("inf")
    return ranked[0], {
        "merge_heights": heights,
        "abs_gaps": gaps,
        "rel_gaps": {k: round(value, 4) for k, value in relative.items()},
        "ranked_k": ranked,
        "best_rel_gap": round(best, 4),
        "second_rel_gap": round(second, 4),
        "confidence_ratio": round(confidence, 2),
        "confident": confidence >= 2.0,
    }


def _build_linkage(matrix: np.ndarray, method: str) -> np.ndarray:
    import numpy as np
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    if method not in {"average", "complete", "single", "ward"}:
        raise ValueError(f"unsupported linkage method: {method}")
    if len(matrix) == 1:
        return np.empty((0, 4))
    if method == "ward":
        try:
            from sklearn.manifold import MDS
        except ImportError as exc:
            raise ConfigurationError("Ward clustering requires the diversity extra") from exc
        embedding = MDS(
            n_components=min(10, len(matrix) - 1),
            dissimilarity="precomputed",
            random_state=42,
            normalized_stress="auto",
        ).fit_transform(matrix)
        return linkage(embedding, method="ward")
    return linkage(squareform(matrix, checks=False), method=method)


def hierarchical_clustering(
    dist_matrix: np.ndarray,
    n_clusters: int | None = None,
    method: str = "average",
    max_k: int = 10,
) -> HierarchicalResult:
    """Return 1-based SciPy labels, linkage, requested/selected k and diagnostics.

    As in FineVLA, fcluster's maxclust cut may yield fewer clusters than k when
    merge heights tie. Recipe's zero-for-auto must already be translated to None.
    """
    import numpy as np
    from scipy.cluster.hierarchy import fcluster

    matrix = _validate_matrix(dist_matrix)
    if n_clusters is not None:
        _validate_count(n_clusters, "n_clusters", 1, len(matrix))
    _validate_count(max_k, "max_k", 1)
    z = _build_linkage(matrix, method)
    auto_info: dict[str, Any] = {}
    if n_clusters is None:
        n_clusters, auto_info = auto_select_k(z, max_k=max_k)
    labels = fcluster(z, t=n_clusters, criterion="maxclust") if len(matrix) > 1 else np.ones(1, int)
    return HierarchicalResult(labels, z, n_clusters, auto_info)


def kmedoids_clustering(
    dist_matrix: np.ndarray,
    n_clusters: int = 5,
    random_state: int = 42,
    *,
    force_fallback: bool = False,
) -> KMedoidsResult:
    """Prefer sklearn-extra PAM; recover import/init/fit failures with NumPy."""
    import numpy as np

    matrix = _validate_matrix(dist_matrix)
    _validate_count(n_clusters, "n_clusters", 1, len(matrix))
    if not force_fallback:
        try:
            from sklearn_extra.cluster import KMedoids

            model = KMedoids(
                n_clusters=n_clusters, metric="precomputed", random_state=random_state, method="pam"
            )
            model.fit(matrix)
            return KMedoidsResult(model.labels_, model.medoid_indices_)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "KMedoids unavailable; using NumPy fallback: %s", exc
            )
    rng = np.random.RandomState(random_state)
    medoids = rng.choice(len(matrix), size=n_clusters, replace=False)
    # ponytail: FineVLA's 300-step alternating update; use optional PAM for swap optimization.
    for _ in range(300):
        labels = np.argmin(matrix[:, medoids], axis=1)
        updated = medoids.copy()
        for cluster in range(n_clusters):
            members = np.flatnonzero(labels == cluster)
            if len(members):
                costs = matrix[np.ix_(members, members)].sum(axis=1, dtype=np.float64)
                updated[cluster] = members[np.argmin(costs)]
        if np.array_equal(updated, medoids):
            break
        medoids = updated
    return KMedoidsResult(np.argmin(matrix[:, medoids], axis=1), medoids)


def recursive_clustering(
    dist_matrix: np.ndarray,
    episode_ids: Sequence[int],
    method: str = "average",
    max_k: int = 10,
    min_cluster_size: int = 5,
    max_depth: int = 3,
    min_rel_gap: float = 0.3,
    max_leaf_clusters: int = 0,
) -> dict[str, Any]:
    """Return FineVLA's recursive tree, preserving depth-first leaf-budget behavior."""
    import numpy as np
    from scipy.cluster.hierarchy import fcluster

    matrix = _validate_matrix(dist_matrix)
    ids = _validate_episode_ids(episode_ids, len(matrix))
    _validate_count(max_k, "max_k", 1)
    _validate_count(min_cluster_size, "min_cluster_size", 1)
    _validate_count(max_depth, "max_depth", 0)
    _validate_count(max_leaf_clusters, "max_leaf_clusters", 0)
    if not np.isfinite(min_rel_gap) or min_rel_gap < 0:
        raise ValueError("min_rel_gap must be finite and non-negative")
    if method not in {"average", "complete", "single", "ward"}:
        raise ValueError(f"unsupported linkage method: {method}")
    leaf_count = 0

    def visit(distances: np.ndarray, episodes: list[int], depth: int) -> dict[str, Any]:
        nonlocal leaf_count
        count = len(episodes)
        node: dict[str, Any] = {"count": count, "episodes": episodes}
        reason = ""
        if count < min_cluster_size:
            reason = f"too_few ({count} < {min_cluster_size})"
        elif depth >= max_depth:
            reason = f"max_depth ({max_depth})"
        elif max_leaf_clusters > 0 and leaf_count >= max_leaf_clusters:
            reason = f"max_leaf_clusters ({max_leaf_clusters})"
        elif count == 1:
            reason = "singleton"
        if reason:
            leaf_count += 1
            return {**node, "leaf": True, "stop_reason": reason}

        z = _build_linkage(distances, method)
        k, info = auto_select_k(z, max_k=min(max_k, count - 1))
        gap = info.get("best_rel_gap", 0)
        if depth > 0 and gap < min_rel_gap:
            leaf_count += 1
            return {
                **node,
                "leaf": True,
                "auto_k_info": info,
                "stop_reason": f"rel_gap too small ({gap:.3f} < {min_rel_gap})",
            }
        if max_leaf_clusters > 0:
            budget = max_leaf_clusters - leaf_count
            if budget < 2:
                leaf_count += 1
                return {
                    **node,
                    "leaf": True,
                    "stop_reason": f"leaf_budget exhausted ({budget} < 2)",
                }
            k = min(k, budget)
        labels = fcluster(z, t=k, criterion="maxclust")
        children = {}
        for cid in sorted(set(int(label) for label in labels)):
            indices = np.flatnonzero(labels == cid)
            children[str(cid)] = visit(
                distances[np.ix_(indices, indices)], [episodes[i] for i in indices], depth + 1
            )
        return {**node, "leaf": False, "k": k, "auto_k_info": info, "sub_clusters": children}

    return visit(matrix, ids, 0)


def flatten_tree(tree: dict[str, Any], prefix: str = "") -> dict[str, list[int]]:
    """Flatten leaf paths; the unsplit root has path '0'."""
    if tree.get("leaf", True):
        return {prefix.rstrip(".") if prefix else "0": tree["episodes"]}
    result: dict[str, list[int]] = {}
    for cid, child in sorted(tree.get("sub_clusters", {}).items()):
        result.update(flatten_tree(child, f"{prefix}{cid}."))
    return result


def tree_to_labels(
    tree: dict[str, Any], episode_ids: Sequence[int]
) -> tuple[np.ndarray, dict[str, int]]:
    """Assign 0-based labels by sorted leaf paths, aligned with source order."""
    import numpy as np

    ids = _validate_episode_ids(episode_ids, len(episode_ids))
    flat = flatten_tree(tree)
    members = [ep for episodes in flat.values() for ep in episodes]
    _validate_episode_ids(members, len(ids))
    if set(members) != set(ids):
        raise ValueError("tree episode membership must match episode IDs")
    path_to_label = {path: i for i, path in enumerate(sorted(flat))}
    ep_to_label = {ep: path_to_label[path] for path, episodes in flat.items() for ep in episodes}
    return np.array([ep_to_label[ep] for ep in ids], dtype=int), path_to_label


def build_cluster_report(
    dist_matrix: np.ndarray,
    episode_ids: Sequence[int],
    *,
    dataset_root: str = "",
    n_clusters: int | None = None,
    cluster_method: str = "both",
    linkage_method: str = "average",
    recursive: bool = False,
    max_k: int = 10,
    min_cluster_size: int = 5,
    max_depth: int = 3,
    min_rel_gap: float = 0.3,
    max_leaf_clusters: int = 0,
    force_fallback: bool = False,
) -> ClusterReportResult:
    """Build FineVLA numerical report plus labels/linkage for caller-owned plots.

    Dataset metadata and UID mappings belong to the caller. Representative
    values retain FineVLA's dataset_root/source-order strings. Recursive mode
    ignores cluster_method; n_clusters is None for automatic selection.
    """
    import numpy as np

    matrix = _validate_matrix(dist_matrix)
    ids = _validate_episode_ids(episode_ids, len(matrix))
    if n_clusters is not None:
        _validate_count(n_clusters, "n_clusters", 1, len(matrix))
    upper = matrix[np.triu_indices_from(matrix, k=1)]
    report: dict[str, Any] = {
        "num_trajectories": len(ids),
        "distance_stats": {
            "min": float(upper.min()) if upper.size else 0.0,
            "max": float(upper.max()) if upper.size else 0.0,
            "mean": float(upper.mean()) if upper.size else 0.0,
            "std": float(upper.std()) if upper.size else 0.0,
        },
    }
    if recursive:
        tree = recursive_clustering(
            matrix,
            ids,
            method=linkage_method,
            max_k=max_k,
            min_cluster_size=min_cluster_size,
            max_depth=max_depth,
            min_rel_gap=min_rel_gap,
            max_leaf_clusters=max_leaf_clusters,
        )
        leaves = flatten_tree(tree)
        labels, _ = tree_to_labels(tree, ids)
        rng = np.random.RandomState(42)
        report.update(
            {
                "mode": "recursive",
                "n_leaf_clusters": len(leaves),
                "recursive_tree": tree,
                "leaf_clusters": {
                    p: {"count": len(eps), "episodes": eps} for p, eps in sorted(leaves.items())
                },
                "cluster_representation": {
                    p: f"{dataset_root}/{int(rng.choice(eps))}" for p, eps in sorted(leaves.items())
                },
                "episode_to_cluster": {str(ep): p for p, eps in leaves.items() for ep in eps},
            }
        )
        return ClusterReportResult(report, labels, None)

    if cluster_method not in {"hierarchical", "kmedoids", "both"}:
        raise ValueError(f"unsupported cluster_method: {cluster_method}")
    _validate_count(max_k, "max_k", 1)
    labels = np.empty(0, dtype=int)
    z = None
    info: dict[str, Any] = {}

    def cluster_details(values: np.ndarray, medoids: np.ndarray | None = None) -> dict[str, Any]:
        clusters = {}
        for cid in sorted(set(int(value) for value in values)):
            members = [ids[i] for i in np.flatnonzero(values == cid)]
            entry: dict[str, Any] = {"count": len(members), "episodes": members}
            if medoids is not None:
                entry["medoid_episode"] = ids[int(medoids[cid])]
            clusters[str(cid)] = entry
        return clusters

    if cluster_method in {"hierarchical", "both"}:
        labels, z, n_clusters, info = hierarchical_clustering(
            matrix, n_clusters=n_clusters, method=linkage_method, max_k=max_k
        )
        clusters = cluster_details(labels)
        report["hierarchical"] = {"method": linkage_method, "clusters": clusters}
        rng = np.random.RandomState(42)
        report["cluster_representation"] = {
            cid: f"{dataset_root}/{int(rng.choice(entry['episodes']))}"
            for cid, entry in clusters.items()
        }
    elif n_clusters is None:
        # K-Medoids alone still needs a valid automatic k, derived from merge heights.
        n_clusters, info = auto_select_k(_build_linkage(matrix, linkage_method), max_k=max_k)
    assert n_clusters is not None
    if cluster_method in {"kmedoids", "both"}:
        labels, medoids = kmedoids_clustering(matrix, n_clusters, force_fallback=force_fallback)
        report["kmedoids"] = {"clusters": cluster_details(labels, medoids)}
    report.update({"mode": "flat", "n_clusters": n_clusters})
    if info:
        report["auto_k_info"] = info
    return ClusterReportResult(report, labels, z)


RotationMode = Literal["quaternion", "euler", "axis_angle"]


@dataclass(frozen=True, slots=True)
class TrajectorySimilarityConfig:
    w_pos: float = 1.0
    w_rot: float = 1.0
    w_grip: float = 0.5
    window: int | None = None
    normalize: bool = True
    position_indices: tuple[int, ...] = (0, 1, 2)
    rotation_indices: tuple[int, ...] = (3, 4, 5, 6)
    gripper_indices: tuple[int, ...] = (7,)
    rotation_mode: RotationMode = "quaternion"
    euler_order: str = "xyz"


@dataclass(frozen=True, slots=True)
class TrajectorySimilarityResult:
    traj_a_shape: tuple[int, ...]
    traj_b_shape: tuple[int, ...]
    w_pos: float
    w_rot: float
    w_grip: float
    window: int | None
    normalize: bool
    position_indices: tuple[int, ...]
    rotation_indices: tuple[int, ...]
    gripper_indices: tuple[int, ...]
    rotation_mode: RotationMode
    euler_order: str
    dtw_distance: float = -1.0
    normalized_distance: float = -1.0
    path_length: int = 0
    valid: bool = False
    message: str = ""
    mean_position_cost: float = -1.0
    mean_rotation_cost: float = -1.0
    mean_gripper_cost: float = -1.0


def compute_trajectory_similarity(
    a: np.ndarray | list[list[float]],
    b: np.ndarray | list[list[float]],
    config: TrajectorySimilarityConfig,
) -> TrajectorySimilarityResult:
    """Return aidata's DTW distance and diagnostics for two feature trajectories."""
    import numpy as np

    traj_a = np.asarray(a, dtype=np.float64)
    traj_b = np.asarray(b, dtype=np.float64)
    result = TrajectorySimilarityResult(
        traj_a_shape=tuple(traj_a.shape),
        traj_b_shape=tuple(traj_b.shape),
        w_pos=config.w_pos,
        w_rot=config.w_rot,
        w_grip=config.w_grip,
        window=config.window,
        normalize=config.normalize,
        position_indices=config.position_indices,
        rotation_indices=config.rotation_indices,
        gripper_indices=config.gripper_indices,
        rotation_mode=config.rotation_mode,
        euler_order=config.euler_order,
    )
    if traj_a.ndim != 2 or traj_b.ndim != 2:
        return replace(
            result,
            message=(f"输入轨迹必须是 2 维数组，得到 traj_a={traj_a.shape}, traj_b={traj_b.shape}"),
        )
    if traj_a.shape[0] == 0 or traj_b.shape[0] == 0:
        return replace(result, message="输入轨迹长度不能为 0")
    if traj_a.shape[1] != traj_b.shape[1]:
        return replace(
            result,
            message=(f"两条轨迹特征维度不一致: traj_a={traj_a.shape}, traj_b={traj_b.shape}"),
        )
    max_index = max(
        config.position_indices + config.rotation_indices + config.gripper_indices,
        default=-1,
    )
    if max_index >= traj_a.shape[1]:
        return replace(
            result,
            message=(f"维度索引越界: 最大索引 {max_index} >= 特征维度 {traj_a.shape[1]}"),
        )
    if config.rotation_mode in {"euler", "axis_angle"} and _scipy_rotation() is None:
        return replace(
            result,
            message=f"rotation_mode={config.rotation_mode} 需要 scipy，但未安装",
        )

    try:
        position_cost = _position_cost(traj_a, traj_b, config.position_indices)
        rotation_cost = _rotation_cost(
            traj_a,
            traj_b,
            config.rotation_indices,
            config.rotation_mode,
            config.euler_order,
        )
        gripper_cost = _gripper_cost(traj_a, traj_b, config.gripper_indices)
        cost = (
            config.w_pos * position_cost
            + config.w_rot * rotation_cost
            + config.w_grip * gripper_cost
        )
        distance, dp = _dtw(cost, config.window)
        path = _backtrace(dp)
    except Exception as exc:
        return replace(result, message=f"DTW 计算异常: {exc}")

    path_array = np.asarray(path)
    path_length = len(path)
    return replace(
        result,
        dtw_distance=float(distance),
        normalized_distance=(
            float(distance / path_length) if config.normalize and path_length else float(distance)
        ),
        path_length=path_length,
        valid=True,
        message="success",
        mean_position_cost=float(position_cost[path_array[:, 0], path_array[:, 1]].mean()),
        mean_rotation_cost=float(rotation_cost[path_array[:, 0], path_array[:, 1]].mean()),
        mean_gripper_cost=float(gripper_cost[path_array[:, 0], path_array[:, 1]].mean()),
    )


def _position_cost(a: np.ndarray, b: np.ndarray, indices: tuple[int, ...]) -> np.ndarray:
    import numpy as np

    if not indices:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    return np.linalg.norm(a[:, indices][:, None, :] - b[:, indices][None, :, :], axis=2)


def _rotation_cost(
    a: np.ndarray,
    b: np.ndarray,
    indices: tuple[int, ...],
    mode: RotationMode,
    euler_order: str,
) -> np.ndarray:
    import numpy as np

    if not indices:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    first, second = a[:, indices], b[:, indices]
    if mode == "quaternion":
        return 2.0 * np.arccos(np.clip(np.abs(first @ second.T), 0.0, 1.0))
    if mode == "euler":
        rotation = _scipy_rotation()
        assert rotation is not None
        return _matrix_geodesic_cost(
            rotation.from_euler(euler_order, first, degrees=False).as_matrix(),
            rotation.from_euler(euler_order, second, degrees=False).as_matrix(),
        )
    if mode == "axis_angle":
        rotation = _scipy_rotation()
        assert rotation is not None
        return _matrix_geodesic_cost(
            rotation.from_rotvec(first).as_matrix(),
            rotation.from_rotvec(second).as_matrix(),
        )
    raise ValueError(f"不支持的 rotation_mode: {mode}")


def _matrix_geodesic_cost(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    import numpy as np

    relative = first.transpose(0, 2, 1)[:, None] @ second[None, :]
    return np.arccos(np.clip((np.trace(relative, axis1=2, axis2=3) - 1.0) / 2.0, -1.0, 1.0))


def _gripper_cost(a: np.ndarray, b: np.ndarray, indices: tuple[int, ...]) -> np.ndarray:
    import numpy as np

    if not indices:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    return np.linalg.norm(a[:, indices][:, None, :] - b[:, indices][None, :, :], axis=2)


def _dtw(cost: np.ndarray, window: int | None) -> tuple[float, np.ndarray]:
    import numpy as np

    n, m = cost.shape
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    width = None if window is None else max(window, abs(n - m))
    for i in range(1, n + 1):
        start, end = (1, m + 1) if width is None else (max(1, i - width), min(m, i + width) + 1)
        for j in range(start, end):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1])
    return float(dp[n, m]), dp


def _backtrace(dp: np.ndarray) -> list[tuple[int, int]]:
    import numpy as np

    i, j = np.subtract(dp.shape, 1)
    path: list[tuple[int, int]] = []
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            best = min(dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1])
            if best == dp[i - 1, j - 1]:
                i, j = i - 1, j - 1
            elif best == dp[i - 1, j]:
                i -= 1
            else:
                j -= 1
    return list(reversed(path))


def _scipy_rotation() -> Any:
    try:
        return import_module("scipy.spatial.transform").Rotation
    except ImportError:
        return None
