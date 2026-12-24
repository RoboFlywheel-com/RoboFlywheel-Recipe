"""Training data locators and metadata published by the existing Govern driver."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import Any, cast

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest
from recipe.common.core.registry import ComponentRegistry
from recipe.common.storage import CacheMode, OutputRouter, StorageRole, join_uri
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore
from recipe.deployment import DeploymentProfile
from recipe.govern.contracts import native_components
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.lerobot_format import LeRobotV21Format
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.readers.lerobot_remote import (
    RemoteLeRobotDatasetMetadata,
    RemoteLeRobotMetadataSnapshot,
)
from recipe.mix.selection import episode_key


def index_schema() -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            ("dataset_ordinal", pa.int32()),
            ("source_order", pa.int64()),
            ("episode_uid", pa.string()),
            ("episode_key", pa.string()),
            ("frame_count", pa.int64()),
            ("files_json", pa.string()),
        ]
    )


def _json_lines(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def _locator_metadata(
    reader: LeRobotReader,
    manifest: DatasetManifest,
    remote: Mapping[str, RemoteLeRobotDatasetMetadata],
    router: OutputRouter,
    artifacts: TrainingArtifacts,
    directory: Path,
) -> LeRobotV21Format:
    uri = manifest.dataset_uri
    if uri.startswith("file:"):
        return reader._format_for_manifest(manifest)
    frozen = remote.get(uri)
    if frozen is None:
        raise DataInvariantError(f"published Dataset is missing from frozen remote metadata: {uri}")
    target = router.resolve_cache(uri)
    if target is None or target.root != frozen.cache_root:
        raise DataInvariantError(f"remote metadata snapshot differs from Dataset mirror: {uri}")
    profile = artifacts.stores.profile
    assert profile is not None and profile.cache is not None
    # A run-scoped mirror has already been reclaimed when its Govern result is published.
    root = (
        target.root
        if profile.cache.mode is CacheMode.REUSABLE
        else directory / "metadata" / manifest.dataset_id
    )
    files = ManifestlessDatasetArtifactFileStore({uri: root})
    _, source = artifacts.stores.source_set.select_for_uri(uri)
    for ref in frozen.artifacts:
        files.acquire(ref, source_store=source)
    return LeRobotV21Format(root, dataset_uri=uri)


def prepare_inputs(
    reader: object,
    deployment: DeploymentProfile,
    artifacts: TrainingArtifacts,
    directory: Path,
    *,
    metadata_directory: Path,
    included_dataset_uris: Collection[str] | None = None,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    if not isinstance(reader, LeRobotReader):
        raise ValueError("Training Data Plan currently supports the LeRobot Reader")
    router = OutputRouter(artifacts.stores)
    reader.configure_runtime_storage(
        stores=artifacts.stores,
        router=router,
        deployment=deployment.freeze(),
    )
    snapshot_path = metadata_directory / "reader-metadata.json"
    snapshot = reader.prepared_remote_metadata
    if included_dataset_uris is None:
        snapshot = reader.prepare_remote_metadata(
            snapshot_path=snapshot_path,
            report_path=metadata_directory / "metadata-preparation.json",
        )
        included_dataset_uris = [m.dataset_uri for m in reader.discover_datasets()]
    elif reader.has_remote_inputs and snapshot is None:
        # A finalized recovery can return before the Reader binds its snapshot.
        snapshot = RemoteLeRobotMetadataSnapshot.load(snapshot_path)
    remote = {} if snapshot is None else {item.dataset_uri: item for item in snapshot.datasets}
    if snapshot is not None and dict(snapshot.source_bindings) != artifacts.stores.source_bindings(
        snapshot.input_roots
    ):
        raise DataInvariantError("remote metadata source binding changed; start a new Run")
    datasets = []
    index = directory / "inputs.jsonl"
    with index.open("wb") as output:
        for ordinal, uri in enumerate(sorted(included_dataset_uris)):
            manifest = DatasetManifest(
                LeRobotV21Format.FORMAT_NAME,
                uri,
                join_uri(uri, str(LeRobotV21Format.EPISODES_PATH)),
            )
            fmt = _locator_metadata(reader, manifest, remote, router, artifacts, directory)
            info = fmt.load_effective_info()
            info_document = fmt.load_info_document()
            info_document["total_episodes"] = info.total_episodes
            if info.total_frames is None:
                info_document.pop("total_frames", None)
            else:
                info_document["total_frames"] = info.total_frames
            metadata = [
                {"uri": join_uri(manifest.dataset_uri, str(relative))}
                for relative in fmt.REQUIRED_DISCOVERY_PATHS
            ]
            item = {
                "dataset_id": manifest.dataset_id,
                "dataset_uri": manifest.dataset_uri,
                "format_name": manifest.format_name,
                "episode_count": info.total_episodes,
                "info": info_document,
                "metadata": metadata,
            }
            datasets.append(item)
            for ref in reader.iter_episode_refs(manifest, metadata=fmt):
                files: dict[str, Any] = {
                    "data": {"uri": join_uri(manifest.dataset_uri, ref.source_ref.data_path or "")},
                    "media": {},
                }
                for view, schema in info.features.items():
                    if schema["dtype"] == "video":
                        video_relative = fmt.episode_video_path(
                            view, reader._source_episode_index(ref, info=info), info=info
                        ).relative_to(fmt.root)
                        files["media"][view] = {
                            "uri": join_uri(manifest.dataset_uri, video_relative.as_posix())
                        }
                row = {
                    "dataset_ordinal": ordinal,
                    "source_order": ref.source_ref.source_order,
                    "episode_uid": ref.episode_uid,
                    "episode_key": ref.source_ref.episode_key,
                    "frame_count": ref.frame_count,
                    "files_json": canonical_bytes(files).decode(),
                }
                line = canonical_bytes(row) + b"\n"
                output.write(line)
    return {"datasets": datasets, "index": index}


def _validate_index(refs: list[dict[str, Any]], artifacts: TrainingArtifacts) -> int:
    count = 0
    previous = None
    for row in artifacts.iter_rows(refs):
        key = episode_key(row)
        if previous is not None and key <= previous:
            raise ValueError("data index order or uniqueness invalid")
        previous = key
        count += 1
    return count


def validate_govern(receipt: Mapping[str, Any], artifacts: TrainingArtifacts) -> None:
    document = receipt["govern_receipt"]
    if (
        receipt["receipt_digest"] != digest(document)
        or document.get("schema_version") != "govern-receipt/v2"
    ):
        raise ValueError("Govern Receipt identity/schema mismatch")
    if receipt.get("complete") is not True:
        raise ValueError("Govern Receipt is not complete")
    descriptor = artifacts.read_json(receipt["data_descriptor"])
    if _validate_index(descriptor["index"], artifacts) != receipt["episode_count"]:
        raise ValueError("Govern data coverage differs")
    for output in receipt["governance"]:
        artifacts.verify(output["artifact_ref"])
        for ref in output["part_artifact_refs"]:
            artifacts.verify(ref)
    artifacts.verify(receipt["catalog"]["manifest_ref"])
    for shard in receipt["catalog"]["shards"]:
        artifacts.verify(shard["artifact_ref"])
    for ref in receipt.get("statistics", []):
        artifacts.verify(ref)
    if receipt.get("statistics_summary") is not None:
        artifacts.verify(receipt["statistics_summary"])


def _publish_data_index(
    source: dict[str, Any],
    publications: Any,
    recipe: GovernSpec,
    artifacts: TrainingArtifacts,
    prefix: str,
    registry: ComponentRegistry,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    roots = {p.dataset_id: p.dataset_root_uri for p in publications}
    datasets = []
    fields: dict[str, Any] = {}
    for spec in recipe.pipeline:
        if hasattr(spec, "type"):
            fields.update(registry.resolve_field_semantics(spec.type, spec.parameters))
    for dataset in source["datasets"]:
        item = dict(dataset)
        dataset_fields = dict(fields)
        for spec in recipe.pipeline:
            if getattr(spec, "type", "") == "field_statistics":
                statistics_fields = spec.parameters.get("dataset_fields", {}).get(
                    dataset["dataset_uri"], spec.parameters.get("fields", {})
                )
                for key, field in statistics_fields.items():
                    dataset_fields.setdefault(
                        key, {**field, "transform_digest": digest({"source_field": key, **field})}
                    )
        root = roots.get(dataset["dataset_id"], dataset["dataset_uri"])
        item["read_root_uri"] = root
        if dataset["dataset_id"] in roots:
            _, store = artifacts.stores.source_set.select_for_uri(root)
            location = store.parse_location(
                join_uri(root, "meta/info.json"), role=StorageRole.ARTIFACT
            )
            with store.open_reader(location) as stream:
                item["info"] = json.load(stream)
        for key, field in dataset_fields.items():
            feature = item["info"]["features"].get(key)
            if feature is None or feature["shape"] != [len(field["components"])]:
                raise ValueError(
                    f"statistics/semantic field is absent or has a wrong delivered dimension: {key}"
                )
        item["fields"] = dataset_fields
        for key, feature in item["info"]["features"].items():
            # Existing Evo consumers accept at most 24 components; keep larger arrays in info.
            if (
                feature["dtype"] != "video"
                and key not in item["fields"]
                and 1 <= math.prod(feature["shape"]) <= 24
            ):
                item["fields"][key] = {"components": native_components(key, feature)}
        item["metadata"] = [
            {"uri": join_uri(root, str(p))} for p in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS
        ]
        datasets.append(item)

    def rows() -> Iterator[dict[str, Any]]:
        for row in _json_lines(source["index"]):
            dataset = datasets[row["dataset_ordinal"]]
            if dataset["dataset_id"] in roots:
                info = dataset["info"]
                n = int(row["episode_key"])
                args = {"episode_index": n, "episode_chunk": n // info["chunks_size"]}
                root = dataset["read_root_uri"]
                files: dict[str, Any] = {
                    "data": {"uri": join_uri(root, info["data_path"].format(**args))},
                    "media": {},
                }
                for key, feature in info["features"].items():
                    if feature["dtype"] == "video":
                        files["media"][key] = {
                            "uri": join_uri(root, info["video_path"].format(**args, video_key=key))
                        }
                row["files_json"] = canonical_bytes(files).decode()
            yield row

    refs = artifacts.write_rows(f"{prefix}/index", rows(), index_schema())
    return datasets, refs


def publish_training_outputs(
    source: dict[str, Any],
    output: Any,
    recipe: GovernSpec,
    deployment: DeploymentProfile,
    run_id: str,
    artifacts: TrainingArtifacts,
    *,
    registry: ComponentRegistry | None = None,
) -> dict[str, Any]:
    """Publish delivered data locators before the Govern Receipt becomes visible."""
    prefix = f"govern/training/{run_id}"
    if registry is None:
        from recipe.govern.registry import create_builtin_registry

        registry = create_builtin_registry()
    datasets, index = _publish_data_index(
        source, output.dataset_publications, recipe, artifacts, prefix, registry
    )
    descriptor = artifacts.commit_json(
        f"{prefix}/data.json",
        {
            "schema_version": "1",
            "datasets": datasets,
            "index": index,
        },
    )
    statistics: list[dict[str, Any]] = []
    summary = None
    if any(getattr(stage, "type", "") == "field_statistics" for stage in recipe.pipeline):
        statistics, summary = _publish_statistics(artifacts, prefix)
    refs = [descriptor, *index, *statistics, *([] if summary is None else [summary])]
    return {
        "complete": True,
        "datasets": datasets,
        "episode_count": output.total_episodes,
        "data_descriptor": descriptor,
        "statistics": statistics,
        "statistics_summary": summary,
        "artifacts": refs,
    }


def _publish_statistics(
    artifacts: TrainingArtifacts, prefix: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    receipt = artifacts.load_key(f"{prefix}/statistics-receipt.json")
    if receipt is None or receipt.get("kind") != "statistics":
        raise ValueError("Govern finalized without committed training statistics")
    for ref in [*receipt["statistics"], receipt["summary"]]:
        artifacts.verify(ref)
    return receipt["statistics"], receipt["summary"]


def publish_statistics_results(
    results: Any, manifests: Any, artifacts: TrainingArtifacts, run_id: str
) -> None:
    """Publish from the result index before Runtime finalizes/reclaims its checkpoint."""
    import pyarrow as pa

    from recipe.common.sorting import external_sort
    from recipe.common.statistics import merge_statistics

    prefix = f"govern/training/{run_id}"
    ordinals = {manifest.dataset_uri: i for i, manifest in enumerate(manifests)}

    def rows() -> Iterator[dict[str, Any]]:
        for result in results:
            for episode in result.aggregate_episodes:
                fields = {}
                reports = cast(dict[str, Any], episode.to_dict()["operator_results"])
                for name, report in reports.items():
                    if name == "field_statistics" or name.endswith(".field_statistics"):
                        fields.update(report["fields"])
                if not fields:
                    if episode.activity.value == "active":
                        raise ValueError(f"active Episode lacks statistics: {episode.episode_uid}")
                    continue
                yield {
                    "dataset_ordinal": ordinals[episode.source_ref.dataset_uri],
                    "source_order": episode.source_ref.source_order,
                    "episode_uid": episode.episode_uid,
                    "fields_json": canonical_bytes(fields).decode(),
                }

    totals: dict[str, Any] = {}
    count = 0

    def ordered_rows() -> Iterator[dict[str, Any]]:
        nonlocal count
        previous = None
        for row in external_sort(
            rows(), key=episode_key, scratch=artifacts.scratch, resources=artifacts.resources
        ):
            key = episode_key(row)
            if previous is not None and key <= previous:
                raise ValueError("duplicate statistics Episode")
            previous = key
            count += 1
            for name, stats in json.loads(row["fields_json"]).items():
                group = f"{row['dataset_ordinal']}:{name}"
                totals[group] = {**stats, **merge_statistics(totals.get(group), stats)}
            yield row

    schema = pa.schema(
        [
            ("dataset_ordinal", pa.int32()),
            ("source_order", pa.int64()),
            ("episode_uid", pa.string()),
            ("fields_json", pa.string()),
        ]
    )
    refs = artifacts.write_rows(f"{prefix}/statistics", ordered_rows(), schema)
    summary = artifacts.commit_json(
        f"{prefix}/statistics.json",
        {
            "episode_count": count,
            "fields": totals,
            "standard_deviation": "population",
        },
    )
    artifacts.commit_receipt(
        f"{prefix}/statistics-receipt.json",
        {
            "kind": "statistics",
            "statistics": refs,
            "summary": summary,
        },
    )
