from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.collection_fixtures import load_test_collection
from tests.stage_fixtures.example_dataset import ExampleDatasetOutputOperator
from tests.storage_fakes import FakeOssTransport

import recipe.govern.materialization as materialization_module
import recipe.govern.stages.datasets.publication as publication_module
from recipe.common.core import (
    DatasetOutputDescriptor,
    DatasetOutputKind,
    DatasetOutputValue,
    DatasetSourcePassthrough,
    DatasetWriteMode,
    Episode,
    EpisodeDataError,
    EpisodeRef,
    EpisodeTask,
    GovernanceOutcome,
)
from recipe.common.core.dataset_outputs import DatasetOutputFallback
from recipe.common.core.errors import ContractError, DataInvariantError, DatasetPublicationHardError
from recipe.common.media.store import DatasetMirrorMediaFileStore
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    OssArtifactStore,
    OutputKind,
    OutputRouter,
    PosixArtifactStore,
    ResolvedOutputTarget,
    RetryableStorageError,
    StorageBackend,
    StoragePreconditionFailedError,
    StorageProfile,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore
from recipe.govern.governance import GovernanceFormat, read_governance_file, write_governance_file
from recipe.govern.materialization import (
    DatasetMaterializationFormat,
    DatasetMaterializationPlan,
    DatasetPublicationResult,
    DatasetPublisher,
    FrozenStageOutput,
    LeRobotV21MaterializationFormat,
    MaterializationEpisodePlan,
)
from recipe.govern.pipeline.dataset_publication_index import DatasetPublicationIndex
from recipe.govern.stages.datasets.publication import (
    EpisodeDatasetSink,
    _DatasetWorkerPlan,
    _stage_media_outputs,
)
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.readers.lerobot_repeat_benchmark import LeRobotRepeatBenchmarkReader
from recipe.govern.stages.writers import GovernanceSidecarWriter

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def _source_root() -> Path:
    return (load_test_collection() / "lerobot_sample_dataset").resolve()


def _minimal_lerobot_source(
    root: Path, *, episode_count: int = 1, with_video: bool = False
) -> None:
    meta = root / "meta"
    data = root / "data/chunk-000"
    meta.mkdir(parents=True)
    data.mkdir(parents=True)
    features = {
        name: {"dtype": dtype, "shape": [1], "names": None}
        for name, dtype in (
            ("episode_index", "int64"),
            ("frame_index", "int64"),
            ("index", "int64"),
            ("task_index", "int64"),
            ("timestamp", "float32"),
        )
    }
    if with_video:
        features["observation.images.source"] = {
            "dtype": "video",
            "shape": [2, 2, 3],
            "names": ["height", "width", "channels"],
            "video_info": {"video.fps": 10, "video.codec": "mp4v", "has_audio": False},
        }
    info = {
        "codebase_version": "v2.1",
        "total_episodes": episode_count,
        "total_frames": 2 * episode_count,
        "total_tasks": 1,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 10,
        "splits": {"train": f"0:{episode_count}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            if with_video
            else None
        ),
        "total_videos": episode_count if with_video else 0,
        "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": index, "tasks": ["task"], "length": 2}) + "\n"
            for index in range(episode_count)
        ),
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "task"}) + "\n", encoding="utf-8"
    )
    for index in range(episode_count):
        pq.write_table(
            pa.table(
                {
                    "episode_index": pa.array([index, index], type=pa.int64()),
                    "frame_index": pa.array([0, 1], type=pa.int64()),
                    "index": pa.array([2 * index, 2 * index + 1], type=pa.int64()),
                    "task_index": pa.array([0, 0], type=pa.int64()),
                    "timestamp": pa.array([0.0, 0.1], type=pa.float32()),
                }
            ),
            data / f"episode_{index:06d}.parquet",
        )
        if with_video:
            video = root / "videos/chunk-000/observation.images.source"
            video.mkdir(parents=True, exist_ok=True)
            (video / f"episode_{index:06d}.mp4").write_bytes(b"source-video")


def _prepared() -> tuple[
    LeRobotReader,
    object,
    LeRobotV21MaterializationFormat,
    DatasetMaterializationPlan,
]:
    reader = LeRobotReader(paths=[str(_source_root())], max_episodes_per_task=1)
    dataset = reader.build_task_plans()[0]
    format = LeRobotV21MaterializationFormat(_source_root())
    outputs = tuple(
        FrozenStageOutput.create(
            stage_name="example_dataset_output",
            implementation="tests.ExampleDatasetOutputOperator",
            descriptor=descriptor,
        )
        for descriptor in ExampleDatasetOutputOperator.DATASET_OUTPUTS
    )
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)
    plan = format.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=outputs)
    return reader, dataset, format, plan


@pytest.mark.parametrize(
    ("dataset_name", "source_video_key"),
    [
        ("lerobot_sample_dataset", "observation.images.cam_high"),
        ("lerobot_pusht", "observation.image"),
    ],
)
def test_example_media_schema_resolves_from_one_frozen_source_candidate(
    dataset_name: str,
    source_video_key: str,
) -> None:
    source_root = load_test_collection() / dataset_name
    reader = LeRobotReader(paths=[str(source_root)], max_episodes_per_task=1000)
    dataset = reader.build_task_plans()[0]
    format = LeRobotV21MaterializationFormat(source_root)
    outputs = tuple(
        FrozenStageOutput.create(
            stage_name="example_dataset_output",
            implementation="tests.ExampleDatasetOutputOperator",
            descriptor=descriptor,
        )
        for descriptor in ExampleDatasetOutputOperator.DATASET_OUTPUTS
    )
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)

    plan = format.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=outputs)

    expected = format.source.load_info().features[source_video_key]
    derived = plan.target_info["features"]["observation.images.roboflywheel_derived"]
    assert derived == expected
    resolved = {item.descriptor.key: item.descriptor for item in plan.outputs}
    assert resolved["observation.images.roboflywheel_derived"].schema == expected


def test_source_derived_media_schema_rejects_ambiguous_candidates() -> None:
    reader, dataset, format, _ = _prepared()
    descriptor = DatasetOutputDescriptor(
        key="observation.images.ambiguous",
        schema={
            "dtype": "video",
            "source_feature_candidates": [
                "observation.images.cam_high",
                "observation.images.cam_wrist",
            ],
        },
        kind=DatasetOutputKind.MEDIA,
        write_mode=DatasetWriteMode.ADD,
    )
    output = FrozenStageOutput.create(
        stage_name="ambiguous",
        implementation="tests.Ambiguous",
        descriptor=descriptor,
    )
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)  # type: ignore[attr-defined]

    with pytest.raises(ContractError, match="exactly one matching source feature"):
        format.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=(output,))  # type: ignore[attr-defined]
    del reader


def test_source_derived_media_schema_translates_legacy_info_to_video_info() -> None:
    descriptor = next(
        item
        for item in ExampleDatasetOutputOperator.DATASET_OUTPUTS
        if item.kind is DatasetOutputKind.MEDIA
    )
    legacy_schema = {
        "dtype": "video",
        "shape": [720, 1280, 3],
        "names": ["height", "width", "channels"],
        "info": {"video.fps": 15, "video.codec": "av1", "has_audio": False},
    }

    resolved = materialization_module._resolve_lerobot_descriptor(
        descriptor,
        {"observation.images.head_rgb": legacy_schema},
    )

    assert resolved.schema["video_info"] == legacy_schema["info"]
    assert "info" not in resolved.schema
    assert resolved.schema["shape"] == legacy_schema["shape"]

    with_fallback = materialization_module._resolve_lerobot_fallback(
        resolved,
        {"observation.images.head_rgb": legacy_schema},
    )
    assert with_fallback.fallback is not None
    assert with_fallback.fallback.source_keys == ("observation.images.head_rgb",)


def _episode_outputs(
    reader: LeRobotReader, dataset: object
) -> dict[str, tuple[DatasetOutputValue, ...]]:
    operator = ExampleDatasetOutputOperator()
    operator._registered_dataset_outputs = operator.DATASET_OUTPUTS
    result = {}
    for task in dataset.tasks:  # type: ignore[attr-defined]
        loaded = reader.read_episode_task(task)
        operator.process(loaded)
        episode = loaded.episodes[0]
        result[episode.episode_uid] = tuple(episode.dataset_outputs.values())
    return result


def _target(source_root: Path, publication_root: Path, *, run_id: str = "run-1"):
    publication_root.mkdir(exist_ok=True)
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": source_root.parent.as_uri(),
                    "scope": "cluster_shared",
                },
                "publication": {
                    "provider": "posix",
                    "root_uri": publication_root.as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [{"source_root_uri": source_root.parent.as_uri()}],
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    stores = StoreSet(
        {
            "source": PosixArtifactStore(source_root.parent, scope=StorageScope.CLUSTER_SHARED),
            "publication": PosixArtifactStore(publication_root, scope=StorageScope.CLUSTER_SHARED),
        },
        profile=profile,
    )
    plan = OutputRouter(stores).compile_for_datasets(
        (source_root.as_uri(),), include_dataset=True, run_id=run_id
    )
    return plan.for_dataset(source_root.as_uri()).require(OutputKind.DATASET)


def _configured_sink(
    *,
    source: Path,
    plan: DatasetMaterializationPlan,
    publication_root: Path,
    run_id: str = "run-1",
) -> tuple[EpisodeDatasetSink, ResolvedOutputTarget]:
    target = _target(source, publication_root, run_id=run_id)
    assert isinstance(target.store, PosixArtifactStore)
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": source.parent.as_uri(),
                    "scope": "cluster_shared",
                },
                "publication": {
                    "provider": "posix",
                    "root_uri": publication_root.as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [{"source_root_uri": source.parent.as_uri()}],
            "publication": {"mode": "unified", "store": "publication"},
            "cache": {
                "local_root": str(publication_root.parent / "worker-cache"),
                "scope": "node_local",
            },
        }
    )
    sink = EpisodeDatasetSink()
    sink._configured = True
    sink._run_id = run_id
    sink._plans = {
        source.as_uri(): _DatasetWorkerPlan(
            plan=replace(plan, episodes=(), early_metadata=(), discovery_metadata=()),
            materializer=LeRobotV21MaterializationFormat(source),
            source_info=LeRobotV21MaterializationFormat(source).source.load_info(),
        )
    }
    sink._stores = StoreSet(
        {
            "source": PosixArtifactStore(source.parent, scope=StorageScope.CLUSTER_SHARED),
            "publication": target.store,
        },
        profile=profile,
    )
    return sink, target


def _publish_posix_worker(
    *,
    source: Path,
    reader: LeRobotReader,
    dataset: object,
    materializer: LeRobotV21MaterializationFormat,
    plan: DatasetMaterializationPlan,
    publication_root: Path,
    scratch_root: Path,
    run_id: str,
    episode_outputs: Mapping[str, tuple[DatasetOutputValue, ...]],
    processing_failed_episode_uids: frozenset[str] = frozenset(),
) -> tuple[DatasetPublicationResult, ResolvedOutputTarget]:
    sink, target = _configured_sink(
        source=source, plan=plan, publication_root=publication_root, run_id=run_id
    )
    sink._plans[source.as_uri()] = _DatasetWorkerPlan(
        replace(plan, episodes=(), early_metadata=(), discovery_metadata=()),
        materializer,
        materializer.source.load_info(),
    )
    publications = {}
    for task_plan in dataset.tasks:  # type: ignore[attr-defined]
        task = reader.read_episode_task(task_plan)
        for episode in task.episodes:
            episode.dataset_outputs = {
                output.key: output for output in episode_outputs.get(episode.episode_uid, ())
            }
        sink.publish_stage_media(task, stage_name="example_dataset_output")
        for result in sink.process(task).publication_results:
            publications[result.episode_uid] = result
    publication = DatasetPublisher(scratch_root=scratch_root, run_id=run_id).finalize_worker_result(
        format=materializer,
        plan=plan,
        target=target,
        publication_for_episode=lambda uid: publications[uid],
        episode_outputs=episode_outputs,
        processing_failed_episode_uids=processing_failed_episode_uids,
    )
    return publication, target


def _oss_target(source_root: Path, transport: FakeOssTransport, *, run_id: str = "run-1"):
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": source_root.parent.as_uri(),
                    "scope": "cluster_shared",
                },
                "publication": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://dataset-bucket/results",
                    "credential_profile": "unused",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "write_prefix_mode": "store_relative",
                        "write_prefixes": [
                            "datasets",
                            "collections",
                            "roboflywheel/operators",
                        ],
                    },
                },
            },
            "datasets": [{"source_root_uri": source_root.parent.as_uri()}],
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    stores = StoreSet(
        {
            "source": PosixArtifactStore(source_root.parent, scope=StorageScope.CLUSTER_SHARED),
            "publication": OssArtifactStore(
                "oss://dataset-bucket/results",
                transport=transport,
                write_prefixes=("datasets", "collections", "roboflywheel/operators"),
            ),
        },
        profile=profile,
    )
    plan = OutputRouter(stores).compile_for_datasets(
        (source_root.as_uri(),), include_dataset=True, run_id=run_id
    )
    return plan.for_dataset(source_root.as_uri()).require(OutputKind.DATASET)


def test_worker_stages_object_backed_media_with_frozen_version(tmp_path: Path) -> None:
    transport = FakeOssTransport()
    transport.put_bytes(
        bucket="source-bucket",
        key="media/derived.mp4",
        payload=b"stage-media",
        metadata={},
        forbid_overwrite=True,
        expected_etag=None,
    )
    store = OssArtifactStore("oss://source-bucket/media", transport=transport)
    location = store.parse_location(
        "oss://source-bucket/media/derived.mp4", role=StorageRole.ARTIFACT
    )
    observed = store.stat(location)
    output = DatasetOutputValue(
        key="observation.images.derived",
        stage_name="producer",
        artifact_ref=ArtifactRef(
            location=location,
            kind="media",
            size_bytes=observed.size_bytes,
            state=ArtifactState.PRESENT_UNVERIFIED,
            version=observed.version,
        ),
    )
    staged = _stage_media_outputs(
        (output,),
        root=tmp_path,
        episode_uid="episode-1",
        stores=StoreSet({"source-oss": store}),
    )
    assert staged[0].media_path is not None
    assert Path(staged[0].media_path).read_bytes() == b"stage-media"
    assert staged[0].artifact_ref is None

    transport.corrupt("source-bucket", "media/derived.mp4", b"changed", preserve_metadata=False)
    with pytest.raises(StoragePreconditionFailedError, match="version changed"):
        _stage_media_outputs(
            (output,),
            root=tmp_path,
            episode_uid="episode-1",
            stores=StoreSet({"source-oss": store}),
        )


def test_lerobot_plan_rejects_add_replace_and_duplicate_contracts() -> None:
    reader, dataset, format, _ = _prepared()
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)  # type: ignore[attr-defined]
    add_existing = FrozenStageOutput.create(
        stage_name="stage",
        implementation="tests.stage",
        descriptor=DatasetOutputDescriptor(
            key="timestamp",
            schema={"dtype": "float32", "shape": [1], "names": None},
            kind=DatasetOutputKind.NON_MEDIA,
            write_mode=DatasetWriteMode.ADD,
        ),
    )
    with pytest.raises(Exception, match="uses add"):
        format.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=(add_existing,))  # type: ignore[attr-defined]

    replace_absent = FrozenStageOutput.create(
        stage_name="stage",
        implementation="tests.stage",
        descriptor=DatasetOutputDescriptor(
            key="absent",
            schema={"dtype": "float32", "shape": [1], "names": None},
            kind=DatasetOutputKind.NON_MEDIA,
            write_mode=DatasetWriteMode.REPLACE,
        ),
    )
    with pytest.raises(Exception, match="absent"):
        format.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=(replace_absent,))  # type: ignore[attr-defined]
    del reader


def test_upsert_replaces_numeric_schema_without_copying_stale_metadata(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _minimal_lerobot_source(source, with_video=True)
    info_path = source / "meta/info.json"
    info = json.loads(info_path.read_bytes())
    info["features"]["action"] = {"dtype": "float64", "shape": [14], "names": None}
    info_path.write_text(json.dumps(info))
    for name in ("stats.json", "episodes_stats.jsonl", "schema.json"):
        (source / "meta" / name).write_text("{}\n")
    data_path = source / "data/chunk-000/episode_000000.parquet"
    original = pq.read_table(data_path).append_column(
        "action", pa.array([[1.0] * 14, [2.0] * 14], type=pa.list_(pa.float64(), 14))
    )
    pq.write_table(original, data_path)
    body = data_path.read_bytes()
    reader = LeRobotReader(paths=[str(source)])
    dataset = reader.build_task_plans()[0]
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)
    format = LeRobotV21MaterializationFormat(source)

    def stage_output(key: str) -> FrozenStageOutput:
        return FrozenStageOutput.create(
            stage_name="stage",
            implementation="tests.stage",
            descriptor=DatasetOutputDescriptor(
                key=key,
                schema={"dtype": "float32", "shape": [16], "names": None},
                kind=DatasetOutputKind.NON_MEDIA,
                write_mode=DatasetWriteMode.UPSERT,
            ),
        )

    outputs = tuple(stage_output(key) for key in ("action", "observation.state"))
    plan = format.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=outputs)
    (episode,) = plan.episodes
    assert not episode.video_keys
    assert {path.name for path, _ in plan.early_metadata}.isdisjoint(
        {"stats.json", "episodes_stats.jsonl", "schema.json"}
    )
    dest = tmp_path / "publication"
    (output,) = format.materialize_episode(
        plan,
        episode,
        tuple(
            DatasetOutputValue(key=key, stage_name="stage", value=[[3.0] * 16, [4.0] * 16])
            for key in ("action", "observation.state")
        ),
        dest,
        required_paths=frozenset({episode.data_key}),
    )
    table = pq.read_table(output)
    assert table["action"].type == table["observation.state"].type == pa.list_(pa.float32(), 16)
    assert table["action"].to_pylist() == [[3.0] * 16, [4.0] * 16]
    assert table["frame_index"].equals(original["frame_index"])
    assert data_path.read_bytes() == body
    for key in ("timestamp", "observation.images.source"):
        with pytest.raises(ContractError, match="upsert"):
            format.prepare(
                manifest=dataset.manifest, episode_refs=refs, outputs=(stage_output(key),)
            )


def test_complete_lerobot_publication_preserves_topology_and_content(tmp_path: Path) -> None:
    source = tmp_path / "source" / "dataset"
    shutil.copytree(_source_root(), source)
    reader = LeRobotReader(paths=[str(source)], max_episodes_per_task=1)
    dataset = reader.build_task_plans()[0]
    format = LeRobotV21MaterializationFormat(source)
    outputs = tuple(
        FrozenStageOutput.create(
            stage_name="example_dataset_output",
            implementation="tests.ExampleDatasetOutputOperator",
            descriptor=descriptor,
        )
        for descriptor in ExampleDatasetOutputOperator.DATASET_OUTPUTS
    )
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)
    plan = format.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=outputs)
    publication, target = _publish_posix_worker(
        source=source,
        reader=reader,
        dataset=dataset,
        materializer=format,
        plan=plan,
        publication_root=tmp_path / "publication",
        scratch_root=tmp_path / "scratch",
        run_id="run-1",
        episode_outputs=_episode_outputs(reader, dataset),
    )
    summary = publication.summary

    root = Path(unquote(urlsplit(target.root_uri).path))
    assert summary.dataset_status == "complete"
    assert summary.metadata_committed
    assert summary.declared_episode_count == summary.successful_episode_count == 2
    assert summary.required_artifact_count == summary.verified_artifact_count
    info = json.loads((root / "meta/info.json").read_text())
    assert "roboflywheel.stage_added" in info["features"]
    assert "observation.images.roboflywheel_derived" in info["features"]
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet")
    source_table = pq.read_table(source / "data/chunk-000/episode_000000.parquet")
    assert table.num_rows == source_table.num_rows == 10
    assert table["roboflywheel.stage_added"].to_pylist() == [0] * 10
    assert table["timestamp"].to_pylist() != source_table["timestamp"].to_pylist()
    assert "observation.state" not in table.column_names
    assert "action" not in table.column_names
    assert not (root / "videos/chunk-000/observation.images.cam_high/episode_000000.mp4").exists()
    assert (
        root / "videos/chunk-000/observation.images.roboflywheel_derived/episode_000000.mp4"
    ).read_bytes() == (
        source / "videos/chunk-000/observation.images.cam_high/episode_000000.mp4"
    ).read_bytes()


def test_explicit_source_passthrough_all_copies_unchanged_fields_and_video(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source" / "dataset"
    shutil.copytree(_source_root(), source)
    reader = LeRobotReader(paths=[str(source)], max_episodes_per_task=1)
    dataset = reader.build_task_plans()[0]
    format = LeRobotV21MaterializationFormat(
        source,
        source_passthrough=DatasetSourcePassthrough.ALL,
    )
    outputs = tuple(
        FrozenStageOutput.create(
            stage_name="example_dataset_output",
            implementation="tests.ExampleDatasetOutputOperator",
            descriptor=descriptor,
        )
        for descriptor in ExampleDatasetOutputOperator.DATASET_OUTPUTS
    )
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)
    plan = format.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=outputs)
    publication, target = _publish_posix_worker(
        source=source,
        reader=reader,
        dataset=dataset,
        materializer=format,
        plan=plan,
        publication_root=tmp_path / "publication",
        scratch_root=tmp_path / "scratch",
        run_id="run-all",
        episode_outputs=_episode_outputs(reader, dataset),
    )
    summary = publication.summary

    root = Path(unquote(urlsplit(target.root_uri).path))
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet")
    assert summary.dataset_status == "complete"
    assert "observation.state" in table.column_names
    assert "action" in table.column_names
    assert (
        root / "videos/chunk-000/observation.images.cam_high/episode_000000.mp4"
    ).read_bytes() == (
        source / "videos/chunk-000/observation.images.cam_high/episode_000000.mp4"
    ).read_bytes()


def test_driver_publishes_unknown_source_metadata_without_interpreting_it(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source)
    (source / "meta/extension").mkdir()
    (source / "meta/extension/custom.json").write_bytes(b'{"episode_index": 999}')
    (source / "meta/roboflywheel/governance").mkdir(parents=True)
    (source / "meta/roboflywheel/governance/old.json").write_bytes(b"private")
    reader = LeRobotReader(paths=[source])
    dataset = reader.build_task_plans()[0]
    materializer = LeRobotV21MaterializationFormat(
        source, source_passthrough=DatasetSourcePassthrough.ALL
    )
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)
    plan = materializer.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=())
    (source / "meta/extension/custom.json").write_bytes(b"changed after plan")
    publication, target = _publish_posix_worker(
        source=source,
        reader=reader,
        dataset=dataset,
        materializer=materializer,
        plan=plan,
        publication_root=tmp_path / "publication",
        scratch_root=tmp_path / "scratch",
        run_id="run-1",
        episode_outputs={},
    )
    summary = publication.summary

    root = Path(unquote(urlsplit(target.root_uri).path))
    assert summary.dataset_status == "complete"
    assert (root / "meta/extension/custom.json").read_bytes() == b'{"episode_index": 999}'
    assert not (root / "meta/roboflywheel").exists()
    assert summary.required_artifact_count == summary.verified_artifact_count


def test_source_metadata_symlink_is_rejected_during_plan_freeze(tmp_path: Path) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source)
    (source / "meta/shortcut").symlink_to(source / "meta/info.json")
    reader = LeRobotReader(paths=[source])
    dataset = reader.build_task_plans()[0]
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)

    with pytest.raises(DataInvariantError, match="regular file"):
        LeRobotV21MaterializationFormat(source).prepare(
            manifest=dataset.manifest, episode_refs=refs, outputs=()
        )


def test_sparse_worker_materializes_physical_paths_and_frame_indices(tmp_path: Path) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source, with_video=True)
    meta = source / "meta/episodes.jsonl"
    row = json.loads(meta.read_text())
    meta.write_text(json.dumps({**row, "episode_index": 2017}) + "\n")
    for old in source.rglob("episode_000000.*"):
        dest = source / str(old.relative_to(source)).replace("chunk-000", "chunk-002").replace(
            "000000.", "002017."
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        old.rename(dest)
    data = Path("data/chunk-002/episode_002017.parquet")
    video = Path("videos/chunk-002/observation.images.source/episode_002017.mp4")
    table = pq.read_table(source / data)
    for field, values in (("episode_index", [2017, 2017]), ("index", [700, 701])):
        table = table.set_column(table.schema.get_field_index(field), field, pa.array(values))
    pq.write_table(table, source / data)
    reader = LeRobotReader([source], allow_sparse_episode_indices=True)
    (dataset,) = reader.build_task_plans()
    fmt = LeRobotV21MaterializationFormat(source, source_passthrough=DatasetSourcePassthrough.ALL)
    plan = fmt.prepare(manifest=dataset.manifest, episode_refs=dataset.episode_refs, outputs=())
    publication, target = _publish_posix_worker(
        source=source,
        reader=reader,
        dataset=dataset,
        materializer=fmt,
        plan=plan,
        publication_root=tmp_path / "publication",
        scratch_root=tmp_path / "scratch",
        run_id="sparse",
        episode_outputs={},
    )
    assert publication.summary.dataset_status == "complete"
    root = Path(unquote(urlsplit(target.root_uri).path))
    assert pq.read_table(root / data).equals(table)
    assert (root / video).read_bytes() == (source / video).read_bytes()
    assert json.loads((root / "meta/episodes.jsonl").read_text())["episode_index"] == 2017


def test_worker_sink_repeat_rewrites_target_indices_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source)
    reader = LeRobotRepeatBenchmarkReader(paths=[source, source])
    dataset = reader.build_task_plans()[0]
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)
    materializer = LeRobotV21MaterializationFormat(
        source, source_passthrough=DatasetSourcePassthrough.ALL
    )
    plan = materializer.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=())
    sink, target = _configured_sink(
        source=source, plan=plan, publication_root=tmp_path / "publication"
    )
    scratch_roots: list[Path] = []
    temporary_directory = publication_module.tempfile.TemporaryDirectory

    def record_scratch(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if kwargs.get("prefix") == ".episode-dataset-sink-":
            scratch_roots.append(Path(str(kwargs["dir"])))
        return temporary_directory(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(publication_module.tempfile, "TemporaryDirectory", record_scratch)
    publications = {}
    for task in dataset.tasks:
        for result in sink.process(reader.read_episode_task(task)).publication_results:
            publications[result.episode_uid] = result
    summary = (
        DatasetPublisher(scratch_root=tmp_path / "scratch", run_id="run-1")
        .finalize_worker_result(
            format=materializer,
            plan=plan,
            target=target,
            publication_for_episode=lambda uid: publications[uid],
            episode_outputs={},
        )
        .summary
    )

    root = Path(unquote(urlsplit(target.root_uri).path))
    assert summary.dataset_status == "complete"
    assert scratch_roots == [tmp_path / "worker-cache"] * len(plan.episodes)
    assert not list((tmp_path / "worker-cache").iterdir())
    assert [item.source_episode_index for item in plan.episodes] == [0, 0]
    assert [item.global_index_start for item in plan.episodes] == [0, 2]
    assert pq.read_table(root / plan.episodes[1].data_key)["episode_index"].to_pylist() == [
        1,
        1,
    ]
    assert pq.read_table(root / plan.episodes[1].data_key)["index"].to_pylist() == [2, 3]
    target_reader = LeRobotReader(paths=[root])
    target_dataset = target_reader.build_task_plans()[0]
    assert target_dataset.manifest.expected_episode_count == 2
    assert json.loads((root / "meta/info.json").read_text())["total_frames"] == 4


def test_worker_finalizer_publishes_empty_dataset_metadata(tmp_path: Path) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source, episode_count=0)
    reader = LeRobotReader(paths=[source])
    dataset = reader.build_task_plans()[0]
    assert dataset.tasks == ()
    materializer = LeRobotV21MaterializationFormat(source)
    plan = materializer.prepare(manifest=dataset.manifest, episode_refs=(), outputs=())
    target = _target(source, tmp_path / "publication")

    summary = (
        DatasetPublisher(scratch_root=tmp_path / "scratch", run_id="run-1")
        .finalize_worker_result(
            format=materializer,
            plan=plan,
            target=target,
            publication_for_episode=lambda uid: pytest.fail(f"unexpected Episode {uid}"),
            episode_outputs={},
        )
        .summary
    )

    assert summary.dataset_status == "complete"
    assert summary.declared_episode_count == 0
    assert (Path(unquote(urlsplit(target.root_uri).path)) / "meta/info.json").is_file()


def test_worker_sink_failure_is_episode_scoped_after_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source, episode_count=2)
    reader = LeRobotReader(paths=[source], max_episodes_per_task=2)
    dataset = reader.build_task_plans()[0]
    task = reader.read_episode_task(dataset.tasks[0])
    task.episodes[0].mark_filtered("filter", "business filter")
    materializer = LeRobotV21MaterializationFormat(source)
    plan = materializer.prepare(
        manifest=dataset.manifest,
        episode_refs=tuple(item.ref for item in task.episodes),
        outputs=(),
    )
    sink, target = _configured_sink(
        source=source, plan=plan, publication_root=tmp_path / "publication"
    )
    import recipe.govern.stages.datasets.publication as publication_module

    commit = publication_module._commit_worker_file

    def fail_first(**kwargs: object) -> ArtifactRef:
        if kwargs["episode_uid"] == task.episodes[0].episode_uid:
            raise OSError("injected Episode upload failure")
        return commit(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(publication_module, "_commit_worker_file", fail_first)
    result_task = sink.process(task)
    writer = GovernanceSidecarWriter()
    writer.prepare((dataset,), run_id="run-1", governance_plan_fingerprint="a" * 64)
    written = writer.process(result_task)
    outcomes = {item.episode_uid: item.status for item in result_task.publication_results}
    published = DatasetPublisher(
        scratch_root=tmp_path / "scratch", run_id="run-1"
    ).finalize_worker_result(
        format=materializer,
        plan=plan,
        target=target,
        publication_for_episode=lambda uid: next(
            item for item in result_task.publication_results if item.episode_uid == uid
        ),
        episode_outputs={},
        processing_failed_episode_uids={task.episodes[0].episode_uid},
    )

    assert outcomes == {
        task.episodes[0].episode_uid: "failed",
        task.episodes[1].episode_uid: "committed",
    }
    assert task.episodes[0].terminal_outcome is GovernanceOutcome.FAILED
    assert [item.outcome for item in task.episodes[0].governance][-2:] == [
        GovernanceOutcome.FILTERED,
        GovernanceOutcome.FAILED,
    ]
    assert len(written.rows) == 2
    assert published.summary.dataset_status == "partial"
    assert not published.summary.metadata_committed
    assert not (Path(unquote(urlsplit(target.root_uri).path)) / "meta/info.json").exists()


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("cache_mode", ["reusable", "run_scoped"])
@pytest.mark.parametrize("fail_before_commit", [False, True])
def test_worker_sink_reuses_dataset_mirror_for_remote_source(
    tmp_path: Path,
    warm: bool,
    cache_mode: str,
    fail_before_commit: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source, with_video=True)
    reader = LeRobotReader(paths=[source])
    dataset = reader.build_task_plans()[0]
    episode = reader.read_episode_task(dataset.tasks[0]).episodes[0]
    materializer = LeRobotV21MaterializationFormat(
        source, source_passthrough=DatasetSourcePassthrough.ALL
    )
    plan = materializer.prepare(manifest=dataset.manifest, episode_refs=(episode.ref,), outputs=())
    remote_uri = "oss://source-bucket/input/dataset"
    relative = episode.source_ref.data_path
    assert relative is not None
    fake = FakeOssTransport()
    fake.put_bytes(
        bucket="source-bucket",
        key=f"input/dataset/{relative}",
        payload=(source / relative).read_bytes(),
        metadata={},
        forbid_overwrite=True,
        expected_etag=None,
    )
    video_relative = "videos/chunk-000/observation.images.source/episode_000000.mp4"
    fake.put_bytes(
        bucket="source-bucket",
        key=f"input/dataset/{video_relative}",
        payload=(source / video_relative).read_bytes(),
        metadata={},
        forbid_overwrite=True,
        expected_etag=None,
    )
    episode.ref = EpisodeRef.from_source(
        replace(episode.source_ref, dataset_uri=remote_uri),
        frame_count=episode.ref.frame_count,
        task_names=episode.ref.task_names,
    )
    remote_plan = replace(plan, dataset_uri=remote_uri)
    publication = tmp_path / "publication"
    publication.mkdir()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {"provider": "aliyun_oss", "root_uri": "oss://source-bucket/input"},
                "publication": {
                    "provider": "posix",
                    "root_uri": publication.as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [{"source_root_uri": "oss://source-bucket/input"}],
            "publication": {"mode": "unified", "store": "publication"},
            "cache": {
                "local_root": str(tmp_path / "worker-cache"),
                "scope": "node_local",
                "mode": cache_mode,
            },
            "worker_scratch_root": str(tmp_path / "worker-scratch"),
        }
    )
    sink = EpisodeDatasetSink()
    sink._configured = True
    sink._run_id = "remote-run"
    sink._plans = {
        remote_uri: _DatasetWorkerPlan(
            replace(remote_plan, episodes=(), early_metadata=(), discovery_metadata=()),
            materializer,
            materializer.source.load_info(),
        )
    }
    sink._stores = StoreSet(
        {
            "source": OssArtifactStore("oss://source-bucket/input", transport=fake),
            "publication": PosixArtifactStore(publication, scope=StorageScope.CLUSTER_SHARED),
        },
        profile=profile,
    )
    media = episode.media["observation.images.source"]
    assert isinstance(sink._stores.stores["source"], OssArtifactStore)
    media_location = sink._stores.stores["source"].parse_location(
        f"{remote_uri}/{video_relative}", role=StorageRole.ARTIFACT
    )
    episode.media["observation.images.source"] = replace(
        media, source_ref=replace(media.source_ref, location=media_location)
    )
    cache = OutputRouter(sink._stores).resolve_cache(remote_uri)
    assert cache is not None
    data_bytes = (source / relative).read_bytes()
    media_bytes = (source / video_relative).read_bytes()
    if warm:
        source_store = sink._stores.stores["source"]
        location = source_store.parse_location(
            f"{remote_uri}/{relative}", role=StorageRole.ARTIFACT
        )
        observed = source_store.stat(location)
        data_ref = ArtifactRef(
            location=location,
            kind="parquet",
            size_bytes=observed.size_bytes,
            version=observed.version,
            state=ArtifactState.PRESENT_UNVERIFIED,
        )
        ManifestlessDatasetArtifactFileStore({remote_uri: cache.root}).acquire(
            data_ref, source_store=source_store
        )
        # The media accessor and Reader must seed the same mirror used by the Sink.
        with DatasetMirrorMediaFileStore(
            {remote_uri: cache.root}, store_id="test-media", node_id="worker-1"
        ).acquire(
            episode.media["observation.images.source"].source_ref, source_store=source_store
        ) as lease:
            assert lease.path == cache.root / video_relative
    reads_before = len(fake.opened_objects)
    shutil.rmtree(source / "data")
    shutil.rmtree(source / "videos")

    if fail_before_commit:

        def fail_commit(**kwargs: object) -> ArtifactRef:
            raise OSError("injected publication failure")

        activity = episode.activity
        with monkeypatch.context() as patch:
            patch.setattr(publication_module, "_commit_worker_file", fail_commit)
            failed = sink.process(EpisodeTask.from_episodes((episode,))).publication_results[0]
        assert failed.status == "failed"
        assert (cache.root / relative).read_bytes() == data_bytes
        assert (cache.root / video_relative).read_bytes() == media_bytes
        assert not list((tmp_path / "worker-scratch").iterdir())
        episode.activity = activity

    result = sink.process(EpisodeTask.from_episodes((episode,))).publication_results[0]

    assert result.status == "committed"
    assert len(result.artifact_refs) == 2
    assert result.artifact_refs[0][1].producer is not None
    assert result.artifact_refs[0][1].producer.stage_name == "dataset_sink"
    assert episode.source_ref.data_version is not None
    assert episode.source_ref.media_refs[0][0] == video_relative
    assert {item[0] for item in result.source_objects} == {relative, video_relative}
    assert (cache.root / relative).read_bytes() == data_bytes
    assert (cache.root / video_relative).read_bytes() == media_bytes
    assert len(fake.opened_objects) - reads_before == (0 if warm else 2)
    assert Counter(key for _, key, _ in fake.opened_objects) == {
        f"input/dataset/{relative}": 1,
        f"input/dataset/{video_relative}": 1,
    }
    assert not list((tmp_path / "worker-scratch").iterdir())
    replay = sink.process(EpisodeTask.from_episodes((episode,))).publication_results[0]
    assert replay == result
    assert len(fake.opened_objects) == 2
    assert (cache.root / relative).read_bytes() == data_bytes
    assert (cache.root / video_relative).read_bytes() == media_bytes


def test_worker_sink_publishes_to_fake_oss_and_driver_commits_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source)
    (source / "meta/extension.bin").write_bytes(b"extension bytes")
    (source / "meta/roboflywheel/private").mkdir(parents=True)
    (source / "meta/roboflywheel/private/old.bin").write_bytes(b"private")
    reader = LeRobotReader(paths=[source])
    dataset = reader.build_task_plans()[0]
    task = reader.read_episode_task(dataset.tasks[0])
    materializer = LeRobotV21MaterializationFormat(source)
    plan = materializer.prepare(
        manifest=dataset.manifest, episode_refs=(task.episodes[0].ref,), outputs=()
    )
    fake = FakeOssTransport()
    upload = fake.upload_file
    attempts = 0

    def retry_payload(**kwargs: object) -> object:
        nonlocal attempts
        if str(kwargs["key"]).endswith(".parquet"):
            attempts += 1
            if attempts < 3:
                raise RetryableStorageError("injected transient upload failure")
        return upload(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(fake, "upload_file", retry_payload)
    target = _oss_target(source, fake, run_id="oss-run")
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": source.parent.as_uri(),
                    "scope": "cluster_shared",
                },
                "publication": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://dataset-bucket/results",
                },
            },
            "datasets": [{"source_root_uri": source.parent.as_uri()}],
            "publication": {"mode": "unified", "store": "publication"},
            "worker_scratch_root": str(tmp_path / "worker-scratch"),
        }
    )
    sink = EpisodeDatasetSink()
    sink._configured = True
    sink._run_id = "oss-run"
    sink._plans = {
        source.as_uri(): _DatasetWorkerPlan(
            replace(plan, episodes=(), early_metadata=(), discovery_metadata=()),
            materializer,
            materializer.source.load_info(),
        )
    }
    sink._stores = StoreSet(
        {
            "source": PosixArtifactStore(source.parent, scope=StorageScope.CLUSTER_SHARED),
            "publication": target.store,
        },
        profile=profile,
    )

    result = sink.process(task).publication_results[0]
    summary = (
        DatasetPublisher(scratch_root=tmp_path / "scratch", run_id="oss-run")
        .finalize_worker_result(
            format=materializer,
            plan=plan,
            target=target,
            publication_for_episode=lambda uid: result,
            episode_outputs={},
        )
        .summary
    )

    assert summary.dataset_status == "complete"
    assert summary.metadata_committed
    assert result.artifact_refs[0][1].location.backend is StorageBackend.OBJECT
    assert any(key.endswith("/meta/info.json") for _, key in fake.objects)
    assert any(
        key.endswith("/meta/extension.bin") and obj.payload == b"extension bytes"
        for (_, key), obj in fake.objects.items()
    )
    assert not any("/meta/roboflywheel/private/" in key for _, key in fake.objects)
    assert fake.uploaded_files[-1][1].endswith("/meta/info.json")
    assert attempts == 3

    uploaded = tuple(fake.uploaded_files)
    resumed = DatasetPublisher(scratch_root=tmp_path / "scratch", run_id="oss-run")
    resumed_summary = resumed.finalize_worker_result(
        format=materializer,
        plan=plan,
        target=target,
        publication_for_episode=lambda uid: result,
        episode_outputs={},
    ).summary
    assert resumed_summary == summary
    assert tuple(fake.uploaded_files) == uploaded


def test_direct_stage_media_ref_survives_local_file_loss_before_sink(tmp_path: Path) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source, with_video=True)
    reader = LeRobotReader(paths=[source])
    dataset = reader.build_task_plans()[0]
    task = reader.read_episode_task(dataset.tasks[0])
    schema = (
        LeRobotV21MaterializationFormat(source)
        .source.load_info()
        .features["observation.images.source"]
    )
    output = FrozenStageOutput.create(
        stage_name="producer",
        implementation="tests.Producer",
        descriptor=DatasetOutputDescriptor(
            key="observation.images.derived",
            schema=schema,
            kind=DatasetOutputKind.MEDIA,
            write_mode=DatasetWriteMode.ADD,
        ),
    )
    materializer = LeRobotV21MaterializationFormat(source)
    plan = materializer.prepare(
        manifest=dataset.manifest,
        episode_refs=(task.episodes[0].ref,),
        outputs=(output,),
    )
    sink, target = _configured_sink(
        source=source, plan=plan, publication_root=tmp_path / "publication"
    )
    local = tmp_path / "worker-a" / "generated.mp4"
    local.parent.mkdir()
    local.write_bytes(b"generated-media")
    episode = task.episodes[0]
    episode.set_dataset_output(
        "observation.images.derived", stage_name="producer", media_path=str(local)
    )

    sink.publish_stage_media(task, stage_name="producer")
    direct_ref = episode.dataset_outputs["observation.images.derived"].artifact_ref
    local.unlink()
    sink.process(task)
    summary = (
        DatasetPublisher(scratch_root=tmp_path / "scratch", run_id="run-1")
        .finalize_worker_result(
            format=materializer,
            plan=plan,
            target=target,
            publication_for_episode=lambda uid: task.publication_results[0],
            episode_outputs={episode.episode_uid: tuple(episode.dataset_outputs.values())},
        )
        .summary
    )

    assert direct_ref is not None
    assert direct_ref.producer is not None
    assert direct_ref.producer.stage_name == "producer"
    assert summary.dataset_status == "complete"

    replay = reader.read_episode_task(dataset.tasks[0])
    replay_media = tmp_path / "worker-b" / "generated.mp4"
    replay_media.parent.mkdir()
    replay_media.write_bytes(b"generated-media")
    replay.episodes[0].set_dataset_output(
        "observation.images.derived", stage_name="producer", media_path=str(replay_media)
    )
    sink.publish_stage_media(replay, stage_name="producer")
    assert replay.episodes[0].dataset_outputs["observation.images.derived"].artifact_ref == (
        direct_ref
    )

    conflicting = reader.read_episode_task(dataset.tasks[0])
    replay_media.write_bytes(b"different-media")
    conflicting.episodes[0].set_dataset_output(
        "observation.images.derived", stage_name="producer", media_path=str(replay_media)
    )
    with pytest.raises(DatasetPublicationHardError, match="identity conflicts"):
        sink.publish_stage_media(conflicting, stage_name="producer")


def test_episode_failure_uses_fallback_and_keeps_dataset_complete(tmp_path: Path) -> None:
    reader, dataset, format, plan = _prepared()

    class _FailOneEpisode(ExampleDatasetOutputOperator):
        def process_episode(self, episode: Episode) -> None:
            if episode.source_ref.source_order == 0:
                raise EpisodeDataError("injected Episode failure")
            super().process_episode(episode)

    operator = _FailOneEpisode()
    operator._registered_dataset_outputs = operator.DATASET_OUTPUTS
    episode_outputs: dict[str, tuple[DatasetOutputValue, ...]] = {}
    failed_uids: set[str] = set()
    for task in dataset.tasks:  # type: ignore[attr-defined]
        loaded = reader.read_episode_task(task)
        operator.process(loaded)
        episode = loaded.episodes[0]
        episode_outputs[episode.episode_uid] = tuple(episode.dataset_outputs.values())
        if episode.governance[-1].outcome is GovernanceOutcome.FAILED:
            failed_uids.add(episode.episode_uid)

    publication, _ = _publish_posix_worker(
        source=_source_root(),
        reader=reader,
        dataset=dataset,
        materializer=format,
        plan=plan,
        publication_root=tmp_path / "publication",
        scratch_root=tmp_path / "scratch",
        run_id="run-fallback",
        episode_outputs=episode_outputs,
        processing_failed_episode_uids=frozenset(failed_uids),
    )
    summary = publication.summary

    assert summary.dataset_status == "complete"
    assert summary.metadata_committed
    assert summary.failed_episode_count == 0
    assert summary.processing_failed_episode_count == 1
    assert summary.processing_successful_episode_count == 1
    assert summary.coverage_status == "partial"
    assert summary.fallback_episode_count == 1
    assert len(summary.fallback_records) == 3
    assert {item.episode_uid for item in summary.fallback_records} == failed_uids
    assert type(summary).from_dict(summary.to_dict()) == summary


@pytest.mark.parametrize("storage_format", [GovernanceFormat.JSONL, GovernanceFormat.PARQUET])
def test_committed_stage_media_is_attached_to_episode_governance(
    tmp_path: Path,
    storage_format: GovernanceFormat,
) -> None:
    reader, dataset, format, plan = _prepared()
    writer = GovernanceSidecarWriter()
    writer.prepare((dataset,), run_id="run-1", governance_plan_fingerprint="a" * 64)
    operator = ExampleDatasetOutputOperator()
    operator._registered_dataset_outputs = operator.DATASET_OUTPUTS
    task_results = []
    episode_outputs = {}
    for task in dataset.tasks:  # type: ignore[attr-defined]
        loaded = reader.read_episode_task(task)
        operator.process(loaded)
        task_results.append(writer.process(loaded))
        episode = loaded.episodes[0]
        episode_outputs[episode.episode_uid] = tuple(episode.dataset_outputs.values())

    publication, _ = _publish_posix_worker(
        source=_source_root(),
        reader=reader,
        dataset=dataset,
        materializer=format,
        plan=plan,
        publication_root=tmp_path / "publication",
        scratch_root=tmp_path / "scratch",
        run_id="run-1",
        episode_outputs=episode_outputs,
    )
    enriched = tuple(
        result.with_derived_artifacts(publication.derived_artifacts) for result in task_results
    )
    rows = tuple(row for result in enriched for row in result.rows)
    governance_path = tmp_path / f"governance.{storage_format.value}"
    write_governance_file(
        governance_path,
        identity=rows[0].identity,
        rows=rows,
        storage_format=storage_format,
        schema_descriptor=writer.governance_schema,
    )
    _, restored = read_governance_file(
        governance_path,
        storage_format=storage_format,
    )

    assert len(publication.derived_artifacts) == 2
    assert all(len(row.derived_artifacts) == 1 for row in restored)
    assert all(row.derived_artifacts[0].artifact_ref in row.artifact_refs for row in restored)
    assert all(
        row.derived_artifacts[0].producer.stage_name == "example_dataset_output" for row in restored
    )


def test_dataset_publication_index_streams_outputs_and_enriched_results(tmp_path: Path) -> None:
    reader, dataset, format, plan = _prepared()
    writer = GovernanceSidecarWriter()
    writer.prepare((dataset,), run_id="run-index", governance_plan_fingerprint="a" * 64)
    operator = ExampleDatasetOutputOperator()
    operator._registered_dataset_outputs = operator.DATASET_OUTPUTS
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    index = DatasetPublicationIndex(scratch)
    for task in dataset.tasks:  # type: ignore[attr-defined]
        loaded = reader.read_episode_task(task)
        operator.process(loaded)
        index.append(writer.process(loaded))

    publication, _ = _publish_posix_worker(
        source=_source_root(),
        reader=reader,
        dataset=dataset,
        materializer=format,
        plan=plan,
        publication_root=tmp_path / "publication",
        scratch_root=scratch,
        run_id="run-index",
        episode_outputs=index.outputs(dataset.manifest.dataset_uri),  # type: ignore[attr-defined]
        processing_failed_episode_uids=frozenset(index.failed(dataset.manifest.dataset_uri)),  # type: ignore[attr-defined]
    )
    index.add_derived(publication.derived_artifacts)
    enriched = tuple(index.iter_enriched_results())

    assert publication.summary.dataset_status == "complete"
    assert len(enriched) == len(dataset.tasks)  # type: ignore[attr-defined]
    assert all(row.derived_artifacts for result in enriched for row in result.rows)
    assert not list(scratch.glob(".dataset-publication-*"))


def test_publication_index_keeps_receipts_and_lineage_without_committed_values(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source" / "dataset"
    _minimal_lerobot_source(source, with_video=True)
    reader = LeRobotReader(paths=[source])
    dataset = reader.build_task_plans()[0]
    task = reader.read_episode_task(dataset.tasks[0])
    (episode,) = task.episodes
    materializer = LeRobotV21MaterializationFormat(source)
    media_schema = materializer.source.load_info().features["observation.images.source"]
    fallback = DatasetOutputFallback.constant(0.0)
    descriptors = (
        DatasetOutputDescriptor(
            "value",
            {"dtype": "float64", "shape": [1]},
            DatasetOutputKind.NON_MEDIA,
            DatasetWriteMode.ADD,
        ),
        DatasetOutputDescriptor(
            "fallback",
            {"dtype": "float64", "shape": [1]},
            DatasetOutputKind.NON_MEDIA,
            DatasetWriteMode.ADD,
            fallback=fallback,
        ),
        DatasetOutputDescriptor(
            "media",
            media_schema,
            DatasetOutputKind.MEDIA,
            DatasetWriteMode.ADD,
        ),
    )
    plan = materializer.prepare(
        manifest=dataset.manifest,
        episode_refs=(episode.ref,),
        outputs=tuple(
            FrozenStageOutput.create(
                stage_name="producer", implementation="tests.Producer", descriptor=descriptor
            )
            for descriptor in descriptors
        ),
    )
    generated = tmp_path / "generated.mp4"
    generated.write_bytes(b"derived test media")
    episode.fields["source_payload"] = [list(range(2048))] * 2
    episode.set_dataset_output("value", stage_name="producer", value=[1.25, 2.5])
    episode.set_dataset_output(
        "fallback", stage_name="producer", value=[0.0, 0.0], fallback=fallback
    )
    episode.set_dataset_output("media", stage_name="producer", media_path=str(generated))
    sink, target = _configured_sink(source=source, plan=plan, publication_root=tmp_path / "out")
    sink.publish_stage_media(task, stage_name="producer")
    outputs_before_publication = tuple(
        episode.dataset_outputs[key] for key in sorted(episode.dataset_outputs)
    )
    written = sink.process(task)
    assert not episode.fields
    assert set(episode.dataset_outputs) == {"fallback", "media"}
    writer = GovernanceSidecarWriter()
    writer.prepare((dataset,), run_id="run-1", governance_plan_fingerprint="a" * 64)
    result = writer.process(written)
    assert {item.key for item in dict(result.dataset_outputs)[episode.episode_uid]} == set(
        episode.dataset_outputs
    )

    scratch = tmp_path / "scratch"
    path = scratch / "index.sqlite3"
    index = DatasetPublicationIndex(scratch, path=path)
    index.append(
        replace(result, dataset_outputs=((episode.episode_uid, outputs_before_publication),))
    )
    index.close()

    index = DatasetPublicationIndex(scratch, path=path)
    published_outputs = index.outputs(dataset.manifest.dataset_uri)
    try:
        assert {item.key for item in published_outputs[episode.episode_uid]} == {
            "fallback",
            "media",
        }
        (reopened,) = tuple(index.iter_results())
        assert (
            dict(reopened.dataset_outputs)[episode.episode_uid]
            == published_outputs[episode.episode_uid]
        )
        assert (
            index.publication(dataset.manifest.dataset_uri, episode.episode_uid)
            == result.publication_results[0]
        )
        publication = DatasetPublisher(scratch_root=scratch, run_id="run-1").finalize_worker_result(
            format=materializer,
            plan=plan,
            target=target,
            publication_for_episode=lambda uid: index.publication(
                dataset.manifest.dataset_uri, uid
            ),
            episode_outputs=published_outputs,
        )
        assert publication.summary.dataset_status == "complete"
        assert {item.output_key for item in publication.summary.fallback_records} == {"fallback"}
        assert len(publication.derived_artifacts) == 1
        out = Path(unquote(urlsplit(target.root_uri).path))
        assert pq.read_table(out / plan.episodes[0].data_key)["value"].to_pylist() == [1.25, 2.5]
    finally:
        index.close()


def test_corrupt_dataset_result_spool_is_run_hard_failure(tmp_path: Path) -> None:
    _, _, format, plan = _prepared()
    scratch = tmp_path / "scratch"
    spool = scratch / "dataset-materialization" / "run-1" / plan.dataset_id / "result-spool.json"
    spool.parent.mkdir(parents=True)
    spool.write_text('{"schema_version":"1","records":[]}', encoding="utf-8")

    with pytest.raises(DataInvariantError, match="spool is corrupt"):
        DatasetPublisher(scratch_root=scratch, run_id="run-1").finalize_worker_result(
            format=format,
            plan=plan,
            target=_target(_source_root(), tmp_path / "publication"),
            publication_for_episode=lambda uid: pytest.fail(f"unexpected Episode {uid}"),
            episode_outputs={},
        )


def test_generic_worker_sink_and_finalizer_use_format_owned_paths(tmp_path: Path) -> None:
    source = _source_root()
    reader = LeRobotReader(paths=[str(source)], max_episodes_per_task=1)
    dataset = reader.build_task_plans()[0]
    ref = dataset.tasks[0].episode_refs[0]

    class _FakeFormat(DatasetMaterializationFormat):
        def prepare(self, *, manifest, episode_refs, outputs):  # type: ignore[no-untyped-def]
            del episode_refs, outputs
            return DatasetMaterializationPlan.create(
                format_name="fake",
                dataset_id=manifest.dataset_id,
                dataset_uri=manifest.dataset_uri,
                source_snapshot="a" * 64,
                target_info={},
                episodes=(
                    MaterializationEpisodePlan(
                        ref.episode_uid,
                        0,
                        1,
                        Path("payloads/unit.bin"),  # type: ignore[arg-type]
                        (),
                    ),
                ),
                outputs=(),
                early_metadata=((Path("manifest/header.bin"), b"header"),),  # type: ignore[arg-type]
                discovery_metadata=((Path("manifest/root.bin"), b"root"),),  # type: ignore[arg-type]
            )

        def materialize_episode(  # type: ignore[no-untyped-def]
            self, plan, episode, outputs, destination, *, required_paths
        ):
            del plan, episode, outputs
            path = destination / "payloads/unit.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"payload")
            relative = Path("payloads/unit.bin")
            return (path,) if relative in required_paths else ()

        def worker_episode_plan(self, plan, episode, *, source_info):  # type: ignore[no-untyped-def]
            del plan, source_info
            assert episode.ref.frame_count is not None
            return MaterializationEpisodePlan(
                episode.episode_uid,
                episode.source_ref.source_order,
                episode.ref.frame_count,
                PurePosixPath("payloads/unit.bin"),
                (),
            )

    fake = _FakeFormat()
    plan = fake.prepare(manifest=dataset.manifest, episode_refs=(ref,), outputs=())
    sink, target = _configured_sink(
        source=source, plan=plan, publication_root=tmp_path / "publication"
    )
    sink._plans[source.as_uri()] = _DatasetWorkerPlan(
        replace(plan, episodes=(), early_metadata=(), discovery_metadata=()), fake, None
    )
    publication = sink.process(reader.read_episode_task(dataset.tasks[0])).publication_results[0]
    summary = (
        DatasetPublisher(scratch_root=tmp_path / "scratch", run_id="run-1")
        .finalize_worker_result(
            format=fake,
            plan=plan,
            target=target,
            publication_for_episode=lambda uid: publication,
            episode_outputs={},
        )
        .summary
    )

    assert summary.dataset_status == "complete"
    from recipe.common.storage.dataset import uri_relative_to

    keys = {uri_relative_to(ref.location.uri, target.root_uri) for ref in summary.artifact_refs}
    assert keys == {"manifest/header.bin", "manifest/root.bin", "payloads/unit.bin"}


@pytest.mark.parametrize("names,values", [(None, [1.0, 2.0]), (["gripper"], [[1.0], [2.0]])])
def test_single_component_output_preserves_scalar_or_vector_shape(tmp_path, names, values):
    source = tmp_path / "source.parquet"
    target = tmp_path / "target.parquet"
    pq.write_table(pa.table({"index": [0, 1]}), source)
    descriptor = DatasetOutputDescriptor(
        key="roboflywheel.action",
        schema={"dtype": "float64", "shape": [1], "names": names},
        kind=DatasetOutputKind.NON_MEDIA,
        write_mode=DatasetWriteMode.ADD,
    )
    materialization_module._materialize_parquet(
        source,
        target,
        frame_count=2,
        context="single-component",
        descriptors={descriptor.key: descriptor},
        outputs=(DatasetOutputValue(key=descriptor.key, stage_name="transform", value=values),),
        target_features={"index": {"dtype": "int64"}, descriptor.key: descriptor.schema},
    )
    assert pq.read_table(target)[descriptor.key].to_pylist() == values


@pytest.mark.parametrize("declared_count", [1, 3])
def test_materialization_of_duplicate_source_keeps_first_and_is_strictly_valid(
    tmp_path: Path, declared_count: int
) -> None:
    source = tmp_path / "source"
    _minimal_lerobot_source(source, episode_count=2)
    path = source / "meta/episodes.jsonl"
    original_records = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in [
                original_records[0],
                {**original_records[0], "length": 99, "tasks": ["ignored"]},
                original_records[1],
            ]
        )
    )
    info_path = source / "meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(total_episodes=declared_count, total_frames=103)
    info_path.write_text(json.dumps(info))
    before = path.read_bytes(), info_path.read_bytes()
    reader = LeRobotReader([source])
    dataset = reader.build_task_plans()[0]
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)
    materializer = LeRobotV21MaterializationFormat(
        source, source_passthrough=DatasetSourcePassthrough.ALL
    )
    plan = materializer.prepare(manifest=dataset.manifest, episode_refs=refs, outputs=())
    target = tmp_path / "target"
    for relative, payload in plan.discovery_metadata:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    materializer.verify_metadata(plan, target)
    assert [
        json.loads(line) for line in (target / "meta/episodes.jsonl").read_text().splitlines()
    ] == original_records
    target_info = json.loads((target / "meta/info.json").read_text())
    assert (target_info["total_episodes"], target_info["total_frames"]) == (2, 4)
    effective = materializer.source.load_effective_info()
    for task in dataset.tasks:
        for episode in reader.read_episode_task(task).episodes:
            worker_plan = materializer.worker_episode_plan(plan, episode, source_info=effective)
            assert worker_plan.source_episode_index == episode.source_ref.source_order
    assert (path.read_bytes(), info_path.read_bytes()) == before
