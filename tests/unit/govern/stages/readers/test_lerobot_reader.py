import json
import shutil
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest
from tests.collection_fixtures import load_test_collection

from recipe.common.core import ConfigurationError, DataInvariantError
from recipe.common.core.stage import Stage, StageRole
from recipe.common.core.tasks import DatasetTask
from recipe.common.storage import ArtifactState
from recipe.govern.stages import LeRobotReader


@pytest.mark.parametrize("main_views", [[], ["a_camera", "z_camera"]])
def test_embedding_view_follows_semantic_priority_or_info_order(tmp_path, main_views):
    from tests.lerobot_test_data import write_lerobot_dataset

    from recipe.govern.stages.operators.video_embedding import video_embedding_streams

    root = tmp_path / "dataset"
    write_lerobot_dataset(root, episode_count=1, video_key="z_camera")
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["a_camera"] = info["features"]["z_camera"]
    info["total_videos"] = 2
    info_path.write_text(json.dumps(info))
    source = root / "videos/chunk-000/z_camera/episode_000000.mp4"
    target = root / "videos/chunk-000/a_camera/episode_000000.mp4"
    target.parent.mkdir(parents=True)
    target.write_bytes(source.read_bytes())
    reader = LeRobotReader(
        [root],
        semantic_map={"a_camera": "a_camera", "z_camera": "z_camera"},
    )
    semantics = {
        "dataset_semantic_parsing": {"main_video_view": [{"key_name": view} for view in main_views]}
    }
    plan = reader.enumerate_dataset(
        reader.discover_datasets()[0], dataset_operator_results=semantics
    )
    episode = reader.read_episode_task(plan.tasks[0]).episodes[0]
    expected = main_views[0] if main_views else "z_camera"
    assert tuple(episode.media) == ("z_camera", "a_camera")
    assert video_embedding_streams(episode, None) == (expected,)
    reloaded = reader.read_episode_task(plan.tasks[0]).episodes[0]
    assert video_embedding_streams(reloaded, None) == (expected,)
    assert episode.source_ref.media_refs == ()
    assert video_embedding_streams(episode, ["a_camera", "z_camera"]) == ("a_camera", "z_camera")


def write_dataset(
    root: Path,
    *,
    episode_lengths: tuple[int | None, ...] = (3, 4),
    version: str = "v2.1",
) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    info = {
        "codebase_version": version,
        "total_episodes": len(episode_lengths),
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": None,
        "fps": 30,
        "features": {},
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    records = []
    for episode_index, length in enumerate(episode_lengths):
        record: dict[str, object] = {"episode_index": episode_index, "tasks": ["test"]}
        if length is not None:
            record["length"] = length
        records.append(record)
    (meta / "episodes.jsonl").write_text(
        "".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8"
    )
    (meta / "tasks.jsonl").write_text(
        f"{json.dumps({'task_index': 0, 'task': 'test'})}\n", encoding="utf-8"
    )


def test_s1a_discovers_nested_datasets_with_stable_boundaries(tmp_path: Path) -> None:
    first = tmp_path / "z-group" / "dataset-b"
    second = tmp_path / "a-group" / "dataset-a"
    write_dataset(first)
    write_dataset(second)

    manifests = LeRobotReader([tmp_path]).discover_datasets()

    assert [manifest.dataset_uri for manifest in manifests] == sorted(
        [first.resolve().as_uri(), second.resolve().as_uri()]
    )
    assert all(manifest.expected_episode_count is None for manifest in manifests)
    assert all(
        manifest.episode_index_uri.endswith("/meta/episodes.jsonl") for manifest in manifests
    )


def test_s1a_stops_recursing_at_a_dataset_root(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    nested = outer / "nested"
    write_dataset(outer)
    write_dataset(nested)

    manifests = LeRobotReader([outer]).discover_datasets()

    assert [manifest.dataset_uri for manifest in manifests] == [outer.resolve().as_uri()]


def test_s1a_excludes_orphans_prefixed_directories_from_discovery(tmp_path: Path) -> None:
    valid = tmp_path / "valid"
    write_dataset(valid)
    (tmp_path / "_orphans" / "franka" / "data" / "chunk-000").mkdir(parents=True)
    hidden_valid = tmp_path / "group" / "_orphans-archive" / "dataset"
    write_dataset(hidden_valid)
    reader = LeRobotReader([tmp_path])
    report_path = tmp_path / "run" / "reader-discovery.json"
    reader.configure_discovery_report(report_path)

    assert [item.dataset_uri for item in reader.discover_datasets()] == [valid.resolve().as_uri()]
    report = json.loads(report_path.read_text())
    assert report["dataset_count"] == 1
    assert report["skipped_dataset_count"] == 0
    assert report["skipped_datasets"] == []


def test_s1a_discovers_each_disjoint_root_and_skips_an_empty_root(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first = first_root / "group" / "dataset"
    second = second_root / "dataset"
    write_dataset(first)
    write_dataset(second)

    manifests = LeRobotReader([second_root, first_root]).discover_datasets()

    assert [item.dataset_uri for item in manifests] == sorted(
        (first.resolve().as_uri(), second.resolve().as_uri())
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    reader = LeRobotReader([first_root, empty])
    report_path = tmp_path / "run" / "reader-discovery.json"
    reader.configure_discovery_report(report_path)
    assert [item.dataset_uri for item in reader.discover_datasets()] == [first.resolve().as_uri()]
    assert "no valid Dataset" in caplog.text
    assert json.loads(report_path.read_text())["skipped_input_roots"] == [empty.resolve().as_uri()]
    with pytest.raises(ConfigurationError, match="input roots overlap"):
        LeRobotReader([first_root, first]).discover_datasets()


@pytest.mark.parametrize("missing_file", ("info.json", "episodes.jsonl", "tasks.jsonl"))
def test_s1a_skips_incomplete_dataset_and_records_missing_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, missing_file: str
) -> None:
    valid = tmp_path / "valid"
    incomplete = tmp_path / "incomplete"
    write_dataset(valid)
    write_dataset(incomplete)
    (incomplete / "meta" / missing_file).unlink()
    reader = LeRobotReader([tmp_path])
    report_path = tmp_path / "run" / "reader-discovery.json"
    reader.configure_discovery_report(report_path)

    assert [plan.manifest.dataset_uri for plan in reader.build_task_plans()] == [
        valid.resolve().as_uri()
    ]
    report = json.loads(report_path.read_text())
    assert report["skipped_datasets"] == [
        {
            "dataset_uri": incomplete.resolve().as_uri(),
            "input_root_uri": tmp_path.resolve().as_uri(),
            "missing_paths": [f"meta/{missing_file}"],
            "reason": "missing_required_metadata",
        }
    ]
    assert incomplete.resolve().as_uri() in caplog.text


def test_s1a_skips_explicit_incomplete_dataset_if_another_root_is_valid(
    tmp_path: Path,
) -> None:
    valid = tmp_path / "valid"
    incomplete = tmp_path / "incomplete"
    write_dataset(valid)
    write_dataset(incomplete)
    (incomplete / "meta/tasks.jsonl").unlink()

    assert [
        item.dataset_uri for item in LeRobotReader([incomplete, valid]).discover_datasets()
    ] == [valid.resolve().as_uri()]
    with pytest.raises(DataInvariantError, match="across all input roots"):
        LeRobotReader([incomplete]).discover_datasets()


def test_reader_rejects_repaired_dataset_in_same_frozen_input_identity(
    tmp_path: Path,
) -> None:
    valid = tmp_path / "valid"
    incomplete = tmp_path / "incomplete"
    write_dataset(valid)
    write_dataset(incomplete)
    (incomplete / "meta/tasks.jsonl").unlink()
    source_identity = LeRobotReader([tmp_path]).freeze_task_plan().source_identity

    (incomplete / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "test"}) + "\n", encoding="utf-8"
    )

    with pytest.raises(DataInvariantError, match="Reader discovery differs"):
        LeRobotReader([tmp_path]).verify_discovery_source_identity(source_identity)


def test_driver_resolves_unknown_task_reference_without_skipping_dataset(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    valid = tmp_path / "valid"
    inconsistent = tmp_path / "inconsistent"
    write_dataset(valid)
    write_dataset(inconsistent)
    path = inconsistent / "meta/episodes.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["tasks"] = ["task with typo"]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    reader = LeRobotReader([tmp_path])
    report_path = tmp_path / "run" / "reader-discovery.json"
    reader.configure_discovery_report(report_path)
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = inconsistent / "data/chunk-000/episode_000000.parquet"
    parquet.parent.mkdir(parents=True)
    pq.write_table(pa.table({"task_index": [0]}), parquet)
    plans = reader.build_task_plans()
    assert [p.manifest.dataset_uri for p in plans] == sorted(
        [valid.resolve().as_uri(), inconsistent.resolve().as_uri()]
    )
    assert json.loads(report_path.read_text())["skipped_datasets"] == []
    assert "from Parquet" in caplog.text
    refs = [ref for plan in plans for task in plan.tasks for ref in task.episode_refs]
    assert all(ref.task_names == ("test",) and ref.task_indices == (0,) for ref in refs)
    assert len(LeRobotReader([inconsistent]).discover_datasets()) == 1


def test_s1a_reports_missing_meta_directory_when_data_chunks_identify_dataset(
    tmp_path: Path,
) -> None:
    valid = tmp_path / "valid"
    incomplete = tmp_path / "incomplete"
    write_dataset(valid)
    (incomplete / "data/chunk-000").mkdir(parents=True)
    reader = LeRobotReader([tmp_path])
    report_path = tmp_path / "run" / "reader-discovery.json"
    reader.configure_discovery_report(report_path)

    assert [item.dataset_uri for item in reader.discover_datasets()] == [valid.resolve().as_uri()]
    report = json.loads(report_path.read_text())
    assert report["skipped_datasets"][0]["missing_paths"] == [
        "meta/episodes.jsonl",
        "meta/info.json",
        "meta/tasks.jsonl",
    ]


def test_s1a_normalizes_aliases_and_deduplicates_symlinks(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    alias = tmp_path / "dataset-alias"
    write_dataset(dataset)
    alias.symlink_to(dataset, target_is_directory=True)

    manifests = LeRobotReader(
        [dataset, dataset / ".." / "dataset", alias, dataset.resolve().as_uri()]
    ).discover_datasets()

    assert len(manifests) == 1
    assert manifests[0].dataset_uri == dataset.resolve().as_uri()


def test_s1a_rejects_missing_paths_and_unbound_remote_schemes(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="does not exist"):
        LeRobotReader([tmp_path / "missing"]).discover_datasets()

    with pytest.raises(ConfigurationError, match="Runtime metadata preparation"):
        LeRobotReader(["s3://bucket/dataset"]).discover_datasets()


def test_reader_rejects_invalid_task_packing_configuration(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="max_episodes_per_task"):
        LeRobotReader([tmp_path], max_episodes_per_task=0)


def test_s1a_fails_when_no_dataset_is_found(tmp_path: Path) -> None:
    with pytest.raises(DataInvariantError, match="no LeRobot v2.1 dataset roots"):
        LeRobotReader([tmp_path]).discover_datasets()


def test_s1b_enumerates_and_packs_each_dataset_independently(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_dataset(first, episode_lengths=(3, 4, 5))
    write_dataset(second, episode_lengths=(6,))
    reader = LeRobotReader([second, first], max_episodes_per_task=2)

    plans = reader.build_task_plans()

    assert [plan.manifest.dataset_uri for plan in plans] == sorted(
        [first.resolve().as_uri(), second.resolve().as_uri()]
    )
    assert [plan.manifest.expected_episode_count for plan in plans] == [3, 1]
    assert [[len(task.episode_refs) for task in plan.tasks] for plan in plans] == [[2, 1], [1]]
    for plan in plans:
        assert all(
            ref.source_ref.dataset_uri == plan.manifest.dataset_uri
            for task in plan.tasks
            for ref in task.episode_refs
        )


def test_s1b_preserves_empty_dataset_boundary(tmp_path: Path) -> None:
    dataset = tmp_path / "empty"
    write_dataset(dataset, episode_lengths=())
    reader = LeRobotReader([dataset])

    (plan,) = reader.build_task_plans()

    assert plan.manifest.expected_episode_count == 0
    assert plan.tasks == ()
    assert plan.episode_refs == ()


def test_s1b_validates_version_before_task_creation(tmp_path: Path) -> None:
    dataset = tmp_path / "unsupported"
    write_dataset(dataset, version="v3.0")
    reader = LeRobotReader([dataset])
    (manifest,) = reader.discover_datasets()

    with pytest.raises(DataInvariantError, match="expected LeRobot v2.1"):
        reader.enumerate_dataset(manifest)


def test_s1b_requires_frame_counts_only_when_frame_limit_is_enabled(tmp_path: Path) -> None:
    dataset = tmp_path / "unknown-length"
    write_dataset(dataset, episode_lengths=(3, None))
    manifest = LeRobotReader([dataset]).discover_datasets()[0]

    plan = LeRobotReader([dataset]).enumerate_dataset(manifest)
    assert [ref.frame_count for ref in plan.episode_refs] == [3, None]

    with pytest.raises(DataInvariantError, match="requires frame_count for every episode"):
        LeRobotReader([dataset], max_frames_per_task=10).enumerate_dataset(manifest)


def write_s2_dataset(root: Path) -> None:
    write_dataset(root, episode_lengths=(2,))
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["video_path"] = (
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )
    info["features"] = {
        "observation.state": {"dtype": "float32", "shape": [2]},
        "action": {"dtype": "float32", "shape": [1]},
        "observation.images.cam": {"dtype": "video", "shape": [8, 8, 3]},
    }
    info_path.write_text(json.dumps(info), encoding="utf-8")
    data_path = root / "data/chunk-000/episode_000000.parquet"
    data_path.parent.mkdir(parents=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"task_index": [0, 0]}), data_path)
    video_path = root / "videos/chunk-000/observation.images.cam/episode_000000.mp4"
    video_path.parent.mkdir(parents=True)
    video_path.touch()


class RecordingValidator:
    def __init__(self) -> None:
        self.episode_uids: list[str] = []

    def validate(self, episode: object) -> None:
        from recipe.common.core import Episode

        assert isinstance(episode, Episode)
        self.episode_uids.append(episode.episode_uid)


def test_reader_is_a_composite_stage_with_s1a_s1b_s2_order(tmp_path: Path) -> None:
    from recipe.common.core.stage import CompositeStage, StageRole

    reader = LeRobotReader([tmp_path])

    assert isinstance(reader, CompositeStage)
    stages = reader.decompose()
    assert [stage.name for stage in stages] == [
        "lerobot_v21.discover",
        "lerobot_v21.dataset_plan",
        "lerobot_v21.expand_dataset_plan",
        "lerobot_v21.read",
    ]
    assert [stage.role for stage in stages] == [
        StageRole.SOURCE,
        StageRole.PROCESSOR,
        StageRole.PROCESSOR,
        StageRole.PROCESSOR,
    ]


def test_s2_builds_unified_episode_view_with_projection_and_media_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import recipe.govern.stages.lerobot_format as lerobot_format
    from recipe.govern.stages import LeRobotV21EpisodeData

    dataset = tmp_path / "dataset"
    write_s2_dataset(dataset)
    validator = RecordingValidator()
    reader = LeRobotReader(
        [dataset],
        semantic_map={
            "observation.state": "state",
            "action": "action",
            "observation.images.cam": "camera",
        },
        validators=[validator],
    )
    requested: list[tuple[str, ...]] = []

    def fake_read(
        path: Path,
        *,
        columns: tuple[str, ...],
        context: str,
        expected_frame_count: int | None = None,
    ) -> LeRobotV21EpisodeData:
        requested.append(columns)
        assert path.name == "episode_000000.parquet"
        assert context.startswith("ep_")
        assert expected_frame_count == 2
        return LeRobotV21EpisodeData(
            columns={
                "observation.state": [[1.0, 2.0], [3.0, 4.0]],
                "action": [[0.1], [0.2]],
            },
            frame_count=2,
        )

    monkeypatch.setattr(lerobot_format, "read_episode_parquet_columns", fake_read)
    (plan,) = reader.build_task_plans()

    loaded = reader.read_episode_task(plan.tasks[0])

    assert loaded.task_id == plan.tasks[0].task_id
    # S2 reads only task_index; state/action fields remain lazy.
    assert requested == []
    episode = loaded.episodes[0]
    assert episode.fields == {
        "state": [[1.0, 2.0], [3.0, 4.0]],
        "action": [[0.1], [0.2]],
    }
    assert requested == [("observation.state", "action")]
    assert set(episode.media) == {"observation.images.cam"}
    media = episode.media["observation.images.cam"]
    assert (
        media.source_ref.location.uri
        == (dataset / "videos/chunk-000/observation.images.cam/episode_000000.mp4")
        .resolve()
        .as_uri()
    )
    assert media.source_ref.kind == "media"
    assert media.source_ref.state is ArtifactState.PRESENT_UNVERIFIED
    assert media.materializations == ()
    assert episode.metadata == {
        "dataset_operator_results": {},
        "field_metadata": {
            "action": {"dtype": "float32", "shape": [1]},
            "state": {"dtype": "float32", "shape": [2]},
        },
        "format_name": "lerobot_v21",
        "fps": 30.0,
        "frame_count": 2,
        "media_metadata": {"observation.images.cam": {"dtype": "video", "shape": [8, 8, 3]}},
        "source_to_episode_fields": {
            "action": "action",
            "observation.images.cam": "observation.images.cam",
            "observation.state": "state",
        },
        "task_description": "test",
        "task_names": ("test",),
        "task_indices": (0,),
    }
    assert validator.episode_uids == [episode.episode_uid]


def test_s2_declares_media_references_without_touching_video_files(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    write_s2_dataset(dataset)
    (dataset / "videos/chunk-000/observation.images.cam/episode_000000.mp4").unlink()
    reader = LeRobotReader([dataset])
    (plan,) = reader.build_task_plans()

    loaded = reader.read_episode_task(plan.tasks[0])

    # Media files are not stat'ed during S2: the reference is declared from the
    # Dataset layout and measured lazily on first MediaAccessor access.
    media = loaded.episodes[0].media["observation.images.cam"]
    assert media.source_ref.size_bytes == 0
    assert media.source_ref.version is None
    assert media.source_ref.sha256 is None
    assert media.source_ref.state is ArtifactState.PRESENT_UNVERIFIED


def test_s2_reads_the_repository_golden_dataset_when_lerobot_extra_is_installed() -> None:
    pytest.importorskip("pyarrow.parquet")
    dataset = load_test_collection() / "lerobot_sample_dataset"
    reader = LeRobotReader(
        [dataset],
        semantic_map={
            "observation.state": "state",
            "action": "action",
            "observation.images.cam_high": "camera_high",
        },
        max_episodes_per_task=1,
    )

    (plan,) = reader.build_task_plans()
    loaded = reader.read_episode_task(plan.tasks[0])

    assert len(loaded.episodes) == 1
    episode = loaded.episodes[0]
    assert len(episode.fields["state"]) == 10
    assert len(episode.fields["action"]) == 10
    assert episode.media["observation.images.cam_high"].source_ref.location.uri.endswith(
        "episode_000000.mp4"
    )
    assert episode.metadata["frame_count"] == 10


def test_frozen_task_plan_is_replayable_and_keeps_task_boundaries(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "paged"
    write_dataset(dataset, episode_lengths=(1, 1, 1, 1, 1))
    reader = LeRobotReader([dataset], max_episodes_per_task=2)

    source = reader.freeze_task_plan()
    tasks = tuple(source.iter_dataset_tasks(source.manifests[0]))

    assert [manifest.expected_episode_count for manifest in source.manifests] == [5]
    assert [len(task.episode_refs) for task in tasks] == [2, 2, 1]
    assert tuple(source.iter_dataset_tasks(source.manifests[0])) == tasks


def test_frozen_task_plan_preserves_parallel_dataset_results(tmp_path: Path) -> None:
    write_dataset(tmp_path / "one")
    write_dataset(tmp_path / "two")

    class TagStage(Stage[DatasetTask, DatasetTask]):
        def __init__(self) -> None:
            super().__init__(name="tag", role=StageRole.PROCESSOR)

        def process(self, task: DatasetTask) -> DatasetTask:
            return task.with_operator_result("tag", {"dataset_id": task.dataset_id})

    reader = LeRobotReader([tmp_path], dataset_stages=[TagStage()])

    def process(
        tasks: Iterable[DatasetTask],
        stages: tuple[Stage[DatasetTask, DatasetTask], ...],
        process_task,
    ) -> Iterator[DatasetTask]:
        for task in reversed(tuple(tasks)):
            result = process_task(task)
            assert isinstance(result, DatasetTask)
            yield result

    source = reader.freeze_task_plan(dataset_task_processor=process)

    assert len(source.manifests) == 2
    for manifest in source.manifests:
        assert source.dataset_operator_results(manifest) == {
            "tag": {"dataset_id": manifest.dataset_id}
        }
        assert all(
            task.dataset_operator_results == {"tag": {"dataset_id": manifest.dataset_id}}
            for task in source.iter_dataset_tasks(manifest)
        )


def test_frozen_task_plan_skips_bad_dataset_and_persists_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    good = tmp_path / "good"
    bad = tmp_path / "bad"
    write_dataset(good)
    write_dataset(bad)

    class CheckStage(Stage[DatasetTask, DatasetTask]):
        dataset_plan_parallel_safe = True

        def __init__(self) -> None:
            super().__init__(name="check", role=StageRole.PROCESSOR)

        def process(self, task: DatasetTask) -> DatasetTask:
            if task.manifest.dataset_uri == bad.as_uri():
                raise DataInvariantError("invalid episode index")
            return task

    reader = LeRobotReader([tmp_path], dataset_stages=[CheckStage()])
    report_path = tmp_path / "run" / "dataset-plan-skips.json"
    source = reader.freeze_task_plan(skip_report_path=report_path)

    assert [item.dataset_uri for item in source.manifests] == [good.as_uri()]
    assert source.input_data_summary.to_dict()["total"]["dataset_count"] == 1
    assert json.loads(report_path.read_text())["skipped_datasets"] == [
        {
            "dataset_uri": bad.as_uri(),
            "stage": "check",
            "error_type": "DataInvariantError",
            "error": "invalid episode index",
        }
    ]
    assert "invalid episode index" in caplog.text
    reader.verify_discovery_source_identity(source.source_identity)
    LeRobotReader([tmp_path]).verify_discovery_source_identity(source.source_identity)
    assert source.required_metadata_bytes == sum(
        path.stat().st_size for root in (good, bad) for path in (root / "meta").iterdir()
    )


@pytest.mark.parametrize("rejection", ["metadata", "semantic_status"])
def test_rejected_dataset_remains_in_frozen_discovery_identity(
    tmp_path: Path, rejection: str
) -> None:
    good = tmp_path / "good"
    bad = tmp_path / "bad"
    write_dataset(good)
    write_dataset(bad)
    if rejection == "metadata":
        info_path = bad / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["total_episodes"] = -1
        info_path.write_text(json.dumps(info))

    class CheckStage(Stage[DatasetTask, DatasetTask]):
        def __init__(self) -> None:
            super().__init__(name="check", role=StageRole.PROCESSOR)

        def process(self, task: DatasetTask) -> DatasetTask:
            if task.manifest.dataset_uri == bad.as_uri():
                return task.with_operator_result(
                    "dataset_semantic_parsing_status",
                    {"success": False, "error_type": "DataInvariantError", "error": "invalid view"},
                )
            return task

    reader = LeRobotReader([tmp_path], dataset_stages=[CheckStage()])
    source = reader.freeze_task_plan()

    assert [manifest.dataset_uri for manifest in source.manifests] == [good.as_uri()]
    reader.verify_discovery_source_identity(source.source_identity)
    assert source.required_metadata_bytes == sum(
        path.stat().st_size for root in (good, bad) for path in (root / "meta").iterdir()
    )


@pytest.mark.parametrize(
    "change", ["rejected_metadata", "accepted_metadata", "add_dataset", "remove_rejected_dataset"]
)
def test_dataset_skip_does_not_weaken_discovery_change_detection(
    tmp_path: Path, change: str
) -> None:
    good = tmp_path / "good"
    bad = tmp_path / "bad"
    write_dataset(good)
    write_dataset(bad)

    class CheckStage(Stage[DatasetTask, DatasetTask]):
        def __init__(self) -> None:
            super().__init__(name="check", role=StageRole.PROCESSOR)

        def process(self, task: DatasetTask) -> DatasetTask:
            if task.manifest.dataset_uri == bad.as_uri():
                raise DataInvariantError("invalid episode index")
            return task

    reader = LeRobotReader([tmp_path], dataset_stages=[CheckStage()])
    identity = reader.freeze_task_plan().source_identity
    reader.verify_discovery_source_identity(identity)

    if change.endswith("metadata"):
        path = (bad if change == "rejected_metadata" else good) / "meta/info.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif change == "add_dataset":
        write_dataset(tmp_path / "added")
    else:
        shutil.rmtree(bad)

    with pytest.raises(DataInvariantError, match="Reader discovery differs"):
        reader.verify_discovery_source_identity(identity)


def test_frozen_task_plan_fails_when_all_datasets_are_skipped(tmp_path: Path) -> None:
    write_dataset(tmp_path / "bad")

    class CheckStage(Stage[DatasetTask, DatasetTask]):
        def __init__(self) -> None:
            super().__init__(name="check", role=StageRole.PROCESSOR)

        def process(self, task: DatasetTask) -> DatasetTask:
            raise DataInvariantError("bad metadata")

    reader = LeRobotReader([tmp_path], dataset_stages=[CheckStage()])
    report_path = tmp_path / "run" / "dataset-plan-skips.json"
    with pytest.raises(DataInvariantError, match="no valid Dataset"):
        reader.freeze_task_plan(skip_report_path=report_path)
    assert json.loads(report_path.read_text())["skipped_dataset_count"] == 1


@pytest.mark.parametrize("payload", ["missing", "corrupt", "different_task_index"])
def test_s2_preserves_metadata_description_without_reading_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    write_dataset(tmp_path, episode_lengths=(2,))
    (tmp_path / "meta/episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 2, "tasks": ["indexed task"]}) + "\n"
    )
    (tmp_path / "meta/tasks.jsonl").write_text(
        '{"task_index":0,"task":"indexed task"}\n{"task_index":1,"task":"second task"}\n'
        '{"task_index":3,"task":"sparse task"}\n'
    )
    path = tmp_path / "data/chunk-000/episode_000000.parquet"
    path.parent.mkdir(parents=True)
    if payload == "different_task_index":
        pq.write_table(pa.table({"task_index": [0, 1]}), path)
    elif payload == "corrupt":
        path.write_bytes(b"not a Parquet file")
    else:
        path.unlink(missing_ok=True)
    monkeypatch.setattr(
        "recipe.govern.stages.lerobot_format.read_episode_task_indices",
        lambda *args, **kwargs: pytest.fail("Reader construction requested task_index"),
    )
    reader = LeRobotReader([tmp_path])
    (plan,) = reader.build_task_plans()
    episode = reader.read_episode_task(plan.tasks[0]).episodes[0]
    assert episode.metadata["task_description"] == "indexed task"
    assert episode.metadata["task_names"] == ("indexed task",)
    assert episode.ref.task_names == ("indexed task",)
    assert episode.episode_uid == plan.tasks[0].episode_refs[0].episode_uid
    assert episode.ref.task_indices == (0,)
    assert episode.metadata["task_indices"] == (0,)
    assert not episode.fields.is_materialized


def test_plan_summarizes_metadata_by_configured_root_without_enumerating_episodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = (tmp_path / "group-a", tmp_path / "group-b", tmp_path / "empty")
    roots[2].mkdir()
    datasets = (
        (roots[0] / "nested" / "first", 7, 10),
        (roots[0] / "second", 7, 20),
        (roots[1] / "third", 7, 5),
    )
    for dataset, frames, fps in datasets:
        write_dataset(dataset)
        info_path = dataset / "meta/info.json"
        info = json.loads(info_path.read_text())
        info.update(total_frames=frames, fps=fps)
        info_path.write_text(json.dumps(info))
    incomplete = roots[0] / "incomplete" / "meta"
    incomplete.mkdir(parents=True)
    (incomplete / "info.json").write_text("{}")
    reader = LeRobotReader([roots[1], roots[0], roots[2]])

    def reject_episode_enumeration(*args, **kwargs):
        raise AssertionError("input duration must use Dataset metadata only")

    monkeypatch.setattr(reader, "iter_episode_refs", reject_episode_enumeration)
    summary = reader.freeze_task_plan().input_data_summary.to_dict()

    assert [root["input_root_uri"] for root in summary["roots"]] == [
        root.as_uri() for root in (roots[1], roots[0], roots[2])
    ]
    assert [root["duration_seconds"] for root in summary["roots"]] == pytest.approx([1.4, 1.05, 0])
    assert [root["dataset_count"] for root in summary["roots"]] == [1, 2, 0]
    assert summary["total"]["duration_seconds"] == pytest.approx(2.45)
    assert summary["total"]["episode_count"] == 6
    assert summary["total"]["complete"] is True


def test_plan_attributes_external_symlink_datasets_to_discovery_roots(tmp_path: Path) -> None:
    roots = (tmp_path / "inputs-a", tmp_path / "inputs-b")
    targets = (tmp_path / "physical" / "first", tmp_path / "physical" / "second")
    for root, target in zip(roots, targets, strict=True):
        root.mkdir()
        write_dataset(target)
        path = target / "meta/info.json"
        info = json.loads(path.read_text())
        info.update(total_frames=7, fps=10)
        path.write_text(json.dumps(info))
        (root / "dataset").symlink_to(target, target_is_directory=True)
        (root / "alias").symlink_to(target, target_is_directory=True)

    reader = LeRobotReader(roots)
    source = reader.freeze_task_plan()
    summary = source.input_data_summary.to_dict()

    assert {manifest.dataset_uri for manifest in source.manifests} == {
        target.resolve().as_uri() for target in targets
    }
    assert [root["input_root_uri"] for root in summary["roots"]] == [
        root.resolve().as_uri() for root in roots
    ]
    assert [root["dataset_count"] for root in summary["roots"]] == [1, 1]
    assert [root["episode_count"] for root in summary["roots"]] == [2, 2]
    assert [root["duration_seconds"] for root in summary["roots"]] == [0.7, 0.7]
    assert summary["total"]["episode_count"] == 4
    assert summary["total"]["duration_seconds"] == 1.4
    assert reader.freeze_task_plan().input_data_summary == source.input_data_summary


@pytest.mark.parametrize("reverse_roots", [False, True])
def test_plan_counts_dataset_reached_from_multiple_roots_once(
    tmp_path: Path, reverse_roots: bool
) -> None:
    roots = (tmp_path / "a-input", tmp_path / "b-input")
    target = roots[1] / "dataset"
    roots[0].mkdir()
    write_dataset(target)
    path = target / "meta/info.json"
    info = json.loads(path.read_text())
    info.update(total_frames=7, fps=10)
    path.write_text(json.dumps(info))
    (roots[0] / "alias").symlink_to(target, target_is_directory=True)

    reader = LeRobotReader(reversed(roots) if reverse_roots else roots)
    source = reader.freeze_task_plan()
    summary = source.input_data_summary.to_dict()

    assert len(source.manifests) == 1
    assert source.manifests[0].dataset_uri == target.resolve().as_uri()
    by_root = {row["input_root_uri"]: row for row in summary["roots"]}
    assert by_root[roots[0].resolve().as_uri()]["dataset_count"] == 1
    assert by_root[roots[1].resolve().as_uri()]["dataset_count"] == 0
    assert summary["total"]["episode_count"] == 2
    assert summary["total"]["duration_seconds"] == 0.7


@pytest.mark.parametrize("missing", ["total_frames", "fps"])
def test_plan_marks_missing_duration_metadata_without_episode_fallback(
    tmp_path: Path, missing: str
) -> None:
    for name in ("known", "unknown"):
        dataset = tmp_path / name
        write_dataset(dataset)
        path = dataset / "meta/info.json"
        info = json.loads(path.read_text())
        info.update(total_frames=7, fps=10)
        if name == "unknown":
            del info[missing]
        path.write_text(json.dumps(info))

    summary = LeRobotReader([tmp_path]).freeze_task_plan().input_data_summary.to_dict()

    assert summary["total"] == {
        "dataset_count": 2,
        "episode_count": 4,
        "known_duration_seconds": 0.7,
        "unknown_duration_datasets": 1,
        "duration_seconds": None,
        "complete": False,
    }


def test_duplicate_source_plan_counts_and_duration_use_first_records(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "source"
    write_dataset(root)
    path = root / "meta/episodes.jsonl"
    with path.open("a") as stream:
        stream.write('{"episode_index":0,"length":99,"tasks":["discarded"]}\n')
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(total_episodes=3, total_frames=106)
    info_path.write_text(json.dumps(info))
    reader = LeRobotReader([root], max_episodes_per_task=1)
    source = reader.freeze_task_plan()
    manifest = source.manifests[0]
    assert manifest.expected_episode_count == 2
    summary = source.input_data_summary.roots[0]
    assert summary.episode_count == 2
    assert summary.known_duration_seconds == pytest.approx(7 / 30)
    refs = [ref for task in source.iter_dataset_tasks(manifest) for ref in task.episode_refs]
    assert [ref.frame_count for ref in refs] == [3, 4]
    assert [ref.task_names for ref in refs] == [("test",), ("test",)]
    identity = source.source_identity
    assert reader.freeze_task_plan().source_identity == identity
    with path.open("a") as stream:
        stream.write('{"episode_index":1,"length":4,"tasks":["test"]}\n')
    with pytest.raises(DataInvariantError, match="committed CollectionPlanSeal"):
        reader.verify_discovery_source_identity(identity)
    assert "keeping first record" in caplog.text


def test_repeated_duplicate_source_preserves_physical_episode_mapping(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.govern.stages.readers.lerobot_repeat_benchmark import LeRobotRepeatBenchmarkReader

    write_dataset(tmp_path)
    data_root = tmp_path / "data/chunk-000"
    data_root.mkdir(parents=True)
    for index, length in enumerate((3, 4)):
        pq.write_table(
            pa.table({"task_index": [0] * length}),
            data_root / f"episode_{index:06d}.parquet",
        )
    path = tmp_path / "meta/episodes.jsonl"
    with path.open("a") as stream:
        stream.write('{"episode_index":0,"length":99,"tasks":["discard"]}\n')
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(total_episodes=3, total_frames=106)
    info_path.write_text(json.dumps(info))
    reader = LeRobotRepeatBenchmarkReader([tmp_path] * 3)
    source = reader.freeze_task_plan()
    manifest = source.manifests[0]
    assert manifest.expected_episode_count == 6
    # A fresh worker Reader must also use the effective physical count.
    worker = LeRobotRepeatBenchmarkReader([tmp_path] * 3)
    episodes = [
        episode
        for task in source.iter_dataset_tasks(manifest)
        for episode in worker.read_episode_task(task).episodes
    ]
    assert [ep.source_ref.source_order for ep in episodes] == list(range(6))
    assert [ep.ref.frame_count for ep in episodes] == [3, 4] * 3
    assert [ep.source_ref.data_path for ep in episodes] == [
        f"data/chunk-000/episode_{index % 2:06d}.parquet" for index in range(6)
    ]


@pytest.mark.parametrize("ambiguous", [False, True])
def test_driver_reads_only_unmatched_or_ambiguous_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ambiguous: bool
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.govern.stages import lerobot_format

    write_dataset(tmp_path, episode_lengths=(2, 2))
    (tmp_path / "meta/tasks.jsonl").write_text(
        '{"task_index":0,"task":"test"}\n'
        '{"task_index":7,"task":"corrected"}\n'
        + ('{"task_index":8,"task":"typo"}\n{"task_index":9,"task":"typo"}\n' if ambiguous else "")
    )
    (tmp_path / "meta/episodes.jsonl").write_text(
        '{"episode_index":0,"length":2,"tasks":["test"]}\n'
        '{"episode_index":1,"length":2,"tasks":["typo"]}\n'
    )
    path = tmp_path / "data/chunk-000/episode_000001.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"task_index": [7, 7]}), path)
    calls: list[str] = []
    original = lerobot_format.read_episode_task_indices

    def tracked(path: Path, *, context: str) -> tuple[int, ...] | None:
        calls.append(path.name)
        return original(path, context=context)

    monkeypatch.setattr(lerobot_format, "read_episode_task_indices", tracked)
    reader = LeRobotReader([tmp_path])
    (plan,) = reader.build_task_plans()
    assert calls == ["episode_000001.parquet"]
    refs = plan.tasks[0].episode_refs
    assert [ref.task_indices for ref in refs] == [(0,), (7,)]
    assert refs[0].source_ref.data_version is None
    assert refs[1].source_ref.data_version is not None
    assert [ref.task_names for ref in refs] == [("test",), ("corrected",)]
    monkeypatch.setattr(
        lerobot_format.LeRobotV21Format,
        "load_task_descriptions",
        lambda self: pytest.fail("Worker must not read the task table"),
    )
    loaded = reader.read_episode_task(plan.tasks[0])
    assert loaded.episodes[1].metadata["task_description"] == "corrected"
    assert loaded.episodes[1].metadata["task_indices"] == (7,)
    assert calls == ["episode_000001.parquet"]
    assert all(not episode.fields.is_materialized for episode in loaded.episodes)


def test_driver_keeps_empty_task_index_and_does_not_serialize_task_table(tmp_path: Path) -> None:
    import pickle

    write_dataset(tmp_path, episode_lengths=(1,))
    marker = "UNUSED_TASK_TEXT_" + "x" * 1000
    (tmp_path / "meta/tasks.jsonl").write_text(
        '{"task_index":0,"task":""}\n'
        + "".join(
            json.dumps({"task_index": i, "task": marker + str(i)}) + "\n" for i in range(1, 100)
        )
    )
    (tmp_path / "meta/episodes.jsonl").write_text('{"episode_index":0,"length":1,"tasks":[""]}\n')
    reader = LeRobotReader([tmp_path])
    (plan,) = reader.build_task_plans()
    assert plan.tasks[0].episode_refs[0].task_indices == (0,)
    assert plan.tasks[0].episode_refs[0].task_names == ()
    assert marker.encode() not in pickle.dumps((reader, plan.tasks[0]))
    restored_reader, restored_task = pickle.loads(pickle.dumps((reader, plan.tasks[0])))
    loaded = restored_reader.read_episode_task(restored_task)
    assert loaded.episodes[0].metadata["task_indices"] == (0,)


def test_driver_rejects_parquet_changed_during_exceptional_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.common.storage import StoragePreconditionFailedError
    from recipe.govern.stages import lerobot_format

    write_dataset(tmp_path, episode_lengths=(1,))
    (tmp_path / "meta/episodes.jsonl").write_text(
        '{"episode_index":0,"length":1,"tasks":["unknown"]}\n'
    )
    path = tmp_path / "data/chunk-000/episode_000000.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"task_index": [0]}), path)
    original = lerobot_format.read_episode_task_indices

    def changed(path: Path, *, context: str) -> tuple[int, ...] | None:
        result = original(path, context=context)
        path.write_bytes(b"replaced after read")
        return result

    monkeypatch.setattr(lerobot_format, "read_episode_task_indices", changed)
    with pytest.raises(StoragePreconditionFailedError, match="source changed"):
        LeRobotReader([tmp_path]).build_task_plans()


def test_lazy_fields_reject_parquet_replaced_after_task_lookup(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tests.lerobot_test_data import write_lerobot_dataset

    from recipe.common.storage import StoragePreconditionFailedError

    write_lerobot_dataset(tmp_path, episode_count=1, frames_per_episode=1)
    (tmp_path / "meta/episodes.jsonl").write_text(
        '{"episode_index":0,"length":1,"tasks":["unknown"]}\n'
    )
    path = tmp_path / "data/chunk-000/episode_000000.parquet"
    pq.write_table(
        pa.table({"task_index": [0], "action": [[1.0]], "observation.state": [[1.0]]}), path
    )
    reader = LeRobotReader([tmp_path])
    (plan,) = reader.build_task_plans()
    (episode,) = reader.read_episode_task(plan.tasks[0]).episodes
    assert episode.metadata["task_names"] == ("test",)
    assert episode.metadata["task_indices"] == (0,)
    assert not episode.fields.is_materialized

    replacement = tmp_path / "replacement.parquet"
    pq.write_table(
        pa.table({"task_index": [7], "action": [[999.0]], "observation.state": [[999.0]]}),
        replacement,
    )
    replacement.replace(path)
    with pytest.raises(StoragePreconditionFailedError, match=episode.episode_uid):
        _ = episode.fields["action"]
    assert not episode.fields.is_materialized
