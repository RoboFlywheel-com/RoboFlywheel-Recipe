import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from recipe.common.core import DataInvariantError, EpisodeDataError, UnsupportedFormatVersionError
from recipe.common.core.fields import EpisodeFieldsRequest
from recipe.common.storage import (
    PosixArtifactStore,
    StoragePreconditionFailedError,
    StorageRole,
    StorageScope,
)
from recipe.govern.stages import LeRobotV21Format, LeRobotV21Info
from recipe.govern.stages.lerobot_format import (
    LocalEpisodeFieldsLoader,
    read_episode_parquet_columns,
)


def write_fixture(root: Path, *, version: str = "v2.1", total_episodes: int = 2) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    episode_lengths = [3, 4][:total_episodes]
    info = {
        "codebase_version": version,
        "total_episodes": total_episodes,
        "total_frames": sum(episode_lengths),
        "total_tasks": 1,
        "total_videos": 2,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 30,
        "splits": {"train": "0:2"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        ),
        "features": {"observation.images.top": {"dtype": "video"}},
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    episodes = [
        {"episode_index": index, "tasks": ["pick"], "length": length}
        for index, length in enumerate(episode_lengths)
    ]
    (meta / "episodes.jsonl").write_text(
        "".join(f"{json.dumps(record)}\n" for record in episodes), encoding="utf-8"
    )
    (meta / "tasks.jsonl").write_text(
        f"{json.dumps({'task_index': 0, 'task': 'pick'})}\n", encoding="utf-8"
    )


@pytest.mark.parametrize("version", ["v2.0", "v2.1"])
def test_load_enumerate_and_resolve_paths(tmp_path: Path, version: str) -> None:
    write_fixture(tmp_path, version=version)
    dataset_format = LeRobotV21Format(tmp_path)

    info = dataset_format.load_info()
    refs = dataset_format.enumerate_episode_refs()

    assert info.codebase_version == version
    assert [ref.source_ref.source_order for ref in refs] == [0, 1]
    assert [ref.frame_count for ref in refs] == [3, 4]
    assert refs[1].source_ref.data_path == "data/chunk-000/episode_000001.parquet"
    assert dataset_format.episode_video_path("observation.images.top", 1) == (
        tmp_path / "videos/chunk-000/observation.images.top/episode_000001.mp4"
    )
    assert list(dataset_format.iter_task_metadata()) == [{"task_index": 0, "task": "pick"}]
    assert list(dataset_format.iter_episode_stats()) == []
    assert dataset_format.load_info_document()["codebase_version"] == version


def test_v20_compatibility_preserves_metadata_validation(tmp_path: Path) -> None:
    write_fixture(tmp_path, version="v2.0")
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["total_episodes"] = 3
    info_path.write_text(json.dumps(info), encoding="utf-8")

    with pytest.raises(DataInvariantError, match="episode count mismatch"):
        LeRobotV21Format(tmp_path).validate()


def test_validate_can_require_episode_data_files(tmp_path: Path) -> None:
    write_fixture(tmp_path, total_episodes=1)
    dataset_format = LeRobotV21Format(tmp_path)

    with pytest.raises(DataInvariantError, match="missing episode data files"):
        dataset_format.validate(require_data_files=True)

    data_path = dataset_format.episode_data_path(0)
    data_path.parent.mkdir(parents=True)
    data_path.touch()
    dataset_format.validate(require_data_files=True)


def test_validate_requires_tasks_metadata(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    (tmp_path / "meta/tasks.jsonl").unlink()

    with pytest.raises(DataInvariantError, match="required LeRobot metadata file is missing"):
        LeRobotV21Format(tmp_path).validate()


def test_tolerates_empty_task_annotations(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    (tmp_path / "meta/tasks.jsonl").write_text(
        '{"task_index": 0, "task": ""}\n{"task_index": 1, "task": "pick"}\n',
        encoding="utf-8",
    )
    episodes_path = tmp_path / "meta/episodes.jsonl"
    records = [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines()]
    records[0]["tasks"] = [""]
    episodes_path.write_text(
        "".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8"
    )

    dataset_format = LeRobotV21Format(tmp_path)
    dataset_format.validate()
    refs = dataset_format.enumerate_episode_refs()

    assert [ref.task_names for ref in refs] == [(), ("pick",)]


def test_tolerates_duplicate_task_text_with_distinct_indexes(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    (tmp_path / "meta/tasks.jsonl").write_text(
        '{"task_index": 0, "task": " pick "}\n{"task_index": 1, "task": "pick"}\n',
        encoding="utf-8",
    )
    episodes_path = tmp_path / "meta/episodes.jsonl"
    records = [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines()]
    records[0]["tasks"] = [" pick ", "pick"]
    episodes_path.write_text(
        "".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8"
    )

    refs = LeRobotV21Format(tmp_path).enumerate_episode_refs()

    assert [ref.task_names for ref in refs] == [("pick",), ("pick",)]


def test_rejects_non_string_task_entries(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    (tmp_path / "meta/tasks.jsonl").write_text(
        '{"task_index": 0, "task": null}\n', encoding="utf-8"
    )
    with pytest.raises(DataInvariantError, match="field 'task' must be a string"):
        LeRobotV21Format(tmp_path).validate()

    write_fixture(tmp_path)
    episodes_path = tmp_path / "meta/episodes.jsonl"
    records = [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines()]
    records[0]["tasks"] = [None]
    episodes_path.write_text(
        "".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8"
    )
    with pytest.raises(DataInvariantError, match="field 'tasks' must be a list of strings"):
        LeRobotV21Format(tmp_path).enumerate_episode_refs()


def test_rejects_unsupported_version_and_count_mismatch(tmp_path: Path) -> None:
    write_fixture(tmp_path, version="v3.0")
    with pytest.raises(UnsupportedFormatVersionError, match="expected LeRobot v2.1"):
        LeRobotV21Format(tmp_path).load_info()

    write_fixture(tmp_path, total_episodes=1)
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["total_episodes"] = 2
    info_path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(DataInvariantError, match="episode count mismatch"):
        LeRobotV21Format(tmp_path).validate()


def test_rejects_non_contiguous_episode_indexes(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    episodes_path = tmp_path / "meta/episodes.jsonl"
    records = [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines()]
    records[1]["episode_index"] = 2
    episodes_path.write_text(
        "".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8"
    )

    with pytest.raises(DataInvariantError, match="must be contiguous and start at 0"):
        LeRobotV21Format(tmp_path).validate()


@pytest.mark.parametrize("chunks_size", [0, -1, True, 1.5])
def test_info_rejects_invalid_chunks_size(chunks_size: Any) -> None:
    with pytest.raises(ValueError, match="chunks_size must be a positive integer"):
        LeRobotV21Info(
            codebase_version="v2.1",
            total_episodes=1,
            total_frames=0,
            chunks_size=chunks_size,
            data_path="data/episode_{episode_index:06d}.parquet",
            video_path=None,
            fps=None,
            features={},
        )


def test_read_episode_parquet_columns_wraps_pyarrow_data_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    write_fixture(tmp_path, total_episodes=1)
    dataset_format = LeRobotV21Format(tmp_path)
    data_path = dataset_format.episode_data_path(0)
    data_path.parent.mkdir(parents=True)
    data_path.touch()

    def fail_read_metadata(path: Path) -> None:
        raise arrow.ArrowInvalid(f"invalid parquet: {path}")

    monkeypatch.setattr(parquet, "read_metadata", fail_read_metadata)

    with pytest.raises(EpisodeDataError, match="failed to read episode Parquet"):
        read_episode_parquet_columns(data_path, columns=(), context="ep_test")


def test_read_episode_parquet_columns_missing_file_is_episode_failure(tmp_path: Path) -> None:
    with pytest.raises(EpisodeDataError, match="episode data file does not exist for ep_test"):
        read_episode_parquet_columns(tmp_path / "missing.parquet", columns=(), context="ep_test")


def test_read_episode_parquet_columns_does_not_wrap_programming_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parquet = pytest.importorskip("pyarrow.parquet")
    write_fixture(tmp_path, total_episodes=1)
    dataset_format = LeRobotV21Format(tmp_path)
    data_path = dataset_format.episode_data_path(0)
    data_path.parent.mkdir(parents=True)
    data_path.touch()

    def fail_read_metadata(path: Path) -> None:
        raise AttributeError(f"unexpected implementation error: {path}")

    monkeypatch.setattr(parquet, "read_metadata", fail_read_metadata)

    with pytest.raises(AttributeError, match="unexpected implementation error"):
        read_episode_parquet_columns(data_path, columns=(), context="ep_test")


def test_local_fields_loader_defers_and_validates_parquet_reads(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow.parquet")
    dataset = tmp_path / "dataset"
    write_fixture(dataset, total_episodes=1)
    data_path = dataset / "data/chunk-000/episode_000000.parquet"
    data_path.parent.mkdir(parents=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"action": [[1.0], [2.0]]}), data_path)

    loader = LocalEpisodeFieldsLoader(dataset)
    request = EpisodeFieldsRequest(
        data_key="data/chunk-000/episode_000000.parquet",
        columns=("action",),
        field_map={"action": "action"},
        expected_frame_count=2,
        episode_uid="ep_test",
    )

    assert loader.load_fields(request) == {"action": [[1.0], [2.0]]}

    mismatched = replace(request, expected_frame_count=3)
    with pytest.raises(EpisodeDataError, match="ep_test.*index declares 3"):
        loader.load_fields(mismatched)


def test_corrupt_task_index_parquet_does_not_silently_fall_back(tmp_path: Path) -> None:
    from recipe.govern.stages.lerobot_format import read_episode_task_indices

    path = tmp_path / "episode.parquet"
    path.write_bytes(b"corrupt parquet")
    with pytest.raises(DataInvariantError, match="task_index for ep_corrupt"):
        read_episode_task_indices(path, context="ep_corrupt")


@pytest.fixture
def frozen_local_fields(tmp_path: Path) -> tuple[LocalEpisodeFieldsLoader, EpisodeFieldsRequest]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "episode.parquet"
    pq.write_table(pa.table({"action": [[1.0]], "task_index": [0]}), path)
    store = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    stat = store.stat(store.parse_location(path.as_uri(), role=StorageRole.ARTIFACT))
    return LocalEpisodeFieldsLoader(tmp_path), EpisodeFieldsRequest(
        data_key=path.name,
        columns=("action",),
        field_map={"action": "action"},
        expected_frame_count=1,
        episode_uid="ep_frozen",
        source_version=stat.version,
        source_size_bytes=stat.size_bytes,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


@pytest.mark.parametrize("method", ["load_fields", "load_task_indices"])
@pytest.mark.parametrize("identity", ["version", "size_bytes", "sha256"])
def test_local_loader_checks_each_frozen_identity(
    frozen_local_fields: tuple[LocalEpisodeFieldsLoader, EpisodeFieldsRequest],
    method: str,
    identity: str,
) -> None:
    loader, request = frozen_local_fields
    assert getattr(loader, method)(request) == (
        {"action": [[1.0]]} if method == "load_fields" else (0,)
    )
    bad = replace(
        request,
        **{f"source_{identity}": {"version": "old", "size_bytes": 0, "sha256": "0" * 64}[identity]},
    )
    with pytest.raises(StoragePreconditionFailedError, match="ep_frozen"):
        getattr(loader, method)(bad)


def test_local_loader_rejects_source_changed_during_field_read(
    frozen_local_fields: tuple[LocalEpisodeFieldsLoader, EpisodeFieldsRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.govern.stages import lerobot_format

    loader, request = frozen_local_fields
    original = lerobot_format.read_episode_parquet_columns

    def change_after_read(path: Path, **kwargs: Any) -> Any:
        result = original(path, **kwargs)
        replacement = path.with_suffix(".replacement")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        return result

    monkeypatch.setattr(lerobot_format, "read_episode_parquet_columns", change_after_read)
    with pytest.raises(StoragePreconditionFailedError, match="ep_frozen"):
        loader.load_fields(request)


def test_source_duplicates_keep_first_and_reconcile_totals_without_rewriting(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write_fixture(tmp_path)
    episodes = tmp_path / "meta/episodes.jsonl"
    original = episodes.read_text()
    episodes.write_text(original + '\n{"episode_index":0,"tasks":["different"],"length":99}\n')
    info_path = tmp_path / "meta/info.json"
    raw = json.loads(info_path.read_text())
    raw.update(total_episodes=3, total_frames=106)
    info_path.write_text(json.dumps(raw))
    before = {p: p.read_bytes() for p in (episodes, info_path)}
    fmt = LeRobotV21Format(tmp_path, dataset_uri="oss://bucket/source")

    effective = fmt.load_effective_info()
    assert (effective.total_episodes, effective.total_frames) == (2, 7)
    assert fmt.load_info().total_episodes == 3
    assert len(caplog.records) == 1
    assert "oss://bucket/source/meta/episodes.jsonl" in caplog.text
    assert "ignored_records=1" in caplog.text
    assert "'ignored_line': 4" in caplog.text
    assert "'kept_length': 3" in caplog.text and "'ignored_length': 99" in caplog.text
    refs = list(fmt.iter_episode_refs(keep_first_duplicate=True))
    assert [(r.source_ref.source_order, r.frame_count, r.task_names) for r in refs] == [
        (0, 3, ("pick",)),
        (1, 4, ("pick",)),
    ]
    assert {p: p.read_bytes() for p in before} == before
    # Strict validation of framework-produced datasets is not relaxed.
    with pytest.raises(DataInvariantError, match="must be contiguous"):
        fmt.validate()


def test_duplicate_source_with_missing_length_keeps_total_unknown(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    (tmp_path / "meta/episodes.jsonl").write_text(
        '{"episode_index":0,"tasks":["pick"]}\n'
        '{"episode_index":0,"tasks":["pick"],"length":3}\n'
        '{"episode_index":1,"tasks":["pick"],"length":4}\n'
    )
    info = LeRobotV21Format(tmp_path).load_effective_info()
    assert info.total_episodes == 2 and info.total_frames is None


@pytest.mark.parametrize(
    "records,match",
    [
        ([{"episode_index": 1, "length": 3, "tasks": []}], "episode count mismatch"),
        (
            [
                {"episode_index": 0, "length": 3, "tasks": []},
                {"episode_index": 0, "length": "bad", "tasks": []},
            ],
            "length",
        ),
        (
            [
                {"episode_index": 0, "length": 3, "tasks": []},
                {"episode_index": 0, "length": 4, "tasks": [None]},
            ],
            "tasks",
        ),
    ],
)
def test_source_tolerance_still_rejects_summary_errors_and_malformed_records(
    tmp_path: Path, records: list[dict[str, Any]], match: str
) -> None:
    write_fixture(tmp_path)
    (tmp_path / "meta/episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(DataInvariantError, match=match):
        LeRobotV21Format(tmp_path).load_effective_info()


def test_sparse_source_preserves_indexes_paths_and_declared_counts(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    episodes = tmp_path / "meta/episodes.jsonl"
    episodes.write_text(
        '{"episode_index":0,"tasks":["pick"],"length":3}\n'
        '{"episode_index":1001,"tasks":["pick"],"length":4}\n'
    )
    before = episodes.read_bytes()
    fmt = LeRobotV21Format(tmp_path)
    info = fmt.load_effective_info()
    assert (info.total_episodes, info.total_frames) == (2, 7)
    assert fmt.source_index_gaps == ((1, 1001, 2),)
    refs = list(fmt.iter_episode_refs(keep_first_duplicate=True, allow_index_gaps=True))
    assert [r.source_ref.source_order for r in refs] == [0, 1001]
    assert [r.source_ref.episode_key for r in refs] == ["0", "1001"]
    assert refs[1].source_ref.data_path == "data/chunk-001/episode_001001.parquet"
    assert episodes.read_bytes() == before
    with pytest.raises(DataInvariantError, match="must be contiguous"):
        fmt.validate()


def test_sparse_source_keeps_duplicates_but_rejects_late_first_occurrence(
    tmp_path: Path,
) -> None:
    write_fixture(tmp_path)
    path = tmp_path / "meta/episodes.jsonl"
    path.write_text(
        '{"episode_index":0,"tasks":["pick"],"length":3}\n'
        '{"episode_index":2,"tasks":["pick"],"length":4}\n'
        '{"episode_index":0,"tasks":["ignored"],"length":99}\n'
    )
    fmt = LeRobotV21Format(tmp_path)
    assert fmt.load_effective_info().total_episodes == 2
    refs = list(fmt.iter_episode_refs(keep_first_duplicate=True, allow_index_gaps=True))
    assert [(r.source_ref.source_order, r.frame_count) for r in refs] == [(0, 3), (2, 4)]
    path.write_text(
        '{"episode_index":0,"tasks":["pick"],"length":3}\n'
        '{"episode_index":2,"tasks":["pick"],"length":4}\n'
        '{"episode_index":1,"tasks":["late"],"length":99}\n'
    )
    with pytest.raises(DataInvariantError, match="strictly increasing"):
        fmt.load_effective_info()


def test_source_gap_ranges_do_not_expand_large_numeric_holes(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    (tmp_path / "meta/episodes.jsonl").write_text(
        '{"episode_index":5,"tasks":["pick"],"length":3}\n'
        '{"episode_index":1000000000,"tasks":["pick"],"length":4}\n'
    )
    fmt = LeRobotV21Format(tmp_path)
    assert fmt.load_effective_info().total_episodes == 2
    assert fmt.source_index_gaps == ((0, 5, 1), (6, 1000000000, 2))


@pytest.mark.parametrize("field", ["total_episodes", "total_frames"])
def test_source_tolerance_does_not_hide_summary_errors_without_duplicates(
    tmp_path: Path, field: str
) -> None:
    write_fixture(tmp_path)
    path = tmp_path / "meta/info.json"
    info = json.loads(path.read_text())
    info[field] += 1
    path.write_text(json.dumps(info))
    with pytest.raises(DataInvariantError):
        LeRobotV21Format(tmp_path).load_effective_info()


def test_selection_preserves_reference_identity_and_does_not_construct_excluded_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.common.core.models import EpisodeRef

    write_fixture(tmp_path)
    expected = tuple(LeRobotV21Format(tmp_path).iter_episode_refs())
    original = EpisodeRef.from_source
    constructed = []

    def build(cls, source_ref, **kwargs):
        constructed.append(source_ref.source_order)
        return original(source_ref, **kwargs)

    monkeypatch.setattr(EpisodeRef, "from_source", classmethod(build))
    LeRobotV21Format(tmp_path).validate()
    assert constructed == []
    selected = tuple(LeRobotV21Format(tmp_path).iter_episode_refs(episode_indices={1}))
    assert selected == expected[1:]
    assert constructed == [1]
    assert list(LeRobotV21Format(tmp_path).iter_episode_refs(episode_indices=set())) == []


def test_selection_still_rejects_invalid_unselected_tail(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    path = tmp_path / "meta/episodes.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[-1]["length"] = -1
    path.write_text("\n".join(map(json.dumps, records)) + "\n")
    with pytest.raises(DataInvariantError, match="length"):
        list(LeRobotV21Format(tmp_path).iter_episode_refs(episode_indices={0}))
    with pytest.raises(DataInvariantError, match="length"):
        list(LeRobotV21Format(tmp_path).iter_episode_refs(episode_indices=set()))


@pytest.mark.parametrize("indices", [[True], [-1], [0, 0], "", b"\x00"])
def test_invalid_selection_is_rejected_before_metadata_io(tmp_path: Path, indices) -> None:
    with pytest.raises(ValueError, match="episode_indices"):
        list(LeRobotV21Format(tmp_path).iter_episode_refs(episode_indices=indices))


def test_missing_selected_episode_is_rejected_after_complete_validation(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    with pytest.raises(DataInvariantError, match="absent from metadata"):
        list(LeRobotV21Format(tmp_path).iter_episode_refs(episode_indices={8}))


def test_selected_iteration_validates_paths_for_excluded_records(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(total_episodes=50, total_frames=50, data_path="{episode_index:c}/payload")
    info_path.write_text(json.dumps(info))
    (tmp_path / "meta/episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"episode_index": index, "tasks": ["pick"], "length": 1})
            for index in range(50)
        )
        + "\n"
    )
    # Index 47 renders an absolute path, although only index 0 is selected.
    with pytest.raises(DataInvariantError, match="escaped"):
        list(LeRobotV21Format(tmp_path).iter_episode_refs(episode_indices={0}))
    with pytest.raises(DataInvariantError, match="escaped"):
        LeRobotV21Format(tmp_path).validate()


def test_metadata_validation_keeps_nonempty_data_path_requirement(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text())
    info.update(total_episodes=10, total_frames=10, data_path="{episode_index:c}")
    info_path.write_text(json.dumps(info))
    (tmp_path / "meta/episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"episode_index": index, "tasks": ["pick"], "length": 1})
            for index in range(10)
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="data_path"):
        LeRobotV21Format(tmp_path).validate()
    with pytest.raises(ValueError, match="data_path"):
        list(LeRobotV21Format(tmp_path).iter_episode_refs(episode_indices={0}))
