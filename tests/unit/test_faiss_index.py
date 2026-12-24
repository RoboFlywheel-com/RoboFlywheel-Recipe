from __future__ import annotations

import json
import sqlite3
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.storage import ArtifactState, PosixArtifactStore, StorageScope
from recipe.govern.vector.faiss_index import (
    EMPTY_FAISS_INDEX_FINGERPRINT,
    FaissDatasetIndex,
    FaissDatasetPlan,
    FaissIndexManifest,
    FaissVectorRecord,
    StagedFaissIndex,
    commit_faiss_manifest,
    stable_faiss_id,
)

_FINGERPRINT = "actual-operator-fingerprint"
_METADATA = {
    "model_id": "Searchium-ai/clip4clip-webvid150k",
    "revision": "requested-revision",
    "resolved_revision": "resolved-revision",
    "frame_rate": 1.0,
    "image_size": 224,
}


def test_faiss_accepts_external_embedding_metadata_without_local_revision() -> None:
    from recipe.govern.vector.faiss_index import normalize_faiss_operator_metadata

    metadata = {
        "model_id": "qwen3-vl-embedding",
        "base_url": "https://dashscope.aliyuncs.com/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding",
        "frame_rate": 1.0,
        "image_size": 224,
    }

    result = normalize_faiss_operator_metadata(
        metadata,
        operator_fingerprint="a" * 64,
        expected_episode_uids=("episode-1",),
    )

    assert result == metadata


class _FakeFlatIP:
    def __init__(self, dimension: int) -> None:
        self.d = dimension


class _FakeIDMap2:
    def __init__(self, inner: _FakeFlatIP) -> None:
        self.d = inner.d
        self.vectors: dict[int, tuple[float, ...]] = {}

    @property
    def ntotal(self) -> int:
        return len(self.vectors)

    def add_with_ids(self, matrix: Any, ids: Any) -> None:
        for vector, faiss_id in zip(matrix.tolist(), ids.tolist(), strict=True):
            self.vectors[int(faiss_id)] = tuple(vector)

    def remove_ids(self, ids: Any) -> int:
        removed = 0
        for faiss_id in ids.tolist():
            removed += self.vectors.pop(int(faiss_id), None) is not None
        return removed


@pytest.fixture
def fake_faiss(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    import recipe.govern.vector.faiss_index as module

    fake = SimpleNamespace(
        __version__="1.9.0-test",
        IndexFlatIP=_FakeFlatIP,
        IndexIDMap2=_FakeIDMap2,
        write_index=lambda index, path: Path(path).write_text(
            json.dumps({"dimension": index.d, "ids": sorted(index.vectors)}),
            encoding="utf-8",
        ),
    )
    monkeypatch.setattr(
        module,
        "import_module",
        lambda name: fake if name == "faiss" else import_module(name),
    )
    return fake


def plan(*episodes: str) -> FaissDatasetPlan:
    return FaissDatasetPlan(
        dataset_id="dataset-1",
        dataset_uri="oss://bucket/data",
        run_id="run-1",
        expected_episode_uids=episodes or ("ep_1",),
    )


def empty_plan() -> FaissDatasetPlan:
    return FaissDatasetPlan(
        dataset_id="dataset-empty",
        dataset_uri="oss://bucket/empty",
        run_id="run-1",
        expected_episode_uids=(),
    )


def record(
    episode_uid: str = "ep_1",
    stream: str = "camera",
    vector: tuple[float, ...] = (1.0, 0.0),
    source_order: int = 0,
) -> FaissVectorRecord:
    return FaissVectorRecord(episode_uid, source_order, stream, vector)


def stage(index: FaissDatasetIndex, store: PosixArtifactStore) -> StagedFaissIndex:
    return index.stage(
        store,
        operator_fingerprint=_FINGERPRINT,
        operator_metadata=_METADATA,
    )


def test_stable_faiss_id_is_positive_deterministic_and_stream_specific() -> None:
    first = stable_faiss_id("oss://bucket/data", "ep_1", "camera")
    assert first == stable_faiss_id("oss://bucket/data", "ep_1", "camera")
    assert 0 < first < 2**63
    assert first != stable_faiss_id("oss://bucket/data", "ep_1", "wrist")


def test_plan_and_records_validate_identity_order_and_expected_episode_uniqueness() -> None:
    with pytest.raises(ValueError, match="dataset_id"):
        FaissDatasetPlan("", "oss://bucket/data", "run-1", ("ep_1",))
    with pytest.raises(ValueError, match="duplicate expected episode"):
        FaissDatasetPlan("dataset-1", "oss://bucket/data", "run-1", ("ep_1", "ep_1"))
    with pytest.raises(ValueError, match="source_order"):
        record(source_order=-1)
    with pytest.raises(ValueError, match="stream"):
        record(stream="")


@pytest.mark.parametrize(
    ("dataset_id", "run_id", "field"),
    [
        ("../dataset", "run-1", "dataset_id"),
        ("dataset-1", "nested/run", "run_id"),
        ("dataset-1", "..", "run_id"),
        ("dataset\\one", "run-1", "dataset_id"),
    ],
)
def test_plan_rejects_unsafe_artifact_path_segments(
    dataset_id: str, run_id: str, field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        FaissDatasetPlan(dataset_id, "oss://bucket/data", run_id, ("ep_1",))


def test_dataset_index_add_is_idempotent_and_rejects_digest_conflict(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan(), tmp_path)
    item = record()
    stable_id = stable_faiss_id("oss://bucket/data", "ep_1", "camera")
    assert index.submit_episode("ep_1", (item,), {}) == {"camera": stable_id}
    assert index.submit_episode("ep_1", (item,), {}) == {"camera": stable_id}
    assert index._index.ntotal == 1
    with pytest.raises(DataInvariantError, match="different vector"):
        index.submit_episode("ep_1", (record(vector=(0.0, 1.0)),), {})


@pytest.mark.parametrize(
    ("vectors", "failures"),
    [
        ((record(),), {}),
        ((), {"camera": "missing_media"}),
    ],
)
def test_dataset_index_rejects_nonempty_scratch_state(
    tmp_path: Path,
    fake_faiss: SimpleNamespace,
    vectors: tuple[FaissVectorRecord, ...],
    failures: dict[str, str],
) -> None:
    first = FaissDatasetIndex(plan(), tmp_path)
    first.submit_episode("ep_1", vectors, failures)

    with pytest.raises(DataInvariantError, match="non-empty scratch"):
        FaissDatasetIndex(plan(), tmp_path)


def test_submission_rejects_unexpected_episode_and_duplicate_streams(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan(), tmp_path)
    with pytest.raises(DataInvariantError, match="unexpected episode"):
        index.submit_episode("ep_2", (record("ep_2"),), {})
    with pytest.raises(DataInvariantError, match="duplicate stream"):
        index.submit_episode("ep_1", (record(), record(vector=(0.0, 1.0))), {})


def test_submission_rejects_stable_id_identity_collision_before_faiss_add(
    tmp_path: Path, fake_faiss: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import recipe.govern.vector.faiss_index as module

    monkeypatch.setattr(module, "stable_faiss_id", lambda *_: 7)
    index = FaissDatasetIndex(plan("ep_1", "ep_2"), tmp_path)
    index.submit_episode("ep_1", (record(),), {})
    with pytest.raises(DataInvariantError, match="stable-ID collision"):
        index.submit_episode("ep_2", (record("ep_2", "wrist"),), {})
    assert index._index.ntotal == 1


def test_submission_rejects_source_identity_conflict(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan(), tmp_path)
    index.submit_episode("ep_1", (record(source_order=0),), {})
    with pytest.raises(DataInvariantError, match="identity conflict"):
        index.submit_episode("ep_1", (record(source_order=1),), {})
    assert index._index.ntotal == 1


@pytest.mark.parametrize(
    ("bad_vector", "message"),
    [
        ((), "positive dimension"),
        ((0.0, 0.0), "zero vector"),
        ((float("nan"), 1.0), "finite"),
        ((float("inf"), 1.0), "finite"),
    ],
)
def test_submission_rejects_invalid_vectors(
    tmp_path: Path,
    fake_faiss: SimpleNamespace,
    bad_vector: tuple[float, ...],
    message: str,
) -> None:
    index = FaissDatasetIndex(plan(), tmp_path)
    with pytest.raises(DataInvariantError, match=message):
        index.submit_episode("ep_1", (record(vector=bad_vector),), {})


def test_submission_rejects_dimension_mismatch(tmp_path: Path, fake_faiss: SimpleNamespace) -> None:
    index = FaissDatasetIndex(plan("ep_1", "ep_2"), tmp_path)
    index.submit_episode("ep_1", (record(),), {})
    with pytest.raises(DataInvariantError, match="dimension"):
        index.submit_episode("ep_2", (record("ep_2", vector=(1.0, 0.0, 0.0)),), {})


def test_sqlite_failure_after_add_rolls_back_faiss_and_mapping(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan(), tmp_path)
    index._database.execute(
        "CREATE TRIGGER reject_vectors BEFORE INSERT ON vectors "
        "BEGIN SELECT RAISE(ABORT, 'forced sqlite failure'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="forced sqlite failure"):
        index.submit_episode("ep_1", (record(),), {})
    assert index._index.ntotal == 0
    assert index._index.d == 0
    assert index._dimension == 0
    assert index._database.execute("SELECT COUNT(*) FROM vectors").fetchone() == (0,)

    index._database.execute("DROP TRIGGER reject_vectors")
    index.submit_episode("ep_1", (record(vector=(1.0, 0.0, 0.0)),), {})
    assert index._index.ntotal == 1
    assert index._index.d == 3


def test_sqlite_mapping_stores_digest_but_not_vector_bytes(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan(), tmp_path)
    index.submit_episode("ep_1", (record(),), {})
    columns = {row[1] for row in index._database.execute("PRAGMA table_info(vectors)")}
    assert columns == {
        "faiss_id",
        "dataset_id",
        "dataset_uri",
        "episode_uid",
        "source_order",
        "stream",
        "vector_sha256",
    }


def test_stage_rejects_incomplete_episode_coverage(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan("ep_1", "ep_2"), tmp_path / "scratch")
    index.submit_episode("ep_1", (record(),), {})
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)
    with pytest.raises(DataInvariantError, match="incomplete episode coverage"):
        stage(index, store)


def test_all_failed_episodes_publish_a_committed_zero_vector_manifest(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan("ep_1", "ep_2"), tmp_path / "scratch")
    assert index.submit_episode("ep_1", (), {"camera": "decode_failed"}) == {}
    assert index.submit_episode("ep_2", (), {"camera": "missing_media"}) == {}
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)

    staged = stage(index, store)
    publication = commit_faiss_manifest(staged, store)

    assert staged.index_ref.state is ArtifactState.COMMITTED
    assert staged.mapping_ref.state is ArtifactState.COMMITTED
    assert publication.manifest_ref.state is ArtifactState.COMMITTED
    assert publication.manifest.dimension == 0
    assert publication.manifest.vector_count == 0
    assert publication.manifest.completed_episode_uids == ("ep_1", "ep_2")
    assert publication.manifest.failed_episode_uids == ("ep_1", "ep_2")
    assert publication.manifest.operator_fingerprint == _FINGERPRINT
    assert publication.manifest.operator_metadata == _METADATA
    assert FaissIndexManifest.from_json(publication.manifest.to_json()) == publication.manifest


def test_upstream_inactive_and_successful_episode_publish_complete_manifest(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan("ep_inactive", "ep_active"), tmp_path / "scratch")
    index.submit_episode("ep_inactive", (), {"__episode__": "upstream_inactive"})
    index.submit_episode("ep_active", (record("ep_active", source_order=1),), {})
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)

    publication = commit_faiss_manifest(stage(index, store), store)

    assert publication.manifest.dimension == 2
    assert publication.manifest.vector_count == 1
    assert publication.manifest.completed_episode_uids == ("ep_inactive", "ep_active")
    assert publication.manifest.failed_episode_uids == ("ep_inactive",)


def test_empty_dataset_uses_explicit_empty_descriptor(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(empty_plan(), tmp_path / "scratch")
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)

    staged = index.stage(
        store,
        operator_fingerprint=EMPTY_FAISS_INDEX_FINGERPRINT,
        operator_metadata=None,
    )
    publication = commit_faiss_manifest(staged, store)

    assert publication.manifest.operator_fingerprint == EMPTY_FAISS_INDEX_FINGERPRINT
    assert publication.manifest.operator_metadata is None
    assert FaissIndexManifest.from_json(publication.manifest.to_json()) == publication.manifest


def test_stage_rejects_invalid_operator_metadata_before_committing_payloads(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan(), tmp_path / "scratch")
    index.submit_episode("ep_1", (record(),), {})
    artifact_root = tmp_path / "artifacts"
    store = PosixArtifactStore(artifact_root, scope=StorageScope.NODE_LOCAL, create=True)

    with pytest.raises(ValueError, match="exact schema"):
        index.stage(
            store,
            operator_fingerprint=_FINGERPRINT,
            operator_metadata={**_METADATA, "extra": True},
        )

    assert not [path for path in artifact_root.rglob("*") if path.is_file()]


def test_publication_uses_discoverable_dataset_run_prefix(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan(), tmp_path / "scratch")
    index.submit_episode("ep_1", (), {"camera": "missing_media"})
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)

    staged = stage(index, store)
    publication = commit_faiss_manifest(staged, store)

    prefix = "/roboflywheel/operators/faiss/dataset-1/run-1"
    assert staged.index_ref.location.uri.endswith(f"{prefix}/index.faiss")
    assert staged.mapping_ref.location.uri.endswith(f"{prefix}/mapping.sqlite3")
    assert publication.manifest_ref.location.uri.endswith(f"{prefix}/manifest.json")


def test_manifest_parser_rejects_extra_fields_and_invalid_contract(
    tmp_path: Path, fake_faiss: SimpleNamespace
) -> None:
    index = FaissDatasetIndex(plan(), tmp_path / "scratch")
    index.submit_episode("ep_1", (record(),), {})
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)
    raw = json.loads(stage(index, store).to_manifest().to_json())

    invalid_cases = (
        ({**raw, "extra": True}, "exact schema"),
        ({**raw, "metric": "l2"}, "metric"),
        ({**raw, "index_type": "ivf"}, "index_type"),
        ({**raw, "operator_fingerprint": ""}, "operator_fingerprint"),
        (
            {
                **raw,
                "operator_metadata": {**raw["operator_metadata"], "extra": True},
            },
            "exact schema",
        ),
        (
            {
                **raw,
                "operator_metadata": {
                    key: value
                    for key, value in raw["operator_metadata"].items()
                    if key != "model_id"
                },
            },
            "exact schema",
        ),
        ({**raw, "operator_metadata": None}, "operator_metadata"),
        (
            {**raw, "operator_metadata": {**raw["operator_metadata"], "frame_rate": 0}},
            "frame_rate",
        ),
        (
            {**raw, "operator_metadata": {**raw["operator_metadata"], "image_size": 224.0}},
            "image_size",
        ),
        ({**raw, "dependency_versions": {}}, "dependency_versions"),
        ({**raw, "dimension": 0}, "positive dimension"),
        ({**raw, "completed_episode_uids": []}, "coverage"),
        (
            {
                **raw,
                "index_ref": {**raw["index_ref"], "extra": True},
            },
            "exact schema",
        ),
        (
            {
                **raw,
                "index_ref": {**raw["index_ref"], "state": "present_unverified"},
            },
            "committed",
        ),
    )
    for payload, message in invalid_cases:
        with pytest.raises(DataInvariantError, match=message):
            FaissIndexManifest.from_json(json.dumps(payload))


def test_missing_optional_dependencies_raise_actionable_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import recipe.govern.vector.faiss_index as module

    def missing(name: str) -> object:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(module, "import_module", missing)
    with pytest.raises(ConfigurationError, match=r"roboflywheel-recipe\[faiss\]"):
        FaissDatasetIndex(plan(), tmp_path)
