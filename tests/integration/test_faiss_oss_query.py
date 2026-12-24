from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.storage import OssArtifactStore, StorageRole, StoreSet
from recipe.common.storage._io import compute_file_identity
from recipe.govern.vector.faiss_index import FaissIndexManifest, query_faiss_index


def _commit(store: OssArtifactStore, path: Path, key: str, kind: str):
    return store.commit_file(
        path,
        store.resolve(key, role=StorageRole.ARTIFACT),
        compute_file_identity(path),
        kind=kind,
    )


def test_query_materializes_each_manifest_artifact_from_its_own_oss_store(
    tmp_path: Path,
) -> None:
    faiss = pytest.importorskip("faiss")
    np = pytest.importorskip("numpy")
    transport = FakeOssTransport()
    manifest_store = OssArtifactStore("oss://query/manifest", transport=transport)
    index_store = OssArtifactStore("oss://query/index", transport=transport)
    mapping_store = OssArtifactStore("oss://query/mapping", transport=transport)

    index = faiss.IndexIDMap2(faiss.IndexFlatIP(2))
    index.add_with_ids(
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        np.asarray([2641250642828546985], dtype=np.int64),
    )
    index_path = tmp_path / "index.faiss"
    faiss.write_index(index, str(index_path))
    mapping_path = tmp_path / "mapping.sqlite3"
    database = sqlite3.connect(mapping_path)
    database.execute(
        "CREATE TABLE vectors(faiss_id INTEGER PRIMARY KEY, dataset_id TEXT NOT NULL, "
        "dataset_uri TEXT NOT NULL, episode_uid TEXT NOT NULL, source_order INTEGER NOT NULL, "
        "stream TEXT NOT NULL, vector_sha256 TEXT NOT NULL)"
    )
    database.execute(
        "INSERT INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            2641250642828546985,
            "dataset-oss",
            "oss://source/data",
            "ep-1",
            0,
            "camera",
            "a" * 64,
        ),
    )
    database.commit()
    database.close()
    index_ref = _commit(index_store, index_path, "index.faiss", "faiss-index")
    mapping_ref = _commit(mapping_store, mapping_path, "mapping.sqlite3", "faiss-index-mapping")
    manifest = FaissIndexManifest(
        dataset_id="dataset-oss",
        dataset_uri="oss://source/data",
        run_id="run-1",
        expected_episode_uids=("ep-1",),
        completed_episode_uids=("ep-1",),
        failed_episode_uids=(),
        vector_count=1,
        dimension=2,
        operator_fingerprint="fingerprint",
        operator_metadata={
            "model_id": "model",
            "revision": "requested",
            "resolved_revision": "resolved",
            "frame_rate": 1.0,
            "image_size": 224,
        },
        dependency_versions={"faiss": "test", "numpy": "test"},
        index_ref=index_ref,
        mapping_ref=mapping_ref,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    manifest_ref = _commit(manifest_store, manifest_path, "manifest.json", "faiss-manifest")
    stores = StoreSet({"manifest": manifest_store, "index": index_store, "mapping": mapping_store})

    hits = query_faiss_index(
        manifest_ref.location.uri,
        [1.0, 0.0],
        top_k=1,
        stores=stores,
    )

    assert [(hit.faiss_id, hit.episode_uid, hit.score) for hit in hits] == [
        (2641250642828546985, "ep-1", pytest.approx(1.0))
    ]
