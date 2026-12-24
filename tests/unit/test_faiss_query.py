from __future__ import annotations

import json
import sqlite3
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from recipe.cli.faiss_query import main
from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import (
    ArtifactRef,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.common.storage._io import compute_file_identity
from recipe.govern.vector.faiss_index import FaissIndexManifest, query_faiss_index

_METADATA = {
    "model_id": "model",
    "revision": "requested",
    "resolved_revision": "resolved",
    "frame_rate": 1.0,
    "image_size": 224,
}


class IndexFlatIP:
    metric_type = 0

    def __init__(self, dimension: int) -> None:
        self.d = dimension


class IndexFlatL2:
    metric_type = 1

    def __init__(self, dimension: int) -> None:
        self.d = dimension


class IndexIDMap2:
    def __init__(
        self,
        dimension: int,
        entries: list[tuple[int, list[float]]],
        index_type: str = "flat_ip",
    ) -> None:
        np = import_module("numpy")
        self.d = dimension
        self.ntotal = len(entries)
        self._entries = entries
        self.index = IndexFlatL2(dimension) if index_type == "flat_l2" else IndexFlatIP(dimension)
        self.metric_type = 1 if index_type == "bad_metric" else self.index.metric_type
        self.id_map = np.asarray([faiss_id for faiss_id, _ in entries], dtype=np.int64)

    def search(self, queries: Any, top_k: int) -> tuple[Any, Any]:
        np = import_module("numpy")
        ranked = sorted(
            ((float(np.dot(queries[0], vector)), faiss_id) for faiss_id, vector in self._entries),
            key=lambda item: item[0],
            reverse=True,
        )
        ranked.extend([(-3.4028235e38, -1)] * (top_k - len(ranked)))
        selected = ranked[:top_k]
        return (
            np.asarray([[score for score, _ in selected]], dtype=np.float32),
            np.asarray([[faiss_id for _, faiss_id in selected]], dtype=np.int64),
        )


@pytest.fixture
def fake_faiss_query(monkeypatch: pytest.MonkeyPatch) -> None:
    import recipe.govern.vector.faiss_index as module

    real_import = import_module
    fake = SimpleNamespace(
        METRIC_INNER_PRODUCT=0,
        downcast_index=lambda index: index,
        read_index=lambda path: IndexIDMap2(**json.loads(Path(path).read_text("utf-8"))),
        vector_to_array=lambda values: values,
    )
    monkeypatch.setattr(
        module,
        "import_module",
        lambda name: fake if name == "faiss" else real_import(name),
    )


def _commit_file(store: PosixArtifactStore, source: Path, key: str, kind: str) -> ArtifactRef:
    return store.commit_file(
        source,
        store.resolve(key, role=StorageRole.ARTIFACT),
        compute_file_identity(source),
        kind=kind,
    )


def _published_index(
    tmp_path: Path,
    *,
    entries: list[tuple[int, list[float]]] | None = None,
    mapping_rows: list[tuple[object, ...]] | None = None,
    dimension: int = 2,
    index_type: str = "flat_ip",
    mapping_schema: str | None = None,
    mapping_payload: bytes | None = None,
) -> tuple[str, StoreSet, Path]:
    entries = (
        entries
        if entries is not None
        else [
            (6232028590692045532, [1.0, 0.0]),
            (6501917621962489000, [0.8, 0.6]),
        ]
    )
    mapping_rows = (
        mapping_rows
        if mapping_rows is not None
        else [
            (
                6232028590692045532,
                "dataset-1",
                "oss://source/dataset",
                "ep_exact",
                0,
                "camera",
                "a" * 64,
            ),
            (
                6501917621962489000,
                "dataset-1",
                "oss://source/dataset",
                "ep_near",
                1,
                "wrist",
                "b" * 64,
            ),
        ]
    )
    root = tmp_path / "artifacts"
    store = PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL, create=True)
    source = tmp_path / "source"
    source.mkdir()
    index_path = source / "index.faiss"
    index_path.write_text(
        json.dumps({"dimension": dimension, "entries": entries, "index_type": index_type}),
        encoding="utf-8",
    )
    mapping_path = source / "mapping.sqlite3"
    if mapping_payload is not None:
        mapping_path.write_bytes(mapping_payload)
    else:
        database = sqlite3.connect(mapping_path)
        database.execute(
            mapping_schema
            or "CREATE TABLE vectors(faiss_id INTEGER PRIMARY KEY, dataset_id TEXT NOT NULL, "
            "dataset_uri TEXT NOT NULL, episode_uid TEXT NOT NULL, source_order INTEGER NOT NULL, "
            "stream TEXT NOT NULL, vector_sha256 TEXT NOT NULL)"
        )
        if mapping_schema is None:
            database.executemany("INSERT INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)", mapping_rows)
        database.commit()
        database.close()
    index_ref = _commit_file(store, index_path, "payload/index.faiss", "faiss-index")
    mapping_ref = _commit_file(
        store, mapping_path, "payload/mapping.sqlite3", "faiss-index-mapping"
    )
    manifest = FaissIndexManifest(
        dataset_id="dataset-1",
        dataset_uri="oss://source/dataset",
        run_id="run-1",
        expected_episode_uids=("ep_exact", "ep_near") if entries else (),
        completed_episode_uids=("ep_exact", "ep_near") if entries else (),
        failed_episode_uids=(),
        vector_count=len(entries),
        dimension=dimension,
        operator_fingerprint="fingerprint",
        operator_metadata=_METADATA,
        dependency_versions={"faiss": "test", "numpy": "test"},
        index_ref=index_ref,
        mapping_ref=mapping_ref,
    )
    manifest_path = source / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    manifest_ref = _commit_file(store, manifest_path, "published/manifest.json", "manifest")
    return manifest_ref.location.uri, StoreSet({"artifacts": store}), root


def test_query_returns_ranked_identity_rows_and_filters_sentinel(
    tmp_path: Path, fake_faiss_query: None
) -> None:
    manifest_uri, stores, _ = _published_index(tmp_path)

    hits = query_faiss_index(manifest_uri, [1.0, 0.0], top_k=3, stores=stores)

    assert [(hit.episode_uid, hit.stream) for hit in hits] == [
        ("ep_exact", "camera"),
        ("ep_near", "wrist"),
    ]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].to_dict()["faiss_id"] == 6232028590692045532


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_query_rejects_non_positive_integer_top_k(
    tmp_path: Path, fake_faiss_query: None, top_k: object
) -> None:
    manifest_uri, stores, _ = _published_index(tmp_path)
    with pytest.raises((TypeError, ValueError), match="top_k"):
        query_faiss_index(manifest_uri, [1.0, 0.0], top_k=top_k, stores=stores)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        ([[1.0, 0.0]], "one-dimensional"),
        ([1.0], "dimension"),
        ([float("nan"), 0.0], "finite"),
        ([float("inf"), 0.0], "finite"),
        ([0.0, 0.0], "zero vector"),
    ],
)
def test_query_validates_vector(
    tmp_path: Path, fake_faiss_query: None, vector: Any, message: str
) -> None:
    manifest_uri, stores, _ = _published_index(tmp_path)
    with pytest.raises(DataInvariantError, match=message):
        query_faiss_index(manifest_uri, vector, top_k=1, stores=stores)


def test_query_rejects_complex_vector_before_float32_conversion(
    tmp_path: Path, fake_faiss_query: None
) -> None:
    np = import_module("numpy")
    manifest_uri, stores, _ = _published_index(tmp_path)
    for vector in ([1.0 + 2.0j, 0.0], np.asarray([1.0 + 2.0j, 0.0])):
        with pytest.raises(DataInvariantError, match="complex"):
            query_faiss_index(manifest_uri, vector, top_k=1, stores=stores)


@pytest.mark.parametrize("zero_vector", [False, True])
def test_query_rejects_l2_index_even_when_wrapped_in_id_map2_before_zero_return(
    tmp_path: Path, fake_faiss_query: None, zero_vector: bool
) -> None:
    options = {"entries": [], "mapping_rows": [], "dimension": 0} if zero_vector else {}
    manifest_uri, stores, _ = _published_index(tmp_path, index_type="flat_l2", **options)
    with pytest.raises(DataInvariantError, match="IndexFlatIP"):
        query_faiss_index(manifest_uri, [1.0, 0.0], top_k=1, stores=stores)


def test_query_rejects_non_inner_product_metric(tmp_path: Path, fake_faiss_query: None) -> None:
    manifest_uri, stores, _ = _published_index(tmp_path, index_type="bad_metric")
    with pytest.raises(DataInvariantError, match="METRIC_INNER_PRODUCT"):
        query_faiss_index(manifest_uri, [1.0, 0.0], top_k=1, stores=stores)


def test_query_validates_unreturned_mapping_rows_before_search(
    tmp_path: Path, fake_faiss_query: None
) -> None:
    rows = [
        (
            6232028590692045532,
            "dataset-1",
            "oss://source/dataset",
            "ep_exact",
            0,
            "camera",
            "a" * 64,
        ),
        (
            6501917621962489000,
            "wrong-dataset",
            "oss://source/dataset",
            "ep_near",
            1,
            "wrist",
            "b" * 64,
        ),
    ]
    manifest_uri, stores, _ = _published_index(tmp_path, mapping_rows=rows)
    with pytest.raises(DataInvariantError, match="mapping identity"):
        query_faiss_index(manifest_uri, [1.0, 0.0], top_k=1, stores=stores)


def test_query_rejects_mapping_row_count_and_faiss_id_set_mismatch(
    tmp_path: Path, fake_faiss_query: None
) -> None:
    exact_row = (
        6232028590692045532,
        "dataset-1",
        "oss://source/dataset",
        "ep_exact",
        0,
        "camera",
        "a" * 64,
    )
    manifest_uri, stores, _ = _published_index(tmp_path, mapping_rows=[exact_row])
    with pytest.raises(DataInvariantError, match="count"):
        query_faiss_index(manifest_uri, [1.0, 0.0], top_k=1, stores=stores)

    other_id_row = (
        6501917621962489000,
        "dataset-1",
        "oss://source/dataset",
        "ep_near",
        0,
        "wrist",
        "b" * 64,
    )
    manifest_uri, stores, _ = _published_index(
        tmp_path / "id-set",
        entries=[(6232028590692045532, [1.0, 0.0])],
        mapping_rows=[other_id_row],
    )
    with pytest.raises(DataInvariantError, match="ID set"):
        query_faiss_index(manifest_uri, [0.0, 0.0], top_k=1, stores=stores)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mapping_payload": b"not sqlite"}, "mapping"),
        (
            {
                "mapping_schema": "CREATE TABLE vectors(faiss_id INTEGER PRIMARY KEY)",
            },
            "schema",
        ),
        (
            {
                "mapping_rows": [
                    (
                        6232028590692045532,
                        "dataset-1",
                        "oss://source/dataset",
                        "ep_exact",
                        0,
                        "camera",
                        "a" * 64,
                    )
                ]
            },
            "count",
        ),
    ],
)
def test_zero_vector_index_still_validates_entire_mapping(
    tmp_path: Path,
    fake_faiss_query: None,
    kwargs: dict[str, object],
    message: str,
) -> None:
    manifest_uri, stores, _ = _published_index(
        tmp_path,
        entries=[],
        dimension=0,
        **kwargs,  # type: ignore[arg-type]
    )
    with pytest.raises(DataInvariantError, match=message):
        query_faiss_index(manifest_uri, [0.0, 0.0], top_k=1, stores=stores)


def test_query_closes_read_only_mapping_when_pragma_fails(
    tmp_path: Path,
    fake_faiss_query: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import recipe.govern.vector.faiss_index as module

    manifest_uri, stores, _ = _published_index(tmp_path)

    class BrokenConnection:
        closed = False

        def execute(self, statement: str) -> None:
            raise sqlite3.DatabaseError(f"failed: {statement}")

        def close(self) -> None:
            self.closed = True

    connection = BrokenConnection()
    monkeypatch.setattr(module.sqlite3, "connect", lambda *args, **kwargs: connection)

    with pytest.raises(DataInvariantError, match="mapping"):
        query_faiss_index(manifest_uri, [1.0, 0.0], top_k=1, stores=stores)
    assert connection.closed is True


def test_zero_vector_index_returns_no_hits_before_vector_normalization(
    tmp_path: Path, fake_faiss_query: None
) -> None:
    manifest_uri, stores, _ = _published_index(tmp_path, entries=[], mapping_rows=[], dimension=0)
    assert query_faiss_index(manifest_uri, [0.0, 0.0], top_k=1, stores=stores) == ()


def test_query_rejects_corrupted_artifact_identity(tmp_path: Path, fake_faiss_query: None) -> None:
    manifest_uri, stores, root = _published_index(tmp_path)
    (root / "payload/index.faiss").write_bytes(b"corrupt")
    with pytest.raises(DataInvariantError, match="identity"):
        query_faiss_index(manifest_uri, [1.0, 0.0], top_k=1, stores=stores)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [
            (
                6232028590692045532,
                "other-dataset",
                "oss://source/dataset",
                "ep_exact",
                0,
                "camera",
                "a" * 64,
            )
        ],
    ],
)
def test_query_rejects_missing_or_corrupt_mapping_identity(
    tmp_path: Path, fake_faiss_query: None, rows: list[tuple[object, ...]]
) -> None:
    manifest_uri, stores, _ = _published_index(
        tmp_path,
        entries=[(6232028590692045532, [1.0, 0.0])],
        mapping_rows=rows,
    )
    with pytest.raises(DataInvariantError, match="identity"):
        query_faiss_index(manifest_uri, [1.0, 0.0], top_k=1, stores=stores)


def test_query_uses_exact_manifest_uri_without_latest_discovery(
    tmp_path: Path, fake_faiss_query: None
) -> None:
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)
    missing = store.resolve("missing/manifest.json", role=StorageRole.ARTIFACT).uri
    with pytest.raises(FileNotFoundError, match="does not exist"):
        query_faiss_index(missing, [1.0, 0.0], top_k=1, stores=StoreSet({"store": store}))


@pytest.mark.parametrize(
    "vector",
    [
        pytest.param([1.0, 0.0], id="float64"),
        pytest.param([[1.0, 0.0]], id="two-dimensional"),
    ],
)
def test_cli_rejects_non_float32_1d_npy_before_query(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], vector: list[Any]
) -> None:
    np = import_module("numpy")
    vector_path = tmp_path / "vector.npy"
    dtype = np.float32 if isinstance(vector[0], list) else np.float64
    np.save(vector_path, np.asarray(vector, dtype=dtype))
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(
        "storage:\n"
        "  stores:\n"
        "    artifacts:\n"
        "      provider: posix\n"
        f"      root_uri: {(tmp_path / 'artifacts').resolve().as_uri()}\n"
        "      scope: node_local\n"
        "      options:\n"
        "        create: true\n",
        encoding="utf-8",
    )

    assert (
        main(
            [
                "--deployment",
                str(deployment),
                "--manifest",
                (tmp_path / "missing.json").as_uri(),
                "--vector",
                str(vector_path),
                "--top-k",
                "1",
            ]
        )
        == 1
    )
    assert "float32" in capsys.readouterr().err


def test_cli_reports_missing_faiss_extra_concisely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import recipe.govern.vector.faiss_index as module

    np = import_module("numpy")
    vector_path = tmp_path / "vector.npy"
    np.save(vector_path, np.asarray([1.0, 0.0], dtype=np.float32))
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(
        "storage:\n"
        "  stores:\n"
        "    artifacts:\n"
        "      provider: posix\n"
        f"      root_uri: {(tmp_path / 'artifacts').resolve().as_uri()}\n"
        "      scope: node_local\n"
        "      options:\n"
        "        create: true\n",
        encoding="utf-8",
    )
    real_import = import_module
    monkeypatch.setattr(
        module,
        "import_module",
        lambda name: (
            (_ for _ in ()).throw(ModuleNotFoundError(name))
            if name == "faiss"
            else real_import(name)
        ),
    )

    assert (
        main(
            [
                "--deployment",
                str(deployment),
                "--manifest",
                (tmp_path / "missing.json").as_uri(),
                "--vector",
                str(vector_path),
                "--top-k",
                "1",
            ]
        )
        == 1
    )
    error = capsys.readouterr().err
    assert error.startswith("ERROR recipe-faiss-query:")
    assert "roboflywheel-recipe[faiss]" in error
