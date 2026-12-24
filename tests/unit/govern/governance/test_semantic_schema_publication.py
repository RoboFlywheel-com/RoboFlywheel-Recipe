from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import DatasetManifest
from recipe.common.storage import (
    ArtifactConflictError,
    OssArtifactStore,
    OutputRouter,
    PosixArtifactStore,
    StorageError,
    StorageProfile,
    StorageScope,
    StoreSet,
    VerificationLevel,
    VerificationResult,
    VerificationStatus,
)


def schema_publisher(
    tmp_path: Path, *, object_store: bool = False, run_id: str = "schema-run", derived: bool = False
):
    from recipe.govern.governance.semantic_schema_publication import DatasetSemanticSchemaPublisher

    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    dataset = source / "dataset"
    dataset.mkdir(exist_ok=True)
    output = tmp_path / "output"
    output.mkdir(exist_ok=True)
    source_uri = source.as_uri()
    output_uri = "oss://results/govern" if object_store else output.as_uri()
    publication = (
        OssArtifactStore(output_uri, transport=FakeOssTransport(), write_prefixes=("datasets",))
        if object_store
        else PosixArtifactStore(output, scope=StorageScope.CLUSTER_SHARED)
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {"provider": "posix", "root_uri": source_uri, "scope": "cluster_shared"},
                "publication": {
                    "provider": "aliyun_oss" if object_store else "posix",
                    "root_uri": output_uri,
                    **({} if object_store else {"scope": "cluster_shared"}),
                },
            },
            "datasets": [{"source_root_uri": source_uri}],
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    router = OutputRouter(
        StoreSet(
            {
                "source": PosixArtifactStore(source, scope=StorageScope.CLUSTER_SHARED),
                "publication": publication,
            },
            profile=profile,
        )
    )
    publisher = DatasetSemanticSchemaPublisher(
        router=router,
        run_id=run_id,
        stage_name="dataset_semantic_parsing",
        scratch_root=tmp_path / "scratch",
        include_dataset_outputs=derived,
    )
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=dataset.as_uri(),
        episode_index_uri=(dataset / "meta/episodes.jsonl").as_uri(),
    )
    return publisher, manifest, publication


@pytest.mark.parametrize("object_store", [False, True])
@pytest.mark.parametrize("derived", [False, True])
def test_schema_publication_preserves_complete_json_at_exact_result_root(
    tmp_path: Path, object_store: bool, derived: bool
):
    publisher, manifest, store = schema_publisher(
        tmp_path, object_store=object_store, derived=derived
    )
    mapping = {"hands": [{"side": "left", "observation": []}], "others": []}
    ref = publisher(manifest, mapping)
    assert ref.location.uri.endswith("/meta/roboflywheel/semantic-parsing/schema-run/schema.json")
    assert ("/schema-run/meta/roboflywheel/" in ref.location.uri) is derived
    assert ref.kind == "dataset_semantic_schema" and ref.producer.run_id == "schema-run"
    with store.open_reader(ref.location) as stream:
        assert json.load(stream) == mapping
    assert not (tmp_path / "source/dataset/meta/schema.json").exists()


@pytest.mark.parametrize("object_store", [False, True])
def test_same_run_schema_is_idempotent_and_conflicts_do_not_overwrite(
    tmp_path: Path, object_store: bool
):
    publisher, manifest, store = schema_publisher(tmp_path, object_store=object_store)
    first = publisher(manifest, {"hands": []})
    assert publisher(manifest, {"hands": []}).sha256 == first.sha256
    with pytest.raises(ArtifactConflictError):
        publisher(manifest, {"hands": [{"side": "left"}]})
    with store.open_reader(first.location) as stream:
        assert json.load(stream) == {"hands": []}


def test_distinct_runs_keep_independent_schemas(tmp_path: Path):
    first, manifest, _ = schema_publisher(tmp_path, run_id="first")
    second, _, _ = schema_publisher(tmp_path, run_id="second")
    a = first(manifest, {"hands": []})
    b = second(manifest, {"hands": [{"side": "right"}]})
    assert a.location.uri != b.location.uri
    assert a.sha256 != b.sha256


def test_source_colocated_schema_uses_exact_dataset_root(tmp_path: Path):
    from recipe.govern.governance.semantic_schema_publication import DatasetSemanticSchemaPublisher

    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    publisher = DatasetSemanticSchemaPublisher(
        router=OutputRouter(StoreSet({"dataset": store})),
        run_id="colocated",
        stage_name="semantic",
        scratch_root=tmp_path / "scratch",
    )
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri=tmp_path.as_uri(),
        episode_index_uri=(tmp_path / "meta/episodes.jsonl").as_uri(),
    )
    ref = publisher(manifest, {"hands": []})
    assert (
        ref.location.uri
        == (tmp_path / "meta/roboflywheel/semantic-parsing/colocated/schema.json").as_uri()
    )


def test_failed_published_identity_is_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    publisher, manifest, store = schema_publisher(tmp_path)
    monkeypatch.setattr(
        store,
        "verify",
        lambda *_args, **_kwargs: VerificationResult(
            valid=False,
            level=VerificationLevel.IDENTITY,
            status=VerificationStatus.CONFLICT,
            message="remote identity mismatch",
        ),
    )
    with pytest.raises(StorageError, match="semantic schema verification failed.*schema-run"):
        publisher(manifest, {"hands": []})
