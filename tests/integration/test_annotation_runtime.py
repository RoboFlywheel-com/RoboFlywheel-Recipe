# ruff: noqa: E402, I001
from __future__ import annotations

from tests.collection_fixtures import load_test_collection

import json
import shutil
from pathlib import Path
from urllib.parse import quote

import pytest

pytest.importorskip("ray")
pytestmark = [pytest.mark.ray, pytest.mark.usefixtures("example_stage_registry")]

from recipe.govern.checkpoint import load_run_checkpoint
from recipe.govern.governance import (
    AnnotationFormat,
    AnnotationPublicationError,
    AnnotationPublisher,
    AnnotationPublishResult,
    read_annotation_file,
)
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader
from recipe.common.storage import (
    DatasetRoute,
    OssArtifactStore,
    PosixArtifactStore,
    PublicationMode,
    PublicationStorageProfile,
    StorageProfile,
    StorageScope,
    StoreProfile,
    StoreSet,
)
from tests.storage_fakes import FakeOssTransport

SOURCE_ROOT = load_test_collection()
DATASET_NAMES = ("lerobot_pusht", "lerobot_sample_dataset")


def _recipe(dataset_paths: list[Path]) -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "annotation-runtime",
            "reader": {
                "type": "lerobot",
                "paths": [str(path) for path in dataset_paths],
                "semantic_map": {},
                "validators": [],
                "max_episodes_per_task": 100,
                "max_frames_per_task": None,
            },
            "pipeline": [
                {
                    "example_derivation": {
                        "label_en": "whole episode",
                        "track_name": "subtask",
                        "fps": 30,
                    },
                    "outputs": {"tags": ["derived"]},
                }
            ],
            "writer": {"type": "governance_sidecar"},
        }
    )


def test_annotation_runtime_unified_publishes_locally_without_oss_writes(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()
    dataset_paths = []
    for name in DATASET_NAMES:
        target = dataset_root / name
        shutil.copytree(SOURCE_ROOT / name, target)
        dataset_paths.append(target)

    publication_root = (tmp_path / "publication").resolve()
    transport = FakeOssTransport()
    profile = StorageProfile(
        stores={
            "datasets": StoreProfile(
                provider="posix",
                root_uri=dataset_root.resolve().as_uri(),
                scope=StorageScope.CLUSTER_SHARED,
            ),
            "oss_publication": StoreProfile(
                provider="aliyun_oss",
                root_uri="oss://publication-bucket/output",
                credential_profile="unused",
            ),
            "run_publication": StoreProfile(
                provider="posix",
                root_uri=publication_root.as_uri(),
                scope=StorageScope.CLUSTER_SHARED,
                options={"create": True},
            ),
        },
        datasets=(
            DatasetRoute(
                source_root_uri=dataset_root.resolve().as_uri(),
                publish_root_uri="oss://publication-bucket/output",
            ),
        ),
        publication=PublicationStorageProfile(
            mode=PublicationMode.UNIFIED,
            store="run_publication",
        ),
    )
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                dataset_root,
                scope=StorageScope.CLUSTER_SHARED,
            ),
            "oss_publication": OssArtifactStore(
                "oss://publication-bucket/output",
                transport=transport,
            ),
            "run_publication": PosixArtifactStore(
                publication_root,
                scope=StorageScope.CLUSTER_SHARED,
                create=True,
            ),
        },
        profile=profile,
    )
    run_id = "annotation-local-only-runtime"

    result = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "governance-scratch",
        annotation_scratch_root=tmp_path / "annotation-scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "workspace"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoint"),
        },
    ).run(_recipe(dataset_paths), run_id=run_id)

    assert result.output.total_episodes == 208
    assert len(result.annotations) == len(DATASET_NAMES)
    assert all(item.jsonl_status == "published" for item in result.annotations)
    for name in DATASET_NAMES:
        sidecar_root = (
            publication_root
            / "datasets"
            / quote(dataset_root.as_uri(), safe="")
            / name
            / "meta"
            / "roboflywheel"
        )
        assert (sidecar_root / "governance" / f"{run_id}.parquet").is_file()
        assert (sidecar_root / "annotations" / f"{run_id}.parquet").is_file()
        assert (sidecar_root / "annotations" / f"{run_id}.jsonl").is_file()
        source_sidecar_root = dataset_root / name / "meta" / "roboflywheel"
        assert not (source_sidecar_root / "governance" / f"{run_id}.parquet").exists()
        assert not (source_sidecar_root / "annotations" / f"{run_id}.parquet").exists()
        assert not (source_sidecar_root / "annotations" / f"{run_id}.jsonl").exists()
    assert transport.objects == {}
    assert transport.delete_attempts == 0
    qualification = json.loads(
        (
            tmp_path / "workspace" / "runs" / run_id / "evidence" / "storage-qualification.json"
        ).read_text(encoding="utf-8")
    )
    results = {item["store_name"]: item for item in qualification["stores"]}
    assert qualification["run_id"] == run_id
    assert results["oss_publication"]["exact_key_verified"] is False
    assert results["run_publication"]["exact_key_verified"] is True


def test_annotation_runtime_replays_result_shards_and_warns_on_publish_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()
    dataset_paths = []
    for name in DATASET_NAMES:
        target = dataset_root / name
        shutil.copytree(SOURCE_ROOT / name, target)
        dataset_paths.append(target)

    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                dataset_root,
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )
    checkpoint_root = tmp_path / "checkpoint"
    environment = {
        "EC_RUN_DIR": str(tmp_path / "workspace"),
        "EC_CHECKPOINT_DIR": str(checkpoint_root),
    }
    recipe = _recipe(dataset_paths)
    run_id = "annotation-runtime-run"

    reader = recipe.bind(Runtime().registry).reader
    assert isinstance(reader, LeRobotReader)
    plans = reader.build_task_plans()
    expected_counts = {plan.manifest.dataset_uri: len(plan.episode_refs) for plan in plans}

    original_publish = AnnotationPublisher.publish
    published_results: dict[str, AnnotationPublishResult] = {}

    def remember_annotation_publish(
        self: AnnotationPublisher,
        **kwargs: object,
    ) -> AnnotationPublishResult:
        published = original_publish(self, **kwargs)  # type: ignore[arg-type]
        published_results[published.source_dataset_uri] = published
        if len(published_results) == len(dataset_paths):
            raise KeyboardInterrupt("simulate Driver interruption after annotation publication")
        return published

    monkeypatch.setattr(AnnotationPublisher, "publish", remember_annotation_publish)

    with pytest.raises(KeyboardInterrupt, match="after annotation publication"):
        Runtime(
            stores=stores,
            governance_scratch_root=tmp_path / "governance-scratch",
            annotation_scratch_root=tmp_path / "annotation-scratch",
            environment=environment,
        ).run(recipe, run_id=run_id)

    published_bytes: dict[Path, bytes] = {}
    for dataset_path in dataset_paths:
        annotation_root = dataset_path / "meta" / "roboflywheel" / "annotations"
        parquet_path = annotation_root / f"{run_id}.parquet"
        jsonl_path = annotation_root / f"{run_id}.jsonl"
        assert parquet_path.is_file()
        assert jsonl_path.is_file()
        published_bytes[parquet_path] = parquet_path.read_bytes()
        published_bytes[jsonl_path] = jsonl_path.read_bytes()

        rows = read_annotation_file(parquet_path, storage_format=AnnotationFormat.PARQUET)
        assert rows == read_annotation_file(
            jsonl_path,
            storage_format=AnnotationFormat.JSONL,
        )
        assert len(rows) == expected_counts[dataset_path.resolve().as_uri()]
        assert all(row.producer.name == "example_derivation" for row in rows)
        assert all(row.child_key is not None and row.empty_reason is None for row in rows)

    interrupted = load_run_checkpoint(checkpoint_root, run_id=run_id)
    assert interrupted is not None
    assert interrupted.status == "running"

    replayed_datasets: set[str] = set()

    def fail_annotation_publish(
        self: AnnotationPublisher,
        **kwargs: object,
    ) -> None:
        manifest = kwargs["manifest"]
        replayed_datasets.add(manifest.dataset_uri)  # type: ignore[union-attr]
        published = published_results[manifest.dataset_uri]  # type: ignore[union-attr]
        raise AnnotationPublicationError(
            "simulated JSONL publication failure",
            failed_format="jsonl",
            parquet_ref=published.parquet_ref,
        )

    monkeypatch.setattr(AnnotationPublisher, "publish", fail_annotation_publish)
    # Disable both direct recovery and settled-Dataset completion reuse; which
    # Dataset settles before the interruption depends on publication scheduling.
    from recipe.govern.governance.segmented_finalization import SegmentedGovernanceSpool

    monkeypatch.setattr(AnnotationPublisher, "recover_existing", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        SegmentedGovernanceSpool, "load_dataset_completion", lambda *args, **kwargs: None
    )
    caplog.set_level("WARNING", logger="recipe.govern.pipeline.runtime")

    resumed = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "governance-scratch",
        annotation_scratch_root=tmp_path / "annotation-scratch",
        environment=environment,
    ).run(recipe, run_id=run_id)

    assert resumed.resume is not None
    assert resumed.resume.total_episodes == sum(expected_counts.values()) == 208
    assert resumed.resume.restored_episodes == 208
    assert resumed.resume.processed_episodes == 0
    assert resumed.resume.unresolved_episodes == 0
    # Durable completion records may reuse some Dataset publications; only the
    # remaining Datasets reach the injected annotation publication failure.
    assert replayed_datasets
    assert replayed_datasets <= set(expected_counts)
    assert set(resumed.incomplete_annotation_datasets) == replayed_datasets
    assert {item.source_dataset_uri for item in resumed.annotations} == (
        set(expected_counts) - replayed_datasets
    )
    finalized = load_run_checkpoint(checkpoint_root, run_id=run_id)
    assert finalized is not None
    assert finalized.status == "finalized"
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "annotation publication failed and will not block run finalization"
        in record.getMessage()
    ]
    assert len(warnings) == len(replayed_datasets)
    assert all("parquet_status=published jsonl_status=failed" in message for message in warnings)
    assert all("parquet_ref={" in message and "jsonl_ref=null" in message for message in warnings)
    assert all(
        any(
            f"dataset_uri={dataset_uri}" in message
            and published_results[dataset_uri].parquet_ref.location.uri in message
            for message in warnings
        )
        for dataset_uri in replayed_datasets
    )
    for path, payload in published_bytes.items():
        assert path.read_bytes() == payload
