"""Explicit synthetic metadata fixtures for Training Data Plan tests and scale gates."""

import pyarrow as pa

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.sorting import TrainingResources
from recipe.common.storage import StorageScope, StoreSet
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.object import ObjectArtifactStore
from recipe.common.storage.providers.posix import PosixArtifactStore
from recipe.govern.govern_artifacts import index_schema
from recipe.govern.governance.catalog.schema import catalog_arrow_schema
from tests.storage_fakes import FakeOssTransport


def make_artifacts(tmp_path, backend="posix", batch=7):
    store = (
        PosixArtifactStore(tmp_path / "store", scope=StorageScope.CLUSTER_SHARED, create=True)
        if backend == "posix"
        else ObjectArtifactStore("oss://test/training", transport=FakeOssTransport())
    )
    return TrainingArtifacts(
        StoreSet({"publication": store}),
        "publication",
        tmp_path / "scratch",
        TrainingResources(batch_size=batch, sort_budget_bytes=1500, merge_fan_in=2),
    )


def fixture_receipt(artifacts, n=23, prefix="fixture", dimension=1):
    components = [{"name": f"x{i}", "unit": "test_only"} for i in range(dimension)]
    field = {"components": components}
    payload = artifacts.commit_json(prefix + "/source.json", {"test_only": True})
    reference = {"uri": payload["location"]["uri"]}
    datasets = [
        {
            "dataset_id": "dataset-a",
            "dataset_uri": "file:///test/dataset",
            "read_root_uri": "file:///test/dataset",
            "format_name": "lerobot_v21",
            "fields": {"action": {**field, "transform_digest": "native-test"}},
            "metadata": [reference],
        }
    ]

    def index_rows():
        for i in range(n):
            yield {
                "dataset_ordinal": 0,
                "source_order": i,
                "episode_uid": f"uid-{i:08d}",
                "episode_key": str(i),
                "frame_count": 2,
                "files_json": canonical_bytes({"data": reference, "media": {}}).decode(),
            }

    index = artifacts.write_rows(prefix + "/index", index_rows(), index_schema())
    descriptor = artifacts.commit_json(
        prefix + "/data.json", {"datasets": datasets, "index": index}
    )

    def catalog_rows():
        for i in range(n):
            yield {
                "episode_uid": f"uid-{i:08d}",
                "dataset_ordinal": 0,
                "episode_key": str(i),
                "source_order": i,
                "data_path": "data",
                "frame_count": 2,
                "task_names": [],
                "task_count": 0,
                "episode_state": "filtered" if i % 7 == 0 else "active",
            }

    catalog = artifacts.write_rows(prefix + "/catalog", catalog_rows(), catalog_arrow_schema())
    stats_schema = pa.schema(
        [
            ("dataset_ordinal", pa.int32()),
            ("source_order", pa.int64()),
            ("episode_uid", pa.string()),
            ("fields_json", pa.string()),
        ]
    )

    def stats_rows():
        for i in range(n):
            stats = {
                **field,
                "count": [2] * dimension,
                "mean": [float(i)] * dimension,
                "M2": [2.0] * dimension,
                "min": [i - 1.0] * dimension,
                "max": [i + 1.0] * dimension,
                "transform_digest": "native-test",
            }
            yield {
                "dataset_ordinal": 0,
                "source_order": i,
                "episode_uid": f"uid-{i:08d}",
                "fields_json": canonical_bytes({"action": stats}).decode(),
            }

    statistics = artifacts.write_rows(prefix + "/statistics", stats_rows(), stats_schema)
    catalog_manifest = artifacts.commit_json(prefix + "/catalog.json", {"shards": catalog})
    receipt = {
        "kind": "govern",
        "complete": True,
        "compute_identity": digest(prefix),
        "episode_count": n,
        "datasets": datasets,
        "governance": [],
        "data_descriptor": descriptor,
        "statistics": statistics,
        "statistics_summary": None,
        "catalog": {
            "shards": [{"artifact_ref": x} for x in catalog],
            "manifest_ref": catalog_manifest,
        },
    }
    reseal_govern(receipt)
    receipt["schema_version"] = "1"
    return receipt


def reseal_govern(receipt):
    receipt["govern_receipt"] = {
        "schema_version": "govern-receipt/v2",
        "fixture": {
            k: v
            for k, v in receipt.items()
            if k not in {"receipt_digest", "govern_receipt", "schema_version"}
        },
    }
    receipt["receipt_digest"] = digest(receipt["govern_receipt"])


def v2_sample_library(artifacts, receipt, prefix):
    """Build a real v2 closure from temporary same-frame records, without golden files."""
    import hashlib

    from recipe.training.sample_statistics import QUANTILE_CAPACITY, frame_rank

    manifest = artifacts.read_json(receipt["manifest"])
    assert (manifest["action_delta"] or {}).get("reference") != "window_start_state"
    stats = artifacts.read_json(receipt["stats"])
    identity = digest({"v2_fixture": receipt["identity"]})
    manifest.update(curator_library_schema=2, library_digest=identity)
    manifest.pop("statistics_counts")
    manifest["implementation"]["sample_contract"] = 2
    meta = stats["_meta"]
    q = dict(meta["quantiles"]["state"])
    q["all_frames"] = q.pop("all_values")
    keys = sorted(
        (
            frame_rank(row["dataset_id"], row["episode_uid"], i),
            row["dataset_id"],
            row["episode_uid"],
            i,
        )
        for row in artifacts.iter_rows(receipt["lineage"])
        for i in range(row["frame_count"])
    )[:QUANTILE_CAPACITY]
    q["candidate_digest"] = hashlib.sha256(canonical_bytes(keys)).hexdigest()
    meta.update(
        schema_version=2,
        library_id=identity,
        counting="real_frames_once_before_windows_and_padding",
        quantiles=q,
    )
    meta.pop("counts")
    return artifacts.commit_receipt(
        prefix + "/receipt.json",
        {
            **receipt,
            "sample_contract": 2,
            "identity": identity,
            "manifest": artifacts.commit_json(prefix + "/manifest.json", manifest),
            "stats": artifacts.commit_json(prefix + "/stats.json", stats),
        },
    )
