"""Real Ray: remote Reader and Dataset Sink share one input mirror."""

import json
import os
from collections import Counter
from dataclasses import replace
from urllib.parse import quote

import pyarrow.parquet as pq
import pytest
import yaml
from tests.storage_fakes import FakeOssTransport
from tests.unit.training.test_samples import make_full_recipe

from recipe.common.storage import (
    OssArtifactStore,
    StorageProviderRegistry,
    create_default_storage_registry,
)
from recipe.common.storage.sources import ArtifactStoreDatasetSource
from recipe.execution import run_recipe
from recipe.training.sample_consume import main as consume

pytestmark = pytest.mark.ray


class LoggedSourceTransport(FakeOssTransport):
    def __init__(self, log_path):
        super().__init__()
        self.log_path = log_path

    def open_object(self, **kwargs):
        # The test uses one real node; each serialized Worker records its own GET.
        with self.log_path.open("a") as stream:
            stream.write(json.dumps({"key": kwargs["key"], "pid": os.getpid()}) + "\n")
        return super().open_object(**kwargs)


@pytest.mark.parametrize("cache_mode", ["reusable", "run_scoped"])
def test_remote_reader_sink_and_training_share_mirror(tmp_path, cache_mode):
    recipe_path, deployment_path, raw = make_full_recipe(tmp_path)
    transport = LoggedSourceTransport(tmp_path / "source-reads.jsonl")
    names = ("arms", "mobile")
    for name in names:
        source = tmp_path / "inputs" / name
        for path in source.rglob("*"):
            if path.is_file():
                transport.put_bytes(
                    bucket="bucket",
                    key=f"root/{name}/{path.relative_to(source).as_posix()}",
                    payload=path.read_bytes(),
                    metadata={},
                    forbid_overwrite=True,
                    expected_etag=None,
                )
        raw["govern"][name]["reader"]["paths"] = [f"oss://bucket/root/{name}"]
    recipe_path.write_text(yaml.safe_dump(raw))
    deployment = yaml.safe_load(deployment_path.read_text())
    deployment["storage"]["cache"]["mode"] = cache_mode
    deployment["storage"]["sources"] = [
        {
            "provider": "aliyun_oss",
            "root_uri": "oss://bucket/root",
            "options": {"endpoint": "https://oss.example.invalid"},
        }
    ]
    deployment_path.write_text(yaml.safe_dump(deployment))
    defaults = create_default_storage_registry()
    registry = StorageProviderRegistry()
    registry.register(defaults.require("posix"))
    registry.register(
        replace(
            defaults.require("aliyun_oss"),
            validate_profile=lambda _profile: None,
            validate_credential_strategy=lambda _profile, _credentials: None,
            build_source=lambda profile, _credentials, _budget: ArtifactStoreDatasetSource(
                OssArtifactStore(profile.root_uri, transport=transport, write_prefixes=()),
                owned=True,
            ),
            build=lambda profile, _credentials, _budget: OssArtifactStore(
                profile.root_uri, transport=transport, write_prefixes=()
            ),
        )
    )
    registry.freeze()
    result = run_recipe(
        recipe_path, deployment_path, execution_id="mirror", storage_registry=registry
    )
    assert result.status == "executed"
    assert result.summary["episodes"]["succeeded"] == 4
    reads = [json.loads(line) for line in transport.log_path.read_text().splitlines()]
    payload_reads = Counter(
        item["key"] for item in reads if "/data/" in item["key"] or "/videos/" in item["key"]
    )
    assert len(payload_reads) == 8
    assert set(payload_reads.values()) == {1}, payload_reads
    mirrors = tmp_path / "runs/workers/cache"
    for name in names:
        mirror = mirrors / quote(f"oss://bucket/root/{name}", safe="")
        if cache_mode == "reusable":
            for source in (tmp_path / "inputs" / name).rglob("*"):
                if source.is_file() and source.suffix in {".parquet", ".mp4"}:
                    cached = mirror / source.relative_to(tmp_path / "inputs" / name)
                    assert cached.read_bytes() == source.read_bytes()
                    if source.suffix == ".parquet":
                        assert "roboflywheel.action" not in pq.read_schema(cached).names
        else:
            assert not mirror.exists()
        cleanup = json.loads((tmp_path / f"runs/runs/mirror.{name}/cache-cleanup.json").read_text())
        assert cleanup["status"] == ("not_applicable" if cache_mode == "reusable" else "complete")
    assert not list((tmp_path / "runs/workers/scratch").glob(".episode-dataset-sink-*"))
    report_path = tmp_path / "consumption.json"
    consumer_deployment = tmp_path / "consumer-deployment.yaml"
    consumer_deployment.write_text(
        yaml.safe_dump({**deployment, "storage": {**deployment["storage"], "sources": []}})
    )
    assert (
        consume(
            [
                "--receipt",
                result.training["training.train"]["receipt_ref"]["location"]["uri"],
                "--deployment",
                str(consumer_deployment),
                "--report",
                str(report_path),
            ]
        )
        == 0
    )
    consumption = json.loads(report_path.read_text())
    assert consumption["verified"] and consumption["sample_count"] == 16
    assert consumption["frame_count"] == 12
    resumed = run_recipe(
        recipe_path, deployment_path, execution_id="mirror", storage_registry=registry
    )
    assert resumed.status == "executed" and resumed.receipts == result.receipts
    assert transport.log_path.read_text().splitlines() == [json.dumps(item) for item in reads]
    (tmp_path / "mirror-verification.json").write_text(
        json.dumps(
            {
                "cache_mode": cache_mode,
                "payload_reads": payload_reads,
                "consumption": consumption,
                "resume_receipts_unchanged": True,
            },
            indent=2,
        )
    )
