"""Exercise the checked-in public example, including its actual data and CLI."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from recipe.deployment import load_deployment_profile
from recipe.training.local_samples import LocalTrainingSamples

pytestmark = pytest.mark.ray
ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/config"


def _identities(root: Path) -> dict[str, str]:
    # Mix/Training leases may be renewed; they are control state, not published artifacts.
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
        and "mix-claims" not in path.parts
        and not (path.name == "claim.json" and "training_samples" in path.parts)
    }


@pytest.mark.parametrize("entrypoint", ["cli", "python"])
def test_public_208_example_publishes_and_reuses_all_artifacts(
    tmp_path: Path, entrypoint: str
) -> None:
    source = ROOT / "examples/data/synthetic_208"
    source_before = _identities(source)
    document = load_deployment_profile(EXAMPLE / "basic_208_deployment.yaml").to_dict()
    document["paths"] = {
        "local_root": str(tmp_path / "workspace"),
        "worker_root": str(tmp_path / "workers"),
    }
    publication = tmp_path / "publication"
    document["storage"]["publication"]["root_uri"] = str(publication)
    document["storage"]["training"]["root_uri"] = str(publication / "training_samples")
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(document))
    prefix = (
        [sys.executable, "-m", "recipe.cli.run", "--config"]
        if entrypoint == "cli"
        else [sys.executable, str(ROOT / "examples/run_minimal_pipeline.py"), "--recipe"]
    )
    command = [
        *prefix,
        str(EXAMPLE / "basic_208_recipe.yaml"),
        "--deployment",
        str(deployment),
        "--execution-id",
        "public-basic-208",
    ]
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    environment.pop("RAY_ADDRESS", None)
    receipts = []
    published_before = None
    for attempt in (1, 2):
        result = subprocess.run(
            command,
            cwd=ROOT if entrypoint == "cli" else tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=240,
        )
        (tmp_path / f"attempt-{attempt}.stdout.log").write_text(result.stdout)
        (tmp_path / f"attempt-{attempt}.stderr.log").write_text(result.stderr)
        assert result.returncode == 0, result.stderr
        lines = result.stdout.splitlines()
        if entrypoint == "python":
            payload = json.loads(lines[-1])
            assert payload["status"] == "executed"
            assert payload["execution_id"] == "public-basic-208"
            summary = payload["summary"]
            modules = payload["modules"]
            receipts.append(sorted(payload["receipts"].items()))
        else:
            summary = json.loads(
                next(line.removeprefix("summary=") for line in lines if line.startswith("summary="))
            )
            receipts.append(sorted(line for line in lines if line.startswith("receipt=")))
            modules = dict(
                line.removeprefix("module=").split(",", 1)
                for line in lines
                if line.startswith("module=")
            )
        assert modules["training.preview"] == ("executed" if attempt == 1 else "reused")
        assert summary["episodes"]["succeeded"] == summary["episodes"]["total"] == 208
        assert summary["episodes"]["failed"] == summary["episodes"]["filtered"] == 0
        published = _identities(publication)
        if published_before is None:
            published_before = published
        else:
            assert published == published_before
    assert receipts[0] == receipts[1]
    claims = list(publication.glob("manifests/roboflywheel/mix-claims/*.json"))
    assert claims and all(json.loads(path.read_text())["expires"] == 0 for path in claims)
    paths = list(publication.rglob("*.parquet"))
    groups = {
        "governance": [path for path in paths if "governance" in path.parts],
        "catalog": [path for path in paths if path.name.startswith("catalog-")],
        "mix": [path for path in paths if path.name == "manifest.parquet"],
    }
    episode_ids = {}
    for kind, files in groups.items():
        tables = [pq.read_table(path) for path in files]
        assert sum(table.num_rows for table in tables) == 208, kind
        if kind in {"governance", "catalog"}:
            quality_columns = {
                "video_blur_score",
                "video_quality_stream_count",
                "action_quality_score",
                "action_quality_frame_count",
            }
            for table in tables:
                assert quality_columns <= set(table.column_names)
                for name in ("video_blur_score", "action_quality_score"):
                    values = np.asarray(table[name].to_pylist(), dtype=float)
                    assert np.isfinite(values).all()
                    assert ((values >= 0) & (values <= 1)).all()
                assert table["action_quality_frame_count"].to_pylist() == [10] * table.num_rows
                assert all(value >= 1 for value in table["video_quality_stream_count"].to_pylist())
        ids = [uid for table in tables for uid in table.column("episode_uid").to_pylist()]
        assert len(ids) == len(set(ids)) == 208
        episode_ids[kind] = set(ids)
    assert episode_ids["governance"] == episode_ids["catalog"] == episode_ids["mix"]
    assert Counter(pq.read_table(groups["mix"][0]).column("source_ordinal").to_pylist()) == {
        0: 206,
        1: 2,
    }
    training_result = json.loads(
        (
            tmp_path / "workspace/executions/public-basic-208/modules/training/preview/result.json"
        ).read_text()
    )
    delivery = training_result["consumer_delivery"]["manifest_path"]
    with closing(LocalTrainingSamples(delivery)) as samples:
        assert len(samples) == 2288
        pusht, sample = samples[0], samples[len(samples) - 1]
        assert (pusht["dataset_key"], sample["dataset_key"]) == ("pusht", "sample")
        assert np.asarray(pusht["action"]).shape == (3, 2)
        assert np.asarray(sample["action"]).shape == (3, 7)
        assert pusht["image_bytes"] and sample["image_bytes"]
    assert _identities(source) == source_before
