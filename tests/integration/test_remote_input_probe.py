"""Contract coverage for the remote-input example operator on synthetic data.

The real OSS/ModelScope runs are environment-gated acceptance, not default-gate
tests; this exercises the same operator file and Recipe shape through the
public CLI against the checked-in synthetic Dataset.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from recipe.deployment import load_deployment_profile

pytestmark = pytest.mark.ray
ROOT = Path(__file__).resolve().parents[2]
STAGE_FILE = ROOT / "examples/operators/remote_input_probe.py"


def _run(tmp_path: Path, *, field: object = None) -> subprocess.CompletedProcess[str]:
    document = load_deployment_profile(ROOT / "examples/config/basic_208_deployment.yaml").to_dict()
    document["paths"] = {
        "local_root": str(tmp_path / "workspace"),
        "worker_root": str(tmp_path / "workers"),
    }
    document["storage"]["sources"] = [
        {
            "provider": "posix",
            "root_uri": str(ROOT / "examples/data/synthetic_208"),
            "scope": "cluster_shared",
        }
    ]
    document["storage"]["publication"]["root_uri"] = str(tmp_path / "publication")
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(document))
    parameters: dict[str, object] = {} if field is None else {"field": field}
    recipe = {
        "recipe": {"name": "remote_input_probe_test", "schema_version": "1.0"},
        "govern": {
            "sample": {
                "pipeline": [{"remote_input_probe": parameters}],
                "reader": {
                    "type": "lerobot",
                    "paths": [str(ROOT / "examples/data/synthetic_208/source_b")],
                },
                "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
            }
        },
        "mixes": {"all": {"sources": [{"use": "sample", "weight": 1.0}]}},
    }
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    environment.pop("RAY_ADDRESS", None)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "recipe.cli.run",
            "--config",
            str(recipe_path),
            "--deployment",
            str(deployment),
            "--stage-file",
            str(STAGE_FILE),
            "--execution-id",
            "remote-input-probe-test",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=240,
    )


def test_remote_input_probe_publishes_attributes_and_tag(tmp_path: Path) -> None:
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    summary = json.loads(
        next(
            line.removeprefix("summary=")
            for line in result.stdout.splitlines()
            if line.startswith("summary=")
        )
    )
    assert summary["episodes"]["succeeded"] == summary["episodes"]["total"] == 2
    assert summary["episodes"]["failed"] == summary["episodes"]["filtered"] == 0

    publication = tmp_path / "publication"
    governance = list(publication.glob("datasets/*/meta/roboflywheel/governance/*.parquet"))
    assert len(governance) == 1
    table = pq.read_table(governance[0])
    assert table.num_rows == 2
    assert table.column("probe_frame_count").to_pylist() == [10, 10]
    durations = table.column("probe_duration_seconds").to_pylist()
    assert durations == [pytest.approx(9 / 30)] * 2
    assert table.column("remote_input_probed").to_pylist() == [True, True]

    manifests = list(
        publication.glob("manifests/roboflywheel/manifests/by-digest/*/manifest.parquet")
    )
    assert len(manifests) == 1
    assert pq.read_table(manifests[0]).num_rows == 2

    catalog = list(
        publication.glob("collections/*/roboflywheel/catalogs/*/generations/*/catalog-*.parquet")
    )
    assert len(catalog) == 1
    assert pq.read_table(catalog[0]).column("probe_frame_count").to_pylist() == [10, 10]


def test_remote_input_probe_rejects_empty_field_at_load(tmp_path: Path) -> None:
    result = _run(tmp_path, field="")
    assert result.returncode == 1
    assert "field must be a non-empty string" in result.stderr + result.stdout
