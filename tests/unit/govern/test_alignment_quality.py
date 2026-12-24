import json
import math
from pathlib import Path

import pytest
from tests.unit.govern.stages.readers.test_lerobot_reader import write_dataset

from recipe.common.core.contracts import digest
from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    ArtifactStoreDatasetSource,
    PosixArtifactStore,
    SourceSet,
    StorageScope,
)
from recipe.govern import alignment_quality

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("numpy")


def _alignment_input(column, width):
    return {"column": column, "layout": "vector", "slice": [0, width]}


def _arm(side):
    return {
        "side": side,
        **{
            role: {
                "row_offset": 0,
                "pose": {
                    "mode": "fk",
                    "source_frame": "base",
                    "fk": {
                        "joints": {
                            "unit": "rad",
                            "names": [f"{side}_joint1", f"{side}_joint2"],
                            "input": _alignment_input(f"{role}.{side}", 2),
                        }
                    },
                },
                "hand": [
                    {
                        "map": {
                            "mode": "affine",
                            "input": _alignment_input(f"{role}.{side}.hand", 1),
                            "indices": [0],
                            "allowed_input_values": None,
                        }
                    }
                ],
            }
            for role in ("state", "action")
        },
    }


@pytest.fixture
def quality_dataset(tmp_path: Path):
    write_dataset(tmp_path, episode_lengths=(5, 60))
    info_path = tmp_path / "meta/info.json"
    info = json.loads(info_path.read_text())
    arms = [_arm("left"), _arm("right")]
    features = {}
    for arm in arms:
        for role in ("state", "action"):
            for field in (
                arm[role]["pose"]["fk"]["joints"]["input"],
                arm[role]["hand"][0]["map"]["input"],
            ):
                features[field["column"]] = {
                    "dtype": "float32",
                    "shape": [field["slice"][1]],
                }
    info["features"] = features
    info_path.write_text(json.dumps(info))
    directory = tmp_path / "data/chunk-000"
    directory.mkdir(parents=True)
    for number, frames in enumerate((5, 60)):
        columns = {
            name: [[0.0] * item["shape"][0] for _ in range(frames)]
            for name, item in features.items()
        }
        columns["action.left"] = [[index * 0.1, 0.0] for index in range(frames)]
        if number == 1:
            columns["state.left"][1][0] = float("nan")
            columns["state.right"] = [[math.sin(index * 0.07), 0.0] for index in range(frames)]
            columns["action.right"] = columns["state.right"]
        pq.write_table(
            pa.table(
                {
                    **columns,
                    "episode_index": [number] * frames,
                    "frame_index": list(range(frames)),
                    "timestamp": [index / 10 for index in range(frames)],
                }
            ),
            directory / f"episode_{number:06}.parquet",
        )
    source_uri = tmp_path.as_uri()
    baseline = {
        "unit": "test_mobile",
        "source_uri": source_uri,
        "pose_and_command_validity": {
            "scope": "sample_confirmed",
            "arm_order": ["left", "right"],
            "sample_records": [
                {
                    "source_episode": 0,
                    "sample_episode": 10,
                    "arms": {
                        "left": {"valid": False, "reason": "frozen"},
                        "right": {"valid": True, "reason": None},
                    },
                },
            ],
        },
    }
    config = {
        "source_uri": source_uri,
        "alignment": {
            "unit": "test_mobile",
            "base": {"source_frames": {"base": {"mode": "fixed"}}},
            "arms": arms,
            "views": [],
        },
        "resources": {"quality_policy": baseline},
        "episode_keys": ["0"],
    }
    sources = SourceSet(
        {
            "local": ArtifactStoreDatasetSource(
                PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
            )
        }
    )
    return config, sources


def test_scan_covers_sample_and_unlabelled_episodes(quality_dataset):
    config, sources = quality_dataset
    audit = alignment_quality.scan_alignment_quality(config, sources=sources, workers=2)
    assert audit == alignment_quality.scan_alignment_quality(config, sources=sources)
    sample, unlabelled = audit["episodes"]
    assert audit["coverage"] == {"scanned": 2, "source_episodes": 2}
    assert sample["arms"]["left"]["metrics"]["feedback_hold_with_command_motion_seconds"] == 0.4
    assert sample["arms"]["right"]["metrics"]["feedback_hold_with_command_motion_seconds"] == 0.0
    assert unlabelled["arms"]["left"]["input_errors"] == ["state.left:nonfinite"]
    assert unlabelled["arms"]["right"]["input_errors"] == []
    assert sample["source_parquet"]["sha256"] != unlabelled["source_parquet"]["sha256"]
    initial = alignment_quality.build_quality_policy(audit)
    expected = config["resources"]["quality_policy"]["pose_and_command_validity"]["sample_records"]
    assert initial["pose_and_command_validity"]["sample_records"] == [
        {**expected[0], "source_parquet": sample["source_parquet"]}
    ]

    reviewed = {
        "audit_sha256": digest(audit),
        "sample_records": [
            {"source_episode": 1, "arms": {"right": {"valid": True, "reason": "verified"}}},
        ],
    }
    expanded = alignment_quality.build_quality_policy(audit, reviewed=reviewed)
    assert expanded["pose_and_command_validity"]["sample_records"][1]["arms"] == {
        "left": {"valid": False, "reason": "state.left:nonfinite"},
        "right": {"valid": True, "reason": "verified"},
    }
    with pytest.raises(ConfigurationError, match="audit identity"):
        alignment_quality.build_quality_policy(audit, reviewed=dict(reviewed, audit_sha256="stale"))
    reviewed["sample_records"][0]["arms"]["left"] = {"valid": True, "reason": "override"}
    with pytest.raises(ConfigurationError, match="input errors"):
        alignment_quality.build_quality_policy(audit, reviewed=reviewed)


def test_missing_source_object_remains_outside_policy(quality_dataset, tmp_path):
    config, sources = quality_dataset
    (tmp_path / "data/chunk-000/episode_000001.parquet").unlink()
    audit = alignment_quality.scan_alignment_quality(config, sources=sources)
    assert audit["episodes"][1]["input_errors"] == ["missing_source_parquet"]
    reviewed = {
        "audit_sha256": digest(audit),
        "sample_records": [
            {
                "source_episode": 1,
                "arms": {"left": {"valid": True, "reason": "verified"}},
            },
        ],
    }
    with pytest.raises(ConfigurationError, match="input errors"):
        alignment_quality.build_quality_policy(audit, reviewed=reviewed)


def test_explicit_rule_only_accepts_evidence_with_matching_binding(quality_dataset):
    config, sources = quality_dataset
    audit = alignment_quality.scan_alignment_quality(config, sources=sources)
    row = audit["episodes"][1]
    rules = {
        "rule_id": "reviewed-fixture-v1",
        "source_uri": audit["source_uri"],
        "alignment_sha256": audit["alignment_sha256"],
        "min_observation_seconds": 0.2,
        "min_joint_motion_rad": 0.1,
        "max_feedback_hold_seconds": 0.1,
        "min_action_feedback_trend_score": 0.7,
        "max_joint_step_rad": 0.1,
        "max_sudden_change_fraction": 0.0,
    }
    policy = alignment_quality.build_quality_policy(audit, rules=rules)
    record = policy["pose_and_command_validity"]["sample_records"][1]
    assert record["arms"]["right"] == {"valid": True, "reason": "rule:reviewed-fixture-v1"}
    assert record["arms"]["left"]["valid"] is False
    row["arms"]["right"]["metrics"]["state_joint_motion_rad"] = 0.0
    policy = alignment_quality.build_quality_policy(audit, rules=rules)
    assert len(policy["pose_and_command_validity"]["sample_records"]) == 1
    with pytest.raises(ConfigurationError, match="rule source or alignment"):
        alignment_quality.build_quality_policy(audit, rules=dict(rules, source_uri="file:///else"))


def test_scan_rejects_different_joint_orders_and_treats_text_timestamp_as_unknown(quality_dataset):
    config, sources = quality_dataset
    path = Path(sources["local"].root_uri.removeprefix("file://"))
    parquet = path / "data/chunk-000/episode_000001.parquet"
    table = pq.read_table(parquet)
    column = table.column_names.index("timestamp")
    values = pa.array([str(value) for value in table["timestamp"].to_pylist()])
    pq.write_table(table.set_column(column, "timestamp", values), parquet)
    audit = alignment_quality.scan_alignment_quality(config, sources=sources)
    assert audit["episodes"][1]["timestamp_strictly_increasing"] is False
    assert "observation_seconds" not in audit["episodes"][1]["arms"]["right"]["metrics"]
    first = config["alignment"]["arms"][0]
    first["state"]["pose"]["fk"]["joints"]["names"] = ["a", "b"]
    first["action"]["pose"]["fk"]["joints"]["names"] = ["b", "a"]
    with pytest.raises(ConfigurationError, match="joint order"):
        alignment_quality.scan_alignment_quality(config, sources=sources)


def test_partial_scan_cannot_remove_known_labels(quality_dataset):
    config, sources = quality_dataset
    audit = alignment_quality.scan_alignment_quality(config, sources=sources, episode_indices=[1])
    with pytest.raises(ConfigurationError, match="missing seed episodes"):
        alignment_quality.build_quality_policy(audit)


def test_an_existing_seed_cannot_move_to_a_changed_source_parquet(quality_dataset):
    config, sources = quality_dataset
    audit = alignment_quality.scan_alignment_quality(config, sources=sources)
    config["resources"]["quality_policy"] = alignment_quality.build_quality_policy(audit)
    root = Path(sources["local"].root_uri.removeprefix("file://"))
    parquet = root / "data/chunk-000/episode_000000.parquet"
    before = pq.read_table(parquet)
    index = before.column_names.index("state.right")
    pq.write_table(before.set_column(index, "state.right", pa.array([[0.1, 0.0]] * 5)), parquet)
    latest = alignment_quality.scan_alignment_quality(config, sources=sources)
    with pytest.raises(ConfigurationError, match="seed quality source Parquet changed"):
        alignment_quality.build_quality_policy(latest)
