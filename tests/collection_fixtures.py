"""Generated LeRobot inputs for tests formerly coupled to checkout examples."""

from __future__ import annotations

import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from tests.lerobot_test_data import write_lerobot_dataset


@lru_cache(maxsize=1)
def load_test_collection() -> Path:
    root = Path(tempfile.mkdtemp(prefix="recipe-generated-collection-")).resolve()
    configurations = (
        ("lerobot_pusht", 206, 2, 2, "observation.image"),
        ("lerobot_sample_dataset", 2, 7, 8, "observation.images.cam_high"),
    )
    for name, episodes, action_width, state_width, video_key in configurations:
        dataset = root / name
        write_lerobot_dataset(
            dataset, episode_count=episodes, frames_per_episode=10, video_key=video_key
        )
        info_path = dataset / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["features"][video_key]["video_info"] = info["features"][video_key].pop("info")
        for field, width in (("action", action_width), ("observation.state", state_width)):
            info["features"][field] = {"dtype": "float32", "shape": [width], "names": None}
        for episode, path in enumerate(sorted((dataset / "data").rglob("*.parquet"))):
            table = pq.read_table(path)
            for field, width in (("action", action_width), ("observation.state", state_width)):
                values = [
                    [(frame + channel) / 100 for channel in range(width)]
                    for frame in range(table.num_rows)
                ]
                table = table.set_column(
                    table.schema.get_field_index(field),
                    field,
                    pa.array(values, type=pa.list_(pa.float32(), width)),
                )
            for field, dtype, values in (
                ("episode_index", pa.int64(), [episode] * table.num_rows),
                ("frame_index", pa.int64(), list(range(table.num_rows))),
                ("index", pa.int64(), [episode * 10 + i for i in range(table.num_rows)]),
                ("task_index", pa.int64(), [0] * table.num_rows),
                ("timestamp", pa.float32(), [i / 30 for i in range(table.num_rows)]),
            ):
                info["features"][field] = {"dtype": str(dtype), "shape": [1], "names": None}
                if field == "timestamp":
                    info["features"][field]["dtype"] = "float32"
                table = table.append_column(field, pa.array(values, type=dtype))
            pq.write_table(table, path)
        if name == "lerobot_sample_dataset":
            wrist = "observation.images.cam_wrist"
            info["features"][wrist] = info["features"][video_key]
            info["total_videos"] *= 2
            shutil.copytree(
                dataset / "videos/chunk-000" / video_key, dataset / "videos/chunk-000" / wrist
            )
        info_path.write_text(json.dumps(info))
    return root


@lru_cache(maxsize=1)
def load_govern_fixture() -> Path:
    root = load_test_collection()
    path = root / "govern.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "minimal_lerobot",
                "reader": {"type": "lerobot", "paths": [str(root)]},
                "pipeline": [
                    {
                        "example_tag": {"tag": "m0-minimal"},
                        "outputs": {"tags": [{"key": "m0-minimal", "name": "m0_minimal"}]},
                    }
                ],
                "writer": {"type": "governance_sidecar"},
            }
        )
    )
    return path


@lru_cache(maxsize=1)
def load_multipass_fixture() -> Path:
    root = load_test_collection()
    path = root / "multipass.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "multipass-contract",
                "reader": {
                    "type": "lerobot",
                    "paths": [
                        str(root / name) for name in ("lerobot_sample_dataset", "lerobot_pusht")
                    ],
                },
                "pipeline": [
                    {"demo_signature": {"num_hashes": 128}},
                    {
                        "converge": {
                            "op": "demo_dedup",
                            "provider": {
                                "type": "inline_evidence",
                                "state_metadata_keys": ["signature_score"],
                                "fields": {"score": "signature_score"},
                            },
                            "threshold": 0.9,
                        }
                    },
                    {"demo_pass2_audit": {"label": "selected-by-committed-decision"}},
                ],
                "writer": {"type": "governance_sidecar"},
            }
        )
    )
    return path


def _stress_outputs() -> dict:
    return {
        "scores": [{"key": f"stress_score_{i:02d}", "catalog_visible": True} for i in range(40)],
        "tags": [
            {"key": key, "catalog_visible": True}
            for key in ["reviewed", *(f"stress_tag_{i:02d}" for i in range(40))]
        ],
        "attributes": [
            {"key": f"stress_{kind}_{i:02d}", "type": dtype, "catalog_visible": True}
            for kind, dtype in (("int", "int64"), ("string", "string"))
            for i in range(10)
        ],
    }


@lru_cache(maxsize=1)
def load_full_recipe_fixture() -> Path:
    root = load_test_collection()
    governs = {}
    for module, name in (("pusht", "lerobot_pusht"), ("sample", "lerobot_sample_dataset")):
        governs[module] = {
            "reader": {"type": "lerobot", "paths": [str(root / name)]},
            "pipeline": [
                {
                    "example_derivation": {
                        "label_en": "whole episode",
                        "track_name": "subtask",
                        "fps": 30,
                    },
                    "outputs": {"tags": ["derived"]},
                },
                {
                    "example_tag": {"tag": "reviewed", "stress_100_columns": True},
                    "outputs": _stress_outputs(),
                },
            ],
            "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
        }
    raw = {
        "recipe": {"name": "full-contract", "schema_version": "1.0"},
        "govern": governs,
        "mixes": {
            "pretrain_base": {
                "sources": [
                    {
                        "use": name,
                        "where": {"column": "frame_count", "op": "ge", "value": 1},
                        "weight": weight,
                    }
                    for name, weight in (("pusht", 0.7), ("sample", 0.3))
                ]
            }
        },
    }
    path = root / "full-recipe.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@lru_cache(maxsize=1)
def load_deployment_fixture() -> Path:
    from recipe.deployment import DeploymentProfile
    from tests.deployment_fixtures import deployment_document

    root = load_test_collection()
    workspace = Path(tempfile.mkdtemp(prefix="recipe-fixture-workspace-")).resolve()
    raw = deployment_document(workspace, source=root.as_uri())
    raw["runtime"].update(metrics={"enabled": False}, evidence={"enabled": True})
    raw["execution"] = {}
    raw = DeploymentProfile.from_dict(raw).to_dict()
    path = root / "deployment.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def make_video_quality_stage(**parameters: object) -> dict:
    metrics = (
        "blur",
        "exposure",
        "low_contrast",
        "frozen_frame",
        "dropped_frame",
        "corrupted_frame",
    )
    scores = [f"video_{name}_score" for name in metrics]
    scores.append("video_multiview_sync_offset_seconds")
    if parameters.get("emit_cpbd_score"):
        scores.append("video_cpbd_score")
    return {
        "video_quality": parameters,
        "outputs": {
            "scores": scores,
            "tags": [
                "video_quality_evaluated",
                "video_quality_passed",
                "video_quality_failed",
                *(f"video_{name}_detected" for name in metrics),
            ],
            "attributes": [{"key": "video_quality_stream_count", "type": "int64"}],
        },
    }


@lru_cache(maxsize=1)
def load_operator_fixture(ego: bool = False) -> Path:
    from recipe.govern.registry import create_builtin_registry
    from recipe.govern.spec import GovernSpec

    root = load_test_collection()
    stages = [
        {
            "episode_format_validation": {"is_ego": ego, "emit_format_report": True},
            "outputs": {
                "tags": ["format_evaluated", "format_passed", "format_has_warning"],
                "attributes": [
                    {"key": f"format_{name}_count", "type": "int64"}
                    for name in ("issue", "error", "warning")
                ],
            },
        },
        {
            "action_trajectory_quality": {},
            "outputs": {
                "scores": [
                    f"action_{name}_score"
                    for name in (
                        "smoothness",
                        "path_efficiency",
                        "collision",
                        "joint_stability",
                        "gripper_consistency",
                        "actuator_saturation",
                        "sudden_change",
                        "trend_alignment",
                        "extreme_value",
                        "static",
                        "quality",
                    )
                ],
                "tags": [
                    "action_trajectory_evaluated",
                    "action_trajectory_passed",
                    *(
                        f"action_{name}_detected"
                        for name in ("collision", "sudden_change", "extreme_value", "static")
                    ),
                ],
                "attributes": [
                    {"key": "action_quality_frame_count", "type": "int64"},
                    {"key": "action_quality_dimension_count", "type": "int64"},
                    {"key": "action_extreme_value_scope", "type": "string"},
                ],
            },
        },
        make_video_quality_stage(emit_cpbd_score=True, emit_stream_scores=True),
    ]
    if ego:
        stages.append({"camera_motion_filter": {"skip_frames": 1}})
    leaf = GovernSpec.from_dict(
        {
            "name": "operator-contract",
            "reader": {"type": "lerobot", "paths": [str(root)]},
            "pipeline": stages,
            "writer": {"type": "governance_sidecar"},
        }
    ).with_component_defaults(create_builtin_registry())
    raw = leaf.to_dict()
    raw.pop("name")
    path = root / ("ego-operators.yaml" if ego else "operators.yaml")
    path.write_text(
        yaml.safe_dump(
            {
                "recipe": {"name": "operators", "schema_version": "1.0"},
                "govern": {"ego" if ego else "operators": raw},
            },
            sort_keys=False,
        )
    )
    return path


@lru_cache(maxsize=1)
def load_repeat_fixture() -> Path:
    root = load_test_collection()
    path = root / "repeat.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "recipe": {"name": "repeat-contract", "schema_version": "1.0"},
                "govern": {
                    "repeat_benchmark": {
                        "reader": {"type": "lerobot_repeat_benchmark", "paths": [str(root)]},
                        "pipeline": [
                            {
                                "example_tag": {"tag": "reviewed", "stress_100_columns": True},
                                "outputs": _stress_outputs(),
                            }
                        ],
                        "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
                    }
                },
            }
        )
    )
    return path
