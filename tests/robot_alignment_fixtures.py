"""Generated alignment contract with observable local-axis and gripper behavior."""

from copy import deepcopy


def alignment_contract(source_uri: str = "file:///dataset") -> dict:
    identity = [[float(i == j) for j in range(4)] for i in range(4)]
    tcp = deepcopy(identity)
    tcp[2][3] = 0.159

    def source(column, start, stop):
        return {"column": column, "slice": [start, stop], "layout": "vector"}

    def pose(column):
        return {
            "position": {"input": source(column, 0, 3), "unit": "m"},
            "rotation": {
                "input": source(column, 3, 6),
                "encoding": "euler_xyz_extrinsic",
                "unit": "rad",
            },
        }

    def channel(role, column):
        return {
            "row_offset": 0,
            "pose": {
                "mode": "recorded",
                "source_frame": "base",
                "source_pose_frame": "flange",
                "input": pose(column),
                "T_source_pose_parent": deepcopy(identity),
            },
            "hand": [
                {
                    "names": ["gripper"],
                    "role": role,
                    "quantity": "closure",
                    "unit": "unitless",
                    "map": {
                        "mode": "affine",
                        "input": source(role, 0, 1),
                        "indices": [0],
                        "a": 1.0,
                        "b": 0.0,
                        "clip": [0, 1],
                        "allowed_input_values": None,
                    },
                }
            ],
        }

    state, action = channel("feedback", "state_pose"), channel("command", "action_pose")
    action.update(semantics="derived_cartesian_target", physical_execution_offset_rows=None)
    views = []
    for name, mode in [("main", "source_column"), ("wrist", "first_row_mounted")]:
        extrinsics = {"mode": mode, "source_frame": "base", "input": pose("camera_" + name)}
        extrinsics.update(
            {"sampling": "per_episode_first_row"} if mode == "source_column" else {"arm": "arm0"}
        )
        views.append(
            {
                "source_field": name,
                "output_field": name,
                "role": name,
                "size_wh": [320, 180],
                "image": {"mode": "copy", "source_mirror": "unknown", "ops": []},
                "camera": {
                    "quality": "candidate",
                    "axes": "opencv",
                    "K_source_image": [[100, 0, 160], [0, 100, 90], [0, 0, 1]],
                    "distortion": {"model": "none", "coefficients": []},
                    "extrinsics": extrinsics,
                },
            }
        )
    return {
        "schema_version": "1.0.0",
        "dataset": "fixture",
        "unit": "unit_001",
        "source": {"uri": source_uri, "version": None},
        "output": {
            "state_column": "observation.state",
            "action_column": "action",
            "dtype": "float32",
            "position_unit": "m",
            "quaternion_order": "wxyz",
            "quaternion_sign": "first_nonnegative_w_then_continuous",
            "layout": "concat_arms_xyz_quaternion_hand",
            "missing_hand_value": "null_with_false_validity",
            "hand_validity_columns": None,
        },
        "base": {
            "id": "base",
            "axis_convention": {"x": "forward", "y": "left", "z": "up"},
            "origin": {"mode": "link", "link": "base", "orientation_link": "base"},
            "source_frames": {"base": {"mode": "fixed", "T_base_source": identity}},
        },
        "arms": [
            {
                "id": "arm0",
                "side": "single",
                "tcp": {
                    "id": "tcp",
                    "parent_frame": "hand",
                    "point_kind": "open_fingertip_midpoint",
                    "axis_standard": "fixture_axes",
                    "T_parent_tcp": tcp,
                },
                "state": state,
                "action": action,
            }
        ],
        "views": views,
    }
