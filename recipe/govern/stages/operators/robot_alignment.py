"""Transform frozen, source-bound alignment contracts at fixed Episode length."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urlsplit

from recipe.common.core import Episode
from recipe.common.core.contracts import canonical_bytes, digest, finite, mapping, sequence, text
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.fields import EpisodeFields
from recipe.common.core.operator import (
    Operator,
    OperatorProperties,
    store_operator_artifact,
    store_operator_result,
)
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media._artifacts import materialize_input_file, publish_operator_files
from recipe.common.storage import (
    ArtifactStore,
    StorageBackend,
    StoreSet,
    canonicalize_uri,
    join_uri,
)
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.spec import PipelineOutputDeclaration, PipelineOutputs

_ROLES = ("state", "action")
_DEFAULT_COLUMNS = {"state": "observation.state", "action": "action"}
_EXECUTION_VERSION = "curator.robot_alignment.v1"
_RESOURCE_NAMES = {
    "osc_action_params",
    "unit_selection",
    "quality_policy",
    "source_adapter",
    "fixed_joint_positions",
    "fk_source_links",
    "missing_hand_policy",
}
_STRUCTURAL_COLUMNS = {"index", "frame_index", "episode_index", "timestamp", "task_index"}
_NATIVE_PREFIX = "_native_alignment."
_NATIVE_COLUMNS = frozenset(
    _NATIVE_PREFIX + suffix
    for suffix in (
        "state_pose",
        "goal_pose",
        "state_gripper",
        "command_gripper",
    )
)


_G1_PROFILE = "agibot_g1_8cam_fk"
_G1_BASE_COLUMN = "_g1_alignment.current_base_to_model"
_G1_TIPS = {"left": "gripper_l_base_link", "right": "gripper_r_base_link"}
_G1_JOINTS = (
    *(f"idx{20 + i}_arm_l_joint{i}" for i in range(1, 8)),
    *(f"idx{60 + i}_arm_r_joint{i}" for i in range(1, 8)),
    "idx02_body_joint2",  # pitch in radians
    "idx01_body_joint1",  # lift in metres
)


def _g1_pose_column(role: str, side: str) -> str:
    return f"_g1_alignment.{role}_{side}_parent"


def _object(value: object, label: str, keys: str) -> dict[str, Any]:
    result = mapping(value, label, keys=set(keys.split()))
    if set(result) != set(keys.split()):
        raise ConfigurationError(
            f"{label}: missing fields {sorted(set(keys.split()) - result.keys())}"
        )
    return result


def _require(value: object, expected: object, label: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise ConfigurationError(f"{label}: only {expected!r} is supported")


def _matrix(value: object, size: int, label: str, *, rigid: bool = False) -> None:
    rows = sequence(value, label)
    if len(rows) != size:
        raise ConfigurationError(f"{label}: expected {size} rows")
    matrix = [sequence(row, label) for row in rows]
    if any(len(row) != size for row in matrix):
        raise ConfigurationError(f"{label}: expected a square {size}x{size} matrix")
    for row in matrix:
        for x in row:
            finite(x, label)
    if rigid:
        if any(abs(matrix[3][j] - float(j == 3)) > 1e-8 for j in range(4)):
            raise ConfigurationError(f"{label}: invalid homogeneous bottom row")
        for i in range(3):
            for j in range(3):
                if abs(sum(matrix[k][i] * matrix[k][j] for k in range(3)) - float(i == j)) > 1e-8:
                    raise ConfigurationError(f"{label}: rotation must be orthonormal")
        determinant = sum(
            matrix[0][j]
            * (
                matrix[1][(j + 1) % 3] * matrix[2][(j + 2) % 3]
                - matrix[1][(j + 2) % 3] * matrix[2][(j + 1) % 3]
            )
            for j in range(3)
        )
        if abs(determinant - 1) > 1e-8:
            raise ConfigurationError(f"{label}: rotation must be right-handed")


def _input(value: object, width: int | None = None) -> dict[str, Any]:
    result = _object(value, "input", "column slice layout")
    text(result["column"], "input.column")
    if result["layout"] not in {"vector", "scalar_or_width1"}:
        raise ConfigurationError("unsupported input.layout")
    indices = sequence(result["slice"], "input.slice")
    if (
        len(indices) != 2
        or any(type(i) is not int for i in indices)
        or indices[0] < 0
        or indices[1] <= indices[0]
        or (width is not None and indices[1] - indices[0] != width)
    ):
        raise ConfigurationError("input.slice must be a valid half-open vector slice")
    if result["layout"] == "scalar_or_width1" and indices != [0, 1]:
        raise ConfigurationError("scalar_or_width1 requires slice [0, 1]")
    return result


def _pose_input(value: object) -> None:
    pose = _object(value, "pose.input", "position rotation")
    position = _object(pose["position"], "position", "input unit")
    _input(position["input"], 3)
    _require(position["unit"], "m", "position.unit")
    rotation = _object(pose["rotation"], "rotation", "input encoding unit")
    encoding = rotation["encoding"]
    if encoding not in {"euler_xyz_extrinsic", "quaternion_xyzw", "quaternion_wxyz"}:
        raise ConfigurationError("unsupported rotation.encoding")
    quaternion = encoding != "euler_xyz_extrinsic"
    _input(rotation["input"], 4 if quaternion else 3)
    _require(rotation["unit"], "unitless" if quaternion else "rad", "rotation.unit")


def _validate_contract(value: object) -> dict[str, Any]:
    contract = _object(
        value, "alignment", "schema_version dataset unit source output base arms views"
    )
    contract = cast(dict[str, Any], json.loads(canonical_bytes(contract)))
    version = contract["schema_version"]
    if version not in {"1.0.0", "1.1.0", "1.2.0", "1.3.0"}:
        raise ConfigurationError(f"unsupported alignment.schema_version: {version!r}")
    for key in ("dataset", "unit"):
        text(contract[key], key)
    source = _object(contract["source"], "source", "uri version")
    text(source["uri"], "alignment.source.uri")
    if source["version"] is not None:
        text(source["version"], "alignment.source.version")
    output_keys = (
        "state_column action_column dtype position_unit quaternion_order quaternion_sign layout "
        "missing_hand_value hand_validity_columns"
    )
    if "action_pose_validity_column" in mapping(contract["output"], "output"):
        if version == "1.0.0":
            raise ConfigurationError("action_pose_validity_column requires schema 1.1.0 or later")
        output_keys += " action_pose_validity_column"
    output = _object(contract["output"], "output", output_keys)
    for name in ("state_column", "action_column", "action_pose_validity_column"):
        if name in output:
            text(output[name], "output." + name)
    if output["state_column"] == output["action_column"]:
        raise ConfigurationError("state and action output columns must be distinct")
    if output["dtype"] not in {"float32", "float64"}:
        raise ConfigurationError("unsupported output.dtype")
    if output["quaternion_sign"] not in {"nonnegative_w", "first_nonnegative_w_then_continuous"}:
        raise ConfigurationError("unsupported output.quaternion_sign")
    expected = {
        "position_unit": "m",
        "quaternion_order": "wxyz",
        "layout": "concat_arms_xyz_quaternion_hand",
        "missing_hand_value": "null_with_false_validity",
    }
    for key, item in expected.items():
        _require(output[key], item, f"output.{key}")
    if output["hand_validity_columns"] is not None:
        masks = _object(output["hand_validity_columns"], "hand_validity_columns", "state action")
        for name in masks.values():
            text(name, "hand validity column")
    base = _object(contract["base"], "base", "id axis_convention origin source_frames")
    text(base["id"], "base.id")
    _require(
        base["axis_convention"], {"x": "forward", "y": "left", "z": "up"}, "base.axis_convention"
    )
    origin = mapping(base["origin"], "base.origin")
    if origin.get("mode") == "midpoint":
        _object(origin, "base.origin", "mode links orientation_link")
        links = sequence(origin["links"], "base.origin.links")
        if len(links) != 2 or len(set(links)) != 2:
            raise ConfigurationError("midpoint requires two distinct links")
        for link in links:
            text(link, "base.origin.links")
    else:
        _object(origin, "base.origin", "mode link orientation_link")
        _require(origin["mode"], "link", "base.origin.mode")
        text(origin["link"], "base.origin.link")
    text(origin["orientation_link"], "base.origin.orientation_link")
    frames = mapping(base["source_frames"], "source_frames")
    if not frames:
        raise ConfigurationError("source_frames must not be empty")
    anchors = {}
    for name, spec in frames.items():
        text(name, "source frame")
        frame = mapping(spec, "source_frame")
        if frame.get("mode") == "pose_pair":
            if version != "1.3.0":
                raise ConfigurationError("source_frame pose_pair requires schema 1.3.0")
            _object(frame, "source_frame", "mode anchor_frame anchor_pose source_pose")
            anchor = text(frame["anchor_frame"], "source_frame.anchor_frame")
            if anchor not in frames:
                raise ConfigurationError(f"{name}: anchor_frame {anchor!r} is not defined")
            anchors[name] = anchor
            _pose_input(frame["anchor_pose"])
            _pose_input(frame["source_pose"])
            continue
        _object(frame, "source_frame", "mode T_base_source")
        if frame["mode"] == "fixed":
            _matrix(frame["T_base_source"], 4, "T_base_source", rigid=True)
        elif frame["mode"] == "row_pose":
            _pose_input(frame["T_base_source"])
        else:
            raise ConfigurationError("unsupported source_frame.mode")
    resolved_frames = set(frames) - anchors.keys()
    for name in anchors:
        path = set()
        while name not in resolved_frames:
            if name in path:
                raise ConfigurationError(f"source_frame anchor cycle at {name!r}")
            path.add(name)
            name = anchors[name]
        resolved_frames.update(path)
    arms = sequence(contract["arms"], "arms")
    ids = []
    for arm_value in arms:
        arm = _object(arm_value, "arm", "id side tcp state action")
        ids.append(text(arm["id"], "arm.id"))
        if arm["side"] not in {"single", "left", "right"}:
            raise ConfigurationError("arm.side must be single, left or right")
        tcp = _object(arm["tcp"], "tcp", "parent_frame id point_kind axis_standard T_parent_tcp")
        for key in ("parent_frame", "id", "point_kind", "axis_standard"):
            text(tcp[key], f"tcp.{key}")
        _matrix(tcp["T_parent_tcp"], 4, "T_parent_tcp", rigid=True)
        for role in ("state", "action"):
            keys = "row_offset pose hand" + (
                " semantics physical_execution_offset_rows" if role == "action" else ""
            )
            if "row_validity" in mapping(arm[role], role):
                if (
                    role != "action"
                    or version == "1.0.0"
                    or not output.get("action_pose_validity_column")
                ):
                    raise ConfigurationError("row_validity requires a declared action pose mask")
                keys += " row_validity"
            channel = _object(arm[role], role, keys)
            offset = channel["row_offset"]
            if type(offset) is not int or offset not in ({0} if role == "state" else {0, 1}):
                raise ConfigurationError(f"unsupported {role}.row_offset: {offset!r}")
            if "row_validity" in channel:
                criterion = _object(channel["row_validity"], "row_validity", "mode input")
                _require(criterion["mode"], "source_vector_nonzero", "row_validity.mode")
                _input(criterion["input"])
            if role == "action":
                if channel["semantics"] not in {
                    "derived_cartesian_target",
                    "recorded_absolute_target",
                    "fk_joint_target",
                    "next_observation_label",
                    "unavailable",
                }:
                    raise ConfigurationError("unsupported action.semantics")
                if offset and channel["semantics"] != "next_observation_label":
                    raise ConfigurationError("action.row_offset=1 requires next_observation_label")
                _require(
                    channel["physical_execution_offset_rows"],
                    None,
                    "physical_execution_offset_rows",
                )
            pose = mapping(channel["pose"], "pose")
            if pose.get("mode") == "recorded":
                _object(
                    pose, "pose", "mode source_frame source_pose_frame input T_source_pose_parent"
                )
                text(pose["source_pose_frame"], "source_pose_frame")
                _pose_input(pose["input"])
            elif pose.get("mode") == "fk":
                _object(pose, "pose", "mode source_frame link fk T_source_pose_parent")
                text(pose["link"], "pose.link")
                fk = _object(pose["fk"], "fk", "model joints")
                model = _object(fk["model"], "fk.model", "uri sha256")
                text(model["uri"], "fk.model.uri")
                checksum = text(model["sha256"], "fk.model.sha256")
                if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
                    raise ConfigurationError("fk.model.sha256 must be SHA-256")
                joints = _object(fk["joints"], "fk.joints", "input names unit")
                names = sequence(joints["names"], "fk.joints.names")
                if not names or len(names) != len(set(names)):
                    raise ConfigurationError("FK joint names must be nonempty and distinct")
                for name in names:
                    text(name, "FK joint name")
                _input(joints["input"], len(names))
                _require(joints["unit"], "rad", "fk.joints.unit")
            elif pose.get("mode") == "unavailable" and role == "action":
                if version == "1.0.0" or not output.get("action_pose_validity_column"):
                    raise ConfigurationError(
                        "unavailable pose requires a declared action pose mask"
                    )
                _object(pose, "pose", "mode")
            else:
                raise ConfigurationError("unsupported pose.mode")
            if role == "action" and (pose["mode"] == "unavailable") != (
                channel["semantics"] == "unavailable"
            ):
                raise ConfigurationError("unavailable action semantics and pose must agree")
            if pose["mode"] != "unavailable":
                if pose["source_frame"] not in frames:
                    raise ConfigurationError("pose.source_frame is absent from base.source_frames")
                _matrix(pose["T_source_pose_parent"], 4, "T_source_pose_parent", rigid=True)
            hands = sequence(channel["hand"], "hand")
            if len(hands) != 1:
                raise ConfigurationError("only one gripper mapping per arm is supported")
            hand = _object(hands[0], "hand", "names role quantity unit map")
            if len(sequence(hand["names"], "hand.names")) != 1:
                raise ConfigurationError("hand.names must name one channel")
            text(hand["names"][0], "hand.name")
            for key, expected_value in {
                "quantity": "closure",
                "unit": "unitless",
            }.items():
                _require(hand[key], expected_value, f"hand.{key}")
            if mapping(hand["map"], "hand.map").get("mode") == "unavailable":
                _object(hand["map"], "hand.map", "mode")
                _require(hand["role"], "unavailable", "hand.role")
                continue
            allowed_roles = {"feedback"} if role == "state" else {"command"}
            if role == "action" and channel["semantics"] == "next_observation_label":
                allowed_roles.add("next_observation_label")
            if hand["role"] not in allowed_roles:
                raise ConfigurationError(f"unsupported {role} hand.role: {hand['role']!r}")
            if pose["mode"] == "unavailable":
                raise ConfigurationError("unavailable pose requires unavailable hand")
            transform = _object(
                hand["map"], "hand.map", "mode input indices a b clip allowed_input_values"
            )
            _require(transform["mode"], "affine", "hand.map.mode")
            ref = _input(transform["input"])
            indices = sequence(transform["indices"], "hand.indices")
            if (
                len(indices) != 1
                or type(indices[0]) is not int
                or not 0 <= indices[0] < ref["slice"][1] - ref["slice"][0]
            ):
                raise ConfigurationError(
                    "hand.indices must select exactly one component within the input slice"
                )
            finite(transform["a"], "hand.a")
            finite(transform["b"], "hand.b")
            if transform["clip"] is not None:
                _require(transform["clip"], [0, 1], "hand.clip")
            if transform["allowed_input_values"] is not None:
                allowed = sequence(transform["allowed_input_values"], "allowed_input_values")
                if not allowed:
                    raise ConfigurationError("allowed_input_values must not be empty")
                for value in allowed:
                    finite(value, "allowed_input_values")
    if len(ids) != len(set(ids)):
        raise ConfigurationError("arm ids must be unique")
    view_names = []
    views = contract["views"]
    if not isinstance(views, list):
        raise ConfigurationError("views must be a list")
    for raw in views:
        view = _object(raw, "view", "source_field output_field role size_wh image camera")
        view_names.append(text(view["source_field"], "view.source_field"))
        text(view["output_field"], "view.output_field")
        text(view["role"], "view.role")
        size = sequence(view["size_wh"], "view.size_wh")
        if len(size) != 2 or any(type(x) is not int or x <= 0 for x in size):
            raise ConfigurationError("view.size_wh must contain two positive integers")
        image = _object(view["image"], "image", "mode source_mirror ops")
        _require(image["mode"], "copy", "image.mode")
        _require(image["ops"], [], "image.ops")
        if image["source_mirror"] not in {"none", "unknown"}:
            raise ConfigurationError("image.source_mirror must be none or unknown")
        if view["camera"] is None:
            continue
        camera = _object(
            view["camera"], "camera", "quality axes K_source_image distortion extrinsics"
        )
        text(camera["quality"], "camera.quality")
        if camera["axes"] not in {"opencv", "opengl"}:
            raise ConfigurationError("unsupported camera.axes")
        k = camera["K_source_image"]
        if isinstance(k, Mapping):
            if version not in {"1.2.0", "1.3.0"}:
                raise ConfigurationError("source column intrinsics require schema 1.2.0 or later")
            _object(k, "K_source_image", "mode input encoding sampling")
            _require(k["mode"], "source_column", "intrinsics.mode")
            _require(k["encoding"], "fx_fy_cx_cy", "intrinsics.encoding")
            _require(k["sampling"], "per_episode_first_row", "intrinsics.sampling")
            _input(k["input"], 4)
        else:
            _matrix(k, 3, "K_source_image")
            if k[0][0] <= 0 or k[1][1] <= 0 or k[2] != [0, 0, 1]:
                raise ConfigurationError("K_source_image has invalid focal lengths or bottom row")
        if camera["distortion"] is not None:
            distortion = _object(camera["distortion"], "distortion", "model coefficients")
            if distortion["model"] == "none":
                _require(distortion["coefficients"], [], "distortion.coefficients")
            elif distortion["model"] == "opencv_brown":
                items = sequence(distortion["coefficients"], "distortion.coefficients")
                if len(items) not in {4, 5, 8, 12, 14}:
                    raise ConfigurationError("invalid OpenCV Brown distortion coefficient count")
                for coefficient in items:
                    finite(coefficient, "distortion coefficient")
            else:
                raise ConfigurationError("unsupported camera distortion model")
        extrinsics = mapping(camera["extrinsics"], "camera.extrinsics")
        mode = extrinsics.get("mode")
        if mode == "fixed":
            _object(extrinsics, "extrinsics", "mode T_base_camera")
            _matrix(extrinsics["T_base_camera"], 4, "T_base_camera", rigid=True)
            continue
        if mode == "tcp_mounted":
            _object(extrinsics, "extrinsics", "mode arm T_tcp_camera")
            if extrinsics["arm"] not in ids:
                raise ConfigurationError("camera arm is not defined")
            _matrix(extrinsics["T_tcp_camera"], 4, "T_tcp_camera", rigid=True)
            continue
        if mode not in {"source_column", "first_row_mounted"}:
            raise ConfigurationError("unsupported camera extrinsics mode")
        _object(
            extrinsics,
            "extrinsics",
            "mode source_frame input " + ("sampling" if mode == "source_column" else "arm"),
        )
        if extrinsics["source_frame"] not in frames:
            raise ConfigurationError("camera source_frame is not defined")
        _pose_input(extrinsics["input"])
        if mode == "source_column":
            sampling = extrinsics["sampling"]
            if sampling != "per_episode_first_row" and not (
                version in {"1.2.0", "1.3.0"} and sampling == "per_row"
            ):
                raise ConfigurationError("unsupported extrinsics.sampling")
        elif extrinsics["arm"] not in ids:
            raise ConfigurationError("camera arm is not defined")
    if len(view_names) != len(set(view_names)):
        raise ConfigurationError("view source fields must be unique")
    if len({view["output_field"] for view in contract["views"]}) != len(view_names):
        raise ConfigurationError("view output fields must be unique")
    if not ids:
        raise ConfigurationError("alignment.arms must not be empty")
    return contract


def _uri(value: object) -> str:
    uri = text(value, "source_uri")
    parsed = urlsplit(uri)
    if parsed.scheme not in {"file", "oss"} or not parsed.path or parsed.query or parsed.fragment:
        raise ConfigurationError(
            "source_uri must bind a readable file:// or oss:// Dataset without query/fragment"
        )
    return canonicalize_uri(
        uri, backend=StorageBackend.OBJECT if parsed.scheme == "oss" else StorageBackend.POSIX
    ).rstrip("/")


def _validate_source_binding(
    contract: Mapping[str, Any], source_uri: str | None, episode_keys: list[str] | None
) -> str:
    declared_source = contract["source"]
    if declared_source["version"] is not None and (source_uri is None or not episode_keys):
        raise ConfigurationError(
            "a versioned sample requires explicit source_uri and episode_keys binding"
        )
    return _uri(source_uri if source_uri is not None else declared_source["uri"])


def _fk_chain(
    pose: Mapping[str, Any],
    document: str,
    *,
    source_link: str | None = None,
    allow_unused_joints: bool = False,
    fixed_positions: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    model = pose["fk"]["model"]
    if hashlib.sha256(document.encode()).hexdigest() != model["sha256"]:
        raise ConfigurationError("URDF SHA-256 differs from alignment contract")
    if "<!DOCTYPE" in document.upper() or "<!ENTITY" in document.upper():
        raise ConfigurationError("URDF entities and doctypes are unsupported")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as error:
        raise ConfigurationError(f"invalid URDF: {error}") from error
    if root.tag != "robot":
        raise ConfigurationError("URDF root must be robot")
    links = [node.get("name") for node in root.findall("link")]
    if not links or len(set(links)) != len(links) or any(not name for name in links):
        raise ConfigurationError("URDF links must have distinct names")
    parents: dict[str, dict[str, Any]] = {}
    joint_names = set()

    def vector(node: Any, attribute: str, default: str) -> list[float]:
        try:
            result = [
                float(v)
                for v in (node.get(attribute, default) if node is not None else default).split()
            ]
        except ValueError as error:
            raise ConfigurationError("invalid URDF vector") from error
        if len(result) != 3 or not all(math.isfinite(v) for v in result):
            raise ConfigurationError("URDF vectors require three finite components")
        return result

    for joint in root.findall("joint"):
        name = joint.get("name")
        parent, child = joint.find("parent"), joint.find("child")
        if not name or name in joint_names or parent is None or child is None:
            raise ConfigurationError("invalid or duplicate URDF joint")
        joint_names.add(name)
        start, end = parent.get("link"), child.get("link")
        if start is None or end is None or start not in links or end not in links or end in parents:
            raise ConfigurationError("invalid URDF parent/child links")
        parents[end] = dict(
            name=name,
            parent=start,
            kind=joint.get("type"),
            xyz=vector(joint.find("origin"), "xyz", "0 0 0"),
            rpy=vector(joint.find("origin"), "rpy", "0 0 0"),
            axis=vector(joint.find("axis"), "xyz", "1 0 0"),
            mimic=joint.find("mimic") is not None,
        )
    current = pose["link"]
    chain = []
    seen = set()
    fixed_positions = fixed_positions or {}
    source_link = source_link if source_link is not None else pose["source_frame"]
    if current not in links or source_link not in links:
        raise ConfigurationError("FK source or target link is absent from URDF")
    while current != source_link:
        if current in seen or current not in parents:
            raise ConfigurationError(f"FK chain does not reach source link {source_link!r}")
        seen.add(current)
        item = parents[current]
        if item["kind"] not in {"fixed", "revolute", "continuous", "prismatic"} or item["mimic"]:
            raise ConfigurationError("unsupported FK joint type or mimic on target chain")
        if item["kind"] != "fixed" and sum(v * v for v in item["axis"]) == 0:
            raise ConfigurationError("FK joint axis must be nonzero")
        if item["kind"] != "fixed" and item["name"] in fixed_positions:
            item["fixed_position"] = fixed_positions[item["name"]]
        chain.append(item)
        current = item["parent"]
    moving = {j["name"] for j in chain if j["kind"] != "fixed" and "fixed_position" not in j}
    selected = set(pose["fk"]["joints"]["names"])
    if not moving <= selected or (not allow_unused_joints and moving != selected):
        raise ConfigurationError("FK joint names do not exactly cover target chain")
    return list(reversed(chain))


def _g1_chains(
    contract: Mapping[str, Any], adapter: Mapping[str, Any], documents: Mapping[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    origin = contract["base"]["origin"]
    _require(origin["mode"], "midpoint", "G1 feedback base origin")
    if len(contract["arms"]) != 2 or {arm["side"] for arm in contract["arms"]} != _G1_TIPS.keys():
        raise ConfigurationError("G1 native adapter requires left and right arms")
    for arm in contract["arms"]:
        for role in _ROLES:
            pose = arm[role]["pose"]
            if pose["mode"] != "recorded":
                raise ConfigurationError("G1 native adapter requires its prepared pose selectors")
            frame = contract["base"]["source_frames"][pose["source_frame"]]
            if (
                frame["mode"] != "row_pose"
                or any(
                    item["input"]["column"] != _G1_BASE_COLUMN
                    for item in frame["T_base_source"].values()
                )
                or any(
                    item["input"]["column"] != _g1_pose_column(role, arm["side"])
                    for item in pose["input"].values()
                )
            ):
                raise ConfigurationError(
                    "G1 native adapter does not match alignment column bindings"
                )
    model = _object(adapter.get("model"), "G1 adapter model", "uri sha256")
    name = text(model["uri"], "G1 adapter model URI")
    if name not in documents or not isinstance(documents[name], str):
        raise ConfigurationError(f"G1 adapter is missing its frozen URDF: {name}")
    return {
        link: _fk_chain(
            {
                "source_frame": "base_link",
                "link": link,
                "fk": {"model": model, "joints": {"names": _G1_JOINTS}},
            },
            documents[name],
            allow_unused_joints=True,
        )
        for link in {*_G1_TIPS.values(), *origin["links"], origin["orientation_link"]}
    }


def _mask_columns(parameters: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    contract = parameters["alignment"]
    resources = parameters.get("resources", {})
    result = {}
    policy = resources.get("quality_policy")
    hands = contract["output"]["hand_validity_columns"]
    pose_validity = contract["output"].get("action_pose_validity_column")
    selected = bool(policy or resources.get("unit_selection") or parameters.get("episode_keys"))
    output_columns = parameters["output_columns"]

    def add(name: str, role: str, kind: str) -> None:
        if name in output_columns.values() or name in result or name in _STRUCTURAL_COLUMNS:
            raise ConfigurationError("validity column collision: " + name)
        result[name] = (role, kind)

    for role in _ROLES:
        offset = any(arm[role]["row_offset"] for arm in contract["arms"])
        unavailable = any(
            arm[role]["hand"][0]["map"]["mode"] == "unavailable" for arm in contract["arms"]
        )
        pose_output = pose_validity if role == "action" else None
        if selected or "training_valid" in parameters or offset or pose_output:
            name = (
                policy["pose_and_command_validity"]["valid_rows"][role]
                if policy
                else pose_output or role + "_valid"
            )
            if pose_output and pose_output != name:
                raise ConfigurationError("action pose validity conflicts with quality_policy")
            add(name, role, "pose")
        if (
            hands is not None
            or selected
            or "training_valid" in parameters
            or offset
            or unavailable
            or "missing_hand_policy" in resources
        ):
            add(hands[role] if hands else role + "_hand_valid", role, "hand")
        if "training_valid" in parameters:
            add(role + "_training_valid", role, "training")
    return result


def _validate_resources(
    contract: Mapping[str, Any], resources: object, source: str
) -> dict[str, Any]:
    data = mapping(
        resources,
        "resources",
        keys={"urdf_documents", *_RESOURCE_NAMES},
    )
    data = cast(dict[str, Any], json.loads(canonical_bytes(data)))
    documents = mapping(data.get("urdf_documents", {}), "urdf_documents")
    source_links = mapping(data.get("fk_source_links", {}), "fk_source_links")
    for frame, link in source_links.items():
        text(frame, "FK source frame")
        text(link, "FK source link")
    if "missing_hand_policy" in data:
        _require(data["missing_hand_policy"], "null_with_false_validity", "missing_hand_policy")
    fixed_positions = mapping(data.get("fixed_joint_positions", {}), "fixed_joint_positions")
    for name, value in fixed_positions.items():
        text(name, "fixed joint name")
        finite(value, f"fixed joint {name}")
    fixed_used: set[str] = set()
    fk_frames: set[str] = set()
    synthetic: set[str] = set()
    for arm in contract["arms"]:
        for role in ("state", "action"):
            pose = arm[role]["pose"]
            if pose["mode"] == "fk":
                name = pose["fk"]["model"]["uri"]
                if name not in documents:
                    raise ConfigurationError(f"missing frozen URDF: {name}")
                document = documents[name]
                if not isinstance(document, str) or not document.strip():
                    raise ConfigurationError("URDF document must be a nonempty string")
                frame = pose["source_frame"]
                fk_frames.add(frame)
                chain = _fk_chain(
                    pose,
                    document,
                    source_link=source_links.get(frame),
                    fixed_positions=fixed_positions,
                )
                fixed_used.update(joint["name"] for joint in chain if "fixed_position" in joint)
            elif pose["mode"] == "recorded":
                synthetic.update(
                    p["input"]["column"]
                    for p in pose["input"].values()
                    if p["input"]["column"].startswith("__alignment.")
                )
    if unused := sorted(source_links.keys() - fk_frames):
        raise ConfigurationError(f"source frames not used by alignment FK: {unused}")
    if set(fixed_positions) != fixed_used:
        raise ConfigurationError(
            f"fixed joints not used by alignment FK: {sorted(set(fixed_positions) - fixed_used)}"
        )
    osc = data.get("osc_action_params")
    if synthetic:
        if osc is None or synthetic != {osc.get("prepared_pose", {}).get("column")}:
            raise ConfigurationError("synthetic pose input requires matching OSC parameters")
        controller = mapping(osc.get("controller"), "OSC controller")
        for key, expected in dict(
            kind="OSC_POSE",
            delta_frame="world",
            rotation_multiplication="left",
            zero_rotation_goal="previous_goal_orientation",
            initial_goal_orientation="first_state_grip_site_orientation",
            time_offset=0,
        ).items():
            _require(controller.get(key), expected, "OSC " + key)
        _require(controller.get("input_min"), -1.0, "OSC input_min")
        _require(controller.get("input_max"), 1.0, "OSC input_max")
        _require(controller.get("delta_scale"), [0.05] * 3 + [0.5] * 3, "OSC delta_scale")
        _matrix(osc.get("T_right_hand_grip_site"), 4, "T_right_hand_grip_site", rigid=True)
        fields = _object(
            osc.get("inputs", {}).get("parquet"),
            "OSC parquet inputs",
            "position orientation position_delta rotation_delta",
        )
        for value in fields.values():
            text(value, "OSC source column")
    elif osc is not None:
        raise ConfigurationError("OSC parameters supplied without a synthetic pose input")
    selection = data.get("unit_selection")
    if selection is not None:
        _object(
            selection,
            "unit_selection",
            "input_uri unit all_rows_must_match required_views predicates on_other",
        )
        _require(selection["input_uri"], source, "unit_selection.input_uri")
        _require(selection["unit"], contract["unit"], "unit_selection.unit")
        _require(selection["all_rows_must_match"], True, "all_rows_must_match")
        _require(selection["on_other"], "exclude_from_this_unit", "on_other")
        for view in sequence(selection["required_views"], "required_views"):
            if view not in {v["source_field"] for v in contract["views"]}:
                raise ConfigurationError("selection view is absent from contract")
        for predicate in sequence(selection["predicates"], "predicates"):
            mode = predicate.get("op")
            if mode not in {"all_rows_equal", "max_le", "max_lt"}:
                raise ConfigurationError("unsupported unit selection predicate")
            _object(
                predicate,
                "selection predicate",
                "columns op value" + (" index" if mode != "all_rows_equal" else ""),
            )
            columns = sequence(predicate["columns"], "selection columns")
            if not columns:
                raise ConfigurationError("selection columns must not be empty")
            for column in columns:
                text(column, "selection column")
            if mode == "all_rows_equal":
                for value in sequence(predicate["value"], "selection value"):
                    finite(value, "selection value")
            else:
                if type(predicate["index"]) is not int or predicate["index"] < 0:
                    raise ConfigurationError("selection index must be nonnegative integer")
                finite(predicate["value"], "selection threshold")
    quality = data.get("quality_policy")
    if quality is not None:
        _require(quality.get("source_uri"), source, "quality_policy.source_uri")
        _require(quality.get("unit"), contract["unit"], "quality_policy.unit")
        audited = quality.get("audit_provenance")
        if audited is not None:
            audited = mapping(audited, "quality_policy.audit_provenance")
            _require(audited.get("alignment_sha256"), digest(contract), "audited quality alignment")
        policy = mapping(quality.get("pose_and_command_validity"), "pose_and_command_validity")
        _require(policy.get("source"), "explicit_episode_arm_quality_metadata", "quality source")
        _require(policy.get("dims_per_arm"), 8, "dims_per_arm")
        _require(policy.get("missing_arm_value"), "null_with_false_validity", "missing_arm_value")
        sides = [a["side"] for a in contract["arms"]]
        _require(policy.get("arm_order"), sides, "quality arm_order")
        _object(policy.get("valid_rows"), "valid_rows", "state action")
        for name in policy["valid_rows"].values():
            text(name, "validity column")
        _require(
            policy.get("hand_valid_rows"),
            contract["output"]["hand_validity_columns"],
            "hand_valid_rows",
        )
        seen = set()
        for record in sequence(policy.get("sample_records"), "quality records"):
            key = record.get("source_episode")
            if type(key) is not int or key < 0 or key in seen:
                raise ConfigurationError(
                    "quality source_episode must be a distinct nonnegative integer"
                )
            seen.add(key)
            arms = mapping(record.get("arms"), "quality arms")
            if set(arms) != set(sides) or any(
                type(arms[s].get("valid")) is not bool for s in sides
            ):
                raise ConfigurationError("quality record requires explicit validity for every arm")
            if audited is not None:
                pinned = _object(
                    record.get("source_parquet"),
                    "audited source_parquet",
                    "uri version size_bytes sha256",
                )
                text(pinned["uri"], "source_parquet.uri")
                text(pinned["version"], "source_parquet.version")
                checksum = text(pinned["sha256"], "source_parquet.sha256")
                if (
                    type(pinned["size_bytes"]) is not int
                    or pinned["size_bytes"] <= 0
                    or len(checksum) != 64
                    or any(character not in "0123456789abcdef" for character in checksum)
                ):
                    raise ConfigurationError("invalid audited source_parquet identity")
    adapter = data.get("source_adapter")
    if adapter is not None:
        adapter = mapping(adapter, "source_adapter")
        _require(adapter.get("schema"), "native_action_preparation.v1", "source_adapter.schema")
        profile = adapter.get("profile")
        if profile not in {"molmo_component_delta", "furniturebench_delta", _G1_PROFILE}:
            raise ConfigurationError("unsupported source_adapter.profile")
        expected_columns = _NATIVE_COLUMNS
        if profile == _G1_PROFILE:
            _g1_chains(contract, adapter, documents)
            expected_columns = frozenset(
                {
                    _G1_BASE_COLUMN,
                    *(_g1_pose_column(role, side) for role in _ROLES for side in _G1_TIPS),
                }
            )
        if (
            "produced_columns" in adapter
            and set(sequence(adapter["produced_columns"], "produced_columns")) != expected_columns
        ):
            raise ConfigurationError(
                "source_adapter.produced_columns does not match the supported adapter"
            )
        if "source_row_pairing" in adapter:
            _require(adapter["source_row_pairing"], 0, "source_adapter.source_row_pairing")
        if "future_rows_read" in adapter:
            _require(adapter["future_rows_read"], False, "source_adapter.future_rows_read")
        if any(arm["action"]["row_offset"] for arm in contract["arms"]):
            raise ConfigurationError("native action adapters require same-row actions")
    return data


def _replaces_source_column(key: str, value: Mapping[str, Any]) -> bool:
    return key in _DEFAULT_COLUMNS.values() and value["representation"] == "xyz_wxyz_gripper"


def _output_schema(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "dtype": value["dtype"],
        "shape": [len(value["components"])],
        "names": [part["name"] for part in value["components"]],
    }


def _write_aligned_fields(
    path: Path, outputs: Mapping[str, Any], semantics: Mapping[str, Any]
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {
            key: pa.array(
                outputs[key],
                type=pa.list_(
                    pa.type_for_alias(semantics[key]["dtype"]), len(semantics[key]["components"])
                ),
            )
            for key in sorted(outputs)
        }
    )
    pq.write_table(table, path)


def _load_configuration_file(
    path: object,
    parameters: Mapping[str, Any],
    base: Path | None,
) -> tuple[str, bytes]:
    uri = text(path, "alignment_path/resource_paths")
    parsed = urlsplit(uri)
    if parsed.scheme not in {"", "file", "oss"} or (
        parsed.scheme and (parsed.query or parsed.fragment)
    ):
        raise ConfigurationError(
            "alignment_path/resource_paths must be local/file/OSS without query or fragment"
        )
    sources = None
    if parsed.scheme == "oss":
        uri = canonicalize_uri(uri, backend=StorageBackend.OBJECT)
        factory = parameters.get("source_stores_factory")
        if factory is None:
            raise ConfigurationError("OSS alignment_path requires configured source storage")
        sources = factory()
    else:
        if parsed.scheme and parsed.netloc not in {"", "localhost"}:
            raise ConfigurationError("alignment_path file URI must be local")
        local = Path(unquote(parsed.path) if parsed.scheme else uri).expanduser()
        if not local.is_absolute():
            local = (base or Path.cwd()) / local
        uri = str(local.resolve(strict=False))
    try:
        with materialize_input_file(uri, sources) as source, source.open("rb") as stream:
            payload = stream.read(8 * 1024 * 1024 + 1)
        if len(payload) > 8 * 1024 * 1024:
            raise ValueError("alignment/resource exceeds 8 MiB")
    except (OSError, ValueError, UnicodeError) as error:
        raise ConfigurationError(f"invalid alignment/resource path {uri}: {error}") from error
    return uri, payload


def _relative_resource(origin: str | None, value: object) -> str:
    path = text(value, "alignment resource path")
    if origin is None or urlsplit(path).scheme or Path(path).is_absolute():
        return path
    if urlsplit(origin).scheme == "oss":
        return origin.rsplit("/", 1)[0] + "/" + path
    return str(Path(origin).parent / path)


def _read_json(path: object, parameters: Mapping[str, Any], base: Path | None) -> tuple[str, Any]:
    origin, payload = _load_configuration_file(path, parameters, base)
    try:
        return origin, json.loads(payload)
    except (ValueError, UnicodeError) as error:
        raise ConfigurationError(f"invalid alignment JSON {origin}: {error}") from error


@component(
    name="robot_alignment",
    kind=ComponentKind.OPERATOR,
    inject=("artifact_store_factory", "source_stores_factory"),
)
class RobotAlignmentOperator(Operator):
    GOVERNANCE_OUTPUTS = PipelineOutputs(
        tags=(
            PipelineOutputDeclaration(
                key="robot_alignment_available",
                physical_name="robot_alignment_available",
                catalog_visible=True,
            ),
        ),
        attributes=(
            PipelineOutputDeclaration(
                key="robot_alignment_unit",
                physical_name="robot_alignment_unit",
                physical_type=GovernanceOutputType.STRING,
                catalog_visible=True,
            ),
            PipelineOutputDeclaration(
                key="robot_alignment_frame_count",
                physical_name="robot_alignment_frame_count",
                physical_type=GovernanceOutputType.INT64,
                catalog_visible=True,
            ),
            PipelineOutputDeclaration(
                key="robot_alignment_gripper_clipped_count",
                physical_name="robot_alignment_gripper_clipped_count",
                physical_type=GovernanceOutputType.INT64,
                catalog_visible=True,
            ),
        ),
    )

    @staticmethod
    def prepare_configuration(
        parameters: Mapping[str, Any], *, base: Path | None = None
    ) -> dict[str, Any]:
        values = {
            key: value
            for key, value in parameters.items()
            if key not in {"artifact_store_factory", "source_stores_factory"}
        }
        path = values.pop("alignment_path", None)
        if path is not None and values.get("alignment") is not None:
            raise ConfigurationError("specify exactly one of alignment and alignment_path")
        origin = None
        resource_origin = None
        if path is not None:
            origin, document = _read_json(path, parameters, base)
            if (
                isinstance(document, Mapping)
                and document.get("schema_version") == _EXECUTION_VERSION
            ):
                wrapper = mapping(
                    document,
                    "alignment execution config",
                    keys={
                        "schema_version",
                        "alignment",
                        "source_uri",
                        "view_bindings",
                        "resource_paths",
                        "episode_keys",
                        "training_valid",
                        "terminal_action",
                        "output_columns",
                    },
                )
                alignment_ref = _relative_resource(origin, wrapper["alignment"])
                resource_origin = origin
                for name, value in wrapper.items():
                    if name in {"schema_version", "alignment"}:
                        continue
                    if values.get(name) is not None:
                        raise ConfigurationError(
                            f"{name} is configured in both Recipe and alignment file"
                        )
                    values[name] = value
                origin, document = _read_json(alignment_ref, parameters, base)
            values["alignment"] = _validate_contract(document)
            _validate_source_binding(
                values["alignment"], values.get("source_uri"), values.get("episode_keys")
            )
        resources = dict(values.get("resources") or {})
        resource_paths = mapping(
            values.pop("resource_paths", None) or {},
            "resource_paths",
            keys=_RESOURCE_NAMES,
        )
        adapter_origin = origin
        for name, resource_path in resource_paths.items():
            if name in resources:
                raise ConfigurationError(f"resource supplied both inline and by path: {name}")
            declared_at, resources[name] = _read_json(
                _relative_resource(resource_origin, resource_path), parameters, base
            )
            if name == "source_adapter":
                adapter_origin = declared_at
                spec = mapping(resources[name], name)
                if "script" in spec:
                    _, data = _load_configuration_file(
                        _relative_resource(declared_at, spec["script"]), parameters, base
                    )
                    if hashlib.sha256(data).hexdigest() != spec.get("script_sha256"):
                        raise ConfigurationError("source_adapter script evidence SHA-256 differs")
        if values.get("alignment") is not None:
            documents = dict(resources.get("urdf_documents", {}))
            models = [
                (arm[role]["pose"]["fk"]["model"]["uri"], origin)
                for arm in values["alignment"]["arms"]
                for role in _ROLES
                if arm[role]["pose"]["mode"] == "fk"
            ]
            adapter = mapping(resources.get("source_adapter", {}), "source_adapter")
            if adapter.get("profile") == _G1_PROFILE:
                model = _object(adapter.get("model"), "G1 adapter model", "uri sha256")
                models.append((model["uri"], adapter_origin))
            locations: dict[str, str] = {}
            for model_uri, model_origin in models:
                model_path = _relative_resource(model_origin, model_uri)
                if locations.setdefault(model_uri, model_path) != model_path:
                    raise ConfigurationError(f"conflicting locations for URDF {model_uri}")
                if model_uri in documents:
                    continue
                if model_origin is None:
                    raise ConfigurationError("inline alignment requires frozen urdf_documents")
                _, body = _load_configuration_file(model_path, parameters, base)
                try:
                    documents[model_uri] = body.decode("utf-8")
                except UnicodeError as error:
                    raise ConfigurationError(f"URDF is not UTF-8: {model_uri}") from error
            if documents:
                resources["urdf_documents"] = documents
        if resources:
            values["resources"] = resources
        elif "resources" in values:
            values.pop("resources")
        return values

    @staticmethod
    def validate_configuration(
        *,
        alignment: Mapping[str, Any] | None = None,
        alignment_path: str | None = None,
        source_uri: str | None = None,
        view_bindings: Mapping[str, str] | None = None,
        resources: Mapping[str, Any] | None = None,
        resource_paths: Mapping[str, str] | None = None,
        episode_keys: list[str] | None = None,
        training_valid: bool | None = None,
        terminal_action: str | None = None,
        output_columns: Mapping[str, str] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> dict[str, Any]:
        if alignment is None or alignment_path is not None or resource_paths is not None:
            raise ConfigurationError("specify exactly one of alignment and alignment_path")
        contract = _validate_contract(alignment)
        source = _validate_source_binding(contract, source_uri, episode_keys)
        bindings = mapping(view_bindings or {}, "view_bindings")
        known = {view["source_field"] for view in contract["views"]}
        if bindings.keys() - known:
            raise ConfigurationError("view_bindings contains an unknown contract view")
        resolved = {name: text(bindings.get(name, name), "view binding") for name in known}
        if len(set(resolved.values())) != len(resolved):
            raise ConfigurationError("view bindings must have distinct targets")
        columns = _object(output_columns or _DEFAULT_COLUMNS, "output_columns", "state action")
        for column in columns.values():
            text(column, "output column")
        if len(set(columns.values())) != 2 or _STRUCTURAL_COLUMNS.intersection(columns.values()):
            raise ConfigurationError(
                "alignment output columns must be distinct nonstructural fields"
            )
        result: dict[str, Any] = {
            "alignment": contract,
            "source_uri": source,
            "view_bindings": resolved,
            "output_columns": columns,
        }
        prepared = _validate_resources(contract, resources or {}, source)
        if prepared:
            result["resources"] = prepared
        if episode_keys is not None:
            keys = sequence(episode_keys, "episode_keys")
            if not keys or len(keys) != len(set(keys)):
                raise ConfigurationError("episode_keys must be nonempty and distinct")
            result["episode_keys"] = [text(k, "episode key") for k in keys]
        if training_valid is not None:
            if type(training_valid) is not bool:
                raise ConfigurationError("training_valid must be boolean")
            result["training_valid"] = training_valid
        shifts = any(arm["action"]["row_offset"] for arm in contract["arms"])
        if shifts:
            if terminal_action not in {"null", "repeat_last_state"}:
                raise ConfigurationError(
                    "next-row actions require terminal_action: null or repeat_last_state. "
                    "Contracts that drop frames must use dataset preprocessing."
                )
            result["terminal_action"] = terminal_action
            if contract["schema_version"] != "1.3.0" and any(
                frame["mode"] == "row_pose" for frame in contract["base"]["source_frames"].values()
            ):
                raise ConfigurationError(
                    "next-row alignment with frame-dependent base is unsupported"
                )
        elif terminal_action is not None:
            raise ConfigurationError("terminal_action requires a next-row action")
        has_fk = any(
            a[r]["pose"]["mode"] == "fk" for a in contract["arms"] for r in ("state", "action")
        )
        has_selection = (
            episode_keys or prepared.get("unit_selection") or prepared.get("quality_policy")
        )
        if has_fk and not has_selection:
            raise ConfigurationError("FK requires an explicit installation/quality selection")
        _mask_columns(result)
        return result

    @staticmethod
    def _describe_field_semantics(parameters: Mapping[str, Any]) -> dict[str, Any]:
        parsed = RobotAlignmentOperator.validate_configuration(**parameters)
        contract = parsed["alignment"]
        parts = [
            {"name": f"{arm['id']}.{name}", "unit": "m" if name in {"x", "y", "z"} else "unitless"}
            for arm in contract["arms"]
            for name in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")
        ]
        result = {
            parsed["output_columns"][role]: {
                "components": parts,
                "dtype": contract["output"]["dtype"],
                "transform_digest": digest(parsed),
                "alignment_digest": digest(contract),
                "unit": contract["unit"],
                "representation": "xyz_wxyz_gripper",
                "frame": contract["base"]["id"],
                "semantics": "tcp_feedback"
                if role == "state"
                else contract["arms"][0]["action"]["semantics"],
                "arm_semantics": {
                    arm["id"]: "tcp_feedback" if role == "state" else arm["action"]["semantics"]
                    for arm in contract["arms"]
                },
            }
            for role in ("state", "action")
        }
        for column, (_, kind) in _mask_columns(parsed).items():
            result[column] = dict(
                components=[
                    dict(name=arm["id"] + "." + kind, unit="unitless") for arm in contract["arms"]
                ],
                transform_digest=digest(parsed),
                alignment_digest=digest(contract),
                unit=contract["unit"],
                representation="validity",
                dtype="bool",
                frame=contract["base"]["id"],
                semantics=kind + "_validity",
            )
        return result

    def __init__(
        self,
        *,
        alignment: Mapping[str, Any] | None = None,
        alignment_path: str | None = None,
        source_uri: str | None = None,
        view_bindings: Mapping[str, str] | None = None,
        resources: Mapping[str, Any] | None = None,
        resource_paths: Mapping[str, str] | None = None,
        episode_keys: list[str] | None = None,
        training_valid: bool | None = None,
        terminal_action: str | None = None,
        output_columns: Mapping[str, str] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> None:
        self.parameters = self.validate_configuration(
            **self.prepare_configuration(
                {
                    "alignment": alignment,
                    "alignment_path": alignment_path,
                    "source_uri": source_uri,
                    "view_bindings": view_bindings,
                    "source_stores_factory": source_stores_factory,
                    "resources": resources,
                    "resource_paths": resource_paths,
                    "episode_keys": episode_keys,
                    "training_valid": training_valid,
                    "terminal_action": terminal_action,
                    "output_columns": output_columns,
                }
            )
        )
        self.contract = self.parameters["alignment"]
        self.semantics = self._describe_field_semantics(self.parameters)
        self._alignment_resources = self.parameters.get("resources", {})
        quality = self._alignment_resources.get("quality_policy")
        self._quality_records = (
            {
                str(record["source_episode"]): record
                for record in quality["pose_and_command_validity"]["sample_records"]
            }
            if quality is not None
            else None
        )
        self._quality_audited = quality is not None and quality.get("audit_provenance") is not None
        adapter = self._alignment_resources.get("source_adapter", {})
        self._adapter_chains = (
            _g1_chains(self.contract, adapter, self._alignment_resources["urdf_documents"])
            if adapter.get("profile") == _G1_PROFILE
            else {}
        )
        source_links = self._alignment_resources.get("fk_source_links", {})
        self._fk_chains = {
            (arm["id"], role): _fk_chain(
                arm[role]["pose"],
                self._alignment_resources["urdf_documents"][
                    arm[role]["pose"]["fk"]["model"]["uri"]
                ],
                source_link=source_links.get(arm[role]["pose"]["source_frame"]),
                fixed_positions=self._alignment_resources.get("fixed_joint_positions"),
            )
            for arm in self.contract["arms"]
            for role in ("state", "action")
            if arm[role]["pose"]["mode"] == "fk"
        }
        self._artifact_store_factory = artifact_store_factory
        self._artifact_store: ArtifactStore | None = None
        super().__init__(
            name="robot_alignment", properties=OperatorProperties(True, True, True, True)
        )

    def setup(self) -> None:
        if self._artifact_store_factory is not None:
            self._artifact_store = self._artifact_store_factory()

    def process_episode(self, episode: Episode) -> None:
        import numpy as np
        from scipy.spatial.transform import Rotation

        if episode.source_ref.dataset_uri.rstrip("/") != self.parameters["source_uri"]:
            raise EpisodeDataError(
                f"robot_alignment source mismatch: {episode.source_ref.dataset_uri}"
            )
        if episode.ref.frame_count is None or episode.ref.frame_count <= 0:
            raise EpisodeDataError(
                "robot_alignment requires a nonempty Episode with a known frame count"
            )
        if self.name in episode.metadata.get("operator_results", {}):
            raise EpisodeDataError(
                f"robot_alignment output fields already exist for {episode.episode_uid}"
            )
        record = (
            self._quality_records.get(episode.source_ref.episode_key)
            if self._quality_records is not None
            else None
        )
        if self._quality_audited and record is not None:
            pinned = record["source_parquet"]
            data_path = episode.source_ref.data_path
            if (
                data_path is None
                or join_uri(self.parameters["source_uri"], data_path) != pinned["uri"]
                or not isinstance(episode.fields, EpisodeFields)
            ):
                raise EpisodeDataError(
                    f"audited quality source binding differs for {episode.episode_uid}"
                )
            episode.fields.pin_source(
                version=pinned["version"], size_bytes=pinned["size_bytes"], sha256=pinned["sha256"]
            )
        original_columns = {
            name: f"origin.{name}"
            for name, value in self.semantics.items()
            if _replaces_source_column(name, value) and name in episode.fields
        }
        collisions = [
            name
            for name, value in self.semantics.items()
            if name in episode.dataset_outputs
            or name in episode.media
            or (name in episode.fields and not _replaces_source_column(name, value))
        ]
        collisions.extend(
            name
            for name in original_columns.values()
            if name in episode.fields
            or name in episode.media
            or name in episode.dataset_outputs
            or name in self.semantics
        )
        if collisions:
            raise EpisodeDataError(
                f"robot_alignment output fields already exist: {sorted(collisions)}"
            )
        reason = self._selection_reason(episode, np)
        valid = [True] * len(self.contract["arms"])
        if self._quality_records is not None:
            if record is None:
                reason = "missing explicit per-arm quality metadata"
            else:
                valid = [record["arms"][a["side"]]["valid"] for a in self.contract["arms"]]
        if reason is not None:
            self._publish_fields(
                episode,
                {
                    column: [
                        [False if semantics["representation"] == "validity" else None]
                        * len(semantics["components"])
                        for _ in range(episode.ref.frame_count)
                    ]
                    for column, semantics in self.semantics.items()
                },
                original_columns,
            )
            store_operator_result(
                episode,
                self.name,
                dict(
                    status="not_processed",
                    reason=reason,
                    unit=self.contract["unit"],
                    source_uri=self.parameters["source_uri"],
                    alignment_digest=digest(self.contract),
                ),
            )
            episode.record_attribute(
                "robot_alignment_unit", self.contract["unit"], stage_name=self.name
            )
            if episode.is_active:
                episode.mark_filtered(self.name, reason)
            return
        for view in self.contract["views"]:
            target = self.parameters["view_bindings"][view["source_field"]]
            if target not in episode.media:
                raise EpisodeDataError(f"robot_alignment media binding is missing: {target}")
            shape = episode.metadata.get("media_metadata", {}).get(target, {}).get("shape")
            if shape is not None and shape[:2] != list(reversed(view["size_wh"])):
                raise EpisodeDataError(
                    f"robot_alignment media dimensions differ from contract: {target}"
                )
        try:
            terminal_action = self.parameters.get("terminal_action")
            if terminal_action:
                _check_ordered_episode(episode, np)
            prepared = self._prepare_inputs(episode, np, Rotation)
            transformed, state_poses, clipped = self._transform(
                episode, valid, prepared, np, Rotation
            )
            cameras = self._camera_geometry(episode, state_poses, prepared, np, Rotation)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise EpisodeDataError(
                f"robot_alignment episode_uid={episode.episode_uid}: {error}"
            ) from error
        if self._artifact_store is None and self._artifact_store_factory is not None:
            self._artifact_store = self._artifact_store_factory()
        camera_geometry = {
            "schema_version": "1",
            "episode_uid": episode.episode_uid,
            "source_ref": episode.source_ref.to_dict(),
            "unit": self.contract["unit"],
            "alignment_digest": digest(self.contract),
            "frame_count": episode.ref.frame_count,
            "base": {key: self.contract["base"][key] for key in ("id", "axis_convention")},
            "pose_reference": {
                "field": self.parameters["output_columns"]["state"],
                "representation": "xyz_wxyz_gripper",
                "position_unit": "m",
                "quaternion_order": "wxyz",
                "arm_order": [arm["id"] for arm in self.contract["arms"]],
            },
            "transform_convention": "T_A_B maps B coordinates to A",
            "views": cameras,
        }
        with tempfile.TemporaryDirectory(prefix="recipe-robot-alignment-") as temporary:
            aligned_fields = Path(temporary) / "alignment.parquet"
            _write_aligned_fields(aligned_fields, transformed, self.semantics)
            files = publish_operator_files(
                {
                    aligned_fields.name: aligned_fields,
                    "camera_geometry.json": canonical_bytes(camera_geometry),
                },
                self._artifact_store,
            )
        store_operator_result(
            episode,
            self.name,
            {
                "alignment_digest": digest(self.contract),
                "unit": self.contract["unit"],
                "source_uri": self.parameters["source_uri"],
                "field_semantics": self.semantics,
                "frame_count": episode.ref.frame_count,
                "gripper_clipped_values": clipped,
                "contract_source": self.contract["source"],
                "terminal_action": self.parameters.get("terminal_action"),
                "cameras": {
                    key: {
                        name: value
                        for name, value in camera.items()
                        if name != "T_base_camera_by_frame"
                    }
                    for key, camera in cameras.items()
                },
                "physical_execution_offset_rows": None,
            },
        )
        store_operator_artifact(
            episode,
            self.name,
            {
                "outputs": {
                    "aligned_fields": aligned_fields.name,
                    "camera_geometry": "camera_geometry.json",
                },
                "files": files,
            },
            artifact_store=self._artifact_store,
        )
        self._publish_fields(episode, transformed, original_columns)
        episode.add_tag("robot_alignment_available", stage_name=self.name)
        episode.record_attribute(
            "robot_alignment_unit", self.contract["unit"], stage_name=self.name
        )
        episode.record_attribute(
            "robot_alignment_frame_count", episode.ref.frame_count, stage_name=self.name
        )
        episode.record_attribute(
            "robot_alignment_gripper_clipped_count", clipped, stage_name=self.name
        )
        episode.record_passed(self.name, f"aligned_frames={episode.ref.frame_count}")

    def _publish_fields(
        self,
        episode: Episode,
        outputs: Mapping[str, Any],
        original_columns: Mapping[str, str],
    ) -> None:
        metadata = episode.metadata.get("field_metadata")
        for key, original in original_columns.items():
            episode.fields[original] = episode.fields[key]
            if isinstance(metadata, dict) and key in metadata:
                metadata[original] = metadata[key]
        for key, value in outputs.items():
            episode.fields[key] = value
            if isinstance(metadata, dict):
                metadata[key] = _output_schema(self.semantics[key])
        if isinstance(episode.fields, EpisodeFields):
            episode.fields.promote()

    def _prepare_inputs(self, episode: Episode, np: Any, rotation: Any) -> dict[str, Any]:
        if params := self._alignment_resources.get("osc_action_params"):
            return _prepare_osc(episode, params, np, rotation)
        if adapter := self._alignment_resources.get("source_adapter"):
            if adapter["profile"] == _G1_PROFILE:
                return _prepare_g1(
                    episode, self.contract["base"]["origin"], self._adapter_chains, np, rotation
                )
            return _prepare_native(episode, adapter["profile"], np, rotation)
        return {}

    def _transform(
        self,
        episode: Episode,
        valid_arms: list[bool],
        prepared: Mapping[str, Any],
        np: Any,
        rotation: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], int]:
        count = episode.ref.frame_count
        assert count is not None
        arms = self.contract["arms"]
        masks: dict[tuple[str, str], Any] = {}
        state_poses: dict[str, Any] = {}
        transformed: dict[str, Any] = {}
        clipped = 0
        dtype = self.contract["output"]["dtype"]
        allow_missing_hand = "missing_hand_policy" in self._alignment_resources
        for role in _ROLES:
            values = np.full((count, len(arms), 8), np.nan, dtype=dtype)
            pose_valid = np.zeros(values.shape[:2], dtype=bool)
            hand_valid = np.zeros_like(pose_valid)
            for index, arm in enumerate(arms):
                channel = arm[role]
                pose = channel["pose"]
                offset = channel["row_offset"]
                if not valid_arms[index] or pose["mode"] == "unavailable":
                    continue
                output_rows = np.arange(count - offset)
                source_rows = output_rows + offset
                if criterion := channel.get("row_validity"):
                    mask = np.any(
                        _read_vector(
                            episode, criterion["input"], np, rows=source_rows, columns=prepared
                        )
                        != 0,
                        axis=1,
                    )
                    output_rows, source_rows = output_rows[mask], source_rows[mask]
                if not len(source_rows):
                    continue
                if pose["mode"] == "fk":
                    matrices = _fk_matrices(
                        episode,
                        pose,
                        self._fk_chains[(arm["id"], role)],
                        np,
                        rotation,
                        rows=source_rows,
                    )
                else:
                    matrices = _pose_matrices(
                        episode, pose["input"], np, rotation, rows=source_rows, columns=prepared
                    )
                base = self._base(
                    episode, pose["source_frame"], prepared, np, rotation, rows=source_rows
                )
                matrices = (
                    base
                    @ matrices
                    @ np.asarray(pose["T_source_pose_parent"])
                    @ np.asarray(arm["tcp"]["T_parent_tcp"])
                )
                if role == "state" and output_rows[0] == 0:
                    state_poses[arm["id"]] = matrices[0]
                quaternions = _signed_quaternions(
                    rotation.from_matrix(matrices[:, :3, :3]).as_quat(),
                    self.contract["output"]["quaternion_sign"],
                    np,
                )
                with np.errstate(over="ignore"):
                    values[output_rows, index, :7] = np.column_stack(
                        (matrices[:, :3, 3], quaternions)
                    )
                pose_valid[output_rows, index] = True
                hand = channel["hand"][0]["map"]
                if hand["mode"] == "unavailable":
                    continue
                grip = _read_vector(
                    episode,
                    hand["input"],
                    np,
                    rows=source_rows,
                    columns=prepared,
                    allow_missing=allow_missing_hand,
                )[:, hand["indices"][0]]
                if allow_missing_hand:
                    finite_hand = np.isfinite(grip)
                    grip, output_rows = grip[finite_hand], output_rows[finite_hand]
                if (
                    hand["allowed_input_values"] is not None
                    and not np.isin(grip, hand["allowed_input_values"]).all()
                ):
                    raise ValueError("gripper input is outside allowed_input_values")
                mapped = grip * hand["a"] + hand["b"]
                if not np.isfinite(mapped).all():
                    raise ValueError("hand affine transform produced nonfinite values")
                if hand["clip"] is not None:
                    clipped += int(np.count_nonzero((mapped < 0) | (mapped > 1)))
                    mapped = np.clip(mapped, *hand["clip"])
                with np.errstate(over="ignore"):
                    values[output_rows, index, 7] = mapped
                hand_valid[output_rows, index] = True
            if (
                not np.isfinite(values[:, :, :7][pose_valid]).all()
                or not np.isfinite(values[:, :, 7][hand_valid]).all()
            ):
                raise ValueError(f"alignment output is not finite {dtype}")
            masks[role, "pose"] = pose_valid
            masks[role, "hand"] = hand_valid
            masks[role, "training"] = pose_valid & self.parameters.get("training_valid", False)
            rows = values.reshape(count, -1)
            nullable = rows.astype(object)
            nullable[np.isnan(rows)] = None
            transformed[self.parameters["output_columns"][role]] = nullable.tolist()
        if self.parameters.get("terminal_action") == "repeat_last_state":
            state, action = (
                transformed[self.parameters["output_columns"][role]] for role in _ROLES
            )
            for index, arm in enumerate(arms):
                if arm["action"]["row_offset"]:
                    slot = slice(index * 8, (index + 1) * 8)
                    padding = state[-1][slot]
                    quaternion = padding[3:7]
                    if quaternion[0] is not None:
                        prior = np.flatnonzero(masks["action", "pose"][:, index])
                        sign = quaternion[0]
                        if self.contract["output"][
                            "quaternion_sign"
                        ] == "first_nonnegative_w_then_continuous" and len(prior):
                            sign = np.dot(quaternion, action[prior[-1]][slot][3:7])
                        if sign < 0:
                            padding[3:7] = [-value for value in quaternion]
                    action[-1][slot] = padding
                    masks["action", "hand"][-1, index] = masks["state", "hand"][-1, index]
        for name, mask in _mask_columns(self.parameters).items():
            transformed[name] = masks[mask].tolist()
        return transformed, state_poses, clipped

    def _base(
        self,
        episode: Episode,
        name: str,
        prepared: Mapping[str, Any],
        np: Any,
        rotation: Any,
        *,
        rows: Any,
    ) -> Any:
        frame = self.contract["base"]["source_frames"][name]
        if frame["mode"] == "fixed":
            return np.asarray(frame["T_base_source"])
        if frame["mode"] == "pose_pair":
            base_anchor = self._base(
                episode, frame["anchor_frame"], prepared, np, rotation, rows=rows
            )
            anchor_pose = _pose_matrices(
                episode, frame["anchor_pose"], np, rotation, rows=rows, columns=prepared
            )
            source_pose = _pose_matrices(
                episode, frame["source_pose"], np, rotation, rows=rows, columns=prepared
            )
            pose_source = np.broadcast_to(np.eye(4), source_pose.shape).copy()
            pose_source[:, :3, :3] = source_pose[:, :3, :3].transpose(0, 2, 1)
            pose_source[:, :3, 3:4] = -(pose_source[:, :3, :3] @ source_pose[:, :3, 3:4])
            return base_anchor @ anchor_pose @ pose_source
        return _pose_matrices(
            episode, frame["T_base_source"], np, rotation, rows=rows, columns=prepared
        )

    def _camera_geometry(
        self,
        episode: Episode,
        state_poses: Mapping[str, Any],
        prepared: Mapping[str, Any],
        np: Any,
        rotation: Any,
    ) -> dict[str, Any]:
        cameras = {}
        for view in self.contract["views"]:
            camera = view["camera"]
            target = self.parameters["view_bindings"][view["source_field"]]
            result = dict(
                logical_view=view["source_field"],
                output_view=view["output_field"],
                size_wh=view["size_wh"],
                source_mirror=view["image"]["source_mirror"],
                image_mode="copy",
                image_ops=[],
            )
            cameras[target] = result
            if camera is None:
                result["camera"] = None
                continue
            intrinsics = camera["K_source_image"]
            if isinstance(intrinsics, Mapping):
                fx, fy, cx, cy = _read_vector(episode, intrinsics["input"], np, rows=slice(0, 1))[0]
                if fx <= 0 or fy <= 0:
                    raise ValueError(f"{target}: source intrinsics require positive focal lengths")
                intrinsics = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
            extrinsics = camera["extrinsics"]
            mode = extrinsics["mode"]
            result.update(
                quality=camera["quality"],
                axes=camera["axes"],
                K_source_image=intrinsics,
                distortion=camera["distortion"],
                mode=mode,
                frame=self.contract["base"]["id"],
            )
            if mode == "fixed":
                result["T_base_camera"] = extrinsics["T_base_camera"]
                continue
            if mode == "tcp_mounted":
                result.update(arm=extrinsics["arm"], T_tcp_camera=extrinsics["T_tcp_camera"])
                continue
            per_row = extrinsics.get("sampling") == "per_row"
            rows = slice(None) if per_row else slice(0, 1)
            base = self._base(
                episode, extrinsics["source_frame"], prepared, np, rotation, rows=rows
            )
            matrices = base @ _pose_matrices(
                episode, extrinsics["input"], np, rotation, rows=rows, columns=prepared
            )
            if not np.isfinite(matrices).all():
                raise ValueError(f"{target}: camera transform produced nonfinite values")
            if mode == "source_column":
                result["sampling"] = extrinsics["sampling"]
                if per_row:
                    result["T_base_camera_by_frame"] = matrices.tolist()
                else:
                    result["T_base_camera"] = matrices[0].tolist()
                continue
            arm = extrinsics["arm"]
            mounted = np.linalg.inv(state_poses[arm]) @ matrices[0] if arm in state_poses else None
            if mounted is not None and not np.isfinite(mounted).all():
                raise ValueError(f"{target}: camera mounting transform produced nonfinite values")
            result.update(arm=arm, T_tcp_camera=mounted.tolist() if mounted is not None else None)
        return cameras

    def _selection_reason(self, episode: Episode, np: Any) -> str | None:
        if (
            "episode_keys" in self.parameters
            and episode.source_ref.episode_key not in self.parameters["episode_keys"]
        ):
            return "outside explicitly confirmed installation episode keys"
        selection = self._alignment_resources.get("unit_selection")
        if selection is None:
            return None
        if any(
            self.parameters["view_bindings"][name] not in episode.media
            for name in selection["required_views"]
        ):
            return "outside unit_selection required views"
        try:
            for predicate in selection["predicates"]:
                for column in predicate["columns"]:
                    if predicate["op"] == "all_rows_equal":
                        expected = np.asarray(predicate["value"], dtype=np.float64)
                        values = _read_vector(
                            episode,
                            dict(column=column, slice=[0, len(expected)], layout="vector"),
                            np,
                        )
                        matches = bool(np.all(values == expected))
                    else:
                        index = predicate["index"]
                        values = _read_vector(
                            episode,
                            dict(column=column, slice=[index, index + 1], layout="vector"),
                            np,
                        )
                        maximum = float(np.max(values))
                        matches = (
                            maximum <= predicate["value"]
                            if predicate["op"] == "max_le"
                            else maximum < predicate["value"]
                        )
                    if not matches:
                        return "outside unit_selection predicates"
        except (KeyError, TypeError, ValueError) as error:
            raise EpisodeDataError(
                f"robot_alignment selection episode_uid={episode.episode_uid}: {error}"
            ) from error
        return None


def _read_vector(
    episode: Episode,
    spec: Mapping[str, Any],
    np: Any,
    *,
    rows: Any = slice(None),
    columns: Mapping[str, Any] | None = None,
    allow_missing: bool = False,
) -> Any:
    aliases = episode.metadata.get("source_to_episode_fields", {})
    raw = spec["column"]
    column = aliases.get(raw, raw)
    start, stop = spec["slice"]
    if columns is not None and raw in columns:
        source_values = columns[raw]
    elif allow_missing and column not in iter(episode.fields):
        return np.broadcast_to(np.nan, (episode.ref.frame_count, stop - start))[rows]
    else:
        source_values = episode.fields[column]
    if (
        allow_missing
        and isinstance(source_values, (list, tuple))
        and any(value is None for value in source_values)
    ):
        first = next((value for value in source_values if value is not None), None)
        if isinstance(first, (list, tuple, np.ndarray)) or (
            first is None and spec["layout"] == "vector"
        ):
            width = stop if first is None else len(first)
            source_values = [[None] * width if value is None else value for value in source_values]
    values = np.asarray(source_values)
    if spec["layout"] == "scalar_or_width1" and values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or len(values) != episode.ref.frame_count or values.shape[1] < stop:
        raise ValueError(f"{column}: expected one vector per frame with at least {stop} components")
    selected = np.asarray(values[rows, start:stop], dtype=np.float64)
    if not allow_missing and not np.isfinite(selected).all():
        raise ValueError(f"{column}: nonfinite alignment input")
    return selected


def _pose_matrices(
    episode: Episode,
    spec: Mapping[str, Any],
    np: Any,
    rotation: Any,
    *,
    rows: Any = slice(None),
    columns: Mapping[str, Any] | None = None,
) -> Any:
    positions = _read_vector(episode, spec["position"]["input"], np, rows=rows, columns=columns)
    angles = _read_vector(episode, spec["rotation"]["input"], np, rows=rows, columns=columns)
    result = np.broadcast_to(np.eye(4), (len(positions), 4, 4)).copy()
    encoding = spec["rotation"]["encoding"]
    if encoding == "euler_xyz_extrinsic":
        result[:, :3, :3] = rotation.from_euler("xyz", angles).as_matrix()
    else:
        result[:, :3, :3] = _source_quaternions(angles, encoding, np, rotation).as_matrix()
    result[:, :3, 3] = positions
    return result


def _source_quaternions(values: Any, encoding: str, np: Any, rotation: Any) -> Any:
    if np.any(np.abs(np.linalg.norm(values, axis=1) - 1) > 1e-3):
        raise ValueError("source quaternion outside unit-norm tolerance")
    if encoding == "quaternion_wxyz":
        values = values[:, [1, 2, 3, 0]]
    return rotation.from_quat(values)


def _signed_quaternions(values: Any, policy: str, np: Any) -> Any:
    result = values[:, [3, 0, 1, 2]].copy()
    signs = np.where(result[:, 0] < 0, -1, 1)
    if policy == "first_nonnegative_w_then_continuous":
        signs[1:] = np.where(np.sum(result[:-1] * result[1:], axis=1) < 0, -1, 1)
        signs = np.cumprod(signs)
    return result * signs[:, None]


def _prepare_native(episode: Episode, profile: str, np: Any, rotation: Any) -> dict[str, Any]:
    if _NATIVE_COLUMNS.intersection(episode.fields):
        raise ValueError("native action adapter found pre-existing prepared columns")

    def read(column: str, width: int) -> Any:
        return _read_vector(
            episode,
            {
                "column": column,
                "slice": [0, width],
                "layout": "scalar_or_width1" if width == 1 else "vector",
            },
            np,
        )

    if profile == "molmo_component_delta":
        state = read("observation.state", 7)
        delta = read("action.del_ee_action", 7)
        xyz, dx = state[:, :3], delta[:, :3]
        angles = state[:, 3:6]
        current = rotation.from_euler("xyz", angles)
        goal_angles = (angles + delta[:, 3:6] + np.pi) % (2 * np.pi) - np.pi
        goal = rotation.from_euler("xyz", goal_angles)
        grip = np.clip(state[:, 6:7], 0, 1)
        command = delta[:, 6:7]
        if np.any((command < 0) | (command > 1)):
            raise ValueError("native Molmo command gripper outside [0,1]")
    else:
        xyz = read("observation.state.endPosition", 3)
        dx = read("action.endPositionDelta", 3)
        current = _source_quaternions(
            read("observation.state.endQuaternion", 4), "quaternion_xyzw", np, rotation
        )
        goal = current * _source_quaternions(
            read("action.endQuaternionDelta", 4), "quaternion_xyzw", np, rotation
        )
        grip = np.clip(1 - read("observation.state.gripperWidth", 1) / 0.08, 0, 1)
        command = read("action.gripper", 1)
        if not np.isin(command, (-1.0, 1.0)).all():
            raise ValueError("native FurnitureBench command gripper outside -1/+1")
        command = (command + 1) / 2
    return {
        _NATIVE_PREFIX + "state_pose": np.column_stack((xyz, current.as_quat()[:, [3, 0, 1, 2]])),
        _NATIVE_PREFIX + "goal_pose": np.column_stack((xyz + dx, goal.as_quat()[:, [3, 0, 1, 2]])),
        _NATIVE_PREFIX + "state_gripper": grip,
        _NATIVE_PREFIX + "command_gripper": command,
    }


def _prepare_g1(
    episode: Episode,
    origin: Mapping[str, Any],
    chains: Mapping[str, list[dict[str, Any]]],
    np: Any,
    rotation: Any,
) -> dict[str, Any]:
    columns = {
        _G1_BASE_COLUMN,
        *(_g1_pose_column(role, side) for role in _ROLES for side in _G1_TIPS),
    }
    if columns.intersection(episode.fields):
        raise ValueError("native G1 adapter found pre-existing prepared columns")

    def joints(column: str) -> Any:
        native = _read_vector(episode, {"column": column, "slice": [0, 34], "layout": "vector"}, np)
        return np.column_stack((native[:, :14], native[:, 28:30]))

    def pose(matrices: Any) -> Any:
        raw = rotation.from_matrix(matrices[:, :3, :3]).as_quat()
        return np.column_stack((matrices[:, :3, 3], raw[:, [3, 0, 1, 2]]))

    feedback, command = joints("observation.state"), joints("action")
    source = {
        link: _evaluate_fk(feedback, _G1_JOINTS, chain, np, rotation)
        for link, chain in chains.items()
    }
    left, right = origin["links"]
    base = source[origin["orientation_link"]].copy()
    base[:, :3, 3] = (source[left][:, :3, 3] + source[right][:, :3, 3]) * 0.5
    result = {_G1_BASE_COLUMN: pose(np.linalg.inv(base))}
    for side, link in _G1_TIPS.items():
        result[_g1_pose_column("state", side)] = pose(source[link])
        result[_g1_pose_column("action", side)] = pose(
            _evaluate_fk(command, _G1_JOINTS, chains[link], np, rotation)
        )
    return result


def _check_ordered_episode(episode: Episode, np: Any) -> None:
    frames = _read_vector(
        episode, dict(column="frame_index", slice=[0, 1], layout="scalar_or_width1"), np
    )[:, 0]
    identities = _read_vector(
        episode, dict(column="episode_index", slice=[0, 1], layout="scalar_or_width1"), np
    )[:, 0]
    if not np.array_equal(frames, np.arange(episode.ref.frame_count)):
        raise ValueError("alignment requires a complete ordered episode starting at frame_index 0")
    if not np.all(identities == int(episode.source_ref.episode_key)):
        raise ValueError("alignment episode identity differs from source_ref")


def _prepare_osc(
    episode: Episode, params: Mapping[str, Any], np: Any, rotation: Any
) -> dict[str, Any]:
    _check_ordered_episode(episode, np)
    fields = params["inputs"]["parquet"]

    def read(name: str, width: int) -> Any:
        return _read_vector(
            episode, dict(column=fields[name], slice=[0, width], layout="vector"), np
        )

    position = read("position", 3)
    quaternion = read("orientation", 4)
    if np.any(np.abs(np.linalg.norm(quaternion, axis=1) - 1) > 1e-3):
        raise ValueError("OSC quaternion outside unit-norm tolerance")
    delta = (
        np.clip(np.column_stack((read("position_delta", 3), read("rotation_delta", 3))), -1, 1)
        * params["controller"]["delta_scale"]
    )
    present = rotation.from_quat(quaternion) * rotation.from_matrix(
        np.asarray(params["T_right_hand_grip_site"])[:3, :3]
    )
    goal = (rotation.from_rotvec(delta[:, 3:]) * present).as_quat()
    for row in np.flatnonzero(np.all(delta[:, 3:] == 0, axis=1)):
        goal[row] = goal[row - 1] if row else present[0].as_quat()
    return {params["prepared_pose"]["column"]: np.column_stack((position + delta[:, :3], goal))}


def _fk_matrices(
    episode: Episode,
    pose: Mapping[str, Any],
    chain: list[dict[str, Any]],
    np: Any,
    rotation: Any,
    *,
    rows: Any,
) -> Any:
    joints = pose["fk"]["joints"]
    angles = _read_vector(episode, joints["input"], np, rows=rows)
    return _evaluate_fk(angles, joints["names"], chain, np, rotation)


def _evaluate_fk(
    angles: Any,
    names: Sequence[str],
    chain: list[dict[str, Any]],
    np: Any,
    rotation: Any,
) -> Any:
    result = np.broadcast_to(np.eye(4), (len(angles), 4, 4)).copy()
    for joint in chain:
        origin = np.eye(4)
        origin[:3, :3] = rotation.from_euler("xyz", joint["rpy"]).as_matrix()
        origin[:3, 3] = joint["xyz"]
        result = result @ origin
        if joint["kind"] != "fixed":
            axis = np.asarray(joint["axis"]) / np.linalg.norm(joint["axis"])
            if "fixed_position" in joint:
                values = np.full(len(angles), joint["fixed_position"])
            else:
                values = angles[:, names.index(joint["name"])]
            motion = np.broadcast_to(np.eye(4), (len(values), 4, 4)).copy()
            if joint["kind"] == "prismatic":
                motion[:, :3, 3] = values[:, None] * axis
            else:
                motion[:, :3, :3] = rotation.from_rotvec(values[:, None] * axis).as_matrix()
            result = result @ motion
    return result
