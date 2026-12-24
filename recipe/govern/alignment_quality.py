"""Audit same-row FK inputs and prepare an explicit robot_alignment quality policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from recipe.common.core import Episode, EpisodeRef
from recipe.common.core.contracts import canonical_bytes, digest, finite, mapping, text
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.storage import (
    ArtifactStoreDatasetSource,
    DatasetSource,
    NodeCredentialResolver,
    PosixArtifactStore,
    SourceSet,
    StorageFactory,
    StorageRole,
    StorageScope,
    TomlCredentialResolver,
    create_default_storage_registry,
    join_uri,
)
from recipe.common.storage.errors import StorageNotFoundError
from recipe.deployment.configuration import load_deployment_profile
from recipe.govern.stages.lerobot_format import LeRobotV21Format, LeRobotV21Info
from recipe.govern.stages.operators.action_trajectory_quality import ActionTrajectoryQualityOperator
from recipe.govern.stages.operators.robot_alignment import RobotAlignmentOperator

_SCHEMA = "curator.alignment_quality_audit.v1"
_ROLES = ("state", "action")
_KEYS = ("episode_index", "frame_index", "timestamp")


def scan_alignment_quality(
    configuration: Mapping[str, Any],
    *,
    sources: SourceSet,
    episode_indices: Collection[int] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Scan all source Episodes by default using a prepared robot_alignment configuration."""
    if type(workers) is not int or workers < 1:
        raise ConfigurationError("workers must be a positive integer")
    contract = configuration["alignment"]
    source_uri = configuration["source_uri"]
    policy = configuration.get("resources", {}).get("quality_policy")
    if not policy or policy["source_uri"] != source_uri or policy["unit"] != contract["unit"]:
        raise ConfigurationError(
            "alignment quality requires a seed policy bound to the exact Dataset"
        )
    if configuration.get("resources", {}).get("unit_selection"):
        raise ConfigurationError("alignment quality requires a single verified installation unit")
    if any(
        channel["row_offset"] != 0
        or channel["pose"]["mode"] != "fk"
        or contract["base"]["source_frames"][channel["pose"]["source_frame"]]["mode"] != "fixed"
        or channel["pose"]["fk"]["joints"]["unit"] != "rad"
        or channel["hand"][0]["map"]["mode"] != "affine"
        or channel.get("row_validity")
        for arm in contract["arms"]
        for channel in (arm[role] for role in _ROLES)
    ):
        raise ConfigurationError("alignment quality requires fixed-base same-row FK in radians")
    for arm in contract["arms"]:
        state, action = (arm[role]["pose"]["fk"]["joints"] for role in _ROLES)
        if state["names"] != action["names"]:
            raise ConfigurationError(f"state and action joint order differs for {arm['side']}")
    _, source = sources.select_for_uri(source_uri)
    detector = ActionTrajectoryQualityOperator()
    with TemporaryDirectory(prefix="alignment-quality-meta-") as temp:
        root = Path(temp)
        meta = {}
        for path in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS:
            body, identity = _read_source(source, join_uri(source_uri, path.as_posix()))
            local = root / path
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(body)
            meta[path.as_posix()] = identity
        fmt = LeRobotV21Format(root)
        info = fmt.load_info()
        views = tuple(view["source_field"] for view in contract["views"])
        for view in views:
            if info.features.get(view, {}).get("dtype") != "video":
                raise DataInvariantError(f"required alignment video absent from metadata: {view}")

        def scan(ref: EpisodeRef) -> dict[str, Any]:
            return _scan_episode(
                ref, fmt, info, views, source, source_uri, contract["arms"], detector
            )

        refs = fmt.iter_episode_refs(episode_indices=episode_indices)
        if workers == 1:
            episodes = list(map(scan, refs))
        else:
            episodes = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                while batch := tuple(islice(refs, 2 * workers)):
                    episodes.extend(executor.map(scan, batch))
    return {
        "schema_version": _SCHEMA,
        "source_uri": source_uri,
        "source_metadata": meta,
        "alignment_sha256": digest(contract),
        "seed_policy": deepcopy(policy),
        "coverage": {"scanned": len(episodes), "source_episodes": info.total_episodes},
        "episodes": episodes,
    }


def _read_source(source: DatasetSource, uri: str) -> tuple[bytes, dict[str, Any]]:
    location = source.parse_location(uri, role=StorageRole.ARTIFACT)
    observed = source.stat(location)
    with source.open_reader(location, expected_version=observed.version) as stream:
        body = stream.read()
    checksum = hashlib.sha256(body).hexdigest()
    if len(body) != observed.size_bytes or (observed.sha256 and observed.sha256 != checksum):
        raise DataInvariantError(f"source object changed while reading {uri}")
    return body, {
        "uri": uri,
        "version": observed.version,
        "size_bytes": len(body),
        "sha256": checksum,
    }


def _scan_episode(
    ref: EpisodeRef,
    fmt: LeRobotV21Format,
    info: LeRobotV21Info,
    views: tuple[str, ...],
    source: DatasetSource,
    source_uri: str,
    arms: list[dict[str, Any]],
    detector: ActionTrajectoryQualityOperator,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    index = ref.source_ref.source_order
    errors: list[str] = []
    result: dict[str, Any] = {
        "source_episode": index,
        "frame_count": ref.frame_count,
        "input_errors": errors,
        "arms": {},
    }
    assert ref.source_ref.data_path is not None
    try:
        body, result["source_parquet"] = _read_source(
            source, join_uri(source_uri, ref.source_ref.data_path)
        )
    except StorageNotFoundError:
        errors.append("missing_source_parquet")
        return result

    for view in views:
        path = fmt.episode_video_path(view, index, info=info).relative_to(fmt.root)
        location = source.parse_location(
            join_uri(source_uri, path.as_posix()), role=StorageRole.ARTIFACT
        )
        try:
            if source.stat(location).size_bytes == 0:
                errors.append(f"{view}:empty_video")
        except StorageNotFoundError:
            errors.append(f"{view}:missing_video")

    requested = set(_KEYS)
    for arm in arms:
        for role in _ROLES:
            channel = arm[role]
            requested.add(channel["pose"]["fk"]["joints"]["input"]["column"])
            requested.add(channel["hand"][0]["map"]["input"]["column"])
    try:
        parquet = pq.ParquetFile(pa.BufferReader(body))
        available = parquet.schema_arrow.names
        if any(available.count(name) > 1 for name in requested):
            errors.append("duplicate_source_columns")
            return result
        table = parquet.read(columns=sorted(requested.intersection(available)))
    except (pa.ArrowInvalid, OSError):
        errors.append("unreadable_source_parquet")
        return result

    count = table.num_rows
    if count != ref.frame_count or not count:
        errors.append("frame_count_mismatch")
        return result
    for key, expected in (
        ("episode_index", np.full(count, index)),
        ("frame_index", np.arange(count)),
    ):
        if (
            key not in table.column_names
            or not pa.types.is_integer(table[key].type)
            or not np.array_equal(table[key].to_numpy(), expected)
        ):
            errors.append(f"{key}:mismatch")
    times = None
    if "timestamp" in table.column_names and pa.types.is_floating(table["timestamp"].type):
        candidate = table["timestamp"].to_numpy()
        if np.isfinite(candidate).all() and np.all(np.diff(candidate) > 0):
            times = candidate.astype(float)
    result["timestamp_strictly_increasing"] = times is not None
    for arm in arms:
        result["arms"][arm["side"]] = _scan_arm(ref, arm, table, times, detector)
    return result


def _scan_arm(
    ref: EpisodeRef,
    arm: Mapping[str, Any],
    table: Any,
    times: Any,
    detector: ActionTrajectoryQualityOperator,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow as pa

    errors: list[str] = []
    fields = {}
    for role in _ROLES:
        channel = arm[role]
        hand = channel["hand"][0]["map"]
        specs = (channel["pose"]["fk"]["joints"]["input"], hand["input"])
        for name, spec in zip((role, f"{role}_hand"), specs, strict=True):
            column = spec["column"]
            if column not in table.column_names:
                errors.append(f"{column}:missing")
                continue
            dtype = table[column].type
            if (
                pa.types.is_list(dtype)
                or pa.types.is_fixed_size_list(dtype)
                or pa.types.is_large_list(dtype)
            ):
                dtype = dtype.value_type
            if not (pa.types.is_integer(dtype) or pa.types.is_floating(dtype)):
                errors.append(f"{column}:invalid_shape_or_dtype")
                continue
            start, stop = spec["slice"]
            try:
                array = np.asarray(table[column].to_pylist(), dtype=float)
                if spec["layout"] == "scalar_or_width1" and array.ndim == 1:
                    array = array[:, None]
                if array.ndim != 2 or array.shape[1] < stop:
                    raise ValueError("unexpected width")
                values = array[:, start:stop]
            except (TypeError, ValueError):
                errors.append(f"{column}:invalid_shape_or_dtype")
                continue
            if not np.isfinite(values).all():
                errors.append(f"{column}:nonfinite")
                continue
            if (
                name.endswith("_hand")
                and hand["allowed_input_values"] is not None
                and not np.isin(values[:, hand["indices"][0]], hand["allowed_input_values"]).all()
            ):
                errors.append(f"{column}:outside_allowed_values")
                continue
            fields[name] = values
    result: dict[str, Any] = {"input_errors": errors, "metrics": None}
    if errors:
        return result

    state, action = fields["state"], fields["action"]
    if state.shape != action.shape:
        result["input_errors"].append("joint_pair_width_mismatch")
        return result
    measured = {"action": action, "observation.state": state}
    if times is not None:
        measured["timestamp"] = times
    episode = Episode(ref, fields=measured)
    detector.process_episode(episode)
    report = episode.metadata["operator_results"][detector.name]
    metrics = {
        "state_joint_motion_rad": float(np.max(np.ptp(state, axis=0))),
        "action_joint_motion_rad": float(np.max(np.ptp(action, axis=0))),
        "max_joint_step_rad": max(
            float(np.max(np.abs(np.diff(state, axis=0)), initial=0.0)),
            float(np.max(np.abs(np.diff(action, axis=0)), initial=0.0)),
        ),
        "action_static_frames": len(report["static_frames"]),
        "action_sudden_change_frames": len(report["sudden_change_frames"]),
        "action_extreme_value_frames": len(report["extreme_value_frames"]),
        "action_feedback_trend_score": report["trend_alignment_score"],
        "trajectory_evaluated": report["success"],
    }
    if times is not None:
        longest_hold = 0.0
        for joint in range(state.shape[1]):
            boundaries = np.r_[0, np.flatnonzero(np.diff(state[:, joint])) + 1, len(state)]
            holds = np.flatnonzero(np.diff(boundaries) > 1)
            for hold in holds:
                start, end = boundaries[hold], boundaries[hold + 1]
                if np.ptp(action[start:end, joint]) > 0:
                    longest_hold = max(longest_hold, float(times[end - 1] - times[start]))
        metrics["observation_seconds"] = float(times[-1] - times[0])
        metrics["feedback_hold_with_command_motion_seconds"] = longest_hold
    result["metrics"] = metrics
    return result


def _validate_rules(rules: Mapping[str, Any], audit: Mapping[str, Any]) -> dict[str, Any]:
    lower = {"min_observation_seconds", "min_joint_motion_rad"}
    upper = {"max_feedback_hold_seconds", "max_joint_step_rad"}
    fractions = {"min_action_feedback_trend_score", "max_sudden_change_fraction"}
    allowed = lower | upper | fractions | {"rule_id", "source_uri", "alignment_sha256"}
    value = mapping(rules, "quality rules", keys=allowed)
    if any(value.get(key) != audit[key] for key in ("source_uri", "alignment_sha256")):
        raise ConfigurationError("quality rule source or alignment differs from the audit")
    text(value.get("rule_id"), "quality rule ID")
    for key in sorted(lower | upper | fractions):
        number = finite(value.get(key), key)
        if number < 0 or (key in lower and number == 0) or (key in fractions and number > 1):
            raise ConfigurationError(f"quality rule value out of range: {key}")
        value[key] = number
    return value


def _rule_accepts(metrics: Any, frames: int, rules: Mapping[str, Any]) -> bool:
    return bool(
        metrics
        and metrics["trajectory_evaluated"]
        and metrics.get("observation_seconds", 0) >= rules["min_observation_seconds"]
        and min(metrics["state_joint_motion_rad"], metrics["action_joint_motion_rad"])
        >= rules["min_joint_motion_rad"]
        and metrics["feedback_hold_with_command_motion_seconds"]
        <= rules["max_feedback_hold_seconds"]
        and metrics["max_joint_step_rad"] <= rules["max_joint_step_rad"]
        and metrics["action_feedback_trend_score"] is not None
        and metrics["action_feedback_trend_score"] >= rules["min_action_feedback_trend_score"]
        and metrics["action_sudden_change_frames"] / frames <= rules["max_sudden_change_fraction"]
    )


def build_quality_policy(
    audit: Mapping[str, Any],
    *,
    reviewed: Mapping[str, Any] | None = None,
    rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Keep seed labels and apply explicit review decisions for this exact audit."""
    if audit.get("schema_version") != _SCHEMA:
        raise ConfigurationError("unsupported alignment quality audit schema")
    audit_sha = digest(audit)
    if reviewed is not None and reviewed.get("audit_sha256") != audit_sha:
        raise ConfigurationError("reviewed decisions do not match audit identity")
    checked_rules = _validate_rules(rules, audit) if rules is not None else None
    policy = deepcopy(mapping(audit["seed_policy"], "seed policy"))
    if (
        policy.get("audit_provenance", {}).get("alignment_sha256", audit["alignment_sha256"])
        != audit["alignment_sha256"]
    ):
        raise ConfigurationError("seed quality policy was audited for a different alignment")
    validity = policy["pose_and_command_validity"]
    seed = {row["source_episode"]: row for row in validity["sample_records"]}
    episodes = {row["source_episode"]: row for row in audit["episodes"]}
    if missing := seed.keys() - episodes.keys():
        raise ConfigurationError(f"audit is missing seed episodes: {sorted(missing)}")
    decisions: dict[int, dict[str, Any]] = {}
    for raw in (reviewed or {}).get("sample_records", []):
        index = raw["source_episode"]
        if type(index) is not int or index in decisions or index not in episodes:
            raise ConfigurationError(f"duplicate or unaudited review episode: {index!r}")
        decisions[index] = mapping(raw["arms"], "reviewed arms", keys=set(validity["arm_order"]))
    records = []
    for index, episode in sorted(episodes.items()):
        original = seed.get(index, {})
        if "source_parquet" in original and original["source_parquet"] != episode.get(
            "source_parquet"
        ):
            raise ConfigurationError(f"seed quality source Parquet changed for episode {index}")
        arms = dict(original.get("arms", {}))
        updates = decisions.get(index, {})
        for side, decision in updates.items():
            decision = mapping(decision, "reviewed decision", keys={"valid", "reason"})
            if type(decision.get("valid")) is not bool:
                raise ConfigurationError("reviewed validity must be a boolean")
            text(decision.get("reason"), "reviewed decision reason")
            if side in arms and decision["valid"] != arms[side]["valid"]:
                raise ConfigurationError(f"review conflicts with existing label for {index}/{side}")
            arms.setdefault(side, decision)
        if episode["input_errors"]:
            if arms:
                raise ConfigurationError(
                    f"episode {index} has input errors: {episode['input_errors']}"
                )
            continue
        for side, evidence in episode["arms"].items():
            if evidence["input_errors"]:
                if arms.get(side, {}).get("valid") is True:
                    raise ConfigurationError(f"episode {index}/{side} has input errors")
                arms.setdefault(
                    side, {"valid": False, "reason": ",".join(evidence["input_errors"])}
                )
            elif checked_rules and _rule_accepts(
                evidence["metrics"], episode["frame_count"], checked_rules
            ):
                if original.get("arms", {}).get(side, {}).get("valid") is False:
                    raise ConfigurationError(
                        f"quality rule accepts known-invalid arm {index}/{side}"
                    )
                arms.setdefault(side, {"valid": True, "reason": f"rule:{checked_rules['rule_id']}"})
        if arms.keys() == episode["arms"].keys():
            records.append(
                {
                    **original,
                    "source_episode": index,
                    "arms": arms,
                    "source_parquet": episode["source_parquet"],
                }
            )
    validity["scope"] = "audited_explicit_episode_arm_quality"
    validity["sample_records"] = records
    policy["audit_provenance"] = {
        "audit_sha256": audit_sha,
        "alignment_sha256": audit["alignment_sha256"],
        "source_metadata": audit["source_metadata"],
        "coverage": audit["coverage"],
    }
    if checked_rules is not None:
        policy["audit_provenance"]["rules"] = checked_rules
    return policy


@contextmanager
def _open_configuration(args: argparse.Namespace) -> Iterator[tuple[dict[str, Any], SourceSet]]:
    stores = None
    try:
        if args.deployment:
            profile = load_deployment_profile(args.deployment)
            if profile.storage is None:
                raise ConfigurationError("Deployment must configure source storage")
            resolver = (
                TomlCredentialResolver(args.credentials)
                if args.credentials
                else NodeCredentialResolver(os.environ)
            )
            stores = StorageFactory(create_default_storage_registry(), credentials=resolver).build(
                profile.storage
            )
        params: dict[str, Any] = {"alignment_path": args.alignment_path}
        if stores is not None:
            params["source_stores_factory"] = lambda: stores
        configuration = RobotAlignmentOperator.validate_configuration(
            **RobotAlignmentOperator.prepare_configuration(params)
        )
        if stores is None:
            from urllib.parse import unquote, urlsplit

            location = urlsplit(configuration["source_uri"])
            if location.scheme != "file":
                raise ConfigurationError("OSS alignment quality requires --deployment")
            source = ArtifactStoreDatasetSource(
                PosixArtifactStore(unquote(location.path), scope=StorageScope.NODE_LOCAL),
                owned=True,
            )
            try:
                yield configuration, SourceSet({"dataset": source})
            finally:
                source.close()
        else:
            yield configuration, stores.source_set
    finally:
        if stores is not None:
            stores.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan")
    scan.add_argument("--alignment-path", required=True)
    scan.add_argument("--deployment", type=Path)
    scan.add_argument("--credentials", type=Path)
    scan.add_argument("--episode", type=int, action="append")
    scan.add_argument("--workers", type=int, default=1)
    scan.add_argument("--output", type=Path, required=True)
    policy = commands.add_parser("policy")
    policy.add_argument("--audit", type=Path, required=True)
    policy.add_argument("--reviewed", type=Path)
    policy.add_argument("--rules", type=Path)
    policy.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "scan":
        with _open_configuration(args) as (configuration, sources):
            payload = scan_alignment_quality(
                configuration, sources=sources, episode_indices=args.episode, workers=args.workers
            )
    else:
        audit = json.loads(args.audit.read_bytes())
        reviewed = json.loads(args.reviewed.read_bytes()) if args.reviewed else None
        rules = json.loads(args.rules.read_bytes()) if args.rules else None
        payload = build_quality_policy(audit, reviewed=reviewed, rules=rules)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        candidate = Path(directory) / "output.json"
        candidate.write_bytes(canonical_bytes(payload) + b"\n")
        os.link(candidate, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
