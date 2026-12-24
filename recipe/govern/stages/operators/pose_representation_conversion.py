"""Episode pose-representation conversion recorded as governance metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any, cast

from recipe.common.core import Episode
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.govern.stages.operators._dataset_semantics import semantic_groups
from recipe.govern.stages.semantic_mapping import semantic_components

_ROTATION_WIDTH = {"quaternion": 4, "euler": 3, "axis_angle": 3, "matrix": 9}
_REPRESENTATIONS = set(_ROTATION_WIDTH)
_QUATERNION_ORDERS = {"xyzw", "wxyz"}
_EULER_ORDERS = {"xyz", "xzy", "yxz", "yzx", "zxy", "zyx"}


@dataclass(frozen=True, slots=True)
class _Conversion:
    name: str
    field: str
    start: int
    stop: int
    indices: tuple[int, ...]
    source_type: str
    target_type: str
    source_order: str | None
    target_order: str | None
    degrees: bool
    rotation_sources: tuple[tuple[str, int], ...] = ()


@component(name="pose_representation_conversion", kind=ComponentKind.OPERATOR)
class PoseRepresentationConversionOperator(Operator):
    """Convert configured rotation slices without modifying episode fields."""

    @staticmethod
    def validate_configuration(
        *,
        conversions: Sequence[Mapping[str, Any]] | None = None,
        target_type: str | None = None,
        target_order: str | None = None,
        degrees: bool = False,
        skip_missing_semantics: bool = False,
    ) -> tuple[tuple[_Conversion, ...], str | None, str | None]:
        if not isinstance(degrees, bool):
            raise TypeError("degrees must be a boolean")
        if not isinstance(skip_missing_semantics, bool):
            raise TypeError("skip_missing_semantics must be a boolean")
        parsed: tuple[_Conversion, ...]
        semantic_target_type: str | None
        semantic_target_order: str | None
        if conversions is None:
            if target_type is None:
                raise ValueError("target_type is required when conversions are omitted")
            parsed = ()
            semantic_target_type = _representation(target_type, "target_type")
            semantic_target_order = _order(
                semantic_target_type,
                target_order,
                source=False,
            )
        else:
            if target_type is not None or target_order is not None:
                raise ValueError("target_type/target_order cannot be combined with conversions")
            if not isinstance(conversions, Sequence):
                raise TypeError("conversions must be a sequence of mappings")
            parsed = tuple(_parse_conversion(item) for item in conversions)
            if not parsed:
                raise ValueError("conversions must not be empty")
            semantic_target_type = None
            semantic_target_order = None
        names = [item.name for item in parsed]
        if len(names) != len(set(names)):
            raise ValueError("conversion names must be unique")
        return (parsed, semantic_target_type, semantic_target_order)

    def __init__(
        self,
        *,
        conversions: Sequence[Mapping[str, Any]] | None = None,
        target_type: str | None = None,
        target_order: str | None = None,
        degrees: bool = False,
        skip_missing_semantics: bool = False,
    ) -> None:
        (parsed, semantic_target_type, semantic_target_order) = (
            PoseRepresentationConversionOperator.validate_configuration(
                conversions=conversions,
                target_type=target_type,
                target_order=target_order,
                degrees=degrees,
                skip_missing_semantics=skip_missing_semantics,
            )
        )
        super().__init__(
            name="pose_representation_conversion",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.conversions: tuple[_Conversion, ...] = parsed
        self.target_type: str | None = semantic_target_type
        self.target_order: str | None = semantic_target_order
        self.degrees = degrees
        self.skip_missing_semantics = skip_missing_semantics

    def process_episode(self, episode: Episode) -> None:
        conversions: tuple[_Conversion, ...] = self.conversions
        selection_source = "configured_conversions"
        skipped: list[dict[str, str]] = []
        if not conversions:
            if self.target_type is None:  # pragma: no cover - constructor invariant
                raise RuntimeError("semantic conversion target_type is missing")
            conversions, skipped = _semantic_conversions(
                episode,
                target_type=self.target_type,
                target_order=self.target_order,
                degrees=self.degrees,
                skip_missing=self.skip_missing_semantics,
            )
            selection_source = "dataset_semantic_parsing"
        reports = [_convert_episode_field(episode, item) for item in conversions]
        success = bool(reports)
        result = {
            "success": success,
            "selection_source": selection_source,
            "conversions": reports,
            "error_message": "",
        }
        if skipped:
            result["skipped_conversions"] = skipped
        if not success:
            result.update(
                skipped=True,
                reason="rotation_6d_unsupported" if skipped else "no_convertible_ee_pose",
            )
        store_operator_result(
            episode,
            self.name,
            result,
        )
        if success:
            episode.add_tag("pose_conversion_available", stage_name=self.name)
            episode.record_attribute("pose_conversion_count", len(reports), stage_name=self.name)
        episode.record_passed(self.name, f"converted_rotations={len(reports)}")


def _semantic_conversions(
    episode: Episode,
    *,
    target_type: str,
    target_order: str | None,
    degrees: bool,
    skip_missing: bool,
) -> tuple[tuple[_Conversion, ...], list[dict[str, str]]]:
    conversions: list[_Conversion] = []
    skipped_6d: list[dict[str, str]] = []
    for group_index, group in enumerate(semantic_groups(episode, "ee_pose")):
        if group.get("rotation_type") == "rotation_6d":
            skipped_6d.append(
                {
                    "name": f"semantic_{group.get('side', 'unknown')}_{group_index}",
                    "reason": "rotation_6d_unsupported",
                }
            )
            continue
        try:
            source_type = _representation(
                group.get("rotation_type"),
                "ee_pose.rotation_type",
            )
            source_order = _order(
                source_type,
                None if source_type in {"axis_angle", "matrix"} else group.get("rotation_order"),
                source=True,
            )
        except (TypeError, ValueError) as error:
            raise EpisodeDataError(str(error)) from error
        if source_type == target_type:
            continue
        width = _ROTATION_WIDTH[source_type]
        side = group.get("side", "unknown")
        for role in ("action", "observation"):
            components = semantic_components(episode, group, role)
            if not components:
                continue
            if len(components) < width:
                raise EpisodeDataError(
                    f"semantic ee_pose {role} range is too narrow for {source_type}"
                )
            sources = components[-width:]
            field = sources[0][0]
            indices = tuple(index for _, index in sources)
            conversions.append(
                _Conversion(
                    name=f"semantic_{side}_{role}_{group_index}",
                    field=field,
                    start=min(indices),
                    stop=max(indices) + 1,
                    indices=indices,
                    source_type=source_type,
                    target_type=target_type,
                    source_order=source_order,
                    target_order=target_order,
                    degrees=degrees,
                    rotation_sources=sources,
                )
            )
    if not conversions and not skipped_6d and not skip_missing:
        raise EpisodeDataError("dataset semantics contain no convertible ee_pose ranges")
    return tuple(conversions), skipped_6d


def _parse_conversion(raw: Mapping[str, Any]) -> _Conversion:
    if not isinstance(raw, Mapping):
        raise TypeError("each conversion must be a mapping")
    name = _non_empty_string(raw.get("name"), "conversion.name")
    field = _non_empty_string(raw.get("field"), "conversion.field")
    rotation_slice = raw.get("rotation_slice")
    if (
        not isinstance(rotation_slice, Sequence)
        or isinstance(rotation_slice, (str, bytes))
        or len(rotation_slice) != 2
        or any(not isinstance(value, int) or isinstance(value, bool) for value in rotation_slice)
    ):
        raise ValueError("conversion.rotation_slice must be [start, stop]")
    start, stop = cast(tuple[int, int], tuple(rotation_slice))
    if start < 0 or stop <= start:
        raise ValueError("conversion.rotation_slice must be a positive half-open range")

    source_type = _representation(raw.get("source_type"), "conversion.source_type")
    target_type = _representation(raw.get("target_type"), "conversion.target_type")
    if source_type == target_type:
        raise ValueError("conversion source_type and target_type must differ")
    expected_width = _ROTATION_WIDTH[source_type]
    if stop - start != expected_width:
        raise ValueError(
            f"conversion.rotation_slice width must be {expected_width} for {source_type}"
        )
    source_order = _order(source_type, raw.get("source_order"), source=True)
    target_order = _order(target_type, raw.get("target_order"), source=False)
    degrees = raw.get("degrees", False)
    if not isinstance(degrees, bool):
        raise TypeError("conversion.degrees must be a boolean")
    return _Conversion(
        name=name,
        field=field,
        start=start,
        stop=stop,
        indices=tuple(range(start, stop)),
        source_type=source_type,
        target_type=target_type,
        source_order=source_order,
        target_order=target_order,
        degrees=degrees,
    )


def _convert_episode_field(episode: Episode, conversion: _Conversion) -> dict[str, Any]:
    try:
        np = import_module("numpy")
        rotation_module = import_module("scipy.spatial.transform")
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "pose_representation_conversion requires the 'lerobot' extra"
        ) from error

    try:
        sources = conversion.rotation_sources or tuple(
            (conversion.field, index) for index in conversion.indices
        )
        matrices = {}
        for field, index in sources:
            if field not in matrices:
                matrices[field] = np.asarray(episode.fields[field], dtype=np.float64)
                if matrices[field].ndim >= 1:
                    matrices[field] = matrices[field].reshape(matrices[field].shape[0], -1)
            matrix = matrices[field]
            if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] <= index:
                raise ValueError("field is not a non-empty rectangular frame matrix")
            if not np.isfinite(matrix).all():
                raise ValueError("field contains non-finite values")
        if len({matrix.shape[0] for matrix in matrices.values()}) != 1:
            raise ValueError("source fields have mismatched frame counts")
        rotations = np.column_stack([matrices[field][:, index] for field, index in sources])
        rotation = _load_rotation(rotation_module.Rotation, rotations, conversion, np)
        converted = _dump_rotation(rotation, conversion, np)
    except (KeyError, TypeError, ValueError) as error:
        raise EpisodeDataError(
            f"cannot convert {conversion.name!r} from field {conversion.field!r}: {error}"
        ) from error

    report: dict[str, Any] = {
        "name": conversion.name,
        "field": conversion.field,
        "rotation_slice": [conversion.start, conversion.stop],
        "rotation_indices": list(conversion.indices),
        "source_type": conversion.source_type,
        "source_order": conversion.source_order,
        "target_type": conversion.target_type,
        "target_order": conversion.target_order,
        "degrees": conversion.degrees,
        "frame_count": int(matrix.shape[0]),
        "converted_rotations": converted.tolist(),
    }
    if conversion.rotation_sources:
        report["rotation_sources"] = [
            {"field": field, "index": index} for field, index in conversion.rotation_sources
        ]
    return report


def _load_rotation(
    rotation_class: Any,
    values: Any,
    conversion: _Conversion,
    np: Any,
) -> Any:
    if conversion.source_type == "quaternion":
        quaternions = values
        if conversion.source_order == "wxyz":
            quaternions = values[:, [1, 2, 3, 0]]
        return rotation_class.from_quat(quaternions)
    if conversion.source_type == "euler":
        return rotation_class.from_euler(
            conversion.source_order,
            values,
            degrees=conversion.degrees,
        )
    if conversion.source_type == "matrix":
        return rotation_class.from_matrix(values.reshape(-1, 3, 3))
    return rotation_class.from_rotvec(np.asarray(values))


def _dump_rotation(rotation: Any, conversion: _Conversion, np: Any) -> Any:
    if conversion.target_type == "quaternion":
        values = rotation.as_quat()
        return values[:, [3, 0, 1, 2]] if conversion.target_order == "wxyz" else values
    if conversion.target_type == "euler":
        return rotation.as_euler(conversion.target_order, degrees=conversion.degrees)
    if conversion.target_type == "matrix":
        return rotation.as_matrix()
    return np.asarray(rotation.as_rotvec())


def _representation(value: object, name: str) -> str:
    normalized = _non_empty_string(value, name).lower()
    if normalized not in _REPRESENTATIONS:
        raise ValueError(f"{name} must be one of: {', '.join(sorted(_REPRESENTATIONS))}")
    return normalized


def _order(representation: str, value: object, *, source: bool) -> str | None:
    label = "source_order" if source else "target_order"
    if representation in {"axis_angle", "matrix"}:
        if value is not None:
            raise ValueError(f"{representation} does not accept {label}")
        return None
    default = "xyzw" if representation == "quaternion" else "xyz"
    normalized = default if value is None else _non_empty_string(value, label).lower()
    allowed = _QUATERNION_ORDERS if representation == "quaternion" else _EULER_ORDERS
    if normalized not in allowed:
        raise ValueError(f"invalid {label} {normalized!r} for {representation}")
    return normalized


def _non_empty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()
