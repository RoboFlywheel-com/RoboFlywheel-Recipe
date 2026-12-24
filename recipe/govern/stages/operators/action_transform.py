"""Explicit configuration-bound field selection, affine and rotation conversion."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from recipe.common.core import DatasetOutputDescriptor, DatasetOutputKind, DatasetWriteMode, Episode
from recipe.common.core.contracts import digest, mapping, sequence, text
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.fields import EpisodeFields
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.govern.contracts import components, vector
from recipe.govern.stages.operators.pose_representation_conversion import (
    _convert_episode_field,
    _parse_conversion,
)


def parse_fields(raw: object) -> dict[str, Any]:
    fields = mapping(raw, "action_transform.fields", keys={"action", "state"})
    if not fields:
        raise ConfigurationError("action_transform requires action or state")
    result = {}
    for role, value in fields.items():
        spec = mapping(value, role, keys={"inputs", "components"})
        semantic = components(spec.get("components"))
        inputs, width = [], 0
        for raw_input in sequence(spec.get("inputs"), f"{role}.inputs"):
            part = mapping(
                raw_input, "input", keys={"field", "indices", "scale", "offset", "rotation"}
            )
            part["field"] = text(part.get("field"), "input.field")
            indices = sequence(part.get("indices"), "input.indices")
            if any(type(x) is not int or x < 0 for x in indices) or len(set(indices)) != len(
                indices
            ):
                raise ConfigurationError("input.indices must contain unique nonnegative integers")
            part["indices"] = indices
            n = len(indices)
            if "rotation" in part:
                rotation = mapping(
                    part["rotation"],
                    "rotation",
                    keys={"source_type", "target_type", "source_order", "target_order", "degrees"},
                )
                _parse_conversion(
                    {"name": role, "field": part["field"], "rotation_slice": [0, n], **rotation}
                )
                part["rotation"] = rotation
                n = 4 if rotation["target_type"] == "quaternion" else 3
            part["scale"] = vector(part.get("scale", [1.0] * n), n, "scale")
            part["offset"] = vector(part.get("offset", [0.0] * n), n, "offset")
            inputs.append(part)
            width += n
        if width != len(semantic):
            raise ConfigurationError(f"{role}: inferred width {width} differs from components")
        result[role] = {"inputs": inputs, "components": semantic}
    return result


def resolve_outputs(parameters: Mapping[str, Any]) -> tuple[DatasetOutputDescriptor, ...]:
    fields = parse_fields(parameters.get("fields"))
    return tuple(
        DatasetOutputDescriptor(
            key=f"roboflywheel.{role}",
            schema={
                "dtype": "float64",
                "shape": [len(spec["components"])],
                "names": [x["name"] for x in spec["components"]],
            },
            kind=DatasetOutputKind.NON_MEDIA,
            write_mode=DatasetWriteMode.ADD,
        )
        for role, spec in sorted(fields.items())
    )


@component(
    name="action_transform", kind=ComponentKind.OPERATOR, dataset_output_resolver=resolve_outputs
)
class ActionTransformOperator(Operator):
    MATERIALIZE_FILTERED = True

    @staticmethod
    def describe_field_semantics(parameters: Mapping[str, Any]) -> dict[str, Any]:
        parsed = parse_fields(parameters.get("fields"))
        return {
            f"roboflywheel.{role}": {
                "components": item["components"],
                "transform_digest": digest(parsed),
                "inputs": item["inputs"],
            }
            for role, item in parsed.items()
        }

    @staticmethod
    def validate_configuration(*, fields: Mapping[str, Any]) -> dict[str, Any]:
        return parse_fields(fields)

    def __init__(self, *, fields: Mapping[str, Any]) -> None:
        self.fields = ActionTransformOperator.validate_configuration(fields=fields)
        self.transform_digest = digest(self.fields)
        super().__init__(
            name="action_transform", properties=OperatorProperties(True, True, False, True)
        )

    def process_episode(self, episode: Episode) -> None:
        from dataclasses import replace

        import numpy as np

        semantics = {}
        for role, spec in self.fields.items():
            outputs = []
            for index, part in enumerate(spec["inputs"]):
                try:
                    array = np.asarray(episode.fields[part["field"]], dtype=np.float64)
                    if array.ndim == 1 and part["indices"] == [0]:
                        array = array[:, None]
                    if array.ndim != 2 or array.shape[0] != episode.ref.frame_count:
                        raise ValueError("source must have one vector per real frame")
                    selected = array[:, part["indices"]]
                    if "rotation" in part:
                        conversion = _parse_conversion(
                            {
                                "name": f"{role}_{index}",
                                "field": part["field"],
                                "rotation_slice": [0, len(part["indices"])],
                                **part["rotation"],
                            }
                        )
                        conversion = replace(conversion, indices=tuple(part["indices"]))
                        selected = np.asarray(
                            _convert_episode_field(episode, conversion)["converted_rotations"]
                        )
                    selected = selected * part["scale"] + part["offset"]
                    if not np.isfinite(selected).all():
                        raise ValueError("conversion produced nonfinite values")
                    outputs.append(selected)
                except (KeyError, IndexError, TypeError, ValueError) as error:
                    raise EpisodeDataError(f"{role} input {index}: {error}") from error
            key = f"roboflywheel.{role}"
            values = np.concatenate(outputs, axis=1).tolist()
            episode.set_dataset_output(key, stage_name=self.name, value=values)
            episode.fields[key] = values
            semantics[key] = {
                "components": spec["components"],
                "transform_digest": self.transform_digest,
                "inputs": spec["inputs"],
            }
        if isinstance(episode.fields, EpisodeFields):
            episode.fields.promote()
        store_operator_result(
            episode, self.name, {"fields": semantics, "field_semantics": semantics}
        )
