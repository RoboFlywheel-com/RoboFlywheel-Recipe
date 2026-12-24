"""Optional statistics of exactly the values delivered in the Dataset."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from recipe.common.core import Episode
from recipe.common.core.contracts import digest, mapping
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.statistics import compute_statistics
from recipe.govern.contracts import components


def parse_statistics_fields(raw: object) -> dict[str, Any]:
    fields = mapping(raw, "statistics.fields")
    if not fields:
        raise ConfigurationError("statistics.fields cannot be empty")
    return {
        key: {"components": components(mapping(value, key, keys={"components"}).get("components"))}
        for key, value in fields.items()
    }


@component(name="field_statistics", kind=ComponentKind.OPERATOR)
class FieldStatisticsOperator(Operator):
    @staticmethod
    def validate_configuration(
        *, fields: Mapping[str, Any] | None = None, dataset_fields: Mapping[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if (fields is None) == (dataset_fields is None):
            raise ConfigurationError("field_statistics requires either fields or dataset_fields")
        parsed_fields = {} if fields is None else parse_statistics_fields(fields)
        parsed_dataset_fields = (
            {}
            if dataset_fields is None
            else {
                uri: parse_statistics_fields(value)
                for uri, value in mapping(dataset_fields, "dataset_fields").items()
            }
        )
        if dataset_fields is not None and not parsed_dataset_fields:
            raise ConfigurationError("dataset_fields cannot be empty")
        return (parsed_fields, parsed_dataset_fields)

    def __init__(
        self,
        *,
        fields: Mapping[str, Any] | None = None,
        dataset_fields: Mapping[str, Any] | None = None,
    ) -> None:
        (self.fields, self.dataset_fields) = FieldStatisticsOperator.validate_configuration(
            fields=fields, dataset_fields=dataset_fields
        )
        super().__init__(
            name="field_statistics", properties=OperatorProperties(True, True, False, True)
        )

    def process_episode(self, episode: Episode) -> None:
        converted = {}
        for result in episode.metadata.get("operator_results", {}).values():
            converted.update(result.get("field_semantics", {}))
        reports = {}
        fields = self.dataset_fields.get(episode.source_ref.dataset_uri, self.fields)
        for key, spec in fields.items():
            semantic = converted.get(
                key, {**spec, "transform_digest": digest({"source_field": key, **spec})}
            )
            if semantic["components"] != spec["components"]:
                raise EpisodeDataError(f"statistics component semantics differ for {key}")
            try:
                values = episode.fields[key]
                if len(values) != episode.ref.frame_count:
                    raise EpisodeDataError(f"statistics frame count differs for {key}")
                stats = compute_statistics(values, len(spec["components"]))
            except KeyError as error:
                raise EpisodeDataError(f"statistics field is missing: {key}") from error
            reports[key] = {**stats, **spec, "transform_digest": semantic["transform_digest"]}
        store_operator_result(episode, self.name, {"fields": reports})
