"""Static execution addresses and resources, without constructing components."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentKind, ComponentRegistry
from recipe.common.core.stage import StageDescription
from recipe.executor.flow_control import RayDataExecutionProfile
from recipe.govern.spec import (
    ComponentSpec,
    ConvergeSpec,
    GovernSpec,
    _reader_constructor_parameters,
    _reader_dataset_stage_specs,
)

_INDEXED = re.compile(
    r"^(govern\.[^/]+/(?:pipeline|aggregate|reader\.dataset_pipeline))\.\d+\.(.+)$"
)


def build_stage_inventory(
    leaves: tuple[tuple[str, GovernSpec], ...],
    registry: ComponentRegistry,
    *,
    selected_govern: frozenset[str] = frozenset(),
    registered_govern: Mapping[str, GovernSpec] | None = None,
) -> dict[str, StageDescription]:
    inventory: dict[str, StageDescription] = {}

    def parameters_for(spec: ComponentSpec, kind: ComponentKind) -> Mapping[str, Any]:
        parameters = (
            _reader_constructor_parameters(spec.parameters)
            if kind is ComponentKind.READER
            else spec.parameters
        )
        # Historical declarations may contain parameters now owned by Deployment.
        injected = registry.resolve(spec.type, kind=kind).injected_parameters
        return {key: value for key, value in parameters.items() if key not in injected}

    def describe(
        spec: ComponentSpec,
        kind: ComponentKind,
        name: str,
        dataset_stages: tuple[StageDescription, ...] = (),
    ) -> tuple[StageDescription, ...]:
        registration = registry.resolve(spec.type, kind=kind)
        description = registration.stage_description
        if description is None:
            raise ConfigurationError(f"component {spec.type!r} must declare a Stage description")
        entries = description(
            name=name,
            parameters=registration.bind_parameters(parameters_for(spec, kind)),
            dataset_stages=dataset_stages,
        )
        if not entries or any(not isinstance(entry, StageDescription) for entry in entries):
            raise ConfigurationError(f"component {spec.type!r} has an invalid Stage description")
        return entries

    for name, leaf in leaves:
        if (
            name in selected_govern
            or registered_govern is None
            or registered_govern.get(name) != leaf
        ):
            leaf.validate_registry(registry, require_runtime_bindings=name in selected_govern)
        dataset_stages = tuple(
            entry
            for index, spec in enumerate(_reader_dataset_stage_specs(leaf.reader.parameters))
            for entry in describe(
                spec,
                ComponentKind.STAGE,
                f"govern.{name}/reader.dataset_pipeline.{index}.{spec.type}",
            )
        )
        entries = list(
            describe(leaf.reader, ComponentKind.READER, leaf.reader.type, dataset_stages)
        )
        has_dataset_outputs = False
        for index, spec in enumerate(leaf.pipeline):
            if isinstance(spec, ConvergeSpec):
                continue
            entries.extend(
                describe(
                    spec, ComponentKind.OPERATOR, f"govern.{name}/pipeline.{index}.{spec.type}"
                )
            )
            has_dataset_outputs |= bool(
                registry.resolve_dataset_outputs(
                    spec.type, parameters_for(spec, ComponentKind.OPERATOR)
                )
            )
        if has_dataset_outputs:
            from recipe.govern.stages.datasets.publication import EpisodeDatasetSink

            entries.extend(
                EpisodeDatasetSink.describe(name=f"govern.{name}/dataset_sink", parameters={})
            )
        entries.extend(describe(leaf.writer, ComponentKind.WRITER, leaf.writer.type))
        for index, spec in enumerate(leaf.aggregate):
            entries.extend(
                describe(
                    spec, ComponentKind.AGGREGATE, f"govern.{name}/aggregate.{index}.{spec.type}"
                )
            )
        if any(isinstance(spec, ConvergeSpec) for spec in leaf.pipeline):
            from recipe.govern.stages.readers.ref_source import (
                Pass2ReadAndSeedStage,
                Pass2RefSource,
            )

            entries.extend(
                StageDescription(
                    cls.CONFIGURATION_STAGE_NAME, cls.CONFIGURATION_RESOURCES, (False, False)
                )
                for cls in (Pass2RefSource, Pass2ReadAndSeedStage)
            )
        for entry in entries:
            address = (
                entry.name
                if entry.name.startswith(f"govern.{name}/")
                else f"govern.{name}/{entry.name}"
            )
            if address in inventory:
                raise ConfigurationError(f"duplicate execution Stage address: {address}")
            inventory[address] = entry
    return inventory


def resolve_stage_selectors(
    inventory: Mapping[str, StageDescription], overrides: Mapping[str, Any]
) -> dict[str, str]:
    aliases: dict[str, list[str]] = {}
    for address in inventory:
        match = _INDEXED.fullmatch(address)
        if match:
            aliases.setdefault(f"{match[1]}.{match[2]}", []).append(address)
    resolved: dict[str, str] = {}
    owners: dict[str, str] = {}
    for selector in overrides:
        candidates = [selector] if selector in inventory else sorted(aliases.get(selector, ()))
        if not candidates:
            raise ConfigurationError(
                f"execution.ray_data.stage_overrides has unknown Stage addresses: {selector}"
            )
        if len(candidates) != 1:
            raise ConfigurationError(
                f"ambiguous Stage selector {selector!r}; use one of: {', '.join(candidates)}"
            )
        address = candidates[0]
        if address in owners:
            raise ConfigurationError(
                f"duplicate Stage override for {address!r}: {owners[address]!r}, {selector!r}"
            )
        owners[address] = selector
        resolved[selector] = address
    return resolved


def bind_stage_profile(
    inventory: Mapping[str, StageDescription], profile: RayDataExecutionProfile
) -> RayDataExecutionProfile:
    selectors = resolve_stage_selectors(inventory, profile.stage_overrides)
    # A Govern call owns one module. The same raw Reader/Writer name may occur
    # across modules; bootstrap supplies the filtered binding to each Executor.
    resolved = replace(
        profile,
        stage_overrides={
            address: profile.stage_overrides[selector] for selector, address in selectors.items()
        },
        stage_selector_bindings=selectors,
        validated_module_addresses=frozenset(inventory),
    )
    for address, entry in inventory.items():
        local = replace(resolved, stage_address_bindings={entry.name: address})
        local.validate_stage_overrides((entry,))
    return resolved
