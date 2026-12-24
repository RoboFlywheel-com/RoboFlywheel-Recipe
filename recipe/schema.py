"""Full Recipe loading and execution for selected Govern modules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentRegistry
from recipe.execution_identity import validate_execution_name
from recipe.executor.flow_control import RayDataExecutionProfile
from recipe.govern.spec import GovernSpec
from recipe.mix.mix_spec import MixSource as MixSource
from recipe.mix.mix_spec import MixSpec
from recipe.training.sample_config import TrainingSampleSpec

_TOP_LEVEL = frozenset({"recipe", "govern", "mixes", "training"})
_GOVERN_FIELDS = frozenset(
    {
        "reader",
        "pipeline",
        "writer",
        "aggregate",
        "failure_policy",
        "materialization",
        "statistics",
        "video_downsample",
    }
)


@dataclass(frozen=True, slots=True)
class Recipe:
    """A Recipe 1.0 document with validated Govern, Mix and Training modules."""

    name: str
    govern: tuple[tuple[str, GovernSpec], ...]
    mixes: tuple[tuple[str, MixSpec], ...] = ()
    training: tuple[tuple[str, TrainingSampleSpec], ...] = ()
    submitted_modules: frozenset[str] | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, context: Recipe | None = None) -> Recipe:
        if not isinstance(raw, Mapping):
            raise ConfigurationError("full Recipe document must be a mapping")
        if context is not None:
            metadata = raw.get("recipe")
            if not isinstance(metadata, Mapping) or metadata.get("name") != context.name:
                raise ConfigurationError(
                    f"recipe.name differs from this Execution; keep {context.name!r} to append "
                    "modules, or choose a new execution_id for a different Recipe"
                )
            merged = context.to_dict()
            submitted: set[str] = set()
            for section, kind in (("govern", "govern"), ("mixes", "mix"), ("training", "training")):
                values = raw.get(section, {})
                if not isinstance(values, Mapping):
                    raise ConfigurationError(f"{section} must be a mapping")
                submitted.update(f"{kind}.{name}" for name in values)
                merged[section] = {**merged.get(section, {}), **values}
            merged.update({key: value for key, value in raw.items() if key not in merged})
            merged["recipe"] = metadata
            if not submitted:
                raise ConfigurationError("Recipe must submit at least one Govern, Mix or Training")
            return replace(cls.from_dict(merged), submitted_modules=frozenset(submitted))
        unknown = sorted(set(raw) - _TOP_LEVEL)
        if unknown:
            raise ConfigurationError(f"full Recipe has unknown fields: {', '.join(unknown)}")
        metadata = raw.get("recipe")
        if not isinstance(metadata, Mapping):
            raise ConfigurationError("recipe must be a mapping")
        unknown_metadata = sorted(set(metadata) - {"name", "schema_version"})
        if unknown_metadata:
            raise ConfigurationError(f"recipe has unknown fields: {', '.join(unknown_metadata)}")
        if metadata.get("schema_version") != "1.0":
            raise ConfigurationError("full Recipe schema_version must be '1.0'")
        name = metadata.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError("recipe.name must be a non-empty string")
        govern = raw.get("govern")
        if not isinstance(govern, Mapping) or not govern:
            raise ConfigurationError(
                "govern must be a non-empty mapping; a Mix/Training-only Recipe requires an "
                "explicit execution_id with registered upstream modules in this run_root"
            )
        from recipe.common.core.contracts import mapping
        from recipe.govern.stages.operators.field_statistics import parse_statistics_fields

        leaves: list[tuple[str, GovernSpec]] = []
        for raw_govern_name, raw_leaf in govern.items():
            govern_name = validate_execution_name(raw_govern_name, field="govern name")
            if not isinstance(raw_leaf, Mapping):
                raise ConfigurationError(f"govern.{govern_name} must be a mapping")
            unknown_leaf = sorted(set(raw_leaf) - _GOVERN_FIELDS)
            if unknown_leaf:
                raise ConfigurationError(
                    f"govern.{govern_name} has unknown fields: {', '.join(unknown_leaf)}"
                )
            leaf_raw = dict(raw_leaf)
            statistics = leaf_raw.pop("statistics", None)
            if statistics is not None:
                fields = parse_statistics_fields(
                    mapping(statistics, "statistics", keys={"fields"}).get("fields")
                )
                if any("field_statistics" in stage for stage in leaf_raw.get("pipeline", [])):
                    raise ConfigurationError(
                        "statistics cannot duplicate pipeline field_statistics"
                    )
                leaf_raw["pipeline"] = [
                    *leaf_raw.get("pipeline", []),
                    {"field_statistics": {"fields": fields}},
                ]
            leaf = GovernSpec.from_dict(
                {
                    "name": f"{name}.{govern_name}",
                    **leaf_raw,
                }
            )
            leaves.append((govern_name, replace(leaf, module_address=f"govern.{govern_name}")))
        mixes_raw = raw.get("mixes", {})
        if not isinstance(mixes_raw, Mapping):
            raise ConfigurationError("mixes must be a mapping")
        mixes: list[tuple[str, MixSpec]] = []
        govern_names = {item[0] for item in leaves}
        for raw_name, raw_spec in mixes_raw.items():
            mix_name = validate_execution_name(raw_name, field="mix name")
            mixes.append(
                (
                    mix_name,
                    MixSpec.from_dict(raw_spec, mix_name=mix_name, govern_names=govern_names),
                )
            )
        training = []
        for sample_name, value in mapping(raw.get("training", {}), "training").items():
            validate_execution_name(sample_name, field="sample name")
            sample = TrainingSampleSpec.from_dict(value)
            mix = dict(mixes).get(sample.use)
            if mix is None:
                raise ConfigurationError(
                    f"training.{sample_name} references unknown Mix: {sample.use}; use a "
                    "registered Mix name in this Execution; upstream is not executed implicitly"
                )
            if set(sample.bindings) != {source.use for source in mix.sources}:
                raise ConfigurationError(
                    f"training.{sample_name} bindings must match the Mix sources exactly; "
                    "check use and bindings; changing a registered Training requires a new "
                    "training name"
                )
            training.append((sample_name, sample))
        return cls(
            name=name,
            govern=tuple(sorted(leaves)),
            mixes=tuple(sorted(mixes)),
            training=tuple(sorted(training)),
        )

    def to_dict(self) -> dict[str, Any]:
        result = {
            "recipe": {"name": self.name, "schema_version": "1.0"},
            "govern": {
                name: {key: value for key, value in leaf.to_dict().items() if key != "name"}
                for name, leaf in self.govern
            },
        }
        if self.mixes:
            result["mixes"] = {name: spec.to_dict() for name, spec in self.mixes}
        if self.training:
            result["training"] = {name: spec.to_dict() for name, spec in self.training}
        return result

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_dict())

    def select(self, modules: Sequence[str] | None) -> tuple[tuple[str, GovernSpec], ...]:
        if modules is None or list(modules) == ["govern"]:
            selected_govern = tuple(
                item for item in self.govern if self._submitted(f"govern.{item[0]}")
            )
            if modules is not None and not selected_govern:
                raise ConfigurationError(
                    "This document submits no Govern; select govern.<name> explicitly to "
                    "resume a registered Govern"
                )
            return selected_govern
        known = {f"govern.{name}" for name, _ in self.govern}
        selected = set(modules)
        if not selected or len(selected) != len(modules):
            raise ConfigurationError("modules must contain unique Govern addresses")
        mix_addresses = {f"mix.{name}" for name, _ in self.mixes}
        sample_addresses = {f"training.{name}" for name, _ in self.training}
        unknown = sorted(selected - known - mix_addresses - sample_addresses - {"mix", "training"})
        if unknown:
            raise ConfigurationError(
                f"unknown or unsupported module selector: {', '.join(unknown)}"
            )
        if "mix" in selected and selected & mix_addresses:
            raise ConfigurationError("mix and specific mix selectors cannot be combined")
        if "mix" in selected and not self.select_mixes(["mix"]):
            raise ConfigurationError(
                "Recipe defines no Mix modules in this document; select mix.<name> "
                "explicitly to resume a registered Mix"
            )
        if "training" in selected and (
            not self.select_training(["training"]) or selected & sample_addresses
        ):
            raise ConfigurationError(
                "sample selector requires Samples and cannot repeat specific selectors"
            )
        # Explicit Mix reads committed Govern Receipts; it does not select Govern execution.
        return tuple(item for item in self.govern if f"govern.{item[0]}" in selected)

    def select_mixes(self, modules: Sequence[str] | None) -> tuple[tuple[str, MixSpec], ...]:
        if modules is None or "mix" in modules:
            return tuple(item for item in self.mixes if self._submitted(f"mix.{item[0]}"))
        selected = set(modules)
        return tuple(item for item in self.mixes if f"mix.{item[0]}" in selected)

    def select_training(
        self, modules: Sequence[str] | None
    ) -> tuple[tuple[str, TrainingSampleSpec], ...]:
        if modules is None or "training" in modules:
            return tuple(item for item in self.training if self._submitted(f"training.{item[0]}"))
        return tuple(item for item in self.training if f"training.{item[0]}" in modules)

    def _submitted(self, address: str) -> bool:
        return self.submitted_modules is None or address in self.submitted_modules

    def stage_addresses(self, registry: ComponentRegistry) -> frozenset[str]:
        from recipe.govern.stage_inventory import build_stage_inventory

        return frozenset(build_stage_inventory(self.govern, registry))

    def resolve_stage_profile(
        self, registry: ComponentRegistry, profile: RayDataExecutionProfile
    ) -> RayDataExecutionProfile:
        from recipe.govern.stage_inventory import bind_stage_profile, build_stage_inventory

        return bind_stage_profile(build_stage_inventory(self.govern, registry), profile)

    def validate_stage_overrides(
        self,
        registry: ComponentRegistry,
        overrides: Mapping[str, object],
        profile: RayDataExecutionProfile | None = None,
    ) -> None:
        from recipe.govern.stage_inventory import build_stage_inventory, resolve_stage_selectors

        inventory = build_stage_inventory(self.govern, registry)
        resolve_stage_selectors(inventory, overrides)
        if profile is not None:
            from recipe.govern.stage_inventory import bind_stage_profile

            bind_stage_profile(inventory, profile)
