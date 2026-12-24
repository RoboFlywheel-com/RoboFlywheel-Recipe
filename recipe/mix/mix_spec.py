"""Backend-independent Mix declarations."""

from __future__ import annotations

import math
from collections.abc import Mapping, Set
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from recipe.common.core.contracts import digest
from recipe.common.core.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class MixSource:
    use: str
    weight: float
    where: dict[str, object] | None = None
    frac: float = 1.0
    seed: int = 0

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"use": self.use, "weight": self.weight}
        if self.where is not None:
            result["where"] = self.where
        if self.frac != 1.0:
            result["frac"] = self.frac
        if self.seed != 0:
            result["seed"] = self.seed
        return result


@dataclass(frozen=True, slots=True)
class MixSpec:
    sources: tuple[MixSource, ...]

    @classmethod
    def from_dict(cls, raw_spec: object, *, mix_name: str, govern_names: Set[str]) -> MixSpec:
        """Parse one Mix and bind its source names to the Recipe's Govern modules."""
        from recipe.mix.manifest import TrainingManifestError, parse_predicate

        if not isinstance(raw_spec, Mapping) or set(raw_spec) != {"sources"}:
            raise ConfigurationError(f"mixes.{mix_name} requires only sources")
        raw_sources = raw_spec["sources"]
        if not isinstance(raw_sources, list) or not raw_sources:
            raise ConfigurationError(f"mixes.{mix_name}.sources must be a non-empty list")
        sources: list[MixSource] = []
        seen: set[str] = set()
        for index, item in enumerate(raw_sources):
            if not isinstance(item, Mapping) or set(item) - {
                "use",
                "weight",
                "where",
                "frac",
                "seed",
            }:
                raise ConfigurationError(f"mixes.{mix_name}.sources[{index}] is invalid")
            use = item.get("use")
            weight = item.get("weight", 1)
            if not isinstance(use, str) or use not in govern_names or use in seen:
                raise ConfigurationError(
                    f"mixes.{mix_name} has unknown or duplicate Govern source: {use!r}; "
                    "use a registered Govern name in this Execution; upstream is not "
                    "executed implicitly"
                )
            weight_value: float | None = None
            if isinstance(weight, (int, float)) and not isinstance(weight, bool):
                try:
                    weight_value = float(weight)
                except OverflowError:
                    weight_value = None
            if weight_value is None or not math.isfinite(weight_value) or weight_value < 0:
                raise ConfigurationError(
                    f"mixes.{mix_name}.sources[{index}].weight must be finite and non-negative"
                )
            where = item.get("where")
            if where is not None:
                try:
                    where = parse_predicate(where, path=f"mixes.{mix_name}.sources[{index}].where")
                except TrainingManifestError as error:
                    raise ConfigurationError(str(error)) from error
            seen.add(use)
            frac = item.get("frac", 1.0)
            seed = item.get("seed", 0)
            if type(frac) not in (int, float) or not 0 <= frac <= 1 or type(seed) is not int:
                raise ConfigurationError("frac must be finite in [0,1] and seed an integer")
            sources.append(MixSource(use, weight_value, where, float(frac), seed))
        if not any(source.weight > 0 for source in sources):
            raise ConfigurationError(f"mixes.{mix_name} weights cannot all be zero")
        return cls(tuple(sources))

    def to_dict(self) -> dict[str, object]:
        return {"sources": [source.to_dict() for source in self.sources]}

    def normalized_weights(self) -> tuple[str, ...]:
        values = tuple(Decimal(str(source.weight)) for source in self.sources)
        total = sum(values)
        return tuple(str((value / total).normalize()) for value in values)

    def compiler_spec(self) -> dict[str, Any]:
        return {
            "sources": [
                {
                    **source.to_dict(),
                    "frac": source.frac,
                    "seed": source.seed,
                    "normalized_weight": weight,
                }
                for source, weight in zip(self.sources, self.normalized_weights(), strict=True)
            ]
        }

    def compute_identity(self, address: str, receipt_digests: Mapping[str, str]) -> str:
        return compute_mix_identity(
            address,
            self.compiler_spec(),
            {source.use: receipt_digests[f"govern.{source.use}"] for source in self.sources},
        )


def compute_mix_identity(name: str, spec: Mapping[str, Any], inputs: Mapping[str, str]) -> str:
    """Use the existing Mix content identity for publication and dependency checks."""
    return digest({"schema": "mix-v1", "name": name, "spec": spec, "inputs": inputs})
