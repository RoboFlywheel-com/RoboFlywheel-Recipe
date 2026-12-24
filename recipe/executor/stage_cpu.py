"""Attempt-local CPU grouping and single-node admission checks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.fusion import ExecutionGroup
from recipe.executor.flow_control import RayDataExecutionProfile


def refine_cpu_groups(
    groups: tuple[ExecutionGroup, ...], profile: RayDataExecutionProfile
) -> tuple[ExecutionGroup, ...]:
    result: list[ExecutionGroup] = []
    for group in groups:
        cpus = [profile.effective_resources(stage).cpus for stage in group.stages]
        cuts = [0, *(i for i in range(1, len(cpus)) if cpus[i] != cpus[i - 1]), len(cpus)]
        if len(cuts) == 2:
            result.append(group)
            continue
        for start, stop in zip(cuts, cuts[1:], strict=False):
            children = group.stages[start:stop]
            addresses = [profile.configuration_stage_name(stage) for stage in children]
            name = addresses[0] if len(children) == 1 else f"fusion[{'+'.join(addresses)}]"
            result.append(
                ExecutionGroup(
                    index=len(result),
                    segment_index=group.segment_index,
                    stage_indexes=group.stage_indexes[start:stop],
                    stages=children,
                    planned_name=name,
                    ancestor_name=group.ancestor_name or group.name,
                )
            )
    if len(result) != len(groups):
        result = [replace(group, index=i) for i, group in enumerate(result)]
    return tuple(result)


def validate_cpu_node_admission(
    *, stage_name: str, requests: Mapping[str, object], nodes: Sequence[Mapping[str, object]]
) -> None:
    cpu = requests.get("num_cpus")
    if (
        isinstance(cpu, bool)
        or not isinstance(cpu, (int, float))
        or cpu <= 0
        or not math.isfinite(cpu * 10000)
        or not math.isclose(cpu * 10000, round(cpu * 10000), abs_tol=1e-8, rel_tol=0)
    ):
        raise ConfigurationError(
            f"Stage {stage_name!r} CPU request {cpu!r} exceeds Ray's 0.0001 resource precision"
        )
    required = {
        resource: _quantity(requests[key])
        for key, resource in (("num_cpus", "CPU"), ("num_gpus", "GPU"), ("memory", "memory"))
        if key in requests
    }
    custom = requests.get("resources", {})
    if isinstance(custom, Mapping):
        required.update({str(k): float(v) for k, v in custom.items()})
    capacities: list[dict[str, float]] = []
    for node in nodes:
        if not node.get("Alive"):
            continue
        raw = node.get("Resources", {})
        if not isinstance(raw, Mapping):
            continue
        capacity = {str(k): float(v) for k, v in raw.items()}
        capacities.append({k: capacity.get(k, 0.0) for k in required})
        if all(capacity.get(k, 0.0) >= v for k, v in required.items()):
            return
    raise ConfigurationError(
        f"Stage {stage_name!r} CPU override cannot fit one alive node; "
        f"request={required}, candidate_capacities={capacities}"
    )


def _quantity(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ConfigurationError("Ray resource request must be a finite non-negative number")
    return float(value)
