"""Linux cgroup v2 resource provider."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from recipe.common.observability.resources.models import (
    ResourceObservation,
    ResourceObservationSample,
    ResourceScope,
    observation,
)


class CgroupV2ResourceProvider:
    name = "cgroup_v2"

    def __init__(
        self,
        root: Path = Path("/sys/fs/cgroup"),
        *,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self._root = root
        self._clock = clock or _utc_now

    def sample(self) -> ResourceObservationSample:
        observed_at = self._clock()
        values: list[ResourceObservation] = []
        for filename, metric in (
            ("memory.current", "cgroup.memory.current_bytes"),
            ("memory.peak", "cgroup.memory.peak_bytes"),
            ("memory.max", "cgroup.memory.limit_bytes"),
        ):
            raw, reason = _read_integer(self._root / filename)
            values.append(
                observation(
                    metric,
                    observed_at=observed_at,
                    source="cgroup_v2",
                    scope=ResourceScope.NODE,
                    value=raw,
                    unavailable_reason=reason,
                )
            )

        memory_events, memory_reason = _read_key_values(self._root / "memory.events")
        for key, metric in (
            ("high", "cgroup.memory.high_total"),
            ("max", "cgroup.memory.max_total"),
            ("oom", "cgroup.memory.oom_total"),
            ("oom_kill", "cgroup.memory.oom_kill_total"),
        ):
            event_value = memory_events.get(key) if memory_events is not None else None
            values.append(
                observation(
                    metric,
                    observed_at=observed_at,
                    source="cgroup_v2",
                    scope=ResourceScope.NODE,
                    value=event_value,
                    unavailable_reason=(
                        (memory_reason or f"cgroup memory event {key} unavailable")
                        if event_value is None
                        else None
                    ),
                    counter_reset_id="cgroup-lifetime",
                )
            )

        cpu, cpu_reason = _read_key_values(self._root / "cpu.stat")
        for key, metric, scale in (
            ("usage_usec", "cgroup.cpu.usage_seconds_total", 1_000_000),
            ("user_usec", "cgroup.cpu.user_seconds_total", 1_000_000),
            ("system_usec", "cgroup.cpu.system_seconds_total", 1_000_000),
            ("nr_periods", "cgroup.cpu.periods_total", 1),
            ("nr_throttled", "cgroup.cpu.throttled_periods_total", 1),
            ("throttled_usec", "cgroup.cpu.throttled_seconds_total", 1_000_000),
        ):
            raw = cpu.get(key) if cpu is not None else None
            cpu_value: int | float | None = raw
            if raw is not None and scale != 1:
                cpu_value = raw / scale
            values.append(
                observation(
                    metric,
                    observed_at=observed_at,
                    source="cgroup_v2",
                    scope=ResourceScope.NODE,
                    value=cpu_value,
                    unavailable_reason=(
                        (cpu_reason or f"cgroup CPU field {key} unavailable")
                        if cpu_value is None
                        else None
                    ),
                    counter_reset_id="cgroup-lifetime",
                )
            )
        return ResourceObservationSample(observed_at, tuple(values))

    def close(self) -> None:
        return None


def _read_integer(path: Path) -> tuple[int | None, str | None]:
    try:
        text = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as error:
        return None, f"{path.name} unavailable: {type(error).__name__}"
    if text == "max":
        return None, f"{path.name} is unlimited"
    try:
        value = int(text)
    except ValueError:
        return None, f"{path.name} malformed"
    if value < 0:
        return None, f"{path.name} is negative"
    return value, None


def _read_key_values(path: Path) -> tuple[dict[str, int] | None, str | None]:
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError) as error:
        return None, f"{path.name} unavailable: {type(error).__name__}"
    values: dict[str, int] = {}
    malformed = False
    for line in lines:
        parts = line.split()
        if len(parts) != 2:
            malformed = True
            continue
        try:
            value = int(parts[1])
        except ValueError:
            malformed = True
            continue
        if value < 0:
            malformed = True
            continue
        values[parts[0]] = value
    if not values and malformed:
        return None, f"{path.name} malformed"
    return values, None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
