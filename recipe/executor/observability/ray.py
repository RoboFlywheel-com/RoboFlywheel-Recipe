"""Read-only Ray 2.58 Prometheus service-discovery resource provider."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path

from recipe.common.observability.resources.models import (
    ResourceObservation,
    ResourceObservationSample,
    ResourceScope,
    observation,
)

RAY_CERTIFIED_METRICS_VERSION = "2.58"
_RAY_METRICS = (
    "ray.cluster.cpu.capacity_cores",
    "ray.cluster.cpu.available_cores",
    "ray.cluster.gpu.capacity",
    "ray.cluster.gpu.available",
    "ray.cluster.memory.capacity_bytes",
    "ray.cluster.memory.available_bytes",
    "ray.object_store.capacity_bytes",
    "ray.object_store.available_bytes",
    "ray.object_store.used_bytes",
    "ray.spill_bytes_total",
    "ray.restore_bytes_total",
)
_SAMPLE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>.*)\})?\s+"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"(?:\s+\d+)?$"
)
_LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')


class RayMetricsResourceProvider:
    """Aggregate only certified public Ray metrics from an explicit discovery file."""

    name = "ray_metrics"

    def __init__(
        self,
        service_discovery_path: Path,
        *,
        fetch_exposition: Callable[[str], str] | None = None,
        certified_version: str = RAY_CERTIFIED_METRICS_VERSION,
        timeout_seconds: float = 2.0,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self._path = service_discovery_path
        self._timeout_seconds = timeout_seconds
        self._fetch_exposition = fetch_exposition or self._fetch
        self._certified_version = certified_version
        self._clock = clock or _utc_now

    def sample(self) -> ResourceObservationSample:
        observed_at = self._clock()
        try:
            targets = _load_targets(self._path)
            samples = []
            for target in targets:
                samples.extend(_parse_exposition(self._fetch_exposition(target)))
            if not samples:
                raise ValueError("empty exposition")
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
            return self._unavailable(observed_at, f"source_unavailable:{type(error).__name__}")
        except Exception as error:
            return self._unavailable(observed_at, f"fetch_failure:{type(error).__name__}")

        certified_names = {
            "ray_resources",
            "ray_object_store_memory",
            "ray_object_store_available_memory",
            "ray_spill_manager_objects_bytes",
        }
        certified_samples = [item for item in samples if item[0] in certified_names]
        versions = [labels.get("Version") for _, labels, _ in certified_samples]
        if not certified_samples or any(
            not isinstance(version, str) or not version.startswith(self._certified_version)
            for version in versions
        ):
            return self._unavailable(observed_at, "version_drift")

        resources: dict[tuple[str, str], float] = defaultdict(float)
        object_used = 0.0
        object_used_found = False
        object_available = 0.0
        object_available_found = False
        spilled = 0.0
        spilled_found = False
        restored = 0.0
        restored_found = False
        counter_parts = list(targets)
        for name, labels, value in samples:
            if name == "ray_resources":
                resource_name = labels.get("Name")
                state = labels.get("State")
                if resource_name and state:
                    resources[(resource_name, state.upper())] += value
            elif name == "ray_object_store_memory":
                if labels.get("Location", "").upper() in {"MMAP_SHM", "MMAP_DISK"}:
                    object_used += value
                    object_used_found = True
            elif name == "ray_object_store_available_memory":
                object_available += value
                object_available_found = True
            elif name == "ray_spill_manager_objects_bytes":
                state = labels.get("State", "").lower()
                if state == "spilled":
                    spilled += value
                    spilled_found = True
                elif state == "restored":
                    restored += value
                    restored_found = True
                counter_parts.append(labels.get("SessionName", "unknown"))

        values: list[ResourceObservation] = []
        for ray_name, capacity_metric, available_metric in (
            (
                "CPU",
                "ray.cluster.cpu.capacity_cores",
                "ray.cluster.cpu.available_cores",
            ),
            ("GPU", "ray.cluster.gpu.capacity", "ray.cluster.gpu.available"),
            (
                "memory",
                "ray.cluster.memory.capacity_bytes",
                "ray.cluster.memory.available_bytes",
            ),
        ):
            available = resources.get((ray_name, "AVAILABLE"))
            used = resources.get((ray_name, "USED"))
            capacity = available + used if available is not None and used is not None else None
            values.extend(
                (
                    _ray_observation(capacity_metric, observed_at, capacity, "metric_missing"),
                    _ray_observation(available_metric, observed_at, available, "metric_missing"),
                )
            )

        object_capacity_available = resources.get(("object_store_memory", "AVAILABLE"))
        object_capacity_used = resources.get(("object_store_memory", "USED"))
        object_capacity = (
            object_capacity_available + object_capacity_used
            if object_capacity_available is not None and object_capacity_used is not None
            else None
        )
        if not object_available_found and object_capacity is not None and object_used_found:
            object_available = max(0.0, object_capacity - object_used)
            object_available_found = True
        reset_id = (
            "ray-session:"
            + hashlib.sha256("|".join(sorted(counter_parts)).encode("utf-8")).hexdigest()[:16]
        )
        values.extend(
            (
                _ray_observation(
                    "ray.object_store.capacity_bytes",
                    observed_at,
                    object_capacity,
                    "metric_missing",
                ),
                _ray_observation(
                    "ray.object_store.available_bytes",
                    observed_at,
                    object_available if object_available_found else None,
                    "metric_missing",
                ),
                _ray_observation(
                    "ray.object_store.used_bytes",
                    observed_at,
                    object_used if object_used_found else None,
                    "metric_missing",
                ),
                _ray_observation(
                    "ray.spill_bytes_total",
                    observed_at,
                    spilled if spilled_found else None,
                    "metric_missing",
                    counter_reset_id=reset_id,
                ),
                _ray_observation(
                    "ray.restore_bytes_total",
                    observed_at,
                    restored if restored_found else None,
                    "metric_missing",
                    counter_reset_id=reset_id,
                ),
            )
        )
        return ResourceObservationSample(observed_at, tuple(values))

    def close(self) -> None:
        return None

    def _fetch(self, target: str) -> str:
        url = target if "://" in target else f"http://{target}/metrics"
        with urllib.request.urlopen(url, timeout=self._timeout_seconds) as response:  # noqa: S310
            payload = response.read()
            return bytes(payload).decode("utf-8")

    def _unavailable(self, observed_at: str, reason: str) -> ResourceObservationSample:
        return ResourceObservationSample(
            observed_at,
            tuple(_ray_observation(metric, observed_at, None, reason) for metric in _RAY_METRICS),
        )


def _ray_observation(
    metric: str,
    observed_at: str,
    value: int | float | None,
    reason: str,
    *,
    counter_reset_id: str | None = None,
) -> ResourceObservation:
    return observation(
        metric,
        observed_at=observed_at,
        source="ray_2_58_metrics",
        scope=ResourceScope.NODE,
        value=value,
        unavailable_reason=reason if value is None else None,
        counter_reset_id=counter_reset_id,
    )


def _load_targets(path: Path) -> tuple[str, ...]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Ray service discovery must be a list")
    targets: list[str] = []
    for group in raw:
        if not isinstance(group, Mapping):
            raise ValueError("Ray service discovery group must be an object")
        group_targets = group.get("targets")
        if not isinstance(group_targets, list):
            raise ValueError("Ray service discovery targets must be a list")
        for target in group_targets:
            if not isinstance(target, str) or not target.strip() or len(target) > 512:
                raise ValueError("invalid Ray metrics target")
            targets.append(target)
    if not targets:
        raise ValueError("Ray service discovery has no targets")
    return tuple(dict.fromkeys(targets))


def _parse_exposition(text: str) -> list[tuple[str, dict[str, str], float]]:
    samples = []
    malformed = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        matched = _SAMPLE.fullmatch(line)
        if matched is None:
            malformed = True
            continue
        labels_text = matched.group("labels") or ""
        labels = {
            key: bytes(value, "utf-8").decode("unicode_escape")
            for key, value in _LABEL.findall(labels_text)
        }
        if labels_text and not labels:
            malformed = True
            continue
        value = float(matched.group("value"))
        if value < 0:
            malformed = True
            continue
        samples.append((matched.group("name"), labels, value))
    if malformed and not samples:
        raise ValueError("malformed Prometheus exposition")
    return samples


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
