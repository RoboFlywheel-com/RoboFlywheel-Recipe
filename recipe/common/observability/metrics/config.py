"""Deployment-owned configuration for the optional Prometheus metrics sink."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PrometheusConfig:
    """Loopback-only development exporter configuration."""

    bind_host: str = "127.0.0.1"
    port: int = 9464
    terminal_ttl_seconds: float = 300.0
    max_terminal_runs: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.bind_host, str) or not self.bind_host.strip():
            raise ValueError("bind_host must be a non-empty string")
        if (
            not isinstance(self.port, int)
            or isinstance(self.port, bool)
            or not 1 <= self.port <= 65535
        ):
            raise ValueError("port must be an integer between 1 and 65535")
        if (
            not isinstance(self.terminal_ttl_seconds, (int, float))
            or isinstance(self.terminal_ttl_seconds, bool)
            or not math.isfinite(float(self.terminal_ttl_seconds))
            or self.terminal_ttl_seconds < 0
        ):
            raise ValueError("terminal_ttl_seconds must be finite and non-negative")
        if (
            not isinstance(self.max_terminal_runs, int)
            or isinstance(self.max_terminal_runs, bool)
            or self.max_terminal_runs not in {0, 1}
        ):
            raise ValueError("max_terminal_runs must be 0 or 1")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> PrometheusConfig:
        _reject_unknown(
            raw,
            {"bind_host", "port", "terminal_ttl_seconds", "max_terminal_runs"},
            "runtime.metrics.prometheus",
        )
        defaults = cls()
        return cls(
            bind_host=raw.get("bind_host", defaults.bind_host),  # type: ignore[arg-type]
            port=raw.get("port", defaults.port),  # type: ignore[arg-type]
            terminal_ttl_seconds=raw.get("terminal_ttl_seconds", defaults.terminal_ttl_seconds),  # type: ignore[arg-type]
            max_terminal_runs=raw.get("max_terminal_runs", defaults.max_terminal_runs),  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "bind_host": self.bind_host,
            "port": self.port,
            "terminal_ttl_seconds": self.terminal_ttl_seconds,
            "max_terminal_runs": self.max_terminal_runs,
        }


@dataclass(frozen=True, slots=True)
class MetricsConfig:
    """Metrics remain disabled unless a Deployment document opts in explicitly."""

    enabled: bool = False
    prometheus: PrometheusConfig = field(default_factory=PrometheusConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        if not isinstance(self.prometheus, PrometheusConfig):
            raise TypeError("prometheus must be a PrometheusConfig")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> MetricsConfig:
        _reject_unknown(raw, {"enabled", "prometheus"}, "runtime.metrics")
        prometheus_raw = raw.get("prometheus", {})
        if not isinstance(prometheus_raw, Mapping):
            raise TypeError("runtime.metrics.prometheus must be a mapping")
        return cls(
            enabled=raw.get("enabled", False),  # type: ignore[arg-type]
            prometheus=PrometheusConfig.from_dict(prometheus_raw),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "prometheus": self.prometheus.to_dict(),
        }


def _reject_unknown(raw: Mapping[str, object], allowed: set[str], section: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ValueError(f"{section} has unknown fields: " + ", ".join(unknown))
