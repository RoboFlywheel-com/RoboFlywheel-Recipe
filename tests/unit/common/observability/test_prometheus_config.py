from __future__ import annotations

import math
from pathlib import Path

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.observability.metrics.config import MetricsConfig, PrometheusConfig
from recipe.deployment import DeploymentProfile, PlanStoreConfig, PlanStoreScope


def _runtime_document(tmp_path: Path) -> dict[str, object]:
    from tests.deployment_fixtures import deployment_document

    return deployment_document(tmp_path)


def test_metrics_config_has_frozen_accepted_defaults() -> None:
    config = MetricsConfig()

    assert config == MetricsConfig(
        enabled=False,
        prometheus=PrometheusConfig(
            bind_host="127.0.0.1",
            port=9464,
            terminal_ttl_seconds=300.0,
            max_terminal_runs=1,
        ),
    )
    with pytest.raises((AttributeError, TypeError)):
        config.enabled = True  # type: ignore[misc]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"enabled": 1}, "enabled"),
        ({"unknown": True}, "unknown fields"),
        ({"prometheus": []}, "must be a mapping"),
        ({"prometheus": {"unknown": 1}}, "unknown fields"),
        ({"prometheus": {"bind_host": ""}}, "bind_host"),
        ({"prometheus": {"port": True}}, "port"),
        ({"port": 0}, "port"),
        ({"prometheus": {"port": 65536}}, "port"),
        ({"prometheus": {"terminal_ttl_seconds": -1}}, "terminal_ttl_seconds"),
        ({"prometheus": {"terminal_ttl_seconds": math.inf}}, "terminal_ttl_seconds"),
        ({"prometheus": {"max_terminal_runs": 2}}, "max_terminal_runs"),
        ({"prometheus": {"max_terminal_runs": False}}, "max_terminal_runs"),
    ],
)
def test_metrics_config_rejects_unknown_fields_ranges_and_wrong_types(
    raw: dict[str, object], message: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        MetricsConfig.from_dict(raw)


def test_deployment_without_metrics_decodes_compatibly_and_round_trips(
    tmp_path: Path,
) -> None:
    document = _runtime_document(tmp_path)

    profile = DeploymentProfile.from_dict(document)

    assert profile.runtime is not None
    assert profile.runtime.metrics == MetricsConfig()
    assert profile.to_dict()["runtime"]["metrics"]["enabled"] is False  # type: ignore[index]
    assert profile.freeze().thaw() == profile


def test_deployment_metrics_round_trip_runtime_plan_and_value_sources(tmp_path: Path) -> None:
    document = _runtime_document(tmp_path)
    runtime = document["runtime"]
    assert isinstance(runtime, dict)
    runtime["metrics"] = {
        "enabled": True,
        "bind_host": "127.0.0.2",
        "port": 19464,
        "terminal_ttl_seconds": 12.5,
    }

    profile = DeploymentProfile.from_dict(document)
    assert profile.runtime is not None
    plan = profile.runtime.to_runtime_plan()

    assert plan.metrics == MetricsConfig(
        enabled=True,
        prometheus=PrometheusConfig("127.0.0.2", 19464, 12.5, 1),
    )
    assert plan.to_dict()["metrics"] == plan.metrics.to_dict()
    assert plan.bind("run-1", generate=False).metrics == plan.metrics
    assert profile.runtime == profile.runtime.from_runtime_plan(plan)
    assert plan.value_sources["metrics.enabled"].source == "deployment"
    assert plan.value_sources["metrics.prometheus.port"].owner == "metrics.compiler"


def test_deployment_wraps_metrics_validation_at_load_boundary(tmp_path: Path) -> None:
    document = _runtime_document(tmp_path)
    runtime = document["runtime"]
    assert isinstance(runtime, dict)
    runtime["metrics"] = {"port": 0}

    with pytest.raises(ConfigurationError, match="port"):
        DeploymentProfile.from_dict(document)


def test_runtime_plan_default_metrics_are_deployment_only_and_secret_free(
    tmp_path: Path,
) -> None:
    from recipe.govern.runtime import RuntimeContextCompiler

    plan = RuntimeContextCompiler({}, default_root=tmp_path).compile()

    assert plan.metrics == MetricsConfig()
    assert plan.value_sources["metrics.enabled"].source == "default"
    assert set(plan.metrics.to_dict()) == {"enabled", "prometheus"}
    assert plan.plan_store == PlanStoreConfig(PlanStoreScope.NODE_LOCAL, tmp_path / "plans", 1)
