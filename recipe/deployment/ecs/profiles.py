"""Explicit, caller-owned policies for static ECS deployments."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from recipe.deployment.ecs.errors import EcsDeploymentError

if TYPE_CHECKING:
    from recipe.deployment.ecs.config import EcsDeploymentConfig
    from recipe.deployment.ecs.preflight import EcsNodeTarget, EcsPreflightCheck


@dataclass(frozen=True, slots=True)
class EcsDeploymentProfile:
    """Trusted launcher callbacks. Only the model constraint crosses into Ray."""

    name: str
    complete: Callable[[Mapping[str, object]], Mapping[str, object]]
    validate: Callable[[EcsDeploymentConfig], None]
    checks: Callable[[EcsDeploymentConfig, EcsNodeTarget], tuple[EcsPreflightCheck, ...]]
    worker_gpu_model: str | None = None
    container_timezone: str | None = None
    expectation_schema_version: str = "2"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or self.name.strip() != self.name
        ):
            raise EcsDeploymentError("profile name must be a non-empty trimmed string")
        if self.expectation_schema_version not in ("1", "2"):
            raise EcsDeploymentError("unsupported expectation schema version")
        if self.worker_gpu_model is not None and (
            not isinstance(self.worker_gpu_model, str) or not self.worker_gpu_model.strip()
        ):
            raise EcsDeploymentError("worker_gpu_model must be a non-empty string")
        if self.container_timezone is not None:
            try:
                ZoneInfo(self.container_timezone)
            except (ValueError, TypeError, ZoneInfoNotFoundError) as error:
                raise EcsDeploymentError("invalid container timezone") from error
