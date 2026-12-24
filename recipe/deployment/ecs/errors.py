"""ECS deployment configuration and qualification errors."""

from __future__ import annotations

from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError, CuratorError

if TYPE_CHECKING:
    from recipe.deployment.ecs.lifecycle import EcsJobResult, EcsLifecyclePhase
    from recipe.deployment.ecs.preflight import EcsPreflightReport


class EcsDeploymentError(ConfigurationError):
    """Raised when an ECS deployment or generated launcher config is invalid."""


class EcsClusterVerificationError(CuratorError):
    """Raised when live Ray membership or resources differ from deployment."""

    def __init__(self, failures: tuple[str, ...]) -> None:
        if not failures:
            raise ValueError("ECS cluster verification requires at least one failure")
        self.failures = failures
        super().__init__(
            f"ECS cluster verification failed with {len(failures)} violation(s): "
            + "; ".join(failures)
        )


class EcsPreflightError(CuratorError):
    """Raised when one or more static ECS qualification checks fail."""

    def __init__(self, report: EcsPreflightReport) -> None:
        self.report = report
        failures = report.failures
        nodes = sorted({failure.target.name for failure in failures})
        super().__init__(
            f"ECS preflight failed: {len(failures)} of {report.check_count} checks failed "
            f"across {len(nodes)} node(s): {', '.join(nodes)}"
        )


class EcsLifecycleError(CuratorError):
    """Raised for non-application failures in one ECS job lifecycle."""

    exit_code = 2

    def __init__(self, phase: EcsLifecyclePhase, result: EcsJobResult) -> None:
        self.phase = phase
        self.result = result
        super().__init__(
            f"ECS lifecycle failed during {phase.value} "
            f"(cluster={result.identity.cluster_name}, "
            f"application_returncode={result.application_returncode}, "
            f"cleanup_returncode={result.cleanup_returncode})"
        )


class EcsLifecycleSignalError(EcsLifecycleError):
    """Raised after cleanup when SIGINT or SIGTERM interrupted the lifecycle."""

    def __init__(self, signum: int, result: EcsJobResult) -> None:
        self.signum = signum
        self.exit_code = 128 + signum
        phase = next(
            (item.phase for item in reversed(result.phase_results) if item.phase.value != "down"),
            None,
        )
        if phase is None:
            raise ValueError("signal result must contain an active lifecycle phase")
        super().__init__(phase, result)
        self.args = (
            f"ECS lifecycle interrupted by signal {signum} after exact-identity cleanup "
            f"(cluster={result.identity.cluster_name}, exit_code={self.exit_code}, "
            f"cleanup_returncode={result.cleanup_returncode})",
        )
