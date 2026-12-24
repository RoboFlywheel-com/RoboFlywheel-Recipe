"""Run identity and canonical workspace observability path resolution."""

from __future__ import annotations

import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.run_layout import RunLayout


@dataclass(frozen=True, slots=True)
class RunControlPaths:
    directory: Path
    status_file: Path
    errors_file: Path
    logs_directory: Path
    driver_log_file: Path
    log_manifest_file: Path

    @classmethod
    def from_layout(cls, layout: RunLayout) -> RunControlPaths:
        return cls(
            directory=layout.directory,
            status_file=layout.status_file,
            errors_file=layout.errors_file,
            logs_directory=layout.logs_directory,
            driver_log_file=layout.driver_log_file,
            log_manifest_file=layout.log_manifest_file,
        )


def resolve_run_id(
    run_id: str | None,
    *,
    environment: Mapping[str, str],
    generate: bool = True,
) -> str:
    if run_id is not None:
        if not run_id.strip():
            raise ConfigurationError("run_id must not be empty")
        return run_id
    job_id = environment.get("EC_JOB_ID")
    if job_id is not None:
        if not job_id.strip():
            raise ConfigurationError("EC_JOB_ID must not be empty")
        return job_id
    if not generate:
        raise ConfigurationError("GovernanceSidecarWriter requires an explicit run_id or EC_JOB_ID")
    return uuid.uuid4().hex


def resolve_run_control_paths(
    run_id: str,
    *,
    environment: Mapping[str, str] | None = None,
    run_root: str | Path | None = None,
) -> RunControlPaths:
    """Compatibility adapter around the canonical :class:`RunLayout`."""

    effective_environment = os.environ if environment is None else environment
    configured_run_root = effective_environment.get("EC_RUN_DIR")
    raw_root: str | Path = (
        run_root
        if run_root is not None
        else configured_run_root
        if configured_run_root is not None
        else Path.cwd()
    )
    if isinstance(raw_root, str) and not raw_root.strip():
        raise ConfigurationError("EC_RUN_DIR must not be empty")
    layout = RunLayout(raw_root, run_id)
    layout.validate_legacy_layout()
    return RunControlPaths.from_layout(layout)
