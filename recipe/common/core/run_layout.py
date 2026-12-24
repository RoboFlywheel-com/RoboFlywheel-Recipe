"""Canonical logical layout for one Run, independent of its deployment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from recipe.common.checkpoint._paths import (
    checkpoint_run_key,
    normalize_local_checkpoint_path,
    reject_legacy_run_layout,
)
from recipe.common.core.errors import ConfigurationError

_CACHE_CLEANUP_LEDGER_KEY = PurePosixPath(".curator_metadata", "cache-cleanup.json")


def _normalize_root(root: str | Path) -> Path:
    try:
        return normalize_local_checkpoint_path(root).expanduser().resolve()
    except ValueError as error:
        raise ConfigurationError("run control root must be a local or POSIX path") from error


@dataclass(frozen=True, slots=True, init=False)
class RunLayout:
    """Resolve every workspace-relative Run path from one physical root."""

    root: Path
    run_id: str

    def __init__(self, root: str | Path, run_id: str) -> None:
        normalized_root = _normalize_root(root)
        try:
            normalized_run_id = checkpoint_run_key(run_id)
        except ValueError as error:
            raise ConfigurationError(str(error)) from error
        object.__setattr__(self, "root", normalized_root)
        object.__setattr__(self, "run_id", normalized_run_id)

    @property
    def relative_run_key(self) -> PurePosixPath:
        return PurePosixPath("runs", self.run_id)

    @property
    def directory(self) -> Path:
        return self.root.joinpath(*self.relative_run_key.parts)

    @property
    def status_file(self) -> Path:
        return self.directory / "status.json"

    @property
    def errors_file(self) -> Path:
        return self.directory / "errors.jsonl"

    @property
    def logs_directory(self) -> Path:
        return self.directory / "logs"

    @property
    def driver_log_file(self) -> Path:
        return self.logs_directory / "driver.jsonl"

    @property
    def log_manifest_file(self) -> Path:
        return self.logs_directory / "manifest.json"

    @property
    def evidence_directory(self) -> Path:
        return self.directory / "evidence"

    @property
    def effective_plan_file(self) -> Path:
        return self.directory / "runtime-plan.json"

    @property
    def deployment_file(self) -> Path:
        return self.directory / "deployment.yaml"

    @property
    def oom_flow_file(self) -> Path:
        return self.directory / "oom-flow.json"

    @property
    def scratch_directory(self) -> Path:
        return self.directory / "scratch"

    @property
    def publish_scratch_directory(self) -> Path:
        return self.scratch_directory / "publish"

    @property
    def verify_scratch_directory(self) -> Path:
        return self.scratch_directory / "verify"

    @property
    def artifacts_directory(self) -> Path:
        return self.directory / "artifacts"

    @property
    def cache_cleanup_ledger(self) -> Path:
        return self.cache_cleanup_ledger_for_root(self.root)

    @staticmethod
    def cache_cleanup_ledger_for_root(root: str | Path) -> Path:
        """Resolve the workspace-level cleanup ledger from the canonical layout."""

        return _normalize_root(root).joinpath(*_CACHE_CLEANUP_LEDGER_KEY.parts)

    def validate_legacy_layout(self) -> None:
        """Reject ambiguous coexistence with the pre-canonical Run layout."""

        reject_legacy_run_layout(
            directory=self.directory,
            legacy_directory=self.root / ".curator_metadata" / "runs" / self.run_id,
            layout_name="run control",
            run_id=self.run_id,
            error=ConfigurationError,
        )
