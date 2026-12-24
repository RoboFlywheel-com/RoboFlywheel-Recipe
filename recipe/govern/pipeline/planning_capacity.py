"""Bounded planning-capacity estimation and in-flight scratch protection."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

from recipe.common.storage.config import TransferStorageProfile
from recipe.common.utils.filesystem import fsync_directory
from recipe.deployment.plan_store import PlanStoreConfig
from recipe.govern.pipeline.task_plan_store import TaskPlanInput, task_to_dict

PLANNING_PREFLIGHT_SCHEMA_VERSION = "6"
PLANNING_EXECUTION_SCHEMA_VERSION = "4"
FORMAL_SCALE_GATE_EPISODES = 100_000_000
DEFAULT_SAMPLE_EPISODE_LIMIT = 1_000
DEFAULT_SCRATCH_HEADROOM_RATIO = 0.25
PLAN_STORE_FIXED_OVERHEAD_BYTES = 4 * 1024


def _write_report(path: str | Path, value: dict[str, object]) -> Path:
    target = Path(path).expanduser().resolve(strict=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        fsync_directory(target.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return target


@dataclass(frozen=True, slots=True)
class PlanningPreflightReport:
    """Stable evidence for one planning admission decision."""

    status: str
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    dataset_count: int
    estimated_episode_count: int
    metadata_bytes: int
    sample_episode_count: int
    sampled_plan_bytes: int
    estimated_plan_bytes: int
    estimated_plan_store_bytes: int
    estimated_max_active_temporary_bytes: int
    scratch_safety_reserve_bytes: int
    required_scratch_bytes: int
    available_disk_bytes: int
    plan_memory_budget_bytes: int
    predicted_mode: str
    max_concurrent_requests: int
    max_concurrent_upload_requests: int
    max_transfer_workers: int
    max_pending_transfers: int
    max_download_parts_per_object: int
    multipart_upload_threshold_bytes: int
    multipart_upload_threads: int
    plan_store_scope: str
    plan_store_path: str
    sample_episode_limit: int
    scratch_headroom_ratio: float
    estimation_method: str = "bounded_task_sample"
    formal_scale_gate_episodes: int = FORMAL_SCALE_GATE_EPISODES
    above_formal_scale_gate: bool = False
    schema_version: str = PLANNING_PREFLIGHT_SCHEMA_VERSION
    planning_scratch_path: str = ""
    available_planning_disk_bytes: int = 0
    required_plan_store_bytes: int = 0
    required_planning_scratch_bytes: int = 0
    shared_planning_filesystem: bool = True

    def __post_init__(self) -> None:
        if self.status not in {"accepted", "rejected"}:
            raise ValueError("planning preflight status must be accepted or rejected")
        if (self.status == "accepted") == bool(self.reasons):
            raise ValueError("accepted preflight must have no reasons; rejected must have reasons")
        if self.predicted_mode not in {"memory", "spill"}:
            raise ValueError("predicted_mode must be memory or spill")
        for name in (
            "dataset_count",
            "estimated_episode_count",
            "metadata_bytes",
            "sample_episode_count",
            "sampled_plan_bytes",
            "estimated_plan_bytes",
            "estimated_plan_store_bytes",
            "estimated_max_active_temporary_bytes",
            "scratch_safety_reserve_bytes",
            "required_scratch_bytes",
            "available_disk_bytes",
            "plan_memory_budget_bytes",
            "max_concurrent_requests",
            "max_concurrent_upload_requests",
            "max_transfer_workers",
            "max_pending_transfers",
            "max_download_parts_per_object",
            "multipart_upload_threshold_bytes",
            "multipart_upload_threads",
            "sample_episode_limit",
            "formal_scale_gate_episodes",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not math.isfinite(self.scratch_headroom_ratio) or self.scratch_headroom_ratio < 0:
            raise ValueError("scratch_headroom_ratio must be finite and non-negative")
        if not isinstance(self.above_formal_scale_gate, bool):
            raise TypeError("above_formal_scale_gate must be a boolean")
        if any(not isinstance(item, str) or not item for item in self.warnings):
            raise ValueError("planning preflight warnings must be non-empty strings")

    def to_dict(self) -> dict[str, object]:
        return {
            "above_formal_scale_gate": self.above_formal_scale_gate,
            "available_disk_bytes": self.available_disk_bytes,
            "available_planning_disk_bytes": self.available_planning_disk_bytes,
            "dataset_count": self.dataset_count,
            "estimated_episode_count": self.estimated_episode_count,
            "estimated_max_active_temporary_bytes": self.estimated_max_active_temporary_bytes,
            "estimated_plan_bytes": self.estimated_plan_bytes,
            "estimated_plan_store_bytes": self.estimated_plan_store_bytes,
            "estimation_method": self.estimation_method,
            "formal_scale_gate_episodes": self.formal_scale_gate_episodes,
            "max_concurrent_requests": self.max_concurrent_requests,
            "max_concurrent_upload_requests": self.max_concurrent_upload_requests,
            "max_download_parts_per_object": self.max_download_parts_per_object,
            "max_pending_transfers": self.max_pending_transfers,
            "max_transfer_workers": self.max_transfer_workers,
            "metadata_bytes": self.metadata_bytes,
            "multipart_upload_threshold_bytes": self.multipart_upload_threshold_bytes,
            "multipart_upload_threads": self.multipart_upload_threads,
            "plan_memory_budget_bytes": self.plan_memory_budget_bytes,
            "plan_store_path": self.plan_store_path,
            "planning_scratch_path": self.planning_scratch_path,
            "shared_planning_filesystem": self.shared_planning_filesystem,
            "plan_store_scope": self.plan_store_scope,
            "predicted_mode": self.predicted_mode,
            "reasons": list(self.reasons),
            "required_scratch_bytes": self.required_scratch_bytes,
            "required_plan_store_bytes": self.required_plan_store_bytes,
            "required_planning_scratch_bytes": self.required_planning_scratch_bytes,
            "sample_episode_count": self.sample_episode_count,
            "sample_episode_limit": self.sample_episode_limit,
            "sampled_plan_bytes": self.sampled_plan_bytes,
            "schema_version": self.schema_version,
            "scratch_headroom_ratio": self.scratch_headroom_ratio,
            "scratch_safety_reserve_bytes": self.scratch_safety_reserve_bytes,
            "status": self.status,
            "warnings": list(self.warnings),
        }

    def write(self, path: str | Path) -> Path:
        return _write_report(path, self.to_dict())


class PlanningCapacityError(RuntimeError):
    """Raised after persisting a rejected planning preflight report."""

    def __init__(self, report: PlanningPreflightReport) -> None:
        self.report = report
        super().__init__("planning capacity preflight rejected: " + "; ".join(report.reasons))


def run_planning_preflight(
    source: TaskPlanInput,
    *,
    plan_store: PlanStoreConfig,
    transfer: TransferStorageProfile,
    metadata_bytes: int,
    report_path: str | Path,
    sample_episode_limit: int = DEFAULT_SAMPLE_EPISODE_LIMIT,
    scratch_headroom_ratio: float = DEFAULT_SCRATCH_HEADROOM_RATIO,
    available_disk_bytes: int | None = None,
    disk_free_resolver: Callable[[Path], int] | None = None,
    planning_scratch_path: str | Path | None = None,
) -> PlanningPreflightReport:
    """Estimate plan bytes and reject only a predicted spill that lacks scratch."""

    _non_negative_integer(metadata_bytes, "metadata_bytes")
    _positive_integer(sample_episode_limit, "sample_episode_limit")
    if not math.isfinite(scratch_headroom_ratio) or scratch_headroom_ratio < 0:
        raise ValueError("scratch_headroom_ratio must be finite and non-negative")

    manifests = source.manifests
    counts = tuple(manifest.expected_episode_count for manifest in manifests)
    if any(count is None for count in counts):
        raise ValueError("planning preflight requires completed Dataset manifests")
    estimated_episode_count = sum(count for count in counts if count is not None)
    sample_episode_count = 0
    sampled_plan_bytes = 0
    for manifest in source.manifests:
        for task in source.iter_dataset_tasks(manifest):
            sample_episode_count += len(task.episode_refs)
            sampled_plan_bytes += len(
                (
                    json.dumps(
                        task_to_dict(task, manifest=manifest),
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                    + "\n"
                ).encode("utf-8")
            )
            if sample_episode_count >= sample_episode_limit:
                break
        if sample_episode_count >= sample_episode_limit:
            break
    if estimated_episode_count > 0 and sample_episode_count == 0:
        raise ValueError("planning sample produced no Episodes for a non-empty collection")

    estimated_plan_bytes = (
        0
        if estimated_episode_count == 0
        else math.ceil(sampled_plan_bytes * estimated_episode_count / sample_episode_count)
    )
    estimated_plan_store_bytes = estimated_plan_bytes + PLAN_STORE_FIXED_OVERHEAD_BYTES * (
        len(manifests) + 1
    )
    predicted_mode = (
        "memory"
        if plan_store.plan_memory_budget_bytes == 0
        or estimated_plan_bytes <= plan_store.plan_memory_budget_bytes
        else "spill"
    )
    estimated_temp_bytes = estimated_plan_store_bytes if predicted_mode == "spill" else 0
    scratch_base_bytes = metadata_bytes + estimated_plan_store_bytes + estimated_temp_bytes
    scratch_reserve = math.ceil(scratch_base_bytes * scratch_headroom_ratio)
    required_scratch_bytes = scratch_base_bytes + scratch_reserve
    staging_path = (
        plan_store.path / ".planning"
        if planning_scratch_path is None
        else Path(planning_scratch_path).expanduser().resolve(strict=False)
    )
    shared_filesystem = _filesystem_device(staging_path) == _filesystem_device(plan_store.path)
    if available_disk_bytes is None:
        available_disk_bytes = (disk_free_resolver or _available_disk_bytes)(plan_store.path)
    _non_negative_integer(available_disk_bytes, "available_disk_bytes")
    available_planning_disk_bytes = (
        available_disk_bytes
        if shared_filesystem
        else (disk_free_resolver or _available_disk_bytes)(staging_path)
    )
    _non_negative_integer(available_planning_disk_bytes, "available_planning_disk_bytes")
    plan_required = math.ceil(
        (metadata_bytes + estimated_plan_store_bytes) * (1 + scratch_headroom_ratio)
    )
    staging_required = math.ceil(estimated_temp_bytes * (1 + scratch_headroom_ratio))

    reasons: list[str] = []
    if predicted_mode == "spill" and available_disk_bytes < (
        required_scratch_bytes if shared_filesystem else plan_required
    ):
        required_plan_space = required_scratch_bytes if shared_filesystem else plan_required
        reasons.append(
            "insufficient PlanStore scratch capacity "
            f"(available={available_disk_bytes}, required={required_plan_space})"
        )
    if (
        predicted_mode == "spill"
        and not shared_filesystem
        and available_planning_disk_bytes < staging_required
    ):
        reasons.append(
            "insufficient planning staging capacity "
            f"(available={available_planning_disk_bytes}, required={staging_required})"
        )
    above_gate = estimated_episode_count > FORMAL_SCALE_GATE_EPISODES
    warnings = (
        (
            "Episode count exceeds the formally validated 100M scale gate; "
            "this run is outside the accepted production capacity envelope",
        )
        if above_gate
        else ()
    )
    report = PlanningPreflightReport(
        status="rejected" if reasons else "accepted",
        reasons=tuple(reasons),
        warnings=warnings,
        dataset_count=len(manifests),
        estimated_episode_count=estimated_episode_count,
        metadata_bytes=metadata_bytes,
        sample_episode_count=sample_episode_count,
        sampled_plan_bytes=sampled_plan_bytes,
        estimated_plan_bytes=estimated_plan_bytes,
        estimated_plan_store_bytes=estimated_plan_store_bytes,
        estimated_max_active_temporary_bytes=estimated_temp_bytes,
        scratch_safety_reserve_bytes=scratch_reserve,
        required_scratch_bytes=required_scratch_bytes,
        available_disk_bytes=available_disk_bytes,
        planning_scratch_path=str(staging_path),
        available_planning_disk_bytes=available_planning_disk_bytes,
        required_plan_store_bytes=plan_required,
        required_planning_scratch_bytes=staging_required,
        shared_planning_filesystem=shared_filesystem,
        plan_memory_budget_bytes=plan_store.plan_memory_budget_bytes,
        predicted_mode=predicted_mode,
        max_concurrent_requests=transfer.max_concurrent_requests,
        max_concurrent_upload_requests=transfer.max_concurrent_upload_requests,
        max_transfer_workers=transfer.max_transfer_workers,
        max_pending_transfers=transfer.max_pending_transfers,
        max_download_parts_per_object=transfer.max_download_parts_per_object,
        multipart_upload_threshold_bytes=transfer.multipart_upload_threshold_bytes,
        multipart_upload_threads=transfer.multipart_upload_threads,
        plan_store_scope=plan_store.scope.value,
        plan_store_path=str(plan_store.path),
        sample_episode_limit=sample_episode_limit,
        scratch_headroom_ratio=scratch_headroom_ratio,
        above_formal_scale_gate=above_gate,
        estimation_method="bounded_task_sample",
    )
    report.write(report_path)
    if reasons:
        raise PlanningCapacityError(report)
    return report


def _available_disk_bytes(path: Path) -> int:
    candidate = path.expanduser().resolve(strict=False)
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            raise OSError(f"no existing ancestor for PlanStore path: {path}")
        candidate = parent
    return shutil.disk_usage(candidate).free


def _filesystem_device(path: Path) -> int:
    candidate = path.expanduser().resolve(strict=False)
    while not candidate.exists():
        if candidate == candidate.parent:
            raise OSError(f"no existing ancestor for planning path: {path}")
        candidate = candidate.parent
    return candidate.stat().st_dev


class PlanningStorageAccounting:
    """Track successful plan/temp mutations after one recovery baseline scan."""

    def __init__(self, root: str | Path, staging_root: str | Path | None = None) -> None:
        self.root = Path(root).expanduser().resolve(strict=False)
        self.staging_root = (
            self.root / ".planning"
            if staging_root is None
            else Path(staging_root).expanduser().resolve(strict=False)
        )
        self._lock = Lock()
        self._files: dict[Path, tuple[str, int]] = {}
        self._plan_bytes = 0
        self._temp_bytes = 0
        scan_roots = [self.root]
        if self.staging_root != self.root and self.root not in self.staging_root.parents:
            scan_roots.append(self.staging_root)
        for scan_root in scan_roots:
            if scan_root.exists():
                for path in scan_root.rglob("*"):
                    if path.is_file():
                        self._record(path.resolve(strict=False), path.stat().st_size)

    def _record(self, path: Path, byte_count: int) -> None:
        kind = "temp" if path == self.staging_root or self.staging_root in path.parents else "plan"
        self._files[path] = (kind, byte_count)
        if kind == "temp":
            self._temp_bytes += byte_count
        else:
            self._plan_bytes += byte_count

    def record_write(self, path: Path, byte_count: int) -> None:
        _non_negative_integer(byte_count, "byte_count")
        resolved = path.resolve(strict=False)
        with self._lock:
            previous = self._files.pop(resolved, None)
            if previous is not None:
                if previous[0] == "temp":
                    self._temp_bytes -= previous[1]
                else:
                    self._plan_bytes -= previous[1]
            self._record(resolved, byte_count)

    def record_delete_tree(self, root: Path) -> None:
        resolved = root.resolve(strict=False)
        with self._lock:
            removed = [path for path in self._files if path == resolved or resolved in path.parents]
            for path in removed:
                kind, byte_count = self._files.pop(path)
                if kind == "temp":
                    self._temp_bytes -= byte_count
                else:
                    self._plan_bytes -= byte_count

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return self._plan_bytes, self._temp_bytes


@dataclass(frozen=True, slots=True)
class PlanningExecutionCapacityReport:
    """Observed planning scratch evidence and its terminal decision."""

    status: str
    reasons: tuple[str, ...]
    estimated_plan_store_bytes: int
    scratch_watermark_bytes: int
    scheduled_work_items: int
    completed_work_items: int
    prepared_datasets: int
    committed_datasets: int
    current_plan_store_bytes: int
    current_temp_bytes: int
    peak_plan_store_bytes: int
    peak_temp_bytes: int
    peak_scratch_bytes: int
    initial_available_disk_bytes: int
    minimum_available_disk_bytes: int
    final_available_disk_bytes: int
    phase: str
    schema_version: str = PLANNING_EXECUTION_SCHEMA_VERSION
    planning_scratch_path: str = ""
    shared_planning_filesystem: bool = True
    initial_available_planning_disk_bytes: int = 0
    minimum_available_planning_disk_bytes: int = 0
    final_available_planning_disk_bytes: int = 0
    plan_store_watermark_bytes: int = 0
    planning_scratch_watermark_bytes: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "committed_datasets": self.committed_datasets,
            "completed_work_items": self.completed_work_items,
            "current_plan_store_bytes": self.current_plan_store_bytes,
            "current_temp_bytes": self.current_temp_bytes,
            "estimated_plan_store_bytes": self.estimated_plan_store_bytes,
            "final_available_disk_bytes": self.final_available_disk_bytes,
            "initial_available_disk_bytes": self.initial_available_disk_bytes,
            "minimum_available_disk_bytes": self.minimum_available_disk_bytes,
            "peak_plan_store_bytes": self.peak_plan_store_bytes,
            "peak_scratch_bytes": self.peak_scratch_bytes,
            "peak_temp_bytes": self.peak_temp_bytes,
            "phase": self.phase,
            "planning_scratch_path": self.planning_scratch_path,
            "shared_planning_filesystem": self.shared_planning_filesystem,
            "initial_available_planning_disk_bytes": self.initial_available_planning_disk_bytes,
            "minimum_available_planning_disk_bytes": self.minimum_available_planning_disk_bytes,
            "final_available_planning_disk_bytes": self.final_available_planning_disk_bytes,
            "plan_store_watermark_bytes": self.plan_store_watermark_bytes,
            "planning_scratch_watermark_bytes": self.planning_scratch_watermark_bytes,
            "prepared_datasets": self.prepared_datasets,
            "reasons": list(self.reasons),
            "scheduled_work_items": self.scheduled_work_items,
            "schema_version": self.schema_version,
            "scratch_watermark_bytes": self.scratch_watermark_bytes,
            "status": self.status,
        }

    def write(self, path: str | Path) -> Path:
        return _write_report(path, self.to_dict())


class PlanningRuntimeCapacityError(RuntimeError):
    """Raised after in-flight planning drains when scratch exceeds its gate."""

    def __init__(self, report: PlanningExecutionCapacityReport) -> None:
        super().__init__("; ".join(report.reasons))
        self.report = report


class PlanningCapacityGuard:
    """Use O(1) counters and disk availability to protect spill planning."""

    def __init__(
        self,
        root: str | Path,
        *,
        estimated_plan_store_bytes: int,
        scratch_watermark_bytes: int,
        report_path: str | Path,
        disk_free_resolver: Callable[[Path], int] | None = None,
        planning_scratch_root: str | Path | None = None,
        plan_store_watermark_bytes: int | None = None,
        planning_scratch_watermark_bytes: int | None = None,
    ) -> None:
        _non_negative_integer(estimated_plan_store_bytes, "estimated_plan_store_bytes")
        _positive_integer(scratch_watermark_bytes, "scratch_watermark_bytes")
        self.root = Path(root).expanduser().resolve(strict=False)
        self.planning_scratch_root = (
            self.root / ".planning"
            if planning_scratch_root is None
            else Path(planning_scratch_root).expanduser().resolve(strict=False)
        )
        self._shared_filesystem = _filesystem_device(self.root) == _filesystem_device(
            self.planning_scratch_root
        )
        self._plan_watermark = plan_store_watermark_bytes or scratch_watermark_bytes
        self._staging_watermark = planning_scratch_watermark_bytes or scratch_watermark_bytes
        self.estimated_plan_store_bytes = estimated_plan_store_bytes
        self.scratch_watermark_bytes = scratch_watermark_bytes
        self.report_path = Path(report_path).expanduser().resolve(strict=False)
        self._disk_free_resolver = disk_free_resolver or _available_disk_bytes
        self.accounting = PlanningStorageAccounting(self.root, self.planning_scratch_root)
        initial_free = self._disk_free_resolver(self.root)
        initial_planning_free = (
            initial_free
            if self._shared_filesystem
            else self._disk_free_resolver(self.planning_scratch_root)
        )
        self._initial_free = initial_free
        self._minimum_free = initial_free
        self._initial_planning_free = initial_planning_free
        self._minimum_planning_free = initial_planning_free
        plan_bytes, temp_bytes = self.accounting.snapshot()
        self._peak_plan = plan_bytes
        self._peak_temp = temp_bytes
        self._peak_scratch = plan_bytes + temp_bytes
        self._last: PlanningExecutionCapacityReport | None = None

    def observe(
        self,
        *,
        phase: str,
        scheduled_work_items: int,
        completed_work_items: int,
        prepared_datasets: int,
        committed_datasets: int,
        enforce: bool = True,
    ) -> PlanningExecutionCapacityReport:
        plan_bytes, temp_bytes = self.accounting.snapshot()
        scratch_bytes = plan_bytes + temp_bytes
        available = self._disk_free_resolver(self.root)
        planning_available = (
            available
            if self._shared_filesystem
            else self._disk_free_resolver(self.planning_scratch_root)
        )
        self._minimum_free = min(self._minimum_free, available)
        self._minimum_planning_free = min(self._minimum_planning_free, planning_available)
        self._peak_plan = max(self._peak_plan, plan_bytes)
        self._peak_temp = max(self._peak_temp, temp_bytes)
        self._peak_scratch = max(self._peak_scratch, scratch_bytes)
        reasons_list: list[str] = []
        if enforce and self._shared_filesystem and scratch_bytes > self.scratch_watermark_bytes:
            reasons_list.append(
                "planning scratch watermark exceeded "
                f"(actual={scratch_bytes}, watermark={self.scratch_watermark_bytes})"
            )
        if enforce and not self._shared_filesystem and plan_bytes > self._plan_watermark:
            reasons_list.append("PlanStore watermark exceeded")
        if enforce and not self._shared_filesystem and temp_bytes > self._staging_watermark:
            reasons_list.append("planning staging watermark exceeded")
        remaining = max(
            0,
            (self.scratch_watermark_bytes - scratch_bytes)
            if self._shared_filesystem
            else (self._plan_watermark - plan_bytes),
        )
        if enforce and available < remaining:
            reasons_list.append(
                "insufficient remaining PlanStore scratch capacity "
                f"(available={available}, required={remaining})"
            )
        planning_remaining = max(0, self._staging_watermark - temp_bytes)
        if enforce and not self._shared_filesystem and planning_available < planning_remaining:
            reasons_list.append(
                "insufficient remaining planning staging capacity "
                f"(available={planning_available}, required={planning_remaining})"
            )
        reasons = tuple(reasons_list)
        report = PlanningExecutionCapacityReport(
            status="rejected" if reasons else "running",
            reasons=reasons,
            estimated_plan_store_bytes=self.estimated_plan_store_bytes,
            scratch_watermark_bytes=self.scratch_watermark_bytes,
            scheduled_work_items=scheduled_work_items,
            completed_work_items=completed_work_items,
            prepared_datasets=prepared_datasets,
            committed_datasets=committed_datasets,
            current_plan_store_bytes=plan_bytes,
            current_temp_bytes=temp_bytes,
            peak_plan_store_bytes=self._peak_plan,
            peak_temp_bytes=self._peak_temp,
            peak_scratch_bytes=self._peak_scratch,
            initial_available_disk_bytes=self._initial_free,
            minimum_available_disk_bytes=self._minimum_free,
            final_available_disk_bytes=available,
            phase=phase,
            planning_scratch_path=str(self.planning_scratch_root),
            shared_planning_filesystem=self._shared_filesystem,
            initial_available_planning_disk_bytes=self._initial_planning_free,
            minimum_available_planning_disk_bytes=self._minimum_planning_free,
            final_available_planning_disk_bytes=planning_available,
            plan_store_watermark_bytes=self._plan_watermark,
            planning_scratch_watermark_bytes=self._staging_watermark,
        )
        self._last = report
        if reasons:
            report.write(self.report_path)
            raise PlanningRuntimeCapacityError(report)
        return report

    def finish(
        self,
        *,
        scheduled_work_items: int,
        completed_work_items: int,
        prepared_datasets: int,
        committed_datasets: int,
    ) -> PlanningExecutionCapacityReport:
        running = self.observe(
            phase="completed",
            scheduled_work_items=scheduled_work_items,
            completed_work_items=completed_work_items,
            prepared_datasets=prepared_datasets,
            committed_datasets=committed_datasets,
        )
        report = replace(running, status="completed")
        report.write(self.report_path)
        self._last = report
        return report

    def reject(
        self,
        reasons: tuple[str, ...],
        *,
        scheduled_work_items: int,
        completed_work_items: int,
        prepared_datasets: int,
        committed_datasets: int,
    ) -> PlanningExecutionCapacityReport:
        observed = self.observe(
            phase="rejected",
            scheduled_work_items=scheduled_work_items,
            completed_work_items=completed_work_items,
            prepared_datasets=prepared_datasets,
            committed_datasets=committed_datasets,
            enforce=False,
        )
        report = replace(observed, status="rejected", reasons=reasons)
        report.write(self.report_path)
        self._last = report
        return report

    def fail(
        self,
        reason: str,
        *,
        scheduled_work_items: int,
        completed_work_items: int,
        prepared_datasets: int,
        committed_datasets: int,
    ) -> PlanningExecutionCapacityReport:
        observed = self.observe(
            phase="failed",
            scheduled_work_items=scheduled_work_items,
            completed_work_items=completed_work_items,
            prepared_datasets=prepared_datasets,
            committed_datasets=committed_datasets,
            enforce=False,
        )
        report = replace(observed, status="failed", reasons=(reason,))
        report.write(self.report_path)
        self._last = report
        return report


def _non_negative_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
