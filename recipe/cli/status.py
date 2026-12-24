"""Read-only ``recipe-status`` command for one Driver-visible Run."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from recipe.common.core.errors import ConfigurationError
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.common.storage import load_error_records, load_status_snapshot
from recipe.common.observability.status.models import (
    RunErrorRecord,
    RunHealth,
    RunOutcome,
    RunPhaseTiming,
    RunStatusSnapshot,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Show one RoboFlywheel Curator Run status")
    parser.add_argument("--run-id", required=True, help="Run correlation ID")
    parser.add_argument("--watch", action="store_true", help="refresh until the Run is terminal")
    parser.add_argument("--json", action="store_true", help="emit normalized JSON")
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="watch refresh interval in seconds (default: 2)",
    )
    parser.add_argument(
        "--stalled-after",
        type=float,
        default=300.0,
        help="seconds without business progress before reporting stalled (default: 300)",
    )
    parser.add_argument(
        "--run-root",
        help="override the canonical workspace root",
    )
    parser.add_argument(
        "--status-file",
        help="read an explicit status.json path (primarily for local operations/tests)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0:
        print("ERROR recipe-status: --interval must be finite and positive", file=sys.stderr)
        return 2
    if not math.isfinite(args.stalled_after) or args.stalled_after <= 0:
        print("ERROR recipe-status: --stalled-after must be finite and positive", file=sys.stderr)
        return 2
    try:
        status_file = (
            Path(args.status_file).expanduser().resolve()
            if args.status_file
            else resolve_run_control_paths(
                args.run_id,
                run_root=args.run_root,
            ).status_file
        )
    except (ConfigurationError, OSError, ValueError) as error:
        print(f"health=unknown\nerror={error}", file=sys.stderr)
        return 1
    errors_file = status_file.with_name("errors.jsonl")

    waiting_for_first_snapshot = False
    while True:
        try:
            snapshot = load_status_snapshot(status_file)
            if snapshot.run_id != args.run_id:
                raise ValueError(
                    f"status run_id mismatch: expected {args.run_id!r}, got {snapshot.run_id!r}"
                )
            snapshot, observation = _with_observed_health(
                snapshot,
                stalled_after_seconds=args.stalled_after,
            )
            records = load_error_records(errors_file)
        except (OSError, ValueError) as error:
            if args.watch and _is_missing_status_error(error):
                if not waiting_for_first_snapshot:
                    print(
                        "health=unknown\n"
                        "observation=waiting_for_status\n"
                        f"status_file={status_file}\n"
                        "action=waiting for Runtime to publish the first status snapshot",
                        file=sys.stderr,
                        flush=True,
                    )
                    waiting_for_first_snapshot = True
                time.sleep(args.interval)
                continue
            print(
                "health=unknown\n"
                f"status_file={status_file}\n"
                f"error={error}\n"
                "action=verify the run_id and shared run-control path, then inspect Driver logs",
                file=sys.stderr,
            )
            return 1

        waiting_for_first_snapshot = False
        if args.json:
            document = snapshot.to_dict()
            document["observation"] = observation
            document["status_file"] = str(status_file)
            document["errors_file"] = str(errors_file)
            document["recent_errors"] = [
                record.to_dict() for record in _select_recent_errors(records)
            ]
            print(json.dumps(document, ensure_ascii=False, sort_keys=True), flush=True)
        else:
            print(
                _format_human(
                    snapshot,
                    status_file=status_file,
                    errors_file=errors_file,
                    observation=observation,
                    records=records,
                ),
                flush=True,
            )
        if not args.watch or snapshot.outcome is not RunOutcome.RUNNING:
            return 0
        time.sleep(args.interval)


def _is_missing_status_error(error: BaseException) -> bool:
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, FileNotFoundError):
            return True
        current = current.__cause__
    return False


def _with_observed_health(
    snapshot: RunStatusSnapshot,
    *,
    stalled_after_seconds: float,
    now: datetime | None = None,
) -> tuple[RunStatusSnapshot, str]:
    if snapshot.outcome is not RunOutcome.RUNNING:
        return snapshot, "terminal"
    current = now or datetime.now(timezone.utc)
    updated_age = (current - _parse_timestamp(snapshot.updated_at)).total_seconds()
    progress_age = (current - _parse_timestamp(snapshot.last_progress_at)).total_seconds()
    if updated_age > stalled_after_seconds:
        return replace(snapshot, health=RunHealth.UNKNOWN), "observer_stale"
    if progress_age > stalled_after_seconds and snapshot.health is not RunHealth.NEEDS_ATTENTION:
        return replace(snapshot, health=RunHealth.STALLED), "business_progress_stalled"
    return snapshot, "current"


def _format_human(
    snapshot: RunStatusSnapshot,
    *,
    status_file: Path,
    errors_file: Path,
    observation: str,
    records: tuple[RunErrorRecord, ...],
) -> str:
    progress = snapshot.progress
    if progress.total_episodes is None:
        progress_line = "progress=enumerating"
    else:
        ratio = (progress.completion_ratio or 0.0) * 100
        progress_line = (
            f"progress={progress.terminal_episodes}/{progress.total_episodes} "
            f"({ratio:.2f}%) remaining={progress.unresolved_episodes}"
        )
    lines = [
        f"run_id={snapshot.run_id}",
        (
            f"phase={snapshot.phase.value} outcome={snapshot.outcome.value} "
            f"health={snapshot.health.value}"
        ),
        f"stage={snapshot.current_stage or '-'}",
        f"updated_at={snapshot.updated_at} last_progress_at={snapshot.last_progress_at}",
        f"observation={observation}",
        progress_line,
        (
            "episodes="
            f"restored:{progress.restored_episodes} scheduled:{progress.scheduled_episodes} "
            f"processed:{progress.processed_episodes} "
            f"failure_affected:{progress.failure_affected_episodes} "
            f"skipped:{progress.task_skipped_episodes} unresolved:{progress.unresolved_episodes}"
        ),
        (
            "errors="
            f"retry:{snapshot.errors.retry_events} skip:{snapshot.errors.skip_events} "
            f"terminate:{snapshot.errors.terminate_events} "
            f"groups:{snapshot.errors.distinct_error_groups} "
            f"truncated:{str(snapshot.errors.samples_truncated).lower()}"
        ),
        f"attention_required={str(snapshot.attention.required).lower()}",
    ]
    if snapshot.attention.reason:
        lines.append(f"attention_reason={snapshot.attention.reason}")
    if snapshot.multipass_progress is not None:
        for multipass_stage, counts in snapshot.multipass_progress.items():
            lines.append(
                f"{multipass_stage}={counts.terminal_episodes}/{counts.total_episodes} "
                f"restored:{counts.restored_episodes} processed:{counts.processed_episodes}"
            )
    if snapshot.timing is not None:
        timing = snapshot.timing
        lines.append(
            "timing="
            f"attempt:{timing.attempt_id} total:{timing.total_elapsed_seconds:.3f}s "
            f"complete:{str(timing.complete).lower()}"
        )
        lines.append(
            "timing_phases="
            f"startup:{_format_phase_timing(timing.startup)} "
            f"pipeline:{_format_phase_timing(timing.pipeline)} "
            f"finalization:{_format_phase_timing(timing.finalization)}"
        )
        slowest = sorted(
            (stage for stage in timing.stages if stage.active_wall_seconds is not None),
            key=lambda stage: (-float(stage.active_wall_seconds or 0.0), stage.name),
        )[:3]
        for stage in slowest:
            lines.append(
                f"slow_stage={stage.name},active_wall:{stage.active_wall_seconds:.3f}s,"
                f"service:{stage.attempt_service_seconds:.3f}s,"
                f"batch:{stage.batch_elapsed_seconds:.3f}s"
            )
    lines.extend((f"status_file={status_file}", f"errors_file={errors_file}"))
    for record in _select_recent_errors(records):
        lines.append(
            f"recent_error={record.action},{record.stage_name},{record.error_type},{record.message}"
        )
    return "\n".join(lines)


def _format_phase_timing(phase: RunPhaseTiming) -> str:
    if phase.elapsed_seconds is None:
        return phase.state.value
    return f"{phase.state.value},{phase.elapsed_seconds:.3f}s"


def _select_recent_errors(
    records: tuple[RunErrorRecord, ...],
    *,
    limit: int = 3,
) -> tuple[RunErrorRecord, ...]:
    action_priority = {"retry": 0, "skip": 1, "terminate": 2}
    ordered = sorted(
        records,
        key=lambda record: (
            action_priority[record.action],
            _parse_timestamp(record.occurred_at),
        ),
        reverse=True,
    )
    return tuple(ordered[:limit])


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
