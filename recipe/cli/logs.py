"""Bounded read-only access to one Run's structured Driver logs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from recipe.common.core.errors import CuratorError
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.logging.reader import (
    iter_json_lines,
    matches_log_record,
    resolve_local_driver_log_files,
    select_log_records,
)

_DEFAULT_TAIL = 100
_DEFAULT_MAX_SCAN_BYTES = 64 * 1024 * 1024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Show bounded structured logs for one Run")
    parser.add_argument("--run-id", required=True, help="Run correlation ID")
    parser.add_argument("--run-root", help="override the canonical workspace root")
    parser.add_argument("--manifest-file", help="read an explicit logs/manifest.json")
    parser.add_argument("--stage", help="only records for this Stage")
    parser.add_argument("--task-id", help="only records for this Task")
    parser.add_argument("--failure-signature", help="only records for this failure signature")
    parser.add_argument("--tail", type=int, default=_DEFAULT_TAIL, help="maximum matching records")
    parser.add_argument("--follow", action="store_true", help="follow the active Driver log")
    parser.add_argument(
        "--interval", type=float, default=1.0, help="follow polling interval in seconds"
    )
    parser.add_argument(
        "--max-scan-bytes",
        type=int,
        default=_DEFAULT_MAX_SCAN_BYTES,
        help="hard byte budget across log files",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.tail <= 0:
        print("ERROR recipe-logs: --tail must be positive", file=sys.stderr)
        return 2
    if args.max_scan_bytes <= 0:
        print("ERROR recipe-logs: --max-scan-bytes must be positive", file=sys.stderr)
        return 2
    if args.interval <= 0:
        print("ERROR recipe-logs: --interval must be positive", file=sys.stderr)
        return 2
    try:
        paths = resolve_run_control_paths(args.run_id, run_root=args.run_root)
        manifest_file = (
            Path(args.manifest_file).expanduser().resolve()
            if args.manifest_file
            else paths.log_manifest_file
        )
        files = resolve_local_driver_log_files(
            paths,
            manifest_file,
            expected_run_id=args.run_id,
            allow_missing=args.follow,
        )
        selection = select_log_records(
            files,
            run_id=args.run_id,
            stage=args.stage,
            task_id=args.task_id,
            failure_signature=args.failure_signature,
            tail=args.tail,
            max_scan_bytes=args.max_scan_bytes,
        )
    except (CuratorError, OSError, ValueError) as error:
        print(f"ERROR recipe-logs: {error}", file=sys.stderr)
        return 1

    for record in selection.records:
        _print_record(record)
    if selection.truncated:
        print(
            f"WARNING recipe-logs: scan truncated after {selection.scanned_bytes} bytes",
            file=sys.stderr,
        )
    if not args.follow:
        return 0
    try:
        _follow(
            paths.driver_log_file,
            run_id=args.run_id,
            stage=args.stage,
            task_id=args.task_id,
            failure_signature=args.failure_signature,
            start_at_end=True,
            interval=args.interval,
        )
    except KeyboardInterrupt:
        return 0
    return 0


def _follow(
    path: Path,
    *,
    run_id: str,
    stage: str | None,
    task_id: str | None,
    failure_signature: str | None,
    start_at_end: bool,
    interval: float,
) -> None:
    position = path.stat().st_size if start_at_end and path.exists() else 0
    while True:
        if not path.exists():
            time.sleep(interval)
            continue
        size = path.stat().st_size
        if size < position:
            position = 0
        with path.open("rb") as stream:
            stream.seek(position)
            payload = stream.read()
            position = stream.tell()
        for record in iter_json_lines(payload):
            if matches_log_record(
                record,
                run_id=run_id,
                stage=stage,
                task_id=task_id,
                failure_signature=failure_signature,
            ):
                _print_record(record)
        time.sleep(interval)


def _print_record(record: Mapping[str, object]) -> None:
    print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
