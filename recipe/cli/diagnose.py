"""Deterministic diagnostic commands shared by humans and external Agents."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from recipe.common.core.errors import CuratorError
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.diagnostics.locator import (
    DiagnosticLocateLimits,
    locate_diagnostic_slice,
)
from recipe.common.observability.diagnostics.models import DiagnosticSliceManifest
from recipe.common.observability.diagnostics.store import (
    load_diagnosis_report,
    load_diagnostic_slice,
    record_diagnosis,
)
from recipe.common.observability.evidence.collection import (
    MAX_COLLECTION_BYTES,
    EvidenceArchiveResult,
    write_evidence_archive,
)
from recipe.common.observability.evidence.comparison import EvidenceComparison, compare_evidence
from recipe.common.observability.evidence.incidents.snapshot import (
    MAX_MANUAL_SNAPSHOT_WINDOW_BYTES,
    ManualSnapshotResult,
    snapshot_run_evidence,
)
from recipe.common.observability.evidence.inspection import (
    EvidenceInspection,
    EvidenceState,
    inspect_evidence,
)
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.govern.observability.reproduction.manifest import create_repro_manifest
from recipe.govern.observability.reproduction.models import ReproManifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bounded deterministic Run diagnostics")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect = subparsers.add_parser("inspect", help="inspect local Run evidence")
    inspect.add_argument("--run-id", required=True, help="Run correlation ID")
    inspect.add_argument("--run-root", help="override the canonical workspace root")
    inspect.add_argument("--json", action="store_true", help="emit the versioned JSON contract")
    snapshot = subparsers.add_parser(
        "snapshot", help="freeze the currently persisted bounded evidence ring"
    )
    snapshot.add_argument("--run-id", required=True, help="Run correlation ID")
    snapshot.add_argument("--run-root", help="override the canonical workspace root")
    snapshot.add_argument("--incident-id", help="optional explicit Incident ID")
    snapshot.add_argument(
        "--max-window-bytes",
        type=int,
        default=MAX_MANUAL_SNAPSHOT_WINDOW_BYTES,
        help="maximum copied bytes per ring stream",
    )
    snapshot.add_argument("--json", action="store_true", help="emit the versioned JSON contract")
    collect = subparsers.add_parser("collect", help="create a bounded portable evidence archive")
    collect.add_argument("--run-id", required=True, help="Run correlation ID")
    collect.add_argument("--run-root", help="override the canonical workspace root")
    collect.add_argument("--output", required=True, help="new .tar.gz archive path")
    collect.add_argument(
        "--max-total-bytes",
        type=int,
        default=MAX_COLLECTION_BYTES,
        help="maximum uncompressed source bytes",
    )
    collect.add_argument("--json", action="store_true", help="emit the versioned JSON contract")
    compare = subparsers.add_parser("compare", help="compare two Run evidence summaries")
    compare.add_argument("--baseline-run", required=True, help="baseline Run ID")
    compare.add_argument("--candidate-run", required=True, help="candidate Run ID")
    compare.add_argument("--run-root", help="override the canonical workspace root")
    compare.add_argument("--json", action="store_true", help="emit the versioned JSON contract")
    locate = subparsers.add_parser("locate", help="locate a bounded diagnostic slice")
    locate.add_argument("--run-id", required=True, help="Run correlation ID")
    locate.add_argument("--run-root", help="override the canonical workspace root")
    locate.add_argument("--incident-id", help="prefer this Incident when evidence is available")
    locate.add_argument("--json", action="store_true", help="emit the versioned JSON contract")
    locate.add_argument("--pre-seconds", type=float, default=30.0)
    locate.add_argument("--post-seconds", type=float, default=30.0)
    locate.add_argument("--max-log-bytes", type=int, default=4 * 1024 * 1024)
    locate.add_argument("--max-log-records", type=int, default=200)
    locate.add_argument("--max-log-sources", type=int, default=8)
    locate.add_argument("--max-error-records", type=int, default=16)
    slice_parser = subparsers.add_parser(
        "slice", help="build a bounded reproduction manifest for one Incident"
    )
    slice_parser.add_argument("--run-id", required=True, help="Run correlation ID")
    slice_parser.add_argument("--incident-id", required=True, help="Incident correlation ID")
    slice_parser.add_argument("--run-root", help="override the canonical workspace root")
    slice_parser.add_argument(
        "--recipe", help="original Recipe YAML; required for an executable replay manifest"
    )
    slice_parser.add_argument("--output", help="optional additional ReproManifest JSON copy")
    slice_parser.add_argument(
        "--json", action="store_true", help="emit the versioned JSON contract"
    )
    record = subparsers.add_parser("record", help="append one validated advisory diagnosis")
    record.add_argument("--slice-manifest", required=True, help="DiagnosticSliceManifest JSON")
    record.add_argument("--report", required=True, help="DiagnosisReport JSON")
    record.add_argument("--run-root", help="override the canonical workspace root")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "record":
        return _record(args)
    if args.command == "inspect":
        return _inspect(args)
    if args.command == "snapshot":
        return _snapshot(args)
    if args.command == "collect":
        return _collect(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "slice":
        return _slice(args)
    if args.command != "locate":  # pragma: no cover - argparse enforces known commands
        raise AssertionError(f"unsupported command: {args.command}")
    try:
        limits = DiagnosticLocateLimits(
            pre_seconds=args.pre_seconds,
            post_seconds=args.post_seconds,
            max_log_bytes=args.max_log_bytes,
            max_log_records=args.max_log_records,
            max_log_sources=args.max_log_sources,
            max_error_records=args.max_error_records,
        )
        if not math.isfinite(limits.pre_seconds) or not math.isfinite(limits.post_seconds):
            raise ValueError("pre_seconds and post_seconds must be finite")
        paths = resolve_run_control_paths(args.run_id, run_root=args.run_root)
        manifest = locate_diagnostic_slice(
            run_id=args.run_id,
            paths=paths,
            incident_id=args.incident_id,
            limits=limits,
        )
    except (CuratorError, OSError, TypeError, ValueError) as error:
        print(f"ERROR recipe-diagnose: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(manifest.to_dict(), ensure_ascii=False, sort_keys=True), flush=True)
    else:
        print(_format_locate_summary(manifest), flush=True)
    return 0


def _slice(args: argparse.Namespace) -> int:
    try:
        run_paths = resolve_run_control_paths(args.run_id, run_root=args.run_root)
        evidence_paths = resolve_evidence_paths(run_paths)
        manifest = create_repro_manifest(
            run_id=args.run_id,
            incident_id=args.incident_id,
            paths=evidence_paths,
            recipe_path=(None if args.recipe is None else Path(args.recipe).expanduser().resolve()),
        )
        canonical_path = evidence_paths.incident(args.incident_id).repro_manifest_file
        if args.output is not None:
            output = Path(args.output).expanduser().resolve()
            if output != canonical_path.resolve():
                write_json_object_atomic(output, manifest.to_dict())
    except (CuratorError, OSError, TypeError, ValueError) as error:
        print(f"ERROR recipe-diagnose: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(manifest.to_dict(), ensure_ascii=False, sort_keys=True), flush=True)
    else:
        print(_format_repro_summary(manifest, canonical_path), flush=True)
    return 0


def _format_repro_summary(manifest: ReproManifest, path: Path) -> str:
    return "\n".join(
        (
            f"original_run_id={manifest.original_run_id}",
            f"incident_id={manifest.incident_id}",
            f"replayable={str(manifest.replayable).lower()}",
            f"episode_count={len(manifest.episode_allowlist)}",
            f"expected_failure_signatures={','.join(manifest.expected_failure_signatures)}",
            f"missing={','.join(manifest.missing)}",
            f"repro_manifest={path}",
            (
                f"next_command=recipe-repro --manifest {path}"
                if manifest.replayable
                else "next_command=provide --recipe and ensure Incident episode samples exist"
            ),
        )
    )


def _compare(args: argparse.Namespace) -> int:
    try:
        baseline_paths = resolve_run_control_paths(args.baseline_run, run_root=args.run_root)
        candidate_paths = resolve_run_control_paths(args.candidate_run, run_root=args.run_root)
        comparison = compare_evidence(
            inspect_evidence(args.baseline_run, resolve_evidence_paths(baseline_paths)),
            inspect_evidence(args.candidate_run, resolve_evidence_paths(candidate_paths)),
        )
    except (CuratorError, OSError, TypeError, ValueError) as error:
        print(f"ERROR recipe-diagnose: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(comparison.to_dict(), ensure_ascii=False, sort_keys=True), flush=True)
    else:
        print(_format_comparison_summary(comparison), flush=True)
    return 0


def _format_comparison_summary(comparison: EvidenceComparison) -> str:
    lines = [
        f"baseline_run_id={comparison.baseline_run_id}",
        f"candidate_run_id={comparison.candidate_run_id}",
        f"identity_compatible={str(comparison.identity_compatible).lower()}",
        f"environment_equivalent={str(comparison.environment_equivalent).lower()}",
        f"identity_drift_count={len(comparison.identity_drift)}",
    ]
    lines.extend(
        f"identity_drift={item.field}:{item.baseline}->{item.candidate}"
        for item in comparison.identity_drift
    )
    lines.extend(
        (
            f"baseline_outcome={comparison.baseline_outcome}",
            f"candidate_outcome={comparison.candidate_outcome}",
            f"stage_delta_count={len(comparison.stage_deltas)}",
            f"resource_delta_count={len(comparison.resource_deltas)}",
            f"added_failure_signatures={','.join(comparison.added_failure_signatures)}",
            f"resolved_failure_signatures={','.join(comparison.resolved_failure_signatures)}",
            "persistent_failure_signatures=" + ",".join(comparison.persistent_failure_signatures),
            f"missing={','.join(comparison.missing)}",
        )
    )
    return "\n".join(lines)


def _inspect(args: argparse.Namespace) -> int:
    try:
        run_paths = resolve_run_control_paths(args.run_id, run_root=args.run_root)
        inspection = inspect_evidence(args.run_id, resolve_evidence_paths(run_paths))
    except (CuratorError, OSError, TypeError, ValueError) as error:
        print(f"ERROR recipe-diagnose: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(inspection.to_dict(), ensure_ascii=False, sort_keys=True), flush=True)
    else:
        print(_format_inspection_summary(inspection), flush=True)
    return 1 if inspection.state is EvidenceState.CORRUPT else 0


def _snapshot(args: argparse.Namespace) -> int:
    try:
        run_paths = resolve_run_control_paths(args.run_id, run_root=args.run_root)
        result = snapshot_run_evidence(
            run_id=args.run_id,
            run_paths=run_paths,
            evidence_paths=resolve_evidence_paths(run_paths),
            incident_id=args.incident_id,
            max_window_bytes=args.max_window_bytes,
        )
    except (CuratorError, OSError, TypeError, ValueError) as error:
        print(f"ERROR recipe-diagnose: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True), flush=True)
    else:
        print(_format_snapshot_summary(result), flush=True)
    return 0


def _collect(args: argparse.Namespace) -> int:
    try:
        run_paths = resolve_run_control_paths(args.run_id, run_root=args.run_root)
        result = write_evidence_archive(
            run_id=args.run_id,
            paths=resolve_evidence_paths(run_paths),
            output=Path(args.output),
            max_total_bytes=args.max_total_bytes,
        )
    except (CuratorError, OSError, TypeError, ValueError) as error:
        print(f"ERROR recipe-diagnose: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True), flush=True)
    else:
        print(_format_archive_summary(result), flush=True)
    return 0


def _format_archive_summary(result: EvidenceArchiveResult) -> str:
    return "\n".join(
        (
            f"run_id={result.run_id}",
            f"evidence_state={result.evidence_state.value}",
            f"output={result.output}",
            f"file_count={result.file_count}",
            f"source_bytes={result.source_bytes}",
            f"archive_bytes={result.archive_bytes}",
            f"archive_checksum={result.archive_checksum}",
        )
    )


def _format_snapshot_summary(result: ManualSnapshotResult) -> str:
    return "\n".join(
        (
            f"run_id={result.run_id}",
            f"incident_id={result.incident_id}",
            f"incident_directory={result.incident_directory}",
            f"completeness={result.incident_manifest.completeness.value}",
            f"sample_count={result.incident_manifest.sample_count}",
            f"missing={','.join(result.incident_manifest.missing)}",
            f"run_bundle_indexed={str(result.run_bundle_indexed).lower()}",
            "next_command="
            f"recipe-diagnose locate --run-id {result.run_id} "
            f"--incident-id {result.incident_id}",
        )
    )


def _format_inspection_summary(inspection: EvidenceInspection) -> str:
    incident_ids = ",".join(inspection.incident_ids)
    command = f"recipe-diagnose locate --run-id {inspection.run_id}"
    if inspection.incident_ids:
        command += f" --incident-id {inspection.incident_ids[0]}"
    return "\n".join(
        (
            f"run_id={inspection.run_id}",
            f"evidence_state={inspection.state.value}",
            "detailed_evidence_enabled="
            + str(inspection.state is not EvidenceState.DISABLED).lower(),
            f"incidents={incident_ids}",
            f"missing={','.join(inspection.missing)}",
            f"checksum_failures={','.join(inspection.checksum_failures)}",
            f"next_command={command}",
        )
    )


def _record(args: argparse.Namespace) -> int:
    try:
        slice_manifest = load_diagnostic_slice(Path(args.slice_manifest).expanduser().resolve())
        report = load_diagnosis_report(Path(args.report).expanduser().resolve())
        paths = resolve_run_control_paths(report.run_id, run_root=args.run_root)
        recorded = record_diagnosis(
            slice_manifest=slice_manifest,
            report=report,
            paths=paths,
        )
    except (CuratorError, OSError, TypeError, ValueError) as error:
        print(f"ERROR recipe-diagnose: {error}", file=sys.stderr)
        return 1
    print(f"diagnosis_id={report.diagnosis_id}")
    print(f"slice_manifest={recorded.slice_manifest_file}")
    print(f"diagnosis_report={recorded.diagnosis_report_file}")
    print("authoritative=false")
    print("status=advisory")
    return 0


def _format_locate_summary(manifest: DiagnosticSliceManifest) -> str:
    scope = manifest.scope
    lines = [
        f"run_id={manifest.run_id}",
        f"completeness={manifest.completeness.value}",
        f"selection_reason={manifest.selection_reason}",
        f"time_window={manifest.time_window.start},{manifest.time_window.end}",
        f"failure_signatures={','.join(manifest.failure_signatures)}",
        f"stages={','.join(scope.stages)}",
        f"tasks={','.join(scope.tasks)}",
        f"log_pointers={len(manifest.log_pointers)}",
        f"code_pointers={len(manifest.code_pointers)}",
        f"missing_sources={','.join(manifest.missing_sources)}",
        f"diagnostic_slice_digest={manifest.content_digest()}",
    ]
    lines.extend(f"recommended_query={query}" for query in manifest.recommended_queries)
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
