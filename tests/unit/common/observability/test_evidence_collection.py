from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.common.observability.test_evidence_recorder import _manifest, _summary

from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.evidence.collection import (
    EvidenceCollectionError,
    find_potential_secret,
    prepare_evidence_collection,
)
from recipe.common.observability.evidence.config import EvidenceConfig
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.common.observability.evidence.recorder import create_run_evidence_recorder


def _complete_evidence(tmp_path: Path):  # type: ignore[no-untyped-def]
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    recorder = create_run_evidence_recorder(run_id="run-1", paths=paths, config=EvidenceConfig())
    assert recorder is not None
    recorder.start(_manifest())
    recorder.finish(_summary())
    return paths


def test_prepare_collection_selects_only_manifested_bounded_files(tmp_path: Path) -> None:
    paths = _complete_evidence(tmp_path)
    (paths.directory / "unrelated.txt").write_text("do not collect", encoding="utf-8")

    plan = prepare_evidence_collection("run-1", paths)

    assert "run-manifest.json" in plan.relative_paths
    assert "run-summary.json" in plan.relative_paths
    assert "bundle-manifest.json" in plan.relative_paths
    assert "unrelated.txt" not in plan.relative_paths
    assert plan.total_bytes > 0


def test_prepare_collection_rejects_corruption_and_suspected_secrets(tmp_path: Path) -> None:
    paths = _complete_evidence(tmp_path / "corrupt")
    paths.run_summary_file.write_text("tampered", encoding="utf-8")
    with pytest.raises(EvidenceCollectionError, match="checksum validation"):
        prepare_evidence_collection("run-1", paths)

    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path / "secret"))
    recorder = create_run_evidence_recorder(run_id="run-1", paths=paths, config=EvidenceConfig())
    assert recorder is not None
    recorder.start(_manifest())
    (paths.recent_directory / "events-0000.jsonl").write_text(
        '{"access_token":"not-safe-to-export"}\n', encoding="utf-8"
    )
    recorder.finish(_summary())
    with pytest.raises(EvidenceCollectionError, match="suspected secret.*named_secret"):
        prepare_evidence_collection("run-1", paths)


def test_prepare_collection_handles_partial_bundle_and_rejects_symlinks(tmp_path: Path) -> None:
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    paths.directory.mkdir(parents=True)
    paths.run_manifest_file.write_text("{}\n", encoding="utf-8")
    (paths.directory / "ignored.txt").write_text("ignored", encoding="utf-8")

    plan = prepare_evidence_collection("run-1", paths)
    assert plan.state.value == "partial"
    assert plan.relative_paths == ("run-manifest.json",)

    outside = tmp_path / "outside.json"
    outside.write_text("{}\n", encoding="utf-8")
    paths.run_summary_file.symlink_to(outside)
    with pytest.raises(EvidenceCollectionError, match="symlink"):
        prepare_evidence_collection("run-1", paths)


@pytest.mark.parametrize(
    ("payload", "finding"),
    [
        (b"Authorization: Bearer abcdef", "authorization"),
        (b'{"password":"hunter2"}', "named_secret"),
        (b'{"password":"<redacted>"}', None),
    ],
)
def test_secret_scan_does_not_return_secret_material(payload: bytes, finding: str | None) -> None:
    assert find_potential_secret(payload) == finding
