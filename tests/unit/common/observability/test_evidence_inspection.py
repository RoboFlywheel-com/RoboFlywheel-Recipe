from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.unit.common.observability.test_evidence_recorder import _manifest, _summary

from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.evidence.config import EvidenceConfig
from recipe.common.observability.evidence.inspection import EvidenceState, inspect_evidence
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.common.observability.evidence.recorder import create_run_evidence_recorder


def test_inspect_reports_disabled_without_creating_directory(tmp_path: Path) -> None:
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))

    result = inspect_evidence("run-1", paths)

    assert result.state is EvidenceState.DISABLED
    assert not paths.directory.exists()


def test_inspect_validates_complete_bundle_and_detects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    recorder = create_run_evidence_recorder(run_id="run-1", paths=paths, config=EvidenceConfig())
    assert recorder is not None
    recorder.start(_manifest())
    recorder.finish(_summary())

    monkeypatch.setattr(Path, "read_bytes", lambda path: pytest.fail(f"unbounded read: {path}"))
    assert inspect_evidence("run-1", paths).state is EvidenceState.COMPLETE
    paths.run_summary_file.write_text(json.dumps({"tampered": True}), encoding="utf-8")
    result = inspect_evidence("run-1", paths)
    assert result.state is EvidenceState.CORRUPT
    assert "run-summary.json:checksum" in result.checksum_failures
