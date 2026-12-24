from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest
from tests.unit.common.observability.test_evidence_collection import _complete_evidence

from recipe.common.observability.evidence.collection import (
    EvidenceCollectionError,
    prepare_evidence_collection,
    write_evidence_tar_stream,
)


def test_tar_stream_is_deterministic_bounded_and_uses_safe_metadata(tmp_path: Path) -> None:
    paths = _complete_evidence(tmp_path)
    plan = prepare_evidence_collection("run-1", paths)
    first = io.BytesIO()
    second = io.BytesIO()

    first_size = write_evidence_tar_stream(plan=plan, paths=paths, output=first)
    second_size = write_evidence_tar_stream(plan=plan, paths=paths, output=second)

    assert first_size == len(first.getvalue())
    assert second_size == first_size
    assert first.getvalue() == second.getvalue()
    with tarfile.open(fileobj=io.BytesIO(first.getvalue()), mode="r:") as archive:
        members = archive.getmembers()
        assert [member.name for member in members] == [
            f"evidence/{relative_path}" for relative_path in plan.relative_paths
        ]
        assert all(member.isfile() for member in members)
        assert all(member.mtime == 0 for member in members)
        assert all(member.uid == member.gid == 0 for member in members)
        assert all(member.mode == 0o600 for member in members)


def test_tar_stream_rejects_a_stale_collection_plan(tmp_path: Path) -> None:
    paths = _complete_evidence(tmp_path)
    plan = prepare_evidence_collection("run-1", paths)
    paths.run_summary_file.write_text("tampered", encoding="utf-8")

    with pytest.raises(EvidenceCollectionError, match="checksum validation"):
        write_evidence_tar_stream(plan=plan, paths=paths, output=io.BytesIO())


def test_tar_gz_archive_is_atomic_deterministic_and_contains_only_planned_files(
    tmp_path: Path,
) -> None:
    import hashlib

    from recipe.common.observability.evidence.collection import write_evidence_archive

    paths = _complete_evidence(tmp_path / "run-root")
    (paths.directory / "unrelated.txt").write_text("do not collect", encoding="utf-8")
    first_path = tmp_path / "first.tar.gz"
    second_path = tmp_path / "second.tar.gz"

    first = write_evidence_archive(run_id="run-1", paths=paths, output=first_path)
    second = write_evidence_archive(run_id="run-1", paths=paths, output=second_path)

    assert first.schema_version == "evidence-archive/v1"
    assert first.evidence_state.value == "complete"
    assert first.output == first_path.resolve()
    assert first.file_count == len(prepare_evidence_collection("run-1", paths).relative_paths)
    assert first.source_bytes > 0
    assert first.archive_bytes == first_path.stat().st_size
    assert first.archive_checksum == "sha256:" + hashlib.sha256(first_path.read_bytes()).hexdigest()
    assert first_path.read_bytes() == second_path.read_bytes()
    assert second.archive_checksum == first.archive_checksum

    plan = prepare_evidence_collection("run-1", paths)
    with tarfile.open(first_path, mode="r:gz") as archive:
        members = archive.getmembers()
        assert [member.name for member in members] == [
            f"evidence/{relative_path}" for relative_path in plan.relative_paths
        ]
        assert all(member.isfile() for member in members)
        assert all(member.mtime == 0 for member in members)
        assert all(member.uid == member.gid == 0 for member in members)
        assert all(member.mode == 0o600 for member in members)
        assert "evidence/unrelated.txt" not in archive.getnames()


def test_tar_gz_archive_rejects_invalid_or_unsafe_output(tmp_path: Path) -> None:
    from recipe.common.observability.evidence.collection import write_evidence_archive

    paths = _complete_evidence(tmp_path / "run-root")

    with pytest.raises(ValueError, match=r"\.tar\.gz"):
        write_evidence_archive(run_id="run-1", paths=paths, output=tmp_path / "bundle.zip")
    with pytest.raises(EvidenceCollectionError, match="outside the evidence directory"):
        write_evidence_archive(
            run_id="run-1",
            paths=paths,
            output=paths.directory / "bundle.tar.gz",
        )


def test_tar_gz_archive_refuses_to_overwrite_existing_output(tmp_path: Path) -> None:
    from recipe.common.observability.evidence.collection import write_evidence_archive

    paths = _complete_evidence(tmp_path / "run-root")
    output = tmp_path / "bundle.tar.gz"
    output.write_bytes(b"keep-me")

    with pytest.raises(EvidenceCollectionError, match="already exists"):
        write_evidence_archive(run_id="run-1", paths=paths, output=output)

    assert output.read_bytes() == b"keep-me"


def test_tar_gz_archive_does_not_clobber_a_concurrent_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    from recipe.common.observability.evidence.collection import archive as archive_module
    from recipe.common.observability.evidence.collection import write_evidence_archive

    paths = _complete_evidence(tmp_path / "run-root")
    output = tmp_path / "bundle.tar.gz"
    real_link = os.link

    def create_competing_output(source: Path, destination: Path) -> None:
        Path(destination).write_bytes(b"competitor")
        real_link(source, destination)

    monkeypatch.setattr(archive_module.os, "link", create_competing_output)

    with pytest.raises(EvidenceCollectionError, match="already exists"):
        write_evidence_archive(run_id="run-1", paths=paths, output=output)

    assert output.read_bytes() == b"competitor"
    assert not tuple(tmp_path.glob(".bundle.tar.gz.*.tmp"))


def test_tar_gz_archive_rejects_disabled_or_secret_evidence(tmp_path: Path) -> None:
    from tests.unit.common.observability.test_evidence_recorder import _manifest, _summary

    from recipe.common.observability.common.paths import resolve_run_control_paths
    from recipe.common.observability.evidence.collection import write_evidence_archive
    from recipe.common.observability.evidence.config import EvidenceConfig
    from recipe.common.observability.evidence.paths import resolve_evidence_paths
    from recipe.common.observability.evidence.recorder import create_run_evidence_recorder

    disabled_paths = resolve_evidence_paths(
        resolve_run_control_paths("run-1", run_root=tmp_path / "disabled")
    )
    with pytest.raises(EvidenceCollectionError, match="evidence disabled"):
        write_evidence_archive(
            run_id="run-1",
            paths=disabled_paths,
            output=tmp_path / "disabled.tar.gz",
        )

    secret_paths = resolve_evidence_paths(
        resolve_run_control_paths("run-1", run_root=tmp_path / "secret")
    )
    recorder = create_run_evidence_recorder(
        run_id="run-1", paths=secret_paths, config=EvidenceConfig()
    )
    assert recorder is not None
    recorder.start(_manifest())
    (secret_paths.recent_directory / "events-0000.jsonl").write_text(
        '{"password":"not-safe-to-export"}\n', encoding="utf-8"
    )
    recorder.finish(_summary())

    output = tmp_path / "secret.tar.gz"
    with pytest.raises(EvidenceCollectionError, match="suspected secret"):
        write_evidence_archive(run_id="run-1", paths=secret_paths, output=output)
    assert not output.exists()


def test_tar_gz_archive_failure_removes_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import recipe.common.observability.evidence.collection.archive as archive_module

    paths = _complete_evidence(tmp_path / "run-root")
    output = tmp_path / "bundle.tar.gz"

    def fail_validation(path: Path, plan: object) -> None:
        raise EvidenceCollectionError("verification failed")

    monkeypatch.setattr(archive_module, "_validate_archive", fail_validation)
    with pytest.raises(EvidenceCollectionError, match="verification failed"):
        archive_module.write_evidence_archive(run_id="run-1", paths=paths, output=output)

    assert not output.exists()
    assert not tuple(tmp_path.glob(".bundle.tar.gz.*.tmp"))
