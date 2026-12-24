from pathlib import Path

import pytest

from recipe.common.core import DataInvariantError
from recipe.govern.checkpoint import FileArtifact


def test_file_artifact_checks_path_regular_file_and_size(tmp_path: Path) -> None:
    root = tmp_path / "output"
    artifact = root / "data" / "episode.parquet"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"abcdef")

    recorded = FileArtifact.from_path(root, artifact)

    assert recorded.path == "data/episode.parquet"
    assert recorded.size_bytes == 6
    assert recorded.to_dict() == {"path": "data/episode.parquet", "size_bytes": 6}
    assert recorded.matches(root) is True

    artifact.write_bytes(b"abc")
    assert recorded.matches(root) is False

    artifact.unlink()
    artifact.mkdir()
    assert recorded.matches(root) is False


def test_file_artifact_does_not_detect_same_size_content_changes(tmp_path: Path) -> None:
    root = tmp_path / "output"
    artifact = root / "data" / "episode.parquet"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"abcdef")
    recorded = FileArtifact.from_path(root, artifact)

    artifact.write_bytes(b"ABCDEF")

    assert recorded.matches(root) is True


def test_file_artifact_rejects_paths_outside_root_and_invalid_payloads(tmp_path: Path) -> None:
    root = tmp_path / "output"
    root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")

    with pytest.raises(DataInvariantError, match="outside its output root"):
        FileArtifact.from_path(root, outside)
    with pytest.raises(ValueError, match="relative POSIX path"):
        FileArtifact(path="../outside.bin", size_bytes=1)
    with pytest.raises(ValueError, match="size_bytes"):
        FileArtifact.from_dict({"path": "x", "size_bytes": True})
