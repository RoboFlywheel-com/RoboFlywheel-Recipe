from __future__ import annotations

from pathlib import Path

from recipe.common.core.models import DatasetManifest
from recipe.common.observability.evidence.identity import (
    build_dataset_identities,
    compute_runtime_code_digest,
    sanitize_dataset_uri,
)

DIGEST = "sha256:" + "b" * 64


def test_runtime_code_digest_is_stable_and_changes_with_content(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    source = tmp_path / "pkg/module.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "pkg/__pycache__").mkdir()
    (tmp_path / "pkg/__pycache__/module.pyc").write_bytes(b"ignored")

    first = compute_runtime_code_digest(tmp_path)
    assert first == compute_runtime_code_digest(tmp_path)
    source.write_text("VALUE = 2\n", encoding="utf-8")
    assert compute_runtime_code_digest(tmp_path) != first


def test_dataset_identity_redacts_uri_credentials_and_signature() -> None:
    manifest = DatasetManifest(
        format_name="lerobot",
        dataset_uri="oss://user:password@bucket/data?x-oss-signature=secret",
        episode_index_uri="oss://bucket/index.jsonl",
        expected_episode_count=3,
    )

    identities = build_dataset_identities(
        (manifest,), source_enumeration_digests={manifest.dataset_id: DIGEST}
    )

    assert identities[0].dataset_uri == "oss://bucket/data"
    assert "secret" not in identities[0].dataset_uri
    assert identities[0].episode_count == 3


def test_sanitize_dataset_uri_keeps_local_path_bounded() -> None:
    assert sanitize_dataset_uri("/data/example") == "/data/example"
