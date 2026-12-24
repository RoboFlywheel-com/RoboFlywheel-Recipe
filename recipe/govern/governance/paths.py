"""Canonical exact keys inside a source-colocated Governance namespace."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlsplit

from recipe.common.storage import StorageBackend, canonicalize_uri
from recipe.common.storage.models import validate_relative_key
from recipe.govern.governance.errors import GovernanceSchemaError
from recipe.govern.governance.schema import GovernanceFormat, validate_governance_run_id

GOVERNANCE_ROOT_KEY = "meta/roboflywheel/governance"


def governance_file_key(run_id: str, storage_format: GovernanceFormat) -> str:
    """Return the only valid Sidecar key for one run and physical format."""

    validate_governance_run_id(run_id)
    if not isinstance(storage_format, GovernanceFormat):
        raise GovernanceSchemaError("storage_format must be a GovernanceFormat")
    return f"{GOVERNANCE_ROOT_KEY}/{run_id}.{storage_format.value}"


def dataset_governance_file_key(run_id: str) -> str:
    validate_governance_run_id(run_id)
    return f"{GOVERNANCE_ROOT_KEY}/{run_id}.dataset.json"


def governance_shard_manifest_key(run_id: str) -> str:
    """Return the manifest-last commit key for a sharded Governance run."""

    validate_governance_run_id(run_id)
    return f"{GOVERNANCE_ROOT_KEY}/{run_id}/_manifest.json"


def governance_part_key(run_id: str, part_index: int, storage_format: GovernanceFormat) -> str:
    """Return one deterministic part key below a sharded Governance run."""

    validate_governance_run_id(run_id)
    if not isinstance(part_index, int) or isinstance(part_index, bool) or part_index < 0:
        raise GovernanceSchemaError("part_index must be a non-negative integer")
    if not isinstance(storage_format, GovernanceFormat):
        raise GovernanceSchemaError("storage_format must be a GovernanceFormat")
    return f"{GOVERNANCE_ROOT_KEY}/{run_id}/part-{part_index:05d}.{storage_format.value}"


def governance_alternate_file_key(run_id: str, storage_format: GovernanceFormat) -> str:
    alternate = (
        GovernanceFormat.JSONL
        if storage_format is GovernanceFormat.PARQUET
        else GovernanceFormat.PARQUET
    )
    return governance_file_key(run_id, alternate)


def join_dataset_uri(dataset_uri: str, relative_key: str) -> str:
    """Join one normalized relative key below a canonical dataset root URI."""

    key = validate_relative_key(relative_key)
    parsed = urlsplit(dataset_uri)
    backend = StorageBackend.POSIX if parsed.scheme == "file" else StorageBackend.OBJECT
    try:
        canonical_root = canonicalize_uri(dataset_uri, backend=backend)
    except ValueError as error:
        raise GovernanceSchemaError(f"invalid dataset URI {dataset_uri!r}: {error}") from error
    if canonical_root != dataset_uri:
        raise GovernanceSchemaError(f"dataset URI must be canonical: expected {canonical_root!r}")
    if backend is StorageBackend.POSIX:
        root = Path(unquote(parsed.path))
        return root.joinpath(*key.split("/")).as_uri()
    separator = "" if dataset_uri.endswith("/") else "/"
    return canonicalize_uri(f"{dataset_uri}{separator}{key}", backend=StorageBackend.OBJECT)
