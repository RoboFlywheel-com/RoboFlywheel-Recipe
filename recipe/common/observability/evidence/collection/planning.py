"""Validated, bounded file selection for portable evidence collection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from recipe.common.core.errors import CuratorError
from recipe.common.observability.evidence.inspection import EvidenceState, inspect_evidence
from recipe.common.observability.evidence.paths import EvidencePaths

MAX_COLLECTION_BYTES = 256 * 1024 * 1024

_ALLOWED_ROOT_FILES = frozenset(
    {
        "run-manifest.json",
        "run-summary.json",
        "bundle-manifest.json",
    }
)
_ALLOWED_INCIDENT_FILES = frozenset(
    {
        "incident.json",
        "event-window.jsonl",
        "resource-window.jsonl",
        "log-index.json",
        "repro-manifest.json",
        "bundle-manifest.json",
    }
)
_RECENT_FILE_PATTERN = re.compile(r"(?:events|resources)-\d{3,4}\.jsonl\Z")
_INCIDENT_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SECRET_PATTERNS = (
    ("cloud_access_key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "authorization",
        re.compile(
            r"(?i)(?:authorization|cookie|set-cookie)\s*[:=]\s*[\"']?"
            r"(?!<?redacted>?)(?:bearer\s+)?[^\s\"',;}]{4,}"
        ),
    ),
    (
        "named_secret",
        re.compile(
            r"(?i)[\"']?(?:token|secret|password|access[_-]?key(?:[_-]?id)?|secret[_-]?key)"
            r"[\"']?\s*[:=]\s*[\"']?(?!<?redacted>?|null\b|none\b|unknown\b)"
            r"[^\s\"',;}]{4,}"
        ),
    ),
    (
        "signed_url",
        re.compile(
            r"(?i)[?&](?:signature|x-oss-signature|x-amz-signature|accesskeyid|credential|token)="
            r"(?!<?redacted>?)[^&\s]+"
        ),
    ),
    (
        "url_userinfo",
        re.compile(r"(?i)[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@"),
    ),
)


class EvidenceCollectionError(CuratorError):
    """Raised when evidence cannot be safely collected."""


@dataclass(frozen=True, slots=True)
class EvidenceCollectionPlan:
    run_id: str
    state: EvidenceState
    relative_paths: tuple[str, ...]
    total_bytes: int


def prepare_evidence_collection(
    run_id: str,
    paths: EvidencePaths,
    *,
    max_total_bytes: int = MAX_COLLECTION_BYTES,
) -> EvidenceCollectionPlan:
    """Validate integrity and secrets, then return the exact bounded archive file set."""

    if not isinstance(max_total_bytes, int) or isinstance(max_total_bytes, bool):
        raise TypeError("max_total_bytes must be an integer")
    if max_total_bytes <= 0 or max_total_bytes > MAX_COLLECTION_BYTES:
        raise ValueError(f"max_total_bytes must be > 0 and <= {MAX_COLLECTION_BYTES}")

    inspection = inspect_evidence(run_id, paths)
    if inspection.state is EvidenceState.DISABLED:
        raise EvidenceCollectionError(f"Run {run_id!r} has evidence disabled")
    if inspection.state is EvidenceState.CORRUPT:
        failures = ", ".join(inspection.checksum_failures)
        raise EvidenceCollectionError(
            f"Run {run_id!r} evidence failed checksum validation: {failures}"
        )

    if inspection.bundle_manifest is not None:
        relative_paths = tuple(
            sorted(
                {artifact.path for artifact in inspection.bundle_manifest.files}
                | {"bundle-manifest.json"}
            )
        )
    else:
        relative_paths = _discover_partial_files(paths.directory)

    total_bytes = 0
    for relative_path in relative_paths:
        source = _validated_source(paths.directory, relative_path)
        size = source.stat().st_size
        total_bytes += size
        if total_bytes > max_total_bytes:
            raise EvidenceCollectionError(
                f"evidence collection exceeds max_total_bytes={max_total_bytes}"
            )
        finding = find_potential_secret(source.read_bytes())
        if finding is not None:
            raise EvidenceCollectionError(
                f"refusing to collect suspected secret in {relative_path}: {finding}"
            )

    return EvidenceCollectionPlan(
        run_id=run_id,
        state=inspection.state,
        relative_paths=relative_paths,
        total_bytes=total_bytes,
    )


def find_potential_secret(payload: bytes) -> str | None:
    """Return a secret category without echoing the matched material."""

    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        return "non_utf8_payload"
    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return name
    return None


def _discover_partial_files(root: Path) -> tuple[str, ...]:
    files: list[str] = []
    for source in sorted(root.rglob("*")):
        relative = source.relative_to(root).as_posix()
        if source.is_symlink() and _is_allowed_evidence_path(relative):
            raise EvidenceCollectionError(f"evidence file must not be a symlink: {relative}")
        if source.is_file() and _is_allowed_evidence_path(relative):
            files.append(relative)
    if not files:
        raise EvidenceCollectionError("partial evidence does not contain collectable files")
    return tuple(files)


def _validated_source(root: Path, relative_path: str) -> Path:
    if not _is_allowed_evidence_path(relative_path):
        raise EvidenceCollectionError(
            f"evidence manifest contains unsupported path: {relative_path}"
        )
    source = root / PurePosixPath(relative_path)
    if source.is_symlink():
        raise EvidenceCollectionError(f"evidence file must not be a symlink: {relative_path}")
    try:
        source.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise EvidenceCollectionError(
            f"evidence file escapes the evidence directory: {relative_path}"
        ) from error
    if not source.is_file():
        raise EvidenceCollectionError(f"evidence file is unavailable: {relative_path}")
    return source


def _is_allowed_evidence_path(relative_path: str) -> bool:
    path = PurePosixPath(relative_path)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        return False
    parts = path.parts
    if len(parts) == 1:
        return parts[0] in _ALLOWED_ROOT_FILES
    if len(parts) == 2 and parts[0] == "recent":
        return _RECENT_FILE_PATTERN.fullmatch(parts[1]) is not None
    return (
        len(parts) == 3
        and parts[0] == "incidents"
        and _INCIDENT_ID_PATTERN.fullmatch(parts[1]) is not None
        and parts[2] in _ALLOWED_INCIDENT_FILES
    )
