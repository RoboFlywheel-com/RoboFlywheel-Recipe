"""Pure builders for compact Run evidence identities."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.models import DatasetManifest
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.evidence.run_models import (
    DatasetIdentity,
    DeploymentIdentity,
    RuntimeCodeIdentity,
)

_DEFAULT_SOURCE_EXCLUSIONS = (
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
)


def canonical_sha256(value: object) -> str:
    return "sha256:" + canonical_digest(value)


def compute_runtime_code_digest(
    source_root: str | Path,
    *,
    exclusions: Sequence[str] = _DEFAULT_SOURCE_EXCLUSIONS,
) -> str:
    """Hash stable file names and bytes without retaining source or a dirty diff."""

    root = Path(source_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"runtime source root is not a directory: {root}")
    excluded = frozenset(exclusions)
    digest = hashlib.sha256()
    matched = 0
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        if any(part in excluded for part in relative.parts) or not path.is_file():
            continue
        relative_bytes = relative.as_posix().encode("utf-8")
        digest.update(len(relative_bytes).to_bytes(8, "big"))
        digest.update(relative_bytes)
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        matched += 1
    if matched == 0:
        raise ValueError(f"runtime source root contains no included files: {root}")
    return "sha256:" + digest.hexdigest()


def build_runtime_code_identity(
    *,
    package_version: str,
    source_root: str | Path,
    git_commit: str | None,
    git_dirty: bool | None,
    image_digest: str | None,
    dependency_digest: str | None,
    exclusions: Sequence[str] = _DEFAULT_SOURCE_EXCLUSIONS,
) -> RuntimeCodeIdentity:
    return RuntimeCodeIdentity(
        package_version=sanitize_text(package_version, limit=256),
        git_commit=None if git_commit is None else sanitize_text(git_commit, limit=256),
        git_dirty=git_dirty,
        runtime_code_digest=compute_runtime_code_digest(source_root, exclusions=exclusions),
        digest_algorithm="sha256(path-length,path,content)",
        digest_exclusions=tuple(sorted(set(exclusions))),
        image_digest=image_digest,
        dependency_digest=dependency_digest,
    )


def build_dataset_identities(
    manifests: Sequence[DatasetManifest],
    *,
    source_enumeration_digests: Mapping[str, str],
    artifact_checksums: Mapping[str, str] | None = None,
    source_ref_schema: str = "episode-source-ref/v1",
) -> tuple[DatasetIdentity, ...]:
    artifacts = artifact_checksums or {}
    identities: list[DatasetIdentity] = []
    for manifest in sorted(manifests, key=lambda item: item.dataset_id):
        try:
            enumeration_digest = source_enumeration_digests[manifest.dataset_id]
        except KeyError as error:
            raise ValueError(
                f"missing source enumeration digest for dataset {manifest.dataset_id}"
            ) from error
        identities.append(
            DatasetIdentity(
                dataset_id=manifest.dataset_id,
                dataset_uri=sanitize_dataset_uri(manifest.dataset_uri),
                format_name=sanitize_text(manifest.format_name, limit=256),
                source_enumeration_digest=_normalize_digest(enumeration_digest),
                episode_count=manifest.expected_episode_count,
                source_ref_schema=sanitize_text(source_ref_schema, limit=256),
                artifact_checksum=(
                    None
                    if manifest.dataset_id not in artifacts
                    else _normalize_digest(artifacts[manifest.dataset_id])
                ),
            )
        )
    return tuple(identities)


def build_deployment_identity(
    *,
    backend: str,
    deployment_profile: object,
    python_version: str,
    ray_version: str | None,
    platform_name: str,
    architecture: str,
    cpu_count: float | None,
    gpu_count: float | None,
    memory_limit_bytes: int | None,
    object_store_memory_bytes: int | None,
) -> DeploymentIdentity:
    return DeploymentIdentity(
        backend=sanitize_text(backend, limit=128),
        deployment_profile_digest=canonical_sha256(deployment_profile),
        python_version=sanitize_text(python_version, limit=128),
        ray_version=None if ray_version is None else sanitize_text(ray_version, limit=128),
        platform=sanitize_text(platform_name, limit=512),
        architecture=sanitize_text(architecture, limit=128),
        cpu_count=cpu_count,
        gpu_count=gpu_count,
        memory_limit_bytes=memory_limit_bytes,
        object_store_memory_bytes=object_store_memory_bytes,
    )


def sanitize_dataset_uri(value: str) -> str:
    """Remove credentials, query signatures, fragments, controls, and excessive length."""

    sanitized = sanitize_text(value, limit=2048)
    parsed = urlsplit(sanitized)
    if not parsed.scheme:
        return sanitized
    hostname = parsed.hostname or ""
    netloc = hostname
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _normalize_digest(value: str) -> str:
    return value if value.startswith("sha256:") else f"sha256:{value}"
