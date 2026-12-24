"""Stream operator outputs through the existing immutable ArtifactStore contract."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlsplit

from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    ArtifactStore,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.models import validate_relative_key

_INLINE_LIMIT = 8 * 1024 * 1024


@contextmanager
def materialize_input_file(uri: str, stores: StoreSet | None) -> Iterator[Path]:
    """Acquire an exact camera/sidecar input through the existing source stores."""
    from recipe.common.media.store import _download_media

    parsed = urlsplit(uri)
    if not parsed.scheme or parsed.scheme == "file":
        if parsed.scheme and (
            parsed.netloc not in {"", "localhost"} or parsed.query or parsed.fragment
        ):
            raise ValueError("input file URI must be a local file without query or fragment")
        path = Path(unquote(parsed.path) if parsed.scheme else uri).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"input file does not exist: {path}")
        yield path
        return
    if stores is None:
        raise ValueError("remote camera inputs require source_stores_factory")
    _, store = stores.source_set.select_for_uri(uri)
    location = store.parse_location(uri, role=StorageRole.ARTIFACT)
    observed = store.stat(location)
    ref = ArtifactRef(
        location=location,
        kind="operator_input",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        sha256=observed.sha256,
        version=observed.version,
    )
    with tempfile.TemporaryDirectory(prefix="recipe-operator-input-") as temporary:
        path = Path(temporary) / "input"
        _download_media(ref, source_store=store, target=path)
        if store.stat(location).version != observed.version:
            raise ValueError("operator input changed during materialization")
        yield path


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or "\0" in name:
        raise ValueError("operator file name must be a normalized relative path")
    return validate_relative_key(name)


def publish_operator_files(
    files: Mapping[str, Path | bytes],
    store: ArtifactStore | None,
    *,
    kind: str = "operator_artifact",
) -> list[dict[str, object]]:
    """Commit content-addressed files; retain bounded inline compatibility for small callers.

    Model workers supply paths so video, depth and map bytes never enter Episode
    metadata. Deployment injects the store; business configuration contains no
    cloud endpoint, credential or cluster address.
    """
    from recipe.common.core.operator import encode_operator_file

    for name, value in files.items():
        _validate_name(name)
        if not isinstance(value, (Path, bytes)):
            raise TypeError("operator outputs must be paths or bytes")
        if isinstance(value, Path) and (value.is_symlink() or not value.is_file()):
            raise ValueError("operator output must be a regular non-symlink file")
    if store is None:
        total = sum(
            len(value) if isinstance(value, bytes) else value.stat().st_size
            for value in files.values()
        )
        if total > _INLINE_LIMIT:
            raise ValueError("large operator outputs require artifact_store_factory")
        return [
            encode_operator_file(name, value if isinstance(value, bytes) else value.read_bytes())
            for name, value in sorted(files.items())
        ]
    result: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="recipe-artifacts-") as temporary:
        for name, value in sorted(files.items()):
            if isinstance(value, bytes):
                path = Path(temporary) / "payload"
                path.write_bytes(value)
            else:
                path = value
            identity = compute_file_identity(path)
            location = store.resolve(
                f"roboflywheel/operators/{identity.sha256}/{name}",
                role=StorageRole.ARTIFACT,
            )
            ref = store.commit_file(path, location, identity, kind=kind)
            result.append({"name": name, "artifact_ref": ref.to_dict()})
    return result


def operator_file_ref(record: Mapping[str, object]) -> ArtifactRef:
    """Validate the public persisted file-reference record."""
    if set(record) != {"name", "artifact_ref"}:
        raise ValueError("operator artifact reference fields are invalid")
    name = record["name"]
    if not isinstance(name, str):
        raise ValueError("operator file name must be a string")
    _validate_name(name)
    raw = record["artifact_ref"]
    if not isinstance(raw, Mapping):
        raise ValueError("operator artifact_ref must be a mapping")
    ref = ArtifactRef.from_dict(raw)
    if ref.state is ArtifactState.PRESENT_UNVERIFIED or ref.identity is None:
        raise ValueError("operator artifact reference requires a committed identity")
    if ref.location.role is not StorageRole.ARTIFACT:
        raise ValueError("operator artifact reference must have artifact role")
    return ref


@contextmanager
def materialize_operator_file(
    record: Mapping[str, object], store: ArtifactStore | None
) -> Iterator[Path]:
    """Lease verified local bytes, including when the producer was another worker."""
    from recipe.common.core.operator import decode_operator_file

    with tempfile.TemporaryDirectory(prefix="recipe-artifact-read-") as temporary:
        name = record.get("name")
        if not isinstance(name, str):
            raise ValueError("operator file name must be a string")
        _validate_name(name)
        path = Path(temporary) / Path(name).name
        if "artifact_ref" not in record:
            path.write_bytes(decode_operator_file(record))
        else:
            ref = operator_file_ref(record)
            if store is None:
                raise ValueError("reading artifact references requires artifact_store_factory")
            location = store.parse_location(ref.location.uri, role=StorageRole.ARTIFACT)
            with store.open_reader(location) as source, path.open("wb") as target:
                copied = 0
                while chunk := source.read(1024 * 1024):
                    copied += len(chunk)
                    if copied > ref.size_bytes:
                        raise ValueError("operator artifact identity does not match content")
                    target.write(chunk)
            if compute_file_identity(path) != ref.identity:
                raise ValueError("operator artifact identity does not match content")
        yield path


def read_operator_file(record: Mapping[str, object], store: ArtifactStore | None) -> bytes:
    """Read small geometry/manifest files; use materialization for videos and maps."""
    with materialize_operator_file(record, store) as path:
        return path.read_bytes()


def export_operator_files(
    records: Sequence[Mapping[str, object]], output_dir: Path, store: ArtifactStore | None
) -> None:
    """Reconstruct native output directories without overwriting different user data."""
    names = [str(record.get("name", "")) for record in records]
    if len(set(names)) != len(names):
        raise ValueError("duplicate operator file names")
    targets = []
    for name in names:
        target = output_dir / _validate_name(name)
        if any(candidate.is_symlink() for candidate in (target, *target.parents)):
            raise ValueError("operator export cannot follow a symlink")
        targets.append(target)
    output_store = PosixArtifactStore(output_dir, scope=StorageScope.NODE_LOCAL, create=True)
    for record, target in zip(records, targets, strict=True):
        with materialize_operator_file(record, store) as source:
            output_store.commit_file(
                source,
                output_store.resolve(
                    target.relative_to(output_dir).as_posix(), role=StorageRole.ARTIFACT
                ),
                compute_file_identity(source),
                kind="operator_export",
            )


def publish_operator_manifest(
    payload: Mapping[str, object], store: ArtifactStore
) -> dict[str, object]:
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return publish_operator_files({"manifest.json": data}, store)[0]
