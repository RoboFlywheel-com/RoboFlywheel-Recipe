"""Stage a committed training delivery into a verified, content-addressed local cache."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage import (
    StorageBackend,
    StorageFactory,
    StorageRole,
    TomlCredentialResolver,
    create_default_storage_registry,
)
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.utils.filesystem import fsync_directory
from recipe.deployment import load_deployment_profile
from recipe.training.driver import validate_training_samples


def prepare_delivery(
    receipt: Mapping[str, Any], artifacts: TrainingArtifacts, output: Path
) -> Path:
    return prepare_delivery_with_digest(receipt, artifacts, output)[0]


def prepare_delivery_with_digest(
    receipt: Mapping[str, Any], artifacts: TrainingArtifacts, output: Path
) -> tuple[Path, str]:
    """Verify the closure, reuse immutable objects, and publish the local manifest last."""
    from recipe.training.sample_config import RFW_FORMAT

    validate_training_samples(receipt, artifacts)
    if receipt.get("sample_contract") == RFW_FORMAT:
        from recipe.training.rfw_prepare import prepare_rfw_with_digest

        return prepare_rfw_with_digest(receipt, artifacts, output)
    if output.is_symlink():
        raise ValueError("consumer root cannot be a symlink")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    def directory(*parts: str) -> Path:
        path = output
        for part in parts:
            path = path / part
            if path.is_symlink():
                raise ValueError("consumer directory cannot be a symlink")
            path.mkdir(exist_ok=True)
            if path.stat().st_dev != output.stat().st_dev:
                raise ValueError("consumer directory must remain on the output filesystem")
        return path

    objects = directory("objects")

    def save_bytes(data: bytes) -> dict[str, Any]:
        sha = hashlib.sha256(data).hexdigest()
        ref: dict[str, Any] = {"path": "objects/" + sha, "sha256": sha, "size_bytes": len(data)}
        target = output / ref["path"]
        if target.is_symlink():
            raise ValueError("local metadata cannot be a symlink")
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError("local content-addressed metadata is corrupt")
        else:
            with tempfile.NamedTemporaryFile(dir=objects, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temp, target)
            except FileExistsError:
                if target.read_bytes() != data:
                    raise ValueError("concurrent local metadata differs") from None
            finally:
                temp.unlink()
        return ref

    def stage(ref: Mapping[str, Any]) -> dict[str, Any]:
        from recipe.common.storage._io import compute_file_identity

        target = objects / ref["sha256"]
        if target.exists():
            identity = compute_file_identity(target)
            if (
                target.is_symlink()
                or identity.sha256 != ref["sha256"]
                or identity.size_bytes != ref["size_bytes"]
            ):
                raise ValueError(f"local cached artifact is corrupt: {target}")
        else:
            verified = artifacts.verify(ref)
            linked = False
            if verified.location.backend is StorageBackend.POSIX:
                source = Path(unquote(urlsplit(verified.location.uri).path))
                if source.is_symlink() or not source.is_file():
                    raise ValueError("prepared source must be a regular immutable file")
                try:
                    os.link(source, target)
                    linked = True
                except FileExistsError:
                    linked = True
                except OSError as error:
                    if error.errno not in {
                        errno.EXDEV,
                        errno.EOPNOTSUPP,
                        errno.ENOSYS,
                        errno.EPERM,
                    }:
                        raise
            if not linked:
                with artifacts.local_file(ref) as source:
                    import shutil

                    with tempfile.NamedTemporaryFile(dir=objects, delete=False) as stream:
                        temp = Path(stream.name)
                        try:
                            with source.open("rb") as incoming:
                                shutil.copyfileobj(incoming, stream, length=1024 * 1024)
                            stream.flush()
                            os.fsync(stream.fileno())
                            # Concurrent publication is accepted only after content validation.
                            with suppress(FileExistsError):
                                os.link(temp, target)
                        finally:
                            temp.unlink(missing_ok=True)
            identity = compute_file_identity(target)
            if (
                target.is_symlink()
                or identity.sha256 != ref["sha256"]
                or identity.size_bytes != ref["size_bytes"]
            ):
                raise ValueError("prepared artifact content differs")
            fsync_directory(objects)
        return {
            "path": "objects/" + ref["sha256"],
            "sha256": ref["sha256"],
            "size_bytes": ref["size_bytes"],
        }

    sources = []
    for source in receipt["sources"]:
        library = artifacts.read_json(source["library"])
        files: list[dict[str, Any]] = []
        for row in artifacts.iter_rows(library["file_catalog"]):
            if row["file_id"] != len(files):
                raise ValueError("noncontiguous sample file catalog")
            files.append(stage(json.loads(row["ref_json"])))
        trace_local = None
        if "trace" in source:
            trace = artifacts.read_json(source["trace"])
            trace_local = {
                "receipt": stage(source["trace"]),
                "shards": [
                    {
                        "start": shard["start"],
                        "stop": shard["stop"],
                        "artifact": stage(shard["artifact"]),
                    }
                    for shard in trace["shards"]
                ],
            }
        sources.append(
            {
                "source_id": source["source_id"],
                **({"trace": trace_local} if trace_local is not None else {}),
                "weight": source["weight"],
                "library_receipt": stage(source["library"]),
                "stats": stage(source["stats"]),
                **{
                    key: stage(source[key]) for key in ("trace_stats", "normstats") if key in source
                },
                **{key: stage(library[key]) for key in ("manifest", "index", "episodes")},
                "files": save_bytes(canonical_bytes(files)),
            }
        )
    value = {
        "schema_version": receipt["sample_contract"],
        "kind": "curator-local-delivery",
        "receipt": save_bytes(canonical_bytes(receipt)),
        "sources": sources,
        "embodiment_map": receipt["embodiment_map"],
    }
    value["digest"] = digest(value)
    fsync_directory(objects)
    destination = directory("deliveries", str(receipt["identity"]))
    path = destination / "delivery.json"
    if path.is_symlink():
        raise ValueError("local delivery cannot be a symlink")
    data = canonical_bytes(value)
    if path.exists() and path.read_bytes() != data:
        raise ValueError("existing local delivery differs")
    from recipe.training.local_samples import LocalTrainingSamples

    with tempfile.NamedTemporaryFile(dir=destination, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            reader = LocalTrainingSamples(temp)
            reader.close()
            try:
                os.link(temp, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != data:
                    raise ValueError("existing local delivery differs") from None
            fsync_directory(destination)
        finally:
            temp.unlink(missing_ok=True)
    return path, str(value["digest"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--deployment", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    deployment = load_deployment_profile(args.deployment)
    if deployment.storage is None or deployment.storage.training is None:
        parser.error("requires storage.training")
    credentials = os.environ.get("ROBOFLYWHEEL_CREDENTIALS_FILE")
    stores = StorageFactory(
        create_default_storage_registry(),
        credentials=None if credentials is None else TomlCredentialResolver(credentials),
    ).build(deployment.storage)
    try:
        with tempfile.TemporaryDirectory() as temporary:
            artifacts = TrainingArtifacts(
                stores, deployment.storage.training.store, Path(temporary)
            )
            uri = args.receipt if "://" in args.receipt else Path(args.receipt).resolve().as_uri()
            _, store = stores.select_for_uri(uri)
            with store.open_reader(store.parse_location(uri, role=StorageRole.ARTIFACT)) as stream:
                receipt = json.load(stream)
            path = prepare_delivery(receipt, artifacts, Path(args.output))
            print(
                json.dumps(
                    {"curator_delivery": str(path), "receipt_digest": receipt["receipt_digest"]}
                )
            )
    finally:
        stores.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
