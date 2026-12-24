"""Immutable training artifacts on the existing Store contract, with exact readback."""

from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.sorting import TrainingResources
from recipe.common.storage import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactStore,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StoreSet,
    VerificationLevel,
)
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.errors import StorageError, StorageNotFoundError
from recipe.common.storage.verification import ContentVerificationScope, ContentVerifier


class TrainingArtifacts:
    def __init__(
        self,
        stores: StoreSet,
        publication_store: str,
        scratch: Path,
        resources: TrainingResources | None = None,
        *,
        verification: ContentVerificationScope | None = None,
        content_verifier: ContentVerifier | None = None,
    ) -> None:
        self.stores, self.store = stores, stores.require(publication_store)
        self.scratch, self.resources = scratch, resources or TrainingResources()
        self.verification = verification
        self.content_verifier = content_verifier
        if content_verifier is not None and verification is None:
            raise ValueError("delegated content verification requires an invocation scope")
        scratch.mkdir(parents=True, exist_ok=True)

    def commit_file(self, key: str, path: Path) -> dict[str, Any]:
        return self.store.commit_file(
            path,
            self.store.resolve(key, role=StorageRole.ARTIFACT),
            compute_file_identity(path),
            kind="training",
        ).to_dict()

    def commit_json(self, key: str, payload: object) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path = Path(directory) / "payload.json"
            path.write_bytes(canonical_bytes(payload))
            return self.commit_file(key, path)

    def load_key(self, key: str) -> dict[str, Any] | None:
        location = self.store.resolve(key, role=StorageRole.ARTIFACT)
        try:
            stat = self.store.stat(location)
        except StorageNotFoundError:
            return None
        with self.store.open_reader(location, expected_version=stat.version) as stream:
            value = json.load(stream)
        if not isinstance(value, dict):
            raise ValueError(f"training receipt is not a mapping: {key}")
        expected = value.pop("receipt_digest", None)
        if expected != digest(value) or value.get("schema_version") != "1":
            raise ValueError(f"training receipt identity/schema invalid: {key}")
        value["receipt_digest"] = expected
        return value

    def commit_receipt(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        value = {"schema_version": "1", **payload}
        value.pop("receipt_digest", None)
        value["receipt_digest"] = digest(value)
        self.commit_json(key, value)
        return value

    def verify(self, raw: Mapping[str, Any]) -> ArtifactRef:
        ref = ArtifactRef.from_dict(raw)
        _, store = self.stores.select_for_uri(ref.location.uri)
        result = (
            store.verify(ref, level=VerificationLevel.CONTENT)
            if self.verification is None
            else (
                self.verification.verify(store, ref)
                if self.content_verifier is None
                else self.verification.verify(store, ref, content_verifier=self.content_verifier)
            )
        )
        if not result.valid:
            raise ValueError(f"artifact identity invalid: {ref.location.uri}: {result.message}")
        return ref

    @contextmanager
    def local_file(self, raw: Mapping[str, Any]) -> Iterator[Path]:
        ref = ArtifactRef.from_dict(raw)
        _, store = self.stores.select_for_uri(ref.location.uri)
        try:
            observed = store.stat(ref.location)
        except StorageError as error:
            raise ValueError(f"artifact identity invalid: {ref.location.uri}: {error}") from error
        if (
            ref.identity is None
            or observed.size_bytes != ref.size_bytes
            or (ref.version is not None and not observed.matches_version(ref.version))
            or (
                ref.location.backend is StorageBackend.OBJECT
                and observed.sha256 != ref.identity.sha256
            )
        ):
            raise ValueError("artifact identity invalid: size/version/checksum metadata differs")
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path = Path(directory) / "payload"
            with (
                store.open_reader(ref.location, expected_version=ref.version) as source,
                path.open("wb") as target,
            ):
                checksum = hashlib.sha256()
                size = 0
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
                    checksum.update(chunk)
                    size += len(chunk)
            if ArtifactIdentity(size_bytes=size, sha256=checksum.hexdigest()) != ref.identity:
                raise ValueError("artifact content identity mismatch")
            yield path

    def read_json(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        with self.local_file(raw) as path:
            value = json.loads(path.read_bytes())
        if not isinstance(value, dict):
            raise ValueError("artifact must contain an object")
        return value

    def iter_rows(self, refs: Iterable[Mapping[str, Any]]) -> Generator[dict[str, Any], None, None]:
        import pyarrow.parquet as pq

        for ref in refs:
            with self.local_file(ref) as path:
                for batch in pq.ParquetFile(path).iter_batches(
                    batch_size=self.resources.batch_size
                ):
                    yield from batch.to_pylist()

    def write_rows(
        self, prefix: str, rows: Iterable[dict[str, Any]], schema: Any
    ) -> list[dict[str, Any]]:
        import pyarrow as pa
        import pyarrow.parquet as pq

        result: list[dict[str, Any]] = []
        buffer: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path = Path(directory) / "shard.parquet"

            def flush() -> None:
                pq.write_table(
                    pa.Table.from_pylist(buffer, schema=schema),
                    path,
                    compression="zstd",
                    row_group_size=self.resources.batch_size,
                )
                result.append(self.commit_file(f"{prefix}/part-{len(result):08d}.parquet", path))
                buffer.clear()

            for row in rows:
                buffer.append(row)
                if len(buffer) >= self.resources.batch_size:
                    flush()
            if buffer or not result:
                flush()
        return result

    def write_manifest(
        self, key: str, rows: Iterable[dict[str, Any]], schema: Any
    ) -> dict[str, Any]:
        """One deterministic Parquet file, written with bounded row groups."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path = Path(directory) / "manifest.parquet"
            with pq.ParquetWriter(path, schema, compression="zstd", use_dictionary=False) as writer:
                buffer = []
                for row in rows:
                    buffer.append(row)
                    if len(buffer) == self.resources.batch_size:
                        writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                        buffer.clear()
                if buffer:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
            return self.commit_file(key, path)


@runtime_checkable
class _JournalClaimStore(Protocol):
    @property
    def supports_control_journal(self) -> bool: ...

    def create_control_journal(self, target: StorageLocation, payload: bytes) -> str: ...


@contextmanager
def exclusive_claim(
    store: ArtifactStore, key: str, identity: str, *, append_journal: bool = False
) -> Iterator[Callable[[], None]]:
    """CAS lease with renewal; owner changes fence the final commit."""
    location = store.resolve(key, role=StorageRole.RUN_METADATA)
    owner = uuid.uuid4().hex
    version: str | None = None
    try:
        previous = store.read_control_record(location)
        value = json.loads(previous.payload)
        if value["identity"] != identity:
            raise ValueError("execution identity is already bound to a different plan")
        if value["expires"] > time.time():
            raise ValueError("execution/product is already active")
        version = previous.version
    except StorageNotFoundError:
        pass

    lock = threading.RLock()

    def renew() -> None:
        nonlocal version
        with lock:
            payload = canonical_bytes(
                {"identity": identity, "owner": owner, "expires": time.time() + 120}
            )
            if (
                version is None
                and append_journal
                and isinstance(store, _JournalClaimStore)
                and store.supports_control_journal
            ):
                version = store.create_control_journal(location, payload)
            else:
                version = store.write_control_record(location, payload, expected_version=version)

    renew()
    stopped = threading.Event()
    errors: list[Exception] = []

    def heartbeat() -> None:
        while not stopped.wait(30):
            try:
                renew()
            except Exception as error:
                errors.append(error)
                return

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()

    def assert_owned() -> None:
        with lock:
            current = json.loads(store.read_control_record(location).payload)
            if errors or current["owner"] != owner or current["expires"] <= time.time():
                raise RuntimeError("publication claim ownership was lost")

    try:
        yield assert_owned
        assert_owned()
        if errors:
            raise RuntimeError("publication claim renewal failed") from errors[0]
    finally:
        stopped.set()
        thread.join()
        current = store.read_control_record(location)
        if not errors and current.version == version:
            store.write_control_record(
                location,
                canonical_bytes(
                    {
                        "identity": identity,
                        "owner": owner,
                        "expires": 0,
                    }
                ),
                expected_version=version,
            )
