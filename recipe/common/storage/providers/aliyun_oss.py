"""Alibaba Cloud OSS provider adapter and compatibility surface."""

from __future__ import annotations

import hashlib
import importlib
import io
import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, suppress
from dataclasses import replace
from pathlib import Path
from time import sleep
from typing import Any, BinaryIO, Literal, NoReturn, TypeVar, cast, overload

from recipe.common.storage.config import TransferStorageProfile
from recipe.common.storage.errors import (
    ControlRecordConflictError,
    InvalidStorageLocationError,
    RetryableStorageError,
    StorageDeletionProhibitedError,
    StorageError,
    StorageNotFoundError,
    StoragePermissionError,
    StoragePreconditionFailedError,
    UnsupportedStorageCapabilityError,
)
from recipe.common.storage.models import ByteRange, ControlRecord, StorageLocation
from recipe.common.storage.object import ObjectInfo, ObjectStoreCapabilities, ObjectTransport
from recipe.common.storage.policy import (
    PolicyObjectArtifactStore,
    StoragePolicy,
    validate_dataset_policy_prefixes,
)
from recipe.common.storage.providers._oss_control_journal import (
    JournalState,
    JournalTransport,
    encode_append,
    read_journal,
)
from recipe.common.storage.providers._oss_crc64 import (
    Crc64Update,
    accelerate_response_crc,
    load_crc64_update,
)
from recipe.common.storage.transfer import TransferBudget

_REQUEST_RETRY_DELAYS_SECONDS = (0.05, 0.10)
_T = TypeVar("_T")
_LOGGER = logging.getLogger(__name__)


class OssArtifactStore(PolicyObjectArtifactStore):
    """OSS store with optional fencing for framework-owned Dataset namespaces.

    ``store_relative`` prefixes are anchored at the configured Store root.
    ``dataset_relative`` prefixes may start below a discovered Dataset path when
    one Store intentionally contains multiple Datasets. ``write_prefixes=()`` is
    read-only; ``None`` remains for infrastructure stores that are not
    Dataset-scoped.
    """

    def __init__(
        self,
        root_uri: str,
        *,
        transport: ObjectTransport,
        write_prefixes: Sequence[str] | None = None,
        write_prefix_mode: str = "store_relative",
    ) -> None:
        normalized = validate_dataset_policy_prefixes(
            write_prefixes,
            mode=write_prefix_mode,
        )
        super().__init__(
            root_uri,
            transport=transport,
            scheme="oss",
            policy=StoragePolicy(
                write_prefixes=normalized,
                write_prefix_mode=write_prefix_mode,
                allow_exact_key_delete=False,
            ),
        )

    @property
    def capabilities(self) -> ObjectStoreCapabilities:
        native = super().capabilities
        return ObjectStoreCapabilities(
            multipart_upload=native.multipart_upload,
            conditional_create=native.conditional_create,
            conditional_replace=native.conditional_create,
            server_side_copy=native.server_side_copy,
            content_version=native.content_version,
        )

    def read_control_record(self, target: StorageLocation) -> ControlRecord:
        """Read the latest immutable control-record transition without listing."""

        if isinstance(self._transport, JournalTransport):
            bucket, key = self._coordinates(target)
            state = self._transport.read_control_state(bucket=bucket, key=key)
            if isinstance(state, JournalState):
                return state.record
            current = state
        else:
            current = super().read_control_record(target)
        seen_versions: set[str] = set()
        for _ in range(10_000):
            if current.version in seen_versions:
                raise StorageError(f"OSS control-record transition cycle detected: {target.uri}")
            seen_versions.add(current.version)
            transition = self._control_transition_location(target, current.version)
            try:
                current = super().read_control_record(transition)
            except StorageNotFoundError:
                return current
        raise StorageError(f"OSS control-record transition chain is too long: {target.uri}")

    def write_control_record(
        self,
        target: StorageLocation,
        payload: bytes,
        *,
        expected_version: str | None = None,
    ) -> str:
        """Create a base record or atomically append one expected-version transition.

        Alibaba OSS PutObject does not provide destination If-Match replacement.
        A deterministic create-only transition key gives equivalent single-winner
        compare-and-swap semantics without overwriting or deleting any object.
        """

        self._validate_write_target(target)
        if expected_version is not None and expected_version.startswith("oss-append-v1:"):
            transport = self._journal_transport()
            bucket, key = self._coordinates(target)
            state = transport.read_control_state(bucket=bucket, key=key)
            if not isinstance(state, JournalState) or state.record.version != expected_version:
                raise ControlRecordConflictError(f"control-record version changed for {target.uri}")
            data, version = encode_append(payload, state)
            self._append_journal(target, data, position=state.position, crc64=state.crc64)
            return version
        if expected_version is None:
            return super().write_control_record(target, payload)
        if not isinstance(payload, bytes):
            raise TypeError("control-record payload must be bytes")
        observed = self.read_control_record(target)
        if observed.version != expected_version:
            raise ControlRecordConflictError(f"control-record version changed for {target.uri}")
        transition = self._control_transition_location(target, expected_version)
        try:
            return super().write_control_record(transition, payload)
        except ControlRecordConflictError as error:
            raise ControlRecordConflictError(
                f"control-record version changed for {target.uri}"
            ) from error

    @property
    def supports_control_journal(self) -> bool:
        return (
            isinstance(self._transport, JournalTransport)
            and self._transport.supports_control_journal
        )

    def _journal_transport(self) -> JournalTransport:
        if not self.supports_control_journal:
            raise UnsupportedStorageCapabilityError("OSS transport lacks atomic control append")
        assert isinstance(self._transport, JournalTransport)
        return self._transport

    def create_control_journal(self, target: StorageLocation, payload: bytes) -> str:
        """Opt-in creation only; an existing legacy chain is never converted."""
        data, version = encode_append(payload, None)
        self._append_journal(target, data, position=0, crc64=0)
        return version

    def _append_journal(
        self, target: StorageLocation, data: bytes, *, position: int, crc64: int
    ) -> None:
        self._validate_write_target(target)
        transport = self._journal_transport()
        bucket, key = self._coordinates(target)
        try:
            transport.append_control_bytes(
                bucket=bucket, key=key, payload=data, position=position, crc64=crc64
            )
        except StoragePreconditionFailedError as error:
            raise ControlRecordConflictError(
                f"control-record version changed for {target.uri}"
            ) from error

    def _control_transition_location(
        self,
        target: StorageLocation,
        expected_version: str,
    ) -> StorageLocation:
        version_key = hashlib.sha256(expected_version.encode("utf-8")).hexdigest()
        return self.resolve(
            f"{self._relative_key(target)}.cas/{version_key}.json",
            role=target.role,
        )


class _PermitReleasingReader:
    """Keep one request permit until the streaming OSS response is closed."""

    def __init__(
        self,
        stream: Any,
        permit: AbstractContextManager[None],
        transfer_budget: TransferBudget,
    ) -> None:
        self._stream = stream
        self._permit = permit
        self._transfer_budget = transfer_budget
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        payload = cast(bytes, self._stream.read(size))
        self._transfer_budget.record_downloaded_bytes(len(payload))
        return payload

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._stream.close()
        finally:
            self._permit.__exit__(None, None, None)

    def __enter__(self) -> _PermitReleasingReader:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class _BudgetedUploadBucket:
    """Proxy every SDK multipart call through the shared upload request budget."""

    def __init__(
        self,
        bucket: Any,
        *,
        sdk_module: Any,
        key: str,
        request_with_retries: Callable[..., object],
    ) -> None:
        self._bucket = bucket
        self._sdk = sdk_module
        self._key = key
        self._request_with_retries = request_with_retries

    def upload_part(
        self, key: str, upload_id: str, part_number: int, data: Any, **kwargs: Any
    ) -> object:
        adapter_type = getattr(self._sdk, "SizedFileAdapter", None)
        if adapter_type is not None and isinstance(data, adapter_type):
            stream = data.file_object
            start = stream.tell()
            remaining = data.size - data.offset

            def body() -> Any:
                # SDK adapters consume both the file cursor and their own offset.
                stream.seek(start)
                return adapter_type(stream, remaining)

        elif isinstance(data, bytes):

            def body() -> Any:
                return data

        elif hasattr(data, "seek") and hasattr(data, "tell"):
            start = data.tell()

            def body() -> Any:
                data.seek(start)
                return data

        else:
            raise UnsupportedStorageCapabilityError("multipart upload requires a replayable body")
        return self._request_with_retries(
            lambda: self._bucket.upload_part(key, upload_id, part_number, body(), **kwargs),
            operation="MULTIPART_UPLOAD_PART",
            key=self._key,
            upload=True,
        )

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._bucket, name)
        if not callable(attribute):
            return attribute

        def call(*args: object, **kwargs: object) -> object:
            return self._request_with_retries(
                lambda: attribute(*args, **kwargs),
                operation=f"MULTIPART_{name.upper()}",
                key=self._key,
                upload=True,
            )

        return call


class AliyunOss2Transport:
    """Adapter for the optional ``oss2`` SDK without leaking SDK types upstream."""

    def __init__(
        self,
        bucket_client: Any,
        *,
        sdk_module: Any,
        conditional_replace: bool = False,
        control_journal: bool = False,
        multipart_threshold_bytes: int = 100 * 1024 * 1024,
        multipart_checkpoint_root: str | Path | None = None,
        transfer_budget: TransferBudget | None = None,
    ) -> None:
        if multipart_threshold_bytes <= 0:
            raise ValueError("multipart_threshold_bytes must be positive")
        if control_journal and getattr(bucket_client, "enable_crc", None) is not True:
            raise ValueError("OSS control journals require SDK CRC validation")
        self._bucket = bucket_client
        self._control_journal = control_journal
        self._crc64_update: Crc64Update | None = None
        self._oss2 = sdk_module
        self._multipart_threshold_bytes = multipart_threshold_bytes
        self._multipart_checkpoint_root = (
            None
            if multipart_checkpoint_root is None
            else Path(multipart_checkpoint_root).expanduser().resolve(strict=False)
        )
        self._owns_transfer_budget = transfer_budget is None
        self._closed = False
        self._transfer_budget = (
            TransferBudget(TransferStorageProfile()) if transfer_budget is None else transfer_budget
        )
        self._capabilities = ObjectStoreCapabilities(
            multipart_upload=True,
            conditional_create=True,
            conditional_replace=conditional_replace,
            server_side_copy=True,
            content_version=True,
        )

    @classmethod
    def from_credentials(
        cls,
        *,
        endpoint: str,
        bucket: str,
        access_key_id: str,
        access_key_secret: str,
        security_token: str | None = None,
        conditional_replace: bool = False,
        multipart_threshold_bytes: int = 100 * 1024 * 1024,
        multipart_checkpoint_root: str | Path | None = None,
        transfer_budget: TransferBudget | None = None,
    ) -> AliyunOss2Transport:
        """Build an SDK client from explicit runtime credentials, never from ArtifactRef."""

        try:
            oss2 = importlib.import_module("oss2")
        except ImportError as error:
            raise UnsupportedStorageCapabilityError(
                "Alibaba OSS support requires the optional 'oss' dependency"
            ) from error
        if security_token is None:
            auth = oss2.Auth(access_key_id, access_key_secret)
        else:
            auth = oss2.StsAuth(access_key_id, access_key_secret, security_token)
        profile = TransferStorageProfile() if transfer_budget is None else transfer_budget.profile
        # Retain every admitted connection across batches; a smaller SDK pool discards
        # connections and repeatedly reloads TLS trust roots on the next batch.
        session = oss2.Session(pool_size=profile.max_concurrent_requests)
        bucket_client = oss2.Bucket(auth, endpoint, bucket, session=session)
        transport = cls(
            bucket_client,
            sdk_module=oss2,
            conditional_replace=conditional_replace,
            control_journal=getattr(oss2, "__version__", None) == "2.19.1",
            multipart_threshold_bytes=multipart_threshold_bytes,
            multipart_checkpoint_root=multipart_checkpoint_root,
            transfer_budget=transfer_budget,
        )
        if getattr(oss2, "__version__", None) == "2.19.1":
            transport._crc64_update = load_crc64_update()
        return transport

    @property
    def capabilities(self) -> ObjectStoreCapabilities:
        return self._capabilities

    def close(self, *, wait: bool = True) -> None:
        """Close only the fallback budget created by this transport."""

        if self._owns_transfer_budget and not self._closed:
            self._closed = True
            self._transfer_budget.close(wait=wait)

    def head_object(self, *, bucket: str, key: str) -> ObjectInfo:
        self._require_bucket(bucket)
        result = self._request_with_retries(
            lambda: self._bucket.head_object(key),
            operation="HEAD",
            key=key,
        )
        headers = self._normalized_headers(result.headers)
        metadata = {
            name.removeprefix("x-oss-meta-"): value
            for name, value in headers.items()
            if name.startswith("x-oss-meta-")
        }
        etag = self._result_etag(result)
        if not etag:
            raise StorageError(f"OSS HEAD returned no ETag for key {key!r}")
        return ObjectInfo(
            size_bytes=int(result.content_length),
            etag=etag,
            metadata=metadata,
        )

    def list_common_prefixes(
        self,
        *,
        bucket: str,
        key_prefix: str,
        delimiter: str,
    ) -> tuple[str, ...]:
        """List immediate OSS child prefixes with provider pagination hidden."""

        self._require_bucket(bucket)
        prefixes: set[str] = set()
        marker = ""
        while True:

            def list_page(current_marker: str = marker) -> Any:
                return self._bucket.list_objects(
                    prefix=key_prefix,
                    delimiter=delimiter,
                    marker=current_marker,
                    max_keys=1000,
                )

            result = self._request_with_retries(
                list_page,
                operation="LIST",
                key=key_prefix,
            )
            prefixes.update(str(prefix) for prefix in result.prefix_list)
            if not result.is_truncated:
                break
            next_marker = str(result.next_marker)
            if not next_marker or next_marker == marker:
                raise StorageError(
                    f"OSS LIST returned an invalid next marker for prefix {key_prefix!r}"
                )
            marker = next_marker
        return tuple(sorted(prefixes))

    def open_object(
        self,
        *,
        bucket: str,
        key: str,
        byte_range: ByteRange | None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        self._require_bucket(bucket)
        sdk_range = None if byte_range is None else (byte_range.start, byte_range.end - 1)
        headers = None if expected_version is None else {"If-Match": expected_version}

        def get_object() -> Any:
            result = self._bucket.get_object(key, byte_range=sdk_range, headers=headers)
            try:
                self._validate_get_response(
                    result,
                    key=key,
                    byte_range=byte_range,
                    expected_version=expected_version,
                )
                if self._crc64_update is not None:
                    accelerate_response_crc(result, self._oss2, self._crc64_update)
            except BaseException:
                result.close()
                raise
            return result

        result, permit = self._request_with_retries(
            get_object,
            operation="GET",
            key=key,
            retain_permit=True,
        )
        return cast(
            BinaryIO,
            _PermitReleasingReader(result, permit, self._transfer_budget),
        )

    def read_control_object(self, *, bucket: str, key: str) -> ControlRecord:
        """Read each CAS link fully, using the GET response's own version token."""
        with self.open_object(bucket=bucket, key=key, byte_range=None) as stream:
            version = self._result_etag(stream)
            length = getattr(stream, "content_length", None)
            if not version or type(length) is not int or length < 0:
                raise StorageError(f"OSS control GET returned invalid metadata for key {key!r}")
            payload = stream.read()
            if len(payload) != length:
                raise StorageError(f"OSS control GET returned a truncated payload for key {key!r}")
            return ControlRecord(payload=payload, version=version)

    @property
    def supports_control_journal(self) -> bool:
        return self._control_journal

    def read_control_state(self, *, bucket: str, key: str) -> ControlRecord | JournalState:
        with self.open_object(bucket=bucket, key=key, byte_range=None) as stream:
            version = self._result_etag(stream)
            length = getattr(stream, "content_length", None)
            if not version or type(length) is not int or length < 0:
                raise StorageError(f"OSS control GET returned invalid metadata for key {key!r}")
            headers = self._normalized_headers(getattr(stream, "headers", {}))
            if headers.get("x-oss-object-type") == "Appendable":
                state = read_journal(stream, length)
                server_crc = getattr(stream, "server_crc", None)
                client_crc = getattr(stream, "client_crc", None)
                if (
                    type(server_crc) is not int
                    or type(client_crc) is not int
                    or not 0 <= server_crc < 2**64
                    or client_crc != server_crc
                ):
                    raise StorageError(f"OSS control journal CRC64 differs for key {key!r}")
                return replace(state, crc64=server_crc)
            payload = stream.read()
            if len(payload) != length:
                raise StorageError(f"OSS control GET returned a truncated payload for key {key!r}")
            return ControlRecord(payload=payload, version=version)

    def append_control_bytes(
        self, *, bucket: str, key: str, payload: bytes, position: int, crc64: int
    ) -> None:
        self._require_bucket(bucket)
        if not self.supports_control_journal:
            raise UnsupportedStorageCapabilityError("OSS transport lacks atomic control append")
        if (
            type(position) is not int
            or position < 0
            or type(crc64) is not int
            or not 0 <= crc64 < 2**64
        ):
            raise ValueError("invalid OSS control append position/CRC64")
        # Retrying the same position can never append twice. An ambiguous successful
        # request followed by a conflict fails closed; it is not silently accepted.
        result = self._request_with_retries(
            lambda: self._bucket.append_object(
                key,
                position,
                payload,
                init_crc=crc64,
                headers={"Content-MD5": self._oss2.utils.content_md5(payload)},
            ),
            operation="APPEND",
            key=key,
            upload=True,
        )
        if (
            type(result.next_position) is not int
            or result.next_position != position + len(payload)
            or type(result.crc) is not int
            or not 0 <= result.crc < 2**64
        ):
            raise StorageError(f"OSS control append returned invalid metadata for key {key!r}")
        self._transfer_budget.record_uploaded_bytes(len(payload))

    @property
    def transfer_budget(self) -> TransferBudget:
        return self._transfer_budget

    def upload_file(
        self,
        *,
        bucket: str,
        key: str,
        local_path: Path,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
    ) -> str:
        self._require_bucket(bucket)
        headers = self._metadata_headers(metadata)
        if forbid_overwrite:
            headers["x-oss-forbid-overwrite"] = "true"
        try:
            if local_path.stat().st_size >= self._multipart_threshold_bytes:
                if self._multipart_checkpoint_root is None:
                    raise UnsupportedStorageCapabilityError(
                        "resumable OSS upload requires multipart_checkpoint_root "
                        "on writable worker scratch"
                    )
                checkpoint_store = self._oss2.ResumableStore(
                    root=str(self._multipart_checkpoint_root)
                )
                multipart_threads = self._transfer_budget.profile.multipart_upload_threads
                result = self._oss2.resumable_upload(
                    _BudgetedUploadBucket(
                        self._bucket,
                        sdk_module=self._oss2,
                        key=key,
                        request_with_retries=self._request_with_retries,
                    ),
                    key,
                    str(local_path),
                    store=checkpoint_store,
                    headers=headers,
                    multipart_threshold=self._multipart_threshold_bytes,
                    num_threads=multipart_threads,
                )
            else:
                result = self._request_with_retries(
                    lambda: self._result_etag(
                        self._bucket.put_object_from_file(key, str(local_path), headers=headers)
                    ),
                    operation="PUT",
                    key=key,
                    upload=True,
                    retry_confirmation=lambda: self._confirm_uploaded_file(
                        bucket,
                        key,
                        size_bytes=local_path.stat().st_size,
                        sha256=metadata.get("sha256"),
                    ),
                )
        except Exception as error:
            self._raise_normalized(error, operation="PUT", key=key)
        self._transfer_budget.record_uploaded_bytes(local_path.stat().st_size)
        return result if isinstance(result, str) else self._result_etag(result)

    def put_bytes(
        self,
        *,
        bucket: str,
        key: str,
        payload: bytes,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
        expected_etag: str | None,
    ) -> str:
        self._require_bucket(bucket)
        if expected_etag is not None and not self.capabilities.conditional_replace:
            raise UnsupportedStorageCapabilityError(
                "this OSS endpoint has not qualified conditional PUT replacement"
            )
        headers = self._metadata_headers(metadata)
        if forbid_overwrite:
            headers["x-oss-forbid-overwrite"] = "true"
        if expected_etag is not None:
            headers["If-Match"] = expected_etag
        try:
            result = self._request_with_retries(
                lambda: self._bucket.put_object(key, payload, headers=headers),
                operation="PUT",
                key=key,
                upload=True,
            )
        except Exception as error:
            self._raise_normalized(error, operation="PUT", key=key)
        self._transfer_budget.record_uploaded_bytes(len(payload))
        return self._result_etag(result)

    def copy_object(
        self,
        *,
        source_bucket: str,
        source_key: str,
        target_bucket: str,
        target_key: str,
        metadata: Mapping[str, str],
        forbid_overwrite: bool,
    ) -> str:
        self._require_bucket(target_bucket)
        headers = self._metadata_headers(metadata)
        headers["x-oss-metadata-directive"] = "REPLACE"
        if forbid_overwrite:
            headers["x-oss-forbid-overwrite"] = "true"
        try:
            result = self._request_with_retries(
                lambda: self._bucket.copy_object(
                    source_bucket,
                    source_key,
                    target_key,
                    headers=headers,
                ),
                operation="COPY",
                key=target_key,
                upload=True,
            )
        except Exception as error:
            self._raise_normalized(error, operation="COPY", key=target_key)
        return self._result_etag(result)

    def delete_object(self, *, bucket: str, key: str) -> None:
        del bucket, key
        raise StorageDeletionProhibitedError(
            "Alibaba OSS object deletion is prohibited by framework policy"
        )

    def probe_multipart(self, *, bucket: str, key: str, payload: bytes) -> None:
        self._require_bucket(bucket)
        upload_id: str | None = None
        aborted_key = f"{key}.abort"
        abort_upload_id: str | None = None
        try:
            initiated = self._request_with_retries(
                lambda: self._bucket.init_multipart_upload(key),
                operation="MULTIPART_INIT",
                key=key,
                upload=True,
            )
            upload_id = str(initiated.upload_id)
            uploaded = self._request_with_retries(
                lambda: self._bucket.upload_part(key, upload_id, 1, io.BytesIO(payload)),
                operation="MULTIPART_PART",
                key=key,
                upload=True,
            )
            part = self._oss2.models.PartInfo(1, uploaded.etag, size=len(payload))
            self._request_with_retries(
                lambda: self._bucket.complete_multipart_upload(
                    key,
                    upload_id,
                    [part],
                    headers={"x-oss-forbid-overwrite": "true"},
                ),
                operation="MULTIPART_COMPLETE",
                key=key,
                upload=True,
            )
            self._transfer_budget.record_uploaded_bytes(len(payload))
            upload_id = None

            aborted = self._request_with_retries(
                lambda: self._bucket.init_multipart_upload(aborted_key),
                operation="MULTIPART_INIT",
                key=aborted_key,
                upload=True,
            )
            abort_upload_id = str(aborted.upload_id)
            self._request_with_retries(
                lambda: self._bucket.abort_multipart_upload(aborted_key, abort_upload_id),
                operation="MULTIPART_ABORT",
                key=aborted_key,
                upload=True,
            )
            abort_upload_id = None
        except Exception as error:
            if upload_id is not None:
                with suppress(Exception), self._transfer_budget.request(upload=True):
                    self._bucket.abort_multipart_upload(key, upload_id)
            if abort_upload_id is not None:
                with suppress(Exception), self._transfer_budget.request(upload=True):
                    self._bucket.abort_multipart_upload(aborted_key, abort_upload_id)
            self._raise_normalized(error, operation="MULTIPART", key=key)

    def _require_bucket(self, bucket: str) -> None:
        configured = str(getattr(self._bucket, "bucket_name", ""))
        if configured and configured != bucket:
            raise InvalidStorageLocationError(
                f"SDK client is bound to bucket {configured!r}, not {bucket!r}"
            )

    @staticmethod
    def _metadata_headers(metadata: Mapping[str, str]) -> dict[str, str]:
        return {f"x-oss-meta-{key.lower()}": value for key, value in metadata.items()}

    @staticmethod
    def _normalized_headers(headers: Mapping[str, object]) -> dict[str, str]:
        return {str(key).lower(): str(value) for key, value in headers.items()}

    @staticmethod
    def _result_etag(result: Any) -> str:
        etag = getattr(result, "etag", None)
        if etag is None:
            headers = getattr(result, "headers", {})
            etag = headers.get("ETag", headers.get("etag", ""))
        return etag.strip().strip('"').strip() if isinstance(etag, str) else ""

    def _validate_get_response(
        self,
        result: Any,
        *,
        key: str,
        byte_range: ByteRange | None,
        expected_version: str | None,
    ) -> None:
        status = getattr(result, "status", getattr(result, "status_code", None))
        expected_status = 200 if byte_range is None else 206
        if status != expected_status:
            raise StorageError(
                f"OSS GET returned status {status!r}, expected {expected_status} for key {key!r}"
            )
        observed_version = self._result_etag(result)
        if expected_version is not None and observed_version != expected_version:
            raise StoragePreconditionFailedError(
                f"OSS GET returned version {observed_version!r}, expected "
                f"{expected_version!r} for key {key!r}"
            )
        if byte_range is None:
            return
        headers = self._normalized_headers(getattr(result, "headers", {}))
        observed_content_range = headers.get("content-range")
        expected_prefix = f"bytes {byte_range.start}-{byte_range.end - 1}/"
        try:
            total_size = int((observed_content_range or "").removeprefix(expected_prefix))
        except ValueError:
            total_size = -1
        if (
            observed_content_range is None
            or not observed_content_range.startswith(expected_prefix)
            or total_size < byte_range.end
        ):
            raise StorageError(
                "OSS range GET returned invalid Content-Range: "
                f"expected bytes {byte_range.start}-{byte_range.end - 1}/*, "
                f"observed {observed_content_range!r} for key {key!r}"
            )

    @overload
    def _request_with_retries(
        self,
        operation_call: Callable[[], _T],
        *,
        operation: str,
        key: str,
        upload: bool = False,
        retain_permit: Literal[False] = False,
        retry_confirmation: Callable[[], _T | None] | None = None,
    ) -> _T: ...

    @overload
    def _request_with_retries(
        self,
        operation_call: Callable[[], _T],
        *,
        operation: str,
        key: str,
        upload: bool = False,
        retain_permit: Literal[True],
        retry_confirmation: Callable[[], _T | None] | None = None,
    ) -> tuple[_T, AbstractContextManager[None]]: ...

    def _request_with_retries(
        self,
        operation_call: Callable[[], _T],
        *,
        operation: str,
        key: str,
        upload: bool = False,
        retain_permit: bool = False,
        retry_confirmation: Callable[[], _T | None] | None = None,
    ) -> _T | tuple[_T, AbstractContextManager[None]]:
        for attempt in range(len(_REQUEST_RETRY_DELAYS_SECONDS) + 1):
            permit = self._transfer_budget.request(upload=upload)
            permit.__enter__()
            try:
                result = operation_call()
            except BaseException as error:
                permit.__exit__(type(error), error, error.__traceback__)
                if not isinstance(error, Exception):
                    raise
                normalized = self._normalized_exception(error, operation=operation, key=key)
                if not isinstance(normalized, RetryableStorageError) or attempt >= len(
                    _REQUEST_RETRY_DELAYS_SECONDS
                ):
                    raise normalized from error
                if retry_confirmation is not None:
                    confirmed = retry_confirmation()
                    if confirmed is not None:
                        return confirmed
                self._transfer_budget.record_retry()
                sleep(_REQUEST_RETRY_DELAYS_SECONDS[attempt])
                continue
            if retain_permit:
                return result, permit
            permit.__exit__(None, None, None)
            return result
        raise AssertionError("unreachable OSS request retry state")

    def _confirm_uploaded_file(
        self,
        bucket: str,
        key: str,
        *,
        size_bytes: int,
        sha256: str | None,
    ) -> str | None:
        if sha256 is None:
            return None
        try:
            observed = self.head_object(bucket=bucket, key=key)
        except (StorageNotFoundError, RetryableStorageError) as error:
            _LOGGER.debug(
                "upload confirmation unavailable bucket=%s key=%s reason=%s",
                bucket,
                key,
                type(error).__name__,
            )
            return None
        metadata = {name.lower(): value for name, value in observed.metadata.items()}
        if observed.size_bytes == size_bytes and metadata.get("sha256") == sha256:
            return observed.etag
        return None

    def _raise_normalized(self, error: Exception, *, operation: str, key: str) -> NoReturn:
        raise self._normalized_exception(error, operation=operation, key=key) from error

    def _normalized_exception(
        self,
        error: Exception,
        *,
        operation: str,
        key: str,
    ) -> StorageError:
        if isinstance(error, StorageError):
            return error
        status = getattr(error, "status", getattr(error, "status_code", None))
        self._transfer_budget.record_response_status(status if isinstance(status, int) else None)
        details = getattr(error, "details", None)
        code_value = getattr(error, "code", "")
        if not code_value and isinstance(details, Mapping):
            code_value = details.get("Code", "")
        code = str(code_value)
        request_id_value = getattr(error, "request_id", "")
        if not request_id_value and isinstance(details, Mapping):
            request_id_value = details.get("RequestId", "")
        context = []
        if status is not None:
            context.append(f"status={status}")
        if code:
            context.append(f"code={code}")
        if request_id_value:
            context.append(f"request_id={request_id_value}")
        suffix = f" ({', '.join(context)})" if context else ""
        message = f"OSS {operation} failed for key {key!r}{suffix}"
        sdk_exceptions = getattr(self._oss2, "exceptions", None)
        retryable_sdk_types = tuple(
            exception_type
            for name in ("ClientError", "RequestError", "InconsistentError")
            if isinstance(
                exception_type := getattr(sdk_exceptions, name, None),
                type,
            )
        )
        if retryable_sdk_types and isinstance(error, retryable_sdk_types):
            return RetryableStorageError(message)
        if status in {-1, -2, -3}:
            return RetryableStorageError(message)
        if isinstance(error, (TimeoutError, ConnectionError)):
            return RetryableStorageError(message)
        if isinstance(error, PermissionError):
            return StoragePermissionError(message)
        if status == 404 or code in {"NoSuchKey", "NoSuchObject"}:
            return StorageNotFoundError(message)
        if status in {401, 403} or code in {"AccessDenied", "InvalidAccessKeyId"}:
            return StoragePermissionError(message)
        if status in {409, 412} or code in {"FileAlreadyExists", "PreconditionFailed"}:
            return StoragePreconditionFailedError(message)
        if status in {429, 500, 502, 503, 504} or code in {
            "RequestTimeout",
            "ServiceUnavailable",
            "SlowDown",
        }:
            return RetryableStorageError(message)
        return StorageError(message)
