"""Environment qualification probes for NAS and object stores."""

from __future__ import annotations

import base64
import logging
import os
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.base import ArtifactStore
from recipe.common.storage.errors import (
    ControlRecordConflictError,
    StorageError,
    UnsupportedStorageCapabilityError,
)
from recipe.common.storage.models import (
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
    VerificationLevel,
)
from recipe.common.storage.protocols import MultipartProbeStore, ObjectPrimitiveStore
from recipe.common.storage.providers.posix import PosixArtifactStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class NasProbeRecord:
    """Portable record passed from one NAS probe participant to another."""

    root_uri: str
    location: StorageLocation
    payload: bytes
    version: str

    def to_dict(self) -> dict[str, object]:
        """Serialize the record for process or node transport."""

        return {
            "location": self.location.to_dict(),
            "payload_base64": base64.b64encode(self.payload).decode("ascii"),
            "root_uri": self.root_uri,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> NasProbeRecord:
        """Restore a record received from another probe participant."""

        root_uri = raw.get("root_uri")
        version = raw.get("version")
        payload_base64 = raw.get("payload_base64")
        location_raw = raw.get("location")
        if not isinstance(root_uri, str) or not root_uri:
            raise ValueError("NAS probe root_uri must be a non-empty string")
        if not isinstance(version, str) or not version:
            raise ValueError("NAS probe version must be a non-empty string")
        if not isinstance(payload_base64, str):
            raise ValueError("NAS probe payload_base64 must be a string")
        if not isinstance(location_raw, Mapping):
            raise ValueError("NAS probe location must be a mapping")
        try:
            payload = base64.b64decode(payload_base64, validate=True)
        except ValueError as error:
            raise ValueError("NAS probe payload_base64 is invalid") from error
        return cls(
            root_uri=root_uri,
            location=StorageLocation.from_dict(location_raw),
            payload=payload,
            version=version,
        )


@dataclass(frozen=True, slots=True)
class ObjectProbeResult:
    """Capabilities and exact-key checks observed during object-store qualification."""

    multipart_upload: bool
    conditional_create: bool
    conditional_replace: bool
    server_side_copy: bool
    probe_prefix_uri: str
    retained_object_count: int


def create_nas_probe(store: PosixArtifactStore) -> NasProbeRecord:
    """Create and atomically replace a probe record on the designated writer node."""

    if store.scope is not StorageScope.CLUSTER_SHARED:
        raise ValueError("NAS qualification requires a cluster_shared POSIX store")
    probe_id = uuid.uuid4().hex
    target = store.resolve(
        f".curator-probes/{probe_id}/visibility.bin",
        role=StorageRole.RUN_METADATA,
    )
    try:
        first_payload = os.urandom(64)
        first_version = store.write_control_record(target, first_payload)
        payload = os.urandom(97)
        version = store.write_control_record(target, payload, expected_version=first_version)
        try:
            store.write_control_record(target, b"stale", expected_version=first_version)
        except ControlRecordConflictError:
            pass
        else:
            raise StorageError("NAS control-record compare-and-swap accepted a stale version")
        return NasProbeRecord(
            root_uri=store.root_uri,
            location=target,
            payload=payload,
            version=version,
        )
    except BaseException:
        try:
            _remove_nas_probe_artifacts(
                store,
                target,
                reason="failed NAS qualification probe cleanup",
            )
        except Exception as cleanup_error:  # noqa: BLE001
            logger.warning(
                "failed to clean NAS qualification probe target %s: %s",
                target.uri,
                cleanup_error,
            )
        raise


def observe_nas_probe(store: PosixArtifactStore, probe: NasProbeRecord) -> None:
    """Validate exact-path close-to-open visibility from another participant node."""

    if store.scope is not StorageScope.CLUSTER_SHARED:
        raise ValueError("NAS qualification requires a cluster_shared POSIX store")
    if store.root_uri != probe.root_uri:
        raise StorageError(
            "NAS nodes resolved different canonical roots: "
            f"{store.root_uri!r} != {probe.root_uri!r}"
        )
    observed = store.read_control_record(probe.location)
    if observed.payload != probe.payload or observed.version != probe.version:
        raise StorageError("NAS probe bytes or version differ across participants")
    stat = store.stat(probe.location)
    if stat.size_bytes != len(probe.payload):
        raise StorageError("NAS probe stat size differs across participants")


def remove_nas_probe(store: PosixArtifactStore, probe: NasProbeRecord) -> None:
    """Remove a completed NAS probe after all observer nodes have finished."""

    _remove_nas_probe_artifacts(
        store,
        probe.location,
        reason="nas qualification probe cleanup",
    )


def _remove_nas_probe_artifacts(
    store: PosixArtifactStore,
    location: StorageLocation,
    *,
    reason: str,
) -> None:
    """Remove a quiescent probe target, its lock inode, and empty probe directories."""

    store.remove(location, reason=reason)
    target_path = Path(unquote(urlsplit(location.uri).path))
    lock_path = target_path.with_name(f".{target_path.name}.lock")
    lock_path.unlink(missing_ok=True)
    for directory in (target_path.parent, target_path.parent.parent):
        try:
            directory.rmdir()
        except FileNotFoundError:
            continue
        except OSError:
            break


def probe_object_store(
    store: ArtifactStore,
    *,
    require_conditional_replace: bool = True,
    require_server_side_copy: bool = True,
) -> ObjectProbeResult:
    """Exercise exact PUT/HEAD/GET/COPY/CAS/DELETE below a temporary object prefix."""

    if store.backend is not StorageBackend.OBJECT or not isinstance(store, ObjectPrimitiveStore):
        raise UnsupportedStorageCapabilityError(
            "object-store qualification requires provider primitive capabilities"
        )
    if not isinstance(store, MultipartProbeStore):
        raise UnsupportedStorageCapabilityError(
            "object-store qualification requires multipart probing"
        )
    capabilities = store.capabilities
    if not capabilities.conditional_create:
        raise UnsupportedStorageCapabilityError("object-store conditional creation is unavailable")
    if not capabilities.multipart_upload:
        raise UnsupportedStorageCapabilityError("object-store multipart upload is unavailable")
    if require_conditional_replace and not capabilities.conditional_replace:
        raise UnsupportedStorageCapabilityError(
            "object-store conditional replacement is unavailable"
        )
    if require_server_side_copy and not capabilities.server_side_copy:
        raise UnsupportedStorageCapabilityError("object-store server-side copy is unavailable")

    probe_id = uuid.uuid4().hex
    source = store.resolve(
        f".curator-probes/{probe_id}/source.bin",
        role=StorageRole.ARTIFACT,
    )
    copied = store.resolve(
        f".curator-probes/{probe_id}/copied.bin",
        role=StorageRole.ARTIFACT,
    )
    control = store.resolve(
        f".curator-probes/{probe_id}/control.json",
        role=StorageRole.RELEASE_CATALOG,
    )
    multipart = store.resolve(
        f".curator-probes/{probe_id}/multipart.bin",
        role=StorageRole.ARTIFACT,
    )
    created = []
    with tempfile.NamedTemporaryFile(mode="wb", delete=False) as stream:
        local_path = Path(stream.name)
        stream.write(os.urandom(256))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        identity = compute_file_identity(local_path)
        source_ref = store.commit_file(local_path, source, identity, kind="probe")
        created.append(source)
        verification = store.verify(source_ref, level=VerificationLevel.CONTENT)
        if not verification.valid:
            raise StorageError(f"object-store probe verification failed: {verification.message}")
        if capabilities.server_side_copy:
            copied_ref = store.copy_committed(source_ref, copied, identity, kind="probe-copy")
            created.append(copied)
            copied_verification = store.verify(copied_ref, level=VerificationLevel.CONTENT)
            if not copied_verification.valid:
                raise StorageError(
                    "object-store server-side copy verification failed: "
                    f"{copied_verification.message}"
                )
        multipart_payload = os.urandom(193)
        store.probe_multipart(multipart, multipart_payload)
        created.append(multipart)
        first_version = store.write_control_record(control, b'{"generation":1}\n')
        created.append(control)
        if capabilities.conditional_replace:
            second_version = store.write_control_record(
                control,
                b'{"generation":2}\n',
                expected_version=first_version,
            )
            record = store.read_control_record(control)
            if record.version != second_version:
                raise StorageError("object-store control-record CAS returned a stale version")
            try:
                store.write_control_record(
                    control,
                    b'{"generation":3}\n',
                    expected_version=first_version,
                )
            except ControlRecordConflictError:
                pass
            else:
                raise StorageError(
                    "object-store control-record compare-and-swap accepted a stale version"
                )
        return ObjectProbeResult(
            multipart_upload=capabilities.multipart_upload,
            conditional_create=capabilities.conditional_create,
            conditional_replace=capabilities.conditional_replace,
            server_side_copy=capabilities.server_side_copy,
            probe_prefix_uri=source.uri.rsplit("/", 1)[0],
            retained_object_count=len(created),
        )
    finally:
        local_path.unlink(missing_ok=True)
        if created:
            logger.info(
                "object-store qualification retained %d create-only probe objects under %s; "
                "framework policy prohibits object deletion",
                len(created),
                created[0].uri.rsplit("/", 1)[0],
            )


# Compatibility names retained for callers of the first Alibaba OSS implementation.
OssProbeResult = ObjectProbeResult
probe_oss_store = probe_object_store
