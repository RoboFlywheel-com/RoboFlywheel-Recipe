"""Secret-free provider qualification receipts and per-Run smoke checks."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.base import ArtifactStore
from recipe.common.storage.capabilities import StoreCapability
from recipe.common.storage.errors import (
    StorageConfigurationError,
    StorageError,
    UnsupportedStorageCapabilityError,
)
from recipe.common.storage.models import StorageBackend, StorageRole, VerificationLevel
from recipe.common.storage.protocols import PrefixDiscoveryStore

if TYPE_CHECKING:
    from collections.abc import Mapping

    from recipe.common.storage.outputs import ResolvedOutputPlan, StoreDescriptor
    from recipe.common.storage.registry import StoreSet

QUALIFICATION_RECEIPT_SCHEMA_VERSION = "1"
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class QualificationReceipt:
    schema_version: str
    provider: str
    contract_id: str
    implementation_version: str
    root_identity: str
    capability_fingerprint: str
    policy_fingerprint: str
    provider_profile_fingerprint: str
    probes: Mapping[str, bool]
    issued_at: str

    def __post_init__(self) -> None:
        if self.schema_version != QUALIFICATION_RECEIPT_SCHEMA_VERSION:
            raise StorageConfigurationError("unsupported qualification receipt schema version")
        for name in (
            "provider",
            "contract_id",
            "implementation_version",
            "root_identity",
            "capability_fingerprint",
            "policy_fingerprint",
            "provider_profile_fingerprint",
            "issued_at",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise StorageConfigurationError(f"qualification receipt {name} must be non-empty")
        if not isinstance(self.probes, dict) and not hasattr(self.probes, "items"):
            raise StorageConfigurationError("qualification receipt probes must be a mapping")
        normalized: dict[str, bool] = {}
        for name, result in self.probes.items():
            if not isinstance(name, str) or not name or not isinstance(result, bool):
                raise StorageConfigurationError(
                    "qualification receipt probes must map names to booleans"
                )
            normalized[name] = result
        object.__setattr__(self, "probes", MappingProxyType(normalized))
        _parse_time(self.issued_at)

    @classmethod
    def issue(
        cls,
        descriptor: StoreDescriptor,
        *,
        probes: Mapping[str, bool],
        issued_at: datetime | None = None,
    ) -> QualificationReceipt:
        now = (
            datetime.now(timezone.utc) if issued_at is None else issued_at.astimezone(timezone.utc)
        )
        return cls(
            schema_version=QUALIFICATION_RECEIPT_SCHEMA_VERSION,
            provider=descriptor.provider,
            contract_id=descriptor.contract_id,
            implementation_version=descriptor.implementation_version,
            root_identity=redacted_root_identity(descriptor.canonical_root),
            capability_fingerprint=capability_fingerprint(descriptor.capabilities),
            policy_fingerprint=descriptor.policy_fingerprint,
            provider_profile_fingerprint=descriptor.provider_profile_fingerprint,
            probes=probes,
            issued_at=now.isoformat().replace("+00:00", "Z"),
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> QualificationReceipt:
        expected = {
            "schema_version",
            "provider",
            "contract_id",
            "implementation_version",
            "root_identity",
            "capability_fingerprint",
            "policy_fingerprint",
            "provider_profile_fingerprint",
            "probes",
            "issued_at",
        }
        unknown = sorted(set(raw) - expected)
        if unknown:
            raise StorageConfigurationError(
                "qualification receipt has unknown fields: " + ", ".join(unknown)
            )
        probes = raw.get("probes")
        if not hasattr(probes, "items"):
            raise StorageConfigurationError("qualification receipt probes must be a mapping")
        strings = {name: raw.get(name) for name in expected - {"probes"}}
        if any(not isinstance(value, str) for value in strings.values()):
            raise StorageConfigurationError("qualification receipt identity fields must be strings")
        return cls(probes=probes, **strings)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "provider": self.provider,
            "contract_id": self.contract_id,
            "implementation_version": self.implementation_version,
            "root_identity": self.root_identity,
            "capability_fingerprint": self.capability_fingerprint,
            "policy_fingerprint": self.policy_fingerprint,
            "provider_profile_fingerprint": self.provider_profile_fingerprint,
            "probes": dict(sorted(self.probes.items())),
            "issued_at": self.issued_at,
        }

    def validate(
        self,
        descriptor: StoreDescriptor,
        *,
        required_probes: frozenset[str],
        max_age_seconds: int,
        now: datetime | None = None,
    ) -> None:
        if max_age_seconds <= 0:
            raise StorageConfigurationError("qualification receipt expiry must be positive")
        expected = {
            "provider": descriptor.provider,
            "contract_id": descriptor.contract_id,
            "implementation_version": descriptor.implementation_version,
            "root_identity": redacted_root_identity(descriptor.canonical_root),
            "capability_fingerprint": capability_fingerprint(descriptor.capabilities),
            "policy_fingerprint": descriptor.policy_fingerprint,
            "provider_profile_fingerprint": descriptor.provider_profile_fingerprint,
        }
        mismatches = [name for name, value in expected.items() if getattr(self, name) != value]
        if mismatches:
            raise StorageConfigurationError(
                "qualification receipt identity mismatch: " + ", ".join(sorted(mismatches))
            )
        issued = _parse_time(self.issued_at)
        current = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
        if issued > current or current - issued > timedelta(seconds=max_age_seconds):
            raise StorageConfigurationError("qualification receipt is expired or future-dated")
        missing = sorted(name for name in required_probes if self.probes.get(name) is not True)
        if missing:
            raise StorageConfigurationError(
                "qualification receipt lacks successful required probes: " + ", ".join(missing)
            )


@dataclass(frozen=True, slots=True)
class StorageSmokeResult:
    store_name: str
    root_identity: str
    connectivity: bool
    permission: bool
    root_containment: bool
    exact_key_verified: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "store_name": self.store_name,
            "root_identity": self.root_identity,
            "connectivity": self.connectivity,
            "permission": self.permission,
            "root_containment": self.root_containment,
            "exact_key_verified": self.exact_key_verified,
        }


def run_store_smoke_check(
    store_name: str,
    store: ArtifactStore,
    *,
    run_id: str,
    write_required: bool = True,
) -> StorageSmokeResult:
    """Run the mandatory low-cost check without trusting an older receipt."""

    if not store_name or not run_id:
        raise ValueError("store_name and run_id must be non-empty")
    payload = hashlib.sha256(
        f"roboflywheel-storage-smoke:{store.root_uri}:{store_name}".encode()
    ).digest()
    probe_key = _smoke_relative_key(store, run_id=run_id, payload=payload)
    target = store.resolve(probe_key, role=StorageRole.RUN_METADATA)
    parsed = store.parse_location(target.uri, role=StorageRole.RUN_METADATA)
    if parsed != target:
        raise StorageError("storage smoke root-containment round trip failed")
    writable = StoreCapability.READ_WRITE in store.output_capabilities
    if not writable or not write_required:
        if isinstance(store, PrefixDiscoveryStore):
            store.list_child_prefixes("")
        elif store.backend is StorageBackend.POSIX:
            if not Path(unquote(urlsplit(store.root_uri).path)).is_dir():
                raise StorageError(f"storage smoke root is unavailable for Store {store_name!r}")
        else:
            raise UnsupportedStorageCapabilityError(
                f"Store {store_name!r} lacks a read-only connectivity probe protocol"
            )
        return StorageSmokeResult(
            store_name=store_name,
            root_identity=redacted_root_identity(store.root_uri),
            connectivity=True,
            permission=True,
            root_containment=True,
            exact_key_verified=False,
        )
    with tempfile.NamedTemporaryFile(mode="wb", delete=False) as stream:
        local_path = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        identity = compute_file_identity(local_path)
        ref = store.commit_file(local_path, target, identity, kind="storage_smoke")
        verification = store.verify(ref, level=VerificationLevel.CONTENT)
        if not verification.valid:
            raise StorageError(
                f"storage smoke identity verification failed for Store {store_name!r}"
            )
        if StoreCapability.EXACT_KEY_DELETE in store.output_capabilities:
            store.remove(ref, reason="qualification_probe_cleanup")
    finally:
        local_path.unlink(missing_ok=True)
    return StorageSmokeResult(
        store_name=store_name,
        root_identity=redacted_root_identity(store.root_uri),
        connectivity=True,
        permission=True,
        root_containment=True,
        exact_key_verified=True,
    )


def run_bound_store_smoke_checks(
    stores: StoreSet,
    output_plan: ResolvedOutputPlan,
    *,
    run_id: str,
    additional_write_uris: Iterable[str] = (),
) -> tuple[StorageSmokeResult, ...]:
    """Probe every Store, writing only to Stores selected by this Run's output plan."""

    write_stores = {
        target.store_name for dataset in output_plan.datasets for target in dataset.targets.values()
    }
    if output_plan.collection is not None:
        write_stores.add(output_plan.collection.store_name)
    for uri in additional_write_uris:
        name, _ = stores.select_for_uri(uri)
        write_stores.add(name)
    results: list[StorageSmokeResult] = []
    for name, store in sorted(stores.items()):
        _LOGGER.info("storage smoke started run_id=%s store=%s", run_id, name)
        result = run_store_smoke_check(
            name, store, run_id=run_id, write_required=name in write_stores
        )
        _LOGGER.info("storage smoke completed run_id=%s result=%s", run_id, result.to_dict())
        results.append(result)
    return tuple(results)


def redacted_root_identity(root_uri: str) -> str:
    return hashlib.sha256(root_uri.encode("utf-8")).hexdigest()


def capability_fingerprint(capabilities: frozenset[StoreCapability]) -> str:
    payload = json.dumps(
        sorted(item.value for item in capabilities),
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _smoke_relative_key(store: ArtifactStore, *, run_id: str, payload: bytes) -> str:
    suffix = (
        hashlib.sha256(run_id.encode("utf-8") + b"\0" + payload).hexdigest()[:24]
        if StoreCapability.EXACT_KEY_DELETE in store.output_capabilities
        else payload.hex()[:24]
    )
    prefixes = getattr(store, "write_prefixes", None)
    if isinstance(prefixes, tuple) and prefixes:
        return f"{prefixes[0]}/.curator-smoke/{suffix}.bin"
    return f".curator-smoke-{suffix}.bin"


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise StorageConfigurationError("qualification receipt issued_at is invalid") from error
    if parsed.tzinfo is None:
        raise StorageConfigurationError("qualification receipt issued_at requires a timezone")
    return parsed.astimezone(timezone.utc)


__all__ = [
    "QUALIFICATION_RECEIPT_SCHEMA_VERSION",
    "QualificationReceipt",
    "StorageSmokeResult",
    "capability_fingerprint",
    "redacted_root_identity",
    "run_bound_store_smoke_checks",
    "run_store_smoke_check",
]
