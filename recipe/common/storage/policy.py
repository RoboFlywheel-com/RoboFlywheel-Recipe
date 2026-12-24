"""Provider-neutral namespace and lifecycle policy for Artifact Stores."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

from recipe.common.storage.capabilities import StoreCapability
from recipe.common.storage.errors import StorageDeletionProhibitedError, StorageWriteProhibitedError
from recipe.common.storage.models import ArtifactRef, StorageLocation, validate_relative_key
from recipe.common.storage.object import ObjectArtifactStore, ObjectTransport

DATASET_WRITE_ROOTS = ("roboflywheel", "meta/roboflywheel")
UNIFIED_WRITE_ROOTS = ("datasets", "collections")
RECEIPT_WRITE_ROOTS = ("govern",)
COORDINATION_WRITE_ROOTS = ("converge/claims",)
DATASET_PROHIBITED_PREFIXES = ("roboflywheel/checkpoints",)
WRITE_PREFIX_MODES = ("store_relative", "dataset_relative")


@dataclass(frozen=True, slots=True)
class StoragePolicy:
    """Effective framework policy applied after provider primitives."""

    write_prefixes: tuple[str, ...] | None = None
    write_prefix_mode: str = "store_relative"
    prohibited_write_prefixes: tuple[str, ...] = DATASET_PROHIBITED_PREFIXES
    allow_exact_key_delete: bool = False

    def __post_init__(self) -> None:
        if self.write_prefix_mode not in WRITE_PREFIX_MODES:
            allowed = ", ".join(WRITE_PREFIX_MODES)
            raise ValueError(f"write_prefix_mode must be one of: {allowed}")
        if self.write_prefixes is not None:
            object.__setattr__(
                self,
                "write_prefixes",
                tuple(
                    dict.fromkeys(
                        validate_relative_key(item.rstrip("/")) for item in self.write_prefixes
                    )
                ),
            )
        object.__setattr__(
            self,
            "prohibited_write_prefixes",
            tuple(
                dict.fromkeys(
                    validate_relative_key(item.rstrip("/"))
                    for item in self.prohibited_write_prefixes
                )
            ),
        )

    @property
    def fingerprint(self) -> str:
        payload = {
            "allow_exact_key_delete": self.allow_exact_key_delete,
            "prohibited_write_prefixes": self.prohibited_write_prefixes,
            "write_prefix_mode": self.write_prefix_mode,
            "write_prefixes": self.write_prefixes,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    @property
    def read_only(self) -> bool:
        return self.write_prefixes == ()

    def permits_write(self, relative_key: str) -> bool:
        if _matches_any_prefix(
            relative_key,
            self.prohibited_write_prefixes,
            mode="dataset_relative",
        ):
            return False
        if self.write_prefixes is None:
            return True
        return _matches_any_prefix(
            relative_key,
            self.write_prefixes,
            mode=self.write_prefix_mode,
        )


class PolicyObjectArtifactStore(ObjectArtifactStore):
    """Object Store whose advertised capabilities reflect framework policy."""

    def __init__(
        self,
        root_uri: str,
        *,
        transport: ObjectTransport,
        scheme: str | None = None,
        policy: StoragePolicy | None = None,
    ) -> None:
        super().__init__(root_uri, transport=transport, scheme=scheme)
        self._policy = policy or StoragePolicy()

    @property
    def policy(self) -> StoragePolicy:
        return self._policy

    @property
    def policy_fingerprint(self) -> str:
        return self._policy.fingerprint

    @property
    def output_capabilities(self) -> frozenset[StoreCapability]:
        capabilities = set(super().output_capabilities)
        if not self._policy.allow_exact_key_delete:
            capabilities.discard(StoreCapability.EXACT_KEY_DELETE)
        if self._policy.read_only:
            capabilities.difference_update(
                {
                    StoreCapability.READ_WRITE,
                    StoreCapability.ATOMIC_REPLACE,
                    StoreCapability.COMPARE_AND_SWAP,
                    StoreCapability.EXACT_KEY_DELETE,
                }
            )
        return frozenset(capabilities)

    @property
    def write_prefixes(self) -> tuple[str, ...] | None:
        return self._policy.write_prefixes

    @property
    def write_prefix_mode(self) -> str:
        return self._policy.write_prefix_mode

    def _validate_write_target(self, target: StorageLocation) -> None:
        relative_key = self._relative_key(target)
        if _matches_any_prefix(
            relative_key,
            self._policy.prohibited_write_prefixes,
            mode="dataset_relative",
        ):
            raise StorageWriteProhibitedError("object-store Dataset checkpoints are prohibited")
        if self._policy.permits_write(relative_key):
            return
        allowed = (
            "<unrestricted>"
            if self._policy.write_prefixes is None
            else ", ".join(self._policy.write_prefixes) or "<none>"
        )
        raise StorageWriteProhibitedError(
            "object-store write target is outside configured write prefixes "
            f"({allowed}): {target.uri}"
        )

    def remove(
        self,
        ref_or_location: ArtifactRef | StorageLocation,
        *,
        reason: str,
    ) -> None:
        if not self._policy.allow_exact_key_delete:
            raise StorageDeletionProhibitedError(
                "object-store exact-key deletion is prohibited by framework policy"
            )
        super().remove(ref_or_location, reason=reason)


def validate_dataset_policy_prefixes(
    write_prefixes: Sequence[str] | None,
    *,
    mode: str,
) -> tuple[str, ...] | None:
    """Validate the compatibility Dataset/unified namespace fence."""

    if write_prefixes is None:
        return None
    roots = (
        DATASET_WRITE_ROOTS + UNIFIED_WRITE_ROOTS + RECEIPT_WRITE_ROOTS + COORDINATION_WRITE_ROOTS
        if mode == "store_relative"
        else DATASET_WRITE_ROOTS
    )
    normalized: list[str] = []
    for prefix in write_prefixes:
        value = validate_relative_key(prefix.rstrip("/"))
        if not _matches_any_prefix(value, roots, mode="store_relative"):
            allowed = ", ".join(f"{root}/**" for root in roots)
            raise ValueError(
                f"object-store write prefix {prefix!r} is outside Dataset reserved roots: {allowed}"
            )
        if _matches_any_prefix(value, DATASET_PROHIBITED_PREFIXES, mode="dataset_relative"):
            raise ValueError("Dataset checkpoints are prohibited")
        if value not in normalized:
            normalized.append(value)
    return tuple(normalized)


def _matches_any_prefix(relative_key: str, prefixes: Sequence[str], *, mode: str) -> bool:
    key_parts = tuple(relative_key.split("/"))
    offsets = (0,) if mode == "store_relative" else range(len(key_parts))
    for prefix in prefixes:
        prefix_parts = tuple(prefix.split("/"))
        if any(
            key_parts[offset : offset + len(prefix_parts)] == prefix_parts for offset in offsets
        ):
            return True
    return False


__all__ = [
    "DATASET_PROHIBITED_PREFIXES",
    "DATASET_WRITE_ROOTS",
    "PolicyObjectArtifactStore",
    "StoragePolicy",
    "UNIFIED_WRITE_ROOTS",
    "WRITE_PREFIX_MODES",
    "validate_dataset_policy_prefixes",
]
