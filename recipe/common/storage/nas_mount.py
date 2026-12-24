"""Read-only Linux NFS mount checks, before any output directory is created."""

from __future__ import annotations

import platform
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

from recipe.common.storage.errors import StorageConfigurationError

if TYPE_CHECKING:
    from recipe.common.storage.registry import StoreSet


def training_target_identity(stores: StoreSet, name: str, *, nas: bool) -> dict[str, object]:
    store = stores.require(name)
    provider = (
        stores.profile.stores[name].provider if stores.profile is not None else store.backend.value
    )
    mount = None
    if nas:
        if stores.training_mount is None:
            raise StorageConfigurationError(
                "Training NAS was not checked before Store construction"
            )
        mount = require_nas_mount(store.root_uri, expected=stores.training_mount)
    return {"provider": provider, "root_uri": store.root_uri, "nas_mount": mount}


def require_nas_mount(
    root_uri: str, *, expected: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Check the effective mount, including more-specific mounts hiding an NFS ancestor.

    This is a bootstrap/recheck gate, not protection against an administrator
    unmounting a filesystem concurrently with an already running write.
    """
    if platform.system() != "Linux" or urlsplit(root_uri).scheme != "file":
        raise StorageConfigurationError("Training NAS requires Linux and a file:// root")
    root = Path(unquote(urlsplit(root_uri).path)).resolve()
    mounts = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    observed = _mount_identity(root, mounts)
    if observed["fstype"] not in {"nfs", "nfs4"}:
        raise StorageConfigurationError(f"Training NAS root is not on NFS/NFS4: {root}")
    if expected is not None and observed != dict(expected):
        raise StorageConfigurationError("Training NAS mount identity changed")
    return observed


def _mount_identity(root: Path, mountinfo: str) -> dict[str, str]:
    def decode(value: str) -> str:
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)

    candidates: list[tuple[int, dict[str, str]]] = []
    for line in mountinfo.splitlines():
        left, separator, right = line.partition(" - ")
        before, after = left.split(), right.split()
        if not separator or len(before) < 6 or len(after) < 3:
            raise StorageConfigurationError("invalid Linux mountinfo")
        mountpoint = Path(decode(before[4]))
        if root.is_relative_to(mountpoint):
            candidates.append(
                (
                    len(mountpoint.parts),
                    {
                        "mountpoint": str(mountpoint),
                        "filesystem_root": decode(before[3]),
                        "fstype": after[0],
                        "source": decode(after[1]),
                    },
                )
            )
    if not candidates:
        raise StorageConfigurationError("Training root has no observable mount")
    depth = max(pair[0] for pair in candidates)
    deepest = [identity for length, identity in candidates if length == depth]
    if any(identity != deepest[0] for identity in deepest[1:]):
        raise StorageConfigurationError("ambiguous stacked mounts at Training root")
    return deepest[0]
