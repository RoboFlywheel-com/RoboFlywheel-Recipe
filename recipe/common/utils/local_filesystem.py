"""Local filesystem qualification shared by Driver and Worker scratch."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from recipe.common.core.errors import ConfigurationError

LOCAL_FILESYSTEMS = {
    "apfs",
    "btrfs",
    "ext2",
    "ext3",
    "ext4",
    "f2fs",
    "hfs",
    "hfsplus",
    "overlay",
    "ufs",
    "xfs",
    "zfs",
}


def mounted_filesystem(path: Path) -> str:
    mounts: list[tuple[Path, str]] = []
    if sys.platform == "linux":
        try:
            lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise ConfigurationError("cannot inspect Driver mount table") from error
        for line in lines:
            before, separator, after = line.partition(" - ")
            if separator:
                fields = before.split()
                suffix = after.split()
                if len(fields) >= 5 and suffix:
                    mount = fields[4].replace("\\040", " ")
                    mounts.append((Path(mount), suffix[0]))
    elif sys.platform == "darwin":
        try:
            output = subprocess.check_output(["mount"], text=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise ConfigurationError("cannot inspect Driver mount table") from error
        for line in output.splitlines():
            _, separator, mounted = line.partition(" on ")
            location, metadata_separator, options = mounted.partition(" (")
            if separator and metadata_separator:
                mounts.append((Path(location), options.split(",", 1)[0].rstrip(")")))
    else:
        raise ConfigurationError(f"unsupported Driver mount inspection on {sys.platform}")
    matching = [(mount, kind) for mount, kind in mounts if path == mount or mount in path.parents]
    if not matching:
        raise ConfigurationError(f"cannot determine filesystem for Driver path {path}")
    return max(matching, key=lambda item: len(item[0].parts))[1].lower()
