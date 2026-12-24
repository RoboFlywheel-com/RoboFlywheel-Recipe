"""Part encoding and full readback isolated from the caller's main module and GIL."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from recipe.govern.governance.finalization import GovernanceRowSpool
from recipe.govern.governance.schema import (
    GovernanceFileMetadata,
    GovernanceFormat,
)
from recipe.govern.governance.writer import (
    _verify_local_governance_file,
    _write_spooled_governance_file,
)


def _boundary(raw: object) -> tuple[int, str]:
    if (
        not isinstance(raw, list)
        or len(raw) != 2
        or type(raw[0]) is not int
        or raw[0] < 0
        or not isinstance(raw[1], str)
        or not raw[1]
    ):
        raise ValueError("invalid Governance validation range")
    return raw[0], raw[1]


def main() -> None:
    request = json.load(sys.stdin)
    if not isinstance(request, dict) or set(request) - {"row_batch_size"} != {
        "path",
        "spool",
        "metadata",
        "after",
        "end",
    }:
        raise ValueError("invalid Governance validation request")
    if not isinstance(request["metadata"], dict) or any(
        not isinstance(request[name], str) for name in ("path", "spool")
    ):
        raise ValueError("invalid Governance validation paths or metadata")
    row_batch_size = request.get("row_batch_size")
    if row_batch_size is not None and (type(row_batch_size) is not int or row_batch_size <= 0):
        raise ValueError("invalid Governance validation batch size")
    metadata = GovernanceFileMetadata.from_dict(request["metadata"])
    after = None if request["after"] is None else _boundary(request["after"])
    end = _boundary(request["end"])
    if after is not None and after >= end:
        raise ValueError("invalid Governance validation range order")
    if metadata.storage_format is GovernanceFormat.PARQUET:
        import pyarrow

        pyarrow.set_cpu_count(1)
        pyarrow.set_io_thread_count(1)
    with GovernanceRowSpool(Path(request["spool"]), read_only=True) as spool:
        path = Path(request["path"])
        identity = _write_spooled_governance_file(
            path,
            metadata=metadata,
            spool=spool,
            after=after,
            end=end,
            row_batch_size=row_batch_size,
        )
        _verify_local_governance_file(
            Path(request["path"]),
            metadata,
            spool.dataset_row_digests_range(metadata.identity.dataset_uri, after=after, end=end),
            row_batch_size=4096 if row_batch_size is None else row_batch_size,
        )
    try:
        import resource
    except ImportError:
        peak_rss = 0
    else:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak_rss *= 1024
    print(
        json.dumps(
            {
                **identity.to_dict(),
                "row_count": metadata.row_count,
                "cpu_seconds": time.process_time(),
                "max_rss_bytes": peak_rss,
            }
        )
    )


if __name__ == "__main__":
    main()
