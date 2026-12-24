"""Recheck registered contribution bytes; the caller compares their frozen identity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from recipe.govern.governance.segmented_finalization import _read_frozen_contribution_identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("contribution", type=Path)
    parser.add_argument("dataset_uri")
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    if args.start < 0 or args.end < args.start:
        parser.error("contribution range must be nonnegative and ordered")
    count, digest = _read_frozen_contribution_identity(
        args.index, args.contribution, args.dataset_uri, args.start, args.end
    )
    print(json.dumps({"count": count, "digest": digest}))


if __name__ == "__main__":
    main()
