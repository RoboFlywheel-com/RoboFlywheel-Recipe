"""Run any supported Recipe/Deployment pair through the public Python API."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from recipe import run
from recipe.configuration_source import DEFAULT_CONFIGURATION_TIMEOUT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, help="Recipe YAML path or HTTP/HTTPS URL")
    parser.add_argument(
        "--deployment", required=True, help="Deployment YAML path or HTTP/HTTPS URL"
    )
    parser.add_argument("--execution-id", help="unchanged execution identity to resume or reuse")
    parser.add_argument("--modules", nargs="+", help="select govern.NAME, mix.NAME, training.NAME")
    parser.add_argument("--stage-file", action="append", default=[], help="trusted Stage file")
    parser.add_argument(
        "--configuration-timeout",
        type=float,
        default=DEFAULT_CONFIGURATION_TIMEOUT,
        help="HTTP configuration socket timeout in seconds (default: %(default)g)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run(
            args.recipe,
            args.deployment,
            execution_id=args.execution_id,
            modules=args.modules,
            stage_files=args.stage_file,
            configuration_timeout=args.configuration_timeout,
        )
    except Exception as error:
        print(f"ERROR run_minimal_pipeline: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "execution_id": result.execution_id,
                "status": result.status,
                "modules": dict(result.modules),
                "receipts": dict(result.receipts),
                "manifests": dict(result.manifests or {}),
                "training": result.training,
                "summary": dict(result.summary or {}),
            },
            sort_keys=True,
        )
    )
    return 0 if result.status == "executed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
