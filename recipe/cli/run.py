"""Execute complete Recipes through the same service as the Python facade."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from recipe.configuration_source import DEFAULT_CONFIGURATION_TIMEOUT
from recipe.execution import run_recipe


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Execute a RoboFlywheel Curator Recipe")
    parser.add_argument("--config", required=True, help="local path or HTTP/HTTPS Recipe YAML URL")
    parser.add_argument(
        "--deployment", required=True, help="local path or HTTP/HTTPS Deployment YAML URL"
    )
    parser.add_argument(
        "--configuration-timeout",
        type=float,
        default=DEFAULT_CONFIGURATION_TIMEOUT,
        help="HTTP socket timeout in seconds (default %(default)g)",
    )
    parser.add_argument("--execution-id", help="Execution identity for execution and recovery")
    parser.add_argument("--modules", nargs="+", help="explicit module selectors")
    parser.add_argument(
        "--stage-file",
        action="append",
        default=[],
        help="trusted external Stage file; may be repeated",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override an existing Recipe field; may be repeated",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_recipe(
            args.config,
            args.deployment,
            execution_id=args.execution_id,
            modules=args.modules,
            overrides=tuple(args.overrides),
            stage_files=tuple(args.stage_file),
            configuration_timeout=args.configuration_timeout,
        )
    except Exception as error:
        print(f"ERROR recipe-run: {error}", file=sys.stderr)
        return 1
    print(f"execution_id={result.execution_id}")
    print(f"status={result.status}")
    for address, state in result.modules.items():
        print(f"module={address},{state}")
    for address, digest in result.receipts.items():
        print(f"receipt={address},{digest}")
    if result.summary is not None:
        print("summary=" + json.dumps(dict(result.summary), sort_keys=True))
    if result.manifests:
        print("manifests=" + json.dumps(dict(result.manifests), sort_keys=True))
    if result.training:
        print("training=" + json.dumps(dict(result.training), sort_keys=True))
    return 0 if result.status == "executed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
