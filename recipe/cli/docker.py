"""Implementation of the ``recipe-docker`` console command."""

from __future__ import annotations

import argparse
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from recipe.deployment.docker import DockerVariant
from recipe.deployment.docker.errors import DockerContextError
from recipe.deployment.docker.generator import create_or_build_from_source


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a deterministic RoboFlywheel Curator Docker build context"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("create", "build"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", required=True, help="Docker context YAML file")
        wheel = subparser.add_mutually_exclusive_group()
        wheel.add_argument("--wheel", help="prebuilt RoboFlywheel Curator wheel")
        wheel.add_argument(
            "--build-wheel",
            action="store_true",
            help="build one wheel from the current source tree before generating the context",
        )
        subparser.add_argument("--output", required=True, help="empty target directory")
        subparser.add_argument(
            "--stage-file",
            action="append",
            default=[],
            help="trusted external Stage file; may be repeated",
        )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    variants: Mapping[str, DockerVariant] | None = None,
    source_root: Path | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        options: dict[str, Any] = {"stage_files": args.stage_file} if args.stage_file else {}
        if variants:
            options["variants"] = variants
        if source_root is not None:
            options["source_root"] = source_root
        generated = create_or_build_from_source(
            command=args.command,
            config_path=args.config,
            output_path=args.output,
            wheel_path=args.wheel,
            build_wheel=args.build_wheel,
            **options,
        )
    except DockerContextError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"context={generated.output_path}")
    print(f"build_command={shlex.join(generated.build_command)}")
    run_command = (
        shlex.join(generated.run_command)
        .replace("'$PWD/", '"$PWD/')
        .replace(":ro'", ':ro"')
        .replace(":rw'", ':rw"')
    )
    print(f"run_command={run_command}")
    if args.command == "build":
        print(f"image={generated.image_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
