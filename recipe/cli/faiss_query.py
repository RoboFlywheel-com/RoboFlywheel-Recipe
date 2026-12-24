"""Query one exact published Faiss index manifest."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from importlib import import_module
from typing import Any

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.storage import StoreSet
from recipe.govern.vector.faiss_index import query_faiss_index


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query one published Curator Faiss index")
    parser.add_argument(
        "--deployment", required=True, help="deployment YAML with storage providers"
    )
    parser.add_argument("--manifest", required=True, help="exact committed manifest URI")
    parser.add_argument("--vector", required=True, help="one-dimensional float32 .npy file")
    parser.add_argument("--top-k", required=True, type=_positive_int, help="number of hits")
    parser.add_argument(
        "--credentials-file",
        help="TOML credentials; defaults to ROBOFLYWHEEL_CREDENTIALS_FILE",
    )
    return parser


def _load_stores(deployment_path: str, credentials_path: str | None) -> StoreSet:
    from recipe.common.storage import (
        StorageFactory,
        TomlCredentialResolver,
        create_default_storage_registry,
        load_storage_profile,
    )

    profile = load_storage_profile(deployment_path)
    credentials = None if credentials_path is None else TomlCredentialResolver(credentials_path)
    return StorageFactory(
        create_default_storage_registry(),
        credentials=credentials,
    ).build(profile)


def _load_vector(path: str) -> Any:
    try:
        np = import_module("numpy")
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "Faiss query requires the roboflywheel-recipe[faiss] extra"
        ) from error
    vector = np.load(path, allow_pickle=False)
    if (
        not isinstance(vector, np.ndarray)
        or vector.ndim != 1
        or vector.dtype != np.dtype(np.float32)
    ):
        raise DataInvariantError("--vector must be a one-dimensional float32 .npy file")
    return vector


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        vector = _load_vector(args.vector)
        stores = _load_stores(
            args.deployment,
            args.credentials_file or os.environ.get("ROBOFLYWHEEL_CREDENTIALS_FILE"),
        )
        hits = query_faiss_index(args.manifest, vector, top_k=args.top_k, stores=stores)
        for hit in hits:
            print(json.dumps(hit.to_dict(), ensure_ascii=False, allow_nan=False, sort_keys=True))
    except Exception as error:
        print(f"ERROR recipe-faiss-query: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
