"""Shared LeRobot dataset-stage boundary checks."""

from collections.abc import Callable
from pathlib import Path
from urllib.parse import unquote, urlsplit

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.models import DatasetManifest
from recipe.govern.stages.lerobot_format import LeRobotV21Format


def format_for_manifest(
    manifest: DatasetManifest,
    *,
    dataset_root_resolver: Callable[[str], Path] | None = None,
) -> LeRobotV21Format:
    if manifest.format_name != LeRobotV21Format.FORMAT_NAME:
        raise ConfigurationError(f"dataset Stage does not support format {manifest.format_name!r}")
    parsed = urlsplit(manifest.dataset_uri)
    if parsed.query or parsed.fragment:
        raise ConfigurationError("dataset URI must not contain query or fragment")
    if parsed.scheme == "file" and parsed.netloc in ("", "localhost") and parsed.path:
        root = Path(unquote(parsed.path))
        expected_dataset_uri: str | None = manifest.dataset_uri
    elif dataset_root_resolver is not None:
        try:
            root = Path(dataset_root_resolver(manifest.dataset_uri))
        except (KeyError, OSError) as error:
            raise DataInvariantError("dataset cache root is unavailable") from error
        expected_dataset_uri = None
    else:
        raise ConfigurationError("dataset Stage currently requires a local file URI")
    try:
        canonical = root.resolve(strict=True)
    except OSError as error:
        raise DataInvariantError(f"dataset root is unavailable: {root}") from error
    if expected_dataset_uri is not None and canonical.as_uri() != expected_dataset_uri:
        raise DataInvariantError("DatasetManifest dataset_uri must be canonical")
    expected_index = (
        canonical.joinpath(*LeRobotV21Format.EPISODES_PATH.parts).as_uri()
        if expected_dataset_uri is not None
        else f"{manifest.dataset_uri.rstrip('/')}/{LeRobotV21Format.EPISODES_PATH.as_posix()}"
    )
    if manifest.episode_index_uri != expected_index:
        raise DataInvariantError("DatasetManifest episode_index_uri does not match its root")
    return LeRobotV21Format(
        canonical, allow_sparse_episode_indices=manifest.allow_sparse_episode_indices
    )
