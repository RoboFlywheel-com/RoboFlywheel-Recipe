"""Fast local-file checks for Episode resume artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from recipe.common.core.errors import DataInvariantError


@dataclass(frozen=True, slots=True)
class FileArtifact:
    """Normalized path and output size for one file below an output root."""

    path: str
    size_bytes: int

    def __post_init__(self) -> None:
        normalized_path = _validate_relative_path(self.path)
        if not isinstance(self.size_bytes, int) or isinstance(self.size_bytes, bool):
            raise ValueError("size_bytes must be an integer")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")
        object.__setattr__(self, "path", normalized_path)

    @classmethod
    def from_path(cls, root: str | Path, path: str | Path) -> FileArtifact:
        """Record a file only after proving that it is contained by ``root``."""

        root_path = Path(root).expanduser().resolve(strict=True)
        if not root_path.is_dir():
            raise DataInvariantError(f"artifact root is not a directory: {root_path}")
        candidate = Path(path).expanduser().resolve(strict=True)
        if not candidate.is_file():
            raise DataInvariantError(f"artifact is not a regular file: {candidate}")
        try:
            relative = candidate.relative_to(root_path).as_posix()
            size_bytes = candidate.stat().st_size
        except ValueError as error:
            raise DataInvariantError(f"artifact is outside its output root: {candidate}") from error
        except OSError as error:
            raise DataInvariantError(f"failed to inspect artifact: {candidate}") from error
        return cls(path=relative, size_bytes=size_bytes)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> FileArtifact:
        """Load the resume fields from an artifact metadata entry."""

        if not isinstance(raw, Mapping):
            raise ValueError("artifact metadata must be a mapping")
        try:
            path = raw["path"]
            size_bytes = raw["size_bytes"]
        except KeyError as error:
            raise ValueError(f"artifact metadata is missing field {error.args[0]!r}") from error
        if not isinstance(path, str):
            raise ValueError("artifact metadata path must be a string")
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool):
            raise ValueError("artifact metadata size_bytes must be an integer")
        return cls(path=path, size_bytes=size_bytes)

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
        }

    def matches(self, root: str | Path) -> bool:
        """Return whether the file exists safely and still has the recorded size."""

        try:
            root_path = Path(root).expanduser().resolve(strict=True)
            if not root_path.is_dir():
                return False
            candidate = root_path.joinpath(*PurePosixPath(self.path).parts).resolve(strict=True)
            candidate.relative_to(root_path)
            return candidate.is_file() and candidate.stat().st_size == self.size_bytes
        except (OSError, ValueError):
            return False


def _validate_relative_path(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("artifact path must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("artifact path must be a normalized relative POSIX path")
    normalized = path.as_posix()
    if normalized != value:
        raise ValueError("artifact path must be a normalized relative POSIX path")
    return normalized
