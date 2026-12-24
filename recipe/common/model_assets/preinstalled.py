"""Content identity for model runtimes provisioned outside the Curator cache."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from functools import cached_property
from pathlib import Path

from recipe.common.core.contracts import digest
from recipe.common.core.errors import ConfigurationError, ContractError
from recipe.common.utils.filesystem import sha256_file


def source_files(root: Path) -> Iterator[Path]:
    """Enumerate installed code and configuration, ignoring weights and build caches."""
    ignored = {".git", ".venv", "__pycache__", "_DATA", "outputs"}
    suffixes = {".py", ".so", ".pyd", ".json", ".yaml", ".yml"}

    def walk(directory: Path, parents: set[Path]) -> Iterator[Path]:
        resolved = directory.resolve()
        if resolved in parents:
            raise ConfigurationError(f"cyclic model source directory: {directory}")
        for path in directory.iterdir():
            if path.name in ignored or path.name.startswith("."):
                continue
            if path.is_dir():
                yield from walk(path, parents | {resolved})
            elif path.suffix in suffixes or (
                path.suffix == ".pyc" and not path.with_suffix(".py").is_file()
            ):
                yield path

    yield from walk(root, set())


class PreinstalledRuntime(ABC):
    """Freeze content at plan compilation and verify the same bytes on the Worker."""

    # In-process models use the Worker's interpreter. Subprocess Stages bind their own.
    python_executable: str = sys.executable

    @abstractmethod
    def runtime_files(self) -> Mapping[str, Path]:
        """Map logical names to the files used by this Stage's deployed runtime."""

    def runtime_file_digests(self) -> dict[str, str]:
        try:
            return {name: sha256_file(path) for name, path in self.runtime_files().items()}
        except OSError as error:
            raise ConfigurationError(
                f"cannot read {type(self).__name__} runtime: {error}"
            ) from error

    def compute_runtime_revision(self) -> str:
        from recipe.common.model_assets.python_environment import read_environment_digest

        try:
            environment = read_environment_digest(self.python_executable)
        except (ValueError, OSError) as error:
            raise ConfigurationError(
                f"{type(self).__name__} Python environment {self.python_executable!r}: {error}"
            ) from error
        return digest({"python_environment": environment, "files": self.runtime_file_digests()})

    @cached_property
    def implementation_revision(self) -> str:
        return self.compute_runtime_revision()

    def verify_runtime_revision(self) -> None:
        frozen = self.__dict__.get("implementation_revision")
        if frozen is None:
            return
        try:
            actual = self.compute_runtime_revision()
        except ConfigurationError as error:
            raise ContractError(f"unable to verify frozen runtime identity: {error}") from error
        if frozen != actual:
            raise ContractError(
                f"{type(self).__name__} runtime identity differs from the frozen plan"
            )
