"""Execution-owned external code identity and recovery from frozen source."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common.core.errors import ConfigurationError
from recipe.execution_context import read_json
from recipe.govern.spec import ComponentSpec, ConvergeSpec, GovernSpec
from recipe.stage_extensions import ExtensionSet, StageExtensionFile

if TYPE_CHECKING:
    from recipe.schema import Recipe


def frozen_extension_references(root: Path) -> dict[str, list[dict[str, Any]]]:
    path = root / "execution-plan.json"
    if not path.is_file():
        return {}
    raw = read_json(path).get("stage_extensions", {})
    if not isinstance(raw, dict) or any(
        not isinstance(key, str)
        or not key.startswith("govern.")
        or not isinstance(value, list)
        or not value
        for key, value in raw.items()
    ):
        raise ConfigurationError("invalid per-module Stage extension references in Execution plan")
    return raw


def prepare_execution_extensions(
    root: Path,
    files: Sequence[str | Path | StageExtensionFile],
    *,
    configured_files: Sequence[StageExtensionFile] = (),
) -> ExtensionSet:
    references = frozen_extension_references(root)
    try:
        unique = {ref["bundle_digest"]: ref for refs in references.values() for ref in refs}
    except (TypeError, KeyError) as error:
        raise ConfigurationError(
            "invalid Stage extension bundle reference in Execution plan"
        ) from error
    frozen = ExtensionSet.load(root, list(unique.values())) if unique else ExtensionSet()
    plan_path = root / "execution-plan.json"
    diagnostics = (
        read_json(plan_path).get("stage_extension_sources", {}) if plan_path.is_file() else {}
    )
    return bind_extension_submissions(frozen, diagnostics, files, configured_files=configured_files)


def bind_extension_submissions(
    frozen: ExtensionSet,
    diagnostics: object,
    files: Sequence[str | Path | StageExtensionFile],
    *,
    configured_files: Sequence[StageExtensionFile] = (),
) -> ExtensionSet:
    """Merge explicit submissions with committed code; source paths are diagnostic only."""
    if not isinstance(diagnostics, dict):
        raise ConfigurationError("invalid Stage extension submission diagnostics")
    submissions = list(files)
    frozen_shas = {bundle.sha256 for bundle in frozen.bundles}
    for entry in configured_files:
        path = entry.path.expanduser().resolve()
        old_sha = diagnostics.get(str(path))
        if not path.exists() and old_sha in frozen_shas and entry.sha256 in (None, old_sha):
            continue
        submissions.append(entry)
    incoming = ExtensionSet.from_files(submissions) if submissions else ExtensionSet()
    by_name = {bundle.reference()["declaration"]["name"]: bundle for bundle in frozen.bundles}
    for bundle in incoming.bundles:
        name = bundle.reference()["declaration"]["name"]
        previous = by_name.get(name)
        if previous is not None and previous.bundle_digest != bundle.bundle_digest:
            raise ConfigurationError(
                f"Stage {name!r} code changed: old SHA {previous.sha256}, "
                f"new SHA {bundle.sha256}; choose a new execution_id"
            )
    bundles = {bundle.bundle_digest: bundle for bundle in (*frozen.bundles, *incoming.bundles)}
    diagnostic_sources = {str(source.path): source for source in incoming.sources}
    for path, sha in diagnostics.items():
        if not isinstance(path, str) or not isinstance(sha, str):
            raise ConfigurationError("invalid Stage extension submission diagnostics")
        diagnostic_sources.setdefault(path, StageExtensionFile(Path(path), sha))
    return ExtensionSet(
        tuple(bundles[key] for key in sorted(bundles)),
        tuple(diagnostic_sources[key] for key in sorted(diagnostic_sources)),
    )


def module_extension_references(
    recipe: Recipe, extensions: ExtensionSet
) -> dict[str, list[dict[str, Any]]]:
    return {
        f"govern.{name}": refs
        for name, leaf in recipe.govern
        if (refs := extensions.references_for(govern_extension_names(leaf)))
    }


def govern_extension_names(spec: GovernSpec) -> Iterator[str]:
    for entry in spec.pipeline:
        if isinstance(entry, ComponentSpec):
            yield entry.type
        elif isinstance(entry, ConvergeSpec):
            yield entry.op


def validate_module_extensions(root: Path, requested: Mapping[str, object]) -> None:
    frozen = frozen_extension_references(root)
    plan_path = root / "execution-plan.json"
    if not plan_path.is_file():
        return
    registered = read_json(plan_path).get("module_configs", {})
    for address in registered:
        if frozen.get(address, []) != requested.get(address, []):
            raise ConfigurationError(
                f"Module {address} external code identity changed: "
                f"{frozen.get(address, [])!r} -> {requested.get(address, [])!r}; "
                "choose a new execution_id"
            )


def extensions_for_run(root: Path, run_id: str) -> ExtensionSet:
    """Restore only the code referenced by an exact original Govern Run."""
    plan = read_json(root / "execution-plan.json")
    addresses = [
        address for address, value in plan.get("private_run_ids", {}).items() if value == run_id
    ]
    if len(addresses) != 1:
        raise ConfigurationError(f"Execution {root} does not own Run {run_id!r}")
    refs = frozen_extension_references(root).get(addresses[0], [])
    return ExtensionSet.load(root, refs) if refs else ExtensionSet()
