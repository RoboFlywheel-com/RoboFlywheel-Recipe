"""Read-only validation and summary of local Run evidence bundles."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import cast

from recipe.common.observability.evidence.models import EvidenceBundleManifest
from recipe.common.observability.evidence.paths import EvidencePaths
from recipe.common.observability.evidence.run_models import RunEvidenceManifest, RunEvidenceSummary
from recipe.common.utils.filesystem import sha256_file


class EvidenceState(str, Enum):
    DISABLED = "disabled"
    PARTIAL = "partial"
    COMPLETE = "complete"
    CORRUPT = "corrupt"


@dataclass(frozen=True, slots=True)
class EvidenceInspection:
    run_id: str
    state: EvidenceState
    run_manifest: RunEvidenceManifest | None
    run_summary: RunEvidenceSummary | None
    bundle_manifest: EvidenceBundleManifest | None
    incident_ids: tuple[str, ...]
    missing: tuple[str, ...]
    checksum_failures: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "state": self.state.value,
            "run_manifest": None if self.run_manifest is None else self.run_manifest.to_dict(),
            "run_summary": None if self.run_summary is None else self.run_summary.to_dict(),
            "bundle_manifest": (
                None if self.bundle_manifest is None else self.bundle_manifest.to_dict()
            ),
            "incident_ids": list(self.incident_ids),
            "missing": list(self.missing),
            "checksum_failures": list(self.checksum_failures),
        }


def inspect_evidence(run_id: str, paths: EvidencePaths) -> EvidenceInspection:
    if not paths.directory.exists():
        return EvidenceInspection(
            run_id,
            EvidenceState.DISABLED,
            None,
            None,
            None,
            (),
            ("evidence_not_enabled",),
            (),
        )
    missing: list[str] = []
    run_manifest = _load_optional(
        paths.run_manifest_file, RunEvidenceManifest.from_dict, "run_manifest", missing
    )
    run_summary = _load_optional(
        paths.run_summary_file, RunEvidenceSummary.from_dict, "run_summary", missing
    )
    bundle_manifest = _load_optional(
        paths.bundle_manifest_file,
        EvidenceBundleManifest.from_dict,
        "bundle_manifest",
        missing,
    )
    checksum_failures: list[str] = []
    if bundle_manifest is not None:
        if bundle_manifest.run_id != run_id:
            checksum_failures.append("bundle_manifest:run_id")
        for artifact in bundle_manifest.files:
            target = paths.directory / artifact.path
            if not target.is_file():
                checksum_failures.append(artifact.path + ":missing")
                continue
            digest = "sha256:" + sha256_file(target)
            if target.stat().st_size != artifact.size_bytes or digest != artifact.checksum:
                checksum_failures.append(artifact.path + ":checksum")
    incidents = tuple(
        sorted(path.name for path in paths.incidents_directory.iterdir() if path.is_dir())
        if paths.incidents_directory.is_dir()
        else ()
    )
    if checksum_failures:
        state = EvidenceState.CORRUPT
    elif bundle_manifest is None or missing or bundle_manifest.completeness.value == "partial":
        state = EvidenceState.PARTIAL
    else:
        state = EvidenceState.COMPLETE
    declared_missing = () if bundle_manifest is None else bundle_manifest.missing
    return EvidenceInspection(
        run_id=run_id,
        state=state,
        run_manifest=run_manifest,
        run_summary=run_summary,
        bundle_manifest=bundle_manifest,
        incident_ids=incidents,
        missing=tuple(sorted(set(missing).union(declared_missing))),
        checksum_failures=tuple(checksum_failures),
    )


def _load_optional(path: Path, loader, label: str, missing: list[str]):  # type: ignore[no-untyped-def]
    if not path.is_file():
        missing.append(label)
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("root must be an object")
        return loader(cast(Mapping[str, object], raw))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        missing.append(label + "_invalid")
        return None
