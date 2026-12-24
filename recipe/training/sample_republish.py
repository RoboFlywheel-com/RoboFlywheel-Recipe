"""Explicit metadata revision of committed raw samples, preserving the sample version."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import closing
from typing import Any

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage import ArtifactRef, StorageRole, VerificationLevel
from recipe.common.storage.artifacts import TrainingArtifacts, exclusive_claim
from recipe.mix.selection import validate_mix
from recipe.training.delivery_sources import validate_delivery_sources
from recipe.training.driver import validate_training_samples
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.sample_library import iter_mix_source_jobs, validate_library
from recipe.training.sample_manifest import (
    EVO_LIBRARY_SCHEMA,
    library_created_at,
    source_fingerprint,
    validate_sample_manifest,
)
from recipe.training.sample_statistics import validate_sample_contract

REVISION = "evo-manifest-v1/1"


def _receipt(value: Mapping[str, Any], kind: str) -> dict[str, Any]:
    payload = dict(value)
    if (
        payload.pop("receipt_digest", None) != digest(payload)
        or payload.get("schema_version") != "1"
        or payload.get("kind") != kind
    ):
        raise ValueError("invalid raw-sample source receipt")
    validate_sample_contract(payload.get("sample_contract"))
    return payload


def _candidate(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(payload)
    return {**value, "receipt_digest": digest(value)}


def republish_library(
    artifacts: TrainingArtifacts,
    receipt_ref: Mapping[str, Any],
    fingerprint: Mapping[str, int],
) -> dict[str, Any]:
    """Publish a self-contained revision; fingerprint must come from the pinned Mix jobs."""
    import pyarrow as pa

    original = artifacts.read_json(receipt_ref)
    payload = _receipt(original, "sample-library")
    manifest = artifacts.read_json(original["manifest"])
    if manifest.get("library_schema") == 2 and "curator_library_schema" not in manifest:
        if original["sample_contract"] != 2:
            raise ValueError("legacy manifest requires the v2 sample contract")
        if manifest.get("fingerprint") != original["identity"]:
            raise ValueError("legacy manifest identity differs from receipt")
        manifest.update(library_digest=manifest["fingerprint"], curator_library_schema=2)
    else:
        validate_sample_manifest(manifest)
        if manifest["fingerprint"] != fingerprint:
            raise ValueError("published source fingerprint differs from pinned source")
    revision = digest({"revision": REVISION, "parent": receipt_ref, "fingerprint": fingerprint})
    prefix = f"roboflywheel/training_samples/libraries/{original['identity']}/revisions/{revision}"
    with exclusive_claim(artifacts.store, prefix + "/claim.json", revision) as owned:
        existing = artifacts.load_key(prefix + "/receipt.json")
        if existing is not None:
            validate_library(existing, artifacts)
            return artifacts.commit_json(prefix + "/receipt.json", existing)
        manifest.update(
            library_schema=EVO_LIBRARY_SCHEMA,
            fingerprint=dict(fingerprint),
            created_at=library_created_at(artifacts, prefix),
        )
        validate_sample_manifest(manifest)
        payload["manifest"] = artifacts.commit_json(prefix + "/manifest.json", manifest)
        # Pin the committed source versions; every copied byte is checked below before signing.
        validate_library(
            _candidate(payload), artifacts, file_verification=VerificationLevel.IDENTITY
        )

        def copy(ref_raw: Mapping[str, Any], key: str) -> dict[str, Any]:
            ref = ArtifactRef.from_dict(ref_raw)
            assert ref.identity is not None
            owned()
            return artifacts.store.copy_committed(
                ref, artifacts.store.resolve(key, role=StorageRole.ARTIFACT), ref.identity
            ).to_dict()

        def rows() -> Iterator[dict[str, Any]]:
            for row in artifacts.iter_rows(original["file_catalog"]):
                yield {
                    **row,
                    "ref_json": canonical_bytes(
                        copy(json.loads(row["ref_json"]), prefix + "/" + row["name"])
                    ).decode(),
                }

        payload["file_catalog"] = artifacts.write_rows(
            prefix + "/file-catalog",
            rows(),
            pa.schema([("file_id", pa.int64()), ("name", pa.string()), ("ref_json", pa.string())]),
        )
        for name, filename in (
            ("stats", "stats.json"),
            ("index", "index.npy"),
            ("episodes", "episodes.npy"),
            ("files", "files.json"),
        ):
            payload[name] = copy(original[name], prefix + "/" + filename)
        payload["lineage"] = [
            copy(ref, f"{prefix}/lineage/part-{i:08d}.parquet")
            for i, ref in enumerate(original["lineage"])
        ]
        payload["publication"] = {"revision": revision, "format": REVISION, "parent": receipt_ref}
        validate_library(_candidate(payload), artifacts)
        owned()
        receipt = artifacts.commit_receipt(prefix + "/receipt.json", payload)
        return artifacts.commit_json(prefix + "/receipt.json", receipt)


def republish_delivery(
    artifacts: TrainingArtifacts,
    delivery_ref: Mapping[str, Any],
    mix_ref: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve source counts from the committed selection, then sign new library/delivery refs."""
    original = artifacts.read_json(delivery_ref)
    payload = _receipt(original, "training_samples")
    mix = artifacts.read_json(mix_ref)
    validate_mix(mix, artifacts)
    if original["mix_receipt_digest"] != mix["receipt_digest"]:
        raise ValueError("republish Mix differs from original Delivery")
    spec = TrainingSampleSpec.from_dict(original["config"])
    if {s["source_id"] for s in mix["sources"]} != set(spec.bindings):
        raise ValueError("republish Mix sources differ from sample bindings")
    validate_delivery_sources(original, mix_sources=mix["sources"])
    with closing(iter_mix_source_jobs(mix, spec, artifacts)) as grouped:
        fingerprints = {s["source_id"]: source_fingerprint(jobs) for s, jobs in grouped}
    sources = []
    for source in original["sources"]:
        selected = next(s for s in mix["sources"] if s["source_id"] == source["source_id"])
        if any(source[k] != selected[k] for k in ("selection_digest", "govern_digest", "weight")):
            raise ValueError("republish source differs from committed Mix")
        fingerprint = fingerprints[source["source_id"]]
        library_ref = republish_library(artifacts, source["library"], fingerprint)
        library = artifacts.read_json(library_ref)
        sources.append({**source, "library": library_ref, "stats": library["stats"]})
    identity = digest({"revision": REVISION, "parent": delivery_ref, "sources": sources})
    prefix = f"roboflywheel/training_samples/deliveries/{identity}"
    payload.update(
        identity=identity,
        sources=sources,
        publication={"format": REVISION, "parent": delivery_ref, "mix": mix_ref},
    )
    with exclusive_claim(artifacts.store, prefix + "/claim.json", identity) as owned:
        # Each exact Library receipt was fully verified by republish_library in this call.
        # Recheck all versions/bindings without downloading the same bytes a second time.
        validate_training_samples(
            _candidate(payload), artifacts, library_file_verification=VerificationLevel.IDENTITY
        )
        owned()
        receipt = artifacts.commit_receipt(prefix + "/receipt.json", payload)
        return artifacts.commit_json(prefix + "/receipt.json", receipt)
