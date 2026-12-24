"""Mix compilation from explicit committed read interfaces and Manifest storage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from recipe.common.core.contracts import digest
from recipe.common.core.errors import ConfigurationError
from recipe.common.sorting import TrainingResources
from recipe.common.storage import StoreSet
from recipe.common.storage.artifacts import TrainingArtifacts, exclusive_claim
from recipe.mix.manifest import resolve_training_source_uri
from recipe.mix.mix_spec import MixSpec
from recipe.mix.selection import build_mix, validate_mix


class GovernReceiptReader(Protocol):
    def load(self, digest: str) -> dict[str, object] | None: ...
    def verify(self, receipt: Mapping[str, object], *, read_payload: bool = True) -> None: ...


@dataclass(frozen=True, slots=True)
class MixResult:
    receipt_digest: str
    reused: bool
    artifact_ref: Mapping[str, object]
    mix_digest: str


class MixCompiler:
    def __init__(
        self,
        *,
        sources: Mapping[str, GovernReceiptReader],
        stores: StoreSet,
        manifest_store: str,
        resources: TrainingResources | None = None,
    ) -> None:
        self.sources = dict(sources)
        self.stores = stores
        self.store_name = manifest_store
        self.resources = resources
        stores.require(manifest_store)

    def execute(self, address: str, spec: MixSpec, receipt_digests: Mapping[str, str]) -> MixResult:
        receipts = {}
        for source in spec.sources:
            module = f"govern.{source.use}"
            identity = receipt_digests.get(module)
            if identity is None:
                raise ConfigurationError(f"Mix lacks committed Govern Receipt: {module}")
            store = self.sources.get(source.use)
            if store is None:
                raise ConfigurationError(f"Mix lacks source read interface: {source.use}")
            document = store.load(identity)
            if document is None or document.get("module") != module:
                raise ConfigurationError(f"Govern Receipt missing or module differs: {module}")
            store.verify(document, read_payload=False)
            training = document.get("training")
            catalogs = document.get("catalogs")
            datasets = document.get("datasets")
            if (
                training is None
                and isinstance(datasets, list)
                and any(item["counts"]["failed"] for item in datasets)
            ):
                raise ConfigurationError(
                    f"Mix source {module} has isolated failed Episodes and no consumable "
                    "training closure; inspect its Governance failure records. "
                    "Govern is not rerun implicitly."
                )
            if (
                not isinstance(training, dict)
                or not isinstance(catalogs, list)
                or len(catalogs) != 1
            ):
                raise ConfigurationError(
                    f"Mix source {module} requires Govern training descriptors and one exact "
                    "Catalog. Enable writer.catalog.enabled before the first Govern. "
                    "An already frozen Govern cannot be supplemented implicitly; use a new "
                    "execution_id for a Govern with the required capability."
                )
            catalog = catalogs[0]
            receipts[source.use] = {
                **training,
                "receipt_digest": identity,
                "govern_receipt": document,
                "governance": document["datasets"],
                "catalog": {
                    "manifest_ref": catalog["manifest_ref"],
                    "shards": [{"artifact_ref": ref} for ref in catalog["shard_refs"]],
                },
            }
        sources = spec.compiler_spec()["sources"]
        with TemporaryDirectory(prefix="mix-compile-") as directory:
            artifacts = TrainingArtifacts(
                self.stores, self.store_name, Path(directory), self.resources
            )
            claim = digest(
                {
                    "address": address,
                    "sources": sources,
                    "inputs": dict(receipt_digests),
                }
            )
            with exclusive_claim(
                artifacts.store, f"roboflywheel/mix-claims/{claim}.json", claim
            ) as assert_owned:
                receipt, reused = build_mix(
                    address,
                    {"sources": sources},
                    receipts,
                    artifacts,
                    assert_owned=assert_owned,
                )
            return MixResult(
                receipt["receipt_digest"], reused, receipt["manifest_ref"], receipt["identity"]
            )

    def verify(self, result: MixResult) -> None:
        with TemporaryDirectory(prefix="mix-verify-") as directory:
            artifacts = TrainingArtifacts(
                self.stores, self.store_name, Path(directory), self.resources
            )
            receipt = artifacts.load_key(
                f"roboflywheel/manifests/by-digest/{result.mix_digest}/receipt.json"
            )
            if (
                receipt is None
                or receipt["receipt_digest"] != result.receipt_digest
                or receipt["manifest_ref"] != result.artifact_ref
            ):
                raise ConfigurationError("Mix result differs from committed Receipt")
            validate_mix(receipt, artifacts)


def resolve_mix_source_uri(receipt: Mapping[str, object], row: Mapping[str, object]) -> str:
    """Resolve a v4 row through its source-local Dataset descriptor."""

    if receipt.get("schema_version") != "1" or receipt.get("kind") != "mix":
        raise ConfigurationError("Mix Receipt schema_version differs")
    ordinal = row.get("source_ordinal")
    sources = receipt.get("sources")
    if (
        not isinstance(ordinal, int)
        or isinstance(ordinal, bool)
        or not isinstance(sources, list)
        or ordinal < 0
        or ordinal >= len(sources)
    ):
        raise ConfigurationError("Mix Manifest row has unknown source_ordinal")
    source = sources[ordinal]
    if not isinstance(source, Mapping) or source.get("source_ordinal") != ordinal:
        raise ConfigurationError("Mix Receipt source identity differs")
    datasets = source.get("datasets")
    if not isinstance(datasets, list):
        raise ConfigurationError("Mix Receipt Dataset descriptors are invalid")
    dataset_map: dict[str, object] = {}
    for index, dataset in enumerate(datasets):
        if not isinstance(dataset, Mapping) or dataset.get("dataset_ordinal") != index:
            raise ConfigurationError("Mix Receipt Dataset ordinal differs")
        dataset_map[str(index)] = dict(dataset)
    resolve_training_source_uri({"datasets": dataset_map}, row)
    from recipe.common.storage import join_uri

    ordinal = row["dataset_ordinal"]
    path = row["data_path"]
    assert isinstance(ordinal, int) and isinstance(path, str)
    dataset = datasets[ordinal]
    return join_uri(dataset["read_root_uri"], path)
