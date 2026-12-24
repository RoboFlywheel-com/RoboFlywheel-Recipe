"""Input-collection identity and Dataset descriptors for the global Catalog."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from recipe.common.core import DatasetManifest
from recipe.common.storage import uri_contains, uri_relative_to
from recipe.govern.governance.catalog.errors import CatalogSchemaError


@dataclass(frozen=True, slots=True)
class CatalogDataset:
    """Frozen Dataset metadata stored once in the Collection Catalog manifest."""

    dataset_id: str
    dataset_name: str
    dataset_uri: str
    dataset_relative_path: str
    format_name: str
    format_version: str | None
    source_dataset_fingerprint: str
    expected_episode_count: int
    input_root_uri: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "dataset_id",
            "dataset_name",
            "dataset_uri",
            "format_name",
            "source_dataset_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise CatalogSchemaError(f"{name} must be a non-empty string")
        if not isinstance(self.dataset_relative_path, str):
            raise CatalogSchemaError("dataset_relative_path must be a string")
        if self.input_root_uri is not None and not uri_contains(
            self.input_root_uri, self.dataset_uri
        ):
            raise CatalogSchemaError("Catalog Dataset is outside its input_root_uri")
        if self.format_version is not None and (
            not isinstance(self.format_version, str) or not self.format_version.strip()
        ):
            raise CatalogSchemaError("format_version must be a non-empty string or null")
        if (
            not isinstance(self.expected_episode_count, int)
            or isinstance(self.expected_episode_count, bool)
            or self.expected_episode_count < 0
        ):
            raise CatalogSchemaError("expected_episode_count must be a non-negative integer")

    @classmethod
    def from_manifest(
        cls,
        manifest: DatasetManifest,
        *,
        collection_root_uri: str,
        input_root_uri: str | None = None,
        source_dataset_fingerprint: str,
        format_version: str | None = None,
    ) -> CatalogDataset:
        if manifest.expected_episode_count is None:
            raise CatalogSchemaError("Catalog requires a frozen Dataset episode count")
        if not uri_contains(collection_root_uri, manifest.dataset_uri):
            raise CatalogSchemaError(
                f"Dataset URI {manifest.dataset_uri!r} is outside Collection root "
                f"{collection_root_uri!r}"
            )
        relative = uri_relative_to(manifest.dataset_uri, collection_root_uri)
        parsed = urlsplit(manifest.dataset_uri)
        parts = tuple(part for part in unquote(parsed.path).split("/") if part)
        if not parts:
            raise CatalogSchemaError("Dataset URI must end with a Dataset name")
        return cls(
            dataset_id=manifest.dataset_id,
            dataset_name=parts[-1],
            dataset_uri=manifest.dataset_uri,
            dataset_relative_path=relative,
            format_name=manifest.format_name,
            format_version=format_version,
            source_dataset_fingerprint=source_dataset_fingerprint,
            expected_episode_count=manifest.expected_episode_count,
            input_root_uri=input_root_uri,
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "dataset_id": self.dataset_id,
            "dataset_name": self.dataset_name,
            "dataset_uri": self.dataset_uri,
            "dataset_relative_path": self.dataset_relative_path,
            "expected_episode_count": self.expected_episode_count,
            "format_name": self.format_name,
            "format_version": self.format_version,
            "source_dataset_fingerprint": self.source_dataset_fingerprint,
        }
        if self.input_root_uri is not None:
            result["input_root_uri"] = self.input_root_uri
        return result


@dataclass(frozen=True, slots=True)
class CatalogCollection:
    """One or more input roots represented by a single logical Catalog table."""

    collection_id: str
    root_uri: str | None
    datasets: tuple[CatalogDataset, ...]
    input_roots: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.collection_id, str) or not self.collection_id.strip():
            raise CatalogSchemaError("collection_id must be a non-empty string")
        roots = self.input_roots or (() if self.root_uri is None else (self.root_uri,))
        if not roots or roots != tuple(sorted(set(roots))):
            raise CatalogSchemaError("Collection input_roots must be unique and sorted")
        if len(roots) == 1 and self.root_uri != roots[0]:
            raise CatalogSchemaError("single-root Collection requires root_uri")
        if len(roots) > 1 and self.root_uri is not None:
            raise CatalogSchemaError("multi-root Collection cannot have root_uri")
        if not self.datasets:
            raise CatalogSchemaError("Catalog Collection requires at least one Dataset")
        if any(not isinstance(item, CatalogDataset) for item in self.datasets):
            raise CatalogSchemaError("datasets must contain CatalogDataset values")
        dataset_ids = [item.dataset_id for item in self.datasets]
        dataset_uris = [item.dataset_uri for item in self.datasets]
        if len(dataset_ids) != len(set(dataset_ids)) or len(dataset_uris) != len(set(dataset_uris)):
            raise CatalogSchemaError("Catalog Collection Dataset identities must be unique")
        if tuple(dataset_uris) != tuple(sorted(dataset_uris)):
            raise CatalogSchemaError("Catalog Collection datasets must be sorted by dataset_uri")
        for dataset in self.datasets:
            matching = tuple(root for root in roots if uri_contains(root, dataset.dataset_uri))
            if len(matching) != 1:
                raise CatalogSchemaError("Catalog Dataset must belong to exactly one input root")
            if len(roots) > 1 and dataset.input_root_uri != matching[0]:
                raise CatalogSchemaError("multi-root Catalog Dataset input_root_uri differs")
        expected_id = collection_id_for_roots(roots)
        if self.collection_id != expected_id:
            raise CatalogSchemaError(f"collection_id does not match input roots: {expected_id!r}")

    @classmethod
    def create(
        cls,
        *,
        root_uri: str | None = None,
        input_roots: Iterable[str] = (),
        datasets: Iterable[CatalogDataset],
    ) -> CatalogCollection:
        values = tuple(sorted(datasets, key=lambda item: item.dataset_uri))
        roots = tuple(input_roots) or (() if root_uri is None else (root_uri,))
        return cls(
            collection_id=collection_id_for_roots(roots),
            root_uri=root_uri,
            datasets=values,
            input_roots=roots,
        )

    @property
    def datasets_by_uri(self) -> dict[str, CatalogDataset]:
        return {item.dataset_uri: item for item in self.datasets}

    @property
    def roots(self) -> tuple[str, ...]:
        return self.input_roots or (() if self.root_uri is None else (self.root_uri,))

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "collection_id": self.collection_id,
            "datasets": [
                {"dataset_ordinal": index, **item.to_dict()}
                for index, item in enumerate(self.datasets)
            ],
        }
        if self.root_uri is None:
            result["input_roots"] = list(self.input_roots)
        else:
            result["root_uri"] = self.root_uri
        return result


def collection_id_for_root(root_uri: str) -> str:
    if not isinstance(root_uri, str) or not root_uri.strip():
        raise CatalogSchemaError("root_uri must be a non-empty string")
    digest = hashlib.sha256(root_uri.encode("utf-8")).hexdigest()
    return f"collection_{digest[:32]}"


def collection_id_for_roots(input_roots: tuple[str, ...]) -> str:
    if len(input_roots) == 1:
        return collection_id_for_root(input_roots[0])
    if not input_roots or input_roots != tuple(sorted(set(input_roots))):
        raise CatalogSchemaError("input_roots must be non-empty, unique and sorted")
    payload = json.dumps(input_roots, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "collection_" + hashlib.sha256(payload).hexdigest()[:32]
