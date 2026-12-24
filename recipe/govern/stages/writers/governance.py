"""Governance Sidecar Sink and Driver-side exact-key publication."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextvars import copy_context
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol, cast

from recipe.common.checkpoint.records import CompletionCommit, canonical_json_digest
from recipe.common.core.aggregation import AggregateEpisodeRecord
from recipe.common.core.dataset_outputs import (
    DatasetOutputValue,
    DerivedArtifactRecord,
    EpisodePublicationResult,
)
from recipe.common.core.errors import ContractError, DataInvariantError
from recipe.common.core.models import DatasetManifest, Episode, EpisodeRef, GovernanceOutcome
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import Stage, StageRole
from recipe.common.core.tasks import DatasetTaskPlan, EpisodeRefTask, EpisodeTask
from recipe.common.storage import (
    ArtifactRef,
    OutputKind,
    ResolvedOutputPlan,
    StorageNotFoundError,
    uri_contains,
)
from recipe.common.utils import round_persisted_float
from recipe.govern.checkpoint.run import (
    compute_dataset_source_fingerprint,
    compute_source_fingerprint,
)
from recipe.govern.governance import (
    CatalogCollection,
    CatalogDataset,
    CatalogProjectionError,
    CatalogProjectionResult,
    CatalogProjector,
    CatalogPublicationResult,
    CatalogPublisher,
    CatalogQueryProfile,
    CatalogSchemaError,
    EpisodeDerivation,
    GovernanceCounts,
    GovernanceCoverageError,
    GovernanceEpisodeState,
    GovernanceErrorSummary,
    GovernanceFileIdentity,
    GovernanceFileMetadata,
    GovernanceFormat,
    GovernanceLineage,
    GovernanceOutputSource,
    GovernancePublisher,
    GovernancePublishResult,
    GovernanceRow,
    GovernanceSchemaDescriptor,
    GovernanceSchemaError,
    GovernanceStageRecord,
)
from recipe.govern.governance.catalog.projection import CatalogSpoolPrebuilder
from recipe.govern.governance.dataset_reports import DatasetReportPublication
from recipe.govern.governance.finalization import GovernanceDatasetStats, GovernanceRowSpool
from recipe.govern.governance.frame_detection_publication import (
    FrameDetectionPublisher,
    FrameDetectionSpool,
    commit_task_detections,
    load_published_index_ref,
)
from recipe.govern.governance.frame_detections import is_frame_detection_operator
from recipe.govern.governance.replay_records import (
    PreparedGovernanceRow,
    PreparedTaskReplay,
    ReplayEncodingSpec,
)
from recipe.govern.governance.segmented_finalization import (
    PreparedContribution,
    SegmentedGovernanceSpool,
)
from recipe.govern.stages.operators._frame_detections import (
    FRAME_DETECTIONS_KEY,
    without_frame_detection_positions,
)
from recipe.govern.stages.operators.derivation import DerivationTask

if TYPE_CHECKING:
    from recipe.govern.materialization import DatasetPublicationSummary
    from recipe.govern.vector.faiss_ray import FaissIndexCoordinator

_LOGGER = logging.getLogger(__name__)
_SQLITE_BATCH_ROW_LIMIT = 10_000


class _DatasetTaskSource(Protocol):
    @property
    def manifests(self) -> tuple[DatasetManifest, ...]: ...

    def iter_dataset_tasks(self, manifest: DatasetManifest) -> Iterator[EpisodeRefTask]: ...

    def dataset_operator_results(self, manifest: DatasetManifest) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class GovernanceTaskResult:
    """Serializable Governance rows emitted for one Episode task."""

    dataset_uri: str
    task_id: str
    rows: tuple[GovernanceRow, ...]
    derivations: tuple[EpisodeDerivation, ...] = ()
    dataset_outputs: tuple[tuple[str, tuple[DatasetOutputValue, ...]], ...] = ()
    aggregate_episodes: tuple[AggregateEpisodeRecord, ...] = ()
    publication_results: tuple[EpisodePublicationResult, ...] = ()
    frame_detections: tuple[tuple[str, dict[str, object]], ...] | None = None
    completion_credentials: tuple[tuple[str, str], ...] = field(
        default=(),
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not self.dataset_uri.strip() or not self.task_id.strip() or not self.rows:
            raise ValueError("GovernanceTaskResult requires dataset_uri, task_id, and rows")
        if any(row.source_ref.dataset_uri != self.dataset_uri for row in self.rows):
            raise ValueError("GovernanceTaskResult rows must belong to dataset_uri")
        episode_uids = {row.episode_uid for row in self.rows}
        if self.frame_detections is not None:
            detection_uids = [uid for uid, _ in self.frame_detections]
            if len(detection_uids) != len(episode_uids) or set(detection_uids) != episode_uids:
                raise ValueError("frame detections must exactly cover Task rows")
            if any(not isinstance(facts, dict) for _, facts in self.frame_detections):
                raise TypeError("frame detections must be mappings")
        if (
            self.publication_results
            and {item.episode_uid for item in self.publication_results} != episode_uids
        ):
            raise ValueError("GovernanceTaskResult publication results must cover its rows")
        if len({item.episode_uid for item in self.publication_results}) != len(
            self.publication_results
        ):
            raise ValueError("GovernanceTaskResult has duplicate publication results")
        if any(item.dataset_uri != self.dataset_uri for item in self.publication_results):
            raise ValueError("GovernanceTaskResult publication Dataset URI conflicts")
        if any(not isinstance(item, AggregateEpisodeRecord) for item in self.aggregate_episodes):
            raise TypeError("aggregate_episodes must contain AggregateEpisodeRecord values")
        aggregate_episode_uids = {item.episode_uid for item in self.aggregate_episodes}
        if self.aggregate_episodes and aggregate_episode_uids != episode_uids:
            raise ValueError("GovernanceTaskResult aggregate_episodes must match its rows")
        if any(not isinstance(item, EpisodeDerivation) for item in self.derivations):
            raise TypeError("derivations must contain EpisodeDerivation values")
        if any(item.dataset_uri != self.dataset_uri for item in self.derivations):
            raise ValueError("GovernanceTaskResult derivations must belong to dataset_uri")
        if any(item.parent_episode_uid not in episode_uids for item in self.derivations):
            raise ValueError("GovernanceTaskResult derivations must belong to its rows")
        output_uids = [uid for uid, _ in self.dataset_outputs]
        if len(output_uids) != len(set(output_uids)) or any(
            uid not in episode_uids for uid in output_uids
        ):
            raise ValueError("GovernanceTaskResult Dataset outputs must belong to its rows")
        for _, outputs in self.dataset_outputs:
            keys = [item.key for item in outputs]
            if any(not isinstance(item, DatasetOutputValue) for item in outputs):
                raise TypeError("dataset_outputs must contain DatasetOutputValue values")
            if len(keys) != len(set(keys)):
                raise ValueError("GovernanceTaskResult contains duplicate Dataset output keys")
        credential_uids = [uid for uid, _ in self.completion_credentials]
        if self.completion_credentials and (
            set(credential_uids) != episode_uids
            or len(credential_uids) != len(set(credential_uids))
            or any(
                len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)
                for _, digest in self.completion_credentials
            )
        ):
            raise ValueError(
                "GovernanceTaskResult completion credentials must exactly cover its rows"
            )

    @property
    def episode_uids(self) -> tuple[str, ...]:
        return tuple(row.episode_uid for row in self.rows)

    def with_completion_credentials(
        self,
        credentials: Mapping[str, str],
    ) -> GovernanceTaskResult:
        """Attach transient commit acknowledgements without changing the persisted result."""

        return replace(
            self,
            completion_credentials=tuple(
                (uid, credentials[uid]) for uid in self.episode_uids if uid in credentials
            ),
        )

    def with_derived_artifacts(
        self,
        records: Iterable[tuple[str, DerivedArtifactRecord]],
    ) -> GovernanceTaskResult:
        by_episode: dict[str, list[DerivedArtifactRecord]] = {}
        episode_uids = set(self.episode_uids)
        for episode_uid, record in records:
            if episode_uid in episode_uids:
                by_episode.setdefault(episode_uid, []).append(record)
        if not by_episode:
            return self
        rows = []
        for row in self.rows:
            derived = tuple(by_episode.get(row.episode_uid, ()))
            existing_derived = getattr(row, "derived_artifacts", None)
            if any(
                record.dataset_identity != row.identity.dataset_id
                or record.producer_run_id != row.identity.run_id
                for record in derived
            ):
                raise DataInvariantError(
                    f"DerivedArtifactRecord identity conflicts for Episode {row.episode_uid}"
                )
            rows.append(
                replace(
                    row,
                    artifact_refs=(*row.artifact_refs, *(item.artifact_ref for item in derived)),
                    derived_artifacts=(
                        *(existing_derived if existing_derived is not None else ()),
                        *derived,
                    ),
                )
            )
        return replace(self, rows=tuple(rows))

    def to_dict(self) -> dict[str, object]:
        return self._to_dict(lambda row: row.to_dict())

    def _to_dict(
        self, encode_row: Callable[[GovernanceRow], dict[str, object]]
    ) -> dict[str, object]:
        dataset_outputs = getattr(self, "dataset_outputs", ())
        result: dict[str, object] = {
            "dataset_uri": self.dataset_uri,
            "derivations": [item.to_dict() for item in self.derivations],
            "rows": [encode_row(row) for row in self.rows],
            "task_id": self.task_id,
        }
        if dataset_outputs:
            result["dataset_outputs"] = [
                {
                    "episode_uid": episode_uid,
                    "outputs": [item.to_dict() for item in outputs],
                }
                for episode_uid, outputs in dataset_outputs
            ]
        publication_results = getattr(self, "publication_results", ())
        if publication_results:
            result["publication_results"] = [item.to_dict() for item in publication_results]
        aggregate_episodes = getattr(self, "aggregate_episodes", ())
        if aggregate_episodes:
            result["aggregate_episodes"] = [item.to_dict() for item in aggregate_episodes]
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceTaskResult:
        required = {"dataset_uri", "rows", "task_id"}
        allowed = {
            *required,
            "aggregate_episodes",
            "dataset_outputs",
            "derivations",
            "publication_results",
        }
        if not required.issubset(raw) or not set(raw).issubset(allowed):
            raise ValueError("invalid GovernanceTaskResult fields")
        dataset_uri, task_id, rows = raw["dataset_uri"], raw["task_id"], raw["rows"]
        if not isinstance(dataset_uri, str) or not dataset_uri.strip():
            raise ValueError("GovernanceTaskResult dataset_uri must be non-empty")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("GovernanceTaskResult task_id must be non-empty")
        if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
            raise ValueError("GovernanceTaskResult rows must be mappings")
        derivations = raw.get("derivations", [])
        if not isinstance(derivations, list) or any(
            not isinstance(item, Mapping) for item in derivations
        ):
            raise ValueError("GovernanceTaskResult derivations must be mappings")
        aggregate_episodes_raw = raw.get("aggregate_episodes", [])
        if not isinstance(aggregate_episodes_raw, list) or any(
            not isinstance(item, Mapping) for item in aggregate_episodes_raw
        ):
            raise ValueError("GovernanceTaskResult aggregate_episodes must be mappings")
        outputs_raw = raw.get("dataset_outputs", [])
        if not isinstance(outputs_raw, list) or any(
            not isinstance(item, Mapping) for item in outputs_raw
        ):
            raise ValueError("GovernanceTaskResult dataset_outputs must be mappings")
        parsed_outputs: list[tuple[str, tuple[DatasetOutputValue, ...]]] = []
        for item in outputs_raw:
            if set(item) != {"episode_uid", "outputs"}:
                raise ValueError("invalid GovernanceTaskResult dataset output fields")
            episode_uid = item["episode_uid"]
            values = item["outputs"]
            if not isinstance(episode_uid, str) or not episode_uid:
                raise ValueError("Dataset output episode_uid must be non-empty")
            if not isinstance(values, list) or any(
                not isinstance(value, Mapping) for value in values
            ):
                raise ValueError("Dataset output values must be mappings")
            parsed_outputs.append(
                (episode_uid, tuple(DatasetOutputValue.from_dict(value) for value in values))
            )
        publication_raw = raw.get("publication_results", [])
        if not isinstance(publication_raw, list) or any(
            not isinstance(item, Mapping) for item in publication_raw
        ):
            raise ValueError("GovernanceTaskResult publication_results must be mappings")
        return cls(
            dataset_uri=dataset_uri,
            task_id=task_id,
            rows=tuple(GovernanceRow.from_dict(row) for row in rows),
            derivations=tuple(EpisodeDerivation.from_dict(item) for item in derivations),
            dataset_outputs=tuple(parsed_outputs),
            publication_results=tuple(
                EpisodePublicationResult.from_dict(item) for item in publication_raw
            ),
            aggregate_episodes=tuple(
                AggregateEpisodeRecord.from_dict(item) for item in aggregate_episodes_raw
            ),
        )

    def checkpoint_completion_records(self) -> tuple[CompletionCommit, ...]:
        dataset_outputs = getattr(self, "dataset_outputs", ())
        derivations_by_uid: dict[str, list[dict[str, object]]] = {}
        for item in self.derivations:
            derivations_by_uid.setdefault(item.parent_episode_uid, []).append(item.to_dict())
        outputs_by_uid: dict[str, list[dict[str, object]]] = {}
        for episode_uid, outputs in dataset_outputs:
            outputs_by_uid.setdefault(episode_uid, []).extend(item.to_dict() for item in outputs)
        publications_by_uid = {
            item.episode_uid: item.to_dict() for item in getattr(self, "publication_results", ())
        }
        aggregate_by_uid = {
            item.episode_uid: item.to_dict() for item in getattr(self, "aggregate_episodes", ())
        }
        commits = []
        for row in self.rows:
            row_dict = row.to_dict()
            commits.append(
                CompletionCommit(
                    episode_uid=row.episode_uid,
                    dataset_id=row.identity.dataset_id,
                    artifacts=(),
                    governance_row_digest=canonical_json_digest(
                        {
                            "governance_row": row_dict,
                            "publication_result": publications_by_uid[row.episode_uid],
                        }
                        if row.episode_uid in publications_by_uid
                        else row_dict
                    ),
                    restore_payload={
                        "derivations": derivations_by_uid.get(row.episode_uid, []),
                        "governance_row": row_dict,
                        "dataset_outputs": outputs_by_uid.get(row.episode_uid, []),
                        **(
                            {"publication_result": publications_by_uid[row.episode_uid]}
                            if row.episode_uid in publications_by_uid
                            else {}
                        ),
                        **(
                            {"aggregate_episode": aggregate_by_uid[row.episode_uid]}
                            if row.episode_uid in aggregate_by_uid
                            else {}
                        ),
                    },
                )
            )
        return tuple(commits)


@dataclass(frozen=True, slots=True)
class GovernanceDatasetWriteResult:
    """Published Governance run summary for one source dataset."""

    dataset_id: str
    source_dataset_uri: str
    run_id: str
    storage_format: GovernanceFormat
    store_name: str
    artifact_ref: ArtifactRef
    row_count: int
    counts: GovernanceCounts
    published: bool
    output_form: str = "single"
    part_count: int = 1
    part_artifact_refs: tuple[ArtifactRef, ...] = ()
    frame_detection_index_ref: ArtifactRef | None = None

    def __post_init__(self) -> None:
        if self.output_form not in {"single", "sharded"}:
            raise ValueError("invalid Governance output_form")
        if self.output_form == "single" and (self.part_count != 1 or self.part_artifact_refs):
            raise ValueError("single Governance output has invalid part fields")
        if self.output_form == "sharded" and self.part_count != len(self.part_artifact_refs):
            raise ValueError("sharded Governance part_count differs from artifacts")

    def to_dict(self) -> dict[str, object]:
        result = {
            "artifact_ref": self.artifact_ref.to_dict(),
            "counts": self.counts.to_dict(),
            "dataset_id": self.dataset_id,
            "output_form": self.output_form,
            "part_artifact_refs": [ref.to_dict() for ref in self.part_artifact_refs],
            "part_count": self.part_count,
            "published": self.published,
            "row_count": self.row_count,
            "run_id": self.run_id,
            "source_dataset_uri": self.source_dataset_uri,
            "storage_format": self.storage_format.value,
            "store_name": self.store_name,
        }
        if self.frame_detection_index_ref is not None:
            result["frame_detection_index_ref"] = self.frame_detection_index_ref.to_dict()
        return result

    def to_checkpoint_dict(self) -> dict[str, object]:
        result = self.to_dict()
        result.pop("frame_detection_index_ref", None)
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceDatasetWriteResult:
        expected = {
            "artifact_ref",
            "counts",
            "dataset_id",
            "output_form",
            "part_artifact_refs",
            "part_count",
            "published",
            "row_count",
            "run_id",
            "source_dataset_uri",
            "storage_format",
            "store_name",
        }
        if set(raw) not in (expected, expected | {"frame_detection_index_ref"}):
            raise ValueError("invalid GovernanceDatasetWriteResult fields")
        artifact_raw = raw["artifact_ref"]
        counts_raw = raw["counts"]
        if not isinstance(artifact_raw, Mapping) or not isinstance(counts_raw, Mapping):
            raise ValueError("artifact_ref and counts must be mappings")
        strings = {
            name: raw[name]
            for name in (
                "dataset_id",
                "run_id",
                "source_dataset_uri",
                "storage_format",
                "store_name",
            )
        }
        if any(not isinstance(value, str) or not value for value in strings.values()):
            raise ValueError("Governance result string fields must be non-empty")
        row_count = _non_negative_int(raw, "row_count")
        published = raw["published"]
        if not isinstance(published, bool):
            raise ValueError("published must be a boolean")
        counts = GovernanceCounts.from_dict(counts_raw)
        if counts.total != row_count:
            raise ValueError("row_count differs from counts")
        output_form = raw["output_form"]
        part_count = raw["part_count"]
        part_refs_raw = raw["part_artifact_refs"]
        if output_form not in {"single", "sharded"}:
            raise ValueError("invalid Governance output_form")
        if not isinstance(part_count, int) or isinstance(part_count, bool) or part_count <= 0:
            raise ValueError("part_count must be a positive integer")
        if not isinstance(part_refs_raw, list) or any(
            not isinstance(item, Mapping) for item in part_refs_raw
        ):
            raise ValueError("part_artifact_refs must be mappings")
        part_artifact_refs = tuple(ArtifactRef.from_dict(item) for item in part_refs_raw)
        return cls(
            dataset_id=cast(str, strings["dataset_id"]),
            source_dataset_uri=cast(str, strings["source_dataset_uri"]),
            run_id=cast(str, strings["run_id"]),
            storage_format=GovernanceFormat(cast(str, strings["storage_format"])),
            store_name=cast(str, strings["store_name"]),
            artifact_ref=ArtifactRef.from_dict(artifact_raw),
            row_count=row_count,
            counts=counts,
            published=published,
            output_form=output_form,
            part_count=part_count,
            part_artifact_refs=part_artifact_refs,
            frame_detection_index_ref=(
                None
                if "frame_detection_index_ref" not in raw
                else ArtifactRef.from_dict(
                    cast(Mapping[str, object], raw["frame_detection_index_ref"])
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class GovernanceCollectionWriteResult:
    datasets: tuple[GovernanceDatasetWriteResult, ...]
    catalogs: tuple[CatalogPublicationResult, ...] = ()
    dataset_publications: tuple[DatasetPublicationSummary, ...] = ()
    dataset_reports: tuple[DatasetReportPublication, ...] = ()

    def __post_init__(self) -> None:
        if len(self.catalogs) > 1:
            raise ValueError("a Governance run may publish at most one Collection Catalog")
        publication_ids = [item.dataset_id for item in self.dataset_publications]
        if len(publication_ids) != len(set(publication_ids)):
            raise ValueError("Dataset publication summaries contain duplicate Dataset IDs")
        if not self.catalogs:
            return
        catalog = self.catalogs[0]
        if catalog.row_count != sum(dataset.row_count for dataset in self.datasets):
            raise ValueError("Catalog row_count differs from all Governance Dataset rows")
        run_ids = {dataset.run_id for dataset in self.datasets}
        if run_ids != {catalog.run_id}:
            raise ValueError("Catalog run_id differs from its Governance Dataset runs")
        dataset_ids = {dataset.dataset_id for dataset in self.datasets}
        if catalog.dataset_ids and set(catalog.dataset_ids) != dataset_ids:
            raise ValueError("Catalog Dataset coverage differs from Governance publications")

    @property
    def catalog(self) -> CatalogPublicationResult | None:
        """Compatibility accessor for the common single-Dataset result."""

        return self.catalogs[0] if len(self.catalogs) == 1 else None

    @property
    def total_episodes(self) -> int:
        return sum(dataset.row_count for dataset in self.datasets)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "kind": "governance_sidecar",
            "datasets": [dataset.to_dict() for dataset in self.datasets],
        }
        if self.catalogs:
            result["catalogs"] = [catalog.to_dict() for catalog in self.catalogs]
        if self.dataset_publications:
            result["dataset_publications"] = [item.to_dict() for item in self.dataset_publications]
        if self.dataset_reports:
            result["dataset_reports"] = [item.to_dict() for item in self.dataset_reports]
        return result

    def to_checkpoint_dict(self) -> dict[str, object]:
        """Retain Dataset report identities; rebuild frame references from their index."""

        result = self.to_dict()
        for dataset in cast(list[dict[str, object]], result["datasets"]):
            dataset.pop("frame_detection_index_ref", None)
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GovernanceCollectionWriteResult:
        legacy = {"datasets", "kind"}
        legacy_catalog = {*legacy, "catalog"}
        current = {*legacy, "catalogs"}
        with_publications = {*legacy, "dataset_publications"}
        legacy_catalog_with_publications = {*legacy_catalog, "dataset_publications"}
        current_with_publications = {*current, "dataset_publications"}
        if (
            set(raw) - {"dataset_reports"}
            not in (
                legacy,
                legacy_catalog,
                current,
                with_publications,
                legacy_catalog_with_publications,
                current_with_publications,
            )
            or raw.get("kind") != "governance_sidecar"
        ):
            raise ValueError("invalid GovernanceCollectionWriteResult fields")
        datasets = raw["datasets"]
        if not isinstance(datasets, list) or any(
            not isinstance(item, Mapping) for item in datasets
        ):
            raise ValueError("Governance datasets must be a list of mappings")
        if "catalogs" in raw:
            catalogs_raw = raw["catalogs"]
            if not isinstance(catalogs_raw, list) or any(
                not isinstance(item, Mapping) for item in catalogs_raw
            ):
                raise ValueError("Governance Catalog summaries must be mappings")
        else:
            catalog_raw = raw.get("catalog")
            if catalog_raw is not None and not isinstance(catalog_raw, Mapping):
                raise ValueError("Governance Catalog summary must be a mapping")
            catalogs_raw = [] if catalog_raw is None else [catalog_raw]
        publications_raw = raw.get("dataset_publications", [])
        if not isinstance(publications_raw, list) or any(
            not isinstance(item, Mapping) for item in publications_raw
        ):
            raise ValueError("Dataset publication summaries must be mappings")
        from recipe.govern.materialization import DatasetPublicationSummary

        reports = raw.get("dataset_reports", [])
        if not isinstance(reports, list) or any(not isinstance(item, Mapping) for item in reports):
            raise ValueError("Dataset reports must be mappings")

        return cls(
            tuple(GovernanceDatasetWriteResult.from_dict(item) for item in datasets),
            tuple(CatalogPublicationResult.from_dict(item) for item in catalogs_raw),
            tuple(DatasetPublicationSummary.from_dict(item) for item in publications_raw),
            tuple(DatasetReportPublication.from_dict(item) for item in reports),
        )

    @classmethod
    def from_checkpoint_dict(cls, raw: Mapping[str, object]) -> GovernanceCollectionWriteResult:
        """Ignore auxiliary references left by older checkpoint summaries."""

        datasets = raw.get("datasets")
        if not isinstance(datasets, list):
            return cls.from_dict(raw)
        cleaned = dict(raw)
        cleaned["datasets"] = [
            {key: value for key, value in item.items() if key != "frame_detection_index_ref"}
            if isinstance(item, Mapping)
            else item
            for item in datasets
        ]
        return cls.from_dict(cleaned)

    def with_dataset_publications(
        self, publications: Iterable[DatasetPublicationSummary]
    ) -> GovernanceCollectionWriteResult:
        return GovernanceCollectionWriteResult(
            self.datasets,
            self.catalogs,
            tuple(publications),
            self.dataset_reports,
        )


@dataclass(frozen=True, slots=True)
class GovernanceDatasetFinalizationFailure:
    """Durable diagnostic for one dataset that failed finalization."""

    dataset_id: str
    source_dataset_uri: str
    run_id: str
    expected_row_count: int
    error_type: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "error": {"message": self.message, "type": self.error_type},
            "row_count": self.expected_row_count,
            "run_id": self.run_id,
            "source_dataset_uri": self.source_dataset_uri,
            "status": "incomplete",
        }


class GovernanceFinalizationError(DataInvariantError):
    """Aggregate per-dataset failures after all independent publications were attempted."""

    def __init__(
        self,
        publications: tuple[GovernanceDatasetWriteResult, ...],
        failures: tuple[GovernanceDatasetFinalizationFailure, ...],
    ) -> None:
        if not failures:
            raise ValueError("GovernanceFinalizationError requires at least one failure")
        self.publications = publications
        self.failures = failures
        datasets = ", ".join(failure.dataset_id for failure in failures)
        super().__init__(
            f"Governance finalization failed for {len(failures)} dataset(s): {datasets}"
        )

    def to_output_summary(self) -> dict[str, object]:
        datasets: list[dict[str, object]] = []
        for publication in self.publications:
            item = publication.to_checkpoint_dict()
            item["status"] = "published"
            datasets.append(item)
        datasets.extend(failure.to_dict() for failure in self.failures)
        datasets.sort(key=lambda item: str(item["source_dataset_uri"]))
        return {
            "datasets": datasets,
            "kind": "governance_sidecar",
            "status": "incomplete",
        }


@dataclass(frozen=True, slots=True)
class GovernancePublicationQueueReport:
    """Observed Dataset publication concurrency and terminal accounting."""

    dataset_count: int
    max_active_datasets_observed: int
    completed_datasets: int
    failed_datasets: int

    def __post_init__(self) -> None:
        values = (
            self.dataset_count,
            self.max_active_datasets_observed,
            self.completed_datasets,
            self.failed_datasets,
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in values
        ):
            raise ValueError("publication queue counters must be non-negative integers")
        if self.completed_datasets + self.failed_datasets != self.dataset_count:
            raise ValueError("publication queue terminal accounting differs from dataset_count")

    def to_dict(self) -> dict[str, int]:
        return {
            "completed_datasets": self.completed_datasets,
            "dataset_count": self.dataset_count,
            "failed_datasets": self.failed_datasets,
            "max_active_datasets_observed": self.max_active_datasets_observed,
        }


@component(
    name="governance_sidecar", kind=ComponentKind.WRITER, inject=("faiss_index_coordinator",)
)
class GovernanceSidecarWriter(Stage[EpisodeTask, GovernanceTaskResult]):
    CONFIGURATION_STAGE_NAME = "governance_writer"
    role = StageRole.SINK

    @staticmethod
    def validate_configuration(
        *,
        format: str = "parquet",
        catalog: object = None,
        faiss_index_coordinator: FaissIndexCoordinator | None = None,
    ) -> tuple[GovernanceFormat, bool]:
        try:
            storage_format = GovernanceFormat(format)
        except ValueError as error:
            raise ValueError("Governance writer format must be 'parquet' or 'jsonl'") from error
        catalog_enabled = _parse_catalog_configuration(catalog)
        if catalog_enabled and storage_format is not GovernanceFormat.PARQUET:
            raise CatalogSchemaError(
                "writer.catalog.enabled: true requires Governance format 'parquet'"
            )
        return (storage_format, catalog_enabled)

    def __init__(
        self,
        *,
        format: str = "parquet",
        catalog: object = None,
        faiss_index_coordinator: FaissIndexCoordinator | None = None,
    ) -> None:
        super().__init__(name="governance_writer", role=StageRole.SINK)
        (self.storage_format, self.catalog_enabled) = (
            GovernanceSidecarWriter.validate_configuration(
                format=format, catalog=catalog, faiss_index_coordinator=faiss_index_coordinator
            )
        )
        self.governance_schema = GovernanceSchemaDescriptor()
        self.catalog_query_profile = CatalogQueryProfile(self.governance_schema)
        self._internal_outputs: frozenset[tuple[GovernanceOutputSource, str, str]] = frozenset()
        self._faiss_index_coordinator = faiss_index_coordinator
        self._staged_faiss_indexes: tuple[Any, ...] | None = None
        self._prepared = False
        self.frame_detections_enabled = False
        self.dataset_reports: tuple[DatasetReportPublication, ...] = ()
        self._finalized = False
        self._manifests: dict[str, DatasetManifest] = {}
        self._refs: dict[str, dict[str, EpisodeRef]] = {}
        self._sealed_source: _DatasetTaskSource | None = None
        self._identities: dict[str, GovernanceFileIdentity] = {}
        self._dataset_operator_results: dict[str, dict[str, Any]] = {}
        self._contiguous_source_orders: dict[str, bool] = {}
        self._catalog_projection_results: tuple[CatalogProjectionResult, ...] = ()
        self._catalog_publication_results: tuple[CatalogPublicationResult, ...] = ()
        self._publication_queue_report: GovernancePublicationQueueReport | None = None

    @property
    def is_ignored(self) -> bool:
        return False

    def validate_frame_detection_outputs(
        self, output_plan: ResolvedOutputPlan, run_id: str
    ) -> None:
        if not self.frame_detections_enabled:
            return
        from recipe.common.storage import StorageRole
        from recipe.govern.governance.frame_detection_publication import task_detection_key
        from recipe.govern.governance.frame_detections import block_key, index_key
        from recipe.govern.governance.paths import join_dataset_uri

        for dataset in output_plan.datasets:
            target = dataset.require(OutputKind.GOVERNANCE)
            validate_write = getattr(target.store, "_validate_write_target", None)
            if validate_write is not None:
                for key in (
                    index_key(run_id),
                    block_key(run_id, 0),
                    task_detection_key(run_id, "probe"),
                ):
                    location = target.store.parse_location(
                        join_dataset_uri(target.root_uri, key), role=StorageRole.GOVERNANCE
                    )
                    validate_write(location)

    def fingerprint_payload(self) -> dict[str, object]:
        # Catalog configuration is deliberately excluded from the governance plan
        # identity so a failed projection can be repaired without Episode recomputation.
        return {"format": self.storage_format.value, "type": "governance_sidecar"}

    @property
    def catalog_query_profile_digest(self) -> str | None:
        return self.catalog_query_profile.digest if self.catalog_enabled else None

    @property
    def catalog_projection_results(self) -> tuple[CatalogProjectionResult, ...]:
        """Return verified local projections in Dataset URI order."""

        return self._catalog_projection_results

    @property
    def catalog_projection_result(self) -> CatalogProjectionResult | None:
        return (
            self._catalog_projection_results[0]
            if len(self._catalog_projection_results) == 1
            else None
        )

    @property
    def catalog_publication_results(self) -> tuple[CatalogPublicationResult, ...]:
        """Return durable Catalog publications in Dataset URI order."""

        return self._catalog_publication_results

    @property
    def catalog_publication_result(self) -> CatalogPublicationResult | None:
        return (
            self._catalog_publication_results[0]
            if len(self._catalog_publication_results) == 1
            else None
        )

    @property
    def publication_queue_report(self) -> GovernancePublicationQueueReport | None:
        """Return terminal bounded-publication evidence after finalization is attempted."""

        return self._publication_queue_report

    def build_catalog_collection(
        self,
        *,
        root_uri: str | None,
        input_roots: tuple[str, ...] = (),
    ) -> CatalogCollection:
        """Freeze Collection/Dataset metadata after Writer preparation."""

        self._require_prepared()
        roots = input_roots or (() if root_uri is None else (root_uri,))
        if len(roots) > 1:
            self.catalog_query_profile = self.catalog_query_profile.for_multi_root()
        datasets = []
        for dataset_uri in sorted(self._manifests):
            matching = tuple(root for root in roots if uri_contains(root, dataset_uri))
            if len(matching) != 1:
                raise ContractError(
                    f"Catalog Dataset {dataset_uri!r} must belong to one input root"
                )
            datasets.append(
                CatalogDataset.from_manifest(
                    self._manifests[dataset_uri],
                    collection_root_uri=matching[0],
                    input_root_uri=matching[0] if len(roots) > 1 else None,
                    source_dataset_fingerprint=(
                        self._identities[dataset_uri].source_dataset_fingerprint
                    ),
                )
            )
        return CatalogCollection.create(
            root_uri=root_uri,
            input_roots=roots,
            datasets=datasets,
        )

    def bind_internal_outputs(
        self, outputs: frozenset[tuple[GovernanceOutputSource, str, str]]
    ) -> None:
        """Keep declared transport-only output identities out of public projections."""
        if self._prepared:
            raise ContractError("internal outputs must be bound before Writer preparation")
        if not isinstance(outputs, frozenset) or any(
            not isinstance(item, tuple)
            or len(item) != 3
            or not isinstance(item[0], GovernanceOutputSource)
            or not all(isinstance(value, str) and value.strip() for value in item[1:])
            for item in outputs
        ):
            raise ContractError("internal outputs require qualified source, Stage and key")
        self._internal_outputs = outputs

    def _prepare_schema(
        self,
        governance_schema: GovernanceSchemaDescriptor | None,
        catalog_query_profile: CatalogQueryProfile | None,
    ) -> None:
        if self._prepared:
            raise ContractError("GovernanceSidecarWriter.prepare() may only be called once")
        if (governance_schema is None) != (catalog_query_profile is None):
            raise ContractError(
                "governance_schema and catalog_query_profile must both be provided or omitted"
            )
        schema = governance_schema or GovernanceSchemaDescriptor()
        profile = catalog_query_profile or CatalogQueryProfile(schema)
        if profile.governance_schema != schema:
            raise ContractError("Catalog query profile differs from Governance schema")
        if self._internal_outputs.intersection(
            (item.source, item.stage_name, item.key) for item in schema.outputs
        ):
            raise ContractError("an internal output cannot also be a public Governance column")
        self.governance_schema = schema
        self.catalog_query_profile = profile

    def prepare(
        self,
        plans: Iterable[DatasetTaskPlan],
        *,
        run_id: str,
        governance_plan_fingerprint: str,
        governance_schema: GovernanceSchemaDescriptor | None = None,
        catalog_query_profile: CatalogQueryProfile | None = None,
    ) -> None:
        self._prepare_schema(governance_schema, catalog_query_profile)
        values = tuple(plans)
        if not values:
            raise DataInvariantError("GovernanceSidecarWriter requires at least one dataset plan")
        for plan in values:
            manifest = plan.manifest
            dataset_uri = manifest.dataset_uri
            if dataset_uri in self._manifests:
                raise DataInvariantError("duplicate Governance dataset plan")
            refs = {ref.episode_uid: ref for task in plan.tasks for ref in task.episode_refs}
            if len(refs) != sum(len(task.episode_refs) for task in plan.tasks):
                raise DataInvariantError("Governance plan contains duplicate Episode refs")
            self._manifests[dataset_uri] = manifest
            self._refs[dataset_uri] = refs
            self._contiguous_source_orders[dataset_uri] = all(
                ref.source_ref.source_order == index for index, ref in enumerate(refs.values())
            )
            self._dataset_operator_results[dataset_uri] = deepcopy(plan.dataset_operator_results)
            self._identities[dataset_uri] = GovernanceFileIdentity(
                run_id=run_id,
                dataset_id=manifest.dataset_id,
                dataset_uri=dataset_uri,
                format_name=manifest.format_name,
                source_dataset_fingerprint=compute_source_fingerprint((plan,)),
                governance_plan_fingerprint=governance_plan_fingerprint,
                governance_schema_digest=self.governance_schema.digest,
            )
        self._prepared = True

    def merge_dataset_operator_results(
        self, results_by_dataset: Mapping[str, Mapping[str, Any]]
    ) -> None:
        self._require_writable()
        if set(results_by_dataset) != set(self._manifests):
            raise ContractError("dataset aggregate results differ from Writer preparation")
        for dataset_uri, results in results_by_dataset.items():
            merged = deepcopy(self._dataset_operator_results.get(dataset_uri, {}))
            for name, value in results.items():
                copied = deepcopy(value)
                if name in merged and merged[name] != copied:
                    raise ContractError(f"dataset operator result changed during merge: {name!r}")
                merged[name] = copied
            self._dataset_operator_results[dataset_uri] = merged

    def prepare_faiss(self, plans: Iterable[DatasetTaskPlan]) -> None:
        if self._faiss_index_coordinator is not None:
            self._faiss_index_coordinator.prepare(plans)

    def prepare_faiss_source(self, source: _DatasetTaskSource) -> None:
        if self._faiss_index_coordinator is not None:
            self._faiss_index_coordinator.prepare_task_source(cast(Any, source))

    @property
    def supports_prepared_publication(self) -> bool:
        return self._faiss_index_coordinator is None and self._embedding_dedup_threshold() is None

    def get_prepared_identity(self, dataset_uri: str) -> GovernanceFileIdentity:
        self._require_prepared()
        return self._identities[dataset_uri]

    def iter_dataset_report_inputs(self) -> Iterator[tuple[DatasetManifest, Mapping[str, Any]]]:
        """Read prepared frozen Dataset facts without copying Episode payloads."""
        self._require_prepared()
        for uri, manifest in self._manifests.items():
            yield manifest, self._dataset_operator_results.get(uri, {})

    def finish_prepared_publication(
        self, output: GovernanceCollectionWriteResult, *, projection: CatalogProjectionResult
    ) -> GovernanceCollectionWriteResult:
        """Accept already verified publications while preserving Writer lifecycle checks."""
        self._require_writable()
        if not self.supports_prepared_publication:
            raise ContractError("prepared publication cannot omit required outputs")
        actual = {item.source_dataset_uri: item for item in output.datasets}
        if set(actual) != set(self._manifests) or len(actual) != len(output.datasets):
            raise DataInvariantError("prepared publication Dataset coverage differs")
        for uri, value in actual.items():
            identity = self._identities[uri]
            if (
                value.run_id != identity.run_id
                or value.dataset_id != identity.dataset_id
                or value.row_count != self._manifests[uri].expected_episode_count
                or value.storage_format != self.storage_format
                or (self.frame_detections_enabled and value.frame_detection_index_ref is None)
            ):
                raise DataInvariantError("prepared publication identity or coverage differs")
        if (
            not self.catalog_enabled
            or len(output.catalogs) != 1
            or projection.query_profile != self.catalog_query_profile
            or output.catalogs[0].query_profile_digest != self.catalog_query_profile.digest
            or projection.row_count != output.total_episodes
        ):
            raise DataInvariantError("prepared publication Catalog differs")
        self._catalog_projection_results = (projection,)
        self._catalog_publication_results = output.catalogs
        self._finalized = True
        return output

    def _stage_faiss_outputs(self) -> tuple[Any, ...]:
        if self._staged_faiss_indexes is not None:
            return self._staged_faiss_indexes
        coordinator = self._faiss_index_coordinator
        threshold = self._embedding_dedup_threshold()
        if coordinator is None:
            if threshold is not None:
                raise ContractError(
                    "embedding_dedup requires video_embedding output_mode='faiss' "
                    "and a FaissIndexCoordinator"
                )
            self._staged_faiss_indexes = ()
            return ()
        staged = coordinator.stage()
        if threshold is not None:
            patches = coordinator.compute_global_dedup(staged, threshold=threshold)
            for dataset_uri, episode_patches in patches.items():
                raw = self._dataset_operator_results[dataset_uri].get("embedding_dedup")
                if not isinstance(raw, dict):
                    raise DataInvariantError("embedding_dedup result must be mutable")
                raw["episode_governance"] = episode_patches
                raw["duplicate_count"] = sum(
                    _governance_patch_has_tag(patch, "embedding_duplicate")
                    for patch in episode_patches.values()
                )
                raw["embedding_missing_count"] = sum(
                    _governance_patch_has_tag(
                        patch,
                        "embedding_dedup_embedding_missing",
                    )
                    for patch in episode_patches.values()
                )
        self._staged_faiss_indexes = tuple(staged)
        return self._staged_faiss_indexes

    def _embedding_dedup_threshold(self) -> float | None:
        values: list[float] = []
        for dataset_uri, results in self._dataset_operator_results.items():
            raw = results.get("embedding_dedup")
            if raw is None:
                continue
            if (
                not isinstance(raw, Mapping)
                or raw.get("scope") != "global"
                or isinstance(raw.get("threshold"), bool)
                or not isinstance(raw.get("threshold"), (int, float))
            ):
                raise DataInvariantError(
                    f"invalid embedding_dedup aggregate result for {dataset_uri!r}"
                )
            values.append(float(raw["threshold"]))
        if not values:
            return None
        if len(values) != len(self._dataset_operator_results) or len(set(values)) != 1:
            raise DataInvariantError(
                "embedding_dedup must use one threshold across every dataset in the run"
            )
        return values[0]

    def prepare_sealed_source(
        self,
        source: _DatasetTaskSource,
        *,
        run_id: str,
        governance_plan_fingerprint: str,
        governance_schema: GovernanceSchemaDescriptor | None = None,
        catalog_query_profile: CatalogQueryProfile | None = None,
    ) -> None:
        """Prepare from sealed Tasks while retaining only Dataset-scale metadata."""

        self._prepare_schema(governance_schema, catalog_query_profile)
        manifests = tuple(sorted(source.manifests, key=lambda item: item.dataset_id))
        if not manifests:
            raise DataInvariantError("GovernanceSidecarWriter requires at least one dataset plan")
        if len({item.dataset_id for item in manifests}) != len(manifests):
            raise DataInvariantError("duplicate Governance dataset plan")
        self._sealed_source = source
        for manifest in manifests:
            dataset_uri = manifest.dataset_uri
            if dataset_uri in self._manifests:
                raise DataInvariantError("duplicate Governance dataset plan")
            self._manifests[dataset_uri] = manifest
            self._dataset_operator_results[dataset_uri] = deepcopy(
                source.dataset_operator_results(manifest)
            )
            self._identities[dataset_uri] = GovernanceFileIdentity(
                run_id=run_id,
                dataset_id=manifest.dataset_id,
                dataset_uri=dataset_uri,
                format_name=manifest.format_name,
                source_dataset_fingerprint=compute_dataset_source_fingerprint(
                    manifest,
                    self._iter_sealed_episode_refs(manifest),
                ),
                governance_plan_fingerprint=governance_plan_fingerprint,
                governance_schema_digest=self.governance_schema.digest,
            )
        self._prepared = True

    def _iter_sealed_episode_refs(
        self,
        manifest: DatasetManifest,
    ) -> Iterator[EpisodeRef]:
        source = self._sealed_source
        if source is None:
            raise ContractError("Governance Writer has no sealed source")
        observed = 0
        contiguous = True
        for task in source.iter_dataset_tasks(manifest):
            for ref in task.episode_refs:
                contiguous = contiguous and ref.source_ref.source_order == observed
                observed += 1
                yield ref
        if observed != manifest.expected_episode_count:
            raise DataInvariantError(
                "sealed Governance Task coverage differs from Dataset manifest: "
                f"dataset_id={manifest.dataset_id!r}, expected="
                f"{manifest.expected_episode_count}, observed={observed}"
            )
        self._contiguous_source_orders[manifest.dataset_uri] = contiguous

    def _expected_episode_refs(self, dataset_uri: str) -> Iterable[EpisodeRef]:
        refs = self._refs.get(dataset_uri)
        if refs is not None:
            return refs.values()
        try:
            manifest = self._manifests[dataset_uri]
        except KeyError as error:
            raise DataInvariantError(
                f"Governance Writer received a result for an unknown dataset: {dataset_uri}"
            ) from error
        return self._iter_sealed_episode_refs(manifest)

    def process(self, task: EpisodeTask) -> GovernanceTaskResult:
        self._require_writable()
        dataset_uri = task.episodes[0].source_ref.dataset_uri
        if any(episode.source_ref.dataset_uri != dataset_uri for episode in task.episodes):
            raise DataInvariantError("Governance Writer task crosses dataset boundaries")
        try:
            identity = self._identities[dataset_uri]
        except KeyError as error:
            raise DataInvariantError("Governance Writer task uses an unprepared dataset") from error
        expected = self._refs.get(dataset_uri)
        rows = []
        for episode in task.episodes:
            if self.frame_detections_enabled:
                operator_results = episode.metadata.get("operator_results", {})
                findings = episode.metadata.get(FRAME_DETECTIONS_KEY, {})
                completed_operators = {
                    record.stage_name.rsplit(".", 1)[-1]
                    for record in episode.governance
                    if is_frame_detection_operator(record.stage_name.rsplit(".", 1)[-1])
                    and (
                        record.outcome in {GovernanceOutcome.PASSED, GovernanceOutcome.FILTERED}
                        or (
                            record.outcome is GovernanceOutcome.FAILED
                            and record.stage_name in operator_results
                        )
                    )
                }
                finding_operators = {name.rsplit(".", 1)[-1] for name in findings}
                if completed_operators - finding_operators:
                    raise DataInvariantError(
                        f"Episode {episode.episode_uid} lost quality-frame facts before Writer: "
                        f"metadata={sorted(episode.metadata)} results={sorted(operator_results)}"
                    )
            if expected is not None:
                ref = expected.get(episode.episode_uid)
                valid = ref is not None and ref.source_ref == episode.source_ref
            else:
                manifest = self._manifests[dataset_uri]
                valid = (
                    episode.source_ref.dataset_uri == manifest.dataset_uri
                    and episode.source_ref.format_name == manifest.format_name
                    and EpisodeRef.from_source(
                        episode.source_ref,
                        frame_count=episode.ref.frame_count,
                        task_names=episode.ref.task_names,
                        task_indices=episode.ref.task_indices,
                    )
                    == episode.ref
                )
            if not valid:
                raise DataInvariantError(
                    f"Episode {episode.episode_uid} differs from the frozen Governance plan"
                )
            rows.append(
                _row_from_episode(
                    identity,
                    episode,
                    self.governance_schema,
                    internal_outputs=self._internal_outputs,
                )
            )
        derivations = task.derivations if isinstance(task, DerivationTask) else ()
        dataset_outputs = tuple(
            (
                episode.episode_uid,
                tuple(episode.dataset_outputs[key] for key in sorted(episode.dataset_outputs)),
            )
            for episode in task.episodes
            if episode.dataset_outputs
        )
        aggregate_episodes = tuple(
            AggregateEpisodeRecord.from_episode(
                episode,
                operator_results=without_frame_detection_positions(
                    episode.metadata.get("operator_results", {})
                ),
            )
            for episode in sorted(task.episodes, key=lambda item: item.source_ref.source_order)
        )
        return GovernanceTaskResult(
            dataset_uri=dataset_uri,
            task_id=task.task_id,
            rows=tuple(rows),
            derivations=derivations,
            dataset_outputs=dataset_outputs,
            publication_results=task.publication_results,
            aggregate_episodes=aggregate_episodes,
            frame_detections=(
                tuple(
                    (
                        episode.episode_uid,
                        deepcopy(episode.metadata.get(FRAME_DETECTIONS_KEY, {})),
                    )
                    for episode in task.episodes
                )
                if self.frame_detections_enabled
                else None
            ),
        )

    def commit_task_artifacts(
        self, result: GovernanceTaskResult, output_plan: ResolvedOutputPlan
    ) -> GovernanceTaskResult:
        """Persist Task artifacts before recording its checkpoint result."""

        self._require_prepared()
        if result.frame_detections is None:
            return result
        identity = self.get_prepared_identity(result.dataset_uri)
        target = output_plan.for_dataset(result.dataset_uri).require(OutputKind.GOVERNANCE)
        return commit_task_detections(result, target, identity.run_id)

    def publish_replayed_task_artifacts(
        self,
        dataset_uri: str,
        governance: GovernanceDatasetWriteResult,
        *,
        tasks: Iterable[EpisodeRefTask],
        output_plan: ResolvedOutputPlan,
        scratch_root: Path,
    ) -> GovernanceDatasetWriteResult:
        """Publish independent Task artifacts after Dataset checkpoint replay."""

        self._require_prepared()
        if not self.frame_detections_enabled:
            return governance
        identity = self.get_prepared_identity(dataset_uri)
        target = output_plan.for_dataset(dataset_uri).require(OutputKind.GOVERNANCE)
        scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="frame-replay-", dir=scratch_root) as directory:
            directory_path = Path(directory)
            spool_path = directory_path / "frame-detections.sqlite3"
            with FrameDetectionSpool(spool_path) as spool:
                for task in tasks:
                    spool.append_task(
                        task, dataset_uri=dataset_uri, target=target, run_id=identity.run_id
                    )
                index_ref = FrameDetectionPublisher(directory_path).publish(
                    spool_path=spool.path,
                    dataset_uri=dataset_uri,
                    expected_count=governance.row_count,
                    identity=identity,
                    governance=governance,
                    target=target,
                    expected_episode_refs=self._expected_episode_refs(dataset_uri),
                )
        return replace(governance, frame_detection_index_ref=index_ref)

    def restore_published_artifact_refs(
        self,
        output: GovernanceCollectionWriteResult,
        output_plan: ResolvedOutputPlan,
    ) -> GovernanceCollectionWriteResult:
        """Rebuild auxiliary output references from Dataset artifacts, not checkpoint data."""

        datasets = tuple(
            replace(
                dataset,
                frame_detection_index_ref=(
                    load_published_index_ref(
                        dataset,
                        output_plan.for_dataset(dataset.source_dataset_uri).require(
                            OutputKind.GOVERNANCE
                        ),
                    )
                    if self.frame_detections_enabled
                    else None
                ),
            )
            for dataset in output.datasets
        )
        return replace(output, datasets=datasets)

    def finalize(
        self,
        results: Iterable[GovernanceTaskResult],
        *,
        publisher: GovernancePublisher,
        output_plan: ResolvedOutputPlan | None = None,
        catalog_projector: CatalogProjector | None = None,
        catalog_collection: CatalogCollection | None = None,
        catalog_publisher: CatalogPublisher | None = None,
    ) -> GovernanceCollectionWriteResult:
        self._require_prepared()
        if self._finalized:
            raise ContractError("GovernanceSidecarWriter.finalize() may only be called once")
        catalog_components = (catalog_projector, catalog_collection, catalog_publisher)
        if self.catalog_enabled != all(item is not None for item in catalog_components):
            raise ContractError(
                "writer.catalog.enabled requires one Collection projector, "
                "descriptor, and publisher"
            )
        if not self.catalog_enabled and any(item is not None for item in catalog_components):
            raise ContractError("Catalog components require writer.catalog.enabled")
        if catalog_projector is not None:
            if catalog_projector.query_profile != self.catalog_query_profile:
                raise ContractError(
                    "Catalog projector query profile differs from Writer preparation"
                )
            if catalog_projector.collection != catalog_collection:
                raise ContractError(
                    "Catalog projector Collection differs from Writer finalization Collection"
                )

        projection: CatalogProjectionResult | None = None
        staged_faiss = self._stage_faiss_outputs()
        publisher.scratch_root.mkdir(parents=True, exist_ok=True)
        try:
            with (
                tempfile.TemporaryDirectory(
                    dir=publisher.scratch_root,
                    prefix=".governance-finalize.",
                ) as directory,
                GovernanceRowSpool(Path(directory) / "rows.sqlite3") as spool,
                FrameDetectionSpool(
                    Path(directory) / "frame-detections.sqlite3"
                ) as detection_spool,
            ):
                retained_publications_root = Path(directory) / "published"
                pending_batches: list[
                    tuple[str, GovernanceFileIdentity, Iterable[GovernanceRow]]
                ] = []
                pending_rows = 0
                for result in results:
                    if not isinstance(result, GovernanceTaskResult):
                        raise ContractError("Governance Writer received an invalid task result")
                    identity = self._identities.get(result.dataset_uri)
                    if identity is None:
                        raise DataInvariantError(
                            "Governance Writer received a result for an unknown dataset: "
                            f"{result.dataset_uri}"
                        )
                    pending_batches.append((result.dataset_uri, identity, result.rows))
                    if self.frame_detections_enabled:
                        target = (
                            None
                            if output_plan is None
                            else output_plan.for_dataset(result.dataset_uri).require(
                                OutputKind.GOVERNANCE
                            )
                        )
                        detection_spool.append(result, target=target, run_id=identity.run_id)
                    pending_rows += len(result.rows)
                    if (
                        pending_rows >= _SQLITE_BATCH_ROW_LIMIT
                        or len(pending_batches) >= _SQLITE_BATCH_ROW_LIMIT
                    ):
                        spool.append_batches(pending_batches)
                        pending_batches.clear()
                        pending_rows = 0
                if pending_batches:
                    spool.append_batches(pending_batches)

                publications: list[GovernanceDatasetWriteResult] = []
                published_by_dataset: dict[str, GovernancePublishResult] = {}
                failures: list[GovernanceDatasetFinalizationFailure] = []
                first_error: Exception | None = None
                dataset_uris = tuple(sorted(self._manifests))
                max_observed = 0

                def publish_dataset(
                    dataset_uri: str,
                ) -> tuple[GovernancePublishResult, ArtifactRef | None]:
                    manifest = self._manifests[dataset_uri]
                    identity = self._identities[dataset_uri]
                    expected_episode_refs = self._expected_episode_refs(dataset_uri)
                    target = (
                        None
                        if output_plan is None
                        else output_plan.for_dataset(dataset_uri).require(OutputKind.GOVERNANCE)
                    )
                    published = publisher.recover_existing(
                        manifest=manifest,
                        identity=identity,
                        expected_episode_refs=expected_episode_refs,
                        storage_format=self.storage_format,
                        target=target,
                        retain_local_root=(
                            retained_publications_root / identity.dataset_id
                            if catalog_projector is not None
                            else None
                        ),
                    )
                    if published is None:
                        published = publisher.publish(
                            manifest=manifest,
                            identity=identity,
                            rows=GovernanceRowSpool.persisted_dataset_rows(
                                spool.path,
                                dataset_uri,
                            ),
                            expected_episode_refs=self._expected_episode_refs(dataset_uri),
                            storage_format=self.storage_format,
                            target=target,
                            schema_descriptor=self.governance_schema,
                            retain_local_root=(
                                retained_publications_root / identity.dataset_id
                                if catalog_projector is not None
                                else None
                            ),
                        )
                    detection_ref = None
                    if self.frame_detections_enabled:
                        resolved = publisher._target(dataset_uri, target)
                        detection_ref = FrameDetectionPublisher(publisher.scratch_root).publish(
                            spool_path=detection_spool.path,
                            dataset_uri=dataset_uri,
                            expected_count=int(manifest.expected_episode_count or 0),
                            identity=identity,
                            governance=published,
                            target=resolved,
                            expected_episode_refs=self._expected_episode_refs(dataset_uri),
                        )
                    return published, detection_ref

                completed: dict[str, GovernancePublishResult] = {}
                detection_refs: dict[str, ArtifactRef] = {}
                errors: dict[str, Exception] = {}
                with ThreadPoolExecutor(
                    max_workers=publisher.file_work_workers,
                    thread_name_prefix="recipe-publication",
                ) as executor:
                    active = {executor.submit(publish_dataset, uri): uri for uri in dataset_uris}
                    max_observed = len(active)
                    for future, dataset_uri in active.items():
                        try:
                            completed[dataset_uri], detection_ref = future.result()
                            if detection_ref is not None:
                                detection_refs[dataset_uri] = detection_ref
                        except Exception as caught_publication_error:
                            errors[dataset_uri] = caught_publication_error

                self._publication_queue_report = GovernancePublicationQueueReport(
                    dataset_count=len(dataset_uris),
                    max_active_datasets_observed=max_observed,
                    completed_datasets=len(completed),
                    failed_datasets=len(errors),
                )
                for dataset_uri in dataset_uris:
                    manifest = self._manifests[dataset_uri]
                    identity = self._identities[dataset_uri]
                    try:
                        published = completed[dataset_uri]
                    except KeyError:
                        dataset_error = errors[dataset_uri]
                        if first_error is None:
                            first_error = dataset_error
                        failures.append(
                            GovernanceDatasetFinalizationFailure(
                                dataset_id=manifest.dataset_id,
                                source_dataset_uri=dataset_uri,
                                run_id=identity.run_id,
                                expected_row_count=cast(int, manifest.expected_episode_count),
                                error_type=type(dataset_error).__name__,
                                message=str(dataset_error),
                            )
                        )
                        _LOGGER.error(
                            "Governance dataset finalization incomplete "
                            "run_id=%s dataset_id=%s dataset_uri=%s error_type=%s error=%s",
                            identity.run_id,
                            manifest.dataset_id,
                            dataset_uri,
                            type(dataset_error).__name__,
                            dataset_error,
                            exc_info=True,
                        )
                        continue
                    write_result = published.file
                    published_by_dataset[dataset_uri] = published
                    publications.append(
                        GovernanceDatasetWriteResult(
                            dataset_id=manifest.dataset_id,
                            source_dataset_uri=dataset_uri,
                            run_id=identity.run_id,
                            storage_format=self.storage_format,
                            store_name=published.store_name,
                            artifact_ref=write_result.artifact_ref,
                            row_count=write_result.row_count,
                            counts=write_result.counts,
                            published=published.published,
                            output_form=write_result.output_form,
                            part_count=write_result.part_count,
                            part_artifact_refs=write_result.part_artifact_refs,
                            frame_detection_index_ref=detection_refs.get(dataset_uri),
                        )
                    )
                if failures:
                    aggregate = GovernanceFinalizationError(tuple(publications), tuple(failures))
                    raise aggregate from first_error

                if catalog_projector is not None:
                    assert catalog_collection is not None
                    assert catalog_publisher is not None
                    run_ids = {identity.run_id for identity in self._identities.values()}
                    if len(run_ids) != 1:
                        raise ContractError("Collection Catalog requires one shared run_id")
                    projection = catalog_projector.project_collection(
                        {
                            dataset.dataset_uri: publisher.stream_published_rows(
                                published_by_dataset[dataset.dataset_uri],
                                storage_format=self.storage_format,
                            )
                            for dataset in catalog_collection.datasets
                        },
                        run_id=next(iter(run_ids)),
                    )
                    self._catalog_projection_results = (projection,)
                    self._catalog_publication_results = (
                        catalog_publisher.publish(
                            projection,
                            collection=catalog_collection,
                        ),
                    )
                output = GovernanceCollectionWriteResult(
                    tuple(publications),
                    self._catalog_publication_results,
                    dataset_reports=self.dataset_reports,
                )
                self._finalized = True
                if self._faiss_index_coordinator is not None:
                    self._faiss_index_coordinator.commit(staged_faiss)
                return output
        finally:
            if projection is not None:
                shutil.rmtree(projection.output_directory, ignore_errors=True)

    def _require_prepared(self) -> None:
        if not self._prepared:
            raise ContractError("GovernanceSidecarWriter.prepare() must run first")

    def _require_writable(self) -> None:
        self._require_prepared()
        if self._finalized:
            raise ContractError("cannot write after GovernanceSidecarWriter.finalize()")


@dataclass(frozen=True, slots=True)
class _DatasetPublicationOutcome:
    publication: GovernancePublishResult
    post_publication_error: Exception | None = None
    recovered: bool = False
    recovered_catalog_path: Path | None = None
    frame_detection_index_ref: ArtifactRef | None = None


class GovernanceFinalizationSession:
    """Spool results and publish completed Datasets while Operation continues."""

    @staticmethod
    def refresh_completed_outputs(
        publisher: GovernancePublisher,
        *,
        run_id: str,
        dataset_uri: str,
        completion: Mapping[str, object],
    ) -> bool:
        """Update surviving ordinary scratch after a successful range publication."""
        return SegmentedGovernanceSpool.refresh_published_completion(
            publisher.scratch_root / f".governance-finalize.{run_id}" / "segments/index.sqlite3",
            dataset_uri,
            completion,
        )

    def __init__(
        self,
        writer: GovernanceSidecarWriter,
        *,
        publisher: GovernancePublisher,
        output_plan: ResolvedOutputPlan | None = None,
        catalog_projector: CatalogProjector | None = None,
        catalog_collection: CatalogCollection | None = None,
        catalog_publisher: CatalogPublisher | None = None,
        post_publication: Callable[[str], None] | None = None,
        recover_post_publication: Callable[[str], bool] | None = None,
        completed_outputs: Callable[[str], Mapping[str, object]] | None = None,
        restore_completed_outputs: Callable[[str, Mapping[str, object]], bool] | None = None,
        project_from_spool: bool = False,
        preseal_parts: bool = False,
        reuse_scratch: bool = False,
        reusable_dataset: Callable[[DatasetManifest], bool] | None = None,
        retain_inputs: bool = False,
        preserve_inputs: bool = False,
        require_existing_index: bool = False,
        requires_input_file: Callable[[str, Path], bool] | None = None,
        frame_detection_tasks: Callable[[DatasetManifest], Iterable[EpisodeRefTask]] | None = None,
        ingestion_batch_row_limit: int = _SQLITE_BATCH_ROW_LIMIT,
        file_executor: ThreadPoolExecutor | None = None,
    ) -> None:
        if type(ingestion_batch_row_limit) is not int or ingestion_batch_row_limit <= 0:
            raise ValueError("ingestion_batch_row_limit must be a positive integer")
        self._ingestion_batch_row_limit = ingestion_batch_row_limit
        writer._require_prepared()
        if writer._finalized:
            raise ContractError("GovernanceSidecarWriter.finalize() may only be called once")
        catalog_components = (catalog_projector, catalog_collection, catalog_publisher)
        if writer.catalog_enabled != all(item is not None for item in catalog_components):
            raise ContractError(
                "writer.catalog.enabled requires one Collection projector, "
                "descriptor, and publisher"
            )
        if not writer.catalog_enabled and any(item is not None for item in catalog_components):
            raise ContractError("Catalog components require writer.catalog.enabled")
        if catalog_projector is not None:
            if catalog_projector.query_profile != writer.catalog_query_profile:
                raise ContractError(
                    "Catalog projector query profile differs from Writer preparation"
                )
            if catalog_projector.collection != catalog_collection:
                raise ContractError(
                    "Catalog projector Collection differs from Writer finalization Collection"
                )

        publisher.scratch_root.mkdir(parents=True, exist_ok=True)
        self._writer = writer
        self._publisher = publisher
        self._output_plan = output_plan
        self._catalog_projector = catalog_projector
        self._catalog_collection = catalog_collection
        self._catalog_publisher = catalog_publisher
        self._catalog_ordinals = (
            {
                dataset.dataset_uri: index
                for index, dataset in enumerate(catalog_collection.datasets)
            }
            if catalog_collection is not None
            else {}
        )
        self._post_publication = post_publication
        self._completed_outputs = completed_outputs
        self._project_from_spool = project_from_spool
        self._retain_inputs = retain_inputs
        self._preserve_inputs = preserve_inputs
        self._frame_detection_tasks = frame_detection_tasks
        if preseal_parts and not project_from_spool:
            raise ContractError("presealed parts require spool-backed Catalog projection")
        self._preseal_enabled = preseal_parts
        self._committed_payload_bytes: dict[str, int] = {}
        self._segmented = (
            project_from_spool
            and all(
                manifest.format_name == "lerobot_v21" for manifest in writer._manifests.values()
            )
            and all(writer._contiguous_source_orders.values())
        )
        # The scratch directory is deterministic per run so a later attempt can
        # reuse verified contributions; failed attempts keep it, successful
        # finalization removes it.
        run_ids = {identity.run_id for identity in writer._identities.values()}
        scratch_run_id = next(iter(run_ids)) if len(run_ids) == 1 else "collection"
        self._scratch_directory = publisher.scratch_root / f".governance-finalize.{scratch_run_id}"
        scratch_existed = self._scratch_directory.exists()
        if scratch_existed and not (reuse_scratch or preserve_inputs):
            shutil.rmtree(self._scratch_directory)
            scratch_existed = False
        self._scratch_directory.mkdir(parents=True, exist_ok=True)
        temporary_root = self._scratch_directory
        self._detection_spool: FrameDetectionSpool | None = None
        if writer.frame_detections_enabled:
            detection_path = temporary_root / "frame-detections.sqlite3"
            detection_path.unlink(missing_ok=True)
            self._detection_spool = FrameDetectionSpool(detection_path)
        catalog_projection = None
        if project_from_spool and catalog_projector is not None:
            assert catalog_collection is not None
            ordinals = {
                dataset.dataset_uri: index
                for index, dataset in enumerate(catalog_collection.datasets)
            }

            def catalog_projection(row: GovernanceRow) -> Mapping[str, object]:
                try:
                    ordinal = ordinals[row.source_ref.dataset_uri]
                except KeyError as error:
                    raise ContractError("Catalog projection has an unknown Dataset") from error
                return catalog_projector.project_row(
                    row, dataset_ordinal=ordinal, run_id=row.identity.run_id
                )

        self._spool: GovernanceRowSpool | SegmentedGovernanceSpool
        if self._segmented:
            ordinals = self._catalog_ordinals or {
                uri: index for index, uri in enumerate(sorted(writer._manifests))
            }
            self._spool = SegmentedGovernanceSpool(
                temporary_root / "segments",
                manifests=writer._manifests,
                identities=writer._identities,
                ordinals=ordinals,
                part_row_limit=publisher.part_row_limit,
                split_large_parts=True,
                catalog_projection=catalog_projection,
                on_batch_committed=self._record_committed_payload_bytes,
                retain_inputs=retain_inputs,
                require_existing_index=require_existing_index,
                requires_input_file=requires_input_file,
            )
        else:
            if require_existing_index and not (temporary_root / "rows.sqlite3").is_file():
                raise FileNotFoundError("required local Governance publication input is missing")
            self._spool = GovernanceRowSpool(
                temporary_root / "rows.sqlite3",
                durable=project_from_spool,
                catalog_projection=catalog_projection,
                on_batch_committed=self._record_committed_payload_bytes,
            )
        self._catalog_prebuilder: CatalogSpoolPrebuilder | None = None
        if self._segmented and catalog_projector is not None:
            assert catalog_publisher is not None and catalog_collection is not None
            assert isinstance(self._spool, SegmentedGovernanceSpool)
            run_ids = {identity.run_id for identity in writer._identities.values()}
            if len(run_ids) != 1:
                raise ContractError("Collection Catalog requires one shared run_id")
            self._catalog_prebuilder = catalog_projector.start_spool_prebuild(
                self._spool.path,
                run_id=next(iter(run_ids)),
                projected_rows=self._spool.iter_projected_rows,
                stage_shard=lambda shard: catalog_publisher.stage_shard(
                    shard, collection=catalog_collection, run_id=next(iter(run_ids))
                ),
            )
        # Spool contributions survive retries; verified local copies belong only
        # to this finalization and must not collide with a prior attempt.
        self._retained_directory = tempfile.TemporaryDirectory(
            prefix="published-", dir=temporary_root
        )
        self._retained_publications_root = Path(self._retained_directory.name)
        self._settled_publications: dict[str, GovernancePublishResult] = {}
        self._detection_refs: dict[str, ArtifactRef] = {}
        self._settled: set[str] = set()
        if scratch_existed and isinstance(self._spool, SegmentedGovernanceSpool):
            self._settled = set(self._spool.reconcile(schema=writer.governance_schema))
            for dataset_uri in sorted(self._settled):
                if dataset_uri not in self._settled:
                    continue
                manifest = writer._manifests[dataset_uri]
                identity = writer._identities[dataset_uri]
                completion = self._spool.load_dataset_completion(dataset_uri)
                reusable = (reusable_dataset is None or reusable_dataset(manifest)) and (
                    restore_completed_outputs is None or completion is not None
                )
                target = (
                    None
                    if output_plan is None
                    else output_plan.for_dataset(dataset_uri).require(OutputKind.GOVERNANCE)
                )
                if (
                    reusable
                    and require_existing_index
                    and not publisher.formal_output_exists(
                        manifest, identity.run_id, writer.storage_format, target=target
                    )
                ):
                    raise FileNotFoundError(
                        f"required Governance publication is missing: run_id={identity.run_id} "
                        f"dataset_uri={dataset_uri}"
                    )
                published = (
                    None
                    if not reusable
                    else publisher.recover_existing(
                        manifest=manifest,
                        identity=identity,
                        expected_episode_refs=writer._expected_episode_refs(dataset_uri),
                        storage_format=writer.storage_format,
                        target=target,
                        retain_local_root=(
                            self._retained_publications_root / identity.dataset_id
                            if catalog_projector is not None
                            else None
                        ),
                    )
                )
                detection_ref = None
                if writer.frame_detections_enabled and published is not None:
                    try:
                        detection_ref = FrameDetectionPublisher(publisher.scratch_root).recover(
                            identity=identity,
                            governance=published,
                            target=publisher._target(dataset_uri, target),
                            expected_count=int(manifest.expected_episode_count or 0),
                        )
                    except (StorageNotFoundError, ValueError):
                        detection_ref = None
                if (
                    published is None
                    or (writer.frame_detections_enabled and detection_ref is None)
                    or (
                        restore_completed_outputs is not None
                        and not restore_completed_outputs(dataset_uri, completion or {})
                    )
                    or (
                        recover_post_publication is not None
                        and not recover_post_publication(dataset_uri)
                    )
                ):
                    discarded = (
                        self._spool.reset_dataset_publication(dataset_uri)
                        if retain_inputs
                        else self._spool.discard_dataset(dataset_uri)
                    )
                    self._settled.difference_update(discarded)
                    for uri in discarded:
                        self._settled_publications.pop(uri, None)
                        retained = (
                            self._retained_publications_root / writer._manifests[uri].dataset_id
                        )
                        if retained.exists():
                            shutil.rmtree(retained)
                    continue
                self._settled_publications[dataset_uri] = published
                if detection_ref is not None:
                    self._detection_refs[dataset_uri] = detection_ref
            _LOGGER.info(
                "Governance scratch reused run_id=%s settled_datasets=%d datasets=%d",
                scratch_run_id,
                len(self._settled),
                len(writer._manifests),
                extra={"event": "governance.scratch.reused"},
            )
        self._publication_workers = publisher.file_work_workers
        self._owns_executors = file_executor is None
        self._executor = file_executor or ThreadPoolExecutor(
            max_workers=self._publication_workers,
            thread_name_prefix="recipe-publication",
        )
        self._seal_executor = file_executor or ThreadPoolExecutor(
            max_workers=publisher.file_work_workers, thread_name_prefix="recipe-governance-seal"
        )
        self._seal_active: dict[
            Future[tuple[ArtifactRef, PreparedContribution | None]], tuple[str, int]
        ] = {}
        self._prepare_active: dict[
            Future[tuple[GovernanceDatasetStats | None, GovernancePublishResult | None]], str
        ] = {}
        self._contribution_active: dict[Future[PreparedContribution], tuple[str, int]] = {}
        self._reclaim_active: dict[Future[int], Path] = {}
        self._file_job_paths: dict[Future[Any], tuple[Path, ...]] = {}
        self._file_readers: dict[Path, int] = {}
        self._reclaim_candidates: dict[Path, tuple[str, int]] = {}
        self._requested: set[str] = set()
        self._failure: BaseException | None = None
        self._prepared: set[str] = set()
        self._rewrites: dict[str, Generator[int, None, None]] = {}
        self._imports: dict[str, Generator[int, None, None]] = {}
        self._catalog_imported: set[str] = set()
        self._recovery_publications: dict[str, GovernancePublishResult | None] = {}
        self._outcomes: dict[str, _DatasetPublicationOutcome] = {}
        self._failure_subscribers: dict[str, list[Callable[[BaseException], None]]] = {}
        self._ready_datasets: set[str] = set()
        self._next_contribution_index: dict[str, int] = {}
        self._presealed: dict[str, dict[int, ArtifactRef]] = {}
        self._segmented_stats: dict[str, GovernanceDatasetStats] = {}
        self._range_counts: dict[str, dict[int, int]] = {}
        self._next_seal_index: dict[str, int] = {}
        self._preseal_eligibility: dict[str, bool] = {}
        self._dataset_uri_by_id = {
            manifest.dataset_id: dataset_uri for dataset_uri, manifest in writer._manifests.items()
        }
        self._submitted: set[str] = set()
        self._contribution_ready: dict[str, bool] = {}
        self._active: dict[Future[_DatasetPublicationOutcome], str] = {}
        self._publication_futures: dict[str, Future[_DatasetPublicationOutcome]] = {}
        self._publication_paths: dict[Future[_DatasetPublicationOutcome], tuple[Path, ...]] = {}
        self._completed: dict[str, GovernancePublishResult] = {}
        self._recovered: set[str] = set()
        self._publication_errors: dict[str, Exception] = {}
        self._post_errors: dict[str, Exception] = {}
        self._max_observed = 0
        self._ingestion_background_limit = max(1, publisher.file_work_workers // 2)
        self._ingestion_background_peak = 0
        self._closed = False
        self._finalization_completed = False
        self.batch_transaction_count = 0
        self.scratch_metrics: dict[str, int] | None = None

    @property
    def batch_row_limit(self) -> int:
        return self._ingestion_batch_row_limit

    @property
    def settled_dataset_ids(self) -> frozenset[str]:
        """Dataset IDs recovered from a prior attempt's verified scratch."""

        uri_by_id = {uri: dataset_id for dataset_id, uri in self._dataset_uri_by_id.items()}
        return frozenset(uri_by_id[uri] for uri in self._settled if uri in uri_by_id)

    def append(self, result: GovernanceTaskResult) -> None:
        """Durably add one terminal Writer result before Dataset completion."""

        self.append_many((result,))

    def discard_task_inputs(self, task: EpisodeRefTask) -> None:
        self._spool.discard_task_inputs(task)

    def task_input_paths(self, task: EpisodeRefTask) -> tuple[Path, ...]:
        return self._spool.task_input_paths(task)

    def replay_encoding_spec(self, manifest: DatasetManifest) -> ReplayEncodingSpec:
        """Describe stateless encodings; all mutable finalization stays here."""
        return ReplayEncodingSpec(
            manifest,
            self._catalog_ordinals.get(manifest.dataset_uri, 0),
            None
            if self._catalog_projector is None
            else tuple(
                item.physical_name for item in self._catalog_projector.query_profile.outputs
            ),
        )

    def append_many(
        self, results: Iterable[GovernanceTaskResult | PreparedTaskReplay], *, advance: bool = True
    ) -> None:
        """Commit a bounded group of terminal results as one transaction."""

        self._require_open()
        pending: list[
            tuple[str, GovernanceFileIdentity, Iterable[GovernanceRow | PreparedGovernanceRow]]
        ] = []
        pending_rows = 0
        affected: set[str] = set()
        for result in results:
            if not isinstance(result, (GovernanceTaskResult, PreparedTaskReplay)):
                raise ContractError("Governance Writer received an invalid task result")
            identity = self._writer._identities.get(result.dataset_uri)
            if identity is None:
                raise DataInvariantError(
                    "Governance Writer received a result for an unknown dataset: "
                    f"{result.dataset_uri}"
                )
            if result.dataset_uri in self._settled:
                raise ContractError(
                    f"settled Dataset must not receive replayed results: {result.dataset_uri}"
                )
            if result.dataset_uri in self._requested:
                raise ContractError("cannot append results after Dataset publication was enqueued")
            pending.append((result.dataset_uri, identity, result.rows))
            if self._detection_spool is not None:
                target = (
                    None
                    if self._output_plan is None
                    else self._output_plan.for_dataset(result.dataset_uri).require(
                        OutputKind.GOVERNANCE
                    )
                )
                self._detection_spool.append(result, target=target, run_id=identity.run_id)
            pending_rows += len(result.rows)
            manifest = self._writer._manifests[result.dataset_uri]
            if (
                self._preseal_enabled
                and manifest.format_name == "lerobot_v21"
                and int(manifest.expected_episode_count or 0) > self._publisher.part_row_limit
                and not self._writer._dataset_operator_results.get(result.dataset_uri)
            ):
                affected.add(result.dataset_uri)
                limit = self._publisher.part_row_limit
                counts = self._range_counts.setdefault(result.dataset_uri, {})
                for row in result.rows:
                    index = row.source_ref.source_order // limit
                    counts[index] = counts.get(index, 0) + 1
            if (
                pending_rows >= self._ingestion_batch_row_limit
                or len(pending) >= self._ingestion_batch_row_limit
            ):
                self._spool.append_batches(pending)
                self.batch_transaction_count += 1
                pending.clear()
                pending_rows = 0
            del result
        if pending:
            self._spool.append_batches(pending)
            self.batch_transaction_count += 1
        for dataset_uri in affected:
            if self._can_preseal(dataset_uri):
                self._ready_datasets.add(dataset_uri)
        if advance:
            self.advance()

    def _record_committed_payload_bytes(self, sizes: Mapping[str, int]) -> None:
        for dataset_uri, size in sizes.items():
            self._committed_payload_bytes[dataset_uri] = (
                self._committed_payload_bytes.get(dataset_uri, 0) + size
            )

    def request_dataset_completion(self, dataset_id_or_uri: str) -> None:
        """Freeze one ingested Dataset and register a nonblocking publication request."""
        self._require_open()
        dataset_uri = self._resolve_dataset_uri(dataset_id_or_uri)
        if dataset_uri in self._requested:
            raise ContractError(f"Dataset publication was already enqueued: {dataset_uri}")
        self._requested.add(dataset_uri)
        dataset_results = self._writer._dataset_operator_results.get(dataset_uri, {})
        if any(
            isinstance(result, Mapping) and result.get("episode_governance") is not None
            for result in dataset_results.values()
        ):
            self._rewrites[dataset_uri] = self._spool.rewrite_dataset_rows_batches(
                dataset_uri,
                lambda row: _apply_dataset_episode_governance(
                    row, dataset_results, internal_outputs=self._writer._internal_outputs
                ),
            )
        self.advance()

    def complete_dataset(self, dataset_id_or_uri: str) -> None:
        """Compatibility entry point: wait only for this Dataset's publication admission."""
        self.request_dataset_completion(dataset_id_or_uri)
        dataset_uri = self._resolve_dataset_uri(dataset_id_or_uri)
        while dataset_uri not in self._submitted:
            self._raise_dataset_error(dataset_uri)
            self._wait_for_progress()
            self.advance()

    def subscribe_dataset_publication_failure(
        self, dataset_id_or_uri: str, on_failure: Callable[[BaseException], None]
    ) -> None:
        dataset_uri = self._resolve_dataset_uri(dataset_id_or_uri)
        if dataset_uri not in self._requested:
            raise ContractError("Dataset publication has not been requested")
        self._failure_subscribers.setdefault(dataset_uri, []).append(on_failure)
        error = self._publication_errors.get(dataset_uri) or self._post_errors.get(dataset_uri)
        if error is not None:
            on_failure(error)
        elif (future := self._publication_futures.get(dataset_uri)) is not None:
            self._watch_publication_failure(future, on_failure)

    @staticmethod
    def _watch_publication_failure(
        future: Future[_DatasetPublicationOutcome], on_failure: Callable[[BaseException], None]
    ) -> None:
        def completed(job: Future[_DatasetPublicationOutcome]) -> None:
            if job.cancelled():
                return
            try:
                outcome = job.result()
            except BaseException as error:
                on_failure(error)
            else:
                if outcome.post_publication_error is not None:
                    on_failure(outcome.post_publication_error)

        future.add_done_callback(completed)

    def _notify_dataset_failure(self, dataset_uri: str, error: BaseException) -> None:
        for callback in self._failure_subscribers.get(dataset_uri, ()):
            callback(error)

    def _raise_dataset_error(self, dataset_uri: str) -> None:
        if dataset_uri in self._publication_errors:
            known = set(self._completed) | set(self._publication_errors)
            publications, _, failures = self._publication_results(dataset_uris=known)
            raise GovernanceFinalizationError(publications, failures) from self._publication_errors[
                dataset_uri
            ]
        if dataset_uri in self._post_errors:
            raise self._post_errors[dataset_uri]

    def _background_count(self) -> int:
        return len(self._file_job_paths) + len(self._reclaim_active)

    def _input_pending(self) -> bool:
        return (
            len(self._requested | self._settled) < len(self._writer._manifests)
            or bool(self._rewrites)
            or bool(self._imports)
        )

    def _opportunistic_count(self) -> int:
        return (
            sum(uri not in self._requested for uri, _ in self._seal_active.values())
            + len(self._reclaim_active)
            + (0 if self._catalog_prebuilder is None else self._catalog_prebuilder.active_count)
        )

    def _can_admit_opportunistic_work(self) -> bool:
        return (
            not self._input_pending()
            or self._opportunistic_count() < self._ingestion_background_limit
        )

    def _record_background_peak(self) -> None:
        if self._input_pending():
            self._ingestion_background_peak = max(
                self._ingestion_background_peak, self._opportunistic_count()
            )

    def _submit_file_job(
        self, operation: Callable[[], Any], paths: tuple[Path, ...] = ()
    ) -> Future[Any]:
        for path in paths:
            self._file_readers[path] = self._file_readers.get(path, 0) + 1
        try:
            future = self._seal_executor.submit(copy_context().run, operation)
        except BaseException:
            for path in paths:
                self._file_readers[path] -= 1
            raise
        self._file_job_paths[future] = paths
        return future

    def _release_file_job(self, future: Future[Any]) -> None:
        for path in self._file_job_paths.pop(future):
            self._file_readers[path] -= 1
            if not self._file_readers[path]:
                del self._file_readers[path]

    def _prepare_dataset(
        self, dataset_uri: str
    ) -> tuple[GovernanceDatasetStats | None, GovernancePublishResult | None]:
        manifest = self._writer._manifests[dataset_uri]
        stats = None
        if self._segmented and dataset_uri not in self._settled:
            assert isinstance(self._spool, SegmentedGovernanceSpool)
            stats = self._spool.validate_ordered_coverage(
                manifest=manifest,
                expected_episode_refs=self._writer._expected_episode_refs(dataset_uri),
            )
        target = (
            None
            if self._output_plan is None
            else self._output_plan.for_dataset(dataset_uri).require(OutputKind.GOVERNANCE)
        )
        recovered = self._settled_publications.get(dataset_uri)
        if recovered is None:
            recovered = self._publisher.recover_existing(
                manifest=manifest,
                identity=self._writer._identities[dataset_uri],
                expected_episode_refs=self._writer._expected_episode_refs(dataset_uri),
                storage_format=self._writer.storage_format,
                target=target,
                retain_local_root=(
                    self._retained_publications_root / manifest.dataset_id
                    if self._catalog_projector is not None
                    else None
                ),
            )
        if recovered is None and dataset_uri in self._settled:
            raise GovernanceCoverageError("settled Governance publication failed verification")
        return stats, recovered

    def _wait_for_progress(self) -> None:
        futures = tuple(self._file_job_paths) + tuple(self._active) + tuple(self._reclaim_active)
        if futures:
            wait(futures, timeout=0.01, return_when=FIRST_COMPLETED)

    @property
    def ingestion_batch_row_limit(self) -> int:
        return self._ingestion_batch_row_limit

    def progress_future(self) -> Future[None]:
        """Observe existing publication jobs without holding a Dataset thread."""
        self._require_open()
        progress: Future[None] = Future()
        lock = threading.Lock()

        def completed(_: Future[Any]) -> None:
            with lock:
                if not progress.done():
                    progress.set_result(None)

        futures = tuple(self._file_job_paths) + tuple(self._active) + tuple(self._reclaim_active)
        if self._rewrites or self._imports or not futures:
            progress.set_result(None)
        else:
            for future in futures:
                future.add_done_callback(completed)
        return progress

    def advance(self) -> None:
        """Collect ready work and admit bounded jobs without waiting for a permit or Future."""
        self._require_open()
        if self._failure is not None:
            raise self._failure
        try:
            self._collect_ready_jobs()
            self._advance_dataset_batches()
            self._advance_published_datasets()
            self._reclaim_ready_segments()
            self._admit_catalog_prebuild()
            self._admit_dataset_preparations()
            self._admit_dataset_publications()
        except BaseException as error:
            self._failure = error
            raise

    def _collect_ready_jobs(self) -> None:
        future: Future[Any]
        for future, uri in tuple(self._prepare_active.items()):
            if not future.done():
                continue
            del self._prepare_active[future]
            self._release_file_job(future)
            try:
                stats, recovered = future.result()
            except Exception as error:
                self._publication_errors[uri] = error
                self._notify_dataset_failure(uri, error)
                continue
            if stats is not None:
                self._segmented_stats[uri] = stats
            self._recovery_publications[uri] = recovered
            self._prepared.add(uri)
        self._drain_one_seal()
        for future, (uri, index) in tuple(self._contribution_active.items()):
            if not future.done():
                continue
            del self._contribution_active[future]
            self._release_file_job(future)
            assert isinstance(self._spool, SegmentedGovernanceSpool)
            self._spool.register_contribution(future.result())
            self._add_reclaim_candidate(uri, index)
        for future, path in tuple(self._reclaim_active.items()):
            if future.done():
                del self._reclaim_active[future]
                assert isinstance(self._spool, SegmentedGovernanceSpool)
                self._spool.record_segment_reclaimed(path, future.result())
        self._drain_one()

    def _advance_dataset_batches(self) -> None:
        for uri, steps in tuple(self._rewrites.items()):
            if any(active_uri == uri for active_uri, _ in self._seal_active.values()):
                continue
            try:
                next(steps)
            except StopIteration:
                del self._rewrites[uri]
        for uri, steps in tuple(self._imports.items()):
            try:
                next(steps)
            except StopIteration:
                del self._imports[uri]
                self._catalog_imported.add(uri)
                recovered_path = self._outcomes[uri].recovered_catalog_path
                assert recovered_path is not None
                recovered_path.unlink(missing_ok=True)

    def _admit_dataset_preparations(self) -> None:
        capacity = 2 * self._publisher.file_work_workers
        preparing = set(self._prepare_active.values())
        for uri in sorted(
            self._requested - self._prepared - preparing - set(self._publication_errors)
        ):
            if uri in self._rewrites or self._background_count() >= capacity:
                continue
            if (
                self._segmented
                and int(self._writer._manifests[uri].expected_episode_count or 0) == 0
            ):
                assert isinstance(self._spool, SegmentedGovernanceSpool)
                with GovernanceRowSpool(self._spool.segment_path(uri), durable=False):
                    pass
            future = self._submit_file_job(partial(self._prepare_dataset, uri))
            self._prepare_active[future] = uri
        for uri in sorted(self._ready_datasets | self._prepared):
            if uri not in self._publication_errors and uri not in self._rewrites:
                self._queue_ready_parts(uri)

    def _admit_dataset_publications(self) -> None:
        for uri in sorted(self._prepared - self._submitted):
            if len(self._active) >= self._publication_workers:
                break
            if uri in self._publication_errors:
                continue
            if self._segmented and self._recovery_publications[uri] is None:
                assert isinstance(self._spool, SegmentedGovernanceSpool)
                if self._spool.part_count(uri) > 1 and len(
                    self._presealed.get(uri, {})
                ) != self._spool.part_count(uri):
                    continue
            self._contribution_ready[uri] = self._dataset_contributions_ready(uri)
            paths = self._dataset_segment_paths(uri)
            for path in paths:
                self._file_readers[path] = self._file_readers.get(path, 0) + 1
            future = self._executor.submit(copy_context().run, self._publish_dataset, uri)
            self._publication_paths[future] = paths
            self._submitted.add(uri)
            self._active[future] = uri
            self._publication_futures[uri] = future
            for on_failure in self._failure_subscribers.get(uri, ()):
                self._watch_publication_failure(future, on_failure)
            self._max_observed = max(self._max_observed, len(self._active))

    def _advance_published_datasets(self) -> None:
        capacity = 2 * self._publisher.file_work_workers
        for uri, outcome in tuple(self._outcomes.items()):
            if uri in self._imports:
                continue
            if self._segmented:
                assert isinstance(self._spool, SegmentedGovernanceSpool)
                if outcome.recovered_catalog_path is not None and uri not in self._catalog_imported:
                    self._imports[uri] = self._spool.replace_recovered_catalog_rows_batches(
                        uri, outcome.recovered_catalog_path
                    )
                    continue
                index = self._next_contribution_index.get(uri, 0)
                total = int(self._writer._manifests[uri].expected_episode_count or 0)
                while index < self._spool.part_count(uri) and self._background_count() < capacity:
                    start = index * self._publisher.part_row_limit
                    end = min(start + self._publisher.part_row_limit, total) - 1
                    if not self._spool.contribution_covers(uri, start, end):
                        future = self._submit_file_job(
                            partial(
                                self._spool.prepare_contribution,
                                uri,
                                start=start,
                                end=end,
                                schema=self._writer.governance_schema,
                            ),
                            (self._spool.segment_path(uri, index),),
                        )
                        self._contribution_active[future] = (uri, index)
                    index += 1
                self._next_contribution_index[uri] = index
                if not self._dataset_contributions_ready(uri):
                    continue
                if outcome.post_publication_error is None and not self._spool.dataset_published(
                    uri
                ):
                    self._spool.mark_dataset_published(
                        uri,
                        reclaim=False,
                        completion=(
                            None
                            if self._completed_outputs is None
                            else self._completed_outputs(uri)
                        ),
                    )
                for index in range(max(1, self._spool.part_count(uri))):
                    self._add_reclaim_candidate(uri, index)
            self._completed[uri] = outcome.publication
            if outcome.frame_detection_index_ref is not None:
                self._detection_refs[uri] = outcome.frame_detection_index_ref
            del self._outcomes[uri]

    def _admit_catalog_prebuild(self) -> None:
        if self._catalog_prebuilder is not None:
            assert isinstance(self._spool, SegmentedGovernanceSpool)
            capacity = None
            if self._input_pending():
                capacity = max(
                    0,
                    self._ingestion_background_limit
                    - self._opportunistic_count()
                    + self._catalog_prebuilder.active_count,
                )
            self._catalog_prebuilder.submit_ready(
                self._spool.contribution_covers,
                max_pending=capacity,
            )
            self._record_background_peak()

    def _reclaim_ready_segments(self) -> None:
        if self._retain_inputs:
            return
        capacity = 2 * self._publisher.file_work_workers
        for path, (uri, index) in tuple(self._reclaim_candidates.items()):
            if self._background_count() >= capacity or not self._can_admit_opportunistic_work():
                break
            assert isinstance(self._spool, SegmentedGovernanceSpool)
            if self._file_readers.get(path) or not self._spool.segment_reclaimable(uri, index):
                continue
            del self._reclaim_candidates[path]
            future = self._seal_executor.submit(self._spool.remove_segment_files, path)
            self._reclaim_active[future] = path
            self._record_background_peak()

    def _dataset_segment_paths(self, uri: str) -> tuple[Path, ...]:
        if isinstance(self._spool, SegmentedGovernanceSpool):
            return tuple(
                dict.fromkeys(
                    self._spool.segment_path(uri, i)
                    for i in range(max(1, self._spool.part_count(uri)))
                    if self._spool.segment_path(uri, i).exists()
                )
            )
        return (self._spool.path,)

    def _dataset_contributions_ready(self, uri: str) -> bool:
        if not self._segmented:
            return False
        assert isinstance(self._spool, SegmentedGovernanceSpool)
        total = int(self._writer._manifests[uri].expected_episode_count or 0)
        return total == 0 or self._spool.contribution_covers(uri, 0, total - 1)

    def _add_reclaim_candidate(self, uri: str, index: int) -> None:
        if self._retain_inputs:
            return
        assert isinstance(self._spool, SegmentedGovernanceSpool)
        path = self._spool.segment_path(uri, index)
        if path.exists() and path not in self._reclaim_active.values():
            self._reclaim_candidates[path] = (uri, index)

    def poll_dataset_publication(self, dataset_id_or_uri: str) -> bool:
        """Success includes verified contribution collection and required publication hooks."""
        self._require_open()
        dataset_uri = self._resolve_dataset_uri(dataset_id_or_uri)
        if dataset_uri not in self._requested:
            raise ContractError("Dataset publication has not been requested")
        self.advance()
        self._raise_dataset_error(dataset_uri)
        return dataset_uri in self._completed

    def finish(self) -> GovernanceCollectionWriteResult:
        """Drain all Dataset publications, then publish the Collection Catalog last."""

        self._require_open()
        started = monotonic()
        _LOGGER.info(
            "writer finalization started datasets=%d governance_format=%s",
            len(self._writer._manifests),
            self._writer.storage_format.value,
            extra={"event": "writer.finalization.started"},
        )
        projection: CatalogProjectionResult | None = None
        try:
            staged_faiss = self._writer._stage_faiss_outputs()
            for dataset_uri in sorted(self._writer._manifests):
                if dataset_uri not in self._requested:
                    self.request_dataset_completion(dataset_uri)
            while len(self._completed) + len(self._publication_errors) < len(
                self._writer._manifests
            ):
                self.advance()
                self._wait_for_progress()
            while (
                not self._publication_errors
                and not self._post_errors
                and (self._reclaim_active or self._reclaim_candidates)
            ):
                self.advance()
                self._wait_for_progress()
            self._set_report()
            publications, published_by_dataset, failures = self._publication_results()
            if failures:
                aggregate = GovernanceFinalizationError(publications, failures)
                first = self._publication_errors[failures[0].source_dataset_uri]
                raise aggregate from first
            if self._post_errors:
                first_uri = min(self._post_errors)
                raise self._post_errors[first_uri]

            if self._catalog_projector is not None:
                assert self._catalog_collection is not None
                assert self._catalog_publisher is not None
                run_ids = {identity.run_id for identity in self._writer._identities.values()}
                if len(run_ids) != 1:
                    raise ContractError("Collection Catalog requires one shared run_id")
                catalog_started = monotonic()
                _LOGGER.info(
                    "Catalog projection and publication started run_id=%s datasets=%d",
                    next(iter(run_ids)),
                    len(self._catalog_collection.datasets),
                    extra={"event": "catalog.publication.started"},
                )
                if isinstance(self._spool, SegmentedGovernanceSpool):
                    try:
                        verification_workers = min(
                            self._publisher.file_work_workers,
                            self._catalog_projector.max_parallel_shards,
                        )

                        def advance_verification(active: int) -> int:
                            assert isinstance(self._spool, SegmentedGovernanceSpool)
                            capacity = self._publisher.file_work_workers
                            if self._catalog_prebuilder is not None:
                                self._catalog_prebuilder.submit_ready(
                                    self._spool.contribution_covers,
                                    max_pending=max(0, capacity - active),
                                )
                                capacity -= self._catalog_prebuilder.active_count
                            return min(verification_workers, max(0, capacity))

                        self._spool.verify_contributions(
                            self._writer.governance_schema,
                            max_workers=verification_workers,
                            advance_capacity=advance_verification,
                        )
                    except GovernanceCoverageError as error:
                        raise CatalogProjectionError(
                            "verified Catalog contributions differ from frozen coverage"
                        ) from error
                if self._catalog_prebuilder is not None:
                    assert isinstance(self._spool, SegmentedGovernanceSpool)
                    projection = self._catalog_prebuilder.finish(self._spool.contribution_covers)
                elif self._segmented or (self._project_from_spool and not self._recovered):
                    projection = self._catalog_projector.project_collection_from_spool(
                        self._spool.path, run_id=next(iter(run_ids))
                    )
                else:
                    projection = self._catalog_projector.project_collection(
                        {
                            dataset.dataset_uri: (
                                GovernanceRowSpool.persisted_dataset_catalog_rows(
                                    self._spool.path, dataset.dataset_uri
                                )
                                if self._project_from_spool
                                and dataset.dataset_uri not in self._recovered
                                else self._publisher.stream_published_rows(
                                    published_by_dataset[dataset.dataset_uri],
                                    storage_format=self._writer.storage_format,
                                )
                            )
                            for dataset in self._catalog_collection.datasets
                        },
                        run_id=next(iter(run_ids)),
                    )
                self._writer._catalog_projection_results = (projection,)
                self._writer._catalog_publication_results = (
                    self._catalog_publisher.publish(
                        projection,
                        collection=self._catalog_collection,
                        staged_shards=(
                            self._catalog_prebuilder.staged_shards
                            if self._catalog_prebuilder is not None
                            else None
                        ),
                    ),
                )
                _LOGGER.info(
                    "Catalog projection and publication completed run_id=%s rows=%d "
                    "elapsed_seconds=%.3f",
                    next(iter(run_ids)),
                    projection.row_count,
                    monotonic() - catalog_started,
                    extra={"event": "catalog.publication.completed"},
                )
            output = GovernanceCollectionWriteResult(
                publications,
                self._writer._catalog_publication_results,
                dataset_reports=self._writer.dataset_reports,
            )
            self._writer._finalized = True
            if self._writer._faiss_index_coordinator is not None:
                self._writer._faiss_index_coordinator.commit(staged_faiss)
            _LOGGER.info(
                "writer finalization completed datasets=%d elapsed_seconds=%.3f",
                len(publications),
                monotonic() - started,
                extra={"event": "writer.finalization.completed"},
            )
            self._finalization_completed = True
            return output
        finally:
            if projection is not None:
                shutil.rmtree(projection.output_directory, ignore_errors=True)
            self.close(drain=self._finalization_completed)

    def close(self, *, drain: bool = True) -> None:
        """Finish requested work on normal close; abort safely when drain is false."""

        if self._closed:
            return
        started = monotonic()
        _LOGGER.info(
            "writer session close started",
            extra={"event": "writer.session_close.started"},
        )
        try:
            try:
                if (
                    drain
                    and self._failure is None
                    and not self._publication_errors
                    and not self._post_errors
                ):
                    while (
                        self._file_job_paths
                        or self._active
                        or self._outcomes
                        or self._reclaim_active
                        or self._requested - set(self._completed) - set(self._publication_errors)
                    ):
                        self.advance()
                        if self._publication_errors or self._post_errors:
                            break
                        self._wait_for_progress()
            finally:
                self._closed = True
                if self._owns_executors:
                    self._executor.shutdown(wait=True, cancel_futures=True)
                    self._seal_executor.shutdown(wait=True, cancel_futures=True)
                else:
                    owned = (
                        tuple(self._file_job_paths)
                        + tuple(self._active)
                        + tuple(self._reclaim_active)
                    )
                    for future in owned:
                        future.cancel()
                    if owned:
                        wait(owned)
                for steps in tuple(self._rewrites.values()) + tuple(self._imports.values()):
                    steps.close()
                try:
                    if self._catalog_prebuilder is not None:
                        self._catalog_prebuilder.close()
                    if isinstance(self._spool, SegmentedGovernanceSpool):
                        if self._finalization_completed and not self._retain_inputs:
                            self._spool.reclaim_finalized_segments()
                        self.scratch_metrics = self._spool.metrics()
                        self.scratch_metrics.update(
                            ingestion_background_limit=self._ingestion_background_limit,
                            ingestion_background_peak=self._ingestion_background_peak,
                        )
                        if self._catalog_prebuilder is not None:
                            self.scratch_metrics.update(self._catalog_prebuilder.metrics())
                finally:
                    try:
                        self._spool.close()
                    finally:
                        try:
                            if self._detection_spool is not None:
                                self._detection_spool.close()
                        finally:
                            self._retained_directory.cleanup()
            if self._finalization_completed and not self._preserve_inputs:
                shutil.rmtree(self._scratch_directory, ignore_errors=True)
        except BaseException:
            _LOGGER.exception(
                "writer session close failed elapsed_seconds=%.3f",
                monotonic() - started,
                extra={"event": "writer.session_close.failed"},
            )
            raise
        else:
            _LOGGER.info(
                "writer session close finished elapsed_seconds=%.3f",
                monotonic() - started,
                extra={"event": "writer.session_close.completed"},
            )

    def _publish_dataset(self, dataset_uri: str) -> _DatasetPublicationOutcome:
        started = monotonic()
        manifest = self._writer._manifests[dataset_uri]
        identity = self._writer._identities[dataset_uri]
        _LOGGER.info(
            "Governance publication started run_id=%s dataset_uri=%s format=%s",
            identity.run_id,
            dataset_uri,
            self._writer.storage_format.value,
            extra={"event": "governance.publication.started"},
        )
        target = (
            None
            if self._output_plan is None
            else self._output_plan.for_dataset(dataset_uri).require(OutputKind.GOVERNANCE)
        )
        published = self._recovery_publications[dataset_uri]
        recovered = published is not None
        if published is None and dataset_uri in self._settled:
            raise GovernanceCoverageError(
                "settled Governance publication failed verification; the attempt "
                "discards its scratch so a resume rebuilds it from result shards"
            )
        if published is None:
            if self._segmented:
                assert isinstance(self._spool, SegmentedGovernanceSpool)
                if self._spool.part_count(dataset_uri) > 1:
                    refs = dict(self._presealed.get(dataset_uri, {}))
                    stats = self._segmented_stats[dataset_uri]
                    published = self._publisher.publish_presealed_parts(
                        manifest=manifest,
                        metadata=GovernanceFileMetadata(
                            identity=identity,
                            storage_format=self._writer.storage_format,
                            row_count=stats.row_count,
                            counts=stats.counts,
                            schema_descriptor=self._writer.governance_schema,
                        ),
                        part_refs=tuple(refs[index] for index in sorted(refs)),
                        target=target,
                    )
                else:
                    published = self._publisher.publish(
                        manifest=manifest,
                        identity=identity,
                        rows=GovernanceRowSpool.persisted_dataset_rows(
                            self._spool.segment_path(dataset_uri), dataset_uri
                        ),
                        expected_episode_refs=self._writer._expected_episode_refs(dataset_uri),
                        storage_format=self._writer.storage_format,
                        target=target,
                        schema_descriptor=self._writer.governance_schema,
                        source_spool_path=self._spool.segment_path(dataset_uri),
                    )
            else:
                published = self._publisher.publish(
                    manifest=manifest,
                    identity=identity,
                    rows=GovernanceRowSpool.persisted_dataset_rows(
                        self._spool.path,
                        dataset_uri,
                    ),
                    expected_episode_refs=self._writer._expected_episode_refs(dataset_uri),
                    storage_format=self._writer.storage_format,
                    target=target,
                    schema_descriptor=self._writer.governance_schema,
                    source_spool_path=self._spool.path,
                    presealed_parts=self._presealed.get(dataset_uri),
                    retain_local_root=(
                        self._retained_publications_root / identity.dataset_id
                        if self._catalog_projector is not None and not self._project_from_spool
                        else None
                    ),
                )
        _LOGGER.info(
            "Governance publication completed run_id=%s dataset_uri=%s rows=%d "
            "recovered=%s elapsed_seconds=%.3f",
            identity.run_id,
            dataset_uri,
            published.file.row_count,
            recovered,
            monotonic() - started,
            extra={"event": "governance.publication.completed"},
        )
        detection_ref = None
        if self._detection_spool is not None:
            detection_ref = self._detection_refs.get(dataset_uri)
            if detection_ref is None:
                resolved = self._publisher._target(dataset_uri, target)
                if self._frame_detection_tasks is not None:
                    task_count = restored = 0
                    with FrameDetectionSpool(self._detection_spool.path) as spool:
                        for task in self._frame_detection_tasks(manifest):
                            task_count += 1
                            restored += int(
                                spool.restore_task_if_missing(
                                    task,
                                    dataset_uri=dataset_uri,
                                    target=resolved,
                                    run_id=identity.run_id,
                                )
                            )
                            if task_count % 2000 == 0:
                                _LOGGER.info(
                                    "frame detection recovery run_id=%s dataset_uri=%s "
                                    "tasks=%d restored=%d",
                                    identity.run_id,
                                    dataset_uri,
                                    task_count,
                                    restored,
                                    extra={"event": "frame_detections.recovery.progress"},
                                )
                    _LOGGER.info(
                        "frame detection recovery completed run_id=%s dataset_uri=%s "
                        "tasks=%d restored=%d",
                        identity.run_id,
                        dataset_uri,
                        task_count,
                        restored,
                        extra={"event": "frame_detections.recovery.completed"},
                    )
                detection_ref = FrameDetectionPublisher(self._publisher.scratch_root).publish(
                    spool_path=self._detection_spool.path,
                    dataset_uri=dataset_uri,
                    expected_count=int(manifest.expected_episode_count or 0),
                    identity=identity,
                    governance=published,
                    target=resolved,
                    expected_episode_refs=self._writer._expected_episode_refs(dataset_uri),
                )
        recovered_catalog_path: Path | None = None
        if (
            recovered
            and self._segmented
            and self._catalog_projector is not None
            and not self._contribution_ready.get(dataset_uri, False)
        ):
            recovered_root = self._scratch_directory / "recovered-catalog"
            recovered_root.mkdir(exist_ok=True)
            recovered_catalog_path = recovered_root / f"{identity.dataset_id}.jsonl"
            with recovered_catalog_path.open("w", encoding="utf-8") as stream:
                for row in self._publisher.stream_published_rows(
                    published, storage_format=self._writer.storage_format
                ):
                    if row.identity.dataset_id != manifest.dataset_id:
                        raise DataInvariantError("recovered Governance Dataset identity differs")
                    projected = self._catalog_projector.project_row(
                        row,
                        dataset_ordinal=self._catalog_ordinals[dataset_uri],
                        run_id=identity.run_id,
                    )
                    stream.write(
                        json.dumps(
                            projected,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    )
        post_error = None
        if self._post_publication is not None:
            try:
                self._post_publication(dataset_uri)
            except Exception as error:
                post_error = error
        return _DatasetPublicationOutcome(
            published, post_error, recovered, recovered_catalog_path, detection_ref
        )

    def _can_preseal(self, dataset_uri: str) -> bool:
        cached = self._preseal_eligibility.get(dataset_uri)
        if cached is True:
            return cached
        if not self._preseal_enabled or self._writer._faiss_index_coordinator is not None:
            return False
        manifest = self._writer._manifests[dataset_uri]
        eligible = (
            self._writer._contiguous_source_orders[dataset_uri]
            and manifest.format_name == "lerobot_v21"
            and (
                int(manifest.expected_episode_count or 0) > self._publisher.single_file_row_limit
                or self._committed_payload_bytes.get(dataset_uri, 0)
                > self._publisher.single_file_size_limit
            )
            and not self._writer._dataset_operator_results.get(dataset_uri)
        )
        if eligible:
            target = (
                None
                if self._output_plan is None
                else self._output_plan.for_dataset(dataset_uri).require(OutputKind.GOVERNANCE)
            )
            eligible = not self._publisher.formal_output_exists(
                manifest,
                self._writer._identities[dataset_uri].run_id,
                self._writer.storage_format,
                target=target,
            )
        if eligible:
            self._preseal_eligibility[dataset_uri] = True
        return eligible

    def _queue_ready_parts(self, dataset_uri: str) -> None:
        manifest = self._writer._manifests[dataset_uri]
        limit = self._publisher.part_row_limit
        total = int(manifest.expected_episode_count or 0)
        complete = (
            dataset_uri in self._prepared
            and self._segmented
            and self._recovery_publications[dataset_uri] is None
        )
        if complete and total <= limit:
            return
        if dataset_uri in self._prepared and self._recovery_publications[dataset_uri] is not None:
            return
        counts = self._range_counts.get(dataset_uri, {})
        index = self._next_seal_index.get(dataset_uri, 0)
        while (
            index * limit < total
            and self._background_count() < 2 * self._publisher.file_work_workers
        ):
            start = index * limit
            end = min(start + limit, total) - 1
            # A large Dataset's immutable last range can seal before its
            # Dataset-wide coverage scan. Small outputs retain their form.
            if not complete and (total <= limit or counts.get(index, 0) != end - start + 1):
                break
            if dataset_uri not in self._requested and not self._can_admit_opportunistic_work():
                break
            path = (
                self._spool.segment_path(dataset_uri, index)
                if isinstance(self._spool, SegmentedGovernanceSpool)
                else self._spool.path
            )
            future = self._submit_file_job(
                partial(self._seal_part_work, dataset_uri, index, start, end, path),
                (path,),
            )
            self._seal_active[future] = (dataset_uri, index)
            self._record_background_peak()
            _LOGGER.info(
                "Governance part seal admitted run_id=%s dataset_uri=%s part_index=%d "
                "admission_mode=nonblocking active_parts=%d input_pending=%s",
                self._writer._identities[dataset_uri].run_id,
                dataset_uri,
                index,
                len(self._seal_active),
                self._input_pending(),
                extra={"event": "governance.preseal_queue.admitted"},
            )
            index += 1
        self._next_seal_index[dataset_uri] = index

    def _seal_part_work(
        self, uri: str, index: int, start: int, end: int, path: Path
    ) -> tuple[ArtifactRef, PreparedContribution | None]:
        target = (
            None
            if self._output_plan is None
            else self._output_plan.for_dataset(uri).require(OutputKind.GOVERNANCE)
        )
        ref = self._publisher.seal_part(
            manifest=self._writer._manifests[uri],
            identity=self._writer._identities[uri],
            source_spool_path=path,
            part_index=index,
            after=None if start == 0 else (start - 1, "\U0010ffff"),
            end=(end, "\U0010ffff"),
            expected_rows=end - start + 1,
            storage_format=self._writer.storage_format,
            schema_descriptor=self._writer.governance_schema,
            target=target,
        )
        contribution = None
        if self._segmented:
            assert isinstance(self._spool, SegmentedGovernanceSpool)
            contribution = self._spool.prepare_contribution(
                uri, start=start, end=end, schema=self._writer.governance_schema
            )
        return ref, contribution

    def _drain_one_seal(self) -> None:
        for future, (uri, index) in tuple(self._seal_active.items()):
            if not future.done():
                continue
            del self._seal_active[future]
            self._release_file_job(future)
            ref, contribution = future.result()
            self._presealed.setdefault(uri, {})[index] = ref
            if contribution is not None:
                assert isinstance(self._spool, SegmentedGovernanceSpool)
                self._spool.register_contribution(contribution)
                self._add_reclaim_candidate(uri, index)

    def _drain_one(self) -> None:
        for future, dataset_uri in tuple(self._active.items()):
            if not future.done():
                continue
            del self._active[future]
            del self._publication_futures[dataset_uri]
            for path in self._publication_paths.pop(future):
                self._file_readers[path] -= 1
                if not self._file_readers[path]:
                    del self._file_readers[path]
            try:
                outcome = future.result()
            except Exception as error:
                self._publication_errors[dataset_uri] = error
                if dataset_uri in self._settled and isinstance(error, GovernanceCoverageError):
                    assert isinstance(self._spool, SegmentedGovernanceSpool)
                    self._settled -= self._spool.discard_dataset(dataset_uri)
                continue
            self._outcomes[dataset_uri] = outcome
            if outcome.recovered:
                self._recovered.add(dataset_uri)
            if outcome.post_publication_error is not None:
                self._post_errors[dataset_uri] = outcome.post_publication_error

    def _publication_results(
        self,
        *,
        dataset_uris: Iterable[str] | None = None,
    ) -> tuple[
        tuple[GovernanceDatasetWriteResult, ...],
        dict[str, GovernancePublishResult],
        tuple[GovernanceDatasetFinalizationFailure, ...],
    ]:
        publications: list[GovernanceDatasetWriteResult] = []
        published_by_dataset: dict[str, GovernancePublishResult] = {}
        failures: list[GovernanceDatasetFinalizationFailure] = []
        for dataset_uri in sorted(
            self._writer._manifests if dataset_uris is None else dataset_uris
        ):
            manifest = self._writer._manifests[dataset_uri]
            identity = self._writer._identities[dataset_uri]
            published = self._completed.get(dataset_uri)
            if published is None:
                error = self._publication_errors[dataset_uri]
                failures.append(
                    GovernanceDatasetFinalizationFailure(
                        dataset_id=manifest.dataset_id,
                        source_dataset_uri=dataset_uri,
                        run_id=identity.run_id,
                        expected_row_count=cast(int, manifest.expected_episode_count),
                        error_type=type(error).__name__,
                        message=str(error),
                    )
                )
                continue
            write_result = published.file
            published_by_dataset[dataset_uri] = published
            publications.append(
                GovernanceDatasetWriteResult(
                    dataset_id=manifest.dataset_id,
                    source_dataset_uri=dataset_uri,
                    run_id=identity.run_id,
                    storage_format=self._writer.storage_format,
                    store_name=published.store_name,
                    artifact_ref=write_result.artifact_ref,
                    row_count=write_result.row_count,
                    counts=write_result.counts,
                    published=published.published,
                    output_form=write_result.output_form,
                    part_count=write_result.part_count,
                    part_artifact_refs=write_result.part_artifact_refs,
                    frame_detection_index_ref=self._detection_refs.get(dataset_uri),
                )
            )
        return tuple(publications), published_by_dataset, tuple(failures)

    def _set_report(self) -> None:
        failed = len(set(self._publication_errors) | set(self._post_errors))
        self._writer._publication_queue_report = GovernancePublicationQueueReport(
            dataset_count=len(self._writer._manifests),
            max_active_datasets_observed=self._max_observed,
            completed_datasets=len(self._writer._manifests) - failed,
            failed_datasets=failed,
        )

    def _resolve_dataset_uri(self, value: str) -> str:
        if value in self._writer._manifests:
            return value
        try:
            return self._dataset_uri_by_id[value]
        except KeyError as error:
            raise DataInvariantError(f"unknown completed Dataset: {value}") from error

    def _require_open(self) -> None:
        if self._closed:
            raise ContractError("Governance finalization session is closed")


def _parse_catalog_configuration(raw: object) -> bool:
    if raw is None:
        return False
    if not isinstance(raw, Mapping):
        raise CatalogSchemaError("writer.catalog must be a mapping")
    unknown = sorted(set(raw) - {"enabled"})
    if unknown:
        raise CatalogSchemaError(
            "writer.catalog has unknown fields: " + ", ".join(str(item) for item in unknown)
        )
    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise CatalogSchemaError("writer.catalog.enabled must be a boolean")
    return enabled


def _round_governance_outputs(row: GovernanceRow) -> GovernanceRow:
    """Round new scalar facts without changing Episode computations or stored-row decoding."""
    values = row.output_mapping
    for name, value in values.items():
        if isinstance(value, float):
            values[name] = round_persisted_float(value)
    return replace(row, output_values=tuple(values.items()))


def _apply_dataset_episode_governance(
    row: GovernanceRow,
    dataset_results: Mapping[str, Any],
    *,
    internal_outputs: frozenset[tuple[GovernanceOutputSource, str, str]] = frozenset(),
) -> GovernanceRow:
    values = row.output_mapping
    descriptors = {
        (item.source, item.stage_name, item.key): item for item in row.schema_descriptor.outputs
    }
    changed = False
    for stage_name, result in sorted(dataset_results.items()):
        if not isinstance(result, Mapping):
            continue
        patches = result.get("episode_governance")
        if patches is None:
            continue
        if not isinstance(patches, Mapping):
            raise DataInvariantError(f"{stage_name}.episode_governance must be a mapping")
        patch = patches.get(row.episode_uid)
        if patch is None:
            continue
        if not isinstance(patch, Mapping) or set(patch) != {"attributes", "scores", "tags"}:
            raise DataInvariantError(
                f"{stage_name} governance patch for {row.episode_uid!r} is invalid"
            )
        tags = patch["tags"]
        scores = patch["scores"]
        attributes = patch["attributes"]
        if not isinstance(tags, (list, tuple)) or any(
            not isinstance(value, str) or not value.strip() for value in tags
        ):
            raise DataInvariantError(f"{stage_name} governance patch tags are invalid")
        if not isinstance(scores, Mapping) or not isinstance(attributes, Mapping):
            raise DataInvariantError(f"{stage_name} governance patch values must be mappings")

        declared_tags = {
            item.key: item
            for item in row.schema_descriptor.outputs
            if item.source is GovernanceOutputSource.TAG and item.stage_name == stage_name
        }
        for descriptor in declared_tags.values():
            values[descriptor.physical_name] = False
        for source, emitted in (
            (GovernanceOutputSource.SCORE, scores),
            (GovernanceOutputSource.ATTRIBUTE, attributes),
        ):
            for key, value in emitted.items():
                if (source, stage_name, key) in internal_outputs:
                    continue
                emitted_descriptor = descriptors.get((source, stage_name, key))
                if emitted_descriptor is None:
                    raise DataInvariantError(
                        f"{stage_name} emitted undeclared {source.value} output {key!r}"
                    )
                values[emitted_descriptor.physical_name] = value
        for key in tags:
            if (GovernanceOutputSource.TAG, stage_name, key) in internal_outputs:
                continue
            emitted_descriptor = descriptors.get((GovernanceOutputSource.TAG, stage_name, key))
            if emitted_descriptor is None:
                raise DataInvariantError(f"{stage_name} emitted undeclared tag output {key!r}")
            values[emitted_descriptor.physical_name] = True
        changed = True
    if not changed:
        return row
    try:
        return _round_governance_outputs(replace(row, output_values=tuple(values.items())))
    except GovernanceSchemaError as error:
        raise DataInvariantError(
            f"dataset governance patch conflicts for {row.episode_uid!r}: {error}"
        ) from error


def _governance_patch_has_tag(patch: object, tag: str) -> bool:
    return (
        isinstance(patch, Mapping)
        and isinstance(patch.get("tags"), (list, tuple))
        and tag in patch["tags"]
    )


def _row_from_episode(
    identity: GovernanceFileIdentity,
    episode: Episode,
    schema: GovernanceSchemaDescriptor,
    *,
    internal_outputs: frozenset[tuple[GovernanceOutputSource, str, str]] = frozenset(),
) -> GovernanceRow:
    from recipe.common.media._artifacts import operator_file_ref

    artifact_refs = []
    payloads = episode.metadata.get("operator_artifacts", {})
    if not isinstance(payloads, Mapping):
        raise DataInvariantError("operator_artifacts must be a mapping")
    for name, payload in sorted(payloads.items()):
        if not isinstance(payload, Mapping):
            raise DataInvariantError(f"operator artifact {name!r} must be a mapping")
        if "manifest_ref" not in payload:
            continue
        try:
            artifact_refs.append(
                operator_file_ref(
                    {"name": "manifest.json", "artifact_ref": payload["manifest_ref"]}
                )
            )
        except (TypeError, ValueError) as artifact_error:
            raise DataInvariantError(
                f"invalid operator manifest for {name!r}: {artifact_error}"
            ) from artifact_error

    records = tuple(
        GovernanceStageRecord(index, record.stage_name, record.outcome, record.message)
        for index, record in enumerate(episode.governance)
    )
    failed = next(
        (
            record
            for record in reversed(episode.governance)
            if record.outcome is GovernanceOutcome.FAILED
        ),
        None,
    )
    error = None
    if failed is not None:
        state = GovernanceEpisodeState.FAILED
        error = GovernanceErrorSummary(
            code="episode_failed",
            message=failed.message or "episode processing failed",
            stage_name=failed.stage_name,
        )
    elif episode.is_active:
        state = GovernanceEpisodeState.ACTIVE
    elif episode.skip_remaining_stage is not None:
        state = GovernanceEpisodeState.SKIPPED
    else:
        state = GovernanceEpisodeState.FILTERED

    declared = {(item.source, item.stage_name, item.key): item for item in schema.outputs}
    actual_scores: dict[tuple[GovernanceOutputSource, str, str], float] = {}
    for score in episode.scores:
        key = (GovernanceOutputSource.SCORE, score.stage_name, score.name)
        if key in internal_outputs:
            continue
        if key not in declared:
            raise ContractError(
                "Episode emitted an undeclared Governance score: "
                f"stage={score.stage_name!r} key={score.name!r}"
            )
        if key in actual_scores:
            raise ContractError(
                "Episode emitted the same declared Governance score more than once: "
                f"stage={score.stage_name!r} key={score.name!r}"
            )
        actual_scores[key] = score.value

    actual_tags: set[tuple[GovernanceOutputSource, str, str]] = set()
    for tag in episode.tag_records:
        key = (GovernanceOutputSource.TAG, tag.stage_name, tag.name)
        if key in internal_outputs:
            continue
        if key not in declared:
            raise ContractError(
                "Episode emitted an undeclared Governance tag: "
                f"stage={tag.stage_name!r} key={tag.name!r}"
            )
        actual_tags.add(key)
    unattributed_tags = sorted(episode.tags - {item.name for item in episode.tag_records})
    if unattributed_tags:
        raise ContractError(
            "Episode emitted Governance tags without producer Stage attribution: "
            + ", ".join(unattributed_tags)
        )

    actual_attributes: dict[tuple[GovernanceOutputSource, str, str], str | int | float | bool] = {}
    for attribute in episode.attributes:
        key = (GovernanceOutputSource.ATTRIBUTE, attribute.stage_name, attribute.name)
        if key in internal_outputs:
            continue
        if key not in declared:
            raise ContractError(
                "Episode emitted an undeclared Governance attribute: "
                f"stage={attribute.stage_name!r} key={attribute.name!r}"
            )
        if key in actual_attributes:
            raise ContractError(
                "Episode emitted the same declared Governance attribute more than once: "
                f"stage={attribute.stage_name!r} key={attribute.name!r}"
            )
        actual_attributes[key] = attribute.value

    outcomes = {record.stage_name: record.outcome for record in episode.governance}
    completed = {GovernanceOutcome.PASSED, GovernanceOutcome.FILTERED}
    output_values: dict[str, str | int | float | bool | None] = {}
    for descriptor in schema.outputs:
        key = (descriptor.source, descriptor.stage_name, descriptor.key)
        outcome = outcomes.get(descriptor.stage_name)
        if descriptor.source is GovernanceOutputSource.SCORE:
            score_value = actual_scores.get(key)
            if descriptor.required and score_value is None and outcome in completed:
                raise ContractError(
                    "required Governance score was not emitted: "
                    f"stage={descriptor.stage_name!r} key={descriptor.key!r}"
                )
            output_values[descriptor.physical_name] = score_value
            continue
        if descriptor.source is GovernanceOutputSource.ATTRIBUTE:
            attribute_value = actual_attributes.get(key)
            if descriptor.required and attribute_value is None and outcome in completed:
                raise ContractError(
                    "required Governance attribute was not emitted: "
                    f"stage={descriptor.stage_name!r} key={descriptor.key!r}"
                )
            output_values[descriptor.physical_name] = attribute_value
            continue
        emitted = key in actual_tags
        if descriptor.required and not emitted and outcome in completed:
            raise ContractError(
                "required Governance tag was not emitted: "
                f"stage={descriptor.stage_name!r} key={descriptor.key!r}"
            )
        output_values[descriptor.physical_name] = (
            True if emitted else False if outcome in completed else None
        )

    row = GovernanceRow.create(
        identity,
        episode_uid=episode.episode_uid,
        source_ref=episode.source_ref,
        episode_state=state,
        schema_descriptor=schema,
        frame_count=episode.ref.frame_count,
        task_names=episode.ref.task_names,
        output_values=output_values,
        records=records,
        artifact_refs=artifact_refs,
        error=error,
        lineage=GovernanceLineage(episode.parent_episode_uid),
    )
    return _round_governance_outputs(row)


def _non_negative_int(raw: Mapping[str, object], name: str) -> int:
    value = raw.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value
