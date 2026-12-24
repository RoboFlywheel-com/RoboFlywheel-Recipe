"""Publish Dataset-scoped QC facts from existing terminal Task results."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common.core.aggregation import AggregateEpisodeRecord
from recipe.common.core.models import DatasetManifest
from recipe.common.storage import OutputKind, ResolvedOutputPlan
from recipe.govern.governance.dataset_reports import commit_dataset_report_file
from recipe.govern.stages.datasets.format_validation import DatasetFormatValidationStage
from recipe.govern.stages.operators.episode_format_validation import (
    QC_FORMAT_REPORT_KEY,
    EpisodeFormatValidationOperator,
)
from recipe.govern.stages.operators.video_quality import (
    QC_VIDEO_DETAILS_KEY,
    VideoQualityOperator,
)

if TYPE_CHECKING:
    from recipe.govern.stages.writers.governance import GovernanceCollectionWriteResult

_DETAILS_NAME = "qc-details.jsonl.zst"


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        default=dict,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def episode_quality_facts(record: AggregateEpisodeRecord) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    for source_key, destination_key in (
        (QC_FORMAT_REPORT_KEY, "episode_format"),
        (QC_VIDEO_DETAILS_KEY, "video_checks"),
    ):
        values = {
            stage: result[source_key]
            for stage, result in record.operator_results.items()
            if isinstance(result, Mapping) and source_key in result
        }
        if values:
            facts[destination_key] = values
    return {"episode_uid": record.episode_uid, **facts} if facts else {}


class QualityReportSpool:
    """Keep only publishable facts when no checkpoint owns the Task results."""

    def __init__(self, path: Path) -> None:
        self._connection = sqlite3.connect(path)
        try:
            self._connection.execute(
                "CREATE TABLE reports (uri TEXT, source_order INTEGER, payload BLOB NOT NULL, "
                "PRIMARY KEY (uri, source_order)) WITHOUT ROWID"
            )
        except BaseException:
            self._connection.close()
            raise

    def __enter__(self) -> QualityReportSpool:
        return self

    def __exit__(self, *_args: object) -> None:
        self._connection.close()

    def append(self, episodes: Iterable[AggregateEpisodeRecord]) -> None:
        with self._connection:
            self._connection.executemany(
                "INSERT INTO reports VALUES (?, ?, ?)",
                (
                    (
                        record.source_ref.dataset_uri,
                        record.source_ref.source_order,
                        _json_bytes(facts),
                    )
                    for record in episodes
                    if (facts := episode_quality_facts(record))
                ),
            )

    def iter_facts(self, manifest: DatasetManifest) -> Iterator[dict[str, Any]]:
        for (payload,) in self._connection.execute(
            "SELECT payload FROM reports WHERE uri = ? ORDER BY source_order",
            (manifest.dataset_uri,),
        ):
            yield json.loads(payload)


@dataclass(frozen=True)
class QualityReportPlan:
    dataset_validators: tuple[DatasetFormatValidationStage, ...]
    video_details: bool
    episode_format: bool

    @classmethod
    def bind(
        cls, dataset_stages: Sequence[object], episode_stages: Sequence[object]
    ) -> QualityReportPlan:
        return cls(
            tuple(
                stage for stage in dataset_stages if isinstance(stage, DatasetFormatValidationStage)
            ),
            any(
                isinstance(stage, VideoQualityOperator) and stage.emit_stream_scores
                for stage in episode_stages
            ),
            any(
                isinstance(stage, EpisodeFormatValidationOperator) and stage.emit_format_report
                for stage in episode_stages
            ),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.dataset_validators or self.has_episode_facts)

    @property
    def has_episode_facts(self) -> bool:
        return self.video_details or self.episode_format

    def publish(
        self,
        output: GovernanceCollectionWriteResult,
        *,
        dataset_inputs: Iterable[tuple[DatasetManifest, Mapping[str, Any]]],
        facts_for: Callable[[DatasetManifest], Iterable[Mapping[str, Any]]],
        output_plan: ResolvedOutputPlan,
        scratch_root: Path,
    ) -> GovernanceCollectionWriteResult:
        if not self.enabled:
            return output
        by_uri = {
            dataset.source_dataset_uri: dataset for dataset in output.datasets if dataset.published
        }
        reports = list(output.dataset_reports)
        scratch_root.mkdir(parents=True, exist_ok=True)
        for manifest, results in dataset_inputs:
            dataset = by_uri.get(manifest.dataset_uri)
            if dataset is None:
                continue
            identity = {
                "dataset_id": manifest.dataset_id,
                "source_dataset_uri": manifest.dataset_uri,
                "run_id": dataset.run_id,
            }
            dataset_format = {
                stage.name: report
                for stage in self.dataset_validators
                if (report := stage.build_quality_format_report(results)) is not None
            }
            target = output_plan.for_dataset(manifest.dataset_uri).require(OutputKind.GOVERNANCE)
            with tempfile.TemporaryDirectory(prefix="qc-reports-", dir=scratch_root) as directory:
                details_path = Path(directory) / _DETAILS_NAME
                detail_count = _write_details(
                    details_path,
                    identity=identity,
                    dataset_format=dataset_format,
                    facts=facts_for(manifest) if self.has_episode_facts else (),
                )
                reports.append(
                    commit_dataset_report_file(
                        details_path,
                        target=target,
                        manifest=manifest,
                        run_id=dataset.run_id,
                        stage_name="qc_details",
                        summary={
                            "episode_count": detail_count,
                            "dataset_check_count": len(dataset_format),
                        },
                    )
                )
        return replace(output, dataset_reports=tuple(reports))


def _write_details(
    details_path: Path,
    *,
    identity: Mapping[str, Any],
    dataset_format: Mapping[str, Any],
    facts: Iterable[Mapping[str, Any]],
) -> int:
    import pyarrow as pa

    detail_count = 0
    with pa.output_stream(str(details_path), compression="zstd") as details:
        details.write(
            _json_bytes(
                {**identity, "schema_version": "qc-details/v1", "dataset_format": dataset_format}
            )
            + b"\n"
        )
        for fact in facts:
            details.write(
                _json_bytes(
                    {
                        "episode_uid": fact["episode_uid"],
                        "episode_format": fact.get("episode_format", {}),
                        "video_checks": fact.get("video_checks", {}),
                    }
                )
                + b"\n"
            )
            detail_count += 1
    return detail_count
