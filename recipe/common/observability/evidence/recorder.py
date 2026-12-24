"""Best-effort lifecycle for optional, bounded Run evidence collection."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import TypeVar

from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.evidence.config import EvidenceConfig
from recipe.common.observability.evidence.incidents.models import IncidentRecord
from recipe.common.observability.evidence.incidents.store import freeze_incident_bundle
from recipe.common.observability.evidence.models import (
    EvidenceArtifact,
    EvidenceBundleManifest,
    EvidenceCompleteness,
)
from recipe.common.observability.evidence.paths import EvidencePaths
from recipe.common.observability.evidence.resource_sampler import sample_local_resources
from recipe.common.observability.evidence.resources import ResourceAccumulator, ResourceSample
from recipe.common.observability.evidence.ring import AtomicEvidenceRing
from recipe.common.observability.evidence.run_models import (
    RUN_EVIDENCE_MANIFEST_SCHEMA_VERSION,
    RUN_EVIDENCE_SUMMARY_SCHEMA_VERSION,
    STORAGE_QUALIFICATION_EVIDENCE_SCHEMA_VERSION,
    RunEvidenceManifest,
    RunEvidenceSummary,
)
from recipe.common.observability.resources import (
    ResourceMetricKind,
    ResourceObservation,
    ResourceObservationSample,
)
from recipe.common.utils.filesystem import sha256_file

_LOGGER = logging.getLogger(__name__)
ResourceSampler = Callable[[], ResourceSample]
_T = TypeVar("_T")


class RunEvidenceRecorder:
    """Own a low-frequency sampler; all persistence failures remain diagnostic-only."""

    def __init__(
        self,
        *,
        run_id: str,
        paths: EvidencePaths,
        config: EvidenceConfig,
        resource_sampler: ResourceSampler | None = None,
    ) -> None:
        if not config.enabled:
            raise ValueError("RunEvidenceRecorder requires enabled evidence configuration")
        self.run_id = run_id
        self.paths = paths
        self.config = config
        self._resource_sampler = resource_sampler
        self._ring: AtomicEvidenceRing | None = None
        self._accumulator = ResourceAccumulator()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._dropped_records = 0
        self._truncated_fields = 0
        self._missing: set[str] = set()
        self._started = False
        self._incidents: dict[str, tuple[IncidentRecord, Mapping[str, object] | None]] = {}
        self._incident_timers: dict[str, threading.Timer] = {}

    @property
    def resource_aggregate(self):  # type: ignore[no-untyped-def]
        return self._accumulator.snapshot()

    def start(self, manifest: RunEvidenceManifest) -> None:
        if self._started:
            return
        self._started = True
        try:
            write_json_object_atomic(self.paths.run_manifest_file, manifest.to_dict())
            self._ring = AtomicEvidenceRing(
                self.paths.recent_directory,
                slots=self.config.ring_slots,
                slot_bytes=self.config.slot_bytes,
            )
        except OSError:
            self._mark_failure("startup_persistence")
            return
        self.record_event("run.started", {"run_id": self.run_id})
        if self._resource_sampler is not None:
            self._thread = threading.Thread(
                target=self._sampling_loop,
                name=f"evidence-recorder-{self.run_id[:24]}",
                daemon=True,
            )
            self._thread.start()

    def record_event(self, event: str, details: Mapping[str, object] | None = None) -> None:
        if self._ring is None:
            return
        payload: dict[str, object] = {"event": event}
        payload.update(details or {})
        try:
            result = self._ring.write("events", (payload,))
        except Exception:
            self._mark_failure("event_persistence")
            return
        with self._lock:
            self._dropped_records += result.dropped_records
            self._truncated_fields += result.truncated_fields

    def record_storage_qualification(self, payload: Mapping[str, object]) -> None:
        """Keep qualification results durable even if the bounded event ring rotates."""

        if self._ring is None:
            return
        try:
            write_json_object_atomic(self.paths.storage_qualification_file, payload)
        except Exception:
            self._mark_failure("storage_qualification_persistence")

    def trigger_incident(
        self,
        record: IncidentRecord,
        *,
        repro_manifest: Mapping[str, object] | None = None,
    ) -> str | None:
        """Freeze an incident now and refresh it once after the bounded post window."""

        if self._ring is None:
            return None
        signature = record.failure_signature.value
        timer: threading.Timer | None = None
        with self._lock:
            existing = self._incidents.get(signature)
            if existing is None and len(self._incidents) >= self.config.max_incidents:
                self._dropped_records += 1
                self._missing.add("incident_limit_reached")
                return None
            if existing is not None:
                current, current_repro = existing
                record = replace(
                    current,
                    last_seen_at=max(current.last_seen_at, record.last_seen_at),
                    occurrence_count=current.occurrence_count + record.occurrence_count,
                    episode_samples=_merge_unique(
                        current.episode_samples,
                        record.episode_samples,
                        self.config.max_episode_samples,
                        key=lambda item: item.episode_uid,
                    ),
                    log_pointers=_merge_unique(
                        current.log_pointers,
                        record.log_pointers,
                        16,
                        key=lambda item: repr(item.to_dict()),
                    ),
                )
                repro_manifest = repro_manifest or current_repro
            self._incidents[signature] = (record, repro_manifest)
            if (
                existing is None
                and self.config.post_event_window_seconds > 0
                and signature not in self._incident_timers
            ):
                timer = threading.Timer(
                    self.config.post_event_window_seconds,
                    self._refresh_incident,
                    args=(signature,),
                )
                timer.daemon = True
                self._incident_timers[signature] = timer
        if existing is None:
            self._freeze_incident(record, repro_manifest)
        if timer is not None:
            timer.start()
        return record.incident_id

    def sample_now(self) -> None:
        if self._ring is None or self._resource_sampler is None:
            return
        try:
            sample = self._resource_sampler()
            result = self._ring.write(
                "resources", (sample.to_dict(),), captured_at=sample.captured_at
            )
            self._accumulator.observe(sample)
        except Exception:
            self._mark_failure("resource_sampling")
            return
        with self._lock:
            self._dropped_records += result.dropped_records
            self._truncated_fields += result.truncated_fields

    def consume_resource_sample(self, sample: ResourceObservationSample) -> None:
        """Persist one shared typed sample and project it into terminal high-water marks."""

        if self._ring is None:
            return
        metrics: dict[str, int | float] = {}
        counters: dict[str, int] = {}
        unavailable: dict[str, str] = {}
        units: dict[str, str] = {}
        for item in sample.observations:
            identity = _resource_identity(item)
            units[identity] = item.unit.value
            if item.value is None:
                assert item.unavailable_reason is not None
                unavailable[identity] = item.unavailable_reason
            elif item.kind is ResourceMetricKind.COUNTER and item.unit.value == "count":
                counters[identity] = int(item.value)
            else:
                metrics[identity] = item.value
        legacy = ResourceSample.create(
            captured_at=sample.observed_at,
            metrics=metrics,
            counters=counters,
            unavailable=unavailable,
        )
        try:
            result = self._ring.write(
                "resources",
                (_typed_resource_sample_to_dict(sample),),
                captured_at=sample.observed_at,
            )
            self._accumulator.observe(legacy, metric_units=units)
        except Exception:
            self._mark_failure("resource_sampling")
            return
        with self._lock:
            self._dropped_records += result.dropped_records
            self._truncated_fields += result.truncated_fields

    def finish(self, summary: RunEvidenceSummary) -> None:
        self._stop_sampling()
        if self._ring is None:
            return
        aggregate = self._accumulator.snapshot()
        with self._lock:
            summary = replace(
                summary,
                resource_high_watermarks=aggregate.high_watermarks,
                incident_count=len(self._incidents),
                dropped_records=self._dropped_records,
                truncated_fields=self._truncated_fields,
            )
        self.record_event("run.finished", {"outcome": summary.outcome})
        try:
            write_json_object_atomic(self.paths.run_summary_file, summary.to_dict())
            self._write_bundle_manifest()
        except Exception:
            self._mark_failure("finalization_persistence")

    def close_partial(self, reason: str) -> None:
        self._mark_failure(reason)
        self._stop_sampling()
        if self._ring is None:
            return
        try:
            self._write_bundle_manifest()
        except Exception:
            self._mark_failure("partial_manifest_persistence")

    def _refresh_incident(self, signature: str) -> None:
        with self._lock:
            item = self._incidents.get(signature)
        if item is not None:
            self._freeze_incident(*item)

    def _freeze_incident(
        self,
        record: IncidentRecord,
        repro_manifest: Mapping[str, object] | None,
    ) -> None:
        if self._ring is None:
            return
        try:
            freeze_incident_bundle(
                record=record,
                paths=self.paths.incident(record.incident_id),
                ring=self._ring,
                repro_manifest=repro_manifest,
                max_window_bytes=self.config.ring_slots * self.config.slot_bytes,
            )
        except Exception:
            self._mark_failure("incident_persistence")

    def _sampling_loop(self) -> None:
        self.sample_now()
        while not self._stop_event.wait(self.config.sample_interval_seconds):
            self.sample_now()

    def _stop_sampling(self) -> None:
        self._stop_event.set()
        with self._lock:
            timers = tuple(self._incident_timers.values())
            self._incident_timers.clear()
            incidents = tuple(self._incidents.values())
        for timer in timers:
            timer.cancel()
        for record, repro_manifest in incidents:
            self._freeze_incident(record, repro_manifest)
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.config.sample_interval_seconds * 2))
            self._thread = None

    def _mark_failure(self, reason: str) -> None:
        with self._lock:
            self._missing.add(reason)
        _LOGGER.error(
            "run evidence recorder degraded run_id=%s reason=%s",
            self.run_id,
            reason,
            extra={
                "event": "observability.evidence.degraded",
                "component": "evidence_recorder",
                "operation": reason,
            },
            exc_info=True,
        )

    def _write_bundle_manifest(self) -> None:
        files: list[EvidenceArtifact] = []
        for path in sorted(self.paths.directory.rglob("*")):
            if not path.is_file() or path == self.paths.bundle_manifest_file:
                continue
            files.append(
                EvidenceArtifact(
                    path=path.relative_to(self.paths.directory).as_posix(),
                    size_bytes=path.stat().st_size,
                    checksum="sha256:" + sha256_file(path),
                    schema_version=_artifact_schema(path),
                )
            )
        if not files:
            return
        aggregate = self._accumulator.snapshot()
        with self._lock:
            missing = tuple(sorted(self._missing))
            dropped_records = self._dropped_records
            truncated_fields = self._truncated_fields
        manifest = EvidenceBundleManifest(
            run_id=self.run_id,
            created_at=_utc_now(),
            completeness=(
                EvidenceCompleteness.PARTIAL
                if missing or not self.paths.run_summary_file.is_file()
                else EvidenceCompleteness.COMPLETE
            ),
            files=tuple(files),
            last_trusted_at=aggregate.last_trusted_at,
            sample_count=aggregate.sample_count,
            dropped_records=dropped_records,
            truncated_fields=truncated_fields,
            missing=missing or (() if self.paths.run_summary_file.is_file() else ("run_summary",)),
        )
        write_json_object_atomic(self.paths.bundle_manifest_file, manifest.to_dict())


def create_run_evidence_recorder(
    *,
    run_id: str,
    paths: EvidencePaths,
    config: EvidenceConfig,
    resource_sampler: ResourceSampler | None = None,
    use_default_resource_sampler: bool = True,
) -> RunEvidenceRecorder | None:
    """Return no recorder and create no path when evidence is disabled."""

    if not config.enabled:
        return None
    effective_sampler = resource_sampler
    if effective_sampler is None and use_default_resource_sampler:
        effective_sampler = partial(sample_local_resources, paths.directory)
    return RunEvidenceRecorder(
        run_id=run_id,
        paths=paths,
        config=config,
        resource_sampler=effective_sampler,
    )


def _resource_identity(item: ResourceObservation) -> str:
    metric_name = item.metric_name
    scope = item.scope.value
    source = item.source
    physical_group = item.physical_group
    subject = item.subject
    suffix = ":".join(
        value for value in (str(scope), source, physical_group, subject) if value is not None
    )
    return f"{metric_name}:{suffix}"


def _typed_resource_sample_to_dict(sample: ResourceObservationSample) -> dict[str, object]:
    return {
        "schema_version": sample.schema_version,
        "observed_at": sample.observed_at,
        "observations": [
            {
                "schema_version": item.schema_version,
                "metric_name": item.metric_name,
                "kind": item.kind.value,
                "unit": item.unit.value,
                "observed_at": item.observed_at,
                "scope": item.scope.value,
                "source": item.source,
                "quality": item.quality.value,
                "value": item.value,
                "unavailable_reason": item.unavailable_reason,
                "subject": item.subject,
                "physical_group": item.physical_group,
                "counter_reset_id": item.counter_reset_id,
            }
            for item in sample.observations
        ],
    }


def _merge_unique(
    first: Sequence[_T],
    second: Sequence[_T],
    maximum: int,
    *,
    key: Callable[[_T], str],
) -> tuple[_T, ...]:
    values: list[_T] = []
    seen: set[str] = set()
    for item in (*first, *second):
        identity = key(item)
        if identity in seen:
            continue
        seen.add(identity)
        values.append(item)
        if len(values) >= maximum:
            break
    return tuple(values)


def _artifact_schema(path: Path) -> str:
    if path.name == "run-manifest.json":
        return RUN_EVIDENCE_MANIFEST_SCHEMA_VERSION
    if path.name == "run-summary.json":
        return RUN_EVIDENCE_SUMMARY_SCHEMA_VERSION
    if path.name == "storage-qualification.json":
        return STORAGE_QUALIFICATION_EVIDENCE_SCHEMA_VERSION
    if path.parent.name == "recent":
        return "evidence-ring-record/v1"
    return "unknown"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
