from __future__ import annotations

import pytest

from recipe.common.observability.logging.manifest import (
    LOG_MANIFEST_SCHEMA_VERSION,
    LogAvailability,
    LogManifest,
    LogPointer,
)


def _pointer() -> LogPointer:
    return LogPointer(
        source="driver",
        format="operational-jsonl/v1",
        path_or_backend="logs/driver.jsonl",
        availability=LogAvailability.AVAILABLE,
        process_id=123,
        timestamp_start="2026-09-09T10:00:00.000Z",
        timestamp_end="2026-09-09T10:01:00.000Z",
        sequence_start=1,
        sequence_end=10,
        byte_start=0,
        byte_end=4096,
        checksum="sha256:abc",
        query=(("run_id", "run-1"),),
        truncated=True,
        rotation_index=0,
    )


def test_log_pointer_and_manifest_round_trip() -> None:
    pointer = _pointer()
    manifest = LogManifest(
        run_id="run-1",
        generated_at="2026-09-09T10:02:00.000Z",
        sources=(pointer,),
        logging_degraded=True,
        dropped_records=2,
    )

    assert LogPointer.from_dict(pointer.to_dict()) == pointer
    assert LogManifest.from_dict(manifest.to_dict()) == manifest
    assert manifest.to_dict()["schema_version"] == LOG_MANIFEST_SCHEMA_VERSION


def test_unavailable_pointer_requires_reason_and_cannot_claim_ranges() -> None:
    with pytest.raises(ValueError, match="unavailable_reason is required"):
        LogPointer(
            source="ray-worker",
            format="text",
            path_or_backend="ray-session",
            availability=LogAvailability.UNAVAILABLE,
        )

    with pytest.raises(ValueError, match="must not claim observed ranges"):
        LogPointer(
            source="ray-worker",
            format="text",
            path_or_backend="ray-session",
            availability=LogAvailability.UNAVAILABLE,
            unavailable_reason="worker directory was removed",
            byte_start=0,
            byte_end=1,
        )


def test_log_pointer_requires_complete_ordered_ranges() -> None:
    payload = _pointer().to_dict()
    payload["sequence_end"] = None
    with pytest.raises(ValueError, match="both present or both null"):
        LogPointer.from_dict(payload)

    payload = _pointer().to_dict()
    payload["byte_end"] = 0
    payload["byte_start"] = 1
    with pytest.raises(ValueError, match="byte_start must not exceed"):
        LogPointer.from_dict(payload)


def test_log_manifest_health_matches_dropped_count() -> None:
    with pytest.raises(ValueError, match="must match dropped_records"):
        LogManifest(
            run_id="run-1",
            generated_at="2026-09-09T10:02:00.000Z",
            sources=(),
            logging_degraded=False,
            dropped_records=1,
        )


def test_log_contracts_reject_unknown_fields() -> None:
    payload = _pointer().to_dict()
    payload["unexpected"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        LogPointer.from_dict(payload)
