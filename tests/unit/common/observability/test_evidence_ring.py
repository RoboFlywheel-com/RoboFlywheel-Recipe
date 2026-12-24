from __future__ import annotations

import json
from pathlib import Path

from recipe.common.observability.evidence.ring import AtomicEvidenceRing


def _read_record(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8").splitlines()[0])


def test_ring_uses_fixed_atomic_slots_and_recovers_sequence(tmp_path: Path) -> None:
    ring = AtomicEvidenceRing(tmp_path, slots=2, slot_bytes=1024)
    first = ring.write("events", ({"event": "start"},), captured_at="2026-09-09T00:00:00Z")
    second = ring.write("events", ({"event": "stage"},), captured_at="2026-09-09T00:00:01Z")
    third = ring.write("events", ({"event": "finish"},), captured_at="2026-09-09T00:00:02Z")

    assert (first.slot, second.slot, third.slot) == (0, 1, 0)
    assert len(tuple(tmp_path.glob("events-*.jsonl"))) == 2
    assert not tuple(tmp_path.glob("*.tmp"))
    assert _read_record(first.path)["sequence"] == 2
    restarted = AtomicEvidenceRing(tmp_path, slots=2, slot_bytes=1024)
    assert restarted.write("events", ({"event": "next"},)).sequence == 3


def test_ring_redacts_secrets_and_reports_truncation_and_drops(tmp_path: Path) -> None:
    ring = AtomicEvidenceRing(tmp_path, slots=2, slot_bytes=360)
    result = ring.write(
        "resources",
        (
            {"token": "token=top-secret", "detail": "x" * 5000},
            {"payload": "y" * 5000},
        ),
        captured_at="2026-09-09T00:00:00Z",
    )

    payload = result.path.read_text(encoding="utf-8")
    assert "top-secret" not in payload
    assert result.dropped_records >= 1
    assert result.written_records + result.dropped_records == 2


def test_ordered_files_returns_chronological_slots(tmp_path: Path) -> None:
    ring = AtomicEvidenceRing(tmp_path, slots=3, slot_bytes=1024)
    for index in range(5):
        ring.write("resources", ({"rss": index},))

    assert [int(_read_record(path)["sequence"]) for path in ring.ordered_files("resources")] == [
        2,
        3,
        4,
    ]
