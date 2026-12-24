"""Small formatting helpers for persisted-state compatibility diagnostics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

FieldMismatch = tuple[str, object, object]


def collect_field_mismatches(
    persisted: Mapping[str, object],
    current: Mapping[str, object],
    *,
    fields: Iterable[str] | None = None,
) -> tuple[FieldMismatch, ...]:
    """Return ordered ``(field, persisted, current)`` differences."""

    selected = tuple(current) if fields is None else tuple(fields)
    return tuple(
        (name, persisted.get(name), current.get(name))
        for name in selected
        if persisted.get(name) != current.get(name)
    )


def format_field_mismatches(
    mismatches: Iterable[FieldMismatch],
    *,
    persisted_label: str,
    current_label: str,
) -> str:
    """Format both sides of every mismatch for an actionable exception message."""

    return "; ".join(
        f"{name}: {persisted_label}={persisted!r}, {current_label}={current!r}"
        for name, persisted, current in mismatches
    )
