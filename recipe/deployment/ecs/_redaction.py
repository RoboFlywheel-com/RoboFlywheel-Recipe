"""Shared secret detection and evidence redaction for ECS deployment commands."""

from __future__ import annotations

import re

_SECRET_KEY_PATTERN = (
    r"(?:api[-_]?key|access[-_]?key(?:[-_]?(?:id|secret))?|password|"
    r"registry[-_]?password|secret(?:[-_]?access[-_]?key)?|session[-_]?token|token)"
)
_SECRET_ARGUMENT = re.compile(
    rf"(?i)(?:^|[^A-Za-z0-9])[A-Za-z0-9_-]*{_SECRET_KEY_PATTERN}(?:$|[=:])"
)
_SECRET_ASSIGNMENT = re.compile(
    rf"(?i)(?P<prefix>^|[^A-Za-z0-9])"
    rf"(?P<key>[A-Za-z0-9_-]*{_SECRET_KEY_PATTERN})\s*[:=]\s*"
    r"(?P<value>[^\s,;]+)"
)
_URL_CREDENTIALS = re.compile(r"(://[^\s:/@]+:)[^\s/@]+(@)")
_SAFE_ARGUMENT_LITERALS = frozenset({"access-key"})
_TRACEBACK_MARKERS = ("Full traceback:", "Traceback (most recent call last):")
_TRUNCATION_MARKER = " ...<truncated>... "


def contains_secret_argument(argument: str) -> bool:
    """Return whether an argument appears to carry inline credential material."""

    if argument in _SAFE_ARGUMENT_LITERALS:
        return False
    return _SECRET_ARGUMENT.search(argument) is not None


def sanitize_output(value: str, *, max_length: int = 1000) -> str:
    """Collapse and redact command output before persisting it as evidence."""

    compact = " ".join(value.replace("\x00", "").split())
    compact = _SECRET_ASSIGNMENT.sub(
        lambda match: f"{match.group('prefix')}{match.group('key')}=<redacted>", compact
    )
    compact = _URL_CREDENTIALS.sub(r"\1<redacted>\2", compact)
    if len(compact) <= max_length:
        return compact
    if max_length <= 0:
        return ""
    if max_length <= len(_TRUNCATION_MARKER):
        return compact[-max_length:]

    traceback_offset = _first_marker_offset(compact, _TRACEBACK_MARKERS)
    if traceback_offset is not None:
        return _truncate_around_failure(compact, traceback_offset, max_length=max_length)
    return _truncate_ends(compact, max_length=max_length)


def _first_marker_offset(value: str, markers: tuple[str, ...]) -> int | None:
    offsets = [offset for marker in markers if (offset := value.find(marker)) >= 0]
    return min(offsets) if offsets else None


def _truncate_around_failure(value: str, failure_offset: int, *, max_length: int) -> str:
    retained_length = max_length - (2 * len(_TRUNCATION_MARKER))
    if retained_length <= 0:
        return value[-max_length:]

    head_length = min(180, retained_length // 4)
    tail_length = min(300, retained_length // 3)
    failure_length = retained_length - head_length - tail_length
    failure_end = min(len(value), failure_offset + len("Full traceback:"))
    failure_start = max(head_length, failure_end - failure_length)
    return (
        value[:head_length]
        + _TRUNCATION_MARKER
        + value[failure_start:failure_end]
        + _TRUNCATION_MARKER
        + value[-tail_length:]
    )


def _truncate_ends(value: str, *, max_length: int) -> str:
    retained_length = max_length - len(_TRUNCATION_MARKER)
    head_length = min(300, retained_length // 3)
    tail_length = retained_length - head_length
    return value[:head_length] + _TRUNCATION_MARKER + value[-tail_length:]
