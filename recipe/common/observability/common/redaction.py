"""Shared best-effort redaction and bounding for diagnostic text."""

from __future__ import annotations

import re

_SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer\s+)?)[^\s,;]+"),
    re.compile(r"(?i)((?:cookie|set-cookie)\s*[:=]\s*)[^\s,;]+"),
    re.compile(
        r"(?i)((?:token|secret|password|access[_-]?key(?:[_-]?id)?|secret[_-]?key)"
        r"\s*[:=]\s*)[^\s,;]+"
    ),
    re.compile(
        r"(?i)([?&](?:signature|x-oss-signature|x-amz-signature|accesskeyid|credential|token)=)"
        r"[^&\s]+"
    ),
    re.compile(r"(?i)([a-z][a-z0-9+.-]*://[^\s/:@]+:)[^\s/@]+(@)"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
)
_ANSI_ESCAPE_PATTERN = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
_CONTROL_PATTERN = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_LINE_SAFE_CONTROL_PATTERN = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]+")
_TRUNCATION_TEMPLATE = "...[truncated original_chars={original_chars}]"


def sanitize_text(
    value: str,
    *,
    limit: int,
    preserve_line_breaks: bool = False,
    keep: str = "head",
) -> str:
    """Redact and bound text, optionally preserving normalized line breaks.

    ``keep="tail"`` retains the end of over-limit text (where CLI subprocess
    errors live) and moves the truncation marker to the front.
    """

    if not isinstance(value, str):
        raise TypeError("value must be a string")
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise TypeError("limit must be an integer")
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not isinstance(preserve_line_breaks, bool):
        raise TypeError("preserve_line_breaks must be a boolean")
    if keep not in ("head", "tail"):
        raise ValueError("keep must be one of: head, tail")
    sanitized = _ANSI_ESCAPE_PATTERN.sub("", value)
    if preserve_line_breaks:
        sanitized = sanitized.replace("\r\n", "\n").replace("\r", "\n")
        sanitized = _LINE_SAFE_CONTROL_PATTERN.sub(" ", sanitized)
    else:
        sanitized = _CONTROL_PATTERN.sub(" ", sanitized)
    for pattern in _SECRET_PATTERNS:
        replacement = "<redacted>" if pattern.groups == 0 else r"\1<redacted>"
        if pattern.groups == 2:
            replacement = r"\1<redacted>\2"
        sanitized = pattern.sub(replacement, sanitized)
    if len(sanitized) <= limit:
        return sanitized
    suffix = _TRUNCATION_TEMPLATE.format(original_chars=len(sanitized))
    if len(suffix) >= limit:
        return suffix[:limit]
    if keep == "tail":
        return suffix + sanitized[len(sanitized) - (limit - len(suffix)) :]
    return sanitized[: limit - len(suffix)] + suffix
