from __future__ import annotations

import pytest

from recipe.common.observability.common.redaction import sanitize_text


def test_sanitize_text_redacts_common_secret_shapes_and_control_sequences() -> None:
    raw = (
        "\x1b[31mAuthorization: Bearer abc Cookie=session-secret\n"
        "https://user:password@example.test/data?X-Amz-Signature=signed-value "
        "access_key_id=fixture-key-id"
    )

    sanitized = sanitize_text(raw, limit=1000)

    for secret in ("abc", "session-secret", "password", "signed-value", "fixture-key-id"):
        assert secret not in sanitized
    assert "\x1b" not in sanitized
    assert "\n" not in sanitized
    assert sanitized.count("<redacted>") >= 5


@pytest.mark.parametrize("prefix", ["AKIA", "ASIA"])
def test_sanitize_text_redacts_unlabelled_cloud_key_ids(prefix: str) -> None:
    key_id = prefix + "0" * 16
    assert sanitize_text(f"received {key_id}", limit=100) == "received <redacted>"


def test_sanitize_text_reports_original_size_when_truncated() -> None:
    sanitized = sanitize_text("x" * 100, limit=50)

    assert len(sanitized) == 50
    assert sanitized.endswith("[truncated original_chars=100]")


def test_sanitize_text_can_keep_tail_when_truncated() -> None:
    sanitized = sanitize_text("progress-spam " * 100 + "REAL_ERROR_TAIL", limit=60, keep="tail")

    assert len(sanitized) == 60
    assert sanitized.startswith("...[truncated original_chars=")
    assert sanitized.endswith("REAL_ERROR_TAIL")


def test_sanitize_text_keep_tail_without_truncation_returns_input() -> None:
    assert sanitize_text("short value", limit=60, keep="tail") == "short value"


def test_sanitize_text_rejects_unknown_keep_policy() -> None:
    with pytest.raises(ValueError, match="keep must be one of"):
        sanitize_text("value", limit=10, keep="middle")


@pytest.mark.parametrize("limit", [0, -1])
def test_sanitize_text_rejects_non_positive_limit(limit: int) -> None:
    with pytest.raises(ValueError, match="limit must be positive"):
        sanitize_text("value", limit=limit)


def test_sanitize_text_can_preserve_normalized_traceback_lines() -> None:
    sanitized = sanitize_text("line 1\r\nline 2\tvalue", limit=100, preserve_line_breaks=True)

    assert sanitized == "line 1\nline 2 value"
