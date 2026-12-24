from __future__ import annotations

import pytest

from recipe.common.observability.evidence.config import EvidenceConfig


def test_evidence_config_is_enabled_by_default_and_can_be_disabled() -> None:
    assert EvidenceConfig.from_environment({}).enabled is True
    assert EvidenceConfig.from_environment({"EC_EVIDENCE_ENABLED": "off"}).enabled is False


def test_evidence_config_accepts_sampling_override_and_rejects_retired_limits() -> None:
    config = EvidenceConfig.from_environment({"EC_EVIDENCE_SAMPLE_SECONDS": "5"})
    assert config.sample_interval_seconds == 5
    for name in (
        "POST_WINDOW_SECONDS",
        "RING_SLOTS",
        "SLOT_BYTES",
        "MAX_INCIDENTS",
        "EPISODE_SAMPLES",
        "MAX_BYTES",
    ):
        with pytest.raises(ValueError, match="retired"):
            EvidenceConfig.from_environment({"EC_EVIDENCE_" + name: "4"})


def test_evidence_config_rejects_invalid_boolean_and_internal_limit() -> None:
    with pytest.raises(ValueError, match="must be a boolean"):
        EvidenceConfig.from_environment({"EC_EVIDENCE_ENABLED": "sometimes"})
    with pytest.raises(ValueError, match="ring_slots"):
        EvidenceConfig(ring_slots=121)
