"""Result types shared by Execution drivers, persistence and consumers."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass

from recipe.common.core.errors import ConfigurationError
from recipe.common.observability.status.input_data import InputDataSummary
from recipe.common.observability.status.models import RunTimingSnapshot
from recipe.govern.governance.errors import GovernanceSchemaError
from recipe.govern.governance.schema import GovernanceCounts


@dataclass(frozen=True, slots=True)
class ModuleExecutionResult:
    receipt_digest: str
    reused: bool = False
    artifact_ref: Mapping[str, object] | None = None
    mix_digest: str | None = None
    counts: GovernanceCounts | None = None
    timing: RunTimingSnapshot | None = None
    training_sample_digest: str | None = None
    input_data_summary: InputDataSummary | None = None
    consumer_delivery: Mapping[str, str] | None = None
    preparation_seconds: float = 0.0

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ModuleExecutionResult:
        """Decode a persisted result from any supported module."""
        digest = raw.get("receipt_digest")
        reused = raw.get("reused")
        if not isinstance(digest, str) or not digest or not isinstance(reused, bool):
            raise ConfigurationError("Execution module result is invalid")
        artifact_ref = raw.get("artifact_ref")
        mix_digest = raw.get("mix_digest")
        if artifact_ref is not None and not isinstance(artifact_ref, Mapping):
            raise ConfigurationError("Execution Manifest reference is invalid")
        if mix_digest is not None and not isinstance(mix_digest, str):
            raise ConfigurationError("Execution Mix digest is invalid")
        training_sample_digest = raw.get("training_sample_digest")
        if training_sample_digest is not None and not isinstance(training_sample_digest, str):
            raise ConfigurationError("Execution Samples digest is invalid")
        counts_raw = raw.get("counts")
        timing_raw = raw.get("timing")
        input_data_raw = raw.get("input_data")
        consumer = raw.get("consumer_delivery")
        preparation = raw.get("preparation_seconds", 0.0)
        if consumer is not None and (
            not isinstance(consumer, dict)
            or set(consumer) != {"manifest_path", "manifest_digest"}
            or not all(isinstance(value, str) and value for value in consumer.values())
        ):
            raise ConfigurationError("Execution Training consumer delivery is invalid")
        if (
            isinstance(preparation, bool)
            or not isinstance(preparation, (int, float))
            or not 0 <= preparation <= sys.float_info.max
        ):
            raise ConfigurationError("Execution Training preparation duration is invalid")
        if counts_raw is not None and not isinstance(counts_raw, Mapping):
            raise ConfigurationError("Execution Govern counts are invalid")
        if timing_raw is not None and not isinstance(timing_raw, Mapping):
            raise ConfigurationError("Execution Govern timing is invalid")
        if input_data_raw is not None and not isinstance(input_data_raw, Mapping):
            raise ConfigurationError("Execution Govern input data summary is invalid")
        try:
            counts = None if counts_raw is None else GovernanceCounts.from_dict(counts_raw)
            timing = None if timing_raw is None else RunTimingSnapshot.from_dict(timing_raw)
            input_data = (
                None if input_data_raw is None else InputDataSummary.from_dict(input_data_raw)
            )
        except (GovernanceSchemaError, KeyError, TypeError, ValueError) as error:
            raise ConfigurationError("Execution Govern metrics are invalid") from error
        return cls(
            digest,
            reused,
            artifact_ref,
            mix_digest,
            training_sample_digest=training_sample_digest,
            counts=counts,
            timing=timing,
            input_data_summary=input_data,
            consumer_delivery=consumer,
            preparation_seconds=float(preparation),
        )

    def to_dict(self) -> dict[str, object]:
        """Encode the module result using the persisted Execution contract."""
        payload: dict[str, object] = {
            "receipt_digest": self.receipt_digest,
            "reused": self.reused,
        }
        if self.artifact_ref is not None:
            payload["artifact_ref"] = dict(self.artifact_ref)
        if self.mix_digest is not None:
            payload["mix_digest"] = self.mix_digest
        if self.training_sample_digest is not None:
            payload["training_sample_digest"] = self.training_sample_digest
            payload["consumer_delivery"] = self.consumer_delivery
            payload["preparation_seconds"] = self.preparation_seconds
        if self.counts is not None:
            payload["counts"] = self.counts.to_dict()
        if self.timing is not None:
            payload["timing"] = self.timing.to_dict()
        if self.input_data_summary is not None:
            payload["input_data"] = self.input_data_summary.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class RecipeExecutionResult:
    execution_id: str
    status: str
    modules: Mapping[str, str]
    receipts: Mapping[str, str]
    manifests: Mapping[str, Mapping[str, object]] | None = None
    summary: Mapping[str, object] | None = None
    training: Mapping[str, Mapping[str, object]] | None = None
