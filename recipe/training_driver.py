"""Adapt Training-owned results at the Recipe execution boundary."""

from __future__ import annotations

from dataclasses import dataclass

from recipe.common.storage.verification import ContentVerificationScope
from recipe.execution_result import ModuleExecutionResult
from recipe.mix.mix import MixResult
from recipe.training.driver import TrainingDriver, TrainingResult
from recipe.training.sample_config import TrainingSampleSpec


@dataclass(frozen=True, slots=True)
class TrainingExecutionAdapter:
    driver: TrainingDriver

    def target_identity(self) -> dict[str, object]:
        return self.driver.target_identity()

    def execute(
        self,
        address: str,
        spec: TrainingSampleSpec,
        mix: ModuleExecutionResult,
        *,
        verification: ContentVerificationScope | None = None,
    ) -> ModuleExecutionResult:
        if mix.mix_digest is None or mix.artifact_ref is None:
            raise ValueError("Training requires a committed Mix result")
        result = self.driver.execute(
            address,
            spec,
            MixResult(mix.receipt_digest, mix.reused, mix.artifact_ref, mix.mix_digest),
            verification=verification,
        )
        return ModuleExecutionResult(
            result.receipt_digest,
            result.reused,
            result.artifact_ref,
            training_sample_digest=result.training_sample_digest,
            consumer_delivery=result.consumer_delivery,
            preparation_seconds=result.preparation_seconds,
        )

    def verify(
        self, result: ModuleExecutionResult, *, verification: ContentVerificationScope | None = None
    ) -> None:
        if result.artifact_ref is None or result.training_sample_digest is None:
            raise ValueError("Training result lacks durable receipt")
        self.driver.verify(
            TrainingResult(
                result.receipt_digest,
                result.reused,
                result.artifact_ref,
                result.training_sample_digest,
                result.consumer_delivery,
                result.preparation_seconds,
            ),
            verification=verification,
        )
