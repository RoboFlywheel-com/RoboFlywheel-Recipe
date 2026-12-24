"""Adapt Mix-owned results at the Recipe execution boundary."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from recipe.common.core.errors import ConfigurationError
from recipe.execution_result import ModuleExecutionResult
from recipe.mix.mix import MixCompiler, MixResult
from recipe.mix.mix_spec import MixSpec


@dataclass(frozen=True, slots=True)
class MixExecutionAdapter:
    compiler: MixCompiler

    def execute(
        self, address: str, spec: MixSpec, receipt_digests: Mapping[str, str]
    ) -> ModuleExecutionResult:
        result = self.compiler.execute(address, spec, receipt_digests)
        return ModuleExecutionResult(
            result.receipt_digest, result.reused, result.artifact_ref, result.mix_digest
        )

    def verify(self, result: ModuleExecutionResult) -> None:
        if result.mix_digest is None or result.artifact_ref is None:
            raise ConfigurationError("Mix result lacks Manifest identity")
        self.compiler.verify(
            MixResult(result.receipt_digest, result.reused, result.artifact_ref, result.mix_digest)
        )
