"""Identity-preserving Converge example with no business transformation."""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

from recipe.common.core.registry import ComponentKind, component
from recipe.govern.pipeline.multipass import (
    ConvergeContract,
    ConvergeInputProvider,
    DecisionOutcome,
    DecisionRecord,
    ProviderKind,
)
from recipe.govern.pipeline.multipass.inline_sink import (
    INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME,
    INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION,
)


@component(name="example_noop_converge", kind=ComponentKind.CONVERGE_OP)
class ExampleNoopConverge:
    """Keep each eligible Episode without interpreting its business evidence."""

    contract = ConvergeContract(
        provider_kind=ProviderKind.INLINE_EVIDENCE,
        payload_schema_name=INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME,
        payload_schema_version=INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION,
        partitioning="provider_shard",
        max_working_set_bytes=1024 * 1024,
    )

    def converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
        for shard in provider.manifest.shards:
            for record in provider.iter_records(shard):
                yield DecisionRecord(
                    dataset_id=cast(str, record["dataset_id"]),
                    source_order=cast(int, record["source_order"]),
                    episode_uid=cast(str, record["episode_uid"]),
                    decision=DecisionOutcome.KEEP,
                    reason_code="example_noop_keep",
                )
