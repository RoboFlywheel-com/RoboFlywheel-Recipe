from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import cast

import pytest
from tests.stage_fixtures.example_converge import ExampleNoopConverge

from recipe.common.core import ContractError, DataInvariantError
from recipe.govern.pipeline.multipass import (
    CommittedControlStore,
    ConvergeContract,
    ConvergeInputProvider,
    ConvergeOp,
    ConvergeOperationIdentity,
    ConvergeRunResult,
    ConvergeRuntime,
    DecisionOutcome,
    DecisionRecord,
    InlineEvidenceProvider,
    InlineEvidenceRecord,
    InlineEvidenceStore,
    ProviderCoverage,
    ProviderKind,
)


def _records(*, scores: tuple[float, ...] = (0.9, 0.2, 0.8)) -> tuple[InlineEvidenceRecord, ...]:
    return tuple(
        InlineEvidenceRecord(
            dataset_id="dataset-1",
            source_order=index,
            episode_uid=f"episode-{index}",
            evidence={"score": score},
        )
        for index, score in enumerate(scores)
    )


def _provider(
    tmp_path: Path,
    *,
    root_name: str = "provider",
    scores: tuple[float, ...] = (0.9, 0.2, 0.8),
    payload_schema_name: str = "quality-score",
) -> InlineEvidenceProvider:
    store = InlineEvidenceStore(tmp_path / root_name)
    attempt = store.stage_attempt(
        run_id="run-1",
        segment="pass1",
        logical_shard_id="part-00000000",
        attempt_id="attempt-a",
        records=_records(scores=scores),
    )
    store.commit(
        run_id="run-1",
        segment="pass1",
        source_fingerprint="source-fingerprint",
        dataset_catalog_digest="catalog-digest",
        episode_index_manifest_digest="index-digest",
        payload_schema_name=payload_schema_name,
        payload_schema_version="1",
        coverage=ProviderCoverage(
            expected_episode_count=3,
            covered_episode_count=3,
            missing_episode_count=0,
        ),
        attempts=(attempt,),
    )
    return InlineEvidenceProvider(store)


class _ThresholdConverge:
    contract = ConvergeContract(
        provider_kind=ProviderKind.INLINE_EVIDENCE,
        payload_schema_name="quality-score",
        payload_schema_version="1",
        partitioning="provider_shard",
        max_working_set_bytes=1024,
    )

    def __init__(self, *, output_store: CommittedControlStore | None = None) -> None:
        self.output_store = output_store
        self.called = False
        self.saw_incremental_shard = False

    def converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
        self.called = True
        emitted = 0
        for shard in provider.manifest.shards:
            for raw in provider.iter_records(shard):
                if emitted == 2 and self.output_store is not None:
                    self.saw_incremental_shard = (
                        self.output_store.root / "shards" / "part-00000000.jsonl"
                    ).is_file()
                score = raw["evidence"]["score"]  # type: ignore[index]
                yield DecisionRecord(
                    dataset_id=str(raw["dataset_id"]),
                    source_order=cast(int, raw["source_order"]),
                    episode_uid=str(raw["episode_uid"]),
                    decision=(
                        DecisionOutcome.KEEP if float(score) >= 0.5 else DecisionOutcome.DROP
                    ),
                    reason_code="threshold",
                )
                emitted += 1


class _InvalidOutputConverge:
    contract = _ThresholdConverge.contract

    def converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
        del provider
        yield "invalid"  # type: ignore[misc]


class _FailingConverge:
    contract = _ThresholdConverge.contract

    def converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
        raw = next(provider.iter_records(provider.manifest.shards[0]))
        decision = DecisionRecord(
            dataset_id=str(raw["dataset_id"]),
            source_order=cast(int, raw["source_order"]),
            episode_uid=str(raw["episode_uid"]),
            decision=DecisionOutcome.KEEP,
            reason_code="before_failure",
        )
        yield decision
        yield decision
        raise RuntimeError("converge failed")


def _run(
    tmp_path: Path,
    *,
    operation: ConvergeOp,
    provider: InlineEvidenceProvider | None = None,
    source_fingerprint: str = "source-fingerprint",
    operation_identity: ConvergeOperationIdentity | None = None,
    output_store: CommittedControlStore | None = None,
    shard_size: int = 1,
    episode_progress: Callable[[int, bool], None] | None = None,
) -> ConvergeRunResult:
    return ConvergeRuntime().run(
        run_id="run-1",
        provider_segment="pass1",
        segment="cv1",
        source_fingerprint=source_fingerprint,
        dataset_catalog_digest="catalog-digest",
        episode_index_manifest_digest="index-digest",
        provider=provider or _provider(tmp_path),
        operation=operation,
        operation_identity=operation_identity
        or ConvergeOperationIdentity(
            implementation="tests.ThresholdConverge",
            options={"threshold": 0.5},
        ),
        output_store=output_store or CommittedControlStore(tmp_path / "decisions"),
        shard_size=shard_size,
        episode_progress=episode_progress,
    )


def test_converge_runtime_streams_provider_into_committed_decision_shards(tmp_path: Path) -> None:
    output_store = CommittedControlStore(tmp_path / "decisions")
    operation = _ThresholdConverge(output_store=output_store)

    progress = []

    def observe(count: int, restored: bool) -> None:
        assert not output_store.is_committed
        progress.append((count, restored))

    result = _run(
        tmp_path, operation=operation, output_store=output_store, episode_progress=observe
    )

    assert result.provider_manifest.manifest_digest
    assert result.contract == operation.contract
    assert result.resumed is False
    assert result.completion.provider_manifest_digest == result.provider_manifest.manifest_digest
    assert result.completion.operation_fingerprint == result.operation_identity.fingerprint
    assert result.completion.contract_fingerprint == result.contract.fingerprint
    assert result.completion.decisions_manifest_digest == result.decisions_manifest.manifest_digest
    assert (output_store.root / "segment-completion.json").is_file()
    assert result.decisions_manifest.total_count == 3
    assert result.decisions_manifest.keep_count == 2
    assert result.decisions_manifest.drop_count == 1
    assert len(result.decisions_manifest.shards) == 3
    assert operation.saw_incremental_shard is True
    assert progress == [(1, False)] * 3
    assert [
        record.decision for record in output_store.iter_decisions(result.decisions_manifest)
    ] == [
        DecisionOutcome.KEEP,
        DecisionOutcome.DROP,
        DecisionOutcome.KEEP,
    ]


def test_example_noop_commits_all_identities_without_filtering_evidence(tmp_path: Path) -> None:
    provider = _provider(
        tmp_path,
        scores=(-1.0, 0.0, 1.0),
        payload_schema_name=ExampleNoopConverge.contract.payload_schema_name,
    )
    output_store = CommittedControlStore(tmp_path / "decisions")
    result = _run(
        tmp_path,
        operation=ExampleNoopConverge(),
        provider=provider,
        output_store=output_store,
        operation_identity=ConvergeOperationIdentity(
            implementation="recipe.govern.stages.operators.example_converge.ExampleNoopConverge",
            options={},
        ),
        shard_size=2,
    )
    decisions = tuple(output_store.iter_decisions(result.decisions_manifest))
    assert [item.key for item in decisions] == [
        (record.dataset_id, record.source_order, record.episode_uid)
        for record in _records(scores=(-1.0, 0.0, 1.0))
    ]
    assert {item.decision for item in decisions} == {DecisionOutcome.KEEP}
    assert {item.reason_code for item in decisions} == {"example_noop_keep"}
    assert result.decisions_manifest.keep_count == 3
    assert result.decisions_manifest.drop_count == result.decisions_manifest.failed_count == 0


def test_converge_runtime_validates_provider_identity_before_calling_operation(
    tmp_path: Path,
) -> None:
    operation = _ThresholdConverge()
    output_store = CommittedControlStore(tmp_path / "decisions")

    with pytest.raises(DataInvariantError, match="source_fingerprint"):
        _run(
            tmp_path,
            operation=operation,
            source_fingerprint="changed",
            output_store=output_store,
        )

    assert operation.called is False
    assert output_store.is_committed is False
    assert not (output_store.root / "segment-completion.json").exists()


def test_converge_runtime_validates_input_contract_before_reading_payload(tmp_path: Path) -> None:
    operation = _ThresholdConverge()
    operation.contract = ConvergeContract(
        provider_kind=ProviderKind.INLINE_EVIDENCE,
        payload_schema_name="different-schema",
        payload_schema_version="1",
        partitioning="provider_shard",
        max_working_set_bytes=1024,
    )
    output_store = CommittedControlStore(tmp_path / "decisions")

    with pytest.raises(DataInvariantError, match="payload_schema_name"):
        _run(tmp_path, operation=operation, output_store=output_store)

    assert operation.called is False
    assert output_store.is_committed is False
    assert not (output_store.root / "segment-completion.json").exists()


def test_converge_runtime_rejects_invalid_output_without_completion(tmp_path: Path) -> None:
    output_store = CommittedControlStore(tmp_path / "decisions")

    with pytest.raises(ContractError, match="non-DecisionRecord"):
        _run(tmp_path, operation=_InvalidOutputConverge(), output_store=output_store)

    assert output_store.is_committed is False
    assert not (output_store.root / "segment-completion.json").exists()


def test_converge_runtime_does_not_commit_when_operation_fails_mid_stream(tmp_path: Path) -> None:
    output_store = CommittedControlStore(tmp_path / "decisions")

    with pytest.raises(RuntimeError, match="converge failed"):
        _run(tmp_path, operation=_FailingConverge(), output_store=output_store)

    assert output_store.is_committed is False
    assert not (output_store.root / "manifest.json").exists()
    assert not (output_store.root / "segment-completion.json").exists()


def test_converge_runtime_preserves_partial_or_duplicate_decisions_for_pass2_reconciliation(
    tmp_path: Path,
) -> None:
    class PartialConverge:
        contract = _ThresholdConverge.contract

        def converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
            raw = next(provider.iter_records(provider.manifest.shards[0]))
            decision = DecisionRecord(
                dataset_id=str(raw["dataset_id"]),
                source_order=cast(int, raw["source_order"]),
                episode_uid=str(raw["episode_uid"]),
                decision=DecisionOutcome.KEEP,
                reason_code="partial",
            )
            yield decision
            yield decision

    output_store = CommittedControlStore(tmp_path / "decisions")
    progress = []
    result = _run(
        tmp_path,
        operation=PartialConverge(),
        output_store=output_store,
        episode_progress=lambda count, restored: progress.append(
            (count, restored, output_store.is_committed)
        ),
    )

    assert result.provider_manifest.coverage.expected_episode_count == 3
    assert result.decisions_manifest.total_count == 2
    assert result.decisions_manifest.keep_count == 2
    assert progress == [(1, False, False), (2, False, True)]


def test_converge_runtime_resumes_from_matching_completion_without_calling_operation(
    tmp_path: Path,
) -> None:
    provider = _provider(tmp_path)
    output_store = CommittedControlStore(tmp_path / "decisions")
    first = _run(
        tmp_path,
        provider=provider,
        operation=_ThresholdConverge(),
        output_store=output_store,
    )
    resumed_operation = _ThresholdConverge()
    progress = []

    resumed = _run(
        tmp_path,
        provider=provider,
        operation=resumed_operation,
        output_store=output_store,
        episode_progress=lambda count, restored: progress.append((count, restored)),
    )

    assert resumed.resumed is True
    assert resumed_operation.called is False
    assert resumed.completion == first.completion
    assert resumed.decisions_manifest == first.decisions_manifest
    assert progress == [(3, True)]


def test_converge_runtime_rejects_changed_operation_identity_before_resume(
    tmp_path: Path,
) -> None:
    provider = _provider(tmp_path)
    output_store = CommittedControlStore(tmp_path / "decisions")
    _run(
        tmp_path,
        provider=provider,
        operation=_ThresholdConverge(),
        output_store=output_store,
    )
    changed_operation = _ThresholdConverge()

    with pytest.raises(DataInvariantError, match="operation_fingerprint"):
        _run(
            tmp_path,
            provider=provider,
            operation=changed_operation,
            operation_identity=ConvergeOperationIdentity(
                implementation="tests.ThresholdConverge",
                options={"threshold": 0.6},
            ),
            output_store=output_store,
        )

    assert changed_operation.called is False


def test_converge_runtime_rejects_changed_provider_manifest_before_resume(
    tmp_path: Path,
) -> None:
    provider = _provider(tmp_path)
    output_store = CommittedControlStore(tmp_path / "decisions")
    first = _run(
        tmp_path,
        provider=provider,
        operation=_ThresholdConverge(),
        output_store=output_store,
    )
    changed_provider = _provider(
        tmp_path,
        root_name="changed-provider",
        scores=(0.95, 0.25, 0.85),
    )
    operation = _ThresholdConverge()

    with pytest.raises(DataInvariantError, match="provider_manifest_digest") as captured:
        _run(
            tmp_path,
            provider=changed_provider,
            operation=operation,
            output_store=output_store,
        )

    message = str(captured.value)
    assert f"completion={first.provider_manifest.manifest_digest!r}" in message
    assert f"current_run={changed_provider.manifest.manifest_digest!r}" in message
    assert f"completion_path={output_store.root / 'segment-completion.json'}" in message
    assert "use a new run_id and empty output directory" in message
    assert operation.called is False


def test_converge_runtime_validates_decision_shards_before_resuming(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    output_store = CommittedControlStore(tmp_path / "decisions")
    result = _run(
        tmp_path,
        provider=provider,
        operation=_ThresholdConverge(),
        output_store=output_store,
    )
    shard_path = output_store.shard_path(result.decisions_manifest.shards[0])
    shard_path.write_bytes(shard_path.read_bytes().replace(b"threshold", b"threshole"))
    operation = _ThresholdConverge()

    with pytest.raises(DataInvariantError, match="digest mismatch"):
        _run(
            tmp_path,
            provider=provider,
            operation=operation,
            output_store=output_store,
        )

    assert operation.called is False


def test_converge_runtime_reruns_after_decisions_commit_without_segment_completion(
    tmp_path: Path,
) -> None:
    provider = _provider(tmp_path)
    output_store = CommittedControlStore(tmp_path / "decisions")
    operation = _ThresholdConverge()
    output_store.commit_decisions(
        run_id="run-1",
        segment="cv1",
        dataset_catalog_digest="catalog-digest",
        episode_index_manifest_digest="index-digest",
        records=operation.converge(provider),
        shard_size=1,
    )
    rerun_operation = _ThresholdConverge()

    result = _run(
        tmp_path,
        provider=provider,
        operation=rerun_operation,
        output_store=output_store,
    )

    assert rerun_operation.called is True
    assert result.resumed is False
    assert (output_store.root / "segment-completion.json").is_file()


def test_converge_runtime_rejects_tampered_segment_completion(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    output_store = CommittedControlStore(tmp_path / "decisions")
    _run(
        tmp_path,
        provider=provider,
        operation=_ThresholdConverge(),
        output_store=output_store,
    )
    completion_path = output_store.root / "segment-completion.json"
    raw = json.loads(completion_path.read_text(encoding="utf-8"))
    raw["operation_fingerprint"] = "tampered"
    completion_path.write_text(json.dumps(raw), encoding="utf-8")
    operation = _ThresholdConverge()

    with pytest.raises(DataInvariantError, match="completion_digest"):
        _run(
            tmp_path,
            provider=provider,
            operation=operation,
            output_store=output_store,
        )

    assert operation.called is False


def test_converge_contract_requires_a_bounded_working_set() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ConvergeContract(
            provider_kind=ProviderKind.INLINE_EVIDENCE,
            payload_schema_name="quality-score",
            payload_schema_version="1",
            partitioning="provider_shard",
            max_working_set_bytes=0,
        )


def test_converge_operation_identity_is_canonical_and_configuration_sensitive() -> None:
    first = ConvergeOperationIdentity(
        implementation="demo.Threshold",
        options={"threshold": 0.5, "nested": {"mode": "strict"}},
    )
    reordered = ConvergeOperationIdentity(
        implementation="demo.Threshold",
        options={"nested": {"mode": "strict"}, "threshold": 0.5},
    )
    changed = ConvergeOperationIdentity(
        implementation="demo.Threshold",
        options={"threshold": 0.6, "nested": {"mode": "strict"}},
    )

    assert first.fingerprint == reordered.fingerprint
    assert first.fingerprint != changed.fingerprint
