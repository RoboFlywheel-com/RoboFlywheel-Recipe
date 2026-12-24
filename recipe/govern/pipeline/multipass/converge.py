"""Streaming Driver-side Converge contracts over committed input providers."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast, runtime_checkable

from recipe.common.core.errors import ContractError, DataInvariantError
from recipe.govern.pipeline.multipass._diagnostics import (
    collect_field_mismatches,
    format_field_mismatches,
)
from recipe.govern.pipeline.multipass.converge_execution import (
    ConvergeExecutionContext,
    ConvergeExecutionMode,
    ConvergeWorkerExecutor,
    converge_execution_mode,
    validate_converge_execution,
)
from recipe.govern.pipeline.multipass.models import (
    DecisionRecord,
    DecisionsManifest,
    canonical_json_bytes,
    digest_json,
)
from recipe.govern.pipeline.multipass.provider import (
    ConvergeInputProvider,
    ProviderKind,
    ProviderManifest,
    validate_provider_identity,
)
from recipe.govern.pipeline.multipass.storage import CommittedControlStore

CONVERGE_OPERATION_IDENTITY_SCHEMA_VERSION = "1"
CONVERGE_COMPLETION_SCHEMA_VERSION = "1"
_CONVERGE_COMPLETION_FILENAME = "segment-completion.json"


@dataclass(frozen=True, slots=True)
class ConvergeContract:
    """One operation's exact input schema and bounded working-set declaration.

    ``max_working_set_bytes`` is a declaration used by planning and diagnostics. The
    generic Runtime deliberately does not estimate arbitrary Python object memory, so
    operation implementations remain responsible for honoring this bound.
    """

    provider_kind: ProviderKind
    payload_schema_name: str
    payload_schema_version: str
    partitioning: str
    max_working_set_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.provider_kind, ProviderKind):
            raise TypeError("provider_kind must be a ProviderKind")
        for name in (
            "payload_schema_name",
            "payload_schema_version",
            "partitioning",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if (
            not isinstance(self.max_working_set_bytes, int)
            or isinstance(self.max_working_set_bytes, bool)
            or self.max_working_set_bytes <= 0
        ):
            raise ValueError("max_working_set_bytes must be a positive integer")

    def to_dict(self) -> dict[str, object]:
        return {
            "max_working_set_bytes": self.max_working_set_bytes,
            "partitioning": self.partitioning,
            "payload_schema_name": self.payload_schema_name,
            "payload_schema_version": self.payload_schema_version,
            "provider_kind": self.provider_kind.value,
        }

    @property
    def fingerprint(self) -> str:
        return digest_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class ConvergeOperationIdentity:
    """Stable implementation/options identity supplied by the compiled segment."""

    implementation: str
    options: Mapping[str, object]
    schema_version: str = CONVERGE_OPERATION_IDENTITY_SCHEMA_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        _require_string(self.implementation, "implementation")
        if self.schema_version != CONVERGE_OPERATION_IDENTITY_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported Converge operation identity schema_version {self.schema_version!r}"
            )
        if not isinstance(self.options, Mapping) or any(
            not isinstance(key, str) or not key.strip() for key in self.options
        ):
            raise ValueError("options must be a mapping with non-empty string keys")
        try:
            normalized = json.loads(canonical_json_bytes(dict(self.options)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"options must contain finite JSON values: {error}") from error
        if not isinstance(normalized, dict):  # pragma: no cover - canonical input is a mapping
            raise ValueError("options must serialize to a JSON object")
        object.__setattr__(self, "options", cast(dict[str, object], normalized))
        expected = self.compute_fingerprint()
        if self.fingerprint and self.fingerprint != expected:
            raise ValueError(
                "Converge operation fingerprint does not match identity contents: "
                f"stored_fingerprint={self.fingerprint!r}, "
                f"computed_fingerprint={expected!r}"
            )
        object.__setattr__(self, "fingerprint", expected)

    def payload(self) -> dict[str, object]:
        return {
            "implementation": self.implementation,
            "options": dict(self.options),
            "schema_version": self.schema_version,
        }

    def compute_fingerprint(self) -> str:
        return digest_json(self.payload())

    def to_dict(self) -> dict[str, object]:
        return {**self.payload(), "fingerprint": self.fingerprint}


@dataclass(frozen=True, slots=True)
class ConvergeSegmentCompletion:
    """Completion-last identity binding for one safely resumable Converge segment."""

    run_id: str
    segment: str
    source_fingerprint: str
    dataset_catalog_digest: str
    episode_index_manifest_digest: str
    provider_manifest_digest: str
    operation_fingerprint: str
    contract_fingerprint: str
    decisions_manifest_digest: str
    status: str = "committed"
    schema_version: str = CONVERGE_COMPLETION_SCHEMA_VERSION
    completion_digest: str = ""

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "segment",
            "source_fingerprint",
            "dataset_catalog_digest",
            "episode_index_manifest_digest",
            "provider_manifest_digest",
            "operation_fingerprint",
            "contract_fingerprint",
            "decisions_manifest_digest",
        ):
            _require_string(cast(str, getattr(self, name)), name)
        if self.status != "committed":
            raise ValueError("Converge completion status must be 'committed'")
        if self.schema_version != CONVERGE_COMPLETION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported Converge completion schema_version {self.schema_version!r}"
            )
        expected = self.compute_digest()
        if self.completion_digest and self.completion_digest != expected:
            raise ValueError(
                "Converge completion_digest does not match completion contents: "
                f"stored_completion_digest={self.completion_digest!r}, "
                f"computed_completion_digest={expected!r}"
            )
        object.__setattr__(self, "completion_digest", expected)

    def payload(self) -> dict[str, object]:
        return {
            "contract_fingerprint": self.contract_fingerprint,
            "dataset_catalog_digest": self.dataset_catalog_digest,
            "decisions_manifest_digest": self.decisions_manifest_digest,
            "episode_index_manifest_digest": self.episode_index_manifest_digest,
            "operation_fingerprint": self.operation_fingerprint,
            "provider_manifest_digest": self.provider_manifest_digest,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "segment": self.segment,
            "source_fingerprint": self.source_fingerprint,
            "status": self.status,
        }

    def compute_digest(self) -> str:
        return digest_json(self.payload())

    def to_dict(self) -> dict[str, object]:
        return {**self.payload(), "completion_digest": self.completion_digest}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ConvergeSegmentCompletion:
        expected = {
            "completion_digest",
            "contract_fingerprint",
            "dataset_catalog_digest",
            "decisions_manifest_digest",
            "episode_index_manifest_digest",
            "operation_fingerprint",
            "provider_manifest_digest",
            "run_id",
            "schema_version",
            "segment",
            "source_fingerprint",
            "status",
        }
        if set(raw) != expected:
            missing = sorted(expected - set(raw))
            unknown = sorted(set(raw) - expected)
            details: list[str] = []
            if missing:
                details.append(f"missing fields: {', '.join(missing)}")
            if unknown:
                details.append(f"unknown fields: {', '.join(unknown)}")
            raise ValueError(f"invalid Converge completion: {'; '.join(details)}")
        try:
            return cls(
                run_id=cast(str, raw["run_id"]),
                segment=cast(str, raw["segment"]),
                source_fingerprint=cast(str, raw["source_fingerprint"]),
                dataset_catalog_digest=cast(str, raw["dataset_catalog_digest"]),
                episode_index_manifest_digest=cast(str, raw["episode_index_manifest_digest"]),
                provider_manifest_digest=cast(str, raw["provider_manifest_digest"]),
                operation_fingerprint=cast(str, raw["operation_fingerprint"]),
                contract_fingerprint=cast(str, raw["contract_fingerprint"]),
                decisions_manifest_digest=cast(str, raw["decisions_manifest_digest"]),
                status=cast(str, raw["status"]),
                schema_version=cast(str, raw["schema_version"]),
                completion_digest=cast(str, raw["completion_digest"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid Converge completion: {error}") from error


@runtime_checkable
class ConvergeOp(Protocol):
    """Backend-independent operation that streams decisions from a verified Provider."""

    @property
    def contract(self) -> ConvergeContract:
        """Return the exact Provider schema and working-set contract."""

    def converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
        """Return canonical decisions without materializing all Provider records."""


@dataclass(frozen=True, slots=True)
class ConvergeRunResult:
    """Committed output of one Driver-side Converge segment."""

    provider_manifest: ProviderManifest
    decisions_manifest: DecisionsManifest
    contract: ConvergeContract
    operation_identity: ConvergeOperationIdentity
    completion: ConvergeSegmentCompletion
    resumed: bool


class ConvergeRuntime:
    """Validate one Provider and stream one ConvergeOp into committed decisions."""

    def run(
        self,
        *,
        run_id: str,
        provider_segment: str,
        segment: str,
        provider_run_id: str | None = None,
        source_fingerprint: str,
        dataset_catalog_digest: str,
        episode_index_manifest_digest: str,
        provider: ConvergeInputProvider,
        operation: ConvergeOp,
        operation_identity: ConvergeOperationIdentity,
        output_store: CommittedControlStore,
        shard_size: int = 10_000,
        worker_executor: ConvergeWorkerExecutor | None = None,
        execution_context: ConvergeExecutionContext | None = None,
        episode_progress: Callable[[int, bool], None] | None = None,
    ) -> ConvergeRunResult:
        """Execute or safely resume one completion-last Converge segment."""

        for name, value in (
            ("run_id", run_id),
            ("provider_segment", provider_segment),
            ("segment", segment),
            ("source_fingerprint", source_fingerprint),
            ("dataset_catalog_digest", dataset_catalog_digest),
            ("episode_index_manifest_digest", episode_index_manifest_digest),
        ):
            _require_string(value, name)
        if not isinstance(provider, ConvergeInputProvider):
            raise ContractError("provider must implement ConvergeInputProvider")
        if not isinstance(operation, ConvergeOp):
            raise ContractError("operation must implement ConvergeOp")
        validate_converge_execution(operation, worker_executor)
        worker_mode = converge_execution_mode(operation) is ConvergeExecutionMode.DATASET_WORKER
        if worker_mode and (
            execution_context is None
            or execution_context.run_id != run_id
            or execution_context.segment != segment
        ):
            raise ContractError("Dataset Worker Converge requires matching execution context")
        if not isinstance(operation_identity, ConvergeOperationIdentity):
            raise ContractError("operation_identity must be a ConvergeOperationIdentity")
        contract = operation.contract
        if not isinstance(contract, ConvergeContract):
            raise ContractError("ConvergeOp.contract must be a ConvergeContract")

        manifest = validate_provider_identity(
            provider,
            source_fingerprint=source_fingerprint,
            dataset_catalog_digest=dataset_catalog_digest,
            episode_index_manifest_digest=episode_index_manifest_digest,
        )
        _validate_provider_binding(
            manifest,
            provider_run_id=run_id if provider_run_id is None else provider_run_id,
            provider_segment=provider_segment,
            contract=contract,
        )
        expected_count = manifest.coverage.expected_episode_count
        expected = _completion_identity(
            run_id=run_id,
            segment=segment,
            source_fingerprint=source_fingerprint,
            dataset_catalog_digest=dataset_catalog_digest,
            episode_index_manifest_digest=episode_index_manifest_digest,
            provider_manifest_digest=manifest.manifest_digest,
            operation_fingerprint=operation_identity.fingerprint,
            contract_fingerprint=contract.fingerprint,
        )
        completion_store = _ConvergeCompletionStore(output_store.root)
        if completion_store.exists:
            completion = completion_store.load()
            _validate_completion_identity(completion, expected=expected, path=completion_store.path)
            decisions = output_store.load_decisions_manifest(validate_shards=True)
            _validate_completion_output(completion, decisions=decisions, path=completion_store.path)
            if episode_progress is not None:
                episode_progress(expected_count, True)
            return ConvergeRunResult(
                provider_manifest=manifest,
                decisions_manifest=decisions,
                contract=contract,
                operation_identity=operation_identity,
                completion=completion,
                resumed=True,
            )

        if worker_mode:
            assert worker_executor is not None and execution_context is not None
            records = worker_executor.execute(operation, provider, execution_context)
        else:
            records = operation.converge(provider)
        if not isinstance(records, Iterable):
            raise ContractError("ConvergeOp.converge() must return an iterable of DecisionRecord")

        reported = 0

        def observe_shard(new_positions: int) -> None:
            # Shards show live work, but are not resumable until the Dataset manifest seals.
            nonlocal reported
            assert episode_progress is not None
            advance = min(new_positions, expected_count - reported)
            if advance:
                episode_progress(advance, False)
                reported += advance

        component = getattr(operation, "operation", operation)
        attribute_types = getattr(component, "decision_attribute_types", None)
        decisions = output_store.commit_decisions(
            decision_attribute_types=None if attribute_types is None else attribute_types(),
            run_id=run_id,
            segment=segment,
            dataset_catalog_digest=dataset_catalog_digest,
            episode_index_manifest_digest=episode_index_manifest_digest,
            records=_iter_decisions(records, operation=operation),
            shard_size=shard_size,
            shard_written=None if episode_progress is None else observe_shard,
        )
        completion = completion_store.commit(
            ConvergeSegmentCompletion(
                **expected,
                decisions_manifest_digest=decisions.manifest_digest,
            )
        )
        if episode_progress is not None and expected_count > reported:
            # A sealed segment has no more Converge work for this Dataset. Missing
            # decisions are reconciled by Pass 2; they are not claimed as successes.
            episode_progress(expected_count - reported, False)
        return ConvergeRunResult(
            provider_manifest=manifest,
            decisions_manifest=decisions,
            contract=contract,
            operation_identity=operation_identity,
            completion=completion,
            resumed=False,
        )


def _completion_identity(
    *,
    run_id: str,
    segment: str,
    source_fingerprint: str,
    dataset_catalog_digest: str,
    episode_index_manifest_digest: str,
    provider_manifest_digest: str,
    operation_fingerprint: str,
    contract_fingerprint: str,
) -> dict[str, str]:
    return {
        "run_id": run_id,
        "segment": segment,
        "source_fingerprint": source_fingerprint,
        "dataset_catalog_digest": dataset_catalog_digest,
        "episode_index_manifest_digest": episode_index_manifest_digest,
        "provider_manifest_digest": provider_manifest_digest,
        "operation_fingerprint": operation_fingerprint,
        "contract_fingerprint": contract_fingerprint,
    }


def _validate_completion_identity(
    completion: ConvergeSegmentCompletion,
    *,
    expected: Mapping[str, str],
    path: Path,
) -> None:
    persisted = {name: getattr(completion, name) for name in expected}
    mismatches = collect_field_mismatches(persisted, expected)
    if mismatches:
        raise DataInvariantError(
            "Converge segment completion cannot be resumed because immutable "
            f"input/operation identity differs; completion_path={path}; "
            + format_field_mismatches(
                mismatches,
                persisted_label="completion",
                current_label="current_run",
            )
            + ". Recovery: restore the original Provider and operation, or use a new run_id "
            "and empty output directory. Existing artifacts were not modified."
        )


def _validate_completion_output(
    completion: ConvergeSegmentCompletion,
    *,
    decisions: DecisionsManifest,
    path: Path,
) -> None:
    fields = (
        "run_id",
        "segment",
        "dataset_catalog_digest",
        "episode_index_manifest_digest",
    )
    persisted = {name: getattr(completion, name) for name in fields}
    current = {name: getattr(decisions, name) for name in fields}
    persisted["decisions_manifest_digest"] = completion.decisions_manifest_digest
    current["decisions_manifest_digest"] = decisions.manifest_digest
    mismatches = collect_field_mismatches(persisted, current)
    if mismatches:
        raise DataInvariantError(
            "Converge segment completion does not describe the committed decisions; "
            f"completion_path={path}; "
            + format_field_mismatches(
                mismatches,
                persisted_label="completion",
                current_label="decisions_manifest",
            )
            + ". Recovery: restore the matching completion/decisions set; do not resume "
            "from this mixed state."
        )


class _ConvergeCompletionStore:
    def __init__(self, root: Path) -> None:
        self.path = root / _CONVERGE_COMPLETION_FILENAME

    @property
    def exists(self) -> bool:
        return self.path.exists()

    def load(self) -> ConvergeSegmentCompletion:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("completion must be a JSON object")
            return ConvergeSegmentCompletion.from_dict(cast(Mapping[str, object], raw))
        except FileNotFoundError as error:
            raise DataInvariantError("Converge segment completion does not exist") from error
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            raise DataInvariantError(
                f"failed to load Converge segment completion {self.path}: {error}"
            ) from error

    def commit(self, completion: ConvergeSegmentCompletion) -> ConvergeSegmentCompletion:
        if self.path.exists():
            existing = self.load()
            if existing == completion:
                return existing
            raise DataInvariantError(
                "Converge segment completion already exists with different contents: "
                f"path={self.path}, existing_completion_digest={existing.completion_digest!r}, "
                f"requested_completion_digest={completion.completion_digest!r}. Use the "
                "original segment identity or a new output directory."
            )
        payload = canonical_json_bytes(completion.to_dict()) + b"\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary_path, self.path)
            except FileExistsError as collision:
                existing = self.load()
                if existing != completion:
                    raise DataInvariantError(
                        "concurrent Converge completion conflicts with the current segment "
                        f"identity: path={self.path}, "
                        f"existing_completion_digest={existing.completion_digest!r}, "
                        f"requested_completion_digest={completion.completion_digest!r}"
                    ) from collision
                return existing
            return completion
        except OSError as error:
            raise DataInvariantError(
                f"failed to commit Converge segment completion {self.path}: {error}"
            ) from error
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def _validate_provider_binding(
    manifest: ProviderManifest,
    *,
    provider_run_id: str,
    provider_segment: str,
    contract: ConvergeContract,
) -> None:
    persisted = {
        "run_id": manifest.run_id,
        "provider_segment": manifest.segment,
        "provider_kind": manifest.provider_kind.value,
        "payload_schema_name": manifest.payload_schema_name,
        "payload_schema_version": manifest.payload_schema_version,
    }
    current = {
        "run_id": provider_run_id,
        "provider_segment": provider_segment,
        "provider_kind": contract.provider_kind.value,
        "payload_schema_name": contract.payload_schema_name,
        "payload_schema_version": contract.payload_schema_version,
    }
    mismatches = collect_field_mismatches(persisted, current)
    if mismatches:
        raise DataInvariantError(
            "Converge input Provider does not satisfy the requested run/contract binding: "
            + format_field_mismatches(
                mismatches,
                persisted_label="provider_manifest",
                current_label="requested_contract",
            )
            + ". Use a Provider produced for the requested run and Converge contract."
        )


def _iter_decisions(
    records: Iterable[DecisionRecord], *, operation: object | None = None
) -> Iterator[DecisionRecord]:
    for position, record in enumerate(records):
        if not isinstance(record, DecisionRecord):
            raise ContractError(
                "ConvergeOp emitted a non-DecisionRecord value: "
                f"position={position}, type={type(record).__name__}"
            )
        if not record.outputs.is_empty:
            component = getattr(operation, "operation", operation)
            selected = getattr(component, "_selected_governance_outputs", None)
            declared = getattr(component, "GOVERNANCE_OUTPUTS", None)
            if selected is None:
                selected = frozenset(
                    (kind, output.key)
                    for kind in ("scores", "attributes")
                    for output in (() if declared is None else getattr(declared, kind))
                )
            actual = {("scores", key) for key, _ in record.outputs.scores} | {
                ("attributes", key) for key, _ in record.outputs.attributes
            }
            if not actual.issubset(selected):
                raise ContractError("Converge emitted an undeclared or unselected output")
        yield record


def _require_string(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
