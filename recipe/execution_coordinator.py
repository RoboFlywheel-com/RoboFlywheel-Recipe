"""Serialized Execution coordination for Govern, Mix and Training modules."""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage.verification import ContentVerificationScope
from recipe.deployment.resume import record_compatible_deployment_resume
from recipe.execution_context import (
    bind_module_inputs,
    module_conflict,
    register_execution,
)
from recipe.execution_context import (
    read_json as _read_json,
)
from recipe.execution_context import (
    write_bytes as _write_bytes,
)
from recipe.execution_context import (
    write_json as _write_json,
)
from recipe.execution_identity import private_run_id, validate_execution_name
from recipe.execution_result import ModuleExecutionResult as ModuleExecutionResult
from recipe.execution_result import RecipeExecutionResult as RecipeExecutionResult
from recipe.govern.governance.schema import GovernanceCounts
from recipe.govern.spec import GovernSpec
from recipe.mix.mix_spec import MixSpec
from recipe.schema import Recipe
from recipe.stage_extensions import ExtensionSet
from recipe.training.sample_config import TrainingSampleSpec


class GovernDriver(Protocol):
    def execute(
        self, module_address: str, recipe: GovernSpec, run_id: str
    ) -> ModuleExecutionResult: ...

    def verify(
        self, result: ModuleExecutionResult, module_address: str
    ) -> ModuleExecutionResult: ...


class MixDriver(Protocol):
    def execute(
        self, address: str, spec: MixSpec, receipt_digests: Mapping[str, str]
    ) -> ModuleExecutionResult: ...

    def verify(self, result: ModuleExecutionResult) -> None: ...


class TrainingSamplesDriverProtocol(Protocol):
    def target_identity(self) -> Mapping[str, object]: ...

    def execute(
        self,
        address: str,
        spec: TrainingSampleSpec,
        mix: ModuleExecutionResult,
        *,
        verification: ContentVerificationScope | None = None,
    ) -> ModuleExecutionResult: ...

    def verify(
        self, result: ModuleExecutionResult, *, verification: ContentVerificationScope | None = None
    ) -> None: ...


class RecipeExecutionCoordinator:
    """Persist bounded module state while a single coordinator holds the Execution lock."""

    def __init__(
        self,
        *,
        recipe: Recipe,
        deployment: Mapping[str, object],
        run_root: Path,
        driver: GovernDriver,
        mix_driver: MixDriver | None = None,
        sample_driver: TrainingSamplesDriverProtocol | None = None,
        extensions: ExtensionSet | None = None,
    ) -> None:
        self.recipe = recipe
        self.deployment = dict(deployment)
        self.run_root = Path(run_root)
        self.driver = driver
        self.mix_driver = mix_driver
        self.sample_driver = sample_driver
        self.extensions = extensions or ExtensionSet()

    def run(
        self,
        *,
        execution_id: str | None = None,
        modules: Sequence[str] | None = None,
    ) -> RecipeExecutionResult:
        if execution_id is None:
            execution_id = uuid.uuid4().hex
        execution_id = validate_execution_name(execution_id, field="execution_id")
        selected = self.recipe.select(modules)
        selected_mixes = self.recipe.select_mixes(modules)
        run_ids = {
            f"govern.{name}": private_run_id(execution_id, name) for name, _ in self.recipe.govern
        }
        targets = tuple((name, leaf, run_ids[f"govern.{name}"]) for name, leaf in selected)
        root = self.run_root / "executions" / execution_id
        root.mkdir(parents=True, exist_ok=True)
        lock_path = root / ".lock"
        with lock_path.open("a+b") as lock, ContentVerificationScope() as verification:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ConfigurationError(
                    f"Execution {execution_id!r} already has an active coordinator"
                ) from error
            return self._run_locked(
                root,
                execution_id,
                targets,
                selected_mixes,
                self.recipe.select_training(modules),
                verification=verification,
            )

    def _run_locked(
        self,
        root: Path,
        execution_id: str,
        targets: tuple[tuple[str, GovernSpec, str], ...],
        mix_targets: tuple[tuple[str, MixSpec], ...],
        sample_targets: tuple[tuple[str, TrainingSampleSpec], ...],
        *,
        verification: ContentVerificationScope,
    ) -> RecipeExecutionResult:
        from recipe.execution_extensions import (
            module_extension_references,
            validate_module_extensions,
        )

        references = module_extension_references(self.recipe, self.extensions)
        validate_module_extensions(root, references)
        self.extensions.persist(root)
        configs = register_execution(
            root,
            self.recipe,
            execution_id,
            stage_extensions=references,
            stage_extension_sources={
                str(item.path): item.sha256 for item in self.extensions.sources
            },
        )
        deployment_path = root / "deployment.yaml"
        if deployment_path.exists():
            record_compatible_deployment_resume(deployment_path, self.deployment)
        else:
            _create_or_verify_yaml(deployment_path, self.deployment)
        statuses: dict[str, str] = {address: "planned" for address in configs}
        receipts: dict[str, str] = {}
        manifests: dict[str, Mapping[str, object]] = {}
        module_elapsed_seconds: dict[str, float] = {}
        status_path = root / "status.json"
        if status_path.exists():
            existing = _read_json(status_path)
            previous = existing.get("modules")
            if not isinstance(previous, dict):
                raise ConfigurationError("Execution status has invalid modules")
            if not set(previous).issubset(statuses) or any(
                value not in {"planned", "running", "executed", "reused", "failed", "blocked"}
                for value in previous.values()
            ):
                raise ConfigurationError("Execution status has invalid module states")
            statuses.update({str(key): str(value) for key, value in previous.items()})
            previous_elapsed = existing.get("module_elapsed_seconds", {})
            if not isinstance(previous_elapsed, dict) or any(
                key not in statuses
                or not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
                for key, value in previous_elapsed.items()
            ):
                raise ConfigurationError("Execution status has invalid module elapsed seconds")
            module_elapsed_seconds = {
                str(key): float(value) for key, value in previous_elapsed.items()
            }

        def persist_status(*, overall: str = "running") -> dict[str, object]:
            summary = _execution_summary(root, statuses, module_elapsed_seconds)
            _write_json(
                status_path,
                _status_payload(statuses, module_elapsed_seconds, overall=overall, summary=summary),
            )
            return summary

        for name, leaf, run_id in targets:
            address = f"govern.{name}"
            result_path = root / "modules" / "govern" / name / "result.json"
            if statuses.get(address) in {"executed", "reused"} or result_path.exists():
                if not result_path.exists():
                    raise ConfigurationError(f"Execution result is missing for {address}")
                result = ModuleExecutionResult.from_dict(_read_json(result_path))
                verified = self.driver.verify(result, address)
                if verified != result:
                    result = verified
                    _write_json(result_path, result.to_dict())
                if statuses[address] not in {"executed", "reused"}:
                    statuses[address] = "reused" if result.reused else "executed"
                receipts[address] = result.receipt_digest
                continue
            statuses[address] = "running"
            persist_status()
            started = time.monotonic()
            try:
                result = self.driver.execute(address, leaf, run_id)
                result = self.driver.verify(result, address)
            except Exception as error:
                statuses[address] = "failed"
                _append_error(root / "errors.jsonl", address, error)
            except BaseException as error:
                statuses[address] = "failed"
                _append_error(root / "errors.jsonl", address, error)
                module_elapsed_seconds[address] = max(0.0, time.monotonic() - started)
                persist_status(overall="failed")
                raise
            else:
                statuses[address] = "reused" if result.reused else "executed"
                receipts[address] = result.receipt_digest
                _write_json(result_path, result.to_dict())
            module_elapsed_seconds[address] = max(0.0, time.monotonic() - started)
            persist_status()
        for name, spec in mix_targets:
            address = f"mix.{name}"
            result_path = root / "modules" / "mix" / name / "result.json"
            if self.mix_driver is None:
                raise ConfigurationError("Mix compiler is missing")
            failed_dependencies = [
                f"govern.{source.use}"
                for source in spec.sources
                if statuses[f"govern.{source.use}"] == "failed"
                and any(item[0] == source.use for item in targets)
            ]
            if failed_dependencies:
                statuses[address] = "blocked"
                persist_status()
                continue
            if statuses.get(address) in {"executed", "reused"} or result_path.exists():
                if not result_path.exists():
                    raise ConfigurationError(f"Execution result is missing for {address}")
                result = ModuleExecutionResult.from_dict(_read_json(result_path))
                self.mix_driver.verify(result)
                dependencies = self._mix_dependencies(spec, targets, receipts, execution_id)
                bind_module_inputs(root, address, dependencies)
                current = self.mix_driver.execute(address, spec, dependencies)
                self.mix_driver.verify(current)
                if (
                    result.receipt_digest != current.receipt_digest
                    or result.mix_digest != current.mix_digest
                    or result.artifact_ref != current.artifact_ref
                ):
                    raise module_conflict(
                        address, ["result receipt/content identity"], binding=True
                    )
            else:
                statuses[address] = "running"
                persist_status()
                started = time.monotonic()
                try:
                    dependencies = self._mix_dependencies(spec, targets, receipts, execution_id)
                    bind_module_inputs(root, address, dependencies)
                    result = self.mix_driver.execute(address, spec, dependencies)
                    self.mix_driver.verify(result)
                except Exception as error:
                    statuses[address] = "failed"
                    _append_error(root / "errors.jsonl", address, error)
                    module_elapsed_seconds[address] = max(0.0, time.monotonic() - started)
                    persist_status()
                    continue
                except BaseException as error:
                    statuses[address] = "failed"
                    _append_error(root / "errors.jsonl", address, error)
                    module_elapsed_seconds[address] = max(0.0, time.monotonic() - started)
                    persist_status(overall="failed")
                    raise
                statuses[address] = "reused" if result.reused else "executed"
                _write_json(result_path, result.to_dict())
                module_elapsed_seconds[address] = max(0.0, time.monotonic() - started)
                persist_status()
            if statuses[address] not in {"executed", "reused"}:
                statuses[address] = "reused" if result.reused else "executed"
            receipts[address] = result.receipt_digest
            if result.artifact_ref is not None:
                manifests[address] = result.artifact_ref
        training: dict[str, Mapping[str, object]] = {}
        for name, sample_spec in sample_targets:
            address = f"training.{name}"
            result_path = root / "modules" / "training" / name / "result.json"
            previous_status = statuses[address]
            dependency = f"mix.{sample_spec.use}"
            if statuses[dependency] in {"failed", "blocked"}:
                statuses[address] = "blocked"
                persist_status()
                continue
            statuses[address] = "running"
            persist_status()
            started = time.monotonic()
            try:
                if self.sample_driver is None or self.mix_driver is None:
                    raise ConfigurationError("Samples driver or Mix compiler is missing")
                if previous_status in {"executed", "reused"} and not result_path.exists():
                    raise ConfigurationError(
                        f"Execution result is missing for {address}; restore the committed "
                        "result reference before retrying"
                    )
                previous_result = None
                if result_path.exists():
                    previous_result = ModuleExecutionResult.from_dict(_read_json(result_path))
                    self.sample_driver.verify(previous_result, verification=verification)
                mix_path = root / "modules" / "mix" / sample_spec.use / "result.json"
                if not mix_path.is_file():
                    raise ConfigurationError(
                        f"Training {address} requires a Mix Receipt in this Execution: "
                        f"{dependency}; "
                        "check execution_id/run_root or explicitly run the Mix first; "
                        "upstream is not executed implicitly"
                    )
                mix_result = ModuleExecutionResult.from_dict(_read_json(mix_path))
                self.mix_driver.verify(mix_result)
                upstream_spec = dict(self.recipe.mixes)[sample_spec.use]
                upstream_receipts = self._mix_dependencies(
                    upstream_spec, targets, receipts, execution_id
                )
                bind_module_inputs(root, dependency, upstream_receipts)
                if mix_result.mix_digest != upstream_spec.compute_identity(
                    dependency, upstream_receipts
                ):
                    raise module_conflict(
                        dependency, ["result receipt/content identity"], binding=True
                    )
                bind_module_inputs(
                    root,
                    address,
                    {
                        "storage.training": dict(self.sample_driver.target_identity()),
                        dependency: {
                            "receipt_digest": mix_result.receipt_digest,
                            "mix_digest": mix_result.mix_digest,
                            "artifact_ref": mix_result.artifact_ref,
                        },
                    },
                )
                result = self.sample_driver.execute(
                    address, sample_spec, mix_result, verification=verification
                )
                self.sample_driver.verify(result, verification=verification)
                if previous_result is not None and (
                    previous_result.receipt_digest != result.receipt_digest
                    or previous_result.artifact_ref != result.artifact_ref
                    or previous_result.training_sample_digest != result.training_sample_digest
                    or previous_result.consumer_delivery != result.consumer_delivery
                ):
                    raise module_conflict(
                        address, ["result receipt/content identity"], binding=True
                    )
            except BaseException as error:
                statuses[address] = "failed"
                _append_error(root / "errors.jsonl", address, error)
                if not isinstance(error, Exception):
                    module_elapsed_seconds[address] = max(0.0, time.monotonic() - started)
                    persist_status(overall="failed")
                    raise
            else:
                statuses[address] = "reused" if result.reused else "executed"
                receipts[address] = result.receipt_digest
                if not result_path.exists():
                    _write_json(result_path, result.to_dict())
                if result.artifact_ref is not None:
                    training[address] = {
                        "receipt_ref": result.artifact_ref,
                        "consumer_delivery": result.consumer_delivery,
                    }
            module_elapsed_seconds[address] = max(0.0, time.monotonic() - started)
            persist_status()
        targeted = [
            *(f"govern.{name}" for name, _, _ in targets),
            *(f"mix.{name}" for name, _ in mix_targets),
            *(f"training.{name}" for name, _ in sample_targets),
        ]
        selected_states = [statuses[address] for address in targeted]
        overall = (
            "failed"
            if any(state in {"failed", "blocked"} for state in selected_states)
            else "planned"
            if any(state in {"planned", "running"} for state in selected_states)
            else "executed"
        )
        summary = persist_status(overall=overall)
        return RecipeExecutionResult(
            execution_id,
            overall,
            statuses,
            receipts,
            manifests,
            training=training,
            summary=summary,
        )

    def _mix_dependencies(
        self,
        spec: MixSpec,
        targets: tuple[tuple[str, GovernSpec, str], ...],
        receipts: Mapping[str, str],
        execution_id: str,
    ) -> dict[str, str]:
        dependencies: dict[str, str] = {}
        selected = {name for name, _, _ in targets}
        for source in spec.sources:
            address = f"govern.{source.use}"
            digest = receipts.get(address)
            if digest is None:
                if source.use in selected:
                    raise ConfigurationError(f"Mix dependency did not complete: {address}")
                result_path = (
                    self.run_root
                    / "executions"
                    / execution_id
                    / "modules"
                    / "govern"
                    / source.use
                    / "result.json"
                )
                if result_path.is_file():
                    found = ModuleExecutionResult.from_dict(_read_json(result_path))
                else:
                    raise ConfigurationError(
                        f"Mix requires a Govern Receipt in this Execution: {address}; "
                        "check execution_id/run_root or explicitly run the Govern first; "
                        "upstream is not executed implicitly"
                    )
                verified = self.driver.verify(found, address)
                if verified != found:
                    _write_json(result_path, verified.to_dict())
                digest = found.receipt_digest
            dependencies[address] = digest
        return dependencies


def _status_payload(
    statuses: Mapping[str, str],
    module_elapsed_seconds: Mapping[str, float],
    *,
    overall: str = "running",
    summary: Mapping[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "recipe-execution-status/v1",
        "status": overall,
        "modules": dict(statuses),
        "module_elapsed_seconds": dict(module_elapsed_seconds),
    }
    if summary is not None:
        payload["summary"] = dict(summary)
    return payload


def _episode_payload(counts: GovernanceCounts) -> dict[str, int]:
    return {
        "total": counts.total,
        "succeeded": counts.active + counts.filtered,
        "active": counts.active,
        "filtered": counts.filtered,
        "failed": counts.failed,
        **({"skipped": counts.skipped} if counts.skipped else {}),
    }


def _execution_summary(
    root: Path,
    statuses: Mapping[str, str],
    module_elapsed_seconds: Mapping[str, float],
) -> dict[str, object]:
    governs: dict[str, object] = {}
    active = filtered = failed = skipped = counted = timed = 0
    phase_seconds = {"startup": 0.0, "pipeline": 0.0, "finalization": 0.0}
    timing_complete = True
    for address, state in sorted(statuses.items()):
        if not address.startswith("govern."):
            continue
        result_path = root / "modules" / "govern" / address.removeprefix("govern.") / "result.json"
        result = (
            ModuleExecutionResult.from_dict(_read_json(result_path))
            if state in {"executed", "reused"}
            else None
        )
        counts = None if result is None else result.counts
        timing = None if result is None else result.timing
        if counts is not None:
            active += counts.active
            filtered += counts.filtered
            failed += counts.failed
            skipped += counts.skipped
            counted += 1
        if timing is not None:
            timed += 1
            for name in phase_seconds:
                phase = getattr(timing, name)
                if phase.elapsed_seconds is not None:
                    phase_seconds[name] += phase.elapsed_seconds
            timing_complete = timing_complete and timing.complete and not timing.missing_reasons
            timing_complete = timing_complete and all(stage.complete for stage in timing.stages)
        governs[address] = {
            "status": state,
            "episodes": None if counts is None else _episode_payload(counts),
            "timing": None if timing is None else timing.to_dict(),
            "input_data": (
                None
                if result is None or result.input_data_summary is None
                else result.input_data_summary.to_dict()
            ),
        }
    total_governs = len(governs)
    return {
        "episodes": _episode_payload(GovernanceCounts(active, filtered, failed, skipped)),
        "counted_governs": counted,
        "total_governs": total_governs,
        "counts_complete": counted == total_governs,
        "timed_governs": timed,
        "timing_complete": timing_complete and timed == total_governs,
        "phase_elapsed_seconds": phase_seconds,
        "module_elapsed_seconds": dict(module_elapsed_seconds),
        "govern": governs,
    }


def _create_or_verify_yaml(path: Path, value: Mapping[str, object]) -> None:
    if path.exists():
        existing = yaml.safe_load(path.read_text(encoding="utf-8"))
        if existing != value:
            raise ConfigurationError(f"immutable Execution snapshot differs: {path}")
        return
    _write_bytes(path, yaml.safe_dump(dict(value), sort_keys=True).encode("utf-8"))


def _append_error(path: Path, address: str, error: BaseException) -> None:
    logging.getLogger(__name__).error("module=%s %s: %s", address, type(error).__name__, error)
    payload = json.dumps(
        {"module": address, "error_type": type(error).__name__, "message": str(error)},
        sort_keys=True,
        separators=(",", ":"),
    )
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{payload}\n")
        stream.flush()
        os.fsync(stream.fileno())
