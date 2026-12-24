"""Content-addressed Govern Receipt documents on a shared Store."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, wait
from pathlib import Path

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    ArtifactIdentity,
    ArtifactRef,
    StorageNotFoundError,
    StorageRole,
    StoreSet,
    VerificationLevel,
)
from recipe.execution_identity import parse_private_run_id

_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_MODULE = re.compile(r"^govern\.[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


class GovernReceiptStore:
    """Persist final Receipts; Executions own their result references."""

    def __init__(self, stores: StoreSet) -> None:
        profile = stores.profile
        if profile is None or profile.receipts is None:
            raise ConfigurationError("Govern Receipt requires storage.receipts.store")
        self._stores = stores
        self._store = stores.require(profile.receipts.store)

    def commit(self, document: Mapping[str, object]) -> tuple[str, ArtifactRef]:
        _validate_receipt(document)
        payload = _canonical_receipt(document)
        digest = hashlib.sha256(payload).hexdigest()
        target = self._store.resolve(f"govern/{digest}.json", role=StorageRole.GOVERN_RECEIPT)
        with tempfile.TemporaryDirectory(prefix="govern-receipt-") as directory:
            path = Path(directory) / "receipt.json"
            path.write_bytes(payload)
            ref = self._store.commit_file(
                path,
                target,
                ArtifactIdentity(size_bytes=len(payload), sha256=digest),
                kind="govern_receipt",
            )
        return digest, ref

    def load(self, digest: str) -> dict[str, object] | None:
        _require_digest(digest)
        target = self._store.resolve(f"govern/{digest}.json", role=StorageRole.GOVERN_RECEIPT)
        try:
            with self._store.open_reader(target) as stream:
                payload = stream.read()
        except StorageNotFoundError:
            return None
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ConfigurationError(f"Govern Receipt bytes differ: {digest}")
        try:
            document = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ConfigurationError(f"Govern Receipt JSON is invalid: {digest}") from error
        if not isinstance(document, dict) or _canonical_receipt(document) != payload:
            raise ConfigurationError(f"Govern Receipt is not canonical: {digest}")
        _validate_receipt(document)
        return document

    def verify(self, receipt: Mapping[str, object], *, read_payload: bool = True) -> None:
        _validate_receipt(receipt)
        datasets = receipt.get("datasets")
        catalogs = receipt.get("catalogs")
        publications = receipt.get("dataset_publications")
        annotations = receipt.get("annotations")
        artifacts = receipt.get("artifacts")
        if any(
            not isinstance(value, list)
            for value in (datasets, catalogs, publications, annotations, artifacts)
        ):
            raise ConfigurationError("Govern Receipt logical lists are invalid")
        assert isinstance(datasets, list)
        assert isinstance(catalogs, list)
        assert isinstance(publications, list)
        assert isinstance(annotations, list)
        assert isinstance(artifacts, list)
        try:
            if sum(item["row_count"] for item in datasets) != receipt["coverage"]:
                raise ConfigurationError("Govern Receipt coverage differs")
            nested = [
                ref
                for item in datasets
                for ref in [item["artifact_ref"], *item["part_artifact_refs"]]
            ]
            nested.extend(
                ref for item in catalogs for ref in [item["manifest_ref"], *item["shard_refs"]]
            )
            nested.extend(ref for item in publications for ref in item["artifact_refs"])
            reports = receipt.get("dataset_reports", [])
            if not isinstance(reports, list):
                raise ConfigurationError("Govern Receipt Dataset reports must be a list")
            from recipe.govern.governance.dataset_reports import DatasetReportPublication

            dataset_sources = (
                {(item["dataset_id"], item["source_dataset_uri"]) for item in datasets}
                if reports
                else set()
            )
            for raw_report in reports:
                report = DatasetReportPublication.from_dict(raw_report)
                if (report.dataset_id, report.source_dataset_uri) not in dataset_sources:
                    raise ConfigurationError("Govern Receipt Dataset report coverage differs")
                nested.append(report.artifact_ref.to_dict())
            nested.extend(
                ref
                for item in annotations
                for ref in [
                    item["parquet_ref"],
                    *item["part_refs"],
                    *([] if item["jsonl_ref"] is None else [item["jsonl_ref"]]),
                ]
            )
            training = receipt.get("training")
            if training is not None:
                if not isinstance(training, dict) or training.get("complete") is not True:
                    raise ConfigurationError("Govern training closure is incomplete")
                nested.extend(training["artifacts"])
            if {_canonical_receipt(ref) for ref in nested} != {
                _canonical_receipt(ref) for ref in artifacts
            }:
                raise ConfigurationError("Govern Receipt ArtifactRefs are incomplete")
            for item in annotations:
                if (
                    item["jsonl_status"] not in {"not_requested", "published", "skipped_row_limit"}
                    or (item["jsonl_status"] == "published") != (item["jsonl_ref"] is not None)
                    or (
                        item["jsonl_status"] == "skipped_row_limit"
                        and item["row_count"] <= item["jsonl_row_limit"]
                    )
                ):
                    raise ConfigurationError("Govern Receipt Annotation state is invalid")
        except (KeyError, TypeError, ValueError) as error:
            raise ConfigurationError("Govern Receipt logical fields are invalid") from error
        budget = self._stores.transfer_budget
        if budget is None:
            for raw_ref in artifacts:
                self._verify_artifact(raw_ref, read_payload=read_payload)
            return
        # Verification has no ordered output. Refill any completed slot, but
        # report the earliest failing reference and drain before Stores close.
        width = min(budget.profile.max_transfer_workers, budget.profile.max_pending_transfers)
        source = iter(enumerate(artifacts))
        pending: dict[Future[None], int] = {}
        first_error: tuple[int, BaseException] | None = None
        try:
            while True:
                if first_error is None:
                    for _ in range(width - len(pending)):
                        try:
                            index, raw_ref = next(source)
                        except StopIteration:
                            break
                        future = budget.submit_task(
                            self._verify_artifact, raw_ref, read_payload=read_payload
                        )
                        pending[future] = index
                if not pending:
                    break
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    index = pending.pop(future)
                    try:
                        future.result()
                    except BaseException as error:
                        if first_error is None or index < first_error[0]:
                            first_error = index, error
            if first_error is not None:
                raise first_error[1]
        finally:
            wait(pending)

    def _verify_artifact(self, raw_ref: Mapping[str, object], *, read_payload: bool) -> None:
        try:
            ref = ArtifactRef.from_dict(raw_ref)
        except (TypeError, ValueError) as error:
            raise ConfigurationError("Govern Receipt ArtifactRef is invalid") from error
        _, store = self._stores.select_for_uri(ref.location.uri)
        if not read_payload:
            stat = store.stat(ref.location)
            if (
                stat.size_bytes != ref.size_bytes
                or (ref.version is not None and not stat.matches_version(ref.version))
                or (stat.sha256 is not None and stat.sha256 != ref.sha256)
            ):
                raise ConfigurationError(
                    f"Govern Receipt ArtifactRef identity differs: {ref.location.uri}"
                )
            return
        if not store.verify(ref, level=VerificationLevel.CONTENT).valid:
            raise ConfigurationError(
                f"Govern Receipt ArtifactRef failed content verification: {ref.location.uri}"
            )


def _canonical_receipt(document: Mapping[str, object]) -> bytes:
    if not isinstance(document, Mapping):
        raise ConfigurationError("Govern Receipt must be a mapping")
    try:
        payload = json.dumps(
            document, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ConfigurationError("Govern Receipt must contain canonical JSON values") from error
    return payload


def _require_digest(digest: object) -> None:
    if not isinstance(digest, str) or _DIGEST.fullmatch(digest) is None:
        raise ConfigurationError("Govern Receipt digest must be lowercase SHA-256")


def _validate_receipt(receipt: Mapping[str, object]) -> None:
    if receipt.get("schema_version") != "govern-receipt/v2":
        raise ConfigurationError("unsupported Govern Receipt schema_version")
    module = receipt.get("module")
    if not isinstance(module, str) or _MODULE.fullmatch(module) is None:
        raise ConfigurationError("Govern Receipt module address is invalid")
    run_id = receipt.get("run_id")
    if not isinstance(run_id, str):
        raise ConfigurationError("Govern Receipt private run_id is invalid")
    try:
        _, govern_name = parse_private_run_id(run_id)
    except (TypeError, ValueError) as error:
        raise ConfigurationError("Govern Receipt private run_id is invalid") from error
    if module != f"govern.{govern_name}":
        raise ConfigurationError("Govern Receipt run_id module differs")
    coverage = receipt.get("coverage")
    if not isinstance(coverage, int) or isinstance(coverage, bool) or coverage < 0:
        raise ConfigurationError("Govern Receipt coverage must be a non-negative integer")
