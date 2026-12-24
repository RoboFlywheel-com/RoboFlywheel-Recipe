"""Samples execution driver: committed Mix to reusable libraries and delivery receipts."""

from __future__ import annotations

import itertools
import logging
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore
from recipe.common.checkpoint.records import CompletionIdentity
from recipe.common.core.contracts import digest
from recipe.common.core.errors import ConfigurationError
from recipe.common.sorting import TrainingResources
from recipe.common.storage import (
    NasProbeRecord,
    PosixArtifactStore,
    StorageBackend,
    StoreSet,
    VerificationLevel,
    create_nas_probe,
    remove_nas_probe,
)
from recipe.common.storage.artifacts import TrainingArtifacts, exclusive_claim
from recipe.common.storage.config import TrainingSampleStorageProfile
from recipe.common.storage.nas_mount import training_target_identity
from recipe.common.storage.verification import ContentVerificationScope, ContentVerifier
from recipe.deployment.worker import WorkerOperatorResources
from recipe.mix.mix import MixResult
from recipe.mix.selection import validate_mix
from recipe.training.delivery_sources import empty_source_record, validate_delivery_sources
from recipe.training.sample_config import RFW_FORMAT, TrainingSampleSpec
from recipe.training.sample_library import (
    FrozenJobs,
    finalize_library,
    freeze_mix_jobs,
    implementation_identity,
    read_jobs,
    validate_library,
)
from recipe.training.sample_runtime import (
    SampleTask,
    execute_sample_tasks,
    recovered_episodes,
    sample_execution_context,
)
from recipe.training.sample_selection import freeze_selection
from recipe.training.sample_statistics import SAMPLE_CONTRACT, validate_sample_contract


@dataclass(frozen=True, slots=True)
class TrainingResult:
    receipt_digest: str
    reused: bool
    artifact_ref: Mapping[str, object]
    training_sample_digest: str
    consumer_delivery: Mapping[str, str] | None = None
    preparation_seconds: float = 0.0


class TrainingDriver:
    def __init__(
        self,
        *,
        stores: StoreSet,
        route: TrainingSampleStorageProfile,
        manifest_store: str,
        source_resources: Mapping[str, WorkerOperatorResources],
        checkpoint_root: Path,
        checkpoint_map_size: int,
        resources: TrainingResources,
        environment: Mapping[str, str],
        recovery_mode: str = "local",
    ) -> None:
        self.stores, self.route, self.manifest_store = stores, route, manifest_store
        self.source_resources = dict(source_resources)
        self.checkpoint_root, self.checkpoint_map_size = checkpoint_root, checkpoint_map_size
        self.resources, self.environment = resources, dict(environment)
        if recovery_mode not in ("local", "distributed"):
            raise ConfigurationError("training recovery mode must be local or distributed")
        self.recovery_mode = recovery_mode

    @contextmanager
    def _content_verifier(self) -> Iterator[ContentVerifier | None]:
        if self.recovery_mode == "local":
            yield None
            return
        from recipe.executor.content_verification import DistributedContentVerifier

        verifier = DistributedContentVerifier(
            next(iter(self.source_resources.values())),
            self.route.store,
            self.target_identity(),
            self.environment,
        )
        try:
            yield verifier
        except BaseException:
            try:
                verifier.close()
            except Exception:
                logging.getLogger(__name__).exception("content verification cleanup failed")
            raise
        else:
            verifier.close()

    def target_identity(self) -> dict[str, object]:
        return training_target_identity(
            self.stores, self.route.store, nas=self.route.require_nas_mount
        )

    def execute(
        self,
        address: str,
        spec: TrainingSampleSpec,
        mix: MixResult,
        *,
        verification: ContentVerificationScope | None = None,
    ) -> TrainingResult:
        with (
            (
                nullcontext(verification)
                if verification is not None
                else ContentVerificationScope()
            ) as active,
            self._content_verifier() as content_verifier,
        ):
            self.target_identity()
            probe = None
            store = self.stores.require(self.route.store)
            if self.route.require_nas_mount:
                assert isinstance(store, PosixArtifactStore)
                probe = create_nas_probe(store)
            try:
                return self._execute(
                    address,
                    spec,
                    mix,
                    verification=active,
                    nas_probe=probe,
                    content_verifier=content_verifier,
                )
            finally:
                if probe is not None:
                    assert isinstance(store, PosixArtifactStore)
                    remove_nas_probe(store, probe)

    def _execute(
        self,
        address: str,
        spec: TrainingSampleSpec,
        mix: MixResult,
        *,
        verification: ContentVerificationScope,
        nas_probe: NasProbeRecord | None = None,
        content_verifier: ContentVerifier | None = None,
    ) -> TrainingResult:
        if mix.mix_digest is None:
            raise ConfigurationError("Samples requires a committed Mix result")
        with tempfile.TemporaryDirectory(prefix="training_samples-") as directory:
            scratch = Path(directory)
            artifacts = TrainingArtifacts(
                self.stores,
                self.route.store,
                scratch,
                self.resources,
                verification=verification,
                content_verifier=content_verifier,
            )
            mix_artifacts = TrainingArtifacts(
                self.stores, self.manifest_store, scratch, self.resources
            )
            manifest = mix_artifacts.load_key(
                f"roboflywheel/manifests/by-digest/{mix.mix_digest}/receipt.json"
            )
            if manifest is None or manifest["receipt_digest"] != mix.receipt_digest:
                raise ValueError("Samples Mix receipt is absent or changed")
            validate_mix(manifest, artifacts)
            if not manifest["trainable"]:
                raise ValueError(f"Manifest is not trainable: {manifest['untrainable_reasons']}")
            implementation = implementation_identity(spec.format)
            trace_identity = None
            trace_normstats = None
            if spec.trace is not None:
                from recipe.training.trace_normstats import normstats_implementation
                from recipe.training.trace_runtime import trace_implementation

                runtimes = [r.deployment.thaw().track4world for r in self.source_resources.values()]
                if not runtimes or any(r is None for r in runtimes):
                    raise ConfigurationError("training.trace requires deployment.track4world")
                models = [dict(r.identity) for r in runtimes if r is not None]
                if any(model != models[0] for model in models):
                    raise ConfigurationError(
                        "Training sources have different Track4World identities"
                    )
                trace_identity = {"model": models[0], "implementation": trace_implementation()}
                trace_normstats = normstats_implementation()
            identity = digest(
                {
                    "mix": mix.receipt_digest,
                    **({"trace": trace_identity} if trace_identity is not None else {}),
                    **({"trace_normstats": trace_normstats} if trace_normstats is not None else {}),
                    "spec": spec.to_dict(),
                    "implementation": implementation,
                }
            )
            prefix = f"roboflywheel/training_samples/deliveries/{identity}"
            with exclusive_claim(
                artifacts.store, prefix + "/claim.json", identity, append_journal=True
            ) as owned:
                existing = artifacts.load_key(prefix + "/receipt.json")
                if existing is not None:
                    if (
                        existing.get("identity") != identity
                        or existing.get("mix_receipt_digest") != mix.receipt_digest
                        or existing.get("config") != spec.to_dict()
                        or existing.get("implementation") != implementation
                    ):
                        raise ConfigurationError(
                            f"Training {address} delivery differs from its content identity; "
                            "restore the committed delivery before retrying"
                        )
                    validate_training_samples(existing, artifacts, mix_sources=manifest["sources"])
                    owned()
                    # Module names own Execution slots; a content-addressed Delivery
                    # retains its original producer name when another slot reuses it.
                    ref = artifacts.commit_json(prefix + "/receipt.json", existing)
                    return self._result(existing, ref, True, artifacts)
                sources: list[dict[str, Any]] = []
                empty_sources = []
                validated_libraries: set[str] = set()
                all_reused = True
                plans = freeze_mix_jobs(scratch / "plans", manifest, spec, artifacts)
                for source in manifest["sources"]:
                    plan = plans[source["source_id"]]
                    if plan.episodes == 0:
                        empty_sources.append(empty_source_record(source))
                        continue
                    library, reused = self._library(
                        source, spec, plan, artifacts, implementation, nas_probe=nas_probe
                    )
                    trace_ref = None
                    normstats_refs = {}
                    if spec.trace is not None:
                        from recipe.training.trace_normstats import (
                            build_trace_statistics,
                            combine_normstats,
                        )
                        from recipe.training.trace_runtime import build_trace_library

                        trace_ref, trace_reused = build_trace_library(
                            self,
                            source,
                            spec,
                            manifest,
                            artifacts,
                            nas_probe=nas_probe,
                            frozen_jobs=plan,
                        )
                        reused = reused and trace_reused
                        trace_stats = build_trace_statistics(
                            artifacts.read_json(trace_ref), artifacts
                        )
                        base_stats = artifacts.read_json(artifacts.read_json(library)["stats"])
                        normstats_refs = {
                            "trace_stats": trace_stats,
                            "normstats": artifacts.commit_json(
                                f"{prefix}/normstats/source-{len(sources):08d}.json",
                                combine_normstats(base_stats, artifacts.read_json(trace_stats)),
                            ),
                        }
                    validated_libraries.add(digest(library))
                    all_reused = all_reused and reused
                    sources.append(
                        {
                            "source_id": source["source_id"],
                            "weight": source["weight"],
                            "selection_digest": source["selection_digest"],
                            "govern_digest": source["govern_digest"],
                            "binding": spec.encoding_dict()["bindings"][source["source_id"]],
                            "stats": artifacts.read_json(library)["stats"],
                            "library": library,
                            **({"trace": trace_ref} if trace_ref is not None else {}),
                            **normstats_refs,
                        }
                    )
                payload = {
                    "kind": "training_samples",
                    **({"trace_identity": trace_identity} if trace_identity is not None else {}),
                    **({"trace_normstats": trace_normstats} if trace_normstats is not None else {}),
                    "sample_contract": RFW_FORMAT if spec.format == RFW_FORMAT else SAMPLE_CONTRACT,
                    "identity": identity,
                    "name": address,
                    "mix_receipt_digest": mix.receipt_digest,
                    "sources": sources,
                    **({"empty_sources": empty_sources} if empty_sources else {}),
                    "config": spec.to_dict(),
                    "implementation": implementation,
                    "trainable": True,
                    "embodiment_map": {
                        name: i
                        for i, name in enumerate(
                            sorted(b["dataset_key"] for b in spec.bindings.values())
                        )
                    },
                }
                candidate = {"schema_version": "1", **payload}
                candidate["receipt_digest"] = digest(candidate)
                validate_training_samples(
                    candidate,
                    artifacts,
                    validated_libraries=validated_libraries,
                    mix_sources=manifest["sources"],
                )
                owned()
                receipt = artifacts.commit_receipt(prefix + "/receipt.json", payload)
                ref = artifacts.commit_json(prefix + "/receipt.json", receipt)
            return self._result(receipt, ref, all_reused, artifacts)

    def _result(
        self,
        receipt: Mapping[str, Any],
        ref: Mapping[str, object],
        reused: bool,
        artifacts: TrainingArtifacts,
    ) -> TrainingResult:
        from recipe.training.prepare_evo import prepare_delivery_with_digest

        consumer = None
        started = time.monotonic()
        self.target_identity()
        if artifacts.store.backend is StorageBackend.POSIX:
            root = Path(unquote(urlsplit(artifacts.store.root_uri).path)) / "consumer"
            if root.is_symlink():
                raise ValueError("Training consumer root cannot be a symlink")
            if self.route.require_nas_mount:
                from recipe.common.storage.nas_mount import require_nas_mount

                require_nas_mount(root.as_uri(), expected=self.stores.training_mount)
            path, manifest_digest = prepare_delivery_with_digest(receipt, artifacts, root)
            consumer = {"manifest_path": str(path), "manifest_digest": manifest_digest}
        return TrainingResult(
            receipt["receipt_digest"],
            reused,
            ref,
            receipt["identity"],
            consumer,
            time.monotonic() - started,
        )

    def _library(
        self,
        source: Mapping[str, Any],
        spec: TrainingSampleSpec,
        plan: FrozenJobs,
        artifacts: TrainingArtifacts,
        implementation: Mapping[str, Any],
        *,
        nas_probe: NasProbeRecord | None = None,
    ) -> tuple[dict[str, Any], bool]:
        source_id = source["source_id"]
        resources = replace(
            self.source_resources[source_id],
            _stores=None,
            training_target=self.target_identity(),
            training_probe=nas_probe,
        )
        work = artifacts.scratch / "libraries" / source_id
        work.mkdir(parents=True)
        local = TrainingArtifacts(
            self.stores,
            self.route.store,
            work,
            artifacts.resources,
            verification=artifacts.verification,
        )
        jobs, frozen, count, frames = plan.path, plan.fingerprint, plan.episodes, plan.frames
        encoding = spec.encoding_dict()
        encoding["bindings"] = {source_id: encoding["bindings"][source_id]}
        identity = digest(
            {
                "input": frozen,
                "encoding": encoding,
                "implementation": implementation,
                "shard_bytes": self.route.shard_size_mib * 1024**2,
            }
        )
        prefix = f"roboflywheel/training_samples/libraries/{identity}"
        with exclusive_claim(
            local.store, prefix + "/claim.json", identity, append_journal=True
        ) as owned:
            existing = local.load_key(prefix + "/receipt.json")
            if existing is not None:
                validate_library(existing, local)
                return local.commit_json(prefix + "/receipt.json", existing), True
            completion_identity = CompletionIdentity.from_hex(
                plan_fingerprint=identity, source_fingerprint=frozen
            )
            with (
                LmdbCompletionStore(
                    self.checkpoint_root,
                    run_id="sample-"
                    + digest({"library": identity, "target": self.target_identity()}),
                    map_size=self.checkpoint_map_size,
                ) as checkpoint,
                sample_execution_context(resources, self.environment) as execution_context,
            ):
                selection = (
                    None
                    if spec.format == RFW_FORMAT
                    else freeze_selection(
                        jobs,
                        horizon=spec.action_horizon,
                        delta=spec.bindings[source_id]["action_delta"],
                        prefix=prefix,
                        artifacts=local,
                        resources=resources,
                        store_name=self.route.store,
                        environment=self.environment,
                        assert_owned=owned,
                        execution_context=execution_context,
                    )
                )
                with closing(
                    recovered_episodes(read_jobs(jobs), checkpoint, completion_identity, local)
                ) as completed_jobs:
                    pending = (
                        SampleTask(
                            {**job, "statistics_selection": selection.for_episode(job["row"])}
                            if selection
                            else job
                        )
                        for job, completed in completed_jobs
                        if completed is None
                    )
                    first = next(pending, None)
                    if first is not None:
                        execute_sample_tasks(
                            itertools.chain((first,), pending),
                            resources=resources,
                            spec=spec,
                            prefix=prefix,
                            store_name=self.route.store,
                            shard_bytes=self.route.shard_size_mib * 1024**2,
                            environment=self.environment,
                            checkpoint=checkpoint,
                            identity=completion_identity,
                            artifacts=local,
                            assert_owned=owned,
                            execution_context=execution_context,
                        )
                verified_catalogs: set[str] = set()
                if spec.format == RFW_FORMAT:
                    from recipe.training.rfw_library import finalize_rfw

                    payload = finalize_rfw(
                        jobs,
                        checkpoint,
                        completion_identity,
                        local,
                        spec,
                        source,
                        prefix,
                        count,
                        frames,
                    )
                else:
                    payload = finalize_library(
                        jobs,
                        checkpoint,
                        completion_identity,
                        local,
                        spec,
                        source_id,
                        prefix,
                        count,
                        frames,
                        implementation,
                        selection=selection,
                        verified_catalogs=verified_catalogs,
                    )
                candidate = {"schema_version": "1", **payload}
                candidate["receipt_digest"] = digest(candidate)
                validate_library(candidate, local, verified_catalogs=verified_catalogs)
                owned()
                receipt = local.commit_receipt(prefix + "/receipt.json", payload)
                return local.commit_json(prefix + "/receipt.json", receipt), False

    def verify(
        self, result: TrainingResult, *, verification: ContentVerificationScope | None = None
    ) -> None:
        if result.artifact_ref is None or result.training_sample_digest is None:
            raise ValueError("Sample result lacks durable receipt")
        self.target_identity()
        with (
            tempfile.TemporaryDirectory(prefix="sample-verify-") as directory,
            (
                nullcontext(verification)
                if verification is not None or self.recovery_mode == "local"
                else ContentVerificationScope()
            ) as active,
            self._content_verifier() as content_verifier,
        ):
            artifacts = TrainingArtifacts(
                self.stores,
                self.route.store,
                Path(directory),
                verification=active,
                content_verifier=content_verifier,
            )
            receipt = artifacts.read_json(result.artifact_ref)
            if (
                receipt["receipt_digest"] != result.receipt_digest
                or receipt["identity"] != result.training_sample_digest
            ):
                raise ValueError("Sample result identity differs from committed receipt")
            validate_training_samples(receipt, artifacts)
            self.target_identity()
            if artifacts.store.backend is StorageBackend.POSIX:
                from recipe.training.local_samples import LocalTrainingSamples

                expected_path = (
                    Path(unquote(urlsplit(artifacts.store.root_uri).path))
                    / "consumer/deliveries"
                    / receipt["identity"]
                    / "delivery.json"
                )
                consumer = result.consumer_delivery
                if consumer is None or consumer.get("manifest_path") != str(expected_path):
                    raise ValueError("Training result lacks its consumer delivery")
                if expected_path.resolve() != expected_path:
                    raise ValueError("Training consumer delivery path cannot contain symlinks")
                if self.route.require_nas_mount:
                    from recipe.common.storage.nas_mount import require_nas_mount

                    require_nas_mount(expected_path.as_uri(), expected=self.stores.training_mount)
                if receipt["sample_contract"] == RFW_FORMAT:
                    from recipe.training.rfw_prepare import read_delivery

                    if (
                        read_delivery(expected_path, receipt, artifacts)["digest"]
                        != consumer["manifest_digest"]
                    ):
                        raise ValueError("RFW consumer delivery digest differs")
                    return
                with closing(LocalTrainingSamples(expected_path)) as reader:
                    if (
                        reader.value["digest"] != consumer.get("manifest_digest")
                        or reader.receipt != receipt
                    ):
                        raise ValueError("Training consumer delivery identity differs")
            elif result.consumer_delivery is not None:
                raise ValueError("OSS Training cannot claim a local consumer delivery")


def validate_training_samples(
    receipt: Mapping[str, Any],
    artifacts: TrainingArtifacts,
    *,
    library_file_verification: VerificationLevel = VerificationLevel.CONTENT,
    validated_libraries: set[str] | None = None,
    mix_sources: list[dict[str, Any]] | None = None,
) -> None:
    value = dict(receipt)
    if (
        value.pop("receipt_digest", None) != digest(value)
        or value.get("kind") != "training_samples"
    ):
        raise ValueError("Sample Receipt identity/schema invalid")
    rfw = receipt.get("sample_contract") == RFW_FORMAT
    version = RFW_FORMAT if rfw else validate_sample_contract(receipt.get("sample_contract"))
    if receipt.get("trainable") is not True:
        raise ValueError("Samples are not trainable")
    spec = TrainingSampleSpec.from_dict(receipt["config"])
    if rfw != (spec.format == RFW_FORMAT):
        raise ValueError("sample delivery format differs from contract")
    expected_map = {
        name: i for i, name in enumerate(sorted(b["dataset_key"] for b in spec.bindings.values()))
    }
    if receipt.get("embodiment_map") != expected_map:
        raise ValueError("sample embodiment map differs from frozen config")
    validate_delivery_sources(receipt, mix_sources=mix_sources)
    for source in receipt["sources"]:
        library = artifacts.read_json(source["library"])
        if validated_libraries is None or digest(source["library"]) not in validated_libraries:
            validate_library(library, artifacts, file_verification=library_file_verification)
        if spec.trace is not None:
            from recipe.training.trace_storage import validate_trace_receipt

            if "trace" not in source or "trace_identity" not in receipt:
                raise ValueError("training trace delivery is incomplete")
            trace = artifacts.read_json(source["trace"])
            validate_trace_receipt(trace, artifacts)
            if any(
                trace[key] != library[key]
                for key in ("selection_digest", "frame_count", "episode_count")
            ):
                raise ValueError("trace coverage differs from sample library")
            expected = receipt["trace_identity"]
            if (
                trace["source_id"] != source["source_id"]
                or trace["view"] != spec.bindings[source["source_id"]]["trace_view"]
                or trace["inputs"]["view"] != trace["view"]
                or trace["inputs"]["model"] != expected["model"]
                or trace["inputs"]["implementation"] != expected["implementation"]
                or digest(trace["inputs"]) != trace["identity"]
            ):
                raise ValueError("trace provenance differs from delivery")
            if "trace_normstats" in receipt:
                from recipe.training.trace_normstats import (
                    combine_normstats,
                    validate_trace_statistics,
                )

                if "trace_stats" not in source or "normstats" not in source:
                    raise ValueError("training trace normstats delivery is incomplete")
                trace_stats = artifacts.read_json(source["trace_stats"])
                validate_trace_statistics(trace_stats, trace, receipt["trace_normstats"])
                expected_stats = combine_normstats(
                    artifacts.read_json(source["stats"]), trace_stats
                )
                if artifacts.read_json(source["normstats"]) != expected_stats:
                    raise ValueError("combined training normstats differ from source statistics")
            elif "trace_stats" in source or "normstats" in source:
                raise ValueError("unversioned trace normstats in delivery")
        elif "trace" in source or "trace_identity" in receipt:
            raise ValueError("unconfigured trace in sample delivery")
        elif any(k in source for k in ("trace_stats", "normstats")) or "trace_normstats" in receipt:
            raise ValueError("unconfigured normstats in sample delivery")
        if library["sample_contract"] != version:
            raise ValueError("sample library contract differs from delivery")
        if "parameters" in source or source.get("stats") != library["stats"]:
            raise ValueError("training sample stats reference differs from library")
        if source["binding"] != spec.encoding_dict()["bindings"][source["source_id"]]:
            raise ValueError("training sample binding differs from config")
        if source["selection_digest"] != library["selection_digest"]:
            raise ValueError("training sample statistics selection differs")
        manifest = artifacts.read_json(library["manifest"])
        if rfw:
            if (
                library["binding"] != source["binding"]
                or library["source_id"] != source["source_id"]
            ):
                raise ValueError("RFW source binding differs from delivery")
            continue
        if manifest["action_horizon"] != spec.action_horizon:
            raise ValueError("sample library action_horizon differs from delivery")
        binding = source["binding"]
        if (
            manifest["source_id"] != source["source_id"]
            or manifest["dataset"] != binding["dataset_key"]
        ):
            raise ValueError("training sample library source differs")
        if (
            manifest["action_delta"] != binding["action_delta"]
            or manifest["action_space"] != binding["action_space"]
        ):
            raise ValueError("training sample action semantics differ")
        for role in ("state", "action"):
            if manifest["fields"][role]["field"] != binding[role]:
                raise ValueError("training sample field differs")
