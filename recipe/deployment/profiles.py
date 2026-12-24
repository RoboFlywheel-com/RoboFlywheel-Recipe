"""Strict schema-three author configuration compiled into existing runtime types."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

from recipe.common.core.errors import ConfigurationError
from recipe.common.observability.evidence.config import EvidenceConfig
from recipe.common.observability.metrics.config import MetricsConfig, PrometheusConfig
from recipe.common.storage.config import (
    CacheStorageProfile,
    CatalogStorageProfile,
    ManifestStorageProfile,
    PublicationMode,
    PublicationStorageProfile,
    ReceiptStorageProfile,
    StorageProfile,
    StoreProfile,
    TrainingSampleStorageProfile,
    TransferStorageProfile,
)
from recipe.common.storage.models import StorageBackend, canonicalize_uri
from recipe.deployment.checkpoint import CheckpointConfig
from recipe.deployment.multipass import MultiPassStorageConfig, validate_multipass_schedule
from recipe.deployment.plan_store import PlanStoreConfig, PlanStoreScope
from recipe.deployment.stage_extensions import StageExtensionsConfig
from recipe.executor.memory_pressure import default_result_processing_budget_bytes
from recipe.govern.vector.service_transport import VectorTransportBinding, load_vector_transport


@dataclass(frozen=True, slots=True)
class DeploymentPaths:
    local_root: Path
    worker_root: Path
    shared_root: Path | None = None
    workspace: str = "local"
    dataset_cache: str = "worker"

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DeploymentPaths:
        checked(
            raw, {"local_root", "worker_root", "shared_root", "workspace", "dataset_cache"}, "paths"
        )
        roots: dict[str, Path | None] = {}
        for name in ("local_root", "worker_root", "shared_root"):
            value = raw.get(name)
            if value is None and name == "shared_root":
                roots[name] = None
                continue
            if not isinstance(value, str) or not value.strip() or "://" in value:
                raise ConfigurationError(f"paths.{name} must be an explicit POSIX path")
            roots[name] = Path(value).expanduser().resolve(strict=False)
        workspace = raw.get("workspace", "local")
        cache = raw.get("dataset_cache", "worker")
        if workspace not in ("local", "shared") or cache not in ("worker", "shared"):
            raise ConfigurationError("paths selectors must be local/shared and worker/shared")
        if "shared" in (workspace, cache) and roots["shared_root"] is None:
            raise ConfigurationError("shared path selection requires paths.shared_root")
        assert roots["local_root"] is not None and roots["worker_root"] is not None
        return cls(
            roots["local_root"],
            roots["worker_root"],
            roots["shared_root"],
            str(workspace),
            str(cache),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "local_root": str(self.local_root),
            "worker_root": str(self.worker_root),
            "shared_root": None if self.shared_root is None else str(self.shared_root),
            "workspace": self.workspace,
            "dataset_cache": self.dataset_cache,
        }

    @property
    def workspace_root(self) -> Path:
        if self.workspace == "shared":
            assert self.shared_root is not None
            return self.shared_root
        return self.local_root

    @property
    def cache_root(self) -> Path:
        if self.dataset_cache == "shared":
            assert self.shared_root is not None
            return self.shared_root / "cache"
        return self.worker_root / "cache"


@dataclass(frozen=True)
class OpenSearchProfile:
    """Vector Search Edition binding; secret values never enter a frozen Deployment."""

    binding_id: str
    endpoint: str
    instance_id: str
    table_name: str
    service_generation: str
    model_revision: str
    dimension: int
    username_env: str = "OPENSEARCH_USERNAME"
    password_env: str = "OPENSEARCH_PASSWORD"
    query_qps: float = 100.0
    timeout: float = 30.0
    max_retries: int = 2
    max_candidates: int = 10000
    visibility_timeout: float = 120.0
    visibility_poll_seconds: float = 1.0
    readback_component_abs_error: float = 1e-6
    search_params: str = "{}"
    reference_set: Mapping[str, object] | None = None
    metadata_fields: Mapping[str, object] = field(default_factory=dict)
    transport: VectorTransportBinding | None = None

    def __post_init__(self) -> None:
        if self.transport is not None and not isinstance(self.transport, VectorTransportBinding):
            raise ConfigurationError("opensearch.transport requires a registered transport binding")
        for name in (
            "binding_id",
            "instance_id",
            "table_name",
            "service_generation",
            "model_revision",
            "username_env",
            "password_env",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"opensearch.{name} must be a non-empty string")
        for name in ("instance_id", "table_name"):
            if re.fullmatch(r"[A-Za-z0-9_-]+", getattr(self, name)) is None:
                raise ConfigurationError(f"opensearch.{name} contains unsafe URL characters")
        parsed = urlsplit(self.endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ConfigurationError(
                "opensearch.endpoint must be an HTTP(S) origin without secrets"
            )
        for name in ("dimension", "max_candidates"):
            integer(getattr(self, name), "opensearch." + name)
        for name in ("query_qps", "timeout", "visibility_timeout", "visibility_poll_seconds"):
            if number(getattr(self, name), "opensearch." + name) == 0:
                raise ConfigurationError(f"opensearch.{name} must be positive")
        error = number(self.readback_component_abs_error, "opensearch.readback_component_abs_error")
        if math.sqrt(self.dimension) * error >= 1:
            raise ConfigurationError(
                "opensearch readback error L2 bound must be smaller than a unit vector"
            )
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ConfigurationError("opensearch.max_retries must be non-negative")
        if not isinstance(self.search_params, str):
            raise ConfigurationError("opensearch.search_params must be a JSON object string")
        try:
            search = json.loads(self.search_params)
        except (ValueError, TypeError) as error:
            raise ConfigurationError(
                "opensearch.search_params must be a JSON object string"
            ) from error
        if not isinstance(search, dict):
            raise ConfigurationError("opensearch.search_params must encode an object")
        if self.reference_set is not None:
            ref = mapping(self.reference_set, "opensearch.reference_set")
            checked(ref, {"ref", "sha256", "epoch"}, "opensearch.reference_set")
            if not isinstance(ref.get("ref"), str) or not ref["ref"]:
                raise ConfigurationError("opensearch.reference_set.ref is required")
            if (
                not isinstance(ref.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", str(ref["sha256"])) is None
            ):
                raise ConfigurationError("opensearch.reference_set.sha256 must be a SHA-256")
            integer(ref.get("epoch"), "opensearch.reference_set.epoch")
        fields = mapping(self.metadata_fields, "opensearch.metadata_fields")
        for name, value in fields.items():
            if name != "is_ego" and re.fullmatch(r"meta_[a-z][a-z0-9_]*", name) is None:
                raise ConfigurationError("opensearch metadata field must be is_ego or meta_<name>")
            projection = mapping(value, f"opensearch.metadata_fields.{name}")
            checked(
                projection, {"type", "metadata_key", "stage_name", "attribute", "missing"}, name
            )
            kind = projection.get("type")
            if kind not in {"bool", "STRING", "STRING[]", "INT64", "DOUBLE"} or (
                name == "is_ego" and kind != "bool"
            ):
                raise ConfigurationError(f"invalid metadata type for {name}")
            metadata = projection.get("metadata_key")
            stage, attribute = projection.get("stage_name"), projection.get("attribute")
            if not (
                (isinstance(metadata, str) and metadata and stage is None and attribute is None)
                or (
                    metadata is None
                    and isinstance(stage, str)
                    and stage
                    and isinstance(attribute, str)
                    and attribute
                )
            ):
                raise ConfigurationError(f"{name} needs metadata_key or stage_name/attribute")
            if "missing" not in projection:
                raise ConfigurationError(
                    f"{name} needs an explicit missing value (null rejects missing)"
                )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> OpenSearchProfile:
        from dataclasses import fields

        checked(raw, {item.name for item in fields(cls)}, "opensearch")
        values = dict(raw)
        if raw.get("transport") is not None:
            values["transport"] = VectorTransportBinding.from_dict(
                mapping(raw["transport"], "opensearch.transport")
            )
        try:
            profile = cls(**values)  # type: ignore[arg-type]
        except TypeError as error:
            raise ConfigurationError(f"invalid opensearch binding: {error}") from error
        if profile.transport is not None:
            load_vector_transport(profile)
        return profile

    def to_dict(self) -> dict[str, object]:
        from dataclasses import asdict

        data = asdict(self)
        if self.transport is None:
            data.pop("transport")
        return data


def checked(raw: Mapping[str, object], fields: set[str], prefix: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in fields)
    if unknown:
        raise ConfigurationError(f"{prefix} has unknown fields: " + ", ".join(unknown))


def mapping(value: object, prefix: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ConfigurationError(f"{prefix} must be a mapping with string keys")
    return value


def mib(value: object, prefix: str, *, zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{prefix} must be a finite number")
    try:
        converted = Decimal(str(value)) * 1048576
        if (
            not converted.is_finite()
            or converted < 0
            or (not zero and converted == 0)
            or converted != converted.to_integral_value()
        ):
            raise ValueError
        return int(converted)
    except (ValueError, InvalidOperation) as error:
        raise ConfigurationError(
            f"{prefix} must convert exactly to non-negative integer bytes"
        ) from error


def number(value: object, prefix: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ConfigurationError(f"{prefix} must be finite and non-negative")
    return float(value)


def compile_runtime(raw: Mapping[str, object], paths: DeploymentPaths) -> dict[str, object]:
    checked(
        raw,
        {
            "stage_extensions",
            "model_assets",
            "multipass_state",
            "multipass_schedule",
            "plan_memory_budget_mib",
            "result_processing_memory_budget_mib",
            "checkpoint_lmdb_map_size_mib",
            "evidence",
            "metrics",
            "status_refresh_seconds",
        },
        "runtime",
    )
    evidence = mapping(raw.get("evidence", {}), "runtime.evidence")
    checked(evidence, {"enabled", "sample_interval_seconds"}, "runtime.evidence")
    evidence_config = EvidenceConfig(
        enabled=boolean(evidence.get("enabled", True), "runtime.evidence.enabled"),
        sample_interval_seconds=number(
            evidence.get("sample_interval_seconds", 30), "runtime.evidence.sample_interval_seconds"
        ),
    )
    metrics = mapping(raw.get("metrics", {}), "runtime.metrics")
    checked(metrics, {"enabled", "bind_host", "port", "terminal_ttl_seconds"}, "runtime.metrics")
    metrics_config = MetricsConfig(
        enabled=boolean(metrics.get("enabled", False), "runtime.metrics.enabled"),
        prometheus=PrometheusConfig.from_dict({k: v for k, v in metrics.items() if k != "enabled"}),
    )
    plan = PlanStoreConfig(
        PlanStoreScope.NODE_LOCAL,
        paths.local_root / "plans",
        mib(raw.get("plan_memory_budget_mib", 1), "runtime.plan_memory_budget_mib", zero=True),
    )
    checkpoint = CheckpointConfig(
        path=paths.local_root / "checkpoints",
        lmdb_map_size_bytes=mib(
            raw.get("checkpoint_lmdb_map_size_mib", 65536), "runtime.checkpoint_lmdb_map_size_mib"
        ),
        result_protocol="result-shard/v1",
    )
    from recipe.common.core.stage_runtime import ModelAssetsPolicy

    return {
        "stage_extensions": None
        if "stage_extensions" not in raw
        else StageExtensionsConfig.from_dict(
            mapping(raw["stage_extensions"], "runtime.stage_extensions")
        ),
        "multipass_state": MultiPassStorageConfig.from_dict(
            mapping(raw.get("multipass_state", {}), "runtime.multipass_state")
        ),
        "multipass_schedule": validate_multipass_schedule(raw.get("multipass_schedule", "dataset")),
        "model_assets": None
        if "model_assets" not in raw
        else ModelAssetsPolicy.from_dict(
            mapping(raw["model_assets"], "runtime.model_assets"),
            default_root=paths.worker_root / "model-cache",
        ),
        "result_processing_memory_budget_bytes": (
            mib(
                raw["result_processing_memory_budget_mib"],
                "runtime.result_processing_memory_budget_mib",
            )
            if "result_processing_memory_budget_mib" in raw
            else default_result_processing_budget_bytes()
        ),
        "run_root": paths.workspace_root,
        "driver_work_root": paths.local_root,
        "planning_scratch_root": paths.local_root / "plans",
        "checkpoint": checkpoint,
        "plan_store": plan,
        "evidence": evidence_config,
        "metrics": metrics_config,
        "status_refresh_seconds": number(
            raw.get("status_refresh_seconds", 15), "runtime.status_refresh_seconds"
        ),
    }


def _store(
    raw: Mapping[str, object], *, source: bool, paths: DeploymentPaths, name: str
) -> StoreProfile:
    provider = raw.get("provider")
    allowed = {"provider", "root_uri", "credential_profile", "options"}
    if provider == "posix":
        allowed.add("scope")
    if provider == "aliyun_oss":
        allowed.add("auth_strategy")
    if not source:
        allowed.add("qualification")
    checked(raw, allowed, name)
    options = dict(mapping(raw.get("options", {}), name + ".options"))
    allowed_options = {
        "modelscope": {"endpoint", "revision", "commit"},
        "aliyun_oss": {"endpoint"},
        "posix": set(),
    }.get(str(provider))
    if allowed_options is not None:
        checked(options, allowed_options, name + ".options")
    value = dict(raw)
    if not isinstance(value.get("root_uri"), str) or not value["root_uri"]:
        raise ConfigurationError(f"{name}.root_uri is required")
    if provider == "posix":
        root = str(value["root_uri"])
        value["root_uri"] = (
            canonicalize_uri(root, backend=StorageBackend.POSIX)
            if urlsplit(root).scheme
            else Path(root).expanduser().resolve(strict=False).as_uri()
        )
        if raw.get("scope") not in ("node_local", "cluster_shared"):
            raise ConfigurationError(f"{name}.scope must be node_local or cluster_shared")
        if raw.get("credential_profile") is not None:
            raise ConfigurationError(f"{name} POSIX cannot use credentials")
        options["create"] = not source
    else:
        value["root_uri"] = canonicalize_uri(str(value["root_uri"]), backend=StorageBackend.OBJECT)
        value["scope"] = "service_shared"
    if provider == "modelscope":
        value["auth_strategy"] = "none" if raw.get("credential_profile") is None else "token"
    if provider == "aliyun_oss":
        value["auth_strategy"] = raw.get("auth_strategy") or "access_key"
        if not source:
            options["multipart_checkpoint_root"] = str(paths.local_root / "oss-multipart" / name)
    value["options"] = options
    return StoreProfile.from_dict(value)


def compile_storage(raw: Mapping[str, object], paths: DeploymentPaths) -> StorageProfile:
    checked(
        raw,
        {
            "sources",
            "publication",
            "cache",
            "transfer",
            "catalog_max_size_mib",
            "training",
            "discovery_exclude_paths",
        },
        "storage",
    )
    pub_raw = mapping(raw.get("publication"), "storage.publication")
    if pub_raw.get("formats", ["parquet"]) != ["parquet"]:
        raise ConfigurationError("storage.publication.formats must be [parquet]")
    mode_raw = pub_raw.get("mode", "unified")
    try:
        mode = PublicationMode(mode_raw)
    except (ValueError, TypeError) as error:
        raise ConfigurationError("storage.publication.mode must be unified or sidecar") from error
    publication = _store(
        {k: v for k, v in pub_raw.items() if k not in {"mode", "formats"}},
        source=False,
        paths=paths,
        name="publication",
    )
    assert publication.root_uri is not None
    stores = {"publication": publication}
    for name, prefixes in (
        ("receipts", ["govern"]),
        ("manifests", ["roboflywheel", "meta/roboflywheel", "converge/claims"]),
        ("training", ["roboflywheel"]),
    ):
        options = dict(publication.options)
        if publication.provider == "aliyun_oss":
            options.update(
                write_prefixes=prefixes,
                write_prefix_mode="store_relative",
                multipart_checkpoint_root=str(paths.local_root / "oss-multipart" / name),
            )
        stores[name] = replace(
            publication,
            root_uri=publication.root_uri.rstrip("/")
            + "/"
            + ("training_samples" if name == "training" else name),
            qualification=None,
            options=options,
        )
    sources_raw = raw.get("sources", [])
    if not isinstance(sources_raw, list):
        raise ConfigurationError("storage.sources must be a list")
    sources: dict[str, StoreProfile] = {}
    for item in sources_raw:
        source = _store(mapping(item, "storage.sources[]"), source=True, paths=paths, name="source")
        identity = hashlib.sha256(
            (source.provider + ":" + str(source.root_uri)).encode()
        ).hexdigest()
        key = "source_" + identity
        if any(prior.root_uri == source.root_uri for prior in sources.values()):
            raise ConfigurationError("storage.sources roots must be unique")
        sources[key] = source
    cache_raw = mapping(raw.get("cache", {}), "storage.cache")
    checked(cache_raw, {"mode", "delete_concurrency"}, "storage.cache")
    cache = CacheStorageProfile.from_dict(
        dict(
            cache_raw,
            local_root=str(paths.cache_root),
            scope="cluster_shared" if paths.dataset_cache == "shared" else "node_local",
        )
    )
    transfer_raw = mapping(raw.get("transfer", {}), "storage.transfer")
    checked(
        transfer_raw,
        {"max_concurrent_requests", "max_concurrent_upload_requests"},
        "storage.transfer",
    )
    requests = integer(
        transfer_raw.get("max_concurrent_requests", 16), "storage.transfer.max_concurrent_requests"
    )
    uploads = integer(
        transfer_raw.get("max_concurrent_upload_requests", 8),
        "storage.transfer.max_concurrent_upload_requests",
    )
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (requests, uploads)):
        raise ConfigurationError("storage.transfer request budgets must be positive integers")
    transfer = TransferStorageProfile(
        max_concurrent_requests=requests,
        max_concurrent_upload_requests=uploads,
        max_transfer_workers=requests,
        max_pending_transfers=2 * requests,
        max_download_parts_per_object=min(4, requests),
        multipart_upload_threads=min(4, uploads),
    )
    samples = mapping(raw.get("training", {}), "storage.training")
    sample_store = {
        key: value
        for key, value in samples.items()
        if key not in {"shard_size_mib", "require_nas_mount"}
    }
    nas_required = samples.get("require_nas_mount", False)
    if type(nas_required) is not bool:
        raise ConfigurationError("storage.training.require_nas_mount must be boolean")
    if sample_store:
        checked(
            sample_store,
            {
                "provider",
                "root_uri",
                "scope",
                "credential_profile",
                "options",
                "auth_strategy",
                "qualification",
            },
            "storage.training",
        )
        if not {"provider", "root_uri"} <= sample_store.keys():
            raise ConfigurationError("Training target requires provider and root_uri")
        target = _store(sample_store, source=False, paths=paths, name="training")
        if target.provider not in {"posix", "aliyun_oss"}:
            raise ConfigurationError("Training supports posix or aliyun_oss")
        if target.provider == "posix" and "require_nas_mount" not in samples:
            raise ConfigurationError("POSIX Training requires explicit require_nas_mount")
        if target.provider != "posix" and "require_nas_mount" in samples:
            raise ConfigurationError("OSS Training cannot use require_nas_mount")
        options = dict(target.options)
        if target.provider == "aliyun_oss":
            options.update(write_prefixes=["roboflywheel"], write_prefix_mode="store_relative")
        stores["training"] = replace(target, options=options)
    elif "require_nas_mount" in samples and stores["training"].provider != "posix":
        raise ConfigurationError("OSS Training cannot use require_nas_mount")
    excluded = raw.get("discovery_exclude_paths", [])
    if not isinstance(excluded, list):
        raise ConfigurationError("storage.discovery_exclude_paths must be a URI list")
    return StorageProfile(
        stores=stores,
        sources=sources,
        discovery_exclude_paths=tuple(excluded),
        cache=cache,
        catalog=CatalogStorageProfile(
            paths.local_root / "catalogs",
            mib(raw.get("catalog_max_size_mib", 10240), "storage.catalog_max_size_mib"),
        ),
        publication=PublicationStorageProfile(
            mode=mode,
            store="publication" if mode is PublicationMode.UNIFIED else None,
            governance_format="parquet",
            annotation_formats=("parquet",),
        ),
        receipts=ReceiptStorageProfile(store="receipts"),
        manifests=ManifestStorageProfile(store="manifests"),
        training=TrainingSampleStorageProfile(
            store="training",
            require_nas_mount=nas_required,
            shard_size_mib=integer(
                samples.get("shard_size_mib", 256), "storage.training.shard_size_mib"
            ),
        ),
        worker_scratch_root=paths.worker_root / "scratch",
        transfer=transfer,
    )


def integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer")
    return value


def boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{name} must be a boolean")
    return value
