from __future__ import annotations

from pathlib import Path, PurePosixPath
from urllib.parse import quote

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.storage import (
    CacheStorageProfile,
    ExecutionPlacement,
    OssArtifactStore,
    OutputKind,
    OutputRouter,
    PosixArtifactStore,
    StorageConfigurationError,
    StorageProfile,
    StorageScope,
    StoreCapability,
    StoreSet,
    bind_storage_profile_dataset_inputs,
    cache_output_binding,
)
from recipe.common.storage.dataset import join_uri


def _router(root: Path, *, scope: StorageScope) -> OutputRouter:
    root.mkdir()
    store = PosixArtifactStore(root, scope=scope)
    return OutputRouter(StoreSet({"dataset": store}))


def test_publication_routes_are_typed_by_output_function(tmp_path: Path) -> None:
    router = _router(tmp_path / "dataset", scope=StorageScope.NODE_LOCAL)
    dataset_uri = (tmp_path / "dataset").resolve().as_uri()

    governance = router.resolve_dataset(OutputKind.GOVERNANCE, dataset_uri)
    annotation = router.resolve_dataset(OutputKind.ANNOTATION, dataset_uri)

    assert governance.binding.kind is OutputKind.GOVERNANCE
    assert annotation.binding.kind is OutputKind.ANNOTATION
    assert governance.binding.store_name == annotation.binding.store_name == "dataset"
    assert governance.root_uri == annotation.root_uri == dataset_uri


def test_router_reuses_compiled_dataset_target(tmp_path: Path) -> None:
    router = _router(tmp_path / "dataset", scope=StorageScope.NODE_LOCAL)
    dataset_uri = (tmp_path / "dataset").resolve().as_uri()

    first = router.resolve_dataset(OutputKind.GOVERNANCE, dataset_uri)
    second = router.resolve_dataset(OutputKind.GOVERNANCE, dataset_uri)

    assert second is first


@pytest.mark.parametrize("object_source", [False, True])
def test_sidecar_targets_original_dataset_for_posix_and_oss(
    tmp_path: Path, object_source: bool
) -> None:
    if object_source:
        source_uri = "oss://bucket/raw"
        dataset_uri = "oss://bucket/raw/dataset-a"
        store = OssArtifactStore(
            source_uri,
            transport=FakeOssTransport(),
            write_prefixes=("meta/roboflywheel",),
            write_prefix_mode="dataset_relative",
        )
        store_config = {
            "provider": "aliyun_oss",
            "root_uri": source_uri,
            "options": {
                "write_prefixes": ["meta/roboflywheel"],
                "write_prefix_mode": "dataset_relative",
            },
        }
    else:
        source_root = tmp_path / "source"
        (source_root / "dataset-a").mkdir(parents=True)
        source_uri = source_root.resolve().as_uri()
        dataset_uri = (source_root / "dataset-a").resolve().as_uri()
        store = PosixArtifactStore(source_root, scope=StorageScope.CLUSTER_SHARED)
        store_config = {
            "provider": "posix",
            "root_uri": source_uri,
            "scope": "cluster_shared",
        }
    profile = StorageProfile.from_dict(
        {
            "stores": {"source": store_config},
            "datasets": [{"source_root_uri": source_uri}],
            "publication": {"mode": "sidecar"},
        }
    )
    router = OutputRouter(StoreSet({"source": store}, profile=profile))

    assert router.resolve_dataset(OutputKind.GOVERNANCE, dataset_uri).root_uri == dataset_uri
    assert router.resolve_dataset(OutputKind.ANNOTATION, dataset_uri).root_uri == dataset_uri
    if object_source:
        assert store.policy.permits_write("dataset-a/meta/roboflywheel/governance/run-1.parquet")


def test_store_capability_declaration_is_validated_before_publication(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()

    class _MissingAtomicReplaceStore(PosixArtifactStore):
        @property
        def output_capabilities(self) -> frozenset[StoreCapability]:
            return super().output_capabilities - {StoreCapability.ATOMIC_REPLACE}

    store = _MissingAtomicReplaceStore(root, scope=StorageScope.NODE_LOCAL)
    router = OutputRouter(StoreSet({"dataset": store}))

    with pytest.raises(StorageConfigurationError, match="atomic_replace"):
        router.resolve_dataset(OutputKind.GOVERNANCE, root.resolve().as_uri())


def test_configured_scope_is_checked_independently_from_store(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "dataset": {
                    "provider": "posix",
                    "root_uri": root.resolve().as_uri(),
                    "scope": "node_local",
                }
            }
        }
    )
    store = PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)
    router = OutputRouter(StoreSet({"dataset": store}, profile=profile))

    with pytest.raises(StorageConfigurationError, match="binding scope node_local"):
        router.resolve_dataset(OutputKind.GOVERNANCE, root.resolve().as_uri())


def test_driver_only_publication_does_not_require_cross_node_probe(tmp_path: Path) -> None:
    router = _router(tmp_path / "shared", scope=StorageScope.CLUSTER_SHARED)
    target = router.resolve_dataset(
        OutputKind.GOVERNANCE,
        (tmp_path / "shared").resolve().as_uri(),
    )

    assert target.binding.placement is ExecutionPlacement.DRIVER
    assert StoreCapability.CROSS_NODE_VISIBILITY not in target.binding.required_capabilities


def test_cache_visibility_requirement_is_compiled_from_output_policy(tmp_path: Path) -> None:
    node_local = CacheStorageProfile(
        local_root=tmp_path / "node-local",
        scope=StorageScope.NODE_LOCAL,
    )
    cluster_shared = CacheStorageProfile(
        local_root=tmp_path / "cluster-shared",
        scope=StorageScope.CLUSTER_SHARED,
    )

    assert (
        StoreCapability.CROSS_NODE_VISIBILITY
        not in cache_output_binding(node_local).required_capabilities
    )
    assert (
        StoreCapability.CROSS_NODE_VISIBILITY
        in cache_output_binding(cluster_shared).required_capabilities
    )


def test_cache_route_is_compiled_and_reused_by_output_router(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    dataset_root = source_root / "dataset"
    cache_root = tmp_path / "cache"
    store_root = tmp_path / "store"
    dataset_root.mkdir(parents=True)
    cache_root.mkdir()
    store_root.mkdir()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "dataset": {
                    "provider": "posix",
                    "root_uri": store_root.resolve().as_uri(),
                    "scope": "node_local",
                }
            },
            "datasets": [
                {
                    "source_root_uri": source_root.resolve().as_uri(),
                    "mirror_root_uri": cache_root.resolve().as_uri(),
                }
            ],
            "cache": {
                "local_root": str(cache_root),
                "scope": "node_local",
            },
        }
    )
    store = PosixArtifactStore(store_root, scope=StorageScope.NODE_LOCAL)
    router = OutputRouter(StoreSet({"dataset": store}, profile=profile))

    first = router.resolve_cache(dataset_root.resolve().as_uri())
    second = router.resolve_cache(dataset_root.resolve().as_uri())

    assert first is not None
    assert second is first
    assert first.root == cache_root / quote(source_root.as_uri(), safe="") / "dataset"
    assert first.relative_key == PurePosixPath(quote(source_root.as_uri(), safe=""), "dataset")
    assert first.binding.kind is OutputKind.CACHE


def test_cache_target_uses_bound_reader_root_below_broader_route(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    input_root = source_root / "Group/InternData-M1"
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": source_root.as_uri(),
                    "scope": "node_local",
                }
            },
            "datasets": [
                {
                    "source_root_uri": source_root.as_uri(),
                    "mirror_root_uri": (tmp_path / "cache").as_uri(),
                }
            ],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    bound = bind_storage_profile_dataset_inputs(profile, (input_root.as_uri(),))
    router = OutputRouter(
        StoreSet(
            {"source": PosixArtifactStore(source_root, scope=StorageScope.NODE_LOCAL)},
            profile=bound,
        )
    )

    target = router.resolve_cache((input_root / "simulated/agilex/1").as_uri())

    assert target is not None
    assert (
        target.root
        == tmp_path / "cache" / quote(input_root.as_uri(), safe="") / "simulated/agilex/1"
    )
    assert target.relative_key == PurePosixPath(
        quote(input_root.as_uri(), safe=""), "simulated/agilex/1"
    )


def test_oss_cache_relative_key_matches_nested_mirror_root(tmp_path: Path) -> None:
    source_root = "oss://bucket/data"
    profile = StorageProfile.from_dict(
        {
            "stores": {"source": {"provider": "aliyun_oss", "root_uri": source_root}},
            "datasets": [{"source_root_uri": source_root + "/AgiBot_World_Beta"}],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    store = OssArtifactStore(source_root, transport=FakeOssTransport())
    target = OutputRouter(StoreSet({"source": store}, profile=profile)).resolve_cache(
        source_root + "/AgiBot_World_Beta/task_327"
    )

    assert target is not None
    assert target.root == tmp_path / "cache/oss%3A%2F%2Fbucket%2Fdata%2FAgiBot_World_Beta/task_327"
    assert target.relative_key == PurePosixPath(
        "oss%3A%2F%2Fbucket%2Fdata%2FAgiBot_World_Beta/task_327"
    )


def test_compile_for_datasets_freezes_sorted_targets_and_relative_keys(tmp_path: Path) -> None:
    root = tmp_path / "datasets"
    first = root / "b"
    second = root / "a"
    first.mkdir(parents=True)
    second.mkdir()
    router = OutputRouter(
        StoreSet({"dataset": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)})
    )

    plan = router.compile_for_datasets((first.resolve().as_uri(), second.resolve().as_uri()))

    assert tuple(item.dataset_uri for item in plan.datasets) == (
        second.resolve().as_uri(),
        first.resolve().as_uri(),
    )
    assert plan.for_dataset(second.resolve().as_uri()).require(
        OutputKind.GOVERNANCE
    ).relative_key == PurePosixPath("a")
    assert plan.to_dict()["datasets"][0]["targets"]["annotation"]["relative_key"] == "a"


def test_compile_for_datasets_rejects_two_datasets_with_one_publication_target(
    tmp_path: Path,
) -> None:
    del tmp_path
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "publication": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://bucket/",
                    "credential_profile": "unused",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "multipart_checkpoint_root": "/tmp/checkpoints",
                        "write_prefixes": ["roboflywheel"],
                    },
                }
            },
            "datasets": [
                {
                    "source_root_uri": "file:///source/a",
                    "publish_root_uri": "oss://bucket/roboflywheel/shared",
                },
                {
                    "source_root_uri": "file:///source/b",
                    "publish_root_uri": "oss://bucket/roboflywheel/shared",
                },
            ],
        }
    )
    router = OutputRouter(
        StoreSet(
            {
                "publication": OssArtifactStore(
                    "oss://bucket/",
                    transport=FakeOssTransport(),
                    write_prefixes=("roboflywheel",),
                )
            },
            profile=profile,
        )
    )

    with pytest.raises(StorageConfigurationError, match="output governance target"):
        router.compile_for_datasets(("file:///source/a", "file:///source/b"))


def test_multi_root_oss_publication_shares_cache_namespace_without_collisions(
    tmp_path: Path,
) -> None:
    source_root = "oss://bucket/data"
    publication_root = "oss://result-bucket/publications"
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {"provider": "aliyun_oss", "root_uri": source_root},
                "publication": {
                    "provider": "aliyun_oss",
                    "root_uri": publication_root,
                },
            },
            "datasets": [
                {"source_root_uri": source_root + "/first"},
                {"source_root_uri": source_root + "/second"},
            ],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    router = OutputRouter(
        StoreSet(
            {
                "source": OssArtifactStore(source_root, transport=FakeOssTransport()),
                "publication": OssArtifactStore(publication_root, transport=FakeOssTransport()),
            },
            profile=profile,
        )
    )
    first = source_root + "/first/dataset-a"
    second = source_root + "/second/dataset-a"
    nested = source_root + "/first/branch/dataset-a"

    plan = router.compile_for_datasets((first, second, nested))
    assert plan.for_dataset(first).require(OutputKind.GOVERNANCE).root_uri == (
        publication_root
        + "/datasets/"
        + quote(quote(source_root + "/first", safe=""), safe="")
        + "/dataset-a"
    )
    assert plan.for_dataset(second).require(OutputKind.GOVERNANCE).root_uri == (
        publication_root
        + "/datasets/"
        + quote(quote(source_root + "/second", safe=""), safe="")
        + "/dataset-a"
    )

    assert len({row.require(OutputKind.GOVERNANCE).root_uri for row in plan.datasets}) == 3
    for uri in (first, second, nested):
        targets = plan.for_dataset(uri)
        assert targets.cache is not None
        expected = join_uri(publication_root, f"datasets/{targets.cache.relative_key}")
        assert targets.require(OutputKind.GOVERNANCE).root_uri == expected
        assert targets.require(OutputKind.ANNOTATION).root_uri == expected


@pytest.mark.parametrize("cache_configured", [False, True])
@pytest.mark.parametrize("relative", ["", "nested/lite"])
@pytest.mark.parametrize(
    "input_root",
    [
        "oss://bucket/input",
        "oss://bucket/" + "long/" * 70 + "root",
        "modelscope://datasets/Team/robot",
        "file:///datasets/robot%20data",
    ],
)
def test_unified_publication_suffix_is_cache_independent_and_portable(
    tmp_path: Path, input_root: str, relative: str, cache_configured: bool
) -> None:
    from recipe.common.storage import DatasetRouteResolver

    publication = tmp_path / "publication"
    config = {
        "stores": {
            "publication": {
                "provider": "posix",
                "root_uri": publication.as_uri(),
                "scope": "cluster_shared",
            }
        },
        "datasets": [{"source_root_uri": input_root}],
        "publication": {"mode": "unified", "store": "publication"},
    }
    if cache_configured:
        config["cache"] = {"local_root": str(tmp_path / "cache"), "scope": "node_local"}
    profile = StorageProfile.from_dict(config)
    resolver = DatasetRouteResolver(profile)
    uri = input_root.rstrip("/") + "/" + relative if relative else input_root
    suffix = resolver.resolve_dataset_relative_path(uri)
    assert len(suffix.parts[0].encode("ascii")) <= 255
    if cache_configured:
        assert suffix == resolver.resolve(uri).mirror_relative_path
    router = OutputRouter(
        StoreSet(
            {
                "publication": PosixArtifactStore(
                    publication, create=True, scope=StorageScope.CLUSTER_SHARED
                )
            },
            profile=profile,
        )
    )
    for kind in (OutputKind.GOVERNANCE, OutputKind.ANNOTATION, OutputKind.DATASET):
        target = router.resolve_dataset(kind, uri, run_id="new-run")
        assert target.root_uri == (publication / "datasets" / suffix / "new-run").as_uri()
    assert not (tmp_path / "cache").exists()


def test_sidecar_rejects_standard_dataset_output_before_execution(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    dataset_root = source_root / "dataset-a"
    dataset_root.mkdir(parents=True)
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": source_root.resolve().as_uri(),
                    "scope": "cluster_shared",
                }
            },
            "datasets": [{"source_root_uri": source_root.resolve().as_uri()}],
            "publication": {"mode": "sidecar"},
        }
    )
    router = OutputRouter(
        StoreSet(
            {
                "source": PosixArtifactStore(
                    source_root,
                    scope=StorageScope.CLUSTER_SHARED,
                )
            },
            profile=profile,
        )
    )

    with pytest.raises(StorageConfigurationError, match="requires.*unified"):
        router.compile_for_datasets(
            (dataset_root.resolve().as_uri(),), include_dataset=True, run_id="run-1"
        )


def test_unified_dataset_outputs_use_distinct_source_relative_roots(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    publication_root = tmp_path / "publication"
    first = source_root / "factory-a" / "dataset"
    second = source_root / "factory-b" / "dataset"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    publication_root.mkdir()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": source_root.resolve().as_uri(),
                    "scope": "cluster_shared",
                },
                "publication": {
                    "provider": "posix",
                    "root_uri": publication_root.resolve().as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [{"source_root_uri": source_root.resolve().as_uri()}],
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    router = OutputRouter(
        StoreSet(
            {
                "source": PosixArtifactStore(
                    source_root,
                    scope=StorageScope.CLUSTER_SHARED,
                ),
                "publication": PosixArtifactStore(
                    publication_root,
                    scope=StorageScope.CLUSTER_SHARED,
                ),
            },
            profile=profile,
        )
    )

    plan = router.compile_for_datasets(
        (first.resolve().as_uri(), second.resolve().as_uri()),
        include_dataset=True,
        run_id="run-1",
    )

    assert (
        plan.for_dataset(first.resolve().as_uri()).require(OutputKind.DATASET).root_uri
        == (
            publication_root
            / "datasets"
            / quote(source_root.as_uri(), safe="")
            / "factory-a/dataset/run-1"
        )
        .resolve()
        .as_uri()
    )
    assert (
        plan.for_dataset(second.resolve().as_uri()).require(OutputKind.DATASET).root_uri
        == (
            publication_root
            / "datasets"
            / quote(source_root.as_uri(), safe="")
            / "factory-b/dataset/run-1"
        )
        .resolve()
        .as_uri()
    )
    for source in (first, second):
        targets = plan.for_dataset(source.resolve().as_uri())
        assert {
            targets.require(kind).root_uri
            for kind in (OutputKind.DATASET, OutputKind.GOVERNANCE, OutputKind.ANNOTATION)
        } == {targets.require(OutputKind.DATASET).root_uri}

    next_run = router.compile_for_datasets(
        (first.resolve().as_uri(),), include_dataset=True, run_id="run-2"
    )
    assert next_run.for_dataset(first.resolve().as_uri()).require(OutputKind.DATASET).root_uri != (
        plan.for_dataset(first.resolve().as_uri()).require(OutputKind.DATASET).root_uri
    )
    governance_only = router.compile_for_datasets((first.resolve().as_uri(),))
    assert (
        governance_only.for_dataset(first.resolve().as_uri())
        .require(OutputKind.GOVERNANCE)
        .root_uri
        == (
            publication_root
            / "datasets"
            / quote(source_root.as_uri(), safe="")
            / "factory-a/dataset"
        )
        .resolve()
        .as_uri()
    )

    nested = first / "run-1" / "child"
    nested.mkdir(parents=True)
    with pytest.raises(StorageConfigurationError, match="overlap"):
        router.compile_for_datasets(
            (first.resolve().as_uri(), nested.resolve().as_uri()),
            include_dataset=True,
            run_id="run-1",
        )


@pytest.mark.parametrize("run_id", [None, "data", "videos", "meta", "../escape", ".hidden"])
def test_derived_dataset_rejects_missing_or_reserved_run_id(
    tmp_path: Path, run_id: str | None
) -> None:
    source_root = tmp_path / "source"
    publication_root = tmp_path / "publication"
    dataset = source_root / "dataset"
    dataset.mkdir(parents=True)
    publication_root.mkdir()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": source_root.as_uri(),
                    "scope": "cluster_shared",
                },
                "publication": {
                    "provider": "posix",
                    "root_uri": publication_root.as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [{"source_root_uri": source_root.as_uri()}],
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    router = OutputRouter(
        StoreSet(
            {
                "source": PosixArtifactStore(source_root, scope=StorageScope.CLUSTER_SHARED),
                "publication": PosixArtifactStore(
                    publication_root, scope=StorageScope.CLUSTER_SHARED
                ),
            },
            profile=profile,
        )
    )

    with pytest.raises(StorageConfigurationError, match="run_id"):
        router.compile_for_datasets((dataset.as_uri(),), include_dataset=True, run_id=run_id)


def test_storage_plan_is_credential_free_and_stable(tmp_path: Path) -> None:
    from recipe.common.storage import StoragePlan

    root = tmp_path / "dataset"
    root.mkdir()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "dataset": {
                    "provider": "posix",
                    "root_uri": root.resolve().as_uri(),
                    "scope": "node_local",
                }
            }
        }
    )
    stores = StoreSet(
        {"dataset": PosixArtifactStore(root, scope=StorageScope.NODE_LOCAL)},
        profile=profile,
    )

    first = StoragePlan.from_stores(stores, source="deployment")
    second = StoragePlan.from_stores(stores, source="deployment")

    assert first.profile_fingerprint == second.profile_fingerprint
    descriptor = first.to_dict()["stores"]["dataset"]
    assert descriptor["name"] == "dataset"
    assert descriptor["provider"] == "posix"
    assert descriptor["root_uri"] == root.resolve().as_uri()
    assert descriptor["canonical_root"] == root.resolve().as_uri()
    assert descriptor["scope"] == "node_local"
    assert descriptor["contract_id"] == "unregistered"
    assert descriptor["implementation_version"] == "unknown"
    assert descriptor["auth_strategy"] == "none"
    assert descriptor["credential_profile"] is None
    assert descriptor["capabilities"] == [
        "atomic_replace",
        "compare_and_swap",
        "exact_key_delete",
        "read_write",
        "readback_verify",
    ]
    assert len(descriptor["policy_fingerprint"]) == 64
    assert len(descriptor["provider_profile_fingerprint"]) == 64
    assert len(descriptor["binding_fingerprint"]) == 64
