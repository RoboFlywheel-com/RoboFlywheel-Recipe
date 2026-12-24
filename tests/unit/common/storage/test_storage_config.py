from __future__ import annotations

from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.storage import (
    AliyunOss2Transport,
    ArtifactStore,
    CacheMode,
    CacheStorageProfile,
    MappingCredentialResolver,
    OssArtifactStore,
    PosixArtifactStore,
    PublicationMode,
    StorageBackend,
    StorageConfigurationError,
    StorageFactory,
    StorageProfile,
    StorageProviderRegistration,
    StorageProviderRegistry,
    StorageScope,
    StoreProfile,
    TransferBudget,
    TransferStorageProfile,
    bind_storage_profile_dataset_inputs,
    create_default_storage_registry,
    load_storage_profile,
)


def test_storage_profile_preserves_positional_worker_scratch_root(tmp_path: Path) -> None:
    stores = {
        "local": StoreProfile(
            provider="posix", root_uri=tmp_path.as_uri(), scope=StorageScope.NODE_LOCAL
        )
    }
    profile = StorageProfile(
        stores,
        {},
        (),
        (),
        None,
        None,
        None,
        None,
        None,
        TransferStorageProfile(),
        tmp_path / "worker",
    )
    assert profile.worker_scratch_root == tmp_path / "worker"
    assert profile.training is None
    assert StorageProfile.from_dict(profile.to_dict()) == profile


def test_storage_profile_parses_named_posix_oss_and_s3_stores(tmp_path: Path) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "scratch": {
                    "provider": "posix",
                    "root_uri": tmp_path.resolve().as_uri(),
                    "scope": "node_local",
                    "options": {"create": True},
                },
                "artifact": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/project-a",
                    "credential_profile": "artifact-writer",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "multipart_checkpoint_root": "/worker/scratch/oss",
                    },
                },
                "export": {
                    "provider": "s3",
                    "root_uri": "s3://export-bucket/project-a",
                },
            }
        }
    )

    assert profile.stores["scratch"].scope is StorageScope.NODE_LOCAL
    assert profile.stores["artifact"].provider == "aliyun_oss"
    assert profile.stores["export"].root_uri == "s3://export-bucket/project-a"


def test_receipt_store_is_driver_local_or_shared_and_distinct_from_publication(
    tmp_path: Path,
) -> None:
    root = tmp_path.resolve()
    stores = {
        name: {
            "provider": "posix",
            "root_uri": (root / name).as_uri(),
            "scope": "cluster_shared",
        }
        for name in ("publication", "receipts")
    }
    profile = StorageProfile.from_dict(
        {
            "stores": stores,
            "publication": {"mode": "unified", "store": "publication"},
            "receipts": {"store": "receipts"},
        }
    )
    assert profile.receipts is not None
    assert profile.to_dict()["receipts"] == {"store": "receipts"}
    with pytest.raises(StorageConfigurationError, match="separate"):
        StorageProfile.from_dict(
            {
                "stores": stores,
                "publication": {"mode": "unified", "store": "publication"},
                "receipts": {"store": "publication"},
            }
        )
    stores["receipts"]["scope"] = "node_local"
    local = StorageProfile.from_dict({"stores": stores, "receipts": {"store": "receipts"}})
    assert local.stores["receipts"].scope is StorageScope.NODE_LOCAL


def test_manifest_store_is_driver_local_or_shared_and_distinct(tmp_path: Path) -> None:
    stores = {
        name: {
            "provider": "posix",
            "root_uri": (tmp_path / name).resolve().as_uri(),
            "scope": "cluster_shared",
        }
        for name in ("publication", "receipts", "manifests")
    }
    raw = {
        "stores": stores,
        "publication": {"mode": "unified", "store": "publication"},
        "receipts": {"store": "receipts"},
        "manifests": {"store": "manifests"},
    }
    assert StorageProfile.from_dict(raw).to_dict()["manifests"] == {"store": "manifests"}
    with pytest.raises(StorageConfigurationError, match="must differ"):
        StorageProfile.from_dict({**raw, "manifests": {"store": "receipts"}})
    stores["manifests"]["scope"] = "node_local"
    assert StorageProfile.from_dict(raw).stores["manifests"].scope is StorageScope.NODE_LOCAL


def test_oss_receipt_write_prefix_is_checked_before_execution() -> None:
    stores = {
        name: {
            "provider": "aliyun_oss",
            "root_uri": f"oss://bucket/project/{name}",
            "scope": "service_shared",
            "options": {},
        }
        for name in ("receipts", "manifests")
    }
    raw = {
        "stores": stores,
        "receipts": {"store": "receipts"},
        "manifests": {"store": "manifests"},
    }
    with pytest.raises(StorageConfigurationError, match="receipts.store OSS write_prefixes"):
        StorageProfile.from_dict(raw)
    stores["receipts"]["options"] = {"write_prefixes": ["govern"]}
    assert StorageProfile.from_dict(raw).receipts is not None
    store = OssArtifactStore(
        "oss://bucket/project/receipts", transport=FakeOssTransport(), write_prefixes=("govern",)
    )
    assert store.write_prefixes == ("govern",)
    stores["manifests"]["options"] = {"write_prefixes": ["meta/roboflywheel"]}
    with pytest.raises(StorageConfigurationError, match="manifests.store OSS write_prefixes"):
        StorageProfile.from_dict(raw)


def test_cache_mode_defaults_to_run_scoped_and_rejects_unknown(tmp_path: Path) -> None:
    profile = CacheStorageProfile.from_dict(
        {"local_root": str(tmp_path / "cache"), "scope": "node_local"}
    )
    assert profile.mode is CacheMode.RUN_SCOPED
    assert profile.to_dict()["mode"] == "run_scoped"
    assert profile.delete_concurrency == 8
    configured = CacheStorageProfile.from_dict(
        {"local_root": str(tmp_path / "cache"), "scope": "node_local", "delete_concurrency": 3}
    )
    assert configured.to_dict()["delete_concurrency"] == 3
    for invalid in (0, -1, True, "8"):
        with pytest.raises(StorageConfigurationError, match="delete_concurrency"):
            CacheStorageProfile.from_dict(
                {
                    "local_root": str(tmp_path / "cache"),
                    "scope": "node_local",
                    "delete_concurrency": invalid,
                }
            )
    with pytest.raises(StorageConfigurationError, match="cache.mode"):
        CacheStorageProfile.from_dict(
            {"local_root": str(tmp_path / "cache"), "scope": "node_local", "mode": "auto"}
        )


def test_non_secret_option_names_are_not_rejected_by_substring() -> None:
    profile = StoreProfile(
        provider="future_object",
        root_uri="blobx://bucket/root",
        options={"signature_version": "v4", "tokenizer_path": "models/tokenizer"},
    )
    assert profile.options["signature_version"] == "v4"
    for option in ("client_secret", "credential_file"):
        with pytest.raises(StorageConfigurationError, match="credential material"):
            StoreProfile(
                provider="future_object",
                root_uri="blobx://bucket/root",
                options={option: "secret"},
            )


def test_storage_profile_parses_and_snapshots_effective_transfer_limits(tmp_path: Path) -> None:
    transfer = {
        "max_concurrent_requests": 12,
        "max_concurrent_upload_requests": 6,
        "max_transfer_workers": 10,
        "max_pending_transfers": 20,
        "multipart_download_threshold_bytes": 1024,
        "download_part_size_bytes": 512,
        "max_download_parts_per_object": 3,
        "multipart_upload_threshold_bytes": 2048,
        "multipart_upload_threads": 3,
    }
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "scratch": {
                    "provider": "posix",
                    "root_uri": tmp_path.resolve().as_uri(),
                    "scope": "node_local",
                }
            },
            "transfer": transfer,
        }
    )

    assert profile.transfer == TransferStorageProfile(**transfer)
    assert profile.to_dict()["transfer"] == transfer
    assert StorageProfile.from_dict(profile.to_dict()) == profile


@pytest.mark.parametrize(
    "transfer",
    (
        {"max_concurrent_requests": 0},
        {"max_concurrent_requests": 33},
        {"max_concurrent_requests": 4, "max_concurrent_upload_requests": 5},
        {"max_transfer_workers": 33, "max_pending_transfers": 33},
        {"max_transfer_workers": 4, "max_pending_transfers": 3},
        {"max_concurrent_requests": 3, "max_download_parts_per_object": 4},
        {"multipart_upload_threshold_bytes": 0},
        {"max_concurrent_upload_requests": 4, "multipart_upload_threads": 5},
        {"max_concurrent_upload_requests": 9, "multipart_upload_threads": 9},
        {"max_transfer_workers": True},
        {"unexpected": 1},
    ),
)
def test_storage_profile_rejects_invalid_transfer_limits(
    tmp_path: Path, transfer: dict[str, object]
) -> None:
    with pytest.raises(StorageConfigurationError, match="storage.transfer"):
        StorageProfile.from_dict(
            {
                "stores": {
                    "scratch": {
                        "provider": "posix",
                        "root_uri": tmp_path.resolve().as_uri(),
                        "scope": "node_local",
                    }
                },
                "transfer": transfer,
            }
        )


def test_object_store_template_binds_recipe_dataset_input() -> None:
    template = StorageProfile.from_dict(
        {
            "stores": {
                "artifact": {
                    "provider": "aliyun_oss",
                    "credential_profile": "oss-writer",
                    "options": {},
                }
            }
        }
    )

    profile = bind_storage_profile_dataset_inputs(
        template,
        ["oss://artifact-bucket/project-a"],
    )

    assert template.stores["artifact"].root_uri is None
    assert "root_uri" not in template.to_dict()["stores"]["artifact"]
    assert profile.stores["artifact"].root_uri == "oss://artifact-bucket/project-a"
    assert [route.to_dict() for route in profile.datasets] == [
        {
            "source_root_uri": "oss://artifact-bucket/project-a",
        }
    ]


def test_object_store_template_uses_common_recipe_dataset_prefix() -> None:
    template = StorageProfile.from_dict(
        {"stores": {"artifact": {"provider": "aliyun_oss", "options": {}}}}
    )

    profile = bind_storage_profile_dataset_inputs(
        template,
        [
            "oss://artifact-bucket/project-a/dataset-1",
            "oss://artifact-bucket/project-a/dataset-2",
        ],
    )

    assert profile.stores["artifact"].root_uri == "oss://artifact-bucket/project-a"
    assert [route.source_root_uri for route in profile.datasets] == [
        "oss://artifact-bucket/project-a/dataset-1",
        "oss://artifact-bucket/project-a/dataset-2",
    ]


def test_dataset_route_without_source_rejects_multiple_inputs() -> None:
    template = StorageProfile.from_dict(
        {
            "stores": {"artifact": {"provider": "aliyun_oss", "options": {}}},
            "datasets": [{"publish_root_uri": "oss://artifact-bucket/governance"}],
        }
    )

    with pytest.raises(StorageConfigurationError, match="explicit storage.datasets"):
        bind_storage_profile_dataset_inputs(
            template,
            [
                "oss://artifact-bucket/project-a/dataset-1",
                "oss://artifact-bucket/project-a/dataset-2",
            ],
        )

    assert template.to_dict()["datasets"] == [
        {"publish_root_uri": "oss://artifact-bucket/governance"}
    ]


def test_dataset_route_without_source_rejects_inputs_without_common_bucket() -> None:
    template = StorageProfile.from_dict(
        {
            "stores": {"artifact": {"provider": "aliyun_oss", "options": {}}},
            "datasets": [{"publish_root_uri": "oss://artifact-bucket/governance"}],
        }
    )

    with pytest.raises(StorageConfigurationError, match="one scheme and bucket"):
        bind_storage_profile_dataset_inputs(
            template,
            ["oss://artifact-bucket/dataset-1", "oss://other-bucket/dataset-2"],
        )


def test_dataset_route_without_source_requires_inputs_and_unambiguous_route() -> None:
    template = StorageProfile.from_dict(
        {
            "stores": {
                "artifact": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/project-a",
                    "options": {},
                }
            },
            "datasets": [{"publish_root_uri": "oss://artifact-bucket/governance"}],
        }
    )

    with pytest.raises(StorageConfigurationError, match="dataset input URIs are required"):
        bind_storage_profile_dataset_inputs(template, [])
    with pytest.raises(StorageConfigurationError, match="only configured route"):
        StorageProfile.from_dict(
            {
                "stores": {
                    "artifact": {
                        "provider": "aliyun_oss",
                        "root_uri": "oss://artifact-bucket/project-a",
                        "options": {},
                    }
                },
                "datasets": [
                    {"publish_root_uri": "oss://artifact-bucket/governance"},
                    {
                        "source_root_uri": "oss://artifact-bucket/project-b",
                        "publish_root_uri": "oss://artifact-bucket/project-b",
                    },
                ],
            }
        )


def test_object_store_template_binds_dataset_input_with_trailing_slash() -> None:
    template = StorageProfile.from_dict(
        {"stores": {"artifact": {"provider": "aliyun_oss", "options": {}}}}
    )

    profile = bind_storage_profile_dataset_inputs(
        template,
        ["oss://artifact-bucket/project-a/"],
    )

    assert profile.stores["artifact"].root_uri == "oss://artifact-bucket/project-a"
    assert [route.source_root_uri for route in profile.datasets] == [
        "oss://artifact-bucket/project-a"
    ]


def test_object_store_template_rejects_incompatible_recipe_dataset_inputs() -> None:
    template = StorageProfile.from_dict(
        {"stores": {"artifact": {"provider": "aliyun_oss", "options": {}}}}
    )

    with pytest.raises(StorageConfigurationError, match="one scheme and bucket"):
        bind_storage_profile_dataset_inputs(
            template,
            [
                "oss://artifact-bucket/project-a",
                "oss://other-bucket/project-b",
            ],
        )


def test_cross_bucket_inputs_bind_explicit_routes_without_a_common_root() -> None:
    roots = ("oss://bucket-a/input", "oss://bucket-b/archive")
    template = StorageProfile.from_dict(
        {
            "stores": {
                "first": {"provider": "aliyun_oss", "root_uri": roots[0]},
                "second": {"provider": "aliyun_oss", "root_uri": roots[1]},
            },
            "datasets": [{"source_root_uri": root} for root in roots],
        }
    )

    bound = bind_storage_profile_dataset_inputs(template, reversed(roots))

    assert {route.source_root_uri for route in bound.datasets} == set(roots)
    with pytest.raises(StorageConfigurationError, match="must match reader.paths"):
        bind_storage_profile_dataset_inputs(template, [roots[0], "oss://bucket-b/other"])


def test_cross_bucket_inputs_require_explicit_dataset_routes() -> None:
    roots = ("oss://bucket-a/input", "oss://bucket-b/archive")
    template = StorageProfile.from_dict(
        {
            "stores": {
                "first": {"provider": "aliyun_oss", "root_uri": roots[0]},
                "second": {"provider": "aliyun_oss", "root_uri": roots[1]},
            }
        }
    )

    with pytest.raises(StorageConfigurationError, match="require explicit storage.datasets"):
        bind_storage_profile_dataset_inputs(template, roots)


def test_single_input_keeps_only_matching_explicit_route() -> None:
    roots = ("oss://bucket-a/input", "oss://bucket-b/archive")
    template = StorageProfile.from_dict(
        {
            "stores": {
                "first": {"provider": "aliyun_oss", "root_uri": roots[0]},
                "second": {"provider": "aliyun_oss", "root_uri": roots[1]},
            },
            "datasets": [{"source_root_uri": root} for root in roots],
        }
    )

    bound = bind_storage_profile_dataset_inputs(template, [roots[0]])

    assert [route.source_root_uri for route in bound.datasets] == [roots[0]]
    assert len(template.datasets) == 2


def test_dataset_input_roots_reject_nested_paths() -> None:
    template = StorageProfile.from_dict(
        {"stores": {"source": {"provider": "aliyun_oss", "root_uri": "oss://bucket/"}}}
    )

    with pytest.raises(StorageConfigurationError, match="input roots overlap"):
        bind_storage_profile_dataset_inputs(
            template, ["oss://bucket/input", "oss://bucket/input/dataset"]
        )


def test_storage_factory_rejects_unbound_store_template() -> None:
    template = StorageProfile.from_dict(
        {"stores": {"artifact": {"provider": "aliyun_oss", "options": {}}}}
    )

    with pytest.raises(StorageConfigurationError, match="bound to root_uri.*artifact"):
        StorageFactory(create_default_storage_registry()).build(template)


def test_posix_store_template_binds_recipe_dataset_input(tmp_path: Path) -> None:
    dataset_root = (tmp_path / "datasets").resolve()
    dataset_root.mkdir()
    template = StorageProfile.from_dict(
        {
            "stores": {
                "datasets": {
                    "provider": "posix",
                    "scope": "cluster_shared",
                    "options": {"create": False},
                }
            }
        }
    )

    profile = bind_storage_profile_dataset_inputs(template, [str(dataset_root)])

    assert template.stores["datasets"].root_uri is None
    assert profile.stores["datasets"].root_uri == dataset_root.as_uri()
    assert [route.source_root_uri for route in profile.datasets] == [dataset_root.as_uri()]


def test_posix_store_template_rejects_object_dataset_input() -> None:
    template = StorageProfile.from_dict(
        {
            "stores": {
                "datasets": {
                    "provider": "posix",
                    "scope": "cluster_shared",
                }
            }
        }
    )

    with pytest.raises(StorageConfigurationError, match="filesystem paths or file://"):
        bind_storage_profile_dataset_inputs(template, ["oss://bucket/dataset"])


def test_storage_profile_parses_unified_publication_store(tmp_path: Path) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/input",
                    "credential_profile": "reader",
                    "options": {},
                },
                "run_publication": {
                    "provider": "posix",
                    "root_uri": (tmp_path / "publication").resolve().as_uri(),
                    "scope": "cluster_shared",
                    "options": {"create": True},
                },
            },
            "publication": {
                "mode": "unified",
                "store": "run_publication",
            },
            "worker_scratch_root": str(tmp_path / "worker-scratch"),
        }
    )

    assert profile.publication is not None
    assert profile.publication.mode is PublicationMode.UNIFIED
    assert profile.publication.store == "run_publication"
    assert profile.worker_scratch_root == tmp_path / "worker-scratch"
    assert StorageProfile.from_dict(profile.to_dict()) == profile
    assert profile.to_dict()["publication"] == {
        "annotation_formats": ["parquet", "jsonl"],
        "mode": "unified",
        "store": "run_publication",
    }


def test_publication_defaults_to_sidecar_and_rejects_legacy_oss(tmp_path: Path) -> None:
    base = {
        "stores": {
            "source": {
                "provider": "posix",
                "root_uri": tmp_path.resolve().as_uri(),
                "scope": "cluster_shared",
            }
        }
    }

    profile = StorageProfile.from_dict({**base, "publication": {}})

    assert profile.publication is not None
    assert profile.publication.mode is PublicationMode.SIDECAR
    assert profile.publication.governance_format is None
    assert profile.to_dict()["publication"] == {
        "annotation_formats": ["parquet", "jsonl"],
        "mode": "sidecar",
    }
    explicit_format = StorageProfile.from_dict(
        {**base, "publication": {"governance_format": "jsonl"}}
    )
    assert explicit_format.to_dict()["publication"]["governance_format"] == "jsonl"
    assert StorageProfile.from_dict(explicit_format.to_dict()) == explicit_format

    parquet_only = StorageProfile.from_dict(
        {**base, "publication": {"annotation_formats": ["parquet"]}}
    )
    assert parquet_only.publication is not None
    assert parquet_only.publication.annotation_formats == ("parquet",)

    with pytest.raises(StorageConfigurationError, match="must include authoritative parquet"):
        StorageProfile.from_dict({**base, "publication": {"annotation_formats": ["jsonl"]}})

    with pytest.raises(StorageConfigurationError, match="sidecar or unified"):
        StorageProfile.from_dict({**base, "publication": {"mode": "oss"}})
    with pytest.raises(StorageConfigurationError, match="replaced by 'sidecar'"):
        StorageProfile.from_dict({**base, "publication": {"mode": "configured"}})
    with pytest.raises(StorageConfigurationError, match="replaced by 'unified'"):
        StorageProfile.from_dict({**base, "publication": {"mode": "local_only"}})
    with pytest.raises(StorageConfigurationError, match="local_store.*store.*unified"):
        StorageProfile.from_dict(
            {
                **base,
                "publication": {
                    "mode": "unified",
                    "local_store": "source",
                },
            }
        )


def test_unified_publication_requires_a_configured_store(tmp_path: Path) -> None:
    with pytest.raises(StorageConfigurationError, match="name a configured Store"):
        StorageProfile.from_dict(
            {
                "stores": {
                    "source": {
                        "provider": "s3",
                        "root_uri": "s3://artifact-bucket/input",
                    }
                },
                "publication": {
                    "mode": "unified",
                    "store": "missing",
                },
            }
        )

    object_profile = StorageProfile.from_dict(
        {
            "stores": {
                "publication": {
                    "provider": "s3",
                    "root_uri": "s3://artifact-bucket/output",
                    "scope": "service_shared",
                }
            },
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    assert object_profile.publication is not None
    assert object_profile.publication.store == "publication"

    local_profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": (tmp_path / "publication").resolve().as_uri(),
                    "scope": "node_local",
                }
            },
            "publication": {
                "mode": "unified",
                "store": "source",
            },
        }
    )
    assert local_profile.stores["source"].scope is StorageScope.NODE_LOCAL


def test_cache_scope_is_required_for_mapping_and_direct_construction(tmp_path: Path) -> None:
    with pytest.raises(StorageConfigurationError, match="storage.cache.scope is required"):
        StorageProfile.from_dict(
            {
                "stores": {
                    "scratch": {
                        "provider": "posix",
                        "root_uri": tmp_path.resolve().as_uri(),
                        "scope": "node_local",
                    }
                },
                "cache": {
                    "local_root": str(tmp_path / "cache"),
                },
            }
        )

    with pytest.raises(TypeError, match="scope"):
        CacheStorageProfile(  # type: ignore[call-arg]
            local_root=tmp_path / "cache",
        )


def test_storage_profile_rejects_provider_uri_mismatch_and_embedded_secrets() -> None:
    with pytest.raises(StorageConfigurationError, match="requires a s3://"):
        StoreProfile.from_dict({"provider": "s3", "root_uri": "oss://artifact-bucket/root"})
    with pytest.raises(StorageConfigurationError, match="credential material"):
        StoreProfile.from_dict(
            {
                "provider": "s3",
                "root_uri": "s3://artifact-bucket/root",
                "options": {"secret_access_key": "must-not-persist"},
            }
        )


def test_storage_profile_rejects_unknown_fields() -> None:
    with pytest.raises(StorageConfigurationError, match="storage profile has unknown fields"):
        StorageProfile.from_dict({"stores": {}, "backend": "s3"})
    with pytest.raises(StorageConfigurationError, match="store profile has unknown fields"):
        StoreProfile.from_dict(
            {
                "provider": "s3",
                "root_uri": "s3://artifact-bucket/root",
                "endpoint_url": "https://s3.example.invalid",
            }
        )


def test_load_storage_profile_reads_only_deployment_storage_section(tmp_path: Path) -> None:
    config = tmp_path / "deployment.yaml"
    root = (tmp_path / "scratch").resolve()
    config.write_text(
        "storage:\n"
        "  stores:\n"
        "    scratch:\n"
        "      provider: posix\n"
        f"      root_uri: {root.as_uri()}\n"
        "      scope: node_local\n"
        "      options:\n"
        "        create: true\n",
        encoding="utf-8",
    )

    profile = load_storage_profile(config)

    assert profile.stores["scratch"].provider == "posix"


def test_registry_rejects_duplicate_and_unknown_provider() -> None:
    registry = StorageProviderRegistry()

    def build(
        profile: StoreProfile, credentials: object, transfer_budget: TransferBudget
    ) -> ArtifactStore:
        del profile, credentials, transfer_budget
        raise AssertionError("not called")

    registry.register(
        StorageProviderRegistration(
            name="custom",
            uri_schemes=frozenset({"file"}),
            backend=StorageBackend.POSIX,
            contract_id="test.custom.v1",
            implementation_version="1",
            build=build,
        )
    )
    with pytest.raises(StorageConfigurationError, match="already registered"):
        registry.register(
            StorageProviderRegistration(
                name="custom",
                uri_schemes=frozenset({"file"}),
                backend=StorageBackend.POSIX,
                contract_id="test.custom.v1",
                implementation_version="1",
                build=build,
            )
        )
    registry.freeze()
    with pytest.raises(StorageConfigurationError, match="unknown storage provider"):
        registry.build(
            StoreProfile(provider="missing", root_uri="s3://artifact-bucket/root"),
            MappingCredentialResolver({}),
            TransferBudget(TransferStorageProfile()),
        )


def test_storage_factory_injects_one_shared_transfer_budget_into_all_providers(
    tmp_path: Path,
) -> None:
    observed: list[TransferBudget] = []
    registry = StorageProviderRegistry()

    def build(
        profile: StoreProfile, credentials: object, transfer_budget: TransferBudget
    ) -> ArtifactStore:
        del credentials
        observed.append(transfer_budget)
        assert profile.root_uri is not None
        assert profile.scope is not None
        return PosixArtifactStore(
            Path(profile.root_uri.removeprefix("file://")), scope=profile.scope, create=True
        )

    registry.register(
        StorageProviderRegistration(
            name="custom",
            uri_schemes=frozenset({"file"}),
            backend=StorageBackend.POSIX,
            contract_id="test.custom.v1",
            implementation_version="1",
            build=build,
        )
    )
    registry.freeze()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "first": {
                    "provider": "custom",
                    "root_uri": (tmp_path / "first").resolve().as_uri(),
                    "scope": "node_local",
                },
                "second": {
                    "provider": "custom",
                    "root_uri": (tmp_path / "second").resolve().as_uri(),
                    "scope": "node_local",
                },
            }
        }
    )

    stores = StorageFactory(registry).build(profile)

    assert stores.transfer_budget is not None
    assert observed == [stores.transfer_budget, stores.transfer_budget]


def test_aliyun_factory_passes_multipart_upload_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def build_transport(cls: type[AliyunOss2Transport], **kwargs: object) -> FakeOssTransport:
        del cls
        captured.update(kwargs)
        return FakeOssTransport()

    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(build_transport),
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "artifact": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/root",
                    "credential_profile": "oss-writer",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "multipart_checkpoint_root": str(tmp_path / "checkpoints"),
                    },
                }
            },
            "transfer": {"multipart_upload_threshold_bytes": 32 * 1024 * 1024},
        }
    )
    factory = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver(
            {
                "oss-writer": {
                    "access_key_id": "test-id",
                    "access_key_secret": "test-secret",
                }
            }
        ),
    )

    factory.build(profile)

    assert captured["multipart_threshold_bytes"] == 32 * 1024 * 1024


def test_aliyun_factory_rejects_legacy_multipart_thread_store_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(lambda cls, **kwargs: FakeOssTransport()),
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "artifact": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/root",
                    "credential_profile": "oss-writer",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "multipart_checkpoint_root": str(tmp_path / "checkpoints"),
                        "multipart_num_threads": 2,
                    },
                }
            }
        }
    )
    factory = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver(
            {
                "oss-writer": {
                    "access_key_id": "test-id",
                    "access_key_secret": "test-secret",
                }
            }
        ),
    )

    with pytest.raises(StorageConfigurationError, match="multipart_num_threads"):
        factory.build(profile)


def test_default_factory_switches_backends_from_configuration_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(lambda cls, **kwargs: FakeOssTransport()),
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "scratch": {
                    "provider": "posix",
                    "root_uri": (tmp_path / "scratch").resolve().as_uri(),
                    "scope": "node_local",
                    "options": {"create": True},
                },
                "artifact": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/root",
                    "credential_profile": "oss-writer",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "multipart_checkpoint_root": str(tmp_path / "oss-checkpoints"),
                    },
                },
            }
        }
    )
    factory = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver(
            {
                "oss-writer": {
                    "access_key_id": "test-id",
                    "access_key_secret": "test-secret",
                }
            }
        ),
    )

    stores = factory.build(profile)

    assert isinstance(stores.require("scratch"), PosixArtifactStore)
    artifact_store = stores.require("artifact")
    assert isinstance(artifact_store, OssArtifactStore)
    assert artifact_store.write_prefixes == ("roboflywheel", "meta/roboflywheel")
    assert artifact_store.write_prefix_mode == "store_relative"
    with pytest.raises(StorageConfigurationError, match="required named store"):
        stores.require("snapshot")


def test_unified_aliyun_publication_store_gets_anchored_write_fence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(lambda cls, **kwargs: FakeOssTransport()),
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "publication": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/results",
                    "credential_profile": "oss-writer",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "multipart_checkpoint_root": str(tmp_path / "oss-checkpoints"),
                    },
                }
            },
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    factory = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver(
            {
                "oss-writer": {
                    "access_key_id": "test-id",
                    "access_key_secret": "test-secret",
                }
            }
        ),
    )

    configured = profile.stores["publication"]
    store = factory.build(profile).require("publication")

    assert configured.options["write_prefix_mode"] == "store_relative"
    assert configured.options["write_prefixes"] == [
        "datasets",
        "collections",
        "roboflywheel/operators",
    ]
    assert isinstance(store, OssArtifactStore)
    assert store.write_prefix_mode == "store_relative"
    assert store.write_prefixes == ("datasets", "collections", "roboflywheel/operators")
    from recipe.common.media._artifacts import publish_operator_files

    trace = tmp_path / "trace.mp4"
    trace.write_bytes(b"trace")
    files = publish_operator_files({"trace.mp4": trace}, store)
    assert files[0]["artifact_ref"]["location"]["uri"].startswith(
        "oss://artifact-bucket/results/roboflywheel/operators/"
    )


def test_aliyun_factory_passes_dataset_relative_write_prefix_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(lambda cls, **kwargs: FakeOssTransport()),
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "artifact": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/input-root",
                    "credential_profile": "oss-writer",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "multipart_checkpoint_root": str(tmp_path / "oss-checkpoints"),
                        "write_prefix_mode": "dataset_relative",
                        "write_prefixes": ["meta/roboflywheel/governance"],
                    },
                }
            }
        }
    )
    factory = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver(
            {
                "oss-writer": {
                    "access_key_id": "test-id",
                    "access_key_secret": "test-secret",
                }
            }
        ),
    )

    store = factory.build(profile).require("artifact")

    assert isinstance(store, OssArtifactStore)
    assert store.write_prefix_mode == "dataset_relative"


def test_aliyun_factory_rejects_invalid_write_prefix_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(lambda cls, **kwargs: FakeOssTransport()),
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "artifact": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/input-root",
                    "credential_profile": "oss-writer",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "multipart_checkpoint_root": str(tmp_path / "oss-checkpoints"),
                        "write_prefix_mode": "recursive",
                        "write_prefixes": ["meta/roboflywheel/governance"],
                    },
                }
            }
        }
    )
    factory = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver(
            {
                "oss-writer": {
                    "access_key_id": "test-id",
                    "access_key_secret": "test-secret",
                }
            }
        ),
    )

    with pytest.raises(StorageConfigurationError, match="write_prefix_mode"):
        factory.build(profile)


@pytest.mark.parametrize(
    "write_prefixes",
    [None, "meta/roboflywheel/governance", [""]],
)
def test_aliyun_factory_rejects_invalid_write_prefixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_prefixes: object,
) -> None:
    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(lambda cls, **kwargs: FakeOssTransport()),
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "artifact": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://artifact-bucket/root",
                    "credential_profile": "oss-writer",
                    "options": {
                        "endpoint": "https://oss.example.invalid",
                        "conditional_replace": True,
                        "multipart_checkpoint_root": str(tmp_path / "oss-checkpoints"),
                        "write_prefixes": write_prefixes,
                    },
                }
            }
        }
    )
    factory = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver(
            {
                "oss-writer": {
                    "access_key_id": "test-id",
                    "access_key_secret": "test-secret",
                }
            }
        ),
    )

    with pytest.raises(StorageConfigurationError, match="write_prefixes"):
        factory.build(profile)


def test_s3_provider_is_parseable_but_not_registered() -> None:
    profile = StorageProfile.from_dict(
        {"stores": {"export": {"provider": "s3", "root_uri": "s3://export-bucket/root"}}}
    )

    with pytest.raises(StorageConfigurationError, match="unknown storage provider 's3'"):
        StorageFactory(create_default_storage_registry()).build(profile)
