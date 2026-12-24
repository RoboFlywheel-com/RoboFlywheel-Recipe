from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote

import pytest

from recipe.common.storage import (
    DatasetRouteResolver,
    DatasetStorageContext,
    OssArtifactStore,
    StorageConfigurationError,
    StorageProfile,
    bind_storage_profile_dataset_inputs,
    dataset_identity_path,
)
from recipe.common.storage.cache.immutable import FrozenCacheObject, ImmutableCacheStore


def _profile(tmp_path: Path) -> StorageProfile:
    return StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": tmp_path.resolve().as_uri(),
                    "scope": "cluster_shared",
                }
            },
            "catalog": {
                "local_root": str(tmp_path / "catalog"),
                "max_bytes": 1000,
            },
            "cache": {
                "scope": "node_local",
                "local_root": str(tmp_path / "cache"),
            },
            "datasets": [
                {
                    "source_root_uri": "file:///datasets",
                    "publish_root_uri": "oss://bucket/org/datasets",
                    "mirror_root_uri": "file:///nas/roboflywheel",
                },
                {
                    "source_root_uri": "file:///datasets/special",
                    "publish_root_uri": "oss://bucket/special",
                },
            ],
        }
    )


def test_storage_profile_parses_unified_cache_catalog_and_dataset_routes(tmp_path: Path) -> None:
    profile = _profile(tmp_path)

    assert profile.cache is not None
    assert profile.catalog is not None
    assert profile.catalog.max_bytes == 1000
    assert profile.datasets[0].source_root_uri == "file:///datasets/special"


def test_dataset_routes_use_longest_prefix_and_preserve_relative_path(tmp_path: Path) -> None:
    resolver = DatasetRouteResolver(_profile(tmp_path))

    regular = resolver.resolve("file:///datasets/robot/set-v3")
    special = resolver.resolve("file:///datasets/special/set-v4")

    assert regular.publish_root_uri == "oss://bucket/org/datasets/robot/set-v3"
    assert regular.mirror_root == Path("/nas/roboflywheel/file%3A%2F%2F%2Fdatasets/robot/set-v3")
    assert regular.identity_path == PurePosixPath("robot/set-v3")
    assert regular.mirror_is_shared is True
    assert special.publish_root_uri == "oss://bucket/special/set-v4"
    assert special.identity_path == PurePosixPath("set-v4")
    assert special.mirror_root == (tmp_path / "cache/file%3A%2F%2F%2Fdatasets%2Fspecial/set-v4")
    assert special.mirror_is_shared is False


def test_oss_dataset_defaults_publish_to_itself_and_uses_dataset_name(tmp_path: Path) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://bucket/org",
                    "credential_profile": "reader",
                    "options": {},
                }
            },
            "cache": {
                "scope": "node_local",
                "local_root": str(tmp_path),
            },
        }
    )

    context = DatasetRouteResolver(profile).resolve("oss://bucket/org/a/set")

    assert context.publish_root_uri == "oss://bucket/org/a/set"
    assert context.identity_path == PurePosixPath("set")
    assert context.catalog_local_run_root(tmp_path / "catalog", "run-1") == (
        tmp_path / "catalog/set/run-1"
    )
    assert context.catalog_publish_run_uri("run-1") == (
        "oss://bucket/org/a/set/roboflywheel/catalogs/run-1"
    )


def test_oss_cache_preserves_input_root_and_reuses_across_runs(
    tmp_path: Path,
) -> None:
    dataset_uri = "oss://bucket/data/AgiBot_World_Beta/task_327"

    def resolve(input_root: str) -> Path:
        profile = StorageProfile.from_dict(
            {
                "stores": {"source": {"provider": "aliyun_oss"}},
                "cache": {
                    "local_root": str(tmp_path / "cache"),
                    "scope": "node_local",
                },
            }
        )
        bound = bind_storage_profile_dataset_inputs(profile, (input_root,))
        assert bound.stores["source"].root_uri == input_root
        return DatasetRouteResolver(bound).resolve(dataset_uri).mirror_root

    first_root = resolve("oss://bucket/data/AgiBot_World_Beta")
    second_root = resolve("oss://bucket/data/AgiBot_World_Beta")
    assert (
        first_root
        == second_root
        == tmp_path / "cache/oss%3A%2F%2Fbucket%2Fdata%2FAgiBot_World_Beta/task_327"
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {"source": {"provider": "aliyun_oss"}},
            "cache": {
                "local_root": str(tmp_path / "cache"),
                "scope": "node_local",
            },
        }
    )
    bound = bind_storage_profile_dataset_inputs(profile, ("oss://bucket/data/Another_Collection",))
    other_root = (
        DatasetRouteResolver(bound)
        .resolve("oss://bucket/data/Another_Collection/task_328")
        .mirror_root
    )
    assert other_root == tmp_path / "cache/oss%3A%2F%2Fbucket%2Fdata%2FAnother_Collection/task_328"
    assert other_root != first_root

    source = FrozenCacheObject(dataset_uri, "meta/info.json", "version-1", 4)
    first_store = ImmutableCacheStore()
    first_store.bind_dataset_view(dataset_uri, first_root)
    assert not first_store.materialize(source, downloader=lambda writer: writer.write(b"data")).hit
    second_store = ImmutableCacheStore()
    second_store.bind_dataset_view(dataset_uri, second_root)
    assert second_store.materialize(
        source, downloader=lambda writer: pytest.fail("cache should hit")
    ).hit


@pytest.mark.parametrize("explicit_mirror", [False, True])
def test_bucket_root_input_uses_encoded_bucket_namespace(
    tmp_path: Path, explicit_mirror: bool
) -> None:
    mirror_base = tmp_path / ("explicit" if explicit_mirror else "cache")
    route = {"source_root_uri": "oss://bucket/"}
    if explicit_mirror:
        route["mirror_root_uri"] = mirror_base.as_uri()
    profile = StorageProfile.from_dict(
        {
            "stores": {"source": {"provider": "aliyun_oss"}},
            "datasets": [route],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    bound = bind_storage_profile_dataset_inputs(profile, ("oss://bucket/",))
    restored = StorageProfile.from_dict(bound.to_dict())
    resolver = DatasetRouteResolver(restored)

    context = resolver.resolve("oss://bucket/group/dataset")

    assert context.mirror_root == mirror_base / "oss%3A%2F%2Fbucket%2F/group/dataset"
    assert context.mirror_relative_path == PurePosixPath("oss%3A%2F%2Fbucket%2F/group/dataset")
    assert context.identity_path == PurePosixPath("group/dataset")
    assert context.publish_root_uri == "oss://bucket/group/dataset"
    assert resolver.resolve("oss://bucket/other/dataset").mirror_root == (
        mirror_base / "oss%3A%2F%2Fbucket%2F/other/dataset"
    )


@pytest.mark.parametrize("unified", [False, True])
def test_bucket_root_collection_uses_stable_identity(tmp_path: Path, unified: bool) -> None:
    profile_dict: dict[str, object] = {
        "stores": {
            "source": {"provider": "aliyun_oss", "root_uri": "oss://bucket/"},
            "publication": {
                "provider": "posix",
                "root_uri": (tmp_path / "publication").as_uri(),
                "scope": "cluster_shared",
            },
        },
        "datasets": [{"source_root_uri": "oss://bucket/"}],
    }
    if unified:
        profile_dict["publication"] = {"mode": "unified", "store": "publication"}
    profile = StorageProfile.from_dict(profile_dict)

    context = DatasetRouteResolver(profile).resolve_collection(("oss://bucket/group/dataset",))

    assert context.source_root_uri == "oss://bucket/"
    assert context.identity_path.as_posix().startswith("collection-")
    assert (
        context.identity_path
        == DatasetRouteResolver(profile)
        .resolve_collection(("oss://bucket/other/dataset",))
        .identity_path
    )
    expected_root = (
        (tmp_path / "publication" / "collections" / context.identity_path.as_posix()).as_uri()
        if unified
        else "oss://bucket/"
    )
    assert context.publish_root_uri == expected_root


def test_oss_cache_path_is_independent_of_input_root_grouping(tmp_path: Path) -> None:
    dataset_uri = "oss://bucket/data/ABC-130k/set"
    first_root = "oss://bucket/data/ABC-130k"
    second_root = "oss://bucket/data/RoboCOIN_lerobot"

    def resolve(roots: tuple[str, ...]) -> DatasetStorageContext:
        profile = StorageProfile.from_dict(
            {
                "stores": {"source": {"provider": "aliyun_oss", "root_uri": "oss://bucket/data"}},
                "datasets": [{"source_root_uri": root} for root in roots],
                "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
            }
        )
        return DatasetRouteResolver(profile).resolve(dataset_uri)

    single = resolve((first_root,))
    multi = resolve((first_root, second_root))
    expected = tmp_path / "cache/oss%3A%2F%2Fbucket%2Fdata%2FABC-130k/set"
    assert single.mirror_root == multi.mirror_root == expected
    assert multi.identity_path == PurePosixPath("set")


def test_multi_root_oss_publication_uses_only_dataset_directory_name() -> None:
    roots = (
        "oss://example-bucket/data/group-a/dataset-a",
        "oss://example-bucket/data/group-b/dataset-b/lerobot",
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {"provider": "aliyun_oss", "root_uri": "oss://example-bucket/data"}
            },
            "datasets": [{"source_root_uri": root} for root in roots],
            "cache": {"local_root": "/cache", "scope": "node_local"},
        }
    )
    resolver = DatasetRouteResolver(profile)

    assert resolver.resolve_identity_path(roots[0]) == PurePosixPath("dataset-a")
    assert resolver.resolve(roots[0]).mirror_root == Path("/cache") / quote(roots[0], safe="")
    nested = roots[0] + "/simulated/robot-a/1"
    assert (
        DatasetRouteResolver(profile).resolve(nested).mirror_root
        == Path("/cache") / quote(roots[0], safe="") / "simulated/robot-a/1"
    )
    assert resolver.resolve_identity_path(
        roots[1] + "/sample_task_001.tar_extracted"
    ) == PurePosixPath("sample_task_001.tar_extracted")


def test_oss_cache_isolates_two_sources_with_same_dataset_name(tmp_path: Path) -> None:
    roots = ("oss://bucket-a/input", "oss://bucket-b/input")
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "first": {"provider": "aliyun_oss", "root_uri": roots[0]},
                "second": {"provider": "aliyun_oss", "root_uri": roots[1]},
            },
            "datasets": [{"source_root_uri": root} for root in roots],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    resolver = DatasetRouteResolver(profile)
    first = resolver.resolve(roots[0] + "/same")
    second = resolver.resolve(roots[1] + "/same")
    assert first.mirror_root == tmp_path / "cache/oss%3A%2F%2Fbucket-a%2Finput/same"
    assert second.mirror_root == tmp_path / "cache/oss%3A%2F%2Fbucket-b%2Finput/same"
    for context, payload in ((first, b"aaaa"), (second, b"bbbb")):
        source = FrozenCacheObject(context.dataset_uri, "data/episode.parquet", "version-1", 4)
        store = ImmutableCacheStore()
        store.bind_dataset_view(context.dataset_uri, context.mirror_root)
        cached = store.materialize(
            source, downloader=lambda writer, data=payload: writer.write(data)
        )
        assert cached.path.read_bytes() == payload
    assert (first.mirror_root / "data/episode.parquet").read_bytes() == b"aaaa"


@pytest.mark.parametrize("encoded_length", [254, 255, 256])
def test_cache_namespace_length_boundary_is_stable_and_creatable(
    tmp_path: Path, encoded_length: int
) -> None:
    base = "oss://bucket/"
    root = base + "a" * (encoded_length - len(quote(base, safe="")))
    profile = StorageProfile.from_dict(
        {
            "stores": {"source": {"provider": "aliyun_oss", "root_uri": root}},
            "datasets": [{"source_root_uri": root}],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    initial = DatasetRouteResolver(profile).resolve(root + "/group/dataset")
    repeated = DatasetRouteResolver(profile).resolve(root + "/group/dataset")
    namespace = initial.mirror_relative_path.parts[0]

    assert initial.mirror_root == repeated.mirror_root
    assert initial.mirror_relative_path.parts[1:] == ("group", "dataset")
    assert len(namespace.encode("ascii")) <= 255
    if encoded_length <= 255:
        assert namespace == quote(root, safe="")
        assert unquote(namespace) == root
    else:
        prefix, digest = namespace.split("@")
        assert len(prefix) <= 190
        assert digest == hashlib.sha256(root.encode()).hexdigest()
    initial.mirror_root.mkdir(parents=True)
    assert initial.mirror_root.is_dir()


@pytest.mark.parametrize("escape_position", [188, 189])
def test_long_cache_namespace_preserves_percent_escapes_and_full_source_identity(
    tmp_path: Path, escape_position: int
) -> None:
    base = "oss://bucket/"
    prefix = base + "a" * (escape_position - len(quote(base, safe="")))
    roots = tuple(
        quote(prefix + "/" + "数据" * 30 + "/" + name, safe=":/") for name in ("first", "second")
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {"source": {"provider": "aliyun_oss", "root_uri": "oss://bucket/"}},
            "datasets": [{"source_root_uri": root} for root in roots],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    resolver = DatasetRouteResolver(profile)
    contexts = [resolver.resolve(root + "/dataset") for root in roots]

    assert contexts[0].mirror_root != contexts[1].mirror_root
    for context in contexts:
        namespace = context.mirror_relative_path.parts[0]
        encoded_prefix, digest = namespace.split("@")
        assert len(namespace.encode("ascii")) <= 255
        assert not re.search(r"%(?:[0-9A-F]?)$", encoded_prefix)
        # Object URIs are canonicalized before the namespace is derived.
        canonical_root = context.dataset_uri.removesuffix("/dataset")
        assert digest == hashlib.sha256(canonical_root.encode()).hexdigest()
        assert (
            DatasetRouteResolver(profile).resolve(context.dataset_uri).mirror_root
            == context.mirror_root
        )


@pytest.mark.parametrize("source_kind", ["oss", "file", "modelscope"])
@pytest.mark.parametrize("explicit_mirror", [False, True])
def test_managed_mirror_preserves_input_root_and_nested_path_for_every_source(
    tmp_path: Path, source_kind: str, explicit_mirror: bool
) -> None:
    roots = {
        "oss": "oss://bucket/data/InternRobotics/InternData-M1",
        "file": (tmp_path / "source/InternData-M1").resolve().as_uri(),
        "modelscope": "modelscope://datasets/Team/InternData-M1",
    }
    input_root = roots[source_kind]
    route: dict[str, str] = {"source_root_uri": input_root}
    mirror_base = tmp_path / ("explicit" if explicit_mirror else "cache")
    if explicit_mirror:
        route["mirror_root_uri"] = mirror_base.resolve().as_uri()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "results": {
                    "provider": "posix",
                    "root_uri": (tmp_path / "results").resolve().as_uri(),
                    "scope": "node_local",
                }
            },
            "datasets": [route],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    resolver = DatasetRouteResolver(profile)
    dataset_uri = input_root + "/simulated/agilex/1"
    context = resolver.resolve(dataset_uri)

    assert context.mirror_root == mirror_base / quote(input_root, safe="") / "simulated/agilex/1"
    assert context.mirror_relative_path == PurePosixPath(
        quote(input_root, safe=""), "simulated/agilex/1"
    )
    assert context.identity_path == PurePosixPath("simulated/agilex/1")
    assert resolver.uses_managed_cache(dataset_uri) is (explicit_mirror or source_kind != "file")


@pytest.mark.parametrize("source_kind", ["oss", "file", "modelscope"])
@pytest.mark.parametrize("explicit_mirror", [False, True])
def test_bound_reader_root_drives_mirror_below_broader_deployment_route(
    tmp_path: Path, source_kind: str, explicit_mirror: bool
) -> None:
    route_roots = {
        "oss": "oss://bucket/data",
        "file": (tmp_path / "source").resolve().as_uri(),
        "modelscope": "modelscope://datasets/Team",
    }
    route_root = route_roots[source_kind]
    input_root = route_root + "/Group/InternData-M1"
    mirror_base = tmp_path / ("explicit" if explicit_mirror else "cache")
    route = {"source_root_uri": route_root}
    if explicit_mirror:
        route["mirror_root_uri"] = mirror_base.as_uri()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "results": {
                    "provider": "posix",
                    "root_uri": (tmp_path / "results").as_uri(),
                    "scope": "node_local",
                }
            },
            "datasets": [route],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    bound = bind_storage_profile_dataset_inputs(profile, (input_root,))
    restored = StorageProfile.from_dict(bound.to_dict())
    dataset_uri = input_root + "/simulated/agilex/1"

    context = DatasetRouteResolver(restored).resolve(dataset_uri)

    assert restored.bound_input_roots == (input_root,)
    assert context.mirror_root == mirror_base / quote(input_root, safe="") / "simulated/agilex/1"
    assert context.mirror_relative_path == PurePosixPath(
        quote(input_root, safe=""), "simulated/agilex/1"
    )
    assert context.identity_path == PurePosixPath("Group/InternData-M1/simulated/agilex/1")
    with pytest.raises(StorageConfigurationError, match="outside bound reader input roots"):
        DatasetRouteResolver(restored).resolve(route_root + "/unrelated")


def test_managed_mirror_keeps_same_dataset_name_under_distinct_parents(tmp_path: Path) -> None:
    root = "oss://bucket/data/InternData-M1"
    profile = StorageProfile.from_dict(
        {
            "stores": {"source": {"provider": "aliyun_oss", "root_uri": root}},
            "datasets": [{"source_root_uri": root}],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    resolver = DatasetRouteResolver(profile)

    agilex = resolver.resolve(root + "/simulated/agilex/1")
    robotiq = resolver.resolve(root + "/simulated/robotiq/1")

    assert agilex.mirror_root == tmp_path / "cache" / quote(root, safe="") / "simulated/agilex/1"
    assert robotiq.mirror_root == tmp_path / "cache" / quote(root, safe="") / "simulated/robotiq/1"


@pytest.mark.parametrize("ancestor_first", [False, True])
def test_managed_mirror_rejects_ancestor_path_collision(
    tmp_path: Path, ancestor_first: bool
) -> None:
    roots = ("oss://bucket-a/input", "oss://bucket-b/input")
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "first": {"provider": "aliyun_oss", "root_uri": roots[0]},
                "second": {"provider": "aliyun_oss", "root_uri": roots[1]},
            },
            "datasets": [{"source_root_uri": root} for root in roots],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    resolver = DatasetRouteResolver(profile)
    first_uri = roots[0] + ("/group" if ancestor_first else "/group/1")
    second_uri = roots[0] + ("/group/1" if ancestor_first else "/group")
    resolver.resolve(first_uri)

    with pytest.raises(StorageConfigurationError, match="mirror mapping collision"):
        resolver.resolve(second_uri)


def test_unrouted_same_basename_datasets_use_distinct_source_namespaces(tmp_path: Path) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": tmp_path.resolve().as_uri(),
                    "scope": "node_local",
                }
            },
            "cache": {
                "scope": "node_local",
                "local_root": str(tmp_path / "cache"),
            },
        }
    )
    resolver = DatasetRouteResolver(profile)

    first = resolver.resolve("file:///a/pusht")

    second = resolver.resolve("file:///b/pusht")
    assert first.mirror_root == tmp_path / "cache/file%3A%2F%2F%2Fa%2Fpusht"
    assert second.mirror_root == tmp_path / "cache/file%3A%2F%2F%2Fb%2Fpusht"


def test_repeated_dataset_resolution_may_reuse_the_same_mirror_root(tmp_path: Path) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": tmp_path.resolve().as_uri(),
                    "scope": "node_local",
                }
            },
            "cache": {
                "scope": "node_local",
                "local_root": str(tmp_path / "cache"),
            },
        }
    )
    resolver = DatasetRouteResolver(profile)

    assert resolver.resolve("file:///a/pusht") == resolver.resolve("file:///a/pusht")


def test_local_dataset_without_publish_mapping_fails_only_when_publish_is_requested(
    tmp_path: Path,
) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": tmp_path.resolve().as_uri(),
                    "scope": "node_local",
                }
            },
            "cache": {
                "scope": "node_local",
                "local_root": str(tmp_path / "cache"),
            },
        }
    )
    context = DatasetRouteResolver(profile).resolve(tmp_path.resolve().as_uri())

    with pytest.raises(StorageConfigurationError, match="no object-store publish root"):
        context.catalog_publish_run_uri("run-1")


def test_dataset_identity_resolution_does_not_require_cache() -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": "file:///datasets",
                    "scope": "cluster_shared",
                }
            },
            "datasets": [
                {
                    "source_root_uri": "file:///datasets",
                    "publish_root_uri": "oss://bucket/datasets",
                }
            ],
        }
    )
    resolver = DatasetRouteResolver(profile)

    assert resolver.resolve_identity_path("file:///datasets/group/pusht") == PurePosixPath(
        "group/pusht"
    )
    with pytest.raises(StorageConfigurationError, match="storage.cache"):
        resolver.resolve("file:///datasets/group/pusht")


def test_dataset_identity_preserves_only_path_below_sidecar_input_root() -> None:
    assert dataset_identity_path(
        "file:///Users/example/data/group/pusht",
        source_root_uri="file:///Users/example/data",
    ) == PurePosixPath("group/pusht")
    assert dataset_identity_path(
        "oss://bucket/path/to/pusht",
        source_root_uri="oss://bucket/path",
    ) == PurePosixPath("to/pusht")
    assert dataset_identity_path("file:///Users/example/data/pusht") == PurePosixPath("pusht")
    assert dataset_identity_path("oss://bucket/path/to/pusht") == PurePosixPath("pusht")


@pytest.mark.parametrize(
    "cache",
    [
        {"scope": "node_local", "local_root": "/cache", "max_bytes": 100, "low_watermark": 0.9},
        {"scope": "node_local", "local_root": "/cache", "max_bytes": 0},
        {"scope": "node_local", "local_root": "/cache", "max_bytes": 100, "mode": "per_media"},
    ],
)
def test_cache_profile_rejects_invalid_policy(cache: dict[str, object], tmp_path: Path) -> None:
    with pytest.raises(StorageConfigurationError):
        StorageProfile.from_dict(
            {
                "stores": {
                    "source": {
                        "provider": "posix",
                        "root_uri": tmp_path.resolve().as_uri(),
                        "scope": "node_local",
                    }
                },
                "cache": cache,
            }
        )


def test_publication_target_falls_back_to_dataset_store_unless_oss_is_required(
    tmp_path: Path,
) -> None:
    from recipe.common.storage import (
        PosixArtifactStore,
        StorageScope,
        StoreProfile,
        StoreSet,
        resolve_dataset_publication_target,
    )

    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    profile = StorageProfile(
        stores={
            "dataset": StoreProfile(
                provider="posix",
                root_uri=dataset_root.as_uri(),
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )
    store = PosixArtifactStore(dataset_root, scope=StorageScope.CLUSTER_SHARED)
    stores = StoreSet({"dataset": store}, profile=profile)

    target = resolve_dataset_publication_target(stores, dataset_root.as_uri())

    assert target.root_uri == dataset_root.as_uri()
    assert target.store_name == "dataset"
    assert target.store is store
    with pytest.raises(StorageConfigurationError, match="no object-store publish root"):
        resolve_dataset_publication_target(
            stores,
            dataset_root.as_uri(),
            require_publish_root=True,
        )


def test_unified_routes_governance_and_catalog_to_run_publication_store(
    tmp_path: Path,
) -> None:
    from recipe.common.storage import (
        PosixArtifactStore,
        StorageScope,
        StoreSet,
        resolve_dataset_publication_target,
    )

    publication_root = tmp_path / "publication"
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://bucket/input",
                    "credential_profile": "reader",
                    "options": {},
                },
                "run_publication": {
                    "provider": "posix",
                    "root_uri": publication_root.resolve().as_uri(),
                    "scope": "cluster_shared",
                    "options": {"create": True},
                },
            },
            "datasets": [
                {
                    "source_root_uri": "oss://bucket/input",
                    "publish_root_uri": "oss://bucket/input",
                }
            ],
            "publication": {
                "mode": "unified",
                "store": "run_publication",
            },
        }
    )
    store = PosixArtifactStore(
        publication_root,
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    stores = StoreSet({"run_publication": store}, profile=profile)

    target = resolve_dataset_publication_target(
        stores,
        "oss://bucket/input/group/dataset-a",
    )
    collection = DatasetRouteResolver(profile).resolve_collection(
        ("oss://bucket/input/group/dataset-a",)
    )

    assert target.store_name == "run_publication"
    assert (
        target.root_uri
        == publication_root.resolve()
        .joinpath("datasets", quote("oss://bucket/input", safe=""), "group/dataset-a")
        .as_uri()
    )
    assert target.store is store
    assert (
        collection.publish_root_uri
        == publication_root.resolve().joinpath("collections/input").as_uri()
    )
    assert (
        collection.catalog_publish_run_uri("run-1")
        == publication_root.resolve()
        .joinpath("collections/input/roboflywheel/catalogs/run-1")
        .as_uri()
    )


def test_unified_routes_annotation_to_run_publication_store(tmp_path: Path) -> None:
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.storage import (
        PosixArtifactStore,
        StorageScope,
        StoreSet,
        resolve_dataset_publication_target,
    )

    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://bucket/input",
                    "credential_profile": "reader",
                    "options": {},
                },
                "run_publication": {
                    "provider": "posix",
                    "root_uri": (tmp_path / "publication").resolve().as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [
                {
                    "source_root_uri": "oss://bucket/input",
                    "publish_root_uri": "oss://bucket/input",
                }
            ],
            "publication": {
                "mode": "unified",
                "store": "run_publication",
            },
        }
    )
    source = OssArtifactStore(
        "oss://bucket/input",
        transport=FakeOssTransport(),
        write_prefixes=("meta/roboflywheel/annotations",),
    )
    store = PosixArtifactStore(
        tmp_path / "publication",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )

    target = resolve_dataset_publication_target(
        StoreSet(
            {"source": source, "run_publication": store},
            profile=profile,
        ),
        "oss://bucket/input/dataset-a",
        publication_kind="annotation",
    )

    assert target.store_name == "run_publication"
    assert target.store is store
    assert (
        target.root_uri
        == (tmp_path / "publication/datasets" / quote("oss://bucket/input", safe="") / "dataset-a")
        .resolve()
        .as_uri()
    )


def test_collection_route_uses_one_input_root_for_all_datasets(tmp_path: Path) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": "file:///datasets",
                    "scope": "cluster_shared",
                }
            },
            "catalog": {"local_root": str(tmp_path / "catalog"), "max_bytes": 1000},
            "datasets": [
                {
                    "source_root_uri": "file:///datasets",
                    "publish_root_uri": "oss://bucket/project/input-root",
                }
            ],
        }
    )

    context = DatasetRouteResolver(profile).resolve_collection(
        ("file:///datasets/group/dataset-a", "file:///datasets/group/dataset-b")
    )

    assert context.source_root_uri == "file:///datasets"
    assert context.publish_root_uri == "oss://bucket/project/input-root"
    assert context.identity_path == PurePosixPath("datasets")
    assert context.catalog_local_run_root(tmp_path / "catalog", "run-1") == (
        tmp_path / "catalog/datasets/run-1"
    )
    assert context.catalog_publish_run_uri("run-1") == (
        "oss://bucket/project/input-root/roboflywheel/catalogs/run-1"
    )


def test_collection_route_rejects_multiple_sidecar_source_roots(tmp_path: Path) -> None:
    resolver = DatasetRouteResolver(_profile(tmp_path))

    with pytest.raises(StorageConfigurationError, match="storage source roots overlap"):
        resolver.resolve_collection(
            ("file:///datasets/dataset-a", "file:///datasets/special/dataset-b")
        )


def test_cross_bucket_collection_has_one_target_and_distinct_dataset_names(
    tmp_path: Path,
) -> None:
    roots = ("oss://bucket-a/input", "oss://bucket-b/input")
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "first": {"provider": "aliyun_oss", "root_uri": roots[0]},
                "second": {"provider": "aliyun_oss", "root_uri": roots[1]},
                "publication": {
                    "provider": "posix",
                    "root_uri": (tmp_path / "publication").as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [{"source_root_uri": root} for root in roots],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    resolver = DatasetRouteResolver(profile)
    datasets = (roots[0] + "/first", roots[1] + "/second")

    first, second = (resolver.resolve(uri) for uri in datasets)
    collection = resolver.resolve_collection(reversed(datasets))

    assert first.identity_path != second.identity_path
    assert first.mirror_root != second.mirror_root
    assert first.identity_path == PurePosixPath("first")
    assert second.identity_path == PurePosixPath("second")
    assert first.mirror_root == tmp_path / "cache/oss%3A%2F%2Fbucket-a%2Finput/first"
    assert second.mirror_root == tmp_path / "cache/oss%3A%2F%2Fbucket-b%2Finput/second"
    assert collection.input_roots == roots
    assert collection.source_root_uri is None
    assert collection.identity_path.as_posix().startswith("collection-")
    assert "/collections/collection-" in collection.publish_root_uri


def test_collection_route_uses_unmapped_local_source_root_for_publication(
    tmp_path: Path,
) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": "file:///datasets",
                    "scope": "cluster_shared",
                }
            },
            "catalog": {"local_root": str(tmp_path / "catalog"), "max_bytes": 1000},
            "datasets": [
                {
                    "source_root_uri": "file:///datasets",
                    "mirror_root_uri": "file:///cache/datasets",
                }
            ],
        }
    )

    context = DatasetRouteResolver(profile).resolve_collection(
        ("file:///datasets/a", "file:///datasets/nested/b")
    )

    assert context.source_root_uri == "file:///datasets"
    assert context.publish_root_uri == "file:///datasets"
    assert context.catalog_publish_run_uri("run-1") == (
        "file:///datasets/roboflywheel/catalogs/run-1"
    )


def test_collection_route_requires_every_dataset_to_match_a_sidecar_root(
    tmp_path: Path,
) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": "file:///datasets",
                    "scope": "cluster_shared",
                }
            },
            "catalog": {"local_root": str(tmp_path / "catalog"), "max_bytes": 1000},
        }
    )

    with pytest.raises(
        StorageConfigurationError, match="not contained by a configured storage root"
    ):
        DatasetRouteResolver(profile).resolve_collection(("file:///datasets/dataset-a",))


def test_posix_dataset_route_can_use_source_directly_without_a_mirror(tmp_path: Path) -> None:
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": "file:///datasets",
                    "scope": "cluster_shared",
                }
            },
            "datasets": [{"source_root_uri": "file:///datasets"}],
            "cache": {
                "scope": "node_local",
                "local_root": str(tmp_path / "cache"),
            },
        }
    )

    route = profile.datasets[0]
    collection = DatasetRouteResolver(profile).resolve_collection(("file:///datasets/dataset-a",))

    assert route.publish_root_uri is None
    assert route.mirror_root_uri is None
    assert collection.source_root_uri == "file:///datasets"
    assert collection.publish_root_uri == "file:///datasets"
