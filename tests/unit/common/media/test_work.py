from __future__ import annotations

import pickle
from pathlib import Path

import pytest
from tests.unit.common.media.test_accessor import _episode, _local_source

from recipe.common.core.work import WorkContext
from recipe.common.media import MediaAccessor
from recipe.common.media.work import WorkMediaBinding, WorkMediaFileStore
from recipe.common.storage import StoreSet
from recipe.common.storage.cache.task_deletion import ClosedWorkDeletionTask


def test_cached_accessor_follows_each_work_and_preserves_source(tmp_path: Path) -> None:
    ref, source = _local_source(tmp_path)
    binding = WorkMediaBinding(tmp_path / "scratch", 2)
    files = WorkMediaFileStore(binding, tmp_path / "old", node_id="node")
    accessor = MediaAccessor(sources=StoreSet({"source": source}), files=files)
    episode = _episode(ref)
    tasks: list[ClosedWorkDeletionTask] = []

    def submit(task, _concurrency):
        tasks.append(task)
        return "accepted"

    paths = []
    for work_id in ("first", "second"):
        with binding.scope(WorkContext("run", work_id, submit)):
            with accessor.acquire(episode, "observation.images.left_wrist") as lease:
                path = lease.path
                assert path.is_file()
                assert path.is_relative_to(tmp_path / "scratch/run/media" / work_id)
            with accessor.acquire(episode, "observation.images.left_wrist") as again:
                assert again.path == path
            assert not episode.media["observation.images.left_wrist"].materializations
            assert not (path.parents[2] / ".work-closed.json").exists()
        assert not episode.media["observation.images.left_wrist"].materializations
        assert episode.media["observation.images.left_wrist"].source_ref == ref
        assert path.is_file(), "handoff must not synchronously delete media"
        paths.append(path)
    assert paths[0] != paths[1]
    assert [t.task_id for t in tasks] == ["first", "second"]
    assert (tmp_path / "source/videos/episode_000000.mp4").is_file()


def test_scope_failure_is_sealed_without_overwriting_original_exception(tmp_path: Path) -> None:
    binding = WorkMediaBinding(tmp_path / "scratch", 1)

    def failed(*_args):
        raise RuntimeError("cleanup unavailable")

    with (
        pytest.raises(ValueError, match="business"),
        binding.scope(WorkContext("run", "work", failed)),
    ):
        assert binding.current is not None
        root = binding.current.directory()
        (root / "partial.download").write_bytes(b"partial")
        raise ValueError("business")
    assert (root / ".work-closed.json").is_file()
    assert (root / "partial.download").is_file()
    assert binding.current is None


def test_binding_is_picklable_after_actor_setup_and_does_not_copy_active_work(
    tmp_path: Path,
) -> None:
    binding = WorkMediaBinding(tmp_path / "scratch", 1)
    with binding.scope(WorkContext("run", "work", lambda *_: "accepted")):
        restored = pickle.loads(pickle.dumps(binding))
        assert restored.current is None
        assert restored.scratch == binding.scratch
    assert not (tmp_path / "scratch").exists(), "no media access must not create directories"


@pytest.mark.parametrize("value", ["../run", "/run", "..", "a\\b"])
def test_work_context_rejects_unsafe_identity(value: str) -> None:
    with pytest.raises(ValueError):
        WorkContext(value, "work", lambda *_: "accepted")


def test_joined_thread_pool_shares_one_private_work_and_does_not_retain_paths(
    tmp_path: Path,
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    ref, source = _local_source(tmp_path)
    binding = WorkMediaBinding(tmp_path / "scratch", 2)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source}),
        files=WorkMediaFileStore(binding, tmp_path / "fallback", node_id="node"),
    )
    tasks, barrier = [], threading.Barrier(8)

    def acquire(_index):
        episode = _episode(ref)
        barrier.wait(2)
        with accessor.acquire(episode, "observation.images.left_wrist") as lease:
            assert lease.path.read_bytes() == b"compressed-video"
        assert not episode.media["observation.images.left_wrist"].materializations
        return lease.path

    with (
        binding.scope(WorkContext("run", "threaded", lambda t, _: tasks.append(t) or "accepted")),
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        paths = list(pool.map(acquire, range(8)))
    assert len(set(paths)) == 1
    assert paths[0].is_relative_to(tmp_path / "scratch/run/media/threaded")
    assert len(tasks) == 1 and not (tmp_path / "fallback").exists()
    assert paths[0].is_file()


def test_ambiguous_foreign_thread_fails_without_fallback_and_explicit_context_works(
    tmp_path: Path,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    from recipe.common.core.errors import ConfigurationError

    binding = WorkMediaBinding(tmp_path / "scratch", 1)
    with (
        binding.scope(WorkContext("run", "outer", lambda *_: "accepted")),
        binding.scope(WorkContext("run", "inner", lambda *_: "accepted")),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        with pytest.raises(ConfigurationError, match="ambiguous Work ownership"):
            pool.submit(lambda: binding.current).result()
        current = pool.submit(copy_context().run, lambda: binding.current).result()
        assert current.context.work_id == "inner"


def test_copied_context_cannot_access_media_after_work_closed(tmp_path: Path) -> None:
    from contextvars import copy_context

    from recipe.common.core.errors import ConfigurationError

    binding = WorkMediaBinding(tmp_path / "scratch", 1)
    with binding.scope(WorkContext("run", "closed", lambda *_: "accepted")):
        context = copy_context()
    with pytest.raises(ConfigurationError, match="outlived its Work"):
        context.run(lambda: binding.current.directory())


@pytest.mark.parametrize(
    "mode", ["dependencies", "keyword", "positional", "override_keyword", "keep_positional"]
)
def test_all_effective_dependency_bindings_enter_private_media_work(
    tmp_path: Path, mode: str
) -> None:
    from functools import partial

    from recipe.common.core.registry import ComponentKind, ComponentRegistry, component
    from recipe.common.core.stage import Stage, StageRole
    from recipe.common.core.work import stage_work_scope

    ref, source = _local_source(tmp_path)
    binding = WorkMediaBinding(tmp_path / "scratch", 1)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source}),
        files=WorkMediaFileStore(binding, tmp_path / "fallback", node_id="node"),
    )

    class Resources:
        def media(self):
            return accessor

        def work_scope(self, context):
            return binding.scope(context)

    class UnusedResources:
        def media(self):
            raise AssertionError("overridden dependency was used")

        def work_scope(self, _context):
            raise AssertionError("overridden dependency scope was used")

    @component(name="probe", kind=ComponentKind.OPERATOR, inject=("media_accessor_factory",))
    class MediaProbe(Stage):
        def __init__(self, media_accessor_factory):
            super().__init__(name="probe", role=StageRole.PROCESSOR)
            self.accessor = media_accessor_factory()

        def process(self, task):
            return task

    resources, unused = Resources(), UnusedResources()
    dependencies = None
    if mode == "dependencies":
        factory = MediaProbe
        dependencies = {"media_accessor_factory": resources.media}
    elif mode in {"keyword", "override_keyword"}:
        factory = partial(
            MediaProbe,
            media_accessor_factory=unused.media if mode == "override_keyword" else resources.media,
        )
        if mode == "override_keyword":
            dependencies = {"media_accessor_factory": resources.media}
    else:
        factory = partial(MediaProbe, resources.media)
        if mode == "keep_positional":
            dependencies = {"media_accessor_factory": unused.media}
    registry = ComponentRegistry()
    registry.register(
        name="probe",
        kind=ComponentKind.OPERATOR,
        factory=factory,
        dependencies=dependencies,
    )
    stage = registry.create("probe", kind=ComponentKind.OPERATOR)
    episode = _episode(ref)
    tasks = []
    with stage_work_scope(
        (stage,),
        run_id="run",
        submit_cleanup=lambda task, _: tasks.append(task) or "accepted",
    ):
        with stage.accessor.acquire(episode, "observation.images.left_wrist") as lease:
            assert lease.path.is_relative_to(tmp_path / "scratch/run/media")
            assert lease.path.read_bytes() == b"compressed-video"
        assert not episode.media["observation.images.left_wrist"].materializations
    assert len(tasks) == 1
    assert (tmp_path / "scratch/run/media" / tasks[0].task_id / ".work-closed.json").is_file()
    assert not (tmp_path / "fallback").exists()


def test_private_copy_does_not_replace_persistent_materialization(tmp_path: Path) -> None:
    ref, source = _local_source(tmp_path)
    binding = WorkMediaBinding(tmp_path / "scratch", 1)
    accessor = MediaAccessor(
        sources=StoreSet({"source": source}),
        files=WorkMediaFileStore(binding, tmp_path / "persistent", node_id="node"),
    )
    episode = _episode(ref)
    with accessor.acquire(episode, "observation.images.left_wrist") as original:
        persistent = original.materialization
    with binding.scope(WorkContext("run", "work", lambda *_: "accepted")):
        with accessor.acquire(episode, "observation.images.left_wrist") as private:
            assert private.path != original.path
        assert episode.media["observation.images.left_wrist"].materializations == (persistent,)
    assert original.path.is_file()
    assert episode.media["observation.images.left_wrist"].materializations == (persistent,)


def test_work_root_rejects_symlink(tmp_path: Path) -> None:
    from recipe.common.storage.cache.types import CacheError

    actual = tmp_path / "actual"
    actual.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(actual, target_is_directory=True)
    binding = WorkMediaBinding(linked, 1)
    with binding.scope(WorkContext("run", "work", lambda *_: "accepted")):
        assert binding.current is not None
        with pytest.raises(CacheError, match="symbolic link"):
            binding.current.directory()
    assert list(actual.iterdir()) == []
