from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import pytest

from recipe.common.core import (
    ConfigurationError,
    ContractError,
    DataInvariantError,
    DatasetManifest,
    DatasetTaskPlan,
)
from recipe.common.storage import ArtifactStore
from recipe.govern.vector.faiss_index import FaissDatasetPlan, FaissVectorRecord
from recipe.govern.vector.faiss_ray import (
    FAISS_ACTOR_NAMESPACE,
    FaissIndexCoordinator,
    _FaissActorImpl,
    decode_episode_submission,
    faiss_actor_name,
)

_METADATA = {
    "model_id": "Searchium-ai/clip4clip-webvid150k",
    "revision": "requested-revision",
    "resolved_revision": "resolved-revision",
    "frame_rate": 1.0,
    "image_size": 224,
}


def _fake_store_factory() -> ArtifactStore:
    return cast(ArtifactStore, None)


def _task_plan(dataset_uri: str) -> DatasetTaskPlan:
    return DatasetTaskPlan(
        manifest=DatasetManifest(
            format_name="lerobot_v2.1",
            dataset_uri=dataset_uri,
            episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
            expected_episode_count=0,
        ),
        tasks=(),
    )


class _RemoteMethod:
    def __init__(self, function: Any) -> None:
        self._function = function

    def remote(self, *args: object) -> object:
        return self._function(*args)


class _ActorHandle:
    def __init__(self, plan: FaissDatasetPlan) -> None:
        self.closed = False
        self.get_plan = _RemoteMethod(lambda: plan)
        self.submit_episode = _RemoteMethod(lambda payload: {"cam": 17})
        self.stage = _RemoteMethod(lambda: {})
        self.close = _RemoteMethod(self._close)

    def _close(self) -> None:
        self.closed = True


class _ActorFactory:
    def __init__(self) -> None:
        self.options_seen: list[dict[str, object]] = []
        self.handles: dict[str, _ActorHandle] = {}
        self.fail_on_name: str | None = None
        self._options: dict[str, object] = {}

    def options(self, **options: object) -> _ActorFactory:
        self._options = options
        self.options_seen.append(options)
        return self

    def remote(self, plan: FaissDatasetPlan, factory: object) -> _ActorHandle:
        del factory
        name = str(self._options["name"])
        if name == self.fail_on_name:
            raise RuntimeError("actor startup failed")
        return self.handles.setdefault(name, _ActorHandle(plan))


@dataclass
class _FakeRay:
    initialized: bool = True

    def __post_init__(self) -> None:
        self.get_calls: list[object] = []
        self.killed: list[_ActorHandle] = []

    def is_initialized(self) -> bool:
        return self.initialized

    def get(self, value: object, **kwargs: object) -> object:
        del kwargs
        self.get_calls.append(value)
        return value

    def kill(self, actor: _ActorHandle, *, no_restart: bool) -> None:
        assert no_restart is True
        self.killed.append(actor)


@pytest.fixture
def fake_boundary(monkeypatch: pytest.MonkeyPatch) -> tuple[_FakeRay, _ActorFactory]:
    import recipe.govern.vector.faiss_ray as module

    fake_ray = _FakeRay()
    actor_factory = _ActorFactory()
    monkeypatch.setattr(module, "ray", fake_ray)
    monkeypatch.setattr(module, "_FaissActor", actor_factory)
    return fake_ray, actor_factory


def test_coordinator_prepares_one_plan_per_dataset(
    fake_boundary: tuple[_FakeRay, _ActorFactory],
) -> None:
    _, actors = fake_boundary
    plans = (_task_plan("file:///b"), _task_plan("file:///a"))
    coordinator = FaissIndexCoordinator("run-1", _fake_store_factory)

    coordinator.prepare(plans)

    assert [plan.dataset_id for plan in coordinator.plans] == sorted(
        plan.manifest.dataset_id for plan in plans
    )
    assert len(actors.handles) == 2
    assert all(options["namespace"] == FAISS_ACTOR_NAMESPACE for options in actors.options_seen)
    assert all(options["lifetime"] == "detached" for options in actors.options_seen)
    assert all(options["get_if_exists"] is True for options in actors.options_seen)


def test_actor_name_is_stable_and_dataset_specific() -> None:
    assert faiss_actor_name("run-1", "dataset_a") == faiss_actor_name("run-1", "dataset_a")
    assert faiss_actor_name("run-1", "dataset_a") != faiss_actor_name("run-1", "dataset_b")


def test_prepare_requires_initialized_ray_before_creating_actors(
    fake_boundary: tuple[_FakeRay, _ActorFactory],
) -> None:
    fake_ray, actors = fake_boundary
    fake_ray.initialized = False
    coordinator = FaissIndexCoordinator("run-1", _fake_store_factory)

    with pytest.raises(ContractError, match="initialized Ray"):
        coordinator.prepare((_task_plan("file:///a"),))

    assert actors.handles == {}


def test_prepare_validates_all_plans_before_creating_actors(
    fake_boundary: tuple[_FakeRay, _ActorFactory],
) -> None:
    _, actors = fake_boundary
    plan = _task_plan("file:///a")
    coordinator = FaissIndexCoordinator("run-1", _fake_store_factory)

    with pytest.raises(DataInvariantError, match="unique identities"):
        coordinator.prepare((plan, plan))

    assert actors.handles == {}


def test_prepare_rejects_mismatch_without_killing_existing_actor(
    fake_boundary: tuple[_FakeRay, _ActorFactory],
) -> None:
    fake_ray, actors = fake_boundary
    plans = sorted(
        (_task_plan("file:///a"), _task_plan("file:///b")),
        key=lambda item: item.manifest.dataset_id,
    )
    existing_name = faiss_actor_name("run-1", plans[1].manifest.dataset_id)
    existing = _ActorHandle(
        FaissDatasetPlan(plans[1].manifest.dataset_id, "file:///different", "run-1", ())
    )
    actors.handles[existing_name] = existing
    coordinator = FaissIndexCoordinator("run-1", _fake_store_factory)

    with pytest.raises(ConfigurationError, match="different dataset plan"):
        coordinator.prepare(plans)

    created = actors.handles[faiss_actor_name("run-1", plans[0].manifest.dataset_id)]
    assert created.closed is True
    assert existing.closed is False
    assert fake_ray.killed == [created]


def test_partial_prepare_closes_then_kills_created_actor_and_shutdown_is_idempotent(
    fake_boundary: tuple[_FakeRay, _ActorFactory],
) -> None:
    fake_ray, actors = fake_boundary
    plans = sorted(
        (_task_plan("file:///a"), _task_plan("file:///b")),
        key=lambda item: item.manifest.dataset_id,
    )
    actors.fail_on_name = faiss_actor_name("run-1", plans[1].manifest.dataset_id)
    coordinator = FaissIndexCoordinator("run-1", _fake_store_factory)

    with pytest.raises(RuntimeError, match="startup failed"):
        coordinator.prepare(plans)

    first = next(iter(actors.handles.values()))
    assert first.closed is True
    assert fake_ray.killed == [first]
    coordinator.shutdown()
    coordinator.shutdown()
    assert fake_ray.killed == [first]


def test_submit_decodes_records_and_waits_for_ack(
    fake_boundary: tuple[_FakeRay, _ActorFactory],
) -> None:
    fake_ray, _ = fake_boundary
    task_plan = _task_plan("file:///a")
    coordinator = FaissIndexCoordinator("run-1", _fake_store_factory)
    coordinator.prepare((task_plan,))
    get_count = len(fake_ray.get_calls)

    result = coordinator.submit_episode(
        task_plan.manifest.dataset_uri,
        "ep-a",
        3,
        {"cam": [1.0, 0.0]},
        {"wrist": "decode_failed"},
        "fingerprint-1",
        _METADATA,
    )
    episode_uid, records, failures = decode_episode_submission(
        {
            "episode_uid": "ep-a",
            "source_order": 3,
            "vectors": {"cam": [1.0, 0.0]},
            "failures": {"wrist": "decode_failed"},
            "index_fingerprint": "fingerprint-1",
            "index_metadata": _METADATA,
        }
    )

    assert result == {"cam": 17}
    assert len(fake_ray.get_calls) == get_count + 1
    assert episode_uid == "ep-a"
    assert records == (FaissVectorRecord("ep-a", 3, "cam", (1.0, 0.0)),)
    assert failures == {"wrist": "decode_failed"}


def test_stage_rejects_a_missing_prepared_actor(
    fake_boundary: tuple[_FakeRay, _ActorFactory],
) -> None:
    task_plan = _task_plan("file:///a")
    coordinator = FaissIndexCoordinator("run-1", _fake_store_factory)
    coordinator.prepare((task_plan,))
    coordinator._actors.clear()

    with pytest.raises(ContractError, match="actor is missing"):
        coordinator.stage()


def test_actor_binds_first_fingerprint_and_rejects_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import recipe.govern.vector.faiss_ray as module

    submissions: list[tuple[object, ...]] = []

    def submit_episode(*args: object) -> dict[str, int]:
        submissions.append(args)
        return {"cam": 17}

    fake_index = SimpleNamespace(submit_episode=submit_episode)
    monkeypatch.setattr(module, "FaissDatasetIndex", lambda plan, root: fake_index)
    monkeypatch.setattr(module, "_set_faiss_threads", lambda: None)
    plan = FaissDatasetPlan("dataset-a", "file:///a", "run-1", ("ep-a",))
    actor = _FaissActorImpl(plan, _fake_store_factory)
    payload = {
        "episode_uid": "ep-a",
        "source_order": 0,
        "vectors": {"cam": [1.0, 0.0]},
        "failures": {},
        "index_fingerprint": "fingerprint-1",
        "index_metadata": _METADATA,
    }

    assert actor.submit_episode(payload) == {"cam": 17}
    assert actor.submit_episode(payload) == {"cam": 17}
    with pytest.raises(ConfigurationError, match="index fingerprint"):
        actor.submit_episode({**payload, "index_fingerprint": "fingerprint-2"})
    with pytest.raises(ConfigurationError, match="index metadata"):
        actor.submit_episode(
            {
                **payload,
                "index_metadata": {**_METADATA, "image_size": 336},
            }
        )
    actor.close()
    actor.close()
    assert len(submissions) == 2


def test_nonempty_actor_rejects_stage_before_descriptor_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import recipe.govern.vector.faiss_ray as module

    monkeypatch.setattr(
        module,
        "FaissDatasetIndex",
        lambda plan, root: SimpleNamespace(stage=lambda store: {}),
    )
    monkeypatch.setattr(module, "_set_faiss_threads", lambda: None)
    actor = _FaissActorImpl(
        FaissDatasetPlan("dataset-a", "file:///a", "run-1", ("ep-a",)),
        _fake_store_factory,
    )

    with pytest.raises(ContractError, match="descriptor"):
        actor.stage()

    actor.close()
