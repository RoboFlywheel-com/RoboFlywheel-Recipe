from types import SimpleNamespace

import pytest


def test_query_control_does_not_create_a_write_owner_actor(monkeypatch):
    from recipe.executor import ray_client

    created = []

    class Builder:
        def __init__(self, cls):
            self.cls = cls

        def options(self, **kwargs):
            return self

        def remote(self, *args):
            created.append(self.cls)
            return SimpleNamespace(
                identity=SimpleNamespace(remote=lambda: "finite-task-owner"),
                check_binding=SimpleNamespace(remote=lambda qps: None),
            )

    monkeypatch.setattr(ray_client.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        ray_client.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(
            get_actor_id=lambda: pytest.fail("query permits requested a write owner"),
        ),
    )
    monkeypatch.setattr(ray_client.ray, "get", lambda value, **kwargs: value)
    monkeypatch.setattr(
        ray_client.ray,
        "remote",
        lambda *args, **kwargs: Builder(args[0]) if args else lambda cls: Builder(cls),
    )
    control = ray_client.RayVectorServiceControl(
        endpoint="http://example.invalid",
        instance_id="instance",
        table_name="vectors",
        generation="v2",
        qps=10,
    )
    assert created == [ray_client._VectorServiceControlActor]
    assert not hasattr(control, "_tokens")
