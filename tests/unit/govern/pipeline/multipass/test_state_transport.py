from __future__ import annotations

import hashlib
import pickle
from dataclasses import replace

import pytest
from tests.unit.govern.pipeline.multipass.test_task_state import _state

from recipe.common.core.errors import DataInvariantError
from recipe.govern.pipeline.multipass import state_transport as transport
from recipe.govern.pipeline.multipass.task_state import TaskStateStore


@pytest.fixture
def objects(monkeypatch):
    import ray

    values, released = {}, []

    def put(payload):
        key = f"ref-{len(values)}"
        values[key] = payload
        return key

    monkeypatch.setattr(ray, "put", put)
    monkeypatch.setattr(ray, "get", values.__getitem__)
    monkeypatch.setattr(transport, "release_object_references", released.extend)
    return values, released


def test_wide_state_stays_out_of_task_control_and_retry_reuses_references(tmp_path, objects):
    values, released = objects
    states = [_state(index) for index in range(3)]
    states[0]["metadata_patch"]["set"]["blob"] = "x" * (1024 * 1024)
    store = TaskStateStore(tmp_path, run_id="run", segment="pass1", plan_digest="plan")
    store.write("source", task_digest="digest", states=states)
    owner = transport.TaskStateTransport()
    identity = dict(
        task_id="target", source_task_id="source", task_digest="digest", positions=(2, 0)
    )
    reference = owner.publish(store, **identity)
    assert len(pickle.dumps(reference)) < 4096
    assert sum(map(len, values.values())) < 1024 * 1024
    assert dict(reference.iter_states()) == {0: states[0], 2: states[2]}
    assert owner.publish(store, **identity) is reference
    with pytest.raises(DataInvariantError, match="conflicting"):
        owner.publish(store, **{**identity, "task_digest": "different"})
    owner.release("target")
    assert released == [batch.reference for batch in reference.batches]
    owner.close()
    assert len(released) == len(reference.batches)


def test_transported_state_checks_content_and_complete_coverage(tmp_path, objects):
    values, _ = objects
    store = TaskStateStore(tmp_path, run_id="run", segment="pass1", plan_digest="plan")
    store.write("source", task_digest="digest", states=[_state(0)])
    owner = transport.TaskStateTransport()
    reference = owner.publish(
        store, task_id="target", source_task_id="source", task_digest="digest", positions=(0,)
    )
    with pytest.raises(DataInvariantError, match="incomplete"):
        tuple(replace(reference, batches=()).iter_states())
    values[reference.batches[0].reference] += b"tampered"
    with pytest.raises(DataInvariantError, match="content differs"):
        tuple(reference.iter_states())
    owner.close()


def test_failed_publish_releases_already_created_batches(tmp_path, objects, monkeypatch):
    import ray

    values, released = objects
    store = TaskStateStore(tmp_path, run_id="run", segment="pass1", plan_digest="plan")
    store.write("source", task_digest="digest", states=[_state(0), _state(1)])
    monkeypatch.setattr(store.storage, "config", replace(store.storage.config, read_batch_rows=1))
    put = ray.put

    def fail_second(payload):
        if values:
            raise RuntimeError("object transport unavailable")
        return put(payload)

    monkeypatch.setattr(ray, "put", fail_second)
    owner = transport.TaskStateTransport()
    with pytest.raises(RuntimeError, match="unavailable"):
        owner.publish(
            store, task_id="target", source_task_id="source", task_digest="digest", positions=(0, 1)
        )
    assert released == list(values)
    owner.close()
    assert len(released) == 1


def test_columnar_transport_does_not_decode_business_json_on_driver(tmp_path, objects, monkeypatch):
    values, _ = objects
    states = [_state(index) for index in range(100)]
    store = TaskStateStore(tmp_path, run_id="run", segment="pass1", plan_digest="plan")
    store.write("source", task_digest="digest", states=states)
    owner = transport.TaskStateTransport()
    with monkeypatch.context() as scoped:
        scoped.setattr(
            transport,
            "decode_state_columns",
            lambda row: pytest.fail("Driver decoded business JSON"),
        )
        reference = owner.publish(
            store,
            task_id="target",
            source_task_id="source",
            task_digest="digest",
            positions=(98, 2),
        )
    assert all(batch.codec == "arrow-ipc-zstd/v1" for batch in reference.batches)
    assert dict(reference.iter_states()) == {2: states[2], 98: states[98]}
    owner.close()


def test_one_row_tiny_lease_retains_json_transport(tmp_path, objects):
    store = TaskStateStore(tmp_path, run_id="run", segment="pass1", plan_digest="plan")
    state = _state(0)
    for key in ("tags", "tag_records", "scores", "attributes", "governance"):
        state[key] = []
    state["metadata_patch"] = {"set": {}, "delete": []}
    store.write("source", task_digest="digest", states=[state])
    owner = transport.TaskStateTransport()
    reference = owner.publish(
        store, task_id="target", source_task_id="source", task_digest="digest", positions=(0,)
    )
    assert [batch.codec for batch in reference.batches] == ["json"]
    assert dict(reference.iter_states()) == {0: state}
    owner.close()


def test_ipc_buffer_refuses_schema_larger_than_its_capacity():
    import pyarrow as pa

    batch = pa.record_batch({"position": [0]})
    assert transport._encode_ipc(batch, batch.schema, 1) is None


def test_columnar_position_is_rejected_before_business_json_is_decoded(tmp_path, objects):
    import pyarrow as pa

    values, _ = objects
    store = TaskStateStore(tmp_path, run_id="run", segment="pass1", plan_digest="plan")
    store.write("source", task_digest="digest", states=[_state(index) for index in range(100)])
    owner = transport.TaskStateTransport()
    reference = owner.publish(
        store,
        task_id="target",
        source_task_id="source",
        task_digest="digest",
        positions=tuple(range(100)),
    )
    original = reference.batches[0]
    assert original.codec == "arrow-ipc-zstd/v1"
    with pa.ipc.open_stream(values[original.reference]) as reader:
        table = pa.Table.from_batches([reader.read_next_batch()])
    positions = table.column("episode_position_in_task").to_pylist()
    positions[0] = 1000
    table = table.set_column(0, table.schema.field(0), pa.array(positions))
    index = table.schema.get_field_index("metadata_set_json")
    metadata = table.column(index).to_pylist()
    metadata[0] = "invalid JSON"
    table = table.set_column(index, table.schema.field(index), pa.array(metadata))
    batch = table.to_batches()[0]
    payload = transport._encode_ipc(batch, batch.schema, 1024 * 1024)
    assert payload is not None
    values[original.reference] = payload
    changed = replace(original, size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    with pytest.raises(DataInvariantError, match="coverage differs"):
        tuple(replace(reference, batches=(changed, *reference.batches[1:])).iter_states())
    owner.close()


@pytest.mark.parametrize(
    "field,value", [("codec", "bad"), ("row_count", 2), ("decoded_max_bytes", -1)]
)
def test_columnar_reference_rejects_invalid_control_fields(tmp_path, objects, field, value):
    store = TaskStateStore(tmp_path, run_id="run", segment="pass1", plan_digest="plan")
    store.write("source", task_digest="digest", states=[_state(index) for index in range(100)])
    owner = transport.TaskStateTransport()
    reference = owner.publish(
        store,
        task_id="target",
        source_task_id="source",
        task_digest="digest",
        positions=tuple(range(100)),
    )
    assert reference.batches[0].codec == "arrow-ipc-zstd/v1"
    bad = replace(reference.batches[0], **{field: value})
    with pytest.raises(DataInvariantError):
        tuple(replace(reference, batches=(bad,)).iter_states())
    owner.close()
