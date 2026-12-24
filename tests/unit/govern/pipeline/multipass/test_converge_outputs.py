from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.stage_fixtures.example_converge import ExampleNoopConverge
from tests.unit.govern.pipeline.multipass.test_control_plane import (
    _commit_decisions,
    _decisions,
    _plans,
)
from tests.unit.govern.pipeline.multipass.test_episode_state import _episode

from recipe.common.core import ComponentKind, ConfigurationError, DataInvariantError
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.pipeline.multipass import CommittedControlStore, build_pass2_plan
from recipe.govern.pipeline.multipass.episode_state import apply_converge_outputs
from recipe.govern.pipeline.multipass.models import ConvergeOutputs, DecisionRecord
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import (
    BoundPipelineComponent,
    ComponentSpec,
    GovernSpec,
    PipelineOutputDeclaration,
    PipelineOutputs,
    bind_pipeline_component_inputs,
)
from recipe.govern.stages.readers import (
    LeRobotReader,
    Pass2PlanShardTask,
    Pass2ReadAndSeedStage,
    Pass2RefSource,
)
from recipe.govern.stages.writers import GovernanceSidecarWriter

pytestmark = pytest.mark.usefixtures("example_stage_registry")


class EvidenceConverge(ExampleNoopConverge):
    GOVERNANCE_OUTPUTS = PipelineOutputs(
        scores=(PipelineOutputDeclaration("similarity", "evidence_similarity"),),
        attributes=(
            PipelineOutputDeclaration(
                "candidate_json", "evidence_candidates", physical_type=GovernanceOutputType.STRING
            ),
        ),
    )


def _registry():
    registry = create_builtin_registry()
    registry.register(
        name="test_evidence", kind=ComponentKind.CONVERGE_OP, factory=EvidenceConverge
    )
    return registry


def _recipe(path, *, outputs=None):
    entry = {
        "converge": {
            "op": "test_evidence",
            "provider": {"type": "inline_evidence", "fields": {"score": "score"}},
        }
    }
    if outputs is not None:
        entry["outputs"] = outputs
    return GovernSpec.from_dict(
        {
            "name": "evidence",
            "reader": {"type": "lerobot", "paths": [str(path)]},
            "pipeline": [entry],
            "writer": {"type": "governance_sidecar"},
        }
    )


def test_outputs_default_selection_schema_and_plan_identity(tmp_path):
    registry = _registry()
    recipe = _recipe(tmp_path)
    bound = recipe.bind(registry)
    effective = bound.recipe
    assert effective.pipeline[0].outputs == EvidenceConverge.GOVERNANCE_OUTPUTS
    assert GovernSpec.from_dict(effective.to_dict()) == effective
    schema, _ = effective.resolve_governance_schema(bound)
    assert {(output.stage_name, output.physical_name) for output in schema.outputs} == {
        ("cv1", "evidence_similarity"),
        ("cv1", "evidence_candidates"),
    }
    assert bound.pipeline_components[0].component._selected_governance_outputs == frozenset(
        {("scores", "similarity"), ("attributes", "candidate_json")}
    )
    full_plan = effective.compile_plan(registry)
    selected = _recipe(tmp_path, outputs={"scores": ["similarity"]})
    selected_plan = selected.compile_plan(registry)
    assert full_plan.fingerprint != selected_plan.fingerprint
    assert full_plan.segments[1].governance_outputs


@pytest.mark.parametrize(
    "outputs",
    [
        {"scores": ["unknown"]},
        {"attributes": [{"key": "candidate_json", "type": "int64"}]},
    ],
)
def test_bad_converge_output_selection_fails_before_construction(tmp_path, outputs):
    with pytest.raises(ConfigurationError, match="unsupported Converge"):
        _recipe(tmp_path, outputs=outputs).bind(_registry())


def test_invalid_values_and_duplicate_keys_are_rejected():
    for values in (
        {"scores": (("score", True),)},
        {"scores": (("score", float("nan")),)},
        {"scores": (("score", 1.0), ("score", 2.0))},
        {"attributes": (("value", None),)},
        {"attributes": (("count", 2**63),)},
        {"attributes": ((3, "invalid key"),)},
    ):
        with pytest.raises((TypeError, ValueError)):
            ConvergeOutputs(**values)


def test_outputs_roundtrip_and_legacy_payload_identity(tmp_path):
    plans = _plans(tmp_path)
    original = _decisions(plans)[0]
    assert "outputs" not in original.to_dict()
    assert DecisionRecord.from_dict(original.to_dict()) == original
    output = ConvergeOutputs(
        scores=(("similarity", 0.987654321),),
        attributes=(("candidate_json", '[{"score":0.987654321}]'),),
    )
    changed = replace(original, outputs=output)
    assert DecisionRecord.from_dict(changed.to_dict()) == changed
    _, before = _commit_decisions(tmp_path / "before", plans, _decisions(plans))
    _, after = _commit_decisions(tmp_path / "after", plans, (changed, _decisions(plans)[1]))
    assert before.manifest_digest != after.manifest_digest


def test_outputs_survive_committed_plan_and_filter_into_governance(tmp_path: Path):
    plans = _plans(tmp_path)
    output = ConvergeOutputs(
        scores=(("similarity", 0.987654321),),
        attributes=(("candidate_json", '[{"score":0.987654321}]'),),
    )
    records = tuple(replace(record, outputs=output) for record in _decisions(plans))
    store, manifest = _commit_decisions(tmp_path / "decisions", plans, records)
    pass2 = CommittedControlStore(tmp_path / "pass2")
    plan = build_pass2_plan(
        decisions_store=store,
        decisions_manifest=manifest,
        dataset_plans=plans,
        output_store=pass2,
        shard_size=1,
    )
    assert all(record.outputs == output for record in pass2.iter_pass2_plan(plan))
    bound = _recipe(tmp_path / "source").bind(_registry())
    schema, profile = bound.recipe.resolve_governance_schema(bound)
    writer = GovernanceSidecarWriter()
    writer.prepare(
        plans,
        run_id="run-1",
        governance_plan_fingerprint="a" * 64,
        governance_schema=schema,
        catalog_query_profile=profile,
    )
    reader = LeRobotReader([tmp_path / "source"])
    source = Pass2RefSource({plans[0].manifest.dataset_id: plans[0].manifest})
    rows = []
    for shard in plan.shards:
        for task in source.process(Pass2PlanShardTask.from_shard(root=pass2.root, shard=shard)):
            episodes = Pass2ReadAndSeedStage(reader, decision_stage_name="cv1").process(task)
            rows.extend(writer.process(episodes).rows)
    assert len(rows) == 2
    assert [row.episode_state.value for row in rows] == ["active", "filtered"]
    assert all(
        row.output_mapping
        == {"evidence_candidates": '[{"score":0.987654321}]', "evidence_similarity": 0.987654}
        for row in rows
    )


def test_output_restore_is_idempotent_and_preserves_terminal_state():
    episode = _episode()
    episode.mark_filtered("quality", "low quality")
    outputs = ConvergeOutputs(attributes=(("process_json", "{}"),))
    apply_converge_outputs(episode, stage_name="cv1", outputs=outputs)
    apply_converge_outputs(episode, stage_name="cv1", outputs=outputs)
    assert len(episode.attributes) == 1
    assert not episode.is_active
    with pytest.raises(DataInvariantError, match="conflicts"):
        apply_converge_outputs(
            episode,
            stage_name="cv1",
            outputs=ConvergeOutputs(attributes=(("process_json", '{"changed":true}'),)),
        )


def test_input_binding_is_read_only_and_omits_ambiguous_registered_aliases():
    class Consumer:
        def bind_pipeline_inputs(self, inputs):
            self.inputs = inputs

    consumer = Consumer()
    first = SimpleNamespace(name="first")
    second = SimpleNamespace(name="second")
    preceding = tuple(
        BoundPipelineComponent(
            spec=ComponentSpec(type="producer", parameters={}),
            kind=ComponentKind.OPERATOR,
            component=component,
        )
        for component in (first, second)
    )
    bind_pipeline_component_inputs(consumer, preceding)
    assert "producer" not in consumer.inputs
    assert consumer.inputs["pipeline.0.producer"] is first
    assert consumer.inputs["second"] is second
    with pytest.raises(TypeError):
        consumer.inputs["new"] = first


def test_recipe_binds_optional_input_capability(tmp_path):
    class Consumer(EvidenceConverge):
        def bind_pipeline_inputs(self, inputs):
            self.inputs = inputs

    registry = create_builtin_registry()
    registry.register(name="test_evidence", kind=ComponentKind.CONVERGE_OP, factory=Consumer)
    raw = _recipe(tmp_path).to_dict()
    raw["pipeline"].insert(0, {"example_tag": {"tag": "before"}})
    bound = GovernSpec.from_dict(raw).bind(registry)
    assert bound.pipeline_components[1].component.inputs["example_tag"] is bound.operators[0]


def test_public_recipe_run_forwards_executor_port(tmp_path, monkeypatch):
    from recipe.govern.pipeline.runtime import Runtime

    calls = []
    executor = SimpleNamespace(execute=lambda *args: (), publish=lambda *args: None)

    def run(runtime, recipe, *, run_id=None):
        calls.append((runtime.converge_worker_executor, run_id))
        return "done"

    monkeypatch.setattr(Runtime, "run", run)
    assert _recipe(tmp_path).run(converge_worker_executor=executor, run_id="public") == "done"
    assert calls == [(executor, "public")]


def _structured_plan(tmp_path: Path, *, shard_size: int = 10):
    import pyarrow as pa

    from recipe.govern.pipeline.multipass import compute_frozen_plan_identity

    plans = _plans(tmp_path)
    identity = compute_frozen_plan_identity(plans)
    values = tuple(
        replace(row, outputs=ConvergeOutputs(attributes=(("detail", f'{{"rank":{i}}}'),)))
        for i, row in enumerate(_decisions(plans))
    )
    store = CommittedControlStore(tmp_path / "decisions")
    decisions = store.commit_decisions(
        run_id="r",
        segment="cv1",
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=values,
        shard_size=shard_size,
        decision_attribute_types={"detail": pa.struct([("rank", pa.int64())])},
    )
    destination = CommittedControlStore(tmp_path / "plan")
    plan = build_pass2_plan(
        decisions_store=store,
        decisions_manifest=decisions,
        dataset_plans=plans,
        output_store=destination,
    )
    return plans, store, decisions, destination, plan


@pytest.mark.parametrize("shard_size", [1, 10])
def test_direct_stages_restore_relocated_columnar_decisions(tmp_path, shard_size):
    plans, store, _, dest, plan = _structured_plan(tmp_path, shard_size=shard_size)
    moved = store.root.rename(tmp_path / "relocated")
    manifest = plans[0].manifest
    source = Pass2RefSource.from_committed_plan(
        {manifest.dataset_id: manifest},
        plan=dest.load_pass2_plan_manifest(),
        decisions_store=CommittedControlStore(moved),
    )
    seed = Pass2ReadAndSeedStage(LeRobotReader([tmp_path / "source"]), decision_stage_name="cv1")
    descriptor = Pass2PlanShardTask.from_shard(root=dest.root, shard=plan.shards[0])
    for excluded in ((), (plans[0].episode_refs[0].episode_uid,)):
        tasks = source.process(replace(descriptor, excluded_episode_uids=excluded))
        assert all(row.outputs.is_empty for task in tasks for row in task.plan_records)
        episodes = [episode for task in tasks for episode in seed.process(task).episodes]
        assert [
            (
                episode.episode_uid,
                episode.is_active,
                [(a.name, a.value) for a in episode.attributes],
            )
            for episode in episodes
        ] == [
            (ref.episode_uid, i == 0, [("detail", f'{{"rank":{i}}}')])
            for i, ref in enumerate(plans[0].episode_refs)
            if ref.episode_uid not in excluded
        ]


def test_direct_stages_reject_wrong_plan_and_damaged_decisions(tmp_path):
    plans, store, decisions, dest, plan = _structured_plan(tmp_path)
    manifest = plans[0].manifest
    manifests = {manifest.dataset_id: manifest}
    wrong = replace(plan, decisions_manifest_digest="a" * 64, manifest_digest="")
    with pytest.raises(DataInvariantError, match="decisions manifest"):
        Pass2RefSource.from_committed_plan(manifests, plan=wrong, decisions_store=store)
    source = Pass2RefSource.from_committed_plan(manifests, plan=plan, decisions_store=store)
    descriptor = Pass2PlanShardTask.from_shard(root=dest.root, shard=plan.shards[0])
    with pytest.raises(DataInvariantError, match="bound Pass2Plan"):
        source.process(replace(descriptor, sha256="b" * 64))
    tasks = source.process(descriptor)
    path = store.shard_path(decisions.shards[0])
    path.write_bytes(path.read_bytes()[::-1])
    seed = Pass2ReadAndSeedStage(LeRobotReader([tmp_path / "source"]), decision_stage_name="cv1")
    with pytest.raises(DataInvariantError, match="digest mismatch"):
        seed.process(tasks[0])


def test_columnar_plan_refs_bind_decision_identity_and_share_inflight_shards(tmp_path, monkeypatch):
    import ray

    from recipe.govern.pipeline.multipass import decision_transport

    _, store, decisions, dest, plan = _structured_plan(tmp_path, shard_size=1)
    assert plan.schema_version == "4"
    assert plan.decisions_manifest_digest == decisions.manifest_digest
    rows = tuple(dest.iter_pass2_plan(plan))
    assert [row.decision_ref for row in rows] == [(0, 0), (1, 0)]
    assert all("outputs" not in row.to_dict() for row in rows)
    assert b"detail" not in dest.shard_path(plan.shards[0]).read_bytes()

    released = []
    monkeypatch.setattr(ray, "put", lambda array: array)
    monkeypatch.setattr(ray, "get", lambda array: array)
    monkeypatch.setattr(decision_transport, "release_object_references", released.extend)
    transport = decision_transport.TaskDecisionTransport(store, decisions)
    first = transport.publish("A", rows[:1])
    both = transport.publish("B", rows)
    assert first[0] is both[0]
    assert list(decision_transport.iter_task_outputs(rows, both)) == [
        ConvergeOutputs(attributes=(("detail", '{"rank":0}'),)),
        ConvergeOutputs(attributes=(("detail", '{"rank":1}'),)),
    ]
    with pytest.raises(DataInvariantError, match="differs from the frozen"):
        list(decision_transport.iter_task_outputs((replace(rows[0], episode_uid="wrong"),), first))
    transport.release("B")
    assert not released
    transport.release("A")
    assert len(released) == 1
    transport.finish_input()
    assert len(released) == 2
    transport.close()
    assert len(released) == 2
    path = store.shard_path(decisions.shards[0])
    path.write_bytes(path.read_bytes()[::-1])
    with pytest.raises(DataInvariantError, match="committed decision shard differs"):
        decision_transport.TaskDecisionTransport(store, decisions).publish("A", rows[:1])


@pytest.mark.ray
def test_pass2_worker_seeds_relocated_decisions_across_ray_nodes(tmp_path, monkeypatch):
    import tempfile

    import ray
    from ray.cluster_utils import Cluster

    from recipe.govern.pipeline.multipass.decision_transport import TaskDecisionTransport
    from recipe.govern.pipeline.multipass.pass2 import _iter_state_tasks

    plans, store, decisions, dest, plan = _structured_plan(tmp_path)
    snapshot = tmp_path / "restored-controls"
    store.root.rename(snapshot)
    restored = CommittedControlStore(snapshot)
    manifest = restored.load_decisions_manifest()
    assert manifest == decisions
    source = Pass2RefSource({plans[0].manifest.dataset_id: plans[0].manifest})
    reader = LeRobotReader([tmp_path / "source"])

    @ray.remote(resources={"seed_worker": 1})
    def read_row(task):
        loaded = Pass2ReadAndSeedStage(reader, decision_stage_name="cv1").process(task)
        return ray.get_runtime_context().get_node_id(), [
            (episode.is_active, [attribute.value for attribute in episode.attributes])
            for episode in loaded.episodes
        ]

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ref-ray-") as temporary:
        monkeypatch.setenv("RAY_TMPDIR", temporary)
        Path(temporary, "ray").mkdir()
        cluster = Cluster()
        transport = TaskDecisionTransport(restored, manifest)
        try:
            cluster.add_node(num_cpus=0, include_dashboard=False, temp_dir=temporary)
            cluster.add_node(num_cpus=1, resources={"seed_worker": 1})
            ray.init(address=cluster.address)
            descriptors = (
                Pass2PlanShardTask.from_shard(root=dest.root, shard=shard) for shard in plan.shards
            )
            tasks = tuple(
                _iter_state_tasks(descriptors, source, None, decision_transport=transport)
            )
            snapshot.rename(tmp_path / "hidden")
            results = ray.get([read_row.remote(task) for task in tasks])
            assert all(node != ray.get_runtime_context().get_node_id() for node, _ in results)
            assert [row for _, rows in results for row in rows] == [
                (True, ['{"rank":0}']),
                (False, ['{"rank":1}']),
            ]
        finally:
            transport.close()
            ray.shutdown()
            cluster.shutdown()
