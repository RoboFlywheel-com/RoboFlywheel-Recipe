from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from tests.collection_fixtures import load_test_collection
from tests.contract.support.operator_contracts import make_episode_task

from recipe.common.core import (
    ComponentKind,
    ComponentRegistry,
    ContractError,
    DatasetManifest,
    DatasetOutputDescriptor,
    DatasetOutputKind,
    DatasetOutputValue,
    DatasetTaskPlan,
    DatasetWriteMode,
    Episode,
)
from recipe.common.core.errors import DataInvariantError
from recipe.govern.materialization import (
    DatasetMaterializationPlan,
    FrozenStageOutput,
    LeRobotV21MaterializationFormat,
)
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.operators import Operator, OperatorProperties
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceSidecarWriter

_SOURCE_ROOT = (load_test_collection() / "lerobot_sample_dataset").resolve()
_OUTPUT_KEY = "roboflywheel.contract_added"


def _descriptor(
    *,
    key: str = _OUTPUT_KEY,
    schema: object | None = None,
    kind: DatasetOutputKind = DatasetOutputKind.NON_MEDIA,
    write_mode: DatasetWriteMode = DatasetWriteMode.ADD,
    required: bool = True,
) -> DatasetOutputDescriptor:
    return DatasetOutputDescriptor(
        key=key,
        schema=(
            {"dtype": "int64", "shape": [1], "names": None} if schema is None else schema  # type: ignore[arg-type]
        ),
        kind=kind,
        write_mode=write_mode,
        required=required,
    )


def _frozen(
    descriptor: DatasetOutputDescriptor,
    *,
    stage_name: str = "contract_stage",
) -> FrozenStageOutput:
    return FrozenStageOutput.create(
        stage_name=stage_name,
        implementation=f"tests.contract.{stage_name}",
        descriptor=descriptor,
    )


def _source_context() -> tuple[
    LeRobotReader,
    DatasetTaskPlan,
    LeRobotV21MaterializationFormat,
    tuple,
]:
    reader = LeRobotReader(paths=[str(_SOURCE_ROOT)], max_episodes_per_task=1)
    dataset = reader.build_task_plans()[0]
    refs = tuple(ref for task in dataset.tasks for ref in task.episode_refs)
    return reader, dataset, LeRobotV21MaterializationFormat(_SOURCE_ROOT), refs


def _plan(
    descriptor: DatasetOutputDescriptor,
) -> tuple[
    LeRobotReader,
    DatasetTaskPlan,
    LeRobotV21MaterializationFormat,
    DatasetMaterializationPlan,
]:
    reader, dataset, format, refs = _source_context()
    plan = format.prepare(
        manifest=dataset.manifest,
        episode_refs=refs,
        outputs=(_frozen(descriptor),),
    )
    return reader, dataset, format, plan


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"key": ""}, "key"),
        (
            {
                "schema": {"dtype": "video", "shape": [1, 1, 3]},
                "kind": DatasetOutputKind.NON_MEDIA,
            },
            "kind",
        ),
        (
            {
                "schema": {"dtype": "int64", "shape": [1]},
                "kind": DatasetOutputKind.MEDIA,
            },
            "kind",
        ),
        ({"schema": {"dtype": "int64", "value": object()}}, "JSON serializable"),
        ({"schema": {"shape": [1]}}, "dtype"),
    ],
    ids=[
        "empty-key",
        "video-declared-non-media",
        "non-media-declared-media",
        "non-json-schema",
        "missing-dtype",
    ],
)
def test_dataset_output_descriptor_rejects_invalid_construction(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        _descriptor(**kwargs)  # type: ignore[arg-type]


def test_lerobot_prepare_rejects_schema_incompatible_replace() -> None:
    _, dataset, format, refs = _source_context()
    incompatible = _descriptor(
        key="timestamp",
        schema={"dtype": "int64", "shape": [1], "names": None},
        write_mode=DatasetWriteMode.REPLACE,
    )

    with pytest.raises(ContractError, match="replacement schema is incompatible"):
        format.prepare(
            manifest=dataset.manifest,
            episode_refs=refs,
            outputs=(_frozen(incompatible),),
        )


def test_lerobot_prepare_rejects_duplicate_final_key_from_different_stages() -> None:
    _, dataset, format, refs = _source_context()
    descriptor = _descriptor()

    with pytest.raises(ContractError, match="duplicate final Dataset output key"):
        format.prepare(
            manifest=dataset.manifest,
            episode_refs=refs,
            outputs=(
                _frozen(descriptor, stage_name="first"),
                _frozen(descriptor, stage_name="second"),
            ),
        )


@pytest.mark.parametrize("key", ["episode_index", "frame_index", "index", "task_index"])
def test_lerobot_prepare_rejects_topology_changing_output_keys(key: str) -> None:
    _, dataset, format, refs = _source_context()

    with pytest.raises(ContractError, match=rf"{key!r}.*frozen Dataset topology"):
        format.prepare(
            manifest=dataset.manifest,
            episode_refs=refs,
            outputs=(_frozen(_descriptor(key=key)),),
        )


def test_lerobot_prepare_rejects_non_lerobot_source_manifest() -> None:
    _, dataset, format, refs = _source_context()
    manifest = DatasetManifest(
        "other_format",
        dataset.manifest.dataset_uri,
        dataset.manifest.episode_index_uri,
        expected_episode_count=dataset.manifest.expected_episode_count,
    )

    with pytest.raises(ContractError, match="requires a LeRobot v2.1 source"):
        format.prepare(
            manifest=manifest,
            episode_refs=refs,
            outputs=(_frozen(_descriptor()),),
        )


class _RuntimeOutputOperator(Operator):
    def __init__(
        self,
        emit: Callable[[Episode, str], None],
        descriptor: DatasetOutputDescriptor,
    ) -> None:
        super().__init__(
            name="runtime_contract",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self._emit = emit
        self._registered_dataset_outputs = (descriptor,)

    def process_episode(self, episode: Episode) -> None:
        self._emit(episode, self.name)


def _set_non_media(episode: Episode, key: str, stage_name: str) -> None:
    episode.set_dataset_output(key, stage_name=stage_name, value=[1])


def test_operator_rejects_undeclared_runtime_key_with_context() -> None:
    task = make_episode_task()
    episode_uid = task.episodes[0].episode_uid
    operator = _RuntimeOutputOperator(
        lambda episode, stage: _set_non_media(episode, "undeclared", stage),
        _descriptor(),
    )

    with pytest.raises(ContractError) as raised:
        operator.process(task)

    message = str(raised.value)
    assert "runtime_contract" in message
    assert episode_uid in message
    assert "undeclared" in message


def test_operator_rejects_conflicting_runtime_producer_with_context() -> None:
    task = make_episode_task()
    episode_uid = task.episodes[0].episode_uid
    operator = _RuntimeOutputOperator(
        lambda episode, _: _set_non_media(episode, _OUTPUT_KEY, "other_stage"),
        _descriptor(),
    )

    with pytest.raises(ContractError) as raised:
        operator.process(task)

    message = str(raised.value)
    assert "runtime_contract" in message
    assert episode_uid in message
    assert _OUTPUT_KEY in message


@pytest.mark.parametrize(
    ("descriptor", "emit"),
    [
        (
            _descriptor(),
            lambda episode, stage: episode.set_dataset_output(
                _OUTPUT_KEY,
                stage_name=stage,
                media_path="/tmp/wrong-kind.mp4",
            ),
        ),
        (
            _descriptor(
                schema={
                    "dtype": "video",
                    "shape": [1, 1, 3],
                    "video_info": {},
                },
                kind=DatasetOutputKind.MEDIA,
            ),
            lambda episode, stage: episode.set_dataset_output(
                _OUTPUT_KEY,
                stage_name=stage,
                value=[1],
            ),
        ),
    ],
    ids=["media-for-non-media", "non-media-for-media"],
)
def test_operator_marks_wrong_runtime_kind_failed_with_context(
    descriptor: DatasetOutputDescriptor,
    emit: Callable[[Episode, str], None],
) -> None:
    task = make_episode_task()
    episode_uid = task.episodes[0].episode_uid

    _RuntimeOutputOperator(emit, descriptor).process(task)

    episode = task.episodes[0]
    assert not episode.is_active
    message = episode.governance[-1].message or ""
    assert "runtime_contract" in message
    assert episode_uid in message
    assert _OUTPUT_KEY in message


@pytest.mark.parametrize(
    ("outputs", "message", "key"),
    [
        (
            lambda count: (
                DatasetOutputValue(
                    key="undeclared",
                    stage_name="contract_stage",
                    value=[1] * count,
                ),
            ),
            "undeclared Dataset output keys",
            "undeclared",
        ),
        (lambda count: (), "missing required Dataset outputs", _OUTPUT_KEY),
    ],
    ids=["undeclared", "missing-required"],
)
def test_materialize_episode_rejects_runtime_key_contract_with_context(
    tmp_path: Path,
    outputs: Callable[[int], tuple[DatasetOutputValue, ...]],
    message: str,
    key: str,
) -> None:
    _, _, format, plan = _plan(_descriptor())
    episode = plan.episodes[0]
    destination = tmp_path / "materialized"

    with pytest.raises(DataInvariantError) as raised:
        format.materialize_episode(
            plan,
            episode,
            outputs(episode.frame_count),
            destination,
            required_paths=frozenset((episode.data_key,)),
        )

    detail = str(raised.value)
    assert message in detail
    assert episode.episode_uid in detail
    assert key in detail
    assert not destination.joinpath(*episode.data_key.parts).exists()


@pytest.mark.parametrize("failure", ["cardinality", "schema"], ids=["cardinality", "schema"])
def test_invalid_materialized_values_cannot_complete_dataset(
    tmp_path: Path,
    failure: str,
) -> None:
    _, _, format, plan = _plan(_descriptor())
    episode_outputs = {}
    for episode in plan.episodes:
        value = [1] if failure == "cardinality" else ["wrong-type"] * episode.frame_count
        episode_outputs[episode.episode_uid] = (
            DatasetOutputValue(
                key=_OUTPUT_KEY,
                stage_name="contract_stage",
                value=value,
            ),
        )

    expected = "frame cardinality" if failure == "cardinality" else "schema/type"
    for episode in plan.episodes:
        with pytest.raises(DataInvariantError) as raised:
            format.materialize_episode(
                plan,
                episode,
                episode_outputs[episode.episode_uid],
                tmp_path / episode.episode_uid,
                required_paths=frozenset((episode.data_key,)),
            )
        message = str(raised.value)
        assert episode.episode_uid in message
        assert _OUTPUT_KEY in message
        assert expected in message


class _FirstPlanOperator(Operator):
    def __init__(self) -> None:
        super().__init__(name="first", properties=_operator_properties())

    def process_episode(self, episode: Episode) -> None:
        raise AssertionError("plan compilation must not execute operators")


class _SecondPlanOperator(Operator):
    def __init__(self) -> None:
        super().__init__(name="second", properties=_operator_properties())

    def process_episode(self, episode: Episode) -> None:
        raise AssertionError("plan compilation must not execute operators")


def _operator_properties() -> OperatorProperties:
    return OperatorProperties(
        deterministic=True,
        idempotent=True,
        has_side_effects=False,
        allows_retry=True,
    )


def test_plan_compilation_rejects_same_final_key_from_different_stages() -> None:
    registry = ComponentRegistry()
    registry.register(name="lerobot", kind=ComponentKind.READER, factory=LeRobotReader)
    registry.register(
        name="first",
        kind=ComponentKind.OPERATOR,
        factory=_FirstPlanOperator,
        dataset_outputs=(_descriptor(),),
    )
    registry.register(
        name="second",
        kind=ComponentKind.OPERATOR,
        factory=_SecondPlanOperator,
        dataset_outputs=(_descriptor(),),
    )
    registry.register(
        name="governance_sidecar",
        kind=ComponentKind.WRITER,
        factory=GovernanceSidecarWriter,
        dependencies={"faiss_index_coordinator": None},
    )
    recipe = GovernSpec.from_dict(
        {
            "name": "duplicate-output",
            "reader": {
                "type": "lerobot",
                "paths": [str(_SOURCE_ROOT)],
                "semantic_map": {},
                "validators": [],
                "max_episodes_per_task": 1,
                "max_frames_per_task": None,
            },
            "pipeline": [{"first": {}}, {"second": {}}],
            "writer": {"type": "governance_sidecar"},
        }
    )

    with pytest.raises(ContractError, match="declared by both Stages 'first' and 'second'"):
        recipe.compile_plan(registry)
