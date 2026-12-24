from collections.abc import Mapping

import pytest
from tests.unit.test_dataset_materialization import _minimal_lerobot_source

from recipe.common.core.dataset_outputs import (
    DatasetOutputDescriptor,
    DatasetOutputKind,
    DatasetWriteMode,
)
from recipe.govern.materialization import (
    DatasetPublisher,
    FrozenStageOutput,
    LeRobotV21MaterializationFormat,
)
from recipe.govern.stages.readers import LeRobotReader


@pytest.mark.parametrize("has_fields", [False, True])
def test_no_media_lineage_does_not_reload_non_media_arrays(tmp_path, has_fields):
    source = tmp_path / "source"
    _minimal_lerobot_source(source, episode_count=2)
    dataset = LeRobotReader(paths=[source]).build_task_plans()[0]
    outputs = (
        (
            FrozenStageOutput.create(
                stage_name="field_conversion",
                implementation="test.fields",
                descriptor=DatasetOutputDescriptor(
                    key="converted",
                    schema={"dtype": "float64", "shape": [7]},
                    kind=DatasetOutputKind.NON_MEDIA,
                    write_mode=DatasetWriteMode.ADD,
                ),
            ),
        )
        if has_fields
        else ()
    )
    plan = LeRobotV21MaterializationFormat(source).prepare(
        manifest=dataset.manifest,
        episode_refs=tuple(ref for task in dataset.tasks for ref in task.episode_refs),
        outputs=outputs,
    )

    class UnreadOutputs(Mapping):
        def __getitem__(self, key):
            raise AssertionError("non-media arrays must not be reloaded for media lineage")

        def __iter__(self):
            raise AssertionError("non-media output index must not be scanned")

        def __len__(self):
            raise AssertionError("non-media output index must not be queried")

    publisher = DatasetPublisher(scratch_root=tmp_path / "scratch", run_id="run-1")
    assert (
        publisher._derived_artifact_records(
            plan=plan,
            episode_outputs=UnreadOutputs(),
            refs={},
            failed_episode_uids=set(),
        )
        == ()
    )
