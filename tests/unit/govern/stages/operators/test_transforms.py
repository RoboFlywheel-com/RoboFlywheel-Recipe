from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import pytest

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.registry import ComponentKind
from recipe.common.statistics import compute_statistics, merge_statistics
from recipe.govern.registry import create_builtin_registry
from recipe.govern.stages.operators.action_transform import ActionTransformOperator, resolve_outputs
from recipe.govern.stages.operators.field_statistics import FieldStatisticsOperator


def components(n):
    return [{"name": f"v{i}", "unit": "test_only"} for i in range(n)]


def episode(values):
    ref = EpisodeRef.from_source(
        SourceRef(
            format_name="lerobot_v21", dataset_uri="file:///test", episode_key="0", source_order=0
        ),
        frame_count=len(values),
    )
    return Episode(
        ref, fields={"action": deepcopy(values)}, metadata={"fps": 10, "frame_count": len(values)}
    )


def test_affine_concatenation_statistics_and_filtered_topology():
    config = {
        "action": {
            "inputs": [
                {"field": "action", "indices": [1], "scale": [-1], "offset": [1]},
                {"field": "action", "indices": [0]},
            ],
            "components": components(2),
        }
    }
    registry = create_builtin_registry()
    op = registry.create(
        "action_transform", kind=ComponentKind.OPERATOR, parameters={"fields": config}
    )
    op._registered_dataset_outputs = registry.resolve_dataset_outputs(
        "action_transform", {"fields": config}
    )
    for filtered in (False, True):
        item = episode([[3, 0], [4, 1]])
        if filtered:
            item.mark_filtered("quality", "test")
        op.process(EpisodeTask.from_episodes([item]))
        assert item.fields["action"] == [[3, 0], [4, 1]]
        assert item.fields["roboflywheel.action"] == [[1, 3], [0, 4]]
        assert item.dataset_outputs["roboflywheel.action"].value == [[1, 3], [0, 4]]
        assert item.is_active != filtered
        if not filtered:
            stats = FieldStatisticsOperator(
                fields={"roboflywheel.action": {"components": components(2)}}
            )
            stats.process(EpisodeTask.from_episodes([item]))
            assert item.metadata["operator_results"]["field_statistics"]["fields"][
                "roboflywheel.action"
            ]["mean"] == [0.5, 3.5]


def test_rotation_and_configuration_binding():
    cfg = {
        "action": {
            "inputs": [
                {
                    "field": "action",
                    "indices": [0, 1, 2, 3],
                    "rotation": {
                        "source_type": "quaternion",
                        "target_type": "axis_angle",
                        "source_order": "wxyz",
                    },
                }
            ],
            "components": components(3),
        }
    }
    item = episode([[2**-0.5, 0, 0, 2**-0.5]])
    op = ActionTransformOperator(fields=cfg)
    op.process_episode(item)
    np.testing.assert_allclose(
        item.fields["roboflywheel.action"], [[0, 0, math.pi / 2]], atol=1e-12
    )
    assert resolve_outputs({"fields": cfg})[0].schema["shape"] == [3]
    with pytest.raises(ConfigurationError):
        ActionTransformOperator(fields={"user_path": cfg["action"]})
    cfg["action"]["components"] = components(7)
    with pytest.raises(ConfigurationError):
        ActionTransformOperator(fields=cfg)


def test_stable_population_merge_and_bounds():
    values = np.random.default_rng(10).normal(size=(99, 3)) + 1e6
    expected = compute_statistics(values, 3)
    merged = None
    for part in np.array_split(values, 7):
        merged = merge_statistics(merged, compute_statistics(part, 3))
    for key in expected:
        np.testing.assert_allclose(merged[key], expected[key], rtol=1e-9)


def test_nonfinite_and_zero_quaternion_fail():
    with pytest.raises(EpisodeDataError):
        compute_statistics([[float("nan")]], 1)
    cfg = {
        "action": {
            "inputs": [
                {
                    "field": "action",
                    "indices": [0, 1, 2, 3],
                    "rotation": {"source_type": "quaternion", "target_type": "axis_angle"},
                }
            ],
            "components": components(3),
        }
    }
    item = episode([[0, 0, 0, 0]])
    ActionTransformOperator(fields=cfg).process(EpisodeTask.from_episodes([item]))
    assert item.terminal_outcome.value == "failed"


def test_statistics_overflow_is_an_episode_error():
    with pytest.raises(EpisodeDataError, match="overflow"):
        compute_statistics([[1e308], [-1e308]], 1)


def test_native_lerobot_grouped_names_preserve_vector_dimension():
    from recipe.govern.contracts import native_components

    assert native_components("action", {"shape": [2], "names": {"motors": ["x", "y"]}}) == [
        {"name": "x", "unit": "unspecified"},
        {"name": "y", "unit": "unspecified"},
    ]
