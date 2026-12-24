from copy import deepcopy

import pytest
from tests.unit.training.test_samples import sample_spec

from recipe.common.core.errors import ConfigurationError
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.sample_semantics import sample_field_semantics


def datasets():
    return [
        {
            "fields": {
                name: {"components": [{"name": "v0", "unit": "test"}]}
                for name in ("observation.state", "action")
            }
        }
    ]


@pytest.mark.parametrize("reference", ["same_frame_state", "window_start_state"])
def test_delta_contract_and_encoding_identity(reference):
    raw = sample_spec()
    binding = raw["bindings"]["source"]
    binding["action_delta"] = {
        "reference": reference,
        "action_indices": [0],
        "state_indices": [0],
    }
    spec = TrainingSampleSpec.from_dict(raw)
    changed = deepcopy(raw)
    changed["bindings"]["source"]["action_delta"] = None
    assert spec.encoding_dict() != TrainingSampleSpec.from_dict(changed).encoding_dict()
    binding = spec.bindings["source"]
    semantic = sample_field_semantics(datasets()[0], binding, "action", action_horizon=50)
    assert semantic["encoding"]["delta"]["reference"] == reference
    changed_data = datasets()[0]
    changed_data["fields"]["observation.state"]["transform_digest"] = "different-polarity"
    assert semantic != sample_field_semantics(changed_data, binding, "action", action_horizon=50)
    if reference == "window_start_state":
        assert semantic != sample_field_semantics(
            datasets()[0], binding, "action", action_horizon=49
        )
        with pytest.raises(ValueError, match="action_horizon"):
            sample_field_semantics(datasets()[0], binding, "action")


@pytest.mark.parametrize("reference", ["same_frame_state", "window_start_state"])
@pytest.mark.parametrize("fault", ["action_range", "state_range", "unit"])
def test_delta_rejects_incompatible_field_mapping(reference, fault):
    raw = sample_spec()
    raw["bindings"]["source"]["action_delta"] = {
        "reference": reference,
        "action_indices": [1 if fault == "action_range" else 0],
        "state_indices": [1 if fault == "state_range" else 0],
    }
    binding = TrainingSampleSpec.from_dict(raw).bindings["source"]
    dataset = datasets()[0]
    if fault == "unit":
        dataset["fields"]["observation.state"]["components"][0]["unit"] = "other_unit"
    with pytest.raises(ValueError, match="units differ|out of range"):
        sample_field_semantics(dataset, binding, "action", action_horizon=50)


@pytest.mark.parametrize(
    "fault", ["anchor", "negative", "unequal", "normalization", "duplicate_view"]
)
def test_invalid_alignment_configuration(fault):
    raw = sample_spec()
    b = raw["bindings"]["source"]
    b["action_delta"] = {
        "reference": "same_frame_state",
        "action_indices": [0],
        "state_indices": [0],
    }
    if fault == "anchor":
        b["action_delta"]["reference"] = "window_start"
    elif fault == "negative":
        b["action_delta"]["action_indices"] = [-1]
    elif fault == "unequal":
        b["action_delta"]["state_indices"] = [0, 0]
    elif fault == "normalization":
        b["normalization"] = {}
    else:
        b["view_aliases"] = {"absent": "image_1"}
    with pytest.raises(ConfigurationError):
        TrainingSampleSpec.from_dict(raw)


def test_media_platform_changes_library_implementation_identity(monkeypatch):
    pytest.importorskip("av")
    from recipe.training import sample_library

    first = sample_library.implementation_identity()
    monkeypatch.setattr(sample_library.platform, "machine", lambda: "different-architecture")
    second = sample_library.implementation_identity()
    assert first != second
    assert second["media_platform"]["machine"] == "different-architecture"


def test_old_or_different_worker_cannot_commit_encoding():
    from recipe.training.sample_runtime import validate_encoding_implementation

    validate_encoding_implementation({"implementation_digest": "current"}, "current")
    for result in ({}, {"implementation_digest": "old"}):
        with pytest.raises(ValueError, match="Worker implementation differs"):
            validate_encoding_implementation(result, "current")
