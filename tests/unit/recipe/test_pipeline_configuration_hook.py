"""Components validate cross-stage wiring before any component is constructed."""

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentKind
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec


@pytest.mark.parametrize("converge", [False, True])
def test_pipeline_validator_receives_injected_defaults_and_precedes_construction(converge):
    calls = []

    class RequiresConsumer:
        def __init__(self, *, required=True):
            pytest.fail("invalid wiring constructed a component")

        @staticmethod
        def validate_pipeline_configuration(*, parameters, recipe, index, registry):
            calls.append((parameters["required"], index, recipe.name))
            assert registry is components
            if parameters["required"]:
                raise ConfigurationError("required downstream input is absent")

    components = create_builtin_registry()
    components.register(
        name="requires_consumer",
        kind=ComponentKind.CONVERGE_OP if converge else ComponentKind.OPERATOR,
        factory=RequiresConsumer,
    )
    stage = (
        {
            "converge": {
                "op": "requires_consumer",
                "provider": {"type": "inline_evidence", "fields": {"value": "value"}},
            }
        }
        if converge
        else {"requires_consumer": {}}
    )
    spec = GovernSpec.from_dict(
        {
            "name": "wiring",
            "reader": {"type": "lerobot", "paths": ["/nonexistent/input"]},
            "pipeline": [stage],
            "writer": {"type": "governance_sidecar"},
        }
    )
    with pytest.raises(ConfigurationError, match="required downstream input is absent"):
        spec.bind(components)
    assert calls == [(True, 0, "wiring")]


def _dedup_pipeline(
    *, candidates=True, consumer=True, address="pipeline.1.dataset_embedding_dedup"
):
    pipeline = [
        {
            "video_embedding": {
                "model_id": "qwen3-vl-embedding",
                "base_url": "https://example.invalid/embedding",
                "dimension": 512,
                "output_mode": "faiss",
            }
        },
        {
            "converge": {
                "op": "dataset_embedding_dedup",
                "feature_from": "pipeline.0.video_embedding",
                "result_mode": "candidates" if candidates else "final",
                "evidence_only": True,
                "similarity_threshold": 0.993,
                "provider": {
                    "type": "inline_evidence",
                    "fields": {"operator_results": "operator_results"},
                },
            }
        },
    ]
    if consumer:
        pipeline.append({"embedding_dedup_verification": {"candidates_from": address}})
    return GovernSpec.from_dict(
        {
            "name": "split",
            "reader": {"type": "lerobot", "paths": ["/nonexistent/input"]},
            "pipeline": pipeline,
            "writer": {"type": "governance_sidecar"},
        }
    )


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"consumer": False}, "requires exactly one downstream"),
        ({"candidates": False}, "Governance output physical names must be globally unique"),
        ({"address": "pipeline.0.video_embedding"}, "requires exactly one downstream"),
    ],
)
def test_split_wiring_rejected_before_any_reader_construction(monkeypatch, options, reason):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid wiring constructed reader")

    registry = create_builtin_registry()
    monkeypatch.setattr(registry, "create", forbidden)
    with pytest.raises(ConfigurationError, match=reason):
        _dedup_pipeline(**options).bind(registry)


def test_split_binding_uses_persisted_output_stage_identity_and_hidden_candidate_schema():
    bound = _dedup_pipeline().bind(create_builtin_registry(reusable_faiss_factory=lambda: None))
    producer, consumer = (entry.component for entry in bound.pipeline_components[1:])
    assert producer.name == consumer._candidate_stage == "cv1"
    schema, catalog = bound.recipe.resolve_governance_schema(bound)
    assert "dedup_candidates_json" not in schema.by_physical_name
    assert "dedup_candidates_json" not in catalog.visible_outputs
