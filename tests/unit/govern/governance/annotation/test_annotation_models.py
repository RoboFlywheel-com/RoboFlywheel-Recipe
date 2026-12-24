from __future__ import annotations

from copy import deepcopy

import pytest

from recipe.govern.governance.annotation import (
    DerivationProducer,
    DerivationResult,
    DerivedEpisodeSpec,
    EpisodeDerivation,
    EpisodeViewRef,
)

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def _derivation() -> EpisodeDerivation:
    return EpisodeDerivation(
        parent_episode_uid="ep_parent",
        parent_episode_index=7,
        dataset_uri="file:///datasets/example",
        producer=DerivationProducer.from_parameters(
            name="example_derivation",
            version="1",
            parameters={"label": "pick", "threshold": 0.5},
        ),
        result=DerivationResult(
            children=(
                DerivedEpisodeSpec(
                    child_key="subtask:pick",
                    order=0,
                    view_ref=EpisodeViewRef(
                        parent_episode_uid="ep_parent",
                        sample_start=3,
                        sample_end=11,
                    ),
                    field_patch={"label": "pick"},
                    metadata_patch={"language": "en"},
                    media_patch={},
                ),
            )
        ),
    )


def test_derivation_contracts_strictly_round_trip() -> None:
    derivation = _derivation()
    child = derivation.result.children[0]
    assert child.view_ref is not None

    assert DerivationProducer.from_dict(derivation.producer.to_dict()) == derivation.producer
    assert EpisodeViewRef.from_dict(child.view_ref.to_dict()) == child.view_ref
    assert DerivedEpisodeSpec.from_dict(child.to_dict()) == child
    assert DerivationResult.from_dict(derivation.result.to_dict()) == derivation.result
    assert EpisodeDerivation.from_dict(derivation.to_dict()) == derivation


def test_empty_derivation_result_strictly_round_trips() -> None:
    result = DerivationResult(children=(), empty_reason="no segment detected")

    assert DerivationResult.from_dict(result.to_dict()) == result


@pytest.mark.parametrize(
    ("path", "mutation", "message"),
    [
        ("episode", lambda raw: raw.update(unexpected=True), "unknown"),
        ("episode", lambda raw: raw.pop("producer"), "missing"),
        (
            "episode",
            lambda raw: raw.update(producer="not-a-mapping"),
            "producer and result",
        ),
        (
            "result",
            lambda raw: raw["result"].update(children="not-a-list"),
            "children must be a list",
        ),
        (
            "child",
            lambda raw: raw["result"]["children"][0].update(view_ref=[]),
            "view_ref must be a mapping",
        ),
        (
            "view",
            lambda raw: raw["result"]["children"][0]["view_ref"].update(extra=1),
            "unknown",
        ),
    ],
)
def test_derivation_contracts_reject_unknown_missing_and_invalid_nested_fields(
    path: str,
    mutation: object,
    message: str,
) -> None:
    del path
    raw = deepcopy(_derivation().to_dict())
    assert callable(mutation)
    mutation(raw)

    with pytest.raises(ValueError, match=message):
        EpisodeDerivation.from_dict(raw)
