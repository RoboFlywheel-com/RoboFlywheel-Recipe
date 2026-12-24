"""Contract tests for lazy Episode fields (ADR 0028)."""

from __future__ import annotations

import pickle
from typing import Any

import pytest

from recipe.common.core.fields import EpisodeFields, EpisodeFieldsRequest
from recipe.common.core.models import Episode, EpisodeRef, SourceRef

_LOAD_CALLS: dict[str, int] = {}


class _CountingLoader:
    """Module-level picklable loader recording how often it loads."""

    def __init__(self, payload: dict[str, Any] | None = None, *, key: str = "default") -> None:
        self.payload = payload if payload is not None else {"action": [[0.1], [0.2]]}
        self.key = key

    def load_fields(self, request: EpisodeFieldsRequest) -> dict[str, Any]:
        _LOAD_CALLS[self.key] = _LOAD_CALLS.get(self.key, 0) + 1
        return self.payload


class _NonMappingLoader:
    def load_fields(self, request: EpisodeFieldsRequest) -> object:
        return [("action", [[0.1]])]


def _request(episode_uid: str = "ep_test") -> EpisodeFieldsRequest:
    return EpisodeFieldsRequest(
        data_key="data/chunk-000/episode_000000.parquet",
        columns=("action",),
        field_map={"action": "action"},
        expected_frame_count=None,
        episode_uid=episode_uid,
    )


@pytest.fixture(autouse=True)
def _reset_load_calls() -> None:
    _LOAD_CALLS.clear()


def _loads(key: str = "default") -> int:
    return _LOAD_CALLS.get(key, 0)


def test_eager_mapping_behaves_like_a_dict() -> None:
    fields = EpisodeFields({"action": [[0.1]]})

    assert fields["action"] == [[0.1]]
    fields["score"] = 1.5
    assert fields.get("score") == 1.5
    assert "action" in fields
    assert len(fields) == 2
    assert dict(fields) == {"action": [[0.1]], "score": 1.5}
    del fields["score"]
    assert fields == {"action": [[0.1]]}


def test_lazy_loads_once_on_first_read() -> None:
    fields = EpisodeFields.lazy(loader=_CountingLoader(), request=_request())

    assert not fields.is_materialized
    assert _loads() == 0
    assert fields["action"] == [[0.1], [0.2]]
    assert fields.is_materialized
    assert fields["action"] == [[0.1], [0.2]]
    assert _loads() == 1


def test_no_access_means_no_load() -> None:
    fields = EpisodeFields.lazy(loader=_CountingLoader(), request=_request())

    repr(fields)
    fields.retained_payload()
    assert not fields.is_materialized
    assert not fields.is_promoted

    assert _loads() == 0
    assert fields.retained_payload() is None


def test_write_triggers_load_before_mutating() -> None:
    fields = EpisodeFields.lazy(loader=_CountingLoader(), request=_request())

    fields["added_value"] = 2

    assert _loads() == 1
    assert fields == {"action": [[0.1], [0.2]], "added_value": 2}


def test_membership_and_iteration_trigger_load() -> None:
    fields = EpisodeFields.lazy(loader=_CountingLoader(), request=_request())

    assert "action" in fields
    assert list(fields) == ["action"]
    assert _loads() == 1


def test_loader_must_return_a_mapping() -> None:
    fields = EpisodeFields.lazy(loader=_NonMappingLoader(), request=_request())  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="must return a Mapping"):
        fields["action"]


def test_lazy_requires_a_valid_loader_and_request() -> None:
    with pytest.raises(TypeError, match="load_fields"):
        EpisodeFields.lazy(loader=object(), request=_request())
    with pytest.raises(TypeError, match="EpisodeFieldsRequest"):
        EpisodeFields.lazy(loader=_CountingLoader(), request="data-key")  # type: ignore[arg-type]


def test_pickle_without_promote_drops_payload_and_reloads() -> None:
    fields = EpisodeFields.lazy(loader=_CountingLoader(), request=_request())
    fields["action"]
    assert _loads() == 1

    restored = pickle.loads(pickle.dumps(fields))

    assert not restored.is_materialized
    assert restored.retained_payload() is None
    assert restored["action"] == [[0.1], [0.2]]
    assert _loads() == 2


def test_pickle_with_promote_carries_payload_without_loader() -> None:
    fields = EpisodeFields.lazy(loader=_CountingLoader(), request=_request())
    fields["action"]
    fields.promote()

    restored = pickle.loads(pickle.dumps(fields))

    assert restored.is_materialized
    assert restored.is_promoted
    assert restored == {"action": [[0.1], [0.2]]}
    assert restored["action"] == [[0.1], [0.2]]
    assert _loads() == 1


def test_promote_before_materialize_keeps_fields_lazy() -> None:
    fields = EpisodeFields.lazy(loader=_CountingLoader(), request=_request())
    fields.promote()

    restored = pickle.loads(pickle.dumps(fields))

    assert not restored.is_materialized
    assert restored["action"] == [[0.1], [0.2]]
    assert _loads() == 1


def test_eager_pickle_preserves_data() -> None:
    restored = pickle.loads(pickle.dumps(EpisodeFields({"action": [[0.1]]})))

    assert restored == {"action": [[0.1]]}


def test_episode_wraps_plain_dict_fields() -> None:
    ref = EpisodeRef.from_source(
        SourceRef(
            format_name="lerobot_v21",
            dataset_uri="file:///data/dataset",
            episode_key="0",
            source_order=0,
            data_path="data/chunk-000/episode_000000.parquet",
        ),
        frame_count=2,
    )

    episode = Episode(ref=ref, fields={"action": [[0.1]]})

    assert isinstance(episode.fields, EpisodeFields)
    assert episode.fields["action"] == [[0.1]]
    episode.fields["added_value"] = 2
    assert episode.fields == {"action": [[0.1]], "added_value": 2}
