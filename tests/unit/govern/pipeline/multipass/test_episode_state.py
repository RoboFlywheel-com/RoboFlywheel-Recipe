from __future__ import annotations

import json
import pickle
from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.fields import EpisodeFields, EpisodeFieldsRequest
from recipe.common.core.models import (
    Episode,
    EpisodeMedia,
    EpisodeRef,
    GovernanceOutcome,
    GovernanceRecord,
    SourceRef,
)
from recipe.common.media import MediaAccessor
from recipe.common.media.store import DirectPosixMediaFileStore, LocalMediaFileStore
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.govern.pipeline.multipass.episode_state import (
    apply_converge_decision,
    capture_episode_baseline,
    capture_episode_state,
    restore_episode_state,
)
from recipe.govern.pipeline.multipass.models import DecisionOutcome
from recipe.govern.pipeline.multipass.task_state import TaskStateStore, task_state_identity


def _episode() -> Episode:
    return Episode(
        ref=EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri="file:///source",
                episode_key="0",
                source_order=0,
                data_path="data/episode_000000.parquet",
            ),
            frame_count=3,
        ),
        metadata={"task_names": ("test",), "source_value": "old"},
        governance=[GovernanceRecord("reader", GovernanceOutcome.PASSED)],
    )


class _Loader:
    def __init__(self) -> None:
        self.calls = 0

    def load_fields(self, request: EpisodeFieldsRequest) -> dict[str, Any]:
        self.calls += 1
        return {"action": [[0.0], [1.0], [2.0]]}


def test_minimal_state_roundtrip_keeps_all_business_facts_and_is_idempotent() -> None:
    episode = _episode()
    baseline = capture_episode_baseline(episode)
    episode.metadata["source_value"] = "new"
    episode.metadata["extra"] = {"value": 42}
    episode.metadata["operator_results"] = {"signature": {"count": 3}}
    episode.add_tag("quality", stage_name="quality")
    episode.record_score("confidence", 0.8, stage_name="quality", operator_name="quality")
    for name, value in (("text", "ok"), ("count", 3), ("fraction", 0.5), ("flag", True)):
        episode.record_attribute(name, value, stage_name="quality")
    episode.record_passed("quality", "computed")
    state = capture_episode_state(episode, baseline, metadata_keys=("source_value", "extra"))
    assert "source_ref" not in state
    assert "episode_uid" not in state
    assert "fields" not in state
    assert {record["value_type"] for record in state["attributes"]} == {
        "string",
        "int",
        "float",
        "bool",
    }

    restored = _episode()
    restore_episode_state(restored, state)
    restore_episode_state(restored, state)
    assert restored.governance == episode.governance
    assert restored.tags == episode.tags
    assert restored.tag_records == episode.tag_records
    assert restored.scores == episode.scores
    assert restored.attributes == episode.attributes
    assert restored.metadata["operator_results"] == episode.metadata["operator_results"]
    assert restored.metadata["source_value"] == "new"
    assert restored.metadata["extra"] == {"value": 42}
    assert restored.metadata["task_names"] == ("test",)


def test_metadata_deletion_is_explicit_and_unknown_changes_fail() -> None:
    episode = _episode()
    baseline = capture_episode_baseline(episode)
    del episode.metadata["source_value"]
    with pytest.raises(DataInvariantError, match="undeclared"):
        capture_episode_state(episode, baseline)
    state = capture_episode_state(episode, baseline, metadata_keys=("source_value",))
    assert state["metadata_patch"]["delete"] == ["source_value"]
    restored = _episode()
    restore_episode_state(restored, state)
    assert "source_value" not in restored.metadata


def test_direct_restore_detaches_metadata_without_whole_state_json_roundtrip(monkeypatch):
    from recipe.govern.pipeline.multipass import episode_state

    source = _episode()
    baseline = capture_episode_baseline(source)
    source.metadata["business"] = {"values": [1, {"nullable": None, "flag": True}]}
    source.add_tag("checked", stage_name="quality")
    source.record_score("quality", 0.123456, stage_name="quality")
    source.record_passed("quality")
    state = capture_episode_state(source, baseline, metadata_keys=("business",))
    # The public restore API also accepts the tuple containers normalized by JSON.
    state["metadata_patch"]["set"]["business"]["tuple"] = (1, {"values": (2, 3)})
    for key in ("tags", "tag_records", "scores", "attributes", "governance"):
        state[key] = tuple(state[key])
    state["metadata_patch"]["delete"] = ()
    before = deepcopy(state)
    monkeypatch.setattr(
        episode_state,
        "_json_value",
        lambda *a, **kw: pytest.fail("whole-state JSON normalization must not run on restore"),
    )
    target = _episode()
    restore_episode_state(target, state)
    restore_episode_state(target, state)
    assert target.scores == source.scores
    assert target.governance == source.governance
    assert target.metadata["business"]["tuple"] == [1, {"values": [2, 3]}]
    target.metadata["business"]["values"][1]["flag"] = False
    target.metadata["business"]["tuple"][1]["values"].append(4)
    assert state == before


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), {1: "bad"}, object()])
def test_direct_restore_rejects_invalid_nested_values_before_mutating_episode(invalid):
    source = _episode()
    state = capture_episode_state(source, capture_episode_baseline(source))
    state["metadata_patch"]["set"]["business"] = {"nested": [invalid]}
    target = _episode()
    before = deepcopy(target.metadata), list(target.governance), target.activity
    with pytest.raises(DataInvariantError):
        restore_episode_state(target, state)
    assert (target.metadata, target.governance, target.activity) == before


def test_persisted_float_precision_keeps_small_values_and_matches_reader_baseline(tmp_path):
    from recipe.common.core.conditional import StageCondition, StageExecutionRule

    def reader_episode():
        episode = _episode()
        episode.record_score("quality", 0.123456789012345, stage_name="reader")
        episode.record_attribute("tiny", 0.00000123456789, stage_name="reader")
        return episode

    episode = reader_episode()
    baseline = capture_episode_baseline(episode)
    episode.metadata["business"] = {
        "tiny": 0.00000123456789,
        "nested": [123456.789012345, 1, True, None],
        "literal_json": '{"tiny":0.00000123456789}',
    }
    state = capture_episode_state(episode, baseline, metadata_keys=("business",))
    store = TaskStateStore(tmp_path, run_id="run", segment="pass1", plan_digest="plan")
    store.write("task", task_digest="refs", states=(state,))
    assert episode.scores[0].value == 0.123456789012345
    assert episode.attributes[0].value == 0.00000123456789
    assert episode.metadata["business"]["nested"][0] == 123456.789012345
    rule = StageExecutionRule(when=StageCondition("reader", "score", "quality", 0.1234569, 1.0))
    fresh_pass2, resumed_pass2 = reader_episode(), reader_episode()
    for target, saved in ((fresh_pass2, state), (resumed_pass2, store.load("task")[0])):
        restore_episode_state(target, saved)
        restore_episode_state(target, saved)
        assert target.scores[0].value == 0.123457
        assert target.attributes[0].value == 0.00000123457
        assert target.metadata["business"] == {
            "tiny": 0.00000123457,
            "nested": [123456.789012, 1, True, None],
            "literal_json": '{"tiny":0.00000123456789}',
        }
        assert type(target.metadata["business"]["nested"][1]) is int
        assert type(target.metadata["business"]["nested"][2]) is bool
        assert rule.evaluate(target, "next") == (True, None)


def test_undeclared_float_change_is_not_hidden_by_persistence_rounding():
    episode = _episode()
    episode.metadata["business"] = 0.12345671
    baseline = capture_episode_baseline(episode)
    episode.metadata["business"] = 0.12345672
    with pytest.raises(DataInvariantError, match="undeclared.*business"):
        capture_episode_state(episode, baseline)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (True, 1),
        (1, 1.0),
        ({"flag": True}, {"flag": 1}),
        ({"nested": [1, True]}, {"nested": [1.0, 1]}),
    ],
)
def test_metadata_json_type_changes_survive_parquet_restore(tmp_path, before, after) -> None:
    episode = _episode()
    episode.metadata["business"] = deepcopy(before)
    baseline = capture_episode_baseline(episode)
    episode.metadata["business"] = deepcopy(after)
    state = capture_episode_state(episode, baseline, metadata_keys=("business",))
    assert "business" in state["metadata_patch"]["set"]
    store = TaskStateStore(tmp_path, run_id="run", segment="pass1", plan_digest="plan")
    store.write("task", task_digest=task_state_identity((episode.ref,)), states=(state,))
    restored = _episode()
    restored.metadata["business"] = deepcopy(before)
    restore_episode_state(restored, store.load("task")[0])
    assert json.dumps(restored.metadata["business"], sort_keys=True) == json.dumps(
        after, sort_keys=True
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [(True, 1), (1, 1.0), ({"flag": True}, {"flag": 1}), ([True, 1], [1, 1.0])],
)
def test_undeclared_json_type_changes_are_rejected(before, after) -> None:
    episode = _episode()
    episode.metadata["business"] = deepcopy(before)
    baseline = capture_episode_baseline(episode)
    episode.metadata["business"] = deepcopy(after)
    with pytest.raises(DataInvariantError, match="undeclared.*business"):
        capture_episode_state(episode, baseline)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object(), {1: "wrong key"}])
def test_unsupported_metadata_values_cannot_commit(value: Any) -> None:
    episode = _episode()
    baseline = capture_episode_baseline(episode)
    episode.metadata["operator_results"] = {"result": value}
    with pytest.raises(DataInvariantError):
        capture_episode_state(episode, baseline)


def test_baseline_never_loads_fields_and_read_only_access_is_supported() -> None:
    episode = _episode()
    loader = _Loader()
    episode.fields = EpisodeFields.lazy(
        loader=loader,
        request=EpisodeFieldsRequest("data", (), {}, 3, episode.episode_uid),
    )
    baseline = capture_episode_baseline(episode)
    assert not episode.fields.is_materialized
    capture_episode_state(episode, baseline)
    assert loader.calls == 0
    assert episode.fields["action"] == [[0.0], [1.0], [2.0]]
    assert loader.calls == 1
    capture_episode_state(episode, baseline)
    assert loader.calls == 1


def test_source_mutation_guards_survive_cross_stage_serialization() -> None:
    episode = _episode()
    loader = _Loader()
    episode.fields = EpisodeFields.lazy(
        loader=loader,
        request=EpisodeFieldsRequest("data", (), {}, 3, episode.episode_uid),
    )
    baseline = capture_episode_baseline(episode)
    episode.metadata["_multipass_baseline"] = baseline
    episode = pickle.loads(pickle.dumps(episode))
    baseline = episode.metadata.pop("_multipass_baseline")
    assert not episode.fields.is_materialized
    episode.fields["action"][0][0] = 9.0
    with pytest.raises(DataInvariantError, match="in place"):
        capture_episode_state(episode, baseline)


def test_source_fields_cannot_be_replaced_or_written() -> None:
    episode = _episode()
    baseline = capture_episode_baseline(episode)
    with pytest.raises(DataInvariantError, match="modify source fields"):
        episode.fields["action"] = [1.0]
    episode.fields = EpisodeFields({"action": [1.0]})
    with pytest.raises(DataInvariantError, match="replace source fields"):
        capture_episode_state(episode, baseline)


@pytest.mark.parametrize("direct", [True, False])
def test_lazy_media_measurement_survives_stage_serialization_and_pins_source(tmp_path, direct):
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / "video.mp4").write_bytes(b"compressed-video")
    declared = PosixArtifactStore(source_root, scope=StorageScope.NODE_LOCAL)
    shared = PosixArtifactStore(source_root, scope=StorageScope.CLUSTER_SHARED)
    episode = _episode()
    episode.media["ego"] = EpisodeMedia(
        ArtifactRef(
            location=declared.resolve("video.mp4", role=StorageRole.ARTIFACT),
            kind="media",
            size_bytes=0,
            state=ArtifactState.PRESENT_UNVERIFIED,
        )
    )
    episode.metadata["_multipass_baseline"] = capture_episode_baseline(episode)
    episode = pickle.loads(pickle.dumps(episode))
    files = (
        DirectPosixMediaFileStore(store_id="media", node_id="node")
        if direct
        else LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="node")
    )
    accessor = MediaAccessor(sources=StoreSet({"source": shared}), files=files)
    with accessor.acquire(episode, "ego") as lease:
        assert lease.path.read_bytes() == b"compressed-video"
    episode = pickle.loads(pickle.dumps(episode))
    baseline = episode.metadata.pop("_multipass_baseline")
    measured = episode.media["ego"].source_ref
    assert measured.version is not None and measured.size_bytes == len(b"compressed-video")
    assert measured.location.scope is StorageScope.CLUSTER_SHARED
    assert baseline.media_sources["ego"] == measured
    assert "media" not in capture_episode_state(episode, baseline)
    with pytest.raises(DataInvariantError, match="source media references"):
        episode.media["ego"] = replace(
            episode.media["ego"], source_ref=replace(measured, version="changed")
        )
    episode.media.update(
        ego=replace(episode.media["ego"], source_ref=replace(measured, version="bad"))
    )
    with pytest.raises(DataInvariantError, match="source media references"):
        capture_episode_state(episode, baseline)


def test_first_media_measurement_cannot_redirect_the_declared_source(tmp_path):
    store = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    episode = _episode()
    declared = ArtifactRef(
        location=store.resolve("video.mp4", role=StorageRole.ARTIFACT),
        kind="media",
        size_bytes=0,
        state=ArtifactState.PRESENT_UNVERIFIED,
    )
    episode.media["ego"] = EpisodeMedia(declared)
    baseline = capture_episode_baseline(episode)
    redirected = replace(
        declared,
        location=store.resolve("other.mp4", role=StorageRole.ARTIFACT),
        version="measured",
        size_bytes=10,
    )
    with pytest.raises(DataInvariantError, match="source media references"):
        episode.media["ego"] = EpisodeMedia(redirected)
    capture_episode_state(episode, baseline)


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("replace_source", ["size", "same_size", None])
def test_measured_media_identity_survives_task_state_and_rejects_replacement(
    tmp_path, direct, replace_source
):
    from recipe.govern.pipeline.multipass.task_state import TaskStateStore

    source = tmp_path / "source"
    source.mkdir()
    video = source / "video.mp4"
    original = b"original-compressed-video"
    video.write_bytes(original)
    declared = PosixArtifactStore(source, scope=StorageScope.NODE_LOCAL)
    shared = PosixArtifactStore(source, scope=StorageScope.CLUSTER_SHARED)
    media = EpisodeMedia(
        ArtifactRef(
            location=declared.resolve("video.mp4", role=StorageRole.ARTIFACT),
            kind="media",
            size_bytes=0,
            state=ArtifactState.PRESENT_UNVERIFIED,
        )
    )

    def accessor(cache):
        files = (
            DirectPosixMediaFileStore(store_id="media", node_id="node")
            if direct
            else LocalMediaFileStore(cache, store_id="media", node_id="node")
        )
        return MediaAccessor(sources=StoreSet({"source": shared}), files=files)

    episode = _episode()
    episode.media["ego"] = media
    baseline = capture_episode_baseline(episode)
    with accessor(tmp_path / "pass1-cache").acquire(episode, "ego") as lease:
        assert lease.path.read_bytes() == original
    episode.record_score("old_media_size", float(len(original)), stage_name="pass1")
    store = TaskStateStore(tmp_path / "state", run_id="run", segment="pass1", plan_digest="plan")
    store.write("task", task_digest="refs", states=(capture_episode_state(episode, baseline),))
    store.commit()
    restored_store = TaskStateStore(store.root, run_id="run", segment="pass1", plan_digest="plan")
    restored_store.validate()
    restored = _episode()
    restored.media["ego"] = media
    restore_episode_state(restored, restored_store.load("task", task_digest="refs")[0])
    assert restored.media["ego"].source_ref == episode.media["ego"].source_ref
    assert restored.scores == episode.scores
    if replace_source:
        video.write_bytes(
            b"x" * len(original)
            if replace_source == "same_size"
            else b"different-video-at-the-same-path"
        )
        with pytest.raises(DataInvariantError, match="size|version"):
            accessor(tmp_path / "pass2-cache").acquire(restored, "ego")
    else:
        with accessor(tmp_path / "pass2-cache").acquire(restored, "ego") as lease:
            assert lease.path.read_bytes() == original


def test_legacy_state_without_media_identity_is_rejected_for_lazy_media(tmp_path):
    episode = _episode()
    state = capture_episode_state(episode, capture_episode_baseline(episode))
    state.pop("source_media")
    state["schema_version"] = "1"
    episode = _episode()
    source = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    episode.media["ego"] = EpisodeMedia(
        ArtifactRef(
            location=source.resolve("video.mp4", role=StorageRole.ARTIFACT),
            kind="media",
            size_bytes=0,
            state=ArtifactState.PRESENT_UNVERIFIED,
        )
    )
    with pytest.raises(DataInvariantError, match="legacy.*frozen media identity"):
        restore_episode_state(episode, state)


def test_restored_media_cannot_redirect_the_reader_source(tmp_path):
    source = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    episode = _episode()
    episode.media["ego"] = EpisodeMedia(
        ArtifactRef(
            location=source.resolve("video.mp4", role=StorageRole.ARTIFACT),
            kind="media",
            size_bytes=0,
            state=ArtifactState.PRESENT_UNVERIFIED,
        )
    )
    state = capture_episode_state(episode, capture_episode_baseline(episode))
    state["source_media"]["ego"]["location"]["uri"] = (tmp_path / "other.mp4").as_uri()
    with pytest.raises(DataInvariantError, match="source media identity"):
        restore_episode_state(episode, state)
    assert episode.media["ego"].source_ref.location.uri == (tmp_path / "video.mp4").as_uri()


def test_legacy_state_can_restore_with_reader_pinned_media(tmp_path):
    source = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    media = EpisodeMedia(
        ArtifactRef(
            location=source.resolve("video.mp4", role=StorageRole.ARTIFACT),
            kind="media",
            size_bytes=7,
            state=ArtifactState.PRESENT_UNVERIFIED,
            version="frozen-version",
        )
    )
    episode = _episode()
    episode.media["ego"] = media
    baseline = capture_episode_baseline(episode)
    episode.record_score("quality", 0.8, stage_name="pass1")
    state = capture_episode_state(episode, baseline)
    state.pop("source_media")
    state["schema_version"] = "1"
    restored = _episode()
    restored.media["ego"] = media
    restore_episode_state(restored, state)
    assert restored.scores == episode.scores
    assert restored.media["ego"] == media


def test_lineage_changes_and_business_outputs_are_rejected() -> None:
    episode = _episode()
    baseline = capture_episode_baseline(episode)
    episode.ref = replace(episode.ref, frame_count=4)
    with pytest.raises(DataInvariantError, match="identity or lineage"):
        capture_episode_state(episode, baseline)
    episode.ref = baseline.ref
    episode.set_dataset_output("report", stage_name="first", value={"ok": True})
    with pytest.raises(DataInvariantError, match="dataset_outputs"):
        capture_episode_state(episode, baseline)


@pytest.mark.parametrize("terminal", ["filtered", "failed", "skip_remaining"])
@pytest.mark.parametrize("decision", list(DecisionOutcome))
def test_converge_preserves_prior_terminal_reason_and_records_new_decision(
    terminal: str, decision: DecisionOutcome
) -> None:
    episode = _episode()
    baseline = capture_episode_baseline(episode)
    if terminal == "filtered":
        episode.mark_filtered("first", "original reason")
    elif terminal == "failed":
        episode.mark_failed("first", "original reason")
    else:
        episode.mark_remaining_skipped("first", "original reason")
    saved = capture_episode_state(episode, baseline)
    restored = _episode()
    restore_episode_state(restored, saved)
    expected = (restored.terminal_outcome, list(restored.governance), restored.skip_remaining_stage)
    apply_converge_decision(
        restored, stage_name="dedup", decision=decision, reason_code="new reason"
    )
    apply_converge_decision(
        restored, stage_name="dedup", decision=decision, reason_code="new reason"
    )
    assert restored.terminal_outcome == expected[0]
    assert restored.governance[:-1] == expected[1]
    assert restored.skip_remaining_stage == expected[2]
    assert restored.governance[-1].outcome is GovernanceOutcome.SKIPPED
    assert f"decision={decision.value}" in restored.governance[-1].message
    assert "new reason" in restored.governance[-1].message
    assert restored.metadata["_multipass_decisions"]["dedup"] == {
        "decision": decision.value,
        "reason_code": "new reason",
    }


@pytest.mark.parametrize(
    "decision,outcome", [("keep", "passed"), ("drop", "filtered"), ("failed", "failed")]
)
def test_converge_active_state_has_one_governance_fact(decision: str, outcome: str) -> None:
    episode = _episode()
    for _ in range(2):
        apply_converge_decision(
            episode, stage_name="dedup", decision=decision, reason_code="decision"
        )
    assert [(fact.stage_name, fact.outcome.value) for fact in episode.governance] == [
        ("reader", "passed"),
        ("dedup", outcome),
    ]
    with pytest.raises(DataInvariantError, match="different decision"):
        apply_converge_decision(
            episode, stage_name="dedup", decision=decision, reason_code="changed"
        )


def test_damaged_state_is_rejected_before_mutating_episode() -> None:
    episode = _episode()
    state = capture_episode_state(episode, capture_episode_baseline(episode))
    state["attributes"] = [{"name": "a", "stage_name": "s", "value_type": "int", "value_int": True}]
    restored = _episode()
    with pytest.raises(DataInvariantError, match="type does not match"):
        restore_episode_state(restored, state)
    assert restored.metadata == _episode().metadata
    assert restored.governance == _episode().governance
