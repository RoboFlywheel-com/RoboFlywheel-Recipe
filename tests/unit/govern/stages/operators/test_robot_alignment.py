import json
import math
from copy import deepcopy
from urllib.parse import unquote

import pytest
from tests.robot_alignment_fixtures import alignment_contract

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.models import EpisodeMedia
from recipe.common.core.registry import ComponentKind
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


def make_operator(contract=None, registry=None, **parameters):
    registry = registry or create_builtin_registry()
    if "alignment_path" not in parameters or contract is not None:
        parameters = {"alignment": contract or alignment_contract(), **parameters}
    spec = GovernSpec.from_dict(
        {
            "name": "alignment",
            "reader": {"type": "lerobot", "paths": ["/unused"]},
            "pipeline": [{"robot_alignment": parameters}],
            "writer": {"type": "governance_sidecar"},
        }
    ).with_component_defaults(registry)
    return spec.bind(registry).pipeline_components[0].component


def make_episode():
    source = SourceRef(
        format_name="lerobot_v21", dataset_uri="file:///dataset", episode_key="0", source_order=0
    )
    episode = Episode(
        EpisodeRef.from_source(source, frame_count=3),
        fields={
            "state_pose": [[1, 2, 3, 0, math.pi / 2, 0]] * 3,
            "action_pose": [[4, 5, 6, 0, 0, yaw] for yaw in [3.1, 3.2, 3.3]],
            "feedback": [[-0.1], [0.3], [1.2]],
            "command": [[0.2], [0.4], [0.8]],
            "camera_main": [[0, 0, 1, 0, 0, 0]] * 3,
            "camera_wrist": [[1, 2, 4, 0, 0, 0]] * 3,
        },
    )
    episode.media = {
        name: EpisodeMedia(
            ArtifactRef(
                location=StorageLocation(
                    uri=f"file:///dataset/{name}.mp4",
                    backend=StorageBackend.POSIX,
                    scope=StorageScope.NODE_LOCAL,
                    role=StorageRole.ARTIFACT,
                ),
                kind="media",
                size_bytes=0,
                state=ArtifactState.PRESENT_UNVERIFIED,
            )
        )
        for name in ("main", "wrist")
    }
    episode.metadata["media_metadata"] = {name: {"shape": [180, 320, 3]} for name in episode.media}
    return episode


def test_alignment_uses_local_tcp_axis_and_preserves_source_values():
    episode = make_episode()
    original = deepcopy(episode.fields)
    make_operator().process(EpisodeTask.from_episodes([episode]))
    state = np.asarray(episode.fields["observation.state"])
    action = np.asarray(episode.fields["action"])
    np.testing.assert_allclose(state[:, :3], [[1.159, 2, 3]] * 3, atol=1e-6)
    np.testing.assert_allclose(action[:, :3], [[4, 5, 6.159]] * 3, atol=1e-6)
    np.testing.assert_allclose(state[:, -1], [0, 0.3, 1])
    np.testing.assert_allclose(action[:, -1], [0.2, 0.4, 0.8])
    assert action[0, 3] >= 0
    assert np.all(np.sum(action[1:, 3:7] * action[:-1, 3:7], axis=1) > 0.99)
    np.testing.assert_allclose(np.linalg.norm(action[:, 3:7], axis=1), 1, atol=1e-6)
    assert all(episode.fields[key] == value for key, value in original.items())
    assert (
        "origin.observation.state" not in episode.fields and "origin.action" not in episode.fields
    )
    result = episode.metadata["operator_results"]["robot_alignment"]
    assert result["gripper_clipped_values"] == 2
    assert result["cameras"]["main"]["quality"] == "candidate"
    assert result["cameras"]["wrist"]["source_mirror"] == "unknown"
    assert "T_tcp_camera" in result["cameras"]["wrist"]


def test_alignment_overwrites_main_columns_and_preserves_original_values_and_schema():
    contract = alignment_contract()
    episode = make_episode()
    episode.metadata["field_metadata"] = {
        column: {"dtype": "float64", "shape": [14]} for column in ("observation.state", "action")
    }
    for role, column in (("state", "observation.state"), ("action", "action")):
        arm = contract["arms"][0][role]
        original = [
            p + h + [0] * 7
            for p, h in zip(
                episode.fields[f"{role}_pose"],
                episode.fields["feedback" if role == "state" else "command"],
                strict=True,
            )
        ]
        episode.fields[column] = original
        for part in arm["pose"]["input"].values():
            part["input"]["column"] = column
        arm["hand"][0]["map"]["input"] = {
            "column": column,
            "slice": [6, 7],
            "layout": "vector",
        }

    original_fields = {
        column: deepcopy(episode.fields[column]) for column in ("observation.state", "action")
    }
    original_metadata = deepcopy(episode.metadata["field_metadata"])
    operator = make_operator(contract)
    operator.process_episode(episode)

    assert not episode.dataset_outputs
    for column, original in original_fields.items():
        assert episode.fields[f"origin.{column}"] == original
        assert episode.metadata["field_metadata"][f"origin.{column}"] == original_metadata[column]
    assert len(episode.fields["observation.state"][0]) == len(episode.fields["action"][0]) == 8
    np.testing.assert_allclose(episode.fields["observation.state"][0][:3], [1.159, 2, 3])
    np.testing.assert_allclose(episode.fields["action"][0][:3], [4, 5, 6.159])
    assert "alignment.state" not in episode.fields and "alignment.action" not in episode.fields
    assert episode.metadata["field_metadata"]["action"]["shape"] == [8]
    with pytest.raises(EpisodeDataError, match="output fields already exist"):
        operator.process_episode(episode)


def test_alignment_rejects_existing_original_column_before_overwriting():
    episode = make_episode()
    episode.fields["action"] = [[1.0]] * 3
    episode.fields["origin.action"] = [[2.0]] * 3
    before = deepcopy(episode.fields)

    with pytest.raises(EpisodeDataError, match="origin.action"):
        make_operator().process_episode(episode)

    assert episode.fields == before
    assert not episode.dataset_outputs


@pytest.mark.parametrize("kind", ["offset", "matrix", "unknown", "image", "rotation"])
def test_invalid_contract_fails_before_component_construction(kind):
    contract = alignment_contract()
    if kind == "offset":
        contract["arms"][0]["action"]["row_offset"] = 1
    elif kind == "matrix":
        contract["arms"][0]["tcp"]["T_parent_tcp"][0][0] = 2
    elif kind == "unknown":
        contract["surprise"] = True
    elif kind == "image":
        contract["views"][0]["image"]["ops"] = ["fliplr"]
    else:
        contract["arms"][0]["state"]["pose"]["input"]["rotation"]["encoding"] = "guessed"
    with pytest.raises(ConfigurationError):
        create_builtin_registry().validate_parameters(
            "robot_alignment", kind=ComponentKind.OPERATOR, parameters={"alignment": contract}
        )


@pytest.mark.parametrize("kind", ["nonfinite", "missing", "wrong_source", "length"])
def test_invalid_episode_never_leaves_partial_aligned_outputs(kind):
    episode = make_episode()
    if kind == "nonfinite":
        episode.fields["command"][0][0] = float("inf")
    elif kind == "missing":
        del episode.fields["action_pose"]
    elif kind == "length":
        episode.fields["command"] = [[0.2]]
    operator = (
        make_operator(source_uri="file:///other") if kind == "wrong_source" else make_operator()
    )
    with pytest.raises(EpisodeDataError):
        operator.process_episode(episode)
    assert "observation.state" not in episode.fields
    assert "action" not in episode.fields


def test_statistics_preserve_declared_transform_identity():
    registry = create_builtin_registry()
    assert not registry.resolve_field_semantics(
        "robot_alignment", {"alignment": alignment_contract()}
    )
    episode = make_episode()
    make_operator().process_episode(episode)
    semantics = episode.metadata["operator_results"]["robot_alignment"]["field_semantics"]
    fields = {key: {"components": value["components"]} for key, value in semantics.items()}
    statistics = registry.create(
        "field_statistics", kind=ComponentKind.OPERATOR, parameters={"fields": fields}
    )
    statistics.process_episode(episode)
    reports = episode.metadata["operator_results"]["field_statistics"]["fields"]
    assert reports["action"]["transform_digest"] == semantics["action"]["transform_digest"]
    assert reports["observation.state"]["components"][0]["unit"] == "m"


@pytest.mark.parametrize("kind", ["missing_view", "wrong_size"])
def test_view_binding_is_checked_before_alignment_outputs(kind):
    episode = make_episode()
    if kind == "missing_view":
        del episode.media["main"]
    else:
        episode.metadata["media_metadata"]["main"]["shape"] = [360, 640, 3]
    with pytest.raises(EpisodeDataError):
        make_operator().process_episode(episode)
    assert not episode.dataset_outputs


def test_camera_overflow_does_not_leave_partial_aligned_fields():
    contract = alignment_contract()
    camera_frame = deepcopy(contract["base"]["source_frames"]["base"])
    camera_frame["T_base_source"][0][3] = 1e308
    contract["base"]["source_frames"]["camera_only"] = camera_frame
    contract["views"][0]["camera"]["extrinsics"]["source_frame"] = "camera_only"
    episode = make_episode()
    episode.fields["camera_main"] = [[1e308, 0, 0, 0, 0, 0]] * 3
    with pytest.raises(EpisodeDataError, match="camera"):
        make_operator(contract).process_episode(episode)
    assert not episode.dataset_outputs
    assert "observation.state" not in episode.fields


@pytest.mark.parametrize("remote", [False, True])
def test_alignment_and_camera_are_deterministic_published_files(tmp_path, remote):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.media._artifacts import read_operator_file
    from recipe.common.storage import OssArtifactStore, PosixArtifactStore

    store = (
        OssArtifactStore("oss://alignment-tests/results", transport=FakeOssTransport())
        if remote
        else PosixArtifactStore(tmp_path / "results", scope=StorageScope.NODE_LOCAL, create=True)
    )
    registry = create_builtin_registry(artifact_store_factory=lambda: store)
    episode = make_episode()
    operator = make_operator(registry=registry)
    operator.setup()
    operator.process_episode(episode)
    artifact = episode.metadata["operator_artifacts"]["robot_alignment"]
    files = {file["name"]: file for file in artifact["files"]}
    aligned = pq.read_table(pa.BufferReader(read_operator_file(files["alignment.parquet"], store)))
    assert set(aligned.column_names) == {"observation.state", "action"}
    assert aligned.schema.field("action").type == pa.list_(pa.float32(), 8)
    assert aligned.num_rows == 3
    np.testing.assert_allclose(
        np.asarray(aligned["action"].to_pylist())[:, :3], [[4, 5, 6.159]] * 3
    )
    assert not episode.dataset_outputs
    camera = json.loads(read_operator_file(files["camera_geometry.json"], store))
    assert camera["episode_uid"] == episode.episode_uid
    assert camera["source_ref"] == episode.source_ref.to_dict()
    assert camera["frame_count"] == 3
    assert camera["pose_reference"]["field"] == "observation.state"
    assert camera["pose_reference"]["arm_order"] == ["arm0"]
    main, wrist = camera["views"]["main"], camera["views"]["wrist"]
    assert main["quality"] == "candidate" and wrist["source_mirror"] == "unknown"
    np.testing.assert_allclose(np.asarray(main["T_base_camera"])[:3, 3], [0, 0, 1])
    # The non-identity TCP orientation makes a reversed mounting chain observable.
    tcp = np.eye(4)
    tcp[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    tcp[:3, 3] = [1.159, 2, 3]
    np.testing.assert_allclose((tcp @ wrist["T_tcp_camera"])[:3, 3], [1, 2, 4], atol=1e-7)
    manifest = json.loads(
        read_operator_file(
            {"name": "manifest.json", "artifact_ref": artifact["manifest_ref"]}, store
        )
    )
    assert manifest["files"] == artifact["files"]
    assert manifest["outputs"] == {
        "aligned_fields": "alignment.parquet",
        "camera_geometry": "camera_geometry.json",
    }
    assert manifest["episode_uid"] == episode.episode_uid
    replay = make_episode()
    operator.process_episode(replay)
    assert replay.metadata["operator_artifacts"]["robot_alignment"] == artifact


@pytest.mark.parametrize("remote", [False, True])
def test_alignment_file_is_frozen_before_binding(tmp_path, remote):
    from tests.storage_fakes import FakeOssTransport

    from recipe.common.media._artifacts import publish_operator_files
    from recipe.common.storage import OssArtifactStore, StoreSet

    contract = alignment_contract()
    path = tmp_path / "alignment.json"
    path.write_text(json.dumps(contract))
    if remote:
        store = OssArtifactStore("oss://alignment-tests/input", transport=FakeOssTransport())
        file = publish_operator_files({"参数/对齐.json": path}, store)[0]
        uri = unquote(file["artifact_ref"]["location"]["uri"])
        stores = StoreSet({"input": store})
        registry = create_builtin_registry(source_stores_factory=lambda: stores)
    else:
        uri = str(path)
        registry = create_builtin_registry()
    operator = make_operator(registry=registry, alignment_path=uri)
    path.unlink()
    episode = make_episode()
    operator.process_episode(episode)
    assert operator.contract == contract
    np.testing.assert_allclose(episode.fields["observation.state"][0][:3], [1.159, 2, 3])


@pytest.mark.parametrize("payload", ["[]", "{broken", "{}"])
def test_invalid_alignment_file_fails_without_constructing_operator(tmp_path, monkeypatch, payload):
    from recipe.govern.stages.operators.robot_alignment import RobotAlignmentOperator

    path = tmp_path / "alignment.json"
    path.write_text(payload)
    registry = create_builtin_registry()
    constructed = []
    monkeypatch.setattr(RobotAlignmentOperator, "__init__", lambda *a, **kw: constructed.append(1))
    with pytest.raises(ConfigurationError, match="alignment"):
        registry.validate_parameters(
            "robot_alignment", kind=ComponentKind.OPERATOR, parameters={"alignment_path": str(path)}
        )
    assert not constructed


def test_alignment_path_conflicts_with_inline_contract(tmp_path):
    with pytest.raises(ConfigurationError, match="exactly one"):
        make_operator(alignment_contract(), alignment_path=str(tmp_path / "alignment.json"))


def test_govern_yaml_binds_stage_files_relative_to_recipe(tmp_path, monkeypatch):
    (tmp_path / "alignment.json").write_text(json.dumps(alignment_contract()))
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        "name: alignment\n"
        "reader: {type: lerobot, paths: [/unused]}\n"
        "pipeline: [{robot_alignment: {alignment_path: alignment.json}}]\n"
        "writer: {type: governance_sidecar}\n"
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    bound = GovernSpec.from_yaml(recipe_path).bind(create_builtin_registry())
    assert bound.operators[0].contract == alignment_contract()


@pytest.mark.parametrize("file_uri", [False, True])
def test_direct_constructor_accepts_local_paths_and_freezes_content(tmp_path, file_uri):
    from recipe.govern.stages.operators.robot_alignment import RobotAlignmentOperator

    path = tmp_path / "对齐 #?.json"
    path.write_text(json.dumps(alignment_contract()))
    operator = RobotAlignmentOperator(alignment_path=path.as_uri() if file_uri else str(path))
    path.unlink()
    episode = make_episode()
    operator.process_episode(episode)
    assert "observation.state" in episode.fields
    assert not episode.dataset_outputs


def test_static_semantics_does_not_read_unprepared_paths(monkeypatch):
    from recipe.govern.stages.operators import robot_alignment

    def forbidden(*args, **kwargs):
        pytest.fail("static declaration performed I/O")

    monkeypatch.setattr(robot_alignment, "materialize_input_file", forbidden)
    with pytest.raises(ConfigurationError):
        robot_alignment.RobotAlignmentOperator._describe_field_semantics(
            {
                "alignment_path": "/not-read/alignment.json",
            }
        )


def test_audited_quality_policy_pins_the_parquet_and_alignment_contract(tmp_path):
    import hashlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.common.core.contracts import digest
    from recipe.common.core.fields import EpisodeFields, EpisodeFieldsRequest
    from recipe.common.storage import PosixArtifactStore, StoragePreconditionFailedError
    from recipe.govern.stages.lerobot_format import LocalEpisodeFieldsLoader
    from recipe.govern.stages.operators.robot_alignment import RobotAlignmentOperator

    uri = tmp_path.as_uri()
    contract = alignment_contract(uri)
    payload = dict(make_episode().fields)
    parquet = tmp_path / "episode.parquet"
    pq.write_table(pa.table(payload), parquet)
    store = PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)
    stat = store.stat(store.parse_location(parquet.as_uri(), role=StorageRole.ARTIFACT))
    policy = {
        "source_uri": uri,
        "unit": contract["unit"],
        "audit_provenance": {
            "alignment_sha256": digest(
                RobotAlignmentOperator.validate_configuration(alignment=contract)["alignment"]
            ),
        },
        "pose_and_command_validity": {
            "source": "explicit_episode_arm_quality_metadata",
            "dims_per_arm": 8,
            "missing_arm_value": "null_with_false_validity",
            "arm_order": ["single"],
            "valid_rows": {"state": "state_valid", "action": "action_valid"},
            "hand_valid_rows": None,
            "sample_records": [
                {
                    "source_episode": 0,
                    "arms": {"single": {"valid": True, "reason": "reviewed"}},
                    "source_parquet": {
                        "uri": parquet.as_uri(),
                        "version": stat.version,
                        "size_bytes": stat.size_bytes,
                        "sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
                    },
                }
            ],
        },
    }

    def make_lazy_episode():
        template = make_episode()
        ref = EpisodeRef.from_source(
            SourceRef("lerobot_v21", uri, "0", 0, parquet.name), frame_count=3
        )
        return Episode(
            ref,
            fields=EpisodeFields.lazy(
                loader=LocalEpisodeFieldsLoader(tmp_path),
                request=EpisodeFieldsRequest(
                    data_key=parquet.name,
                    columns=tuple(payload),
                    field_map={name: name for name in payload},
                    expected_frame_count=3,
                    episode_uid=ref.episode_uid,
                ),
            ),
            media=template.media,
            metadata=template.metadata,
        )

    operator = make_operator(contract, resources={"quality_policy": policy})
    episode = make_lazy_episode()
    operator.process_episode(episode)
    assert episode.fields["state_valid"] == [[True], [True], [True]]
    modified = dict(payload, feedback=[[0.5]] * 3)
    pq.write_table(pa.table(modified), parquet)
    with pytest.raises(StoragePreconditionFailedError, match="Parquet source changed"):
        operator.process_episode(make_lazy_episode())
    contract["arms"][0]["tcp"]["T_parent_tcp"][2][3] = 0.18
    with pytest.raises(ConfigurationError, match="audited quality alignment"):
        make_operator(contract, resources={"quality_policy": policy})
