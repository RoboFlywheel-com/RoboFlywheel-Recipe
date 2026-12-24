from __future__ import annotations

from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError
from recipe.deployment.resume import record_compatible_deployment_resume


def _deployment(mode: str = "reusable") -> dict:
    from tests.deployment_fixtures import deployment_document

    document = deployment_document(Path("/workspace"))
    document["storage"]["cache"]["mode"] = mode
    document["execution"] = {"max_episodes_per_task": 100}
    return document


def test_compatible_deployment_resume_keeps_original_and_records_effective_attempt(
    tmp_path: Path,
) -> None:
    target = tmp_path / "deployment.yaml"
    original = _deployment()
    target.write_text(yaml.safe_dump(original), encoding="utf-8")
    updated = _deployment("run_scoped")
    updated["storage"]["cache"]["delete_concurrency"] = 4  # type: ignore[index]
    updated["runtime"]["plan_memory_budget_mib"] = 8  # type: ignore[index]

    record_compatible_deployment_resume(target, updated)

    assert yaml.safe_load(target.read_text(encoding="utf-8")) == original
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == updated
    attempts = list((tmp_path / "deployment-resumes").glob("*.yaml"))
    assert len(attempts) == 1
    assert yaml.safe_load(attempts[0].read_text()) == updated
    record_compatible_deployment_resume(target, updated)
    assert list((tmp_path / "deployment-resumes").glob("*.yaml")) == attempts

    with pytest.raises(ConfigurationError, match="run_scoped to reusable"):
        record_compatible_deployment_resume(target, original)
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == updated


def test_tail_switch_can_change_without_rewriting_historical_snapshot(tmp_path: Path) -> None:
    target = tmp_path / "deployment.yaml"
    original = _deployment()
    target.write_text(yaml.safe_dump(original), encoding="utf-8")
    updated = _deployment()
    updated["execution"]["cooperative_tail"] = False
    record_compatible_deployment_resume(target, updated)
    record_compatible_deployment_resume(target, original)
    assert yaml.safe_load(target.read_text()) == original
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == original


@pytest.mark.parametrize(
    ("section", "field", "value", "expected"),
    [
        ("paths", "local_root", "/another-workspace", "paths.local_root"),
        ("execution", "max_episodes_per_task", 50, "execution.max_episodes_per_task"),
        (
            "storage",
            "publication",
            {"provider": "posix", "root_uri": "/other", "scope": "cluster_shared"},
            "storage.publication",
        ),
        (
            "paths",
            "worker_root",
            "/another-cache",
            "paths.worker_root",
        ),
    ],
)
def test_incompatible_deployment_resume_keeps_original(
    tmp_path: Path, section: str, field: str, value: object, expected: str
) -> None:
    target = tmp_path / "deployment.yaml"
    original = _deployment()
    target.write_text(yaml.safe_dump(original), encoding="utf-8")
    updated = _deployment()
    updated[section][field] = value  # type: ignore[index]

    with pytest.raises(ConfigurationError, match=expected):
        record_compatible_deployment_resume(target, updated)

    assert yaml.safe_load(target.read_text(encoding="utf-8")) == original
    assert not (tmp_path / "deployment-current.yaml").exists()


def test_multipass_schedule_can_change_without_rewriting_historical_snapshot(
    tmp_path: Path,
) -> None:
    target = tmp_path / "deployment.yaml"
    original = _deployment()
    target.write_text(yaml.safe_dump(original), encoding="utf-8")
    updated = _deployment()
    updated["runtime"]["multipass_schedule"] = "all_pass1"
    record_compatible_deployment_resume(target, updated)
    assert yaml.safe_load(target.read_text()) == original
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == updated
    record_compatible_deployment_resume(target, original)
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == original


@pytest.fixture
def vector_deployment(monkeypatch):
    # These tests exercise resume policy, independently of installed transport plugins.
    monkeypatch.setattr("recipe.deployment.profiles.load_vector_transport", lambda _: None)
    original = _deployment()
    original["opensearch"] = {
        "binding_id": "reference",
        "instance_id": "instance",
        "endpoint": "https://vector.example.invalid",
        "table_name": "reference_vectors",
        "service_generation": "v1",
        "model_revision": "immutable-model-v1",
        "dimension": 1024,
        "transport": {
            "name": "test-transport",
            "distribution": "test-vector-transport",
            "version": "1.0",
            "options": {
                "query_workers": 96,
                "max_in_flight": 96,
                "query_block_size": 128,
                "index_name": "vector_idx",
            },
        },
    }
    return original


@pytest.mark.parametrize("effective", [False, True])
def test_vector_query_concurrency_can_resume_local_snapshot(tmp_path, vector_deployment, effective):
    from recipe.deployment.configuration import DeploymentProfile

    original = vector_deployment
    if effective:
        original = DeploymentProfile.from_dict(original).to_effective_dict()
    updated = yaml.safe_load(yaml.safe_dump(original))
    updated["opensearch"]["transport"]["options"].update(query_workers=64, max_in_flight=64)
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    record_compatible_deployment_resume(target, updated)
    assert yaml.safe_load(target.read_text()) == original
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == updated


@pytest.mark.parametrize("effective", [False, True])
def test_automatic_query_workers_can_resume_explicit_limit(tmp_path, vector_deployment, effective):
    from recipe.deployment.configuration import DeploymentProfile

    original = vector_deployment
    if effective:
        original = DeploymentProfile.from_dict(original).to_effective_dict()
    updated = yaml.safe_load(yaml.safe_dump(original))
    del updated["opensearch"]["transport"]["options"]["query_workers"]
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    record_compatible_deployment_resume(target, updated)
    assert yaml.safe_load(target.read_text()) == original
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == updated
    record_compatible_deployment_resume(target, original)
    assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == original


@pytest.mark.parametrize("effective", [False, True])
@pytest.mark.parametrize(
    "path,value",
    [
        (("table_name",), "another_table"),
        (("dimension",), 512),
        (("model_revision",), "another-model"),
        (("transport", "version"), "2.0"),
        (("transport", "options", "index_name"), "another_index"),
        (("transport", "options", "query_block_size"), 64),
    ],
)
def test_vector_resume_keeps_other_binding_fields_frozen(
    tmp_path, vector_deployment, effective, path, value
):
    from recipe.deployment.configuration import DeploymentProfile

    original = vector_deployment
    if effective:
        original = DeploymentProfile.from_dict(original).to_effective_dict()
    updated = yaml.safe_load(yaml.safe_dump(original))
    options = updated["opensearch"]
    for key in path[:-1]:
        options = options[key]
    options[path[-1]] = value
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    with pytest.raises(ConfigurationError, match="incompatible changes"):
        record_compatible_deployment_resume(target, updated)
    assert yaml.safe_load(target.read_text()) == original
    assert not (tmp_path / "deployment-current.yaml").exists()


@pytest.mark.parametrize("effective", [False, True])
@pytest.mark.parametrize("previous_limit", [None, 4, 8])
def test_verification_request_concurrency_can_resume(tmp_path, effective, previous_limit):
    from recipe.deployment.configuration import DeploymentProfile

    original = _deployment()
    original["dedup_verification"] = {"enabled": True, "upper_threshold": 0.998}
    if effective:
        original = DeploymentProfile.from_dict(original).to_effective_dict()
    if previous_limit is None:
        # Snapshots created before bounded HTTP concurrency have no such field.
        original["dedup_verification"].pop("max_in_flight_requests", None)
    else:
        original["dedup_verification"]["max_in_flight_requests"] = previous_limit
    updated = yaml.safe_load(yaml.safe_dump(original))
    updated["dedup_verification"]["max_in_flight_requests"] = 8
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    record_compatible_deployment_resume(target, updated)
    assert yaml.safe_load(target.read_text()) == original
    if original != updated:
        assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == updated
        record_compatible_deployment_resume(target, original)
        assert yaml.safe_load((tmp_path / "deployment-current.yaml").read_text()) == original


@pytest.mark.parametrize("effective", [False, True])
@pytest.mark.parametrize(
    "field,value",
    [
        ("enabled", False),
        ("upper_threshold", 0.999),
        ("coarse_fps", 0.5),
        ("verification_fps", 4.0),
        ("frame_similarity_threshold", 0.96),
    ],
)
def test_verification_resume_keeps_algorithm_policy_frozen(tmp_path, effective, field, value):
    from recipe.deployment.configuration import DeploymentProfile

    original = _deployment()
    original["dedup_verification"] = {"enabled": True}
    if effective:
        original = DeploymentProfile.from_dict(original).to_effective_dict()
    updated = yaml.safe_load(yaml.safe_dump(original))
    updated["dedup_verification"].update(max_in_flight_requests=8, **{field: value})
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    with pytest.raises(ConfigurationError, match="incompatible changes"):
        record_compatible_deployment_resume(target, updated)
    assert yaml.safe_load(target.read_text()) == original
    assert not (tmp_path / "deployment-current.yaml").exists()
