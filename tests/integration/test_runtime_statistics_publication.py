from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
import yaml
from tests.deployment_fixtures import deployment_document
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.govern import govern_artifacts
from recipe.govern.execution import RunRequest, run_govern
from recipe.govern.governance import read_governance_parquet

pytestmark = pytest.mark.ray


def test_independent_govern_late_aggregate_rows_are_not_ready_before_patching(
    tmp_path, monkeypatch
):
    from recipe.deployment import load_deployment_profile
    from recipe.govern.result_access import GovernanceResultSource
    from recipe.govern.stages.writers import GovernanceSidecarWriter

    source_root = tmp_path / "inputs"
    for name in ("first", "second"):
        write_lerobot_dataset(source_root / name, episode_count=2)
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(
        yaml.safe_dump(deployment_document(tmp_path / "work", source=source_root.as_uri()))
    )
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "name": "retained-aggregate",
                "reader": {"type": "lerobot", "paths": [str(source_root)]},
                "pipeline": [],
                "aggregate": [
                    {
                        "task_diversity": {},
                        "outputs": {
                            "scores": ["task_diversity_duration_cv"],
                            "tags": [
                                "task_diversity_evaluated",
                                "task_diversity_passed",
                                "task_diversity_underrepresented",
                                "task_diversity_untagged",
                            ],
                            "attributes": [{"key": "task_diversity_task_count", "type": "int64"}],
                        },
                    }
                ],
                "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
            }
        )
    )
    profile = load_deployment_profile(deployment)
    assert profile.runtime is not None and profile.runtime.checkpoint.path is not None
    directory = profile.runtime.checkpoint.path / "retained-aggregate"
    merge_results = GovernanceSidecarWriter.merge_dataset_operator_results
    pending_episodes = set()

    def inspect_before_patching(writer, results_by_dataset):
        source = GovernanceResultSource(directory, consumer_id="aggregate-consumer")
        assert source.metadata["defer_rows"] is True
        assert set(results_by_dataset) == {dataset.dataset_uri for dataset in source.datasets}
        assert all(not source.dataset_published(uri) for uri in results_by_dataset)
        assert list(source.iter_ready_tasks()) == []
        for results in results_by_dataset.values():
            pending_episodes.update(results["task_diversity"]["episode_governance"])
        return merge_results(writer, results_by_dataset)

    monkeypatch.setattr(
        GovernanceSidecarWriter, "merge_dataset_operator_results", inspect_before_patching
    )
    result = run_govern(
        RunRequest(
            recipe=recipe,
            deployment=deployment,
            run_id="retained-aggregate",
            result_consumer="aggregate-consumer",
        )
    )
    assert result.output.total_episodes == 4
    source = GovernanceResultSource(directory, consumer_id="aggregate-consumer")
    rows = [row for task in source.iter_ready_tasks() for row in source.iter_rows(task)]
    assert len(rows) == len(pending_episodes) == 4
    assert {row.episode_uid for row in rows} == pending_episodes
    published_rows = []
    for dataset in result.output.datasets:
        assert source.dataset_published(dataset.source_dataset_uri)
        path = Path(unquote(urlsplit(dataset.artifact_ref.location.uri).path))
        published_rows.extend(read_governance_parquet(path)[1])
    assert sorted(published_rows, key=lambda row: row.episode_uid) == sorted(
        rows, key=lambda row: row.episode_uid
    )
    for row in rows:
        assert "task_diversity_evaluated" in row.tags
        assert "task_diversity_untagged" in row.tags
        assert next(s.value for s in row.scores if s.name == "task_diversity_duration_cv") == 0.0


@pytest.mark.parametrize("statistics_enabled", [False, True])
@pytest.mark.parametrize("result_consumer", [None, "integration-consumer"])
def test_governance_publication_with_optional_statistics_and_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    statistics_enabled: bool,
    result_consumer: str | None,
) -> None:
    source = tmp_path / "source"
    for name in ("first", "second"):
        write_lerobot_dataset(source / name, episode_count=2)
    workspace = tmp_path / "workspace"
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(
        yaml.safe_dump(deployment_document(workspace, source=source.as_uri()))
    )
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        yaml.safe_dump(
            {
                "name": "optional-statistics",
                "reader": {"type": "lerobot", "paths": [str(source)]},
                "pipeline": (
                    [
                        {
                            "field_statistics": {
                                "fields": {
                                    "action": {"components": [{"name": "x", "unit": "test_only"}]}
                                }
                            }
                        }
                    ]
                    if statistics_enabled
                    else []
                ),
                "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
            }
        )
    )
    run_id = "optional-statistics"
    publish_statistics = govern_artifacts.publish_statistics_results
    statistics_attempts = 0

    def interrupt_statistics_once(*args, **kwargs):
        nonlocal statistics_attempts
        statistics_attempts += 1
        assert not list((workspace / "publication").rglob("*.parquet"))
        if result_consumer is not None:
            from recipe.deployment import load_deployment_profile
            from recipe.govern.result_access import GovernanceResultSource

            profile = load_deployment_profile(deployment_path)
            assert profile.runtime is not None and profile.runtime.checkpoint.path is not None
            source = GovernanceResultSource(
                profile.runtime.checkpoint.path / run_id, consumer_id=result_consumer
            )
            assert not source.metadata["defer_rows"]
            tasks = list(source.iter_ready_tasks())
            assert len([row for task in tasks for row in source.iter_rows(task)]) == 4
            assert all(not source.dataset_published(m.dataset_uri) for m in source.datasets)
        if statistics_attempts == 1:
            raise RuntimeError("injected statistics publication failure")
        return publish_statistics(*args, **kwargs)

    monkeypatch.setattr(govern_artifacts, "publish_statistics_results", interrupt_statistics_once)
    if statistics_enabled:
        with pytest.raises(RuntimeError, match="injected statistics publication failure"):
            run_govern(
                RunRequest(
                    recipe=recipe_path,
                    deployment=deployment_path,
                    run_id=run_id,
                    result_consumer=result_consumer,
                )
            )

    result = run_govern(
        RunRequest(
            recipe=recipe_path,
            deployment=deployment_path,
            run_id=run_id,
            result_consumer=None if statistics_enabled else result_consumer,
        )
    )
    assert result.output.total_episodes == 4
    assert len(result.output.datasets) == 2
    assert result.output.dataset_publications == ()
    assert result.output.catalogs[0].row_count == 4
    assert result.resume is not None
    assert result.resume.restored_episodes == (4 if statistics_enabled else 0)
    assert result.resume.processed_episodes == (0 if statistics_enabled else 4)
    assert result.resume.unresolved_episodes == 0
    if result_consumer is not None:
        from recipe.deployment import load_deployment_profile
        from recipe.govern.result_access import GovernanceResultSource

        profile = load_deployment_profile(deployment_path)
        assert profile.runtime is not None and profile.runtime.checkpoint.path is not None
        source = GovernanceResultSource(
            profile.runtime.checkpoint.path / run_id, consumer_id=result_consumer
        )
        assert sum(len(list(source.iter_rows(task))) for task in source.iter_ready_tasks()) == 4
    for dataset in result.output.datasets:
        path = Path(unquote(urlsplit(dataset.artifact_ref.location.uri).path))
        identity, rows = read_governance_parquet(path)
        assert identity.run_id == run_id
        assert len(rows) == dataset.row_count == 2
        assert len({row.episode_uid for row in rows}) == 2

    task_report = json.loads((workspace / "runs" / run_id / "dataset-window.json").read_text())
    assert task_report["completion_boundary"] == (
        "committed_and_ingested" if statistics_enabled else "dataset_published"
    )
    if statistics_enabled:
        assert statistics_attempts == 2
        summary_path = next((workspace / "publication").rglob("statistics.json"))
        summary = json.loads(summary_path.read_text())
        assert summary["episode_count"] == 4
        assert set(summary["fields"]) == {"0:action", "1:action"}
        for statistics in summary["fields"].values():
            assert statistics["count"] == [6]
            assert statistics["mean"] == [1.0]
            assert statistics["M2"] == [4.0]
            assert statistics["min"] == [0.0]
            assert statistics["max"] == [2.0]

    def forbid_statistics(*args, **kwargs):
        pytest.fail("finalized recovery must not recompute statistics")

    monkeypatch.setattr(govern_artifacts, "publish_statistics_results", forbid_statistics)
    resumed = run_govern(RunRequest(recipe=recipe_path, deployment=deployment_path, run_id=run_id))
    assert resumed.output == result.output
    assert resumed.execution.output_count == 0
