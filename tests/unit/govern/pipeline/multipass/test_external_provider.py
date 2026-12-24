# ruff: noqa: E402, I001
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.ray
from tests.candidate_graph_fixtures import prepare_external_candidate_graph

from recipe.common.core import ComponentRegistry, DataInvariantError
from recipe.govern.pipeline import ConvergeSegment, PipelineSegment
from recipe.govern.pipeline.multipass import (
    CandidateGraphPass1Runner,
    CandidateGraphProvider,
    CandidateGraphReference,
)
from recipe.govern.pipeline.multipass.models import canonical_json_bytes
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader


def _prepared(
    tmp_path: Path,
) -> tuple[GovernSpec, ComponentRegistry, CandidateGraphReference]:
    return prepare_external_candidate_graph(tmp_path)


def test_external_candidate_graph_completion_is_small_resumable_and_does_not_copy_payload(
    tmp_path: Path,
) -> None:
    recipe, registry, reference = _prepared(tmp_path)
    components = recipe.bind(registry)
    assert isinstance(components.reader, LeRobotReader)
    plan = recipe.compile_plan(registry)
    first, converge, _ = plan.segments
    assert isinstance(first, PipelineSegment)
    assert isinstance(converge, ConvergeSegment)
    completion_directory = tmp_path / "segments" / "pass1"

    initial, provider = CandidateGraphPass1Runner().run(
        reader=components.reader,
        plan=plan,
        segment=first,
        reference=reference,
        completion_directory=completion_directory,
        run_id="candidate-unit",
    )
    resumed, resumed_provider = CandidateGraphPass1Runner().run(
        reader=components.reader,
        plan=plan,
        segment=first,
        reference=reference,
        completion_directory=completion_directory,
        run_id="candidate-unit",
    )

    assert initial.resumed is False
    assert resumed.resumed is True
    assert initial.completion == resumed.completion
    assert initial.input_data_summary is not None
    assert resumed.input_data_summary == initial.input_data_summary
    assert provider.manifest == resumed_provider.manifest
    assert (completion_directory / "external-provider-completion.json").is_file()
    assert not (completion_directory / "provider").exists()
    assert Path(reference.manifest_path).parent == tmp_path / "external-candidate-graph"


def test_external_candidate_graph_completion_rejects_changed_execution_plan(
    tmp_path: Path,
) -> None:
    recipe, registry, reference = _prepared(tmp_path)
    components = recipe.bind(registry)
    assert isinstance(components.reader, LeRobotReader)
    plan = recipe.compile_plan(registry)
    first = plan.segments[0]
    assert isinstance(first, PipelineSegment)
    completion_directory = tmp_path / "segments" / "pass1"
    runner = CandidateGraphPass1Runner()
    runner.run(
        reader=components.reader,
        plan=plan,
        segment=first,
        reference=reference,
        completion_directory=completion_directory,
        run_id="candidate-unit",
    )

    document = recipe.to_dict()
    document["pipeline"][0]["converge"]["threshold"] = 0.8
    changed_recipe = GovernSpec.from_dict(document)
    changed_components = changed_recipe.bind(registry)
    changed_plan = changed_recipe.compile_plan(registry)
    changed_first = changed_plan.segments[0]
    assert isinstance(changed_components.reader, LeRobotReader)
    assert isinstance(changed_first, PipelineSegment)

    with pytest.raises(
        DataInvariantError, match="incompatible with current input/plan"
    ) as captured:
        runner.run(
            reader=changed_components.reader,
            plan=changed_plan,
            segment=changed_first,
            reference=reference,
            completion_directory=completion_directory,
            run_id="candidate-unit",
        )

    message = str(captured.value)
    completion_path = completion_directory / "external-provider-completion.json"
    assert f"completion_path={completion_path}" in message
    assert f"completion={plan.fingerprint!r}" in message
    assert f"current_run={changed_plan.fingerprint!r}" in message
    assert "use a new run_id and empty completion directory" in message
    assert "Existing artifacts were not modified" in message


def test_external_candidate_graph_rejects_manifest_source_identity_mismatch(
    tmp_path: Path,
) -> None:
    recipe, registry, reference = _prepared(tmp_path)
    components = recipe.bind(registry)
    plan = recipe.compile_plan(registry)
    first = plan.segments[0]
    assert isinstance(components.reader, LeRobotReader)
    assert isinstance(first, PipelineSegment)

    manifest = CandidateGraphProvider(reference).manifest
    changed = replace(manifest, source_fingerprint="different-source", manifest_digest="")
    Path(reference.manifest_path).write_bytes(canonical_json_bytes(changed.to_dict()) + b"\n")
    changed_reference = replace(reference, manifest_digest=changed.manifest_digest)

    with pytest.raises(DataInvariantError, match="source_fingerprint"):
        CandidateGraphPass1Runner().run(
            reader=components.reader,
            plan=plan,
            segment=first,
            reference=changed_reference,
            completion_directory=tmp_path / "segments" / "pass1",
            run_id="candidate-unit",
        )
