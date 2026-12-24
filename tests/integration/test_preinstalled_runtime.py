from __future__ import annotations

import os
from pathlib import Path

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.govern.stages.operators.mano_visualization import ManoVisualizationOperator


@pytest.mark.ray
def test_plan_can_freeze_model_files_only_visible_to_a_ray_worker(tmp_path: Path) -> None:
    import ray
    from tests.deployment_fixtures import create_sealed_model_python

    from recipe.executor.cluster.client import ClusterClient
    from recipe.executor.flow_control import RayDataExecutionProfile, StageFlowOverride
    from recipe.executor.ray_data.executor import RayDataExecutor
    from recipe.executor.ray_data.model_revisions import freeze_worker_model_revisions

    (tmp_path / "body_model.py").write_text("class MANO: pass\n")
    (tmp_path / "data/mano").mkdir(parents=True)
    (tmp_path / "data/mano/MANO_RIGHT.pkl").write_bytes(b"weights")
    (tmp_path / "data/mano_mean_params.npz").write_bytes(b"means")
    python = create_sealed_model_python(tmp_path / "venv")
    executable = python.with_name("curator-worker-python")
    executable.symlink_to(python)
    stage = ManoVisualizationOperator(
        python_executable=executable.name,
        repository_root=str(tmp_path),
        checkpoint_root=str(tmp_path),
    )
    with pytest.raises(ConfigurationError, match="curator-worker-python"):
        _ = stage.implementation_revision
    expected = ManoVisualizationOperator(
        python_executable=str(executable),
        repository_root=str(tmp_path),
        checkpoint_root=str(tmp_path),
    ).implementation_revision
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(
            stage_overrides={stage.name: StageFlowOverride(gpus=0)}
        )
    )
    with ray.init(
        address="local",
        num_cpus=1,
        include_dashboard=False,
        runtime_env={
            "env_vars": {"PATH": os.pathsep.join((str(executable.parent), os.environ["PATH"]))}
        },
    ) as context:
        client = ClusterClient(environment={"RAY_ADDRESS": context.address_info["address"]})
        freeze_worker_model_revisions([stage], executor, client)
    assert stage.implementation_revision == expected
