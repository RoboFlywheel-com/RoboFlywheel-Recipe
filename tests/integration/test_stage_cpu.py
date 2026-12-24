from __future__ import annotations

# ruff: noqa: E402, I001

import shutil
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path
from urllib.request import urlopen

import pytest

ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.errors import ConfigurationError, FailurePolicy
from recipe.executor.flow_control import RayDataExecutionProfile, StageFlowOverride
from recipe.executor.ray_data import RayDataExecutor
from recipe.common.observability.metrics import InMemoryMetricSink
from recipe.common.observability.metrics.config import MetricsConfig, PrometheusConfig
from recipe.common.observability.metrics.prometheus import PrometheusMetricController
from recipe.common.core.pipeline import Pipeline
from recipe.govern.stages import Stage, StageRole
from recipe.govern.stages.operators import Operator, OperatorProperties


@pytest.fixture(scope="module", autouse=True)
def local_ray_cluster() -> Iterator[None]:
    temporary = tempfile.mkdtemp(prefix="rfc-stage-cpu-", dir="/tmp")
    ray.init(num_cpus=4, include_dashboard=False, _temp_dir=temporary)
    try:
        yield
    finally:
        ray.shutdown()
        shutil.rmtree(temporary, ignore_errors=True)


class PassthroughStage(Stage[EpisodeTask, EpisodeTask]):
    def __init__(self, name: str, role: StageRole) -> None:
        super().__init__(name=name, role=role)

    def process(self, task: EpisodeTask) -> EpisodeTask:
        return task


class CpuProbeOperator(Operator):
    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )

    def process_episode(self, episode: Episode) -> None:
        episode.metadata[self.name] = ray.get_runtime_context().get_assigned_resources()["CPU"]


class ActorCpuProbeOperator(CpuProbeOperator):
    def setup(self) -> None:
        self.ready = True


def _task() -> EpisodeTask:
    ref = EpisodeRef.from_source(
        SourceRef(
            format_name="lerobot_v21",
            dataset_uri="file:///cpu-probe",
            episode_key="0",
            source_order=0,
        )
    )
    return EpisodeTask.from_episodes((Episode(ref=ref),))


@pytest.mark.parametrize(
    ("cpus", "actor"), [(0.5, False), (2, False), (4, False), (0.5, True), (2, True)]
)
def test_real_worker_receives_cpu_override(cpus: float, actor: bool) -> None:
    probe = ActorCpuProbeOperator("probe") if actor else CpuProbeOperator("probe")
    sink = InMemoryMetricSink(series_limit=128)
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(
            stage_overrides={"probe": StageFlowOverride(cpus=cpus)},
        ),
        metric_sink=sink,
    )
    result = executor._execute_stages(
        stages=(probe,),
        groups=None,
        failure_policy=FailurePolicy(),
        initial_tasks=(_task(),),
        run_id="cpu-probe",
        checkpoint_enabled=False,
    )
    assert result.succeeded
    assert result.outputs[0].episodes[0].metadata["probe"] == cpus
    assert probe.resources.cpus == 1
    assert executor.stage_resource_report[0]["actor_stage"] is actor
    requests = [s for s in sink.snapshot().series if s.metric_name == "stage.resource.requested"]
    assert len(requests) == 1 and requests[0].value == cpus


@pytest.mark.parametrize(
    ("left_cpu", "right_cpu", "fused"), [(2, 1, False), (2, 2, True), (1, 1, True)]
)
def test_real_fusion_respects_effective_cpu(
    left_cpu: float, right_cpu: float, fused: bool, tmp_path: Path
) -> None:
    left, right = CpuProbeOperator("left"), CpuProbeOperator("right")
    pipeline = Pipeline.from_stages(
        (
            PassthroughStage("source", StageRole.SOURCE),
            left,
            right,
            PassthroughStage("sink", StageRole.SINK),
        ),
        name="cpu-fusion",
    )
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(
            stage_overrides={
                "left": StageFlowOverride(cpus=left_cpu),
                "right": StageFlowOverride(cpus=right_cpu),
            }
        ),
        oom_flow_path=tmp_path / "oom.json",
    )
    result = executor.execute_pipeline(
        pipeline, initial_tasks=(_task(),), failure_policy=FailurePolicy(), run_id="fusion"
    )
    assert result.succeeded
    metadata = result.outputs[0].episodes[0].metadata
    assert (metadata["left"], metadata["right"]) == (left_cpu, right_cpu)
    rows = {r["stage_address"]: r for r in executor.stage_resource_report}
    assert (rows["left"]["physical_group"] == rows["right"]["physical_group"]) is fused
    assert left.resources.cpus == right.resources.cpus == 1


def test_impossible_cpu_override_fails_before_worker_submission() -> None:
    executor = RayDataExecutor(
        ray_data_profile=RayDataExecutionProfile(
            stage_overrides={"probe": StageFlowOverride(cpus=8)}
        )
    )
    with pytest.raises(ConfigurationError, match="cannot fit one alive node"):
        executor._execute_stages(
            stages=(CpuProbeOperator("probe"),),
            groups=None,
            failure_policy=FailurePolicy(),
            initial_tasks=(_task(),),
            run_id="impossible",
            checkpoint_enabled=False,
        )


def test_prometheus_exposes_effective_cpu_request(tmp_path: Path) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    controller = PrometheusMetricController(
        MetricsConfig(
            enabled=True,
            prometheus=PrometheusConfig(port=port),
        )
    )
    try:
        assert controller.start() and controller.register_run("cpu-prometheus")
        address = "govern.one/pipeline.0.probe"
        executor = RayDataExecutor(
            ray_data_profile=RayDataExecutionProfile(
                stage_overrides={address: StageFlowOverride(cpus=2)},
                stage_address_bindings={"probe": address},
            ),
            metric_sink=controller,
        )
        result = executor._execute_stages(
            stages=(CpuProbeOperator("probe"),),
            groups=None,
            failure_policy=FailurePolicy(),
            initial_tasks=(_task(),),
            run_id="cpu-prometheus",
            checkpoint_enabled=False,
        )
        assert result.succeeded
        assert result.outputs[0].episodes[0].metadata["probe"] == 2
        assert controller.endpoint is not None
        with urlopen(controller.endpoint, timeout=5) as response:
            text = response.read().decode()
        lines = [
            line
            for line in text.splitlines()
            if line.startswith("roboflywheel_resource_requested{")
        ]
        assert len(lines) == 1
        assert f'stage="{address}"' in lines[0] and lines[0].endswith(" 2.0")
        assert not controller.health.degraded
        (tmp_path / "cpu-prometheus.txt").write_text(text)
    finally:
        controller.close()
