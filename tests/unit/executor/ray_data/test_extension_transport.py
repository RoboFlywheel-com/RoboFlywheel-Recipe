from __future__ import annotations

import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from textwrap import dedent

import pytest
from ray import cloudpickle
from tests.stage_fixtures.example_tag import ExampleTagOperator

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.errors import ConfigurationError, FailurePolicy
from recipe.common.core.fusion import ExecutionGroup
from recipe.common.core.stage import StageResources
from recipe.common.storage import StoreSet
from recipe.common.storage.providers.aliyun_oss import AliyunOss2Transport, OssArtifactStore
from recipe.executor.ray_data.adapter import create_stage_actor, create_stage_task, is_actor_stage
from recipe.executor.ray_data.extension_transport import (
    ExtensionBlueprint,
    dump_stage_blueprint,
    load_stage_blueprint,
)
from recipe.govern.stages.readers.lerobot_v21 import LeRobotReader
from recipe.stage_extensions import ExtensionSet

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def external_stage(tmp_path: Path, *, actor: bool = False, name: str = "customer_probe"):
    source = dedent(
        f"""\
        from recipe.stage import ComponentKind, Episode, Operator, OperatorProperties, component

        STAGE_EXTENSION = {{"api_version": 1, "requires_recipe": ">=0.1.0.dev0,<0.2"}}

        def helper(value):
            return value + 37

        def terminal(task):
            for episode in task.episodes:
                episode.metadata["terminal"] = helper(5)
            return task

        @component(name={name!r}, kind=ComponentKind.OPERATOR)
        class CustomerProbe(Operator):
            def __init__(self):
                super().__init__(
                    name={name!r}, properties=OperatorProperties(True, True, False, True)
                )
                self.setup_calls = 0

            def __setstate__(self, state):
                assert helper(0) == 37
                self.__dict__.update(state)

            def process_episode(self, episode: Episode):
                episode.metadata[{name!r}] = helper(self.setup_calls)
        """
    )
    if actor:
        source += "\n    def setup(self):\n        self.setup_calls += 1\n"
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    extensions = ExtensionSet.from_files([path])
    return path, extensions, extensions.load_modules()[0]()


_FRESH_PROCESS = dedent(
    """\
    import sys
    from pathlib import Path
    from ray import cloudpickle
    from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
    from recipe.executor.ray_data.extension_transport import load_stage_blueprint

    assert not any(name.startswith("recipe_ext_") for name in sys.modules)
    value = cloudpickle.loads(Path(sys.argv[1]).read_bytes())
    assert not any(name.startswith("recipe_ext_") for name in sys.modules)
    task = EpisodeTask.from_episodes([
        Episode(EpisodeRef.from_source(SourceRef(
            format_name="lerobot_v21", dataset_uri="file:///not-mounted",
            episode_key="0", source_order=0), frame_count=3))
    ])
    mode = sys.argv[2]
    if mode == "helper":
        from recipe.executor.ray_data import cooperative_tail
        def check_fragment(stage, *args, **kwargs):
            assert any(name.startswith("recipe_ext_") for name in sys.modules)
            assert stage.process(task).episodes[0].metadata["customer_probe"] == 37
            return b"helper-ok"
        cooperative_tail._run_fragment = check_fragment
        result = cooperative_tail._remote_fragment(value, b"", "token", None, None, "parent", ())
        assert result == b"helper-ok"
    else:
        fn = value() if "actor" in mode else value
        result = fn({"item": [task]})
        if mode.startswith("terminal"):
            result = next(iter(result))
        episode = result["item"][0].episodes[0]
        if mode.startswith("terminal"):
            assert episode.metadata["terminal"] == 42
            assert episode.metadata["example_tag"] == "builtin"
        else:
            assert episode.metadata["customer_probe"] == (38 if "actor" in mode else 37)
            if mode.startswith("fused"):
                assert episode.metadata["customer_second"] == 37
                assert episode.metadata["example_tag"] == "builtin"
        assert any(name.startswith("recipe_ext_") for name in sys.modules)
    print("ok")
    """
)


@pytest.mark.parametrize(
    "mode",
    [
        "task",
        "actor",
        "fused_task",
        "fused_actor",
        "terminal",
        "terminal_globals_dict",
        "terminal_globals_list",
        "terminal_kwdefault",
        "terminal_partial",
        "helper",
    ],
)
def test_fresh_worker_imports_before_decoding_without_original_file(tmp_path: Path, mode: str):
    path, extensions, stage = external_stage(tmp_path, actor="actor" in mode)
    assert is_actor_stage(stage) == ("actor" in mode)
    paths = [path]
    target = stage
    options = {}
    if mode.startswith("fused"):
        second_path, _, second = external_stage(tmp_path, name="customer_second")
        paths.append(second_path)
        target = ExecutionGroup(
            index=0,
            segment_index=0,
            stage_indexes=(0, 1, 2),
            stages=(stage, ExampleTagOperator(tag="builtin"), second),
        )
    elif mode.startswith("terminal"):
        target = ExampleTagOperator(tag="builtin")
        module = sys.modules[extensions.bundles[0].module_name]
        if mode == "terminal":
            callback = module.terminal
        else:
            namespace = {"__name__": "uninstalled_terminal_callback"}
            signature = "task"
            if mode == "terminal_globals_dict":
                namespace["HELPERS"] = {"nested": [module.helper]}
                expression = 'HELPERS["nested"][0](5)'
            elif mode == "terminal_globals_list":
                namespace["HELPERS"] = [{"nested": module.helper}]
                expression = 'HELPERS[0]["nested"](5)'
            elif mode == "terminal_kwdefault":
                namespace["EXTERNAL_HELPER"] = module.helper
                signature += ", *, helper=EXTERNAL_HELPER"
                expression = "helper(5)"
            else:
                signature += ", *, helper"
                expression = "helper(5)"
            exec(
                f"def terminal({signature}):\n"
                "    for episode in task.episodes:\n"
                f"        episode.metadata['terminal'] = {expression}\n"
                "    return task\n",
                namespace,
            )
            callback = namespace["terminal"]
            if mode == "terminal_partial":
                callback = partial(callback, helper=module.helper)
        options["terminal_transform"] = callback
    if mode == "helper":
        value = dump_stage_blueprint(stage)
        assert isinstance(value, ExtensionBlueprint)
    else:
        factory = create_stage_actor if "actor" in mode else create_stage_task
        value = factory(target, failure_policy=FailurePolicy(), run_id=None, **options)
    payload = tmp_path / "outer.pkl"
    payload.write_bytes(cloudpickle.dumps(value))
    for source in paths:
        source.unlink()
    process = subprocess.run(
        [sys.executable, "-c", _FRESH_PROCESS, str(payload), mode],
        cwd=Path(__file__).resolve().parents[4],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert process.stdout.strip() == "ok"


def test_corrupt_bundle_rejected_before_payload_deserialization(tmp_path: Path, monkeypatch):
    _, _, stage = external_stage(tmp_path)
    blueprint = dump_stage_blueprint(stage)
    assert isinstance(blueprint, ExtensionBlueprint)
    damaged = replace(blueprint.bundles[0], source=b"raise AssertionError('must not execute')")

    def unexpected_loads(value):
        raise AssertionError("payload decoded before code validation")

    monkeypatch.setattr(cloudpickle, "loads", unexpected_loads)
    with pytest.raises(ConfigurationError, match="corrupt"):
        load_stage_blueprint(replace(blueprint, bundles=(damaged,)))


def test_builtin_task_keeps_original_nonserialized_path(monkeypatch):
    def unexpected_dumps(value):
        raise AssertionError("builtin-only callable serialized an extension blueprint")

    monkeypatch.setattr(cloudpickle, "dumps", unexpected_dumps)
    create_stage_task(
        ExampleTagOperator(tag="builtin"), failure_policy=FailurePolicy(), run_id=None
    )


@pytest.mark.parametrize("actor", [False, True])
def test_worker_receives_deployment_resources_before_setup_and_processing(actor: bool) -> None:
    class TaskProbe(ExampleTagOperator):
        def process_episode(self, episode: Episode) -> None:
            episode.metadata["resources"] = self.resources

    class ActorProbe(TaskProbe):
        def setup(self) -> None:
            self.setup_resources = self.resources

        def process_episode(self, episode: Episode) -> None:
            assert self.setup_resources == self.resources
            super().process_episode(episode)

    stage = ActorProbe(tag="probe") if actor else TaskProbe(tag="probe")
    effective = StageResources(cpus=2, gpus=0.25)
    factory = create_stage_actor if actor else create_stage_task
    worker = factory(
        stage, failure_policy=FailurePolicy(), run_id=None, effective_resources=effective
    )
    if actor:
        worker = worker()
    source = SourceRef(
        format_name="lerobot_v21", dataset_uri="file:///dataset", episode_key="0", source_order=0
    )
    task = EpisodeTask.from_episodes((Episode(EpisodeRef.from_source(source)),))
    result = worker({"item": [task]})
    assert result["item"][0].episodes[0].metadata["resources"] == effective


def test_remote_reader_task_uses_worker_state_with_external_callback(tmp_path: Path) -> None:
    _, extensions, _ = external_stage(tmp_path)
    callback = sys.modules[extensions.bundles[0].module_name].terminal
    reader = LeRobotReader(["oss://bucket/dataset"])
    transport = AliyunOss2Transport.from_credentials(
        endpoint="https://oss.example.com",
        bucket="bucket",
        access_key_id="unused",
        access_key_secret="unused",
    )
    with closing(OssArtifactStore("oss://bucket/dataset", transport=transport)) as store:
        reader._driver_stores = StoreSet({"source": store})
        blueprint = dump_stage_blueprint((reader.decompose()[0], {"terminal_transform": callback}))

    assert isinstance(blueprint, ExtensionBlueprint)
    assert blueprint.bundles == extensions.bundles
    stage, options = load_stage_blueprint(blueprint)
    assert stage.name == "lerobot_v21.discover"
    assert stage._reader._driver_stores is None
    assert options["terminal_transform"] is callback
