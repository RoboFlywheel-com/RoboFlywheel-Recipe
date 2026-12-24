import hashlib
import json
import logging
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentKind
from recipe.govern.registry import create_builtin_registry, create_registry
from recipe.stage_extensions import (
    ExtensionSet,
    StageExtensionBundle,
    StageExtensionFile,
    bundles_for_objects,
    load_bundles,
)

SOURCE = """from recipe.stage import Operator, OperatorProperties, component, ComponentKind
STAGE_EXTENSION = {"api_version": 1, "requires_recipe": ">=0.1.0.dev0,<0.2"}
def helper(value):
    return value + 7
@component(name="customer_probe", kind=ComponentKind.OPERATOR)
class Probe(Operator):
    def __init__(self, value=1):
        super().__init__(
            name="customer_probe", properties=OperatorProperties(True, True, False, True)
        )
        self.value = helper(value)
    def process_episode(self, episode):
        episode.record_passed(self.name)
"""


def write_source(tmp_path: Path, source: str = SOURCE, name: str = "user.py") -> Path:
    path = tmp_path / name
    path.write_text(source)
    return path


def test_snapshot_path_independence_dedup_and_fresh_registry(tmp_path: Path) -> None:
    first = write_source(tmp_path)
    second = write_source(tmp_path, name="renamed.py")
    extensions = ExtensionSet.from_files((first, first, second))
    assert len(extensions.bundles) == 1
    assert ExtensionSet.from_files((second,)).bundles == extensions.bundles
    one, two = create_registry(extensions), create_registry(extensions)
    left = one.create("customer_probe", kind=ComponentKind.OPERATOR)
    right = two.create("customer_probe", kind=ComponentKind.OPERATOR)
    assert left is not right
    assert left.value == right.value == 8
    assert "customer_probe" not in {r.name for r in create_builtin_registry().registrations()}


def test_extension_class_name_does_not_select_builtin_dependencies(tmp_path: Path) -> None:
    source = """from recipe.stage import Operator, OperatorProperties, component, ComponentKind
STAGE_EXTENSION = {"api_version": 1, "requires_recipe": ">=0.1.0.dev0,<0.2"}
@component(name="customer_probe", kind=ComponentKind.OPERATOR, inject=("media_accessor_factory",))
class ExampleMediaOperator(Operator):
    def __init__(self, media_accessor_factory):
        props = OperatorProperties(True, True, False, True)
        super().__init__(name="customer_probe", properties=props)
        self.factory = media_accessor_factory
    def process_episode(self, episode):
        episode.record_passed(self.name)
"""

    def media_factory():
        raise AssertionError("binding called the media factory")

    extensions = ExtensionSet.from_files((write_source(tmp_path, source),))
    registry = create_registry(extensions, media_accessor_factory=media_factory)
    stage = registry.create("customer_probe", kind=ComponentKind.OPERATOR)
    assert stage.factory is media_factory


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"api_version": 1', '"api_version": 99', "api_version"),
        ('"api_version": 1', '"api_version": True', "api_version"),
        ('">=0.1.0.dev0,<0.2"', '">=99"', "excludes framework"),
        ('">=0.1.0.dev0,<0.2"', '"<placeholder>"', "invalid Stage extension"),
        ('"api_version": 1', '"api_version": int("1")', "invalid Stage extension"),
    ],
)
def test_invalid_metadata_rejected_before_import(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    marker = tmp_path / "imported"
    source = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n" + SOURCE.replace(old, new)
    with pytest.raises(ConfigurationError, match=message):
        ExtensionSet.from_files((write_source(tmp_path, source),))
    assert not marker.exists()


def test_expected_sha_checked_before_import_even_duplicate_input(tmp_path: Path) -> None:
    path = write_source(tmp_path)
    with pytest.raises(ConfigurationError, match="sha256 mismatch"):
        ExtensionSet.from_files((path, StageExtensionFile(path, "0" * 64)))
    good = hashlib.sha256(path.read_bytes()).hexdigest()
    assert ExtensionSet.from_files((StageExtensionFile(path, good),)).bundles[0].sha256 == good


def test_source_only_read_once_and_never_reread_for_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_source(tmp_path)
    original = Path.read_bytes
    reads = []

    def read_bytes(candidate: Path) -> bytes:
        if candidate == path:
            reads.append(candidate)
            if len(reads) > 1:
                raise AssertionError("source reread")
        return original(candidate)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    extensions = ExtensionSet.from_files((path, path))
    path.unlink()
    create_registry(extensions)
    create_registry(extensions)
    assert reads == [path]


@pytest.mark.parametrize(
    "extra",
    [
        '\n@component(name="another", kind=ComponentKind.OPERATOR)\nclass Another(Probe): pass\n',
        '\n@component(name="bad_reader", kind=ComponentKind.READER)\nclass Reader: pass\n',
    ],
)
def test_exactly_one_direct_operator(tmp_path: Path, extra: str) -> None:
    with pytest.raises(ConfigurationError, match="exactly one"):
        ExtensionSet.from_files((write_source(tmp_path, SOURCE + extra),))


def test_inherited_and_imported_declarations_not_rediscovered(tmp_path: Path) -> None:
    source = (
        SOURCE
        + """
from tests.stage_fixtures.example_tag import ExampleTagOperator
class Inherited(Probe): pass
Alias = Probe
"""
    )
    extensions = ExtensionSet.from_files((write_source(tmp_path, source),))
    assert len(extensions.load_modules()) == 1


def test_name_collisions_reject_without_override(tmp_path: Path) -> None:
    first = write_source(tmp_path)
    second = write_source(tmp_path, SOURCE + "\n# new code\n", "other.py")
    with pytest.raises(ConfigurationError, match="duplicate external"):
        ExtensionSet.from_files((first, second))
    builtin = write_source(
        tmp_path, SOURCE.replace("customer_probe", "video_quality"), "builtin.py"
    )
    with pytest.raises(ConfigurationError, match="already registered"):
        create_registry(ExtensionSet.from_files((builtin,)))


def test_driver_converge_extension_uses_its_own_api_and_frozen_identity(tmp_path: Path) -> None:
    fixture = Path(__file__).resolve().parents[1] / "stage_fixtures/example_converge.py"
    source = fixture.read_text() + (
        '\nSTAGE_EXTENSION = {"api_version": 2, "requires_recipe": ">=0.1.0.dev1,<0.2"}\n'
    )
    path = write_source(tmp_path, source)
    extensions = ExtensionSet.from_files((path,))
    ref = extensions.bundles[0].reference()
    assert ref["declaration"]["kind"] == ComponentKind.CONVERGE_OP.value
    root = tmp_path / "execution"
    extensions.persist(root)
    path.unlink()
    registry = create_registry(ExtensionSet.load(root, [ref]))
    operation = registry.create("example_noop_converge", kind=ComponentKind.CONVERGE_OP)
    assert callable(operation.converge)

    wrong_api = write_source(tmp_path, source.replace('"api_version": 2', '"api_version": 1'))
    with pytest.raises(ConfigurationError, match="exactly one concrete Operator"):
        ExtensionSet.from_files((wrong_api,))

    worker_source = source.replace(
        "from __future__ import annotations\n",
        "from __future__ import annotations\n"
        "from recipe.govern.pipeline.multipass.converge_execution import ConvergeExecutionMode\n",
    ).replace(
        "    contract =",
        "    execution_mode = ConvergeExecutionMode.DATASET_WORKER\n    contract =",
    )
    with pytest.raises(ConfigurationError, match="exactly one concrete Driver Converge"):
        ExtensionSet.from_files((write_source(tmp_path, worker_source),))


def test_bundle_snapshot_recovery_and_corruption(tmp_path: Path) -> None:
    path = write_source(tmp_path)
    extensions = ExtensionSet.from_files((path,))
    root = tmp_path / "execution"
    extensions.persist(root)
    refs = extensions.references_for(("customer_probe",))
    path.unlink()
    restored = ExtensionSet.load(root, refs)
    assert restored.bundles == extensions.bundles
    assert str(path) not in json.dumps(refs)
    extensions.persist(root)
    stage = root / "extensions" / "v1" / refs[0]["bundle_digest"] / "stage.py"
    stage.write_bytes(stage.read_bytes() + b"\n# corruption\n")
    with pytest.raises(ConfigurationError, match="corrupt"):
        ExtensionSet.load(root, refs)
    with pytest.raises(ConfigurationError, match="corrupt"):
        extensions.persist(root)


def test_single_file_output_validator_survives_snapshot_without_source(tmp_path: Path) -> None:
    from recipe.govern.spec import GovernSpec

    source = SOURCE.replace(
        "    def __init__(self, value=1):",
        """    @staticmethod
    def validate_governance_outputs(*, parameters, outputs):
        if parameters["value"] == 1 and not outputs.attributes:
            raise ValueError("customer_probe requires an attribute at value=1")
    def __init__(self, value=1):""",
    )
    path = write_source(tmp_path, source)
    extensions = ExtensionSet.from_files((path,))
    snapshot = tmp_path / "execution"
    extensions.persist(snapshot)
    refs = extensions.references_for(("customer_probe",))
    path.unlink()
    restored = ExtensionSet.load(snapshot, refs)
    components = create_registry(restored)
    raw = {
        "name": "external-output",
        "reader": {"type": "lerobot", "paths": ["/dataset"]},
        "pipeline": [{"customer_probe": {}}],
        "writer": {"type": "governance_sidecar"},
    }
    with pytest.raises(ConfigurationError, match="customer_probe requires an attribute"):
        GovernSpec.from_dict(raw).validate_registry(components)
    raw["pipeline"][0]["outputs"] = {"attributes": [{"key": "probe_detail", "type": "string"}]}
    GovernSpec.from_dict(raw).validate_registry(components)
    raw["pipeline"][0] = {"customer_probe": {"value": 2}}
    GovernSpec.from_dict(raw).validate_registry(components)


def test_worker_validates_all_bundles_before_any_import(tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    source = SOURCE.replace("customer_probe", "marker_probe")
    source += f"\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n"
    bundle = StageExtensionBundle.from_source(source.encode(), origin="probe")
    marker.unlink()
    sys.modules.pop(bundle.module_name)
    sys.modules.pop(bundle.module_name.rsplit(".", 1)[0])
    broken = replace(bundle, source=bundle.source + b"\n")
    with pytest.raises(ConfigurationError, match="corrupt"):
        load_bundles((bundle, broken))
    assert not marker.exists()


def test_reserved_namespace_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import ModuleType

    source = SOURCE + "\n# conflict probe\n"
    digest = hashlib.sha256(source.encode()).hexdigest()
    module = f"recipe_ext_{digest}.stage"
    monkeypatch.setitem(sys.modules, module, ModuleType(module))
    with pytest.raises(ConfigurationError, match="namespace conflict"):
        ExtensionSet.from_files((write_source(tmp_path, source),))


def test_transport_bundle_finder_handles_groups_callbacks_and_cycles(tmp_path: Path) -> None:
    from recipe.common.core.fusion import ExecutionGroup

    extensions = ExtensionSet.from_files((write_source(tmp_path),))
    stage = create_registry(extensions).create("customer_probe", kind=ComponentKind.OPERATOR)
    group = ExecutionGroup(0, 0, (0,), (stage,))

    def callback(value: object) -> object:
        return stage.process_episode(value)

    values = {"group": group, "callback": partial(callback)}
    values["cycle"] = values
    assert bundles_for_objects(values) == extensions.bundles


@pytest.mark.parametrize("use_adapter", [False, True])
def test_transport_finder_skips_driver_log_handlers_but_keeps_stage(
    tmp_path: Path, use_adapter: bool
) -> None:
    import logging
    import pickle

    extensions = ExtensionSet.from_files((write_source(tmp_path),))
    stage = create_registry(extensions).create("customer_probe", kind=ComponentKind.OPERATOR)
    logger = logging.getLogger("recipe.tests.extension-transport")
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    log = logging.LoggerAdapter(logger, {}) if use_adapter else logger

    def callback(value: object) -> object:
        log.info("processing extension")
        return stage.process_episode(value)

    try:
        assert pickle.loads(pickle.dumps(logger)) is logger
        assert bundles_for_objects(logger) == ()
        assert bundles_for_objects(partial(callback)) == extensions.bundles
    finally:
        logger.removeHandler(handler)
        handler.close()


@pytest.mark.parametrize("external", [False, True])
def test_bundle_scan_does_not_visit_logger_file_handles(tmp_path: Path, external: bool) -> None:
    extensions = ExtensionSet.from_files((write_source(tmp_path),)) if external else ExtensionSet()
    stage = (
        create_registry(extensions).create("customer_probe", kind=ComponentKind.OPERATOR)
        if external
        else None
    )
    logger = logging.getLogger(f"extension-scan-{tmp_path.name}")
    handler = logging.FileHandler(tmp_path / "driver.log")
    logger.addHandler(handler)

    def callback(value: object) -> object:
        logger.info("processing")
        return stage.process_episode(value) if stage is not None else value

    try:
        assert bundles_for_objects(callback) == extensions.bundles
    finally:
        logger.removeHandler(handler)
        handler.close()


def test_bundle_scan_preserves_unrelated_state_failures() -> None:
    class BrokenState:
        def __getstate__(self) -> object:
            raise TypeError("broken custom state")

    with pytest.raises(TypeError, match="broken custom state"):
        bundles_for_objects(BrokenState())


def test_snapshot_can_import_in_fresh_process_without_original(tmp_path: Path) -> None:
    path = write_source(tmp_path)
    extensions = ExtensionSet.from_files((path,))
    root = tmp_path / "execution"
    extensions.persist(root)
    refs = extensions.references_for(("customer_probe",))
    path.unlink()
    script = """import json, sys
from pathlib import Path
from recipe.stage_extensions import ExtensionSet
from recipe.govern.registry import create_registry
from recipe.stage import ComponentKind
extensions = ExtensionSet.load(Path(sys.argv[1]), json.loads(sys.argv[2]))
stage = create_registry(extensions).create("customer_probe", kind=ComponentKind.OPERATOR)
print(stage.value)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(root), json.dumps(refs)],
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == "8"
