"""Import frozen extension code before decoding transient Worker blueprints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ray import cloudpickle

from recipe.stage_extensions import (
    StageExtensionBundle,
    bundles_for_objects,
    load_bundles,
)


@dataclass(frozen=True, slots=True)
class ExtensionBlueprint:
    """A framework-only envelope; the payload never participates in outer pickling."""

    bundles: tuple[StageExtensionBundle, ...]
    payload: bytes


def freeze_extension_blueprint(value: object) -> ExtensionBlueprint | None:
    """Freeze external objects, retaining the original path for builtin-only values."""

    bundles = bundles_for_objects(value)
    if not bundles:
        return None
    return ExtensionBlueprint(bundles, bytes(cloudpickle.dumps(value)))


def dump_stage_blueprint(stage: object) -> bytes | ExtensionBlueprint:
    """Serialize cooperative work without exposing external objects to Ray."""

    return freeze_extension_blueprint(stage) or bytes(cloudpickle.dumps(stage))


def load_stage_blueprint(blueprint: bytes | ExtensionBlueprint) -> Any:
    """Validate all code before import, then deserialize the same-execution payload."""

    if isinstance(blueprint, ExtensionBlueprint):
        load_bundles(blueprint.bundles)
        return cloudpickle.loads(blueprint.payload)
    return cloudpickle.loads(blueprint)
