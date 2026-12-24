"""Contracts for the single canonical serializer and layout-independent package roots."""

from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path

import pytest

import recipe
from recipe.common.core.contracts import canonical_bytes, canonical_text, digest
from recipe.common.core.layout import import_root, package_root


def test_canonical_text_sorts_keys_and_omits_whitespace() -> None:
    assert canonical_text({"b": 1, "a": {"d": 2, "c": 3}}) == '{"a":{"c":3,"d":2},"b":1}'


def test_canonical_text_keeps_non_ascii_as_utf8() -> None:
    assert canonical_text({"dataset_uri": "中文数据集"}) == '{"dataset_uri":"中文数据集"}'
    assert canonical_bytes({"name": "中文"}) == '{"name":"中文"}'.encode()


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_canonical_text_rejects_non_finite_numbers(value: float) -> None:
    with pytest.raises(ValueError):
        canonical_text({"score": value})


def test_digest_matches_sha256_of_canonical_bytes() -> None:
    value = {"run_id": "r1", "episodes": [{"uid": "e1", "score": 0.5}]}
    expected = hashlib.sha256(canonical_bytes(value)).hexdigest()
    assert digest(value) == expected
    assert digest({"episodes": value["episodes"], "run_id": "r1"}) == expected


def test_package_root_holds_the_package_modules() -> None:
    assert package_root() == Path(recipe.__file__).resolve().parent
    assert (package_root() / "common" / "core" / "contracts.py").is_file()


def test_import_root_makes_recipe_importable() -> None:
    assert import_root() == package_root().parent
    assert import_root() / "recipe" == package_root()


# Plain record/log writers keep their own encoding; see ADR 0112. Every other
# canonical-shaped serializer must go through recipe.common.core.contracts.
_HAND_ROLLED_ENCODERS = {
    "recipe/common/media/store.py::_write_cache_metadata",
    "recipe/common/observability/evidence/ring.py::AtomicEvidenceRing.write",
    "recipe/common/storage/outputs.py::_stable_digest",
    "recipe/executor/oom.py::OomExecutionError.__init__",
    "recipe/executor/oom.py::OomFlowController._write",
    "recipe/executor/ray_data/diagnostics.py::format_structured_event",
    "recipe/govern/pipeline/runtime.py::_annotation_ref_log_value",
    "recipe/govern/stages/readers/lerobot_remote.py::_canonical_line",
    "recipe/govern/vector/faiss_ray.py::_encode_global_registry",
}


def _hand_rolled_canonical_encoders() -> set[str]:
    found = set()
    for path in sorted(package_root().rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not ast.unparse(node.func).endswith("json.dumps"):
                continue
            keywords = {item.arg: ast.unparse(item.value) for item in node.keywords if item.arg}
            if keywords.get("sort_keys") != "True":
                continue
            if keywords.get("separators") != "(',', ':')":
                continue
            if keywords.get("ensure_ascii") != "False":
                continue
            if keywords.get("allow_nan") == "False":
                continue
            scope = []
            parent = parents.get(node)
            while parent is not None:
                if isinstance(parent, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    scope.append(parent.name)
                parent = parents.get(parent)
            relative = path.relative_to(package_root().parent).as_posix()
            found.add(f"{relative}::{'.'.join(reversed(scope)) or '<module>'}")
    return found


def test_identity_paths_use_the_single_canonical_serializer() -> None:
    assert _hand_rolled_canonical_encoders() == _HAND_ROLLED_ENCODERS
