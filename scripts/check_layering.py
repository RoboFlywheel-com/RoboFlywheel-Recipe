"""AST gate for the ``recipe`` import graph.

Cycles and leaves concern module loading. Stage independence also covers imports
made when a function runs. Statically type-only imports belong to neither check.
"""

from __future__ import annotations

import argparse
import ast
import collections
import pathlib
from collections.abc import Iterable, Iterator
from importlib.util import resolve_name

PACKAGE = "recipe"

# Modules that must stay importable without pulling in the rest of the package.
# Values are the only ``recipe`` modules each may import at load time.
LEAF_MODULES: dict[str, frozenset[str]] = {
    "recipe": frozenset(),
    "recipe.common.core.errors": frozenset(),
    "recipe.common.core.contracts": frozenset({"recipe.common.core.errors"}),
}

# Stages are backend-independent by contract; Executor and StageAdapter own backend
# concerns. Each debt entry names the specific imported module.
STAGE_PREFIX = "recipe.govern.stages"
BACKEND_PREFIXES = ("recipe.executor", "recipe.deployment")
STAGE_BACKEND_DEBT: frozenset[tuple[str, str]] = frozenset(
    {
        ("recipe.govern.stages.datasets.publication", "recipe.deployment"),
        (
            "recipe.govern.stages.operators.opensearch_embedding_similarity",
            "recipe.deployment.profiles",
        ),
        ("recipe.govern.stages.readers.lerobot_remote", "recipe.deployment.worker"),
        ("recipe.govern.stages.readers.lerobot_v21", "recipe.deployment"),
    }
)


def discover_modules(root: pathlib.Path) -> dict[str, pathlib.Path]:
    modules: dict[str, pathlib.Path] = {}
    for path in sorted(root.rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        modules[PACKAGE + ("." + ".".join(parts) if parts else "")] = path
    return modules


class _Visitor(ast.NodeVisitor):
    """Resolve explicit imports and literal importlib/__import__ calls within one module."""

    def __init__(
        self,
        module: str,
        package: str,
        include_deferred: bool,
        modules: dict[str, pathlib.Path],
        edges: dict[tuple[str, str], list[int]],
    ) -> None:
        self.module = module
        self.package = package
        self.include_deferred = include_deferred
        self.modules = modules
        self.edges = edges
        self.bindings = {"__import__": "builtins.__import__"}

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._visit_callable(node.args, node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_callable(node.args, [node.body])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        if self.include_deferred:
            self.generic_visit(node)
        else:
            self.visit(node.generators[0].iter)

    def _visit_callable(self, args: ast.arguments, body: Iterable[ast.AST]) -> None:
        for expression in (*args.defaults, *args.kw_defaults):
            if expression is not None:
                self.visit(expression)
        if self.include_deferred:
            enclosing = self.bindings
            self.bindings = enclosing.copy()
            for arg in ast.walk(args):
                if isinstance(arg, ast.arg):
                    self.bindings.pop(arg.arg, None)
            for statement in body:
                self.visit(statement)
            self.bindings = enclosing

    def _qualified_name(self, node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            return self.bindings.get(node.id, "")
        if isinstance(node, ast.Attribute):
            return f"{self._qualified_name(node.value)}.{node.attr}"
        return ""

    def _runtime_guard(self, node: ast.expr) -> bool | None:
        if self._qualified_name(node) in {
            "typing.TYPE_CHECKING",
            "typing_extensions.TYPE_CHECKING",
        }:
            return False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            value = self._runtime_guard(node.operand)
            return None if value is None else not value
        if isinstance(node, ast.BoolOp):
            decisive = isinstance(node.op, ast.Or)
            values = [self._runtime_guard(value) for value in node.values]
            if decisive in values:
                return decisive
            if None not in values:
                return not decisive
        return None

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        guard = self._runtime_guard(node.test)
        if guard is not False:
            for child in node.body:
                self.visit(child)
        if guard is not True:
            for child in node.orelse:
                self.visit(child)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.bindings.pop(node.id, None)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            first = alias.name.split(".")[0]
            self.bindings[alias.asname or first] = alias.name if alias.asname else first
            self._record(alias.name, node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        stem = resolve_name("." * node.level + (node.module or ""), self.package)
        for alias in node.names:
            target = f"{stem}.{alias.name}"
            self.bindings[alias.asname or alias.name] = target
            # A sibling submodule does not depend on the importing package's re-exports.
            self._record(target if target in self.modules else stem, node.lineno)

    def visit_Call(self, node: ast.Call) -> None:
        function = self._qualified_name(node.func)
        if function in {"builtins.__import__", "importlib.import_module"}:
            keywords = {kw.arg: kw.value for kw in node.keywords}
            name = node.args[0] if node.args else keywords.get("name")
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                target = name.value
                if target.startswith(".") and function == "importlib.import_module":
                    package = node.args[1] if len(node.args) > 1 else keywords.get("package")
                    if isinstance(package, ast.Name) and package.id == "__package__":
                        target = resolve_name(target, self.package)
                    elif isinstance(package, ast.Constant) and isinstance(package.value, str):
                        target = resolve_name(target, package.value)
                self._record(target, node.lineno)
        self.generic_visit(node)

    def _record(self, target: str, lineno: int) -> None:
        if target in self.modules and target != self.module:
            lines = self.edges[(self.module, target)]
            if not lines or lines[-1] != lineno:
                lines.append(lineno)


def runtime_edges(
    modules: dict[str, pathlib.Path], *, include_deferred: bool = False
) -> dict[tuple[str, str], list[int]]:
    """Return load-time dependencies, optionally including function bodies."""
    edges: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for module, path in modules.items():
        source = path.read_text(encoding="utf-8")
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        visitor = _Visitor(module, package, include_deferred, modules, edges)
        visitor.visit(ast.parse(source))
    return edges


def find_cycles(
    modules: dict[str, pathlib.Path], edges: dict[tuple[str, str], list[int]]
) -> list[list[str]]:
    adjacency: dict[str, set[str]] = collections.defaultdict(set)
    for source, target in edges:
        adjacency[source].add(target)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    cycles: list[list[str]] = []
    counter = 0
    # Iterative Tarjan: the import graph is deep enough to exhaust the recursion limit.
    for start in modules:
        if start in index:
            continue
        work: list[tuple[str, Iterator[str]]] = [(start, iter(sorted(adjacency[start])))]
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(adjacency[child]))))
                    advanced = True
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1:
                    cycles.append(sorted(component))
    return cycles


def _lines(numbers: list[int]) -> str:
    return ",".join(str(number) for number in numbers)


def check_leaves(edges: dict[tuple[str, str], list[int]]) -> list[str]:
    return [
        f"{source} must stay a leaf: imports {target} at line(s) {_lines(lines)}"
        for (source, target), lines in sorted(edges.items())
        if source in LEAF_MODULES and target not in LEAF_MODULES[source]
    ]


def check_stage_backends(edges: dict[tuple[str, str], list[int]]) -> tuple[list[str], list[str]]:
    observed: set[tuple[str, str]] = set()
    failures = []
    for (source, target), lines in sorted(edges.items()):
        if source != STAGE_PREFIX and not source.startswith(STAGE_PREFIX + "."):
            continue
        if not any(
            target == prefix or target.startswith(prefix + ".") for prefix in BACKEND_PREFIXES
        ):
            continue
        observed.add((source, target))
        if (source, target) not in STAGE_BACKEND_DEBT:
            failures.append(
                f"stage {source} imports backend {target} at line(s) {_lines(lines)}; "
                "move the concern into Executor/StageAdapter or inject it"
            )
    stale = [
        f"{source} no longer imports {backend}; remove it from STAGE_BACKEND_DEBT"
        for source, backend in sorted(STAGE_BACKEND_DEBT - observed)
    ]
    return failures, stale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(PACKAGE))
    args = parser.parse_args()
    modules = discover_modules(args.root)
    if not modules:
        raise SystemExit(f"no Python modules found under {args.root}")
    edges = runtime_edges(modules)
    failures = [
        "load-time import cycle involving " + ", ".join(component)
        for component in find_cycles(modules, edges)
    ]
    failures += check_leaves(edges)
    stage_failures, stale = check_stage_backends(runtime_edges(modules, include_deferred=True))
    failures += stage_failures + stale
    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        raise SystemExit(1)
    print(
        f"PASS modules={len(modules)} load_time_edges={len(edges)} cycles=0 "
        f"leaves={len(LEAF_MODULES)} stage_backend_debt={len(STAGE_BACKEND_DEBT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
