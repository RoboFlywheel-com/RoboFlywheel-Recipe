"""Deterministic Docker build-context generation and native Docker builds."""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from recipe import __version__
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.stage_runtime import RuntimeDependency
from recipe.common.model_assets.python_environment import MARKER_RELATIVE_PATH
from recipe.common.utils.filesystem import sha256_file
from recipe.deployment.docker.config import (
    DependencyInput,
    DockerContextConfig,
    DockerVariant,
    load_docker_context_config,
)
from recipe.deployment.docker.errors import DockerContextError
from recipe.stage_extensions import ExtensionSet

_DIGEST_REFERENCE = re.compile(r".+@sha256:[0-9a-fA-F]{64}$")
_TEMPLATE_PLACEHOLDER = re.compile(r"@@[A-Z][A-Z0-9_]*@@")
_WHEEL_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*\.whl$")
_TEMPLATE_PACKAGE = "recipe.deployment.docker.templates"
_APT_MIRROR_HOSTS = ("deb.debian.org", "archive.ubuntu.com", "security.ubuntu.com")
_UPSTREAMS = {"pypi": "https://pypi.org/simple/", "huggingface": "https://huggingface.co"}
_ENVIRONMENT_VERSIONS = {
    "python": "3.12",
    "ray": "2.58.0",
    "numpy": "1.26.4",
    "pyarrow": "25.0.1",
    "opencv-python-headless": "4.11.0.86",
}
ENVIRONMENT_CONSTRAINTS = "/tmp/recipe-environment-constraints.txt"
_PYTHON_ENVIRONMENT_CLI = "/opt/venv/bin/python -m recipe.common.model_assets.python_environment"
_PYTHON_ENVIRONMENT_MARKER = f"/opt/venv/{MARKER_RELATIVE_PATH}"


@dataclass(frozen=True, slots=True)
class GeneratedContext:
    """Stable paths and commands produced for one Docker context."""

    output_path: Path
    image_name: str
    manifest: dict[str, Any]
    runtime_uid: int = 10001
    runtime_gid: int = 10001

    @property
    def build_command(self) -> tuple[str, ...]:
        return ("docker", "build", "--tag", self.image_name, str(self.output_path))

    @property
    def run_command(self) -> tuple[str, ...]:
        return (
            "docker",
            "run",
            "--rm",
            "--user",
            f"{self.runtime_uid}:{self.runtime_gid}",
            "-v",
            "$PWD/examples:/workspace/examples:ro",
            "-v",
            "$PWD/outputs/roboflywheel:/var/lib/roboflywheel/workspace:rw",
            self.image_name,
            "recipe-verify",
            "env",
        )


def create_docker_context(
    *,
    config_path: str | Path,
    wheel_path: str | Path | None = None,
    output_path: str | Path,
    stage_files: Sequence[str | Path] = (),
    variants: Mapping[str, DockerVariant] | None = None,
) -> GeneratedContext:
    """Validate all inputs and write exactly one deterministic Docker context."""

    config = load_docker_context_config(config_path, variants=variants)
    try:
        extensions = ExtensionSet.from_files((*config.stage_files, *stage_files))
    except ConfigurationError as error:
        raise DockerContextError(str(error)) from error
    if extensions.bundles and not _DIGEST_REFERENCE.fullmatch(config.base_image):
        raise DockerContextError("external Stage builds require a digest-pinned base_image")
    if wheel_path is None:
        if not extensions.bundles:
            raise DockerContextError("wheel path is required unless external Stages are selected")
        return _create_derived_context(config, extensions, Path(output_path))
    wheel = _validate_wheel(wheel_path)
    output = Path(output_path).expanduser().resolve()
    _validate_output_directory(output)

    dependency_targets = _dependency_targets(config)
    manifest = _build_manifest(config, wheel=wheel, dependency_targets=dependency_targets)
    stage_requirements, stage_contracts = _stage_build_inputs(config, wheel, extensions)
    dockerfile = _render_dockerfile(
        config,
        wheel_name=wheel.name,
        dependency_targets=dependency_targets,
        external_stages=bool(extensions.bundles) or config.prewarm_models,
        stage_runtime=bool(stage_contracts),
    )
    if stage_contracts:
        manifest["stage_runtime_contracts"] = stage_contracts
        manifest["locked"]["python_dependencies"] = False
        manifest["locked"]["image_reproducible"] = False
    readme = _render_readme(config)
    entrypoint = _render_entrypoint(config)
    if extensions.bundles:
        _record_extensions(manifest, extensions)

    output.mkdir(parents=True, exist_ok=True)
    wheels_dir = output / "wheels"
    dependencies_dir = output / "dependencies"
    wheels_dir.mkdir()
    dependencies_dir.mkdir()
    if stage_contracts:
        _write_text(dependencies_dir / "stage-runtime.txt", "\n".join(stage_requirements) + "\n")
    shutil.copyfile(wheel, wheels_dir / wheel.name)
    for dependency, target_name in dependency_targets:
        shutil.copyfile(dependency.source_path, dependencies_dir / target_name)
    local_prebuilt = config.plan.prebuilt_dir if config.plan else None
    if local_prebuilt is not None:
        shutil.copytree(local_prebuilt, output / "prebuilt" / local_prebuilt.name)
    _write_text(output / "Dockerfile", dockerfile)
    _write_text(output / "entrypoint.sh", entrypoint)
    (output / "entrypoint.sh").chmod(0o555)
    _write_text(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _write_text(output / "README.md", readme)
    if extensions.bundles or config.prewarm_models:
        _write_extension_context(output, extensions, config)
    return GeneratedContext(
        output_path=output,
        image_name=config.image_name,
        manifest=manifest,
        runtime_uid=config.runtime_uid,
        runtime_gid=config.runtime_gid,
    )


def build_docker_image(
    *,
    config_path: str | Path,
    wheel_path: str | Path | None = None,
    output_path: str | Path,
    stage_files: Sequence[str | Path] = (),
    variants: Mapping[str, DockerVariant] | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> GeneratedContext:
    """Generate a context and invoke the host-native ``docker build`` command."""

    generated = create_docker_context(
        config_path=config_path,
        wheel_path=wheel_path,
        output_path=output_path,
        stage_files=stage_files,
        variants=variants,
    )
    try:
        runner(generated.build_command, check=True, text=True)
    except FileNotFoundError as error:
        raise DockerContextError("docker executable was not found on PATH") from error
    except subprocess.CalledProcessError as error:
        raise DockerContextError(
            f"docker build failed with exit code {error.returncode}"
        ) from error
    return generated


def build_project_wheel(
    *,
    source_root: str | Path,
    destination: str | Path,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> Path:
    """Build exactly one wheel from a clean snapshot of the current source tree."""

    root = Path(source_root).expanduser().resolve()
    if not (root / "pyproject.toml").is_file():
        raise DockerContextError(f"source root does not contain pyproject.toml: {root}")
    if not (root / "README.md").is_file() or not (root / "recipe").is_dir():
        raise DockerContextError(
            f"source root must contain README.md and the recipe package: {root}"
        )
    license_files = ("LICENSE", "NOTICE", "docs/third-party-licenses.md")
    for name in license_files:
        if not (root / name).is_file():
            raise DockerContextError(f"source root does not contain {name}: {root}")
    target = Path(destination).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise DockerContextError(f"wheel build destination must be empty: {target}")

    # Setuptools can reuse a stale source_root/build directory and accidentally
    # package modules that were renamed or deleted. Build from the minimum source
    # snapshot instead of mutating or trusting the developer's working tree.
    with tempfile.TemporaryDirectory(prefix="recipe-wheel-source-") as scratch:
        snapshot = Path(scratch)
        for name in ("pyproject.toml", "README.md", *license_files):
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, snapshot / name)
        shutil.copytree(
            root / "recipe",
            snapshot / "recipe",
            ignore=shutil.ignore_patterns("__pycache__", "*.py[cod]"),
        )
        command = (
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--outdir",
            str(target),
            str(snapshot),
        )
        try:
            runner(command, check=True, text=True)
        except FileNotFoundError as error:
            raise DockerContextError(f"failed to execute wheel build: {error}") from error
        except subprocess.CalledProcessError as error:
            raise DockerContextError(
                f"wheel build failed with exit code {error.returncode}"
            ) from error
    wheels = tuple(sorted(target.glob("*.whl")))
    if len(wheels) != 1:
        raise DockerContextError(
            f"wheel build must produce exactly one wheel, found {len(wheels)} in {target}"
        )
    return _validate_wheel(wheels[0])


def create_or_build_from_source(
    *,
    command: str,
    config_path: str | Path,
    output_path: str | Path,
    wheel_path: str | Path | None,
    build_wheel: bool,
    source_root: Path | None = None,
    stage_files: Sequence[str | Path] = (),
    variants: Mapping[str, DockerVariant] | None = None,
) -> GeneratedContext:
    """Resolve the CLI wheel mode and execute ``create`` or ``build``."""

    if wheel_path is not None and build_wheel:
        raise DockerContextError("choose exactly one of --wheel or --build-wheel")
    if command not in {"create", "build"}:
        raise DockerContextError(f"unsupported recipe-docker command: {command}")

    with tempfile.TemporaryDirectory(prefix="recipe-docker-wheel-") as scratch:
        resolved_wheel = None
        if build_wheel:
            resolved_wheel = build_project_wheel(
                source_root=source_root or Path.cwd(), destination=scratch
            )
        elif wheel_path is not None:
            resolved_wheel = _validate_wheel(wheel_path)
        operation = build_docker_image if command == "build" else create_docker_context
        arguments: dict[str, Any] = {
            "config_path": config_path,
            "variants": variants,
            "wheel_path": resolved_wheel,
            "output_path": output_path,
        }
        if stage_files:
            arguments["stage_files"] = stage_files
        return operation(**arguments)


def _validate_wheel(path: str | Path | None) -> Path:
    if path is None:
        raise DockerContextError("wheel path is required")
    configured = Path(path).expanduser()
    try:
        wheel = configured.resolve(strict=True)
    except OSError as error:
        raise DockerContextError(f"wheel does not exist: {configured}") from error
    if not wheel.is_file() or not _WHEEL_FILENAME.fullmatch(wheel.name):
        raise DockerContextError(
            f"wheel must be a regular .whl file with a safe name: {configured}"
        )
    return wheel


def _validate_output_directory(output: Path) -> None:
    if output.exists():
        if not output.is_dir():
            raise DockerContextError(f"output path exists and is not a directory: {output}")
        if any(output.iterdir()):
            raise DockerContextError(f"output directory must be empty: {output}")


def _dependency_targets(
    config: DockerContextConfig,
) -> tuple[tuple[DependencyInput, str], ...]:
    counters = {"requirements": 0, "constraints": 0, "overrides": 0}
    targets = []
    for dependency in config.dependencies:
        index = counters[dependency.kind]
        counters[dependency.kind] += 1
        targets.append(
            (
                dependency,
                f"{dependency.kind}-{index:02d}-{dependency.source_path.name}",
            )
        )
    return tuple(targets)


def _build_manifest(
    config: DockerContextConfig,
    *,
    wheel: Path,
    dependency_targets: Sequence[tuple[DependencyInput, str]],
) -> dict[str, Any]:
    digest_pinned = _DIGEST_REFERENCE.fullmatch(config.base_image) is not None
    manifest: dict[str, Any] = {
        "schema_version": config.schema_version,
        "tool": {"name": "recipe-docker", "version": __version__},
        "config": config.normalized_dict(),
        "base_image": {
            "reference": config.base_image,
            "digest_pinned": digest_pinned,
        },
        "wheel": {
            "path": f"wheels/{wheel.name}",
            "sha256": sha256_file(wheel),
        },
        "dependencies": [
            {
                "kind": dependency.kind,
                "source": dependency.source_name,
                "path": f"dependencies/{target_name}",
                "sha256": sha256_file(dependency.source_path),
            }
            for dependency, target_name in dependency_targets
        ],
        "locked": {
            "base_image": digest_pinned,
            "python_dependencies": config.dependencies_locked,
            "image_reproducible": digest_pinned and config.dependencies_locked,
        },
        "context_deterministic": True,
    }
    if config.schema_version == "2":
        manifest["sources"] = (
            dict(config.plan.sources) if config.plan else {"upstreams": dict(_UPSTREAMS)}
        )
        manifest["environment"] = (
            dict(config.plan.environment)
            if config.plan
            else {**_ENVIRONMENT_VERSIONS, "cuda": None}
        )
    if config.plan is not None:
        manifest["locked"].update(
            devel_base_image=_DIGEST_REFERENCE.fullmatch(config.plan.builder_image) is not None,
            python_dependencies=False,
            image_reproducible=False,
        )
    return manifest


def _render_dockerfile(
    config: DockerContextConfig,
    *,
    wheel_name: str,
    dependency_targets: Sequence[tuple[DependencyInput, str]],
    external_stages: bool = False,
    stage_runtime: bool | None = None,
) -> str:
    extras = f"[{','.join(config.python_extras)}]" if config.python_extras else ""
    install_parts = [f'"/tmp/wheels/{wheel_name}{extras}"']
    if config.schema_version == "2":
        install_parts.append(f"-c {ENVIRONMENT_CONSTRAINTS}")
    for dependency, target_name in dependency_targets:
        flag = "-c" if dependency.kind == "constraints" else "-r"
        install_parts.extend((flag, f'"/tmp/dependencies/{target_name}"'))
    if stage_runtime is None:
        stage_runtime = bool(config.stages)
    if stage_runtime:
        install_parts.extend(("-r", '"/tmp/dependencies/stage-runtime.txt"'))
    executable = "/opt/venv/bin/pip" if config.schema_version == "2" else "python -m pip"
    install_command = pip_install(
        " \\\n        ".join(install_parts), config.pip_index_url, executable=executable
    )
    copy_dependencies = (
        "COPY dependencies/ /tmp/dependencies/\n" if dependency_targets or stage_runtime else ""
    )
    plan = config.plan
    copy_prebuilt = (
        "COPY prebuilt/ /tmp/prebuilt/\n" if plan and plan.prebuilt_dir is not None else ""
    )
    python_version = _ENVIRONMENT_VERSIONS["python"]
    if plan is not None:
        python_version = plan.environment.get("python", python_version)
    return _render_template(
        "Dockerfile.tmpl",
        {
            "APT_MIRROR_SETUP": apt_mirror_setup(config.apt_mirror, config.system_packages),
            "BASE_IMAGE": config.base_image,
            "BUILDER_APT_SETUP": plan.builder_setup if plan else "",
            "BUILDER_IMAGE": plan.builder_image if plan else "system",
            "BUILD_SANITY": plan.sanity_check if plan else _build_sanity(config),
            "COPY_DEPENDENCIES": copy_dependencies.rstrip("\n"),
            "COPY_PREBUILT": copy_prebuilt.rstrip("\n"),
            "ENVIRONMENT_CONSTRAINTS": _environment_constraints(config),
            "BUILD_STEPS": plan.build_steps if plan else "",
            "RUNTIME_COPIES": plan.runtime_copies if plan else "",
            "EXTENSION_STEPS": _extension_dockerfile_steps(config) if external_stages else "",
            "INSTALL_ARGUMENTS": install_command,
            "PYTHON_ENVIRONMENT_CLI": _PYTHON_ENVIRONMENT_CLI,
            "PYTHON_ENVIRONMENT_MARKER": _PYTHON_ENVIRONMENT_MARKER,
            "ENVIRONMENT_INSTALL": plan.install if plan else _cpu_install(config),
            "PIP_INDEX_ENV": _pip_index_env(config.pip_index_url),
            "RUNTIME_GID": str(config.runtime_gid),
            "RUNTIME_UID": str(config.runtime_uid),
            "VARIANT_RUNTIME_ENV": _variant_runtime_env(config),
            "VENV_CREATE": (
                f"python{python_version} -m venv /opt/venv"
                if config.schema_version == "2"
                else 'python -m venv "$VIRTUAL_ENV"'
            ),
        },
    )


def _environment_constraints(config: DockerContextConfig) -> str:
    if config.schema_version != "2":
        return ""
    environment = config.plan.environment if config.plan else _ENVIRONMENT_VERSIONS
    constraints = [
        f"{name}=={version}"
        for name, version in environment.items()
        if name not in {"python", "cuda"}
    ]
    quoted = " ".join(shlex.quote(value) for value in constraints)
    return f"RUN printf '%s\\n' {quoted} > {ENVIRONMENT_CONSTRAINTS}"


def _cpu_install(config: DockerContextConfig) -> str:
    if config.schema_version != "2":
        return ""
    versions = _ENVIRONMENT_VERSIONS
    shared = (
        f"ray=={versions['ray']} numpy=={versions['numpy']} "
        f"opencv-python-headless=={versions['opencv-python-headless']}"
    )
    return "RUN " + pip_install(
        f"{shared} -c {ENVIRONMENT_CONSTRAINTS}",
        config.pip_index_url,
        executable="/opt/venv/bin/pip",
    )


def apt_mirror_setup(apt_mirror: str | None, packages: Sequence[str]) -> str:
    install = (
        "apt-get update -o APT::Update::Error-Mode=any \\\n"
        "    && apt-get install --yes --no-install-recommends \\\n        "
        + " \\\n        ".join(packages)
    )
    cleanup = " \\\n    && rm -rf /var/lib/apt/lists/*"
    if apt_mirror is None:
        return install + cleanup
    mirror_base = apt_mirror.rstrip("/")
    substitutions = "; ".join(
        f"s|{re.escape(f'{scheme}://{host}')}|{mirror_base}|g"
        for host in _APT_MIRROR_HOSTS
        for scheme in ("http", "https")
    )
    return (
        "cp -a /etc/apt /tmp/recipe-apt-original \\\n"
        "    && for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list "
        "/etc/apt/sources.list.d/*.sources; "
        f'do if [ -f "$f" ]; then sed -i "{substitutions}" "$f" || exit 1; fi; done \\\n'
        f"    && {{ {{ {install}; }} \\\n"
        "    || { cp -a /tmp/recipe-apt-original/. /etc/apt/ \\\n"
        f"    && {install}; }}; }}" + cleanup + " /tmp/recipe-apt-original"
    )


def pip_install(
    arguments: str,
    index_url: str | None,
    *,
    executable: str = "python -m pip",
    fallback_arguments: str | None = None,
) -> str:
    command = f"{executable} install"
    if index_url is None:
        primary = f"{command} \\\n        {arguments}"
        if fallback_arguments is None or fallback_arguments == arguments:
            return primary
        return fallback_chain((primary, f"{command} \\\n        {fallback_arguments}"))
    preferred_index = f"--index-url {shlex.quote(index_url)}"
    if urlsplit(index_url).scheme == "http":
        preferred_index += f" --trusted-host {shlex.quote(url_host(index_url))}"
    fallback = arguments if fallback_arguments is None else fallback_arguments
    return (
        f"{{ {command} {preferred_index} \\\n        {arguments} \\\n"
        f"    || {command} --index-url {_UPSTREAMS['pypi']} \\\n"
        f"        {fallback}; }}"
    )


def fallback_chain(commands: Sequence[str]) -> str:
    if len(commands) == 1:
        return commands[0]
    return "{ " + " \\\n    || ".join(commands) + "; }"


def _variant_runtime_env(config: DockerContextConfig) -> str:
    entries: list[str] = []
    if config.huggingface_endpoint is not None:
        entries.extend((f"HF_ENDPOINT={config.huggingface_endpoint}", "HF_HOME=/cache/huggingface"))
    if config.plan:
        entries.extend(config.plan.runtime_env)
    rendered = "".join(f" \\\n    {entry}" for entry in entries)
    return rendered


def _build_sanity(config: DockerContextConfig) -> str:
    if config.schema_version != "2":
        return ""
    common = (
        "import cv2, numpy, ray; import sys; "
        "assert tuple(sys.version_info[:2]) == (3, 12); "
        'assert ray.__version__ == "2.58.0"; '
        'assert numpy.__version__ == "1.26.4"; '
        'assert cv2.__version__ == "4.11.0"'
    )
    if "lerobot" in config.python_extras:
        common += '; import pyarrow; assert pyarrow.__version__ == "25.0.1"'
    return f"RUN /opt/venv/bin/python -c '{common}'"


def _pip_index_env(pip_index_url: str | None) -> str:
    if pip_index_url is None:
        return ""
    entries = [f"PIP_INDEX_URL={pip_index_url}"]
    if urlsplit(pip_index_url).scheme == "http":
        entries.append(f"PIP_TRUSTED_HOST={url_host(pip_index_url)}")
    return " \\\n    ".join(entries) + " \\\n    "


def url_host(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    port = parsed.port
    if port is None:
        return host
    return f"{host}:{port}"


def _render_entrypoint(config: DockerContextConfig) -> str:
    return _render_template(
        "entrypoint.sh.tmpl",
        {"RUNTIME_UID": str(config.runtime_uid)},
    )


def _render_readme(config: DockerContextConfig) -> str:
    return _render_template(
        "README.md.tmpl",
        {
            "VARIANT_NOTES": config.plan.readme
            if config.plan
            else "Schema v2 records the CPU environment and public download sources.",
            "IMAGE_NAME": config.image_name,
            "RUNTIME_GID": str(config.runtime_gid),
            "RUNTIME_UID": str(config.runtime_uid),
        },
    )


def _render_template(name: str, replacements: Mapping[str, str]) -> str:
    rendered = _template(name)
    for key, value in replacements.items():
        rendered = rendered.replace(f"@@{key}@@", value)
    unresolved = sorted(set(_TEMPLATE_PLACEHOLDER.findall(rendered)))
    if unresolved:
        raise DockerContextError(
            f"template {name} contains unresolved placeholders: {', '.join(unresolved)}"
        )
    return rendered


def _template(name: str) -> str:
    return importlib.resources.files(_TEMPLATE_PACKAGE).joinpath(name).read_text(encoding="utf-8")


def _write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8", newline="\n")


def _stage_build_inputs(
    config: DockerContextConfig, wheel: Path | None, extensions: ExtensionSet | None = None
) -> tuple[list[str], dict[str, Any]]:
    """Read opt-in declarations; never import heavy model libraries or download assets."""
    extensions = ExtensionSet() if extensions is None else extensions
    if not config.stages and not extensions.bundles:
        return [], {}
    import zipfile

    from recipe.common.core.registry import ComponentKind
    from recipe.govern.registry import create_registry

    try:
        registry = create_registry(extensions)
    except ConfigurationError as error:
        raise DockerContextError(str(error)) from error
    requirements: dict[str, str] = {}
    identities = {}
    extension_kinds = {bundle.name: bundle.kind for bundle in extensions.bundles}
    names = sorted(set(config.stages) | extension_kinds.keys())
    archive = None
    try:
        for name in names:
            try:
                registration = registry.resolve(
                    name, kind=extension_kinds.get(name, ComponentKind.OPERATOR)
                )
            except ConfigurationError as error:
                raise DockerContextError(str(error)) from error
            spec = registration.runtime
            component = registration.component
            if spec is None or not isinstance(component, type):
                if name in extension_kinds:
                    continue
                raise DockerContextError(f"Stage {name!r} has no runtime declaration")
            identity = spec.identity(component)
            module_path = component.__module__.replace(".", "/") + ".py"
            external = name in extension_kinds
            if not external and wheel is not None and archive is None:
                archive = zipfile.ZipFile(wheel)
            if (
                not external
                and archive is not None
                and (
                    hashlib.sha256(archive.read(module_path)).hexdigest()
                    != identity["implementation_sha256"]
                )
            ):
                raise DockerContextError(f"Stage {name!r} differs from the supplied wheel")
            identities[name] = identity
            for requirement in (*spec.dependencies, *spec.prepare_dependencies):
                if isinstance(requirement, RuntimeDependency):
                    requirement = (
                        requirement.gpu
                        if config.plan and config.plan.gpu_runtime
                        else requirement.cpu
                    )
                package = requirement.split("==")[0].lower().replace("_", "-")
                previous = requirements.get(package)
                if previous is not None and previous != requirement:
                    raise DockerContextError(
                        f"incompatible Stage dependencies: {previous}, {requirement}"
                    )
                requirements[package] = requirement
    finally:
        if archive is not None:
            archive.close()
    return sorted(requirements.values()) if identities else [], identities


def _record_extensions(manifest: dict[str, Any], extensions: ExtensionSet) -> None:
    references = [bundle.reference() for bundle in extensions.bundles]
    manifest["stage_extensions"] = {"contract_version": 1, "bundles": references}
    manifest["config"]["stage_extensions"] = manifest["stage_extensions"]


def _extension_dockerfile_steps(config: DockerContextConfig) -> str:
    preparation = (
        "RUN --mount=type=cache,target=/var/cache/recipe-model-assets "
        "/opt/venv/bin/python /opt/recipe-extensions/extension-bootstrap.py "
        "/opt/recipe-extensions /var/cache/recipe-model-assets\n"
        if config.model_assets_version == 2
        else "RUN /opt/venv/bin/python /opt/recipe-extensions/extension-bootstrap.py "
        "/opt/recipe-extensions\n"
    )
    return (
        "COPY extensions/ /opt/recipe-extensions/extensions/\n"
        "COPY extension-bootstrap.py extension-references.json /opt/recipe-extensions/\n"
        + preparation
        + "RUN /opt/venv/bin/python -m pip freeze > /opt/recipe-extensions/python-environment.txt\n"
        "RUN chmod -R a+rX /opt/recipe-extensions"
    )


def _write_extension_context(
    output: Path, extensions: ExtensionSet, config: DockerContextConfig
) -> None:
    extensions.persist(output)
    (output / "extensions").mkdir(exist_ok=True)
    references = [bundle.reference() for bundle in extensions.bundles]
    _write_text(output / "extension-references.json", json.dumps(references, sort_keys=True) + "\n")
    script = '''"""Validate frozen extensions and optionally prewarm without Stage construction."""
import json
import shutil
import sys
from pathlib import Path

from recipe import __version__
from recipe.stage_extensions import ExtensionSet
from recipe.govern.registry import create_registry
from recipe.common.core.registry import ComponentKind
from recipe.common.core.stage_runtime import ModelAssetsPolicy, StageRuntimeBinding
from recipe.common.model_assets.preparation import prepare_models

root = Path(sys.argv[1])
if __version__ != FRAMEWORK_VERSION:
    raise RuntimeError("base image framework version differs from generated context")
references = json.loads((root / "extension-references.json").read_text())
extensions = ExtensionSet.load(root, references)
registry = create_registry(extensions)
extension_kinds = {bundle.name: bundle.kind for bundle in extensions.bundles}
names = sorted(set(STAGE_NAMES) | extension_kinds.keys())
bindings = []
assets = {}
seed = root / "model-seed"
cache = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "build-model-cache"
if PREWARM:
    if MODEL_ASSETS_VERSION == 2:
        seed.mkdir(exist_ok=True)
    for name in names:
        kind = extension_kinds.get(name, ComponentKind.OPERATOR)
        registration = registry.resolve(name, kind=kind)
        spec = registration.runtime
        if spec is None:
            continue
        binding = StageRuntimeBinding(
            name, spec, json.dumps(spec.identity(registration.component), sort_keys=True),
            ModelAssetsPolicy(root / "prewarmed-models") if MODEL_ASSETS_VERSION == 1
            else ModelAssetsPolicy(cache, contract_version=2, seed_roots=(seed,)),
        )
        prepared = prepare_models(binding)
        for asset in spec.models:
            file = asset.files[0]
            directory = prepared.model_path(asset.name, file.name)
            for part in Path(file.name).parts:
                directory = directory.parent
            if MODEL_ASSETS_VERSION == 1:
                bindings.append({"stage": name, "model": asset.name, "root": str(directory)})
            else:
                target = seed / "assets" / "v2" / asset.asset_id
                if directory != target:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(directory, target)
                assets[asset.asset_id] = json.loads((target / "manifest.json").read_text())
runtime = {}
if references:
    runtime["stage_extensions"] = {"contract_version": 1, "files": [
        {
            "path": str(root / "extensions" / "v1" / ref["bundle_digest"] / "stage.py"),
            "sha256": ref["sha256"],
        }
        for ref in references
    ]}
if bindings:
    runtime["model_assets"] = {"contract_version": 1, "bindings": bindings}
if PREWARM and MODEL_ASSETS_VERSION == 2:
    runtime["model_assets"] = {"contract_version": 2, "seed_roots": [str(seed)]}
    (root / "model-assets-manifest.json").write_text(json.dumps({
        "asset_schema": 2, "assets": assets, "stages": names,
        "python": sys.version, "framework_version": __version__,
    }, sort_keys=True, indent=2) + "\\n")
(root / "deployment-extensions.json").write_text(
    json.dumps({"runtime": runtime}, sort_keys=True, indent=2) + "\\n"
)
'''
    header = (
        f"FRAMEWORK_VERSION = {__version__!r}\n"
        f"STAGE_NAMES = {config.stages!r}\nPREWARM = {config.prewarm_models!r}\n"
        f"MODEL_ASSETS_VERSION = {config.model_assets_version!r}\n"
    )
    _write_text(output / "extension-bootstrap.py", header + script)
    readme = output / "README.md"
    with readme.open("a", encoding="utf-8") as stream:
        stream.write(
            "\nExternal Stage source is installed under /opt/recipe-extensions/extensions/v1/. "
            "Loading remains explicit: merge /opt/recipe-extensions/deployment-extensions.json "
            "into the author Deployment runtime section. Preserve or configure a writable "
            "runtime.model_assets.cache_root when using model bindings. The generated bindings "
            "reference read-only image assets and must remain outside cache mounts. "
            "python-environment.txt records the image's resolved dependencies after build.\n"
        )
        if config.model_assets_version == 2:
            stream.write(
                "\nModel assets use v2 content identities under "
                "/opt/recipe-extensions/model-seed/. "
                "Merge the generated seed_roots into runtime.model_assets contract_version 2; "
                "cache_root defaults to the Deployment worker_root/model-cache. "
                "The build cache mount is only an accelerator: verified files are copied into "
                "the final image layer and recorded in model-assets-manifest.json. "
                "Keep the image seed outside all runtime cache mounts.\n"
            )


def _create_derived_context(
    config: DockerContextConfig, extensions: ExtensionSet, output_path: Path
) -> GeneratedContext:
    """Extend an already published framework image without copying its wheel."""
    output = output_path.expanduser().resolve()
    _validate_output_directory(output)
    requirements, contracts = _stage_build_inputs(config, None, extensions)
    targets = _dependency_targets(config)
    manifest: dict[str, Any] = {
        "schema_version": config.schema_version,
        "tool": {"name": "recipe-docker", "version": __version__},
        "config": config.normalized_dict(),
        "base_image": {"reference": config.base_image, "digest_pinned": True},
        "framework": {"version": __version__, "source": "base-image"},
        "stage_runtime_contracts": contracts,
        "dependencies": [
            {"path": f"dependencies/{name}", "sha256": sha256_file(item.source_path)}
            for item, name in targets
        ],
        "locked": {"base_image": True, "python_dependencies": False, "image_reproducible": False},
        "context_deterministic": True,
    }
    _record_extensions(manifest, extensions)
    install_arguments: list[str] = []
    if config.python_extras:
        extras = ",".join(config.python_extras)
        install_arguments.append(f"roboflywheel-recipe[{extras}]=={__version__}")
    if requirements:
        install_arguments.extend(("-r", "/tmp/dependencies/stage-runtime.txt"))
    for dependency, target in targets:
        install_arguments.extend(
            ("-c" if dependency.kind == "constraints" else "-r", f"/tmp/dependencies/{target}")
        )
    dockerfile = f"FROM {config.base_image}\nUSER 0\nRUN rm -f {_PYTHON_ENVIRONMENT_MARKER}\n"
    if config.huggingface_endpoint is not None:
        dockerfile += (
            f"ENV HF_ENDPOINT={config.huggingface_endpoint} \\\n    HF_HOME=/cache/huggingface\n"
        )
    if config.system_packages:
        dockerfile += f"RUN {apt_mirror_setup(config.apt_mirror, config.system_packages)}\n"
    if install_arguments:
        dockerfile += "COPY dependencies/ /tmp/dependencies/\n"
        dockerfile += (
            "RUN "
            + pip_install(
                shlex.join(install_arguments),
                config.pip_index_url,
                executable="/opt/venv/bin/python -m pip",
            )
            + "\n"
        )
    dockerfile += _extension_dockerfile_steps(config)
    dockerfile += (
        f"\nRUN {_PYTHON_ENVIRONMENT_CLI} seal\n"
        f"USER {config.runtime_uid}:{config.runtime_gid}\n"
        f"RUN {_PYTHON_ENVIRONMENT_CLI} verify\n"
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "dependencies").mkdir()
    if requirements:
        _write_text(output / "dependencies" / "stage-runtime.txt", "\n".join(requirements) + "\n")
    for dependency, target in targets:
        shutil.copyfile(dependency.source_path, output / "dependencies" / target)
    _write_text(output / "Dockerfile", dockerfile)
    _write_text(
        output / "README.md",
        "# Derived RoboFlywheel image\n\n"
        f"Base: `{config.base_image}`. Framework {__version__} is supplied by the base image. "
        "No framework wheel or framework source is included in this context.\n\n"
        f"Build with `docker build --tag {config.image_name} .`.\n",
    )
    _write_extension_context(output, extensions, config)
    _write_text(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return GeneratedContext(
        output, config.image_name, manifest, config.runtime_uid, config.runtime_gid
    )
