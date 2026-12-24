"""Explicit credential-file loading for deployment composition."""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from recipe.common.storage.errors import StorageConfigurationError


class TomlCredentialResolver:
    """Resolve named credentials from a user-owned TOML file outside the repository."""

    def __init__(self, path: str | Path) -> None:
        configured_path = Path(path).expanduser()
        if configured_path.is_symlink():
            raise StorageConfigurationError("credential file must not be a symbolic link")
        try:
            resolved_path = configured_path.resolve(strict=True)
            file_stat = resolved_path.stat()
        except OSError as error:
            raise StorageConfigurationError(
                f"cannot access credential file {configured_path}"
            ) from error
        if not resolved_path.is_file():
            raise StorageConfigurationError("credential path must identify a regular file")
        if stat.S_IMODE(file_stat.st_mode) & 0o077:
            raise StorageConfigurationError("credential file permissions must not exceed 0600")
        if hasattr(os, "geteuid") and file_stat.st_uid != os.geteuid():
            raise StorageConfigurationError("credential file must be owned by the current user")
        try:
            with resolved_path.open("rb") as stream:
                raw = tomllib.load(stream)
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise StorageConfigurationError("cannot parse credential TOML file") from error
        self._profiles = _parse_profiles(raw)

    def has_profile(self, profile_name: str, *, provider: str | None = None) -> bool:
        """Check presence and optional provider compatibility, as in resolve()."""
        configured = self._profiles.get(profile_name)
        return configured is not None and (
            provider is None or configured.get("provider", provider) == provider
        )

    def resolve(
        self,
        profile_name: str,
        *,
        provider: str,
        auth_strategy: str | None = None,
    ) -> Mapping[str, str]:
        del auth_strategy
        try:
            configured = self._profiles[profile_name]
        except KeyError as error:
            raise StorageConfigurationError(
                f"unknown credential profile {profile_name!r} for provider {provider!r}"
            ) from error
        configured_provider = configured.get("provider")
        if configured_provider is not None and configured_provider != provider:
            raise StorageConfigurationError(
                f"credential profile {profile_name!r} is for provider "
                f"{configured_provider!r}, not {provider!r}"
            )
        return MappingProxyType(
            {name: value for name, value in configured.items() if name != "provider"}
        )


def _parse_profiles(raw: object) -> Mapping[str, Mapping[str, str]]:
    if not isinstance(raw, Mapping):
        raise StorageConfigurationError("credential TOML document must be a mapping")
    unknown_top_level = sorted(str(key) for key in raw if key != "profiles")
    if unknown_top_level:
        raise StorageConfigurationError(
            "credential TOML has unknown top-level fields: " + ", ".join(unknown_top_level)
        )
    profiles_raw = raw.get("profiles")
    if not isinstance(profiles_raw, Mapping) or not profiles_raw:
        raise StorageConfigurationError("credential TOML requires a non-empty profiles table")
    profiles: dict[str, Mapping[str, str]] = {}
    for name, profile_raw in profiles_raw.items():
        if not isinstance(name, str) or not name:
            raise StorageConfigurationError("credential profile names must be non-empty strings")
        if not isinstance(profile_raw, Mapping):
            raise StorageConfigurationError(f"credential profile {name!r} must be a table")
        if "endpoint" in profile_raw:
            raise StorageConfigurationError(
                f"credential profile {name!r} has unknown fields: endpoint"
            )
        normalized: dict[str, str] = {}
        for field, value in profile_raw.items():
            if not isinstance(field, str) or not isinstance(value, str):
                raise StorageConfigurationError(
                    f"credential profile {name!r} values must be strings"
                )
            if field == "security_token" and not value.strip():
                continue
            if not value.strip():
                raise StorageConfigurationError(
                    f"credential profile {name!r} values must be non-empty strings"
                )
            normalized[field] = value
        profiles[name] = MappingProxyType(normalized)
    return MappingProxyType(profiles)


class EnvironmentCredentialResolver:
    """Resolve named credentials from Worker-local environment variables."""

    def __init__(self, environment: Mapping[str, str] | None = None) -> None:
        self._environment = dict(os.environ if environment is None else environment)

    def resolve(
        self,
        profile_name: str,
        *,
        provider: str,
        auth_strategy: str | None = None,
    ) -> Mapping[str, str]:
        del auth_strategy
        prefix = _credential_environment_prefix(profile_name)
        configured_provider = self._environment.get(f"{prefix}_PROVIDER")
        if configured_provider is not None and configured_provider != provider:
            raise StorageConfigurationError(
                f"credential profile {profile_name!r} is for provider "
                f"{configured_provider!r}, not {provider!r}"
            )
        field_prefix = f"{prefix}_FIELD_"
        values = {
            name[len(field_prefix) :].lower(): value
            for name, value in self._environment.items()
            if name.startswith(field_prefix) and value
        }
        for field in ("access_key_id", "access_key_secret", "security_token"):
            if value := self._environment.get(f"{prefix}_{field.upper()}"):
                values[field] = value
        if not values and provider == "aliyun_oss":
            aliases = {
                "access_key_id": "ALIBABA_CLOUD_ACCESS_KEY_ID",
                "access_key_secret": "ALIBABA_CLOUD_ACCESS_KEY_SECRET",
                "security_token": "ALIBABA_CLOUD_SECURITY_TOKEN",
            }
            values = {
                field: value
                for field, name in aliases.items()
                if (value := self._environment.get(name))
            }
        if not values:
            raise StorageConfigurationError(
                f"Worker environment has no credential profile {profile_name!r} "
                f"for provider {provider!r}"
            )
        return MappingProxyType(values)


class NodeCredentialResolver:
    """Resolve credentials from node-local env or a node-local secret mount."""

    def __init__(self, environment: Mapping[str, str] | None = None) -> None:
        self._environment = dict(os.environ if environment is None else environment)
        self._environment_resolver = EnvironmentCredentialResolver(self._environment)
        self._file_resolver: TomlCredentialResolver | None = None

    def resolve(
        self,
        profile_name: str,
        *,
        provider: str,
        auth_strategy: str | None = None,
    ) -> Mapping[str, str]:
        try:
            return self._environment_resolver.resolve(
                profile_name,
                provider=provider,
                auth_strategy=auth_strategy,
            )
        except StorageConfigurationError as environment_error:
            path = self._environment.get("ROBOFLYWHEEL_CREDENTIALS_FILE")
            if path is None or not path.strip():
                raise environment_error
            if self._file_resolver is None:
                self._file_resolver = TomlCredentialResolver(path)
            return self._file_resolver.resolve(
                profile_name,
                provider=provider,
                auth_strategy=auth_strategy,
            )


def _credential_environment_prefix(profile_name: str) -> str:
    if not isinstance(profile_name, str) or not profile_name.strip():
        raise StorageConfigurationError("credential profile name must be non-empty")
    normalized = "".join(
        character.upper() if character.isalnum() else "_" for character in profile_name
    ).strip("_")
    if not normalized:
        raise StorageConfigurationError(
            "credential profile name has no environment-safe characters"
        )
    return f"ROBOFLYWHEEL_CREDENTIAL_{normalized}"
