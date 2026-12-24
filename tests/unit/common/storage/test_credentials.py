from __future__ import annotations

from pathlib import Path

import pytest

from recipe.common.storage import (
    EnvironmentCredentialResolver,
    NodeCredentialResolver,
    StorageConfigurationError,
    TomlCredentialResolver,
)


def _write_credentials(path: Path, content: str, *, mode: int = 0o600) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(mode)
    return path


def test_toml_credential_resolver_loads_named_profile_without_exposing_provider(
    tmp_path: Path,
) -> None:
    path = _write_credentials(
        tmp_path / "credentials.toml",
        "[profiles.oss-e2e]\n"
        'provider = "aliyun_oss"\n'
        'access_key_id = "test-id"\n'
        'access_key_secret = "test-secret"\n'
        'security_token = ""\n',
    )

    resolved = TomlCredentialResolver(path).resolve("oss-e2e", provider="aliyun_oss")

    assert dict(resolved) == {
        "access_key_id": "test-id",
        "access_key_secret": "test-secret",
    }
    resolver = TomlCredentialResolver(path)
    assert resolver.has_profile("oss-e2e")
    assert not resolver.has_profile("absent")
    assert resolver.has_profile("oss-e2e", provider="aliyun_oss")
    assert not resolver.has_profile("oss-e2e", provider="opensearch")


def test_toml_credential_resolver_rejects_permissions_broader_than_0600(
    tmp_path: Path,
) -> None:
    path = _write_credentials(
        tmp_path / "credentials.toml",
        '[profiles.oss-e2e]\naccess_key_id = "test-id"\naccess_key_secret = "test-secret"\n',
        mode=0o640,
    )

    with pytest.raises(StorageConfigurationError, match="permissions must not exceed 0600"):
        TomlCredentialResolver(path)


def test_toml_credential_resolver_rejects_provider_mismatch_without_secret_values(
    tmp_path: Path,
) -> None:
    secret = "must-not-appear-in-errors"
    path = _write_credentials(
        tmp_path / "credentials.toml",
        "[profiles.oss-e2e]\n"
        'provider = "other_provider"\n'
        'access_key_id = "test-id"\n'
        f'access_key_secret = "{secret}"\n',
    )
    resolver = TomlCredentialResolver(path)

    with pytest.raises(StorageConfigurationError) as captured:
        resolver.resolve("oss-e2e", provider="aliyun_oss")

    assert secret not in str(captured.value)


def test_toml_credential_resolver_rejects_unknown_fields(tmp_path: Path) -> None:
    path = _write_credentials(
        tmp_path / "credentials.toml",
        "[profiles.oss-e2e]\n"
        'access_key_id = "test-id"\n'
        'access_key_secret = "test-secret"\n'
        'endpoint = "must-live-in-deployment"\n',
    )

    with pytest.raises(StorageConfigurationError, match="unknown fields: endpoint"):
        TomlCredentialResolver(path)


def test_common_resolvers_preserve_provider_declared_string_fields(tmp_path: Path) -> None:
    path = _write_credentials(
        tmp_path / "credentials.toml",
        "[profiles.second]\n"
        'provider = "second_object"\n'
        'client_id = "client"\n'
        'client_secret = "secret"\n',
    )

    assert dict(TomlCredentialResolver(path).resolve("second", provider="second_object")) == {
        "client_id": "client",
        "client_secret": "secret",
    }
    environment = EnvironmentCredentialResolver(
        {
            "ROBOFLYWHEEL_CREDENTIAL_SECOND_PROVIDER": "second_object",
            "ROBOFLYWHEEL_CREDENTIAL_SECOND_FIELD_CLIENT_ID": "client",
            "ROBOFLYWHEEL_CREDENTIAL_SECOND_FIELD_CLIENT_SECRET": "secret",
        }
    )
    assert dict(environment.resolve("second", provider="second_object")) == {
        "client_id": "client",
        "client_secret": "secret",
    }


def test_environment_resolver_uses_profile_scoped_worker_variables() -> None:
    resolver = EnvironmentCredentialResolver(
        {
            "ROBOFLYWHEEL_CREDENTIAL_OSS_E2E_PROVIDER": "aliyun_oss",
            "ROBOFLYWHEEL_CREDENTIAL_OSS_E2E_ACCESS_KEY_ID": "key-id",
            "ROBOFLYWHEEL_CREDENTIAL_OSS_E2E_ACCESS_KEY_SECRET": "key-secret",
        }
    )

    assert dict(resolver.resolve("oss-e2e", provider="aliyun_oss")) == {
        "access_key_id": "key-id",
        "access_key_secret": "key-secret",
    }


def test_node_resolver_loads_a_worker_local_secret_mount(tmp_path: Path) -> None:
    path = tmp_path / "credentials.toml"
    path.write_text(
        '[profiles.worker]\nprovider = "aliyun_oss"\n'
        'access_key_id = "node-id"\naccess_key_secret = "node-secret"\n',
        encoding="utf-8",
    )
    path.chmod(0o600)

    resolved = NodeCredentialResolver({"ROBOFLYWHEEL_CREDENTIALS_FILE": str(path)}).resolve(
        "worker", provider="aliyun_oss"
    )

    assert resolved["access_key_id"] == "node-id"
    assert resolved["access_key_secret"] == "node-secret"
