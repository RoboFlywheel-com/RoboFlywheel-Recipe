from types import SimpleNamespace

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.govern.vector.service_transport import VectorTransportBinding, load_vector_transport


@pytest.mark.parametrize("version,width", [("2", 4), ("3", 4), ("3", None)])
def test_loader_accepts_legacy_and_automatic_read_contract(monkeypatch, version, width):
    profile, provider = _installed(monkeypatch, version, (width, 16))
    assert load_vector_transport(profile) is provider


@pytest.mark.parametrize(
    "version,partitioning",
    [
        ("1", (1, 16)),
        ("4", (None, 16)),
        ("2", (None, 16)),
        ("3", (True, 16)),
        ("3", (0, 16)),
        ("3", ("auto", 16)),
        ("3", (None, False)),
        ("3", (None, 0)),
        ("3", None),
        ("3", (1,)),
        ("3", (1, 16, 32)),
    ],
)
def test_loader_rejects_incompatible_or_invalid_read_contract(monkeypatch, version, partitioning):
    profile, _ = _installed(monkeypatch, version, partitioning)
    with pytest.raises(ConfigurationError):
        load_vector_transport(profile)


def _installed(monkeypatch, version, partitioning):
    provider = SimpleNamespace(
        read_contract_version=version,
        validate=lambda profile: None,
        supports_metadata_updates=lambda profile: False,
        query_partitioning=lambda profile: partitioning,
        validate_filter=lambda profile, expression: None,
        open=lambda profile: None,
    )
    entry = SimpleNamespace(
        dist=SimpleNamespace(metadata={"Name": "example-transport"}, version="1.0"),
        load=lambda: provider,
    )
    monkeypatch.setattr("recipe.govern.vector.service_transport.entry_points", lambda **kw: [entry])
    return SimpleNamespace(
        transport=VectorTransportBinding("example", "example-transport", "1.0")
    ), provider
