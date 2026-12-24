from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
import yaml
from tests.deployment_fixtures import deployment_document

from recipe.common.core.errors import ConfigurationError
from recipe.configuration_source import read_configuration_bytes
from recipe.deployment import load_deployment_profile
from recipe.loader import load_recipe


@pytest.fixture
def documents():
    payloads = {}
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            body, kind, status = payloads.get(
                self.path.split("?")[0], (b"missing", "text/plain", 404)
            )
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", payloads, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_url_loaders_resolve_paths_from_cwd_without_oss_credentials(
    tmp_path, monkeypatch, documents
):
    base, payloads, requests = documents
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROBOFLYWHEEL_CREDENTIALS_FILE", "/does/not/exist")
    document = {
        "recipe": {"name": "url", "schema_version": "1.0"},
        "govern": {
            "a": {
                "reader": {"type": "lerobot", "paths": ["dataset"]},
                "pipeline": [],
                "writer": {"type": "governance_sidecar"},
            }
        },
    }
    payloads["/recipe"] = yaml.safe_dump(document).encode(), "application/yaml", 200
    deployment = deployment_document(tmp_path / "work", source=tmp_path.as_uri())
    payloads["/deployment"] = yaml.safe_dump(deployment).encode(), "text/plain", 200
    loaded = load_recipe(base + "/recipe?signature=private-query")
    assert loaded.govern[0][1].reader_paths == (str(tmp_path / "dataset"),)
    profile = load_deployment_profile(base + "/deployment")
    assert profile.runtime.run_root == tmp_path / "work"
    assert requests == [("/recipe?signature=private-query", None), ("/deployment", None)]


@pytest.mark.parametrize(
    "body,kind,status,match",
    [
        (b"<html>preview</html>", "text/html", 200, "raw YAML"),
        (b"missing", "text/plain", 404, "HTTPError"),
    ],
)
def test_invalid_url_fails_without_printing_signature(documents, body, kind, status, match):
    base, payloads, _ = documents
    payloads["/recipe"] = body, kind, status
    with pytest.raises(ConfigurationError, match=match) as raised:
        read_configuration_bytes(base + "/recipe?signature=private-query")
    assert "private-query" not in str(raised.value)


@pytest.mark.parametrize(
    "location", ["oss://bucket/config", "ftp://example/config", "http://u:p@example/config"]
)
def test_core_url_reader_rejects_non_http_or_embedded_credentials(location):
    with pytest.raises(ConfigurationError, match="HTTP/HTTPS"):
        read_configuration_bytes(location)


@pytest.mark.parametrize("loader", [load_recipe, load_deployment_profile])
def test_invalid_signed_yaml_does_not_expose_query(documents, loader):
    base, payloads, _ = documents
    payloads["/broken"] = b"invalid: [unclosed\n", "application/yaml", 200
    with pytest.raises(ConfigurationError) as raised:
        loader(base + "/broken?signature=private-query")
    assert "private-query" not in str(raised.value)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_configuration_timeout_is_validated_before_io(timeout):
    with pytest.raises(ConfigurationError, match="finite and positive"):
        read_configuration_bytes("/not-present", timeout=timeout)
