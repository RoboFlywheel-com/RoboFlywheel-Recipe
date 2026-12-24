from __future__ import annotations

import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import pytest
from PIL import Image

from recipe.govern.stages.datasets.semantic_parsing import OpenAIChatClient
from recipe.govern.stages.operators import video_embedding


@pytest.mark.parametrize("dimension", [None, 512, 1024, 2560])
def test_dashscope_embedding_client_sends_private_frames_as_images(
    monkeypatch: pytest.MonkeyPatch,
    dimension: int | None,
) -> None:
    monkeypatch.setenv("TEST_EMBEDDING_KEY", "test-secret")
    requests: list[Any] = []
    expected_dimension = 512 if dimension is None else dimension
    first = [1.0, 0.0] + [0.0] * (expected_dimension - 2)
    second = [0.0, 1.0] + [0.0] * (expected_dimension - 2)

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "output": {
                        "embeddings": [
                            {"index": 1, "type": "vl", "embedding": second},
                            {"index": 0, "type": "vl", "embedding": first},
                        ]
                    },
                    "request_id": "local-test",
                    "usage": {"total_tokens": 2},
                }
            ).encode()

    def opener(request: Any, **_: object) -> Response:
        requests.append(request)
        return Response()

    client = video_embedding.DashScopeEmbeddingClient(
        model_id="qwen3-vl-embedding",
        base_url="https://dashscope.aliyuncs.com/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding",
        api_key_env="TEST_EMBEDDING_KEY",
        image_size=224,
        dimension=dimension,
        _opener=opener,
    )

    landscape = np.zeros((12, 16, 3), dtype=np.uint8)
    landscape[:, :2, 0] = 255
    landscape[:, -2:, 2] = 255
    vectors = client([landscape, landscape.transpose(1, 0, 2)])

    assert vectors == [first, second]
    assert len(requests) == 1
    assert requests[0].get_header("Authorization") == "Bearer test-secret"
    payload = json.loads(requests[0].data)
    assert payload["model"] == "qwen3-vl-embedding"
    assert payload["parameters"] == {"dimension": expected_dimension}
    assert len(payload["input"]["contents"]) == 2
    assert all(set(item) == {"image"} for item in payload["input"]["contents"])
    first_image, second_image = [
        base64.b64decode(item["image"].split(",", 1)[1]) for item in payload["input"]["contents"]
    ]
    with Image.open(BytesIO(first_image)) as image:
        assert image.format == "JPEG" and image.size == (299, 224)
        pixels = np.asarray(image)
        assert pixels[112, 0, 0] > 220 and pixels[112, -1, 2] > 220
    with Image.open(BytesIO(second_image)) as image:
        assert image.format == "JPEG" and image.size == (224, 299)
        pixels = np.asarray(image)
        assert pixels[0, 112, 0] > 220 and pixels[-1, 112, 2] > 220


def test_external_model_clients_use_real_http_and_secret_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = tmp_path / "api-key"
    secret.write_text("local-test-token\n", encoding="utf-8")
    monkeypatch.delenv("TEST_MODEL_KEY", raising=False)
    monkeypatch.setenv("TEST_MODEL_KEY_FILE", str(secret))
    received: list[tuple[str, str | None, dict[str, Any]]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            payload = json.loads(self.rfile.read(length))
            received.append((self.path, self.headers.get("Authorization"), payload))
            body = (
                {"choices": [{"message": {"content": "{}"}}]}
                if self.path == "/v1/chat/completions"
                else {"output": {"embeddings": [{"index": 0, "type": "vl", "embedding": [1, 0]}]}}
            )
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        chat = OpenAIChatClient(base_url=f"{url}/v1", api_key_env="TEST_MODEL_KEY")
        assert (
            chat.call(
                [{"role": "user", "content": "test"}],
                model="user-selected-chat",
                temperature=0.0,
                max_completion_tokens=8,
                enable_thinking=False,
            )
            == "{}"
        )
        embedding = video_embedding.DashScopeEmbeddingClient(
            model_id="user-selected-embedding",
            base_url=f"{url}/embedding",
            api_key_env="TEST_MODEL_KEY",
            image_size=32,
        )
        assert embedding([np.zeros((16, 16, 3), dtype=np.uint8)]) == [[1.0, 0.0]]
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    assert [path for path, _, _ in received] == ["/v1/chat/completions", "/embedding"]
    assert all(header == "Bearer local-test-token" for _, header, _ in received)
    assert received[0][2]["model"] == "user-selected-chat"
    assert received[1][2]["model"] == "user-selected-embedding"
    assert "parameters" not in received[1][2]


def test_embedding_client_rejects_wrong_requested_dimension_without_retry(monkeypatch):
    monkeypatch.setenv("TEST_MODEL_KEY", "local-test-token")
    calls, sleeps = [], []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return b'{"output":{"embeddings":[{"index":0,"type":"vl","embedding":[1,0]}]}}'

    def opener(request, **_):
        calls.append(request)
        return Response()

    client = video_embedding.DashScopeEmbeddingClient(
        model_id="qwen3-vl-embedding",
        base_url="https://embedding.example/api",
        api_key_env="TEST_MODEL_KEY",
        image_size=32,
        _opener=opener,
        _sleep=sleeps.append,
    )
    with pytest.raises(RuntimeError, match="different dimension"):
        client([np.zeros((16, 16, 3), dtype=np.uint8)])
    assert len(calls) == 1 and sleeps == []


def test_embedding_client_does_not_repeat_completed_invalid_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "local-test-token")
    requests: list[object] = []
    sleeps: list[float] = []

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"output":{"embeddings":[]}}'

    def opener(request: object, **_: object) -> Response:
        requests.append(request)
        return Response()

    client = video_embedding.DashScopeEmbeddingClient(
        model_id="qwen3-vl-embedding",
        base_url="https://embedding.example/api",
        api_key_env="TEST_MODEL_KEY",
        image_size=32,
        _opener=opener,
        _sleep=sleeps.append,
    )
    with pytest.raises(RuntimeError, match="wrong number"):
        client([np.zeros((16, 16, 3), dtype=np.uint8)])
    assert len(requests) == 1
    assert sleeps == []
