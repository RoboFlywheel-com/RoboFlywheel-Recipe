from __future__ import annotations

from unittest.mock import Mock

import pytest

pytest.importorskip("ray")

from recipe.common.core.errors import ConfigurationError
from recipe.govern.pipeline import runtime as runtime_module
from recipe.govern.runner import run_govern_pipeline


@pytest.mark.parametrize("outcome", ["success", "run_error", "wrong_kind"])
def test_runner_closes_runtime_on_every_exit(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    runtime = Mock(spec=runtime_module.Runtime)
    factory = Mock(return_value=runtime)
    monkeypatch.setattr(runtime_module, "Runtime", factory)
    output = object()
    error = RuntimeError("injected runner failure")
    if outcome == "success":
        runtime.run.return_value = Mock(spec=runtime_module.RuntimeResult, output=output)
        assert run_govern_pipeline("recipe.yaml", run_id="runner") is output
    elif outcome == "run_error":
        runtime.run.side_effect = error
        with pytest.raises(RuntimeError) as caught:
            run_govern_pipeline("recipe.yaml", run_id="runner")
        assert caught.value is error
    else:
        runtime.run.return_value = object()
        with pytest.raises(ConfigurationError, match="requires a single-pass Recipe"):
            run_govern_pipeline("recipe.yaml", run_id="runner")
    runtime.run.assert_called_once_with("recipe.yaml", run_id="runner")
    runtime.close.assert_called_once_with()
