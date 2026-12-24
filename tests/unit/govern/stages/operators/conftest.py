from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture
def stub_mano_model(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")

    class MANO:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def eval(self) -> MANO:
            return self

    def run_mano(model: Any, trans: Any, *args: Any) -> Any:
        joints = torch.zeros((*trans.shape[:2], 21, 3))
        joints[..., 2] = 1
        return {"joints": joints}

    monkeypatch.setitem(sys.modules, "body_model", SimpleNamespace(MANO=MANO, run_mano=run_mano))
