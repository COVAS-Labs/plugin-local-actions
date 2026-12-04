"""Regression coverage for native character reply generation budgets."""

from pathlib import Path
from unittest.mock import Mock, call

import numpy as np
import pytest


@pytest.fixture
def bridge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from router_runtime.native import NativeBridge

    bridge = NativeBridge.__new__(NativeBridge)
    bridge.ctx = object()
    bridge.has_adapter = True
    bridge.n_ctx = 512
    bridge.position = 0
    bridge.tokens = Mock(return_value=np.array([1, 2, 3], dtype=np.int32))
    bridge.piece = Mock(return_value=b"x")
    bridge.lib = Mock()
    bridge.lib.router_decode.return_value = 0
    bridge.lib.router_use_adapter.return_value = True
    bridge.lib.router_eog.side_effect = lambda ctx, token: token == 0
    return bridge


def test_feedback_finishes_within_expanded_default_budget(bridge):
    bridge.lib.router_greedy.side_effect = [4] * 255 + [0]

    assert bridge.feedback("Tool result") == "x" * 255
    assert bridge.position == 0
    assert bridge.lib.router_use_adapter.call_args_list == [
        call(bridge.ctx, False), call(bridge.ctx, True),
    ]


def test_feedback_stops_at_remaining_context(bridge):
    remaining = 80
    bridge.n_ctx = len(bridge.tokens.return_value) + remaining
    bridge.lib.router_greedy.side_effect = [4] * remaining + [0]

    with pytest.raises(RuntimeError, match="Tool reply exhausted its token budget"):
        bridge.feedback("Tool result")

    assert bridge.lib.router_greedy.call_count == remaining
    assert bridge.position == 0
    assert bridge.lib.router_use_adapter.call_args_list == [
        call(bridge.ctx, False), call(bridge.ctx, True),
    ]
