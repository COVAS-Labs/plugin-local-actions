"""Regression coverage for native character reply sampling and budgets."""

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
    bridge.has_feedback_sampler = True
    bridge.n_ctx = 512
    bridge.position = 0
    bridge.tokens = Mock(return_value=np.array([1, 2, 3], dtype=np.int32))
    bridge.piece = Mock(return_value=b"x")
    bridge.lib = Mock()
    bridge.lib.router_decode.return_value = 0
    bridge.lib.router_use_adapter.return_value = True
    bridge.lib.router_feedback_sampler_open.return_value = object()
    bridge.lib.router_eog.side_effect = lambda ctx, token: token == 0
    return bridge


def test_feedback_finishes_within_expanded_default_budget(bridge):
    bridge.lib.router_feedback_sample.side_effect = [4] * 255 + [0]

    assert bridge.feedback("Tool result") == "x" * 255
    assert bridge.position == 0
    sampler = bridge.lib.router_feedback_sampler_open.return_value
    bridge.lib.router_feedback_sampler_open.assert_called_once_with(40, 0.7)
    assert bridge.lib.router_feedback_sample.call_args_list == [call(bridge.ctx, sampler)] * 256
    bridge.lib.router_feedback_sampler_close.assert_called_once_with(sampler)
    assert bridge.lib.router_use_adapter.call_args_list == [
        call(bridge.ctx, False), call(bridge.ctx, True),
    ]


def test_feedback_stops_at_remaining_context(bridge):
    remaining = 80
    bridge.n_ctx = len(bridge.tokens.return_value) + remaining
    bridge.lib.router_feedback_sample.side_effect = [4] * remaining + [0]

    with pytest.raises(RuntimeError, match="Tool reply exhausted its token budget"):
        bridge.feedback("Tool result")

    assert bridge.lib.router_feedback_sample.call_count == remaining
    bridge.lib.router_feedback_sampler_close.assert_called_once_with(
        bridge.lib.router_feedback_sampler_open.return_value
    )
    assert bridge.position == 0
    assert bridge.lib.router_use_adapter.call_args_list == [
        call(bridge.ctx, False), call(bridge.ctx, True),
    ]


def test_feedback_opens_a_new_sampler_for_each_reply(bridge):
    first, second = object(), object()
    bridge.lib.router_feedback_sampler_open.side_effect = [first, second]
    bridge.lib.router_feedback_sample.return_value = 0

    assert bridge.feedback("First tool result") == ""
    assert bridge.feedback("Second tool result") == ""

    assert bridge.lib.router_feedback_sample.call_args_list == [
        call(bridge.ctx, first), call(bridge.ctx, second),
    ]
    assert bridge.lib.router_feedback_sampler_close.call_args_list == [call(first), call(second)]


def test_feedback_releases_sampler_and_restores_adapter_after_decode_failure(bridge):
    bridge.lib.router_decode.return_value = -1

    with pytest.raises(RuntimeError, match="llama_decode failed"):
        bridge.feedback("Tool result")

    bridge.lib.router_feedback_sample.assert_not_called()
    bridge.lib.router_feedback_sampler_close.assert_called_once_with(
        bridge.lib.router_feedback_sampler_open.return_value
    )
    assert bridge.position == 0
    assert bridge.lib.router_use_adapter.call_args_list == [
        call(bridge.ctx, False), call(bridge.ctx, True),
    ]


def test_feedback_with_old_bridge_fails_before_switching_adapters(bridge, monkeypatch):
    from router_runtime import native

    lib = bridge.lib
    lib.router_open.return_value = bridge.ctx
    lib.router_load_adapter.return_value = True
    del lib.router_feedback_sampler_open
    monkeypatch.setattr(native, "_library", lambda _: lib)

    with native.NativeBridge("model.gguf", ".", adapter_path="adapter.gguf") as old_bridge:
        assert not old_bridge.has_feedback_sampler
        lib.router_load_adapter.assert_called_once()
        with pytest.raises(RuntimeError, match="requires an updated native bridge"):
            old_bridge.feedback("Tool result")

    lib.router_use_adapter.assert_not_called()


def test_feedback_releases_sampler_even_when_adapter_restore_fails(bridge):
    bridge.lib.router_feedback_sample.return_value = 0
    bridge.lib.router_use_adapter.side_effect = [True, False]

    with pytest.raises(RuntimeError, match="Could not restore the routing adapter"):
        bridge.feedback("Tool result")

    bridge.lib.router_feedback_sampler_close.assert_called_once_with(
        bridge.lib.router_feedback_sampler_open.return_value
    )
    assert bridge.ctx is None
