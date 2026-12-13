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
    bridge.has_response_adapter = True
    bridge.n_ctx = 512
    bridge.position = 0
    bridge.tokens = Mock(return_value=np.array([1, 2, 3], dtype=np.int32))
    bridge.piece = Mock(return_value=b"x")
    bridge.lib = Mock()
    bridge.lib.router_decode.return_value = 0
    bridge.lib.router_use_adapter.return_value = True
    bridge.lib.router_use_response_adapter.return_value = True
    bridge.lib.router_feedback_sampler_open.return_value = object()
    bridge.lib.router_eog.side_effect = lambda ctx, token: token == 0
    return bridge


def test_feedback_finishes_within_expanded_default_budget(bridge):
    bridge.lib.router_feedback_sample.side_effect = [4] * 255 + [0]

    assert bridge.feedback("Tool result") == "x" * 255
    assert bridge.position == 0
    sampler = bridge.lib.router_feedback_sampler_open.return_value
    bridge.lib.router_feedback_sampler_open.assert_called_once_with(bridge.ctx, 40, 0.9, 0.06, 0.5, 1.08, 64, 0)
    assert bridge.lib.router_feedback_sample.call_args_list == [call(bridge.ctx, sampler)] * 256
    bridge.lib.router_feedback_sampler_close.assert_called_once_with(sampler)
    bridge.lib.router_use_response_adapter.assert_called_once_with(bridge.ctx)
    bridge.lib.router_use_adapter.assert_called_once_with(bridge.ctx, True)


def test_response_adapter_is_active_for_prefill_and_each_decode(bridge):
    bridge.lib.router_feedback_sample.side_effect = [4, 0]

    assert bridge.feedback("Tool result") == "x"

    adapter_and_decode_calls = {
        "router_use_response_adapter", "router_use_adapter", "router_decode", "router_feedback_sample",
    }
    assert [entry[0] for entry in bridge.lib.mock_calls if entry[0] in adapter_and_decode_calls] == [
        "router_use_response_adapter", "router_decode", "router_feedback_sample",
        "router_decode", "router_feedback_sample", "router_use_adapter",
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
    bridge.lib.router_use_response_adapter.assert_called_once_with(bridge.ctx)
    bridge.lib.router_use_adapter.assert_called_once_with(bridge.ctx, True)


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
    bridge.lib.router_use_response_adapter.assert_called_once_with(bridge.ctx)
    bridge.lib.router_use_adapter.assert_called_once_with(bridge.ctx, True)


def test_feedback_restores_routing_after_activation_failure(bridge):
    bridge.lib.router_use_response_adapter.return_value = False

    with pytest.raises(RuntimeError, match="Could not activate the response adapter"):
        bridge.feedback("Tool result")

    bridge.lib.router_decode.assert_not_called()
    bridge.lib.router_use_adapter.assert_called_once_with(bridge.ctx, True)
    assert bridge.position == 0


def test_all_adapters_load_on_the_same_native_context(bridge, monkeypatch):
    from router_runtime import native

    lib = bridge.lib
    lib.dll_directory = None
    lib.router_open.return_value = bridge.ctx
    lib.router_load_adapter.return_value = True
    lib.router_load_response_adapter.return_value = True
    monkeypatch.setattr(native, "_library", lambda _: lib)

    with native.NativeBridge("model.gguf", ".", adapter_path="router.gguf",
                             response_adapter_path="response.gguf", qa_adapter_path="qa.gguf",
                             event_adapter_path="event.gguf") as configured:
        assert configured.ctx is bridge.ctx
        assert configured.has_adapter and configured.has_response_adapter

    lib.router_open.assert_called_once()
    lib.router_load_adapter.assert_called_once_with(bridge.ctx, str(Path("router.gguf").resolve()).encode())
    lib.router_load_response_adapter.assert_called_once_with(
        bridge.ctx, str(Path("response.gguf").resolve()).encode(),
    )
    lib.router_load_qa_adapter.assert_called_once_with(bridge.ctx, str(Path("qa.gguf").resolve()).encode())
    lib.router_load_event_adapter.assert_called_once_with(bridge.ctx, str(Path("event.gguf").resolve()).encode())
    lib.router_use_response_adapter.assert_not_called()


def test_feedback_with_old_bridge_fails_before_switching_adapters(bridge, monkeypatch):
    from router_runtime import native

    lib = bridge.lib
    lib.dll_directory = None
    lib.router_open.return_value = bridge.ctx
    lib.router_load_adapter.return_value = True
    del lib.router_load_response_adapter
    monkeypatch.setattr(native, "_library", lambda _: lib)

    with pytest.raises(RuntimeError, match="requires an updated native bridge"):
        native.NativeBridge("model.gguf", ".", adapter_path="router.gguf",
                            response_adapter_path="response.gguf", qa_adapter_path="qa.gguf",
                            event_adapter_path="event.gguf")
    lib.router_close.assert_called_once_with(bridge.ctx)

    with native.NativeBridge("model.gguf", ".", adapter_path="router.gguf",
                             qa_adapter_path="qa.gguf", event_adapter_path="event.gguf") as old_bridge:
        assert old_bridge.has_adapter and not old_bridge.has_response_adapter
        with pytest.raises(RuntimeError, match="requires the response adapter"):
            old_bridge.feedback("Tool result")

    lib.router_use_adapter.assert_not_called()
    lib.router_use_response_adapter.assert_not_called()


def test_feedback_releases_sampler_even_when_adapter_restore_fails(bridge):
    bridge.lib.router_feedback_sample.return_value = 0
    bridge.lib.router_use_adapter.return_value = False

    with pytest.raises(RuntimeError, match="Could not restore the routing adapter"):
        bridge.feedback("Tool result")

    bridge.lib.router_feedback_sampler_close.assert_called_once_with(
        bridge.lib.router_feedback_sampler_open.return_value
    )
    assert bridge.ctx is None


def test_complete_detaches_adapter_and_restores_routing_adapter(bridge):
    bridge.lib.router_feedback_sample.side_effect = [4, 5, 0]

    text, prompt_tokens, output_tokens = bridge.complete("Compressed prompt")

    assert (text, prompt_tokens, output_tokens) == ("xx", 3, 2)
    assert bridge.position == 0
    adapter_calls = [
        entry for entry in bridge.lib.mock_calls
        if entry[0] in {"router_use_adapter", "router_use_response_adapter", "router_decode"}
    ]
    assert adapter_calls[0] == call.router_use_adapter(bridge.ctx, False)
    assert adapter_calls[-1] == call.router_use_adapter(bridge.ctx, True)
    bridge.lib.router_use_response_adapter.assert_not_called()
