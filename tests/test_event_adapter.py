"""Offline coverage for the packaged event reaction LoRA."""

from threading import Lock
from unittest.mock import Mock, call

import pytest

from test_native_feedback import bridge
from test_v5_integration import engine, entrypoint, write_model_freeze


MESSAGES = [{"role": "user", "content": "[IMPORTANT Game Event, LowFuel] Fuel is low."}]


def test_event_completion_uses_event_adapter(engine, monkeypatch, tmp_path):
    native = Mock(n_ctx=4096)
    native.tokens.return_value = [1, 2, 3]
    native.event.return_value = ("<think>reasoning</think>Fuel is low.<|im_end|>", 3, 4)
    bridge_factory = Mock(return_value=native)
    monkeypatch.setattr(engine, "NativeBridge", bridge_factory)
    monkeypatch.setattr(engine, "load_encoder", Mock())
    lookup = tmp_path / "lookup.json"
    lookup.write_text("[]", encoding="utf-8")
    freeze = tmp_path / "freeze.json"
    write_model_freeze(engine, tmp_path, freeze)

    router = engine.ActionRouter(tmp_path / engine.MODEL_FILE, lookup, freeze_path=freeze, device="cpu")
    try:
        assert bridge_factory.call_args.kwargs["event_adapter_path"] == tmp_path / engine.EVENT_ADAPTER_FILE
        assert router.complete_event(MESSAGES) == ("Fuel is low.", 3, 4)
        prompt = native.tokens.call_args.args[0]
        assert "Fuel is low." in prompt
        native.event.assert_called_once_with(prompt, limit=192, temperature=0.5)
        native.complete.assert_not_called()
    finally:
        router.close()


def test_event_prompt_is_fitted_and_uses_requested_sampling_options(engine):
    router = engine.ActionRouter.__new__(engine.ActionRouter)
    router._lock = Lock()
    router.native = Mock(n_ctx=256)
    router.native.tokens.side_effect = [[1] * 400, [1] * 40]
    router.native.event.return_value = ("Fuel is low.", 40, 4)

    assert router.complete_event(MESSAGES, limit=64, temperature=0.2) == ("Fuel is low.", 40, 4)
    assert router.native.tokens.call_count == 2
    fitted_prompt = router.native.tokens.call_args.args[0]
    router.native.event.assert_called_once_with(fitted_prompt, limit=64, temperature=0.2)


def test_model_discovery_hides_event_adapter(entrypoint, tmp_path):
    (tmp_path / entrypoint.MODEL_FILE).touch()
    (tmp_path / entrypoint.EVENT_ADAPTER_FILE).touch()
    assert entrypoint._discover_model_files(tmp_path) == [entrypoint.MODEL_FILE]


@pytest.mark.parametrize("other_slot", ["adapter_path", "response_adapter_path", "qa_adapter_path"])
def test_native_event_adapter_requires_a_separate_file(tmp_path, other_slot):
    from router_runtime.native import NativeBridge

    routing = tmp_path / "router.gguf"
    adapter = routing if other_slot == "adapter_path" else tmp_path / "other.gguf"
    paths = {
        "adapter_path": routing, "response_adapter_path": tmp_path / "response.gguf",
        "qa_adapter_path": tmp_path / "qa.gguf", other_slot: adapter,
    }
    alias = tmp_path / "event.gguf"
    alias.symlink_to(adapter)
    with pytest.raises(ValueError, match="event adapters must be separate files"):
        NativeBridge("model.gguf", tmp_path, **paths, event_adapter_path=alias)


@pytest.mark.parametrize("decode_status", [0, -1], ids=["success", "decode-failure"])
def test_native_event_generation_restores_routing(bridge, monkeypatch, tmp_path, decode_status):
    from router_runtime import native

    lib = bridge.lib
    lib.dll_directory = None
    lib.router_open.return_value = bridge.ctx
    lib.router_decode.return_value = decode_status
    lib.router_feedback_sample.side_effect = [4, 0]
    monkeypatch.setattr(native, "_library", lambda _: lib)
    adapter = tmp_path / "event.gguf"
    with native.NativeBridge("model.gguf", tmp_path, adapter_path=tmp_path / "router.gguf",
                             response_adapter_path=tmp_path / "response.gguf",
                             qa_adapter_path=tmp_path / "qa.gguf", event_adapter_path=adapter) as configured:
        assert configured.ctx is bridge.ctx
        lib.router_load_event_adapter.assert_called_once_with(bridge.ctx, str(adapter).encode())
        lib.router_use_event_adapter.assert_not_called()
        configured.tokens = bridge.tokens
        configured.piece = bridge.piece
        if decode_status:
            with pytest.raises(RuntimeError, match="llama_decode failed"):
                configured.event("Event prompt")
        else:
            assert configured.event("Event prompt") == ("x", 3, 1)
        assert configured.position == 0

    sampler = lib.router_feedback_sampler_open.return_value
    steps = {"router_use_event_adapter", "router_feedback_sampler_close", "router_use_adapter"}
    assert [entry for entry in lib.mock_calls if entry[0] in steps] == [
        call.router_use_event_adapter(bridge.ctx),
        call.router_feedback_sampler_close(sampler),
        call.router_use_adapter(bridge.ctx, True),
    ]
