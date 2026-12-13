"""Offline coverage for the optional event reaction LoRA."""

import hashlib
import json
from threading import Lock
from unittest.mock import Mock, call

import pytest

from test_native_feedback import bridge
from test_packaging_assets import archive_assets, assert_staged, release, run_script, write
from test_v5_integration import engine, entrypoint


EVENT_WEIGHTS = b"event adapter"
MESSAGES = [{"role": "user", "content": "[IMPORTANT Game Event, LowFuel] Fuel is low."}]


def event_pins(filename):
    return {
        "event_adapter": filename,
        "event_adapter_sha256": hashlib.sha256(EVENT_WEIGHTS).hexdigest(),
    }


def test_packaged_event_adapter_requires_the_pinned_filename_and_digest(engine, tmp_path):
    model = tmp_path / engine.MODEL_FILE
    freeze_path = tmp_path / "freeze.json"
    adapter = tmp_path / engine.EVENT_ADAPTER_FILE
    freeze = event_pins(adapter.name)

    def select(pins):
        return engine._packaged_adapter(model, freeze_path, pins, event=True)

    with pytest.raises(FileNotFoundError, match="Missing packaged event adapter"):
        select(freeze)
    adapter.write_bytes(EVENT_WEIGHTS)
    assert select({}) is None
    assert select(freeze) == adapter
    with pytest.raises(ValueError, match="Unexpected filename"):
        select({**freeze, "event_adapter": "alternate.gguf"})
    with pytest.raises(ValueError, match="Unexpected filename"):
        select({"event_adapter": None})
    with pytest.raises(ValueError, match="Missing SHA-256"):
        select({"event_adapter": adapter.name})
    adapter.write_bytes(b"tampered adapter")
    with pytest.raises(ValueError, match="expected SHA-256"):
        select(freeze)


@pytest.mark.parametrize("with_event", [False, True])
def test_event_completion_selects_the_configured_backend(engine, monkeypatch, tmp_path, with_event):
    native = Mock(has_event_adapter=with_event, n_ctx=4096)
    native.tokens.return_value = [1, 2, 3]
    chosen = native.event if with_event else native.complete
    other = native.complete if with_event else native.event
    chosen.return_value = ("<think>reasoning</think>Fuel is low.<|im_end|>", 3, 4)
    bridge_factory = Mock(return_value=native)
    monkeypatch.setattr(engine, "NativeBridge", bridge_factory)
    monkeypatch.setattr(engine, "load_encoder", Mock())
    lookup = tmp_path / "lookup.json"
    lookup.write_text("[]", encoding="utf-8")
    freeze = tmp_path / "freeze.json"
    adapter = tmp_path / engine.EVENT_ADAPTER_FILE
    adapter.write_bytes(EVENT_WEIGHTS)
    freeze.write_text(json.dumps(event_pins(adapter.name) if with_event else {}), encoding="utf-8")

    router = engine.ActionRouter(tmp_path / engine.MODEL_FILE, lookup, freeze_path=freeze, device="cpu")
    try:
        assert bridge_factory.call_args.kwargs["event_adapter_path"] == (adapter if with_event else None)
        assert router.complete_event(MESSAGES) == ("Fuel is low.", 3, 4)
        prompt = native.tokens.call_args.args[0]
        assert "Fuel is low." in prompt
        chosen.assert_called_once_with(prompt, limit=192, temperature=0.5)
        other.assert_not_called()
    finally:
        router.close()


def test_event_prompt_is_fitted_and_uses_requested_sampling_options(engine):
    router = engine.ActionRouter.__new__(engine.ActionRouter)
    router._lock = Lock()
    router.native = Mock(has_event_adapter=True, n_ctx=256)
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
    paths = {"adapter_path": routing, other_slot: adapter}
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
                             event_adapter_path=adapter) as configured:
        assert configured.has_event_adapter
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


def prepare_package(release, filename, *, pinned):
    plugin, _, assets = release(with_qa=True)
    cache = plugin.parent / ".local/artifacts/qwen35-event-reactions/r1-r16-lr6e5/epoch-2.gguf"
    write(cache, EVENT_WEIGHTS)
    if pinned:
        manifest = plugin / "model/freeze.json"
        freeze = json.loads(manifest.read_text(encoding="utf-8"))
        manifest.write_text(json.dumps({**freeze, **event_pins(filename)}), encoding="utf-8")
        assets[filename] = EVENT_WEIGHTS
    return plugin, cache, assets


@pytest.mark.parametrize("event_source", ["unpinned", "cache", "explicit", "staged"])
def test_staging_and_package_verification_respect_event_pin(engine, release, event_source):
    filename = engine.EVENT_ADAPTER_FILE
    pinned = event_source != "unpinned"
    plugin, cache, assets = prepare_package(release, filename, pinned=pinned)
    args = []
    if event_source == "staged":
        cache.rename(plugin / "model" / filename)
    elif event_source == "explicit":
        explicit = cache.rename(cache.with_name("explicit.gguf"))
        args = ["--event-adapter", explicit]
    elif not pinned:
        args = ["--event-adapter", cache]

    staged = run_script(plugin, "stage_local_assets.py", *args)
    assert staged.returncode == 0, staged.stderr
    assert_staged(plugin, assets)
    archive = archive_assets(plugin, {
        name: (plugin / "model" / name).read_bytes() for name in assets
    })
    verified = run_script(plugin, "verify_package.py", archive)
    assert verified.returncode == 0, verified.stderr
    assert f"all {6 if pinned else 5} packaged GGUFs" in verified.stdout

    if not pinned:
        archive = archive_assets(plugin, {**assets, filename: EVENT_WEIGHTS})
        rejected = run_script(plugin, "verify_package.py", archive)
        assert rejected.returncode == 1
        assert f"model/{filename}" in rejected.stderr
        assert "unexpected GGUF entries" in rejected.stderr


@pytest.mark.parametrize("tampered", [False, True], ids=["missing", "tampered"])
def test_staging_and_package_verification_reject_invalid_event_weights(engine, release, tampered):
    filename = engine.EVENT_ADAPTER_FILE
    plugin, cache, assets = prepare_package(release, filename, pinned=True)
    if tampered:
        assets[filename] = b"wrong weights"
        cache.write_bytes(assets[filename])
    else:
        del assets[filename]
        cache.unlink()

    staged = run_script(plugin, "stage_local_assets.py")
    assert staged.returncode == 1
    assert str(cache) in staged.stderr
    assert ("expected SHA-256" if tampered else "No such file or directory") in staged.stderr
    assert not (plugin / "model" / filename).exists()
    assert not (plugin / "model" / engine.MODEL_FILE).exists()

    verified = run_script(plugin, "verify_package.py", archive_assets(plugin, assets))
    assert verified.returncode == 1
    assert f"model/{filename}" in verified.stderr
    assert ("expected SHA-256" if tampered else "unexpected GGUF entries") in verified.stderr
