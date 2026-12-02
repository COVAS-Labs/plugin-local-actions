"""Entrypoint and host integration tests that need no native assets."""

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[1]
ENTRYPOINT = PLUGIN_DIR / "cn-plugin-action-router.py"
REFUSAL = "im sorry dave i'm afraid i can't do that"
USER = {"role": "user", "content": "Close the map"}
TOOLS = [{
    "type": "function",
    "function": {
        "name": "setMap",
        "parameters": {
            "type": "object",
            "properties": {"open": {"type": "boolean"}},
            "required": ["open"],
        },
    },
}]


def stub_unfinished_runtime(monkeypatch, package: str) -> None:
    if all((PLUGIN_DIR / "router_runtime" / name).is_file() for name in ("engine.py", "native.py")):
        return

    engine = ModuleType(f"{package}.engine")
    native = ModuleType(f"{package}.native")
    vars(engine)["ActionRouter"] = Mock(side_effect=AssertionError("Unexpected router load"))
    vars(native)["list_devices"] = Mock(return_value=[])
    monkeypatch.setitem(sys.modules, engine.__name__, engine)
    monkeypatch.setitem(sys.modules, native.__name__, native)


@pytest.fixture
def entrypoint(monkeypatch):
    stub_unfinished_runtime(monkeypatch, "router_runtime")
    spec = importlib.util.spec_from_file_location("action_router_test_entrypoint", ENTRYPOINT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plugin_manager_loads_and_registers_provider(tmp_path, monkeypatch):
    from lib.Models import LLMModel
    from lib.PluginManager import PluginManager

    plugin_root = tmp_path / "plugins"
    plugin_root.mkdir()
    installed = plugin_root / "plugin-action-router"
    try:
        installed.symlink_to(PLUGIN_DIR, target_is_directory=True)
    except OSError:
        installed.mkdir()
        for name in ("__init__.py", "manifest.json", ENTRYPOINT.name):
            shutil.copy2(PLUGIN_DIR / name, installed / name)
        shutil.copytree(PLUGIN_DIR / "router_runtime", installed / "router_runtime")

    package = "plugin-action-router"
    stub_unfinished_runtime(monkeypatch, f"{package}.router_runtime")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(plugin_root))
    monkeypatch.setattr(PluginManager, "load_default_plugins", lambda self: None)

    manager = PluginManager({})  # type: ignore[arg-type]
    try:
        manager.load_plugins()
        manager.register_settings()

        assert manager.failed_plugins == []
        plugin, = manager.plugin_list.values()
        provider, = manager.plugin_model_providers
        assert provider["kind"] == "llm"
        assert provider["id"] == "action-router"
        assert provider.get("slots") == ["llm"]
        assert UUID(provider["plugin_guid"]).version == 4
        assert isinstance(plugin.create_model("action-router", {}), LLMModel)
        model = manager.create_plugin_model(provider["plugin_guid"], "action-router", "llm")
        assert isinstance(model, LLMModel)
        assert model.provider_name == "action-router"
        assert model.model_name == "qwen3.5-0.8b-action-router"
    finally:
        for name in list(sys.modules):
            if name == package or name.startswith(f"{package}."):
                sys.modules.pop(name)


def test_device_and_model_settings(entrypoint, monkeypatch, tmp_path):
    monkeypatch.setattr(entrypoint, "PLUGIN_DIR", tmp_path)
    probe = Mock(return_value=[("CPU", "Processor", 0), ("Vulkan0", "Radeon", 1)])
    monkeypatch.setattr(entrypoint, "list_devices", probe)
    manifest = entrypoint.PluginManifest((PLUGIN_DIR / "manifest.json").read_text())

    def fields():
        provider = entrypoint.ActionRouterPlugin(manifest).model_providers[0]
        return {field["key"]: field for grid in provider["settings_config"] for field in grid["fields"]}

    assert "model_file" not in fields()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model-q4_k_m.gguf").touch()
    assert "model_file" not in fields()
    (model_dir / "alternate.gguf").touch()
    settings = fields()
    probe.assert_called_with(str(tmp_path / "native"))
    assert [option["value"] for option in settings["device"]["select_options"]] == [
        "auto", "cpu", "vulkan", "Vulkan0",
    ]
    assert settings["device"]["select_options"][-1]["label"] == "Vulkan0: Radeon"
    assert settings["model_file"]["default_value"] == "model-q4_k_m.gguf"
    assert {key: field["default_value"] for key, field in settings.items()} == {
        "model_file": "model-q4_k_m.gguf",
        "device": "auto",
        "vulkan_visible_devices": "",
        "n_gpu_layers": -1,
        "n_threads": max(1, (os.cpu_count() or 4) // 2),
        "n_ctx": 4096,
        "shortlist_limit": 10,
        "k_max": 10,
        "lookup_file": "lookup.json",
        "verbose": False,
    }


@pytest.mark.parametrize(("messages", "expected"), [
    ([USER], "Close the map"),
    ([{"role": "user", "content": "open the map"}, USER], "Close the map"),
    ([USER, {"role": "tool", "content": "Done"}], None),
    ([USER, {"role": "assistant", "content": "Done"}], None),
    ([{"role": "tool", "content": "Done"}, USER], "Close the map"),
    ([{"role": "user", "content": "# heading"}], "# heading"),
    ([{"role": "user", "content": [
        {"type": "text", "text": "  Close "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
        {"type": "text", "text": " the map  "},
    ]}], "Close\nthe map"),
    ([USER, {"role": "user", "content": "   "}], "Close the map"),
])
def test_extract_latest_user_utterance(entrypoint, messages, expected):
    assert entrypoint.extract_latest_user_utterance(messages) == expected


def test_extract_from_covas_prompt(entrypoint):
    events = [
        {"role": "user", "content": content}
        for content in (
            "[Ship logbook, 3312-12-02 02:40] Earlier conversation",
            "# Ship status\nDocked: false",
            "[Game Event, now] Event text",
            "[IMPORTANT Game Event, now] Important event",
            "[External Event, now] External event",
            "[Quest dialog] Close the map",
            "[Quest sound] Quest audio",
        )
    ]
    system = {"role": "system", "content": "Only use current tools"}
    assert entrypoint.extract_latest_user_utterance([system, *events[:2], USER, *events[2:]]) == "Close the map"
    assert entrypoint.extract_latest_user_utterance([system, *events]) is None
    assert entrypoint.extract_latest_user_utterance([USER, {"role": "tool"}, *events]) is None


@pytest.fixture
def model_and_router(entrypoint, monkeypatch, tmp_path):
    router = Mock()
    factory = Mock(return_value=router)
    monkeypatch.setattr(entrypoint, "ActionRouter", factory)
    return entrypoint.ActionRouterLLMModel(tmp_path, {}), router, factory


@pytest.mark.parametrize(("kind", "decision"), [
    ("call", {"name": "setMap", "arguments": {"open": False}}),
    ("fallback", None),
    ("hint", "setMap"),
])
def test_generated_router_outcomes(model_and_router, kind, decision):
    model, router, factory = model_and_router
    router.predict.return_value = SimpleNamespace(
        kind=kind, decision=decision, stage="test", prompt_tokens=42, output_tokens=7, completion="completion",
    )

    factory.assert_not_called()
    text, calls, usage = model.generate([USER], TOOLS)
    factory.assert_called_once()
    router.predict.assert_called_once_with(TOOLS, "Close the map")

    if kind == "call":
        assert text is None and calls is not None
        call, = calls
        assert call.type == "function"
        assert call.function.name == "setMap"
        assert call.function.arguments == '{"open": false}'
        assert usage.output_chars == len("completion")
    else:
        assert (text, calls) == (REFUSAL, None)
        assert usage.output_chars == len(REFUSAL)

    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (42, 7, 49)
    assert usage.provider == "action-router"
    assert usage.model_name == "qwen3.5-0.8b-action-router"
    assert usage.response_ms >= 0
    model.generate([USER], TOOLS)
    factory.assert_called_once()
    model.close()
    model.close()
    router.close.assert_called_once_with()


@pytest.mark.parametrize(("messages", "tools", "choice"), [
    ([USER], None, None),
    ([USER], [], None),
    ([USER], TOOLS, "none"),
    ([USER, {"role": "tool", "content": "Done"}], TOOLS, None),
    ([USER, {"role": "assistant", "content": "Done"}], TOOLS, None),
    ([{"role": "user", "content": "[Quest dialog] Close the map"}], TOOLS, None),
])
def test_fallback_without_loading_router(model_and_router, messages, tools, choice):
    model, router, factory = model_and_router
    text, calls, usage = model.generate(messages, tools, choice)
    assert (text, calls) == (REFUSAL, None)
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (0, 0, 0)
    factory.assert_not_called()
    router.predict.assert_not_called()


@pytest.mark.parametrize(("device", "expected_devices", "absolute"), [
    ("vulkan", "0,1", False),
    ("cpu", None, True),
])
def test_runtime_paths_and_vulkan_environment(entrypoint, monkeypatch, tmp_path, device, expected_devices, absolute):
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "old")
    lookup = tmp_path / "custom.json" if absolute else Path("relative/custom.json")
    model = entrypoint.ActionRouterLLMModel(tmp_path, {
        "device": device,
        "vulkan_visible_devices": " 0,1 ",
        "lookup_file": str(lookup),
        "model_file": "alternate.gguf",
        "shortlist_limit": 0,
    })

    def load(**settings):
        assert os.getenv("GGML_VK_VISIBLE_DEVICES") == expected_devices
        assert settings["model_path"] == tmp_path / "model/alternate.gguf"
        assert settings["head_path"] == tmp_path / "model/head.json"
        assert settings["lookup_path"] == tmp_path / lookup
        assert settings["encoder_dir"] == tmp_path / "model/potion-multi-128m"
        assert settings["freeze_path"] == tmp_path / "model/freeze.json"
        assert settings["native_dir"] == tmp_path / "native"
        assert settings["device"] == device and settings["shortlist_limit"] == 0
        return Mock(predict=Mock(return_value=SimpleNamespace(
            kind="fallback", stage="test", prompt_tokens=0, output_tokens=0,
        )))

    monkeypatch.setattr(entrypoint, "ActionRouter", load)
    assert model.generate([USER], TOOLS)[:2] == (REFUSAL, None)


def test_inference_error_uses_host_error_type(model_and_router):
    from lib.Models import LLMError

    model, router, _ = model_and_router
    error = RuntimeError("native failure")
    router.predict.side_effect = error
    with pytest.raises(LLMError, match="native failure") as failure:
        model.generate([USER], TOOLS)
    assert failure.value.original_error is error
