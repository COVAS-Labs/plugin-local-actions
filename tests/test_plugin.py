"""Plugin and runtime tests, including a smoke test with staged native assets."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[1]
ENTRYPOINT = PLUGIN_DIR / "cn-plugin-action-router.py"
REFUSAL = "I'm afraid I don't know how to do that."
NON_CALL_REFUSAL = "I'm afraid I don't know how to answer that."
USER = {"role": "user", "content": "Close the map"}
TOOL_RESULT = {"role": "tool", "content": "Done"}
GAME_EVENT = {"role": "user", "content": "[Game Event, now] Event text"}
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
        from lib.PluginSettingDefinitions import settings_fields
        provider = entrypoint.ActionRouterPlugin(manifest).model_providers[0]
        return {
            field["key"]: field
            for grid in provider["settings_config"]
            for field in settings_fields(grid["fields"])
        }

    assert "model_file" not in fields()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model-q4_k_m.gguf").touch()
    (model_dir / "granite-embedding-97m-q8_0.gguf").touch()
    (model_dir / "router-adapter.gguf").touch()
    assert "model_file" not in fields()
    (model_dir / "alternate.gguf").touch()
    settings = fields()
    probe.assert_called_with(str(tmp_path / "native"))
    assert [option["value"] for option in settings["device"]["select_options"]] == [
        "auto", "cpu", "vulkan", "Vulkan0",
    ]
    assert settings["device"]["select_options"][-1]["label"] == "Vulkan0: Radeon"
    assert settings["model_file"]["default_value"] == "model-q4_k_m.gguf"
    assert {key: field["default_value"] for key, field in settings.items() if "default_value" in field} == {
        "model_file": "model-q4_k_m.gguf",
        "device": "auto",
        "vulkan_visible_devices": "",
        "n_gpu_layers": -1,
        "n_threads": max(1, (os.cpu_count() or 4) // 2),
        "n_ctx": 4096,
        "shortlist_limit": 10,
        "min_confidence": 0.82,
        "lookup_file": "lookup.json",
        "verbose": False,
        "fallback_llm_enabled": False,
        "fallback_llm_base_url": "https://api.openai.com/v1",
        "fallback_llm_api_key": "",
        "fallback_llm_model": "",
        "fallback_llm_temperature": 1.0,
        "fallback_llm_reasoning_effort": "default",
        "fallback_llm_tool_results": False,
        "fallback_response": REFUSAL,
        "non_call_response": NON_CALL_REFUSAL,
        "tool_result_response": "",
        "no_tools_response": "...",
    }
    assert {
        key: (settings[key]["label"], settings[key]["type"])
        for key in ("fallback_response", "non_call_response", "tool_result_response", "no_tools_response")
    } == {
        "fallback_response": ("Call fallback response", "text"),
        "non_call_response": ("Non-call response", "text"),
        "tool_result_response": ("Tool completion response (empty = generate in-character feedback)", "text"),
        "no_tools_response": ("No-tools response", "text"),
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
    text, calls, usage = model.generate([USER, TOOL_RESULT, USER], TOOLS)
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


@pytest.mark.parametrize(("messages", "tools", "choice", "expected"), [
    ([USER], None, None, "..."),
    ([USER], [], None, "..."),
    ([USER], None, "none", "..."),
    ([USER], TOOLS, "none", NON_CALL_REFUSAL),
    ([USER, TOOL_RESULT], TOOLS, "none", NON_CALL_REFUSAL),
    ([USER, TOOL_RESULT], [], None, "..."),
    ([USER, TOOL_RESULT], TOOLS, None, "I couldn’t summarize the tool result."),
    ([USER, TOOL_RESULT, GAME_EVENT], TOOLS, None, "I couldn’t summarize the tool result."),
    ([USER, TOOL_RESULT, {"role": "system"}, {"role": "user", "content": "  "},
      {"role": "user", "content": "# Ship status\nDocked: false"}], TOOLS, None, "I couldn’t summarize the tool result."),
    ([USER, TOOL_RESULT, {"role": "assistant", "content": "Done"}], TOOLS, None, NON_CALL_REFUSAL),
    ([USER, {"role": "assistant", "content": "Done"}], TOOLS, None, NON_CALL_REFUSAL),
    ([{"role": "user", "content": "[Quest dialog] Close the map"}], TOOLS, None, NON_CALL_REFUSAL),
])
def test_fallback_without_loading_router(model_and_router, messages, tools, choice, expected):
    model, router, factory = model_and_router
    text, calls, usage = model.generate(messages, tools, choice)
    assert (text, calls) == (expected, None)
    assert usage.output_chars == len(expected)
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (0, 0, 0)
    factory.assert_not_called()
    router.predict.assert_not_called()


@pytest.mark.parametrize(("settings", "expected"), [
    ({"tool_result_response": "done"}, (REFUSAL, NON_CALL_REFUSAL, "done", "...")),
    ({"fallback_response": "Try again", "non_call_response": "Ask the LLM",
      "tool_result_response": "Complete", "no_tools_response": "Standing by"},
     ("Try again", "Ask the LLM", "Complete", "Standing by")),
    ({"fallback_response": "", "non_call_response": "", "tool_result_response": 42, "no_tools_response": None},
     ("", "", "42", "...")),
    ({"fallback_response": "", "non_call_response": "", "tool_result_response": "", "no_tools_response": ""},
     ("", "", "I couldn’t summarize the tool result.", "")),
])
def test_custom_responses(entrypoint, monkeypatch, tmp_path, settings, expected):
    router = Mock()
    factory = Mock(return_value=router)
    monkeypatch.setattr(entrypoint, "ActionRouter", factory)
    model = entrypoint.ActionRouterLLMModel(tmp_path, settings)
    fallback, non_call, tool_result, no_tools = expected

    assert model.generate([USER], [])[:2] == (no_tools, None)
    assert model.generate([USER, TOOL_RESULT, GAME_EVENT], TOOLS)[:2] == (tool_result, None)
    assert model.generate([USER], TOOLS, "none")[:2] == (non_call, None)
    assert model.generate([GAME_EVENT], TOOLS)[:2] == (non_call, None)
    factory.assert_not_called()

    for kind, decision, confident_non_call, want in (
        ("fallback", None, False, fallback),
        ("hint", "setMap", False, fallback),
        ("fallback", None, True, non_call),
    ):
        router.predict.return_value = SimpleNamespace(
            kind=kind, decision=decision, stage="test", confidence=0.95 if confident_non_call else 0.5,
            confident_non_call=confident_non_call, prompt_tokens=42, output_tokens=7,
        )
        text, calls, usage = model.generate([USER], TOOLS)
        assert (text, calls) == (want, None)
        assert usage.output_chars == len(want)
    factory.assert_called_once()


PERSONA = {"role": "system", "content": "You are a reserved ship computer."}
MAP_CALL = {
    "id": "call_0", "type": "function",
    "function": {"name": "setMap", "arguments": '{"open": false}'},
}
MAP_RESULT = {"role": "tool", "tool_call_id": "call_0", "content": "Map closed."}
MAP_ASSISTANT = {"role": "assistant", "tool_calls": [MAP_CALL]}


@pytest.mark.parametrize(("system", "user"), [
    (PERSONA, USER), (PERSONA, None), (None, USER), (None, None),
])
def test_feedback_prompt(system, user):
    from router_runtime.feedback import prompt

    messages = [message for message in (system, user, MAP_ASSISTANT, MAP_RESULT) if message is not None]
    persona = "You are a reserved ship computer.\n\n" if system else ""
    request = "<|im_start|>user\nClose the map<|im_end|>\n" if user else ""
    assert prompt(messages) == (
        f"<|im_start|>system\n{persona}"
        "Always respond in natural spoken text in the language specified by the character prompt "
        "(or English if no language is specified), regardless of the language spoken by the pilot. "
        "Match the character's tone, formality, humor, vulgarity, and verbosity, and vary your phrasing naturally. "
        "Report only the actual facts and outcome from the tool result: never claim success on a failure, "
        "never invent details, and keep numbers and trends accurate. "
        "Output plain spoken text ready for text-to-speech: keep ordinary numbers as digits, "
        "write out units and symbols in words in the target language, and use no Markdown, lists, labels, or stage directions.<|im_end|>\n"
        f"{request}"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n"
        "<function=setMap>\n<parameter=open>\nfalse\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nMap closed.\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


@pytest.mark.parametrize("messages", [
    [], [PERSONA], [MAP_ASSISTANT], [USER, MAP_RESULT], [MAP_RESULT, MAP_ASSISTANT],
    [MAP_ASSISTANT, {}, MAP_RESULT], [USER, PERSONA, MAP_ASSISTANT, MAP_RESULT],
    [PERSONA, USER, MAP_ASSISTANT, MAP_RESULT, GAME_EVENT],
])
def test_feedback_prompt_rejects_invalid_message_sequences(messages):
    from router_runtime.feedback import prompt

    with pytest.raises(ValueError):
        prompt(messages)


@pytest.mark.parametrize(("history", "tools", "expected_context"), [
    ([PERSONA, {"role": "user", "content": "# Ship status\nDocked"}, GAME_EVENT], TOOLS, [PERSONA]),
    ([PERSONA, {"role": "user", "content": "# Ship status\nDocked"}, GAME_EVENT], [], [PERSONA]),
    ([PERSONA, USER, {"role": "assistant", "content": "Acknowledged."}, GAME_EVENT], [], [PERSONA]),
    ([PERSONA, USER, MAP_ASSISTANT, MAP_RESULT, GAME_EVENT], [], [PERSONA]),
    ([], [], []),
])
def test_blank_response_summarizes_ui_action(entrypoint, monkeypatch, tmp_path, history, tools, expected_context):
    router = Mock()
    router.feedback.return_value = "Navigation display secured, Commander."
    monkeypatch.setattr(entrypoint, "ActionRouter", Mock(return_value=router))
    model = entrypoint.ActionRouterLLMModel(tmp_path, {})
    assistant = {"role": "assistant", "tool_calls": [{**MAP_CALL, "id": "ui_map"}]}
    result = {**MAP_RESULT, "tool_call_id": "ui_map"}

    text, calls, usage = model.generate([*history, assistant, result], tools)

    assert (text, calls) == ("Navigation display secured, Commander.", None)
    assert usage.output_chars == len(text)
    router.feedback.assert_called_once_with([*expected_context, assistant, result])
    router.predict.assert_not_called()


@pytest.mark.parametrize(("tools", "choice"), [(TOOLS, None), ([], None), (None, None), (TOOLS, "none")])
def test_blank_response_generates_minimal_feedback(entrypoint, monkeypatch, tmp_path, tools, choice):
    router = Mock()
    router.feedback.return_value = "Navigation display secured, Commander."
    monkeypatch.setattr(entrypoint, "ActionRouter", Mock(return_value=router))
    model = entrypoint.ActionRouterLLMModel(tmp_path, {"tool_result_response": "  "})
    other_call = {**MAP_CALL, "id": "other"}
    other_result = {**MAP_RESULT, "tool_call_id": "other", "content": "Other result."}
    assistant = {"role": "assistant", "tool_calls": [other_call, MAP_CALL], "content": "Unrelated text"}
    multipart = {**MAP_RESULT, "content": [{"type": "text", "text": MAP_RESULT["content"]}]}
    messages = [
        PERSONA, {"role": "user", "content": "Open the map"},
        {"role": "assistant", "tool_calls": [MAP_CALL]}, MAP_RESULT,
        USER, GAME_EVENT, assistant, other_result, multipart, GAME_EVENT,
    ]

    text, calls, usage = model.generate(messages, tools, choice)

    assert (text, calls) == ("Navigation display secured, Commander.", None)
    assert usage.output_chars == len(text)
    router.feedback.assert_called_once_with([
        PERSONA, USER, {"role": "assistant", "tool_calls": [MAP_CALL]}, MAP_RESULT,
    ])
    router.predict.assert_not_called()


@pytest.mark.parametrize(("tail", "tools", "expected"), [
    ([{"role": "assistant", "content": "Already replied."}], TOOLS, NON_CALL_REFUSAL),
    ([USER], [], "..."),
    ([{"role": "assistant", "tool_calls": [{**MAP_CALL, "id": "other"}]}, MAP_RESULT],
     TOOLS, "I couldn’t summarize the tool result."),
    ([USER, MAP_RESULT], TOOLS, "I couldn’t summarize the tool result."),
    ([{**MAP_RESULT, "content": ""}], TOOLS, "I couldn’t summarize the tool result."),
])
def test_blank_response_rejects_stale_or_malformed_results(
    entrypoint, monkeypatch, tmp_path, tail, tools, expected,
):
    factory = Mock()
    monkeypatch.setattr(entrypoint, "ActionRouter", factory)
    model = entrypoint.ActionRouterLLMModel(tmp_path, {"tool_result_response": ""})
    messages = [PERSONA, USER, {"role": "assistant", "tool_calls": [MAP_CALL]}, MAP_RESULT]
    assert model.generate([*messages, *tail], tools)[:2] == (expected, None)
    factory.assert_not_called()


@pytest.mark.parametrize("feedback", [Mock(side_effect=RuntimeError("native failure")), Mock(return_value=" ")])
def test_blank_response_falls_back_when_generation_fails(entrypoint, monkeypatch, tmp_path, feedback):
    router = Mock(feedback=feedback)
    monkeypatch.setattr(entrypoint, "ActionRouter", Mock(return_value=router))
    model = entrypoint.ActionRouterLLMModel(tmp_path, {"tool_result_response": ""})
    messages = [PERSONA, USER, {"role": "assistant", "tool_calls": [MAP_CALL]}, MAP_RESULT]
    assert model.generate(messages, [])[:2] == ("I couldn’t summarize the tool result.", None)
    router.predict.assert_not_called()


@pytest.mark.parametrize(("model_file", "freeze", "adapter_exists", "uses_adapter"), [
    ("model-q4_k_m.gguf", {"router_adapter": "router-adapter.gguf"}, True, True),
    ("model-q4_k_m.gguf", {"router_adapter": "router-adapter.gguf"}, False, None),
    ("model-q4_k_m.gguf", {}, True, False),
    ("alternate.gguf", {"router_adapter": "router-adapter.gguf"}, True, False),
])
def test_runtime_adapter_only_loaded_with_paired_base(tmp_path, model_file, freeze, adapter_exists, uses_adapter):
    from router_runtime.engine import _packaged_adapter

    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
    adapter = tmp_path / "router-adapter.gguf"
    if adapter_exists:
        adapter.touch()
    model_path = tmp_path / model_file
    if uses_adapter is None:
        with pytest.raises(FileNotFoundError, match="routing adapter"):
            _packaged_adapter(model_path, freeze_path, freeze)
    else:
        assert _packaged_adapter(model_path, freeze_path, freeze) == (adapter if uses_adapter else None)


def test_packaged_response_adapter_is_paired_and_verified(tmp_path):
    from router_runtime.engine import _packaged_adapter

    adapter = tmp_path / "response-adapter.gguf"
    expected_bytes = b"response adapter"
    freeze_path = tmp_path / "freeze.json"
    freeze = {
        "response_adapter": adapter.name,
        "response_adapter_sha256": hashlib.sha256(expected_bytes).hexdigest(),
    }
    base = tmp_path / "model-q4_k_m.gguf"
    assert _packaged_adapter(tmp_path / "alternate.gguf", freeze_path, freeze, response=True) is None
    with pytest.raises(FileNotFoundError, match="Missing packaged response adapter"):
        _packaged_adapter(base, freeze_path, freeze, response=True)
    adapter.write_bytes(b"corrupt adapter")
    with pytest.raises(ValueError, match="expected SHA-256"):
        _packaged_adapter(base, freeze_path, freeze, response=True)
    adapter.write_bytes(expected_bytes)
    assert _packaged_adapter(base, freeze_path, freeze, response=True) == adapter


@pytest.mark.parametrize("configured_file", ["router-adapter.gguf", "response-adapter.gguf"])
def test_adapter_files_cannot_be_selected_as_the_base_model(entrypoint, monkeypatch, tmp_path, configured_file):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    base_name = "model-q4_k_m.gguf"
    for name in (base_name, "router-adapter.gguf", "response-adapter.gguf"):
        (model_dir / name).touch()
    assert entrypoint._discover_model_files(model_dir) == [base_name]
    model = entrypoint.ActionRouterLLMModel(tmp_path, {"model_file": configured_file})
    load = Mock()
    monkeypatch.setattr(entrypoint, "ActionRouter", load)
    model._load_router()
    assert load.call_args.kwargs["model_path"] == model_dir / base_name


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
        assert "head_path" not in settings
        assert settings["lookup_path"] == tmp_path / lookup
        assert settings["embedder_path"] == tmp_path / "model/granite-embedding-97m-q8_0.gguf"
        assert settings["freeze_path"] == tmp_path / "model/freeze.json"
        assert settings["native_dir"] == tmp_path / "native"
        assert settings["min_confidence"] == pytest.approx(0.82)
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


def test_semantic_span_tracker_and_confidence_gate():
    import math

    sys.path.insert(0, str(PLUGIN_DIR))
    try:
        from router_runtime.head import (
            DEFAULT_MIN_CONFIDENCE,
            SemanticSpanTracker,
            abort_checker,
            call_confidence,
        )
    finally:
        sys.path.pop(0)

    def sample(raw_lp):
        return SimpleNamespace(raw_logprob=raw_lp, raw_margin=5.0, masked_logprob=raw_lp, masked_margin=5.0)

    assert DEFAULT_MIN_CONFIDENCE == pytest.approx(0.82)

    # 1. Syntax / argument-key tokens (` submenu`, `=`, ` tab`) are skipped; BPE-merged `=n` overlaps value
    pieces = [b"CALL", b" showUI", b" submenu", b"=", b"location", b" tab", b"=n", b"avigation"]
    scores = [-0.05, -0.001, -0.124, -0.004, -0.002, -0.08, -0.10, -0.001]
    conf = call_confidence(pieces, scores)
    expected_lp = -0.05 - 0.001 - 0.002 - 0.10 - 0.001
    assert conf == pytest.approx(math.exp(expected_lp))
    assert conf >= DEFAULT_MIN_CONFIDENCE

    # 2. Quoted keys & quoted values (e.g. `"hud mode"=combat`, `subsystem="Power Plant"`)
    tracker = SemanticSpanTracker()
    hud_pieces = [b"CALL", b" Change_ship_HUD_mode", b' "', b"hud", b" mode", b'"', b"=", b"combat"]
    assert [tracker.feed(p) for p in hud_pieces] == [
        (True, False),   # CALL
        (False, True),   # Change_ship_HUD_mode (name)
        (False, False),  # ' "' (key start)
        (False, False),  # 'hud' (key)
        (False, False),  # ' mode' (key with space inside quotes)
        (False, False),  # '"' (key end)
        (False, False),  # '=' (delimiter)
        (False, True),   # 'combat' (value)
    ]

    tracker2 = SemanticSpanTracker()
    sub_pieces = [b"CALL", b" targetSubmodule", b" subsystem", b'="', b"Power", b" Plant", b'"']
    assert [tracker2.feed(p) for p in sub_pieces] == [
        (True, False),   # CALL
        (False, True),   # name
        (False, False),  # key
        (False, True),   # '="' overlaps quote of value
        (False, True),   # 'Power' (quoted value)
        (False, True),   # ' Plant' (space inside quoted value)
        (False, True),   # '"' (closing quote of value)
    ]

    # 3. Streaming abort_checker passes confident call, stops on Token-0 FALLBACK, and aborts low confidence
    chk = abort_checker(DEFAULT_MIN_CONFIDENCE)
    samps = []
    for p, sc in zip(pieces, scores, strict=True):
        samps.append(sample(sc))
        assert chk(p, samps) is None

    chk_fb = abort_checker(DEFAULT_MIN_CONFIDENCE)
    assert chk_fb(b"FALLBACK", [sample(-0.01)]) == "token0_fallback"

    chk_low = abort_checker(DEFAULT_MIN_CONFIDENCE)
    assert chk_low(b"CALL", [sample(-0.25)]) == "low_confidence"

    # Lowering min_confidence to 0.75 accepts a call with Token-0 -0.25 (P=77.9%)
    chk_relaxed = abort_checker(0.75)
    assert chk_relaxed(b"CALL", [sample(-0.25)]) is None
    assert chk_relaxed(b" landingGearToggle", [sample(-0.25), sample(-0.005)]) is None


@pytest.fixture
def router_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(PLUGIN_DIR))
    from router_runtime import codec, grammar
    return codec, grammar


@pytest.mark.parametrize(("value", "schema", "valid"), [
    (None, True, True),
    (None, False, False),
    (None, {"type": ["null", "string"]}, True),
    (True, {"type": "integer"}, False),
    (True, {"type": "number"}, False),
    (1, {"type": "boolean"}, False),
    (1.0, {"type": "integer"}, True),
    (1.5, {"type": "integer"}, False),
    (float("inf"), {"type": "number"}, False),
    (float("nan"), {"type": "integer"}, False),
    (True, {"enum": [1, False, "true"]}, False),
    (1.0, {"enum": [True, 1, "1"]}, True),
    (False, {"const": 0}, False),
    ({"nested": [1.0, True]}, {"const": {"nested": [1, True]}}, True),
    ({"nested": [1.0, False]}, {"const": {"nested": [1, 0]}}, False),
    (2, {"minimum": 2, "maximum": 2}, True),
    (1, {"minimum": 2}, False),
    (3, {"maximum": 2}, False),
    (2, {"exclusiveMinimum": 2}, False),
    (2, {"exclusiveMaximum": 2}, False),
    (2, {"exclusiveMinimum": 1.5, "exclusiveMaximum": 2.5}, True),
    (0.3, {"multipleOf": 0.1}, True),
    (-0.3, {"multipleOf": 0.2}, False),
    (1e300, {"multipleOf": 0.1}, True),
    (1, {"multipleOf": 0}, False),
    (1, {"multipleOf": -1}, False),
    (1, {"multipleOf": float("inf")}, False),
    ("abc", {"minLength": 3, "maxLength": 3, "pattern": "b"}, True),
    ("ab", {"minLength": 3}, False),
    ("abc", {"maxLength": 2}, False),
    ("abc", {"pattern": "^b"}, False),
    ([1, 1.0], {"uniqueItems": True}, False),
    ([1, True], {"uniqueItems": True}, True),
    ([{"x": [1]}, {"x": [1.0]}], {"uniqueItems": True}, False),
    ([], {"minItems": 1}, False),
    ([1, 2], {"maxItems": 1}, False),
    ([], {"items": False}, True),
    ([1], {"items": False}, False),
    ([True], {"items": {"type": "integer"}}, False),
    ({}, {"minProperties": 1}, False),
    ({"x": 1, "y": 2}, {"maxProperties": 1}, False),
    ({}, {"required": ["x"]}, False),
    ({"x": 1}, {"properties": {"x": True}, "additionalProperties": False}, True),
    ({"x": 1}, {"additionalProperties": False}, False),
    ({"x": 1}, {"additionalProperties": {"type": "integer"}}, True),
    ({"x": True}, {"additionalProperties": {"type": "integer"}}, False),
    (2, {"allOf": [{"minimum": 2}, {"type": "integer"}]}, True),
    (1, {"allOf": [{"minimum": 2}, {"type": "integer"}]}, False),
    (None, {"anyOf": [False, {"type": "null"}]}, True),
    (None, {"anyOf": [False, {"type": "string"}]}, False),
    (1, {"oneOf": [{"type": "integer"}, {"type": "number"}]}, False),
    (1.5, {"oneOf": [{"type": "integer"}, {"type": "number"}]}, True),
    (True, {"not": {"const": 1}}, True),
    (1, {"not": {"const": 1}}, False),
])
def test_is_valid_value(router_modules, value, schema, valid):
    codec, _ = router_modules
    assert codec.is_valid_value(value, schema) is valid


def test_parse_and_grammar_constraints(router_modules):
    codec, grammar = router_modules
    schema = {
        "type": "object",
        "properties": {
            "choice": {"type": "integer", "enum": [1, True, "1"]},
            "count": {"type": "integer", "minimum": 0, "maximum": 6, "multipleOf": 2},
            "items": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 4,
                                                "multipleOf": 2},
                      "uniqueItems": True, "minItems": 1, "maxItems": 2},
        },
        "required": ["choice", "count", "items"],
        "additionalProperties": False,
    }
    offered = {"example": schema}
    tools = [{"function": {"name": "example", "parameters": schema}}]
    assert codec.parse("CALL example choice=1 count=2 items=[2,4]", offered) == {
        "name": "example", "arguments": {"choice": 1, "count": 2, "items": [2, 4]},
    }
    for args in (
        "choice=true count=2 items=[2]", 'choice="1" count=2 items=[2]',
        "choice=1 count=3 items=[2]", "choice=1 count=2 items=[3]",
        "choice=1 count=2 items=[2,2]", "choice=1 count=2 items=[]",
        "choice=1 count=2 items=[2] unexpected=1", "choice=1 count=2",
    ):
        assert codec.parse(f"CALL example {args}", offered) is None

    rules = [line.partition(" ::= ")[2] for line in grammar.compile_grammar(tools).splitlines()]
    assert '"1"' in rules
    assert '"0" | "2" | "4" | "6"' in rules
    assert '"2"' in rules and '"4"' in rules
    assert all(token not in rules for token in ('"true"', r'"\"1\""', '"3"'))


def test_runtime_imports_with_jsonschema_blocked():
    subprocess.run(
        [sys.executable, "-I", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); sys.modules['jsonschema'] = None; "
         "import router_runtime.codec, router_runtime.grammar", str(PLUGIN_DIR)],
        check=True,
    )


INVENTORY = PLUGIN_DIR.parent / "historical" / "full_catalog_lookup" / "inventory.json"
INVENTORY_ACTIONS = json.loads(INVENTORY.read_text(encoding="utf-8"))["actions"] if INVENTORY.is_file() else {}


def _inventory_example(schema):
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema["type"]
    if kind == "array":
        return [_inventory_example(schema["items"]) for _ in range(schema.get("minItems", 0))]
    if kind in ("integer", "number"):
        return schema.get("minimum", 0)
    return {"string": "example", "boolean": False, "null": None}[kind]


@pytest.mark.parametrize("name", sorted(INVENTORY_ACTIONS) or [
    pytest.param(None, marks=pytest.mark.skip(reason="COVAS:NEXT inventory is unavailable")),
])
def test_inventory_schema_and_grammar_parity(router_modules, monkeypatch, name):
    validator_type = pytest.importorskip("jsonschema").Draft202012Validator
    codec, grammar = router_modules
    record = INVENTORY_ACTIONS[name]
    variants = record["lookup_variants"] or []
    schema = record["schema"]
    validator = validator_type(schema)
    properties = schema.get("properties", {})
    valid = {key: _inventory_example(properties[key]) for key in schema.get("required", ())}
    wrong_type = {**valid, next(iter(properties), "extra"): {"invalid": True}}
    candidates = [valid, {}, wrong_type, None, [], *variants]
    for key, spec in properties.items():
        values = [None, True, False, 0, 1.0, "unlisted", [], {}, _inventory_example(spec)]
        values.extend(spec.get("enum", ()))
        if spec.get("type") == "array":
            item = _inventory_example(spec["items"])
            values.extend(([item], [item, item], [{"invalid": True}]))
        for bound, delta in (("minimum", -1), ("maximum", 1)):
            if bound in spec:
                values.extend((spec[bound], spec[bound] + delta))
        candidates.extend({**valid, key: value} for value in values)

    offered = {name: schema}
    for arguments in candidates:
        assert codec.is_valid_value(arguments, schema) == validator.is_valid(arguments), arguments

    assert validator.is_valid(valid)
    assert not validator.is_valid([])
    if codec.is_simple_schema(schema):
        for arguments in [valid, {}, *variants]:
            call = {"name": name, "arguments": arguments}
            command = codec.encode(call, offered)
            expected = call if validator.is_valid(arguments) else None
            assert codec.parse(command, offered) == expected
        assert codec.parse(f"CALL {name} unexpected=1", offered) is None
    else:
        assert codec.parse(f"CALL {name}", offered) == name
        assert codec.parse(f"CALL {name} unexpected=1", offered) is None

    tools = [{"function": {"name": name, "parameters": schema}}]
    compiled = grammar.compile_grammar(tools)
    assert '"CALL "' in compiled
    # Compile with the previous validation oracle through the uncached entry point.
    monkeypatch.setattr(grammar, "is_valid_value",
                        lambda value, spec: validator_type(spec).is_valid(value))
    assert compiled == grammar._compile(codec.dump(offered))


def test_retriever_allows_exact_override_by_default():
    if str(PLUGIN_DIR) not in sys.path:
        sys.path.insert(0, str(PLUGIN_DIR))
    import numpy as np
    from router_runtime.retrieval import Retriever, make_support

    class _DummyEncoder:
        def encode(self, texts):
            vecs = []
            for text in texts:
                t = text.lower()
                v = np.array([
                    1.0 if "wazzup" in t else 0.0,
                    1.0 if "map" in t else 0.0,
                    1.0 if "other" in t else 0.0,
                    0.1,
                ], dtype=np.float32)
                v /= np.linalg.norm(v)
                vecs.append(v)
            return np.stack(vecs) if vecs else np.zeros((0, 4), dtype=np.float32)

    supports = [
        make_support("wazzup", None),
        make_support("close map", {"name": "setMap", "arguments": {"open": False}}),
        make_support("other thing", None),
    ]
    ret = Retriever(supports, _DummyEncoder())
    _, nbs_prod = ret.select("Wazzup!", TOOLS, limit=10)
    assert nbs_prod[0].utterance == "wazzup" and nbs_prod[0].name is None

    _, nbs_eval = ret.select("Wazzup!", TOOLS, limit=10, exclude_exact=True)
    assert all(nb.utterance != "wazzup" for nb in nbs_eval)


def test_router_owns_native_embedder_after_retriever_replacement(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(PLUGIN_DIR))
    import numpy as np
    from router_runtime import engine, native

    def encode(ctx, raw, length, out, capacity):
        assert (ctx, raw, length, capacity) == (1, "café".encode(), 5, 2)
        out[0], out[1] = 0.6, 0.8
        return capacity

    library = Mock(dll_directory=None)
    library.embedder_open.return_value = 1
    library.embedder_dim.return_value = 2
    library.embedder_encode.side_effect = encode
    monkeypatch.setattr(native, "_library", lambda _: library)
    bridge = Mock()
    monkeypatch.setattr(engine, "NativeBridge", Mock(return_value=bridge))
    (tmp_path / "granite-embedding-97m-q8_0.gguf").touch()
    lookup = tmp_path / "lookup.json"
    lookup.write_text(json.dumps([{"utterance": "café", "decision": None}]), encoding="utf-8")

    router = engine.ActionRouter(tmp_path / "qwen.gguf", lookup, native_dir=tmp_path, device="vulkan")
    try:
        assert router.retriever.encoder is router.encoder
        assert library.embedder_open.call_args.args[2:] == (4, 0, b"cpu", 512, 0)
        vectors = router.encoder.encode(["café", "café"])
        assert vectors.shape == (2, 2) and vectors.dtype == np.float32
        assert np.allclose(vectors, [[0.6, 0.8], [0.6, 0.8]])
        assert router.encoder.encode([]).shape == (0, 2)
        library.embedder_encode.assert_called_once()
        replacement = Mock()
        router.retriever = replacement
    finally:
        router.close()
    bridge.close.assert_called_once()
    library.embedder_close.assert_called_once_with(1)
    replacement.assert_not_called()


def test_staged_granite_routes_without_legacy_python_packages():
    bridge = "router_bridge.dll" if os.name == "nt" else "librouter_bridge.so"
    required = ("model/model-q4_k_m.gguf", "model/granite-embedding-97m-q8_0.gguf", f"native/{bridge}")
    if not all((PLUGIN_DIR / name).is_file() for name in required):
        pytest.skip("Staged Qwen, Granite, and native bridge are required")

    probe = """
import importlib.util
import sys
from pathlib import Path
import json

class BlockLegacyPackages:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {"tokenizers", "safetensors"}:
            raise AssertionError(f"Unexpected runtime import: {fullname}")

sys.meta_path.insert(0, BlockLegacyPackages())
import numpy as np
spec = importlib.util.spec_from_file_location("staged_action_router", "cn-plugin-action-router.py")
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)

model = plugin.ActionRouterLLMModel(Path.cwd(), {
    "device": "cpu", "n_gpu_layers": 0, "tool_result_response": "",
})
tools = [{
    "type": "function",
    "function": {
        "name": "galaxyMapOpenOrClose",
        "description": "Open or close the galaxy map",
        "parameters": {
            "type": "object",
            "properties": {"desired_state": {"type": "string", "enum": ["open", "close"]}},
            "required": ["desired_state"],
        },
    },
}]
utterance = {"role": "user", "content": "Open the galaxy map."}
_, calls, _ = model.generate([utterance], tools)
assert calls and len(calls) == 1
router = model._router
try:
    vectors = router.encoder.encode(["open the galaxy map", "ouvrez la carte galactique"])
    assert vectors.shape == (2, 384) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    result = router.predict(tools, "open the galaxy map")
    assert result.kind == "call", result
    assert result.decision == {
        "name": "galaxyMapOpenOrClose", "arguments": {"desired_state": "open"},
    }, result
    freeze = json.loads(Path("model/freeze.json").read_text())
    if freeze.get("router_adapter"):
        assert router.native.has_adapter
        from router_runtime.codec import DEFAULT, Policy

        plot = [{"function": {"name": "plotToTarget", "parameters": {
            "type": "object", "properties": {
                "system": {"type": "string"}, "clear_nav_route": {"type": "boolean"},
            },
        }}}]
        grammar = router.native.compile(plot, DEFAULT)
        assert router.native.allows(grammar, 'CALL plotToTarget system="Sol"')
        assert router.native.allows(grammar, "CALL plotToTarget clear_nav_route=true")
        assert not router.native.allows(grammar, "CALL plotToTarget clear_nav_route=false")
        assert not router.native.allows(grammar, "CALL plotToTarget")
        assert not router.native.allows(grammar, 'CALL plotToTarget system="' + "X" * 161 + '"')
        grammar = router.native.compile(plot, Policy(frozenset()))
        assert router.native.allows(grammar, "CALL plotToTarget")
        assert not router.native.allows(grammar, 'CALL plotToTarget system="Sol"')
    if freeze.get("response_adapter"):
        assert router.native.has_response_adapter
        call = calls[0].model_dump()
        messages = [
            {"role": "system", "content": "You are a reserved starship computer."},
            utterance,
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"],
             "content": "Opening failed: the galaxy map is still closed."},
        ]
        reply, feedback_calls, _ = model.generate(messages, [])
        assert feedback_calls is None
        assert "closed" in reply.lower() or "fail" in reply.lower(), reply
        restored = router.predict(tools, "open the galaxy map")
        assert restored.decision == result.decision, restored
        assert restored.completion == result.completion, restored
        assert abs(restored.confidence - result.confidence) < 1e-6, restored

        request = {"role": "user", "content": "Close the galaxy map."}
        _, close_calls, _ = model.generate([request], tools)
        assert close_calls and len(close_calls) == 1
        close_call = close_calls[0].model_dump()
        reply, feedback_calls, _ = model.generate([
            {"role": "system", "content": "You are a ship computer. Address the pilot as Commander."},
            request,
            {"role": "assistant", "tool_calls": [close_call]},
            {"role": "tool", "tool_call_id": close_call["id"],
             "content": "Failed: the galaxy map is still open because navigation is locked."},
        ], [])
        assert feedback_calls is None
        assert "lock" in reply.lower() or "still open" in reply.lower(), reply
        assert "released" not in reply.lower(), reply

        ui_call = {**calls[0].model_dump(), "id": "ui_map"}
        for outcome, expected in (
            ("The galaxy map opened successfully.", ("open",)),
            ("Opening failed: the galaxy map is still closed.", ("closed", "fail")),
        ):
            reply, feedback_calls, _ = model.generate([
                {"role": "system", "content": "You are a reserved starship computer."},
                {"role": "assistant", "tool_calls": [ui_call]},
                {"role": "tool", "tool_call_id": ui_call["id"], "content": outcome},
            ], [])
            assert feedback_calls is None
            assert reply and reply.strip() and reply != plugin.FEEDBACK_FALLBACK, reply
            assert not any(marker in reply for marker in ("<", ">", "*", "\\n")), reply
            assert any(word in reply.lower() for word in expected), reply
    print(result.decision)
finally:
    model.close()
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe], cwd=PLUGIN_DIR, capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
