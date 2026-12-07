"""Transparent OpenAI-compatible fallback LLM tests (no native assets or network required)."""

import importlib.util
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import openai
import pytest
from lib.Logger import ModelUsageStats
from lib.Models import LLMError
from lib.PluginSettingDefinitions import settings_fields


PLUGIN_DIR = Path(__file__).resolve().parents[1]
TOOLS = [{
    "type": "function",
    "function": {
        "name": "web_search_agent",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}]
MESSAGES = [
    {"role": "system", "content": "You are a dry-witted ship AI named Vega."},
    {"role": "user", "content": "Find the nearest tritium carrier."},
]


@pytest.fixture
def entrypoint(monkeypatch):
    spec = importlib.util.spec_from_file_location("action_router_fallback_tests", PLUGIN_DIR / "cn-plugin-action-router.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "list_devices", lambda _: [])
    return module


@pytest.fixture
def make_model(entrypoint, tmp_path):
    models = []

    def create(**settings):
        model = entrypoint.ActionRouterLLMModel(tmp_path, settings)
        model._load_router = Mock(side_effect=AssertionError("Native router must not load"))
        models.append(model)
        return model

    yield create
    for model in models:
        model.close()


def _usage(model_name="fallback-model"):
    return ModelUsageStats(
        input_tokens=40, output_tokens=10, total_tokens=50,
        cached_tokens=8, reasoning_tokens=2,
        provider="action-router", model_name=model_name,
        response_ms=12.5, output_chars=12,
    )


def test_settings_hide_fallback_fields_behind_condition_toggle(entrypoint):
    manifest = entrypoint.PluginManifest((PLUGIN_DIR / "manifest.json").read_text())
    plugin = entrypoint.ActionRouterPlugin(manifest)
    grids = {grid["key"]: grid for grid in plugin.model_providers[0]["settings_config"]}
    grid = grids["fallback_llm"]
    assert [element["key"] for element in grid["fields"]] == ["fallback_llm_enabled", "fallback_llm_config"]
    condition = grid["fields"][1]
    assert condition["type"] == "condition"
    assert condition["condition"] == {
        "key": "fallback_llm_enabled", "operator": "eq", "value": True, "default_show": False,
    }
    fields = {field["key"]: field for field in settings_fields(grid["fields"])}
    assert fields["fallback_llm_enabled"]["default_value"] is False
    assert fields["fallback_llm_api_key"]["hidden"] is True
    assert fields["fallback_llm_temperature"]["default_value"] == 1.0
    assert fields["fallback_llm_reasoning_effort"]["default_value"] == "default"
    assert fields["fallback_llm_tool_results"]["default_value"] is False


def test_disabled_fallback_never_instantiates_openai_model(entrypoint, monkeypatch, make_model):
    llm_cls = Mock(side_effect=AssertionError("Fallback LLM must not be created when disabled"))
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", llm_cls)
    model = make_model(fallback_llm_enabled=False, fallback_llm_model="gpt-4.1-mini")
    assert model.generate(MESSAGES, None)[0] == "..."
    assert model.generate(MESSAGES, TOOLS, "none")[0] == entrypoint.NON_CALL_RESPONSE
    llm_cls.assert_not_called()


def test_enabled_fallback_without_required_config_raises_llm_error(make_model):
    model = make_model(fallback_llm_enabled=True, fallback_llm_model="")
    with pytest.raises(LLMError, match="Base URL and Model name are required"):
        model.generate(MESSAGES, None)


@pytest.mark.parametrize("messages,tools,choice", [
    (MESSAGES, None, None),
    (MESSAGES, [], None),
    (MESSAGES, TOOLS, "none"),
    ([{"role": "system", "content": "You are Vega."}, {"role": "user", "content": "[IMPORTANT Game Event, now] Fuel low"}], TOOLS, None),
    (MESSAGES, TOOLS, {"type": "function", "function": {"name": "web_search_agent"}}),
])
def test_passthrough_paths_delegate_unmodified_without_loading_router(
    entrypoint, monkeypatch, make_model, messages, tools, choice,
):
    fallback = Mock()
    fallback.generate.return_value = ("Standing by.", None, _usage())
    llm_cls = Mock(return_value=fallback)
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", llm_cls)

    model = make_model(
        fallback_llm_enabled=True,
        fallback_llm_base_url="http://localhost:1234/v1",
        fallback_llm_api_key="",
        fallback_llm_model="qwen3-32b",
        fallback_llm_temperature=0.6,
        fallback_llm_reasoning_effort="low",
    )
    original = deepcopy(messages)
    text, calls, usage = model.generate(messages, tools, choice)
    assert (text, calls) == ("Standing by.", None)
    assert usage.model_name == "fallback-model"
    assert messages == original
    llm_cls.assert_called_once_with(
        base_url="http://localhost:1234/v1",
        api_key="-",
        model_name="qwen3-32b",
        temperature=0.6,
        reasoning_effort="low",
        provider_name="action-router",
    )
    fallback.generate.assert_called_once_with(messages, tools=tools, tool_choice=choice)
    model._load_router.assert_not_called()


@pytest.mark.parametrize("result_kind,confident_non_call", [
    ("call", False),
    ("hint", False),
    ("fallback", False),
    ("fallback", True),
])
def test_local_call_stays_local_and_all_other_router_outcomes_fallback_with_tools(
    entrypoint, monkeypatch, make_model, result_kind, confident_non_call,
):
    fallback_call = SimpleNamespace(id="fb_call_1", type="function", function=SimpleNamespace(name="web_search_agent", arguments='{"query":"tritium"}'))
    fallback = Mock()
    fallback.generate.return_value = (None, [fallback_call], _usage())
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    model = make_model(fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini")
    model._router = Mock()
    model._router.predict.return_value = SimpleNamespace(
        kind=result_kind,
        decision={"name": "web_search_agent", "arguments": {"query": "tritium"}} if result_kind == "call" else "web_search_agent",
        confident_non_call=confident_non_call,
        confidence=0.95 if confident_non_call else 0.4,
        stage="test", prompt_tokens=15, output_tokens=4, completion="CALL web_search_agent",
    )

    text, calls, usage = model.generate(MESSAGES, TOOLS, "auto")
    model._router.predict.assert_called_once_with(TOOLS, "Find the nearest tritium carrier.")
    if result_kind == "call":
        assert text is None and len(calls) == 1
        assert calls[0].function.name == "web_search_agent"
        assert usage.model_name == "qwen3.5-0.8b-action-router"
        fallback.generate.assert_not_called()
    else:
        assert text is None and calls == [fallback_call]
        assert usage.model_name == "fallback-model"
        fallback.generate.assert_called_once_with(MESSAGES, tools=TOOLS, tool_choice="auto")


def test_local_tool_followup_stays_local_unless_toggle_enabled(entrypoint, monkeypatch, make_model):
    fallback = Mock()
    fallback.generate.return_value = ("Fallback summary.", None, _usage())
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    local_followup = [
        *MESSAGES,
        {"role": "assistant", "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": "deploy", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_0", "content": "Landing gear deployed."},
    ]

    # Default: local spoken feedback adapter handles local tool calls
    model_local = make_model(fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini")
    model_local._router = Mock()
    model_local._router.feedback.return_value = "Gear is down, Commander."
    text, calls, usage = model_local.generate(local_followup, TOOLS)
    assert (text, calls) == ("Gear is down, Commander.", None)
    assert usage.model_name == "qwen3.5-0.8b-action-router"
    fallback.generate.assert_not_called()

    # With toggle ON: local tool follow-ups also go to the fallback LLM
    model_remote = make_model(
        fallback_llm_enabled=True, fallback_llm_tool_results=True, fallback_llm_model="gpt-4.1-mini",
    )
    text, calls, usage = model_remote.generate(local_followup, TOOLS)
    assert (text, calls) == ("Fallback summary.", None)
    assert usage.model_name == "fallback-model"
    fallback.generate.assert_called_once_with(local_followup, tools=TOOLS, tool_choice=None)


def test_fallback_initiated_tool_chain_routes_followups_back_to_fallback(entrypoint, monkeypatch, make_model):
    call_1 = SimpleNamespace(id="call_fb_1", type="function", function=SimpleNamespace(name="web_search_agent", arguments='{"query":"tritium"}'))
    call_2 = SimpleNamespace(id="call_fb_2", type="function", function=SimpleNamespace(name="plot_route", arguments='{"system":"Sol"}'))
    fallback = Mock()
    fallback.generate.side_effect = [
        (None, [call_1], _usage()),
        (None, [call_2], _usage()),
        ("Plotted route to Sol for tritium.", None, _usage()),
    ]
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    model = make_model(fallback_llm_enabled=True, fallback_llm_tool_results=False, fallback_llm_model="gpt-4.1-mini")
    model._router = Mock()
    model._router.predict.return_value = SimpleNamespace(
        kind="hint", decision="web_search_agent", confident_non_call=False,
        stage="test", prompt_tokens=10, output_tokens=2, completion="",
    )

    # Turn 1: router abstains -> fallback calls web_search_agent (call_fb_1)
    assert model.generate(MESSAGES, TOOLS)[:2] == (None, [call_1])

    # Turn 2: result of call_fb_1 returns -> routed to fallback (not local R3) -> chains plot_route (call_fb_2)
    turn2 = [
        *MESSAGES,
        {"role": "assistant", "tool_calls": [{"id": "call_fb_1", "type": "function", "function": {"name": "web_search_agent", "arguments": '{"query":"tritium"}'}}]},
        {"role": "tool", "tool_call_id": "call_fb_1", "content": "Carrier in Sol."},
    ]
    assert model.generate(turn2, TOOLS)[:2] == (None, [call_2])

    # Turn 3: result of call_fb_2 returns -> routed to fallback -> final spoken reply
    turn3 = [
        *turn2,
        {"role": "assistant", "tool_calls": [{"id": "call_fb_2", "type": "function", "function": {"name": "plot_route", "arguments": '{"system":"Sol"}'}}]},
        {"role": "tool", "tool_call_id": "call_fb_2", "content": "Route plotted."},
    ]
    assert model.generate(turn3, TOOLS)[:2] == ("Plotted route to Sol for tritium.", None)
    model._router.feedback.assert_not_called()
    assert fallback.generate.call_count == 3


def test_parallel_or_unmatched_tool_results_delegate_to_fallback(entrypoint, monkeypatch, make_model):
    fallback = Mock()
    fallback.generate.return_value = ("Handled both results.", None, _usage())
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    model = make_model(fallback_llm_enabled=True, fallback_llm_tool_results=False, fallback_llm_model="gpt-4.1-mini")
    parallel_messages = [
        *MESSAGES,
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "One."},
        {"role": "tool", "tool_call_id": "c2", "content": "Two."},
    ]
    assert model.generate(parallel_messages, TOOLS)[:2] == ("Handled both results.", None)

    unmatched_messages = [*MESSAGES, {"role": "tool", "tool_call_id": "missing", "content": "Orphan."}]
    assert model.generate(unmatched_messages, TOOLS)[:2] == ("Handled both results.", None)
    assert fallback.generate.call_count == 2


def test_real_openai_llm_model_end_to_end_tool_call_and_error(entrypoint, monkeypatch, make_model):
    requests = []

    def handle(request):
        requests.append(request)
        body = json.loads(request.content)
        if body["model"] == "bad-model":
            return httpx.Response(404, json={"error": {"message": "Model not found"}})
        return httpx.Response(200, json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4.1-mini",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_remote_99",
                        "type": "function",
                        "function": {"name": "web_search_agent", "arguments": '{"query":"tritium"}'},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 25, "completion_tokens": 11, "total_tokens": 36},
        })

    real_openai = openai.OpenAI

    def fake_openai(*, base_url, api_key, **kwargs):
        return real_openai(
            base_url=base_url, api_key=api_key, max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        )

    import lib.Models as covas_models
    monkeypatch.setattr(covas_models, "OpenAI", fake_openai)

    model = make_model(
        fallback_llm_enabled=True,
        fallback_llm_base_url="http://local.test/v1",
        fallback_llm_api_key="secret-key",
        fallback_llm_model="gpt-4.1-mini",
        fallback_llm_temperature=0.7,
        fallback_llm_reasoning_effort="medium",
    )
    model._router = Mock()
    model._router.predict.return_value = SimpleNamespace(
        kind="fallback", decision=None, confident_non_call=False,
        stage="test", prompt_tokens=10, output_tokens=2, completion="",
    )

    text, calls, usage = model.generate(MESSAGES, TOOLS, "auto")
    assert text is None and calls is not None and len(calls) == 1
    assert calls[0].id == "call_remote_99"
    assert calls[0].function.name == "web_search_agent"
    assert usage.model_name == "gpt-4.1-mini"
    assert usage.provider == "action-router"
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (25, 11, 36)

    body = json.loads(requests[0].content)
    assert str(requests[0].url) == "http://local.test/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer secret-key"
    assert body["messages"] == MESSAGES
    assert body["tools"][0]["function"]["name"] == "web_search_agent"
    assert body["tool_choice"] == "auto"
    assert body["temperature"] == 0.7
    assert body["reasoning_effort"] == "medium"

    # Real HTTP error surfaces cleanly as LLMError instead of silent canned refusal
    bad_model = make_model(
        fallback_llm_enabled=True,
        fallback_llm_base_url="http://local.test/v1",
        fallback_llm_model="bad-model",
    )
    with pytest.raises(LLMError, match="Model not found"):
        bad_model.generate(MESSAGES, None)


def test_plugin_on_chat_stop_closes_router_and_fallback_client(entrypoint, monkeypatch):
    manifest = entrypoint.PluginManifest((PLUGIN_DIR / "manifest.json").read_text())
    plugin = entrypoint.ActionRouterPlugin(manifest)
    model = plugin.create_model("action-router", {"fallback_llm_enabled": True, "fallback_llm_model": "m"})
    router = Mock()
    client = Mock()
    model._router = router
    model._fallback_llm = SimpleNamespace(client=client)

    plugin.on_chat_stop(None)
    router.close.assert_called_once()
    client.close.assert_called_once()
    assert model._router is None and model._fallback_llm is None
