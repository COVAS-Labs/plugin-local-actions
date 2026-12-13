"""Tests for the 6 local task categories, compressed unadapted prompts, and transparent fallback LLM."""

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
DISMISSED = "Request dismissed, fallback LLM not configured"

SIMPLE_TOOL = {
    "type": "function",
    "function": {
        "name": "landingGearToggle",
        "parameters": {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": ["deploy", "retract", "toggle"]}},
        },
    },
}
COMPLEX_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search_agent",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
TOOLS = [SIMPLE_TOOL, COMPLEX_TOOL]

MESSAGES = [
    {"role": "system", "content": "You are a dry-witted ship AI named Vega."},
    {"role": "user", "content": "Find the nearest tritium carrier."},
]
EVENT_MESSAGES = [
    {"role": "system", "content": "You are a dry-witted ship AI named Vega."},
    {"role": "user", "content": "# Ship status\nFuel: 8%"},
    {"role": "user", "content": "[IMPORTANT Game Event, now] Low fuel warning."},
]
MEMORY_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are a helpful assistant in Elite Dangerous that summarizes events and conversation "
            "into short concise notes for long-term memory storage."
        ),
    },
    {
        "role": "user",
        "content": "Summarize the following events:\n<conversation>\nUndocked from Sol.\nJumped to Barnard's Star.\n</conversation>",
    },
]
LOCAL_FOLLOWUP = [
    *MESSAGES,
    {"role": "assistant", "tool_calls": [
        {"id": "call_0", "type": "function", "function": {"name": "landingGearToggle", "arguments": '{"action":"deploy"}'}},
    ]},
    {"role": "tool", "tool_call_id": "call_0", "content": "Landing gear deployed."},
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


def test_settings_expose_seven_categories_in_order_and_no_hardcoded_responses(entrypoint):
    manifest = entrypoint.PluginManifest((PLUGIN_DIR / "manifest.json").read_text())
    plugin = entrypoint.ActionRouterPlugin(manifest)
    grids = {grid["key"]: grid for grid in plugin.model_providers[0]["settings_config"]}

    assert "responses" not in grids
    task_fields = grids["local_tasks"]["fields"]
    assert [(f["key"], f["default_value"]) for f in task_fields] == [
        ("local_simple_tool_calls", True),
        ("local_complex_tool_calls", False),
        ("local_action_responses", True),
        ("local_chat_responses", False),
        ("local_closed_qa", True),
        ("local_event_reactions", True),
        ("local_memory_creation", False),
    ]
    assert all(f["type"] == "toggle" for f in task_fields)
    labels = {field["key"]: field["label"] for field in task_fields}
    assert labels["local_closed_qa"] == (
        "Closed Q&A — let the small model answer factual status/context questions locally (recommended)"
    )
    assert labels["local_event_reactions"] == (
        "Event reactions — let the small model react in character to important in-game, external, "
        "and quest events (recommended)"
    )

    fb_grid = grids["fallback_llm"]
    assert [el["key"] for el in fb_grid["fields"]] == ["fallback_llm_enabled", "fallback_llm_config"]
    fb_fields = {f["key"]: f for f in settings_fields(fb_grid["fields"])}
    assert fb_fields["fallback_llm_enabled"]["default_value"] is False
    assert fb_fields["fallback_llm_api_key"]["hidden"] is True
    assert "fallback_llm_tool_results" not in fb_fields


@pytest.mark.parametrize("messages,tools,choice", [
    (MESSAGES, None, None),
    (MESSAGES, TOOLS, "none"),
    (EVENT_MESSAGES, [], None),
    (EVENT_MESSAGES, TOOLS, None),
    (MEMORY_MESSAGES, None, None),
    (MESSAGES, TOOLS, {"type": "function", "function": {"name": "web_search_agent"}}),
])
def test_disabled_categories_dismiss_without_fallback_and_do_not_load_router(make_model, messages, tools, choice):
    model = make_model(local_event_reactions=False)
    with pytest.raises(LLMError, match=DISMISSED):
        model.generate(messages, tools, choice)
    model._load_router.assert_not_called()


def test_enabled_fallback_without_model_name_dismisses_cleanly(make_model):
    model = make_model(fallback_llm_enabled=True, fallback_llm_model="")
    with pytest.raises(LLMError, match=DISMISSED):
        model.generate(MEMORY_MESSAGES, None)


def test_memory_creation_toggle_routes_locally_or_to_fallback(entrypoint, monkeypatch, make_model):
    fallback = Mock()
    fallback.generate.return_value = ("Fallback summary.", None, _usage())
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    # Default (local_memory_creation=False) + fallback configured -> transparent passthrough
    fb_model = make_model(fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini")
    original = deepcopy(MEMORY_MESSAGES)
    assert fb_model.generate(MEMORY_MESSAGES, None)[:2] == ("Fallback summary.", None)
    assert MEMORY_MESSAGES == original
    fallback.generate.assert_called_once_with(MEMORY_MESSAGES, tools=None, tool_choice=None)

    # Enabled locally -> unadapted local completion via complete_memory
    local_model = make_model(local_memory_creation=True)
    local_model._router = Mock()
    local_model._router.complete_memory.return_value = ("Undocked from Sol and jumped to Barnard's Star.", 35, 12)
    text, calls, usage = local_model.generate(MEMORY_MESSAGES, None)
    assert (text, calls) == ("Undocked from Sol and jumped to Barnard's Star.", None)
    assert usage.model_name == "qwen3.5-0.8b-action-router"
    assert (usage.input_tokens, usage.output_tokens) == (35, 12)
    local_model._router.complete_memory.assert_called_once_with(MEMORY_MESSAGES)


@pytest.mark.parametrize("event", [
    "[IMPORTANT Game Event, now] Low fuel warning.",
    "[External Event, now] Low fuel warning.",
    "[Quest dialog] Low fuel warning.",
    "[Quest sound] Low fuel warning.",
])
def test_event_reaction_toggle_routes_locally_or_to_fallback(entrypoint, monkeypatch, make_model, event):
    messages = [*EVENT_MESSAGES[:-1], {"role": "user", "content": event}]
    fallback = Mock()
    fallback.generate.return_value = ("Fuel reserves critical, Commander.", None, _usage())
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    fb_model = make_model(
        local_event_reactions=False, fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini",
    )
    assert fb_model.generate(messages, [])[:2] == ("Fuel reserves critical, Commander.", None)
    fallback.generate.assert_called_once_with(messages, tools=[], tool_choice=None)

    local_model = make_model()
    local_model._router = Mock()
    local_model._router.complete_event.return_value = ("Low fuel, Commander.", 22, 6)
    assert local_model.generate(messages, [])[:2] == ("Low fuel, Commander.", None)
    local_model._router.complete_event.assert_called_once_with(messages)


def test_chat_response_toggle_routes_locally_or_to_fallback(entrypoint, monkeypatch, make_model):
    fallback = Mock()
    fallback.generate.return_value = ("Thargoids are an ancient alien species.", None, _usage())
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    # Router classifies confident_non_call -> Chat responses category
    router_non_call = SimpleNamespace(
        kind="fallback", decision=None, confident_non_call=True, confidence=0.95,
        stage="token0_fallback", prompt_tokens=15, output_tokens=1, completion="",
    )

    fb_model = make_model(fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini")
    fb_model._router = Mock(predict=Mock(return_value=router_non_call))
    assert fb_model.generate(MESSAGES, TOOLS)[:2] == ("Thargoids are an ancient alien species.", None)
    fallback.generate.assert_called_once_with(MESSAGES, tools=TOOLS, tool_choice=None)

    local_model = make_model(local_chat_responses=True)
    local_model._router = Mock(
        predict=Mock(return_value=router_non_call),
        complete_chat=Mock(return_value=("Local chat reply.", 28, 7)),
    )
    assert local_model.generate(MESSAGES, TOOLS)[:2] == ("Local chat reply.", None)
    local_model._router.complete_chat.assert_called_once_with(MESSAGES)

    # Also works when no tools or tool_choice="none"
    assert local_model.generate(MESSAGES, None)[:2] == ("Local chat reply.", None)
    assert local_model.generate(MESSAGES, TOOLS, "none")[:2] == ("Local chat reply.", None)


def test_simple_vs_complex_tool_call_toggles(entrypoint, monkeypatch, make_model):
    fallback_call = SimpleNamespace(
        id="fb_1", type="function",
        function=SimpleNamespace(name="web_search_agent", arguments='{"query":"tritium"}'),
    )
    fallback = Mock()
    fallback.generate.return_value = (None, [fallback_call], _usage())
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    # 1. Default (simple=True, complex=False): simple call runs locally; complex call/hint falls back
    model = make_model(fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini")
    model._router = Mock()
    model._router.predict.return_value = SimpleNamespace(
        kind="call", decision={"name": "landingGearToggle", "arguments": {"action": "deploy"}},
        confident_non_call=False, stage="accepted", prompt_tokens=12, output_tokens=3, completion="CALL landingGearToggle",
    )
    text, calls, usage = model.generate(MESSAGES, TOOLS)
    assert text is None and calls[0].function.name == "landingGearToggle"
    assert usage.model_name == "qwen3.5-0.8b-action-router"
    fallback.generate.assert_not_called()

    # Even if router somehow emitted an open-text tool call while complex=False, it falls back with specific function
    model._router.predict.return_value = SimpleNamespace(
        kind="call", decision={"name": "web_search_agent", "arguments": {"query": "tritium"}},
        confident_non_call=False, confident_call=True, confident_tool="web_search_agent",
        stage="accepted", prompt_tokens=12, output_tokens=3, completion="",
    )
    assert model.generate(MESSAGES, TOOLS)[:2] == (None, [fallback_call])
    fallback.generate.assert_called_once_with(
        MESSAGES, tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "web_search_agent"}},
    )

    # 2. complex=True: hint/call-fallback runs unadapted complete_complex_tool locally
    complex_local = make_model(local_complex_tool_calls=True)
    complex_local._router = Mock()
    complex_local._router.predict.return_value = SimpleNamespace(
        kind="hint", decision="web_search_agent", confident_non_call=False,
        stage="name_only", prompt_tokens=12, output_tokens=2, completion="",
    )
    complex_local._router.complete_complex_tool.return_value = (
        None, [{"name": "web_search_agent", "arguments": {"query": "tritium"}}], 60, 14,
    )
    text, calls, usage = complex_local.generate(MESSAGES, TOOLS)
    assert text is None and len(calls) == 1
    assert calls[0].function.name == "web_search_agent"
    assert json.loads(calls[0].function.arguments) == {"query": "tritium"}
    assert usage.model_name == "qwen3.5-0.8b-action-router"

    # 3. All local user-utterance categories disabled -> never loads router
    all_off = make_model(
        local_simple_tool_calls=False, local_complex_tool_calls=False, local_chat_responses=False,
        local_closed_qa=False, fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini",
    )
    assert all_off.generate(MESSAGES, TOOLS)[:2] == (None, [fallback_call])
    all_off._load_router.assert_not_called()


def test_fallback_tool_choice_uses_required_or_specific_function(entrypoint, monkeypatch, make_model):
    fallback = Mock()
    fallback.generate.return_value = ("ok", None, _usage())
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    model = make_model(fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini")
    model._router = Mock()

    # 1. Router is certain it's a tool call, but exact tool is unknown -> tool_choice="required"
    model._router.predict.return_value = SimpleNamespace(
        kind="fallback", decision=None, confident_non_call=False,
        confident_call=True, confident_tool=None,
        stage="low_confidence", prompt_tokens=10, output_tokens=2, completion="CALL web",
    )
    model.generate(MESSAGES, TOOLS, "auto")
    assert fallback.generate.call_args.kwargs["tool_choice"] == "required"

    # 2. Router is certain it's a tool call AND knows exact tool -> tool_choice={"type":"function",...}
    model._router.predict.return_value = SimpleNamespace(
        kind="hint", decision="web_search_agent", confident_non_call=False,
        confident_call=True, confident_tool="web_search_agent",
        stage="accepted", prompt_tokens=10, output_tokens=3, completion="CALL web_search_agent",
    )
    model.generate(MESSAGES, TOOLS, None)
    assert fallback.generate.call_args.kwargs["tool_choice"] == {
        "type": "function", "function": {"name": "web_search_agent"},
    }

    # 3. Router is uncertain even whether it's a tool call -> preserve original tool_choice
    model._router.predict.return_value = SimpleNamespace(
        kind="fallback", decision=None, confident_non_call=False,
        confident_call=False, confident_tool=None,
        stage="low_confidence", prompt_tokens=10, output_tokens=1, completion="CALL",
    )
    model.generate(MESSAGES, TOOLS, "auto")
    assert fallback.generate.call_args.kwargs["tool_choice"] == "auto"


def test_integers_and_numbers_are_simple_unless_router_is_uncertain(entrypoint, monkeypatch, make_model):
    import sys
    sys.path.insert(0, str(PLUGIN_DIR))
    from router_runtime.codec import Policy, view

    numeric_tool = {
        "type": "function",
        "function": {
            "name": "fireWeapons",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration": {"type": "number"},
                    "repetitions": {"type": "integer"},
                },
            },
        },
    }
    simple_only_policy = Policy(open_string_tools=frozenset())
    assert view("fireWeapons", numeric_tool["function"]["parameters"], simple_only_policy) is not None
    assert view("web_search_agent", COMPLEX_TOOL["function"]["parameters"], simple_only_policy) is None
    assert not entrypoint._is_complex_tool("fireWeapons", numeric_tool["function"]["parameters"])
    assert entrypoint._is_complex_tool("web_search_agent", COMPLEX_TOOL["function"]["parameters"])

    fallback = Mock()
    fallback.generate.return_value = ("fallback", None, _usage())
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    model = make_model(
        local_simple_tool_calls=True, local_complex_tool_calls=False,
        fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini",
    )
    model._router = Mock()

    # Confident call on unbounded integer/float tool executes locally as simple
    model._router.predict.return_value = SimpleNamespace(
        kind="call", decision={"name": "fireWeapons", "arguments": {"duration": 2.5, "repetitions": 3}},
        confident_non_call=False, confident_call=True, confident_tool="fireWeapons",
        stage="accepted", prompt_tokens=12, output_tokens=6, completion="CALL fireWeapons duration=2.5 repetitions=3",
    )
    text, calls, _ = model.generate(MESSAGES, [numeric_tool, COMPLEX_TOOL])
    assert text is None and calls[0].function.name == "fireWeapons"
    fallback.generate.assert_not_called()

    # Uncertain numeric arg falls back to LLM with exact function forced in tool_choice
    model._router.predict.return_value = SimpleNamespace(
        kind="fallback", decision=None, confident_non_call=False,
        confident_call=True, confident_tool="fireWeapons",
        stage="low_open_confidence", prompt_tokens=12, output_tokens=6, completion="CALL fireWeapons duration=2.5",
    )
    model.generate(MESSAGES, [numeric_tool, COMPLEX_TOOL])
    fallback.generate.assert_called_once_with(
        MESSAGES, tools=[numeric_tool, COMPLEX_TOOL],
        tool_choice={"type": "function", "function": {"name": "fireWeapons"}},
    )


def test_load_router_sets_policy_from_complex_tool_toggle(entrypoint, monkeypatch, tmp_path):
    load = Mock()
    monkeypatch.setattr(entrypoint, "ActionRouter", load)

    entrypoint.ActionRouterLLMModel(tmp_path, {"local_complex_tool_calls": False})._load_router()
    assert load.call_args.kwargs["open_string_tools"] == frozenset()
    assert "blocked_open_tools" not in load.call_args.kwargs

    entrypoint.ActionRouterLLMModel(tmp_path, {"local_complex_tool_calls": True})._load_router()
    assert load.call_args.kwargs["open_string_tools"] is None
    assert load.call_args.kwargs["blocked_open_tools"] == frozenset()


def test_action_responses_toggle_and_fallback_tool_chain(entrypoint, monkeypatch, make_model):
    call_1 = SimpleNamespace(id="call_fb_1", type="function", function=SimpleNamespace(name="web_search_agent", arguments='{"query":"tritium"}'))
    call_2 = SimpleNamespace(id="call_fb_2", type="function", function=SimpleNamespace(name="plotToTarget", arguments='{"system":"Sol"}'))
    fallback = Mock()
    fallback.generate.side_effect = [
        ("Fallback action summary.", None, _usage()),
        (None, [call_1], _usage()),
        (None, [call_2], _usage()),
        ("Plotted route to Sol.", None, _usage()),
    ]
    monkeypatch.setattr(entrypoint, "OpenAILLMModel", Mock(return_value=fallback))

    # local_action_responses=False -> sends local tool completion to fallback LLM
    off_model = make_model(local_action_responses=False, fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini")
    assert off_model.generate(LOCAL_FOLLOWUP, TOOLS)[:2] == ("Fallback action summary.", None)

    # local_action_responses=False without fallback -> dismissed error
    dismiss_model = make_model(local_action_responses=False)
    with pytest.raises(LLMError, match=DISMISSED):
        dismiss_model.generate(LOCAL_FOLLOWUP, TOOLS)

    # local_action_responses=True: local tool stays local, fallback-initiated chain routes back to fallback
    chain_model = make_model(local_action_responses=True, fallback_llm_enabled=True, fallback_llm_model="gpt-4.1-mini")
    chain_model._router = Mock()
    chain_model._router.feedback.return_value = "Gear is down, Commander."
    chain_model._router.predict.return_value = SimpleNamespace(
        kind="hint", decision="web_search_agent", confident_non_call=False,
        stage="name_only", prompt_tokens=10, output_tokens=2, completion="",
    )

    assert chain_model.generate(LOCAL_FOLLOWUP, TOOLS)[:2] == ("Gear is down, Commander.", None)
    assert chain_model.generate(MESSAGES, TOOLS)[:2] == (None, [call_1])

    turn2 = [
        *MESSAGES,
        {"role": "assistant", "tool_calls": [{"id": "call_fb_1", "type": "function", "function": {"name": "web_search_agent", "arguments": '{"query":"tritium"}'}}]},
        {"role": "tool", "tool_call_id": "call_fb_1", "content": "Carrier in Sol."},
    ]
    assert chain_model.generate(turn2, TOOLS)[:2] == (None, [call_2])

    turn3 = [
        *turn2,
        {"role": "assistant", "tool_calls": [{"id": "call_fb_2", "type": "function", "function": {"name": "plotToTarget", "arguments": '{"system":"Sol"}'}}]},
        {"role": "tool", "tool_call_id": "call_fb_2", "content": "Route plotted."},
    ]
    assert chain_model.generate(turn3, TOOLS)[:2] == ("Plotted route to Sol.", None)
    chain_model._router.feedback.assert_called_once()


def test_compressed_prompts_and_qwen_tool_call_parser():
    import sys
    sys.path.insert(0, str(PLUGIN_DIR))
    from router_runtime.local_chat import (
        chat_prompt,
        complex_tool_prompt,
        event_prompt,
        is_memory_creation_request,
        memory_prompt,
        parse_qwen_tool_calls,
    )

    assert is_memory_creation_request(MEMORY_MESSAGES)
    assert not is_memory_creation_request(MESSAGES)

    # Long memory conversation keeps the newest tail inside <conversation>
    long_body = "\n".join(f"Event line {i}" for i in range(400))
    long_mem = [
        MEMORY_MESSAGES[0],
        {"role": "user", "content": f"Summarize:\n<conversation>\n{long_body}\n</conversation>"},
    ]
    rendered_mem = memory_prompt(long_mem, max_chars=900)
    assert "Event line 399" in rendered_mem
    assert "Event line 0\n" not in rendered_mem
    assert rendered_mem.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # Chat & event prompts stay compact and include status + latest message
    assert "Low fuel warning." in event_prompt(EVENT_MESSAGES, max_chars=1200)
    assert "Find the nearest tritium carrier." in chat_prompt(MESSAGES, max_chars=1200)
    assert "<tools>" in complex_tool_prompt(MESSAGES, TOOLS, max_chars=2000)

    # Parse XML and JSON <tool_call> blocks, ignoring unknown tools and stripping <think>
    xml_raw = (
        "<think>reasoning</think>"
        "<tool_call>\n<function=web_search_agent>\n<parameter=query>\nnearest tritium\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=unknownTool></function>\n</tool_call>"
    )
    text, calls = parse_qwen_tool_calls(xml_raw, TOOLS)
    assert text is None and calls == [{"name": "web_search_agent", "arguments": {"query": "nearest tritium"}}]

    json_raw = '<tool_call>{"name": "landingGearToggle", "arguments": {"action": "deploy"}}</tool_call>'
    text, calls = parse_qwen_tool_calls(json_raw, TOOLS)
    assert text is None and calls == [{"name": "landingGearToggle", "arguments": {"action": "deploy"}}]

    text, calls = parse_qwen_tool_calls("<think>hmm</think>All systems nominal.<|im_end|>", TOOLS)
    assert text == "All systems nominal." and calls is None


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
        confident_call=True, confident_tool=None,
        stage="low_confidence", prompt_tokens=10, output_tokens=2, completion="",
    )

    text, calls, usage = model.generate(MESSAGES, TOOLS, "auto")
    assert text is None and calls is not None and len(calls) == 1
    assert calls[0].id == "call_remote_99"
    assert calls[0].function.name == "web_search_agent"
    assert usage.model_name == "gpt-4.1-mini"
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (25, 11, 36)

    body = json.loads(requests[0].content)
    assert body["messages"] == MESSAGES
    assert [t["function"]["name"] for t in body["tools"]] == ["landingGearToggle", "web_search_agent"]
    assert body["tool_choice"] == "required"
    assert body["temperature"] == 0.7
    assert body["reasoning_effort"] == "medium"

    # When exact tool is also known, HTTP body sets tool_choice to that specific function
    model._router.predict.return_value = SimpleNamespace(
        kind="hint", decision="web_search_agent", confident_non_call=False,
        confident_call=True, confident_tool="web_search_agent",
        stage="accepted", prompt_tokens=10, output_tokens=3, completion="",
    )
    model.generate(MESSAGES, TOOLS, "auto")
    assert json.loads(requests[1].content)["tool_choice"] == {
        "type": "function", "function": {"name": "web_search_agent"},
    }

    bad_model = make_model(
        fallback_llm_enabled=True,
        fallback_llm_base_url="http://local.test/v1",
        fallback_llm_model="bad-model",
    )
    with pytest.raises(LLMError, match="Model not found"):
        bad_model.generate(MESSAGES, None)


def test_plugin_on_chat_stop_closes_router_and_fallback_client(entrypoint):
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
