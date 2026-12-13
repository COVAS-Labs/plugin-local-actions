"""Offline tests for V5 fallback forwarding and grounded local Q&A."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


PLUGIN_DIR = Path(__file__).resolve().parents[1]
R1 = PLUGIN_DIR.parent / "training-data" / "context-qa" / "releases" / "r1"
PASSAGE = "# Location\nStarSystem: Sol"
QUESTION = "Where are we?"
MESSAGES = [
    {"role": "system", "content": "You are COVAS."},
    {"role": "user", "content": PASSAGE},
    {"role": "user", "content": QUESTION},
]
TOOLS = [{
    "type": "function",
    "function": {"name": "setMap", "parameters": {"type": "object", "properties": {}}},
}]


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.syspath_prepend(str(PLUGIN_DIR))
    from router_runtime import engine

    return engine


@pytest.fixture
def entrypoint(monkeypatch):
    monkeypatch.syspath_prepend(str(PLUGIN_DIR.parent / "covas-next" / "src"))
    spec = importlib.util.spec_from_file_location("action_router_v5_tests", PLUGIN_DIR / "cn-plugin-action-router.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "list_devices", Mock(return_value=[]))
    return module


@pytest.fixture
def make_model(entrypoint, engine, tmp_path):
    def create(triage, *, has_fallback=True, confident_call=False, confident_tool=None, mode="v5", **settings):
        result = engine.RouteResult(
            None, "fallback", 0.9, 1, 23, 1, "token0", 2.0, ["setMap"], "",
            confident_non_call=triage in {"closed_qa", "open_qa"},
            confident_call=confident_call, confident_tool=confident_tool, triage_class=triage,
        )
        router = Mock(spec=engine.ActionRouter, triage_mode=mode)
        router.predict.return_value = result
        router.complete_chat.return_value = ("Local chat.", 30, 5)
        model = entrypoint.ActionRouterLLMModel(tmp_path, {
            "fallback_llm_enabled": has_fallback,
            "fallback_llm_model": "offline-fallback",
            **settings,
        })
        model._router = router
        fallback = Mock()
        fallback.generate.return_value = ("Fallback reply.", None, object())
        model._fallback_llm = fallback
        return model, router, fallback

    return create


@pytest.mark.parametrize(("confident_call", "name", "choice"), [
    (False, None, "required"),
    (True, None, "required"),
    (True, "setMap", {"type": "function", "function": {"name": "setMap"}}),
    (True, "unoffered", "required"),
])
def test_v5_action_forwards_tool_choice(make_model, confident_call, name, choice):
    model, router, fallback = make_model(
        "action", confident_call=confident_call, confident_tool=name,
        local_complex_tool_calls=True, local_chat_responses=True,
    )
    messages = [*MESSAGES[:-1], {"role": "user", "content": "Close the map."}]
    assert model.generate(messages, TOOLS, "auto")[0] == "Fallback reply."
    router.predict.assert_called_once_with(TOOLS, "Close the map.")
    fallback.generate.assert_called_once_with(messages, tools=TOOLS, tool_choice=choice)
    router.complete_complex_tool.assert_not_called()
    router.retrieve_context.assert_not_called()


@pytest.mark.parametrize(("answerable", "has_fallback", "closed_qa", "chat", "expected"), [
    (True, True, True, False, "We are in Sol."),
    (True, True, False, True, "We are in Sol."),
    (True, True, False, False, "Fallback reply."),
    (False, True, True, True, "Fallback reply."),
    (False, False, True, False, "I can't confirm our location, Commander."),
    (False, False, False, True, "I can't confirm our location, Commander."),
])
def test_closed_qa_routes_by_answerability(make_model, engine, answerable, has_fallback, closed_qa, chat, expected):
    model, router, fallback = make_model(
        "closed_qa", has_fallback=has_fallback, local_closed_qa=closed_qa, local_chat_responses=chat,
    )
    retrieval = engine.ContextRetrievalResult((), 200, 0.9 if answerable else 0.1, answerable)
    router.retrieve_context.return_value = retrieval
    router.answer_context_qa.return_value = (expected, 82, 9, retrieval)

    reply, calls, usage = model.generate(MESSAGES, TOOLS, "auto")

    assert (reply, calls) == (expected, None)
    router.retrieve_context.assert_called_once_with(MESSAGES)
    router.complete_chat.assert_not_called()
    if expected == "Fallback reply.":
        router.answer_context_qa.assert_not_called()
        fallback.generate.assert_called_once_with(MESSAGES, tools=TOOLS, tool_choice="auto")
    else:
        router.answer_context_qa.assert_called_once_with(MESSAGES, retrieval)
        fallback.generate.assert_not_called()
        assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (82, 9, 91)


@pytest.mark.parametrize(("triage", "chat", "expected"), [
    ("open_qa", False, "Fallback reply."),
    ("open_qa", True, "Local chat."),
    ("uncertain", False, "Fallback reply."),
    ("uncertain", True, "Fallback reply."),
])
def test_non_action_triage_never_forces_a_tool(make_model, triage, chat, expected):
    model, router, fallback = make_model(
        triage, local_chat_responses=chat, local_complex_tool_calls=True,
    )
    assert model.generate(MESSAGES, TOOLS, "auto")[0] == expected
    router.retrieve_context.assert_not_called()
    router.complete_complex_tool.assert_not_called()
    if expected == "Local chat.":
        router.complete_chat.assert_called_once_with(MESSAGES)
        fallback.generate.assert_not_called()
    else:
        router.complete_chat.assert_not_called()
        fallback.generate.assert_called_once_with(MESSAGES, tools=TOOLS, tool_choice="auto")


def test_uncertain_without_fallback_uses_opt_in_chat_or_dismisses(make_model, entrypoint):
    model, router, fallback = make_model("uncertain", has_fallback=False)
    with pytest.raises(entrypoint.LLMError, match=entrypoint.DISMISSED_NO_FALLBACK_ERROR):
        model.generate(MESSAGES, TOOLS, "auto")
    model.local_chat_responses = True
    assert model.generate(MESSAGES, TOOLS, "auto")[0] == "Local chat."
    router.complete_chat.assert_called_once_with(MESSAGES)
    fallback.generate.assert_not_called()


def test_closed_qa_generation_failure_escalates(make_model, engine):
    model, router, fallback = make_model("closed_qa", local_closed_qa=True)
    router.retrieve_context.return_value = engine.ContextRetrievalResult((), 200, 0.9, True)
    router.answer_context_qa.side_effect = RuntimeError("native generation failed")
    assert model.generate(MESSAGES, TOOLS, "auto")[0] == "Fallback reply."
    fallback.generate.assert_called_once_with(MESSAGES, tools=TOOLS, tool_choice="auto")


def test_v5_preserves_caller_required_choice(make_model):
    model, router, fallback = make_model("open_qa", local_chat_responses=True)
    assert model.generate(MESSAGES, TOOLS, "required")[0] == "Fallback reply."
    fallback.generate.assert_called_once_with(MESSAGES, tools=TOOLS, tool_choice="required")
    router.complete_chat.assert_not_called()


def test_v4_keeps_confident_non_call_chat(make_model):
    model, router, fallback = make_model("open_qa", mode="v4", local_chat_responses=True)
    assert model.generate(MESSAGES, TOOLS, "auto")[0] == "Local chat."
    router.complete_chat.assert_called_once_with(MESSAGES)
    router.retrieve_context.assert_not_called()
    fallback.generate.assert_not_called()


def test_settings_offer_closed_qa_and_hide_adapter_from_model_choices(entrypoint, monkeypatch, tmp_path):
    monkeypatch.setattr(entrypoint, "PLUGIN_DIR", tmp_path)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / entrypoint.MODEL_FILE).touch()
    (model_dir / entrypoint.QA_ADAPTER_FILE).touch()
    assert entrypoint._discover_model_files(model_dir) == [entrypoint.MODEL_FILE]
    manifest = entrypoint.PluginManifest((PLUGIN_DIR / "manifest.json").read_text(encoding="utf-8"))
    plugin = entrypoint.ActionRouterPlugin(manifest)
    grid = next(grid for grid in plugin.model_providers[0]["settings_config"] if grid["key"] == "local_tasks")
    assert [(field["key"], field["default_value"]) for field in grid["fields"]
            if field["key"] == "local_closed_qa"] == [("local_closed_qa", True)]


@pytest.mark.parametrize("empty_context", [False, True])
def test_grounded_prompt_matches_r1_training_bytes(engine, empty_context):
    with (R1 / "annotations.jsonl").open(encoding="utf-8") as source:
        annotation = next(
            row for line in source if (row := json.loads(line))["split"] == "train"
            and (row["context"] == ["(no relevant context found)"]) == empty_context
        )
    with (R1 / "train.jsonl").open(encoding="utf-8") as source:
        expected = next(row["prompt"] for line in source if (row := json.loads(line))["id"] == annotation["id"])
    system_block = expected.removeprefix("<|im_start|>system\n").split("<|im_end|>", 1)[0]
    persona, _ = system_block.rsplit("\n\n", 1)
    messages = [
        {"role": "system", "content": persona},
        {"role": "user", "content": "Earlier dialogue should be excluded."},
        {"role": "user", "content": annotation["query"]},
    ]
    passages = [] if empty_context else annotation["context"]
    assert engine.grounded_qa_prompt(messages, passages).encode("utf-8") == expected.encode("utf-8")


def test_grounded_prompt_budget_keeps_complete_passages_and_question(engine):
    expected = engine.grounded_qa_prompt(MESSAGES, [PASSAGE])
    rendition = engine.grounded_qa_prompt(MESSAGES, [PASSAGE, "oversized " * 300], max_chars=len(PASSAGE))
    assert rendition == expected


def write_model_freeze(engine, model_dir, freeze_path):
    pins = {"triage_mode": "v5"}
    for key, filename in (
        ("router_adapter", engine.ROUTER_ADAPTER_FILE),
        ("response_adapter", engine.RESPONSE_ADAPTER_FILE),
        ("qa_adapter", engine.QA_ADAPTER_FILE),
        ("event_adapter", engine.EVENT_ADAPTER_FILE),
    ):
        weights = filename.encode()
        (model_dir / filename).write_bytes(weights)
        pins[key] = filename
        pins[f"{key}_sha256"] = hashlib.sha256(weights).hexdigest()
    freeze_path.write_text(json.dumps(pins), encoding="utf-8")
    return pins


@pytest.mark.parametrize(("key", "label"), [
    ("router_adapter", "routing"), ("response_adapter", "response"),
    ("qa_adapter", "Q&A"), ("event_adapter", "event"),
])
@pytest.mark.parametrize(("problem", "error", "match"), [
    ("missing pin", ValueError, "Missing filename pin"),
    ("null pin", ValueError, "Missing filename pin"),
    ("wrong filename", ValueError, "Unexpected filename"),
    ("missing digest", ValueError, "Missing SHA-256"),
    ("missing file", FileNotFoundError, "Missing packaged"),
    ("tampered file", ValueError, "expected SHA-256"),
])
def test_router_construction_requires_pinned_adapters(engine, tmp_path, key, label, problem, error, match):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    freeze = tmp_path / "freeze.json"
    pins = write_model_freeze(engine, model_dir, freeze)
    adapter = model_dir / pins[key]
    if problem == "missing pin":
        del pins[key]
    elif problem == "null pin":
        pins[key] = None
    elif problem == "wrong filename":
        pins[key] = "alternate.gguf"
    elif problem == "missing digest":
        del pins[f"{key}_sha256"]
    elif problem == "missing file":
        adapter.unlink()
    elif problem == "tampered file":
        adapter.write_bytes(b"tampered adapter")
    freeze.write_text(json.dumps(pins), encoding="utf-8")

    with pytest.raises(error, match=match) as exc:
        engine.ActionRouter(model_dir / engine.MODEL_FILE, tmp_path / "lookup.json", freeze_path=freeze)
    assert label in str(exc.value) or adapter.name in str(exc.value)


def test_engine_shares_encoder_reuses_retrieval_and_uses_qa_adapter(engine, monkeypatch, tmp_path):
    from router_runtime.context_rag import ContextSection, RetrievedChunk

    encoder = Mock()
    encoder.encode.side_effect = lambda texts: np.ones((len(texts), 2), dtype=np.float32)
    native = Mock(_has_token_logprobs=True, position=50)
    native.tokens.return_value = [1]
    native.qa.return_value = ("<think>reasoning</think>We are in Sol.<|im_end|>", 80, 7)
    bridge = Mock(return_value=native)
    monkeypatch.setattr(engine, "load_encoder", Mock(return_value=encoder))
    monkeypatch.setattr(engine, "NativeBridge", bridge)
    lookup = tmp_path / "lookup.json"
    lookup.write_text("[]", encoding="utf-8")
    freeze = tmp_path / "freeze.json"
    write_model_freeze(engine, tmp_path, freeze)
    router = engine.ActionRouter(
        tmp_path / engine.MODEL_FILE, lookup, freeze_path=freeze, device="cpu", n_gpu_layers=0,
    )
    try:
        assert bridge.call_args.kwargs["qa_adapter_path"] == tmp_path / engine.QA_ADAPTER_FILE
        assert router.triage_mode == "v5"
        assert router.context_retriever.encoder is router.retriever.encoder is encoder
        assert (router.context_retriever.mode, router.context_retriever.top_k) == ("hybrid", 5)
        chunk = RetrievedChunk(ContextSection("status:Location", PASSAGE, "user"), 0.9, 0.9)
        retrieval = engine.ContextRetrievalResult((chunk,), 200, 0.9, True)
        router.context_retriever.retrieve = Mock(return_value=retrieval)

        assert router.retrieve_context(MESSAGES) is retrieval
        assert router.answer_context_qa(MESSAGES, retrieval) == ("We are in Sol.", 80, 7, retrieval)
        router.context_retriever.retrieve.assert_called_once_with(MESSAGES)
        expected_prompt = engine.grounded_qa_prompt(MESSAGES, [PASSAGE])
        native.qa.assert_called_once_with(expected_prompt, limit=192, temperature=0.3)
        native.complete.assert_not_called()

        assert router.answer_context_qa(MESSAGES, limit=25, temperature=0.1)[3] is retrieval
        assert router.context_retriever.retrieve.call_count == 2
        native.qa.assert_called_with(expected_prompt, limit=25, temperature=0.1)

        event = {"role": "user", "content": "[Game Event, now] Dropped from supercruise."}
        assert router.retrieve_context([*MESSAGES, event]) is retrieval
        router.context_retriever.retrieve.assert_called_with([*MESSAGES[:-1], event, MESSAGES[-1]])

        native.token_logprobs.return_value = [-7.0, -0.02, -7.0, -7.0, -7.0]
        native.generate.return_value = SimpleNamespace(completion="ACTION", ids=[1], samples=[], aborted="token0_action")
        decision = router.predict(TOOLS, "Close the map.")
        assert decision.kind == "fallback"
        assert decision.triage_class == "action"
        assert decision.confident_call and decision.confident_tool is None
        assert native.token_logprobs.call_args.args == ([1] * 5,)
        assert native.compile.call_args.kwargs == {"triage_mode": router.triage_mode}
    finally:
        router.close()
