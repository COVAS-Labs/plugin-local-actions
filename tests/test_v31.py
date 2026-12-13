"""Regression coverage for the current routing policy and pinned assets."""
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    return SimpleNamespace(**{
        name: import_module(f"router_runtime.{name}")
        for name in ("codec", "grammar", "head", "retrieval")
    })


def offer(name, fields, required=()):
    return {"function": {"name": name, "parameters": {
        "type": "object", "properties": fields, "required": list(required),
    }}}


@pytest.mark.parametrize("name", ["plotToTarget", "plotToTargetBuggy", "web_search_agent",
                                 "remember_memories", "getVisuals"])
def test_open_tools_and_individual_kill_switch(runtime, name):
    codec = runtime.codec
    tool = offer(name, {"destination": {"type": "string"}}, ["destination"])
    offered = codec.schemas([tool])
    policy = codec.DEFAULT
    call = {"name": name, "arguments": {"destination": 'Sol "A" \\ β'}}
    encoded = codec.encode(call, offered, policy)
    assert codec.parse(encoded, offered, policy) == call
    compiled = runtime.grammar.compile_grammar([tool], policy)
    assert "{1,160}" in compiled and "destination=" in compiled
    for invalid in ("", "x" * 161, "a\x7fb", "a\nb", "a\ud800b"):
        assert codec.parse(f"CALL {name} destination=" + json.dumps(invalid), offered, policy) is None
    assert codec.parse(f"CALL {name} destination=Sol", offered, policy) is None
    disabled = codec.Policy(blocked_open_tools={name})
    assert codec.parse(f"CALL {name}", offered, disabled) == name
    assert codec.parse(encoded, offered, disabled) is None
    assert "hint-only" in codec.prompt([tool], "request", [], disabled)
    assert "destination=" not in runtime.grammar.compile_grammar([tool], disabled)


def test_plot_requires_destination_or_clear(runtime):
    codec = runtime.codec
    tool = offer("plotToTarget", {"system": {"type": "string"}, "clear_nav_route": {"type": "boolean"}})
    offered = codec.schemas([tool])
    for args in ("", " clear_nav_route=false"):
        assert codec.parse("CALL plotToTarget" + args, offered, codec.DEFAULT) is None
    for args in (" clear_nav_route=true", ' system="Sol"', ' clear_nav_route=false system="Sol"'):
        assert codec.parse("CALL plotToTarget" + args, offered, codec.DEFAULT)["name"] == "plotToTarget"


def test_decoupled_gate(runtime):
    offered = runtime.codec.schemas([offer("web_search_agent", {
        "flag": {"type": "boolean"},
        "query": {"type": "string"},
    })])
    tracker = runtime.head.SemanticSpanTrackerV3(offered)
    assert tracker.feed(b"CALL") == {"prefix"}
    assert tracker.feed(b" web_search_agent flag=true query=\"\xce") >= {
        "name", "closed_value", "open_string_value",
    }
    assert tracker.feed(b"\xb2\"") == {"open_string_value"}
    assert tracker.open_fields == {"query"}

    def feed(gate, logprobs):
        samples = []
        for piece, lp in zip((b"CALL", b" web_search_agent flag=true", b' query="Sol', b'"'), logprobs):
            samples.append(SimpleNamespace(raw_logprob=lp))
            if reason := gate.abort_checker(piece, samples):
                return reason
        return None

    decision = {"name": "web_search_agent", "arguments": {"flag": True, "query": "Sol"}}
    gate = runtime.head.GateV3(offered)
    assert feed(gate, [-0.05, -0.07, -0.6, -0.1]) is None
    assert gate.sum_closed_sem0_logprob == pytest.approx(-0.12)
    assert gate.open_mean_logprob == pytest.approx({"query": -0.35})
    assert gate.reject(decision, "Look up Sol") is None
    assert gate.reject(decision, "Look up SOL") == "nonverbatim_open_value"
    assert feed(runtime.head.GateV3(offered), [-0.05, -0.25, 0, 0]) == "low_confidence"
    assert feed(runtime.head.GateV3(offered, max_open_tokens=1), [0, 0, 0, 0]) == "too_many_open_tokens"
    gate = runtime.head.GateV3(offered)
    assert feed(gate, [0, 0, -0.5, -0.5]) is None
    assert gate.reject(decision, "Sol") == "low_open_confidence"
    gate = runtime.head.GateV3(offered, require_verbatim=False)
    assert feed(gate, [0, 0, 0, 0]) is None
    assert gate.reject(decision, "Look it up") is None


def test_gate_tracks_call_and_tool_name_certainty(runtime):
    offered = runtime.codec.schemas([
        offer("web_search_agent", {"query": {"type": "string"}}),
        offer("fireWeapons", {"duration": {"type": "number"}, "repetitions": {"type": "integer"}}),
    ])

    def run(pieces, logprobs):
        gate = runtime.head.GateV3(offered)
        samples = []
        aborted = None
        for piece, lp in zip(pieces, logprobs, strict=True):
            samples.append(SimpleNamespace(raw_logprob=lp))
            if aborted := gate.abort_checker(piece, samples):
                break
        return gate, aborted

    # Certain call, uncertain which tool (aborted mid-name)
    gate, aborted = run((b"CALL", b" web_search", b"_agent"), (-0.02, -0.5, -0.01))
    assert aborted == "low_confidence"
    assert gate.call_confidence >= 0.82
    assert gate.name_confidence < 0.82
    assert gate.resolved_tool_name(completed=False) is None

    # Certain call and certain tool, uncertain numeric argument -> exact tool known
    gate, aborted = run((b"CALL", b" fireWeapons", b" duration=", b"2.5"), (-0.01, -0.02, -0.01, -0.8))
    assert aborted is None
    assert gate.call_confidence >= 0.82 and gate.name_confidence >= 0.82
    assert gate.resolved_tool_name(completed=True) == "fireWeapons"
    assert gate.reject({"name": "fireWeapons", "arguments": {"duration": 2.5}}, "fire") == "low_open_confidence"

    # Uncertain even at token 0
    gate, aborted = run((b"CALL", b" fireWeapons"), (-0.5, -0.01))
    assert aborted == "low_confidence"
    assert gate.call_confidence < 0.82
    assert gate.resolved_tool_name(completed=False) is None

    # Token-0 FALLBACK is never a confident call
    gate, aborted = run((b"FALLBACK",), (-0.01,))
    assert aborted == "token0_fallback"
    assert gate.call_confidence == 0.0
    assert gate.resolved_tool_name(completed=False) is None


def test_neighbor_threshold_protects_shortlist_and_prompt(runtime):
    retrieval = runtime.retrieval

    class Encoder:
        def encode(self, texts):
            vectors = {"query": [1, 0], "hit": [0.8, 0.6], "a: ": [1, 0], "b: ": [0, 1]}
            return np.array([vectors[t] for t in texts]).reshape(-1, 2)

    tools = [offer("a", {}), offer("b", {})]
    support = retrieval.make_support("hit", {"name": "b", "arguments": {}})
    router = retrieval.Retriever([support], Encoder())
    empty = retrieval.Retriever([], Encoder())
    selected, neighbors = router.select("query", tools, limit=1, min_neighbor_sim=0.82)
    baseline, _ = empty.select("query", tools, limit=1, min_neighbor_sim=0.82)
    assert runtime.codec.dump(selected) == runtime.codec.dump(baseline)
    assert neighbors == []
    assert router.select("query", tools, limit=1, min_neighbor_sim=None) == ([tools[1]], [support])
    assert router.select("hit", tools, limit=1, min_neighbor_sim=0.82) == ([tools[1]], [support])


def test_frozen_release_assets(monkeypatch, tmp_path):
    freeze = json.loads((ROOT / "model/freeze.json").read_text())
    assert freeze["version"] == "top2-dsl-v5-triage-q4-lora"
    assert freeze["triage_mode"] == "v5"
    assert [freeze[key] for key in ("min_confidence", "action_min_confidence",
                                    "closed_qa_min_confidence", "open_qa_min_confidence",
                                    "c_open", "max_open_tokens",
                                    "require_verbatim", "min_neighbor_sim", "max_string_len")] == [
        0.82, 0.5, 0.7, 0.7, -0.45, 64, True, 0.82, 160,
    ]
    assert freeze["blocked_open_tools"] == ["textMessage", "generate_overlay_ui"]
    assert freeze["model_filename"] == "qwen35-0.8b-base-q4_k_m.gguf"
    assert freeze["router_adapter_filename"] == "router-adapter-v5-f16.gguf"
    assert freeze["router_adapter"] == "router-adapter.gguf"
    assert freeze["router_adapter_source"] == "lucaelin/qwen35-0.8b-action-router-gguf"
    assert freeze["router_adapter_revision"] == "a672c163a3074031480372154e3bb47c70794321"
    assert freeze["response_adapter_filename"] == "qwen35-toolresponse-r3-epoch-1-f16.gguf"
    assert freeze["response_adapter"] == "response-adapter.gguf"
    assert freeze["response_adapter_source"] == "lucaelin/qwen35-0.8b-action-router-gguf"
    assert freeze["response_adapter_revision"] == "db19329df51aa68b882765d38c5335a291783917"
    assert freeze["qa_adapter_filename"] == "qwen35-context-qa-r1-epoch-2-f16.gguf"
    assert freeze["qa_adapter"] == "qa-adapter.gguf"
    assert freeze["qa_adapter_source"] == "lucaelin/qwen35-0.8b-action-router-gguf"
    assert freeze["qa_adapter_revision"] == "a672c163a3074031480372154e3bb47c70794321"
    assert freeze["event_adapter_filename"] == "qwen35-event-reactions-r1-epoch-2-f16.gguf"
    assert freeze["event_adapter"] == "event-adapter.gguf"
    assert freeze["event_adapter_source"] == "lucaelin/qwen35-0.8b-action-router-gguf"
    assert freeze["event_adapter_revision"] == "a672c163a3074031480372154e3bb47c70794321"
    assert freeze["model_sha256"] == "9d9375eab4aa9d89aedfaf2a26304e86712425948b8448af45314764686052ce"
    assert freeze["router_adapter_sha256"] == "24fbd4bbb7ddf881c9633b5e7cd8e630f283f89815a7ef9c4a777a3241c41968"
    assert freeze["response_adapter_sha256"] == "728c5cd917643bcc7c8dbefa4eea518af65ac42df136c6fb77f4f3240c371dea"
    assert freeze["qa_adapter_sha256"] == "85877416a93b28e36aa447001e09cb592ebaeed2f4ac76fc82e9df830ea189c8"
    assert freeze["event_adapter_sha256"] == "d5b32028c4887873b5d856b5166eba0932d6f16a9813546232d46108258ebf78"
    assert freeze["embedder_sha256"] == "25155b89638e501ac33495fa278d551d7545e1e2f62722a499bba1f064c080f2"
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    verify = import_module("stage_local_assets").verify
    for key, filename in (("model", "model-q4_k_m.gguf"), ("router_adapter", freeze["router_adapter"]),
                          ("response_adapter", freeze["response_adapter"]),
                          ("qa_adapter", freeze["qa_adapter"]),
                          ("event_adapter", freeze["event_adapter"]),
                          ("embedder", freeze["embedder"])):
        path = ROOT / "model" / filename
        if path.is_file():
            verify(path, freeze[f"{key}_sha256"])
    corrupt = tmp_path / "corrupt.gguf"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="expected SHA-256"):
        verify(corrupt, freeze["model_sha256"])
