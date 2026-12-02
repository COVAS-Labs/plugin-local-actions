"""Uncached Typed-DSL inference with continuous K-normalized confidence gates."""
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Literal

from .codec import parse, prompt, schemas
from .head import DEFAULT_FREEZE, Head, abort_checker, call_cutoff_fn, features, gate_value, head_cutoff_fn
from .native import NativeBridge
from .retrieval import Retriever, StaticEncoder, load_lookup_json


@dataclass
class RouteResult:
    decision: dict[str, Any] | str | None
    kind: Literal["call", "hint", "fallback"]
    head_prob: float
    active_k: int
    prompt_tokens: int
    output_tokens: int
    stage: str
    latency_ms: float
    shortlist_names: list[str]
    completion: str


class ActionRouter:
    def __init__(self, model_path, head_path, lookup_path, encoder_dir, native_dir,
                 freeze_path=None, *, device="auto", n_gpu_layers=-1, n_threads=4,
                 n_ctx=4096, shortlist_limit=10, k_max=10.0, verbose=False):
        if not isfinite(k_max) or k_max < 2:
            raise ValueError("k_max must be finite and at least 2")
        self.freeze = (DEFAULT_FREEZE if freeze_path is None
                       else json.loads(Path(freeze_path).read_text(encoding="utf-8")))
        self.head = Head(json.loads(Path(head_path).read_text(encoding="utf-8")))
        self.retriever = Retriever(load_lookup_json(lookup_path), StaticEncoder.load(encoder_dir))
        self.shortlist_limit = shortlist_limit
        self.k_max = k_max
        self._lock = Lock()
        self.native = NativeBridge(model_path, native_dir, threads=n_threads,
                                   n_gpu_layers=n_gpu_layers, device=device, n_ctx=n_ctx,
                                   verbose=verbose)

    def predict(self, tools: list[dict[str, Any]], utterance: str) -> RouteResult:
        started = perf_counter()
        if not tools or not utterance.strip():
            return RouteResult(None, "fallback", 0.0, 0, 0, 0, "empty_input",
                               (perf_counter() - started) * 1000, [], "")
        with self._lock:
            return self._predict(tools, utterance, started)

    def _predict(self, tools, utterance, started):
        tools, neighbors = self.retriever.select(utterance, tools, self.shortlist_limit)
        tools = sorted(tools, key=lambda tool: tool["function"]["name"])
        offered = schemas(tools)
        names = list(offered)
        k = len(offered)
        dyn_head = head_cutoff_fn(k, self.freeze["head_law"], self.k_max)
        gates = {
            "call": {
                "signal": "min_name_arg_logprob",
                "family": "raw",
                "cutoff": call_cutoff_fn(k, self.freeze["call_law"], self.k_max),
            },
            "hint": self.freeze["hint_policy"],
        }
        hidden = self.native.prefill(prompt(tools, utterance, neighbors))
        prompt_tokens = self.native.position
        probability = self.head(hidden)

        def finish(stage, decision=None, completion="", output_tokens=0):
            kind = "fallback" if decision is None else "hint" if isinstance(decision, str) else "call"
            return RouteResult(decision, kind, probability, k, prompt_tokens, output_tokens, stage,
                               (perf_counter() - started) * 1000, names, completion)

        if probability < dyn_head:
            return finish("head_rejected")

        grammar = self.native.compile(tools)
        result = self.native.generate(grammar, abort=abort_checker(offered, gates), need_masked=False)
        completion, output_tokens = result.completion, len(result.ids)
        if result.aborted:
            return finish(result.aborted, completion=completion, output_tokens=output_tokens)
        decision = parse(completion, offered)
        if decision is None:
            stage = "fallback" if completion == "FALLBACK" else "schema_fallback"
            return finish(stage, completion=completion, output_tokens=output_tokens)

        evidence = features(probability, completion, result.pieces,
                            [sample.raw_logprob for sample in result.samples],
                            result.samples[0].raw_margin)
        policy = gates["hint" if isinstance(decision, str) else "call"]
        if policy["cutoff"] is None or gate_value(evidence, policy) < policy["cutoff"]:
            return finish("gate_rejected", completion=completion, output_tokens=output_tokens)
        return finish("accepted", decision, completion, output_tokens)

    def close(self):
        with self._lock:
            self.native.close()
