"""Uncached Typed-DSL inference with a single semantic confidence threshold."""
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Literal

from .codec import parse, prompt, schemas
from .feedback import prompt as feedback_prompt
from .head import DEFAULT_MIN_CONFIDENCE, abort_checker, call_confidence
from .native import NativeBridge
from .retrieval import DEFAULT_EMBEDDER, Retriever, load_encoder, load_lookup_json


@dataclass
class RouteResult:
    decision: dict[str, Any] | str | None
    kind: Literal["call", "hint", "fallback"]
    confidence: float
    active_k: int
    prompt_tokens: int
    output_tokens: int
    stage: str
    latency_ms: float
    shortlist_names: list[str]
    completion: str


def _resolve_min_confidence(freeze_path, min_confidence) -> float:
    if min_confidence is not None:
        value = float(min_confidence)
    elif freeze_path is not None and Path(freeze_path).is_file():
        freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
        value = float(freeze.get("min_confidence", DEFAULT_MIN_CONFIDENCE))
    else:
        value = DEFAULT_MIN_CONFIDENCE
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("min_confidence must be finite and between 0.0 and 1.0")
    return value


def _packaged_adapter(model_path, freeze_path):
    if freeze_path is None:
        return None
    freeze_path = Path(freeze_path)
    model_path = Path(model_path)
    # Resolve the directories, since the staged GGUF itself can be symlinked.
    if (model_path.name != "model-q4_k_m.gguf"
            or model_path.parent.resolve() != freeze_path.parent.resolve()
            or not freeze_path.is_file()):
        return None
    filename = json.loads(freeze_path.read_text(encoding="utf-8")).get("router_adapter")
    if filename is not None:
        if filename != "router-adapter.gguf":
            raise ValueError("Unexpected filename for the packaged routing adapter")
        path = freeze_path.with_name(filename)
        if not path.is_file():
            raise FileNotFoundError(f"Missing packaged routing adapter: {path}")
        return path
    return None


class ActionRouter:
    def __init__(self, model_path, lookup_path, encoder_dir=None, native_dir=None,
                 freeze_path=None, *, embedder_path=None, adapter_path=None, min_confidence=None, device="auto",
                 n_gpu_layers=-1, n_threads=4, n_ctx=4096, shortlist_limit=10,
                 exclude_exact=False, verbose=False):
        self.min_confidence = _resolve_min_confidence(freeze_path, min_confidence)
        if adapter_path is None:
            adapter_path = _packaged_adapter(model_path, freeze_path)
        if embedder_path is None:
            embedder_path = encoder_dir if encoder_dir is not None else Path(model_path).parent / DEFAULT_EMBEDDER
        if native_dir is None:
            native_dir = Path(__file__).resolve().parents[1] / "native"
        supports = load_lookup_json(lookup_path)
        self.shortlist_limit = shortlist_limit
        self.exclude_exact = exclude_exact
        self._lock = Lock()
        self.encoder = load_encoder(embedder_path, native_dir=native_dir, threads=n_threads,
                                    device="cpu", verbose=verbose)
        try:
            self.retriever = Retriever(supports, self.encoder)
            self.native = NativeBridge(model_path, native_dir, threads=n_threads,
                                       n_gpu_layers=n_gpu_layers, device=device, n_ctx=n_ctx,
                                       verbose=verbose, adapter_path=adapter_path)
        except BaseException:
            self._close_encoder()
            raise

    def predict(self, tools: list[dict[str, Any]], utterance: str) -> RouteResult:
        started = perf_counter()
        if not tools or not utterance.strip():
            return RouteResult(None, "fallback", 0.0, 0, 0, 0, "empty_input",
                               (perf_counter() - started) * 1000, [], "")
        with self._lock:
            return self._predict(tools, utterance, started)

    def _predict(self, tools, utterance, started):
        tools, neighbors = self.retriever.select(
            utterance, tools, self.shortlist_limit, exclude_exact=self.exclude_exact,
        )
        tools = sorted(tools, key=lambda tool: tool["function"]["name"])
        offered = schemas(tools)
        names = list(offered)
        k = len(offered)

        self.native.prefill(prompt(tools, utterance, neighbors))
        prompt_tokens = self.native.position

        def finish(stage, decision=None, confidence=0.0, completion="", output_tokens=0):
            kind = "fallback" if decision is None else "hint" if isinstance(decision, str) else "call"
            return RouteResult(decision, kind, confidence, k, prompt_tokens, output_tokens, stage,
                               (perf_counter() - started) * 1000, names, completion)

        grammar = self.native.compile(tools)
        result = self.native.generate(grammar, abort=abort_checker(self.min_confidence), need_masked=False)
        completion, output_tokens = result.completion, len(result.ids)
        confidence = call_confidence(result.pieces, [sample.raw_logprob for sample in result.samples])

        if result.aborted:
            return finish(result.aborted, confidence=confidence, completion=completion, output_tokens=output_tokens)

        decision = parse(completion, offered)
        if decision is None:
            stage = "fallback" if completion == "FALLBACK" else "schema_fallback"
            return finish(stage, confidence=confidence, completion=completion, output_tokens=output_tokens)

        if confidence < self.min_confidence:
            return finish("low_confidence", confidence=confidence, completion=completion, output_tokens=output_tokens)

        return finish("accepted", decision, confidence, completion, output_tokens)

    def feedback(self, messages: list[dict]) -> str:
        rendered = feedback_prompt(messages)
        with self._lock:
            response = self.native.feedback(rendered).strip()
        if not response or any(marker in response for marker in ("<|", "<think", "<tool_call", "<function=")):
            raise RuntimeError("The model did not return a plain-text tool reply")
        return response

    def _close_encoder(self):
        close = getattr(self.encoder, "close", None)
        if callable(close):
            close()

    def close(self):
        with self._lock:
            try:
                self.native.close()
            finally:
                self._close_encoder()
