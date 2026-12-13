"""Uncached Typed-DSL inference with independent closed and open confidence gates."""
import hashlib
import json
from dataclasses import dataclass
from math import exp, isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Literal

from .codec import NAME_ONLY, Policy, TRIAGE_NON_CALLS, TRIAGE_TOKENS, parse, prompt, schemas
from .context_rag import ContextRetrievalResult, ContextRetriever
from .feedback import prompt as feedback_prompt
from .head import DEFAULT_MIN_CONFIDENCE, GateV3
from .local_chat import (
    action_response_prompt,
    chat_prompt,
    clean_plain_text,
    complex_tool_prompt,
    event_prompt,
    grounded_qa_prompt,
    latest_qa_question,
    memory_prompt,
    parse_qwen_tool_calls,
)
from .native import NativeBridge
from .retrieval import DEFAULT_EMBEDDER, Retriever, load_encoder, load_lookup_json


_FROM_FREEZE = object()
MODEL_FILE = "model-q4_k_m.gguf"
ROUTER_ADAPTER_FILE = "router-adapter.gguf"
RESPONSE_ADAPTER_FILE = "response-adapter.gguf"
QA_ADAPTER_FILE = "qa-adapter.gguf"
EVENT_ADAPTER_FILE = "event-adapter.gguf"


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
    confident_non_call: bool = False
    confident_call: bool = False
    confident_tool: str | None = None
    triage_class: str = "uncertain"
    triage_probs: dict[str, float] | None = None
    call_for_action_prob: float = 0.0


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


def _packaged_adapter(model_path, freeze_path, freeze, *, response=False, qa=False, event=False):
    if freeze_path is None:
        return None
    freeze_path = Path(freeze_path)
    model_path = Path(model_path)
    # Resolve the directories, since the staged GGUF itself can be symlinked.
    if model_path.name != MODEL_FILE or model_path.parent.resolve() != freeze_path.parent.resolve():
        return None
    key, expected_filename, label = (
        ("event_adapter", EVENT_ADAPTER_FILE, "event") if event
        else ("qa_adapter", QA_ADAPTER_FILE, "Q&A") if qa
        else ("response_adapter", RESPONSE_ADAPTER_FILE, "response") if response
        else ("router_adapter", ROUTER_ADAPTER_FILE, "routing")
    )
    digest_key = f"{key}_sha256"
    verify_digest = response or qa or event
    filename = freeze.get(key)
    if filename is None and (not event or key not in freeze):
        if verify_digest and digest_key in freeze:
            raise ValueError(f"Missing filename for the packaged {label} adapter")
        return None
    if filename != expected_filename:
        raise ValueError(f"Unexpected filename for the packaged {label} adapter")
    path = freeze_path.with_name(filename)
    if not path.is_file():
        raise FileNotFoundError(f"Missing packaged {label} adapter: {path}")
    if verify_digest:
        if not (expected := freeze.get(digest_key)):
            raise ValueError(f"Missing SHA-256 for the packaged {label} adapter")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"{path}: expected SHA-256 {expected}, got {digest}")
    return path


class ActionRouter:
    def __init__(self, model_path, lookup_path, encoder_dir=None, native_dir=None,
                 freeze_path=None, *, embedder_path=None, adapter_path=None, response_adapter_path=None,
                 qa_adapter_path=None, event_adapter_path=None, min_confidence=None, device="auto",
                 n_gpu_layers=-1, n_threads=4, n_ctx=4096, shortlist_limit=10,
                 exclude_exact=False, verbose=False, open_string_tools=None,
                 open_min_confidence=None, max_open_tokens=None, require_verbatim=None,
                 min_neighbor_sim=_FROM_FREEZE, blocked_open_tools=None,
                 triage_mode=None, action_min_confidence=None,
                 closed_qa_min_confidence=None, open_qa_min_confidence=None):
        self.min_confidence = _resolve_min_confidence(freeze_path, min_confidence)
        freeze = (json.loads(Path(freeze_path).read_text(encoding="utf-8"))
                  if freeze_path is not None and Path(freeze_path).is_file() else {})
        self.triage_mode = freeze.get("triage_mode", "v4") if triage_mode is None else triage_mode
        self.action_min_confidence = float(
            freeze.get("action_min_confidence", 0.85) if action_min_confidence is None else action_min_confidence
        )
        self.closed_qa_min_confidence = float(
            freeze.get("closed_qa_min_confidence", 0.70) if closed_qa_min_confidence is None else closed_qa_min_confidence
        )
        self.open_qa_min_confidence = float(
            freeze.get("open_qa_min_confidence", 0.70) if open_qa_min_confidence is None else open_qa_min_confidence
        )
        self.policy = Policy(
            open_string_tools=freeze.get("open_string_tools") if open_string_tools is None else open_string_tools,
            max_string_len=freeze.get("max_string_len", 160),
            blocked_open_tools=freeze.get("blocked_open_tools", NAME_ONLY) if blocked_open_tools is None
            else blocked_open_tools,
            max_depth=freeze.get("max_depth", 4),
            max_items=freeze.get("max_items", 16),
            max_additional_properties=freeze.get("max_additional_properties", 16),
        )
        self.open_min_confidence = float(freeze.get("c_open", -0.45) if open_min_confidence is None
                                         else open_min_confidence)
        self.max_open_tokens = freeze.get("max_open_tokens", 64) if max_open_tokens is None else max_open_tokens
        self.require_verbatim = (freeze.get("require_verbatim", True) if require_verbatim is None
                                 else require_verbatim)
        self.min_neighbor_sim = (freeze.get("min_neighbor_sim", 0.82) if min_neighbor_sim is _FROM_FREEZE
                                 else min_neighbor_sim)
        if not isfinite(self.open_min_confidence) or self.open_min_confidence > 0:
            raise ValueError("open_min_confidence must be finite and non-positive")
        if type(self.max_open_tokens) is not int or self.max_open_tokens < 1:
            raise ValueError("max_open_tokens must be a positive integer")
        if self.min_neighbor_sim is not None and not -1 <= self.min_neighbor_sim <= 1:
            raise ValueError("min_neighbor_sim must be between -1 and 1 or None")
        if adapter_path is None:
            adapter_path = _packaged_adapter(model_path, freeze_path, freeze)
        if response_adapter_path is None:
            response_adapter_path = _packaged_adapter(model_path, freeze_path, freeze, response=True)
        if qa_adapter_path is None:
            qa_adapter_path = _packaged_adapter(model_path, freeze_path, freeze, qa=True)
        if event_adapter_path is None:
            event_adapter_path = _packaged_adapter(model_path, freeze_path, freeze, event=True)
        if embedder_path is None:
            embedder_path = encoder_dir if encoder_dir is not None else Path(model_path).parent / DEFAULT_EMBEDDER
        if native_dir is None:
            native_dir = Path(__file__).resolve().parents[1] / "native"
        supports = load_lookup_json(lookup_path)
        self.shortlist_limit = shortlist_limit
        self.exclude_exact = exclude_exact
        self._lock = Lock()
        self._triage_token_ids: list[int] | None = None
        self.encoder = load_encoder(embedder_path, native_dir=native_dir, threads=n_threads,
                                    device="cpu", verbose=verbose)
        try:
            self.retriever = Retriever(supports, self.encoder)
            qa_thresh = freeze.get("qa_answerability_threshold")
            qa_kwargs = {"mode": "hybrid", "top_k": int(freeze.get("qa_top_k", 5))}
            if qa_thresh is not None:
                qa_kwargs["answerable_threshold"] = float(qa_thresh)
            self.context_retriever = ContextRetriever(self.encoder, **qa_kwargs)
            self.native = NativeBridge(model_path, native_dir, threads=n_threads,
                                       n_gpu_layers=n_gpu_layers, device=device, n_ctx=n_ctx,
                                       verbose=verbose, adapter_path=adapter_path,
                                       response_adapter_path=response_adapter_path,
                                       qa_adapter_path=qa_adapter_path, event_adapter_path=event_adapter_path)
        except BaseException:
            self._close_encoder()
            raise

    def predict(self, tools: list[dict[str, Any]], utterance: str) -> RouteResult:
        started = perf_counter()
        if not tools or not utterance.strip():
            return RouteResult(None, "fallback", 1.0, 0, 0, 0, "empty_input",
                               (perf_counter() - started) * 1000, [], "", confident_non_call=True)
        with self._lock:
            return self._predict(tools, utterance, started)

    def _predict(self, tools, utterance, started):
        tools, neighbors = self.retriever.select(
            utterance, tools, self.shortlist_limit, exclude_exact=self.exclude_exact,
            min_neighbor_sim=self.min_neighbor_sim, policy=self.policy,
        )
        tools = sorted(tools, key=lambda tool: tool["function"]["name"])
        offered = schemas(tools)
        names = list(offered)
        k = len(offered)

        self.native.prefill(prompt(tools, utterance, neighbors, self.policy, triage_mode=self.triage_mode))
        prompt_tokens = self.native.position

        triage_probs: dict[str, float] | None = None
        call_for_action_prob = 0.0
        if getattr(self.native, "_has_token_logprobs", False):
            if self._triage_token_ids is None:
                literals = TRIAGE_TOKENS if self.triage_mode == "v5" else ("CALL", "F")
                self._triage_token_ids = [int(self.native.tokens(token)[0]) for token in literals]
            lps = self.native.token_logprobs(self._triage_token_ids)
            if self.triage_mode == "v5":
                triage_probs = {name: exp(min(0.0, lp)) for name, lp in zip(TRIAGE_TOKENS, lps, strict=True)}
                call_for_action_prob = min(1.0, triage_probs["CALL"] + triage_probs["ACTION"])
            else:
                triage_probs = {"CALL": exp(min(0.0, lps[0])), "FALLBACK": exp(min(0.0, lps[1]))}
                call_for_action_prob = triage_probs["CALL"]

        def _resolve_triage(stage, decision, is_conf_call):
            if self.triage_mode == "v5" and triage_probs is not None:
                if decision is not None or call_for_action_prob >= self.action_min_confidence:
                    return "action"
                ctx_p = triage_probs["CONTEXT"]
                chat_p = triage_probs["CHAT"]
                unk_p = triage_probs["UNKNOWN"]
                if ctx_p >= self.closed_qa_min_confidence and ctx_p > max(chat_p, unk_p, call_for_action_prob):
                    return "closed_qa"
                if chat_p >= self.open_qa_min_confidence and chat_p > max(ctx_p, unk_p, call_for_action_prob):
                    return "open_qa"
                return "uncertain"
            if decision is not None or is_conf_call:
                return "action"
            return "uncertain"

        def finish(
            stage, decision=None, confidence=0.0, completion="", output_tokens=0,
            *, confident_call=False, confident_tool=None,
        ):
            kind = "fallback" if decision is None else "hint" if isinstance(decision, str) else "call"
            triage_cls = _resolve_triage(stage, decision, confident_call)
            if self.triage_mode == "v5":
                confident_call = confident_call or (triage_cls == "action")
                non_call = (
                    kind == "fallback"
                    and triage_cls in {"closed_qa", "open_qa"}
                )
            else:
                non_call = (
                    kind == "fallback"
                    and stage in {"token0_fallback", "fallback"}
                    and confidence >= self.min_confidence
                )
            return RouteResult(decision, kind, confidence, k, prompt_tokens, output_tokens, stage,
                               (perf_counter() - started) * 1000, names, completion,
                               confident_non_call=non_call,
                               confident_call=confident_call,
                               confident_tool=confident_tool,
                               triage_class=triage_cls,
                               triage_probs=triage_probs,
                               call_for_action_prob=call_for_action_prob)

        grammar = self.native.compile(tools, self.policy, triage_mode=self.triage_mode)
        gate = GateV3(offered, self.policy, min_confidence=self.min_confidence,
                      open_min_confidence=self.open_min_confidence, max_open_tokens=self.max_open_tokens,
                      require_verbatim=self.require_verbatim)
        result = self.native.generate(grammar, limit=192,
                                      abort=gate.abort_checker, need_masked=False)
        completion, output_tokens = result.completion, len(result.ids)
        token0_non_call = result.aborted in {
            "token0_fallback", "token0_action", "token0_context", "token0_chat", "token0_unknown",
        }
        if token0_non_call:
            confidence = exp(min(0.0, result.samples[0].raw_logprob)) if result.samples else 0.0
        else:
            confidence = gate.confidence if result.ids else 0.0

        is_confident_call = (
            not token0_non_call
            and gate.call_logprob is not None
            and gate.call_confidence >= self.min_confidence
        )
        if self.triage_mode == "v5" and call_for_action_prob >= self.action_min_confidence:
            is_confident_call = True
        resolved_name = gate.resolved_tool_name(completed=not result.aborted)
        confident_tool = (
            resolved_name
            if is_confident_call and not token0_non_call and resolved_name is not None and gate.name_confidence >= self.min_confidence
            else None
        )

        if result.aborted:
            return finish(
                result.aborted, confidence=confidence, completion=completion, output_tokens=output_tokens,
                confident_call=is_confident_call, confident_tool=confident_tool,
            )

        try:
            decision = parse(completion, offered, self.policy)
        except ValueError:
            decision = None
        if decision is None:
            is_non_call = completion == "FALLBACK" or completion in TRIAGE_NON_CALLS
            stage = completion.lower() if is_non_call else "schema_fallback"
            return finish(
                stage, confidence=confidence, completion=completion, output_tokens=output_tokens,
                confident_call=is_confident_call if not is_non_call or completion == "ACTION" else False,
                confident_tool=confident_tool if not is_non_call else None,
            )

        if reason := gate.reject(decision, utterance):
            return finish(
                reason, confidence=confidence, completion=completion, output_tokens=output_tokens,
                confident_call=is_confident_call, confident_tool=confident_tool,
            )

        accepted_tool = decision if isinstance(decision, str) else decision["name"]
        return finish(
            "accepted", decision, confidence, completion, output_tokens,
            confident_call=True, confident_tool=accepted_tool,
        )

    def feedback(self, messages: list[dict]) -> str:
        rendered = feedback_prompt(messages)
        with self._lock:
            response = self.native.feedback(rendered).strip()
        if not response or any(marker in response for marker in ("<|", "<think", "<tool_call", "<function=")):
            raise RuntimeError("The model did not return a plain-text tool reply")
        return response

    def _complete_fitted(
        self, build_prompt, *, limit: int = 256, temperature: float = 0.6, complete=None,
    ) -> tuple[str, int, int]:
        n_ctx = getattr(self.native, "n_ctx", 4096) or 4096
        max_prompt_tokens = max(128, n_ctx - limit)
        max_chars = max(600, max_prompt_tokens * 3)
        rendered = build_prompt(max_chars)
        with self._lock:
            for _ in range(4):
                if len(self.native.tokens(rendered)) <= max_prompt_tokens:
                    break
                max_chars = max(400, max_chars // 2)
                rendered = build_prompt(max_chars)
            if complete is None:
                complete = self.native.complete
            return complete(rendered, limit=limit, temperature=temperature)

    def complete_chat(self, messages: list[dict], *, limit: int = 256) -> tuple[str, int, int]:
        raw, prompt_tokens, output_tokens = self._complete_fitted(
            lambda budget: chat_prompt(messages, max_chars=budget), limit=limit, temperature=0.6,
        )
        return clean_plain_text(raw), prompt_tokens, output_tokens

    def retrieve_context(self, messages: list[dict]) -> ContextRetrievalResult:
        latest = latest_qa_question(messages)
        if latest is None:
            return ContextRetrievalResult((), 0, 0.0, False)
        index, question = latest
        # The retriever uses the final user message as its query.
        if index != len(messages) - 1 or not isinstance(messages[index].get("content"), str):
            messages = [*messages[:index], *messages[index + 1:], {"role": "user", "content": question}]
        with self._lock:
            return self.context_retriever.retrieve(messages)

    def answer_context_qa(
        self, messages: list[dict], retrieval_result: ContextRetrievalResult | None = None,
        *, limit: int = 192, temperature: float = 0.3,
    ) -> tuple[str, int, int, ContextRetrievalResult]:
        if retrieval_result is None:
            retrieval_result = self.retrieve_context(messages)
        rendered = grounded_qa_prompt(messages, [hit.section.text for hit in retrieval_result.chunks])
        with self._lock:
            complete = self.native.qa if self.native.has_qa_adapter else self.native.complete
            raw, prompt_tokens, output_tokens = complete(rendered, limit=limit, temperature=temperature)
        return clean_plain_text(raw), prompt_tokens, output_tokens, retrieval_result

    def complete_event(
        self, messages: list[dict], *, limit: int = 192, temperature: float = 0.5,
    ) -> tuple[str, int, int]:
        complete = self.native.event if self.native.has_event_adapter else self.native.complete
        raw, prompt_tokens, output_tokens = self._complete_fitted(
            lambda budget: event_prompt(messages, max_chars=budget),
            limit=limit, temperature=temperature, complete=complete,
        )
        return clean_plain_text(raw), prompt_tokens, output_tokens

    def complete_memory(self, messages: list[dict], *, limit: int = 256) -> tuple[str, int, int]:
        raw, prompt_tokens, output_tokens = self._complete_fitted(
            lambda budget: memory_prompt(messages, max_chars=budget), limit=limit, temperature=0.3,
        )
        return clean_plain_text(raw), prompt_tokens, output_tokens

    def complete_action_response(self, messages: list[dict], *, limit: int = 256) -> tuple[str, int, int]:
        raw, prompt_tokens, output_tokens = self._complete_fitted(
            lambda budget: action_response_prompt(messages, max_chars=budget), limit=limit, temperature=0.5,
        )
        return clean_plain_text(raw), prompt_tokens, output_tokens

    def complete_complex_tool(
        self,
        messages: list[dict],
        tools: list[dict[str, Any]],
        utterance: str = "",
        *,
        limit: int = 256,
    ) -> tuple[str | None, list[dict[str, Any]] | None, int, int]:
        selected = tools
        if utterance.strip() and self.shortlist_limit and len(tools) > self.shortlist_limit:
            selected, _ = self.retriever.select(
                utterance, tools, self.shortlist_limit, exclude_exact=self.exclude_exact,
                min_neighbor_sim=self.min_neighbor_sim, policy=self.policy,
            )
        raw, prompt_tokens, output_tokens = self._complete_fitted(
            lambda budget: complex_tool_prompt(messages, selected, max_chars=budget),
            limit=limit,
            temperature=0.2,
        )
        text, calls = parse_qwen_tool_calls(raw, selected)
        return text, calls, prompt_tokens, output_tokens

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
