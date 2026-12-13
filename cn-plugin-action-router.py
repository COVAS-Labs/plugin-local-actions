"""Local Qwen3.5 Typed-DSL action router plugin for COVAS:NEXT."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Any, List
from weakref import WeakSet

if TYPE_CHECKING:
    from lib.Logger import ModelUsageStats, log
else:
    try:
        from lib.Logger import ModelUsageStats, log
    except ImportError:
        from lib.Logger import log

        class ModelUsageStats:  # type: ignore[no-redef]
            def __init__(
                self,
                input_tokens: int | None = None,
                output_tokens: int | None = None,
                total_tokens: int | None = None,
                cached_tokens: int | None = None,
                reasoning_tokens: int | None = None,
                provider: str | None = None,
                model_name: str | None = None,
                response_ms: float | None = None,
                output_chars: int | None = None,
            ):
                self.input_tokens = input_tokens
                self.output_tokens = output_tokens
                self.total_tokens = total_tokens
                self.cached_tokens = cached_tokens
                self.reasoning_tokens = reasoning_tokens
                self.provider = provider
                self.model_name = model_name
                self.response_ms = response_ms
                self.output_chars = output_chars

from lib.Models import LLMError, LLMModel, OpenAILLMModel
from lib.PluginBase import PluginBase, PluginManifest
from lib.PluginSettingDefinitions import (
    ConditionSetting,
    ModelProviderDefinition,
    NumericalSetting,
    ParagraphSetting,
    PluginSettings,
    SelectOption,
    SelectSetting,
    SettingCondition,
    SettingsElement,
    SettingsGrid,
    TextSetting,
    ToggleSetting,
)

PLUGIN_DIR = Path(__file__).absolute().parent

if __package__:
    from .router_runtime.codec import _permits_open_text, schemas as tool_schemas
    from .router_runtime.engine import (
        ActionRouter, DEFAULT_EMBEDDER, EVENT_ADAPTER_FILE, MODEL_FILE, QA_ADAPTER_FILE,
        RESPONSE_ADAPTER_FILE, ROUTER_ADAPTER_FILE,
    )
    from .router_runtime.head import DEFAULT_MIN_CONFIDENCE
    from .router_runtime.local_chat import (
        MEMORY_CREATION_SUBSTRING,
        SYNTHETIC_PREFIXES,
        content_text as _content_text,
        is_memory_creation_request,
    )
    from .router_runtime.native import list_devices
else:
    sys.path.insert(0, str(PLUGIN_DIR))
    try:
        from router_runtime.codec import _permits_open_text, schemas as tool_schemas
        from router_runtime.engine import (
            ActionRouter, DEFAULT_EMBEDDER, EVENT_ADAPTER_FILE, MODEL_FILE, QA_ADAPTER_FILE,
            RESPONSE_ADAPTER_FILE, ROUTER_ADAPTER_FILE,
        )
        from router_runtime.head import DEFAULT_MIN_CONFIDENCE
        from router_runtime.local_chat import (
            MEMORY_CREATION_SUBSTRING,
            SYNTHETIC_PREFIXES,
            content_text as _content_text,
            is_memory_creation_request,
        )
        from router_runtime.native import list_devices
    finally:
        sys.path.pop(0)

FALLBACK_LLM_BASE_URL = "https://api.openai.com/v1"
DISMISSED_NO_FALLBACK_ERROR = "Request dismissed, fallback LLM not configured"
FALLBACK_LLM_REASONING_EFFORTS = (
    ("default", "Default (omit parameter)"),
    ("none", "None"),
    ("minimal", "Minimal"),
    ("low", "Low"),
    ("medium", "Medium"),
    ("high", "High"),
    ("xhigh", "Extra high"),
)
LOCAL_CLOSED_QA_SETTING = (
    "local_closed_qa",
    "Closed Q&A — let the small model answer factual status/context questions locally using compressed context RAG (recommended when Q&A adapter is installed)",
    False,
)
LOCAL_TASK_SETTINGS = (
    (
        "local_simple_tool_calls",
        "Simple tool calls — let the small model execute simple requests for a specific action (recommended)",
        True,
    ),
    (
        "local_complex_tool_calls",
        "Complex tool calls — let the small model handle complex requests or execute complex actions including text messages, route plotting, web search, and memory retrieval (not recommended)",
        False,
    ),
    (
        "local_action_responses",
        "Action responses — let the small model generate in-character responses after the use of an action (recommended)",
        True,
    ),
    (
        "local_chat_responses",
        "Chat responses — let the small model respond to complex queries or chat (not recommended)",
        False,
    ),
    LOCAL_CLOSED_QA_SETTING,
    (
        "local_event_reactions",
        "Event reactions — let the small model react in character to important in-game, external, and quest events (recommended when event adapter is installed)",
        False,
    ),
    (
        "local_memory_creation",
        "Memory creation — let the small model summarize events for entry into the logbook (not recommended)",
        False,
    ),
)
ADAPTER_FILES = (ROUTER_ADAPTER_FILE, RESPONSE_ADAPTER_FILE, QA_ADAPTER_FILE, EVENT_ADAPTER_FILE)
DEFAULT_THREADS = max(1, (os.cpu_count() or 4) // 2)


def _is_complex_tool(name: str, schema: dict[str, Any] | None) -> bool:
    return isinstance(schema, dict) and _permits_open_text(schema)


def _fallback_tool_choice(result: Any, original_tool_choice: Any, offered_names: set[str]) -> Any:
    if original_tool_choice not in (None, "auto"):
        return original_tool_choice
    confident_tool = getattr(result, "confident_tool", None)
    if confident_tool is None:
        kind = getattr(result, "kind", None)
        decision = getattr(result, "decision", None)
        if kind == "hint" and isinstance(decision, str):
            confident_tool = decision
        elif kind == "call" and isinstance(decision, dict) and isinstance(decision.get("name"), str):
            confident_tool = decision["name"]
    if isinstance(confident_tool, str) and confident_tool in offered_names:
        return {"type": "function", "function": {"name": confident_tool}}
    if getattr(result, "confident_call", False) or (
        getattr(result, "kind", None) == "fallback" and getattr(result, "triage_class", None) == "action"
    ):
        return "required"
    return original_tool_choice


def _user_text(message: dict) -> str | None:
    text = _content_text(message).strip()
    if not text or text.startswith(SYNTHETIC_PREFIXES):
        return None
    if text.startswith("# ") and "\n" in text:
        return None
    return text


def extract_latest_user_utterance(messages: list[dict]) -> str | None:
    for message in reversed(messages):
        role = message.get("role")
        if role in ("assistant", "tool"):
            return None
        if role == "user" and (text := _user_text(message)):
            return text
    return None


def _latest_tool_result_index(messages: list[dict]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        role = message.get("role")
        if role == "tool":
            return index
        if role == "assistant" or (role == "user" and _user_text(message)):
            return None
    return None


def _tool_call_id(call: Any) -> str | None:
    call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
    return call_id if isinstance(call_id, str) and call_id.strip() else None


def _trailing_tool_call_ids(messages: list[dict], result_index: int) -> list[str]:
    ids: list[str] = []
    for index in range(result_index, -1, -1):
        message = messages[index]
        role = message.get("role")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id.strip():
                ids.append(call_id)
        elif role == "assistant" or (role == "user" and _user_text(message)):
            break
    return ids


def _feedback_messages(messages: list[dict], result_index: int) -> list[dict] | None:
    result = messages[result_index]
    call_id = result.get("tool_call_id")
    content = _content_text(result)
    if not isinstance(call_id, str) or not call_id.strip() or not content.strip():
        return None

    for index in range(result_index - 1, -1, -1):
        message = messages[index]
        role = message.get("role")
        if role == "user" and _user_text(message):
            return None
        if role == "assistant":
            break
    else:
        return None

    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return None
    matches = [call for call in calls if isinstance(call, dict) and call.get("id") == call_id]
    if len(matches) != 1:
        return None
    function = matches[0].get("function")
    if not isinstance(function, dict):
        return None
    name, arguments = function.get("name"), function.get("arguments")
    if not isinstance(name, str) or not name.strip() or not isinstance(arguments, str):
        return None
    try:
        if not isinstance(json.loads(arguments), dict):
            return None
    except ValueError:
        return None

    preceding = messages[:index]
    user = extract_latest_user_utterance(preceding)
    system = next(
        (text for item in preceding if item.get("role") == "system"
         and (text := _content_text(item).strip())),
        None,
    )
    feedback = []
    if system:
        feedback.append({"role": "system", "content": system})
    if user:
        feedback.append({"role": "user", "content": user})
    return feedback + [
        {"role": "assistant", "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": name, "arguments": arguments},
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": content},
    ]


def _discover_model_files(model_dir: Path) -> list[str]:
    try:
        return sorted(
            path.name for path in model_dir.iterdir()
            if path.name not in (DEFAULT_EMBEDDER, *ADAPTER_FILES)
            and path.suffix.lower() == ".gguf" and path.is_file()
        )
    except OSError:
        return []


def _select_setting(key: str, label: str, default: str, options: list[SelectOption]) -> SelectSetting:
    return SelectSetting(
        key=key, label=label, type="select", readonly=False, placeholder=None,
        default_value=default, select_options=options, multi_select=False,
    )


def _number_setting(
    key: str, label: str, default: int | float, minimum: int | float, maximum: int | float, step: int | float = 1,
) -> NumericalSetting:
    return NumericalSetting(
        key=key, label=label, type="number", readonly=False, placeholder=None,
        default_value=default, min_value=minimum, max_value=maximum, step=step,
    )


def _text_setting(settings: dict[str, Any], key: str, default: str) -> str:
    value = settings.get(key)
    return default if value is None else str(value)


def _int_setting(settings: dict[str, Any], key: str, default: int) -> int:
    value = settings.get(key, default)
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float_setting(settings: dict[str, Any], key: str, default: float) -> float:
    value = settings.get(key, default)
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _bool_setting(settings: dict[str, Any], key: str, default: bool) -> bool:
    value = settings.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return default


class ActionRouterLLMModel(LLMModel):
    def __init__(self, plugin_dir: str | Path, settings: dict[str, Any]):
        super().__init__("qwen3.5-0.8b-action-router", provider_name="action-router")
        self.plugin_dir = Path(plugin_dir)
        self.settings = dict(settings)
        self.local_simple_tool_calls = _bool_setting(settings, "local_simple_tool_calls", True)
        self.local_complex_tool_calls = _bool_setting(settings, "local_complex_tool_calls", False)
        self.local_action_responses = _bool_setting(settings, "local_action_responses", True)
        self.local_chat_responses = _bool_setting(settings, "local_chat_responses", False)
        closed_qa_key, _, closed_qa_default = LOCAL_CLOSED_QA_SETTING
        self.local_closed_qa = _bool_setting(settings, closed_qa_key, closed_qa_default)
        self.local_event_reactions = _bool_setting(settings, "local_event_reactions", False)
        self.local_memory_creation = _bool_setting(settings, "local_memory_creation", False)
        self.fallback_llm_enabled = _bool_setting(settings, "fallback_llm_enabled", False)
        self._router: ActionRouter | None = None
        self._fallback_llm: OpenAILLMModel | None = None
        self._fallback_call_ids: dict[str, None] = {}
        self._lock = Lock()

    def _load_router(self) -> ActionRouter:
        settings = self.settings
        device = str(settings.get("device") or "auto")
        visible_devices = str(settings.get("vulkan_visible_devices") or "").strip()
        if device == "cpu":
            os.environ.pop("GGML_VK_VISIBLE_DEVICES", None)
        elif device == "vulkan" and visible_devices:
            os.environ["GGML_VK_VISIBLE_DEVICES"] = visible_devices
            if visible_devices.isdigit():
                device = f"Vulkan{visible_devices}"

        model_dir = self.plugin_dir / "model"
        model_path = model_dir / Path(str(settings.get("model_file") or MODEL_FILE)).name
        if model_path.name in ADAPTER_FILES:
            model_path = model_dir / MODEL_FILE
        if not model_path.is_file():
            model_files = _discover_model_files(model_dir)
            if len(model_files) == 1:
                model_path = model_dir / model_files[0]

        min_confidence = max(0.0, min(1.0, _float_setting(settings, "min_confidence", DEFAULT_MIN_CONFIDENCE)))
        policy_kwargs: dict[str, Any] = (
            {"open_string_tools": None, "blocked_open_tools": frozenset()}
            if self.local_complex_tool_calls
            else {"open_string_tools": frozenset()}
        )
        return ActionRouter(
            model_path=model_path,
            lookup_path=self.plugin_dir / str(settings.get("lookup_file") or "lookup.json"),
            embedder_path=model_dir / DEFAULT_EMBEDDER,
            native_dir=self.plugin_dir / "native",
            freeze_path=model_dir / "freeze.json",
            min_confidence=min_confidence,
            device=device,
            n_gpu_layers=_int_setting(settings, "n_gpu_layers", -1),
            n_threads=_int_setting(settings, "n_threads", DEFAULT_THREADS),
            n_ctx=_int_setting(settings, "n_ctx", 4096),
            shortlist_limit=_int_setting(settings, "shortlist_limit", 10),
            verbose=_bool_setting(settings, "verbose", False),
            **policy_kwargs,
        )

    def _get_router(self) -> ActionRouter:
        with self._lock:
            if self._router is None:
                self._router = self._load_router()
            return self._router

    def _tool_call(self, name: str, arguments: dict[str, Any], index: int) -> Any:
        payload = {
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }
        try:
            from openai.types.chat import ChatCompletionMessageFunctionToolCall
        except ImportError:
            return payload
        return ChatCompletionMessageFunctionToolCall.model_validate(payload)

    def _usage(
        self, started_at: float, output_text: str | None, input_tokens: int = 0, output_tokens: int = 0,
    ) -> ModelUsageStats:
        return ModelUsageStats(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            provider=self.provider_name,
            model_name=self.model_name,
            response_ms=(perf_counter() - started_at) * 1000,
            output_chars=len(output_text) if output_text is not None else None,
        )

    def _has_fallback_llm(self) -> bool:
        if not self.fallback_llm_enabled:
            return False
        base_url = _text_setting(self.settings, "fallback_llm_base_url", FALLBACK_LLM_BASE_URL).strip()
        model_name = _text_setting(self.settings, "fallback_llm_model", "").strip()
        return bool(base_url and model_name)

    def _load_fallback_llm(self) -> OpenAILLMModel:
        base_url = _text_setting(self.settings, "fallback_llm_base_url", FALLBACK_LLM_BASE_URL).strip()
        model_name = _text_setting(self.settings, "fallback_llm_model", "").strip()
        if not base_url or not model_name:
            raise LLMError(DISMISSED_NO_FALLBACK_ERROR)
        api_key = _text_setting(self.settings, "fallback_llm_api_key", "").strip() or "-"
        temperature = max(0.0, min(2.0, _float_setting(self.settings, "fallback_llm_temperature", 1.0)))
        reasoning_effort = _text_setting(self.settings, "fallback_llm_reasoning_effort", "default").strip() or "default"
        return OpenAILLMModel(
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            provider_name=self.provider_name,
        )

    def _call_fallback_llm(
        self,
        messages: List[dict],
        tools: List[dict] | None = None,
        tool_choice: Any = None,
    ) -> tuple[str | None, List[Any] | None, ModelUsageStats]:
        with self._lock:
            if self._fallback_llm is None:
                self._fallback_llm = self._load_fallback_llm()
            fallback = self._fallback_llm
        text, calls, usage = fallback.generate(messages, tools=tools, tool_choice=tool_choice)
        if calls:
            with self._lock:
                for call in calls:
                    call_id = _tool_call_id(call)
                    if call_id:
                        self._fallback_call_ids.pop(call_id, None)
                        self._fallback_call_ids[call_id] = None
                        if len(self._fallback_call_ids) > 64:
                            self._fallback_call_ids.pop(next(iter(self._fallback_call_ids)))
        return text, calls, usage

    def _fallback_or_dismiss(
        self,
        messages: List[dict],
        tools: List[dict] | None = None,
        tool_choice: Any = None,
    ) -> tuple[str | None, List[Any] | None, ModelUsageStats]:
        if not self._has_fallback_llm():
            raise LLMError(DISMISSED_NO_FALLBACK_ERROR)
        return self._call_fallback_llm(messages, tools, tool_choice)

    def _run_local_text(
        self, kind: str, messages: List[dict], started_at: float,
    ) -> tuple[str, None, ModelUsageStats]:
        try:
            router = self._get_router()
            method = getattr(router, f"complete_{kind}")
            response, prompt_tokens, output_tokens = method(messages)
        except Exception as exc:
            raise LLMError(f"Action Router local {kind} generation failed: {exc}", exc) from exc
        if not isinstance(response, str) or not response.strip():
            raise LLMError(f"Action Router local {kind} generation returned an empty response")
        return response, None, self._usage(started_at, response, prompt_tokens, output_tokens)

    def _run_local_complex_tool(
        self,
        messages: List[dict],
        tools: List[dict],
        utterance: str,
        started_at: float,
    ) -> tuple[str | None, List[Any] | None, ModelUsageStats]:
        try:
            router = self._get_router()
            text, raw_calls, prompt_tokens, output_tokens = router.complete_complex_tool(messages, tools, utterance)
        except Exception as exc:
            raise LLMError(f"Action Router local complex tool generation failed: {exc}", exc) from exc
        if raw_calls:
            calls = []
            for index, item in enumerate(raw_calls):
                call = self._tool_call(item["name"], item.get("arguments") or {}, index=index)
                call_id = _tool_call_id(call)
                if call_id:
                    with self._lock:
                        self._fallback_call_ids.pop(call_id, None)
                calls.append(call)
            return None, calls, self._usage(started_at, None, prompt_tokens, output_tokens)
        if text:
            return text, None, self._usage(started_at, text, prompt_tokens, output_tokens)
        raise LLMError("Action Router local complex tool generation returned an empty response")

    def _run_closed_qa(
        self, router: ActionRouter, messages: List[dict], tools: List[dict],
        tool_choice: Any, started_at: float,
    ) -> tuple[str | None, List[Any] | None, ModelUsageStats]:
        try:
            retrieval = router.retrieve_context(messages)
            if (self.local_closed_qa or self.local_chat_responses) and (
                retrieval.pred_answerable or not self._has_fallback_llm()
            ):
                response, prompt_tokens, output_tokens, _ = router.answer_context_qa(messages, retrieval)
                if not isinstance(response, str) or not response.strip():
                    raise ValueError("Grounded Q&A returned an empty response")
                return response, None, self._usage(started_at, response, prompt_tokens, output_tokens)
        except Exception as exc:
            log("debug", f"Action Router grounded Q&A failed: {exc}")
            if not self._has_fallback_llm():
                raise LLMError(f"Action Router grounded Q&A failed: {exc}", exc) from exc
        return self._fallback_or_dismiss(messages, tools, tool_choice)

    def generate(
        self,
        messages: List[dict],
        tools: List[dict] | None = None,
        tool_choice: Any = None,
    ) -> tuple[str | None, List[Any] | None, ModelUsageStats]:
        started_at = perf_counter()

        # 1. Action responses (pending tool results)
        result_index = _latest_tool_result_index(messages)
        if result_index is not None:
            feedback = _feedback_messages(messages, result_index)
            trailing_ids = _trailing_tool_call_ids(messages, result_index)
            with self._lock:
                from_fallback = any(call_id in self._fallback_call_ids for call_id in trailing_ids)
            if from_fallback and self._has_fallback_llm():
                return self._call_fallback_llm(messages, tools, tool_choice)
            if not self.local_action_responses:
                return self._fallback_or_dismiss(messages, tools, tool_choice)
            if feedback is not None and len(trailing_ids) == 1:
                try:
                    router = self._get_router()
                    response = router.feedback(feedback)
                    if isinstance(response, str) and response.strip():
                        return response, None, self._usage(started_at, response)
                except Exception as exc:
                    log("debug", f"Action Router could not generate tool feedback: {exc}")
                    if self._has_fallback_llm():
                        return self._call_fallback_llm(messages, tools, tool_choice)
                    raise LLMError(f"Action Router action response failed: {exc}", exc) from exc
                if self._has_fallback_llm():
                    return self._call_fallback_llm(messages, tools, tool_choice)
                raise LLMError("Action Router action response returned an empty reply")
            if self._has_fallback_llm():
                return self._call_fallback_llm(messages, tools, tool_choice)
            return self._run_local_text("action_response", messages, started_at)

        # 2. Memory creation (identified by system prompt substring)
        if not tools and is_memory_creation_request(messages):
            if self.local_memory_creation:
                return self._run_local_text("memory", messages, started_at)
            return self._fallback_or_dismiss(messages, tools, tool_choice)

        utterance = extract_latest_user_utterance(messages)

        # 3. Event reactions (no fresh user utterance — game/external/quest events)
        if not utterance:
            if self.local_event_reactions:
                return self._run_local_text("event", messages, started_at)
            return self._fallback_or_dismiss(messages, tools, tool_choice)

        # 4. Pure chat (no tools offered or tool_choice="none")
        if not tools or tool_choice == "none":
            if self.local_chat_responses:
                return self._run_local_text("chat", messages, started_at)
            return self._fallback_or_dismiss(messages, tools, tool_choice)

        # 5. Forced tool_choice dict -> complex tool call
        if isinstance(tool_choice, dict):
            if not self.local_complex_tool_calls:
                return self._fallback_or_dismiss(messages, tools, tool_choice)
            forced_name = (tool_choice.get("function") or {}).get("name") if isinstance(tool_choice.get("function"), dict) else None
            forced_tools = [t for t in tools if (t.get("function") or {}).get("name") == forced_name] if forced_name else tools
            return self._run_local_complex_tool(messages, forced_tools or tools, utterance, started_at)

        # 6. Short-circuit if all local user-utterance categories are disabled
        if not (self.local_simple_tool_calls or self.local_complex_tool_calls
                or self.local_chat_responses or self.local_closed_qa):
            return self._fallback_or_dismiss(messages, tools, tool_choice)

        # 7. Run the local Typed-DSL router.
        try:
            router = self._get_router()
            result = router.predict(tools, utterance)
        except Exception as exc:
            raise LLMError(f"Action Router inference failed: {exc}", exc) from exc

        offered = tool_schemas(tools)
        offered_names = set(offered)

        if result.kind == "call" and isinstance(result.decision, dict):
            name = result.decision["name"]
            is_complex = _is_complex_tool(name, offered.get(name))
            if (is_complex and not self.local_complex_tool_calls) or (not is_complex and not self.local_simple_tool_calls):
                fallback_choice = _fallback_tool_choice(result, tool_choice, offered_names)
                return self._fallback_or_dismiss(messages, tools, fallback_choice)
            call = self._tool_call(name, result.decision.get("arguments") or {}, index=0)
            call_id = _tool_call_id(call)
            if call_id:
                with self._lock:
                    self._fallback_call_ids.pop(call_id, None)
            usage = self._usage(started_at, result.completion, result.prompt_tokens, result.output_tokens)
            return None, [call], usage

        if result.kind == "fallback" and getattr(router, "triage_mode", "v4") == "v5":
            triage_class = result.triage_class
            if triage_class == "action":
                fallback_choice = _fallback_tool_choice(result, tool_choice, offered_names)
                return self._fallback_or_dismiss(messages, tools, fallback_choice)
            if tool_choice == "required":
                return self._fallback_or_dismiss(messages, tools, tool_choice)
            if triage_class == "closed_qa":
                return self._run_closed_qa(router, messages, tools, tool_choice, started_at)
            if self.local_chat_responses and (
                triage_class == "open_qa" or not self._has_fallback_llm()
            ):
                return self._run_local_text("chat", messages, started_at)
            return self._fallback_or_dismiss(messages, tools, tool_choice)

        if getattr(result, "confident_non_call", False):
            log("debug", f"Action Router classified non-call (stage={result.stage}, confidence={getattr(result, 'confidence', 0.0):.3f})")
            if self.local_chat_responses:
                return self._run_local_text("chat", messages, started_at)
            return self._fallback_or_dismiss(messages, tools, tool_choice)

        if result.kind == "hint":
            log("debug", f"Action Router withheld hint {result.decision} (stage={result.stage})")
        else:
            log("debug", f"Action Router returned call fallback (stage={result.stage}, confidence={getattr(result, 'confidence', 0.0):.3f})")

        if self.local_complex_tool_calls:
            return self._run_local_complex_tool(messages, tools, utterance, started_at)
        fallback_choice = _fallback_tool_choice(result, tool_choice, offered_names)
        return self._fallback_or_dismiss(messages, tools, fallback_choice)

    def close(self) -> None:
        with self._lock:
            if self._router is not None:
                self._router.close()
                self._router = None
            if self._fallback_llm is not None:
                client = getattr(self._fallback_llm, "client", None)
                if client is not None and hasattr(client, "close"):
                    client.close()
                self._fallback_llm = None


class ActionRouterPlugin(PluginBase):
    def __init__(self, plugin_manifest: PluginManifest):
        super().__init__(plugin_manifest)
        self._models: WeakSet[ActionRouterLLMModel] = WeakSet()

        device_options: list[SelectOption] = [
            SelectOption(key="auto", label="Auto", value="auto", disabled=False),
            SelectOption(key="cpu", label="CPU only", value="cpu", disabled=False),
            SelectOption(key="vulkan", label="Vulkan auto", value="vulkan", disabled=False),
        ]
        device_options.extend(
            SelectOption(key=name, label=f"{name}: {description}", value=name, disabled=False)
            for name, description, _ in list_devices(os.path.join(PLUGIN_DIR, "native"))
            if name.startswith("Vulkan")
        )
        runtime_fields: list[SettingsElement] = []
        model_dir = PLUGIN_DIR / "model"
        model_files = _discover_model_files(model_dir)
        try:
            freeze = json.loads((model_dir / "freeze.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            freeze = {}
        show_closed_qa = isinstance(freeze, dict) and freeze.get("triage_mode") == "v5"
        if len(model_files) > 1:
            runtime_fields.append(
                _select_setting("model_file", "Model file", MODEL_FILE, [
                    SelectOption(key=name, label=name, value=name, disabled=False)
                    for name in model_files
                ])
            )
        runtime_fields.extend([
            _select_setting("device", "Device", "auto", device_options),
            TextSetting(
                key="vulkan_visible_devices", label="Vulkan visible devices", type="text",
                readonly=False, placeholder="0 or 1 or 0,1", default_value="",
                max_length=64, min_length=None, hidden=False,
            ),
            _number_setting("n_gpu_layers", "GPU layers (-1 = all)", -1, -1, 200),
            _number_setting("n_threads", "CPU threads", DEFAULT_THREADS, 1, 128),
            _number_setting("n_ctx", "Context size", 4096, 2048, 16384, 512),
        ])
        provider_settings = [
            SettingsGrid(key="runtime", label="Runtime", fields=runtime_fields),
            SettingsGrid(key="router", label="Router", fields=[
                _number_setting("shortlist_limit", "Tool shortlist size (0 = all)", 10, 0, 100),
                _number_setting("min_confidence", "Confidence threshold", DEFAULT_MIN_CONFIDENCE, 0.0, 1.0, 0.02),
                TextSetting(
                    key="lookup_file", label="Lookup JSON file", type="text", readonly=False,
                    placeholder=None, default_value="lookup.json", max_length=None,
                    min_length=None, hidden=False,
                ),
                ToggleSetting(
                    key="verbose", label="Verbose llama.cpp logs", type="toggle",
                    readonly=False, placeholder=None, default_value=False,
                ),
            ]),
            SettingsGrid(key="local_tasks", label="Local model tasks", fields=[
                ToggleSetting(
                    key=key, label=label, type="toggle",
                    readonly=False, placeholder=None, default_value=default,
                )
                for key, label, default in LOCAL_TASK_SETTINGS
                if show_closed_qa or key != LOCAL_CLOSED_QA_SETTING[0]
            ]),
            SettingsGrid(key="fallback_llm", label="Fallback LLM (OpenAI-compatible)", fields=[
                ToggleSetting(
                    key="fallback_llm_enabled", label="Enable fallback LLM", type="toggle",
                    readonly=False, placeholder=None, default_value=False,
                ),
                ConditionSetting(
                    key="fallback_llm_config",
                    type="condition",
                    condition=SettingCondition(
                        key="fallback_llm_enabled", operator="eq", value=True, default_show=False,
                    ),
                    fields=[
                        ParagraphSetting(
                            key="fallback_llm_about", label=None, type="paragraph", readonly=True, placeholder=None,
                            content=(
                                "Transparently handles any task category disabled above (as well as follow-ups "
                                "to fallback-initiated tool calls) with full tools and conversation history. "
                                "If no fallback LLM is configured, disabled categories are dismissed."
                            ),
                        ),
                        TextSetting(
                            key="fallback_llm_base_url", label="Base URL", type="text", readonly=False,
                            placeholder="https://api.openai.com/v1 or http://localhost:1234/v1",
                            default_value=FALLBACK_LLM_BASE_URL, max_length=None, min_length=None, hidden=False,
                        ),
                        TextSetting(
                            key="fallback_llm_api_key", label="API key", type="text", readonly=False,
                            placeholder="Optional for local endpoints", default_value="",
                            max_length=None, min_length=None, hidden=True,
                        ),
                        TextSetting(
                            key="fallback_llm_model", label="Model name", type="text", readonly=False,
                            placeholder="Model ID served by your endpoint", default_value="",
                            max_length=None, min_length=None, hidden=False,
                        ),
                        _number_setting("fallback_llm_temperature", "Temperature", 1.0, 0.0, 2.0, 0.01),
                        _select_setting("fallback_llm_reasoning_effort", "Reasoning effort", "default", [
                            SelectOption(key=effort, label=label, value=effort, disabled=False)
                            for effort, label in FALLBACK_LLM_REASONING_EFFORTS
                        ]),
                    ],
                ),
            ]),
        ]
        self.model_providers = [
            ModelProviderDefinition(
                kind="llm", id="action-router", label="Action Router (Qwen3.5-0.8B)",
                slots=["llm"], settings_config=provider_settings,
            ),
        ]
        self.settings_config = PluginSettings(
            key=plugin_manifest.guid, label=plugin_manifest.name, icon="cpu",
            grids=[SettingsGrid(key="general", label="General", fields=[
                ParagraphSetting(
                    key="about", label="Action Router", type="paragraph", readonly=True,
                    placeholder=None,
                    content=(
                        "Routes explicit actions locally with Qwen3.5-0.8B Typed DSL on CPU or Vulkan, "
                        "and optionally delegates everything else transparently to an OpenAI-compatible "
                        "fallback LLM with full tool support. lookup.json supplies examples for the tool "
                        "shortlist and prompt."
                    ),
                ),
            ])],
        )

    def create_model(self, provider_id: str, settings: dict[str, Any]) -> ActionRouterLLMModel:
        if provider_id != "action-router":
            raise ValueError(f"Unknown Action Router provider: {provider_id}")
        model = ActionRouterLLMModel(PLUGIN_DIR, settings)
        self._models.add(model)
        return model

    def on_chat_stop(self, helper: Any) -> None:
        for model in list(self._models):
            model.close()
        self._models.clear()
