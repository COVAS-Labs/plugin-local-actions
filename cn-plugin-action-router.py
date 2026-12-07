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
    from .router_runtime.engine import (
        ActionRouter, DEFAULT_EMBEDDER, MODEL_FILE, RESPONSE_ADAPTER_FILE, ROUTER_ADAPTER_FILE,
    )
    from .router_runtime.head import DEFAULT_MIN_CONFIDENCE
    from .router_runtime.native import list_devices
else:
    sys.path.insert(0, str(PLUGIN_DIR))
    try:
        from router_runtime.engine import (
            ActionRouter, DEFAULT_EMBEDDER, MODEL_FILE, RESPONSE_ADAPTER_FILE, ROUTER_ADAPTER_FILE,
        )
        from router_runtime.head import DEFAULT_MIN_CONFIDENCE
        from router_runtime.native import list_devices
    finally:
        sys.path.pop(0)

FALLBACK_RESPONSE = "I'm afraid I don't know how to do that."
NON_CALL_RESPONSE = "I'm afraid I don't know how to answer that."
TOOL_RESULT_RESPONSE = ""
NO_TOOLS_RESPONSE = "..."
FALLBACK_LLM_BASE_URL = "https://api.openai.com/v1"
FALLBACK_LLM_REASONING_EFFORTS = (
    ("default", "Default (omit parameter)"),
    ("none", "None"),
    ("minimal", "Minimal"),
    ("low", "Low"),
    ("medium", "Medium"),
    ("high", "High"),
    ("xhigh", "Extra high"),
)
ADAPTER_FILES = (ROUTER_ADAPTER_FILE, RESPONSE_ADAPTER_FILE)
FEEDBACK_FALLBACK = "I couldn’t summarize the tool result."
DEFAULT_THREADS = max(1, (os.cpu_count() or 4) // 2)
SYNTHETIC_PREFIXES = (
    "[Game Event,",
    "[IMPORTANT Game Event,",
    "[External Event,",
    "[Ship logbook,",
    "[Quest dialog]",
    "[Quest sound]",
)


def _content_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(
            part["text"].strip()
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
            and part["text"].strip()
        )
    return content if isinstance(content, str) else ""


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


def extract_latest_tool_result(messages: list[dict]) -> str | None:
    index = _latest_tool_result_index(messages)
    return _content_text(messages[index]) if index is not None else None


def is_tool_followup(messages: list[dict]) -> bool:
    return _latest_tool_result_index(messages) is not None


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
        self.fallback_response = _text_setting(settings, "fallback_response", FALLBACK_RESPONSE)
        self.non_call_response = _text_setting(settings, "non_call_response", NON_CALL_RESPONSE)
        self.tool_result_response = _text_setting(settings, "tool_result_response", TOOL_RESULT_RESPONSE)
        self.no_tools_response = _text_setting(settings, "no_tools_response", NO_TOOLS_RESPONSE)
        self.fallback_llm_enabled = _bool_setting(settings, "fallback_llm_enabled", False)
        self.fallback_llm_tool_results = _bool_setting(settings, "fallback_llm_tool_results", False)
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
        )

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

    def _load_fallback_llm(self) -> OpenAILLMModel:
        base_url = _text_setting(self.settings, "fallback_llm_base_url", FALLBACK_LLM_BASE_URL).strip()
        model_name = _text_setting(self.settings, "fallback_llm_model", "").strip()
        if not base_url or not model_name:
            raise LLMError("Fallback LLM is enabled, but Base URL and Model name are required.")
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

    def generate(
        self,
        messages: List[dict],
        tools: List[dict] | None = None,
        tool_choice: Any = None,
    ) -> tuple[str | None, List[Any] | None, ModelUsageStats]:
        started_at = perf_counter()
        result_index = _latest_tool_result_index(messages)
        if result_index is not None:
            feedback = _feedback_messages(messages, result_index)
            if self.fallback_llm_enabled:
                trailing_ids = _trailing_tool_call_ids(messages, result_index)
                with self._lock:
                    from_fallback = any(call_id in self._fallback_call_ids for call_id in trailing_ids)
                if self.fallback_llm_tool_results or from_fallback or len(trailing_ids) > 1 or feedback is None:
                    return self._call_fallback_llm(messages, tools, tool_choice)
                if not self.tool_result_response.strip():
                    response = self._generate_feedback(feedback)
                    return response, None, self._usage(started_at, response)
                return self.tool_result_response, None, self._usage(started_at, self.tool_result_response)
            if not self.tool_result_response.strip() and (feedback is not None or (tools and tool_choice != "none")):
                response = self._generate_feedback(feedback)
                return response, None, self._usage(started_at, response)

        if not tools:
            if self.fallback_llm_enabled:
                return self._call_fallback_llm(messages, tools, tool_choice)
            return self.no_tools_response, None, self._usage(started_at, self.no_tools_response)
        if tool_choice == "none":
            if self.fallback_llm_enabled:
                return self._call_fallback_llm(messages, tools, tool_choice)
            return self.non_call_response, None, self._usage(started_at, self.non_call_response)
        if isinstance(tool_choice, dict) and self.fallback_llm_enabled:
            return self._call_fallback_llm(messages, tools, tool_choice)
        if result_index is not None:
            return self.tool_result_response, None, self._usage(started_at, self.tool_result_response)

        utterance = extract_latest_user_utterance(messages)
        if not utterance:
            if self.fallback_llm_enabled:
                return self._call_fallback_llm(messages, tools, tool_choice)
            return self.non_call_response, None, self._usage(started_at, self.non_call_response)

        try:
            with self._lock:
                if self._router is None:
                    self._router = self._load_router()
                result = self._router.predict(tools, utterance)

            if result.kind == "call" and isinstance(result.decision, dict):
                call = self._tool_call(result.decision["name"], result.decision.get("arguments") or {}, index=0)
                call_id = _tool_call_id(call)
                if call_id:
                    with self._lock:
                        self._fallback_call_ids.pop(call_id, None)
                usage = self._usage(started_at, result.completion, result.prompt_tokens, result.output_tokens)
                return None, [call], usage
        except Exception as exc:
            raise LLMError(f"Action Router inference failed: {exc}", exc) from exc

        if getattr(result, "confident_non_call", False):
            log("debug", f"Action Router classified non-call (stage={result.stage}, confidence={getattr(result, 'confidence', 0.0):.3f})")
            response = self.non_call_response
        elif result.kind == "hint":
            log("debug", f"Action Router withheld hint {result.decision} for LLM fallback (stage={result.stage})")
            response = self.fallback_response
        else:
            log("debug", f"Action Router returned call fallback (stage={result.stage}, confidence={getattr(result, 'confidence', 0.0):.3f})")
            response = self.fallback_response

        if self.fallback_llm_enabled:
            return self._call_fallback_llm(messages, tools, tool_choice)
        usage = self._usage(started_at, response, result.prompt_tokens, result.output_tokens)
        return response, None, usage

    def _generate_feedback(self, messages: list[dict] | None) -> str:
        if messages is not None:
            try:
                with self._lock:
                    if self._router is None:
                        self._router = self._load_router()
                    response = self._router.feedback(messages)
                if isinstance(response, str) and response.strip():
                    return response
            except Exception as exc:
                log("debug", f"Action Router could not generate tool feedback: {exc}")
        return FEEDBACK_FALLBACK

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
        model_files = _discover_model_files(PLUGIN_DIR / "model")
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
                                "Passes any request the local action router does not execute directly "
                                "(complex or uncertain actions, conversation, game events, memory summaries, "
                                "and follow-ups to fallback tool calls) transparently to an OpenAI-compatible "
                                "LLM with full tools and conversation history."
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
                        ToggleSetting(
                            key="fallback_llm_tool_results",
                            label="Use fallback LLM for local tool responses",
                            type="toggle", readonly=False, placeholder=None, default_value=False,
                        ),
                    ],
                ),
            ]),
            SettingsGrid(key="responses", label="Responses", fields=[
                TextSetting(
                    key=key, label=label, type="text", readonly=False, placeholder=None,
                    default_value=default, max_length=None, min_length=None, hidden=False,
                )
                for key, label, default in (
                    ("fallback_response", "Call fallback response", FALLBACK_RESPONSE),
                    ("non_call_response", "Non-call response", NON_CALL_RESPONSE),
                    ("tool_result_response", "Tool completion response (empty = generate in-character feedback)", TOOL_RESULT_RESPONSE),
                    ("no_tools_response", "No-tools response", NO_TOOLS_RESPONSE),
                )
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
