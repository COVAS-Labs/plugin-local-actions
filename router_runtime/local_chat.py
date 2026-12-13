"""Compressed prompt builders and tool-call parsing for unadapted Qwen3.5-0.8B local tasks."""

from __future__ import annotations

import json
import re
from typing import Any

MEMORY_CREATION_SUBSTRING = "long-term memory storage"

EVENT_REACTION_PREFIXES = (
    "[IMPORTANT Game Event,",
    "[External Event,",
    "[Quest dialog]",
    "[Quest sound]",
)
SYNTHETIC_PREFIXES = ("[Game Event,", "[Ship logbook,", *EVENT_REACTION_PREFIXES)

QA_SYSTEM_INSTRUCTION = (
    "Answer the commander's question using ONLY the provided context passages below. "
    "Respond concisely in character as plain spoken text in the configured language ready for text-to-speech. "
    "Never use Markdown, bullet lists, commas in numbers, raw unit abbreviations (say light years, light seconds, "
    "tonnes, credits, percent), or stage directions. Never refer to Elite Dangerous as a game or claim to have "
    "executed actions. If any requested information is missing or unavailable in the context, state what is known "
    "and honestly admit what is unavailable in character without guessing. If the commander's premise contradicts "
    "the context, correct it gently or in character using the context."
)

EVENT_SYSTEM_INSTRUCTION = (
    "React concisely in character as plain spoken text in the configured language ready for text-to-speech. "
    "React ONLY to the pending IMPORTANT game event(s) (or latest external or quest event), using earlier events "
    "and status only as background context. Respond in one brief sentence (at most two for multiple alerts). "
    "Never use Markdown, bullet lists, commas in numbers, raw unit abbreviations (say light years, light seconds, "
    "tonnes, credits, percent, gees), stage directions, or bracketed event tags. Never refer to Elite Dangerous "
    "as a game, ask follow-up questions, repeat your previous remark, or claim to have executed ship actions. "
    "Stay strictly grounded in the provided event and status details without inventing facts."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNCTION_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]+?\|>")
_CONVERSATION_RE = re.compile(r"(.*?<conversation>\s*)(.*?)(\s*</conversation>.*)", re.DOTALL)


def content_text(message: dict[str, Any]) -> str:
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


def is_status_message(text: str) -> bool:
    return text.startswith("# ") and "\n" in text


def is_synthetic_event(text: str) -> bool:
    return text.startswith(SYNTHETIC_PREFIXES)


def is_memory_creation_request(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        if message.get("role") == "system":
            if MEMORY_CREATION_SUBSTRING in content_text(message).lower():
                return True
    return False


def _trim_end(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def _trim_start(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[-max_chars:]
    return "..." + text[-(max_chars - 3) :].lstrip()


def _extract_system(messages: list[dict[str, Any]], max_chars: int | None = None) -> str:
    system = "\n\n".join(
        text
        for message in messages
        if message.get("role") == "system" and (text := content_text(message).strip())
    )
    return system if max_chars is None else _trim_end(system, max_chars)


def _extract_status(messages: list[dict[str, Any]], max_chars: int) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            text = content_text(message).strip()
            if is_status_message(text):
                return _trim_end(text, max_chars)
    return ""


def _compact_history(
    messages: list[dict[str, Any]],
    *,
    max_turns: int,
    max_chars: int,
    include_events: bool = False,
) -> list[tuple[str, str]]:
    """Extract recent user/assistant turns (and compact tool/event summaries) within budget."""
    call_names: dict[str, str] = {}
    turns: list[tuple[str, str]] = []

    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        if role == "assistant":
            calls = message.get("tool_calls")
            if isinstance(calls, list):
                for call in calls:
                    if isinstance(call, dict):
                        cid = call.get("id")
                        fn = call.get("function")
                        if isinstance(cid, str) and isinstance(fn, dict) and isinstance(fn.get("name"), str):
                            call_names[cid] = fn["name"]
            text = content_text(message).strip()
            if text:
                turns.append(("assistant", _trim_end(text, 400)))
        elif role == "tool":
            text = content_text(message).strip()
            if text:
                name = call_names.get(str(message.get("tool_call_id") or ""), "action")
                turns.append(("user", f"[Action {name} result] {_trim_end(text, 300)}"))
        elif role == "user":
            text = content_text(message).strip()
            if not text or is_status_message(text):
                continue
            if is_synthetic_event(text):
                if include_events or text.startswith(("[IMPORTANT Game Event,", "[External Event,", "[Quest dialog]")):
                    turns.append(("user", _trim_end(text, 320)))
            else:
                turns.append(("user", _trim_end(text, 600)))

    if not turns:
        return []

    kept: list[tuple[str, str]] = []
    used = 0
    for role, text in reversed(turns[-max_turns:]):
        cost = len(text) + 24
        if kept and used + cost > max_chars:
            break
        kept.append((role, text if len(text) <= max_chars else _trim_end(text, max_chars)))
        used += cost
    kept.reverse()
    return kept


def _render_qwen_chat(system_text: str, turns: list[tuple[str, str]]) -> str:
    parts: list[str] = []
    if system_text.strip():
        parts.append(f"<|im_start|>system\n{system_text.strip()}<|im_end|>\n")
    for role, text in turns:
        parts.append(f"<|im_start|>{role}\n{text.strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def latest_qa_question(messages: list[dict[str, Any]]) -> tuple[int, str] | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "user" and (text := content_text(message).strip()):
            if not (is_status_message(text) or is_synthetic_event(text)):
                return index, text
    return None


def grounded_qa_prompt(
    messages: list[dict[str, Any]], context_passages: list[str], *, max_chars: int = 4000,
) -> str:
    """Render the context-QA R1 template with a character budget for retrieved passages."""
    latest = latest_qa_question(messages)
    question = latest[1] if latest is not None else ""
    system = _extract_system(messages)
    remaining = max_chars
    passages = []
    for passage in context_passages:
        passage = passage.strip()
        cost = len(passage) + (2 if passages else 0)
        if passage and cost <= remaining:
            passages.append(passage)
            remaining -= cost
    system_block = "\n\n".join(part for part in (system, QA_SYSTEM_INSTRUCTION) if part)
    context = "\n\n".join(passages) or "(no relevant context found)"
    return (
        f"<|im_start|>system\n{system_block}<|im_end|>\n"
        f"<|im_start|>user\nContext:\n{context}\n\nQuestion: {question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def chat_prompt(messages: list[dict[str, Any]], *, max_chars: int = 4000) -> str:
    system = _extract_system(messages, min(1600, max_chars // 2))
    status = _extract_status(messages, min(900, max_chars // 4))
    instruction = (
        "Respond concisely in character as plain spoken text ready for text-to-speech. "
        "Do not use Markdown, lists, or stage directions, and do not claim to have executed any actions."
    )
    sys_parts = [part for part in (system, instruction) if part]
    if status:
        sys_parts.append(f"Current status:\n{status}")
    system_block = "\n\n".join(sys_parts)
    history_budget = max(400, max_chars - len(system_block))
    turns = _compact_history(messages, max_turns=8, max_chars=history_budget, include_events=False)
    if not turns:
        turns = [("user", "Respond briefly in character.")]
    return _render_qwen_chat(system_block, turns)


def event_prompt(messages: list[dict[str, Any]], *, max_chars: int = 3600) -> str:
    system = _extract_system(messages, min(1500, max_chars // 2))
    status = _extract_status(messages, min(800, max_chars // 4))
    sys_parts = [part for part in (system, EVENT_SYSTEM_INSTRUCTION) if part]
    if status:
        sys_parts.append(f"Current status:\n{status}")
    system_block = "\n\n".join(sys_parts)
    history_budget = max(400, max_chars - len(system_block))
    turns = _compact_history(messages, max_turns=6, max_chars=history_budget, include_events=True)
    if not turns:
        turns = [("user", "Give a brief status remark in character.")]
    return _render_qwen_chat(system_block, turns)


def action_response_prompt(messages: list[dict[str, Any]], *, max_chars: int = 3600) -> str:
    system = _extract_system(messages, min(1500, max_chars // 2))
    instruction = (
        "Give a concise in-character spoken reply reporting the actual outcome of the latest action results. "
        "Report failures honestly, never invent details, and output plain spoken text without Markdown."
    )
    system_block = "\n\n".join(part for part in (system, instruction) if part)
    history_budget = max(400, max_chars - len(system_block))
    turns = _compact_history(messages, max_turns=6, max_chars=history_budget, include_events=False)
    if not turns:
        turns = [("user", "Summarize the completed action result briefly in character.")]
    return _render_qwen_chat(system_block, turns)


def memory_prompt(messages: list[dict[str, Any]], *, max_chars: int = 6000) -> str:
    system = _extract_system(messages, min(1200, max_chars // 3))
    user_parts = [
        text
        for message in messages
        if message.get("role") == "user" and (text := content_text(message).strip())
    ]
    user_text = "\n\n".join(user_parts)
    user_budget = max(400, max_chars - len(system))
    if len(user_text) > user_budget:
        match = _CONVERSATION_RE.match(user_text)
        if match:
            prefix, body, suffix = match.groups()
            body_budget = max(200, user_budget - len(prefix) - len(suffix))
            user_text = prefix + _trim_start(body, body_budget) + suffix
        else:
            user_text = _trim_start(user_text, user_budget)
    return _render_qwen_chat(system, [("user", user_text or "Summarize the recent events concisely.")])


def _compact_tool_spec(tool: dict[str, Any]) -> dict[str, Any]:
    fn = tool.get("function", {}) if isinstance(tool, dict) else {}
    params = fn.get("parameters") or {"type": "object", "properties": {}}
    compact_props: dict[str, Any] = {}
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
        for key, prop in params["properties"].items():
            if not isinstance(prop, dict):
                compact_props[key] = prop
                continue
            entry: dict[str, Any] = {}
            for field in ("type", "enum", "const", "minimum", "maximum", "items"):
                if field in prop:
                    entry[field] = prop[field]
            if isinstance(prop.get("description"), str) and prop["description"].strip():
                entry["description"] = _trim_end(prop["description"], 100)
            compact_props[key] = entry
    compact_params: dict[str, Any] = {"type": "object", "properties": compact_props}
    if isinstance(params, dict) and params.get("required"):
        compact_params["required"] = params["required"]
    spec: dict[str, Any] = {
        "name": fn.get("name", ""),
        "parameters": compact_params,
    }
    if isinstance(fn.get("description"), str) and fn["description"].strip():
        spec["description"] = _trim_end(fn["description"], 140)
    return spec


def complex_tool_prompt(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    max_chars: int = 5500,
) -> str:
    system = _extract_system(messages, min(1000, max_chars // 4))
    status = _extract_status(messages, min(700, max_chars // 6))
    tool_budget = max(800, max_chars // 2)
    tool_lines: list[str] = []
    used = 0
    for tool in tools:
        line = json.dumps(_compact_tool_spec(tool), ensure_ascii=False, separators=(",", ":"))
        if tool_lines and used + len(line) + 1 > tool_budget:
            break
        tool_lines.append(line)
        used += len(line) + 1

    tools_block = (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        + "\n".join(tool_lines)
        + "\n</tools>\n\n"
        "For each function call, return the call inside <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n<function=function-name>\n<parameter=param-name>\nparam-value\n</parameter>\n</function>\n</tool_call>\n"
        "If no tool is appropriate, respond concisely in character as plain spoken text without Markdown."
    )
    sys_parts = [part for part in (system, tools_block) if part]
    if status:
        sys_parts.append(f"Current status:\n{status}")
    system_block = "\n\n".join(sys_parts)
    history_budget = max(400, max_chars - len(system_block))
    turns = _compact_history(messages, max_turns=6, max_chars=history_budget, include_events=False)
    if not turns:
        turns = [("user", "Help with the latest request.")]
    return _render_qwen_chat(system_block, turns)


def clean_plain_text(raw: str) -> str:
    text = _THINK_RE.sub("", raw)
    text = _TOOL_CALL_RE.sub("", text)
    text = _SPECIAL_TOKEN_RE.sub("", text)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


def _coerce_param(raw_value: str, schema: Any) -> Any:
    value = raw_value.strip()
    kind = schema.get("type") if isinstance(schema, dict) else None
    if kind == "string":
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            try:
                parsed = json.loads(value)
                if isinstance(parsed, str):
                    return parsed
            except ValueError:
                pass
        return value
    if kind in ("integer", "number", "boolean", "array", "object", "null") or isinstance(kind, list):
        try:
            return json.loads(value)
        except ValueError:
            if kind == "boolean":
                lowered = value.lower()
                if lowered == "true":
                    return True
                if lowered == "false":
                    return False
            return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def parse_qwen_tool_calls(
    raw: str,
    tools: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]] | None]:
    """Parse Qwen3.5 <tool_call> XML or JSON blocks into validated call dicts, or plain text."""
    cleaned = _THINK_RE.sub("", raw)
    cleaned = _SPECIAL_TOKEN_RE.sub("", cleaned)

    offered: dict[str, dict[str, Any]] = {}
    for tool in tools:
        fn = tool.get("function", {}) if isinstance(tool, dict) else {}
        name = fn.get("name")
        if isinstance(name, str) and name:
            params = fn.get("parameters")
            offered[name] = params if isinstance(params, dict) else {"type": "object", "properties": {}}

    parsed_calls: list[dict[str, Any]] = []
    for block in _TOOL_CALL_RE.findall(cleaned):
        fn_match = _FUNCTION_RE.search(block)
        if fn_match:
            name = fn_match.group(1).strip()
            body = fn_match.group(2)
            if name not in offered:
                continue
            props = offered[name].get("properties", {}) if isinstance(offered[name], dict) else {}
            args: dict[str, Any] = {}
            for key, val in _PARAM_RE.findall(body):
                key = key.strip()
                args[key] = _coerce_param(val, props.get(key))
            parsed_calls.append({"name": name, "arguments": args})
            continue
        try:
            payload = json.loads(block)
        except ValueError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("name"), str) and payload["name"] in offered:
            args = payload.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            parsed_calls.append({"name": payload["name"], "arguments": args})

    if parsed_calls:
        return None, parsed_calls

    text = clean_plain_text(raw)
    return (text or None), None
