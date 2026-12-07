"""Render the post-tool subset of the pinned Qwen3.5 chat template."""
import json
from html import escape


def prompt(messages: list[dict]) -> str:
    system = ""
    if messages and messages[0].get("role") == "system":
        system = escape(messages[0]["content"].strip(), quote=False) + "\n\n"
        messages = messages[1:]

    roles = tuple(message.get("role") for message in messages)
    if roles not in (("assistant", "tool"), ("user", "assistant", "tool")):
        raise ValueError("Expected a tool call and result, optionally preceded by a user request")
    assistant, result = messages[-2:]
    user_turn = ""
    if len(messages) == 3:
        user_text = escape(messages[0]["content"].strip(), quote=False)
        if user_text:
            user_turn = f"<|im_start|>user\n{user_text}<|im_end|>\n"

    call, = assistant["tool_calls"]
    function = call["function"]
    arguments = function["arguments"]
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("Expected named tool arguments")
    parameters = []
    for key, value in arguments.items():
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False)
        parameters.append(
            f"<parameter={escape(key)}>\n{escape(value, quote=False)}\n</parameter>\n"
        )
    name = escape(function["name"])
    tool_text = escape(result["content"].strip(), quote=False)
    return (
        f"<|im_start|>system\n{system}"
        "Always respond in natural spoken text in the language specified by the character prompt "
        "(or English if no language is specified), regardless of the language spoken by the pilot. "
        "Match the character's tone, formality, humor, vulgarity, and verbosity, and vary your phrasing naturally. "
        "Report only the actual facts and outcome from the tool result: never claim success on a failure, "
        "never invent details, and keep numbers and trends accurate. "
        "Output plain spoken text ready for text-to-speech: keep ordinary numbers as digits, "
        "write out units and symbols in words in the target language, and use no Markdown, lists, labels, or stage directions.<|im_end|>\n"
        f"{user_turn}"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n"
        f"<function={name}>\n{''.join(parameters)}</function>\n</tool_call><|im_end|>\n"
        f"<|im_start|>user\n<tool_response>\n{tool_text}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
