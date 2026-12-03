"""Render the post-tool subset of the pinned Qwen3.5 chat template."""
import json
from html import escape


def prompt(messages: list[dict]) -> str:
    system = ""
    if messages and messages[0]["role"] == "system":
        system = escape(messages[0]["content"].strip(), quote=False) + "\n\n"
        messages = messages[1:]
    user, assistant, result = messages
    if (user["role"], assistant["role"], result["role"]) != ("user", "assistant", "tool"):
        raise ValueError("Expected a user request, tool call, and tool result")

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
    user_text = escape(user["content"].strip(), quote=False)
    tool_text = escape(result["content"].strip(), quote=False)
    return (
        f"<|im_start|>system\n{system}Say one short sentence to the pilot in plain text. "
        "Report the actual tool outcome, including failures. "
        "Paraphrase only the facts in the tool result. Never claim the requested action succeeded "
        "if the result says it failed. Use no markup or stage directions.<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n"
        f"<function={name}>\n{''.join(parameters)}</function>\n</tool_call><|im_end|>\n"
        f"<|im_start|>user\n<tool_response>\n{tool_text}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
