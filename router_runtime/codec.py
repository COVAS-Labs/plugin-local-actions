"""Typed signatures and canonical compact calls."""
import json
import re
import unicodedata

from jsonschema import Draft202012Validator

ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

SAFE = re.compile(r'[^\s"=\[\],\\\x00-\x1f\x7f-\x9f]+')
INTEGER = re.compile(r'0|-?[1-9][0-9]*')
SYSTEM = (
    "Route only the latest request. For one explicit offered action with clear required "
    "arguments, reply CALL <name> or CALL <name> key=value key=value. Sort keys. "
    "Use JSON quotes for keys and values with spaces or special characters. "
    "For ambiguity, missing arguments, unavailable actions, negation, quotes or chatter, "
    "reply FALLBACK. Examples are illustrations. Do not explain."
)


def is_simple_scalar(schema):
    """Recognize finite domains of scalar JSON values."""
    if not isinstance(schema, dict):
        return False
    kind = schema.get('type')
    kinds = kind if isinstance(kind, list) else [kind]
    if 'object' in kinds or 'array' in kinds:
        return False
    if 'enum' in schema or 'const' in schema:
        values = schema['enum'] if 'enum' in schema else [schema['const']]
        return isinstance(values, list) and bool(values) and all(
            not isinstance(value, (dict, list)) for value in values
        )
    return kind in ('boolean', 'null') or (
        kind == 'integer' and type(schema.get('minimum')) is int and type(schema.get('maximum')) is int
    )


def is_simple_schema(schema):
    """Recognize object parameters made of finite scalars or arrays of such scalars."""
    if (not isinstance(schema, dict) or schema.get('type') != 'object'
            or schema.get('additionalProperties', False) is not False):
        return False
    properties = schema.get('properties', {})
    return isinstance(properties, dict) and all(
        is_simple_scalar(prop) or (
            isinstance(prop, dict) and prop.get('type') == 'array' and is_simple_scalar(prop.get('items'))
        )
        for prop in properties.values()
    )


def normalize_text(text):
    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())
    words = " ".join("".join(
        char if unicodedata.category(char)[0] in "LMN" else " " for char in folded
    ).split())
    return words or " ".join(folded.split())


def schemas(tools):
    return {fn["name"]: fn["parameters"] if fn.get("parameters") is not None
            else {"type": "object", "properties": {}}
            for tool in tools for fn in (tool["function"],)}


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                      allow_nan=False)


def user_message(utterance, examples):
    if not examples:
        return utterance
    lines = [f"- {dump(item.utterance)} -> {item.output}" for item in examples]
    return "\n".join(["Examples:", *lines, f"Request: {utterance}"])


def atom(value, spec=None):
    if isinstance(value, str) and SAFE.fullmatch(value):
        spec = spec or {}
        if not any(not isinstance(other, str) and dump(other) == value
                   for other in spec.get("enum", ())):
            return value
    return dump(value)


def value_text(value, spec):
    if isinstance(value, list):
        return "[" + ",".join(value_text(item, spec.get("items", {})) for item in value) + "]"
    return atom(value, spec)


def signature(schema):
    if "const" in schema:
        return dump(schema["const"])
    if "enum" in schema:
        return "|".join(map(atom, schema["enum"]))
    kind = schema.get("type")
    if kind == "array":
        lo, hi = schema.get("minItems"), schema.get("maxItems")
        bounds = "" if lo is None and hi is None else f"{lo or 0}..{hi if hi is not None else ''}"
        return f"[{signature(schema['items'])}]" + bounds + ("!" if schema.get("uniqueItems") else "")
    if kind == "integer" and ("minimum" in schema or "maximum" in schema):
        return f"int({schema.get('minimum', '')}..{schema.get('maximum', '')})"
    return {"integer": "int", "boolean": "bool", "string": "str", "null": "null"}.get(kind, "value")


def prompt(tools, utterance, neighbors):
    lines = []
    offered = schemas(tools)
    for tool in tools:
        fn = tool["function"]
        schema = offered[fn["name"]]
        fields = []
        if is_simple_schema(schema):
            for key, spec in sorted(schema.get("properties", {}).items()):
                optional = "" if key in schema.get("required", ()) else "?"
                fields.append(f"{atom(key)}{optional}:{signature(spec)}")
        description = fn.get("description", "").removesuffix(f" Parameter schema: {dump(schema)}")
        lines.append(f"{fn['name']}({','.join(fields)}): {description}")
    header = f"<|im_start|>system\n{SYSTEM}\nOffered tools:\n"
    catalog = "\n".join(lines).replace("<|", "<\\u007c").replace("<think>", "<\\u0074hink>")
    content = (user_message(utterance, neighbors) if neighbors else f"Request: {utterance}")
    content = content.replace("<|", "<\\u007c").replace("<think>", "<\\u0074hink>")
    return header + catalog + "<|im_end|>\n<|im_start|>user\n" + content + ASSISTANT


def encode(decision, offered=None):
    if decision is None:
        return "FALLBACK"
    if isinstance(decision, str):
        return "CALL " + decision
    name = decision["name"]
    args = decision["arguments"] if offered is None or is_simple_schema(offered[name]) else {}
    props = offered[name].get("properties", {}) if offered is not None else {}
    return "CALL " + name + "".join(
        f" {atom(key)}={value_text(value, props.get(key, {}))}" for key, value in sorted(args.items())
    )


def read_atom(text, pos):
    if text.startswith('"', pos):
        return json.JSONDecoder().raw_decode(text, pos)
    match = SAFE.match(text, pos)
    if not match:
        raise ValueError("Expected compact atom")
    return match.group(), match.end()


def read_value(text, pos, spec):
    if text.startswith("[", pos):
        items = []
        pos += 1
        if not text.startswith("]", pos):
            while True:
                item, pos = read_value(text, pos, spec.get("items", {}))
                items.append(item)
                if not text.startswith(",", pos):
                    break
                pos += 1
        if not text.startswith("]", pos):
            raise ValueError("Expected closing array bracket")
        return items, pos + 1
    token, end = read_atom(text, pos)
    if text.startswith('"', pos):
        return token, end
    kind = spec.get("type")
    if kind == "integer" and INTEGER.fullmatch(token):
        return int(token), end
    if kind == "boolean" and token in ("true", "false"):
        return token == "true", end
    if kind == "null" and token == "null":
        return None, end
    if "const" in spec or "enum" in spec:
        values = [spec["const"]] if "const" in spec else spec["enum"]
        matches = [v for v in values if not isinstance(v, (dict, list)) and atom(v, spec) == token]
        if len(matches) == 1:
            return matches[0], end
    return token, end


def parse(text, offered):
    if text == "FALLBACK":
        return None
    match = re.match(r"CALL ([\w.-]+)(?= |\Z)", text)
    if not match:
        raise ValueError("Expected CALL or FALLBACK")
    name = match[1]
    if name not in offered:
        return None
    schema = offered[name]
    if not is_simple_schema(schema):
        return name if match.end() == len(text) else None
    props = schema.get("properties", {})
    args = {}
    pos = match.end()
    while pos < len(text):
        if text[pos] != " ":
            raise ValueError("Expected argument separator")
        key, pos = read_atom(text, pos + 1)
        if key in args or (args and key < next(reversed(args))) or not text.startswith("=", pos):
            raise ValueError("Expected sorted, unique key=value arguments")
        args[key], pos = read_value(text, pos + 1, props.get(key, {}))
    if args.keys() <= props.keys() and Draft202012Validator(schema).is_valid(args):
        return {"name": name, "arguments": args}
    return None
