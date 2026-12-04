"""Typed signatures and canonical compact calls."""
import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import isfinite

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


def _is_number(value):
    return type(value) is int or (type(value) is float and isfinite(value))


_TYPE_CHECKS = {
    "null": lambda value: value is None,
    "boolean": lambda value: isinstance(value, bool),
    "integer": lambda value: _is_number(value) and (
        isinstance(value, int) or value.is_integer()
    ),
    "number": _is_number,
    "string": lambda value: isinstance(value, str),
    "array": lambda value: isinstance(value, list),
    "object": lambda value: isinstance(value, dict),
}


def _json_equal(left, right):
    if _is_number(left) and _is_number(right):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    return left == right


def _is_multiple(value, divisor):
    if not _is_number(divisor) or divisor <= 0:
        return False
    number, step = Decimal(str(value)), Decimal(str(divisor))
    # Decimal remainder needs enough precision for the full integer quotient.
    with localcontext() as context:
        context.prec = max(
            len(number.as_tuple().digits), len(step.as_tuple().digits),
            number.adjusted() - step.adjusted() + 1,
        )
        return number % step == 0


def is_valid_value(value, schema) -> bool:
    """Validate a JSON value against the keywords supported by the router."""
    if isinstance(schema, bool):
        return schema
    if "type" in schema:
        kinds = schema["type"]
        if isinstance(kinds, str):
            kinds = [kinds]
        if not any(_TYPE_CHECKS[kind](value) for kind in kinds):
            return False
    if "const" in schema and not _json_equal(value, schema["const"]):
        return False
    if "enum" in schema and not any(_json_equal(value, item) for item in schema["enum"]):
        return False

    if type(value) in (int, float):
        if not _is_number(value):
            return False
        if not (schema.get("minimum", -float("inf")) <= value <=
                schema.get("maximum", float("inf"))):
            return False
        if not (schema.get("exclusiveMinimum", -float("inf")) < value <
                schema.get("exclusiveMaximum", float("inf"))):
            return False
        if "multipleOf" in schema and not _is_multiple(value, schema["multipleOf"]):
            return False
    if isinstance(value, str):
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)):
            return False
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            return False
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            return False
        if schema.get("uniqueItems") and any(
            _json_equal(left, value[index])
            for end, left in enumerate(value) for index in range(end)
        ):
            return False
        items = schema.get("items")
        if isinstance(items, (dict, bool)) and not all(is_valid_value(item, items) for item in value):
            return False
    if isinstance(value, dict):
        if not schema.get("minProperties", 0) <= len(value) <= schema.get("maxProperties", len(value)):
            return False
        if not value.keys() >= set(schema.get("required", ())):
            return False
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        if not all(is_valid_value(item, properties.get(key, additional)) for key, item in value.items()):
            return False

    if "allOf" in schema and not all(is_valid_value(value, sub) for sub in schema["allOf"]):
        return False
    if "anyOf" in schema and not any(is_valid_value(value, sub) for sub in schema["anyOf"]):
        return False
    if "oneOf" in schema and sum(is_valid_value(value, sub) for sub in schema["oneOf"]) != 1:
        return False
    return "not" not in schema or not is_valid_value(value, schema["not"])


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


OPEN_STRING_TOOLS = frozenset({
    "plotToTarget", "plotToTargetBuggy", "web_search_agent", "remember_memories", "getVisuals",
})
NAME_ONLY = frozenset({
    "cycle_fire_group", "deploySRV", "fireWeapons", "fireWeaponsBuggy",
    "generate_overlay_ui", "managePowerDistribution", "managePowerDistributionBuggy",
    "npcOrder", "stationServices", "textMessage",
})
_OPEN_KEYWORDS = {"type", "description", "title", "default", "examples", "minLength", "maxLength"}
_OPEN_OBJECT_KEYWORDS = {
    "type", "properties", "required", "additionalProperties", "description", "title",
    "minProperties", "maxProperties",
}
_CALL = re.compile(r"CALL ([\w.-]+)(?= |\Z)")


def is_open(spec):
    return isinstance(spec, dict) and spec.get("type") == "string" and "enum" not in spec and "const" not in spec


@dataclass(frozen=True)
class Policy:
    open_string_tools: frozenset[str] = OPEN_STRING_TOOLS
    max_string_len: int = 160

    def __post_init__(self):
        if type(self.max_string_len) is not int or self.max_string_len < 1:
            raise ValueError("max_string_len must be a positive integer")
        object.__setattr__(self, "open_string_tools", frozenset(self.open_string_tools))


DEFAULT = Policy()


def view(name, schema, policy=DEFAULT):
    """Return an executable schema or None for a name-only offer."""
    if policy is not None and name in NAME_ONLY:
        return None
    if is_simple_schema(schema):
        return schema
    if (policy is None or name not in policy.open_string_tools or not isinstance(schema, dict) or schema.get("type") != "object"
            or schema.get("additionalProperties", False) is not False
            or schema.keys() - _OPEN_OBJECT_KEYWORDS):
        return None
    props = schema.get("properties", {})
    if not isinstance(props, dict):
        return None
    bounded = dict(props)
    closed = dict(props)
    for key, spec in props.items():
        if not is_open(spec):
            continue
        if spec.keys() - _OPEN_KEYWORDS:
            return None
        lo = max(1, spec.get("minLength", 0))
        hi = min(policy.max_string_len, spec.get("maxLength", policy.max_string_len))
        if lo > hi:
            return None
        bounded[key] = dict(spec, minLength=lo, maxLength=hi)
        del closed[key]
    if len(closed) == len(props) or not is_simple_schema(dict(schema, properties=closed)):
        return None
    result = dict(schema, properties=bounded, additionalProperties=False)
    if name in {"plotToTarget", "plotToTargetBuggy"}:
        result["minProperties"] = max(1, result.get("minProperties", 0))
    return result


def allowed_string(value):
    return all(unicodedata.category(char) not in {"Cc", "Cs", "Zl", "Zp"} for char in value)


PLOT_TOOLS = frozenset({"plotToTarget", "plotToTargetBuggy"})
DESTINATION_FIELDS = frozenset({"system", "station", "body", "destination"})


def _valid(name, args, schema, policy):
    if not args.keys() <= schema.get("properties", {}).keys():
        return False
    if not is_valid_value(args, schema):
        return False
    if (policy is not None and name in PLOT_TOOLS and args.get("clear_nav_route") is not True
            and not any(args.get(key) for key in DESTINATION_FIELDS)):
        return False
    return all(allowed_string(value) for key, value in args.items()
               if is_open(schema["properties"][key]))


def prompt(tools, utterance, neighbors, policy=None):
    lines = []
    offered = schemas(tools)
    for tool in tools:
        fn = tool["function"]
        original = offered[fn["name"]]
        schema = view(fn["name"], original, policy)
        fields = []
        if schema is not None:
            for key, spec in sorted(schema.get("properties", {}).items()):
                optional = "" if key in schema.get("required", ()) else "?"
                kind = "verbatim-str" if is_open(spec) else signature(spec)
                fields.append(f"{atom(key)}{optional}:{kind}")
        description = fn.get("description", "").removesuffix(f" Parameter schema: {dump(original)}")
        if policy is not None and schema is None:
            fields.append("hint-only")
        lines.append(f"{fn['name']}({','.join(fields)}): {description}")
    system = SYSTEM
    if policy is not None:
        system += (
            " Copy verbatim-str values exactly from the current request, inside JSON quotes."
            " A reference to an unnamed entity is missing an argument."
            " Follow relevant lookup mappings for custom wording, including FALLBACK mappings."
            " Explicit negation, chatter and unavailable actions still require FALLBACK."
        )
    header = f"<|im_start|>system\n{system}\nOffered tools:\n"
    catalog = "\n".join(lines).replace("<|", "<\\u007c").replace("<think>", "<\\u0074hink>")
    content = (user_message(utterance, neighbors) if neighbors else f"Request: {utterance}")
    content = content.replace("<|", "<\\u007c").replace("<think>", "<\\u0074hink>")
    return header + catalog + "<|im_end|>\n<|im_start|>user\n" + content + ASSISTANT


def encode(decision, offered=None, policy=None):
    if decision is None:
        return "FALLBACK"
    if isinstance(decision, str):
        return "CALL " + decision
    name = decision["name"]
    schema = view(name, offered[name], policy) if offered is not None else None
    args = decision["arguments"] if offered is None or schema is not None else {}
    props = schema.get("properties", {}) if schema is not None else {}
    if policy is not None and schema is not None and not _valid(name, args, schema, policy):
        raise ValueError(f"Invalid arguments for {name}")
    return "CALL " + name + "".join(
        f" {atom(key)}={dump(value) if is_open(props.get(key)) else value_text(value, props.get(key, {}))}" for key, value in sorted(args.items())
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


def parse(text, offered, policy=None):
    if text == "FALLBACK":
        return None
    match = _CALL.match(text)
    if not match:
        raise ValueError("Expected CALL or FALLBACK")
    name = match[1]
    if name not in offered:
        return None
    schema = view(name, offered[name], policy)
    if schema is None:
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
        if is_open(props.get(key)) and not text.startswith('"', pos + 1):
            return None
        args[key], pos = read_value(text, pos + 1, props.get(key, {}))
    if _valid(name, args, schema, policy):
        return {"name": name, "arguments": args}
    return None
