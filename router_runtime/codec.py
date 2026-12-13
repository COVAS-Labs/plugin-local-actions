"""Typed signatures and canonical compact calls."""
import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import isfinite

ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

SAFE = re.compile(r'[^\s"=\[\]{},\\\x00-\x1f\x7f-\x9f]+')
SYSTEM = (
    "Route only the latest request. For one explicit offered action with clear required "
    "arguments, reply CALL <name> or CALL <name> key=value key=value. Sort keys. "
    "Use JSON quotes for keys and values with spaces or special characters. "
    "For ambiguity, missing arguments, unavailable actions, negation, quotes or chatter, "
    "reply FALLBACK. Examples are illustrations. Do not explain."
)

TRIAGE_NON_CALLS = frozenset({"ACTION", "CONTEXT", "CHAT", "UNKNOWN"})
TRIAGE_TOKENS = ("CALL", "ACTION", "CONTEXT", "CHAT", "UNKNOWN")
TRIAGE_TO_CLASS = {
    "CALL": "action",
    "ACTION": "action",
    "CONTEXT": "closed_qa",
    "CHAT": "open_qa",
    "UNKNOWN": "uncertain",
}

SYSTEM_V5 = (
    "Route only the latest request. For one explicit offered action with clear required "
    "arguments, reply CALL <name> or CALL <name> key=value key=value. Sort keys. "
    "Use JSON quotes for keys and values with spaces or special characters. "
    "For an explicit action request whose tool is missing, complex, multi-step, or needs "
    "prior context, reply ACTION. For a factual or status question answerable from live "
    "ship, system, route, mission, target, suit, event, or logbook context, reply CONTEXT. "
    "For general knowledge, lore, mechanics, banter, negation, or quoted speech, reply CHAT. "
    "For ambiguous, underspecified, unavailable, or compound action-and-question requests, "
    "reply UNKNOWN. Examples are illustrations. Do not explain."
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


def alternatives(schema):
    """Return a grammar projection of the first union; validation checks all siblings."""
    for keyword in ("anyOf", "oneOf"):
        if keyword in schema:
            return schema[keyword]
    if isinstance(schema.get("type"), list):
        return [dict(schema, type=kind) for kind in schema["type"]]
    return None


def channel(spec):
    if is_simple_scalar(spec):
        return "closed_value"
    if spec is False:
        return "closed_value"
    if isinstance(spec, dict):
        if (branches := alternatives(spec)) is not None:
            roles = {channel(branch) for branch in branches}
            return roles.pop() if len(roles) == 1 else "open_value"
        if is_open(spec):
            return "open_string_value"
        if spec.get("type") == "array":
            return channel(spec.get("items", {}))
    return "open_value"


def text_leaves(value, spec):
    """Yield strings that aren't fixed by any matching schema branch."""
    if not isinstance(spec, dict):
        spec = {}
    if "enum" in spec or "const" in spec:
        return
    if (branches := alternatives(spec)) is not None:
        matching = [branch for branch in branches if is_valid_value(value, branch)]
        if matching:
            yield from sorted(set.intersection(*(set(text_leaves(value, branch)) for branch in matching)))
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from text_leaves(item, spec.get("items", {}))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from text_leaves(item, property_spec(spec, key))


def _json_value_text(value):
    """Use plain decimals for the compact grammar instead of exponent notation."""
    if type(value) is float and isfinite(value):
        return format(Decimal(str(value)), "f")
    if isinstance(value, dict):
        return "{" + ",".join(dump(key) + ":" + _json_value_text(item)
                              for key, item in sorted(value.items())) + "}"
    if isinstance(value, list):
        return "[" + ",".join(map(_json_value_text, value)) + "]"
    return dump(value)


def value_text(value, spec):
    if spec is None:
        if isinstance(value, list):
            return "[" + ",".join(value_text(item, None) for item in value) + "]"
        return atom(value)
    if isinstance(value, dict):
        return _json_value_text(value)
    if isinstance(spec, dict) and ("enum" in spec or "const" in spec):
        return atom(value, spec)
    if isinstance(value, list) and isinstance(spec, dict) and spec.get("type") == "array":
        return "[" + ",".join(value_text(item, spec.get("items", {})) for item in value) + "]"
    return _json_value_text(value)


def signature(schema):
    if not isinstance(schema, dict):
        return "value"
    if "const" in schema:
        return dump(schema["const"])
    if "enum" in schema:
        return "|".join(atom(value, schema) for value in schema["enum"])
    if (branches := alternatives(schema)) is not None:
        return "|".join(signature(branch) for branch in branches)
    kind = schema.get("type")
    if kind == "object":
        fields = [f"{atom(key)}{'' if key in schema.get('required', ()) else '?'}:{signature(spec)}"
                  for key, spec in sorted(schema.get("properties", {}).items())]
        if (extra := schema.get("additionalProperties", False)) is not False:
            fields.append("*:" + signature(extra))
        return "{" + ",".join(fields) + "}"
    if kind == "array":
        lo, hi = schema.get("minItems"), schema.get("maxItems")
        bounds = "" if lo is None and hi is None else f"{lo or 0}..{hi if hi is not None else ''}"
        return f"[{signature(schema.get('items', {}))}]" + bounds + ("!" if schema.get("uniqueItems") else "")
    if kind in {"integer", "number"}:
        label = "int" if kind == "integer" else "num"
        lo = f">{schema['exclusiveMinimum']}" if "exclusiveMinimum" in schema else schema.get("minimum", "")
        hi = f"<{schema['exclusiveMaximum']}" if "exclusiveMaximum" in schema else schema.get("maximum", "")
        if lo != "" or hi != "":
            bounds = lo if hi == "" and str(lo).startswith(">") else (
                hi if lo == "" and str(hi).startswith("<") else f"{lo}..{hi}"
            )
            return f"{label}({bounds})"
        return label
    return {"boolean": "bool", "string": "str", "null": "null"}.get(kind, "value")


NAME_ONLY = frozenset({"generate_overlay_ui", "textMessage"})
_CALL = re.compile(r"CALL ([\w.-]+)(?= |\Z)")
_KEYWORDS = frozenset("""
    type properties required additionalProperties minProperties maxProperties
    enum const minimum maximum exclusiveMinimum exclusiveMaximum multipleOf
    minLength maxLength pattern items minItems maxItems uniqueItems anyOf oneOf
    title description default example examples $schema $id $comment readOnly writeOnly deprecated
""".split())


def is_open(spec):
    return isinstance(spec, dict) and spec.get("type") == "string" and "enum" not in spec and "const" not in spec


@dataclass(frozen=True)
class Policy:
    open_string_tools: frozenset[str] | None = None
    max_string_len: int = 160
    blocked_open_tools: frozenset[str] = NAME_ONLY
    max_depth: int = 4
    max_items: int = 16
    max_additional_properties: int = 16

    def __post_init__(self):
        for name in ("max_string_len", "max_depth", "max_items", "max_additional_properties"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.open_string_tools is not None:
            object.__setattr__(self, "open_string_tools", frozenset(self.open_string_tools))
        object.__setattr__(self, "blocked_open_tools", frozenset(self.blocked_open_tools))


DEFAULT = Policy()


def property_spec(schema, key):
    return schema.get("properties", {}).get(key, schema.get("additionalProperties", False))


def _normalize(schema, policy, remaining, *, top=False):
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, dict) or schema.keys() - _KEYWORDS or remaining < 0:
        raise ValueError("Unsupported schema")
    result = dict(schema)
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    if any(item is not None and item not in _TYPE_CHECKS for item in kinds):
        raise ValueError("Unsupported type")
    if remaining <= 0 and any(item in {"array", "object"} for item in kinds):
        raise ValueError("Schema exceeds JSON depth limit")
    for keyword in ("anyOf", "oneOf"):
        if keyword in schema:
            # Logical nesting does not consume JSON container depth.
            result[keyword] = [_normalize(branch, policy, remaining) for branch in schema[keyword]]
    if "pattern" in schema:
        re.compile(schema["pattern"])
    if "string" in kinds and "enum" not in schema and "const" not in schema:
        result["minLength"] = schema.get("minLength", 1)
        result["maxLength"] = min(policy.max_string_len, schema.get("maxLength", policy.max_string_len))
    if "array" in kinds or "items" in schema:
        result["items"] = _normalize(schema.get("items", True), policy, remaining - 1)
        if "maxItems" not in schema:
            result["maxItems"] = policy.max_items
    if "object" in kinds or "properties" in schema or "additionalProperties" in schema:
        props = schema.get("properties", {})
        result["properties"] = {
            key: _normalize(spec, policy, remaining - 1) for key, spec in props.items()
        }
        extra = schema.get("additionalProperties", not top)
        if top and props and extra is True:
            extra = False
        result["additionalProperties"] = _normalize(extra, policy, remaining - 1)
        if extra is not False and "maxProperties" not in schema:
            result["maxProperties"] = len(props) + policy.max_additional_properties
    return result


def view(name, schema, policy=DEFAULT):
    """Return the bounded executable schema or None for a name-only offer."""
    if policy is None:
        return schema if is_simple_schema(schema) else None
    if name in policy.blocked_open_tools:
        return None
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return None
    try:
        # The compact top-level argument list does not consume JSON value depth.
        result = _normalize(schema, policy, policy.max_depth + 1, top=True)
        if policy.open_string_tools is not None and name not in policy.open_string_tools:
            if _permits_open_text(result):
                return None
    except (ValueError, TypeError, RecursionError, re.error, AttributeError):
        return None
    return result


def _permits_open_text(spec):
    if isinstance(spec, bool):
        return spec
    if "enum" in spec or "const" in spec:
        return False
    if (branches := alternatives(spec)) is not None:
        return any(map(_permits_open_text, branches))
    kind = spec.get("type")
    if kind == "object":
        return (any(map(_permits_open_text, spec.get("properties", {}).values()))
                or _permits_open_text(spec.get("additionalProperties", False)))
    if kind == "array":
        return _permits_open_text(spec.get("items", True))
    return kind in (None, "string")


def allowed_string(value):
    return all(unicodedata.category(char) not in {"Cc", "Cs", "Zl", "Zp"} for char in value)


PLOT_TOOLS = frozenset({"plotToTarget", "plotToTargetBuggy"})
DESTINATION_FIELDS = frozenset({"system", "station", "body", "destination"})


def _valid(name, args, schema, policy):
    if not all(property_spec(schema, key) is not False for key in args):
        return False
    if not is_valid_value(args, schema):
        return False
    if (policy is not None and name in PLOT_TOOLS and args.get("clear_nav_route") is not True
            and not any(args.get(key) for key in DESTINATION_FIELDS)):
        return False
    return policy is None or (
        len(args.keys() - schema.get("properties", {}).keys()) <= policy.max_additional_properties
        and all(
            allowed_string(key) and (
                key in schema.get("properties", {}) or len(key) <= policy.max_string_len
            ) and _within_limits(value, property_spec(schema, key), policy, policy.max_depth)
            for key, value in args.items()
        )
    )


def _within_limits(value, spec, policy, remaining):
    if isinstance(value, str):
        return allowed_string(value) and (
            channel(spec) == "closed_value" or len(value) <= policy.max_string_len
        )
    if isinstance(value, (dict, list)):
        if remaining <= 0:
            return False
        spec = spec if isinstance(spec, dict) else {}
        if (branches := alternatives(spec)) is not None:
            return any(is_valid_value(value, branch) and _within_limits(value, branch, policy, remaining)
                       for branch in branches)
        if isinstance(value, list):
            return len(value) <= spec.get("maxItems", policy.max_items) and all(
                _within_limits(item, spec.get("items", True), policy, remaining - 1) for item in value
            )
        properties = spec.get("properties", {})
        return (
            len(value.keys() - properties.keys()) <= policy.max_additional_properties
            and all(
                allowed_string(key) and (key in properties or len(key) <= policy.max_string_len)
                and _within_limits(item, property_spec(spec, key), policy, remaining - 1)
                for key, item in value.items()
            )
        )
    return type(value) is not float or isfinite(value)


def prompt(tools, utterance, neighbors, policy=None, *, triage_mode="v4"):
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
            if (extra := schema.get("additionalProperties", False)) is not False:
                fields.append("*:" + signature(extra))
        description = fn.get("description", "")
        if " Parameter schema: " in description:
            try:
                description = description.removesuffix(f" Parameter schema: {dump(original)}")
            except (ValueError, RecursionError):
                pass
        if policy is not None and schema is None:
            fields.append("hint-only")
        lines.append(f"{fn['name']}({','.join(fields)}): {description}")
    if triage_mode == "v5":
        system = SYSTEM_V5
        if policy is not None:
            system += (
                " Copy verbatim-str values exactly from the current request, inside JSON quotes."
                " A reference to an unnamed entity is missing an argument."
                " Follow relevant lookup mappings for custom wording."
            )
    else:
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
    if policy is not None and schema is not None and not _valid(name, args, schema, policy):
        raise ValueError(f"Invalid arguments for {name}")
    declared = schema.get("properties", {}) if schema is not None else args
    return "CALL " + name + "".join(
        f" {atom(key) if key in declared else dump(key)}={value_text(value, property_spec(schema, key) if schema is not None else None)}"
        for key, value in sorted(args.items())
    )


def read_atom(text, pos):
    if text.startswith('"', pos):
        return json.JSONDecoder().raw_decode(text, pos)
    match = SAFE.match(text, pos)
    if not match:
        raise ValueError("Expected compact atom")
    return match.group(), match.end()


def _object_pairs(pairs):
    keys = [key for key, _ in pairs]
    if keys != sorted(set(keys)):
        raise ValueError("Expected sorted, unique object keys")
    return dict(pairs)


_JSON = json.JSONDecoder(object_pairs_hook=_object_pairs)


def read_value(text, pos, spec):
    if text.startswith("{", pos):
        return _JSON.raw_decode(text, pos)
    spec = spec if isinstance(spec, dict) else {}
    finite_literal = "enum" in spec or "const" in spec
    kind = spec.get("type")
    if not finite_literal and (kind is None or alternatives(spec) is not None):
        return _JSON.raw_decode(text, pos)
    if text.startswith("[", pos):
        if finite_literal or kind != "array":
            return _JSON.raw_decode(text, pos)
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
    if "const" in spec or "enum" in spec:
        values = [spec["const"]] if "const" in spec else spec["enum"]
        matches = [v for v in values if atom(v, spec) == token]
        if len(matches) == 1:
            return matches[0], end
    if is_open(spec):
        raise ValueError("Expected quoted string")
    if kind != "string":
        try:
            value = json.loads(token)
        except ValueError:
            pass
        else:
            if _is_number(value) or value is None or isinstance(value, bool):
                return value, end
    return token, end


def parse(text, offered, policy=None):
    if text == "FALLBACK" or text in TRIAGE_NON_CALLS:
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
    args = {}
    pos = match.end()
    while pos < len(text):
        if text[pos] != " ":
            raise ValueError("Expected argument separator")
        key, pos = read_atom(text, pos + 1)
        if key in args or (args and key < next(reversed(args))) or not text.startswith("=", pos):
            raise ValueError("Expected sorted, unique key=value arguments")
        try:
            args[key], pos = read_value(text, pos + 1, property_spec(schema, key))
        except (ValueError, RecursionError):
            return None
    if _valid(name, args, schema, policy):
        return {"name": name, "arguments": args}
    return None
