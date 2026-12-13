"""Compile offered schemas into the compact codec's canonical completion language."""
import json
from functools import lru_cache
from math import ceil

from .codec import (DEFAULT, DESTINATION_FIELDS, PLOT_TOOLS, alternatives, atom,
                    dump, is_valid_value, schemas, view)


_GBNF_ESCAPES = {code: rf"\x{code:02x}" for code in range(32)}
_GBNF_ESCAPES.update({ord('"'): r'\"', ord("\\"): r'\\'})


@lru_cache(maxsize=2048)
def literal(value):
    return '"' + value.translate(_GBNF_ESCAPES) + '"'


def digits(lo, hi):
    return literal(str(lo)) if lo == hi else f"[{lo}-{hi}]"


def decimal(lo, hi, width):
    """Cover a fixed-width interval with at most three branches per position."""
    if width == 1:
        return digits(lo, hi)
    place = 10 ** (width - 1)
    first, lower = divmod(lo, place)
    last, upper = divmod(hi, place)
    if first == last:
        return digits(first, first) + " " + decimal(lower, upper, width - 1)
    branches = []
    if lower:
        branches.append(digits(first, first) + " " + decimal(lower, place - 1, width - 1))
        first += 1
    if upper < place - 1:
        branches.append(digits(last, last) + " " + decimal(0, upper, width - 1))
        last -= 1
    if first <= last:
        suffix = "[0-9]" if width == 2 else f"[0-9]{{{width - 1}}}"
        branches.append(digits(first, last) + " " + suffix)
    return "(" + " | ".join(branches) + ")"


def integers(lo, hi):
    for sign, start, end in (('"-" ', max(1, -hi), -lo), ("", max(0, lo), hi)):
        if start > end:
            continue
        for width in range(len(str(start)), len(str(end)) + 1):
            floor = 0 if width == 1 else 10 ** (width - 1)
            yield sign + decimal(max(floor, start), min(10 ** width - 1, end), width)


def scalar_values(schema):
    kind = schema.get("type")
    if "const" in schema:
        values = [schema["const"]]
        checks = {key: value for key, value in schema.items() if key != "const"}
    elif "enum" in schema:
        values = schema["enum"]
        checks = {key: value for key, value in schema.items() if key != "enum"}
    elif kind == "boolean":
        values, checks = [True, False], schema
    elif kind == "null":
        values, checks = [None], schema
    else:
        return None
    return tuple(sorted({dump(value) for value in values if is_valid_value(value, checks)}))



class Compiler:
    def __init__(self):
        self.rules = []
        self.names = {}
        self.char = None
        self.generic = lru_cache(None)(self.generic)

    def rule(self, alternatives):
        alternatives = list(alternatives)
        if not alternatives:
            return None
        expression = " | ".join(alternatives)
        if expression not in self.names:
            name = self.names[expression] = f"r-{len(self.rules)}"
            self.rules.append(f"{name} ::= {expression}")
        return self.names[expression]

    def value(self, schema, policy, remaining, *, json_context=False):
        if schema is False:
            return None
        schema = {} if schema is True else schema
        kind = schema.get("type")
        values = scalar_values(schema)
        if values is not None:
            return self.rule(literal(value if json_context else atom(json.loads(value), schema))
                             for value in values)
        if (branches := alternatives(schema)) is not None:
            return self.rule(rule for branch in branches if (
                rule := self.value(branch, policy, remaining, json_context=True)
            ))
        if kind == "string":
            return self.open_string(schema, policy)
        if kind == "integer":
            lo, hi = schema.get("minimum"), schema.get("maximum")
            if type(lo) is int and type(hi) is int and hi - lo <= 10_000:
                if "multipleOf" in schema:
                    return self.rule(literal(str(n)) for n in range(lo, hi + 1)
                                     if is_valid_value(n, schema))
                if "exclusiveMinimum" in schema:
                    lo = max(lo, int(schema["exclusiveMinimum"] // 1) + 1)
                if "exclusiveMaximum" in schema:
                    hi = min(hi, ceil(schema["exclusiveMaximum"]) - 1)
                return self.rule(integers(lo, hi))
        if kind in {"integer", "number"}:
            sign = '' if max(schema.get("minimum", -1), schema.get("exclusiveMinimum", -1)) >= 0 else '"-"? '
            fraction = ' ("." [0-9]{1,6})?' if kind == "number" else ""
            return self.rule([sign + '("0" | [1-9] [0-9]{0,9})' + fraction])
        if kind == "array":
            return self.array(schema, policy, remaining, json_context=json_context) if remaining else None
        if kind == "object":
            return self.object(schema, policy, remaining) if remaining else None
        return self.generic(policy, remaining)

    def generic(self, policy, remaining):
        rules = ['"null"', '"true"', '"false"']
        rules.append(self.value({"type": "number"}, policy, remaining))
        rules.append(self.open_string({"minLength": 0}, policy))
        if remaining:
            rules.append(self.array({"items": True}, policy, remaining, json_context=True))
            rules.append(self.object({"additionalProperties": True}, policy, remaining))
        return self.rule(rules)

    def open_string(self, schema, policy):
        char = self.char
        if char is None:
            char = self.char = self.rule([
                r'[^"\\\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]',
                literal(r'\"'),
                literal(r'\\'),
            ])
        lo, hi = schema.get("minLength", 0), schema.get("maxLength", policy.max_string_len)
        if lo > hi:
            return None
        body = self.large_repeat(char, lo, hi) if hi > 2000 else f"{char}{{{lo},{hi}}}"
        quote = literal('"')
        return self.rule([f"{quote} {body} {quote}"])

    def large_repeat(self, symbol, minimum, maximum):
        """Keep large bounds exact despite llama.cpp's GBNF repetition limits."""
        @lru_cache(None)
        def power(bit):
            if bit == 0:
                return symbol
            half = power(bit - 1)
            return self.rule([f"{half} {half}"])

        @lru_cache(None)
        def upto(count):
            if count == 0:
                return '""'
            bit = count.bit_length() - 1
            take = 1 << bit
            return self.rule([upto(take - 1), f"{power(bit)} {upto(count - take)}"])

        fixed = [power(bit) for bit in range(minimum.bit_length()) if minimum & (1 << bit)]
        tail = f"{symbol}*" if maximum is None else upto(maximum - minimum)
        return " ".join([*fixed, tail])

    def array(self, schema, policy, remaining, *, json_context=False):
        lo, hi = schema.get("minItems", 0), schema.get("maxItems", policy.max_items) if policy else schema.get("maxItems")
        items = schema.get("items", True)
        text = lambda value: dump(value) if json_context else atom(value, items)
        values = scalar_values(items) if isinstance(items, dict) else None
        if schema.get("uniqueItems") and hi != 0 and (
            (values is not None and len(values) <= 8) or (
                isinstance(items, dict) and items.get("type") == "integer"
                and type(items.get("minimum")) is int and type(items.get("maximum")) is int
                and items["maximum"] - items["minimum"] <= 7
            )
        ):
            if values is None:
                values = tuple(str(i) for i in range(items["minimum"], items["maximum"] + 1)
                               if is_valid_value(i, items))
            # JSON Schema considers numerically equal numbers duplicates, independently of booleans.
            def identity(value):
                parsed = json.loads(value)
                return ("number", parsed) if type(parsed) in (float, int) else ("literal", value)

            groups = {}
            for value in values:
                groups.setdefault(identity(value), []).append(literal(text(json.loads(value))))
            choices = tuple(self.rule(group) for group in groups.values())
            hi = len(choices) if hi is None else min(hi, len(choices))
            if lo > hi:
                return None

            @lru_cache(None)
            def tail(used):
                count = used.bit_count()
                branches = ['"]"'] if count >= lo else []
                if count < hi:
                    comma = '"," ' if count else ""
                    for i, item in enumerate(choices):
                        if not used & (1 << i):
                            rest = tail(used | (1 << i))
                            branches.append(f"{comma}{item} {rest}")
                return self.rule(branches)

            return self.rule([f'"[" {tail(0)}'])

        item = self.value(items, policy or DEFAULT, remaining - 1, json_context=json_context)
        branches = ['"[]"'] if lo == 0 else []
        if item and (hi is None or hi > 0) and (hi is None or lo <= hi):
            low = max(lo - 1, 0)
            if low > 2000 or (hi is not None and hi > 2001):
                symbol = self.rule([f'"," {item}'])
                suffix = " " + self.large_repeat(symbol, low, None if hi is None else hi - 1)
            else:
                if hi is None:
                    repeats = f"{{{low},}}" if low else "*"
                else:
                    repeats = f"{{{low},{hi - 1}}}"
                suffix = f' ("," {item}){repeats}' if hi != 1 else ""
            branches.append(f'"[" {item}{suffix} "]"')
        return self.rule(branches)

    def object(self, schema, policy, remaining):
        args = self.fields(schema, policy, remaining, compact=False)
        return self.rule([f'"{{" {args} "}}"']) if args else None

    def fields(self, schema, policy, remaining, *, compact, needs_destination=False):
        fields = schema.get("properties", {})
        required = set(schema.get("required", ()))
        extra = schema.get("additionalProperties", False)
        minimum = schema.get("minProperties", 0)
        maximum = schema.get("maxProperties", len(fields) + (
            policy.max_additional_properties if extra is not False else 0
        ))
        value_policy = policy or DEFAULT
        properties = [
            (key, self.array(value, policy, remaining) if policy is None and value.get("type") == "array"
             else self.value(value, value_policy, remaining - 1, json_context=not compact))
            for key, value in sorted(fields.items())
        ]
        for key in sorted(required - fields.keys()):
            if extra is False:
                return None
            properties.append((key, self.value(extra, value_policy, remaining - 1,
                                               json_context=not compact)))
        properties.sort()
        extra_value = self.value(extra, value_policy, remaining - 1, json_context=not compact)
        extra_field = None
        if extra_value:
            key_rule = self.open_string({}, value_policy)
            extra_field = f"{key_rule} {literal('=' if compact else ':')} {extra_value}"

        @lru_cache(None)
        def tail(index, count, has_target=False, extra_count=0):
            branches = []
            if index == len(properties):
                if minimum <= count <= maximum and (has_target or not needs_destination):
                    branches.append('""')
            else:
                key, value = properties[index]
                if key not in required and (skip := tail(index + 1, count, has_target, extra_count)):
                    branches.append(skip)
                if value and count < maximum:
                    prefix = " " if compact else "," if count else ""
                    field = literal(prefix + ((atom(key) if key in fields else dump(key)) + "=" if compact else dump(key) + ":"))
                    target = has_target or key in DESTINATION_FIELDS
                    if needs_destination and key == "clear_nav_route" and not has_target:
                        for flag in (True, False):
                            if (is_valid_value(flag, fields[key])
                                    and (rest := tail(index + 1, count + 1, flag, extra_count))):
                                branches.append(f"{field} {literal(dump(flag))} {rest}")
                    elif (rest := tail(index + 1, count + 1, target if needs_destination else False, extra_count)):
                        branches.append(f"{field} {value} {rest}")
            if (extra_field and count < maximum and extra_count < value_policy.max_additional_properties
                    and (rest := tail(index, count + 1, has_target, extra_count + 1))):
                prefix = literal(" " if compact else "," if count else "")
                branches.append(f"{prefix} {extra_field} {rest}")
            return self.rule(branches)

        return tail(0, 0)

    def tool(self, name, schema, policy=None):
        bounded = view(name, schema, policy)
        if bounded is None:
            return self.rule([literal(name)])
        remaining = (policy or DEFAULT).max_depth + 1
        args = self.fields(bounded, policy, remaining, compact=True,
                           needs_destination=policy is not None and name in PLOT_TOOLS)
        return self.rule([f"{literal(name)} {args}"]) if args else self.rule([literal(name)])


def compile_grammar(tools, policy=None, *, triage_mode="v4"):
    return _compile_offered(schemas(tools), policy, triage_mode=triage_mode)


def _compile(catalog, policy=None, *, triage_mode="v4"):
    return _compile_offered(json.loads(catalog), policy, triage_mode=triage_mode)


def _compile_offered(offered, policy, *, triage_mode="v4"):
    compiler = Compiler()
    alternatives = [rule for name, schema in sorted(offered.items())
                    if (rule := compiler.tool(name, schema, policy))]
    if triage_mode == "v5":
        root = 'root ::= "ACTION" | "CONTEXT" | "CHAT" | "UNKNOWN"'
    else:
        root = 'root ::= "FALLBACK"'
    if alternatives:
        root += ' | "CALL " ( ' + " | ".join(alternatives) + " )"
    return "\n".join([root, *compiler.rules]) + "\n"
