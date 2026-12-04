"""Compile offered schemas into the compact codec's canonical completion language."""
import json
from functools import lru_cache

from .codec import DESTINATION_FIELDS, PLOT_TOOLS, atom, dump, is_open, is_valid_value, schemas, view


def literal(value):
    escaped = [f"\\x{ord(char):02x}" if ord(char) < 32 else
               json.dumps(char, ensure_ascii=False)[1:-1] for char in value]
    return '"' + "".join(escaped) + '"'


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
    elif "enum" in schema:
        values = schema["enum"]
    elif kind == "boolean":
        values = [True, False]
    elif kind == "null":
        values = [None]
    else:
        return None
    return tuple(sorted({dump(value) for value in values if is_valid_value(value, schema)}))


class Compiler:
    def __init__(self):
        self.rules = []

    def rule(self, alternatives):
        alternatives = list(alternatives)
        if not alternatives:
            return None
        name = f"r-{len(self.rules)}"
        self.rules.append(f"{name} ::= " + " | ".join(alternatives))
        return name

    def scalar(self, schema):
        if is_open(schema):
            return self.open_string(schema)
        values = scalar_values(schema)
        if values is not None:
            return self.rule(literal(atom(json.loads(value), schema)) for value in values)
        lo, hi = schema["minimum"], schema["maximum"]
        if "exclusiveMinimum" in schema:
            lo = max(lo, int(schema["exclusiveMinimum"] // 1) + 1)
        if "exclusiveMaximum" in schema:
            from math import ceil
            hi = min(hi, ceil(schema["exclusiveMaximum"]) - 1)
        if "multipleOf" in schema:
            return self.rule(literal(str(n)) for n in range(lo, hi + 1) if is_valid_value(n, schema))
        return self.rule(integers(lo, hi))

    def open_string(self, schema):
        char = self.rule([
            r'[^"\\\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]',
            literal(r'\"'),
            literal(r'\\'),
        ])
        lo, hi = schema["minLength"], schema["maxLength"]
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

    def array(self, schema):
        lo, hi = schema.get("minItems", 0), schema.get("maxItems")
        items = schema["items"]
        if schema.get("uniqueItems") and hi != 0:
            values = scalar_values(items)
            if values is None:
                values = tuple(str(i) for i in range(items["minimum"], items["maximum"] + 1)
                               if is_valid_value(i, items))
            # JSON Schema considers numerically equal numbers duplicates, independently of booleans.
            def identity(value):
                parsed = json.loads(value)
                return ("number", parsed) if type(parsed) in (float, int) else ("literal", value)

            groups = {}
            for value in values:
                groups.setdefault(identity(value), []).append(literal(atom(json.loads(value), items)))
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

        item = self.scalar(items)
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

    def tool(self, name, schema, policy=None):
        schema = view(name, schema, policy)
        if schema is None:
            return self.rule([literal(name)])
        needs_destination = policy is not None and name in PLOT_TOOLS
        required = set(schema.get("required", ()))
        fields = schema.get("properties", {})
        if required - fields.keys():
            return None
        minimum, maximum = schema.get("minProperties", 0), schema.get("maxProperties", len(fields))
        properties = [
            (key, self.array(value) if value.get("type") == "array" else self.scalar(value))
            for key, value in sorted(fields.items())
        ]

        @lru_cache(None)
        def tail(index, count, has_target=False):
            if index == len(properties):
                return '""' if minimum <= count <= maximum and (has_target or not needs_destination) else None
            key, value = properties[index]
            branches = []
            if key not in required and (skip := tail(index + 1, count, has_target)):
                branches.append(skip)
            if value and count < maximum:
                field = literal(" " + atom(key) + "=")
                if needs_destination and key == "clear_nav_route" and not has_target:
                    for flag in (True, False):
                        if (is_valid_value(flag, fields[key])
                                and (rest := tail(index + 1, count + 1, flag))):
                            branches.append(f"{field} {literal(dump(flag))} {rest}")
                elif (rest := tail(index + 1, count + 1, has_target or key in DESTINATION_FIELDS)):
                    branches.append(f"{field} {value} {rest}")
            return self.rule(branches)

        return self.rule([f"{literal(name)} {args}"]) if (args := tail(0, 0)) else None


def compile_grammar(tools, policy=None):
    return _compile(dump(schemas(tools)), policy)


def _compile(catalog, policy=None):
    compiler = Compiler()
    alternatives = [rule for name, schema in json.loads(catalog).items()
                    if (rule := compiler.tool(name, schema, policy))]
    root = 'root ::= "FALLBACK"'
    if alternatives:
        root += ' | "CALL " ( ' + " | ".join(alternatives) + " )"
    return "\n".join([root, *compiler.rules]) + "\n"
