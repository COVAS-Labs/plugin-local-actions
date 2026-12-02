"""Frozen prefill head and raw confidence gates."""
import math

import numpy as np

from .codec import is_simple_schema


DEFAULT_FREEZE = {
    "head_law": {"cutoff": 0.90},
    "call_law": {"signal": "sum_sem0_logprob", "family": "raw", "t0_weight": 0.5, "cutoff": -0.20},
    "hint_policy": {"signal": "first_token_margin", "family": "raw", "cutoff": 0.2355632781982422},
}
FAMILIES = ("raw", "masked")
FEATURES = ("head_prob", "first_token_margin", "tool_name_logprob", "arg_min_logprob")


def sigmoid(values):
    return np.exp(-np.logaddexp(0, -values))


class Head:
    def __init__(self, artifact):
        self.center = np.asarray(artifact["center"], np.float32)
        self.scale = np.asarray(artifact["scale"], np.float32)
        self.layers = [(np.asarray(weight, np.float32), np.asarray(bias, np.float32))
                       for weight, bias in artifact["layers"]]

    def __call__(self, hidden):
        vector = (hidden - self.center) / self.scale
        for index, (weight, bias) in enumerate(self.layers):
            vector = weight @ vector + bias
            if index < len(self.layers) - 1:
                vector = np.tanh(vector)
        return float(sigmoid(vector[0]))


class SemanticSpanTracker:
    """Streaming byte-level classifier for Typed-DSL `CALL <name> k=v ...` tokens.

    Identifies whether each generated token overlaps semantic bytes (the tool name
    or an argument value) vs. pure syntax/boilerplate (CALL prefix, spaces, `=`,
    or argument keys such as `submenu` or `"hud mode"`).
    """

    def __init__(self):
        self.pos = 0
        self.state = "prefix"  # prefix -> name -> ws -> key -> value -> ws ...
        self.in_quote = False
        self.escape = False
        self.bracket_depth = 0
        self.token_index = 0

    def feed(self, piece: bytes) -> tuple[bool, bool]:
        """Advance over `piece` bytes; return `(is_token0, overlaps_semantic)`."""
        is_t0 = self.token_index == 0
        self.token_index += 1
        overlaps_sem = False

        for b in piece:
            if self.pos < 5:
                self.pos += 1
                if self.pos == 5:
                    self.state = "name"
                continue

            if self.state == "name":
                if b == 0x20:  # space ends tool name
                    self.state = "ws"
                else:
                    overlaps_sem = True
            elif self.state == "ws":
                if b != 0x20:
                    self.state = "key"
                    if b == 0x22:  # '"'
                        self.in_quote = True
            elif self.state == "key":
                if self.in_quote:
                    if self.escape:
                        self.escape = False
                    elif b == 0x5C:  # '\\'
                        self.escape = True
                    elif b == 0x22:  # '"'
                        self.in_quote = False
                else:
                    if b == 0x3D:  # '='
                        self.state = "value"
                    elif b == 0x22:  # '"'
                        self.in_quote = True
            elif self.state == "value":
                if self.in_quote:
                    overlaps_sem = True
                    if self.escape:
                        self.escape = False
                    elif b == 0x5C:
                        self.escape = True
                    elif b == 0x22:
                        self.in_quote = False
                elif self.bracket_depth > 0:
                    overlaps_sem = True
                    if b == 0x22:
                        self.in_quote = True
                    elif b == 0x5B:  # '['
                        self.bracket_depth += 1
                    elif b == 0x5D:  # ']'
                        self.bracket_depth -= 1
                else:
                    if b == 0x20:  # space ends unquoted value
                        self.state = "ws"
                    else:
                        overlaps_sem = True
                        if b == 0x22:
                            self.in_quote = True
                        elif b == 0x5B:
                            self.bracket_depth += 1
            self.pos += 1

        return is_t0, overlaps_sem


def features(probability, completion, pieces, scores, margin):
    name = completion.split(" ", 2)[1]
    name_end = len(("CALL " + name).encode())
    name_scores, arg_scores = [], []
    tracker = SemanticSpanTracker()
    t0_lp = 0.0
    sem_lp = 0.0
    start = 0
    for piece, score in zip(pieces, scores, strict=True):
        end = start + len(piece)
        if end > 5 and start < name_end:
            name_scores.append(score)
        if end > name_end + 1:
            arg_scores.append(score)
        is_t0, is_sem = tracker.feed(piece)
        if is_t0:
            t0_lp = score
        if is_sem:
            sem_lp += score
        start = end
    return dict(
        head_prob=probability,
        first_token_margin=margin,
        first_token_logprob=t0_lp,
        tool_name_logprob=sum(name_scores),
        arg_min_logprob=min(arg_scores, default=0.0),
        sum_sem_logprob=sem_lp,
        sum_sem0_logprob=t0_lp + sem_lp,
    )


def signal_value(values, signal):
    if signal == "tool_name_plus_arg_min":
        return values["tool_name_logprob"] + values["arg_min_logprob"]
    if signal == "min_name_arg_logprob":
        return min(values["tool_name_logprob"], values["arg_min_logprob"])
    if signal == "sum_sem0_logprob":
        return values["sum_sem0_logprob"]
    return values[signal]


def gate_value(values, policy):
    fit = policy.get("fit")
    if fit is None:
        sig = policy.get("signal", "sum_sem0_logprob")
        if sig == "sum_sem0_logprob" and "t0_weight" in policy:
            return float(policy["t0_weight"]) * values["first_token_logprob"] + values["sum_sem_logprob"]
        return signal_value(values, sig)
    vector = np.array([values[key] for key in FEATURES])
    return float(((vector - fit["center"]) / fit["scale"]) @ fit["weights"] + fit["intercept"])


def abort_checker(offered, gates):
    kinds = {name.encode(): "call" if is_simple_schema(schema) else "hint"
             for name, schema in offered.items()}
    text = bytearray()
    name_end = None
    name_scores = {family: [] for family in FAMILIES}
    arg_lp = dict.fromkeys(FAMILIES, 0.0)
    t0_lp = dict.fromkeys(FAMILIES, 0.0)
    sem_lp = dict.fromkeys(FAMILIES, 0.0)
    tracker = SemanticSpanTracker()

    def check(piece, samples):
        nonlocal name_end
        start = len(text)
        text.extend(piece)
        if len(samples) == 1 and piece and b"FALLBACK".startswith(piece):
            return "token0_fallback"
        is_t0, is_sem = tracker.feed(piece)
        if is_t0:
            for family in FAMILIES:
                t0_lp[family] = getattr(samples[-1], family + "_logprob")
        if is_sem:
            for family in FAMILIES:
                sem_lp[family] += getattr(samples[-1], family + "_logprob")
        if len(text) > 5 and name_end is None:
            name_end = text.find(b" ", 5)
            if name_end < 0:
                name_end = None
            if name_end is None or start < name_end:
                for family in FAMILIES:
                    name_scores[family].append(getattr(samples[-1], family + "_logprob"))
        if name_end is not None and len(text) > name_end + 1:
            for family in FAMILIES:
                arg_lp[family] = min(arg_lp[family], getattr(samples[-1], family + "_logprob"))
        if gates is None or not (text.startswith(b"CALL") and (len(text) <= 4 or text.startswith(b"CALL "))):
            return None
        if len(text) <= 5:
            # Before tool name bytes arrive, every offered tool kind is still possible
            possible = set(kinds.values())
        else:
            name = bytes(text[5:name_end])
            possible = {kind for candidate, kind in kinds.items()
                        if (candidate == name if name_end is not None else candidate.startswith(name))}
        for kind in possible:
            policy = gates[kind]
            if policy["cutoff"] is None:
                continue
            family = policy["family"]
            bound = dict(
                tool_name_logprob=sum(name_scores[family]),
                arg_min_logprob=arg_lp[family],
                first_token_margin=getattr(samples[0], family + "_margin"),
                first_token_logprob=t0_lp[family],
                sum_sem_logprob=sem_lp[family],
                sum_sem0_logprob=t0_lp[family] + sem_lp[family],
            )
            if gate_value(bound, policy) >= policy["cutoff"]:
                return None
        return "tg_aborted"

    return check


def k_eff(k, k_max=10.0):
    return max(2.0, min(float(k), k_max))


def head_cutoff_fn(k, head_law, k_max=10.0):
    if "cutoff" in head_law and "slope" not in head_law:
        return float(head_law["cutoff"])
    z = head_law["intercept"] + head_law["slope"] * math.log(k_eff(k, k_max))
    return 1.0 / (1.0 + math.exp(-z))


def call_cutoff_fn(k, call_law, k_max=10.0):
    if "cutoff" in call_law and "alpha" not in call_law:
        return float(call_law["cutoff"])
    return call_law["c_norm"] * ((k_eff(k, k_max) - 1.0) ** call_law["alpha"])


def call_policy_fn(k, call_law, k_max=10.0):
    policy = {
        "signal": call_law.get("signal", "min_name_arg_logprob"),
        "family": call_law.get("family", "raw"),
        "cutoff": call_cutoff_fn(k, call_law, k_max),
    }
    if "t0_weight" in call_law:
        policy["t0_weight"] = float(call_law["t0_weight"])
    return policy
