"""Frozen prefill head and raw confidence gates."""
import math

import numpy as np

from .codec import is_simple_schema


DEFAULT_FREEZE = {
    "head_law": {"intercept": -1.5802976678013847, "slope": 1.52398868193288},
    "call_law": {"alpha": 3.0, "c_norm": -5.821104637961656e-06},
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


def features(probability, completion, pieces, scores, margin):
    name = completion.split(" ", 2)[1]
    name_end = len(("CALL " + name).encode())
    name_scores, arg_scores = [], []
    start = 0
    for piece, score in zip(pieces, scores, strict=True):
        end = start + len(piece)
        if end > 5 and start < name_end:
            name_scores.append(score)
        if end > name_end + 1:
            arg_scores.append(score)
        start = end
    return dict(head_prob=probability, first_token_margin=margin,
                tool_name_logprob=sum(name_scores), arg_min_logprob=min(arg_scores, default=0.0))


def signal_value(values, signal):
    if signal == "tool_name_plus_arg_min":
        return values["tool_name_logprob"] + values["arg_min_logprob"]
    if signal == "min_name_arg_logprob":
        return min(values["tool_name_logprob"], values["arg_min_logprob"])
    return values[signal]


def gate_value(values, policy):
    fit = policy.get("fit")
    if fit is None:
        return signal_value(values, policy.get("signal", "tool_name_logprob"))
    vector = np.array([values[key] for key in FEATURES])
    return float(((vector - fit["center"]) / fit["scale"]) @ fit["weights"] + fit["intercept"])


def abort_checker(offered, gates):
    kinds = {name.encode(): "call" if is_simple_schema(schema) else "hint"
             for name, schema in offered.items()}
    text = bytearray()
    name_end = None
    name_scores = {family: [] for family in FAMILIES}
    arg_lp = dict.fromkeys(FAMILIES, 0.0)

    def check(piece, samples):
        nonlocal name_end
        start = len(text)
        text.extend(piece)
        if len(samples) == 1 and piece and b"FALLBACK".startswith(piece):
            return "token0_fallback"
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
        if gates is None or not text.startswith(b"CALL "):
            return None
        name = bytes(text[5:name_end])
        possible = {kind for candidate, kind in kinds.items()
                    if (candidate == name if name_end is not None else candidate.startswith(name))}
        for kind in possible:
            policy = gates[kind]
            if policy["cutoff"] is None:
                continue
            family = policy["family"]
            bound = dict(tool_name_logprob=sum(name_scores[family]), arg_min_logprob=arg_lp[family],
                         first_token_margin=getattr(samples[0], family + "_margin"))
            if gate_value(bound, policy) >= policy["cutoff"]:
                return None
        return "tg_aborted"

    return check


def k_eff(k, k_max=10.0):
    return max(2.0, min(float(k), k_max))


def head_cutoff_fn(k, head_law, k_max=10.0):
    z = head_law["intercept"] + head_law["slope"] * math.log(k_eff(k, k_max))
    return 1.0 / (1.0 + math.exp(-z))


def call_cutoff_fn(k, call_law, k_max=10.0):
    return call_law["c_norm"] * ((k_eff(k, k_max) - 1.0) ** call_law["alpha"])
