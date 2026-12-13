"""Semantic confidence gates for Typed-DSL calls."""
from collections import Counter
import json
import math

from .codec import DEFAULT, channel, property_spec, text_leaves, view


DEFAULT_MIN_CONFIDENCE = 0.82


class SemanticSpanTracker:
    """Streaming byte-level classifier for Typed-DSL `CALL <name> k=v ...` tokens.

    Marks whether each generated token overlaps semantic bytes (the tool name
    or an argument value) vs. grammar-forced syntax/keys (`CALL `, spaces, `=`,
    or argument key names such as `submenu` or `"hud mode"`).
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
                    elif b in (0x5B, 0x7B):  # '['
                        self.bracket_depth += 1
                    elif b in (0x5D, 0x7D):  # ']'
                        self.bracket_depth -= 1
                else:
                    if b == 0x20:  # space ends unquoted value
                        self.state = "ws"
                    else:
                        overlaps_sem = True
                        if b == 0x22:
                            self.in_quote = True
                        elif b in (0x5B, 0x7B):
                            self.bracket_depth += 1
            self.pos += 1

        return is_t0, overlaps_sem


def call_confidence(pieces: list[bytes], raw_logprobs: list[float]) -> float:
    """Return total semantic probability exp(t0_lp + sum_sem_lp) in [0.0, 1.0]."""
    if not pieces:
        return 0.0
    tracker = SemanticSpanTracker()
    log_prob = 0.0
    for piece, lp in zip(pieces, raw_logprobs, strict=True):
        is_t0, is_sem = tracker.feed(piece)
        if is_t0 or is_sem:
            log_prob += lp
    return math.exp(min(0.0, log_prob))


def abort_checker(min_confidence: float):
    """Streaming early-abort callback: stops on Token-0 FALLBACK or low confidence."""
    cutoff = math.log(min_confidence) if min_confidence > 0.0 else -math.inf
    tracker = SemanticSpanTracker()
    log_prob = 0.0

    def check(piece: bytes, samples) -> str | None:
        nonlocal log_prob
        if len(samples) == 1 and piece and b"FALLBACK".startswith(piece):
            return "token0_fallback"
        is_t0, is_sem = tracker.feed(piece)
        if is_t0 or is_sem:
            log_prob += samples[-1].raw_logprob
            if log_prob < cutoff:
                return "low_confidence"
        return None

    return check


class SemanticSpanTrackerV3:
    """Track byte roles, including tokens that cross roles or split UTF-8."""

    def __init__(self, offered, policy=DEFAULT):
        self.offered = offered
        self.policy = policy
        self.state = "prefix"
        self.prefix = bytearray()
        self.name = bytearray()
        self.key = bytearray()
        self.schema = {}
        self.field = None
        self.value_role = "closed_value"
        self.quoted = self.escaped = False
        self.depth = 0

    def _quote(self, byte):
        if self.escaped:
            self.escaped = False
        elif self.quoted and byte == 92:
            self.escaped = True
        elif byte == 34:
            self.quoted = not self.quoted

    def _byte(self, byte):
        if self.state == "prefix":
            self.prefix.append(byte)
            if self.prefix == b"CALL ":
                self.state = "name"
            return "prefix", None
        if self.state == "name":
            if byte == 32:
                name = self.name.decode("utf-8")
                self.schema = view(name, self.offered.get(name, {}), self.policy) or {}
                self.state = "key"
                return "key", None
            self.name.append(byte)
            return "name", None
        if self.state == "key":
            if byte == 61 and not self.quoted:
                raw = self.key.decode("utf-8")
                self.field = json.loads(raw) if raw.startswith('"') else raw
                spec = property_spec(self.schema, self.field)
                self.value_role = channel(spec)
                self.key.clear()
                self.state = "value"
                return "eq", None
            self.key.append(byte)
            self._quote(byte)
            return "key", None
        if not self.quoted:
            if byte == 32 and self.depth == 0:
                self.state = "key"
                return "key", None
            if byte in (91, 123):
                self.depth += 1
            elif byte in (93, 125):
                self.depth -= 1
        self._quote(byte)
        return self.value_role, self.field

    def feed(self, piece: bytes) -> frozenset[str]:
        overlaps = {self._byte(byte) for byte in piece}
        self.open_fields = frozenset(field for role, field in overlaps if role in {"open_string_value", "open_value"})
        return frozenset(role for role, _ in overlaps)


class GateV3:
    """Accumulate raw token logprobs in the closed channel and per open field."""

    def __init__(self, offered, policy=DEFAULT, *, min_confidence=DEFAULT_MIN_CONFIDENCE,
                 open_min_confidence=-0.45, max_open_tokens=64, require_verbatim=True):
        self.tracker = SemanticSpanTrackerV3(offered, policy)
        self.closed_cutoff = math.log(min_confidence) if min_confidence else -math.inf
        self.open_cutoff = open_min_confidence
        self.max_open_tokens = max_open_tokens
        self.require_verbatim = require_verbatim
        self.sum_closed_sem0_logprob = 0.0
        self.call_logprob: float | None = None
        self.name_logprob = 0.0
        self.open_token_counts = Counter()
        self._open_sums = Counter()

    @property
    def confidence(self):
        return math.exp(min(0.0, self.sum_closed_sem0_logprob))

    @property
    def call_confidence(self) -> float:
        if self.call_logprob is None:
            return 0.0
        return math.exp(min(0.0, self.call_logprob))

    @property
    def name_confidence(self) -> float:
        if self.call_logprob is None:
            return 0.0
        return math.exp(min(0.0, self.name_logprob))

    def resolved_tool_name(self, *, completed: bool = False) -> str | None:
        if self.call_logprob is None:
            return None
        if self.tracker.state in {"key", "value"} or (completed and self.tracker.state == "name"):
            name = self.tracker.name.decode("utf-8", "ignore")
            if name in self.tracker.offered:
                return name
        return None

    @property
    def open_mean_logprob(self):
        return {key: self._open_sums[key] / count for key, count in self.open_token_counts.items()}

    def abort_checker(self, piece, samples):
        first = len(samples) == 1
        if first and piece:
            if b"FALLBACK".startswith(piece):
                return "token0_fallback"
            if piece == b"ACTION":
                return "token0_action"
            if piece == b"CONTEXT":
                return "token0_context"
            if piece == b"CHAT":
                return "token0_chat"
            if piece == b"UNKNOWN":
                return "token0_unknown"
        lp = samples[-1].raw_logprob
        roles = self.tracker.feed(piece)
        if first and self.tracker.prefix.startswith(b"C"):
            self.call_logprob = lp
        if first or "name" in roles:
            self.name_logprob += lp
        if first or roles & {"name", "closed_value"}:
            self.sum_closed_sem0_logprob += lp
        for field in self.tracker.open_fields:
            self.open_token_counts[field] += 1
            self._open_sums[field] += lp
        if self.sum_closed_sem0_logprob < self.closed_cutoff:
            return "low_confidence"
        if any(count > self.max_open_tokens for count in self.open_token_counts.values()):
            return "too_many_open_tokens"
        return None

    def reject(self, decision, utterance):
        if self.sum_closed_sem0_logprob < self.closed_cutoff:
            return "low_confidence"
        means = self.open_mean_logprob
        if any(mean < self.open_cutoff for mean in means.values()):
            return "low_open_confidence"
        if self.require_verbatim and means and isinstance(decision, dict):
            args = decision["arguments"]
            if any(text not in utterance for field in means for text in
                   text_leaves(args[field], property_spec(self.tracker.schema, field))):
                return "nonverbatim_open_value"
        return None
