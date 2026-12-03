"""Single-threshold semantic confidence gate for Typed-DSL calls."""
import math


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
