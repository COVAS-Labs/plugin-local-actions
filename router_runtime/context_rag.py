"""Section retrieval and a selective sufficiency gate for COVAS:NEXT context."""

from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import re
from threading import Lock
import unicodedata

import numpy as np


_HEADING = re.compile(r"^# ([^\r\n]+)\r?$", re.MULTILINE)
_EVENT = re.compile(r"^\[(?:(?:IMPORTANT )?(?:Game|External) Event, |Quest [^\]]+\])")
_TAG = re.compile(r"^(\[[^\]\n]+\])\s*")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_FIELD = re.compile(r"""^\s*(?:-\s+)?([^:\n]+):(?:[ \t]+(.*)|[ \t]*)$""")
_MISSING = {"", "null", "~", "none", "unknown", "unavailable", "n a", "not available", "not scanned", "unidentified"}
_MODES = {"granite_raw", "granite_descriptor", "hybrid"}
# Context RAG v1 calibration, 2% false-answerable target. Dense ablations
# require their own thresholds. Passing None explicitly always abstains.
DEFAULT_HYBRID_ANSWERABLE_THRESHOLD = 0.8757470348477363
_MODE_DEFAULT = object()


@dataclass(frozen=True)
class ContextSection:
    section_key: str
    text: str
    role: str

    @property
    def kind(self):
        return self.section_key.split(":", 1)[0]


def _blocks(lines):
    """Split YAML siblings, keeping an indentless sequence with its mapping key."""
    indents = [len(line) - len(line.lstrip()) for line in lines if line.strip()]
    if not indents:
        return
    indent = min(indents)
    start = 0
    mapping = not lines[0].lstrip().startswith("- ")
    for index, line in enumerate(lines[1:], 1):
        content = line.lstrip()
        same_level = len(line) - len(content) == indent
        if same_level and content and not (mapping and content.startswith("- ")):
            yield lines[start:index]
            start = index
            mapping = not content.startswith("- ")
    yield lines[start:]


def _split_text(text, limit):
    while len(text) > limit:
        end = text.rfind(" ", 0, limit + 1)
        if end <= 0:
            end = limit
        yield text[:end]
        text = text[end:].lstrip()
    if text:
        yield text


def _yaml_units(lines, lead, limit):
    for block in _blocks(lines):
        text = "\n".join(block).rstrip()
        if len(lead) + len(text) <= limit:
            yield lead, text
            continue
        first = block[0].strip()
        # A long collection can keep its parent labels when descending to entries.
        if len(block) > 1 and first.endswith(":") and not first.startswith("- "):
            nested = lead + block[0].rstrip() + "\n"
            if len(nested) < limit // 2 and any(line.strip() for line in block[1:]):
                yield from _yaml_units(block[1:], nested, limit)
                continue
        # A single oversized entry has no safe sibling boundary. Prefer line breaks.
        for line in block:
            indent = line[:len(line) - len(line.lstrip())]
            if len(lead) + len(indent) >= limit:
                indent = ""
            for part in _split_text(line.lstrip(), limit - len(lead) - len(indent)):
                yield lead, indent + part


def _status_chunks(text, limit):
    if len(text) <= limit:
        yield text
        return
    header, _, body = text.partition("\n")
    prefix = header + "\n"
    if len(prefix) >= limit:
        raise ValueError(f"Chunk limit must fit status heading {header!r} and its content")
    lead, parts, size = "", [], len(prefix)
    for next_lead, unit in _yaml_units(body.splitlines(), "", limit - len(prefix)):
        if parts and (next_lead != lead or size + 1 + len(unit) > limit):
            yield prefix + lead + "\n".join(parts)
            parts = []
        if not parts:
            lead, size = next_lead, len(prefix) + len(next_lead)
        size += len(unit) + bool(parts)
        parts.append(unit)
    if parts:
        yield prefix + lead + "\n".join(parts)


def _query_index(messages):
    return next((index for index in range(len(messages) - 1, -1, -1)
                 if messages[index].get("role") == "user"), None)


def parse_context_sections(
    messages: Sequence[Mapping], *, max_chunk_chars: int = 850,
) -> list[ContextSection]:
    """Return bounded chunks in prompt order with stable parent section keys."""
    if max_chunk_chars < 32:
        raise ValueError("max_chunk_chars must be at least 32")
    counts = Counter()
    sections = []
    for message in messages[:_query_index(messages)]:
        role, content = message.get("role"), message.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        if role == "user" and content.startswith("# "):
            headings = list(_HEADING.finditer(content))
            for index, heading in enumerate(headings):
                end = headings[index + 1].start() if index + 1 < len(headings) else len(content)
                name = heading[1].strip()
                body = content[heading.end():end].strip("\r\n")
                text = f"# {name}" + (f"\n{body}" if body else "")
                sections.extend(ContextSection(f"status:{name}", part, role)
                                for part in _status_chunks(text, max_chunk_chars))
            continue
        kind = "dialogue"
        if role == "user":
            if content.startswith("[Ship logbook, "):
                kind = "logbook"
            elif _EVENT.match(content):
                kind = "event"
        key = f"{kind}:{counts[kind]}"
        counts[kind] += 1
        if len(content) <= max_chunk_chars:
            sections.append(ContextSection(key, content, role))
            continue
        tag = _TAG.match(content) if kind != "dialogue" else None
        prefix = tag[1] + " " if tag and len(tag[1]) + 1 < max_chunk_chars else ""
        remainder = content[tag.end():] if prefix else content
        sections.extend(ContextSection(key, prefix + part, role)
                        for part in _split_text(remainder, max_chunk_chars - len(prefix)))
    return sections


class SectionEmbeddingCache:
    """Bounded LRU for one encoder and one section text representation."""

    def __init__(self, encoder, max_entries: int = 4096):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.encoder = encoder
        self.max_entries = max_entries
        self._vectors = OrderedDict()
        self._lock = Lock()

    def encode(self, sections: Sequence[ContextSection], texts: Sequence[str]) -> np.ndarray:
        keys = [(section.section_key, sha256(text.encode("utf-8")).digest())
                for section, text in zip(sections, texts, strict=True)]
        with self._lock:
            missing = {key: text for key, text in zip(keys, texts, strict=True) if key not in self._vectors}
            vectors = self.encoder.encode(list(missing.values())) if missing else ()
            fresh = dict(zip(missing, vectors, strict=True))
            result = []
            for key in keys:
                if key in self._vectors:
                    vector = self._vectors.pop(key)
                else:
                    vector = fresh[key]
                self._vectors[key] = vector
                result.append(vector)
            while len(self._vectors) > self.max_entries:
                self._vectors.popitem(last=False)
            return np.stack(result) if result else np.empty((0, 0), dtype=np.float32)


@dataclass(frozen=True)
class _Topic:
    headings: tuple[str, ...]
    fields: tuple[str, ...]
    aliases: str
    bind_entity: bool = False


# Vocabulary tied to live status fields. A language synonym identifies the
# requested field; presence checks always use the structured English evidence.
_TOPICS = (
    _Topic(("gravity",), (), "gravity|schwerkraft|gravitation|gravite|gravedad|gravita|gravidade"),
    _Topic(("main ship status", "suit status", "srv status"), ("balance", "credits"),
           "balance|credit balance|kontostand|solde|saldo"),
    _Topic(("main ship",), ("fuel main",),
           "main tank|fuel main|haupttank|haupttankanzeige|reservoir principal|deposito principal|serbatoio principale|tanque principal"),
    _Topic(("location",), ("altitude",),
           "altitude|altitud|how high above|hoch uber|hohe|hauteur|altura|quota|in alto"),
    _Topic(("local system",), ("star type",),
           "star type|primary star|main star|hauptstern|etoile principale|estrella principal|estrella primaria|stella principale|estrela principal|estrela primaria"),
    _Topic(("powers in local system",), (), "powers|machte|puissances|potencias|potenze"),
    _Topic(("factions in local system",), ("reputation",),
           "reputation|reputacion|reputazione|reputacao|ruf|rufwert", True),
    _Topic(("stations in local system", "local system"), ("economy",),
           "economy|wirtschaft|economie|economia|economica", True),
    _Topic(("bodies in local system",), ("ring signals",),
           "ring|hotspot|anneau|point chaud|anillo|zona de concentracion|anello|zona di concentrazione|anel", True),
    _Topic(("community goals",), ("tier",),
           "tier|stufe|palier|paliers|nivel|livello|tramo de progreso", True),
    _Topic(("nav route", "first 20 systems of nav route"), ("jumps",),
           "jump count|jumps|sprunge|sauts|saltos|salti"),
    _Topic(("weapons target",), ("pilot name", "pilot name localised"),
           "pilot|flying|pilotennamen|anvisiert|pilote|pilota|piloto"),
    _Topic(("fleet carriers",), (), "fleet carrier|flottentrager|porte vaisseaux|portaaviones de flota|portaerei|porta frotas", True),
    _Topic(("active missions", "community goals"), ("reward",),
           "reward|belohnung|recompense|recompensa|ricompensa", True),
    _Topic(("suit information", "main ship"), ("loadout",),
           "loadout|ausrustungsname|configuration|equipamiento|configurazione|equipaggiamento|configuracao|equipamento"),
    _Topic(("available engineers",), (),
           "engineer|engineers|ingenieur|ingenieurs|ingenieure|ingeniero|ingenieros|ingegnere|ingegneri|engenheiro|engenheiros", True),
    _Topic(("main ship",), ("cargo contents", "cargo inventory"),
           "cargo|hold|frachtraum|soute|bodega|stiva|porao", True),
    _Topic(("friends status",), ("online count", "online friends"),
           "friend|friends|freunde|amis|amigos|amici|contacts online|listed online|contatti"),
    _Topic(("market", "station market"), ("buy price", "sell price", "price"),
           "price|sell for|selling for|buy for|market quote|credits per ton|preis|prix|precio|prezzo|preco|vende", True),
)
_TOPIC_ALIASES = tuple(tuple(topic.aliases.split("|")) for topic in _TOPICS)
_PAY = ("pay", "pays", "payout", "rapporte", "paga", "pagan", "pagam")
_CREDITS = ("credit", "credits", "credite", "creditos", "crediti", "guthaben")
_FRIEND_LOCATION = _Topic(("friends status",), ("location", "star system", "system"), "", True)
_WHERE = ("where", "what system", "which system", "wo", "welchem system", "ou", "donde", "em qual sistema",
          "in che sistema", "in quale sistema", "onde", "en que sistema", "dans quel systeme")
_SCOPE = (
    (("suit", "anzug", "combinaison", "traje", "tuta", "traje espacial"), "suit information"),
    (("port", "station", "hafen", "puerto", "porto"), "stations in local system"),
    (("mission", "missione", "mision", "missao", "auftrag"), "active missions"),
)
_DESCRIPTIONS = {
    "main ship": "Starship identity, fuel remaining in the main tank, hull, jump range, cargo inventory and modules.",
    "location": "Current star system, planet, docking location and altitude above the surface.",
    "local system": "Star type and class, scoopability, system population, government and economy.",
    "stations in local system": "Ports and settlements, station names, orbit, docking, economies and services.",
    "bodies in local system": "Stars, planets and moons, body name, orbital rings and scanned signals or mining hotspots.",
    "nav route": "Plotted itinerary, remaining number of hyperspace jumps and systems along the route.",
    "active missions": "Current contracts, mission names, payment rewards, destinations, quantities and deadlines.",
    "weapons target": "Current selected ship and identification of its pilot, faction, bounty and legal status.",
    "fleet carriers": "Carrier names and current locations or destinations.",
    "suit information": "Equipped spacesuit loadout, weapons, upgrades and backpack inventory.",
    "friends status": "Number and names of friends currently online.",
    "available engineers": "Engineers unlocked or invited and their home systems.",
    "community goals": "Community goal name, progress tier and contribution.",
    "factions in local system": "Local faction names, reputation, influence and allegiance.",
    "powers in local system": "Powerplay powers present in the current system.",
    "gravity": "Current gravity reading at the surface.",
}
_QUESTION_START = set("""
    a am are at combien come como cosa che dans en quanto cuando quando welche welcher welches welchen wem
    qual quale quali quais quel quelle quels quais que quanta quanto quanti quantos
    cuantos cuanta wie wer was wo est is how what when where which who
    do does did have has can could tell show my our the in on de la le el il se o e
""".split())
_GENERIC_TITLES = _QUESTION_START | set("""
    commander comandante cmdr pilot pilote piloto station starport ship system
    systeme sistema schiff anzug loadout credits cr credit crediti creditos
    mission missione auftrag navigation nav route gravity altitude location
    name status online reward reputation ruf planet body ring hotspot fleet carrier
""".split())
_GENERIC_TITLES.update(alias for aliases in _TOPIC_ALIASES for alias in aliases if " " not in alias)
_QUOTED = re.compile(r'''["“«]([^"”»\n]+)["”»]|(?<!\w)'([^'\n]+)'(?!\w)''')


def _normalize(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(_WORD.findall("".join(char for char in folded if not unicodedata.combining(char))))


def _field_key(text):
    return _normalize(_CAMEL_CASE.sub(" ", text.strip("\"'")))


def _heading_name(section):
    return _field_key(section.section_key.split(":", 1)[1]) if section.kind == "status" else ""


def _under(heading, name):
    return heading == name or heading.startswith(name + " ")


def _has(text, phrase):
    return f" {phrase} " in f" {text} "


def _value_present(value):
    clean = value.strip().strip("\"'")
    return bool(clean and clean not in ("[]", "{}") and _normalize(clean) not in _MISSING)


def _field_values(lines):
    for index, line in enumerate(lines):
        match = _FIELD.match(line)
        if match:
            key, raw = match.groups()
            follows = index + 1 < len(lines) and (
                lines[index + 1].startswith(" " * (len(line) - len(line.lstrip()) + 1))
                or lines[index + 1].lstrip().startswith("- ")
            )
            # Nested collections and multiline scalars use following lines.
            value = raw or ("nested" if follows else "")
            yield _field_key(key), _value_present(value)


def _records(lines):
    """Find independent YAML records to keep a field paired with its entity."""
    children = []
    for block in _blocks(lines):
        first = block[0].lstrip()
        if first.startswith("- "):
            children.append(block)
        elif first.endswith(":") and len(block) > 1:
            children.extend(_records(block[1:]))
    return children


def _descriptor(section):
    if section.kind != "status":
        label = "Past conversation, " + section.role if section.kind == "dialogue" else section.kind
        return f"{label}\n{section.text}"
    heading = _heading_name(section)
    summary = next((summary for name, summary in _DESCRIPTIONS.items() if _under(heading, name)), "")
    if heading.endswith(" status") and heading != "friends status":
        summary = "Vehicle status, credits and account balance, controls, power and flight state."
    header, _, body = section.text.partition("\n")
    fields = dict.fromkeys(key for key, _ in _field_values(body.splitlines()))
    field_list = ", ".join(fields)[:180]
    return f"{header}\n{summary}\nFields: {field_list}\n{body}"


def _entities(query):
    """Keep contiguous title-case names, identifiers and quoted names."""
    strong, weak, run = [], [], []

    def finish():
        if run:
            phrase = _normalize(" ".join(run))
            if len(run) > 1:
                if any(word not in _GENERIC_TITLES for word in phrase.split()):
                    strong.append(phrase)
            elif len(phrase) > 1 and phrase not in _GENERIC_TITLES:
                weak.append(phrase)
            run.clear()

    for match in _QUOTED.finditer(query):
        phrase = _normalize(match[1] or match[2])
        if phrase:
            strong.append(phrase)
    last = -1
    for word in _WORD.finditer(query):
        token = word[0]
        if last >= 0 and query[last:word.start()] not in (" ", "-", ""):
            finish()
        last = word.end()
        normalized = _normalize(token)
        if token[0].isupper() or (run and token.isdigit()):
            if not run and normalized in _GENERIC_TITLES:
                continue
            run.append(token)
        else:
            finish()
    finish()
    return tuple(dict.fromkeys(strong)), tuple(dict.fromkeys(weak))


def _requested_topics(query):
    topics = []
    mission_words, _ = _SCOPE[-1]
    mission = any(_has(query, word) for word in mission_words)
    for topic, aliases in zip(_TOPICS, _TOPIC_ALIASES, strict=True):
        names = (*aliases, *topic.fields)
        if "reward" in topic.fields and mission:
            names += _PAY
        if "balance" in topic.fields and not mission and not any(
                _has(query, word) for word in (*_PAY, *_TOPIC_ALIASES[-1], "cost", "spent", "paid")):
            names += _CREDITS
        if not any(_has(query, name) for name in names):
            continue
        scoped = tuple(heading for words, heading in _SCOPE if heading in topic.headings
                       and any(_has(query, word) for word in words))
        # A price question mentioning a cargo item asks for a transaction field.
        if "cargo contents" in topic.fields and any(_has(query, word) for word in _TOPIC_ALIASES[-1]):
            continue
        if "online friends" in topic.fields and any(_has(query, word) for word in _WHERE):
            topic = _FRIEND_LOCATION
        topics.append((topic, scoped or topic.headings))
    return topics


@dataclass(frozen=True)
class _Evidence:
    heading: str
    body: str
    present: bool
    fields: frozenset
    records: tuple

    @classmethod
    def from_section(cls, section):
        body = section.text if section.kind != "status" else section.text.partition("\n")[2]
        lines = body.splitlines()
        records = tuple(
            (_normalize(" ".join(record)), frozenset(key for key, present in _field_values(record) if present))
            for record in _records(lines)
        ) if section.kind == "status" else ()
        return cls(_heading_name(section), _normalize(body), _value_present(body),
                   frozenset(key for key, present in _field_values(lines) if present), records)

    def supports(self, topic, names):
        if not self.present:
            return False
        if not topic.fields:
            return not names or any(_has(self.body, name) for name in names)
        if self.fields.isdisjoint(topic.fields):
            return False
        if not names:
            return True
        matching = [fields for body, fields in self.records if any(_has(body, name) for name in names)]
        if matching and any(fields.intersection(topic.fields) for _, fields in self.records):
            return any(fields.intersection(topic.fields) for fields in matching)
        return any(_has(self.body, name) for name in names)


@dataclass(frozen=True)
class RetrievedChunk:
    section: ContextSection
    similarity: float
    rank_score: float


@dataclass(frozen=True)
class ContextRetrievalResult:
    chunks: tuple[RetrievedChunk, ...]
    total_context_chars: int
    answerable_score: float
    pred_answerable: bool

    @property
    def retrieved_sections(self):
        return list(dict.fromkeys(hit.section.section_key for hit in self.chunks))

    @property
    def retrieved_chars(self):
        return sum(len(hit.section.text) for hit in self.chunks)


def _render(section):
    if section.kind == "dialogue":
        role = "Player" if section.role == "user" else "Assistant"
        return f"{role}: {section.text}"
    return section.text


def format_retrieved_context(result: ContextRetrievalResult, max_chars: int = 3600) -> str:
    """Render a budgeted prompt using complete chunks, in retrieval order."""
    parts, remaining = [], max_chars
    for hit in result.chunks:
        text = _render(hit.section)
        size = len(text) + (2 if parts else 0)
        if size <= remaining:
            parts.append(text)
            remaining -= size
    return "\n\n".join(parts)


class ContextRetriever:
    def __init__(self, encoder, *, mode="hybrid", answerable_threshold=_MODE_DEFAULT, top_k=5,
                 max_chunk_chars=850, max_chars=3600, cache_entries=4096):
        if mode not in _MODES:
            raise ValueError(f"Unknown context retrieval mode: {mode!r}")
        if answerable_threshold is _MODE_DEFAULT:
            answerable_threshold = DEFAULT_HYBRID_ANSWERABLE_THRESHOLD if mode == "hybrid" else None
        if answerable_threshold is not None and not 0 <= answerable_threshold <= 1:
            raise ValueError("answerable_threshold must be between zero and one")
        if max_chars < 1 or top_k < 1:
            raise ValueError("Context budget and top_k must be positive")
        self.encoder = encoder
        self.mode = mode
        self.answerable_threshold = answerable_threshold
        self.top_k = top_k
        self.max_chunk_chars = max_chunk_chars
        self.max_chars = max_chars
        self.cache = SectionEmbeddingCache(encoder, cache_entries)

    def retrieve(self, messages: Sequence[Mapping]) -> ContextRetrievalResult:
        query_index = _query_index(messages)
        if query_index is None:
            return ContextRetrievalResult((), 0, 0.0, False)
        query = messages[query_index].get("content")
        total = sum(len(content) for msg in messages[:query_index]
                    if isinstance(content := msg.get("content"), str))
        if not isinstance(query, str) or not query.strip():
            return ContextRetrievalResult((), total, 0.0, False)
        sections = parse_context_sections(messages, max_chunk_chars=self.max_chunk_chars)
        if not sections:
            return ContextRetrievalResult((), total, 0.0, False)

        texts = [section.text if self.mode == "granite_raw" else _descriptor(section) for section in sections]
        matrix = self.cache.encode(sections, texts)
        vector = self.encoder.encode([query])[0]
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
        similarities = np.clip(np.einsum("ij,j->i", matrix, vector) / np.maximum(norms, 1e-12), -1, 1)
        ranks = similarities.copy()
        evidence, topics, strong, weak = [], [], (), ()
        if self.mode == "hybrid":
            evidence = [_Evidence.from_section(section) for section in sections]
            strong, weak = _entities(query)
            topic_query = " " + _normalize(query) + " "
            for name in strong:
                topic_query = topic_query.replace(f" {name} ", " ")
            topics = _requested_topics(topic_query.strip())
            for index, facts in enumerate(evidence):
                ranks[index] += min(0.24, sum(0.12 for name in strong if _has(facts.body, name)))
                ranks[index] += min(0.12, sum(0.06 for name in weak if _has(facts.body, name)))
                for topic, headings in topics:
                    if any(_under(facts.heading, heading) for heading in headings):
                        ranks[index] += 0.12
                        if facts.supports(topic, strong if topic.bind_entity else ()):
                            ranks[index] += 0.13
        indices = self._select(sections, ranks, evidence, strong)
        if not indices:
            return ContextRetrievalResult((), total, 0.0, False)
        best = indices[0]
        background = max((float(similarities[index]) for index, section in enumerate(sections)
                          if section.section_key != sections[best].section_key), default=0.0)
        dense = float(similarities[best])
        score = 0.45 + 0.45 * dense + 0.10 * (dense - background)
        if evidence:
            selected = [evidence[index] for index in indices]
            if strong:
                coverage = sum(any(_has(facts.body, name) for facts in selected) for name in strong) / len(strong)
                score *= 0.55 + 0.45 * coverage
            elif weak and not any(_has(facts.body, name) for facts in selected for name in weak):
                score *= 0.94
            verified = 0
            for topic, headings in topics:
                topic_evidence = [facts for facts in selected if any(_under(facts.heading, name) for name in headings)]
                names = strong if topic.bind_entity else ()
                if any(facts.supports(topic, names) for facts in topic_evidence):
                    verified += 1
                else:
                    score *= 0.63
            if topics and verified == len(topics):
                score = 0.22 + 0.78 * score
            elif not topics:
                # Semantic proximity alone provides weaker support than a
                # matched, populated field in structured context.
                score *= 0.94
        score = max(0.0, min(1.0, score))
        chunks = tuple(RetrievedChunk(sections[index], float(similarities[index]), float(ranks[index]))
                       for index in indices)
        threshold = self.answerable_threshold
        return ContextRetrievalResult(chunks, total, score, threshold is not None and score >= threshold)

    def _select(self, sections, ranks, evidence, strong):
        selected, seen, selected_names, remaining = [], set(), set(), self.max_chars
        for index in np.argsort(-ranks, kind="stable"):
            section = sections[index]
            names = {name for name in strong if evidence and _has(evidence[index].body, name)}
            if section.section_key in seen:
                # A second chunk is useful when it supplies a different named record.
                if not names.difference(selected_names):
                    continue
            size = len(_render(section)) + (2 if selected else 0)
            if size > remaining:
                continue
            selected.append(index)
            seen.add(section.section_key)
            selected_names.update(names)
            remaining -= size
            if len(seen) == self.top_k:
                break
        return selected
