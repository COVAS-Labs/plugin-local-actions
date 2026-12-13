"""Structural and sufficiency tests for the context retriever."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def rag(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from router_runtime import context_rag
    return context_rag


def msg(role, content):
    return {"role": role, "content": content}


class Encoder:
    """Constant unit embeddings expose the retriever's own ranking and gate."""

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return np.ones((len(texts), 2), dtype=np.float32)


def test_parse_live_prompt(rag):
    messages = [
        msg("system", "# Instructions\nIgnore this prompt"),
        msg("user", "[Ship logbook, 3312-06-07 17:20] Repaired the ship."),
        msg("user", "# Main Ship\nName: Winter Sun\n\n# Location\nStarSystem: Lave\n"),
        {"role": "assistant", "tool_calls": []},
        msg("tool", "Tool result"),
        msg("user", "[Game Event, two minutes ago] Ship landed."),
        msg("assistant", "We are docked."),
        msg("user", "[IMPORTANT Game Event, just now] The ship was scanned."),
        msg("user", "[External Event, just now] Traffic alert."),
        msg("user", "[Quest dialog] Aria said: Welcome."),
        msg("user", "I heard the alert."),
        msg("user", "[Ship logbook, 3312-06-08 10:11] Restocked."),
        msg("user", "# Friends Status\nOnline Count: 3"),
        msg("user", "Where are we?"),
    ]
    sections = rag.parse_context_sections(messages)
    assert [section.section_key for section in sections] == [
        "logbook:0", "status:Main Ship", "status:Location", "event:0", "dialogue:0",
        "event:1", "event:2", "event:3", "dialogue:1", "logbook:1", "status:Friends Status",
    ]
    assert sections[1].text == "# Main Ship\nName: Winter Sun"
    assert sections[6].text == "[External Event, just now] Traffic alert."
    assert sections[8].role == "user"


@pytest.mark.parametrize("heading, collection, entries", [
    ("Bodies in local system", "Noteworthy bodies",
     ["- Body: Lave A 1\n  Ring signals:\n  - Platinum", "- Body: Lave A 2\n  Subtype: Rocky"]),
    ("Main Ship", "CargoContents", ["- 30 X Palladium", "- 4 X Osmium", "- 12 X Gold"]),
    ("Nav Route", "Systems", ["- StarSystem: Gateway\n  Economy: High Tech", "- StarSystem: Lave"]),
    ("Active missions", "Active", ["- Name: Delivery\n  Reward: 4321", "- Name: Survey\n  Reward: null"]),
])
def test_oversized_status_keeps_complete_entries(rag, heading, collection, entries):
    body = "\n".join(entries * 5)
    status = f"# {heading}\n{collection}:\n{body}\n"
    messages = [msg("user", status), msg("user", "What do I see?")]
    sections = rag.parse_context_sections(messages, max_chunk_chars=105)
    assert len(sections) > 1
    assert {section.section_key for section in sections} == {f"status:{heading}"}
    assert all(0 < len(section.text) <= 105 for section in sections)
    assert all(section.text.startswith(f"# {heading}\n{collection}:\n") for section in sections)
    restored = "\n".join(section.text.split("\n", 2)[2] for section in sections)
    assert restored == body


def test_nested_station_records_keep_orbit_and_type(rag):
    orbit = "Lave A 1 (80ls):\n  Orbis Starport:\n"
    entries = [f"  - name: Station {number}\n    economy: Tourism" for number in range(8)]
    status = "# Stations in local system\n" + orbit + "\n".join(entries)
    sections = rag.parse_context_sections([msg("user", status), msg("user", "Where?")], max_chunk_chars=112)
    assert len(sections) == len(entries)
    for section, entry in zip(sections, entries, strict=True):
        assert section.text == "# Stations in local system\n" + orbit + entry
        assert section.section_key == "status:Stations in local system"


def test_retriever_reuses_unchanged_sections_across_turns(rag):
    encoder = Encoder()
    retriever = rag.ContextRetriever(encoder, mode="granite_raw")
    status = "# Main Ship\nFuelMain: 12\n\n# Location\nStarSystem: Lave"
    first = [msg("user", status), msg("user", "Where am I?")]
    second = [msg("user", status.replace("12", "11")), msg("user", "How much fuel remains?")]
    retriever.retrieve(first)
    retriever.retrieve(first)
    retriever.retrieve(second)
    assert encoder.calls == [
        ("# Main Ship\nFuelMain: 12", "# Location\nStarSystem: Lave"),
        ("Where am I?",),
        ("Where am I?",),
        ("# Main Ship\nFuelMain: 11",),
        ("How much fuel remains?",),
    ]


def test_cache_uses_parent_key_and_lru_order(rag):
    encoder = Encoder()
    cache = rag.SectionEmbeddingCache(encoder, max_entries=2)
    a, b, c = [rag.ContextSection(f"dialogue:{index}", "same text", "user") for index in range(3)]
    cache.encode([a, b], [a.text, b.text])
    cache.encode([a], [a.text])
    cache.encode([c], [c.text])
    cache.encode([a, b], [a.text, b.text])
    assert encoder.calls == [("same text", "same text"), ("same text",), ("same text",)]


def test_hybrid_penalizes_absent_station_and_missing_field_in_matching_record(rag):
    status = (
        "# Stations in local system\nLave A 1:\n  Orbis Starport:\n"
        "  - name: Winter Sun Vista\n    economy: Tourism\n"
        "  - name: Winter Sun Harbour\n    economy: Industrial"
    )
    retriever = rag.ContextRetriever(Encoder(), answerable_threshold=0.7)

    def retrieve(context):
        return retriever.retrieve([msg("user", context), msg("user", "Quelle économie a Winter Sun Vista ?")])

    positive = retrieve(status)
    absent = retrieve(status.replace("Winter Sun Vista", "Winter Sun Yard"))
    unknown = retrieve(status.replace("Tourism", "null"))
    assert positive.pred_answerable
    assert not absent.pred_answerable
    assert not unknown.pred_answerable
    assert positive.answerable_score > unknown.answerable_score > absent.answerable_score


def test_hybrid_requires_each_requested_section_and_accepts_zero(rag):
    retriever = rag.ContextRetriever(Encoder(), answerable_threshold=0.7)
    query = msg("user", "How many jumps are left on the route and how much is left in my main tank?")
    sections = "# Main Ship\nFuelMain: 0\n\n# Nav Route\nJumps: 2"
    assert retriever.retrieve([msg("user", sections), query]).pred_answerable
    assert not retriever.retrieve([msg("user", sections.replace("FuelMain: 0", "FuelMain: null")), query]).pred_answerable


@pytest.mark.parametrize("value", ["null", "Unknown", "~", "[]"])
def test_hybrid_rejects_empty_credit_balance(rag, value):
    retriever = rag.ContextRetriever(Encoder(), answerable_threshold=0.7)
    query = msg("user", "How many credits do I have?")
    assert retriever.retrieve([msg("user", "# Main ship status\nCredits: 0"), query]).pred_answerable
    result = retriever.retrieve([msg("user", f"# Main ship status\nCredits: {value}"), query])
    assert not result.pred_answerable


def test_formatter_preserves_complete_evidence_and_respects_budget(rag):
    messages = [
        msg("system", "Private instructions"),
        msg("user", "# Location\nStarSystem: Lave"),
        msg("user", "[Ship logbook, 3312-06-07 17:20] Repaired the ship."),
        msg("user", "[Game Event, just now] Landed."),
        msg("assistant", "We are docked."),
        msg("user", "Where am I?"),
    ]
    result = rag.ContextRetriever(Encoder(), mode="granite_raw").retrieve(messages)
    rendered = rag.format_retrieved_context(result)
    assert rendered == (
        "# Location\nStarSystem: Lave\n\n[Ship logbook, 3312-06-07 17:20] Repaired the ship.\n\n"
        "[Game Event, just now] Landed.\n\nAssistant: We are docked."
    )
    assert rag.format_retrieved_context(result, max_chars=30) == "# Location\nStarSystem: Lave"
    assert result.total_context_chars == sum(len(message["content"]) for message in messages[:-1])
    assert result.retrieved_chars == sum(len(message["content"]) for message in messages[1:-1])


def test_no_query_or_no_retrievable_evidence_abstains(rag):
    encoder = Encoder()
    retriever = rag.ContextRetriever(encoder, answerable_threshold=0)
    assert not retriever.retrieve([msg("system", "Rules")]).pred_answerable
    result = retriever.retrieve([msg("system", "Rules"), msg("user", "Where am I?")])
    assert not result.pred_answerable
    assert result.retrieved_sections == []
    assert encoder.calls == []
