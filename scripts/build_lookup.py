"""Build the packaged lookup from the public inventory and authored lookups."""
import json
import sys
from collections import Counter
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
ROOT = PLUGIN.parent
sys.path.insert(0, str(ROOT))

from benchmark.category_suite import canonical
from benchmark.validate import normalize


INVENTORY = ROOT / "historical/full_catalog_lookup/inventory.json"
SOURCES = (
    ROOT / "historical/full_catalog_lookup/lookup.jsonl",
    ROOT / "benchmark/lookup_steering/sets-v2/lookup.jsonl",
    ROOT / "benchmark/lookup_steering/sets-v2/lookup-additions.jsonl",
)


def anchors(actions):
    for name, tool in sorted(actions.items()):
        if tool["kind"] == "closed":
            for arguments in sorted(tool["lookup_variants"], key=canonical):
                yield f"{name} {canonical(arguments)}", {"name": name, "arguments": arguments}
        else:
            yield tool["description"], name


def authored_rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            label = row["label"]
            name, arguments, kind = label["name"], label["arguments"], label["kind"]
            if kind == "closed" and isinstance(name, str) and isinstance(arguments, dict):
                decision = {"name": name, "arguments": arguments}
            elif kind in ("complex", "name_only") and isinstance(name, str):
                decision = name
            elif kind == "none" and name is None and arguments is None:
                decision = None
            else:
                raise ValueError(f"Invalid lookup label for {row['id']} in {path}")
            yield row["utterance"], decision


def main():
    actions = json.loads(INVENTORY.read_text(encoding="utf-8"))["actions"]
    seen = set()
    entries = []
    counts = Counter()
    duplicates = 0

    sources = [("canonical anchors", anchors(actions))]
    sources.extend((str(path.relative_to(ROOT)), authored_rows(path)) for path in SOURCES)
    for source, rows in sources:
        total = 0
        for utterance, decision in rows:
            total += 1
            key = normalize(utterance)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            entries.append({"utterance": utterance, "decision": decision})
            kind = "fallback" if decision is None else "hint" if isinstance(decision, str) else "call"
            counts[kind] += 1
        print(f"{source} — {total} source rows")

    output = PLUGIN / "lookup.json"
    output.write_text(json.dumps({"entries": entries}, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(f"{len(entries)} entries — {counts['call']} calls, {counts['hint']} hints, "
          f"{counts['fallback']} fallbacks, {duplicates} normalized duplicates removed")


if __name__ == "__main__":
    main()
