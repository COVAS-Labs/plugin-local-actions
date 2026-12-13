"""Export the six verified plugin model assets under their release filenames."""
import argparse
import json
from pathlib import Path

from stage_local_assets import (
    CACHE, EVENT_CACHE, PLUGIN, QA_CACHE, RESPONSE_CACHE, ROUTER_V5_CACHE, stage, verify,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=CACHE / "qwen35-router/pretrained-q4_k_m.gguf")
    parser.add_argument("--adapter", type=Path, default=ROUTER_V5_CACHE)
    parser.add_argument("--response-adapter", type=Path, default=RESPONSE_CACHE,
                        help="Export the pinned response adapter from this local file")
    parser.add_argument("--qa-adapter", type=Path, default=QA_CACHE,
                        help="Export the pinned Q&A adapter from this local file")
    parser.add_argument("--event-adapter", type=Path, default=EVENT_CACHE,
                        help="Export the pinned event adapter from this local file")
    parser.add_argument("--embedder", type=Path, help="Export the pinned Granite embedder from this local file")
    args = parser.parse_args()
    freeze = json.loads((PLUGIN / "model/freeze.json").read_text(encoding="utf-8"))
    try:
        sources = {
            "model": args.base,
            "router_adapter": args.adapter,
            "response_adapter": args.response_adapter,
            "qa_adapter": args.qa_adapter,
            "event_adapter": args.event_adapter,
            "embedder": args.embedder or (
                CACHE / "models/granite-97m-multilingual-r2-gguf" / freeze["embedder_filename"]
            ),
        }
        destinations = {
            key: args.output / freeze[f"{key}_filename"]
            for key in sources
        }
        for key in ("router_adapter", "response_adapter", "qa_adapter", "event_adapter", "embedder"):
            if not freeze[key]:
                raise ValueError(f"Missing filename pin for {key}")
        for key, source in sources.items():
            verify(source, freeze[f"{key}_sha256"])
        for key, source in sources.items():
            destination = destinations[key]
            stage(source, destination, symlink=False)
            verify(destination, freeze[f"{key}_sha256"])
            print(destination)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
