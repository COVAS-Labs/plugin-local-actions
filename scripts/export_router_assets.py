"""Export the verified, already packed V3.1 GGUF pair with its release filenames."""
import argparse
import json
from pathlib import Path

from stage_local_assets import CACHE, PLUGIN, stage, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=CACHE / "qwen35-router/pretrained-q4_k_m.gguf")
    parser.add_argument("--adapter", type=Path, default=CACHE / "qwen35-v31-q4-lora/adapter-f16.gguf")
    args = parser.parse_args()
    freeze = json.loads((PLUGIN / "model/freeze.json").read_text(encoding="utf-8"))
    sources = {"model": args.base, "router_adapter": args.adapter}
    try:
        for key, source in sources.items():
            verify(source, freeze[f"{key}_sha256"])
        for key, source in sources.items():
            destination = args.output / freeze[f"{key}_filename"]
            stage(source, destination, symlink=False)
            verify(destination, freeze[f"{key}_sha256"])
            print(destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
