"""Verify the frozen GGUF bytes inside a built plugin ZIP."""
import argparse
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from stage_local_assets import PLUGIN, verify_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()

    try:
        frozen_manifest = (PLUGIN / "model/freeze.json").read_bytes()
        freeze = json.loads(frozen_manifest)
        assets = {
            "model/model-q4_k_m.gguf": freeze["model_sha256"],
            f"model/{freeze['router_adapter']}": freeze["router_adapter_sha256"],
            f"model/{freeze['response_adapter']}": freeze["response_adapter_sha256"],
            f"model/{freeze['embedder']}": freeze["embedder_sha256"],
        }
        for key in ("qa_adapter", "event_adapter"):
            if key in freeze:
                assets[f"model/{freeze[key]}"] = freeze[f"{key}_sha256"]
        with ZipFile(args.archive) as archive:
            names = archive.namelist()
            if names.count("model/freeze.json") != 1 or archive.read("model/freeze.json") != frozen_manifest:
                raise ValueError("archive must contain one copy of the frozen model manifest")
            model_entries = sorted(name for name in names if name.lower().endswith(".gguf"))
            if model_entries != sorted(assets):
                raise ValueError(f"unexpected GGUF entries: {model_entries}, expected {sorted(assets)}")
            for name, expected in assets.items():
                with archive.open(name) as artifact:
                    verify_digest(artifact, expected, name)
        print(f"{args.archive}: verified SHA-256 for all {len(assets)} packaged GGUFs")
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f"{args.archive}: {error}\n")


if __name__ == "__main__":
    main()
