"""Verify the frozen GGUF bytes inside a staged plugin package."""
import argparse
import json
from pathlib import Path

from stage_local_assets import PLUGIN, verify_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    package = args.package

    try:
        frozen_manifest = (PLUGIN / "model/freeze.json").read_bytes()
        freeze = json.loads(frozen_manifest)
        assets = {"model/model-q4_k_m.gguf": freeze["model_sha256"]}
        for key in ("router_adapter", "response_adapter", "qa_adapter", "event_adapter", "embedder"):
            assets[f"model/{freeze[key]}"] = freeze[f"{key}_sha256"]
        manifest = package / "model/freeze.json"
        if not manifest.is_file() or manifest.read_bytes() != frozen_manifest:
            raise ValueError("package must contain one copy of the frozen model manifest")
        model_entries = sorted(
            path.relative_to(package).as_posix()
            for path in package.rglob("*")
            if path.name.lower().endswith(".gguf") and path.is_file()
        )
        if len(model_entries) != 6 or model_entries != sorted(assets):
            raise ValueError(f"unexpected GGUF entries: {model_entries}, expected {sorted(assets)}")
        for name, expected in assets.items():
            with (package / name).open("rb") as artifact:
                verify_digest(artifact, expected, name)
        print(f"{package}: verified SHA-256 for all {len(assets)} packaged GGUFs")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{package}: {error}\n")


if __name__ == "__main__":
    main()
