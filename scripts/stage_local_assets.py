"""Verify and stage pinned model artifacts for local plugin development or packaging."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


PLUGIN = Path(__file__).resolve().parents[1]
CACHE = PLUGIN.parent / "experiments/.local"


def verify(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")


def stage(source, destination, symlink):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        target = Path(temp) / destination.name
        if symlink:
            target.symlink_to(source.resolve())
        else:
            shutil.copyfile(source, target)
        target.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symlink", action="store_true", help="Link to the verified local artifacts")
    parser.add_argument("--download-embedder", action="store_true",
                        help="Download the missing Granite GGUF from Hugging Face")
    args = parser.parse_args()
    model = PLUGIN / "model"
    freeze = json.loads((model / "freeze.json").read_text(encoding="utf-8"))
    qwen_dir = CACHE / "qwen35-router/top2-dsl-v2/dynamic-lora"
    embedder = CACHE / "models/granite-97m-multilingual-r2-gguf" / freeze["embedder_filename"]
    try:
        if args.download_embedder and not embedder.is_file():
            try:
                from huggingface_hub import hf_hub_download
            except ImportError:
                parser.error("--download-embedder requires huggingface_hub")
            embedder = Path(hf_hub_download(freeze["embedder_source"], freeze["embedder_filename"]))
        sources = [
            (qwen_dir / freeze["model_filename"], model / "model-q4_k_m.gguf", freeze["model_sha256"]),
            (qwen_dir / freeze["router_adapter"], model / freeze["router_adapter"],
             freeze["router_adapter_sha256"]),
            (embedder, model / freeze["embedder"], freeze["embedder_sha256"]),
        ]
        for source, _, expected in sources:
            verify(source, expected)
        for source, destination, _ in sources:
            stage(source, destination, args.symlink)
            print(f"{destination.relative_to(PLUGIN)} (SHA-256 verified)")
        legacy = model / "potion-multi-128m"
        if legacy.is_symlink():
            legacy.unlink()
        elif legacy.is_dir():
            links = list(legacy.iterdir())
            if all(link.is_symlink() and link.name in {"config.json", "model.safetensors", "tokenizer.json"}
                   for link in links):
                for link in links:
                    link.unlink()
                legacy.rmdir()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
