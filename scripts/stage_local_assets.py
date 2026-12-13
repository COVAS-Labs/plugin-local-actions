"""Verify and stage pinned model artifacts for local plugin development or packaging."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


PLUGIN = Path(__file__).resolve().parents[1]
CACHE = PLUGIN.parent / "experiments/.local"
ROUTER_V5_CACHE = PLUGIN.parent / ".local/artifacts/qwen35-v5-triage/v5-r16-b8-w14/epoch-1.gguf"
RESPONSE_CACHE = PLUGIN.parent / ".local/artifacts/qwen35-toolresponse/r3-r16-lr6e5/epoch-1.gguf"
QA_CACHE = PLUGIN.parent / ".local/artifacts/qwen35-context-qa/r1-r16-lr6e5/epoch-2.gguf"
EVENT_CACHE = PLUGIN.parent / ".local/artifacts/qwen35-event-reactions/r1-r16-lr6e5/epoch-2.gguf"


def verify(path, expected):
    with path.open("rb") as source:
        verify_digest(source, expected, path)


def verify_digest(source, expected, label):
    actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{label}: expected SHA-256 {expected}, got {actual}")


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
    parser.add_argument("--download-qwen", action="store_true",
                        help="Download the missing matched Qwen base and adapters from Hugging Face")
    parser.add_argument("--response-adapter", type=Path,
                        help="Stage the response adapter from this local file")
    parser.add_argument("--qa-adapter", type=Path,
                        help="Stage the Q&A adapter from this local file when pinned in the manifest")
    parser.add_argument("--event-adapter", type=Path,
                        help="Stage the event adapter from this local file when pinned in the manifest")
    args = parser.parse_args()
    model = PLUGIN / "model"
    freeze = json.loads((model / "freeze.json").read_text(encoding="utf-8"))
    router_source = model / freeze["router_adapter"]
    if not router_source.is_file():
        router_source = (
            ROUTER_V5_CACHE if freeze.get("triage_mode") == "v5"
            else CACHE / "qwen35-v4-universal/adapter-f16.gguf"
        )
    response_source = args.response_adapter or model / freeze["response_adapter"]
    if args.response_adapter is None and not response_source.is_file():
        response_source = RESPONSE_CACHE
    sources = [
        (CACHE / "qwen35-router/pretrained-q4_k_m.gguf", "model-q4_k_m.gguf",
         "model", args.download_qwen),
        (router_source, freeze["router_adapter"], "router_adapter", args.download_qwen),
        (response_source, freeze["response_adapter"],
         "response_adapter", args.download_qwen and args.response_adapter is None),
        (CACHE / "models/granite-97m-multilingual-r2-gguf" / freeze["embedder_filename"],
         freeze["embedder"], "embedder", args.download_embedder),
    ]
    for key, explicit_path, cache in (("qa_adapter", args.qa_adapter, QA_CACHE),
                                      ("event_adapter", args.event_adapter, EVENT_CACHE)):
        if key in freeze:
            source = explicit_path or model / freeze[key]
            if explicit_path is None and not source.is_file():
                source = cache
            sources.append((source, freeze[key], key, args.download_qwen and explicit_path is None))
    try:
        staged = []
        for source, destination, key, download in sources:
            if download and not source.is_file():
                try:
                    from huggingface_hub import hf_hub_download
                except ImportError:
                    parser.error("Downloading requires huggingface_hub")
                repo = freeze.get(f"{key}_source", freeze["model_source"])
                revision = freeze.get(f"{key}_revision")
                source = Path(hf_hub_download(repo, freeze[f"{key}_filename"], revision=revision))
            staged.append((source, model / destination, freeze[f"{key}_sha256"]))
        for source, _, expected in staged:
            verify(source, expected)
        for source, destination, _ in staged:
            if Path(os.path.abspath(source)) != destination:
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
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
