"""Verify and stage pinned model artifacts for local plugin development or packaging."""
import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


PLUGIN = Path(__file__).resolve().parents[1]
CACHE = PLUGIN.parent / "experiments/.local"
QWEN = {
    "model-q4_k_m.gguf": "acd9d0a760499ffe95daa5832171a4304f2fc851ce7375846a73843b14c45646",
    "head.json": "fa87680776ddd39487fc198f65b962749a33e1cc5dcf67d729e0bde24271d3ae",
}
POTION = {
    "config.json": "595e4cab2093732efd5dbe084fd5c1826b5eea693b73b4c1fd971672867d2e54",
    "tokenizer.json": "19f1909063da3cfe3bd83a782381f040dccea475f4816de11116444a73e1b6a1",
    "model.safetensors": "14b5eb39cb4ce5666da8ad1f3dc6be4346e9b2d601c073302fa0a31bf7943397",
}
POTION_URL = (
    "https://huggingface.co/minishlab/potion-multilingual-128M/resolve/"
    "73908c3438cf03b6a01bcb9611d62b23d0726f08"
)


def verify(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")


def download_potion(path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{POTION_URL}/{path.name}"
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        downloaded = Path(temp) / path.name
        with urlopen(url, timeout=60) as response, downloaded.open("wb") as target:
            shutil.copyfileobj(response, target)
        verify(downloaded, expected)
        downloaded.replace(path)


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
    parser.add_argument("--download-potion", action="store_true",
                        help="Download missing Potion assets from the pinned Hugging Face revision")
    args = parser.parse_args()
    model = PLUGIN / "model"
    sources = [(CACHE / "qwen35-router/top2-dsl-var/fit" / name, model / name, expected)
               for name, expected in QWEN.items()]
    sources.extend((CACHE / "models/potion-multi-128m" / name,
                    model / "potion-multi-128m" / name, expected)
                   for name, expected in POTION.items())
    try:
        for source, _, expected in sources:
            if args.download_potion and source.name in POTION and not source.exists():
                download_potion(source, expected)
            else:
                verify(source, expected)
        for source, destination, _ in sources:
            stage(source, destination, args.symlink)
            print(destination.relative_to(PLUGIN))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
