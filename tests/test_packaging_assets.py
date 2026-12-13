import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROUTER = "router-adapter.gguf"
QA = "qa-adapter.gguf"
EVENT = "event-adapter.gguf"


def write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)


@pytest.fixture
def release(tmp_path):
    plugin = tmp_path / "plugin-action-router"
    model = plugin / "model"
    cache = tmp_path / "experiments/.local"
    artifacts = tmp_path / ".local/artifacts"
    sources = {
        "model": ("model-q4_k_m.gguf", cache / "qwen35-router/pretrained-q4_k_m.gguf", b"base"),
        "router_adapter": (ROUTER, artifacts / "qwen35-v5-triage/v5-r16-b8-w14/epoch-1.gguf", b"v5 router"),
        "response_adapter": (
            "response-adapter.gguf", artifacts / "qwen35-toolresponse/r3-r16-lr6e5/epoch-1.gguf", b"response",
        ),
        "qa_adapter": (QA, artifacts / "qwen35-context-qa/r1-r16-lr6e5/epoch-2.gguf", b"qa"),
        "event_adapter": (EVENT, artifacts / "qwen35-event-reactions/r1-r16-lr6e5/epoch-2.gguf", b"event"),
        "embedder": (
            "granite-embedding-97m-q8_0.gguf",
            cache / "models/granite-97m-multilingual-r2-gguf/granite-embedding-97M-multilingual-r2-Q8_0.gguf",
            b"embedder",
        ),
    }
    freeze = {"triage_mode": "v5"}
    for key, (filename, source, contents) in sources.items():
        write(source, contents)
        freeze[f"{key}_sha256"] = hashlib.sha256(contents).hexdigest()
        freeze[f"{key}_filename"] = source.name if key == "embedder" else f"{key}-upstream.gguf"
        if key != "model":
            freeze[key] = filename
    write(model / "freeze.json", json.dumps(freeze).encode("utf-8"))
    for script in ("stage_local_assets.py", "verify_package.py", "export_router_assets.py"):
        write(plugin / "scripts" / script, (SCRIPTS / script).read_bytes())
    return plugin, sources


def run_script(plugin, script, *args):
    return subprocess.run(
        [sys.executable, str(plugin / "scripts" / script), *map(str, args)],
        capture_output=True,
        text=True,
    )


def package_assets(plugin, assets):
    package = plugin / "dist/cn-plugin-action-router"
    write(package / "model/freeze.json", (plugin / "model/freeze.json").read_bytes())
    for filename, contents in assets.items():
        write(package / "model" / filename, contents)
    return package


def assert_staged(plugin, assets):
    model = plugin / "model"
    assert {path.name: path.read_bytes() for path in model.glob("*.gguf")} == assets


@pytest.mark.parametrize("source_type", ["cache", "explicit", "staged"])
def test_staging_and_packaging_require_all_six_assets(release, source_type):
    plugin, sources = release
    args = []
    for key in ("qa_adapter", "event_adapter"):
        filename, cache, _ = sources[key]
        if source_type == "explicit":
            explicit_path = cache.with_name("explicit.gguf")
            shutil.move(cache, explicit_path)
            args.extend((f"--{key.replace('_', '-')}", explicit_path))
        elif source_type == "staged":
            shutil.move(cache, plugin / "model" / filename)

    staged = run_script(plugin, "stage_local_assets.py", *args)
    assert staged.returncode == 0, staged.stderr
    assets = {filename: contents for filename, _, contents in sources.values()}
    assert_staged(plugin, assets)
    package = package_assets(plugin, assets)
    verified = run_script(plugin, "verify_package.py", package)
    assert verified.returncode == 0, verified.stderr
    assert "all 6 packaged GGUFs" in verified.stdout

    write(package / "model/extra.gguf", b"untracked")
    rejected = run_script(plugin, "verify_package.py", package)
    assert rejected.returncode == 1
    assert "unexpected GGUF entries" in rejected.stderr


@pytest.mark.parametrize("key", ["qa_adapter", "event_adapter"])
@pytest.mark.parametrize("problem", ["tampered", "missing", "missing-pin"])
def test_stage_and_package_reject_invalid_assets(release, key, problem):
    plugin, sources = release
    filename, cache, _ = sources[key]
    assets = {name: contents for name, _, contents in sources.values()}
    if problem == "tampered":
        assets[filename] = b"wrong bytes"
        write(cache, assets[filename])
        staging_error = package_error = "expected SHA-256"
    elif problem == "missing":
        del assets[filename]
        cache.unlink()
        staging_error = "No such file or directory"
        package_error = "unexpected GGUF entries"
    else:
        manifest = plugin / "model/freeze.json"
        freeze = json.loads(manifest.read_text())
        del freeze[key]
        write(manifest, json.dumps(freeze).encode())
        staging_error = package_error = key

    staged = run_script(plugin, "stage_local_assets.py")
    assert staged.returncode == 1
    assert staging_error in staged.stderr
    assert not list((plugin / "model").glob("*.gguf"))

    verified = run_script(plugin, "verify_package.py", package_assets(plugin, assets))
    assert verified.returncode == 1
    assert package_error in verified.stderr


def test_export_writes_all_six_release_files(release):
    plugin, sources = release
    output = plugin / "export"
    exported = run_script(plugin, "export_router_assets.py", output)
    assert exported.returncode == 0, exported.stderr
    freeze = json.loads((plugin / "model/freeze.json").read_text())
    assert {path.name: path.read_bytes() for path in output.iterdir()} == {
        freeze[f"{key}_filename"]: contents for key, (_, _, contents) in sources.items()
    }
