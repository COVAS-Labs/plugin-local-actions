import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROUTER = "router-adapter.gguf"
QA = "qa-adapter.gguf"


def write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)


@pytest.fixture
def release(tmp_path):
    def create(*, with_qa):
        plugin = tmp_path / "plugin-action-router"
        model = plugin / "model"
        cache = tmp_path / "experiments/.local"
        artifacts = tmp_path / ".local/artifacts"
        qa_cache = artifacts / "qwen35-context-qa/r1-r16-lr6e5/epoch-2.gguf"
        embedder_filename = "granite-embedding-97M-multilingual-r2-Q8_0.gguf"
        sources = {
            "model": ("model-q4_k_m.gguf", cache / "qwen35-router/pretrained-q4_k_m.gguf", b"base"),
            "router_adapter": (ROUTER, cache / "qwen35-v4-universal/adapter-f16.gguf", b"v4 router"),
            "response_adapter": (
                "response-adapter.gguf",
                artifacts / "qwen35-toolresponse/r3-r16-lr6e5/epoch-1.gguf",
                b"response",
            ),
            "embedder": (
                "granite-embedding-97m-q8_0.gguf",
                cache / "models/granite-97m-multilingual-r2-gguf" / embedder_filename,
                b"embedder",
            ),
        }
        write(qa_cache, b"qa")
        if with_qa:
            write(sources["router_adapter"][1], b"v4 router")
            sources["router_adapter"] = (ROUTER, model / ROUTER, b"v5 router")
            sources["qa_adapter"] = (QA, qa_cache, b"qa")

        freeze = {"embedder_filename": embedder_filename}
        assets = {}
        for key, (filename, source, contents) in sources.items():
            write(source, contents)
            assets[filename] = contents
            freeze[f"{key}_sha256"] = hashlib.sha256(contents).hexdigest()
            if key != "model":
                freeze[key] = filename
        write(model / "freeze.json", json.dumps(freeze).encode("utf-8"))
        for script in ("stage_local_assets.py", "verify_package.py"):
            write(plugin / "scripts" / script, (SCRIPTS / script).read_bytes())
        return plugin, qa_cache, assets

    return create


def run_script(plugin, script, *args):
    return subprocess.run(
        [sys.executable, str(plugin / "scripts" / script), *map(str, args)],
        capture_output=True,
        text=True,
    )


def archive_assets(plugin, assets):
    archive_path = plugin / "test.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(plugin / "model/freeze.json", "model/freeze.json")
        for filename, contents in assets.items():
            archive.writestr(f"model/{filename}", contents)
    return archive_path


def assert_staged(plugin, assets):
    model = plugin / "model"
    assert {path.name: path.read_bytes() for path in model.glob("*.gguf")} == assets


def test_v4_stages_and_verifies_only_core_assets(release):
    plugin, qa_cache, assets = release(with_qa=False)
    staged = run_script(plugin, "stage_local_assets.py", "--qa-adapter", qa_cache)
    assert staged.returncode == 0, staged.stderr
    assert_staged(plugin, assets)

    archive = archive_assets(plugin, assets)
    verified = run_script(plugin, "verify_package.py", archive)
    assert verified.returncode == 0, verified.stderr
    assert "all 4 packaged GGUFs" in verified.stdout

    with ZipFile(archive, "a") as package:
        package.writestr(f"model/{QA}", b"qa")
    rejected = run_script(plugin, "verify_package.py", archive)
    assert rejected.returncode == 1
    assert "unexpected GGUF entries" in rejected.stderr
    assert f"model/{QA}" in rejected.stderr


@pytest.mark.parametrize("qa_source", ["cache", "explicit", "staged"])
def test_v5_stages_and_verifies_all_assets(release, qa_source):
    plugin, qa_cache, assets = release(with_qa=True)
    args = []
    if qa_source == "explicit":
        explicit_path = qa_cache.with_name("explicit.gguf")
        shutil.move(qa_cache, explicit_path)
        args = ["--qa-adapter", explicit_path]
    elif qa_source == "staged":
        shutil.move(qa_cache, plugin / "model" / QA)

    staged = run_script(plugin, "stage_local_assets.py", *args)
    assert staged.returncode == 0, staged.stderr
    assert_staged(plugin, assets)
    archive = archive_assets(
        plugin, {name: (plugin / "model" / name).read_bytes() for name in assets}
    )
    verified = run_script(plugin, "verify_package.py", archive)
    assert verified.returncode == 0, verified.stderr
    assert "all 5 packaged GGUFs" in verified.stdout


@pytest.mark.parametrize("tampered", [True, False], ids=["tampered", "missing"])
def test_v5_rejects_bad_qa_asset_in_staging_and_archive(release, tampered):
    plugin, qa_cache, assets = release(with_qa=True)
    if tampered:
        assets[QA] = b"wrong qa bytes"
        write(qa_cache, assets[QA])
        staging_error = archive_error = "expected SHA-256"
    else:
        del assets[QA]
        qa_cache.unlink()
        staging_error = "No such file or directory"
        archive_error = "unexpected GGUF entries"
    staged = run_script(plugin, "stage_local_assets.py")
    assert staged.returncode == 1
    assert staging_error in staged.stderr
    assert str(qa_cache) in staged.stderr
    assert not (plugin / "model" / QA).exists()
    assert not (plugin / "model/model-q4_k_m.gguf").exists()

    verified = run_script(plugin, "verify_package.py", archive_assets(plugin, assets))
    assert verified.returncode == 1
    assert archive_error in verified.stderr
    assert f"model/{QA}" in verified.stderr
