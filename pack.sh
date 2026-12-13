#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

files=(cn-plugin-action-router.py manifest.json __init__.py lookup.json requirements.txt
       model/freeze.json model/model-q4_k_m.gguf model/router-adapter.gguf
       model/response-adapter.gguf model/granite-embedding-97m-q8_0.gguf)
optional_adapters=$(python3 -c '
import json
from pathlib import Path

freeze = json.loads(Path("model/freeze.json").read_text(encoding="utf-8"))
for key in ("qa_adapter", "event_adapter"):
    if key in freeze:
        print("model/" + freeze[key])
')
while IFS= read -r adapter; do
    if [[ -n "$adapter" ]]; then
        files+=("$adapter")
    fi
done <<< "$optional_adapters"
for file in "${files[@]}"; do
    [[ -f "$file" ]] || { echo "Missing file: $file" >&2; exit 1; }
done

build_dir=build/source
if [[ -n "${LLAMA_PREBUILT_DIR:-}" ]]; then
    build_dir=build/prebuilt
fi

generator=()
if command -v ninja >/dev/null 2>&1; then
    generator=(-G Ninja)
fi

cmake -S native_src -B "$build_dir" "${generator[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DOUTPUT_NATIVE_DIR="$PWD/native" \
    -DLLAMA_SOURCE_DIR="${LLAMA_SOURCE_DIR:-}" \
    -DLLAMA_PREBUILT_DIR="${LLAMA_PREBUILT_DIR:-}"
cmake --build "$build_dir" --config Release --parallel
cmake --install "$build_dir" --config Release

directories=(router_runtime native)
for directory in "${directories[@]}"; do
    [[ -d "$directory" ]] || { echo "Missing directory: $directory" >&2; exit 1; }
done

mkdir -p dist
archive=dist/cn-plugin-action-router.zip
rm -f -- "$archive"
zip -r -n .gguf "$archive" "${files[@]}" "${directories[@]}" \
    -x '*/__pycache__/*' '*.pyc' '*/.pytest_cache/*' '*/.cache/*'
if ! python3 scripts/verify_package.py "$archive"; then
    rm -f -- "$archive"
    exit 1
fi
