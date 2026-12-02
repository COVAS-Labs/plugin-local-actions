#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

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

if [[ "${SKIP_PIP:-0}" != 1 ]]; then
    rm -rf -- ./deps
    python3 -m pip install --no-deps --upgrade --target ./deps -r requirements.txt
fi

files=(cn-plugin-action-router.py manifest.json __init__.py lookup.json requirements.txt)
directories=(router_runtime model native deps)
for file in "${files[@]}"; do
    [[ -f "$file" ]] || { echo "Missing file: $file" >&2; exit 1; }
done
for directory in "${directories[@]}"; do
    [[ -d "$directory" ]] || { echo "Missing directory: $directory" >&2; exit 1; }
done

mkdir -p dist
archive=dist/cn-plugin-action-router.zip
rm -f -- "$archive"
zip -r -n .gguf:.safetensors "$archive" "${files[@]}" "${directories[@]}" \
    -x '*/__pycache__/*' '*.pyc' '*/.pytest_cache/*' '*/.cache/*'
