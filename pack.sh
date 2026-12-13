#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

files=(cn-plugin-action-router.py manifest.json __init__.py lookup.json requirements.txt
       model/freeze.json model/model-q4_k_m.gguf)
model_files=$(python3 -c '
import json
from pathlib import Path

freeze = json.loads(Path("model/freeze.json").read_text(encoding="utf-8"))
for key in ("router_adapter", "response_adapter", "qa_adapter", "event_adapter", "embedder"):
    print("model/" + freeze[key])
')
mapfile -t ggufs <<< "$model_files"
files+=("${ggufs[@]}")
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

package=dist/cn-plugin-action-router
rm -rf -- "$package"
trap 'rm -rf -- "$package"' EXIT
mkdir -p "$package/model"
cp --dereference --parents -- "${files[@]}" "$package"
python3 - "$package" "${directories[@]}" <<'PY'
import shutil
import sys
from pathlib import Path

package = Path(sys.argv[1])
ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".cache")
for directory in sys.argv[2:]:
    shutil.copytree(directory, package / directory, symlinks=False, ignore=ignore)
PY
python3 scripts/verify_package.py "$package"
trap - EXIT
