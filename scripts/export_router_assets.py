"""Export the trained adapter and its matching, unmerged Qwen GGUF."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama_source", type=Path)
    parser.add_argument("quantizer", type=Path)
    parser.add_argument("base_checkpoint", type=Path)
    parser.add_argument("trained_adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output) as work:
        work = Path(work)
        bf16 = work / "base-bf16.gguf"
        # The pinned converter fuses linear-attention weights by default. Keep
        # separate tensors so the independently trained LoRA factors can attach.
        converter = (
            "import sys\n"
            "sys.path.insert(0, 'gguf-py')\n"
            "from conversion.qwen import Qwen3_5TextModel\n"
            "from convert_hf_to_gguf import main\n"
            "Qwen3_5TextModel._SHARED_INPUT_MERGES = ()\n"
            "main()\n"
        )
        subprocess.run(
            [sys.executable, "-c", converter, str(args.base_checkpoint.resolve()),
             "--outfile", bf16, "--outtype", "bf16"],
            cwd=args.llama_source, check=True,
        )
        subprocess.run(
            [args.quantizer.resolve(), bf16, output / "base-split-q4_k_m.gguf", "Q4_K_M", "8"],
            check=True,
        )
        config = json.loads((args.trained_adapter / "adapter_config.json").read_text(encoding="utf-8"))
        config["base_model_name_or_path"] = "Qwen/Qwen3.5-0.8B"
        (work / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
        (work / "README.md").write_text("---\nbase_model: Qwen/Qwen3.5-0.8B\n---\n", encoding="utf-8")
        shutil.copyfile(args.trained_adapter / "adapter_model.safetensors", work / "adapter_model.safetensors")
        subprocess.run(
            [sys.executable, args.llama_source / "convert_lora_to_gguf.py",
             "--base", args.base_checkpoint, "--outfile", output / "router-adapter.gguf",
             "--outtype", "f16", work],
            check=True,
        )


if __name__ == "__main__":
    main()
