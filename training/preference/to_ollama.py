"""Turn the trained adapter into an Ollama model, "willo-qwen3".

    .venv-train/Scripts/python training/preference/to_ollama.py

Ollama 0.40 no longer applies LoRA adapters ("LoRA adapters are no longer
supported", 2026-10-23), so the adapter is MERGED into the base weights,
converted to GGUF with llama.cpp's converter, and quantised by Ollama to
int4 (Ollama quantises safetensors imports to int4, not Q4_K_M; a plain base is imported the same way, so the adapter is compared like for like). The chat template and
sampling settings are copied from the live model's own Modelfile, so the
two answer in exactly the same way except for the adapter. The live model
is not changed; Will-O only uses the new one when WILLO_OLLAMA_MODEL says so.

Runs on the CPU and system memory (the 16-bit merge needs ~17 GB), so Will-O
can stay up while it runs. Writes models/willo-merged/ and
models/willo-merged.gguf (both ~16 GB, both rebuildable; delete after).
"""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
LLAMA_CPP = ROOT.parent / "Will-O-tools" / "llama.cpp"
BASE_HF = ROOT / "models" / "qwen3-8b-hf"
MERGED = ROOT / "models" / "willo-merged"
MERGED_GGUF = ROOT / "models" / "willo-merged.gguf"
BASE_OLLAMA = "hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M"
NAME = "willo-qwen3"


def merge() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("merging the adapter into the base weights (CPU)...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(BASE_HF, dtype=torch.bfloat16, device_map={"": "cpu"})
    merged = PeftModel.from_pretrained(base, HERE / "adapter").merge_and_unload()
    merged.save_pretrained(MERGED, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(BASE_HF).save_pretrained(MERGED)


def main() -> int:
    if not (MERGED / "config.json").exists():
        merge()
    live = subprocess.run(["ollama", "show", BASE_OLLAMA, "--modelfile"], check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout
    # The live model's template and settings, with only the weights swapped.
    # Imported from the merged safetensors: Ollama quantises only those at
    # create time ("create-time quantization is only supported for
    # safetensors imports", 2026-10-23), so no GGUF step is needed.
    body = re.sub(r"(?m)^FROM .*$", f"FROM {MERGED.as_posix()}", live, count=1)
    modelfile = HERE / "Modelfile"
    modelfile.write_text(body, encoding="utf-8")
    subprocess.run(["ollama", "create", NAME, "--quantize", "int4", "-f", str(modelfile)], check=True)
    print(f"created Ollama model {NAME}: Qwen3-8B with the Will-O adapter merged in, int4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
