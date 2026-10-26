"""Train the behaviour adapter by supervised fine-tuning on the answers worth
imitating (sft.jsonl, written by relabel.py from today's checks).

    .venv-train/Scripts/python training/preference/train_sft.py --check   # 8 answers: fits? how fast?
    .venv-train/Scripts/python training/preference/train_sft.py

Why this and not preference training (train_dpo.py): on this PC's 8 GB card
the preference run needed 11.9 GB, spilled into system memory and took 6.7
minutes a pair, about 77 hours for the full set (2026-10-23 trial).
Imitating the good answers needs one pass per example instead of two plus
reference scores, and fits. It learns what a good answer looks like rather
than what to avoid; the checks still hold every answer either way.

Memory, to stay inside the card's own 8 GB:
  * prompts of about 1,200 tokens: the core output rules, the question and
    the passages (full for the piece the answer cites, short for the rest);
    at answer time Will-O still sends the full prompt;
  * the base in 4-bit; the word-embedding table on the CPU, where a lookup
    is cheap, which frees 1.2 GB of the card. The output layer stays 16-bit:
    TRL scores tokens in chunks straight from its weights;
  * loss on the answer tokens only; batch 1, gradient accumulation and
    checkpointing.

Ollama must be stopped first: it holds the model on the same card.
Output: training/preference/adapter/.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BASE = ROOT / "models" / "qwen3-8b-hf"
OUT = HERE / "adapter"

CITED_CHARS, OTHER_CHARS = 1300, 220
# The parts of the output contract that ARE the behaviour being taught.
KEEP_SECTIONS = ("### The one rule that matters most", "### Shape", "### Hard limits",
                 "### Explain, never retell", "### The subject must match")


def compact(prompt: str, answer: str) -> tuple[str, str]:
    contract = prompt[prompt.find("## Output contract"):prompt.find("Reader's question:")]
    parts = re.split(r"(?m)^(?=### )", contract)
    system = "\n".join(p.strip() for p in parts if p.startswith(KEEP_SECTIONS)) or contract[:2500]
    user_part = prompt[prompt.find("Reader's question:"):]
    cited = {u.rstrip(".,)") for u in re.findall(r"https?://\S+", answer)}
    blocks = re.split(r"(?m)^(?=\[\d+\] )", user_part)
    kept = [blocks[0].strip()]
    for block in blocks[1:]:
        limit = CITED_CHARS if any(u in block for u in cited) else OTHER_CHARS
        kept.append(block.strip()[:limit])
    return system, "\n\n".join(kept)


def examples(limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in (HERE / "sft.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    random.Random(7).shuffle(rows)
    rows = rows[:limit] if limit else rows
    out = []
    for r in rows:
        system, user = compact(r["prompt"], r["answer"])
        out.append({"prompt": [{"role": "system", "content": system},
                               {"role": "user", "content": user}],
                    "completion": [{"role": "assistant", "content": r["answer"].strip()}]})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="8 answers, 1 epoch: does it fit, how fast?")
    parser.add_argument("--epochs", type=float, default=2.0)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    assert torch.cuda.is_available(), "no CUDA GPU visible: is this the .venv-train environment?"
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    data = examples(limit=8 if args.check else None)
    cut = 0 if args.check else max(1, len(data) // 10)
    train, held_out = Dataset.from_list(data[cut:]), Dataset.from_list(data[:cut]) if cut else None
    sizes = sorted(len(tokenizer(tokenizer.apply_chat_template(
        d["prompt"] + d["completion"], tokenize=False, enable_thinking=False)).input_ids) for d in data)
    print(f"examples: {len(train)} train, {cut} held out; tokens median {sizes[len(sizes) // 2]}, "
          f"max {sizes[-1]}")

    device_map = {"model.embed_tokens": "cpu", "": 0}
    model = AutoModelForCausalLM.from_pretrained(
        BASE, device_map=device_map, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    config = SFTConfig(
        output_dir=str(HERE / "runs"), learning_rate=1e-4, lr_scheduler_type="cosine",
        warmup_steps=5, num_train_epochs=1 if args.check else args.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=1 if args.check else 8,
        max_length=1536, truncation_mode="keep_end", completion_only_loss=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True, optim="paged_adamw_8bit", logging_steps=1 if args.check else 10,
        save_strategy="no", eval_strategy="no" if args.check else "epoch",
        per_device_eval_batch_size=1, report_to=[], seed=7)
    trainer = SFTTrainer(model=model, args=config, train_dataset=train, eval_dataset=held_out,
                         processing_class=tokenizer, peft_config=lora)
    started = time.time()
    trainer.train()
    seconds = time.time() - started
    each = seconds / max(len(train) * (1 if args.check else args.epochs), 1)
    print(f"trained in {seconds / 60:.1f} min, {each:.1f} s per example per epoch; "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if args.check:
        full = len(examples()) * 0.9 * args.epochs * each / 3600
        print(f"full run estimate: {full:.1f} hours for {args.epochs:g} epochs")
    else:
        metrics = trainer.evaluate()
        print("held-out:", {k: round(v, 3) for k, v in metrics.items() if isinstance(v, float)})
        (HERE / "adapter_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    trainer.model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    print(f"adapter saved to {OUT}")


if __name__ == "__main__":
    main()
