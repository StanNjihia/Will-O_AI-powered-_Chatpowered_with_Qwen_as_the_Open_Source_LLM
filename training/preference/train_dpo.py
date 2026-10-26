"""Train the preference adapter: a small LoRA on Qwen3-8B that learns HOW
Will-O answers from the 384 pairs in dpo.jsonl (one good answer, one
held or worse answer, to the same question and passages).

    .venv-train/Scripts/python training/preference/train_dpo.py
    .venv-train/Scripts/python training/preference/train_dpo.py --check   # 4 pairs, a few steps

It teaches behaviour, not facts: own words, one finding with its date, the
house style, nothing the passages do not say. Facts still come from the
passages Will-O retrieves at answer time (docs/PIPELINE.md); nothing here
asks the model to remember an article.

Fits an 8 GB card: QLoRA (the base loaded in 4-bit), batch 1 with gradient
accumulation, gradient checkpointing, and COMPACT prompts. A pair's stored
prompt is ~23,000 characters (the whole system prompt and five passages,
~6,000 tokens), too long to train on here. Kept: the output contract (the
behaviour being taught), the question, and the passages, full for the
pieces the answers cite and cut short for the rest (~2,000 tokens). At
answer time Will-O still sends the model its full prompt.

Ollama must be stopped first: it holds the model on the same card.
Output: training/preference/adapter/ (LoRA weights), then
training/preference/to_ollama.cmd turns it into an Ollama model.
"""
import argparse
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BASE = ROOT / "models" / "qwen3-8b-hf"
PAIRS = HERE / "dpo.jsonl"
OUT = HERE / "adapter"

CITED_CHARS, OTHER_CHARS = 1600, 450


def compact(prompt: str, chosen: str, rejected: str) -> tuple[str, str]:
    """(system, user) for one pair, as described in the module docstring."""
    contract_at = prompt.find("## Output contract")
    question_at = prompt.find("Reader's question:")
    system = prompt[contract_at:question_at].strip() if contract_at != -1 and question_at != -1 \
        else prompt[:4000]
    user_part = prompt[question_at:] if question_at != -1 else prompt[-6000:]
    cited = set(re.findall(r"https?://\S+", chosen + " " + rejected))
    blocks = re.split(r"(?m)^(?=\[\d+\] )", user_part)
    kept = [blocks[0].strip()]
    for block in blocks[1:]:
        limit = CITED_CHARS if any(u.rstrip(".,)") in block for u in cited) else OTHER_CHARS
        kept.append(block.strip()[:limit])
    return system, "\n\n".join(kept)


def load_pairs(tokenizer, limit: int | None = None):
    rows = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(7).shuffle(rows)
    if limit:
        rows = rows[:limit]
    out = []
    for r in rows:
        system, user = compact(r["prompt"], r["chosen"], r["rejected"])
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out.append({"prompt": prompt,
                    "chosen": r["chosen"].strip() + tokenizer.eos_token,
                    "rejected": r["rejected"].strip() + tokenizer.eos_token})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="4 pairs, 2 steps: does it fit and run?")
    parser.add_argument("--epochs", type=float, default=2.0)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    assert torch.cuda.is_available(), "no CUDA GPU visible: is this the .venv-train environment?"
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    pairs = load_pairs(tokenizer, limit=4 if args.check else None)
    cut = max(1, len(pairs) // 10)
    train, held_out = Dataset.from_list(pairs[cut:]), Dataset.from_list(pairs[:cut])
    lengths = sorted(len(tokenizer(p["prompt"]).input_ids) for p in pairs)
    print(f"pairs: {len(train)} train, {len(held_out)} held out; prompt tokens median "
          f"{lengths[len(lengths) // 2]}, max {lengths[-1]}")

    # Memory, on an 8 GB card with ~6.5 GB free: no
    # prepare_model_for_kbit_training, which casts the embedding and output
    # layers to 32-bit (~5 GB) and did not fit (2026-10-23); gradient
    # checkpointing is switched on directly instead. The output layer stays
    # 16-bit: TRL scores answers in chunks straight from its weights, which
    # cannot be 4-bit packed.
    model = AutoModelForCausalLM.from_pretrained(
        BASE, device_map={"": 0}, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    config = DPOConfig(
        output_dir=str(HERE / "runs"),
        beta=0.1, learning_rate=2e-5, lr_scheduler_type="cosine", warmup_steps=5,
        num_train_epochs=args.epochs, max_steps=2 if args.check else -1,
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        per_device_eval_batch_size=1, eval_strategy="no" if args.check else "epoch",
        # Prompt and answer together. Cut from the FRONT when too long, so
        # the answer being learned is never the part that goes.
        max_length=2560, truncation_mode="keep_end",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True, optim="paged_adamw_8bit",
        logging_steps=5, save_strategy="no", report_to=[], seed=7)
    trainer = DPOTrainer(model=model, ref_model=None, args=config, train_dataset=train,
                         eval_dataset=None if args.check else held_out,
                         processing_class=tokenizer, peft_config=lora)
    trainer.train()
    if not args.check:
        metrics = trainer.evaluate()
        print("held-out:", {k: round(v, 3) for k, v in metrics.items() if isinstance(v, float)})
        (HERE / "adapter_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    trainer.model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    print(f"adapter saved to {OUT}; peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
