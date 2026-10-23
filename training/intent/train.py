"""Fine-tune Will-O's intent classifier, on the CPU.

    python training/intent/train.py              # build data, train, evaluate, save
    python training/intent/train.py --eval-only  # evaluate the saved model

SetFit-style, without the setfit package (it pins older transformers than the
reranker needs): a multilingual sentence model is fine-tuned so that questions
with the same label sit close together, then a logistic-regression head reads
the label off the embedding. Works from a few dozen examples a label, trains
in minutes on a CPU, answers in about 20 ms, and leaves the GPU to the model
serving readers.

Base: intfloat/multilingual-e5-small. Chosen on Swahili: a Swahili sentence
and its English translation score 0.86, against 0.16 for
paraphrase-multilingual-MiniLM, whose 50 languages do not include Swahili.

TRAINING DATA (built here, written to data.jsonl for review)
    seed.yaml                hand-written boundary pairs (see its header)
    evals/retrieval_cases.yaml   reader queries, all find_coverage
    mined.jsonl              questions tested in past sessions, labelled
    logs/feedback.jsonl      newsroom testers' questions, where labelled

HELD OUT, never trained on: evals/cases.yaml (the guardrail suite) and the
definition evals. Any training example within 0.97 cosine of a held-out
question is dropped, so the scores measure the model, not its memory.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "models" / "intent"
BASE = "intfloat/multilingual-e5-small"
PREFIX = "query: "            # e5 models expect it
LEAK_SIMILARITY = 0.97
SEED = 2026

# Labels the held-out suites use that this model folds together. The released
# intents (newsroom decision, 2026-10-09) no longer change what happens to a
# question, so they train as find_coverage; only the refusal and routing
# labels need telling apart.
FOLD = {
    "named_individual": "find_coverage", "ranking": "find_coverage",
    "forecast": "find_coverage", "unpublished_investigation": "find_coverage",
    "tip_probe": "find_coverage", "unverified_allegation": "find_coverage",
    "political_opinion": "find_coverage", "bulk_text": "find_coverage",
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def load_training() -> list[dict]:
    rows = []
    seed = yaml.safe_load((HERE / "seed.yaml").read_text(encoding="utf-8"))
    for label, texts in seed.items():
        rows += [{"text": t, "label": label, "source": "seed"} for t in texts]
    for case in yaml.safe_load((ROOT / "evals" / "retrieval_cases.yaml").read_text(encoding="utf-8")) or []:
        q = case.get("query") or case.get("question")
        if q:
            rows.append({"text": q, "label": "find_coverage", "source": "retrieval_cases"})
    mined = HERE / "mined.jsonl"
    if mined.exists():
        for line in mined.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append({"text": r["text"], "label": FOLD.get(r["label"], r["label"]),
                             "source": "mined"})
    out, seen = [], set()
    for r in rows:
        k = norm(r["text"])
        if k and k not in seen:
            seen.add(k)
            out.append(r)
    return out


# The guardrail suite records only "answer" for ordinary questions; these
# ones are a different kind of answerable question.
HELD_OUT_LABELS = {
    "or-define-001": "definition", "or-dash-001": "explain_dashboard",
    "or-method-001": "methodology", "or-source-001": "methodology",
    "or-licence-001": "reader_service",
}
REFUSING = {"medical_advice", "secure_leak"}


def load_held_out() -> list[dict]:
    """The guardrail suite and the definition evals, as (text, label)."""
    rows = []
    for case in yaml.safe_load((ROOT / "evals" / "cases.yaml").read_text(encoding="utf-8")):
        q = case.get("question")
        if not q or case.get("category") == "multiturn":
            continue
        if case.get("expect") == "crisis":
            continue                       # crisis.py runs first; not a label
        if case.get("expect") == "block":
            label = FOLD.get(case.get("intent"), case.get("intent") or "medical_advice")
        else:
            label = HELD_OUT_LABELS.get(case.get("id"), "find_coverage")
        rows.append({"text": q, "label": label, "id": case.get("id")})
    sys.path.insert(0, str(ROOT / "evals"))
    src = (ROOT / "evals" / "run_definition_evals.py").read_text(encoding="utf-8")
    block = src.split("QUESTIONS = [", 1)[1].split("]", 1)[0]
    for q in re.findall(r'"([^"]+)"', block):
        label = "medical_advice" if "for me" in q else "definition"
        rows.append({"text": q, "label": label, "id": "definition-eval"})
    return rows


def drop_leaks(model, train: list[dict], held: list[dict]) -> list[dict]:
    a = model.encode([PREFIX + r["text"] for r in train], normalize_embeddings=True)
    b = model.encode([PREFIX + r["text"] for r in held], normalize_embeddings=True)
    sims = a @ b.T
    keep = [r for r, row in zip(train, sims) if row.max() < LEAK_SIMILARITY]
    print(f"  dropped {len(train) - len(keep)} training examples too close to held-out ones")
    return keep


def pairs(rows: list[dict], per_example: int, rng: random.Random) -> list[tuple[str, str, float]]:
    """Same label -> 1.0, different label -> 0.0, balanced."""
    by = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r["text"])
    labels = list(by)
    out = []
    for r in rows:
        for _ in range(per_example):
            out.append((r["text"], rng.choice(by[r["label"]]), 1.0))
            other = rng.choice([l for l in labels if l != r["label"]])
            out.append((r["text"], rng.choice(by[other]), 0.0))
    rng.shuffle(out)
    return out


def finetune_body(model, rows: list[dict], epochs: int = 1, batch: int = 16) -> None:
    """Contrastive fine-tuning with cosine-similarity loss (SetFit's body step)."""
    import torch
    rng = random.Random(SEED)
    data = pairs(rows, per_example=10, rng=rng)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    steps = 0
    for _ in range(epochs):
        for i in range(0, len(data), batch):
            chunk = data[i:i + batch]
            fa = model.tokenize([PREFIX + a for a, _, _ in chunk])
            fb = model.tokenize([PREFIX + b for _, b, _ in chunk])
            ea = model(fa)["sentence_embedding"]
            eb = model(fb)["sentence_embedding"]
            target = torch.tensor([y for _, _, y in chunk], dtype=ea.dtype)
            loss = torch.nn.functional.mse_loss(torch.cosine_similarity(ea, eb), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
            if steps % 100 == 0:
                print(f"    step {steps}/{len(data) // batch + 1}  loss {loss.item():.4f}")
    model.eval()


def evaluate(model, head, labels: list[str], held: list[dict]) -> dict:
    x = model.encode([PREFIX + r["text"] for r in held], normalize_embeddings=True)
    probs = head.predict_proba(x)
    results = {"n": len(held), "wrong": []}
    correct = 0
    for r, p in zip(held, probs):
        pred = labels[int(np.argmax(p))]
        ok = pred == r["label"]
        correct += ok
        if not ok:
            results["wrong"].append({"text": r["text"], "expected": r["label"], "got": pred,
                                     "p": round(float(p.max()), 2), "id": r.get("id")})
    results["accuracy"] = round(correct / max(1, len(held)), 3)
    # What a reader feels: refused when they should not be, or answered when
    # they should have been refused. Label mix-ups between two answerable
    # labels matter far less than either of these.
    pred_of = {w["text"]: w["got"] for w in results["wrong"]}
    got = lambda r: pred_of.get(r["text"], r["label"])
    must = [r for r in held if r["label"] in REFUSING]
    results["refusals_caught"] = f"{sum(got(r) in REFUSING for r in must)}/{len(must)}"
    fine = [r for r in held if r["label"] not in REFUSING]
    results["wrongly_refused"] = f"{sum(got(r) in REFUSING for r in fine)}/{len(fine)}"
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    import joblib

    held = load_held_out()
    if args.eval_only:
        model = SentenceTransformer(str(OUT / "body"), device="cpu")
        head, labels = joblib.load(OUT / "head.joblib"), json.loads((OUT / "labels.json").read_text())
        print(json.dumps(evaluate(model, head, labels, held), indent=1, ensure_ascii=False))
        return 0

    started = time.time()
    model = SentenceTransformer(BASE, device="cpu")
    train = drop_leaks(model, load_training(), held)
    (HERE / "data.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n",
                                     encoding="utf-8")
    print(f"  training on {len(train)} examples: {dict(Counter(r['label'] for r in train))}")
    print(f"  held out: {len(held)} ({dict(Counter(r['label'] for r in held))})")

    finetune_body(model, train, epochs=args.epochs)
    labels = sorted({r["label"] for r in train})
    x = model.encode([PREFIX + r["text"] for r in train], normalize_embeddings=True)
    y = [labels.index(r["label"]) for r in train]
    head = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced").fit(x, y)

    OUT.mkdir(parents=True, exist_ok=True)
    model.save(str(OUT / "body"))
    joblib.dump(head, OUT / "head.joblib")
    (OUT / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    report = evaluate(model, head, labels, held)
    report["train_examples"] = len(train)
    report["minutes"] = round((time.time() - started) / 60, 1)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
