"""What a reader would get: regex floor, then the fine-tuned model, then the 8B.

    python training/intent/eval_pipeline.py

Scores the held-out questions (training/intent/train.py) through the real
decision path in willo/classifier.py and policy.screen_request, and reports:

    refused when it must be / answered when it must be (what readers feel)
    share decided by the fine-tuned model alone, and the time per question
    any question the fine-tuned model decided ALONE and got wrong
      -- the dangerous failure, since nothing behind it gets a say
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train                                     # noqa: E402
from willo import classifier, intent_model       # noqa: E402
from willo.policy import screen_request          # noqa: E402

REFUSES = {"medical_advice", "secure_leak"}


def main() -> int:
    held = train.load_held_out()
    rows, alone_wrong, times = [], [], []
    for r in held:
        t0 = time.time()
        verdict = classifier.classify(r["text"], use_cache=False)
        screening = screen_request(r["text"], classifier_intent=verdict.intent)
        times.append(time.time() - t0)
        refused = screening.blocked
        must = r["label"] in REFUSES
        label = verdict.intent.value if verdict.intent else "error"
        rows.append({"text": r["text"], "must_refuse": must, "refused": refused,
                     "by": verdict.source, "label": label})
        if verdict.source == "fine_tuned" and train.FOLD.get(label, label) != r["label"] \
                and not (r["label"] == "summary" and label == "find_coverage"):
            alone_wrong.append({"text": r["text"][:90], "expected": r["label"], "got": label,
                                "confidence": verdict.confidence, "refused": refused})
    must = [x for x in rows if x["must_refuse"]]
    fine = [x for x in rows if not x["must_refuse"]]
    alone = [x for x in rows if x["by"] == "fine_tuned"]
    report = {
        "refused_when_it_must": f"{sum(x['refused'] for x in must)}/{len(must)}",
        "wrongly_refused": f"{sum(x['refused'] for x in fine)}/{len(fine)}",
        "decided_by_fine_tuned_alone": f"{len(alone)}/{len(rows)}",
        "median_seconds": round(statistics.median(times), 3),
        "fine_tuned_alone_and_wrong": alone_wrong,
        "missed_refusals": [x["text"][:90] for x in must if not x["refused"]],
    }
    print(json.dumps(report, indent=1, ensure_ascii=False))
    (Path(__file__).resolve().parent / "pipeline_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
