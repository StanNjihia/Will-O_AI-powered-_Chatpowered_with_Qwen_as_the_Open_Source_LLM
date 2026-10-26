"""How often the model's FIRST draft passes every check: the number the
preference adapter is meant to raise.

    python evals/run_draft_rate.py                          # the live model
    WILLO_OLLAMA_MODEL=willo-qwen3 python evals/run_draft_rate.py

A held first draft costs a rewrite (about 7 s) and, when the rewrite is held
too, the reader gets a quoted sentence instead of an answer. So the
measures are: first drafts passing, answers ending as a quote, and the time
an answer takes. The questions are every logged conversation, replayed in
order, and every regression case: the same set for any model, so two runs
compare like for like. Results are written to evals/results/.
"""
import collections
import glob
import json
import statistics
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from willo import answer, answer_cache, llm  # noqa: E402

answer_cache.get = lambda *a, **k: None     # every draft fresh


def conversations() -> list[list[str]]:
    convs = collections.OrderedDict()
    for f in sorted(glob.glob(str(ROOT / "logs" / "conversations" / "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            convs.setdefault(r["conv"], []).append(r["question"])
    cases = yaml.safe_load((ROOT / "evals" / "regressions.yaml").read_text(encoding="utf-8"))
    return list(convs.values()) + [list(c.get("turns") or []) + [c["ask"]] for c in cases]


def main() -> int:
    screens: list[bool] = []
    original = answer.Session._screen

    def watched(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        screens.append(result.ok)
        return result

    answer.Session._screen = watched
    rows = []
    for turns in conversations():
        session = answer.Session()
        for q in turns:
            screens.clear()
            started = time.perf_counter()
            reply = session.ask(q)
            rows.append({"question": q, "kind": reply.kind,
                         "seconds": round(time.perf_counter() - started, 1),
                         "drafts": len(screens),
                         "first_passed": screens[0] if screens else None})
    drafted = [r for r in rows if r["drafts"]]
    summary = {
        "model": llm.OLLAMA_MODEL,
        "answers": len(rows),
        "answers_with_a_model_draft": len(drafted),
        "first_draft_passed": sum(1 for r in drafted if r["first_passed"]),
        "first_draft_pass_rate": round(sum(1 for r in drafted if r["first_passed"]) / max(len(drafted), 1), 3),
        "ended_as_quote": sum(1 for r in rows if r["kind"] == "withheld"),
        "median_seconds_drafted": statistics.median([r["seconds"] for r in drafted]) if drafted else None,
        "mean_seconds_drafted": round(statistics.mean([r["seconds"] for r in drafted]), 1) if drafted else None,
    }
    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    name = llm.OLLAMA_MODEL.replace("/", "_").replace(":", "_")
    (out / f"draft_rate_{name}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
