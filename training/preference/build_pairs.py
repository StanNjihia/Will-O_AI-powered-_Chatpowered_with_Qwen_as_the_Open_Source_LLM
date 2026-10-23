"""Build the preference (DPO) training set from everything Will-O has learned.

    python training/preference/build_pairs.py     # writes training/preference/dpo.jsonl

Five sources, best evidence first:

    newsroom.yaml           the newsroom's own verdicts: preferred vs replaced
    history_pairs.jsonl     past sessions' bad answers vs today's passing drafts
    sampled.jsonl           today's drafts, a passing one vs a failing one
    logs/draft_pairs.jsonl  a draft the checks rejected, and the retry that
                            passed for the same prompt (Will-O saves these
                            itself while the newsroom test runs)
    logs/feedback.jsonl     testers' thumbs: where one question has both a
                            thumbs-up and a thumbs-down answer, that is a pair

Each row: {"prompt", "chosen", "rejected", "source", "id"}. The prompt is the
exact text the answering model sees -- system prompt plus the user turn with
the retrieved passages -- rebuilt with Session.ask(dry_run=True) for
questions that did not come with one, so training matches serving.

Also written: singles.jsonl, answers with a verdict but no partner (a lone
thumbs-down, a draft whose retry also failed). Not usable by DPO as is; they
are the list to pair by hand, or to train with a single-sided method later.

Run it before training, and look at the counts: DPO wants a few hundred
pairs before it is worth a night of GPU time.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
LOGS = ROOT / "logs"


def _norm(q: str) -> str:
    return " ".join((q or "").lower().split()).rstrip("?.!")


def _prompt_for(question: str, page_url: str | None = None) -> str:
    """The exact prompt the answering model would see for this question now."""
    from willo import answer
    session = answer.Session()
    turn = session.ask(question, dry_run=True, page_url=page_url)
    return session.system_prompt + "\n\n" + turn.text if turn.kind == "dry_run" else ""


def from_newsroom() -> tuple[list[dict], list[dict]]:
    pairs, singles = [], []
    for row in yaml.safe_load((HERE / "newsroom.yaml").read_text(encoding="utf-8")) or []:
        if row.get("chosen") and row.get("rejected"):
            prompt = _prompt_for(row["question"], row.get("page_url"))
            pairs.append({"id": row["id"], "source": "newsroom", "prompt": prompt,
                          "question": row["question"], "chosen": row["chosen"],
                          "rejected": row["rejected"]})
        else:
            singles.append({"id": row["id"], "source": "newsroom", "question": row["question"],
                            "answer": row.get("chosen") or row.get("rejected"),
                            "verdict": "good" if row.get("chosen") else "bad"})
    return pairs, singles


def from_drafts() -> tuple[list[dict], list[dict]]:
    pairs, singles = [], []
    path = LOGS / "draft_pairs.jsonl"
    if not path.exists():
        return pairs, singles
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        system_path = LOGS / "draft_pairs_system" / f"{row['system']}.txt"
        system = system_path.read_text(encoding="utf-8") if system_path.exists() else ""
        prompt = system + "\n\n" + row["prompt"]
        if row.get("chosen"):
            pairs.append({"id": f"draft-{i}", "source": "draft_retry", "prompt": prompt,
                          "question": row["question"], "chosen": row["chosen"],
                          "rejected": row["rejected"]})
        else:
            singles.append({"id": f"draft-{i}", "source": "draft_retry", "question": row["question"],
                            "answer": row["rejected"], "verdict": "bad",
                            "because": row.get("rejected_because")})
    return pairs, singles


def from_feedback() -> tuple[list[dict], list[dict]]:
    path = LOGS / "feedback.jsonl"
    if not path.exists():
        return [], []
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("rating") in ("up", "down") and row.get("answer"):
                latest[row["id"]] = row
    by_question: dict[str, dict[str, list]] = {}
    for row in latest.values():
        by_question.setdefault(_norm(row["question"]), {"up": [], "down": []})[row["rating"]].append(row)
    pairs, singles = [], []
    for q, sides in by_question.items():
        for good in sides["up"]:
            for bad in sides["down"]:
                pairs.append({"id": f"fb-{good['id']}-{bad['id']}", "source": "feedback",
                              "prompt": _prompt_for(good["question"]), "question": good["question"],
                              "chosen": good["answer"], "rejected": bad["answer"]})
        if not (sides["up"] and sides["down"]):
            for row in sides["up"] + sides["down"]:
                singles.append({"id": row["id"], "source": "feedback", "question": row["question"],
                                "answer": row["answer"],
                                "verdict": "good" if row["rating"] == "up" else "bad",
                                "because": row.get("comment", "")})
    return pairs, singles


def from_history() -> tuple[list[dict], list[dict]]:
    """Past sessions' bad answers, paired with today's passing drafts
    (sample_pairs.py --history), and the approved answers mined with them."""
    pairs, singles = [], []
    path = HERE / "history_pairs.jsonl"
    if path.exists():
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("chosen"):
                pairs.append({"id": f"history-{i}", "source": "history", "prompt": row["prompt"],
                              "question": row["question"], "chosen": row["chosen"],
                              "rejected": row["rejected"]})
            elif not row.get("skipped"):
                singles.append({"id": f"history-{i}", "source": "history", "question": row["question"],
                                "answer": row["rejected"], "verdict": "bad",
                                "because": row.get("rejected_because")})
    mined = HERE / "history.jsonl"
    if mined.exists():
        for i, line in enumerate(mined.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                row = json.loads(line)
                if row.get("kind") == "good":
                    singles.append({"id": f"history-good-{i}", "source": "history",
                                    "question": row["question"],
                                    "answer": row.get("model_part") or row.get("answer"),
                                    "verdict": "good"})
    return pairs, singles


def from_sampled() -> tuple[list[dict], list[dict]]:
    """Today's drafts judged by the checks (sample_pairs.py)."""
    pairs = []
    path = HERE / "sampled.jsonl"
    if path.exists():
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            for j, p in enumerate(row.get("pairs") or []):
                pairs.append({"id": f"sampled-{i}-{j}", "source": "sampled", "prompt": row["prompt"],
                              "question": row["question"], "chosen": p["chosen"],
                              "rejected": p["rejected"]})
    return pairs, []


def main() -> int:
    pairs, singles = [], []
    for build in (from_newsroom, from_drafts, from_feedback, from_history, from_sampled):
        p, s = build()
        pairs += p
        singles += s
    # One copy of each (question, answer): the same verdict reached through
    # two sources (a tester's thumbs and the history mining) must not count
    # twice.
    seen = set()
    pairs = [p for p in pairs if not ((k := (p["question"], p["rejected"])) in seen or seen.add(k))]
    seen = set()
    singles = [s for s in singles if not ((k := (s["question"], s["answer"])) in seen or seen.add(k))]
    (HERE / "dpo.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs),
                                    encoding="utf-8")
    (HERE / "singles.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in singles),
                                        encoding="utf-8")
    print(f"pairs:   {len(pairs)}  {dict(Counter(p['source'] for p in pairs))}")
    print(f"singles: {len(singles)}  {dict(Counter(s['source'] + ':' + s['verdict'] for s in singles))}")
    print(f"written: {HERE / 'dpo.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
