"""Re-judge every preference pair with TODAY's checks.

    python training/preference/relabel.py      # needs Ollama (the grounding judge)

The pairs in dpo.jsonl were labelled by the checks as they stood when each
draft was made. The checks changed a great deal on 2026-10-23: British and
American spellings and accents read as one word, names no longer count as
copying, quotes became the last resort. Trained on the old labels, an
adapter would learn yesterday's preferences. So each pair's two answers are
screened again, against the passages they were written from:

    chosen passes, rejected fails   kept
    chosen fails, rejected passes   flipped
    both pass, or both fail         dropped: nothing to learn
    newsroom verdicts               kept as the newsroom gave them

Writes dpo_relabelled.jsonl (pairs) and sft.jsonl (answers worth imitating:
passing today's checks, and not a quoted-sentence fallback), and prints what
changed.
"""
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from willo import archive, grounding  # noqa: E402
from willo.output_checks import (MAX_ANSWER_WORDS, check_quantity, house_style,  # noqa: E402
                                 screen_response)

# Willow's sentence, quoted, in the fallback's shape: the last resort, never a
# target to imitate.
_QUOTE_FALLBACK = re.compile(r"\bin \"[^\"]+\": “")
_BLOCK = re.compile(r"(?ms)^\[\d+\] (?P<title>[^\n]+)\n(?P<body>.*?)(?=^\[\d+\] |\Z)")


def passages(prompt: str) -> tuple[dict[str, str], dict[str, str], str]:
    """(sources by URL, as the model saw them by URL, the question)."""
    q = re.search(r"Reader's question:\s*(.+)", prompt)
    question = q.group(1).strip() if q else ""
    sources, seen = {}, {}
    for m in _BLOCK.finditer(prompt[prompt.find("Reader's question:"):]):
        body = m.group("body")
        url = re.search(r"url:\s*(\S+)", body)
        if not url:
            continue
        text = re.sub(r"(?m)^\s*(type|url|published|video):.*$", "", body)
        text = re.sub(r"(?m)^\s*passage:\s*", "", text).strip()
        sources[url.group(1)] = text
        seen[url.group(1)] = m.group("title") + "\n" + body
    return sources, seen, question


def verdict(answer: str, sources: dict, seen: dict, question: str) -> list[str]:
    """Today's violations for one answer; [] when it passes."""
    allowed = set(sources)
    problems = list(screen_response(answer, sources, allowed, None, MAX_ANSWER_WORDS + 20,
                                    question=question).violations)
    problems += check_quantity(answer, question)
    claim = archive.check_claim(answer, question)
    if claim:
        problems.append(claim)
    if not problems:
        problems += grounding.check(answer, seen, question)
    return problems


def main() -> int:
    rows = [json.loads(line) for line in (HERE / "dpo.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    outcome = collections.Counter()
    pairs, sft, notes = [], [], []
    for r in rows:
        sources, seen, question = passages(r["prompt"])
        question = r.get("question") or question
        if r.get("source") == "newsroom":
            outcome["kept (newsroom verdict)"] += 1
            pairs.append(r)
            sft.append({**r, "answer": house_style(r["chosen"])})
            continue
        if not sources:
            outcome["dropped (no passages to judge against)"] += 1
            continue
        good, bad = verdict(r["chosen"], sources, seen, question), verdict(r["rejected"], sources, seen, question)
        if not good and bad:
            outcome["kept"] += 1
            pairs.append(r)
        elif good and not bad:
            outcome["flipped"] += 1
            pairs.append({**r, "chosen": r["rejected"], "rejected": r["chosen"], "relabelled": "flipped"})
            notes.append(f"flipped {r['id']}: old chosen now fails ({good[0][:80]})")
        elif not good and not bad:
            outcome["dropped (both pass today)"] += 1
        else:
            outcome["dropped (both fail today)"] += 1
        for text, problems in ((r["chosen"], good), (r["rejected"], bad)):
            if not problems and not _QUOTE_FALLBACK.search(text):
                sft.append({**r, "answer": house_style(text)})
    seen_answers, unique = set(), []
    for s in sft:
        key = (s.get("question"), s["answer"])
        if key not in seen_answers:
            seen_answers.add(key)
            unique.append(s)
    (HERE / "dpo_relabelled.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8")
    (HERE / "sft.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in unique) + "\n", encoding="utf-8")
    print(f"{len(rows)} pairs judged again with today's checks:")
    for k, v in outcome.most_common():
        print(f"  {v:4}  {k}")
    print(f"pairs kept for preference training: {len(pairs)}")
    print(f"answers worth imitating (pass today, not a quote): {len(unique)}")
    for n in notes[:8]:
        print("  ", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
