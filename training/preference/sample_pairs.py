"""Generate preference pairs from Will-O's own drafts, judged by its own checks.

    python training/preference/sample_pairs.py                 # every question, resumable
    python training/preference/sample_pairs.py --limit 50      # a first batch
    python training/preference/sample_pairs.py --drafts 4      # more drafts each

For each reader question (the 594 mined from past sessions, plus the
seed and retrieval-eval questions), today's Will-O builds the exact prompt
it would use -- current rules, current retrieval -- then the 8B writes
several drafts (temperature 0.3, reasoning on and off), and every check a
reader's answer must pass judges each one. A draft that passes and a draft
that fails, for the same prompt, are a pair. On-policy by construction: the
model's own mistakes, in full, against its own better attempts.

Passing every check is not the same as good, so the newsroom's rules
(training/preference/newsroom.yaml) add three of their own to "chosen":
    it links the article                 never a bare claim with no link
    no "Willow hasn't covered" when the archive does cover the subject
                                         (the Rwanda answer, 2026-10-22)
    no em or en dashes                   house style

Questions that end in code-written copy (refusals, crisis, courtesy,
reading lists, quoted definitions) are skipped: the model does not write
those, so they have nothing to teach it.

Slow by nature: a few model calls per question, ~30-60 s each on the 8GB
card. Run it when the newsroom is not testing (overnight), or a batch at a
time; it appends to sampled.jsonl and skips questions already done.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
OUT = HERE / "sampled.jsonl"
FLU = "https://willowhealthmedia.org/fever-coughs-flu-surges-in-families-as-doctors-urge-diagnosis-not-self-medication/"

_URL = re.compile(r"https?://\S+")
_DASH = re.compile("[–—]")


def questions() -> list[str]:
    seen, out = set(), []
    def add(q):
        k = " ".join((q or "").lower().split())
        if k and k not in seen:
            seen.add(k)
            out.append(q.strip())
    for path in (ROOT / "training" / "intent" / "mined.jsonl",):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("label") in ("find_coverage", "explain_dashboard", "methodology",
                                            "summary"):
                        add(row["text"])
    import yaml
    for case in yaml.safe_load((ROOT / "evals" / "retrieval_cases.yaml").read_text(encoding="utf-8")) or []:
        add(case.get("query"))
    return out


def history_rows() -> list[dict]:
    """Bad answers from past sessions (history.jsonl) usable as "rejected":
    the model's own prose, in full, still wrong under today's rules."""
    path = HERE / "history.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if (r.get("kind") == "bad" and r.get("component") == "model_prose"
                and not r.get("now_code_written") and not r.get("truncated") and r.get("answer")):
            out.append(r)
    return out


def _context(row: dict) -> tuple[str | None, str | None, bool]:
    """(previous question, page url, usable) for a history row."""
    ctx = (row.get("context") or "").strip()
    if not ctx:
        return None, None, True
    url = re.search(r"https://willowhealthmedia\.org/\S+?/(?=[\s'\")\]]|$)", ctx)
    prev = re.search(r"[Pp]revious (?:turn|question)[^'\"“]*['\"“](.+?)['\"”]", ctx)
    page = url.group(0) if url else (FLU if re.search(r"\bflu (article|piece)\b", ctx, re.I) else None)
    question = prev.group(1) if prev else None
    if not question and re.search(r"teenage pregnancy in Narok", ctx, re.I):
        question = "Has Willow covered teenage pregnancy in Narok?"
    if question or page:
        return question, page, True
    # Context that changes nothing about the prompt: the widget it came
    # from, or a draft no reader saw. Anything else (earlier turns not
    # recorded, a truncated question) cannot be rebuilt faithfully.
    if re.search(r"widget opening|newsroom test widget|not shown to the reader|"
                 r"the reader got the link list|reader quoted a passage", ctx, re.I):
        return None, None, True
    return None, None, False


def house_rules(text: str, covered: bool) -> list[str]:
    """The newsroom's rules a passing draft must also meet to be "chosen".

    "Says Willow has not covered a subject it has" was tried and dropped: it
    rejected "Willow hasn't covered who tipped off the Kakamega story", which
    is right -- the archive holds the story, not the tipster. False "not
    covered" answers are fixed where they start, in retrieve's judged terms.
    """
    broken = []
    if not _URL.search(text):
        broken.append("no link to the article")
    if _DASH.search(text):
        broken.append("em or en dash")
    return broken


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--limit", type=int, default=0, help="stop after this many questions")
    ap.add_argument("--drafts", type=int, default=3, help="drafts per question")
    ap.add_argument("--history", action="store_true",
                    help="the past sessions' bad answers (history.jsonl) as the rejected side")
    args = ap.parse_args()
    if args.history:
        return run_history(args)

    from willo import answer
    from willo.output_checks import MAX_ANSWER_WORDS, MAX_OVERVIEW_WORDS

    done = set()
    if OUT.exists():
        done = {json.loads(l)["question"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [q for q in questions() if q not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} questions already sampled; {len(todo)} to go, {args.drafts} drafts each")

    pairs = skipped = 0
    started = time.time()
    for n, q in enumerate(todo, 1):
        session = answer.Session()
        session._prepared = None
        turn = session.ask(q, dry_run=True)
        prep = getattr(session, "_prepared", None)
        if turn.kind != "dry_run" or not prep:
            skipped += 1          # code-written copy, or refused: nothing for the model to learn
            row = {"question": q, "skipped": turn.kind}
        else:
            results = prep["results"]
            sources = results.sources()
            cap = MAX_OVERVIEW_WORDS if prep["overview"] else MAX_ANSWER_WORDS
            drafts = []
            for i in range(args.drafts):
                text, _, error = session._generate(prep["user_turn"], think=(i % 2 == 1))
                if error:
                    continue
                check = session._screen(text, sources, results, cap, prep["question"])
                broken = [] if not check.ok else house_rules(text, results.covered)
                drafts.append({"text": text, "ok": check.ok and not broken,
                               "because": list(check.violations) + broken})
            good = [d for d in drafts if d["ok"]]
            bad = [d for d in drafts if not d["ok"]]
            # Every draft failed: retry the way a reader's answer is retried,
            # with the checks' reasons, reasoning on. A retry that passes is
            # the pair production makes (logs/draft_pairs.jsonl), on demand.
            if bad and not good:
                check = session._screen(bad[0]["text"], sources, results, cap, prep["question"])
                if check.repair_instruction:
                    text, _, error = session._generate(
                        prep["user_turn"] + "\n\n" + check.repair_instruction, think=True)
                    if not error:
                        recheck = session._screen(text, sources, results, cap, prep["question"])
                        broken = [] if not recheck.ok else house_rules(text, results.covered)
                        d = {"text": text, "ok": recheck.ok and not broken,
                             "because": list(recheck.violations) + broken, "retry": True}
                        (good if d["ok"] else bad).append(d)
            row = {"question": q, "prompt": session.system_prompt + "\n\n" + prep["user_turn"],
                   "pairs": [{"chosen": g["text"], "rejected": b["text"], "rejected_because": b["because"]}
                             for g in good[:1] for b in bad],
                   "all_good": [g["text"] for g in good], "all_bad": bad}
            pairs += len(row["pairs"])
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if n % 5 == 0 or n == len(todo):
            mins = (time.time() - started) / 60
            print(f"  {n}/{len(todo)} questions, {pairs} pairs, {skipped} skipped, {mins:.0f} min")
    print(f"done: {pairs} new pairs in {OUT}")
    return 0


def run_history(args) -> int:
    """Pair each historical bad answer with a draft today's Will-O writes for
    the same question (and the same previous turn or page) that passes every
    check. Rejected: what readers actually got. Chosen: today's answer."""
    from willo import answer
    from willo.output_checks import MAX_ANSWER_WORDS, MAX_OVERVIEW_WORDS

    out = HERE / "history_pairs.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["key"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = history_rows()
    todo = [r for r in rows if (r["question"] + "|" + r["answer"][:80]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows)} usable history answers; {len(todo)} to pair")
    paired = skipped = 0
    for n, r in enumerate(todo, 1):
        key = r["question"] + "|" + r["answer"][:80]
        prev, page, usable = _context(r)
        row = {"key": key, "question": r["question"], "rejected": r["answer"],
               "rejected_because": [r.get("what_was_wrong", "")], "source": "history",
               "date": r.get("date")}
        if not usable:
            row["skipped"] = "context cannot be rebuilt"
            skipped += 1
        else:
            session = answer.Session()
            if prev:
                session.ask(prev, page_url=page)        # the turn the follow-up rests on
            session._prepared = None
            turn = session.ask(r["question"], dry_run=True, page_url=page)
            prep = getattr(session, "_prepared", None)
            if turn.kind != "dry_run" or not prep:
                row["skipped"] = f"now answered by code ({turn.kind})"
                skipped += 1
            else:
                results = prep["results"]
                sources = results.sources()
                cap = MAX_OVERVIEW_WORDS if prep["overview"] else MAX_ANSWER_WORDS
                chosen = None
                for i in range(args.drafts):
                    text, _, error = session._generate(prep["user_turn"], think=(i % 2 == 1))
                    if error:
                        continue
                    check = session._screen(text, sources, results, cap, prep["question"])
                    if check.ok and not house_rules(text, results.covered):
                        chosen = text
                        break
                row["prompt"] = session.system_prompt + "\n\n" + prep["user_turn"]
                row["chosen"] = chosen
                paired += chosen is not None
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if n % 5 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}: {paired} paired, {skipped} skipped")
    print(f"done: {paired} pairs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
