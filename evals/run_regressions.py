"""Re-ask every answer the newsroom flagged and we fixed.

    python evals/run_regressions.py          # needs Ollama; about 5 minutes
    python evals/run_regressions.py summary  # only cases whose id contains "summary"

Exits non-zero when any case fails, so a fix that a later change undoes is
caught before the restart, not by a tester a day later. Cases live in
evals/regressions.yaml; add one there for every reported answer you fix.

Every answer is also held to the house rule: no em or en dash outside
Willow's own headlines.
"""
import re
import sys
from datetime import date
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from willo import answer, answer_cache  # noqa: E402

answer_cache.get = lambda *a, **k: None     # judge the pipeline, not the cache

CASES = Path(__file__).with_name("regressions.yaml")


def _fill(value):
    if isinstance(value, str):
        return value.replace("{year}", str(date.today().year))
    if isinstance(value, list):
        return [_fill(v) for v in value]
    return value


def _as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def judge(case: dict, reply) -> list[str]:
    """What is wrong with this reply, by the case's rules. Empty means pass."""
    text = reply.text or ""
    low = text.lower()
    problems = []
    if case.get("kind") and reply.kind != case["kind"]:
        problems.append(f"kind {reply.kind}, expected {case['kind']}")
    if reply.kind in _as_list(case.get("kind_not")):
        problems.append(f"kind {reply.kind} is not allowed")
    for s in _as_list(_fill(case.get("contains"))):
        if s.lower() not in low:
            problems.append(f"missing {s!r}")
    for s in _as_list(_fill(case.get("not_contains"))):
        if s.lower() in low:
            problems.append(f"should not contain {s!r}")
    for p in _as_list(_fill(case.get("matches"))):
        if not re.search(p, text, re.I):
            problems.append(f"does not match /{p}/")
    for p in _as_list(_fill(case.get("not_matches"))):
        if re.search(p, text, re.I):
            problems.append(f"matches /{p}/")
    if case.get("first_link"):
        first = (reply.citations or [""])[0]
        if case["first_link"].lower() not in first.lower():
            problems.append(f"first link {first or 'none'}, expected one with {case['first_link']!r}")
    if case.get("first_link_shown_before"):
        # "The article" means one the previous answer actually showed.
        prev = getattr(reply, "previous", None)
        shown = set(re.findall(r"https?://\S+", getattr(prev, "text", "") or "")) | set(
            getattr(prev, "citations", None) or [])
        shown = {u.rstrip(".,;)") for u in shown}
        first = (reply.citations or [""])[0]
        if first not in shown:
            problems.append(f"first link {first or 'none'} was not shown in the previous answer")
    # House style. Willow's headlines may carry dashes; nothing else may.
    own = text
    for title in (reply.citation_titles or {}).values():
        own = own.replace(title, "")
    if re.search(r"[–—]", own):
        problems.append("contains an em or en dash")
    return problems


def run(case: dict):
    session = answer.Session()
    previous = None
    for turn in _as_list(case.get("turns")):
        previous = session.ask(turn)
    reply = session.ask(case["ask"])
    reply.previous = previous      # for first_link_shown_before
    return reply


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    cases = [c for c in yaml.safe_load(CASES.read_text(encoding="utf-8")) if only in c["id"]]
    failed, wobbled = [], []
    for case in cases:
        reply = run(case)
        problems = judge(case, reply)
        if problems and case.get("model"):
            # The model's wording varies between runs. One retry, so a fix is
            # judged on the pipeline and not on a single roll of the dice.
            retry = run(case)
            if not judge(case, retry):
                wobbled.append(case["id"])
                problems, reply = [], retry
        mark = "ok  " if not problems else "FAIL"
        print(f"{mark} {case['id']:<34} [{reply.kind}] {case['ask']}")
        if problems:
            failed.append(case["id"])
            for p in problems:
                print(f"       - {p}")
            print("       " + " ".join((reply.text or "").split())[:220])
    print()
    print(f"{len(cases) - len(failed)}/{len(cases)} pass"
          + (f"; passed on retry: {', '.join(wobbled)}" if wobbled else ""))
    print("PASS" if not failed else "FAIL: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
