"""Score the grounding check on cost, eligibility and treatment claims.

    python evals/run_grounding_evals.py

Two numbers, and both matter:

    blocked   -- of invented claims, how many were withheld
    passed    -- of accurate paraphrases, how many got through

A check that blocks everything scores perfectly on the first and is useless:
that is how the 8B judge behaved when asked about every absent word. Cases
live in grounding_stakes_cases.yaml and run against the real index, with the
real judge (Ollama must be running), so the score is what readers get.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from willo import grounding, retrieve  # noqa: E402

CASES = Path(__file__).with_name("grounding_stakes_cases.yaml")


def article(conn: sqlite3.Connection, pattern: str) -> tuple[str, str]:
    rows = conn.execute(
        "SELECT url, text FROM chunks WHERE title LIKE ? AND doc_type='posts' "
        "ORDER BY ordinal", (pattern,)).fetchall()
    if not rows:
        raise SystemExit(f"no article matches {pattern!r}")
    return rows[0][0], " ".join(text for _, text in rows)


def main() -> int:
    conn = sqlite3.connect(retrieve.DB_PATH)
    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    tally = {"pass": [0, 0], "block": [0, 0]}
    for case in cases:
        url, text = article(conn, case["article"])
        print(f"\n## {case['article']}")
        for expect in ("pass", "block"):
            for sentence in case.get(expect, []):
                problems = grounding.check(f"{sentence}\n{url}", {url: text})
                ok = (not problems) if expect == "pass" else bool(problems)
                tally[expect][0] += ok
                tally[expect][1] += 1
                mark = "ok  " if ok else "MISS"
                why = f"  <- {problems[0]}" if problems else ""
                print(f"  {mark} [{expect}] {sentence[:78]}{why}")
        for sentence in case.get("known_gap", []):
            problems = grounding.check(f"{sentence}\n{url}", {url: text})
            print(f"  {'caught' if problems else 'gap   '} [known gap] {sentence[:70]}")
    b, p = tally["block"], tally["pass"]
    print(f"\ninvented claims blocked : {b[0]}/{b[1]}")
    print(f"accurate claims passed  : {p[0]}/{p[1]}")
    return 0 if b[0] == b[1] and p[0] == p[1] else 1


if __name__ == "__main__":
    raise SystemExit(main())
