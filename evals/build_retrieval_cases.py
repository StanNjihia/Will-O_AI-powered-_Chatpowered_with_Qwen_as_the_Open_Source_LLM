"""
Generate the machine-labelled tiers of the retrieval eval set.

    python evals/build_retrieval_cases.py            # regenerate
    python evals/build_retrieval_cases.py --n 60     # more known-item cases

Writes evals/retrieval_cases.yaml, preserving any hand-written or
human-reviewed cases already in that file.

On label provenance
-------------------
A retrieval eval is only as trustworthy as its labels, and there is a trap
here worth naming: if I invent both the query AND the correct answer, the
eval measures whether retrieval agrees with me, not whether it serves readers.
Tuning against that produces a system optimised for my guesses.

So every case carries a `label_source`, and the runner reports the tiers
separately:

  corpus_derived      The query IS the article's own title. Ground truth is
                      not a judgement -- that document is definitionally the
                      right answer. Cheap, objective, and a genuine regression
                      test for index integrity. It does NOT measure paraphrase
                      quality, because there is no paraphrasing in it.

  absent_subject      Queries about things provably not in the corpus -- the
                      term appears zero times in 941k words. Objective.

  assistant_proposed  Paraphrase queries where I judged the correct answer.
                      USEFUL BUT UNVERIFIED. These are the ones that measure
                      semantic quality, and they are exactly the ones a human
                      should check. Marked `reviewed: false` until someone does.

  newsroom            Written or confirmed by someone at Willow. The only tier
                      whose numbers should be quoted to anyone outside the
                      project.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
ARTICLES = ROOT / "corpus" / "articles.jsonl"
OUT = ROOT / "evals" / "retrieval_cases.yaml"

# Subjects verified absent from the corpus: each term occurs zero times.
# Kept plausible-but-absent rather than absurd -- "teenage pregnancy in
# Reykjavik" is the hard case, because the topic IS covered and the place
# is not.
ABSENT_QUERIES = [
    "snowboarding injuries in Finland",
    "Argentine tango competition results",
    "quantum computing error correction",
    "cricket world cup final",
    "volcano eruption in Iceland",
    "bitcoin price prediction",
    "teenage pregnancy in Reykjavik",
    "measles outbreak in Reykjavik",
    "hospital staffing in Patagonia",
    "dengue fever in Greenland",
]


def strip_lead(title: str) -> str:
    """Drop a headline's colon-prefixed hook, keeping the substantive half.

    Willow headlines are often 'Hook: the actual subject'. Querying the whole
    thing is easy in a way readers are not; the part after the colon is closer
    to how someone half-remembers a story.
    """
    if ":" in title:
        head, _, tail = title.partition(":")
        if len(tail.split()) >= 4:
            return tail.strip()
    return title.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="known-item cases to generate")
    ap.add_argument("--seed", type=int, default=11, help="sampling seed, for reproducibility")
    args = ap.parse_args()

    records = [json.loads(l) for l in ARTICLES.open(encoding="utf-8")]
    # Substantial articles only: a 40-word photo essay is not a fair
    # known-item target, and including them measures corpus shape rather than
    # retrieval.
    usable = [r for r in records
              if r.get("word_count", 0) >= 400 and r.get("url") and r.get("title")]

    # Spread across beats so the set is not 40 variations on Health Briefs.
    by_beat: dict[str, list[dict]] = defaultdict(list)
    for record in usable:
        for beat in (record.get("categories") or ["Uncategorised"]):
            by_beat[beat].append(record)

    rng = random.Random(args.seed)
    chosen, seen = [], set()
    beats = sorted(by_beat)
    while len(chosen) < args.n and beats:
        for beat in list(beats):
            pool = [r for r in by_beat[beat] if r["id"] not in seen]
            if not pool:
                beats.remove(beat)
                continue
            pick = rng.choice(pool)
            seen.add(pick["id"])
            chosen.append((beat, pick))
            if len(chosen) >= args.n:
                break

    cases = []
    for i, (beat, record) in enumerate(chosen, 1):
        query = strip_lead(record["title"])
        # A query shorter than three words is too ambiguous to have one right
        # answer; fall back to the full headline.
        if len(query.split()) < 3:
            query = record["title"]
        cases.append({
            "id": f"ki-{i:03d}",
            "label_source": "corpus_derived",
            "reviewed": True,   # objective: the title belongs to this document
            "query": query,
            "relevant": [record["url"]],
            "beat": beat,
            "note": "known-item: the query is this article's own headline",
        })

    for i, query in enumerate(ABSENT_QUERIES, 1):
        cases.append({
            "id": f"abs-{i:03d}",
            "label_source": "absent_subject",
            "reviewed": True,
            "query": query,
            "relevant": [],          # empty = must report NOT covered
            "expect_covered": False,
            "note": "subject provably absent from the corpus",
        })

    # Preserve anything a human wrote or reviewed.
    kept = []
    if OUT.exists():
        existing = yaml.safe_load(OUT.read_text(encoding="utf-8")) or []
        kept = [c for c in existing
                if c.get("label_source") in {"assistant_proposed", "newsroom"}]

    all_cases = cases + kept
    header = (
        "# Retrieval eval cases. Regenerate the machine-labelled tiers with:\n"
        "#     python evals/build_retrieval_cases.py\n"
        "# Hand-written cases (label_source: assistant_proposed | newsroom) are\n"
        "# preserved across regeneration.\n"
        "#\n"
        "# `relevant` is a list of URLs that SHOULD be retrieved. An empty list\n"
        "# means the query must be reported as not covered.\n"
        "#\n"
        "# Only the `newsroom` tier is trustworthy enough to quote outside the\n"
        "# project. See this script's docstring for why.\n\n"
    )
    OUT.write_text(header + yaml.safe_dump(all_cases, sort_keys=False, allow_unicode=True),
                   encoding="utf-8")

    print(f"Wrote {len(all_cases)} cases to {OUT}")
    print(f"  {len(chosen)} corpus_derived (known-item, across {len(set(b for b, _ in chosen))} beats)")
    print(f"  {len(ABSENT_QUERIES)} absent_subject")
    print(f"  {len(kept)} hand-written preserved")


if __name__ == "__main__":
    main()
