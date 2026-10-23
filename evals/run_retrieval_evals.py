"""
Score retrieval, and settle whether semantic reranking actually helps.

    python evals/run_retrieval_evals.py             # lexical vs reranked
    python evals/run_retrieval_evals.py --mode semantic
    python evals/run_retrieval_evals.py --tier assistant_proposed
    python evals/run_retrieval_evals.py --failures  # show what missed

Why this exists
---------------
Semantic reranking was added on the strength of five hand-picked queries where
it looked better. That is not evidence. Five anecdotes cannot distinguish a
real improvement from confirmation bias, and the honest way to tune the fusion
is to run both configurations over the same cases and compare.

So the default output is an A/B, not a score.

Metrics
-------
recall@k   fraction of cases where a relevant document appears in the top k.
           The one that matters for a navigation bot: the reader scans the
           first few results, so being in the top 3 is most of the battle.

MRR        mean reciprocal rank -- 1/rank of the first relevant hit, averaged.
           Rewards putting the right answer FIRST, not merely somewhere.

rejection  for absent-subject cases, how often retrieval correctly reports
           "not covered". A regression here is far worse than a ranking
           regression: it means Will-O answers about things Willow never
           published.

Read the tiers separately. `corpus_derived` is a floor test -- the query is the
document's own headline, so failure means something is broken, but success
proves nothing about paraphrase. `assistant_proposed` is where semantic quality
shows, and those labels are unverified until a human checks them.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from willo import embeddings, retrieve  # noqa: E402

CASES_PATH = Path(__file__).parent / "retrieval_cases.yaml"
K_VALUES = (1, 3, 5)
LIMIT = 5


def normalise(url: str) -> str:
    return url.split("?")[0].rstrip("/").lower()


def evaluate(cases: list[dict], semantic: bool) -> dict:
    """Run every case in one configuration and collect raw outcomes."""
    real_availability = embeddings.is_available
    if not semantic:
        # Force the lexical path without touching retrieve.py, so both arms
        # exercise exactly the same code otherwise.
        embeddings.is_available = lambda: False

    try:
        ranked, rejection, per_case = [], [], []
        for case in cases:
            results = retrieve.search(case["query"], limit=LIMIT)
            relevant = {normalise(u) for u in case.get("relevant") or []}

            if not relevant:
                # Absent-subject case: the only correct behaviour is to report
                # no coverage.
                correct = not results.covered
                rejection.append(correct)
                per_case.append({"case": case, "ok": correct, "rank": None,
                                 "top": results.hits[0].title if results.hits else "",
                                 "covered": results.covered})
                continue

            rank = None
            for position, hit in enumerate(results.hits, 1):
                if normalise(hit.url) in relevant:
                    rank = position
                    break
            ranked.append(rank)
            per_case.append({"case": case, "ok": rank is not None and rank <= 3,
                             "rank": rank,
                             "top": results.hits[0].title if results.hits else "",
                             "covered": results.covered})
    finally:
        embeddings.is_available = real_availability

    found = [r for r in ranked if r is not None]
    return {
        "n_ranked": len(ranked),
        "recall": {k: sum(1 for r in ranked if r is not None and r <= k) / len(ranked)
                   if ranked else 0.0 for k in K_VALUES},
        "mrr": statistics.mean([1 / r for r in found] + [0.0] * (len(ranked) - len(found)))
        if ranked else 0.0,
        "rejection": sum(rejection) / len(rejection) if rejection else None,
        "n_rejection": len(rejection),
        "per_case": per_case,
    }


def by_tier(cases: list[dict], semantic: bool) -> dict[str, dict]:
    tiers: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        tiers[case.get("label_source", "unknown")].append(case)
    return {tier: evaluate(group, semantic) for tier, group in sorted(tiers.items())}


def fmt(value: float | None) -> str:
    return "  n/a" if value is None else f"{value * 100:5.1f}%"


def delta(new: float | None, old: float | None) -> str:
    if new is None or old is None:
        return "    "
    diff = (new - old) * 100
    if abs(diff) < 0.05:
        return "   ="
    return f" {diff:+5.1f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lexical", "semantic", "ab"], default="ab")
    ap.add_argument("--tier", help="only this label_source")
    ap.add_argument("--failures", action="store_true", help="list cases that missed")
    args = ap.parse_args()

    cases = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8")) or []
    if args.tier:
        cases = [c for c in cases if c.get("label_source") == args.tier]
    if not cases:
        print("No cases. Run evals/build_retrieval_cases.py first.", file=sys.stderr)
        return 1

    print("=" * 74)
    print(f"RETRIEVAL EVAL -- {len(cases)} cases")
    if not embeddings.is_available():
        print("NOTE: embeddings unavailable; semantic arm will equal lexical.")
    print("=" * 74)

    lexical = by_tier(cases, semantic=False)
    semantic = by_tier(cases, semantic=True) if args.mode != "lexical" else {}

    unreviewed = sum(1 for c in cases if not c.get("reviewed", False))

    for tier in sorted(lexical):
        lex, sem = lexical[tier], semantic.get(tier)
        n_ranked, n_reject = lex["n_ranked"], lex["n_rejection"]
        print(f"\n{tier}  ({n_ranked} ranked, {n_reject} rejection)")
        if args.mode == "ab" and sem:
            print(f"  {'metric':<12} {'lexical':>8} {'+rerank':>9} {'delta':>7}")
            for k in K_VALUES:
                print(f"  {'recall@' + str(k):<12} {fmt(lex['recall'][k]):>8} "
                      f"{fmt(sem['recall'][k]):>9} {delta(sem['recall'][k], lex['recall'][k]):>7}")
            print(f"  {'MRR':<12} {fmt(lex['mrr']):>8} {fmt(sem['mrr']):>9} "
                  f"{delta(sem['mrr'], lex['mrr']):>7}")
            if n_reject:
                print(f"  {'rejection':<12} {fmt(lex['rejection']):>8} "
                      f"{fmt(sem['rejection']):>9} {delta(sem['rejection'], lex['rejection']):>7}")
        else:
            source = sem or lex
            for k in K_VALUES:
                print(f"  recall@{k}: {fmt(source['recall'][k])}")
            print(f"  MRR:       {fmt(source['mrr'])}")
            if n_reject:
                print(f"  rejection: {fmt(source['rejection'])}")

    if args.failures:
        print(f"\n{'-' * 74}\nMISSES (not in top 3, or wrong coverage verdict)\n")
        source = semantic or lexical
        for tier, result in source.items():
            for entry in result["per_case"]:
                if entry["ok"]:
                    continue
                case = entry["case"]
                rank = entry["rank"]
                where = f"rank {rank}" if rank else "not in top 5"
                print(f"  [{case['id']}] {case['query'][:52]}")
                print(f"      {where}; top was: {entry['top'][:56]}")

    if unreviewed:
        print(f"\n{'-' * 74}")
        print(f"{unreviewed} cases are label_source: assistant_proposed, reviewed: false.")
        print("Those labels are my judgement, not the newsroom's. Tuning against")
        print("them optimises for my guesses -- have someone at Willow check them")
        print("before treating these numbers as a verdict.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
