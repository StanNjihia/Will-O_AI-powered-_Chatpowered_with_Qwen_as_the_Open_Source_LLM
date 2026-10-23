"""What Will-O did this week, and whether it is getting better.

    python scripts/report.py              # the last 7 days
    python scripts/report.py --days 30
    python scripts/report.py --days 7 --compare   # against the week before

Reads the event files willo/telemetry.py writes. Nothing here talks to the
model, the index or the network, so it is safe to run while the service is
serving readers.

HOW TO READ IT

The technical numbers answer "is it healthy". The editorial ones answer "is it
useful", and those are the ones worth taking to a news meeting:

    not covered    Readers asking for reporting that does not exist. A high
                   number is not a fault -- it is the audience telling the
                   newsroom what to commission. Read the questions.
    withheld       Answers the output checks refused to send. Near zero is
                   normal. Climbing means something moved: a prompt change, a
                   model update, a corpus shift. The reader saw a safe
                   fallback, so nothing else would have told you.
    regenerated    Failed once, passed on the retry. The same warning, earlier.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from willo import telemetry                                    # noqa: E402

BAR_WIDTH = 28


def bar(count: int, total: int) -> str:
    if not total:
        return ""
    return "#" * max(1, round(BAR_WIDTH * count / total)) if count else ""


def pct(count: int, total: int) -> str:
    return "  n/a" if not total else f"{100 * count / total:5.1f}%"


def percentile(values: list[int], p: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))]


def summarise(events: list[dict]) -> dict:
    kinds = Counter(e.get("kind", "?") for e in events)
    total = len(events)
    answered = kinds["generated"] + kinds["not_covered"]
    return {
        "total": total,
        "kinds": kinds,
        "answered": answered,
        "withheld": kinds["withheld"],
        "not_covered": kinds["not_covered"],
        "regenerated": sum(1 for e in events if e.get("regenerated")),
        "latency": [e["ms"] for e in events if isinstance(e.get("ms"), int)],
    }


def trend(now: float, before: float, lower_is_better: bool = False) -> str:
    """A plain-words change, or nothing when there is nothing to say."""
    if before == 0 and now == 0:
        return ""
    if before == 0:
        return "  (new)"
    change = 100 * (now - before) / before
    if abs(change) < 5:
        return "  (flat)"
    worse = (change > 0) if lower_is_better else (change < 0)
    return "  (%+.0f%%%s)" % (change, ", worse" if worse else ", better")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--compare", action="store_true",
                    help="compare with the same length of time before it")
    ap.add_argument("--questions", type=int, default=15,
                    help="how many uncovered questions to list")
    args = ap.parse_args()

    events = telemetry.read(args.days)
    if not events:
        print("No events in the last %d days." % args.days)
        print()
        print("Either nobody has asked anything, or the service has not run")
        print("since telemetry was added. Files live in %s" % telemetry.LOG_DIR)
        if not telemetry.ENABLED:
            print("WILLO_TELEMETRY is set to off, so nothing is being written.")
        return 0

    now = summarise(events)
    before = None
    if args.compare:
        window = telemetry.read(args.days * 2)
        older = window[:max(0, len(window) - len(events))]
        before = summarise(older) if older else None

    print("=" * 70)
    print("WILL-O, LAST %d DAYS" % args.days)
    print("=" * 70)
    print()
    print("  %d questions" % now["total"], end="")
    if before:
        print(trend(now["total"], before["total"]), end="")
    print()

    lat = now["latency"]
    if lat:
        print("  %.1fs median, %.1fs at the 90th percentile"
              % (percentile(lat, 0.5) / 1000, percentile(lat, 0.9) / 1000))
    print()

    print("  WHAT CAME BACK")
    for kind, count in now["kinds"].most_common():
        print("    %-13s %5d  %s %s" % (kind, count, pct(count, now["total"]),
                                        bar(count, now["total"])))
    print()

    print("  QUALITY")
    for label, count, lower_better in (
        ("withheld", now["withheld"], True),
        ("regenerated", now["regenerated"], True),
    ):
        line = "    %-13s %5d  %s" % (label, count, pct(count, now["total"]))
        if before:
            line += trend(count / max(1, now["total"]),
                          before[label] / max(1, before["total"]),
                          lower_is_better=lower_better)
        print(line)
    if now["withheld"]:
        reasons = Counter(v for e in events for v in e.get("violations", []))
        for reason, count in reasons.most_common(4):
            print("        %-42s %3d" % (reason[:42], count))
    print()

    # ---- the editorial half -------------------------------------------
    print("  WHAT READERS WANTED AND WILLOW HAS NOT PUBLISHED")
    print("    %d of %d questions (%s)" % (
        now["not_covered"], now["total"], pct(now["not_covered"], now["total"])))
    asked = [e["q"] for e in events if e.get("kind") == "not_covered" and e.get("q")]
    if asked:
        print()
        # Repeats first: the same gap asked twice is a stronger signal than two
        # different ones asked once.
        for question, count in Counter(asked).most_common(args.questions):
            tag = ("  x%d" % count) if count > 1 else ""
            # Readers wrote these. Event files from before redact() stripped
            # control characters may still hold terminal escape codes, so they
            # are neutralised again here rather than trusted.
            safe = re.sub(r"[\x00-\x1f\x7f-\x9f]+", " ", question)
            print("      %s%s" % (safe[:62], tag))
    elif now["not_covered"]:
        print("      (questions not retained -- log_uncovered_queries is off)")
    print()

    print("  MOST CITED REPORTING")
    cited = Counter(u for e in events for u in e.get("cited", []))
    for url, count in cited.most_common(8):
        slug = url.rstrip("/").rsplit("/", 1)[-1][:56]
        print("      %-58s %3d" % (slug, count))
    print()

    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
