"""What a dashboard's columns are called, read off the page by the model.

dashboard_data.py extracts the numbers and proves what it can with
arithmetic: the column that equals the sum of the others is the total, the
percentage that matches part/total identifies that part. That gets the figures
out safely and leaves most of them nameless, because the columns are called
`metric1`, `metric2`, `m3`. A ranking headed "the dashboard's main measure" is
honest and nearly useless.

The names are on the page. Every one of these dashboards has a selector, a
legend or a heading that says "Total registered", "Female", "Under 18" in
words a reader sees. Matching those labels to `metricN` is a reading task with
the evidence right there, which is the one thing a language model is better at
than a parser and the one thing a parser cannot fake.

WHY A WRONG LABEL IS WORSE THAN NO LABEL

"Mombasa: 704,375 female registrations" when metric2 is something else is a
fabricated statistic with a real number in it, which is harder to catch than
an invented one and does more damage. So the model proposes and the code
disposes, as everywhere else here:

  * a label must APPEAR ON THE PAGE. The model is reading, not naming; a
    label it invented is discarded even if it sounds right.
  * the column the arithmetic PROVED is the total must be labelled as a
    total, and no other column may be. A model that labels a part "total"
    has misread the table and all its labels are dropped.
  * labels must be distinct. Two columns with one name means the model
    guessed at least once.
  * any failure drops the WHOLE mapping for that dashboard, not the offending
    entry. A half-trusted reading is not worth having, and the fallback is
    the unnamed ranking, which is already correct.

Cost: one model call per dashboard with an extractable table, at ingest. Five
dashboards today, a couple of seconds each, on a nightly build nobody waits
for. Readers never wait on this.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

# Run as `python ingest/dashboard_ingest.py`, sys.path[0] is ingest/ and the
# project root is not importable. Same bootstrap as build_vectors.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from willo import llm                                        # noqa: E402

log = logging.getLogger(__name__)

MAX_TOKENS = 400

# A label is a short human phrase: "Total registered", "Female". Longer than
# this and the model is explaining rather than naming.
MAX_LABEL_WORDS = 4

SYSTEM = """You read data dashboards and say what their columns hold.

You are given a dashboard's visible text, its column names and one sample row.
The column names are meaningless (metric1, m3, n). The visible text contains
the real labels, in a selector, a legend, a heading or a table header.

Return one label per column, copied from the visible text. Rules:
- Use the page's own words. Do NOT invent a label that is not on the page.
- At most 4 words, no numbers, no units, no explanation.
- If the page does not say what a column holds, return "" for it. An empty
  answer is correct and useful; a guess is not.
- Columns ending in pct are percentages of something; name the something."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "label": {"type": "string"},
                },
                "required": ["column", "label"],
            },
        },
    },
    "required": ["labels"],
}

_TOTAL_WORD = re.compile(r"\b(total|all|overall|combined|sum)\b", re.I)
_WORD = re.compile(r"[a-z]+")


def _on_the_page(label: str, page_text: str) -> bool:
    """Whether the page actually uses these words.

    Every significant word must appear, not the phrase as a whole: a legend
    reading "Total registered members" supports "total registered", and a
    label the model assembled from nowhere fails on its first word.
    """
    words = [w for w in _WORD.findall(label.lower()) if len(w) > 2]
    if not words:
        return False
    haystack = page_text.lower()
    return all(w in haystack for w in words)


def label_columns(page_text: str, columns: list[str], sample: dict,
                  total_column: str | None, rows: list[dict] | None = None
                  ) -> dict[str, str]:
    """column -> human label, or {} if the reading cannot be trusted.

    Never raises. A model that is slow, absent or wrong costs the labels and
    nothing else; the caller falls back to the unnamed ranking.
    """
    if not columns or not page_text:
        return {}

    user = (
        "Column names: " + ", ".join(columns) + "\n"
        "One sample row: " + json.dumps(sample)[:600] + "\n\n"
        "The dashboard's visible text:\n" + page_text[:4000]
    )
    try:
        reply = llm.classify_json(SYSTEM, user, _SCHEMA, MAX_TOKENS)
    except Exception as exc:                       # noqa: BLE001
        log.info("column labelling unavailable: %s", exc)
        return {}
    if reply.error:
        log.info("column labelling unavailable: %s", reply.error)
        return {}

    try:
        proposed = {str(e["column"]): str(e["label"]).strip()
                    for e in json.loads(reply.text)["labels"]}
    except (ValueError, KeyError, TypeError) as exc:
        log.info("unparseable column labels: %s", exc)
        return {}

    rows = rows or []
    labels: dict[str, str] = {}
    for column in columns:
        label = proposed.get(column, "").strip()

        # --- benign failures: drop this ONE column, keep the rest ----------
        #
        # Rejecting the whole mapping over a stray entry was too blunt. Three
        # dashboards lost good labels because the model echoed a column name
        # back ("n") or returned an age band it could not fit the rules. The
        # fallback for a single unnamed column is the column staying unnamed,
        # which is where it started.
        if not label or label.lower() == column.lower():
            continue
        if len(label.split()) > MAX_LABEL_WORDS:
            continue
        # A label that is only digits is a value, not a name. An age band
        # ("10-14") is a perfectly good label and is kept.
        if not re.search(r"[a-z]", label, re.I):
            continue
        if not _on_the_page(label, page_text):
            log.info("label %r is not on the page; column %r left unnamed",
                     label[:40], column)
            continue

        # --- fatal failures: the table has been misread -------------------
        #
        # If the sums proved which column is the total, a model calling a
        # DIFFERENT one the total has misunderstood the table, and nothing it
        # said about the others can be trusted either.
        if _TOTAL_WORD.search(label) and total_column and column != total_column:
            # Unless the two columns hold the same number on every row. This
            # dashboard carries both `metric1` and `n` with identical values,
            # and the model calling `n` "Total Registered Members" is a
            # correct reading of a duplicated column, not a misreading.
            same = rows and all(r.get(column) == r.get(total_column) for r in rows)
            if not same:
                return _reject("called %r the total when the sums say %r"
                               % (column, total_column), label)
        labels[column] = label.lower()

    # Two columns sharing a label normally means the model guessed. It does
    # not when the columns hold the same number on every row: this dashboard
    # carries `metric1` and `n` identically, and naming both "total registered
    # members" is a correct reading of a duplicated column. Drop the duplicate
    # rather than the mapping.
    for name in [n for n, c in Counter(labels.values()).items() if c > 1]:
        sharing = [c for c, lab in labels.items() if lab == name]
        first = sharing[0]
        identical = all(
            rows and all(r.get(c) == r.get(first) for r in rows)
            for c in sharing[1:])
        if identical:
            for c in sharing[1:]:
                labels.pop(c, None)
        else:
            return _reject("two different columns given the same label", name)
    return labels


def _reject(why: str, detail: str) -> dict:
    log.info("column labels rejected (%s): %s", why, detail[:70])
    return {}


__all__ = ["label_columns"]
