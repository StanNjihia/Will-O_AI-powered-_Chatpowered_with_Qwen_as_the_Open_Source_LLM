"""The numbers inside a dashboard, when the file can prove what they are.

Dashboards were indexed by their furniture: section headings, control labels,
the counties named, the sources cited. Will-O could say what a dashboard LETS
YOU DO and not what it SHOWS, so every figure in an answer came from the
article's prose instead. An article that does not state its own key numbers
left the data unreachable.

The data is not hidden. These dashboards carry it as a JavaScript array of
flat records -- `var D = [{"county":"Mombasa","metric1":704375, ...}]` -- so
reading it needs a parser, not a model. That matters: a model asked to read a
chart produces plausible numbers, and a plausible wrong number in a health
statistic is the worst thing this system can emit. A parser either finds the
array or does not.

THE HARD PART IS NOT THE NUMBERS, IT IS WHAT THEY MEAN

`metric1` names nothing. Publishing "Mombasa: 704,375" under the wrong label
is worse than publishing nothing, so this module only states a figure it can
tie to something the file itself establishes:

  * a column that equals the sum of the other numeric columns is the TOTAL,
    proven by arithmetic rather than its name;
  * a percentage column that matches `part / total` identifies that part;
  * a column whose name is already human ("registrations", "deaths") is used
    as it stands.

Where none of that holds, the ranking is still published and the measure is
described in general terms. "The counties with the highest values" is honest
and useful; "Mombasa has 704,375 female registrations" when metric2 is
something else is not.

What comes out is a short, factual block of text per dashboard, which is then
chunked and retrieved like anything else -- and, like anything else, every
figure in an answer is checked back against it by output_checks.check_figures.
"""

from __future__ import annotations

import json
import re

import dashboard_labels

# Below this a "table" is probably a configuration list (palette, categories,
# menu options), not data.
MIN_ROWS = 5

# How many ranked entries to state at each end. Enough to answer "which
# counties are highest" without reproducing the dashboard as a list, which is
# the same reason answers are capped: Will-O points at the thing, it does not
# replace it.
TOP_N = 5

# A tolerance for the sum test. These are published figures that have been
# rounded, not exact arithmetic.
SUM_TOLERANCE = 0.005          # half a per cent

_ARRAY = re.compile(r"(?:var|const|let)\s+(\w+)\s*=\s*(\[\s*\{.*?\}\s*\])\s*[;\n]", re.S)

# Column names that already say what they hold.
_HUMAN = re.compile(
    r"total|count|number|registrat|death|birth|case|rate|percent|pct|share|"
    r"population|facilit|patient|claim|cost|amount|value|visit|dose|nurse",
    re.I)

# Columns that name the thing a row is about rather than measure it.
_ENTITY_HINT = re.compile(r"county|country|region|name|facility|label|area|"
                          r"category|year|month|type", re.I)


def _records(raw: str) -> list[tuple[str, list[dict]]]:
    """Every JS array-of-objects in the file, as (variable name, rows)."""
    out = []
    for match in _ARRAY.finditer(raw):
        name, body = match.group(1), match.group(2)
        try:
            rows = json.loads(body)
        except ValueError:
            continue           # JS, not JSON: trailing commas, quotes, code
        if (isinstance(rows, list) and len(rows) >= MIN_ROWS
                and all(isinstance(r, dict) for r in rows)):
            out.append((name, rows))
    return out


def _columns(rows: list[dict]) -> tuple[list[str], list[str]]:
    """(entity columns, numeric columns) for a set of records."""
    keys = list(rows[0].keys())
    numeric, entity = [], []
    for key in keys:
        values = [r.get(key) for r in rows]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in values):
            numeric.append(key)
        elif all(isinstance(v, str) for v in values):
            entity.append(key)
    return entity, numeric


def _total_column(rows: list[dict], numeric: list[str]) -> str | None:
    """The column that equals the sum of the others, if there is one.

    Proof, not naming: `metric1` is the total of this dashboard because
    metric2 + metric3 + metric4 comes to it on every row, which is a fact
    about the data rather than a reading of the label.
    """
    for candidate in numeric:
        others = [c for c in numeric if c != candidate]
        if len(others) < 2:
            continue
        # Percentages and derived columns are not parts of a total.
        parts = [c for c in others
                 if not re.search(r"pct|percent|rate|share", c, re.I)]
        # Nor is a duplicate of the candidate itself. This dashboard carries
        # both `metric1` and `n` holding the same number, and counting `n` as
        # a part made the sum come to twice the total, so the one column the
        # file could actually prove went undetected.
        parts = [c for c in parts
                 if any(row[c] != row[candidate] for row in rows)]
        if len(parts) < 2:
            continue
        agree = 0
        for row in rows:
            whole = row[candidate]
            piece = sum(row[c] for c in parts)
            if whole and abs(whole - piece) <= abs(whole) * SUM_TOLERANCE:
                agree += 1
        if agree >= len(rows) * 0.9:
            return candidate
    return None


def _fmt(value: float) -> str:
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.1f}"
    return f"{int(value):,}"


def summarise(raw: str, title: str = "", page_text: str = "") -> str:
    """A factual block of the dashboard's own numbers, or "" when unsure.

    Returns plain prose because that is what gets chunked, embedded and
    retrieved. Returns nothing at all when the file does not expose a table
    this can be confident about -- silence leaves today's behaviour, which is
    a dashboard described by its controls.
    """
    tables = _records(raw)
    if not tables:
        return ""

    # The biggest table is the data; the small ones are configuration.
    _, rows = max(tables, key=lambda pair: len(pair[1]))
    entity_cols, numeric = _columns(rows)
    if not entity_cols or not numeric:
        return ""

    entity = min(entity_cols, key=lambda c: 0 if _ENTITY_HINT.search(c) else 1)
    total_col = _total_column(rows, numeric)

    # What the columns are called, read off the page by the model and checked
    # against it. {} whenever that reading cannot be trusted, which leaves the
    # unnamed ranking below exactly as it was.
    labels = {}
    if page_text:
        labels = dashboard_labels.label_columns(page_text, numeric, rows[0],
                                                total_col, rows)

    # What to rank by: the proven total, else a column that names itself, else
    # the largest-magnitude column.
    if total_col:
        measure, proven = total_col, True
    else:
        # A column the model named off the page beats one this code guessed.
        read = [c for c in numeric if labels.get(c)
                and not re.search(r"pct|percent|share|rate", c, re.I)]
        if read:
            measure, proven = read[0], True
        else:
            measure, proven = None, False
    if measure is None:
        # A count before a percentage. "Highest by fpct: Makueni 57.5" ranks
        # counties by the share of women registering, which is a real figure
        # and not the one a reader asking "which county registered most"
        # wants; the count is the headline and the share is a detail.
        named = [c for c in numeric if _HUMAN.search(c)
                 and not re.search(r"pct|percent|share|rate", c, re.I)]
        named = named or [c for c in numeric if _HUMAN.search(c)]
        measure = named[0] if named else max(
            numeric, key=lambda c: sum(abs(r[c]) for r in rows))
        proven = bool(named)

    ranked = sorted((r for r in rows if isinstance(r.get(measure), (int, float))),
                    key=lambda r: r[measure], reverse=True)
    if len(ranked) < MIN_ROWS:
        return ""

    # How the measure is described. Never invented: either the file proved it
    # is a total, or the column names itself, or it is left general.
    if labels.get(measure):
        label = labels[measure]
    elif total_col:
        label = "total"
    elif proven:
        label = measure.replace("_", " ").lower()
    else:
        label = "the dashboard's main measure"

    # Only claim one row per entity when that is true: a table with 94 rows
    # and 47 counties holds two rows each, and calling them "94 county rows"
    # invents a country twice the size.
    distinct = len({r[entity] for r in rows})
    if distinct != len(rows):
        # More rows than entities means the table is split by something this
        # parser cannot see -- sex, year, facility type. Ranked, it listed
        # "Nairobi City 2,157; Nairobi City 1,777", which reads as a county
        # total and is one slice of it. Nothing here can say which slice, so
        # nothing here publishes a figure.
        return ""
    lines = [f"Figures in this dashboard, one row per {entity}, "
             f"{len(rows)} in all."]
    if total_col:
        grand = sum(r[total_col] for r in rows)
        lines.append(f"All {entity} rows together come to {_fmt(grand)} ({label}).")

    highest = "; ".join(f"{r[entity]} {_fmt(r[measure])}" for r in ranked[:TOP_N])
    lowest = "; ".join(f"{r[entity]} {_fmt(r[measure])}" for r in reversed(ranked[-TOP_N:]))
    lines.append(f"Highest by {label}: {highest}.")
    lines.append(f"Lowest by {label}: {lowest}.")

    # A percentage column that matches part/total identifies that part, which
    # is the only other thing worth stating without a label to back it.
    if total_col:
        for pct in [c for c in numeric if re.search(r"pct|percent", c, re.I)]:
            for part in [c for c in numeric if c not in (total_col, pct)]:
                hits = sum(1 for r in rows
                           if r[total_col] and abs(r[pct] - 100 * r[part] / r[total_col]) < 0.5)
                if hits >= len(rows) * 0.9:
                    top = max(rows, key=lambda r: r[pct])
                    part_name = labels.get(part) or part
                    pct_name = labels.get(pct) or pct
                    lines.append(
                        f"{pct_name}: {part_name} as a share of {label}; "
                        f"highest is {top[entity]} at {_fmt(top[pct])} per "
                        f"cent.")
                    break

    return " ".join(lines)


__all__ = ["summarise"]
