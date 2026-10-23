"""Subjects Willow has never reported on, answered by code.

Asked to write "Willow hasn't covered X", the model invented a link to cite
(withheld, "bitcoin", 2026-10-21), or wrote the sentence once per search hit,
each with an unrelated "closest piece" (2026-10-23). There is nothing for a
model to add to "no", so code says it:

    unused_subject()  a question whose subject words the archive never uses
    bare_topic()      a bare topic ("bitcoin") the search did not cover

A subject Willow covers in part ("TB in Lamu": TB yes, Lamu no) is NOT
answered here: the model points to the closest piece, which is useful.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing

from willo import archive, retrieve

_EVERYTHING = "Everything Willow publishes is at willowhealthmedia.org."


def unused_subject(asked: str) -> str | None:
    """The answer when none of the question's subject words is in the
    archive at all, or None."""
    subjects = [t for t in retrieve.content_terms(asked) if t not in archive._FRAMING]
    if not subjects:
        return None
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        if any(retrieve.term_frequencies(conn, subjects).values()):
            return None
    return f"Willow hasn't reported on {archive._as_typed(asked, subjects)}. {_EVERYTHING}"


def bare_topic(asked: str) -> str:
    """The answer for a bare topic the search did not cover."""
    return f"Willow hasn't reported on {_subject_as_typed(asked)}. {_EVERYTHING}"


# The asking words before a bare topic: "Any piece on el-nino?" was answered
# "Willow hasn't reported on Any piece on el-nino" (2026-10-23).
_ASKING = re.compile(
    r"^\s*(?:is there\s+|are there\s+|do you have\s+|got\s+)?"
    r"(?:any|anything|something|some|a|the)?\s*"
    r"(?:pieces?|stor(?:y|ies)|articles?|reports?|reporting|coverage|news|videos?)?\s*"
    r"(?:on|about|regarding|covering|for)\s+", re.I)


def _subject_as_typed(asked: str) -> str:
    """The reader's subject in their own words, asking words removed."""
    text = asked.strip().rstrip(".?!").strip()
    return _ASKING.sub("", text, count=1).strip() or text


__all__ = ["bare_topic", "unused_subject"]
