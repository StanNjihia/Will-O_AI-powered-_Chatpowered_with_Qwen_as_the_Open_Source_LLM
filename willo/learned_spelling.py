"""Corrections learned from Will-O's own readers, the way Google learns them.

Google's spelling correction comes mostly from people correcting themselves:
someone searches "pnemonia", gets poor results, and searches "pneumonia" a
moment later. Will-O sees the same thing at small scale. When a question
contains a word Willow's archive never uses, and the same reader's next
question, within a few minutes, uses a word the archive does use that is
spelled or sounds nearly the same, that is a vote: typed -> meant. Accepting
a "Did you mean ...?" suggestion is a stronger vote.

Only the two WORDS are kept, with a count -- never the question, never the
reader. A pair becomes a correction once LEARNED_AT votes agree, and is
still re-checked against the archive and the spelling distance every time
it is used, so a learned pair can never introduce a subject Willow has not
covered. File: logs/learned_spelling.json, {typed: {meant: votes}}.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path

from willo import spelling
from willo import words as _words

log = logging.getLogger(__name__)

PATH = Path(__file__).resolve().parent.parent / "logs" / "learned_spelling.json"
WINDOW_SECONDS = 300      # a rephrasing this soon is a correction, not a new topic
LEARNED_AT = 2            # votes before a pair is used
ACCEPTED_VOTES = 2        # tapping "Did you mean ...?" counts double

_lock = threading.Lock()
_cache: tuple[float, dict] | None = None


def _load() -> dict[str, dict[str, int]]:
    global _cache
    try:
        mtime = PATH.stat().st_mtime
    except OSError:
        return {}
    if _cache and _cache[0] == mtime:
        return _cache[1]
    try:
        data = json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    _cache = (mtime, data)
    return data


def _vote(typed: str, meant: str, votes: int) -> None:
    with _lock:
        data = dict(_load())
        row = dict(data.get(typed, {}))
        row[meant] = row.get(meant, 0) + votes
        data[typed] = row
        PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
        tmp.replace(PATH)
    log.info("learned spelling vote: %r -> %r (+%d)", typed, meant, votes)


def _same_word(typed: str, meant: str) -> bool:
    if typed == meant or not meant.isalpha():
        return False
    near = spelling.damerau(typed, meant, spelling.MAX_VERIFIED_DISTANCE) is not None
    sound = spelling.metaphone(typed) == spelling.metaphone(meant) and spelling.metaphone(typed)
    return bool(near or sound) and (typed[0] == meant[0] or sound)


def lookup(typed: str, vocab: dict[str, int]) -> str | None:
    """A learned correction for `typed`, if readers agree and it still checks out."""
    row = _load().get((typed or "").lower(), {})
    if not row:
        return None
    meant, votes = max(row.items(), key=lambda kv: kv[1])
    if votes < LEARNED_AT or vocab.get(meant, 0) < spelling.MIN_OCCURRENCES:
        return None
    return meant if _same_word(typed.lower(), meant) else None


def observe(unknown: list[str], asked_at: float, question: str,
            vocab: dict[str, int] | None = None) -> None:
    """Called with the previous turn's unrecognised words and this question."""
    if not unknown or time.time() - asked_at > WINDOW_SECONDS:
        return
    if vocab is None:
        import sqlite3
        from contextlib import closing
        from willo import retrieve            # here, not at the top: retrieve imports us
        with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
            vocab = spelling.vocabulary(conn, str(retrieve.DB_PATH))
    words = {w for w in _words.tokens(question)
             if vocab.get(w, 0) >= spelling.MIN_OCCURRENCES}
    for typed in unknown:
        for meant in words:
            if _same_word(typed, meant):
                _vote(typed, meant, 1)


def accepted(typed: str, meant: str) -> None:
    """The reader took a "Did you mean ...?" suggestion."""
    _vote(typed.lower(), meant.lower(), ACCEPTED_VOTES)


__all__ = ["accepted", "lookup", "observe"]
