"""Answers already given, reused for the next reader who asks the same thing.

The GPU caps Will-O at about 130 answers an hour, and a large share of
questions are identical: every reader on an article who accepts "What's the key
finding here?" sends the same question, and each one cost 30-50 s of GPU to
answer again. A cached answer costs nothing and arrives in the time the safety
checks take.

WHAT IS CACHED, AND WHEN IT IS REUSED

The answer text, after it has passed every output check, before the per-reader
touches (the emoji wave on a first message, the spelling notice, the summary
preamble), which are re-applied on every reuse. It is reused only when the
model would have been given EXACTLY the same thing to write from:

  * the same question, ignoring case, spacing and a trailing "?";
  * the same retrieved passages, dates and instructions -- the whole prompt
    except the question. A nightly update that changes what retrieval finds
    changes the key, so a new article is never hidden behind a stale answer;
  * the same model, system prompt and checking rules. The key includes a
    fingerprint of the prompt files and of every module that judges an
    answer, so tightening a check cannot leave answers cached under the old
    rules being served under the new.

Entries also expire after MAX_AGE_DAYS regardless, so nothing is reused
indefinitely.

WHAT IT DOES NOT SKIP

The cache sits AFTER crisis detection, the classifier and the refusal policy,
and BEFORE generation. A cached answer can therefore never bypass a crisis
response or a medical-advice refusal: those run on every question. And the
per-reader quote budget (the salami defence) is still charged and still
consulted on a hit -- a reader cannot rebuild an article from cached answers
any more than from fresh ones.

WHAT IS STORED

A hash of the key, the answer text, and timings. No question text: the key is
a SHA-256 digest, so the cache file cannot be read as a log of what readers
asked. An answer can only be served to someone who asked the identical
question, so it reveals nothing they did not type.

CONCURRENCY

Identical questions arriving together wait for ONE generation rather than each
spending 30 s of GPU: the first takes a per-key lock, the rest block on it,
then find the answer in the cache. This is the case the suggestion feature
creates -- many readers on one article accepting the same offer at once.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("WILLO_ANSWER_CACHE", ROOT / "cache" / "answers.db"))

# Off with WILLO_ANSWER_CACHE_ENABLED=off. Everything then behaves exactly as
# before the cache existed; only the speed-up is lost.
ENABLED = os.environ.get("WILLO_ANSWER_CACHE_ENABLED", "on").strip().lower() != "off"

# Long enough to carry a story through its traffic, short enough that an answer
# is refreshed weekly even if nothing about its inputs changed.
MAX_AGE_DAYS = float(os.environ.get("WILLO_ANSWER_CACHE_DAYS", "7"))

# Least-recently-used entries beyond this are dropped. Answers are small; this
# is about bounding the file, not memory.
MAX_ENTRIES = int(os.environ.get("WILLO_ANSWER_CACHE_MAX", "5000"))

# Bump by hand for any change that alters what an answer should be and is not
# visible in the fingerprinted files below.
CACHE_VERSION = "1"

# Every file whose change could make a previously acceptable answer wrong.
_FINGERPRINTED = [
    "willo/output_checks.py", "willo/grounding.py", "willo/policy.py",
    "willo/answer.py", "willo/prompts/system.md", "willo/prompts/local_model.md",
]


def _rules_fingerprint() -> str:
    h = hashlib.sha256(CACHE_VERSION.encode())
    for rel in _FINGERPRINTED:
        try:
            h.update((ROOT / rel).read_bytes())
        except OSError:
            h.update(rel.encode())        # a missing file is itself a change
    return h.hexdigest()[:16]


RULES = _rules_fingerprint()

_SPACE = re.compile(r"\s+")


def normalise(question: str) -> str:
    """'  Who is the HEAD of SHA? ' and 'who is the head of sha' are one question."""
    return _SPACE.sub(" ", (question or "").strip().lower()).rstrip(" ?!.")


def key(model: str, system_prompt: str, question: str, user_turn: str) -> str:
    """SHA-256 of everything the answer depends on. See the module docstring."""
    context = user_turn.replace(question, "\x00") if question else user_turn
    h = hashlib.sha256()
    for part in (RULES, model, system_prompt, normalise(question), context):
        h.update(part.encode("utf-8", "replace"))
        h.update(b"\x1f")
    return h.hexdigest()


@dataclass
class Entry:
    text: str
    reasoned: bool
    gen_ms: int          # what producing it originally cost: the saving on a hit
    hits: int


# --- storage -------------------------------------------------------------------
_init_lock = threading.Lock()
_ready = False


def _connect() -> sqlite3.Connection:
    global _ready
    # The folder before the connection: SQLite cannot create a file in a
    # directory that does not exist, and the first version of this opened the
    # database first, so on a fresh install every lookup failed (safely --
    # every question was generated as normal -- but nothing was ever cached).
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    if not _ready:
        with _init_lock:
            if not _ready:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("""CREATE TABLE IF NOT EXISTS answers (
                    key TEXT PRIMARY KEY, text TEXT NOT NULL, reasoned INTEGER,
                    gen_ms INTEGER, created REAL, last_hit REAL, hits INTEGER DEFAULT 0)""")
                conn.commit()
                _ready = True
    return conn


def get(k: str) -> Entry | None:
    """The cached answer for this key, or None. Never raises."""
    if not ENABLED:
        return None
    try:
        with closing(_connect()) as conn:
            row = conn.execute(
                "SELECT text, reasoned, gen_ms, hits, created FROM answers WHERE key=?",
                (k,)).fetchone()
            if not row:
                return None
            if time.time() - row[4] > MAX_AGE_DAYS * 86400:
                conn.execute("DELETE FROM answers WHERE key=?", (k,))
                conn.commit()
                return None
            conn.execute("UPDATE answers SET hits=hits+1, last_hit=? WHERE key=?",
                         (time.time(), k))
            conn.commit()
            return Entry(text=row[0], reasoned=bool(row[1]), gen_ms=row[2] or 0,
                         hits=row[3] + 1)
    except sqlite3.Error as exc:
        # A broken cache is a slower service, not a broken one.
        log.warning("answer cache unavailable, generating instead: %s", exc)
        return None


def put(k: str, text: str, reasoned: bool, gen_ms: int) -> None:
    """Store an answer that passed every check. Never raises."""
    if not ENABLED or not text:
        return
    try:
        now = time.time()
        with closing(_connect()) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO answers (key, text, reasoned, gen_ms, created, last_hit, hits) "
                "VALUES (?, ?, ?, ?, ?, ?, 0)", (k, text, int(reasoned), int(gen_ms), now, now))
            count = conn.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
            if count > MAX_ENTRIES:
                conn.execute(
                    "DELETE FROM answers WHERE key IN (SELECT key FROM answers "
                    "ORDER BY last_hit ASC LIMIT ?)", (count - MAX_ENTRIES,))
            conn.commit()
    except sqlite3.Error as exc:
        log.warning("answer cache write failed: %s", exc)


def stats() -> dict:
    try:
        with closing(_connect()) as conn:
            n, hits, saved = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(hits),0), COALESCE(SUM(hits*gen_ms),0) FROM answers"
            ).fetchone()
        return {"entries": n, "hits": hits, "gpu_seconds_saved": round(saved / 1000)}
    except sqlite3.Error:
        return {"entries": 0, "hits": 0, "gpu_seconds_saved": 0}


def clear() -> int:
    try:
        with closing(_connect()) as conn:
            n = conn.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
            conn.execute("DELETE FROM answers")
            conn.commit()
            return n
    except sqlite3.Error:
        return 0


# --- one generation per question in flight -------------------------------------
_locks: dict[str, list] = {}          # key -> [lock, waiters]
_locks_guard = threading.Lock()


@contextmanager
def generating(k: str):
    """Hold while producing the answer for `k`; identical requests wait here."""
    with _locks_guard:
        slot = _locks.setdefault(k, [threading.Lock(), 0])
        slot[1] += 1
    try:
        with slot[0]:
            yield
    finally:
        with _locks_guard:
            slot[1] -= 1
            if slot[1] == 0:
                _locks.pop(k, None)


__all__ = ["ENABLED", "Entry", "clear", "generating", "get", "key",
           "normalise", "put", "stats"]
