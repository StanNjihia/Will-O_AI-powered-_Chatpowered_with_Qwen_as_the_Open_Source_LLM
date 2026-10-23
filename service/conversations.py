"""An anonymous log of conversations, for reviewing how Will-O answered.

The newsroom's decision (2026-10-22): keep the conversation text and Will-O's
replies so answers can be checked -- above all that personal medical
questions were declined and answered properly -- and use it for nothing
else: never republished, never tied to a reader. Until then Will-O kept no
transcripts at all.

What makes it anonymous, and why each rule is here:

    no IP address, no session id, no cookie      nothing links a conversation
                                                 to a reader or their visits
    conversation id = hash(per-process secret,   groups one conversation's
                      session id)                turns; the secret is new at
                                                 every restart, so ids cannot
                                                 be matched across restarts
    redacted before writing                      phone numbers, emails, long
                                                 numbers (ID, NHIF, passport),
                                                 "my name is ..." -- readers
                                                 type personal details
                                                 themselves
    crisis messages: never the text              the reply is fixed copy, so
                                                 there is nothing to assess,
                                                 and nothing is more sensitive
    deleted after RETENTION_DAYS                 conversation_retention_days
    minute-level timestamps only                 enough to read a conversation
                                                 in order, no finer

Off with WILLO_CONVERSATION_LOG=0. One JSON line per turn, one file per day
in logs/conversations/.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
import threading
import time
from datetime import date, timedelta
from pathlib import Path

from service.config import settings
from willo import telemetry

log = logging.getLogger(__name__)

LOG_DIR = telemetry.LOG_DIR / "conversations"
_SECRET = secrets.token_bytes(16)          # new every start: ids never span restarts
_lock = threading.Lock()

_REDACT = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"(?:\+?254|0)\s?[17]\d{2}\s?\d{3}\s?\d{3}"), "[phone]"),
    (re.compile(r"\b\d{6,}\b"), "[number]"),
    (re.compile(r"(?i)\b(my name is|i am called|call me|naitwa|jina langu ni)\s+"
                r"[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+){0,2}"), r"\1 [name]"),
]
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]+")


def redact(text: str, limit: int = 2000) -> str:
    text = text or ""
    for pattern, replacement in _REDACT:
        text = pattern.sub(replacement, text)
    return _CONTROL.sub(" ", text)[:limit]


def conversation_id(session_id: str) -> str:
    return hashlib.sha256(_SECRET + (session_id or "").encode()).hexdigest()[:12]


def record(session_id: str, turn: int | None, question: str, result, quick: bool,
           page_url: str | None) -> None:
    """One turn. Never raises: a logging failure must not cost an answer."""
    if not settings.conversation_log:
        return
    try:
        crisis = getattr(result, "kind", "") == "crisis"
        row = {
            "conv": conversation_id(session_id),
            "turn": turn,
            "ts": time.strftime("%Y-%m-%dT%H:%M"),
            "question": "[crisis message, not stored]" if crisis else redact(question),
            "answer": "[fixed crisis reply]" if crisis else redact(getattr(result, "text", "")),
            "kind": getattr(result, "kind", ""),
            "intent": getattr(result, "intent", None),
            "cited": list(getattr(result, "citations", []) or [])[:5],
            "violations": [v.split(" -- ")[0][:120] for v in (getattr(result, "violations", []) or [])[:3]],
            "quick": bool(quick),
            "page": (page_url or "")[:300] if (page_url or "").startswith("https://willowhealthmedia.org") else "",
        }
        with _lock:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with (LOG_DIR / f"{date.today().isoformat()}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as exc:                       # noqa: BLE001
        log.warning("conversation log skipped: %s", exc)


def purge(today: date | None = None) -> int:
    """Delete days older than the retention period. Returns files removed."""
    if not LOG_DIR.exists():
        return 0
    cutoff = (today or date.today()) - timedelta(days=settings.conversation_retention_days)
    removed = 0
    for path in LOG_DIR.glob("*.jsonl"):
        try:
            if date.fromisoformat(path.stem) < cutoff:
                path.unlink()
                removed += 1
        except (ValueError, OSError):
            continue
    if removed:
        log.info("conversation log: deleted %d day(s) past %d-day retention",
                 removed, settings.conversation_retention_days)
    return removed


__all__ = ["conversation_id", "purge", "record", "redact"]
