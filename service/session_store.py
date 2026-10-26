"""A conversation's memory, kept on disk so a restart does not erase it.

Sessions live in the API's memory. Restarted at 11:51 on 2026-10-26, every
open conversation lost its context and the widget quietly began a new one:
"Summarise the article", about the piece Will-O had just shown, came back
"Which piece do you mean?". So after each answer the few things a follow-up
needs are written here, and a restarted server picks the conversation up
when the reader's widget comes back with its session id.

What is kept, and only this: the last question (resolved), the headlines and
links just shown, the last topic, the turn count and which witty lines were
used. Named by the session's random id: no IP address, nothing about the
reader. Gone after settings.session_idle_seconds (two hours), the same life
an in-memory session has. A crisis turn is never written.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from willo import telemetry

DIR = telemetry.LOG_DIR / "sessions"
_ID = re.compile(r"^[0-9a-f]{32}$")
FIELDS = ("last_question", "last_titles", "last_urls", "last_topic", "last_led_with",
          "turns", "dodges_used")


def _path(session_id: str) -> Path | None:
    # Only server-issued ids (uuid4 hex) name a file: nothing a client sends
    # can reach outside this folder.
    return DIR / f"{session_id}.json" if _ID.match(session_id or "") else None


def save(session_id: str, session) -> None:
    path = _path(session_id)
    if path is None:
        return
    DIR.mkdir(parents=True, exist_ok=True)
    data = {f: getattr(session, f, None) for f in FIELDS}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load(session_id: str, max_age: float) -> dict | None:
    """The saved memory of a conversation idle less than max_age seconds."""
    path = _path(session_id)
    if path is None or not path.exists():
        return None
    if time.time() - path.stat().st_mtime > max_age:
        path.unlink(missing_ok=True)
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def restore(session, data: dict) -> None:
    for f in FIELDS:
        if data.get(f) is not None:
            setattr(session, f, data[f])


def purge(max_age: float) -> int:
    """Delete every saved conversation idle longer than max_age seconds."""
    if not DIR.exists():
        return 0
    gone = 0
    now = time.time()
    for path in DIR.glob("*.json"):
        if now - path.stat().st_mtime > max_age:
            path.unlink(missing_ok=True)
            gone += 1
    return gone


__all__ = ["load", "purge", "restore", "save"]
