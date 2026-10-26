"""A conversation's memory, carried by the reader's widget, so a restart
does not erase it.

Sessions live in the API's memory. Restarted at 11:51 on 2026-10-26, every
open conversation lost its context and the widget quietly began a new one:
"Summarise the article", about the piece Will-O had just shown, came back
"Which piece do you mean?".

The first fix saved that memory to files on the machine. Will-O is going on
a server, where files are the wrong place: every visitor (and every bot)
would leave one on the server's disk, the memory would be tied to that one
machine and process, and readers' questions would sit on the server for two
hours beyond the anonymous log. So the memory now travels with the
conversation instead:

    each answer carries `memory`: the few things a follow-up needs, signed
    the widget keeps it in the reader's tab (sessionStorage, gone when the
        tab closes) and sends it back with the next question
    a server that does not know the session restores it from that, after
        checking the signature, the session id and the age

What is in it, and only this: the last question (resolved), the headlines
and links just shown, the last topic, the turn count and which witty lines
were used. Nothing is written to the server's disk. A crisis turn gets no
memory and the widget drops what it held. The signature stops a page script
or a crafted request from planting headlines or links Will-O never showed;
it is keyed by WILLO_MEMORY_SECRET, or a random key made once in logs/.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time

from willo import telemetry

log = logging.getLogger(__name__)

FIELDS = ("last_question", "last_titles", "last_urls", "last_topic", "last_led_with",
          "turns", "dodges_used")
MAX_CHARS = 8000          # the request field's limit; a real memory is ~1 KB
_KEY_FILE = telemetry.LOG_DIR / "memory-secret"


def _load_key() -> bytes:
    """The signing key: the environment's, else one made once and kept, so
    memories signed before a restart still open after it."""
    env = os.environ.get("WILLO_MEMORY_SECRET", "").strip()
    if env:
        return env.encode("utf-8")
    try:
        if _KEY_FILE.exists():
            return _KEY_FILE.read_text(encoding="utf-8").strip().encode("utf-8")
        _KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_hex(32)
        _KEY_FILE.write_text(key, encoding="utf-8")
        return key.encode("utf-8")
    except OSError as exc:
        # Still works, until the next restart.
        log.warning("memory key not kept (%s): conversations will not survive a restart", exc)
        return secrets.token_hex(32).encode("utf-8")


_KEY = _load_key()


def _sign(body: str) -> str:
    return hmac.new(_KEY, body.encode("ascii"), hashlib.sha256).hexdigest()


def seal(session_id: str, session) -> str:
    """The memory to hand the widget with this answer."""
    data = {f: getattr(session, f, None) for f in FIELDS}
    if isinstance(data.get("last_question"), str):
        data["last_question"] = data["last_question"][:500]
    payload = {"s": session_id, "t": int(time.time()), "m": data}
    body = base64.urlsafe_b64encode(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).decode("ascii").rstrip("=")
    token = f"{body}.{_sign(body)}"
    return token if len(token) <= MAX_CHARS else ""


def unseal(token: str | None, session_id: str, max_age: float) -> dict | None:
    """The memory, if Will-O signed it, for this session, less than max_age
    seconds ago. None otherwise."""
    if not token or len(token) > MAX_CHARS or "." not in token:
        return None
    body, sig = token.rsplit(".", 1)
    try:
        if not hmac.compare_digest(sig, _sign(body)):
            return None
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except (ValueError, UnicodeError):
        return None
    if payload.get("s") != session_id or time.time() - payload.get("t", 0) > max_age:
        return None
    return payload.get("m") if isinstance(payload.get("m"), dict) else None


def restore(session, data: dict) -> None:
    for f in FIELDS:
        if data.get(f) is not None:
            setattr(session, f, data[f])


__all__ = ["restore", "seal", "unseal"]
