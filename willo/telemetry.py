"""One line per answered question, kept so the newsroom can read the week.

Will-O already logs to stdout. That is fine for watching a server and useless
for the question Stanley actually asked: is this getting better? Stdout on a
laptop is a window that closes, and /health's counters reset on restart, so
nothing survives to compare Monday against the Monday before.

This writes an append-only JSONL file per day under logs/. One line per
question, no reader text except where the existing policy already allows it.
scripts/report.py reads them back.

WHAT IS WORTH WATCHING, AND WHY

    not_covered rate + the questions behind it
        The most valuable output this system has, and it is editorial rather
        than technical. Every uncovered question is a reader who wanted
        something Willow has not published. A fortnight of them is a story
        list written by the audience.

    withheld rate
        Answers the output checks refused to send. This is the drift alarm.
        It should sit near zero; a week where it climbs means the model, the
        prompt or the corpus moved under us, and it is otherwise invisible
        because the reader still got a sane fallback.

    regenerated rate
        Answers that failed once and passed on the repair. A rising number
        here is the same warning one stage earlier.

    which articles get cited
        What the archive is actually being used for, which is a different
        question from what gets traffic on the site.

PRIVACY

The rules are not new; they are the ones already written at the top of
service/app.py, applied here so that a durable file cannot be laxer than the
stdout log it replaces:

  * a crisis or secure-tip question is NEVER written, in any form. Not the
    text, not a hash, not a length. Someone who typed "I want to kill myself"
    into a newsroom widget does not get a row in a file.
  * every other question is redacted before it is written, and only the
    not_covered ones are kept at all -- those are the set worth reading.
  * NO session identifier. Conversation depth is recorded as a turn number
    instead, which answers "do readers ask follow-ups?" without making it
    possible to reassemble one reader's sitting from the file. These are
    health questions; linking them is the part that matters.
  * files older than RETAIN_DAYS are deleted on the next write.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

# Long enough to see a month-over-month trend, short enough that a laptop full
# of reader questions is not sitting there indefinitely. Override with
# WILLO_TELEMETRY_DAYS.
RETAIN_DAYS = int(os.environ.get("WILLO_TELEMETRY_DAYS", "120"))

# Set WILLO_TELEMETRY=off to stop writing entirely. The service runs exactly
# as before; only the history is lost.
ENABLED = os.environ.get("WILLO_TELEMETRY", "on").strip().lower() != "off"

# Appends are small and infrequent (one per reader question), so a lock around
# the write is cheaper than any cleverer scheme, and FastAPI serves these
# endpoints from a threadpool where two can land at once.
_lock = threading.Lock()
_last_sweep: date | None = None


def _path(when: datetime) -> Path:
    return LOG_DIR / f"events-{when.date().isoformat()}.jsonl"


def _sweep(today: date) -> None:
    """Delete event files past the retention window. Once a day at most."""
    global _last_sweep
    if _last_sweep == today:
        return
    _last_sweep = today
    cutoff = today - timedelta(days=RETAIN_DAYS)
    for path in LOG_DIR.glob("events-*.jsonl"):
        try:
            stamp = date.fromisoformat(path.stem.removeprefix("events-"))
        except ValueError:
            continue                      # not ours; leave it alone
        if stamp < cutoff:
            try:
                path.unlink()
                log.info("telemetry: removed %s (past %d-day retention)",
                         path.name, RETAIN_DAYS)
            except OSError as exc:
                log.warning("telemetry: could not remove %s: %s", path.name, exc)


def record(event: dict) -> None:
    """Append one event. Never raises.

    Observability must not be able to take down the thing it observes: a full
    disk, a locked file or a read-only mount costs the history, not the
    reader's answer.
    """
    if not ENABLED:
        return
    try:
        now = datetime.now(timezone.utc)
        row = {"ts": now.isoformat(timespec="seconds"), **event}
        line = json.dumps(row, ensure_ascii=False)
        with _lock:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            _sweep(now.date())
            with open(_path(now), "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception as exc:                     # noqa: BLE001 - see docstring
        log.warning("telemetry write failed, continuing: %s", exc)


def read(days: int = 7) -> list[dict]:
    """Events from the last `days` days, oldest first.

    Skips unreadable lines rather than failing: a half-written final line
    after a crash should cost one row, not the whole report.
    """
    events: list[dict] = []
    today = datetime.now(timezone.utc).date()
    for offset in range(days - 1, -1, -1):
        path = LOG_DIR / f"events-{(today - timedelta(days=offset)).isoformat()}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    return events


__all__ = ["ENABLED", "LOG_DIR", "RETAIN_DAYS", "read", "record"]
