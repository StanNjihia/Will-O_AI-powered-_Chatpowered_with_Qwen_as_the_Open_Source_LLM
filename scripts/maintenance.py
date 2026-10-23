"""Planned work: tell the monitor not to raise alarms for it.

    python scripts/maintenance.py on "rebuilding the index"   # 30 minutes
    python scripts/maintenance.py on "model upgrade" --minutes 90
    python scripts/maintenance.py off
    python scripts/maintenance.py                             # status

While a window is open the monitor keeps probing and recording -- the history
stays complete -- but holds back down/degraded alerts and Windows
notifications. Why it exists: on 2026-10-13 every alert of the day came from
planned restarts and rebuilds, and an alarm that fires for planned work is one
people learn to dismiss, which is how a real outage gets dismissed too.

A window ALWAYS EXPIRES. A forgotten one must not silence a real outage for a
week, so it closes itself after --minutes (default 30). If a service is still
down when it closes, the monitor alerts straight away.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

FLAG = Path(__file__).resolve().parent.parent / "logs" / "maintenance.json"
DEFAULT_MINUTES = 30
MAX_MINUTES = 240          # four hours; longer work should be re-opened, deliberately


def status() -> dict | None:
    """The open window, or None. An expired window counts as closed."""
    try:
        window = json.loads(FLAG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if time.time() >= window.get("until", 0):
        return None
    return window


def open_window(reason: str, minutes: int = DEFAULT_MINUTES) -> dict:
    minutes = max(1, min(int(minutes), MAX_MINUTES))
    window = {"reason": reason or "planned work", "since": time.time(),
              "until": time.time() + minutes * 60}
    FLAG.parent.mkdir(parents=True, exist_ok=True)
    FLAG.write_text(json.dumps(window), encoding="utf-8")
    return window


def close_window() -> None:
    try:
        FLAG.unlink()
    except OSError:
        pass


@contextmanager
def window(reason: str, minutes: int = DEFAULT_MINUTES):
    """Hold a window open for a block of work; closed even if the work fails."""
    open_window(reason, minutes)
    try:
        yield
    finally:
        close_window()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", choices=["on", "off", "status"], default="status")
    ap.add_argument("reason", nargs="?", default="planned work")
    ap.add_argument("--minutes", type=int, default=DEFAULT_MINUTES)
    args = ap.parse_args()

    if args.action == "on":
        w = open_window(args.reason, args.minutes)
        print(f"Maintenance window open: {w['reason']} -- alerts held for "
              f"{round((w['until'] - w['since']) / 60)} min, then it closes itself.")
    elif args.action == "off":
        close_window()
        print("Maintenance window closed; alerts are live.")
    else:
        w = status()
        if w:
            print(f"Open: {w['reason']}, closes in {round((w['until'] - time.time()) / 60)} min.")
        else:
            print("No maintenance window open; alerts are live.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
