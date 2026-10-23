"""Save rejected and accepted drafts of the same answer, for preference tuning.

Every time the checks withhold a draft and the retry passes, Will-O has made
exactly what DPO (direct preference optimisation) trains on: one prompt, a
worse answer and a better one. Until 2026-10-22 both were thrown away.

    chosen     the retry that passed every check
    rejected   the draft that did not, with the checks' reasons

When the retry fails too, the rejected draft is saved alone ("chosen": null):
no pair yet, but it can be paired by hand with a corrected answer.

ON ONLY when WILLO_SAVE_DRAFT_PAIRS=1, which RUN-NEWSROOM-TEST.cmd sets. A
pair holds the question, so it is kept only where readers know their
questions are recorded -- the newsroom test -- and never in production by
default. One JSON line per pair in logs/draft_pairs.jsonl; the system prompt
is stored once per version, by hash, in logs/draft_pairs_system/.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

LOGS = Path(__file__).resolve().parent.parent / "logs"
PATH = LOGS / "draft_pairs.jsonl"
SYSTEMS = LOGS / "draft_pairs_system"
_lock = threading.Lock()


def enabled() -> bool:
    return os.environ.get("WILLO_SAVE_DRAFT_PAIRS") == "1"


def save(question: str, system: str, user_turn: str, rejected: str,
         violations: list[str], chosen: str | None) -> None:
    """Record one pair (or a lone rejected draft). Never raises."""
    if not enabled():
        return
    try:
        digest = hashlib.sha256(system.encode("utf-8")).hexdigest()[:12]
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "question": question,
               "system": digest, "prompt": user_turn, "rejected": rejected,
               "rejected_because": violations[:5], "chosen": chosen}
        with _lock:
            SYSTEMS.mkdir(parents=True, exist_ok=True)
            copy = SYSTEMS / f"{digest}.txt"
            if not copy.exists():
                copy.write_text(system, encoding="utf-8")
            with PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as exc:                     # noqa: BLE001 -- never cost a reader an answer
        log.warning("could not save draft pair: %s", exc)


__all__ = ["enabled", "save"]
