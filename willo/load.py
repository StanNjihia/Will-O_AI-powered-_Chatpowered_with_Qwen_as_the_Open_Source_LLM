"""How busy the model is, and what to shed when it is too busy.

Will-O answers on one GPU. Measured on 2026-10-14 (RTX 3060 Ti, 8GB, two
answers at a time): eight readers asking at once got four answers -- in 8 to
91 seconds -- and four "please try again in a minute" after waiting 20
seconds. A bigger card moves the line; it does not remove it. Past it, the
question is what a reader gets instead of an error.

THE LADDER

    normal      Everything, as designed.
    busy        Readers are queueing. Optional model work stops: suggestion
                labels keep their code-written wording (suggest.polish), so the
                GPU's time goes to answers.
    overloaded  The queue is longer than the GPU can clear in the wait a
                reader will tolerate. The reader gets a QUICK answer at once --
                Willow's reporting on their question, as headlines, dates and
                links, with no model involved -- instead of waiting to be
                refused. See answer.Session.quick().

Crisis messages bypass all of it (service/app.py): they never wait and never
get a quick answer, because their answer is fixed copy that needs no model.

The numbers that decide "busy" and "overloaded" are settings, so the server
the newsroom deploys on is tuned by measurement, not guesswork -- see
scripts/capacity_test.py and docs/RUNBOOK.md, "Traffic".
"""

from __future__ import annotations

import threading
from collections import deque

_lock = threading.Lock()
_capacity = 2          # answers the GPU works on at once (set by the API)
_in_progress = 0
_waiting = 0


def configure(capacity: int) -> None:
    global _capacity
    with _lock:
        _capacity = max(1, int(capacity))


def waiting_started() -> None:
    global _waiting
    with _lock:
        _waiting += 1


def waiting_ended() -> None:
    global _waiting
    with _lock:
        _waiting = max(0, _waiting - 1)


def answer_started() -> None:
    global _in_progress
    with _lock:
        _in_progress += 1


def answer_ended(seconds: float | None = None) -> None:
    global _in_progress
    with _lock:
        _in_progress = max(0, _in_progress - 1)
        if seconds is not None and seconds >= CACHE_HIT_SECONDS:
            _recent.append(seconds)


# How long recent MODEL answers held a slot. Cache hits are left out: one
# frees its slot in a fraction of a second, so when every slot is taken they
# are almost never what a queued reader is waiting behind. Counting them
# (the first version, 2026-10-21) let a spike of cached answers pull the
# average to a few seconds, and research readers then queued 20 s for a
# quick answer the predictor should have given at once.
_recent: deque = deque(maxlen=50)
MIN_SAMPLES = 5
CACHE_HIT_SECONDS = 2.0


def predicted_wait() -> float | None:
    """Seconds a reader arriving now would likely wait for a slot, or None
    until enough answers have been seen to say.

    Readers ahead in the queue, plus this one, cleared `capacity` at a time
    at the recent average answer time. Rough on purpose: it only has to
    tell "a slot is coming" from "no chance within the wait".
    """
    with _lock:
        if len(_recent) < MIN_SAMPLES or _in_progress < _capacity:
            return None if len(_recent) < MIN_SAMPLES else 0.0
        average = sum(_recent) / len(_recent)
        return (_waiting + 1) / _capacity * average


def shedding() -> bool:
    """Busy: every answer slot is taken and readers are queueing."""
    with _lock:
        return _in_progress >= _capacity and _waiting > 0


def overloaded(max_queue: int) -> bool:
    """More readers waiting than the GPU can clear in a tolerable wait."""
    with _lock:
        return _waiting >= max_queue


def snapshot() -> dict:
    with _lock:
        return {"capacity": _capacity, "in_progress": _in_progress, "waiting": _waiting}


__all__ = ["answer_ended", "answer_started", "configure", "overloaded", "predicted_wait",
           "shedding", "snapshot", "waiting_ended", "waiting_started"]
