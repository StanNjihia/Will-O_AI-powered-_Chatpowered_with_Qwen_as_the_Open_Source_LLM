"""Live births tracker status for the Will-O operations dashboard.

The births tracker (Data_Analysis_Projects/Births_Tracker) is kept fresh by an hourly watcher.
This module reads the three files that watcher leaves behind and says whether it is healthy.
Like the rest of the operations dashboard it only reads, and changes nothing.

    births_live.json   the feed; its "generated" time is the last successful update
    watch_state.json   failed runs in a row, since when, and the last error
    watch.log          one line per run

It also catches the case the watcher cannot report itself: if the watcher has stopped running
altogether, nothing records a failure, but the feed grows old, and its age shows it.

The folder is taken from the BIRTHS_DIR environment variable when set.

When the watcher runs on a server it sends a heartbeat to the Willow EWENE Feed plugin after
every run, and this module reads it back instead of the folder. To switch that on, give the
health address in one of two ways:

    the BIRTHS_STATUS_URL environment variable, or
    config/ewene_monitor.json holding
        {"births_status_url": "https://SITE/wp-json/willow-ewene/v1/health?project=births"}

or, when the watcher runs on the web server and copies its files into a public folder, the
status file it writes beside the page:

        {"births_status_url": "https://SITE/data-centre/Births_Tracker/status.json"}

It is an API address, not a page, so it adds nothing to visitor counts, and it is asked at most
once every five minutes.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from ewene_panel import (MONITOR, STALE_DOWN, STALE_WARN, UNREACHABLE_WARN, _ask, _json, _minutes, age_words,
                         new_cache, report_clock)

BIRTHS = Path(os.environ.get("BIRTHS_DIR", r"C:\Users\Stanley\Desktop\Data_Analysis_Projects\Births_Tracker"))
_CACHE = new_cache()   # the last answer from the website, kept between page refreshes
MON = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
       "October", "November", "December"]


# Writes "2026-10" as "October 2026".
def month_words(ym: str | None) -> str:
    try:
        return f"{MON[int(ym[5:7]) - 1]} {ym[:4]}"
    except (TypeError, ValueError, IndexError):
        return "n/a"


# Returns the website health address when one is set, or an empty string to read this PC.
def status_url() -> str:
    return (os.environ.get("BIRTHS_STATUS_URL") or str(_json(MONITOR).get("births_status_url") or "")).strip()


# Decides the state from the failure counts and the ages. beat_age is None when reading this PC.
def _decide(out: dict) -> None:
    build, push, tk = out["build"], out["push"], out["tk"]
    age, band_age, beat_age, remote = out["age"], out["band_age"], out.get("beat_age"), out["remote"]
    fails, why = int(build.get("fails") or 0), build.get("why") or ""
    pfails = int(push.get("fails") or 0)
    if age is None and beat_age is None:
        out["state"] = "unknown"
        out["headline"] = ("Nothing from the births tracker has reached the website yet" if remote
                           else "The births tracker feed has not been written yet")
    elif remote and beat_age is not None and beat_age >= STALE_DOWN:
        out["state"] = "down"
        out["headline"] = f"Live births tracker server has gone quiet: no word for {age_words(beat_age)}"
        out["detail"] = ("The watcher on the server has stopped, or it can no longer reach the website. "
                         f"The feed readers see is {age_words(age)} old.")
    elif fails >= 3:
        out["state"] = "down"
        out["headline"] = f"Live births tracker has stopped updating: {fails} failed runs in a row"
        out["detail"] = f"Last good update {age_words(age)} ago. Last error: {why}"
    elif age is None or age >= STALE_DOWN:
        out["state"] = "down"
        if remote:
            out["headline"] = f"The births feed on the website is {age_words(age)} old"
            out["detail"] = ("The watcher is reporting in, but the feed on the site is not being replaced."
                             + (f" Last upload error: {push.get('why')}" if push.get("why") else ""))
        else:
            out["headline"] = f"Live births tracker watcher has stopped: no update for {age_words(age)}"
            out["detail"] = ("No failed run was recorded, so the hourly schedule is not running at all. "
                             "Check the scheduled task \"Births Tracker Watcher\".")
    elif fails >= 1 or age >= STALE_WARN or (beat_age is not None and beat_age >= STALE_WARN):
        out["state"] = "degraded"
        if fails:
            out["headline"] = f"Live births tracker missed {fails} run{'s' if fails != 1 else ''}"
            out["detail"] = f"Last error: {why}"
        elif age >= STALE_WARN:
            out["headline"] = f"Live births tracker feed is {age_words(age)} old"
            out["detail"] = "One hourly run looks to have been missed."
        else:
            out["headline"] = f"No word from the births tracker server for {age_words(beat_age)}"
            out["detail"] = "One hourly report looks to have been missed."
    elif not tk or tk.get("today") is None:
        # the page still works, but the red band has hidden itself
        out["state"] = "degraded"
        out["headline"] = "Live births tracker: the red live band has no figures"
        out["detail"] = "The monthly figures are fine. EWENE's tracker summary did not come through on the last run."
    elif band_age is None or band_age >= STALE_DOWN:
        # the watcher carries on when only the live count fails, so this is where that shows
        out["state"] = "degraded"
        out["headline"] = f"Live births tracker: the red band's figures are {age_words(band_age)} old"
        out["detail"] = "The monthly figures are updating. EWENE's tracker summary has not come through for several runs."
    else:
        out["state"], out["headline"] = "up", "Live births tracker is updating"

    if pfails >= 3 and out["state"] != "down":
        out["state"] = "degraded"
        out["headline"] = f"Births tracker website upload is failing: {pfails} in a row"
        out["detail"] = f"The dashboard itself is building fine. Last error: {push.get('why', '')}"


# Reads the watcher's heartbeat and the feed's summary from the website.
def _remote(url: str) -> dict:
    host = urlparse(url).hostname or url
    out = {"found": True, "state": "unknown", "headline": "", "detail": "", "remote": True, "source": host,
           "age": None, "band_age": None, "beat_age": None, "log": [], "push_configured": True,
           "build": {}, "push": {}, "tk": {}}
    _ask(url, _CACHE)
    if _CACHE["error"]:
        # not being able to ask is not the same as the tracker being down, and must not be shown as that
        mins = (time.time() - (_CACHE["failing_since"] or time.time())) / 60
        out["headline"] = f"Cannot reach the births tracker status page on {host}"
        out["detail"] = (f"Out of reach for {age_words(mins)} ({_CACHE['error']}). This PC may be offline, or the "
                         "website may be down. It does not by itself mean the births tracker has stopped.")
        if mins >= UNREACHABLE_WARN:
            out["state"] = "degraded"
        return out

    data = _CACHE["data"]
    beat = data.get("heartbeat") if isinstance(data.get("heartbeat"), dict) else {}
    feed = data.get("feed") if isinstance(data.get("feed"), dict) else {}
    tk = feed.get("tk") if isinstance(feed.get("tk"), dict) else {}
    now, waited = report_clock(data, _CACHE)

    def aged(when):
        mins = _minutes(now, when)
        return None if mins is None else mins + waited

    out.update(
        age=aged(feed.get("generated")), beat_age=aged(beat.get("received")), band_age=aged(tk.get("at")),
        generated=feed.get("generated"), tk=tk,
        build=beat.get("build") if isinstance(beat.get("build"), dict) else {},
        push=beat.get("push") if isinstance(beat.get("push"), dict) else {},
        months=feed.get("months") or 0, first=month_words(feed.get("first")), latest=month_words(feed.get("latest")),
        latest_births=feed.get("latest_births"), collecting=month_words(feed.get("collecting")),
        collecting_counties=None,
    )
    _decide(out)
    return out


# Gathers everything the panel shows and decides the overall state: from the website when a
# health address is set, otherwise from the folder on this PC.
def read() -> dict:
    url = status_url()
    if url:
        return _remote(url)
    out = {"found": BIRTHS.exists(), "state": "unknown", "headline": "", "detail": "", "remote": False,
           "source": str(BIRTHS), "age": None, "beat_age": None, "band_age": None, "build": {}, "push": {}, "tk": {},
           "push_configured": (BIRTHS / "wp_config.json").exists()}
    if not out["found"]:
        out["headline"] = f"The births tracker folder was not found at {BIRTHS}"
        return out

    feed = _json(BIRTHS / "births_live.json")
    state = _json(BIRTHS / "watch_state.json")
    build = state.get("build") if isinstance(state.get("build"), dict) else {}
    push = state.get("push") if isinstance(state.get("push"), dict) else {}
    now = datetime.now(timezone.utc)

    log_lines = []
    try:
        log_lines = (BIRTHS / "watch.log").read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
    except OSError:
        pass

    tk = feed.get("tk") if isinstance(feed.get("tk"), dict) else {}
    months = feed.get("months") if isinstance(feed.get("months"), list) else []
    births = (feed.get("nat") or {}).get("lb") or []
    collecting = feed.get("collecting") if isinstance(feed.get("collecting"), dict) else {}
    age = _minutes(now, feed.get("generated"))
    band_age = _minutes(now, tk.get("at"))
    out.update(
        age=age, generated=feed.get("generated"), build=build, push=push, log=log_lines, tk=tk, band_age=band_age,
        months=len(months), first=month_words(months[0]) if months else "n/a",
        latest=month_words(months[-1]) if months else "n/a", latest_births=births[-1] if births else None,
        collecting=month_words(collecting.get("month")) if collecting else "n/a",
        collecting_counties=collecting.get("counties"),
    )

    _decide(out)
    return out
