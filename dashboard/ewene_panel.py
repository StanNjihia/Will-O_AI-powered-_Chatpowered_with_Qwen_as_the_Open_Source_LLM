"""EWENE watcher status for the Will-O operations dashboard.

The EWENE live dashboard (Data_Analysis_Projects/EWENE) is kept fresh by an hourly watcher.
This module says whether that watcher is healthy. Like the rest of the operations dashboard it
only reads, and changes nothing. It can look in one of two places.

1. This PC (the default). It reads the three files the watcher leaves in the EWENE folder:

    ewene_live.json    the feed; its "generated" time is the last successful update
    watch_state.json   failed runs in a row, per kind ("build" and "push")
    watch.log          one line per run

   The folder is taken from the EWENE_DIR environment variable when set.

2. The website, for when the watcher runs on a server. After every run the watcher sends a
   heartbeat to the Willow EWENE Feed plugin, and this module reads it back from the plugin's
   health address. To switch this on, give the address in one of two ways:

    the EWENE_STATUS_URL environment variable, or
    config/ewene_monitor.json holding  {"status_url": "https://SITE/wp-json/willow-ewene/v1/health"}

   When the watcher runs on the web server itself and copies its files into a public folder
   (scripts/publish_local.py), the address is the status file it writes beside the page instead:
    {"status_url": "https://SITE/data-centre/EWENE/status.json"}

   The health address is an API, not a page, so checking it adds nothing to the site's visitor
   counts. It is asked at most once every five minutes.

Both ways also catch the case the watcher cannot report itself: if it has stopped running
altogether, nothing records a failure, but the feed and the heartbeat grow old, and their age
shows it.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

EWENE = Path(os.environ.get("EWENE_DIR", r"C:\Users\Stanley\Desktop\Data_Analysis_Projects\EWENE"))
MONITOR = Path(__file__).resolve().parent.parent / "config" / "ewene_monitor.json"
PAGE = "EWENE_Maternal_and_Newborn_Death_Surveillance_Dashboard.html"
STALE_WARN = 90     # minutes without a fresh feed before "degraded" (one missed hourly run)
STALE_DOWN = 180    # minutes before "down" (three missed runs, the watcher's own alert rule)
ASK_EVERY = 300     # seconds between requests to the website
RETRY_AFTER = 60    # seconds before asking again after a request that failed
UNREACHABLE_WARN = 30   # minutes the website may be out of reach before the banner mentions it
AGENT = "Will-O operations monitor"   # names these requests in the site's logs, so they can be filtered

# what the last request to the website returned, kept between page refreshes
_CACHE = {"asked": 0.0, "data": None, "error": "", "failing_since": None}
_CACHE_EWENE = _CACHE   # the same record under a plainer name, for the shared reader below


# Reads a JSON file, returning an empty dict when it is missing or half-written.
def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


# Turns a number of minutes into plain words: "12 min", "3 h 05 min", "2 days".
def age_words(minutes: float | None) -> str:
    if minutes is None:
        return "never"
    minutes = max(0, minutes)
    if minutes < 60:
        return f"{int(minutes)} min"
    if minutes < 48 * 60:
        return f"{int(minutes // 60)} h {int(minutes % 60):02d} min"
    return f"{int(minutes // 1440)} days"


# Returns the website health address when one is set, or an empty string to read this PC.
def status_url() -> str:
    return (os.environ.get("EWENE_STATUS_URL") or str(_json(MONITOR).get("status_url") or "")).strip()


# Works out how many minutes lie between two ISO times, or None when either is missing or unreadable.
def _minutes(later: datetime, earlier: str | None) -> float | None:
    try:
        then = datetime.fromisoformat(str(earlier))
        if then.tzinfo is None:
            then = then.replace(tzinfo=timezone.utc)
        return (later - then).total_seconds() / 60
    except (TypeError, ValueError):
        return None


# Decides the state from the failure counts and the ages. beat_age is None when reading this PC.
def _decide(out: dict, remote: bool) -> None:
    build, push, age, beat_age = out["build"], out["push"], out["age"], out.get("beat_age")
    fails, why = int(build.get("fails") or 0), build.get("why") or ""
    pfails = int(push.get("fails") or 0)

    if age is None and beat_age is None:
        out["state"] = "unknown"
        out["headline"] = ("Nothing has reached the website yet" if remote
                           else "The EWENE feed has not been written yet")
    elif remote and beat_age is not None and beat_age >= STALE_DOWN:
        out["state"] = "down"
        out["headline"] = f"EWENE server has gone quiet: no word for {age_words(beat_age)}"
        out["detail"] = ("The watcher on the server has stopped, or it can no longer reach the website. "
                         f"The feed readers see is {age_words(age)} old.")
    elif fails >= 3:
        out["state"] = "down"
        out["headline"] = f"EWENE dashboard has stopped updating: {fails} failed runs in a row"
        out["detail"] = f"Last good update {age_words(age)} ago. Last error: {why}"
    elif age is None or age >= STALE_DOWN:
        out["state"] = "down"
        if remote:
            out["headline"] = f"The feed on the website is {age_words(age)} old"
            out["detail"] = ("The watcher is reporting in, but the feed on the site is not being replaced."
                             + (f" Last upload error: {push.get('why')}" if push.get("why") else ""))
        else:
            out["headline"] = f"EWENE watcher has stopped: no update for {age_words(age)}"
            out["detail"] = ("No failed run was recorded, so the hourly task is not running at all. "
                             "Check the Windows task \"EWENE Dashboard Watcher\".")
    elif fails >= 1 or age >= STALE_WARN or (beat_age is not None and beat_age >= STALE_WARN):
        out["state"] = "degraded"
        if fails:
            out["headline"] = f"EWENE watcher missed {fails} run{'s' if fails != 1 else ''}"
            out["detail"] = f"Last error: {why}"
        elif age >= STALE_WARN:
            out["headline"] = f"EWENE feed is {age_words(age)} old"
            out["detail"] = "One hourly run looks to have been missed."
        else:
            out["headline"] = f"No word from the EWENE server for {age_words(beat_age)}"
            out["detail"] = "One hourly report looks to have been missed."
    else:
        out["state"], out["headline"] = "up", "EWENE dashboard is updating"

    if pfails >= 3 and out["state"] != "down":
        out["state"] = "degraded"
        out["headline"] = f"EWENE website upload is failing: {pfails} in a row"
        out["detail"] = f"The dashboard itself is building fine. Last error: {push.get('why', '')}"


# Reads the watcher's files from the EWENE folder on this PC.
def _local() -> dict:
    out = {"found": EWENE.exists(), "state": "unknown", "headline": "", "detail": "",
           "remote": False, "source": str(EWENE), "age": None, "beat_age": None}
    if not out["found"]:
        out["headline"] = f"The EWENE folder was not found at {EWENE}"
        return out

    feed = _json(EWENE / "ewene_live.json")
    state = _json(EWENE / "watch_state.json")
    build = state.get("build") if isinstance(state.get("build"), dict) else {}
    push = state.get("push") if isinstance(state.get("push"), dict) else {}

    log_lines = []
    try:
        log_lines = (EWENE / "watch.log").read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
    except OSError:
        pass

    today = feed.get("today") if isinstance(feed.get("today"), dict) else {}
    kinds = feed.get("kinds") if isinstance(feed.get("kinds"), dict) else {}
    out.update(
        age=_minutes(datetime.now(timezone.utc), feed.get("generated")),
        generated=feed.get("generated"), build=build, push=push, log=log_lines,
        today=today.get("kinds", {}), today_date=today.get("date"), today_fac=len(today.get("fac", [])),
        totals={k: v.get("rows", {}).get("KE", {}).get("t") for k, v in kinds.items()},
        push_configured=(EWENE / "wp_config.json").exists(),
        page=(EWENE / PAGE).exists(),
    )
    _decide(out, remote=False)
    return out


# Starts an empty record of the last answer from one health address.
def new_cache() -> dict:
    return {"asked": 0.0, "data": None, "error": "", "failing_since": None}


# Asks the website for a health report, at most once every ASK_EVERY seconds. Each dashboard
# that is watched keeps its own record of the last answer, passed in as cache.
def _ask(url: str, cache: dict | None = None) -> None:
    _CACHE = _CACHE_EWENE if cache is None else cache
    wait = RETRY_AFTER if _CACHE["error"] else ASK_EVERY
    if time.time() - _CACHE["asked"] < wait and (_CACHE["data"] is not None or _CACHE["error"]):
        return
    _CACHE["asked"] = time.time()
    try:
        u = urlparse(url)
        if u.scheme != "https" and u.hostname not in ("localhost", "127.0.0.1"):
            raise ValueError("the status address must start with https://")
        # a status file is a plain file, so add the time to the address to get past any cache
        ask = url + ("&" if "?" in url else "?") + f"t={int(time.time())}" if u.path.endswith(".json") else url
        req = urllib.request.Request(ask, headers={"User-Agent": AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read(200_000).decode("utf-8"))
        if not isinstance(data, dict) or "now" not in data:
            raise ValueError("the address did not return a health report")
        _CACHE.update(data=data, error="", failing_since=None)
    except Exception as err:  # offline, wrong address, site down: all reported the same way
        reason = getattr(err, "reason", None) or err
        _CACHE["error"] = f"{type(err).__name__}: {reason}"[:160]
        _CACHE["failing_since"] = _CACHE["failing_since"] or time.time()


# Says what time a health report describes, and how long it has sat in the cache since.
# The plugin answers on request, so its "now" is the moment of the answer and the report ages
# from when it was fetched. A status file ("static") was written at "now" and has been ageing
# ever since, so it is measured against this PC's own clock.
def report_clock(data: dict, cache: dict) -> tuple[datetime, float]:
    if data.get("static"):
        return datetime.now(timezone.utc), 0.0
    try:
        now = datetime.fromisoformat(str(data["now"]))
    except ValueError:
        now = datetime.now(timezone.utc)
    return now, (time.time() - cache["asked"]) / 60


# Reads the watcher's heartbeat and the feed's age from the website.
def _remote(url: str) -> dict:
    host = urlparse(url).hostname or url
    out = {"found": True, "state": "unknown", "headline": "", "detail": "", "remote": True,
           "source": host, "age": None, "beat_age": None, "log": [], "push_configured": True, "page": True}
    _ask(url)

    if _CACHE["error"]:
        # not being able to ask is not the same as EWENE being down, and must not be shown as that
        mins = (time.time() - (_CACHE["failing_since"] or time.time())) / 60
        out["unreachable"] = True
        out["headline"] = f"Cannot reach the EWENE status page on {host}"
        out["detail"] = (f"Out of reach for {age_words(mins)} ({_CACHE['error']}). This PC may be offline, or the "
                         "website may be down. It does not by itself mean the EWENE dashboard has stopped.")
        if mins >= UNREACHABLE_WARN:
            out["state"] = "degraded"
        return out

    data = _CACHE["data"]
    beat = data.get("heartbeat") if isinstance(data.get("heartbeat"), dict) else {}
    feed = data.get("feed") if isinstance(data.get("feed"), dict) else {}
    today = feed.get("today") if isinstance(feed.get("today"), dict) else {}
    now, waited = report_clock(data, _CACHE)

    age, beat_age = _minutes(now, feed.get("generated")), _minutes(now, beat.get("received"))
    out.update(
        age=None if age is None else age + waited,
        beat_age=None if beat_age is None else beat_age + waited,
        generated=feed.get("generated"),
        build=beat.get("build") if isinstance(beat.get("build"), dict) else {},
        push=beat.get("push") if isinstance(beat.get("push"), dict) else {},
        today=today.get("kinds") if isinstance(today.get("kinds"), dict) else {},
        today_date=today.get("date"), today_fac=today.get("fac") or 0,
        totals=feed.get("totals") if isinstance(feed.get("totals"), dict) else {},
    )
    _decide(out, remote=True)
    return out


# Gathers everything the panel shows and decides the overall state.
def read() -> dict:
    url = status_url()
    return _remote(url) if url else _local()
