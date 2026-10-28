"""Watch the website, and update Will-O when something new is published.

    python scripts/watch.py            # check once an hour, until stopped
    python scripts/watch.py --once     # one check, printed; for testing

The overnight update meant a story published at 09:00 was invisible to
Will-O until 01:00 the next day -- and on 2026-10-14 the overnight run did not
happen at all (the PC was logged out), so nothing reached Will-O for a day.
This polls instead, cheaply, and runs the ordinary update the moment there is
something to update.

WHAT IT WATCHES, ONCE AN HOUR

    articles    WordPress: the Spotlight, i.e. the newest SPOTLIGHT_SIZE
                published posts, by id and last-modified time. One request,
                a few hundred bytes of JSON, no page, image or script: a new
                piece, or an edit to one of the newest, is a change.
    videos      The YouTube channel's newest uploads (the RSS feed returns
                404, see ingest/youtube_ingest.py). One request.
    dashboards  The newest file in the Dashboards folders on this PC. That
                is only HALF of a dashboard: each one is also uploaded to
                the site's Data Centre (/data-centre/<file>.html) and
                embedded in a Data Centre post, an ordinary post in that
                category, and Will-O cites the post. The post is caught by
                the Spotlight check above when it is published (it is then
                among the newest three); this check catches the local copy
                Will-O reads the dashboard's content from. Both are needed:
                a file here with no post yet is held back as uncitable, and
                a post whose file was never copied here has nothing for
                Will-O to read until it is.

Hourly and Spotlight-only since 2026-10-21, the newsroom's call: Will-O
should look at the site the way a quiet reader does, not like a crawler.
It was every 5 minutes over every post AND page (24 requests an hour).
None of this ever reached the site's visitor figures -- Google Analytics
and Jetpack count page views that run JavaScript, and these are bare API
calls -- but it showed in the server's access log all day. Edits to OLDER
pieces and to pages are now picked up by the nightly update (Task
Scheduler, 01:00 and 05:00) instead, which re-reads the last few days in
full. Requests identify themselves honestly (User-Agent below).

WHEN SOMETHING CHANGES

It waits SETTLE seconds first. Editors publish and then fix a typo or swap
the image a minute later; updating on the first save would mean a second
rebuild straight after. Then it runs scripts/update.py -- the same update a
person would run, with the same maintenance window, the same lock (so it
never overlaps the nightly task) and the same atomic index swap (so readers
are answered from the old index until the new one is complete). A failed
update leaves the "last seen" markers unchanged, so the next round retries.

Why polling and not a WordPress webhook: a webhook needs the API reachable
from the internet, and Will-O runs on localhost. Once it is deployed,
WordPress can call it on publish instead; this script then becomes the
safety net. See docs/RUNBOOK.md, "Automatic updates".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ingest"))

from wp_ingest import API, api_json          # noqa: E402
from youtube_ingest import fetch_channel_page  # noqa: E402
from dashboard_ingest import SOURCE, collect_files, site_marker  # noqa: E402

LOGS = ROOT / "logs"
STATE = LOGS / "watch-state.json"
LOG = LOGS / "watch.jsonl"

INTERVAL = int(os.environ.get("WILLO_WATCH_INTERVAL", "3600"))
SETTLE = int(os.environ.get("WILLO_WATCH_SETTLE", "120"))
VIDEO_EVERY = 1            # rounds; at the default interval, once an hour
UPDATE_DAYS = 3            # incremental window handed to update.py
SPOTLIGHT_SIZE = 3         # the homepage Spotlight strip shows the newest three

_HTTP = requests.Session()
_HTTP.headers["User-Agent"] = ("Will-O change watcher (Willow Health Media; "
                               "hourly; +https://willowhealthmedia.org)")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def articles_marker() -> str:
    """The Spotlight: the newest published posts, as id@modified each."""
    r = _HTTP.get(f"{API}/posts", timeout=30, params={
        "per_page": SPOTLIGHT_SIZE, "orderby": "date", "order": "desc",
        "_fields": "id,modified_gmt", "status": "publish"})
    r.raise_for_status()
    return "|".join(f"posts:{row['id']}@{row['modified_gmt']}" for row in api_json(r))


def videos_marker() -> str:
    return ",".join(fetch_channel_page()[:5])


def dashboards_marker() -> str:
    # The same files the ingest reads, subfolders included. Globbing each
    # folder's top level missed every scrolly kept in a project folder
    # (El-Nino\index.html, Fluorosis\...): an edit there never triggered an
    # update (2026-10-28).
    #
    # And the website's copies, where Will-O reads them (WILLO_DASHBOARDS
    # site or both; a server has no folders at all). A re-uploaded dashboard
    # changes its ETag or size; a HEAD per file finds that without
    # downloading it.
    newest = 0.0
    if SOURCE in ("local", "both"):
        for f in collect_files():
            newest = max(newest, f.stat().st_mtime)
    site = site_marker() if SOURCE in ("site", "both") else ""
    return f"{newest:.0f}|{hashlib.sha1(site.encode()).hexdigest()[:12]}"


def read_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_state(state: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, STATE)


def log(row: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": now(), **row}, ensure_ascii=False) + "\n")


def look(round_no: int, previous: dict) -> dict:
    """Current markers. A source that cannot be reached keeps its old marker,
    so a network blip is never mistaken for a change."""
    current = dict(previous)
    checks = {"articles": articles_marker, "dashboards": dashboards_marker}
    if round_no % VIDEO_EVERY == 0:
        checks["videos"] = videos_marker
    for name, check in checks.items():
        try:
            current[name] = check()
        except Exception as exc:              # noqa: BLE001 -- keep watching
            print(f"  {name}: could not check ({exc.__class__.__name__}: {str(exc)[:80]})")
    return current


def changed(old: dict, new: dict) -> list[str]:
    return [k for k in ("articles", "videos", "dashboards")
            if new.get(k) and new.get(k) != old.get(k)]


def run_update(what: list[str]) -> int:
    args = [sys.executable, str(ROOT / "scripts" / "update.py"), "--days", str(UPDATE_DAYS)]
    if "dashboards" in what:
        args.append("--dashboards")
    if what == ["dashboards"]:
        args.append("--skip-videos")      # a dashboard edit needs no YouTube calls
    print(f"{now()}  updating for: {', '.join(what)}")
    started = time.time()
    result = subprocess.run(args, cwd=ROOT)
    seconds = int(time.time() - started)
    log({"event": "update", "because": what, "exit": result.returncode, "seconds": seconds})
    # The dashboard's "last update" tile reads this file; keep it current
    # whoever ran the update.
    (LOGS / "last-run.txt").write_text(
        f"last run   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"exit code  : {result.returncode}\n"
        f"elapsed    : {seconds}s\n"
        f"started by : watcher ({', '.join(what)})\n", encoding="utf-8")
    print(f"{now()}  update finished: exit {result.returncode} in {seconds}s")
    if result.returncode == 0:
        warm()
    return result.returncode


API_URL = os.environ.get("WILLO_API", "http://127.0.0.1:8079").rstrip("/")
WARM_PIECES = 3
# During the newsroom test the API wants the tester passcode on /ask and
# /suggestion; RUN-NEWSROOM-TEST.cmd sets it for every window it starts.
# Without it, warming failed with 401 after every update (2026-10-21).
_API_HEADERS = ({"X-Willo-Tester-Code": os.environ["WILLO_TESTER_CODE"]}
                if os.environ.get("WILLO_TESTER_CODE") else {})
# Warming questions are not a reader's: kept out of the conversation log
# (service/conversations.py), where they read as a reader asking (2026-10-22).
_API_HEADERS["X-Willo-Warm"] = "1"


def _post(question: str) -> dict:
    req = urllib.request.Request(API_URL + "/ask", json.dumps({"question": question}).encode(),
                                 {"Content-Type": "application/json", **_API_HEADERS})
    with urllib.request.urlopen(req, timeout=400) as r:
        return json.loads(r.read())


def _polish(session_id: str) -> None:
    req = urllib.request.Request(API_URL + "/suggestion?page_url=",
                                 headers={"X-Willo-Session": session_id, **_API_HEADERS})
    urllib.request.urlopen(req, timeout=120).read()


def warm() -> None:
    """Ask, ahead of readers, the questions most of them will ask.

    Every reader is offered "What's the latest article by Willow?" first,
    and accepting it offers "What has Willow published about <the newest
    piece>?" -- so after an update the same handful of questions arrives from
    everyone at once, exactly when the new piece is being shared. Asked here
    first, they are in the answer cache (and the suggestion labels in theirs)
    before the first reader arrives, and come back in a second however busy
    the GPU is. Best effort: a failure here costs only the head start.
    """
    started = time.time()
    try:
        first = _post("What's the latest article by Willow?")
        if first.get("session_id"):
            _polish(first["session_id"])
        # The API returns the pieces as `sources`: [{url, title}], newest first.
        for source in (first.get("sources") or [])[:WARM_PIECES]:
            title = (source or {}).get("title")
            if not title:
                continue
            reply = _post(f"What has Willow published about {title}?")
            if reply.get("session_id"):
                _polish(reply["session_id"])
        log({"event": "warmed", "seconds": int(time.time() - started)})
        print(f"{now()}  cache warmed in {int(time.time() - started)}s")
    except Exception as exc:                       # noqa: BLE001
        log({"event": "warm_failed", "detail": str(exc)[:200]})
        print(f"  cache warming failed (readers unaffected): {exc}")


def round_once(round_no: int, state: dict) -> dict:
    if not state:
        # First run: nothing to compare against. Record what is there and
        # update once, so a watcher started after a missed night catches up.
        current = look(0, {})
        print(f"{now()}  first look: {current}")
        log({"event": "first_look"})
        if run_update(["articles", "videos"]) == 0:
            write_state(current)
            return current
        return {}

    current = look(round_no, state)
    what = changed(state, current)
    if not what:
        return state

    print(f"{now()}  change seen in {', '.join(what)}; waiting {SETTLE}s for edits to settle")
    log({"event": "change", "what": what})
    time.sleep(SETTLE)
    settled = look(0 if "videos" in what else round_no, current)
    what = sorted(set(what) | set(changed(state, settled)))

    code = run_update(what)
    if code == 0:
        write_state(settled)
        return settled
    if code == 3:
        print("  another update was running; will look again next round")
    # Markers left as they were: the next round sees the change again.
    return state


def main() -> int:
    ap = argparse.ArgumentParser(description="Update Will-O when the website changes.")
    ap.add_argument("--once", action="store_true", help="one round, then exit")
    args = ap.parse_args()

    state = read_state()
    # A marker stored before the Spotlight change (posts AND pages, newest
    # one each) is a different shape, not a change on the site: adopt the
    # new one without running an update for it.
    if state.get("articles") and "pages:" in state["articles"]:
        try:
            state["articles"] = articles_marker()
            write_state(state)
        except Exception:                     # noqa: BLE001 -- next round retries
            pass
    if args.once:
        current = look(0, state)
        print(json.dumps({"stored": state, "now": current,
                          "changed": changed(state, current)}, indent=1))
        return 0

    print(f"Watching the willowhealthmedia.org Spotlight every {INTERVAL // 60} min "
          f"(videos every {INTERVAL * VIDEO_EVERY // 60} min). Ctrl+C to stop.")
    round_no = 0
    while True:
        try:
            state = round_once(round_no, state)
        except Exception as exc:              # noqa: BLE001 -- the watcher must not die
            print(f"  watch round failed, continuing: {exc}", file=sys.stderr)
            log({"event": "error", "detail": str(exc)[:200]})
        round_no += 1
        time.sleep(INTERVAL)


if __name__ == "__main__":
    raise SystemExit(main())
