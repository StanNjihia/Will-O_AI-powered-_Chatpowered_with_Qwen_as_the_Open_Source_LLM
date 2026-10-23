"""Watch Will-O, record what it saw, and say so when something goes down.

    python scripts/monitor.py              # every 30 s, until stopped
    python scripts/monitor.py --once       # one round, printed; for testing

Every interval it probes the three things a reader depends on, writes one line
to logs/uptime-YYYY-MM-DD.jsonl, and raises an alert when a service goes down
and again when it comes back. The Streamlit dashboard reads those files.

    api      127.0.0.1:8079/health   answers questions. Also reports the
                                     service's own view of itself: a stale
                                     corpus, reranking switched off.
    ollama   127.0.0.1:11434         the model. Down means every answer fails.
    widget   127.0.0.1:8090          the demo page. Production serves the
                                     widget from the site, so this one only
                                     matters locally.

WHY "DOWN" MEANS TWO MISSES IN A ROW

A single slow reply during a burst of reasoning answers is not an outage, and
an alert that fires on every blip is one people learn to ignore -- which is
how a real outage gets ignored too. Two consecutive failures, a minute apart
at the default interval, is an outage.

WHY THE API CAN BE "UP" AND STILL ALERT

/health returns HTTP 200 while badly degraded, on purpose (see the runbook):
the reason it reports more than liveness. A "degraded" status with problems
listed is recorded and alerted on separately from "down", because "the corpus
is nine days old" needs a different response from "nothing is answering".

ALERTS GO TO

  * logs/alerts.jsonl, always -- the dashboard shows them;
  * a Windows notification on this machine, best effort;
  * WILLO_ALERT_WEBHOOK, if set -- a URL that receives a JSON POST. Unset by
    default: where alerts are sent is a newsroom decision (Slack, Teams, a
    phone), and this script will not choose a destination for them.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import maintenance

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
ALERTS = LOG_DIR / "alerts.jsonl"

INTERVAL = int(os.environ.get("WILLO_MONITOR_INTERVAL", "30"))

# No alerts for this long after the monitor starts. RUN-WILLO.cmd starts the
# monitor alongside the API, and the API takes ~20-30 s to load its embedding
# model -- so without a grace period every restart raised a "down" alert and a
# minute-long incident for a service that was simply still starting. Probes
# are still recorded; a service still down when the grace ends is alerted on.
GRACE = int(os.environ.get("WILLO_MONITOR_GRACE", "120"))
STARTED = time.time()
FAIL_THRESHOLD = 2
RETAIN_DAYS = int(os.environ.get("WILLO_TELEMETRY_DAYS", "120"))
WEBHOOK = os.environ.get("WILLO_ALERT_WEBHOOK", "").strip()

TARGETS = {
    "api": "http://127.0.0.1:8079/health",
    "ollama": "http://127.0.0.1:11434/api/tags",
    "widget": "http://127.0.0.1:8090/demo.html",
}


def now() -> datetime:
    return datetime.now(timezone.utc)


def probe(url: str, timeout: float = 10.0) -> dict:
    """One request. Never raises: a probe that crashes cannot report an outage."""
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = resp.read(4096)
            out = {"up": 200 <= resp.status < 300, "code": resp.status}
            if url.endswith("/health"):
                try:
                    health = json.loads(body)
                    out["status"] = health.get("status")
                    out["problems"] = health.get("problems") or []
                    out["corpus_age_days"] = health.get("corpus_age_days")
                except ValueError:
                    out["status"] = "unparseable"
    except urllib.error.HTTPError as exc:
        out = {"up": False, "code": exc.code, "error": f"HTTP {exc.code}"}
    except Exception as exc:                          # noqa: BLE001
        out = {"up": False, "code": None,
               "error": f"{exc.__class__.__name__}: {str(exc)[:80]}"}
    out["ms"] = int((time.perf_counter() - started) * 1000)
    return out


def gpu() -> dict:
    """Memory and load from nvidia-smi, or {} where there is no NVIDIA GPU."""
    try:
        line = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        used, total, util = (int(x.strip()) for x in line.split(","))
        return {"gpu_mem_mb": used, "gpu_mem_total_mb": total, "gpu_util": util}
    except Exception:                                 # noqa: BLE001
        return {}


def append(path: Path, row: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def sweep(today: date) -> None:
    cutoff = today - timedelta(days=RETAIN_DAYS)
    for path in LOG_DIR.glob("uptime-*.jsonl"):
        try:
            if date.fromisoformat(path.stem.removeprefix("uptime-")) < cutoff:
                path.unlink()
        except (ValueError, OSError):
            continue


def notify(alert: dict) -> None:
    """Best effort. A failed notification must never stop the monitoring."""
    title = "Will-O: " + alert["service"] + " " + alert["event"]
    text = alert.get("detail", "")[:200]

    if sys.platform == "win32":
        # A tray balloon via PowerShell, so nothing has to be installed.
        # Plain ASCII and single-quoted to keep the command inert whatever
        # the detail text contains.
        safe = lambda s: s.encode("ascii", "replace").decode().replace("'", "")
        ps = ("Add-Type -AssemblyName System.Windows.Forms;"
              "$n=New-Object System.Windows.Forms.NotifyIcon;"
              "$n.Icon=[System.Drawing.SystemIcons]::Warning;$n.Visible=$true;"
              f"$n.ShowBalloonTip(10000,'{safe(title)}','{safe(text)}',"
              "[System.Windows.Forms.ToolTipIcon]::Warning);"
              "Start-Sleep -Seconds 11;$n.Dispose()")
        try:
            subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle",
                              "Hidden", "-Command", ps],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:                             # noqa: BLE001
            pass

    if WEBHOOK:
        try:
            req = urllib.request.Request(
                WEBHOOK, json.dumps({"text": f"{title}. {text}", **alert}).encode(),
                {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).close()
        except Exception as exc:                      # noqa: BLE001
            print(f"  webhook failed: {exc}", file=sys.stderr)


class Tracker:
    """Per-service state, so an outage is reported once, not every interval."""

    def __init__(self) -> None:
        self.misses = {name: 0 for name in TARGETS}
        self.down_since: dict[str, datetime | None] = {name: None for name in TARGETS}
        self.degraded = False

    def reset_alerts(self) -> None:
        """Forget alert state during start-up grace, keeping the miss counts.

        A service down throughout the grace period must still be reported
        when it ends -- so the miss count survives, and only the "already
        reported" markers are cleared.
        """
        for name in self.down_since:
            self.down_since[name] = None
            if self.misses[name] >= FAIL_THRESHOLD:
                self.misses[name] = FAIL_THRESHOLD - 1
        self.degraded = False

    def update(self, name: str, result: dict, at: datetime) -> list[dict]:
        alerts = []
        if result["up"]:
            if self.down_since[name] is not None:
                lasted = int((at - self.down_since[name]).total_seconds())
                alerts.append({"ts": at.isoformat(timespec="seconds"),
                               "service": name, "event": "recovered",
                               "downtime_seconds": lasted,
                               "detail": f"back after {lasted // 60} min {lasted % 60} s"})
                self.down_since[name] = None
            self.misses[name] = 0
        else:
            self.misses[name] += 1
            if self.misses[name] == FAIL_THRESHOLD:
                # Backdated to the FIRST miss: that is when readers lost it.
                self.down_since[name] = at - timedelta(seconds=INTERVAL * (FAIL_THRESHOLD - 1))
                alerts.append({"ts": at.isoformat(timespec="seconds"),
                               "service": name, "event": "down",
                               "detail": result.get("error") or f"HTTP {result.get('code')}"})
        return alerts

    def health(self, result: dict, at: datetime) -> list[dict]:
        """A degraded API is reported once on entry and once on exit."""
        degraded = result.get("up") and result.get("status") not in (None, "ok")
        alerts = []
        if degraded and not self.degraded:
            alerts.append({"ts": at.isoformat(timespec="seconds"), "service": "api",
                           "event": "degraded",
                           "detail": "; ".join(map(str, result.get("problems") or []))[:200]})
        elif self.degraded and not degraded and result.get("up"):
            alerts.append({"ts": at.isoformat(timespec="seconds"), "service": "api",
                           "event": "healthy", "detail": "no problems reported"})
        self.degraded = bool(degraded)
        return alerts


def round_once(tracker: Tracker) -> dict:
    at = now()
    results = {name: probe(url) for name, url in TARGETS.items()}
    row = {"ts": at.isoformat(timespec="seconds")}
    for name, r in results.items():
        row[name] = r["up"]
        row[f"{name}_ms"] = r["ms"]
    api = results["api"]
    row["api_status"] = api.get("status")
    row["problems"] = api.get("problems", [])
    row["corpus_age_days"] = api.get("corpus_age_days")
    row.update(gpu())
    # Planned work is marked on the probe's own row, so the dashboard can
    # leave it out of the uptime figure without losing the record.
    window = maintenance.status()
    if window:
        row["maintenance"] = window.get("reason", "planned work")
    append(LOG_DIR / f"uptime-{at.date().isoformat()}.jsonl", row)

    alerts = []
    for name, r in results.items():
        alerts += tracker.update(name, r, at)
    alerts += tracker.health(api, at)
    if window:
        # Planned work: recorded, not alarmed. The miss counts survive, so a
        # service still down when the window closes is alerted on at once.
        if alerts:
            print(f"  (maintenance: {row['maintenance']}; "
                  f"{len(alerts)} alert(s) held back)")
        tracker.reset_alerts()
        alerts = []
    elif time.time() - STARTED < GRACE:
        # Still starting up. The tracker has seen the probes, so a service
        # that stays down is alerted on as soon as the grace period ends.
        if alerts:
            print(f"  (start-up grace: {len(alerts)} alert(s) held back)")
        tracker.reset_alerts()
        alerts = []
    for alert in alerts:
        append(ALERTS, alert)
        print(f"  ALERT {alert['service']} {alert['event']}: {alert.get('detail', '')}")
        notify(alert)
    sweep(at.date())
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    tracker = Tracker()
    if args.once:
        print(json.dumps(round_once(tracker), indent=2))
        return 0

    print(f"Monitoring every {INTERVAL}s. Ctrl+C to stop.")
    print("Alerts -> logs/alerts.jsonl" + (", webhook" if WEBHOOK else "")
          + (", Windows notifications" if sys.platform == "win32" else ""))
    while True:
        try:
            row = round_once(tracker)
            marks = "  ".join(f"{n} {'up' if row[n] else 'DOWN'}" for n in TARGETS)
            print(f"{row['ts']}  {marks}")
        except Exception as exc:                      # noqa: BLE001
            # The monitor is the last thing allowed to fall over.
            print(f"  monitor error, continuing: {exc}", file=sys.stderr)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    raise SystemExit(main())
