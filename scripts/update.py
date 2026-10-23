"""
Refresh Will-O with newly published content.

    python scripts/update.py              # incremental: last 7 days
    python scripts/update.py --days 30    # wider window
    python scripts/update.py --full       # full re-pull, ~2 minutes
    python scripts/update.py --dashboards # also re-read the HTML dashboards

This is the whole update process. It runs three steps in order:

    1. ingest/wp_ingest.py        -> corpus/articles.jsonl
    2. ingest/youtube_ingest.py   -> corpus/videos.jsonl
    3. ingest/dashboard_ingest.py -> corpus/dashboards.jsonl  (--dashboards only)
    4. ingest/build_index.py      -> index/willo.db
    5. ingest/build_vectors.py    -> index/chunk_vectors.npy

Nothing is edited by hand for ordinary new articles. A story published on the
site is picked up from the WordPress REST API, and the only reason to touch a
file is a NEW DASHBOARD, which needs one line in config/dashboard_map.yaml so
Will-O knows which published post to cite for it.

Safety note
-----------
The ingest reads only `status=publish`. Unpublished drafts are not merely
filtered out -- they are never fetched, so they cannot reach the index. That
is what makes "no unpublished reporting" a structural property rather than a
prompt instruction, and it is the reason this pipeline reads the public REST
API rather than the database.

Run it from cron, or trigger it from a WordPress publish webhook. The index is
rebuilt from scratch each time (a few seconds at this corpus size), so a failed
run leaves the previous index in place rather than a half-updated one.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(label: str, args: list[str]) -> bool:
    print(f"\n=== {label} ===")
    result = subprocess.run([sys.executable, *args], cwd=ROOT)
    if result.returncode != 0:
        print(f"FAILED: {label} (exit {result.returncode})", file=sys.stderr)
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Refresh the Will-O corpus and index.")
    ap.add_argument("--days", type=int, default=7,
                    help="how far back to look for modified posts (default 7)")
    ap.add_argument("--full", action="store_true", help="full re-pull, not incremental")
    ap.add_argument("--dashboards", action="store_true",
                    help="also re-read the local HTML dashboards")
    ap.add_argument("--skip-videos", action="store_true",
                    help="skip the YouTube refresh (it makes ~230 oEmbed calls)")
    ap.add_argument("--skip-vectors", action="store_true",
                    help="skip re-embedding (leaves ranking on lexical order)")
    args = ap.parse_args()

    wp = ["ingest/wp_ingest.py"]
    if not args.full:
        since = (date.today() - timedelta(days=args.days)).isoformat() + "T00:00:00"
        wp += ["--since", since]
        print(f"Incremental update: posts modified since {since}")
    else:
        print("Full re-pull of the corpus")

    # Articles are the corpus. Failing here means there is nothing new to
    # index, so stop.
    if not run("Articles", wp):
        return 1

    # Videos and dashboards are SUPPLEMENTARY, and their failure must not
    # abort the run. Measured on the first overnight run: YouTube's channel
    # feed returned a transient 404 -- the machine had just woken and the
    # network was not up yet -- and because any step failure aborted the
    # pipeline, the index was never rebuilt at all. A flaky video feed meant
    # readers got no new ARTICLES. The previous videos.jsonl is still on disk
    # and still perfectly good; yesterday's videos with today's articles is
    # strictly better than neither.
    warnings: list[str] = []

    if not args.skip_videos and not run("YouTube", ["ingest/youtube_ingest.py"]):
        warnings.append("YouTube refresh failed -- kept the previous "
                        "corpus/videos.jsonl. Videos published since the last "
                        "successful run are missing until it recovers.")

    if args.dashboards and not run("Dashboards", ["ingest/dashboard_ingest.py"]):
        warnings.append("Dashboard re-read failed -- kept the previous "
                        "corpus/dashboards.jsonl.")

    # Always rebuild: the index is derived state, and a stale index is the
    # failure nobody notices -- Will-O keeps answering, just from old content.
    if not run("Index", ["ingest/build_index.py"]):
        return 1

    # Vectors MUST be rebuilt after the index. They are keyed by chunk_id, and
    # build_index.py drops and recreates the chunks table -- so stale vectors
    # would attach silently to the wrong passages, degrading ranking in a way
    # nothing would flag.
    if not args.skip_vectors and not run("Vectors", ["ingest/build_vectors.py"]):
        return 1

    if warnings:
        # Loud, and above the reassuring line: a run that half-worked is the
        # one most likely to be read as fine.
        print("\n" + "=" * 68)
        print("COMPLETED WITH WARNINGS")
        for warning in warnings:
            print(f"  - {warning}")
        print("=" * 68)
        print("\nThe index WAS rebuilt; Will-O is serving current articles.")
        return 0

    print("\nDone. Will-O is serving the current corpus.")
    return 0


LOCK = ROOT / "logs" / "update.lock"
# A lock older than this belongs to a run that died without cleaning up.
LOCK_STALE_SECONDS = 2 * 3600
LOCKED_EXIT = 3


def _take_lock() -> bool:
    """One update at a time. The watcher (scripts/watch.py) and the nightly
    scheduled task can both start one, and two rebuilds writing the same
    index and vector files at once would corrupt both."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {time.time():.0f}".encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                age = time.time() - LOCK.stat().st_mtime
            except OSError:
                continue
            if age < LOCK_STALE_SECONDS:
                return False
            print(f"Removing a stale update lock ({age / 3600:.1f} h old).")
            LOCK.unlink(missing_ok=True)
    return False


if __name__ == "__main__":
    if not _take_lock():
        print("Another update is already running; not starting a second one.")
        raise SystemExit(LOCKED_EXIT)
    try:
        # A maintenance window for the length of the update. Rebuilding the
        # index and vectors briefly leaves the API degraded (reranking off
        # while the vectors are rewritten), which raised a real-looking alert
        # on 2026-10-13. The window closes when the update ends, success or not.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import maintenance
        with maintenance.window("article update and index rebuild", minutes=60):
            code = main()
    finally:
        LOCK.unlink(missing_ok=True)
    raise SystemExit(code)
