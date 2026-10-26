"""
Check that this machine can actually serve Will-O.

    python scripts/preflight.py

Run it after a deploy, after a move, and any time something is behaving oddly.
It answers one question -- "is this box configured to serve readers?" -- and
answers it before any reader finds out the hard way.

Every check prints what it found, not just a verdict, because the useful
output is the number: which model, how many documents, how old the corpus is.
A check that only says PASS tells you nothing you can act on when it fails.

Exit code is 0 when Will-O can serve, 1 when it cannot. Warnings do not fail
the run: a stale corpus is worth knowing about and is not a reason to refuse
to start.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK, WARN, FAIL = "  ok  ", " warn ", " FAIL "

_failed = False
_warned = False


def report(status: str, label: str, detail: str = "") -> None:
    global _failed, _warned
    if status is FAIL:
        _failed = True
    elif status is WARN:
        _warned = True
    line = f"[{status}] {label}"
    if detail:
        line += f"\n         {detail}"
    print(line)


def check_index() -> None:
    db = ROOT / "index" / "willo.db"
    if not db.exists():
        report(FAIL, "index", f"no index at {db}. Run: python scripts/update.py --full")
        return
    try:
        conn = sqlite3.connect(db)
        docs, = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        chunks, = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        newest, = conn.execute(
            "SELECT MAX(published) FROM documents WHERE published IS NOT NULL"
        ).fetchone()
        nourl, = conn.execute(
            "SELECT COUNT(*) FROM documents WHERE url IS NULL").fetchone()
        conn.close()
    except sqlite3.Error as exc:
        report(FAIL, "index", f"unreadable: {exc}")
        return

    report(OK, "index", f"{docs} documents, {chunks} chunks, newest {newest}")

    if newest:
        age = (date.today() - date.fromisoformat(newest[:10])).days
        if age > 2:
            report(WARN, "corpus freshness",
                   f"newest published piece is {age} days old. Will-O hides "
                   f"itself on articles it does not hold, so this is {age} "
                   f"days of reporting with no widget. Is the update timer "
                   f"running? (systemctl list-timers willo-update)")
    if nourl:
        report(WARN, "citable documents",
               f"{nourl} documents have no URL and can never be surfaced "
               f"(check config/dashboard_map.yaml)")


def check_provider() -> None:
    from willo import llm

    provider = llm.provider()
    report(OK, "provider", llm.describe())

    if provider == "ollama":
        try:
            with urllib.request.urlopen(f"{llm.OLLAMA_HOST}/api/tags", timeout=5) as r:
                tags = json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            report(FAIL, "ollama", f"unreachable at {llm.OLLAMA_HOST} ({exc}). "
                                   f"Is it running? systemctl status ollama")
            return
        names = {m.get("name", "") for m in tags.get("models", [])}
        if llm.OLLAMA_MODEL in names or f"{llm.OLLAMA_MODEL}:latest" in names:
            report(OK, "model", f"{llm.OLLAMA_MODEL} is pulled")
        else:
            report(FAIL, "model",
                   f"{llm.OLLAMA_MODEL} not found. Run: ollama pull "
                   f"{llm.OLLAMA_MODEL}\n         available: "
                   f"{', '.join(sorted(names)) or 'none'}")
            return

        # The generation that proves it end to end. Everything above can pass
        # on a box where the model does not actually fit in VRAM.
        reply = llm.generate("You are terse.", "Reply with the single word: ready", 16)
        if reply.error:
            report(FAIL, "generation", reply.error)
        else:
            report(OK, "generation", f"{reply.text.strip()[:40]!r} "
                                     f"({(reply.usage or {}).get('output', 0)} tokens)")
    else:
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            report(OK, "credentials", "an Anthropic key is present in the environment")
        else:
            report(FAIL, "credentials", "WILLO_PROVIDER=anthropic but no "
                                        "ANTHROPIC_API_KEY is set")


def check_reranking() -> None:
    try:
        from willo import embeddings
    except ImportError as exc:
        report(WARN, "reranking", f"unavailable ({exc}); serving lexical order")
        return
    if embeddings.is_available():
        report(OK, "reranking", "vectors match the index")
    else:
        report(WARN, "reranking",
               "disabled -- vectors are missing or were built against a "
               "different index. Retrieval falls back to lexical order, which "
               "is correct but loses paraphrase recall. "
               "Run: python ingest/build_vectors.py")


def check_config() -> None:
    from service.config import settings

    report(OK, "allowed origins", ", ".join(settings.allowed_origins))
    if any(o.startswith("http://") and "localhost" not in o and "127.0.0.1" not in o
           for o in settings.allowed_origins):
        report(WARN, "allowed origins",
               "a non-local origin is plain http. The widget is loaded over "
               "https, and a browser will not let an https page call it.")

    if not settings.health_token:
        report(WARN, "health token",
               "WILLO_HEALTH_TOKEN is unset, so /health serves its traffic "
               "counters to anyone who asks")

    # On the server the memory key must come from /etc/willo.env: the
    # fallback in logs/ is lost if the machine is rebuilt, and with it every
    # open conversation's memory. On the newsroom PC the fallback is fine.
    if os.name != "nt" and not os.environ.get("WILLO_MEMORY_SECRET", "").strip():
        report(WARN, "conversation memory key",
               "WILLO_MEMORY_SECRET is unset. Run deploy/setup.sh again, or see "
               "deploy/README.md step 6")

    report(OK, "limits", f"/ask {settings.rate_limit_requests} per "
                         f"{settings.rate_limit_window_seconds}s, "
                         f"/coverage {settings.coverage_rate_limit}, "
                         f"daily cap {settings.daily_question_cap}")


def check_crisis() -> None:
    """The newsroom block, surfaced where someone will see it."""
    import yaml

    path = ROOT / "config" / "crisis_resources.yaml"
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        report(FAIL, "crisis config", f"{path} unreadable: {exc}")
        return

    # Helplines are grouped by kind, and each group is a list. Reading a
    # single "helplines" key finds nothing and reports a reassuring zero,
    # which is the worst possible way for this particular check to be wrong.
    for group in ("mental_health", "gender_based_violence"):
        entries = config.get(group) or []
        approved = [h for h in entries if h.get("newsroom_approved")]
        if approved:
            report(OK, f"crisis: {group}",
                   f"{len(approved)} of {len(entries)} approved and visible to readers")
        elif entries:
            report(WARN, f"crisis: {group}",
                   f"0 of {len(entries)} are newsroom_approved, so none is "
                   f"shown. Someone has to call each number and set the flag.")
        else:
            report(WARN, f"crisis: {group}",
                   "no numbers configured at all")

    emergency = config.get("universal_emergency") or {}
    if emergency.get("newsroom_approved"):
        report(OK, "crisis: emergency",
               f"{', '.join(str(n) for n in emergency.get('numbers', []))}")
    else:
        report(FAIL, "crisis: emergency",
               "the universal emergency number is not approved either, so a "
               "reader in distress is given nothing at all")

    tips = config.get("secure_tips") or {}
    if not tips.get("newsroom_approved"):
        report(WARN, "secure tips",
               "no approved secure channel, so anyone offering documents is "
               "sent to the ordinary contact page with an explicit warning "
               "that it is not confidential")


def main() -> int:
    print(f"Will-O preflight — {ROOT}\n")
    check_index()
    check_provider()
    check_reranking()
    check_config()
    check_crisis()

    print()
    if _failed:
        print("RESULT: cannot serve. Fix the FAIL lines above.")
        return 1
    if _warned:
        print("RESULT: can serve, with warnings above.")
        return 0
    print("RESULT: ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
