"""
Service configuration, all from the environment.

Nothing here has a secret as a default. The API key is read by the Anthropic
SDK itself from ANTHROPIC_API_KEY and never passes through this module, is
never logged, and is never returned to a client -- the only place it exists is
the server process's environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.environ.get(name, "")
    return [v.strip() for v in raw.split(",") if v.strip()] or default


@dataclass
class Settings:
    # --- who may call this endpoint -----------------------------------------
    # CORS only stops a browser on another origin from reading the response.
    # It stops nothing else: anyone can curl this endpoint directly. That is
    # precisely why every guardrail lives behind it rather than in the widget.
    allowed_origins: list[str] = field(default_factory=lambda: _env_list(
        "WILLO_ALLOWED_ORIGINS",
        ["https://willowhealthmedia.org", "https://www.willowhealthmedia.org"],
    ))

    # --- limits ------------------------------------------------------------
    # A question longer than this is not a question. Long inputs are how
    # context-flooding attacks are delivered, and no reader needs 1,000
    # characters to ask whether Willow covered something.
    max_question_chars: int = _env_int("WILLO_MAX_QUESTION_CHARS", 1000)

    # Per-address limit for /ask: the BACKSTOP against scripts, set high on
    # purpose. Kenyan mobile networks put many customers behind one public
    # address (carrier-grade NAT), as do offices and campuses, so an
    # everyday-sized limit here was shared by strangers. Since 2026-10-14 a
    # reader past either limit gets a quick answer (links, no model), never
    # an error -- see willo/load.py.
    rate_limit_requests: int = _env_int("WILLO_RATE_LIMIT", 300)

    # The everyday limit, per conversation (session), in the same window.
    session_rate_limit: int = _env_int("WILLO_SESSION_RATE_LIMIT", 20)

    # Per-address share of the GPU (model answers only; past either, quick
    # answers). In progress at once, and in any hour. Set for a mobile-network
    # address shared by many readers, not for one person.
    address_in_flight: int = _env_int("WILLO_ADDRESS_IN_FLIGHT", 2)
    address_hourly_answers: int = _env_int("WILLO_ADDRESS_HOURLY_ANSWERS", 60)
    rate_limit_window_seconds: int = _env_int("WILLO_RATE_WINDOW", 300)

    # /coverage is called once per ARTICLE PAGE VIEW by the widget, so it is
    # the highest-traffic endpoint and needs a far looser limit than /ask --
    # but it still needs one. It was unprotected: cheap per call, but free to
    # hammer, and every call touches SQLite.
    coverage_rate_limit: int = _env_int("WILLO_COVERAGE_RATE_LIMIT", 120)

    # /health is polled forever by an uptime monitor, so it needs the loosest
    # limit of the three -- but it still touches SQLite and the vector
    # metadata on every call, so it does not get to be unlimited.
    health_rate_limit: int = _env_int("WILLO_HEALTH_RATE_LIMIT", 300)

    # Cap on the per-IP rate-limit table itself. Without this the table grows
    # for every IP ever seen and is never pruned -- a slow memory leak that an
    # attacker rotating source addresses can accelerate.
    #
    # Keep this WELL ABOVE the number of distinct addresses that can plausibly
    # be active within one rate-limit window. Eviction is by request count
    # (quietest first), so a busy attacker survives pruning -- but if the cap
    # is small enough that the table churns completely every few seconds,
    # everything is evicted constantly and the limiter stops meaning anything.
    # Measured: at cap=10 with 20 churning addresses, an attacker evades the
    # limit entirely; at 100 and above they are blocked at exactly the limit.
    # 20,000 is roughly a rounding error of memory and far beyond plausible
    # legitimate concurrency for this newsroom.
    max_tracked_ips: int = _env_int("WILLO_MAX_TRACKED_IPS", 20000)

    # Detailed /health fields (session counts, questions today, answers by
    # kind) are operational intelligence. They are withheld from anonymous
    # callers unless a token is configured and supplied. status and problems
    # stay public so an uptime monitor needs no secret.
    health_token: str = os.environ.get("WILLO_HEALTH_TOKEN", "")

    # Daily ceiling on MODEL answers across all callers. This is spend
    # protection, not abuse protection: every answered question occupies the
    # GPU (and, under the Anthropic provider, costs money), so there must be a
    # number past which the model stops. Past it, readers get quick answers
    # until midnight -- the service no longer shuts for the day, so a script
    # or a spike cannot switch Will-O off for everyone (2026-10-14). Set it
    # deliberately low to begin with and raise it once real traffic is known.
    daily_question_cap: int = _env_int("WILLO_DAILY_CAP", 2000)

    # How many answers may be generated at once. With reasoning on, one answer
    # holds the GPU for 15-80 s, and every endpoint shares a single thread
    # pool, so an unbounded burst of questions stalls /health, /coverage and
    # /suggestion along with /ask -- the widget goes dark for everyone. Two at
    # a time keeps the GPU busy without letting a queue form behind it.
    max_concurrent_answers: int = _env_int("WILLO_MAX_CONCURRENT_ANSWERS", 2)

    # How long a question waits for a free slot before being told to retry.
    # A clear "busy, try again" beats a reader watching a spinner for minutes
    # behind a queue they cannot see.
    answer_queue_seconds: int = _env_int("WILLO_ANSWER_QUEUE_SECONDS", 20)

    # Readers allowed to queue for a model answer. Past this, a new question
    # gets a quick answer at once (willo/load.py) instead of joining a queue
    # the GPU cannot clear in answer_queue_seconds. Default: two rounds of
    # max_concurrent_answers. Set from scripts/capacity_test.py on the server.
    max_answer_queue: int = _env_int("WILLO_MAX_ANSWER_QUEUE",
                                     2 * _env_int("WILLO_MAX_CONCURRENT_ANSWERS", 2))

    # --- sessions ----------------------------------------------------------
    # Sessions exist to hold the QuoteLedger. They are in memory and die with
    # the process, by design: persisting them would mean keeping a record of
    # what each reader read.
    session_idle_seconds: int = _env_int("WILLO_SESSION_IDLE", 7200)
    max_sessions: int = _env_int("WILLO_MAX_SESSIONS", 5000)
    # A VISIT ends after this much quiet, and is recorded then for the
    # dashboard's time-per-visit figures. Shorter than the session on purpose:
    # the session keeps context for a reader who returns; the visit measures
    # one sitting. A reader returning later starts a new visit.
    visit_idle_seconds: int = _env_int("WILLO_VISIT_IDLE", 1800)

    # --- newsroom test ------------------------------------------------------
    # Set while the newsroom tests Will-O from this PC over the office
    # network (RUN-NEWSROOM-TEST.cmd sets it). When set, /ask, /suggestion,
    # /coverage and /feedback need it in the X-Willo-Tester-Code header, and
    # /feedback is switched on. Empty (the default, and production): no
    # passcode, no feedback store.
    tester_code: str = os.environ.get("WILLO_TESTER_CODE", "")

    # --- conversation log ----------------------------------------------------
    # Anonymous transcripts for reviewing answers (service/conversations.py),
    # the newsroom's decision of 2026-10-22: no IP, no session id, redacted,
    # crisis text never kept, deleted after the retention period.
    conversation_log: bool = os.environ.get("WILLO_CONVERSATION_LOG", "1") != "0"
    conversation_retention_days: int = _env_int("WILLO_CONVERSATION_RETENTION_DAYS", 30)

    # --- behaviour ---------------------------------------------------------
    use_classifier: bool = os.environ.get("WILLO_USE_CLASSIFIER", "1") != "0"

    # FastAPI's interactive docs. Off unless asked for: on a public endpoint
    # they publish the full route list, every field and every limit.
    enable_docs: bool = os.environ.get("WILLO_DOCS", "0") == "1"

    # Log the text of questions that returned no coverage. This is the cheapest
    # way to learn what readers want that the newsroom has not published -- and
    # to find the Swahili and Sheng terms the glossary is missing. Redacted
    # before writing; see service/app.py.
    log_uncovered_queries: bool = os.environ.get("WILLO_LOG_UNCOVERED", "1") != "0"


settings = Settings()
