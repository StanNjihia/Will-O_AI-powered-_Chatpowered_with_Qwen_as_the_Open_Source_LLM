"""
Will-O backend service.

    uvicorn service.app:app --reload            # development
    uvicorn service.app:app --host 0.0.0.0 --port 8000   # production-ish

RUN ONE WORKER
--------------
Do NOT add `--workers N`. Every piece of state in this module -- sessions,
the per-IP rate limiter, and the daily question counter -- lives in process
memory, so N workers means N independent copies:

  * the daily cap becomes N x what you set, which is the one limit standing
    between a public endpoint and unbounded load (or, under the Anthropic
    provider, an unbounded bill)
  * the per-IP rate limit becomes N x looser
  * a reader's session, and therefore their QuoteLedger, lands on a different
    worker from one request to the next -- so the salami defence resets
    mid-conversation without anyone noticing

One worker handles this comfortably: the slow part of a request is the model
call, which is I/O and does not block other requests. If throughput ever
genuinely requires more processes, the sessions, counter and rate limiter all
have to move to shared storage (Redis or similar) FIRST. Scaling out before
that silently removes three guardrails.

A deliberately small HTTP surface over willo.answer. Any frontend can consume
it -- the service makes no assumptions about what the client looks like.

The security model in one line
------------------------------
This endpoint is public. Anyone can curl it, so nothing that matters may live
in the client. CORS stops a browser on another origin from READING a response;
it stops nothing else. Every guardrail therefore runs here, behind the
endpoint, and the API key exists only in this process's environment.

Three protections that are not about correctness
------------------------------------------------
1. A per-IP rate limit, because the endpoint is reachable by anyone.
2. A hard daily cap on answered questions. Under the Anthropic provider this
   was spend protection. On local weights nothing is billed, but every answer
   occupies the GPU and Ollama serves one request at a time, so the cap bounds
   load instead. Either way a public endpoint needs a number past which it
   stops.
3. A question length cap. Long inputs are how context-flooding is delivered;
   no reader needs 1,000 characters to ask whether something was covered.

On logging
----------
Reader questions can contain personal information -- the SECURE_LEAK guardrail
refuses to *act* on it, but the text still arrives here. So:

  - questions that trip the crisis or secure-leak paths are NEVER logged
  - everything else is redacted before writing (digit runs, emails, phones)
  - only uncovered queries are logged in full-ish, because that is the set
    worth reading weekly to find real gaps and missing vernacular

Nothing is written to disk by this module. Logs go to stdout for whatever the
host collects.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from hmac import compare_digest
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import Header, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from service import conversations, session_memory
from service.config import settings
from willo.answer import Session
from willo import crisis, embeddings, llm, load, retrieve, suggest, telemetry
from willo.retrieve import DB_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("willo.service")

# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------
# Applied to anything logged. Deliberately blunt: over-redacting a log line
# costs nothing, under-redacting writes a reader's ID number to disk.

_REDACTORS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"(?:\+?254|0)\s?7\d{2}\s?\d{3}\s?\d{3}"), "[phone]"),
    (re.compile(r"\b\d{6,}\b"), "[number]"),          # ID / passport / account
]


# Control characters: newlines, carriage returns, terminal escape sequences.
# A reader's question is written to the event log and later PRINTED by
# scripts/report.py to whoever runs it. Left in, "\x1b[2J" clears that
# person's screen and a "\n" followed by a fake report line forges output the
# operator trusts. Collapsed to a space at the source, so no consumer of these
# logs has to remember to do it.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def redact(text: str, limit: int = 300) -> str:
    for pattern, replacement in _REDACTORS:
        text = pattern.sub(replacement, text)
    return _CONTROL.sub(" ", text)[:limit]


# ---------------------------------------------------------------------------
# In-memory state
# ---------------------------------------------------------------------------
# All of it dies with the process, on purpose. Sessions hold the QuoteLedger,
# which is per-conversation salami defence, not a reader profile.

# ONE lock over all of it. Every endpoint here is a sync `def`, which FastAPI
# runs in a THREADPOOL -- so these dictionaries are touched by up to 40 threads
# at once, not serialised by an event loop. Without this:
#
#   * get_session()'s idle sweep iterates _sessions while another request
#     inserts into it, and Python raises "dictionary changed size during
#     iteration". Reproduced in under four seconds; it surfaces as a 500 on a
#     request that did nothing wrong.
#   * the daily cap could be checked by many requests before any of them
#     incremented it, and the model call between the two takes SECONDS.
#
# One coarse lock rather than several fine ones, deliberately: the critical
# sections are microseconds of dictionary work, the contention is nil, and a
# single lock cannot deadlock against itself. Nothing slow -- no model call, no
# retrieval -- may be done while holding it.
_state_lock = threading.RLock()

# See service/config.py max_concurrent_answers. Bounded so a release without a
# matching acquire raises instead of silently raising the limit.
_answer_gate = threading.BoundedSemaphore(settings.max_concurrent_answers)
load.configure(settings.max_concurrent_answers)

_sessions: dict[str, tuple[Session, float]] = {}
_requests_by_ip: dict[str, deque[float]] = defaultdict(deque)
_daily = {"date": date.today(), "count": 0}

# Answers by kind since start-up. Cheap, and it turns the failure that is
# otherwise hardest to notice into a number: if the API key expires or billing
# lapses, every ordinary answer becomes "withheld" while crisis responses and
# refusals keep working perfectly. The service looks healthy and answers
# nothing. A monitor watching this ratio catches it in minutes.
_answers: dict[str, int] = defaultdict(int)


def _record_visit(session: Session, last_seen: float) -> None:
    """One anonymous row when a reader's visit ends: how long, how many questions.

    This is "time spent per reader" without a reader. The row carries no
    session id, no questions and nothing that links it to the per-question
    events, so the event files still cannot be used to reassemble anyone's
    sitting -- the property telemetry.py was built around. What it gives is
    the shape of visits: how long people stay, how many follow-ups they ask.

    Visits with no questions are not recorded. A panel opened and closed is
    not a conversation, and counting it would make every visit look shorter.
    """
    # A session outlives a visit. It stays open for session_idle_seconds (two
    # hours) so a follow-up after lunch still has its context and its quote
    # budget; the VISIT ends after visit_idle_seconds of quiet. Recording only
    # at session eviction meant a visit appeared two hours late, only if
    # another reader happened to arrive, and never if the server restarted
    # first -- after a day of restarts the dashboard held one visit
    # (2026-10-13). A reader who comes back after the visit closed starts a
    # new one; see get_session().
    if getattr(session, "visit_closed", False):
        return
    started = getattr(session, "visit_start", None) or getattr(session, "started", None)
    turns = getattr(session, "turns", 0) - getattr(session, "visit_base", 0)
    if turns <= 0 or started is None:
        return
    telemetry.record({"kind": "visit", "turns": turns,
                      "seconds": int(max(0, last_seen - started))})
    session.visit_closed = True
    session.visit_base = getattr(session, "turns", 0)


def _close_quiet_visits(now: float | None = None) -> None:
    """Record every visit whose reader has gone quiet, and evict sessions
    past their idle limit. Called once a minute, and at shutdown with
    every visit treated as over."""
    now = time.time() if now is None else now
    with _state_lock:
        for sid in list(_sessions):
            session, seen = _sessions[sid]
            if now - seen > settings.visit_idle_seconds:
                _record_visit(session, seen)
            if now - seen > settings.session_idle_seconds:
                _sessions.pop(sid, None)


def _visit_sweeper(stop: threading.Event) -> None:
    last_purge = 0.0
    while not stop.wait(60):
        try:
            _close_quiet_visits()
        except Exception as exc:              # noqa: BLE001 -- never kill the API
            log.warning("visit sweep failed: %s", exc)
        # Conversation-log retention, checked hourly (and at startup).
        if time.time() - last_purge > 3600:
            last_purge = time.time()
            try:
                conversations.purge()
            except Exception as exc:          # noqa: BLE001
                log.warning("conversation purge failed: %s", exc)


def get_session(session_id: str | None, memory: str | None = None) -> tuple[str, Session]:
    """Fetch or create a session, evicting idle and excess ones."""
    now = time.time()

    with _state_lock:
        # list() the keys first: iterating the dict itself while another
        # thread inserts raises "dictionary changed size during iteration".
        # The lock makes that impossible here, and the snapshot keeps it
        # impossible if anyone ever calls this without one.
        stale = [sid for sid in list(_sessions)
                 if now - _sessions[sid][1] > settings.session_idle_seconds]
        for sid in stale:
            ended = _sessions.pop(sid, None)
            if ended:
                _record_visit(ended[0], ended[1])

        if session_id and session_id in _sessions:
            session, _ = _sessions[session_id]
            if getattr(session, "visit_closed", False):
                # Back after the visit was recorded: a new visit, same session.
                session.visit_closed = False
                session.visit_start = now
            _sessions[session_id] = (session, now)
            return session_id, session

        # A conversation this server does not hold (a restart, another
        # server) whose widget sent back the memory Will-O signed: picked up
        # where it left off, under the same id. See service/session_memory.py.
        if session_id:
            saved = session_memory.unseal(memory, session_id, settings.session_idle_seconds)
            if saved is not None:
                session = Session(use_classifier=settings.use_classifier)
                session_memory.restore(session, saved)
                _sessions[session_id] = (session, now)
                return session_id, session

        # Under memory pressure drop the least recently used. A dropped
        # session loses its quote ledger, which is a real (if bounded)
        # weakening -- see the note in the README about what the ledger can
        # and cannot guarantee.
        if len(_sessions) >= settings.max_sessions:
            oldest = min(_sessions, key=lambda s: _sessions[s][1])
            ended = _sessions.pop(oldest, None)
            if ended:
                _record_visit(ended[0], ended[1])

        new_id = uuid.uuid4().hex
        _sessions[new_id] = (Session(use_classifier=settings.use_classifier), now)
        return new_id, _sessions[new_id][0]


def rate_limited(ip: str, limit: int | None = None) -> bool:
    """Sliding-window per-IP limit, with the table itself bounded.

    The table used to grow for every IP ever seen and was never pruned: a slow
    memory leak in ordinary traffic, and something an attacker rotating source
    addresses could accelerate. Two defences now:

      - an IP whose window has emptied is dropped entirely
      - past `max_tracked_ips`, the least recently active entries go

    Dropping an entry forgives that IP's past requests, so WHICH entry is
    dropped is a security decision, not housekeeping. An earlier version
    evicted the least recently seen, and that was exploitable: an IP making
    steady requests is "less recent" than a burst of churn from other
    addresses, so an attacker could keep their own history swept away by
    generating traffic from elsewhere. Measured -- they were never limited at
    all across 40 rounds.

    Eviction is therefore by REQUEST COUNT, fewest first. The addresses
    closest to the limit are the last to be forgotten, which is exactly
    backwards from what an attacker wants.
    """
    now = time.time()
    with _state_lock:
        window = _requests_by_ip[ip]
        while window and now - window[0] > settings.rate_limit_window_seconds:
            window.popleft()

        if len(window) >= (limit if limit is not None else settings.rate_limit_requests):
            return True
        window.append(now)

        if len(_requests_by_ip) > settings.max_tracked_ips:
            _prune_ip_table(now)
        return False


def _prune_ip_table(now: float) -> None:
    """Drop expired windows, then the QUIETEST entries if still over the cap.

    Expired entries are free to drop: their window has aged out, so they were
    going to be forgiven on the next request anyway.

    Beyond that, eviction order is by how many requests the address has in
    flight, fewest first. Never by recency -- see rate_limited() for the
    attack that enables.
    """
    # Caller holds _state_lock. list() the keys anyway -- see get_session.
    expired = [
        addr for addr in list(_requests_by_ip)
        if not _requests_by_ip[addr]
        or now - _requests_by_ip[addr][-1] > settings.rate_limit_window_seconds
    ]
    for addr in expired:
        _requests_by_ip.pop(addr, None)

    if len(_requests_by_ip) > settings.max_tracked_ips:
        quietest = sorted(
            _requests_by_ip,
            key=lambda a: (len(_requests_by_ip[a]), _requests_by_ip[a][-1]),
        )
        for addr in quietest[: len(_requests_by_ip) - settings.max_tracked_ips]:
            _requests_by_ip.pop(addr, None)


_address_in_flight: dict[str, int] = defaultdict(int)
_address_answers: dict[str, deque[float]] = defaultdict(deque)
ADDRESS_WINDOW_SECONDS = 3600


def address_over_limit(ip: str) -> bool:
    """Has this address already got its share of the GPU?

    Two limits, both ending in a quick answer, never an error:
      * answers in progress at once (WILLO_ADDRESS_IN_FLIGHT), so a script
        sending in parallel cannot hold every slot;
      * model answers in the last hour (WILLO_ADDRESS_HOURLY_ANSWERS), so a
        patient script cannot take the GPU's whole afternoon.
    """
    now = time.time()
    with _state_lock:
        if _address_in_flight.get(ip, 0) >= settings.address_in_flight:
            return True
        window = _address_answers.get(ip)
        if window is not None:
            while window and now - window[0] > ADDRESS_WINDOW_SECONDS:
                window.popleft()
            if not window:
                _address_answers.pop(ip, None)
            elif len(window) >= settings.address_hourly_answers:
                return True
    return False


def address_reserve(ip: str) -> None:
    """A place among this address's answers in progress, held from admission."""
    with _state_lock:
        _address_in_flight[ip] += 1


def address_release(ip: str) -> None:
    with _state_lock:
        _address_in_flight[ip] -= 1
        if _address_in_flight[ip] <= 0:
            _address_in_flight.pop(ip, None)


def address_answer_started(ip: str) -> None:
    """A model answer counted against this address's hourly budget."""
    with _state_lock:
        _address_answers[ip].append(time.time())
        if len(_address_answers) > settings.max_tracked_ips:
            # Forget the addresses with the fewest answers first: never by
            # recency (see rate_limited() for why).
            for quiet in sorted(_address_answers, key=lambda a: len(_address_answers[a]))[
                    : len(_address_answers) - settings.max_tracked_ips]:
                _address_answers.pop(quiet, None)


def claim_daily_slot() -> bool:
    """Atomically check the cap AND claim a place under it.

    Checking and counting have to be one operation. They used to be two, with
    the model call in between -- so every request in flight had passed the
    check before any of them had incremented, and the threadpool allows forty
    at once. The cap could be overshot by roughly that many.

    A claim is refunded when the answer turns out not to count (see
    refund_daily_slot), so the counter still means "questions answered today"
    rather than "questions attempted".
    """
    with _state_lock:
        today = date.today()
        if _daily["date"] != today:
            _daily.update(date=today, count=0)
        if _daily["count"] >= settings.daily_question_cap:
            return True          # over the cap
        _daily["count"] += 1
        return False


def refund_daily_slot() -> None:
    """Give back a claimed slot: crisis and refusal answers do not count."""
    with _state_lock:
        _daily["count"] = max(0, _daily["count"] - 1)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    # Opaque, server-issued. A client that sends none gets a new session.
    session_id: str | None = None
    # The page the reader is on. Optional: a client that omits it loses only
    # the freshness nicety. Used to avoid the worst answer Will-O can give --
    # "Willow has not covered that" about the article on the reader's screen.
    page_url: str | None = None
    # "Search instead for ...": search the words exactly as typed, with no
    # spelling correction. Sent by the widget's link under a corrected answer.
    exact: bool = False
    # A random id the widget makes per question, so it can ask /progress
    # which stage the answer has reached. Optional; carries nothing else.
    progress_id: str | None = Field(default=None, max_length=40, pattern=r"^[A-Za-z0-9_-]+$")
    # The conversation's memory as the last answer handed it over, signed.
    # Lets a restarted server carry on the conversation. See
    # service/session_memory.py.
    memory: str | None = Field(default=None, max_length=session_memory.MAX_CHARS)


class AskResponse(BaseModel):
    answer: str
    # Signed memory for the widget to send back with the next question; ""
    # after a crisis. Opaque to the client.
    memory: str = ""
    # A topic reading list (kind "topic"): [{label, items: [{url, title,
    # published}]}]. Empty otherwise. See willo/topics.py.
    groups: list[dict] = []
    # Reader's word -> the word searched instead ("Showing results for"),
    # so the client can offer "Search instead for <reader's word>".
    corrected: dict = {}
    # True when this was a quick answer: the model held back because the GPU
    # was full or a limit was reached (willo/load.py). A client may show a
    # short "busy right now" note; the answer itself is complete as it is.
    quick: bool = False
    # crisis | courtesy | recent | refusal | not_covered | generated | withheld
    kind: str
    session_id: str
    citations: list[str] = []
    # The same citations as {url, title}, so a client can label a link with the
    # published headline instead of reconstructing one from the URL slug. Added
    # alongside `citations` rather than replacing it: an older widget cached in
    # a reader's browser keeps working, and `title` may be "" when the index
    # has no headline, which a client must handle anyway.
    sources: list[dict] = []
    videos: list[dict] = []
    # False when the reader's page is newer than the index.
    page_indexed: bool = True
    # True when the pipeline halted before any model call: the client may want
    # to present a crisis card differently from an ordinary answer.
    halted: bool = False
    # {label, question} for the prompt the client parks in its input box, or
    # null when there is nothing honest to offer. `label` is what the reader
    # sees; `question` is what the client must send if they accept it. A
    # client that renders `label` as the question sends text retrieval cannot
    # work with, so send `question`. Always null after a crisis reply.
    suggestion: dict | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not Path(DB_PATH).exists():
        log.error("no index at %s -- run scripts/update.py before serving", DB_PATH)
    else:
        log.info("index found at %s", DB_PATH)

    # Load the embedding model now rather than on the first question. Measured
    # in the browser: the first reader waited ~18 seconds while 130MB of
    # weights loaded, every subsequent one under a second. Paying that cost at
    # boot moves it off the reader and onto the deploy.
    try:
        from willo import embeddings

        if embeddings.is_available():
            embeddings.get_model()
            log.info("embedding model warm")
    except Exception as exc:  # noqa: BLE001 -- a cold model is slow, not fatal
        log.warning("could not preload embedding model: %s", exc)
    # The fine-tuned classifier too, and Ollama's 8B: each cost the first
    # reader after a restart several seconds (profiled 2026-10-22).
    try:
        from willo import intent_model, llm as _llm
        intent_model.probabilities("warm up")
        _llm.generate("Reply OK.", "OK", max_tokens=2)
        log.info("classifier and model warm")
    except Exception as exc:  # noqa: BLE001
        log.warning("could not preload the classifier or model: %s", exc)
    log.info("origins=%s classifier=%s daily_cap=%s",
             settings.allowed_origins, settings.use_classifier,
             settings.daily_question_cap)
    stop = threading.Event()
    threading.Thread(target=_visit_sweeper, args=(stop,), daemon=True,
                     name="visit-sweeper").start()
    yield
    stop.set()
    # Every open visit is over when the server stops; record them rather than
    # lose them. A restart used to erase every visit in progress.
    try:
        with _state_lock:
            for session, seen in list(_sessions.values()):
                _record_visit(session, seen)
    except Exception as exc:                  # noqa: BLE001
        log.warning("could not record open visits at shutdown: %s", exc)
    _sessions.clear()


app = FastAPI(
    title="Will-O",
    description="A guide to Willow Health Media's published work.",
    version="0.1.0",
    lifespan=lifespan,
    # OFF by default. The interactive docs enumerate every route, field and
    # limit to anyone who finds them -- a map of the guardrails, handed to the
    # people most interested in the map. That was fine while this ran on a
    # laptop; it is a public endpoint now. Set WILLO_DOCS=1 to turn them back
    # on in development.
    docs_url="/docs" if settings.enable_docs else None,
    redoc_url="/redoc" if settings.enable_docs else None,
    openapi_url="/openapi.json" if settings.enable_docs else None,
)

# Registered BEFORE the CORS middleware on purpose: Starlette wraps later
# middleware around earlier, so CORS stays outermost and a 401 from here
# still carries CORS headers. The other way round, a browser could not
# read the refusal and testers saw "not reachable" for a wrong passcode.
#
# Paths a newsroom tester needs the passcode for. /health stays open so the
# monitor and RUN-WILLO.cmd's readiness check need no secret.
_TESTER_PATHS = ("/ask", "/suggestion", "/coverage", "/feedback", "/progress")


@app.middleware("http")
async def tester_gate(request: Request, call_next):
    """The newsroom-test passcode, when one is set (settings.tester_code).

    This is a door for an office test, not authentication: it keeps a
    colleague's forwarded link from spending this PC's GPU on strangers.
    Preflight (OPTIONS) passes, or the browser could never send the header.
    """
    if (settings.tester_code and request.method != "OPTIONS"
            and request.url.path in _TESTER_PATHS):
        supplied = request.headers.get("X-Willo-Tester-Code", "")
        if not compare_digest(supplied.encode(), settings.tester_code.encode()):
            return JSONResponse(status_code=status.HTTP_401_UNAUTHORIZED,
                                content={"detail": "This is the newsroom test of "
                                                   "Will-O. Enter the tester passcode."})
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,   # no cookies: the session id is an opaque token
    allow_methods=["POST", "GET"],
    # X-Willo-Session carries the session id for /suggestion. In a header
    # rather than the query string because URLs are written to every access
    # log on the way -- uvicorn's, nginx's, any proxy's -- and a session id in
    # a log line is a session anyone with log access can resume.
    allow_headers=["Content-Type", "X-Willo-Session", "X-Willo-Tester-Code"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Headers every response carries, whatever produced it.

    The API returns JSON to a widget and nothing else, so these cost nothing
    and close doors it never needed open:

      nosniff          a browser must not reinterpret a JSON answer as HTML or
                       script because some text inside it looks like markup --
                       answers quote reader questions, and readers type anything.
      no-store         an answer is per-reader and may echo their question; no
                       shared cache or proxy should keep a copy.
      frame / CSP      the API is never meant to render in a page, so nothing
                       may frame it and nothing in a response may load.
      no-referrer      a request made from an article page does not need to
                       announce which article to anything downstream.
    """
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Content-Security-Policy",
                                "default-src 'none'; frame-ancestors 'none'")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


# A corpus older than this means the nightly update has not run. Two days
# rather than one: a single missed night is a blip, two is a broken cron.
STALE_AFTER_DAYS = 2


@app.get("/health", response_model=None)
def health(request: Request) -> dict | JSONResponse:
    """Liveness, plus the things that fail SILENTLY.

    Everything here exists because it is invisible otherwise. A monitor that
    only checks "does the port answer" would report green while the corpus is
    a month stale, reranking is off, and every answer is being withheld.
    """
    # Cheap, but not free: it touches SQLite and the vector metadata on every
    # call, and it is the one route an uptime monitor hits forever. The limit
    # is generous enough for a monitor polling every few seconds and still
    # bounds what an anonymous caller can cost.
    client_ip = request.client.host if request.client else "unknown"
    if rate_limited(client_ip, limit=settings.health_rate_limit):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": "Too many requests."},
        )

    index_exists = Path(DB_PATH).exists()

    newest = retrieve.indexed_through() if index_exists else None
    age_days = None
    if newest:
        try:
            age_days = (date.today() - date.fromisoformat(newest)).days
        except ValueError:
            age_days = None

    total = sum(_answers.values())
    withheld = _answers.get("withheld", 0)

    problems = []
    if not index_exists:
        problems.append("no index")
    if age_days is not None and age_days > STALE_AFTER_DAYS:
        problems.append(f"corpus {age_days}d old -- has scripts/update.py run?")
    # Computed ONCE: is_available() fingerprints the entire chunks table
    # (COUNT + SUM(LENGTH(text)) over 4,000 rows), and this endpoint used to
    # call it twice per request -- on the one route with no rate limit.
    reranking = index_exists and embeddings.is_available()
    if not reranking and index_exists:
        problems.append("semantic reranking off (stale vectors or missing dependency)")
    # The model itself. Without this, /health said "ok" all morning on
    # 2026-10-22 while Ollama was down after updating itself, and every
    # written answer failed. One small request (3 s timeout).
    if not llm.is_available():
        problems.append(f"model unreachable ({llm.describe()}) -- is Ollama running?")
    # Only meaningful once there is traffic to judge.
    if total >= 20 and withheld / total > 0.25:
        # The cause depends on where the model runs. On a cloud provider a
        # dead key or lapsed billing turns every answer into "withheld". On
        # the local model there is no key: a high rate means the safety
        # checks are holding answers back (the 2026-10-14 simulation set this
        # off, and the dashboard told the newsroom to check a key that does
        # not exist).
        if llm.provider() == "ollama":
            problems.append(f"{withheld}/{total} answers withheld by the safety checks "
                            "-- see the Editorial tab")
        else:
            problems.append(f"{withheld}/{total} answers withheld -- check the API key")
    if _daily["count"] >= settings.daily_question_cap:
        problems.append("daily cap reached")

    # Public half: everything an uptime monitor needs, and nothing that tells
    # a stranger how much traffic the newsroom gets.
    body = {
        "status": "ok" if not problems else "degraded",
        "problems": problems,
        "index": index_exists,
        "corpus_newest": newest,
        "corpus_age_days": age_days,
        "reranking": reranking,
    }

    # Operational detail -- session counts, questions answered today, the
    # answer mix -- is business intelligence, not liveness. It is withheld
    # unless WILLO_HEALTH_TOKEN is configured AND supplied. Secure by default:
    # with no token set, nobody gets the numbers, including us.
    supplied = request.headers.get("x-willo-health-token", "")
    if settings.health_token and compare_digest(supplied, settings.health_token):
        # dict(_answers) copies while another thread may be adding the first
        # entry for a new answer kind, which is the same iteration hazard as
        # everywhere else in this module. Counting is cheap; hold the lock.
        with _state_lock:
            body.update({
                "sessions": len(_sessions),
                "questions_today": _daily["count"],
                "daily_cap": settings.daily_question_cap,
                "answers_by_kind": dict(_answers),
                "tracked_ips": len(_requests_by_ip),
            })
    elif not settings.health_token:
        body["detail"] = ("set WILLO_HEALTH_TOKEN and send it as "
                          "X-Willo-Health-Token to see traffic counters")
    return body


# response_model=None: the handler returns either a dict or a JSONResponse
# (on rate limit), and FastAPI cannot build a schema from that union.
@app.get("/coverage", response_model=None)
def coverage(request: Request, url: str = "") -> dict | JSONResponse:
    """Does the index hold this page, and how fresh is it overall?

    Exists for clients that want to decide something BEFORE the reader asks --
    notably hiding the launcher on an article too new to be indexed.

    Note the cost: using this to hide means one request per page view, for
    every reader, including the large majority who never open the panel.
    Passing `page_url` on /ask instead is free, because that request was
    happening anyway -- it just cannot hide anything, since by then the
    launcher is already on screen.
    """
    client_ip = request.client.host if request.client else "unknown"
    # Looser than /ask because a reader browsing the site legitimately hits
    # this once per article, but not unlimited: it was the only unprotected
    # endpoint and it touches SQLite on every call.
    if rate_limited(client_ip, limit=settings.coverage_rate_limit):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": "Too many requests."},
        )
    # Cap the input: this value is only ever compared against indexed URLs.
    url = (url or "")[:500]
    return {
        "indexed": retrieve.is_indexed(url) if url else False,
        "indexed_through": retrieve.indexed_through(),
    }


@app.get("/suggestion", response_model=None)
def opening_suggestion(request: Request, page_url: str = "",
                       x_willo_session: str | None = Header(default=None)
                       ) -> dict | JSONResponse:
    """The prompt to park in the input box BEFORE the reader asks anything.

    /ask returns the next suggestion with every answer, so this is only for
    the first one -- the empty box a reader is looking at when the panel
    opens. On an indexed article it offers the finding in that piece; anywhere
    else it offers the newest reporting.

    Rate-limited like /coverage rather than /ask: it is one cheap index read
    per panel opening, and a reader who opens and closes the widget twice
    should not be spending their question budget on an empty box.
    """
    client_ip = request.client.host if request.client else "unknown"
    if rate_limited(client_ip, limit=settings.coverage_rate_limit):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": "Too many requests."},
        )
    # With a session id, rewrite the offer that session was last given in
    # better words. The model call costs ~2.5s against Qwen3-8B, which is
    # exactly why it is HERE and not in /ask: the answer goes out immediately
    # with a plain label, and the client asks for the better one afterwards.
    # Nobody waits on a suggestion.
    session_id = (x_willo_session or "").strip()[:64]
    if session_id:
        with _state_lock:
            entry = _sessions.get(session_id)
        if entry:
            session = entry[0]
            pending = getattr(session, "last_suggestion", None)
            if pending and pending.get("kind") == "did_you_mean":
                # "Did you mean cancer?" is exact wording, not a label to
                # rewrite in nicer words.
                return {"suggestion": pending}
            if pending:
                return {"suggestion": suggest.polish(
                    pending, getattr(session, "last_led_with", ""))}
        # An unknown or expired session falls through to the opening offer
        # rather than erroring: the reader just gets a general invitation.

    try:
        return {"suggestion": suggest.opening((page_url or "")[:500] or None)}
    except Exception as exc:
        # An empty input box is a working widget. This endpoint must never be
        # the reason a reader cannot open the panel.
        log.warning("opening suggestion unavailable: %s", exc)
        return {"suggestion": None}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse | JSONResponse:
    client_ip = request.client.host if request.client else "unknown"

    question = payload.question.strip()
    if len(question) > settings.max_question_chars:
        return JSONResponse(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            content={"detail": f"Questions are limited to "
                               f"{settings.max_question_chars} characters."},
        )

    session_id, session = get_session(payload.session_id, payload.memory)

    # NEVER limited, queued or shed: a crisis message. Someone saying they
    # want to die is answered from fixed copy in under a millisecond, and must
    # not wait behind other readers or be told anything is busy. crisis.detect
    # is the same check session.ask() runs first, so the two cannot disagree.
    # (Until 2026-10-14 the rate limit ran first, so a rate-limited reader in
    # crisis was told "Too many questions just now".)
    gated = crisis.detect(question) is None

    # Every limit below ends in a QUICK answer -- Willow's reporting as links,
    # no model (willo/load.py) -- never in an error. A limit exists to protect
    # the GPU and everyone else's answers, not to turn a reader away, and the
    # readers who hit them are mostly genuine: Kenyan mobile networks put many
    # customers behind one public address, so a per-address limit is shared
    # by strangers.
    shed_reason = None
    if gated:
        if rate_limited(client_ip):
            # The backstop for scripts (WILLO_RATE_LIMIT, generous by default).
            shed_reason = "address_limit"
        elif rate_limited("session:" + session_id, settings.session_rate_limit):
            # The everyday limit, per conversation, so readers who share an
            # address do not share an allowance.
            shed_reason = "session_limit"
        elif getattr(session, "answering", False):
            # One model answer per conversation at a time: a script firing
            # questions in parallel from one session cannot take every slot.
            shed_reason = "in_flight"
        elif address_over_limit(client_ip):
            # Per ADDRESS, because a script starts a new conversation for
            # every question: in the 2026-10-14 simulation one did, got 40
            # model answers, and no limit noticed. Generous enough for many
            # readers behind one mobile-network address.
            shed_reason = "address_budget"
        elif load.overloaded(settings.max_answer_queue):
            shed_reason = "busy"
        else:
            # A wait that cannot end in a slot is not worth sitting through:
            # in the simulation six readers waited the full 20 s for links
            # they could have had at once. See load.predicted_wait().
            expected = load.predicted_wait()
            if expected is not None and expected > settings.answer_queue_seconds:
                shed_reason = "busy_predicted"

    holding_slot = False
    claimed_daily = False
    reserved = False
    if gated and shed_reason is None:
        # Counted from admission, not from getting a slot: counted only once
        # answering, four parallel questions from one address all passed the
        # check together and then simply queued (2026-10-21 test).
        address_reserve(client_ip)
        reserved = True
        load.waiting_started()
        try:
            holding_slot = _answer_gate.acquire(timeout=settings.answer_queue_seconds)
        finally:
            load.waiting_ended()
        if not holding_slot:
            shed_reason = "busy"
        elif claim_daily_slot():
            # The day's model answers are spent. The service carries on with
            # quick answers instead of shutting until midnight -- a script or
            # a spike can no longer switch Will-O off for everyone.
            log.warning("daily cap reached (%s); quick answers until midnight",
                        settings.daily_question_cap)
            _answer_gate.release()
            holding_slot = False
            shed_reason = "daily_cap"
        else:
            claimed_daily = True
            load.answer_started()
            session.answering = True
            address_answer_started(client_ip)
        if not holding_slot:
            address_release(client_ip)
            reserved = False
    shed = shed_reason is not None
    if shed:
        log.warning("quick answer (%s; %s)", shed_reason, load.snapshot())

    try:
        started = time.perf_counter()
        if shed:
            result = session.quick(question, page_url=payload.page_url)
        else:
            if payload.progress_id:
                pid = payload.progress_id
                session.on_stage = lambda stage: _set_progress(pid, stage)
            result = session.ask(question, page_url=payload.page_url, exact=payload.exact)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
    except Exception:
        # Never leak an internal error to a reader: a stack trace can disclose
        # paths, versions and prompt text. Log it fully, return nothing.
        # The slot was claimed before the attempt; a failed answer gives it back.
        if claimed_daily:
            refund_daily_slot()
        log.exception("unhandled error answering a question")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Something went wrong. "
                               "Our reporting is at willowhealthmedia.org."},
        )
    finally:
        # Released however the answer ended -- returned, raised, or refused.
        # A slot leaked on an exception would shrink capacity permanently,
        # one error at a time, until the service refused everyone.
        if holding_slot:
            _answer_gate.release()
            load.answer_ended(time.perf_counter() - started)
            session.answering = False
        if reserved:
            address_release(client_ip)
        session.on_stage = None
        if payload.progress_id:
            _clear_progress(payload.progress_id)

    # The watcher's cache-warming questions are not a reader's, and not
    # counted toward /health's withheld rate: it asks the same three newest
    # headlines after every update, so one hard headline counted again each
    # time and set "degraded" with no reader affected (13 of 36, 2026-11-19).
    warming = request.headers.get("X-Willo-Warm") == "1"
    if not warming:
        with _state_lock:
            _answers[result.kind] += 1
    # The slot was claimed at admission. Crisis and refusal answers never
    # reached the model, so they are handed back.
    if claimed_daily and result.kind in {"crisis", "refusal"}:
        refund_daily_slot()

    # Logging, with the privacy rules from this module's docstring.
    sensitive = result.kind == "crisis" or result.intent in {"secure_leak"}
    if sensitive:
        log.info("kind=%s intent=%s [question withheld from logs]",
                 result.kind, result.intent)
    elif result.kind == "not_covered" and settings.log_uncovered_queries:
        log.info("kind=not_covered reason=%r q=%r",
                 result.coverage_reason, redact(question))
    else:
        log.info("kind=%s intent=%s citations=%d q=%r",
                 result.kind, result.intent, len(result.citations), redact(question, 120))

    if result.violations and result.kind == "withheld":
        log.warning("withheld after checks: %s", result.violations[:2])

    # The durable record. Same privacy rules as the stdout log above, applied
    # again here rather than inherited, because this one survives: a file that
    # outlives the process must not be able to be laxer than the line that
    # scrolled past.
    event = {
        "kind": result.kind,
        "intent": result.intent,
        "citations": len(result.citations),
        "ms": elapsed_ms,
        "turn": session.turns,
        "page_indexed": result.page_indexed,
        "reasoned": getattr(result, "reasoned", False),
        "cached": getattr(result, "cached", False),
        # Answered under overload, with the model held back. The dashboard's
        # count of these is the sign the GPU is too small for the audience --
        # what the "try again" count used to show.
        "shed": shed,
        # Why: busy | address_limit | session_limit | in_flight | daily_cap.
        "shed_reason": shed_reason,
    }
    if not sensitive:
        # Which pieces the archive is actually being used for. Article URLs
        # are public addresses, not reader data.
        event["cited"] = result.citations[:3]
        if result.kind == "not_covered":
            event["reason"] = result.coverage_reason
            if settings.log_uncovered_queries:
                # The one place reader text is kept, and the reason the file
                # is worth reading: these are the questions Willow has no
                # answer for, which is a story list written by the audience.
                event["q"] = redact(question, 160)
        if result.kind == "withheld":
            # The violation NAMES, not the offending text -- the text is the
            # answer that was refused, and some of it is the reader's own
            # words reflected back.
            event["violations"] = [v.split(" -- ")[0].split(":")[0]
                                   for v in result.violations[:3]]
        if result.regenerated:
            event["regenerated"] = True
    telemetry.record(event)
    # The anonymous transcript, for reviewing answers: no IP, no session id,
    # redacted, crisis text never kept. See service/conversations.py.
    # The watcher's cache-warming questions are not a reader's.
    if request.headers.get("X-Willo-Warm") != "1":
        conversations.record(session_id, session.turns, question, result, shed, payload.page_url)

    return AskResponse(
        answer=result.text,
        kind=result.kind,
        session_id=session_id,
        citations=result.citations,
        sources=result.sources,
        videos=result.videos,
        page_indexed=result.page_indexed,
        halted=result.kind == "crisis",
        suggestion=result.suggestion,
        quick=shed,
        groups=result.groups,
        corrected=getattr(result, "corrected", {}) or {},
        # The conversation's memory, kept by the widget. None after a crisis.
        memory="" if result.kind == "crisis" else session_memory.seal(session_id, session),
    )


# ---------------------------------------------------------------------------
# Progress, for the widget's status line
# ---------------------------------------------------------------------------
# The answer still arrives whole and checked; this only says which stage it
# has reached, so a 10-second wait does not look frozen (2026-10-23). The
# alternative, streaming the model's words, would show readers text before
# the checks had judged it. Keyed by a random id the widget makes per
# question; holds a stage name and a time, nothing about the reader.
_progress: dict[str, tuple[str, float]] = {}
_progress_lock = threading.Lock()
PROGRESS_KEEP_SECONDS = 300


def _set_progress(pid: str, stage: str) -> None:
    now = time.time()
    with _progress_lock:
        for stale in [k for k, (_, t) in _progress.items() if now - t > PROGRESS_KEEP_SECONDS]:
            _progress.pop(stale, None)
        _progress[pid] = (stage, now)


def _clear_progress(pid: str) -> None:
    with _progress_lock:
        _progress.pop(pid, None)


@app.get("/progress")
def progress(id: str = "") -> dict:
    """The stage one question has reached: searching, writing, checking, or
    empty when it has not started or has finished."""
    with _progress_lock:
        stage = _progress.get(id[:40], ("", 0.0))[0]
    return {"stage": stage}


# ---------------------------------------------------------------------------
# Newsroom feedback
# ---------------------------------------------------------------------------
# On only during the newsroom test (settings.tester_code), because a rating
# is stored WITH the question and answer it rates: that is what makes it
# useful to the people fixing Will-O, and it is why readers' questions are
# not stored this way in production. One JSON line per rating, appended; a
# comment sent after the thumbs is a second line with the same id, and the
# dashboard keeps the last.
FEEDBACK_PATH = telemetry.LOG_DIR / "feedback.jsonl"
_feedback_lock = threading.Lock()


class FeedbackRequest(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    # up / down rate one answer; note is a general comment from the test page.
    rating: str = Field(pattern="^(up|down|note)$")
    question: str = Field(default="", max_length=1000)
    answer: str = Field(default="", max_length=4000)
    kind: str = Field(default="", max_length=40)
    comment: str = Field(default="", max_length=1000)
    tester: str = Field(default="", max_length=60)
    page_url: str = Field(default="", max_length=500)
    session_id: str | None = None


@app.post("/feedback", response_model=None)
def feedback(payload: FeedbackRequest, request: Request) -> dict | JSONResponse:
    if not settings.tester_code:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND,
                            content={"detail": "Not Found"})
    client_ip = request.client.host if request.client else "unknown"
    if rate_limited(client_ip):
        return JSONResponse(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            content={"detail": "Too much feedback at once."})
    row = payload.model_dump(exclude={"session_id"})
    row["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    # The control-character strip only: a tester's comment is kept whole.
    row = {k: _CONTROL.sub(" ", v) if isinstance(v, str) else v for k, v in row.items()}
    with _feedback_lock:
        FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True}
