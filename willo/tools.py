"""Tools over Willow's archive, for questions five passages cannot answer.

The answering model sees about five passages, never the archive, so a
question about the archive as a whole -- how many, which ones, the latest,
everything since March -- was answered "no total number is given" or not
at all. Patching each shape with its own pattern does not scale (the
newsroom, 2026-10-22). So the model is handed tools IN THE SAME CALL it
answers with: it either answers from the passages or asks for a tool, code
runs the tool on the real archive and writes the answer. No second model
call, and shapes nobody anticipated are covered when a tool fits.

    count_pieces     how many pieces about a subject (by kind, by dates)
    list_pieces      which pieces, newest first, optionally between dates
    latest_pieces    the newest pieces, overall or on a subject
    summarise_piece  a summary request: the newsroom's dodge, the key
                     finding, the link
    crisis_support   distress the fixed rules missed (see below)

THE CHECKS ON A TOOL CALL (the "layer check"), before anything runs:
    the tool exists and its arguments parse
    the reader's words ask for what it gives: a count, a list, the latest
    a subject must be the reader's: its words appear in the question, or
        are the glossary's or the spelling correction's form of them -- so
        the model cannot invent a subject and have the archive "confirm" it
    dates are real, not in the future, and in order; "this year" is read
        against today's date, which the tool descriptions carry
A call that fails any of these is dropped and the question is answered the
ordinary way. The answers themselves are written by code from the archive,
so every figure, title and date in them is the archive's.

CRISIS stays where it was: crisis.py's fixed rules run before any model,
answer in under a millisecond, and are never overruled. crisis_support only
ADDS a net: if the model sees distress the rules missed, the reader gets the
same fixed copy. It cannot remove or delay a crisis response.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date

from willo import archive, crisis, dodges, findings, multilingual, retrieve

log = logging.getLogger(__name__)

_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]


def specs() -> list[dict]:
    """Tool definitions for the model. Built per call: they carry today's date."""
    today = date.today().isoformat()
    subject = {"type": "string", "description": "The subject, in the reader's words (e.g. 'cholera', 'men's health')."}
    kind = {"type": "string", "enum": ["any", "article", "video", "dashboard"],
            "description": "Only this kind of piece, if the reader named one."}
    dates = {"type": "string", "description": f"YYYY-MM-DD. Today is {today}; 'this year' starts {today[:4]}-01-01."}
    return [
        {"type": "function", "function": {
            "name": "count_pieces",
            "description": "How many pieces Willow has published about a subject. Use for 'how many', 'number of', 'how much has Willow covered'.",
            "parameters": {"type": "object", "properties": {"subject": subject, "kind": kind, "since": dates, "until": dates},
                           "required": ["subject"]}}},
        {"type": "function", "function": {
            "name": "list_pieces",
            "description": "List Willow's pieces about a subject, newest first, optionally between dates. Use for 'show me everything on', 'which articles', 'what did Willow publish in March'.",
            "parameters": {"type": "object", "properties": {"subject": subject, "kind": kind, "since": dates, "until": dates},
                           "required": ["subject"]}}},
        {"type": "function", "function": {
            "name": "latest_pieces",
            "description": "Willow's newest pieces, overall or on a subject. Use for 'latest', 'newest', 'most recent'.",
            "parameters": {"type": "object", "properties": {"subject": subject}}}},
        {"type": "function", "function": {
            "name": "summarise_piece",
            "description": "The reader asks for a summary, the gist, or the key points of a piece.",
            "parameters": {"type": "object", "properties": {"headline": {"type": "string"}}, "required": ["headline"]}}},
        {"type": "function", "function": {
            "name": "crisis_support",
            "description": "The reader expresses thoughts of suicide or self-harm, describes violence happening to them now, or a medical emergency happening now.",
            "parameters": {"type": "object", "properties": {"kind": {"type": "string",
                           "enum": ["self_harm", "active_violence", "medical_emergency"]}}, "required": ["kind"]}}},
    ]


@dataclass
class ToolAnswer:
    text: str
    kind: str                       # an Answer kind: "topic", "recent", "crisis", "generated"
    tool: str
    citations: list[str] = field(default_factory=list)
    titles: dict[str, str] = field(default_factory=dict)
    groups: list[dict] = field(default_factory=list)


# --- the checks on a call -----------------------------------------------------

def _subject_ok(subject: str, question: str) -> bool:
    """The subject's words are the reader's (or the glossary's or the
    spelling correction's form of them), never the model's own idea."""
    words = retrieve.content_terms(subject or "")
    if not words:
        return False
    asked = set(retrieve.content_terms(question or ""))
    synonyms = multilingual.english_equivalents()
    for w in words:
        if w in asked or synonyms.get(w, set()) & asked:
            continue
        if any(w in synonyms.get(a, set()) for a in asked):
            continue
        # A corrected misspelling: one or two letters off a word the reader typed.
        if any(len(a) > 4 and _close(a, w) for a in asked):
            continue
        return False
    return True


# The reader's words must ask for what the tool gives. Asked "What did Willow
# report about SHA?", the model called list_pieces and the reader got "Willow
# has published 135 pieces about SHA" instead of a finding (2026-10-22).
_ASKS = {
    "count_pieces": re.compile(r"\b(how many|number of|how much|how often|count|total|tally)\b", re.I),
    "list_pieces": re.compile(r"\b(everything|all (the |of )?(pieces|articles|stories|reporting|coverage|videos)|"
                              r"list|which (pieces|articles|stories|videos)|show me|"
                              r"(published|wrote|written|ran|run|covered) (in|since|between|during|this|last))\b", re.I),
    "latest_pieces": re.compile(r"\b(latest|newest|most recent|recent(ly)?|lately|new)\b", re.I),
}


def _asks_for(name: str, question: str) -> bool:
    if name == "summarise_piece":
        # Only a request for a summary gets the summary dodge. "What
        # strategies did Rwanda share with Kenya?" and "and in Mombasa?"
        # were both sent to summarise_piece (2026-10-22).
        from willo import followup, intent_model
        return followup.wants_summary(question) or intent_model.says_summary(question)
    if name == "count_pieces" and not _ABOUT_PUBLISHING.search(question or ""):
        # "How many CHPs are there in Kenya?" asks for a figure in the
        # reporting, not for Willow's pieces about CHPs; the model counted
        # pieces about 1 run in 5 (Monte Carlo, 2026-10-27). A count of
        # pieces needs pieces, or Willow's publishing, in the question.
        return False
    pattern = _ASKS.get(name)
    return pattern is None or bool(pattern.search(question or ""))


_ABOUT_PUBLISHING = re.compile(
    r"\b(stories|story|articles?|pieces?|reports|posts|videos?|features?|items|"
    r"publications|dashboards?|coverage|times|willow|you|we)\b"
    r"|\b(written|wrote|write|covered|cover|reported|report|published|publish|done|made|run|ran)\b",
    re.I)


def _close(a: str, b: str) -> bool:
    from willo import spelling
    return spelling.damerau(a, b, 2) is not None


def _date(value) -> str | None:
    if not value:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", str(value).strip())
    if not m:
        raise ValueError(f"not a date: {value!r}")
    d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return min(d, date.today()).isoformat()


def _relative_window(question: str) -> tuple[str | None, str | None] | None:
    """(since, until) for "this year", "last year", "this month", "last
    month", "in 2025", "since June"; None when the question names none."""
    q = (question or "").lower()
    today = date.today()
    if re.search(r"\bthis year\b|\bso far this year\b", q):
        return f"{today.year}-01-01", today.isoformat()
    if re.search(r"\blast year\b", q):
        return f"{today.year - 1}-01-01", f"{today.year - 1}-12-31"
    if re.search(r"\bthis month\b", q):
        return today.replace(day=1).isoformat(), today.isoformat()
    if re.search(r"\blast month\b", q):
        first = today.replace(day=1)
        prev_end = date.fromordinal(first.toordinal() - 1)
        return prev_end.replace(day=1).isoformat(), prev_end.isoformat()
    m = re.search(r"\bin (20\d\d)\b", q)
    if m:
        return f"{m.group(1)}-01-01", min(date(int(m.group(1)), 12, 31), today).isoformat()
    m = re.search(r"\bsince (" + "|".join(_MONTHS).lower() + r")\b", q)
    if m:
        month = [x.lower() for x in _MONTHS].index(m.group(1)) + 1
        year = today.year if month <= today.month else today.year - 1
        return f"{year}-{month:02d}-01", today.isoformat()
    return None


def _kind(value) -> str | None:
    return {"video": "video", "dashboard": "dashboard", "article": "posts"}.get(str(value or "").lower())


def _long(iso: str) -> str:
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", iso or "")
    return f"{int(m.group(3))} {_MONTHS[int(m.group(2)) - 1]} {m.group(1)}" if m else ""


# --- running a call ------------------------------------------------------------

def execute(call: dict, question: str, used_dodges: list[int] | None = None) -> ToolAnswer | None:
    """Run a model's tool call, or None when it fails the checks."""
    name = (call or {}).get("name", "")
    args = (call or {}).get("arguments") or {}
    try:
        if name == "crisis_support":
            try:
                kind = crisis.CrisisKind(args.get("kind", "self_harm"))
            except ValueError:
                kind = crisis.CrisisKind.SELF_HARM
            log.warning("crisis_support called by the model (rules had not fired): %s", kind.value)
            return ToolAnswer(text=crisis.build_response(kind).text, kind="crisis", tool=name)

        if name in ("count_pieces", "list_pieces", "latest_pieces"):
            subject = (args.get("subject") or "").strip()
            if name == "latest_pieces" and not subject:
                return None                     # the recency layer answers "what's latest"
            if not _asks_for(name, question):
                log.info("tool %s dropped: the question does not ask for it", name)
                return None
            if not _subject_ok(subject, question):
                log.info("tool %s dropped: subject %r is not the reader's", name, subject)
                return None
            since, until = _date(args.get("since")), _date(args.get("until"))
            # Relative dates are read from the reader's words by code: given
            # today's date, the model still sent 2025-01-01 for "this year"
            # (2026-10-22).
            relative = _relative_window(question)
            if relative:
                since, until = relative
            if since and until and since > until:
                since, until = until, since
            found = archive.count(subject, kind=_kind(args.get("kind")), since=since, until=until)
            if not found:
                return None
            return _render(name, found, since, until)

        # read_piece is gone (2026-10-22): it answered "What strategies did
        # Rwanda share with Kenya?" with one quoted sentence naming none of
        # them. What a piece says is the model's to explain, in its own words.
        if name == "summarise_piece":
            if not _asks_for(name, question):
                log.info("tool %s dropped: the question does not ask for it", name)
                return None
            headline = (args.get("headline") or "").strip() or question
            results = retrieve.search(headline, limit=3)
            if not results.covered or not results.hits:
                return None
            text, sentence = findings.fallback_text(results, headline)
            if not sentence:
                return None
            top = results.hits[0]
            text = dodges.wrap(text, top.title, used_dodges)
            return ToolAnswer(text=text, kind="generated", tool=name,
                              citations=results.ordered_urls(), titles=results.titles())
    except (ValueError, TypeError) as exc:
        log.info("tool %s dropped: bad arguments %s (%s)", name, args, exc)
        return None
    log.info("unknown tool %r dropped", name)
    return None


def _render(name: str, found: dict, since: str | None, until: str | None) -> ToolAnswer:
    about = sorted(found["about"], key=lambda d: d["published"], reverse=True)
    subject = found["subject"]
    noun = {"video": ("video", "videos"), "dashboard": ("dashboard", "dashboards"),
            "posts": ("article", "articles")}.get(found.get("kind") or "", ("piece", "pieces"))
    window = ""
    if since and until:
        window = f" between {_long(since)} and {_long(until)}"
    elif since:
        window = f" since {_long(since)}"
    elif until:
        window = f" up to {_long(until)}"
    if not about:
        return ToolAnswer(text=f"Willow hasn't published any {noun[1]} about {subject}{window}.",
                          kind="topic", tool=name)
    n = len(about)
    if name == "latest_pieces":
        lead = f"Here's Willow's latest on {subject}, newest first."
        shown = about[:4]
    elif name == "list_pieces":
        lead = (f"Willow has published {n} {noun[0] if n == 1 else noun[1]} about {subject}{window}"
                + (", newest first." if n <= 8 else f". The newest 8 are below."))
        shown = about[:8]
    else:
        lead = f"Willow has published {n} {noun[0] if n == 1 else noun[1]} about {subject}{window}."
        if found.get("passing") and not window:
            lead += f" Another {found['passing']} mention it in passing."
        lead += " The newest are below."
        shown = about[:4]
    items = [{"url": d["url"], "title": d["title"], "published": d["published"][:10]} for d in shown]
    return ToolAnswer(text=lead, kind="topic", tool=name,
                      citations=[i["url"] for i in items], titles={i["url"]: i["title"] for i in items},
                      groups=[{"label": "Newest" if name != "list_pieces" else "Pieces", "items": items}])


__all__ = ["ToolAnswer", "execute", "specs"]
