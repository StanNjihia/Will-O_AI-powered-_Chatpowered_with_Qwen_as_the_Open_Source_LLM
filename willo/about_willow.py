"""Questions about Willow itself, not about a health subject.

"What goes on in Willow's data centre" was searched as the words "data" and
"centre" and answered with a piece on biometric data protection (2026-10-23).
Data Centre is a SECTION of Willow's site. The family is every question about
Willow rather than about health:

    section()            Willow's sections and series: Data Centre, White Coat
                         Diaries, Willow TV, the podcasts, Fact Check &
                         Explainers, Opinions, Photo Essays... answered by
                         code from the sections the site files each piece
                         under, newest first
    asks_about_willow()  Willow as an organisation: who it is, its team, its
                         board, how to contact, support or republish it.
                         Answered from Willow's own pages (Who We Are, Team,
                         Contact Us...), searched on their own

Will-O itself ("what can you do?", "are you a bot?") is small talk: see
smalltalk.Courtesy.ABOUT_ME.

The sections are read from the index, not listed here, so a section the
newsroom adds tomorrow is recognised tomorrow.
"""

from __future__ import annotations

import functools
import json
import re
import sqlite3
from contextlib import closing

from willo import retrieve
from willo import words as _words

# Words that carry nothing of a section's name.
_FILLER = {"the", "of", "and", "in", "willow", "on", "a"}

# The section is named as a place on the site, in so many words...
_SECTION_WORD = re.compile(
    r"\b(?:section|series|segment|column|page|category|corner|desk|hub|show)s?\b", re.I)
# ...or the question asks what is IN it...
_INSIDE = re.compile(
    r"\b(?:what\s+goes\s+on\s+in|what(?:'|’)?s\s+in|what\s+is\s+in|inside|"
    r"(?:anything|something|what(?:'|’)?s)\s+new\s+(?:in|on|from)|latest\s+(?:in|from)|"
    r"what\s+(?:do|does)\s+(?:you|willow)\s+(?:have|post|put)\s+(?:in|on))\b", re.I)
# ...or it is mostly the section's name, said as Willow's ("your podcasts",
# "Willow's opinion pieces", "show me the photo essays").
_OWNED = re.compile(r"\b(?:willow(?:'|’)?s?|your|the|show\s+me)\b", re.I)
# A question about what Willow REPORTED is a reporting question, whatever
# section name it shares a word with: "What has Willow reported about
# women's health?" must stay one.
_REPORTING = re.compile(
    r"\b(?:report(?:ed|ing|s)?|publish(?:ed|es)?|cover(?:ed|s)?|written|wrote|says?|said|"
    r"found|tell\s+me\s+about|explain|what\s+about)\b", re.I)


def _norm(text: str) -> list[str]:
    """Roots of the words, British and American spellings alike."""
    out = []
    for w in _words.index_tokens(text):
        w = re.sub(r"tre$", "ter", w)          # centre / center, theatre / theater
        out.append(_words.root(w).rstrip("s") or w)
    return out


@functools.lru_cache(maxsize=1)
def _sections() -> dict[str, int]:
    """Every section the site files pieces under, with how many it holds."""
    counts: dict[str, int] = {}
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        for (beats,) in conn.execute("SELECT beats FROM documents WHERE doc_type != 'pages'"):
            for b in json.loads(beats or "[]"):
                counts[b] = counts.get(b, 0) + 1
    return {b: n for b, n in counts.items() if n >= 3}


def _distinctive(section: str) -> list[str]:
    return [w for w in _norm(section) if w not in _FILLER]


def section(question: str) -> str | None:
    """The Willow section a question asks about, or None."""
    q = question or ""
    asked = _norm(q)
    best, best_len = None, 0
    for name in _sections():
        need = _distinctive(name)
        if not need:
            continue
        # A long name may be shortened by its last word: "fact checks" is
        # Fact Check & Explainers, "World Health Assembly" the 2025 one.
        required = need if len(need) < 3 else need[:-1]
        if all(w in asked for w in required) and len(required) > best_len:
            best, best_len = name, len(required)
    if best is None:
        return None
    framed_as_place = bool(_SECTION_WORD.search(q) or _INSIDE.search(q))
    if _REPORTING.search(q) and not framed_as_place:
        return None
    if framed_as_place:
        return best
    # "Willow's opinion pieces": owned, and the section's name is most of it.
    content = [t for t in retrieve.content_terms(q) if t not in {"latest", "new", "show"}]
    named = set(_distinctive(best))
    covered = sum(1 for t in content if _norm(t) and _norm(t)[0] in named)
    if _OWNED.search(q) and content and covered / len(content) >= 0.5:
        return best
    return None


def listing(name: str, limit: int = 4) -> tuple[str, list[dict]] | None:
    """(lead, newest pieces) for one section, or None if it is empty."""
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        rows = conn.execute(
            "SELECT url, title, published, beats FROM documents "
            "WHERE doc_type != 'pages' AND url IS NOT NULL AND url != '' "
            "ORDER BY published DESC").fetchall()
    pieces, seen = [], set()
    for url, title, published, beats in rows:
        if name in json.loads(beats or "[]") and url not in seen:
            seen.add(url)
            pieces.append({"url": url, "title": title or "", "published": (published or "")[:10]})
    if not pieces:
        return None
    months = ["January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December"]

    def month(iso: str) -> str:
        return f"{months[int(iso[5:7]) - 1]} {iso[:4]}" if len(iso) >= 7 and iso[5:7].isdigit() else ""

    dated = [p["published"] for p in pieces if p["published"]]
    span = ""
    if dated:
        first, last = month(min(dated)), month(max(dated))
        span = f", in {last}" if first == last else f", from {first} to {last}"
    n = len(pieces)
    lead = (f"{name} is a section of Willow's site. Willow has filed "
            f"{n} {'piece' if n == 1 else 'pieces'} under it{span}. The newest are below.")
    return lead, pieces[:limit]


# Willow the organisation: who it is, who works there, how to reach, support
# or republish it. Answered from Willow's own pages, searched on their own.
_ORG = re.compile(
    r"^\s*(?:so\s+)?(?:what|who)\s+(?:is|are)\s+willow(?:\s+health\s+media)?\s*[?.!]*\s*$"
    r"|\babout\s+willow(?:\s+health\s+media)?\s*[?.!]*\s*$"
    r"|\bwho\s+(?:runs|owns|founded|started|funds|leads|manages|edits|works\s+(?:at|for))\s+willow"
    r"|\bwillow(?:\s+health\s+media)?(?:'|’)?s?\s+(?:team|staff|journalists?|reporters?|writers?|editors?|"
    r"founders?|ceo|director|board|mission|vision|story|history|values|funders?|donors?|partners?|"
    r"newsletters?|office|address|email|phone(?:\s+number)?|contacts?|privacy|guidelines|awards?)\b"
    r"|\b(?:contact|reach|email|call|support|donate\s+to|fund|subscribe\s+to|join|work\s+(?:at|for)|"
    r"intern\s+(?:at|with)|write\s+for|pitch\s+(?:a\s+story\s+)?to)\s+willow"
    r"|\b(?:republish|re-publish|reprint|reuse)\b.*\bwillow|\bwillow\b.*\b(?:republish|re-publish|reprint|reuse)"
    r"|\bdoes\s+willow(?:\s+health\s+media)?\s+have\s+an?\s+(?:newsletter|office|app|whatsapp|team)\b",
    re.I)


def asks_about_willow(question: str) -> bool:
    """Is this a question about Willow as an organisation?"""
    return bool(_ORG.search(question or "")) or asks_about_people(question)


# The people at Willow: answered from the team pages (Team, Meet the Gang,
# Meet the Board), which the plain search ranked below Who We Are, so "Who are
# Willow's journalists?" got the mission statement (2026-10-23).
_PEOPLE = re.compile(
    r"\bwillow(?:\s+health\s+media)?(?:'|’)?s?\s+(?:journalists?|reporters?|writers?|editors?|team|staff|"
    r"people|gang|founders?|ceo|director|board|leadership)\b"
    r"|\bwho\s+(?:works?|writes?|reports?)\s+(?:at|for)\s+willow"
    r"|\bwho\s+(?:is|are|sits?)\s+on\s+willow(?:'|’)?s?\s+board"
    r"|\bwho\s+(?:runs|leads|founded|started|edits)\s+willow", re.I)
PEOPLE_PAGES_QUERY = "team gang board journalists editors staff"


def asks_about_people(question: str) -> bool:
    """Is this a question about who works at Willow?"""
    return bool(_PEOPLE.search(question or ""))


# How much a piece is read, watched or shared. Will-O has no readership
# figures, so this is not a search: "which story as more views" was searched
# for the word "views" and answered with a quote about US polling on
# Obamacare views (2026-10-23). Page views, not opinions: "the views of
# doctors on SHA" is a reporting question.
_PIECE = r"(?:stor(?:y|ies)|articles?|pieces?|videos?|posts?|reports?|podcasts?|content)"
_POPULAR = r"(?:read|viewed|watched|popular|shared|clicked|liked|visited|engaging)"
_READERSHIP = re.compile(
    rf"\b(?:most|more|least|less)\s+{_POPULAR}\b"
    rf"|\b{_PIECE}\b[^?]*\b(?:has|have|had|as|got|gets|get|with)\s+(?:the\s+)?(?:most|more|highest|biggest)\s+"
    r"(?:views|readers|reads|clicks|likes|shares|traffic|engagement|hits)\b"
    r"|\b(?:readership|page\s*views|view\s+counts?|traffic\s+(?:figures|numbers|data)|analytics|audience\s+(?:size|figures|numbers))\b"
    rf"|\bhow\s+many\s+(?:people|readers|users|visitors)\s+(?:have\s+)?(?:read|watched|viewed|visited|saw|seen)\b",
    re.I)

READERSHIP_REPLY = (
    "I don't have figures on how many people read or watch Willow's pieces, so I "
    "can't say which is most popular. I can show you Willow's latest reporting, or "
    "what it has published on any health subject.")


def asks_readership(question: str) -> bool:
    """Is this a question about how much Willow's pieces are read?"""
    return bool(_READERSHIP.search(question or ""))


__all__ = ["READERSHIP_REPLY", "asks_about_willow", "asks_readership", "listing", "section"]
