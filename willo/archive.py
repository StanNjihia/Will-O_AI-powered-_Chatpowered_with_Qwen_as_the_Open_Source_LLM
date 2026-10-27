"""Questions about the archive itself: "How many stories about cancer has Willow covered?"

The model cannot answer these: it sees the five passages retrieval hands it,
not the archive, so it looked for a sentence stating a count, found none,
and answered "Willow hasn't published a specific count of cancer-related
stories" -- true, useless, and close to implying Willow barely covers cancer
(newsroom test, 2026-10-22). Code can count. It holds the whole index, and
topics.py already tells a piece ABOUT a subject from one that mentions it in
passing (headline, or 15+ mentions per 1,000 words).

    "Willow has published 69 pieces about cancer: 53 articles, 15 videos and
     1 photo essay, from October 2024 to October 2026. Another 175 mention it
     in passing. The newest are below."

Counted by distinct address, so an article and the dashboard it carries are
one piece; site pages are navigation and are not counted. A subject the
archive never uses falls through to the ordinary answer, which says so.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from contextlib import closing

from willo import retrieve, topics

_ASKS_COUNT = re.compile(
    r"\bhow many\b[^?]*\b(stories|articles|pieces|reports|posts|videos|features|items|"
    r"publications|dashboards)\b"
    r"|\bnumber of (stories|articles|pieces|reports|videos)\b"
    r"|\bhow (much|often)\b[^?]*\b(covered|written|reported|published)\b", re.I)
_FRAMING = {"many", "much", "often", "number", "stories", "story", "articles", "pieces", "reports",
            "posts", "videos", "features", "items", "publications", "dashboards", "willow",
            "covered", "cover", "written", "published", "reported", "done",
            "has", "have", "total", "far", "ever", "you", "your",
            # "How many videos has Willow MADE on mental health?" counted
            # "made on mental health" (2026-10-22).
            "made", "make", "produced", "produce", "created", "create", "run", "ran",
            "put", "out", "released", "shared", "posted", "wrote", "write"}
_KINDS = {"posts": ("article", "articles"), "photo_essay": ("photo essay", "photo essays"),
          "video": ("video", "videos"), "dashboard": ("dashboard", "dashboards")}
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]


# The words that introduce the subject of a count: "how many stories ABOUT
# cancer", "touching ON alcohol", "MENTION diabetes". Longest first, so
# "touching on" wins over "on".
_TOPIC_WORD = re.compile(
    r"\b(?:in relation to|related to|relating to|touching on|talk(?:s|ing)? about|"
    r"about|regarding|concerning|covering|on|mention(?:s|ing|ed)?|discuss(?:es|ing|ed)?|"
    r"featuring|touching)\b", re.I)


# The time windows tools._relative_window reads, so they can be set aside.
_WINDOW = re.compile(
    r"\b(?:so\s+far\s+)?this\s+(?:year|month)\b|\blast\s+(?:year|month)\b|\bin\s+20\d\d\b|"
    r"\bsince\s+(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b", re.I)


def subject_of(question: str) -> list[str]:
    """The subject words of a count question, whatever surrounds them.

    Read from where the count is asked, so a greeting before it is not the
    subject ("Hello, how many stories about cancer..." counted "hello",
    2026-10-23), and from after the word that introduces the topic when
    there is one ("How many stories are touching on alcohol" counted
    "touching"). The newsroom's name is never the subject: "Willow Health
    Media" is dropped, but "health" in "mental health" is kept.
    """
    asked = re.sub(r"\bwillow\s+health\s+media\b", " ", question or "", flags=re.I)
    # The window is not the subject: "cholera this year" counted "year".
    asked = _WINDOW.sub(" ", asked)
    asks = _ASKS_COUNT.search(asked)
    if asks:
        asked = asked[asks.start():]
    topic = _TOPIC_WORD.search(asked)
    if topic:
        asked = asked[topic.end():]
    return [t for t in retrieve.content_terms(asked) if t not in _FRAMING]


# A request for the LIST of pieces: "What stories have we done on CS
# Duale?" was answered with one sentence about SHA (2026-10-22).
_PIECES = r"(?:stories|articles|pieces|reports|videos|features|coverage|work|posts)"
_ASKS_LIST = re.compile(
    rf"\b(?:what|which|any)\s+{_PIECES}\b[^?]*\b(?:done|published|written|wrote|ran|run|"
    r"covered|produced|made|posted|did|have|has)\b"
    rf"|\b(?:list|show\s+me|give\s+me|send\s+me)\s+(?:all\s+)?(?:of\s+)?(?:the\s+|your\s+)?{_PIECES}\b"
    rf"|\ball\s+(?:the\s+|your\s+)?{_PIECES}\s+(?:on|about|regarding)\b"
    # "show me everything Willow wrote on cholera this year" was left to the
    # model's list tool, which took it for "Show me ..." and not for "show me
    # ..." (Monte Carlo, 2026-10-27). Everything on a subject is the list.
    r"|\b(?:list|show\s+me|give\s+me|send\s+me)\s+(?:everything|all)\b[^?]{0,40}?"
    r"\b(?:on|about|regarding)\b", re.I)


def wants_list(question: str) -> bool:
    """Does the reader want the list of Willow's pieces on a subject?"""
    return bool(_ASKS_LIST.search(question or "")) and not wants_count(question)


def wants_count(question: str) -> bool:
    return bool(_ASKS_COUNT.search(question or ""))


def _month(iso: str) -> str:
    m = re.match(r"(\d{4})-(\d{2})", iso or "")
    return f"{_MONTHS[int(m.group(2)) - 1]} {m.group(1)}" if m and 1 <= int(m.group(2)) <= 12 else ""


def _plural(n: int, kind: tuple[str, str]) -> str:
    return f"{n} {kind[0] if n == 1 else kind[1]}"


def _kind_asked(question: str) -> str | None:
    """The kind of piece the reader asked to count, if they named one."""
    q = (question or "").lower()
    if re.search(r"\bvideos?\b", q):
        return "video"
    if re.search(r"\bdashboards?\b", q):
        return "dashboard"
    return None


def _as_typed(question: str, subjects: list[str]) -> str:
    """The subject as the reader wrote it: "Ebola", not "ebola"; "Men's
    health", not "Men health"."""
    if subjects:
        first, last = re.escape(subjects[0]), re.escape(subjects[-1])
        span = re.search(rf"\b{first}\w*(?:['’]s)?\b(?:.{{0,40}}?\b{last}\w*\b)?", question or "", re.I)
        if span and (len(subjects) == 1 or re.search(rf"\b{last}", span.group(0), re.I)):
            return span.group(0)
    words = []
    for t in subjects:
        m = re.search(rf"\b{re.escape(t)}\b", question or "", re.I)
        words.append(m.group(0) if m else t)
    return " ".join(words)


def count(question: str, kind: str | None = None, since: str | None = None,
          until: str | None = None) -> dict | None:
    """The archive's pieces about the question's subject, or None to answer normally.

    kind ("video", "dashboard", "posts") and since/until (YYYY-MM-DD) narrow
    it; a question naming "videos" or "dashboards" sets kind itself. Used by
    answer() and by the tools (willo/tools.py).
    """
    subjects = subject_of(question)
    if not subjects:
        return None
    if since is None and until is None:
        # "this year", "last month", "since June", read by code from the
        # reader's words, on every path. Only the model's list tool read them
        # until 2026-10-27, so "how many stories on cholera this year"
        # answered by code counted all time.
        from willo import tools             # here: tools imports archive
        window = tools._relative_window(question)
        if window:
            since, until = window
    forms = topics.forms_for(subjects)
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        freqs = retrieve.term_frequencies(conn, subjects)
        if not any(freqs.values()):
            # A word the archive never uses: for a count, the answer is none.
            return {"subject": _as_typed(question, subjects), "about": [], "passing": 0,
                    "never": True, "since": since, "until": until}
        primary = min((t for t in subjects if freqs.get(t)), key=lambda t: freqs[t])
        like = " OR ".join("lower(text) LIKE ?" for _ in forms[primary])
        rows = conn.execute(
            f"SELECT url, title, doc_type, published, text FROM chunks "
            f"WHERE url IS NOT NULL AND url != '' AND doc_type != 'pages' AND ({like}) "
            f"ORDER BY url, ordinal", [f"%{f}%" for f in forms[primary]]).fetchall()
    docs: dict[str, dict] = {}
    for url, title, dtype, published, text in rows:
        d = docs.setdefault(url, {"url": url, "title": title or "", "type": dtype,
                                  "types": set(), "published": published or "", "text": []})
        d["types"].add(dtype)
        # An article and the dashboard it carries share an address: the
        # article is the piece.
        if dtype == "posts":
            d["type"] = "posts"
        d["text"].append(text or "")
    kind = kind or _kind_asked(question)
    about, passing = [], 0
    for d in docs.values():
        if kind and kind not in d["types"]:
            continue
        if since and d["published"] and d["published"][:10] < since[:10]:
            continue
        if until and d["published"] and d["published"][:10] > until[:10]:
            continue
        title, body = d["title"].lower(), " ".join(d["text"]).lower()
        if not all(topics._count(forms[t], title + " " + body) for t in subjects):
            continue
        if topics.is_about(title, body, subjects, forms, primary):
            about.append(d)
        else:
            passing += 1
    return {"subject": _as_typed(question, subjects), "about": about, "passing": passing,
            "kind": kind, "since": since, "until": until}


def _window_words(since: str | None, until: str | None) -> str:
    """" between 1 January 2026 and 27 October 2026", as the list tool says it."""
    from willo import tools                 # here: tools imports archive
    if since and until:
        return f" between {tools._long(since)} and {tools._long(until)}"
    if since:
        return f" since {tools._long(since)}"
    if until:
        return f" up to {tools._long(until)}"
    return ""


def answer(question: str) -> tuple[str, list[dict]] | None:
    """(lead text, groups for the widget) for a count question, or None."""
    if not wants_count(question):
        return None
    found = count(question)
    if not found:
        return None
    about, subject, passing = found["about"], found["subject"], found["passing"]
    noun = _KINDS[found["kind"]] if found.get("kind") else ("piece", "pieces")
    window = _window_words(found.get("since"), found.get("until"))
    if found.get("never"):
        return f"Willow hasn't published any {noun[1]} about {subject}{window}.", []
    if not about:
        if not passing:
            return f"Willow hasn't published any {noun[1]} about {subject}{window}.", []
        return (f"Willow hasn't published {('a ' + noun[0]) if noun[0][0] not in 'aeiou' else ('an ' + noun[0])} "
                f"mainly about {subject}{window}, but {passing} "
                f"{noun[0] + ' mentions' if passing == 1 else noun[1] + ' mention'} it."), []
    kinds = Counter(d["type"] for d in about)
    parts = [_plural(kinds[k], _KINDS[k]) for k in ("posts", "video", "photo_essay", "dashboard")
             if kinds.get(k)]
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    dates = sorted(d["published"] for d in about if d["published"])
    span = window
    if dates and not window:
        first, last = _month(dates[0]), _month(dates[-1])
        span = f", in {first}" if first == last else f", from {first} to {last}"
    if found.get("kind"):
        # Only one kind was counted, so the breakdown would repeat the total.
        lead = f"Willow has published {_plural(len(about), noun)} about {subject}{span}."
    else:
        lead = (f"Willow has published {len(about)} {'piece' if len(about) == 1 else 'pieces'} "
                f"about {subject}: {listed}{span}.")
    if passing:
        lead += f" Another {passing} mention it in passing."
    lead += " The newest are below."
    newest = sorted(about, key=lambda d: d["published"], reverse=True)[:4]
    groups = [{"label": "Newest", "items": [{"url": d["url"], "title": d["title"],
                                              "published": d["published"][:10]} for d in newest]}]
    return lead, groups


_CLAIM = re.compile(
    r"\b(?:has |have )?(?:published|covered|written|produced|run)\b[^.]{0,30}?\b(\d{1,4})\s+"
    r"(pieces|articles|stories|videos|reports|features|dashboards)\b", re.I)


def check_claim(answer_text: str, question: str) -> str | None:
    """A violation when the answer states how many pieces Willow has
    published and the archive disagrees. The model sees five passages, so a
    count it states came from a passage's own wording ("Willow has run three
    stories on...") or from nowhere; either way the archive is the judge."""
    m = _CLAIM.search(answer_text or "")
    if not m:
        return None
    stated = int(m.group(1))
    kind = {"videos": "video", "dashboards": "dashboard"}.get(m.group(2).lower())
    found = count(question, kind=kind)
    if not found or found.get("never"):
        return None
    actual = len(found["about"])
    if stated == actual:
        return None
    return (f"states that Willow has published {stated} {m.group(2)} on {found['subject']}; "
            f"the archive holds {actual}")


__all__ = ["answer", "check_claim", "count", "wants_count"]
