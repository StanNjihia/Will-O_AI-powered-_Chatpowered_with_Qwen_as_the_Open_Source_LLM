"""A bare topic -- "Cholera in Nairobi" -- answered as a reading list.

A reader who types only a subject is asking what Willow has on it, not for a
fact. Since 2026-10-21 (the newsroom test's first feedback) they get, at once:

    Latest      pieces actually ABOUT the topic -- every subject word of the
                question in the piece -- newest first
    Related     other pieces on the same subject, ranked by retrieval

Assembled by code, not the model: it cannot misquote, needs no GPU and
answers in well under a second, which also makes it the right answer when
the server is shedding load.

It also settles a misfire the test found on day one. "Diarrhea in children."
was refused as medical advice, because the 8B classifier reads a disease
plus a patient group as a request for treatment. A bare topic carries no
person and no request -- nobody's child, nothing to give -- so it is a search,
and a list of Willow's reporting on it is not medical advice. Code decides
that (is_bare_topic), and the classifier's verdict yields to it. The regex
floor in policy.py still runs first and is never overruled; anything with a
person, a question or an instruction in it stays with the classifier.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, timedelta

from willo import multilingual, retrieve
from willo import words as _words

MAX_WORDS = 7          # longer than this is a sentence, not a topic
LATEST = 3
RELATED = 3
CANDIDATES = 12        # documents retrieved to choose both lists from
RECENT_DAYS = 120      # always look at this much of the newest reporting too

# Anything that makes the text about a PERSON or a REQUEST rather than a
# subject. Swahili and Sheng included: "mtoto wangu" is "my child".
_NOT_BARE = re.compile(r"""\b(?:
    i|i'm|im|me|my|mine|myself|we|our|us|you|your|yours|he|she|his|her|him|they|their|
    baby|husband|wife|son|daughter|mum|mom|mother|father|dad|grandmother|friend|
    what|whats|what's|how|why|when|where|which|who|whom|whose|
    is|are|was|were|do|does|did|can|could|should|would|will|shall|may|might|must|
    has|have|had|tell|show|give|find|list|explain|summarise|summarize|define|
    take|taking|treat|treating|cure|dose|dosage|dosing|prescribe|safe|stop|start|
    help|need|best|recommend|symptom|symptoms|sign|signs|diagnose|
    wangu|yangu|changu|langu|wetu|nina|naumwa|nifanye|nini|gani|vipi|je
)\b""", re.I | re.X)

_DOC_TYPES = {"posts", "photo_essay", "dashboard"}


def is_bare_topic(text: str) -> bool:
    """A subject on its own: 'Cholera in Nairobi', 'kifua kikuu Turkana'."""
    words = _words.tokens(text)
    if not words or len(words) > MAX_WORDS:
        return False
    if _NOT_BARE.search(text):
        return False
    return bool(retrieve.content_terms(text))


@dataclass
class Listing:
    lead: str
    groups: list[dict] = field(default_factory=list)   # [{label, items: [{url, title, published}]}]

    def urls(self) -> list[str]:
        return [i["url"] for g in self.groups for i in g["items"]]

    def titles(self) -> dict[str, str]:
        return {i["url"]: i["title"] for g in self.groups for i in g["items"]}

    def text(self) -> str:
        """The plain-text form, for a client that does not draw groups."""
        lines = [self.lead]
        for g in self.groups:
            lines.append(f"\n{g['label']}:")
            for i in g["items"]:
                when = f" ({i['published']})" if i.get("published") else ""
                lines.append(f"- {i['title']}{when}\n  {i['url']}")
        return "\n".join(lines)


# Place words only have to APPEAR in a piece; subject words have to be what
# it is about. Kenya's 47 counties (as in ingest/dashboard_ingest.py) and the
# country itself.
PLACES = {p.lower() for p in (
    "Kenya", "Baringo", "Bomet", "Bungoma", "Busia", "Elgeyo-Marakwet", "Embu",
    "Garissa", "Homa Bay", "Isiolo", "Kajiado", "Kakamega", "Kericho", "Kiambu",
    "Kilifi", "Kirinyaga", "Kisii", "Kisumu", "Kitui", "Kwale", "Laikipia", "Lamu",
    "Machakos", "Makueni", "Mandera", "Marsabit", "Meru", "Migori", "Mombasa",
    "Murang'a", "Nairobi", "Nakuru", "Nandi", "Narok", "Nyamira", "Nyandarua",
    "Nyeri", "Samburu", "Siaya", "Taita-Taveta", "Tana River", "Tharaka-Nithi",
    "Trans Nzoia", "Turkana", "Uasin Gishu", "Vihiga", "Wajir", "West Pokot")}

# A piece is ABOUT a subject when the headline names it or the text keeps
# coming back to it. Sorted by date alone, the first version led "Cholera in
# Nairobi" with a pandemic-preparedness piece and a floods piece that mention
# cholera in passing, and pushed the actual cholera reporting to "Related".
# Measured on cholera, malaria and TB (2026-10-21): pieces about the subject
# name it in the headline or run 20-45 mentions per 1,000 words; passing
# mentions stay under 10. The line sits between.
PER_THOUSAND = 15
MIN_MENTIONS = 3

# Everyday words the glossary (a translation list) does not pair, but
# Willow's copy uses interchangeably. "Hidden pregnancies", the Narok
# teenage-pregnancy story, says "teen" and "teenager" far more than "teenage".
_FORMS = [
    {"teenage", "teen", "teens", "teenager", "teenagers", "adolescent", "adolescents"},
    {"children", "child", "kids"},
    {"deaths", "death", "died", "dying"},
]


def _full_text(urls: list[str]) -> dict[str, tuple[str, str]]:
    """url -> (headline, whole text), lower-cased."""
    out: dict[str, tuple[str, str]] = {}
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        for url in urls:
            rows = conn.execute("SELECT title, text FROM chunks WHERE url = ? ORDER BY ordinal",
                                (url,)).fetchall()
            title = (rows[0][0] if rows else "").lower()
            out[url] = (title, " ".join(x for _, x in rows).lower())
    return out


def _count(forms: set[str], text: str) -> int:
    """Mentions of any form, plurals included ("pregnancy", "pregnancies")."""
    total = 0
    for f in forms:
        stem = re.escape(f[:-1]) + r"(?:y|ies)" if f.endswith("y") else re.escape(f) + r"(?:s|es)?"
        total += len(re.findall(rf"\b{stem}\b", text))
    return total


def forms_for(terms: list[str], corrected: dict[str, str] | None = None) -> dict[str, set[str]]:
    """Every form of each word: glossary synonyms, the reader's spelling, and
    the everyday groups ("teen", "teenager", "adolescent")."""
    synonyms = multilingual.english_equivalents()
    corrected = corrected or {}
    out = {}
    for t in terms:
        f = {t} | synonyms.get(t, set())
        f |= {typed for typed, fixed in corrected.items() if fixed == t}
        for group in _FORMS:
            if t in group:
                f |= group
        out[t] = {x.lower() for x in f}
    return out


def is_about(title: str, body: str, subjects: list[str], forms: dict[str, set[str]],
             primary: str) -> bool:
    """Whether a piece (lower-cased headline and text) is ABOUT the subject.

    The rule the reading lists and the archive counts share: every subject
    word appears; and the rarest is in the headline, or it and the words
    together run dense enough (see PER_THOUSAND).
    """
    whole = title + " " + body
    if not all(_count(forms[t], whole) for t in subjects):
        return False
    if _count(forms[primary], title) > 0:
        return True
    words = max(1, len(body.split()))
    n = _count(forms[primary], whole)
    lead = 1000 * n / words
    combined = sum(1000 * _count(forms[t], whole) / words for t in subjects)
    return n >= MIN_MENTIONS and lead >= PER_THOUSAND / 2 and combined >= PER_THOUSAND


def browse(question: str, results: "retrieve.Results") -> Listing | None:
    """Latest and related pieces on the topic, or None to answer normally."""
    wide = retrieve.search(question, limit=CANDIDATES)
    corrected = {**(results.corrected_terms or {}), **(wide.corrected_terms or {})}
    terms = [corrected.get(t, t) for t in retrieve.judged_terms(question, wide.translated_terms)]
    places = [t for t in terms if t in PLACES]
    subjects = [t for t in terms if t not in PLACES]
    if not subjects:
        return None          # "Nairobi" alone is not a topic to list

    # Candidates from the whole phrase AND the subject alone. The phrase
    # search favours pieces heavy on the place: "Malaria in Kisumu" found one
    # malaria piece among Kisumu's Ebola coverage.
    pool = list(wide.hits)
    if places:
        pool += retrieve.search(" ".join(subjects), limit=CANDIDATES).hits
    # And the recent reporting, whatever its rank: a much-covered subject's
    # best-matching twelve can all be months old, and "Ebola" then led with
    # September while October's pieces sat outside the pool.
    since = (date.today() - timedelta(days=RECENT_DAYS)).isoformat()
    pool += retrieve.search(" ".join(subjects), limit=CANDIDATES, since=since).hits
    seen: set[str] = set()
    hits = []
    for h in pool:
        if h.url and h.doc_type in _DOC_TYPES and h.url not in seen:
            seen.add(h.url)
            hits.append(h)
    if not hits:
        return None

    # Every form of a word counts: the reader's spelling and Willow's
    # ("diarrhea", "diarrhoea"), and the glossary's synonyms ("TB",
    # "tuberculosis").
    synonyms = multilingual.english_equivalents()
    forms = {}
    for t in terms:
        f = {t} | synonyms.get(t, set())
        f |= {typed for typed, fixed in corrected.items() if fixed == t}
        for group in _FORMS:
            if t in group:
                f |= group
        forms[t] = {x.lower() for x in f}

    text = _full_text([h.url for h in hits])

    def density(h, t):
        title, body = text[h.url]
        n = _count(forms[t], title + " " + body)
        return n, 1000 * n / max(1, len(body.split()))

    def mentions(h, t):
        title, body = text[h.url]
        return _count(forms[t], title + " " + body) > 0

    # Of several subject words, the most specific (rarest in the archive)
    # leads. A piece is about the topic when its headline names that word,
    # or when the words together run dense AND the rarest carries at least
    # half of the bar itself: "teenage pregnancy" is the pair, but "diarrhoea
    # in children" must not match every children's story that mentions
    # diarrhoea once.
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        freqs = retrieve.term_frequencies(conn, subjects)
    primary = min(subjects, key=lambda t: freqs.get(t) or 10**9)

    def about_topic(h):
        return is_about(text[h.url][0], text[h.url][1], subjects, forms, primary)

    on_subject = [h for h in hits if about_topic(h)]
    if not on_subject:
        return None          # nothing is really about it: answer the normal way
    in_place = [h for h in on_subject if all(mentions(h, p) for p in places)]

    def item(h):
        return {"url": h.url, "title": h.title, "published": (h.published or "")[:10]}

    by_date = lambda h: h.published or ""
    topic = " ".join(question.split()).rstrip(".?!")
    subject = " ".join(subjects)

    if in_place:
        latest = sorted(in_place, key=by_date, reverse=True)[:LATEST]
        lead = f"Here's Willow's latest reporting on {topic}, newest first."
    else:
        # About the subject, but none names the place: say so, rather than
        # let a list imply Willow has reported cholera IN Nairobi.
        latest = sorted(on_subject, key=by_date, reverse=True)[:LATEST]
        lead = (f"Willow hasn't reported on {subject} in {' or '.join(p.title() for p in places)} "
                f"as such. Here's its latest on {subject}, newest first.")

    # Related: the rest of the subject's reporting, most thoroughly about it
    # first (any date), so the list reads as "more on this", not "older".
    shown = {h.url for h in latest}
    rest = [h for h in on_subject if h.url not in shown]
    rest.sort(key=lambda h: -density(h, primary)[1])
    related = rest[:RELATED]
    groups = [{"label": "Latest", "items": [item(h) for h in latest]}]
    if related:
        groups.append({"label": "Related stories", "items": [item(h) for h in related]})
    return Listing(lead=lead, groups=groups)


__all__ = ["Listing", "browse", "is_bare_topic"]
