"""The key sentence of a piece, chosen by code, for when the model's was withheld.

When the checks withhold a written answer, the reader used to get a bare list
of links ("I can point you to the reporting rather than summarise it here").
The newsroom's verdict on that (2026-10-22, "How did Rwanda handle Ebola
better?"): terrible. The article answered the question in one sentence --
"Rwanda has kept the virus out with clear rules, digital tracing and a shared
dashboard" -- and the reader never saw it.

So the fallback quotes that sentence: Willow's own words, so nothing in it can
be unsupported, attributed and dated, with the link. Chosen by:

    overlap with the question's subject words   (what was asked)
    position in the piece                        (the opening carries the finding)
    a figure in it                               (findings are often numbers)

and never a headline, photo caption, question, pull-quote fragment, or a
sentence too short to stand alone or too long to quote. A summary request
has no subject words of its own, so it gets the piece's opening finding.
"""

from __future__ import annotations

import math
import re
import sqlite3
from contextlib import closing

from willo import words as _words
from willo import retrieve

MIN_WORDS, MAX_WORDS = 10, 45
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“‘'])")
# Words in nearly every question that name no subject of their own: a quote
# sharing only these with the question is not about it.
_NOT_SUBJECTS = {"kenya", "kenyan", "kenyans", "willow", "health", "africa", "african",
                 "country", "people", "numbers", "figures", "data", "statistics"}

# Captions and navigation, not reporting. "In this photo taken in May 2026, a
# trader is screened..." was picked for "What did Uganda do?".
_NOISE = re.compile(r"^\s*\[(photo|image|video)|^\s*(also read|read more|related)\b"
                    r"|\bin this (photo|picture|image)\b|\bpictured\b|^\s*photo\b"
                    r"|\(photo[:\s]|\bfile photo\b"
                    # A dashboard's or video's link line: "Accompanies the
                    # article: Health CS Aden Duale..." (2026-10-22).
                    r"|^\s*accompanies the (article|story|piece)\b", re.I)


def is_navigation(sentence: str) -> bool:
    """A site menu or link bar fused onto a sentence: six or more capitalised
    words in a row before any ordinary word. "About Us Quick Links Meet The
    Board Meet the Gang Contact Us Willow Health Media is..." was quoted as
    the finding of the Who We Are page (2026-10-23). A real sentence opens
    with at most a name or two ("The Social Health Authority (SHA) holds")."""
    run = 0
    for w in re.findall(r"[^\s]+", sentence or ""):
        word = w.strip("()[],.:;\"'“”")
        if not word:
            continue
        if word[0].isupper() or word[0].isdigit():
            run += 1
            if run >= 6:
                return True
        else:
            return False
    return False


def _article(url: str) -> tuple[str, list[str]]:
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        # The article's own text, not a dashboard published at the same
        # address: its help text ("How to use the ... dashboard") was picked
        # as the key finding of the Patient Zero story (2026-10-22).
        rows = conn.execute("SELECT title, text FROM chunks WHERE url = ? AND doc_type != 'dashboard' "
                            "ORDER BY ordinal", (url,)).fetchall()
        if not rows:
            rows = conn.execute("SELECT title, text FROM chunks WHERE url = ? ORDER BY ordinal",
                                (url,)).fetchall()
    title = rows[0][0] if rows else ""
    sentences = []
    for _, text in rows:
        # Chunks repeat the headline at the top; drop it before splitting.
        body = text.replace(title, " ") if title else text
        # Photo credits sit mid-text with no full stop before them, gluing a
        # caption onto the sentence in front ("...contact tracing. [Photo:
        # File, WHM] By October 12, more than..."). Cut them out as breaks.
        body = re.sub(r"\[(photo|image|video)[^\]]*\]", ". ", body, flags=re.I)
        for s in _SPLIT.split(body):
            s = " ".join(s.split())
            s = re.sub(r"^[.\s]+|(?<=[.!?])(\s*\.)+$", "", s).strip()
            if s and s not in sentences:
                sentences.append(s)
    return title, sentences


def key_sentence(url: str, question: str = "") -> str | None:
    """The sentence of the piece at `url` that best answers `question`."""
    title, sentences = _article(url)
    terms = set(retrieve.content_terms(question or ""))
    # A summary request names only the headline: no words of its own to
    # match, so the opening finding wins on position.
    if title and title.lower() in (question or "").lower():
        terms = set()
    # A word counts more the rarer it is in this piece: "Ebola" runs through
    # the whole surveillance article, "Rwanda" only where Rwanda is the point.
    # Counted equally, "How did Rwanda handle Ebola better?" picked the UHAI
    # sentence over the one that answers it (first version, 2026-10-22).
    lowered = [s.lower() for s in sentences]
    weight = {}
    for t in terms:
        df = sum(1 for s in lowered if re.search(rf"\b{re.escape(t)}", s))
        weight[t] = math.log(1 + len(sentences) / (1 + df)) if df else 0.0
    best, best_score = None, 0.0
    for i, s in enumerate(sentences):
        words = s.split()
        if not (MIN_WORDS <= len(words) <= MAX_WORDS):
            continue
        if (_NOISE.search(s) or is_navigation(s) or s.endswith("?")
                or s.count("“") != s.count("”")):
            continue
        low = lowered[i]
        overlap = sum(weight[t] for t in terms if re.search(rf"\b{re.escape(t)}", low))
        position = 1.0 / (1 + i * 0.25)          # the opening carries the finding
        figure = 0.1 if re.search(r"\d", s) else 0.0
        # A sentence ABOUT the subject usually starts with it: "Uganda ended
        # its outbreak..." over "The UHAI form records... time in Uganda".
        about = 0.8 if any(low.startswith(t) for t in terms if weight.get(t)) else 0.0
        score = 2.0 * overlap + position + figure + about
        if score > best_score:
            best, best_score = s, score
    return best


def fallback_text(results, question: str, lead: str = "") -> tuple[str, str | None]:
    """(text, quoted sentence) for a withheld answer: finding, then link.

    In the house pattern of a written answer -- "Willow reported in October
    2026, in <headline>: <its own sentence>" and the URL -- so a withheld
    answer reads like the answers the newsroom marked good.

    The other pieces travel in the answer's citations, which the widget lists
    beneath ("other links on the same topic").
    """
    linked = [h for h in results.hits if h.url]
    if not linked:
        return lead, None
    # The first of the top three with a sentence to quote: a video leading
    # the results has no text, and "Has Willow done much reporting on
    # dialysis lately?" fell back to a bare link while the next piece held
    # the finding (2026-10-22).
    # And the quote must be ABOUT what was asked: one of the reader's
    # subject words in the sentence or in its piece's headline. Without
    # this, the fallback quoted whatever ranked first: a busy hospital night
    # for "How many CHP's are there in Kenya?", an Ebola vaccine for "Tell
    # me about cancer in Kenya", a Covid death toll for cancer numbers
    # (newsroom test, 2026-10-23).
    from willo import retrieve
    subjects = [t for t in retrieve.content_terms(question) if t not in _NOT_SUBJECTS]

    def on_subject(hit, sentence: str) -> bool:
        if not subjects:
            return True
        seen = f"{sentence} {hit.title or ''}".lower()
        return any(_words.appears(t, seen) or _words.root(t) in seen for t in subjects)

    top, sentence = linked[0], None
    for hit in linked[:3]:
        found = key_sentence(hit.url, question)
        if found and on_subject(hit, found):
            top, sentence = hit, found
            break
    when = ""
    if top.published:
        months = ["January", "February", "March", "April", "May", "June", "July",
                  "August", "September", "October", "November", "December"]
        y, m = top.published[:4], top.published[5:7]
        when = f" in {months[int(m) - 1]} {y}" if m.isdigit() and 1 <= int(m) <= 12 else f" in {y}"
    if not sentence:
        return f"{lead}\n- {top.title}\n  {top.url}".strip(), None
    if getattr(top, "doc_type", "") == "pages":
        # One of Willow's own pages ("Who We Are", "Contact Us") is not
        # reporting, and has no publication date worth giving.
        text = f"Willow's \"{top.title}\" page says: “{sentence}”\n{top.url}"
    else:
        text = (f"Willow reported{when}, in \"{top.title}\": “{sentence}”\n"
                f"{top.url}")
    return (f"{lead}\n\n{text}" if lead else text), sentence


__all__ = ["fallback_text", "key_sentence"]
