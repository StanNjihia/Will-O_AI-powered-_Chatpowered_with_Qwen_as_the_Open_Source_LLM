"""Summary requests: "Summarise the piece on contraceptive stockouts".

Will-O does not summarise Willow's journalism; it sends the reader to it.
The newsroom's format (2026-10-22, 2026-10-23), in this order:

    a witty line from dodges.PLAYFUL          ("Spoilers? Not on my watch!")
    the piece's key finding, in the MODEL'S own words, phrased to intrigue,
        from that one article only and held to every output check
    the link to the piece
    other pieces on the same subject, beneath (the answer's citations)

Willow's own sentence, quoted, only when the model's finding cannot pass
the checks: quoting is the last resort, not the default.

Which piece:
    named_subject()   the subject the reader typed, summary words removed
    lead_with_named() the piece whose headline holds the reader's words goes
                      first, looked up by headline when search ranks it low
    teaser()          the finding in the model's words, checked
    answer()          all of it, or None to let the pipeline carry on
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import re
import sqlite3
from contextlib import closing

from willo import dodges, findings, retrieve
from willo import words as _words
from willo.output_checks import house_style, strip_markdown

log = logging.getLogger(__name__)

# When the reader asks for a summary but nothing says WHICH piece -- no
# article page, no previous turn -- the honest answer is to ask. The
# alternative is what shipped for one afternoon: searching the archive for
# "summarise article", landing on whatever ranked, and announcing that
# Willow has not covered it. A question Will-O cannot answer should read as
# a question, not as a coverage gap.
NO_REFERENT = ("Which piece do you mean? Name it, or ask me about a "
               "subject and I'll point you at the reporting.")

# The words of a summary request itself; anything else the reader wrote is
# the subject they want summarised.
FRAMING = {
    "summarise", "summarize", "summarised", "summarized", "summary", "summaries",
    "sum", "gist", "highlights", "key", "points", "main", "tldr", "brief",
    "briefly", "article", "articles", "piece", "story", "report", "post", "video",
    "give", "tell", "short", "quick", "nipe", "muhtasari", "makala", "habari",
    "please", "can", "could", "willow", "this", "that", "it",
}


def named_subject(asked: str) -> list[str]:
    """The subject the reader typed: "Summarise the article on Ebola in
    Kenya" -> ebola, kenya. Empty when they named no piece."""
    return [t for t in retrieve.content_terms(asked) if t not in FRAMING]


def headline_with(words: list[str]) -> str | None:
    """The newest headline holding every one of these words (or their root)."""
    roots = [_words.root(w) for w in words if w]
    if not roots:
        return None
    clause = " AND ".join("lower(title) LIKE ?" for _ in roots)
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        row = conn.execute(
            f"SELECT title FROM documents WHERE {clause} AND url IS NOT NULL "
            f"ORDER BY published DESC LIMIT 1", [f"%{r}%" for r in roots]).fetchone()
    return row[0] if row else None


def lead_with_named(asked: str, results: retrieve.Results) -> retrieve.Results:
    """The piece the reader named leads: of the top five, the one whose
    headline holds most of their words. "Summarise the piece on Rwanda's
    healthcare" led with the Rwanda Ebola piece, with "Fixing Kenya's
    Healthcare: What Rwanda got right" fifth (2026-10-23)."""
    named = named_subject(asked)
    if not named:
        return results

    def in_title(hit) -> int:
        title = _words.fold(hit.title or "")
        return sum(1 for t in named if _words.appears(t, title) or _words.root(t) in title)

    best = max(results.hits[:5], key=in_title)
    if in_title(best) < len(named):
        # Not in the top five at all: look the headline up. Search ranked
        # "Fixing Kenya's Healthcare" fifth on one run and sixth on the next.
        titled = headline_with(named)
        if titled:
            found = retrieve.search(titled, limit=5)
            if found.covered and found.hits and in_title(found.hits[0]) > in_title(best):
                results, best = found, found.hits[0]
    if in_title(best) > in_title(results.hits[0]):
        results = dataclasses.replace(
            results, hits=[best] + [h for h in results.hits if h is not best])
    return results


def teaser(session, question: str, results: retrieve.Results) -> tuple[str, str] | None:
    """(finding and link, the piece's URL) for the summary dodge, or None.

    The finding of THE ARTICLE, phrased to make the reader want the rest,
    never a retelling and never the article's own sentence. So the model is
    shown that one piece alone, and the teaser is held to every output
    check against it: borrowed wording, figures, claims the piece does not
    make. One rewrite on failure; after that the caller quotes Willow's key
    sentence, the last resort.
    """
    top = next((h for h in results.hits[:3]
                if h.url and len(" ".join(h.passages)) > 200), None)
    if top is None:
        return None
    return _one_piece(session, question, results, top, _TEASE, max_words=45,
                      again="Keep it to one intriguing sentence in your own words, "
                            "from this piece only.")


# What each one-piece answer asks for. The facts rule is the same in both.
_FACTS = ("Every fact in it must come from the passage above, and nothing else: no "
          "figure, name, place or claim the passage does not state. Do not copy any "
          "run of the article's words; names of people, places, awards and "
          "organisations may be given exactly. No link, no headline, no greeting.")
_TEASE = ("The reader asked for a summary of the piece above. Do not summarise it and "
          "do not retell it. Write ONE sentence, at most 35 words: the single most "
          "striking thing this piece found, in your own words, phrased so the reader "
          "wants to read the rest. " + _FACTS)
_EXPLAIN = ("The reader asked about the piece above. In one or two sentences, at most "
            "50 words, say what the piece found that answers them, in your own words. "
            "Start with \"Willow reported\". " + _FACTS)


def _one_piece(session, question: str, results: retrieve.Results, top,
               ask: str, max_words: int, again: str,
               held: list[str] | None = None) -> tuple[str, str] | None:
    """(answer and link, the piece's URL) written from ONE piece, or None.

    The model is shown that piece alone and the draft is held to every
    output check against it. Shown five pieces, it mixed them, and drafts
    about a single named headline were held twice running and answered with
    a quote (seven of the twelve weak answers in the 2026-10-23 replay); the
    one-piece summaries passed. One rewrite on failure.
    """
    from willo.answer import build_context     # here: answer imports this module
    one = dataclasses.replace(results, hits=[top])
    user_turn = build_context(one) + "\n\n" + ask
    sources = one.sources()
    for attempt in range(2):
        text, _usage, error = session._generate(user_turn, think=False)
        if error or not text.strip():
            return None
        # Code places the one link; one the model wrote in showed twice.
        finding = re.sub(r"https?://\S+", "", strip_markdown(text))
        finding = " ".join(finding.split())
        # House style, as for every answer: no em or en dashes.
        finding = house_style(finding, [top.title])
        draft = f"{finding}\n{top.url}"
        check = session._screen(draft, sources, one, max_words, question)
        if check.ok:
            log.info("one-piece answer written in the model's words (attempt %d)", attempt + 1)
            return draft, top.url
        log.info("one-piece answer held: %s", check.violations)
        # Why the draft was held, for the caller's log: a withheld answer
        # used to reach the event log with no reason (2026-11-19).
        if held is not None:
            held[:] = list(check.violations)
        # One rewrite whatever the failure, told both rules.
        user_turn += "\n\n" + check.repair_instruction + " " + again
    return None


@functools.lru_cache(maxsize=1)
def _headlines(_stamp: float) -> list[tuple[str, str]]:
    """(joined words, headline) for every piece, longest first."""
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        titles = [t for (t,) in conn.execute(
            "SELECT DISTINCT title FROM documents WHERE title IS NOT NULL AND doc_type != 'pages'")]
    out = [(" ".join(_words.index_tokens(t)), t) for t in titles]
    return sorted([o for o in out if len(o[0].split()) >= 4], key=lambda o: -len(o[0]))


def named_piece(question: str) -> str | None:
    """The headline of the one piece a question names in full, or None.

    The suggested questions name a piece by its whole headline ("What has
    Willow published about Ebola surveillance: What Kenya can learn from
    Rwanda, Uganda?"), and readers copy headlines. Matched on the words, so
    punctuation and case do not matter; four words or more, so a subject
    ("Ebola in Kenya") is never mistaken for a piece.
    """
    try:
        stamp = retrieve.DB_PATH.stat().st_mtime
    except OSError:
        stamp = 0.0
    asked = " " + " ".join(_words.index_tokens(question or "")) + " "
    for joined, title in _headlines(stamp):
        if f" {joined} " in asked:
            return title
    return None


def explain(session, question: str, title: str, results: retrieve.Results
            ) -> tuple[str, list[str], dict[str, str], str, list[str]] | None:
    """(text, citations, titles, kind, violations) for a question about one named piece,
    written from that piece alone; Willow's quoted sentence if the model's
    finding cannot pass; None when the piece cannot be found."""
    hit = next((h for h in results.hits if h.title == title), None)
    if hit is None:
        found = retrieve.search(title, limit=5)
        hit = next((h for h in found.hits if h.title == title), None)
        if hit is None:
            return None
        results = found
    results = dataclasses.replace(results, hits=[hit] + [h for h in results.hits if h is not hit])
    held: list[str] = []
    done = _one_piece(session, question, results, hit, _EXPLAIN, max_words=70,
                      again="Keep to what this piece found, in your own words.", held=held)
    related = [u for u in results.ordered_urls() if u != hit.url]
    if done:
        draft, url = done
        return draft, [url] + related, results.titles(), "generated", []
    one = dataclasses.replace(results, hits=[hit])
    body, sentence = findings.fallback_text(one, question)
    if sentence and not session.ledger.would_exceed(body, one.sources()):
        session.ledger.record(body, one.sources())
        return body, [hit.url] + related, results.titles(), "withheld", held
    return None


def answer(session, question: str, asked: str, results: retrieve.Results
           ) -> tuple[str, list[str], dict[str, str]] | None:
    """(text, citations, titles) for a summary request, or None to carry on."""
    results = lead_with_named(asked, results)
    # "The article" is the exact piece the reader was shown, by address, not
    # whatever ranks first for its headline: an article and its companion
    # video share one (2026-10-26).
    url = getattr(session, "_summary_url", None)
    if url:
        norm = url.split("?")[0].rstrip("/")
        hit = next((h for h in results.hits if h.url.split("?")[0].rstrip("/") == norm), None)
        if hit is None:
            title = retrieve.title_for(url) or ""
            found = retrieve.search(title, limit=8) if title else None
            hit = next((h for h in (found.hits if found else [])
                        if h.url.split("?")[0].rstrip("/") == norm), None)
            if hit is not None:
                results = dataclasses.replace(found, hits=[hit] + [h for h in found.hits if h is not hit])
        else:
            results = dataclasses.replace(results, hits=[hit] + [h for h in results.hits if h is not hit])
    done = teaser(session, question, results)
    if done:
        draft, piece = done
        related = [u for u in results.ordered_urls() if u != piece]
        session.last_titles = [results.titles().get(piece, "")]
        return (dodges.wrap(draft, "", session.dodges_used),
                [piece] + related, results.titles())
    body, sentence = findings.fallback_text(results, question)
    if sentence and not session.ledger.would_exceed(body, results.sources()):
        session.ledger.record(body, results.sources())
        return (dodges.wrap(body, "", session.dodges_used),
                results.ordered_urls(), results.titles())
    return None


__all__ = ["FRAMING", "NO_REFERENT", "answer", "explain", "headline_with", "lead_with_named",
           "named_piece", "named_subject", "teaser"]
