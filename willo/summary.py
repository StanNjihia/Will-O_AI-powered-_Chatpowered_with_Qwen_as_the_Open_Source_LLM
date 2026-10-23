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
import logging
import re
import sqlite3
from contextlib import closing

from willo import dodges, findings, retrieve
from willo import words as _words
from willo.output_checks import strip_markdown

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
    from willo.answer import build_context     # here: answer imports this module
    top = next((h for h in results.hits[:3]
                if h.url and len(" ".join(h.passages)) > 200), None)
    if top is None:
        return None
    one = dataclasses.replace(results, hits=[top])
    user_turn = (
        build_context(one) + "\n\n"
        "The reader asked for a summary of the piece above. Do not summarise "
        "it and do not retell it. Write ONE sentence, at most 35 words: the "
        "single most striking thing this piece found, in your own words, "
        "phrased so the reader wants to read the rest. Every fact in it must "
        "come from the passage above, and nothing else: no figure, name, "
        "place or claim the passage does not state. Do not copy any run of "
        "the article's words. No link, no headline, no greeting.")
    sources = one.sources()
    for attempt in range(2):
        text, _usage, error = session._generate(user_turn, think=False)
        if error or not text.strip():
            return None
        # Code places the one link; one the model wrote in showed twice.
        finding = re.sub(r"https?://\S+", "", strip_markdown(text))
        finding = " ".join(finding.split())
        # House style, as for every answer: no em or en dashes.
        finding = re.sub(r"(\d)\s*[–—]\s*(\d)", r"\1 to \2", finding)
        finding = re.sub(r"\s*[–—]\s*", ", ", finding)
        draft = f"{finding}\n{top.url}"
        check = session._screen(draft, sources, one, 45, question)
        if check.ok:
            log.info("summary teaser written in the model's words (attempt %d)", attempt + 1)
            return draft, top.url
        log.info("summary teaser held: %s", check.violations)
        # One rewrite whatever the failure. Asked to intrigue, the model
        # reaches for commentary the piece does not make ("missed",
        # "despite"); told so, it usually drops it (2026-10-23).
        user_turn += ("\n\n" + check.repair_instruction + " Keep it to one "
                      "intriguing sentence in your own words, from this piece only.")
    return None


def answer(session, question: str, asked: str, results: retrieve.Results
           ) -> tuple[str, list[str], dict[str, str]] | None:
    """(text, citations, titles) for a summary request, or None to carry on."""
    results = lead_with_named(asked, results)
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


__all__ = ["FRAMING", "NO_REFERENT", "answer", "headline_with", "lead_with_named",
           "named_subject", "teaser"]
