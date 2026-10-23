"""What the reader gets when the model's answer cannot pass the checks.

The model proposes, code disposes: a draft that fails an output check is
never shown. This is what is shown instead, in order of preference:

    a definition the checks held   -> the pieces that USE the term
    a summary request              -> the dodge, Willow's key sentence, link
    a subject Willow never covered -> say so, and the closest piece
    otherwise                      -> Willow's own key sentence on the
                                      reader's subject, quoted, dated, linked
    no quote on the subject        -> say so, with only on-subject pieces

Every branch hands the reader something true. None of them is a list of
off-subject links dressed as an answer: that was the newsroom's "terrible"
example twice (2026-10-22, 2026-10-23).
"""

from __future__ import annotations

from willo import definitions, dodges, findings, retrieve
from willo import words as _words


def withheld(session, results: retrieve.Results) -> str:
    """Fixed copy for when generation cannot be made to pass the checks."""
    term = getattr(session, "_term", None)
    if getattr(session, "_defining", False) and term:
        # A definition the checks would not pass is one Willow does not
        # give: the model reached past the passages for it. Say so, and
        # list only pieces that USE the term -- the ones a reader can
        # learn it from in context (2026-10-13: DALY, stockout).
        using = definitions.pieces_using(term, results, results.corrected_terms)
        if using:
            lines = [f"Willow's reporting uses the term {term}, but I couldn't "
                     "find where it explains what it means. These pieces use it:"]
            for hit in using[:3]:
                lines.append(f"- {hit.title}\n  {hit.url}")
            return "\n".join(lines)
    if getattr(session, "_summary", False) and results.hits:
        # The agreed format even when the model's finding was withheld:
        # a dodge, the piece's key finding in Willow's own words, the push
        # to read on, the link (the newsroom's ask, 2026-10-22).
        body, sentence = findings.fallback_text(results, session.last_question)
        if sentence and not session.ledger.would_exceed(body, results.sources()):
            session.ledger.record(body, results.sources())
            return dodges.wrap(body, "", session.dodges_used)
        return dodges.without_finding(results.hits, session.dodges_used)
    if not results.covered:
        # Not covered, and the model's "not covered" did not pass (it
        # tends to invent a tips-page link to point to). Say it plainly:
        # "I can point you to the reporting" is wrong when there is none
        # ("bitcoin", "excema", 2026-10-21/22).
        lines = ["I couldn't find Willow reporting on that."]
        if results.hits:
            lines[0] += " The closest published piece is:"
            lines.append(f"- {results.hits[0].title}\n  {results.hits[0].url}")
        return "\n".join(lines)
    # Willow's own key sentence, quoted, dated and linked: the finding the
    # withheld answer was meant to give. Charged to the quote budget like
    # any quote. last_question is the resolved question, so a summary
    # request is matched against the headline it named.
    text, sentence = findings.fallback_text(results, session.last_question)
    if sentence and not session.ledger.would_exceed(text, results.sources()):
        session.ledger.record(text, results.sources())
        return text
    # No quote on the reader's subject: say so, and list only pieces whose
    # headline names it.
    subjects = [t for t in retrieve.content_terms(session.last_question)
                if t not in findings._NOT_SUBJECTS]
    on_subject = [h for h in results.hits[:5]
                  if any(_words.appears(t, h.title or "") or _words.root(t) in _words.fold(h.title or "")
                         for t in subjects)]
    if not on_subject:
        return "I couldn't find a clear answer to that in Willow's reporting."
    lines = ["I couldn't find a clear answer to that in Willow's reporting. "
             "These pieces come closest:"]
    for hit in on_subject[:3]:
        lines.append(f"- {hit.title}\n  {hit.url}")
    return "\n".join(lines)


__all__ = ["withheld"]
