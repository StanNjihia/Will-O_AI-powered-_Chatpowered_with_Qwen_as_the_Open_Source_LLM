"""
Layer 0d: "what have you published lately?"

A recency question is not a search. "What is the latest article by Willow"
sent through retrieval searches for the WORD "latest", finds nothing that
means anything, and answers "Willow hasn't covered the latest article
specifically" while citing a YouTube link. No amount of spelling or ranking
work fixes that, because the reader is not asking about a subject at all.

The facts come from the index, deterministically: which pieces are newest,
their titles and their dates. The model only writes the sentence that
introduces them, and output_checks screens what it writes. If the model is
unreachable or its draft fails screening, code assembles the line instead --
so the worst case is a plainer sentence above the same correct articles.

Deliberately NARROW. "What's the latest on SHA" is a question about SHA, and
must reach retrieval untouched; only a question about recency ITSELF belongs
here.
"""

from __future__ import annotations

import re

# A recency word has to attach to a PUBLICATION, or stand alone as "what's
# new". Without that anchor this would swallow "the latest figures on TB",
# which is a subject question wearing a recency word.
_PUBLICATION = r"(articles?|stories|story|pieces?|posts?|reports?|reporting|" \
               r"publications?|features?|coverage|videos?)"

_PATTERNS = [
    # "what is the latest article", "your newest stories", "most recent piece"
    re.compile(rf"\b(latest|newest|most recent|recent|last|current)\s+{_PUBLICATION}\b", re.I),
    # "what have you published lately / recently / this week"
    #
    # "most recently" is listed explicitly. Without it, "What has Willow
    # published most recently?" fell through to ordinary retrieval, searched
    # for the word "recently", and answered that Willow had published nothing
    # since July -- with five pieces from that week sitting in the index. It
    # matters more than it looks: that exact sentence is what the suggestion
    # layer puts in the reader's box behind "Dig into Willow's latest piece?",
    # so the bot was offering a question it then answered wrongly.
    re.compile(r"\b(published|posted|written|released)\s+(anything\s+)?"
               r"(most recently|lately|recently|this week|today|yesterday)\b",
               re.I),
    # bare "what's new", "anything new", "what's new at willow"
    re.compile(r"\b(what'?s|whats|anything|something)\s+new\b", re.I),
    # "your most recent", "the latest from willow" -- recency with no noun
    re.compile(r"\b(latest|newest|most recent)\s+(from|by|at)\s+(willow|you)\b", re.I),
    # "what did you publish last" / "what came out this week"
    re.compile(r"\b(came out|come out)\s+(this week|today|recently|lately)\b", re.I),
    # A bare "What's the latest?" with nothing after it. Anchored to the end
    # of the message on purpose: "What's the latest on SHA?" is a question
    # about SHA and must still go to retrieval, which is the distinction this
    # whole module is built around.
    re.compile(r"^\s*(what'?s|whats)\s+(the\s+)?(latest|newest)\s*[?.!]*\s*$", re.I),
]

# How many pieces to offer. Three is a glance; ten is a list nobody reads.
DEFAULT_LIMIT = 3


def wants_recent(message: str) -> bool:
    """Is this a question about what was published lately, rather than about
    a subject?

    False is the common and safe answer: anything not matched here continues
    into the ordinary pipeline.
    """
    text = (message or "").strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in _PATTERNS)


def fallback_text(picks: list[dict]) -> str:
    """The line code writes when the model cannot, or when its draft fails.

    Plain, correct, and identical every time -- the floor the drafted version
    has to beat rather than an error state.
    """
    if not picks:
        return ("I can't see anything newly published just now. Everything "
                "Willow has is at willowhealthmedia.org.")
    newest = picks[0].get("published") or ""
    when = f" The most recent is from {newest}." if newest else ""
    return f"Here's Willow's most recent reporting.{when}"


__all__ = ["DEFAULT_LIMIT", "fallback_text", "wants_recent"]
