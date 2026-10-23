"""Is this a question about a SUBJECT, or about the coverage of a subject?

    "Who is the CEO of SHA?"            -> a fact. One sentence, one link.
    "What has Willow reported on SHA?"  -> a body of work. Show its shape.

Both are good questions and they want different answers. The first has an
answer; the second has a reading list. Will-O gave the same shape to both --
one fact and one link -- which meant a reader asking the second question was
handed a single article and no sign that five more existed.

An overview answer names two or three DISTINCT angles, one sentence and one
link each, and is allowed MAX_OVERVIEW_WORDS instead of MAX_ANSWER_WORDS.

WHY THIS DOES NOT WEAKEN THE TRAFFIC RULE

The word cap exists so Will-O cannot substitute for an article. An overview
spends its extra words on MORE articles, not more of any one: roughly 35 words
per piece against 70 for a normal answer, so it says LESS about each one while
sending the reader to three instead of one. The no-summarising rule is
untouched, and every output check still runs.

DELIBERATELY NARROW

The default is the short answer. This fires only on coverage-shaped phrasing
AND only when retrieval actually found several distinct pieces -- there is no
shape to show when the archive holds one article, and promising angles it does
not have is how a bot starts inventing them.
"""

from __future__ import annotations

import re

# The question has to be ABOUT the reporting, not merely mention it. "What has
# Willow published on X", "tell me about X", "what do you have on X".
_PATTERNS = [
    # "what has willow covered / reported / published on X"
    re.compile(r"\b(what|which)\b.{0,24}\b(covered?|reported?|published|"
               r"written|said)\b.{0,12}\b(on|about|regarding)\b", re.I),
    # "tell me about X", "tell me more about X"
    re.compile(r"\btell me (more )?about\b", re.I),
    # "what do you have on X", "anything on X"
    re.compile(r"\b(what do you have|anything|what's there)\b.{0,8}\bon\b", re.I),
    # "X coverage", "your coverage of X", "reporting on X"
    re.compile(r"\b(your |the )?(coverage|reporting)\s+(of|on|about)\b", re.I),
    # "has willow covered X" -- a yes/no on its face, but a reader asking it
    # wants to see what there is, not the word yes.
    re.compile(r"\b(has|have)\s+(willow|you)\b.{0,16}\b(covered?|reported?|"
               r"published|written)\b", re.I),
]

# A question naming a specific fact is NOT an overview, even when it is phrased
# like one. "Who is the CEO" and "how many counties" have answers, and burying
# an answer in three angles is worse than not having it.
_SPECIFIC = re.compile(
    r"\b(who is|who's|who was|when did|when was|how many|how much|what year|"
    r"how old|where is|what is the (name|number|rate|figure|cost|price))\b",
    re.I)

# Below this there is no shape to show. Two distinct pieces is the minimum
# that makes "the newsroom has come at this from several angles" true.
MIN_ARTICLES = 3


def wants_overview(question: str) -> bool:
    """Whether the reader asked about a body of work rather than a fact."""
    question = (question or "").strip()
    if not question or _SPECIFIC.search(question):
        return False
    return any(p.search(question) for p in _PATTERNS)


def available(results) -> bool:
    """Whether retrieval found enough DISTINCT pieces to show a shape.

    Counts documents, not chunks: six chunks of one article is one angle, and
    an overview built on it would be three sentences about the same piece,
    which is the summary this system refuses to write.
    """
    if results is None:
        return False
    urls = {h.url for h in results.hits if h.url}
    return len(urls) >= MIN_ARTICLES


__all__ = ["MIN_ARTICLES", "available", "wants_overview"]
