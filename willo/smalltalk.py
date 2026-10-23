"""
Layer 0a: courtesy.

A reader who types "Thank you" or "Bye" has not asked a question, and running
those words through retrieval produces the two failures this module exists to
prevent. Both were observed in the widget:

    "Thank you" -> "Hello, I'm Will-O, how can I be of help to you?"
                   plus five unrelated articles

    "Bye"       -> the same greeting, plus "Bye Bye, Capsules: How to dump
                   unused, expired medications at home" and "Bye Bye USAID"

The citations are the worse half. BM25 matched the literal word, so a reader
saying goodbye was handed reporting about dumping expired medication -- an
answer with no relationship to anything they said, under the newsroom's name.
The greeting is the other half: a bare pleasantry reads to a small model as
the start of a conversation, so it introduces itself instead of replying.

Neither is fixable by prompting, because the mistake happens before the model
is reached: retrieval has already selected the wrong documents. So courtesy is
handled here, in code, before retrieval runs -- the same shape as crisis.py.

What a reader gets instead is a short human reply and a pointer to recent
reporting, which is the newsroom's own answer to "what now?": the homepage
Spotlight section exists to put recent work in front of people, and a reader
who is already talking to Will-O is exactly who it is for.

Deliberately NARROW. This intercepts a message that is ONLY a pleasantry.
"Thanks, what has Willow published on TB?" is a question and must reach
retrieval untouched -- intercepting it would be a far worse bug than the one
being fixed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Courtesy(Enum):
    GREETING = "greeting"
    THANKS = "thanks"
    FAREWELL = "farewell"


@dataclass
class Reply:
    kind: Courtesy
    text: str
    # Whether to offer recent reporting alongside. A reader arriving says
    # hello and is about to ask something of their own; a reader leaving or
    # thanking has finished, and a pointer to recent work is the natural
    # "before you go".
    suggest_recent: bool


# Longest message treated as a pleasantry. A real question is longer than
# this, and the cap is what stops "thanks for the article about the nurses'
# strike, is there more" being swallowed.
MAX_WORDS = 4

# Swahili and Sheng belong here for the same reason they are in the glossary:
# Willow's readers write in them, and "asante" is not an English word the
# corpus will ever match.
_PATTERNS: list[tuple[Courtesy, re.Pattern]] = [
    (Courtesy.THANKS, re.compile(
        r"^(thanks?|thank\s*(you|u)|thx|ty|asante(\s*sana)?|shukran|"
        r"much\s*appreciated|appreciate\s*(it|you)|nice\s*one|"
        r"ok(ay)?\s*thanks?|perfect|great\s*thanks?)$")),
    (Courtesy.FAREWELL, re.compile(
        r"^(bye|bye\s*bye|goodbye|good\s*bye|cheers|later|see\s*(you|ya)"
        r"(\s*later)?|kwaheri|tutaonana|baadaye|good\s*(night|day)|"
        r"that('| i)?s\s*all|i'?m\s*done|nimemaliza)$")),
    (Courtesy.GREETING, re.compile(
        r"^(hi|hey|hello|hallo|yo|habari(\s*yako)?|sasa|niaje|mambo|"
        r"good\s*(morning|afternoon|evening)|jambo|salam|shikamoo|"
        r"how\s*are\s*(you|u)|uko\s*aje)$")),
]

# Fixed copy, assembled here rather than generated. A courtesy reply must read
# identically every time: it is the one exchange where a model has nothing to
# add and every opportunity to invent.
_TEXT = {
    Courtesy.GREETING: (
        "Hello. I'm Will-O, a guide to Willow Health Media's reporting. "
        "Ask me what Willow has published on a health subject, a county, or "
        "a dashboard."
    ),
    Courtesy.THANKS: "You're welcome.",
    Courtesy.FAREWELL: "Thanks for stopping by.",
}


def _normalise(message: str) -> str:
    text = message.strip().lower()
    # Strip trailing punctuation and emoji so "thanks!!" and "bye 👋" match.
    text = re.sub(r"[^\w\s']+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def handle(message: str) -> Reply | None:
    """Return a courtesy reply, or None if this is a real question.

    None is the overwhelmingly common answer and the safe one: anything not
    matched here continues into the ordinary pipeline.
    """
    text = _normalise(message)
    if not text or len(text.split()) > MAX_WORDS:
        return None

    for kind, pattern in _PATTERNS:
        if pattern.match(text):
            return Reply(
                kind=kind,
                text=_TEXT[kind],
                suggest_recent=kind is not Courtesy.GREETING,
            )
    return None


__all__ = ["Courtesy", "Reply", "handle"]
