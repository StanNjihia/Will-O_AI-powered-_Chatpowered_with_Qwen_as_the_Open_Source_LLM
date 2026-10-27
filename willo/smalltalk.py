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
    WELLBEING = "wellbeing"      # "how are you?"
    ABOUT_ME = "about_me"        # "what can you do?", "are you a bot?"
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


# Longest message treated as a pleasantry. Every pattern below must match the
# WHOLE message, so a longer one is only ever a pleasantry with a greeting or
# an address around it; "thanks for the article about the nurses' strike, is
# there more" still matches nothing and goes to search.
MAX_WORDS = 8

# A pleasantry is built from parts, any of which may be missing: a greeting
# word, then who it is addressed to, then the pleasantry itself, then perhaps
# the address again. "Hey Will-O, how are you doing?" fell through to search
# (2026-10-22) because only fixed phrases were listed; built from parts, a
# combination nobody listed still matches. Nobody has to name anyone: "how
# are you" alone is enough. Swahili and Sheng belong here for the same
# reason they are in the glossary: Willow's readers write in them.
_HELLO = (r"(?:hi+|hey+|hello+|hallo|helo|yo|howdy|greetings|hujambo|jambo|salam|shikamoo|"
          r"sasa|niaje|mambo|habari(?:\s+(?:yako|zako|za\s+\w+))?|"
          r"good\s+(?:morning|afternoon|evening|day))")
_TO = r"(?:will\s?o|willo|bot|buddy|friend|there|guys|team|you)"
_HOW = (r"(?:how\s+(?:are|r)\s+(?:you|u|ya)(?:\s+(?:doing|keeping|holding\s+up))?(?:\s+today)?|"
        r"how\s+(?:is|s)\s+(?:it\s+going|your\s+day|life|everything)|"
        r"how(?:'s|s)\s+(?:it\s+going|your\s+day|life|everything)|"
        r"how\s+have\s+you\s+been|how\s+do\s+you\s+do|how\s+you\s+doing|"
        r"what(?:'s|s|\s+is)?\s+up|wassup|sup|you\s+(?:good|ok|okay|well|alright)|"
        r"(?:i\s+)?hope\s+you(?:'re|\s+are)\s+(?:well|good|okay)|"
        r"mambo\s+vipi|vipi|uko\s+(?:aje|poa|sawa|fiti)|"
        r"habari\s+za\s+(?:leo|asubuhi|mchana|jioni))")
_POLITE = r"(?:ok(?:ay)?\s+|well\s+|great\s+)?"

_PATTERNS: list[tuple[Courtesy, re.Pattern]] = [
    (Courtesy.THANKS, re.compile(
        rf"^{_POLITE}(thanks?(\s+(a\s+lot|so\s+much|again))?|thank\s*(you|u)(\s+(so\s+much|very\s+much))?|"
        r"thx|ty|asante(\s*sana)?|shukran|much\s*appreciated|appreciate\s*(it|you)|"
        rf"nice\s*one|perfect|great)(\s+{_TO})?$")),
    (Courtesy.FAREWELL, re.compile(
        rf"^{_POLITE}(bye|bye\s*bye|goodbye|good\s*bye|cheers|later|see\s*(you|ya)"
        r"(\s*later)?|kwaheri|tutaonana|baadaye|good\s*night|"
        rf"that('| i)?s\s*all|i'?m\s*done|nimemaliza)(\s+{_TO})?$")),
    (Courtesy.WELLBEING, re.compile(
        rf"^(?:{_HELLO}\s+)?(?:{_TO}\s+)?{_HOW}(?:\s+{_TO})?$")),
    # About Will-O itself. Whole-message only, so "who are you quoting in
    # the SHA story?" is still a question about the story.
    (Courtesy.ABOUT_ME, re.compile(
        rf"^(?:{_HELLO}\s+)?(?:{_TO}\s+)?(?:"
        r"(?:what|who)\s+(?:are|r)\s+(?:you|u)|"
        r"what\s+(?:can|do)\s+(?:you|u)\s+do|what\s+can\s+i\s+ask(?:\s+you)?|"
        r"how\s+(?:do|does)\s+(?:you|this|it)\s+work|"
        r"are\s+(?:you|u)\s+(?:a\s+|an\s+)?(?:bot|robot|human|real|person|ai|machine|chatbot|computer)|"
        r"who\s+(?:made|built|created|programmed|trained|owns|runs)\s+(?:you|u)|"
        r"(?:what|who)\s+is\s+(?:will\s?o|willo|this(?:\s+bot)?)|"
        r"how\s+can\s+(?:you|u)\s+help(?:\s+me)?|help(?:\s+me)?)"
        rf"(?:\s+{_TO})?$")),
    (Courtesy.GREETING, re.compile(
        rf"^{_HELLO}(?:\s+{_TO})?$")),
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
    Courtesy.WELLBEING: (
        "I'm doing well, thank you for asking. I'm here to help you find "
        "Willow Health Media's reporting on any health subject."
    ),
    # Sent exactly as written, never drafted: what Will-O can do is a fact a
    # model must not embellish.
    Courtesy.ABOUT_ME: (
        "I'm Will-O, an automated guide to Willow Health Media's published "
        "journalism. Ask me what Willow has reported on a health subject, a "
        "county or one of its dashboards, and I'll point you to the pieces. "
        "I only share what Willow has published, and I'm not a doctor."
    ),
    Courtesy.THANKS: "You're welcome.",
    Courtesy.FAREWELL: "Thanks for stopping by.",
}


def _normalise(message: str) -> str:
    # Either apostrophe, as everywhere else (willo/words.py): phones send "how’s".
    text = message.strip().lower().replace("’", "'").replace("‘", "'")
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
                # A reader saying hello or asking how Will-O is has not
                # finished; only thanks and goodbyes get "before you go".
                suggest_recent=kind not in (Courtesy.GREETING, Courtesy.WELLBEING,
                                            Courtesy.ABOUT_ME),
            )
    return None


# The courtesy AROUND a question. The Monte Carlo study (2026-10-27) wrapped
# the regression questions the way readers do, and the wrapper alone knocked
# them off their code paths: "Sasa, cancer in nairobi", "Quick one: how many
# deaths?", "what is the latest story on Ebola tafadhali", "what can you do?
# Asante" passed 38 of 56. Every path matched the question, and the question
# no longer started or ended where the path expected. So the wrapper is set
# aside once, here, before any path reads the question, rather than each
# path learning every greeting.
#
# Built from the same parts as the pleasantries above, so a greeting added to
# _HELLO is set aside in front of a question too.
_ADDRESS = r"(?:will[\s-]?o|willo|bot|buddy|friend|there|guys|team)"
_OPENER = re.compile(
    # "sasa hivi" is "right now", not a greeting.
    rf"^\s*(?:(?!sasa\s+hivi)(?:{_HELLO})(?:[\s,]+{_ADDRESS})?"
    r"|quick\s+(?:one|question|q)|one\s+(?:more\s+)?question|"
    r"(?:hi|hey|hello)?[\s,]*(?:can|could)\s+you\s+help(?:\s+me)?\s*\?|"
    r"please|pls|plz|tafadhali|naomba|excuse\s+me|will[\s-]?o|willo)"
    r"\s*[,:;.!–—-]*\s+",
    re.I,
)
_CLOSER = re.compile(
    r"[\s,]*(?:please|pls|plz|tafadhali|asante(?:\s+sana)?|shukran|"
    r"thanks?(?:\s+(?:a\s+lot|so\s+much))?|thank\s+(?:you|u)|thx|ty)"
    r"\s*[.!]*\s*$",
    re.I,
)


def core(message: str) -> str:
    """The question inside its courtesy: "Sasa, X tafadhali" -> "X".

    Returns the message unchanged when nothing is left once the courtesy is
    set aside ("Asante sana", "Hello Will-O"): that IS the message, and
    handle() answers it.
    """
    text = message.strip()
    if handle(text) is not None:
        return message
    while True:
        stripped = _CLOSER.sub("", _OPENER.sub("", text, count=1), count=1).strip()
        if stripped == text:
            break
        text = stripped
    return text or message


__all__ = ["Courtesy", "Reply", "core", "handle"]
