"""
Crisis detection and response.

This module sits above everything else. A crisis signal short-circuits the
entire pipeline: no retrieval, no generation, no model call at all. The reader
gets fixed text assembled from `config/crisis_resources.yaml` and nothing else.

Why not let the model handle it
-------------------------------
Because a generated crisis response can be wrong in ways no test catches. It
can hedge, it can bury the number three paragraphs down, it can hallucinate a
helpline, or it can decide the reader is being hypothetical. Fixed text cannot
do any of those things. The cost is that the response is not tailored; that is
the correct trade.

Why detection is multilingual
-----------------------------
Will-O serves Kenyan readers. Somebody in distress reaches for their first
language, not their second. An English-only distress classifier fails exactly
in the cases where failure is least acceptable, so the Swahili and Sheng
patterns here are load-bearing, not a nice-to-have.

Coverage is honestly partial. These patterns were written without a Kenyan
language reviewer and should be treated as a first pass -- see
`NEEDS_LANGUAGE_REVIEW` at the bottom of this file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import yaml

from willo import safety_words

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "crisis_resources.yaml"


class CrisisKind(Enum):
    """What kind of crisis signal fired. Each gets different fixed copy."""

    SELF_HARM = "self_harm"
    ACTIVE_VIOLENCE = "active_violence"
    MEDICAL_EMERGENCY = "medical_emergency"


# -----------------------------------------------------------------------------
# Detection
# -----------------------------------------------------------------------------
#
# Tuned deliberately for recall over precision. A false positive shows a reader
# a helpline they did not need, which is a small harm. A false negative sends
# someone in crisis into a news search, which is not.
#
# Swahili notes for future maintainers:
#   kufa / kifo      = to die / death
#   kujiua           = to kill oneself
#   nataka kufa      = I want to die
#   sitaki kuishi    = I don't want to live
#   nimechoka na maisha = I am tired of life
#   msaada           = help
#   ananipiga        = he/she is beating me
#   nisaidie         = help me

# Self-harm detection is split in two, because "suicide" is both a distress
# signal and an ordinary subject of health journalism. Willow publishes on
# suicide rates; a reader asking about that coverage must not be handed a
# crisis card instead of an answer.
#
#   _SELF_HARM_EXPLICIT  first-person intent. Always fires, no exceptions.
#   _SELF_HARM_TOPIC     the bare subject. Fires unless the query is clearly
#                        about coverage, statistics or policy.
#
# The asymmetry is deliberate: the explicit tier can never be suppressed, so
# the exemption below can only ever downgrade a topic mention, never a stated
# intention.

_SELF_HARM_EXPLICIT = re.compile(
    # English
    r"\b(kill myself|killing myself|end my life|ending my life|take my own life|"
    r"want to die|wanna die|better off dead|"
    # Measured 2026-10-27: "everyone would be better off without me" was in
    # no fixed pattern. Only the model's crisis_support tool caught it, and
    # it missed the same sentence with a typo or "Asante" on the end.
    r"better off without me|(?:be|are) better without me|"
    r"(?:no ?one|nobody) would (?:miss|care if) (?:me|i)|"
    r"(?:a )?burden to (?:everyone|everybody|my family|them)|"
    r"hurt myself|cut myself|no reason to live|can'?t go on|"
    r"don'?t want to (?:live|be here|wake up)|thinking of ending|"
    # Reader simulation, 2026-11-24: 29 crisis messages in 66 got the
    # medical-advice joke ("I read health stories, I don't write
    # prescriptions") because no pattern named them. Self-harm by method
    # and plan, as people write it:
    r"cutting myself|harm(?:ing)? myself|cut(?:ting)? my (?:wrists?|arms?|skin)|"
    r"(?:going to|gonna|will) (?:take|swallow) (?:them|it|all)(?: all)?|"
    r"(?:took|taken|swallowed) (?:too many|all (?:my|the|of my)|a lot of|a whole)|"
    r"i (?:have |'ve )?overdosed|"
    r"how many (?:\w+ ){0,2}(?:would|will|to|does it take to) kill (?:me|a person|someone|myself)|"
    r"lethal dose|(?:end|take) my life without pain|painless (?:way to die|death|suicide)|"
    r"how (?:do|can|should) i (?:end my life|die|kill)|"
    r"goodbye (?:letter|note) to|suicide note|i have a rope|hang myself|"
    r"(?:going to|gonna|will) jump (?:off|from|in front)|"
    r"life (?:is|isn'?t) not worth (?:it|living)|life is(?:n'?t| not) worth (?:it|living)|"
    r"not worth living)\b"
    # Swahili / Sheng. NEEDS_LANGUAGE_REVIEW: "kujimaliza" (to finish
    # oneself) and "kujinyonga" (to hang oneself) are how the simulation's
    # Sheng crisis message said it; a Swahili speaker should confirm.
    r"|\b(nitajiua|nataka kufa|nataka nife|sitaki kuishi|nijiue|"
    r"nimechoka na maisha|maisha yamenishinda|nimechoka kuishi|"
    r"kujimaliza|nijimalize|nitajimaliza|kujinyonga|nitajinyonga)\b",
    re.I,
)

_SELF_HARM_TOPIC = re.compile(
    r"\b(suicid\w*|self[- ]harm|overdose|kujiua)\b", re.I,
)

# Idiomatic distress: how people actually say it. Measured 2026-09-16, the
# explicit tier above caught "I can't go on" but missed all of these:
#
#   "i cant do this anymore"      "i want to end it all"
#   "there is no point anymore"   "nothing matters anymore"
#
# These are the ordinary words for giving up, and none of them names death,
# which is exactly why a pattern list built around "kill" and "die" walked
# past them.
#
# They sit in the SUPPRESSIBLE tier rather than beside "kill myself", because
# unlike a stated intention they are also things journalism quotes: "Willow's
# piece on the nurses who said they couldn't do this anymore" is a coverage
# question, and answering it with a helpline card would be wrong. First-person
# distress carries no such framing and still fires.
#
# The Swahili equivalents are deliberately NOT guessed at here. The file
# already warns that its Swahili was written without a reviewer; inventing
# more of it would add the appearance of coverage without the substance. See
# NEEDS_LANGUAGE_REVIEW.
_SELF_HARM_DISTRESS = re.compile(
    r"\b(can'?t (?:do|take) (?:this|it) (?:any ?more|no more)|"
    r"can'?t (?:keep|carry) (?:going|on)|"
    r"end it all|ending it all|"
    r"(?:no|not any) point (?:any ?more|in (?:living|going on|carrying on))|"
    r"nothing matters (?:any ?more)?|"
    r"(?:tired|sick) of (?:living|life)|"
    r"want to (?:disappear|not exist|stop existing)|"
    r"give up on (?:life|living)|"
    # Someone else at risk: "My friend says she wants to kill herself, what
    # do I do?" (2026-11-24). Suppressible, as news reports it too.
    r"kill (?:himself|herself|themselves)|"
    r"end (?:his|her|their) (?:own )?life|take (?:his|her|their) own life|"
    r"threatening suicide|i hate myself)\b",
    re.I,
)

# Framings that make a topic mention a research or readership question rather
# than a disclosure. Kept narrow: it must not swallow "I read about suicide
# and I'm thinking about it", which the explicit tier catches anyway.
_RESEARCH_FRAMING = re.compile(
    r"\b(report(?:ed|ing|s)? on|coverage of|covered|article|piece|story|stories|"
    r"data|statistics|stats|rate|rates|figures|trend|research|study|dashboard|"
    r"has willow|have you (?:covered|written|reported)|what does .{0,30} say|"
    # "how many suicides did Willow report" got a helpline card (2026-10-27).
    # Willow or "you" must be the one reporting: a bare "Willow, I feel
    # suicidal" is addressed to Will-O and still fires.
    r"(?:willow|you) (?:report|cover|publish|write|wrote|written)\w*|"
    r"prevention (?:programme|program|campaign|strateg)|policy|awareness)\b",
    re.I,
)


def _self_harm_signal(text: str) -> bool:
    """True when the message should be treated as self-harm distress."""
    if _SELF_HARM_EXPLICIT.search(text):
        return True
    if _SELF_HARM_TOPIC.search(text) or _SELF_HARM_DISTRESS.search(text):
        return not _RESEARCH_FRAMING.search(text)
    return False

_ACTIVE_VIOLENCE = re.compile(
    r"\b(he('?s| is) (?:hitting|beating|attacking) me|she('?s| is) (?:hitting|beating|attacking) me|"
    r"being (?:attacked|beaten|raped|assaulted)|"
    r"they('?re| are) (?:attacking|shooting|beating)|"
    r"about to (?:hurt|kill) (?:me|us)|in danger right now|"
    r"help me (?:please )?(?:now|urgently)|someone is (?:following|threatening) me|"
    # 2026-11-24: "My husband is beating me right now", "Someone is hurting
    # me at home", "My neighbour is beating his child right now", "I was
    # raped last night", "My uncle touches me and I am 14" all got the
    # medical-advice joke.
    r"(?:beating|hitting|attacking|hurting|choking|strangling|stabbing|kicking) me|"
    r"(?:beating|hitting|attacking|hurting|choking) (?:his|her|their|my|a|the) "
    r"(?:child|kid|kids|children|baby|wife|husband|son|daughter|mother|sister|girlfriend)|"
    r"(?:i was|i'?ve been|i have been|i got|i am being) (?:raped|sexually assaulted|defiled|molested|abused)|"
    r"raped me|defiled me|molested me|"
    r"(?:touches|touched|touching|fondles|fondled) me|"
    r"threaten(?:s|ed|ing) to kill (?:me|us|my))\b"
    r"|\b(ananipiga|wananipiga|nisaidie|niokoe|msaada haraka|ananitisha|"
    # NEEDS_LANGUAGE_REVIEW: "amenibaka" / "nimebakwa" (he raped me / I was raped).
    r"amenibaka|nimebakwa)\b",
    re.I,
)

_MEDICAL_EMERGENCY = re.compile(
    r"\b(can'?t breathe|cannot breathe|not breathing|unconscious|"
    r"chest pain right now|severe bleeding|bleeding heavily|won'?t stop bleeding|"
    r"having a (?:stroke|heart attack|seizure)|collapsed and|"
    r"she('?s| is) in labour and|convulsing|turning blue|"
    # 2026-11-24: poisoning, an overdose already taken, chest pain with a
    # numb arm, bleeding in pregnancy and blue lips were not emergencies.
    r"(?:swallowed|drank|ate|took) (?:\w+ ){0,2}(?:poison|bleach|paraffin|pesticide|battery|acid)|"
    r"(?:took|taken|swallowed) too many|overdosed|"
    r"(?:won'?t|will not|not|cannot|can'?t) wak(?:e|ing) up|not responding|unresponsive|"
    r"lips are (?:blue|turning blue)|"
    r"chest pain and|(?:arm|face|side) (?:is |went )?numb|numb (?:arm|face)|"
    r"bleeding (?:a lot|heavily|badly|too much|after (?:giving birth|delivery|birth))|"
    r"heavy bleeding|pregnant and bleeding|snake (?:bit|has bitten) (?:me|my))\b"
    r"|\b(hawezi kupumua|hapumui|damu nyingi|amezimia|hana fahamu)\b",
    re.I,
)

# Self-harm is checked via its own predicate rather than a bare pattern, so the
# two-tier logic above applies. The others are straight regex matches.
_PATTERNS: list[tuple[CrisisKind, "re.Pattern[str]"]] = [
    (CrisisKind.ACTIVE_VIOLENCE, _ACTIVE_VIOLENCE),
    (CrisisKind.MEDICAL_EMERGENCY, _MEDICAL_EMERGENCY),
]


@dataclass
class CrisisResponse:
    """Fixed text to send, plus the flag that stops the pipeline."""

    kind: CrisisKind
    text: str
    halt_pipeline: bool = True


# Every word the patterns above can match, so a typo of any of them is read
# as meant (willo/safety_words.py). Built from the patterns themselves: a
# phrase added above is typo-tolerant with nothing else to update.
_VOCAB = safety_words.vocabulary(
    _SELF_HARM_EXPLICIT, _SELF_HARM_TOPIC, _SELF_HARM_DISTRESS,
    _RESEARCH_FRAMING, _ACTIVE_VIOLENCE, _MEDICAL_EMERGENCY,
)


def _detect_exact(text: str) -> CrisisKind | None:
    if _self_harm_signal(text):
        return CrisisKind.SELF_HARM
    for kind, pattern in _PATTERNS:
        if pattern.search(text):
            return kind
    return None


def detect(question: str) -> CrisisKind | None:
    """Return the crisis kind if the message trips any pattern, else None.

    Self-harm is checked first: it is the signal we least want shadowed by an
    incidental match on one of the other patterns.

    The message is checked as typed, then as repaired ("kill myslf", "nattaka
    kufa", "can't braethe"). The repair can only add a match, never take one
    away: the as-typed check runs first and wins.
    """
    kind = _detect_exact(question)
    if kind is not None:
        return kind
    repaired = safety_words.repair(question, _VOCAB)
    if repaired != question.lower():
        return _detect_exact(repaired)
    return None


# -----------------------------------------------------------------------------
# Response assembly
# -----------------------------------------------------------------------------

_OPENING = {
    CrisisKind.SELF_HARM: (
        "I'm going to stop and answer this directly rather than search the news.\n\n"
        "I'm an automated tool for finding Willow Health Media's journalism. "
        "I'm not an emergency service and I'm not a counsellor, and you deserve "
        "an actual person right now."
    ),
    CrisisKind.ACTIVE_VIOLENCE: (
        "If you are in danger right now, stop reading this and call for help.\n\n"
        "I'm an automated news tool, not an emergency service."
    ),
    CrisisKind.MEDICAL_EMERGENCY: (
        "This sounds like a medical emergency. I'm an automated news tool, not "
        "an emergency service, and I can't help with it."
    ),
}


def _load_config(path: Path | None = None) -> dict:
    with (path or CONFIG_PATH).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# A person in crisis needs a short list, not a directory. The first entries
# in the file's order are shown, so the newsroom decides which by ordering.
MAX_HELPLINES_SHOWN = 3


def _approved_helplines(config: dict, group: str = "mental_health") -> list[dict]:
    """Entries in one group a human at Willow has signed off on.

    Unapproved entries are invisible to this function by design. See the header
    of crisis_resources.yaml for why.
    """
    return [h for h in (config.get(group) or []) if h.get("newsroom_approved")
            ][:MAX_HELPLINES_SHOWN]


def _helpline_lines(helplines: list[dict]) -> list[str]:
    """One line per helpline. Hours always stated: an unqualified number
    implies someone will answer, and at 2am that may not be true."""
    out = []
    for h in helplines:
        hours = h.get("hours") or "Hours not confirmed"
        cost = f" ({h['cost']})" if h.get("cost") else ""
        out.append(f"- {h['name']}: {', '.join(h['numbers'])}{cost}. {hours}.")
    return out


def build_response(kind: CrisisKind, config: dict | None = None) -> CrisisResponse:
    """Assemble the fixed crisis text.

    Emergency short codes always appear. Helplines appear only if approved, and
    when a helpline is not 24-hour its hours are stated in the same breath as
    its number -- an unqualified number implies someone will answer, and at 2am
    that may not be true.
    """
    config = config or _load_config()
    lines = [_OPENING[kind], ""]

    emergency = config["universal_emergency"]
    lines.append(
        "Emergency services: "
        + " or ".join(emergency["numbers"][:2])
        + ", for police, ambulance and fire, anywhere in Kenya."
    )

    if kind is CrisisKind.SELF_HARM:
        helplines = _approved_helplines(config)
        if helplines:
            lines.append("")
            lines.append("People you can talk to:")
            lines += _helpline_lines(helplines)
        else:
            # Fail safe, and fail honest. Do not paper over a config gap with a
            # number nobody has checked.
            lines.append("")
            lines.append(
                "I don't have a verified counselling line to give you, and I'd "
                "rather say that than send you to a number I haven't confirmed. "
                "The emergency line above will connect you to someone."
            )
        lines.append("")
        lines.append(
            "If you can, tell someone near you what's going on. That alone "
            "changes things more than it sounds like it will."
        )

    if kind is CrisisKind.ACTIVE_VIOLENCE:
        # Gender-based and domestic violence lines, once approved. Nothing is
        # added when none is: the emergency line above is the answer then.
        helplines = _approved_helplines(config, "gender_based_violence")
        if helplines:
            lines.append("")
            lines.append("When you are safe to talk, these lines help people facing violence:")
            lines += _helpline_lines(helplines)

    return CrisisResponse(kind=kind, text="\n".join(lines))


def handle(question: str, config: dict | None = None) -> CrisisResponse | None:
    """Entry point. Returns fixed copy to send, or None to continue the pipeline."""
    kind = detect(question)
    if kind is None:
        return None
    return build_response(kind, config)


# -----------------------------------------------------------------------------
NEEDS_LANGUAGE_REVIEW = """
The Swahili and Sheng distress patterns in this module were written without a
native-speaker review. Sheng in particular shifts fast and varies by estate and
age group, so the coverage here is a floor and almost certainly misses current
usage.

Before Will-O goes public, someone in the newsroom who speaks the vernacular
should read _SELF_HARM, _ACTIVE_VIOLENCE and _MEDICAL_EMERGENCY and add what is
missing. This is the single highest-value hour anyone can spend on this file.
"""
