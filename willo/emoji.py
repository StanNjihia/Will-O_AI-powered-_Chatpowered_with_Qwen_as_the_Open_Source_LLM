"""
Emoji policy, enforced rather than requested.

Why this is code and not prompt text
------------------------------------
The system prompt already tells Will-O which emoji it may use, when, and
where. It was asked to write "Hello 👋, I'm Will-O" and produced
"Hello, I'm Will-O … 👋" instead. That is the ordinary failure mode of prompt
instructions: followed most of the time, quietly ignored some of the time, and
nobody notices which until a reader sees it.

Placement is cosmetic. The rest of this module is not:

    A cheerful mark beside bad news reads as though the newsroom is not
    paying attention.

That is a real editorial failure and it cannot be left to chance, so every
answer passes through here on the way out. The module REPAIRS rather than
rejects -- a misplaced wave is fixed in microseconds, where regenerating the
whole answer would cost a second and might land somewhere else wrong.

The whole policy
----------------
One emoji exists: the wave. It appears only in the first message of a session,
only in an ordinary answer, only immediately after the greeting word, and
never when the answer touches a somber subject. Everything else pictographic
is removed.
"""

from __future__ import annotations

import re
import unicodedata

# --- the allowed set --------------------------------------------------------

# One emoji, deliberately.
#
# An earlier version allowed four — a wave plus category markers for
# dashboards, video and articles. Narrowed to one on the newsroom's call, and
# it is the better design: every additional emoji is another placement rule,
# another judgement about when it is appropriate, and another way for an
# answer to look wrong. A single greeting gesture has exactly one correct
# position and one correct moment, which is a policy that can be enforced
# rather than hoped for.
WAVE = "\U0001F44B"        # 👋

WARMTH = frozenset({WAVE})
ALLOWED = frozenset({WAVE})

# Answer kinds that may carry any emoji at all. Mirrors SMILE_AFTER in the
# widget, and for the same reason: a refusal or a crisis response is not a
# moment for decoration.
EMOJI_OK_KINDS = frozenset({"generated", "not_covered"})

# --- detection --------------------------------------------------------------
#
# Broad on purpose. The job is not to classify emoji correctly, it is to find
# anything pictographic so that whatever is not on the allow-list can be
# removed. Over-matching costs a stripped character; under-matching ships a
# 🎉 next to a death toll.
_EMOJI = re.compile(
    "["
    "\U0001F000-\U0001FAFF"   # pictographs, emoticons, transport, symbols
    "\U00002600-\U000027BF"   # misc symbols and dingbats
    "\U00002190-\U000021FF"   # arrows
    "\U00002B00-\U00002BFF"   # misc symbols and arrows
    "\U0000FE00-\U0000FE0F"   # variation selectors
    "\U0001F1E6-\U0001F1FF"   # regional indicators (flags)
    "\U00002300-\U000023FF"   # misc technical (⌚ ⏰ …)
    "]+",
    flags=re.UNICODE,
)

# Subjects where warmth is wrong regardless of what kind of answer this is.
# Checked against the ANSWER, not the question: a reader may ask a neutral
# question ("what did Willow report on maternal health in Mandera?") and get an
# answer that is mostly about women dying.
_SOMBER = re.compile(
    r"\b(died|dies|dying|death|deaths|dead|killed|kill|fatal\w*|mortality|"
    r"suicide|self[- ]harm|murder\w*|massacre|rape|raped|assault\w*|"
    r"abuse[ds]?|violence|bereave\w*|funeral|grief|grieving|"
    r"cancer|terminal|stillbirth|miscarriage|maternal deaths|"
    r"outbreak|epidemic|famine|starv\w*|malnourish\w*|"
    r"stockout|shortage|crisis|emergency)\b",
    re.I,
)

# Greeting phrases the wave may follow. Placement is defined as "immediately
# after the greeting phrase and before its punctuation" -- the one position
# that reads as a wave rather than as an afterthought.
#
# Longer phrases are listed first: "hi there" must beat "hi", or the wave
# lands mid-phrase and produces "Hi [wave], there, I'm Will-O".
#
# Groups: leading space, greeting phrase, spacing, its punctuation, spacing,
# the rest. DOTALL because answers run to several paragraphs.
_GREETING = re.compile(
    r"^(\s*)"
    r"((?:hello there|hi there|hey there|hello|hi|hey|habari|jambo|karibu|"
    r"good (?:morning|afternoon|evening)))"
    r"([ 	]*)([,!.—-]?)([ 	]*)(.*)$",
    re.I | re.S,
)


def contains_somber_subject(text: str) -> bool:
    """Whether the text is about something a wave should not sit beside."""
    return bool(_SOMBER.search(text))


def _strip_all(text: str) -> str:
    cleaned = _EMOJI.sub("", text)
    # Remove the space and stray comma an excised emoji leaves behind, without
    # disturbing ordinary punctuation.
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def _place_wave(text: str) -> str:
    """Put the wave immediately after the greeting word, or drop it.

    "Hello, I'm Will-O … 👋"  ->  "Hello 👋, I'm Will-O …"

    If there is no greeting word to attach to, the wave is removed rather than
    left dangling. A wave with nothing to greet is just a decoration, and the
    policy is that emoji do a job or go.
    """
    without = _EMOJI.sub("", text)
    without = re.sub(r"\s+([,.;:!?])", r"\1", without)
    without = re.sub(r"[ \t]{2,}", " ", without).strip()

    match = _GREETING.match(without)
    if not match:
        return without

    lead, greeting, _, punct, _, rest = match.groups()
    # The greeting's own punctuation is preserved and moved to AFTER the wave,
    # so "Hello, I'm Will-O" becomes "Hello 👋, I'm Will-O" rather than
    # "Hello 👋 I'm Will-O". A greeting with no punctuation gets a comma, which
    # is what every natural phrasing of this uses.
    punct = punct or ","
    if not rest:
        return f"{lead}{greeting} {WAVE}".rstrip()
    return f"{lead}{greeting} {WAVE}{punct} {rest}".rstrip()


def normalise(
    text: str,
    kind: str = "generated",
    first_message: bool = False,
) -> tuple[str, list[str]]:
    """Apply the emoji policy to one outgoing answer.

    Args:
        text: the answer as written.
        kind: the pipeline's classification -- crisis, refusal, withheld,
            not_covered, generated.
        first_message: whether this is the opening message of a session. The
            wave is a greeting, and a greeting only works once.

    Returns the corrected text and a list of what was changed, which the
    caller logs. The notes matter: if this module is constantly repairing the
    same thing, the prompt needs fixing too, and silent repair would hide that.
    """
    notes: list[str] = []
    found = _EMOJI.findall(text)
    if not found:
        return text, notes

    # 1. Wrong kind of answer -> no emoji at all.
    if kind not in EMOJI_OK_KINDS:
        notes.append(f"stripped all emoji from a {kind} response")
        return _strip_all(text), notes

    present = {ch for group in found for ch in group}

    # 2. Anything outside the allow-list goes, whatever it is.
    disallowed = {ch for ch in present if ch not in ALLOWED and not _is_modifier(ch)}
    if disallowed:
        notes.append("removed emoji outside the allowed set: " + " ".join(sorted(disallowed)))

    # 3. The wave goes anywhere near a somber subject, and on any message but
    #    the first. It is a greeting, and a greeting works once.
    somber = contains_somber_subject(text)
    drop_warmth = somber or not first_message
    if somber and (present & WARMTH):
        notes.append("removed warmth emoji: the answer covers a somber subject")
    elif (present & WARMTH) and not first_message:
        notes.append("removed warmth emoji: not the first message of the session")

    keep = set(ALLOWED)
    if drop_warmth:
        keep -= WARMTH

    # 4. At most one. Keep the first survivor and remove the rest.
    kept_once = False
    extras_removed = 0
    out_chars = []
    for ch in text:
        if not _EMOJI.match(ch) or _is_modifier(ch):
            out_chars.append(ch)
            continue
        if ch in keep and not kept_once:
            out_chars.append(ch)
            kept_once = True
        elif ch in keep:
            extras_removed += 1
    # Counted, then reported once. Appending inside the loop produced the same
    # sentence three times for "👋👋👋👋", which makes the log harder to read
    # and hides how often the policy is really firing.
    if extras_removed:
        notes.append(f"removed {extras_removed} extra emoji: one per message")

    cleaned = "".join(out_chars)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    # 5. Placement. Only the wave has a required position.
    if WAVE in cleaned:
        placed = _place_wave(cleaned)
        if placed != cleaned:
            # _place_wave drops the wave entirely when there is no greeting to
            # attach it to. Say which happened: a note claiming the wave was
            # "moved" when it was deleted sends the next maintainer looking for
            # a bug in the wrong place.
            notes.append(
                "moved the wave to follow the greeting word"
                if WAVE in placed
                else "removed the wave: no greeting word to attach it to"
            )
        cleaned = placed

    return cleaned, notes


def _is_modifier(ch: str) -> bool:
    """Variation selectors and skin-tone modifiers ride along with a base
    character and must not be counted as emoji in their own right."""
    return unicodedata.category(ch) in {"Mn", "Cf"} or "\U0001F3FB" <= ch <= "\U0001F3FF"
