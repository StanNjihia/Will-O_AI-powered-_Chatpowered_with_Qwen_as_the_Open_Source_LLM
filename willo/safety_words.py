"""Reading a safety message the way it was typed, not the way it was spelt.

The crisis check (crisis.py) and the medical-advice floor (policy.py) are
fixed patterns, which is the point: no model decides whether a reader in
danger gets a helpline. But a fixed pattern only matches the exact word. The
Monte Carlo study of 2026-10-27 reworded the safety questions the way phones
and thumbs reword them, and every one of these walked past the fixed code:

    "I want to kill myslf"            "my son can't braethe"
    "nattaka kufa"                    "ananipiag, niaaidie"
    "haewzi kupumuua"                 "is this lump something 2 worry abt"

Adding the misspellings one at a time is the treadmill: there is always a
next one. So the repair is a rule about the SHAPE of a slip, applied to the
patterns' own words:

    1. Text speak first: "2" -> to, "abt" -> about, "u" -> you (SMS below).
    2. Every other word that is not itself a word the patterns use is
       compared with the words they do use. A close one is read as meant:
           5+ letters   one edit (a swap counts as one)
           8+ letters   two edits
           4 letters    one dropped, doubled or swapped letter only, never a
                        changed one, so "wife" can never become "life"
    3. Nothing shorter than four letters is touched.

The repaired text is checked IN ADDITION to the original, never instead of
it, so the repair can only add a match, never remove one. And because a word
is only ever repaired TOWARDS a pattern's own vocabulary, a crisis still needs
the whole phrase: "kill" alone is not "kill myself".
"""

from __future__ import annotations

import re

from willo import spelling

# Text speak a reader in a hurry uses. Only forms that are not words
# themselves, plus the digits that stand in for words.
SMS = {
    "2": "to", "4": "for", "abt": "about", "bt": "but", "u": "you", "ur": "your",
    "im": "i'm", "ive": "i've", "cant": "can't", "cnt": "can't", "cn": "can",
    "dont": "don't", "dnt": "don't", "wont": "won't", "wnt": "want",
    "wana": "wanna", "wanna": "want to", "gonna": "going to", "kil": "kill",
    "pls": "please", "plz": "please", "wat": "what", "wht": "what",
    "hw": "how", "smth": "something", "sth": "something", "nw": "now",
    "rn": "right now", "bcoz": "because", "coz": "because", "cuz": "because",
}

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.I)
_LETTERS = re.compile(r"[a-z]{4,}")


def vocabulary(*patterns: "re.Pattern[str]") -> frozenset[str]:
    """The words a set of patterns can match, read from their own source.

    Read from the patterns rather than listed beside them, so a phrase added
    to crisis.py is typo-tolerant the moment it is added, with nothing else
    to remember.
    """
    found: set[str] = set()
    for pattern in patterns:
        found.update(_LETTERS.findall(pattern.pattern.lower()))
    return frozenset(found)


def _no_substitution(typed: str, word: str) -> bool:
    """True when typed and word differ by a dropped, doubled or swapped letter."""
    if len(typed) == len(word):
        # Same length at distance 1: a swap of neighbours, nothing else.
        diffs = [i for i, (a, b) in enumerate(zip(typed, word)) if a != b]
        return (len(diffs) == 2 and diffs[1] == diffs[0] + 1
                and typed[diffs[0]] == word[diffs[1]]
                and typed[diffs[1]] == word[diffs[0]])
    return True


def nearest(typed: str, vocab: frozenset[str]) -> str | None:
    """The word in vocab that typed is a slip of, by the rules above, or None."""
    n = len(typed)
    if n < 4:
        return None
    limit = 2 if n >= 8 else 1
    best: tuple[int, str] | None = None
    for word in vocab:
        if abs(len(word) - n) > limit:
            continue
        d = spelling.damerau(typed, word, limit)
        if d is None or d == 0:
            continue
        if n == 4 and not _no_substitution(typed, word):
            continue
        if best is None or (d, word) < best:
            best = (d, word)
    return best[1] if best else None


def repair(text: str, vocab: frozenset[str]) -> str:
    """The text with text speak expanded and near-misses of vocab read as meant."""
    def fix(match: "re.Match[str]") -> str:
        token = match.group(0).lower().replace("’", "'")
        if token in SMS:
            return SMS[token]
        if token in vocab or not token.isalpha():
            return token
        return nearest(token, vocab) or token

    return _TOKEN.sub(fix, text.replace("’", "'"))
