"""Scoring typos the way search engines do, and the small words in between.

Two jobs, both cheap and offline:

1. SMALL WORDS. "What is teh latest article" -- spelling.py only ever looks
   at subject words of six letters or more, so "teh" survived, and the
   question missed the recency path. Common typos of everyday words are fixed
   silently before anything else reads the question (fix_common), the way a
   search engine never mentions correcting "teh".

2. SUBJECT WORDS: how sure is a correction? A fixed edit-distance cut-off
   treats every one-letter slip alike. Search engines score instead (the
   "noisy channel"): how common the candidate word is, against how likely
   THIS mistake is -- neighbouring keys, k for c, a doubled or dropped
   letter, two letters swapped are cheap; an unrelated letter is not.
   judge() turns the scores into Google's two levels:

       correct   one candidate clearly ahead -> searched, "Showing results for"
       suggest   plausible but not certain   -> "Did you mean ...?" offered,
                                                the reader's words searched
       None      nothing close enough        -> left alone

Every candidate is a word Willow's archive actually uses (vocab), so a
correction can never introduce a subject the newsroom has not covered.
"""

from __future__ import annotations

import math
import re

from willo import spelling
from willo import words as _words

# Typos of everyday words. Silent, like a search engine. Only words that are
# NOT themselves words, so nothing a reader meant is ever changed.
COMMON = {
    "teh": "the", "hte": "the", "th": "the", "tehre": "there", "thier": "their",
    "waht": "what", "whta": "what", "wat": "what", "wht": "what", "whats": "what's", "wat's": "what's",
    "hwo": "how", "hw": "how", "whre": "where", "wehre": "where", "wich": "which",
    "whcih": "which", "wen": "when", "wy": "why",
    "artcle": "article", "artical": "article", "aticle": "article", "articel": "article",
    "artciles": "articles", "articals": "articles",
    "lates": "latest", "latets": "latest", "latset": "latest", "lastest": "latest",
    "abotu": "about", "abuot": "about", "aobut": "about", "abt": "about",
    "wiht": "with", "wtih": "with", "adn": "and", "nad": "and",
    "storey": "story", "sotry": "story", "stroy": "story",
    "reprot": "report", "reoprt": "report", "publsihed": "published",
    "plz": "please", "pls": "please", "pliz": "please",
    "u": "you", "ur": "your", "abt": "about", "wil": "will",
    "willo": "willow", "wilow": "willow", "wiilow": "willow",
}

_WORD = _words.WORD


def fix_common(text: str) -> str:
    """Silently correct typos of everyday words, keeping the reader's casing."""
    def swap(m):
        word = m.group(0)
        fixed = COMMON.get(word.lower())
        if not fixed:
            return word
        return fixed.capitalize() if word[0].isupper() else fixed
    return _WORD.sub(swap, text or "")


# --- the cost of a mistake --------------------------------------------------

_KEYBOARD = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_NEAR: dict[str, set[str]] = {}
for _r, _row in enumerate(_KEYBOARD):
    for _c, _ch in enumerate(_row):
        near = set()
        for dr in (-1, 0, 1):
            rr = _r + dr
            if 0 <= rr < len(_KEYBOARD):
                for dc in (-1, 0, 1):
                    cc = _c + dc
                    if 0 <= cc < len(_KEYBOARD[rr]) and (dr or dc):
                        near.add(_KEYBOARD[rr][cc])
        _NEAR[_ch] = near

# Letters readers swap because they SOUND alike, in English and in the way
# Kenyan readers write English (k for c, double letters dropped).
_SOUND_ALIKE = [set(p) for p in ("ck", "kq", "sz", "sc", "fv", "bp", "dt", "mn",
                                 "ie", "iy", "ea", "ou", "ao", "uw", "lr", "gj")]


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if any(a in s and b in s for s in _SOUND_ALIKE):
        return 0.4
    if b in _NEAR.get(a, ()):
        return 0.5
    if a in "aeiou" and b in "aeiou":
        return 0.6
    return 1.0


def cost(typed: str, word: str) -> float:
    """Weighted Damerau-Levenshtein: how unlikely is it that `word` was meant?"""
    a, b = typed.lower(), word.lower()
    n, m = len(a), len(b)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = d[i - 1][0] + (0.4 if i > 1 and a[i - 1] == a[i - 2] else 1.0)
    for j in range(1, m + 1):
        d[0][j] = d[0][j - 1] + (0.4 if j > 1 and b[j - 1] == b[j - 2] else 1.0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            # A dropped or extra letter is cheap when it doubles its
            # neighbour ("dialisis"/"dialysis" aside, "colera"/"cholera").
            dele = 0.4 if i > 1 and a[i - 1] == a[i - 2] else (0.6 if a[i - 1] in "aeiouh" else 1.0)
            ins = 0.4 if j > 1 and b[j - 1] == b[j - 2] else (0.6 if b[j - 1] in "aeiouh" else 1.0)
            best = min(d[i - 1][j] + dele, d[i][j - 1] + ins,
                       d[i - 1][j - 1] + _sub_cost(a[i - 1], b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, d[i - 2][j - 2] + 0.5)      # swapped pair
            d[i][j] = best
    return d[n][m]


# --- deciding ---------------------------------------------------------------

MAX_COST = 2.6          # beyond this, not a typo of the word at all
CORRECT_COST = 1.8      # cheap enough to correct without asking...
CORRECT_MARGIN = 1.5    # ...if no other candidate scores within this
COST_WEIGHT = 3.0       # one unit of mistake = a factor of e^3 in frequency


def candidates(typed: str, vocab: dict[str, int], limit: int = 5) -> list[tuple[str, float, float]]:
    """(word, cost, score) for words Willow uses that `typed` could be, best first."""
    t = (typed or "").lower()
    if len(t) < 3 or not t.isalpha():
        return []
    sound = spelling.metaphone(t)
    out = []
    for w, n in vocab.items():
        if n < spelling.MIN_OCCURRENCES or w == t or abs(len(w) - len(t)) > 3 or not w.isalpha():
            continue
        if w[0] != t[0] and spelling.metaphone(w) != sound:
            continue
        if spelling.damerau(t, w, 3) is None and spelling.metaphone(w) != sound:
            continue
        c = cost(t, w)
        # Sounds identical AND spelled near enough to be the same word:
        # "nimonia"/"pneumonia". Sound alone is not enough -- "quantum" and
        # "condom" share a sound key and nothing else (first version).
        if sound and spelling.metaphone(w) == sound and c <= MAX_COST:
            c = min(c, max(1.2, c * 0.6))
        if c <= MAX_COST:
            out.append((w, round(c, 2), math.log(n + 1) - COST_WEIGHT * c))
    out.sort(key=lambda x: -x[2])
    return out[:limit]


def judge(typed: str, vocab: dict[str, int], alone: bool = False) -> tuple[str, str] | None:
    """("correct", word), ("suggest", word), or None.

    alone=True when the scorer is the only judge -- the 8B, which knows that
    "bitcoin" and "tango" are real words, is unavailable. Then it corrects
    only near-certain slips and suggests only short distances relative to
    the word's length. Measured on ten correctly spelled subjects Willow has
    never covered: before this, "quantum" became "condom".
    """
    options = candidates(typed, vocab)
    if not options:
        return None
    best = options[0]
    runner = options[1] if len(options) > 1 else None
    clear = runner is None or best[2] - runner[2] >= CORRECT_MARGIN
    if alone:
        if best[1] <= 0.6 and clear:
            return "correct", best[0]
        if best[1] <= 0.15 * len(typed):
            return "suggest", best[0]
        return None
    if best[1] <= CORRECT_COST and clear:
        return "correct", best[0]
    return "suggest", best[0]


def agrees(typed: str, proposal: str, vocab: dict[str, int]) -> bool:
    """Whether the scorer backs a correction the model proposed.

    Two independent judges agreeing is when Will-O corrects without asking.
    The model has context the scorer lacks ("tracoma in Narok" is trachoma,
    not trauma), so it is enough that the proposal is among the scorer's
    top two and within reach; outside that, the reader is asked instead.
    """
    top = [w for w, c, _ in candidates(typed, vocab, limit=2) if c <= MAX_COST]
    return proposal in top


# --- the words that pick a path ---------------------------------------------
#
# COMMON lists typos one by one, and the Monte Carlo study (2026-10-27) found
# the next ones the list did not have: "latest stry", "how many storis",
# "pdcasts", "data centter", "vidros", "aricle", "piecce". Each knocked a
# question off the code path its correct spelling takes. The words that pick
# a path are few, so a slip of any of them is read as meant by the same rule
# the safety checks use (safety_words: one edit, two from eight letters; at
# four letters a dropped, doubled or swapped letter only).
#
# Never a word the newsroom itself uses: "store" is not "story" and "piece"
# stays "piece". Only a token the archive does not contain is repaired.
ROUTING = frozenset({
    "latest", "newest", "recent", "story", "stories", "article", "articles",
    "piece", "pieces", "about", "podcast", "podcasts", "video", "videos",
    "dashboard", "dashboards", "centre", "center", "series", "published",
    "reported", "covered", "written", "summarise", "summarize", "summary",
    "doing", "deaths", "cases", "willow", "health", "media", "touching",
    "contact", "everything",
    # Courtesy too, so smalltalk.core can set a slip of it aside: "Asatne",
    # "tafadhail" (2026-10-27).
    "asante", "tafadhali", "please", "thanks", "hello",
})


# Swahili linking words readers mix into an English question. The paths are
# written in English, so "how many stories kuhusu cancer" lost its count and
# "na in Mombasa?" its follow-up. Only words whose English is not in doubt.
LINKS = {"kuhusu": "about"}
_LINKS = re.compile(r"\bkuhusu\b", re.I)
_LEADING_NA = re.compile(r"^\s*na\s+(?=(?:in|on|for|about|what|how|the)\b)", re.I)


def fix_routing(text: str, vocab: dict[str, int] | None = None) -> str:
    """Read a slip of a path-picking word as meant, keeping the reader's casing."""
    from willo import safety_words          # here: safety_words imports spelling

    text = _LINKS.sub(lambda m: LINKS[m.group(0).lower()], text or "")
    text = _LEADING_NA.sub("and ", text)
    if vocab is None:
        vocab = _archive_vocab()

    def swap(m):
        word = m.group(0)
        low = word.lower()
        if (low in ROUTING or not low.isalpha()
                or vocab.get(low, 0) >= spelling.MIN_OCCURRENCES):
            return word
        fixed = safety_words.nearest(low, ROUTING)
        if not fixed:
            return word
        return fixed.capitalize() if word[0].isupper() else fixed
    return _WORD.sub(swap, text or "")


def _archive_vocab() -> dict[str, int]:
    import sqlite3
    from contextlib import closing
    from willo import retrieve              # here, not at the top: retrieve imports us
    try:
        with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
            return spelling.vocabulary(conn, str(retrieve.DB_PATH))
    except sqlite3.Error:
        return {}


__all__ = ["COMMON", "ROUTING", "agrees", "candidates", "cost", "fix_common",
           "fix_routing", "judge"]
