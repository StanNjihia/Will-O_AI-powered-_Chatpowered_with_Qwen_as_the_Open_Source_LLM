"""How Will-O reads words. Every module splits text through here.

Until 2026-10-23 there were fifteen word-splitting rules in twelve files,
each with its own idea of apostrophes, curly quotes, hyphens and accents. A
fix landed in one and the bug lived on in the others: possessives were fixed
in the subject reader on 2026-10-22 and "How many CHP's are there in Kenya?"
still lost its subject a day later, because the search query was built by a
different splitter. So the rules live here, once:

    fold          accents off, every apostrophe the straight one, lower case
    tokens        the words as written: "men's", "covid-19", "don't" whole
    words         tokens with the possessive dropped: "men's" -> "men"
    content       long words, letters only: what the output checks compare
    index_tokens  exactly how the search index splits text (FTS5 unicode61):
                  any non-letter, non-digit is a break, "covid-19" -> covid, 19
    appears       does a word occur in a text, hyphen and space alike
    stem          suffixes off, for comparing words: "investments" = "investment"
    root          gentler, for finding a word's other form inside a text
    WORD          the token pattern, for code that rewrites words in place
                  and must keep the reader's capitals (spelling, typos)

The rules are about the SHAPE of words, never lists of them: a curly or a
straight apostrophe, a possessive, an accent, a hyphen. A word nobody has
seen before is read the same way as one we have.
"""

from __future__ import annotations

import re
import unicodedata

# Readers type the straight apostrophe; Willow's articles are set with the
# curly one; phones send either, and some keyboards the modifier letter.
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'"})

# A word: letters or digits, joined by single apostrophes or hyphens.
# Quote marks around a word are not part of it ("'stockout'" is stockout).
_TOKEN = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")

# The same shape on unfolded text, any case, curly apostrophes included.
WORD = re.compile(r"[A-Za-z0-9À-ɏ]+(?:['’\-][A-Za-z0-9À-ɏ]+)*")

_POSSESSIVE = re.compile(r"'s$")


def fold(text: str) -> str:
    """Accents off (as the index's remove_diacritics 2), one apostrophe, lower case."""
    text = unicodedata.normalize("NFD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.translate(_APOSTROPHES).lower()


def tokens(text: str) -> list[str]:
    """The words as written, folded: "Men’s" -> "men's", "COVID-19" -> "covid-19"."""
    return _TOKEN.findall(fold(text))


def words(text: str) -> list[str]:
    """Tokens with the possessive dropped: "men's health" is about men."""
    return [_POSSESSIVE.sub("", t) for t in tokens(text)]


def index_tokens(text: str) -> list[str]:
    """The words as the search index splits them.

    The index treats every non-alphanumeric character as a break, so a
    query must too: quoted whole, "chp's" is the phrase "chp s", which
    matches nothing. The possessive is dropped first, so "CHP's" searches
    for "chp".
    """
    out = []
    for w in words(text):
        out += re.split(r"['-]", w)
    return [t for t in out if t]


# Two suffix rules, for two jobs. Kept apart on purpose: merged on
# 2026-10-23 they changed 321 of the archive's words ("compassion" became
# "compass", "cancer" became "canc"), which would have moved the grounding
# check's verdicts in a change meant only to move code.

_STEM_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ies",
                  "ied", "ers", "est", "ed", "er", "es", "ly", "s")


def stem(word: str) -> str:
    """For comparing words with each other: "investments" meets
    "investment", "rising" meets "rise", "leader" meets "lead".

    Deliberately rough: it nominates suspects for the grounding check, and
    a suspect costs one adjudication call, not a refusal.
    """
    word = fold(word).strip("'-")
    # A possessive is the name: "Kariuki's" meets "Kariuki".
    if word.endswith("'s") and len(word) > 4:
        word = word[:-2]
    for suffix in _STEM_SUFFIXES:
        # At least a three-letter stem left: "urging" -> "urg" meets "urge".
        if len(word) - len(suffix) >= 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    # A silent final "e", so "urge" meets "urging" and "rise" meets "rising"
    # (2026-10-13).
    if len(word) >= 4 and word.endswith("e"):
        return word[:-1]
    return word


def _joined(text: str) -> str:
    """Folded, with hyphens read as spaces: "El-Nino", "el nino" and "El
    Niño" are the same three words to a reader."""
    return " ".join(fold(text).replace("-", " ").split())


def appears(term: str, text: str) -> bool:
    """Does the term occur in the text, the way a reader would mean it?

    Accents, case and apostrophes folded; a hyphen and a space the same.
    Still a substring test, as every caller used before, so "vaccine"
    finds "vaccines". The one place this is decided: on 2026-10-23 "Any
    piece on el-nino?" was answered "not covered" while the El Nino piece
    sat first in the results, because five separate checks each looked for
    the literal "el-nino" in text that writes "El Niño".
    """
    needle = _joined(term)
    return bool(needle) and needle in _joined(text)


def content(text: str, min_len: int = 4) -> list[str]:
    """Words long enough to carry meaning, letters only: what the output
    checks compare between an answer and its sources. "COVID-19" gives
    "covid"; numbers are the figure check's business, not this one's."""
    out = []
    for t in tokens(text):
        for part in (t.split("-") if any(c.isdigit() for c in t) else [t]):
            part = part.strip("'-")
            if len(part) >= min_len and part[0].isalpha() and not any(c.isdigit() for c in part):
                out.append(part)
    return out


_ROOT_SUFFIXES = ("ation", "ions", "ion", "ing", "ed", "es", "s")


def root(word: str) -> str:
    """For finding another form of a word INSIDE a text: "How is malaria
    PREVENTED in Kenya?" against a piece on malaria PREVENTION (2026-10-22).

    Gentler than stem(): at least four letters stay, because a short root
    turns up inside unrelated words.
    """
    word = fold(word)
    if word.endswith("'s"):
        word = word[:-2]
    for suffix in _ROOT_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


__all__ = ["WORD", "appears", "content", "fold", "index_tokens", "root", "stem", "tokens", "words"]
