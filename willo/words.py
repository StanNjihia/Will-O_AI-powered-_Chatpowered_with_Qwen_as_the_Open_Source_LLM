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
    subject_phrase  the reader's subject, asking words off ("any piece on X")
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


# British and American spelling, as patterns rather than a word list. Willow
# writes British English and the model often answers in American: the
# grounding check held "people-centered" against the article's
# "people-centred" (2026-10-23), as it had held "counseling" against
# "counselling" (2026-10-14). Each rule maps both spellings to ONE form, so
# it only has to be applied to both sides, and is limited to the letters
# where the two spellings differ, so "shoe" and "she" stay apart.
_SPELLING = [
    (re.compile(r"(?<=[a-z]{3})our(s|ed|ing|ite|ites|able|ful|less)?$"), r"or\1"),   # colour, labour
    (re.compile(r"(?<=[a-z]{3})tred$"), "tered"),                                    # centred
    (re.compile(r"(?<=[a-z]{3})tre(s)?$"), r"ter\1"),                                # centre, centres
    (re.compile(r"(?<=[a-z]{3})is(e|es|ed|ing|ation|ations|er|ers)$"), r"iz\1"),     # organise, prioritising
    (re.compile(r"(?<=[a-z]{2})ys(e|es|ed|ing)$"), r"yz\1"),                         # analyse
    (re.compile(r"(?:(?<=^)|(?<=[pnhkcf]))ae(?=[a-z])"), "e"),                       # paediatric, anaemia
    (re.compile(r"(?:(?<=^)|(?<=[hfm]))oe(?=[a-z])"), "e"),                          # diarrhoea, foetus
    (re.compile(r"(?<=[a-z]{3})mme(s)?$"), r"m\1"),                                  # programme
    (re.compile(r"(?<=[a-z]{4})ogue(s)?$"), r"og\1"),                                # catalogue
    (re.compile(r"(?<=[a-z]{2})ell(ed|ing|er|ers|or|ors)$"), r"el\1"),               # travelled, counselling
    (re.compile(r"^(lic|def|off|pret)ence(s)?$"), r"\1ense\2"),                      # licence, defence
]


def spelling_key(word: str) -> str:
    """One form for a word's British, American and accented spellings:
    "centred" and "centered", "paediatric" and "pediatric", "Biomédicale"
    and "biomedicale". Hyphenated words are keyed part by part."""
    parts = []
    for part in fold(word).split("-"):
        if len(part) >= 5:
            for pattern, replacement in _SPELLING:
                part = pattern.sub(replacement, part)
        parts.append(part)
    return "-".join(parts)


def stem(word: str) -> str:
    """For comparing words with each other: "investments" meets
    "investment", "rising" meets "rise", "leader" meets "lead", and every
    spelling of a word meets the others (spelling_key).

    Deliberately rough: it nominates suspects for the grounding check, and
    a suspect costs one adjudication call, not a refusal.
    """
    word = spelling_key(word.strip("'-"))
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
    """Folded, apostrophes dropped, every other mark read as a space.

    "El-Nino", "el nino" and "El Niño" are the same words to a reader; so
    are "H. pylori" and "h-pylori" ("what connects h-pylori with cancer?"
    was answered "not covered" above the H. pylori piece, 2026-10-23), and
    "St. John's" and "St Johns".
    """
    text = fold(text).replace("'", "")
    return " ".join(spelling_key(w) for w in re.sub(r"[^a-z0-9\s]", " ", text).split())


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


# The asking words in front of a subject: "Any piece on el-nino?", "latest
# figures on TB", "Is there coverage about bitcoin". Echoed back, they read
# "Willow hasn't reported on Any piece on el-nino" and "Willow's latest
# reporting on latest figures on TB" (2026-10-23).
_ASKING = re.compile(
    r"^\s*(?:is there\s+|are there\s+|do you have\s+|have you got\s+|got\s+|show me\s+)?"
    r"(?:any|anything|something|some|a|the)?\s*"
    r"(?:latest|newest|recent|new)?\s*"
    r"(?:pieces?|stor(?:y|ies)|articles?|reports?|reporting|coverage|news|updates?|"
    r"figures|numbers|data|statistics|stats|videos?)?\s*"
    r"(?:on|about|regarding|concerning|covering|for)\s+", re.I)


def subject_phrase(text: str) -> str:
    """The reader's subject in their own words, asking words removed."""
    text = (text or "").strip().rstrip(".?!").strip()
    return _ASKING.sub("", text, count=1).strip() or text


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


__all__ = ["WORD", "appears", "content", "fold", "index_tokens", "root", "stem", "subject_phrase",
           "tokens", "words"]
