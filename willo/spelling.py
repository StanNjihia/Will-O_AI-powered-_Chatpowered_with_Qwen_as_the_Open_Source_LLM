"""
Query normalisation: the model proposes, the corpus disposes.

Why this is not a heuristic any more
------------------------------------
It used to be. Seven tuned constants -- a minimum length, two edit-distance
ceilings, a frequency floor, a phonetic length slack, a stopword-typo ceiling
-- each added after one observed failure, and it still missed the single most
common typo in English. "teh" is a TRANSPOSITION, and a transposition costs
two edits under plain Levenshtein, so a module built on `distance <= 1` was
structurally blind to "teh", "waht", "hwat" and "tehir" at once.

That is the signature of a wrong abstraction rather than a missing rule. A
model already loaded on the GPU is better at "what did this person mean" than
any number of thresholds, and it handles typos, transpositions, phonetic
spellings and Swahili in a single pass.

What the model is NOT allowed to do
-----------------------------------
Decide coverage. The gate in retrieve.py rests on one mechanical rule -- a
term the corpus has never used is decisive -- and that rule is what rejects
"bitcoin price prediction" every time. A model free to decide what a reader
"meant" could normalise an absent subject into a present one and walk the
whole query through the gate. That is the exact failure the architecture
exists to prevent.

So the model only ever PROPOSES, and every proposal is checked in code:

    filler   -> the term is dropped. Always safe: dropping can only widen
                what is searched, never invent coverage.
    subject  -> the replacement must be a word the newsroom actually
                publishes, at least MIN_OCCURRENCES times, AND must be a
                near-miss for what the reader typed -- by edit distance or by
                sound. A proposal that changes the subject rather than its
                spelling fails both and is discarded.

The verification is the guardrail. The model's language ability is an
advisory input to it, not a replacement for it.
"""

from __future__ import annotations

import logging
import os
import re
from willo import words as _words
import sqlite3

log = logging.getLogger(__name__)

# A replacement must be a word the newsroom uses more than once, so a typo is
# never "corrected" into a hapax, a name, or another typo. Two, not three:
# "excema" -> "eczema" was proposed correctly and rejected because Willow
# has written "eczema" twice (2026-10-13). The model proposed it AND code
# verified it is the same word; the floor only has to rule out one-offs.
MIN_OCCURRENCES = 2

# The deterministic fallback (nearest()) has no model behind it, so it keeps
# the stricter floor.
FALLBACK_MIN_OCCURRENCES = 3

# How far a verified replacement may sit from what was typed. Damerau, so a
# transposition is one edit. Three allows "nimonia" -> "pneumonia" (which is
# phonetic rather than typographic) without allowing a different subject.
MAX_VERIFIED_DISTANCE = 3

# Vocabulary floor. Three, not six: verification has to be able to confirm
# short real subjects like "mpox", "gbv" and "sha".
VOCAB_MIN_LENGTH = 3

_vocab_cache: dict[str, dict[str, int]] = {}

_VOWELS = frozenset("aeiou")

# CH is the one rule worth deviating from textbook Metaphone on. Standard
# Metaphone maps it to the "sh" sound, which is right for "church" and wrong
# for most of a health newsroom's vocabulary: cholera, chronic, trachoma,
# chemotherapy and chlorine are Greek-root hard K.
_CH_AS_K = ("chol", "chor", "chem", "chir", "chro", "chlo", "chra", "chth",
            "arch", "ach", "sch", "tech", "psych", "trach", "brach")


# ---------------------------------------------------------------------------
# Corpus vocabulary -- the "disposes" half
# ---------------------------------------------------------------------------

def _cache_key(db_key: str) -> str:
    """Identity of the index as it is RIGHT NOW, not just where it lives."""
    try:
        stat = os.stat(db_key)
        return f"{db_key}:{stat.st_mtime_ns}:{stat.st_size}"
    except OSError:
        return db_key


def vocabulary(conn: sqlite3.Connection, db_key: str = "") -> dict[str, int]:
    """Every word the newsroom has published, with how often it appears.

    Counted from the article text, NOT from FTS5's vocabulary table, which
    stores STEMMED tokens: that index holds "tuberculosi" and "pregnanc", and
    verifying against it would accept a word that appears nowhere.

    Cached on the index file's mtime and size, so the overnight rebuild
    invalidates it without anyone restarting the service.
    """
    key = _cache_key(db_key)
    if key in _vocab_cache:
        return _vocab_cache[key]

    vocab: dict[str, int] = {}
    try:
        for (text,) in conn.execute("SELECT text FROM chunks"):
            for token in _words.tokens(text):
                if len(token) >= VOCAB_MIN_LENGTH:
                    vocab[token] = vocab.get(token, 0) + 1
    except sqlite3.OperationalError as exc:
        log.warning("spelling vocabulary unavailable: %s", exc)
        return {}

    _vocab_cache[key] = vocab
    return vocab


# ---------------------------------------------------------------------------
# Similarity -- used only to VERIFY, never to generate
# ---------------------------------------------------------------------------

def damerau(a: str, b: str, limit: int) -> int | None:
    """Edit distance counting a transposition as ONE edit, or None if > limit.

    Damerau rather than plain Levenshtein, and the difference is not academic:
    "teh"/"the", "waht"/"what" and "tehir"/"their" are all transpositions, and
    plain Levenshtein scores every one of them 2. A module thresholded at 1 --
    which this one was -- cannot see the commonest typo people make.
    """
    if abs(len(a) - len(b)) > limit:
        return None
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = ca != cb
            best = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            # The transposition case: ...xy vs ...yx
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, prev2[j - 2] + 1)
            cur.append(best)
        if min(cur) > limit:
            return None
        prev2, prev = prev, cur
    return prev[-1] if prev[-1] <= limit else None


def metaphone(word: str) -> str:
    """A rough phonetic key: words that sound alike share it.

    Catches what edit distance cannot -- a reader spelling a word the way it
    sounds. "nimonia" is four edits from "pneumonia" and keys identically.
    """
    word = "".join(c for c in word.lower() if c.isalpha())
    if not word:
        return ""

    for prefix, keep in (("pn", 1), ("gn", 1), ("kn", 1), ("wr", 1),
                         ("ae", 1), ("ps", 1), ("x", 0)):
        if word.startswith(prefix):
            word = ("s" + word[1:]) if prefix == "x" else word[keep:]
            break

    out: list[str] = []
    i, n = 0, len(word)
    while i < n:
        c = word[i]
        nxt = word[i + 1] if i + 1 < n else ""

        if i and c == word[i - 1] and c != "c":
            i += 1
            continue

        if c in _VOWELS:
            if i == 0:
                out.append(c)
        elif c == "b":
            if not (i == n - 1 and i > 0 and word[i - 1] == "m"):
                out.append("b")
        elif c == "c":
            if word[i:i + 2] == "ch":
                out.append("k" if any(r in word for r in _CH_AS_K) else "x")
                i += 2
                continue
            out.append("s" if nxt in "iey" else "k")
        elif c == "d":
            if word[i + 1:i + 3] in ("ge", "gy", "gi"):
                out.append("j")
                i += 3
                continue
            out.append("t")
        elif c == "g":
            if nxt == "h":
                if i + 2 < n and word[i + 2] in _VOWELS:
                    out.append("k")
                i += 2
                continue
            if nxt == "n":
                i += 1
                continue
            out.append("j" if nxt in "iey" else "k")
        elif c == "h":
            if not (i > 0 and word[i - 1] in _VOWELS and nxt not in _VOWELS):
                out.append("h")
        elif c == "k":
            if not (i > 0 and word[i - 1] == "c"):
                out.append("k")
        elif c == "p":
            out.append("f" if nxt == "h" else "p")
            if nxt == "h":
                i += 2
                continue
        elif c == "q":
            out.append("k")
        elif c == "s":
            if nxt == "h":
                out.append("x")
                i += 2
                continue
            out.append("x" if word[i + 1:i + 3] in ("io", "ia") else "s")
        elif c == "t":
            if word[i + 1:i + 3] in ("ia", "io"):
                out.append("x")
                i += 3
                continue
            if nxt == "h":
                out.append("0")
                i += 2
                continue
            out.append("t")
        elif c == "v":
            out.append("f")
        elif c in "wy":
            if nxt in _VOWELS:
                out.append(c)
        elif c == "x":
            out.append("ks")
        elif c == "z":
            out.append("s")
        else:
            out.append(c)
        i += 1

    key: list[str] = []
    for ch in "".join(out):
        if not key or key[-1] != ch:
            key.append(ch)
    return "".join(key)


def verify(typed: str, meant: str, vocab: dict[str, int]) -> bool:
    """Is `meant` an acceptable reading of `typed`?

    Two independent conditions, both required:

      1. The newsroom actually publishes the word, repeatedly. A model that
         invents a plausible-sounding subject fails here.
      2. It is the SAME WORD misspelt -- near by edit distance, or identical
         by sound. A model that swaps in a different subject fails here, even
         if that subject is well covered. This is the condition that stops
         "bitcoin" quietly becoming something the corpus has.
    """
    meant = (meant or "").strip().lower()
    typed = (typed or "").strip().lower()
    if not meant or meant == typed or not meant.isalpha():
        return False
    if vocab.get(meant, 0) < MIN_OCCURRENCES:
        return False
    if damerau(typed, meant, MAX_VERIFIED_DISTANCE) is not None:
        return True
    return metaphone(typed) == metaphone(meant) and metaphone(typed) != ""


# ---------------------------------------------------------------------------
# American spellings in a British-spelling newsroom
# ---------------------------------------------------------------------------
#
# Willow writes diarrhoea, anaemia, paediatric, leukaemia, tumour. A reader
# typing the American form is not misspelling anything, so the typo path
# never fires: "diarrhea" occurs once in the archive, which is enough to
# count as known, and the search found one piece out of a hundred
# (2026-10-13). These rules produce the British form; it is used only when
# the newsroom writes it, and far more often than the reader's form.
_UK_RULES = [
    (r"rrhea", "rrhoea"),                       # diarrhea, gonorrhea
    (r"(?<=[^a])emi(a|c)", r"aemi\1"),         # anemia, leukemia, septicemia
    (r"^hem(?=[aoe]|orrh)", "haem"),            # hemorrhage, hemoglobin
    (r"^ped(?=[io])", "paed"),                  # pediatric
    (r"orthoped", "orthopaed"), (r"gynec", "gynaec"), (r"anesthe", "anaesthe"),
    (r"^esophag", "oesophag"), (r"^estrogen", "oestrogen"), (r"^fet(?=us|al)", "foet"),
    (r"^edema", "oedema"), (r"^cesarean", "caesarean"), (r"^ameb", "amoeb"),
    (r"(?<=..)or(s?)$", r"our\1"),               # tumor, behavior, labor
    (r"(?<=..)iz(e|ed|es|ing|ation|ations)$", r"is\1"),   # immunize
    (r"yz(e|ed|es|ing)$", r"ys\1"),             # paralyze, analyze
    (r"(?<=..)ter$", "tre"), (r"(?<=..)ber$", "bre"),        # center, fiber
    (r"(?<=[aeiou])l(ing|ed|or|ors)$", r"ll\1"),             # counseling
    (r"^program(s?)$", r"programme\1"), (r"(?<=..)log$", "logue"),
]

# How much more often the newsroom must use the British form before it is
# added: a clear house style, not a coin toss between two live spellings.
UK_DOMINANCE = 3


def british_forms(word: str) -> set[str]:
    """Every British spelling the rules produce for `word` (may be empty)."""
    w = (word or "").lower()
    if len(w) < 4 or not w.isalpha():
        return set()
    candidates = set()
    for pattern, repl in _UK_RULES:
        alt = re.sub(pattern, repl, w)
        if alt != w:
            candidates.add(alt)
    together = w
    for pattern, repl in _UK_RULES:
        together = re.sub(pattern, repl, together)
    if together != w:
        candidates.add(together)
    return candidates


def british(word: str, vocab: dict[str, int]) -> str | None:
    """The newsroom's British spelling of an American `word`, or None."""
    w = (word or "").lower()
    candidates = british_forms(w)
    if not candidates:
        return None
    have = vocab.get(w, 0)
    best = max(candidates, key=lambda c: vocab.get(c, 0), default=None)
    if (best and vocab.get(best, 0) >= FALLBACK_MIN_OCCURRENCES
            and vocab.get(best, 0) >= UK_DOMINANCE * max(have, 1)):
        return best
    return None


def accept(typed: str, meant: str, vocab: dict[str, int]) -> str | None:
    """The word to search for, if the model's reading of `typed` holds up.

    verify() with the proposal cleaned first: "Alzheimer's" -> "alzheimer"
    (rejected outright for its apostrophe), and an American proposal tried in
    the newsroom's spelling -- "gonorhea" read as "gonorrhea", which Willow
    writes "gonorrhoea" (2026-10-13).
    """
    meant = (meant or "").strip().lower()
    meant = re.sub(r"['’]s$", "", meant)
    tries = [meant]
    if meant.endswith("s") and len(meant) > 4:
        tries.append(meant[:-1])
    for t in list(tries):
        uk = british(t, vocab)
        if uk:
            tries.append(uk)
    for t in tries:
        if verify(typed, t, vocab):
            return t
    return None


# Built once per vocabulary object, so the nightly rebuild -- which loads a
# new vocabulary -- gets a new index rather than a stale one.
_phonetic_index: tuple[dict, dict[str, list[str]]] | None = None


def nearest(typed: str, vocab: dict[str, int]) -> str | None:
    """A word the newsroom uses that SOUNDS like `typed`, when the model
    proposed nothing. "mpocks" -> "mpox": the model returned the word
    unchanged, and the archive has 104 uses of a word that sounds identical.

    Deliberately narrow, because nothing but code stands behind it: same
    sound, same first letter, within MAX_VERIFIED_DISTANCE edits, and used at
    least FALLBACK_MIN_OCCURRENCES times. A subject the newsroom never
    covered ("porphyria") must not be "corrected" into one it did.
    """
    t = (typed or "").lower()
    if len(t) < 4 or not t.isalpha():
        return None
    global _phonetic_index
    if _phonetic_index is None or _phonetic_index[0] is not vocab:
        built: dict[str, list[str]] = {}
        for w, n in vocab.items():
            if n >= FALLBACK_MIN_OCCURRENCES and len(w) >= 3 and w.isalpha():
                built.setdefault(metaphone(w), []).append(w)
        _phonetic_index = (vocab, built)
    index = _phonetic_index[1]
    sound = metaphone(t)
    if not sound:
        return None
    options = [w for w in index.get(sound, [])
               if w != t and w[0] == t[0]
               and damerau(t, w, MAX_VERIFIED_DISTANCE) is not None]
    return max(options, key=lambda w: vocab.get(w, 0), default=None)


__all__ = ["accept", "british", "damerau", "metaphone", "nearest", "verify",
           "vocabulary", "MIN_OCCURRENCES", "MAX_VERIFIED_DISTANCE"]
