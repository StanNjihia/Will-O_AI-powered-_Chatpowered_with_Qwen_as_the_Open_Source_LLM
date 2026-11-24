"""What a health term means -- in Willow's words, or not at all.

    "What is antimicrobial resistance?"   "What does MDR-TB mean?"
    "What is a CHP?"                      "Kifua kikuu ni nini?"

WHY THIS IS CODE AND NOT A PROMPT

A definition question is the one an 8B model answers best from memory, and
that is the problem. Measured 2026-10-13 on sixteen terms, before this module:

  * CHP and DALY were answered with textbook definitions ("years lost to
    premature death and disability") that no article cited contains. Accurate
    enough in the world; not what Willow reported, which is the only thing
    Will-O may say. The grounding check missed both, because a definition
    names no one and claims no cost, so neither strict path ran.
  * AMR and meningitis were WITHHELD -- because Qwen did the right thing and
    used Willow's own definition word for word, and the verbatim check (eight
    words) blocked it. Willow's explainer sentence is exactly what a reader
    asking "what is meningitis?" should get.
  * Porphyria, which Willow has never covered, got a withheld answer and links
    to deep vein thrombosis, hantavirus and Ayurveda.

So the code does the part that has a right answer. It finds the sentence in
the retrieved articles that DEFINES the term ("X is ...", "X occurs when ...",
"... (X)"), hands it to the model to quote with its link, and lets that one
sentence past the verbatim check. A term no retrieved article even mentions
gets an honest "Willow hasn't explained that" with no unrelated links. Anything
the model adds beyond the quote is checked strictly (strict_all) in _screen().

The finder is a pattern match, not a model, for the same reason the glossary
in multilingual.py is a glossary: an editor can read it, it is the same every
time, and its worst failure is finding nothing -- which falls back to the
normal answer, checked strictly.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from willo import retrieve
from willo import words as _words
from willo.multilingual import GLOSSARY

# The question forms. The term is captured; everything after it that is not
# part of a term ("in Kenya", "exactly") is trimmed by _clean().
_FORMS = [
    re.compile(r"^\s*(?:so\s+)?what(?:'s| is| are)\s+(?:an?\s+|the\s+)?(?P<t>.+?)\s*\??\s*$", re.I),
    re.compile(r"^\s*what\s+(?:does|do)\s+(?P<t>.+?)\s+(?:mean|stand\s+for)\s*\??\s*$", re.I),
    re.compile(r"^\s*what\s+is\s+meant\s+by\s+(?P<t>.+?)\s*\??\s*$", re.I),
    re.compile(r"^\s*(?:define|definition\s+of|meaning\s+of|explain)\s+(?:the\s+term\s+)?(?P<t>.+?)\s*\??\s*$", re.I),
    re.compile(r"^\s*(?P<t>.+?)\s+(?:ni\s+nini|maana\s+yake\s+ni\s+nini)\s*\??\s*$", re.I),
]

# Not terms. "What is the latest on SHA?" and "what is Willow" are questions
# about the newsroom, not vocabulary.
_NOT_A_TERM = re.compile(
    r"^(?:the\s+)?(?:latest|newest|new|happening|going\s+on|status|news|update|"
    r"willow|will-o|your|this|that|it|there|best|worst|cost|price|difference)\b",
    re.I)

# What follows "X is" when the sentence is NOT saying what X is: "X is not
# a future threat", "X is now rising", "X is responsible for most cases".
_NOT_DEFINING = (
    r"(?:not|no|now|also|still|being|getting|becoming|expected|likely|suspected|"
    r"approaching|rising|spreading|increasing|growing|declining|falling|set|due|"
    r"already|currently|often|usually|sometimes|rarely|on|at|in|making|taking|"
    r"responsible|very|so|more|less|easy|hard|difficult|common|rare|"
    r"the\s+(?:biggest|leading|main|most|largest|second|third)|"
    r"one\s+of\s+the\s+(?:biggest|leading|main|most))\b")

# Words a sentence that actually defines something tends to contain.
_DEFINITIONAL = re.compile(
    r"\b(?:inflammation|infection|infectious|condition|disorder|syndrome|"
    r"viruse?s?|viral|bacteri\w*|parasites?|fung\w+|germs?|genes?|genetic|"
    r"inherited|caused\s+by|occurs?\s+when|happens\s+when|when\s+(?:the|a|an|your)|"
    r"group\s+of|type\s+of|kind\s+of|form\s+of|class\s+of|fund|programme|program|"
    r"scheme|tool|system|process|procedure|machine|measure|unit|index|rate|"
    # Not "means": "RSV, an acronym that means little to most families" was
    # taken for a definition (2026-10-13).
    r"stands\s+for|refers\s+to|treatment\s+that|membranes?|organs?|blood|cells?|immune|"
    r"lungs?|kidneys?|liver|brain|"
    # Reader simulation, 2026-11-24: "GLP-1 medicines work by mimicking
    # natural HORMONES", "Dental fluorosis is a DEFECT", PrEP "the use of
    # MEDICINE to prevent HIV infection" were all passed over.
    # Not "disease": "TB is a disease like any other" is rhetoric, and with
    # it back in, it beat the real definition (2026-11-24).
    # A medicine word counts only as what the thing IS ("is a prescription-
    # only medicine", "the use of medicine to prevent"): "a miracle of
    # modern medicine" is praise.
    r"(?:a|an)\s+(?:[\w-]+\s+){0,2}(?:medicines?|medication|drugs?|injections?|hormones?)|"
    r"use\s+of\s+(?:a\s+)?medicines?|works?\s+by|acts?\s+by|defect|bones?|teeth)\b", re.I)

MAX_TERM_WORDS = 4
MAX_DEFINITION_WORDS = 40

# A "what is X?" whose X carries these is asking for a FACT, not a meaning:
# "What is the HPV vaccine coverage among girls?" was taken as a request to
# define "HPV vaccine coverage among girls", and the reader was told Willow
# had never explained it -- about a subject Willow has reported (2026-10-14
# traffic simulation).
_DATA_WORDS = re.compile(
    r"\b(?:coverage|rate|rates|share|number|numbers|percentage|percent|proportion|"
    r"prevalence|incidence|level|levels|count|total|figure|figures|cost|costs|price|"
    r"budget|ranking|trend|status|among|between|across|per|of|in|for|by|during|since)\b",
    re.I)

_STOP = {"the", "and", "for", "what", "with"}


def key_words(term: str) -> list[str]:
    """The words that make the term what it is: "HPV vaccine" -> hpv, vaccine."""
    return [w for w in _words.tokens(term)
            if len(w) >= 2 and w not in _STOP]


@dataclass
class Definition:
    term: str
    sentence: str       # what the model is given to quote
    url: str
    title: str
    kind: str = "definition"    # or "expansion": only how an acronym is written out


def _initials(words: list[str]) -> str:
    out = ""
    for w in words:
        for part in re.split(r"[-–]", w):
            if part:
                out += part[0].lower()
    return out


def _expansion(acronym: str, sentence: str) -> str | None:
    """The words before "(ACRONYM)" whose initials spell it: "respiratory
    syncytial virus" for RSV, "Multi-Drug Resistant TB" for MDR-TB. None when
    no run of words matches, rather than a guess."""
    m = re.search(r"\(\s*" + re.escape(acronym) + r"s?\s*\)", sentence, re.I)
    if not m:
        return None
    before = _words.tokens(sentence[:m.start()])[-10:]
    letters = re.sub(r"[^a-z]", "", acronym.lower())
    letters_no_s = letters[:-1] if letters.endswith("s") else letters
    for k in range(1, len(before) + 1):
        words = before[-k:]
        got = _initials(words)
        if got in (letters, letters_no_s):
            return " ".join(words)
    # Acronyms keep a short word whole ("TB" in MDR-TB): match ignoring it.
    for k in range(1, len(before) + 1):
        words = before[-k:]
        if _initials([w for w in words if not w.isupper()]) + "".join(
                w.lower() for w in words if w.isupper()) == letters:
            return " ".join(words)
    # Connectives are not in acronyms: "Emergency, Chronic and Critical
    # Illness Fund" is ECCIF, not ECACIF.
    small = {"and", "of", "the", "for", "on", "in", "&", "to"}
    for k in range(1, len(before) + 1):
        words = before[-k:]
        if words[0].lower() in small:
            continue
        if _initials([w for w in words if w.lower() not in small]) in (letters, letters_no_s):
            return " ".join(words)
    return None


def term_of(question: str) -> str | None:
    """The term a definition question asks about, or None."""
    q = (question or "").strip().strip("\"'“”‘’")
    for form in _FORMS:
        m = form.match(q)
        if m:
            term = _clean(m.group("t"))
            if (term and len(term.split()) <= MAX_TERM_WORDS
                    and not _NOT_A_TERM.match(term) and not _DATA_WORDS.search(term)):
                return term
    return None


def _clean(term: str) -> str:
    term = term.strip().strip("\"'“”‘’?.!")
    term = re.sub(r"\s+(?:in\s+kenya|exactly|again|please|actually)$", "", term, flags=re.I)
    term = re.sub(r"^(?:an?|the)\s+", "", term, flags=re.I)
    return term.strip("\"'“”‘’ ")


def variants(term: str, corrected: dict[str, str] | None = None) -> list[str]:
    """Spellings to look for: the term, its corrected spelling, its English
    equivalents if it is Swahili, and singular/plural."""
    out = [term]
    if corrected:
        fixed = " ".join(corrected.get(w.lower(), w) for w in term.split())
        if fixed.lower() != term.lower():
            out.append(fixed)
    for sw, english in GLOSSARY.items():
        if sw.lower() == term.lower():
            out.extend(english)
    # Hyphen and space are the same word: Willow writes "means-testing" in
    # one piece and "means testing" in the next, and the explainer that
    # defines it was missed (2026-10-13).
    out += [v.replace(" ", "-") for v in out if " " in v]
    out += [v.replace("-", " ") for v in out if "-" in v and not v.isupper()]
    more = []
    for v in out:
        if v.lower().endswith("s") and len(v) > 4:
            more.append(v[:-1])
        else:
            more.append(v + "s")
    seen, uniq = set(), []
    for v in out + more:
        if v.lower() not in seen:
            seen.add(v.lower())
            uniq.append(v)
    return uniq


def _articles(results: "retrieve.Results") -> list[tuple[str, str, str]]:
    """(url, title, full text) for each retrieved piece, in rank order."""
    out = []
    try:
        conn = sqlite3.connect(retrieve.DB_PATH)
        try:
            for hit in results.hits:
                rows = conn.execute(
                    "SELECT text FROM chunks WHERE rtrim(url, '/') = ? ORDER BY ordinal",
                    (hit.url.rstrip("/"),)).fetchall()
                out.append((hit.url, hit.title or "", " ".join(t for (t,) in rows if t)))
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    return out


# A sentence may end inside its closing quote: '...prescription-only
# medicine.” This drug should...' ran on as one sentence (2026-11-24).
WIDER_PIECES = 25


def _pieces(articles, names: list[str], seen: set[str]):
    """The retrieved pieces, then (only if the caller keeps asking) up to
    WIDER_PIECES more from the whole archive that use one of `names`. A
    generator, so the wider read costs nothing when a retrieved piece
    already defines the term: find() stops asking once it has one."""
    yield from articles
    try:
        conn = sqlite3.connect(retrieve.DB_PATH)
        try:
            urls: list[str] = []
            for n in names:
                phrase = '"' + n.replace('"', '""') + '"'
                for (url,) in conn.execute(
                        "SELECT c.url FROM chunks_fts JOIN chunks c ON c.chunk_id = chunks_fts.rowid "
                        "WHERE chunks_fts MATCH ? AND c.url IS NOT NULL "
                        "AND c.doc_type IN ('posts', 'photo_essay') ORDER BY rank LIMIT 200",
                        (phrase,)):
                    if url not in seen and url not in urls:
                        urls.append(url)
            for url in urls[:WIDER_PIECES]:
                rows = conn.execute("SELECT title, text FROM chunks WHERE url = ? ORDER BY ordinal",
                                    (url,)).fetchall()
                if rows:
                    yield url, rows[0][0] or "", " ".join(t for _, t in rows if t)
        finally:
            conn.close()
    except sqlite3.Error:
        return


_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][”\"’])\s+|\n+")


def find(term: str, results: "retrieve.Results",
         corrected: dict[str, str] | None = None) -> Definition | None:
    """The sentence in the retrieved articles that defines `term`, or None."""
    names = variants(term, corrected)
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    # A long single word may carry a prefix: "Haemodialysis is a treatment
    # that filters blood..." is the explainer's definition of dialysis.
    # Long words only, so "TB" cannot match inside another word.
    lead = r"\w{0,6}" if " " not in term and len(term) >= 6 else ""
    # "X is/are/refers to/occurs when ..." with X OPENING the sentence, and
    # "X (expansion)" or "X, or expansion," allowed before the verb. Anchored
    # because "is" alone matched any sentence containing the term: "When
    # meningitis is suspected...", "If RSV is approaching a decision point",
    # "antimicrobial resistance is not a future threat" (2026-10-13).
    # One kind word may stand before the term ("DENTAL fluorosis is a
    # defect"), never a connective ("When meningitis is suspected"), and a
    # class noun after it ("GLP-1 MEDICINES work by mimicking...").
    kind_word = (r"(?:(?!(?:when|if|while|although|because|since|as|but|and|so|yet|"
                 r"unlike|like|where|why|how|this|that|its|their|our|kenya\S*)\b)[a-z]{4,}\s+)?")
    noun_after = (r"(?:\s+(?:medicines?|drugs?|therap(?:y|ies)|vaccines?|treatments?|"
                  r"injections?|tests?|receptor\s+agonists?))?")
    defines = re.compile(
        rf"^(?:so,?\s+|in\s+short,?\s+|simply\s+put,?\s+)?[\"'“‘]?(?:the\s+)?{kind_word}{lead}(?:{alt})\b"
        rf"{noun_after}"
        rf"(?:\s*\([^)]{{1,80}}\))?(?:,\s*(?:or|also\s+called|also\s+known\s+as)\s+[^,]{{1,60}},)?\s+"
        rf"(?:(?:is|are)\s+(?!{_NOT_DEFINING})|refers\s+to|means|occurs\s+when|happens\s+when|"
        rf"describes|stands\s+for|works?\s+by|acts?\s+by)", re.I)
    # "... Disability-Adjusted Life Years (DALYs) ..." -- an expansion.
    # "... respiratory syncytial virus (RSV) ..." -- an expansion. Any case:
    # Willow writes most expansions in lower case.
    expands = re.compile(rf"\b[\w-]+(?:\s+[\w-]+){{1,6}}\s*\(\s*(?:{alt})\s*\)", re.I)
    # "... dialysis, a process that filters the blood, ..." -- an appositive,
    # anywhere in the sentence, saying what the term is.
    # The term may close a bracket: "pre-exposure prophylaxis (PrEP), the
    # use of medicine to prevent HIV infection" (2026-11-24).
    apposes = re.compile(
        rf"\b(?:{alt})\b\)?,\s+(?:a|an|the)\s+[^,.;]{{3,90}}?\b(?:that|which|where|when|"
        rf"used|in\s+which|whereby|for|to)\b", re.I)
    # "...the confusion is that TB is a bacterial infection cured in months
    # while HIV is a lifelong virus" -- a definition reported mid-sentence.
    # Quoted from the term on. Rhetoric ("the fear that TB is a death
    # sentence") still fails _DEFINITIONAL.
    reported = re.compile(rf"\bthat\s+(?P<q>{lead}(?:{alt})\s+(?:is|are)\s+(?:a|an)\s+)", re.I)
    shown = display(term, corrected)
    best: tuple[int, Definition] | None = None
    # The retrieved pieces first; then, if none defines the term, every piece
    # that uses it. "pre-exposure prophylaxis (PrEP), the use of medicine to
    # prevent HIV infection" sat in a piece ranked below the five read, and
    # the reader was told Willow never explains PrEP (2026-11-24).
    articles = _articles(results)
    seen_urls = {a[0] for a in articles}
    for rank, (url, title, text) in enumerate(_pieces(articles, names, seen_urls)):
        if best is not None and rank >= len(articles):
            break       # a retrieved piece defines it: no wider read
        for s in _SPLIT.split(text):
            s = s.strip()
            words = len(s.split())
            # Long sentences are fine for an expansion -- only the expansion
            # is quoted -- but not for a definition, which is quoted whole.
            if words < 5 or words > 120:
                continue
            # A headline glued to the next sentence by the chunker.
            if title and s.startswith(title):
                s = s[len(title):].strip(" :-–—")
            # Tier 0: "X is ..." that says what X IS. Tier 1: an expansion.
            # "X is ..." with nothing definitional in it is rhetoric, not a
            # definition, and is dropped: "Meningitis is a disease where time
            # can become the difference between recovery and tragedy", "TB is
            # a disease like any other" (2026-10-13).
            kind, quoted = "definition", s
            appositive = apposes.search(s) or reported.search(s)
            # Outside the retrieved pieces, only the strongest shapes: the
            # sentence opens with the term, or defines it right after its
            # bracket ("(PrEP), the use of..."). "hypertension, a condition
            # that reflects Kenya's overall prevalence" was taken from a
            # wider piece (2026-11-24).
            if rank >= len(articles) and appositive and not (
                    appositive.re is apposes and ")" in appositive.group(0)[:len(appositive.group(0)) // 2 + 2]):
                appositive = None
            if (words <= MAX_DEFINITION_WORDS
                    and (defines.search(s) or appositive)
                    and _DEFINITIONAL.search(s)):
                score = 0
                if appositive and not defines.search(s):
                    # From the term on: "means-testing, a system that
                    # estimates household income...". Handed the whole
                    # sentence ("At the heart of the controversy is..."), the
                    # model rewrote it into "Means-testing is a system" inside
                    # quotation marks.
                    start = (appositive.start("q") if appositive.re is reported
                             else appositive.start())
                    # "PrEP), the use of..." -> "PrEP, the use of...".
                    quoted = re.sub(r"^([^\s,)]+)\)", r"\1", s[start:].strip())
            elif expands.search(s):
                quoted = next((e for e in (_expansion(n, s) for n in names) if e), None)
                if not quoted:
                    continue
                score, kind = 1, "expansion"
            else:
                continue
            # A closing quote with no opening one: the end of a quotation
            # the sentence came from ('...prescription-only medicine.”').
            if quoted.count("“") < quoted.count("”"):
                quoted = quoted.rstrip("”").rstrip()
            key = score * 100 + rank * 10 + min(words, 40) // 10
            if best is None or key < best[0]:
                best = (key, Definition(shown, quoted, url, title, kind))
    return best[1] if best else None


def english_for(term: str) -> str | None:
    """The English term for a Swahili one in the glossary, else None.

    "Kifua kikuu ni nini?" retrieved Swahili pieces about Ebola -- "ni nini"
    is in their headlines -- and the answer said Willow had not covered
    kifua kikuu, about a newsroom with a whole run of TB reporting
    (2026-10-13). The definition search runs on the English term instead.
    """
    for sw, english in GLOSSARY.items():
        if sw.lower() == (term or "").lower() and english:
            return english[0]
    return None


def display(term: str, corrected: dict[str, str] | None = None) -> str:
    """The term as Will-O should write it back: spelling corrected.

    Handed the reader's "menengitis", the model quoted Willow's definition as
    "Menengitis refers to the inflammation of the meninges" -- putting a
    misspelling inside a quotation attributed to the newsroom (2026-10-13).
    """
    if not corrected:
        return term
    return " ".join(corrected.get(w.lower(), w) for w in term.split())


def _uses(term: str, corrected: dict[str, str] | None):
    return re.compile(r"\b(?:" + "|".join(re.escape(v) for v in variants(term, corrected))
                      + r")\b", re.I)


def mentioned(term: str, results: "retrieve.Results",
              corrected: dict[str, str] | None = None) -> bool:
    """Whether any retrieved piece uses the term, or every one of its key
    words. By key words as well as the exact phrase: Willow writes "the HPV
    vaccination programme" and "the vaccine against HPV", and a reader's
    wording rarely matches either exactly."""
    pattern = _uses(term, corrected)
    words = key_words(display(term, corrected))
    for _, title, text in _articles(results):
        if pattern.search(title) or pattern.search(text):
            return True
        body = (title + " " + text).lower()
        if words and all(re.search(rf"\b{re.escape(w)}", body) for w in words):
            return True
    return False


def touched(term: str, results: "retrieve.Results",
            corrected: dict[str, str] | None = None) -> bool:
    """Whether ANY key word of the term appears in a retrieved piece. Only a
    term none of whose words Willow uses is answered "not explained";
    anything else gets a normal, strictly checked answer."""
    words = key_words(display(term, corrected))
    for _, title, text in _articles(results):
        body = (title + " " + text).lower()
        if any(re.search(rf"\b{re.escape(w)}", body) for w in words):
            return True
    return False


def pieces_using(term: str, results: "retrieve.Results",
                 corrected: dict[str, str] | None = None) -> list:
    """The retrieved hits that use the term, in rank order."""
    pattern = _uses(term, corrected)
    texts = {url: (title, text) for url, title, text in _articles(results)}
    return [h for h in results.hits
            if h.url in texts and (pattern.search(texts[h.url][0]) or pattern.search(texts[h.url][1]))]


def not_covered(term: str) -> str:
    """No retrieved piece mentions the term. Said plainly, with no links: the
    pieces retrieval found are about something else, and listing them as if
    they answered was the failure this module exists to stop."""
    return (f"Willow hasn't explained {term} in its reporting, so I can't define "
            "it from our journalism. If you're asking because of your own health, "
            "a clinician is the right person to ask.")


def instruction(d: Definition) -> str:
    """The user-turn block that hands the model Willow's definition."""
    if d.kind == "expansion":
        return (
            f"DEFINITION: the reader asked what '{d.term}' means. Willow's "
            f"reporting writes it out as \"{d.sentence}\", in \"{d.title}\" "
            f"({d.url}). Say that, quoting \"{d.sentence}\" exactly, then that "
            "article's URL on its own line. You may add ONE short sentence about "
            "what it is, but only if a passage below says it. Do not explain it "
            "from your own knowledge: if no passage says more, say that is how "
            "Willow's reporting writes it out."
        )
    return (
        f"DEFINITION: the reader asked what '{d.term}' means. Willow's reporting "
        f"defines it in this sentence, from \"{d.title}\" ({d.url}):\n"
        f"  \"{d.sentence}\"\n"
        "Answer with that definition, quoted exactly and in quotation marks, "
        "saying it is how Willow's reporting explains it, then that article's "
        "URL on its own line. You may add ONE short sentence of context, and "
        "only something a passage states. Do not restate the definition in "
        "other words: the quotation already says it. Do not add symptoms, causes, "
        "treatments, statistics or examples from your own knowledge."
    )


__all__ = ["Definition", "display", "term_of", "find", "mentioned", "pieces_using",
           "not_covered", "instruction"]
