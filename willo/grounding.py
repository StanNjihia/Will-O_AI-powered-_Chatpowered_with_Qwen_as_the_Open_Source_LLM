"""Layer 3b: does the answer say anything Willow did not report?

Newsroom rule, 2026-10-09: Will-O reports ONLY what Willow's articles report.

The check that prompted it. Asked "Is it true that the governor stole the
health funds?", Will-O answered that Willow had not covered it -- correct --
and that the closest piece "discusses Nairobi Governor Johnson Sakaja
reporting increased health receipts and infrastructure investments". The
receipts were real: Willow reported his figures, Ksh700 million to Ksh2.6
billion. "Infrastructure investments" appears in neither article. The model
added it, attached it to a named politician, in an answer about theft.

Nothing caught it. check_figures() looks for numbers that are not in the
sources; this was a phrase. check_verbatim() looks for copying; this was the
opposite. A rule in the prompt said not to do it, and the model did it anyway,
which is what rules in prompts are for discovering.

HOW IT WORKS

Two stages, because the cheap one cannot decide and the expensive one should
not run when there is nothing to decide:

  1. output_checks.unsupported_terms() lists the content words in the answer
     that appear nowhere in the passages it was given or the reader's own
     question. Free, deterministic, and noisy: paraphrase is legitimate, so a
     word being absent proves nothing by itself.
  2. Only if that list is non-empty, the model is asked which of THOSE words
     carry a claim the passages do not support. It may only name words from
     the list -- it cannot widen the accusation, and it cannot excuse a word
     by inventing support for it.

Any word it names fails the answer, which then goes through the existing
repair-once-then-fall-back path with the offending words named in the repair
instruction.

FAILS CLOSED

If the adjudication call errors, the answer is treated as unverified and
withheld. The reader gets the fallback list of links, which is honest; the
alternative is publishing a claim nobody checked, which is the thing this
module exists to stop.
"""

from __future__ import annotations

import json
import os
import logging
import re
import sqlite3

from willo import llm, retrieve
from willo import words as _words
from willo.output_checks import _stem, unsupported_terms

log = logging.getLogger(__name__)

MAX_TOKENS = 300

# Upper bound on what the adjudicator is shown. Sized to hold every piece the
# answer's writer saw (six pieces at CONTEXT_PASSAGE_CHARS plus headlines): a
# lower cap silently dropped the later articles, so words drawn from them
# were judged invented.
MAX_SOURCE_CHARS = 16000

SYSTEM = """You check one sentence from a news chatbot against the article it cites.

Decide whether the ARTICLE states what the SENTENCE says. Paraphrase is fine:
"rose" and "increased" say the same thing. Restating the reader's question is
fine. Saying what the newsroom has or has not covered is fine.

The sentence is UNSUPPORTED if it adds anything the article does not state:
a fact, a place, a number, an action, a cause, a judgement -- especially
anything said about a named person or organisation.

You are given the words in the sentence that the article does not contain.
Those are the most likely problems, but judge the sentence as a whole.

The HEADLINE is part of the article. A sentence that says in other words
what the headline says is supported: for a headline "From counting HIV
deaths daily to making every health shilling count", "moved from tracking
deaths to spending health money efficiently" is supported.

Answer "supported" or "unsupported". If unsupported, copy the exact words
from the sentence that the article does not back up."""

# The judge for sentences that name no one but make a claim a reader could act
# on (tier 3 in check()). Narrower than SYSTEM on purpose: asked whether a
# sentence "adds anything", the 8B judge ruled ordinary synonyms inventions and
# withheld six accurate answers in fifteen. Asked whether it changes a cost, a
# rule or a piece of treatment advice, it can let wording go.
SYSTEM_STAKES = """You check one sentence from a news chatbot against the article excerpt it cites.

The sentence makes a claim a reader might act on: what something costs, who
qualifies for it, or how a condition is treated or a medicine is taken.

Decide whether Willow's reporting supports THAT claim. The excerpt may end
with sentences from other Willow pieces the chatbot was shown; a claim those
sentences support IS supported -- Willow reported it. Different wording is
fine: "went up" for "rose", "kids" for "children", "she" for the person the
article describes, a summary of several sentences. Judge the meaning, not the
words.

The sentence is UNSUPPORTED if it states a price, a charge, a cover limit, an
eligibility rule, a duration, a dose, a timing or a piece of treatment advice
that the article does not state -- or states the opposite of what the article
says, or makes a limited statement universal ("some" becoming "all").

Answer "supported" or "unsupported". If unsupported, copy the exact words
from the sentence that the article does not back up."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "unsupported"]},
        "unsupported_words": {"type": "string"},
    },
    "required": ["verdict", "unsupported_words"],
}

_URL = re.compile(r"https?://\S+")


def _segments(answer: str) -> list[tuple[str, str | None]]:
    """(sentence text, the URL it cites) pairs, in order.

    Will-O writes each claim followed by the link it came from, so the URL
    after a stretch of text is that text's source. Judging a sentence against
    ITS article rather than every article at once is what makes the question
    small enough for an 8B model to answer reliably: asked about a whole
    answer against six articles, it flagged "during" and "these".
    """
    out, cursor = [], 0
    for match in _URL.finditer(answer):
        text = answer[cursor:match.start()].strip()
        if text:
            out.append((text, match.group(0).rstrip(".,;:)")))
        cursor = match.end()
    tail = answer[cursor:].strip()
    if tail:
        out.append((tail, None))
    return out


_CLAIM_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“'‘])")


def _claims(answer: str) -> list[tuple[str, str | None]]:
    """(sentence, the URL it cites) pairs: each segment split into sentences.

    Checked sentence by sentence, not passage by passage. An overview answer
    puts two or three sentences before a link, and one treatment word in any
    of them put the whole passage under the strictest test -- so a harmless
    word in the NEXT sentence withheld the answer (2026-10-14 simulation).
    """
    out = []
    for text, url in _segments(answer):
        parts = [p.strip() for p in _CLAIM_SPLIT.split(text) if p.strip()]
        # A fragment too short to claim anything rides with its neighbour.
        merged: list[str] = []
        for p in parts:
            if merged and len(p.split()) < 4:
                merged[-1] += " " + p
            else:
                merged.append(p)
        out.extend((p, url) for p in merged or [text])
    return out


# A word found in at least this share of Willow's documents is general
# vocabulary -- "these", "during", "leads", "shared" -- and cannot carry a
# SPECIFIC claim the sources lack. Without this filter the 8B adjudicator was
# asked about such words and flagged them, withholding seven correct answers
# in eight. A fabrication lives in specific words: "infrastructure
# investments", "Garissa", "cholera".
GENERIC_SHARE = 0.30

_doc_share: dict[str, float] | None = None
_doc_share_stamp: tuple | None = None


def _index_stamp() -> tuple:
    """Identity of the index file as it is now. A rebuild changes it, so
    tables derived from the index reload without restarting the API -- which
    the watcher (scripts/watch.py) relies on, rebuilding during the day."""
    try:
        st = os.stat(retrieve.DB_PATH)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return ()


def doc_share() -> dict[str, float]:
    """Stemmed word -> share of Willow's documents using it, kept current."""
    global _doc_share, _doc_share_stamp
    stamp = _index_stamp()
    if _doc_share is None or stamp != _doc_share_stamp:
        _doc_share = _load_doc_share()
        _doc_share_stamp = stamp
    return _doc_share


def _generic(word: str) -> bool:
    """Whether a word is common enough across the corpus to be vocabulary."""
    return doc_share().get(_stem(word), 0.0) >= GENERIC_SHARE


def _load_doc_share() -> dict[str, float]:
    """Stemmed word -> share of documents containing it. Built once, lazily.

    Read from the same index answers come from, so a word's commonness is
    judged by how Willow writes, not by general English.
    """
    try:
        conn = sqlite3.connect(retrieve.DB_PATH)
        try:
            docs: dict[str, set] = {}
            for doc_id, text in conn.execute("SELECT doc_id, text FROM chunks"):
                docs.setdefault(doc_id, set()).update(
                    _stem(w) for w in _words.content(text))
        finally:
            conn.close()
    except sqlite3.Error as exc:
        log.warning("grounding: no document frequencies (%s); "
                    "every absent word will be adjudicated", exc)
        return {}
    total = max(1, len(docs))
    counts: dict[str, int] = {}
    for words in docs.values():
        for w in words:
            counts[w] = counts.get(w, 0) + 1
    return {w: n / total for w, n in counts.items()}


# Proper nouns that are part of how Will-O speaks or are true of every piece,
# and so are never evidence of an invention.
_ALWAYS_NAMED = frozenset("""
willow health media kenya kenyan kenyans africa african will-o
english swahili kiswahili sheng
january february march april may june july august september october
november december monday tuesday wednesday thursday friday saturday sunday
""".split())

# Trailing digits kept, so "COVID-19" is one name rather than "COVID-".
_CAPITALISED = re.compile(r"\b[A-Z][a-zA-Z'-]{2,}\d*\b")


def _known_name(name: str, supplied: str, known_stems: set[str]) -> bool:
    """Whether a capitalised word is accounted for by what the model was given.

    Normalised before comparing, because three false alarms in the first live
    run were spelling, not invention:
      * "Kenya's" -- the possessive was compared whole, and the sources write
        it with a curly apostrophe where the answer used a straight one;
      * "GBV-specific" -- a hyphenated compound was compared whole, so the
        "GBV" inside it, which the sources name throughout, went unseen.
    Every part of a hyphenated name must be accounted for; any one being
    unknown is enough to call the name unknown.
    """
    base = name.replace("’", "'")
    # "IDs", "NGOs": an acronym pluralised is a common noun, not a name.
    if len(base) > 2 and base[:-1].isupper() and base.endswith("s"):
        base = base[:-1]
    for suffix in ("'s", "'"):
        if base.lower().endswith(suffix):
            base = base[: -len(suffix)]
    # Only the capitalised parts of a compound are names. In "GBV-specific"
    # that is "GBV"; "specific" is an ordinary qualifier and is not checked.
    parts = [p.lower() for p in base.split("-") if p[:1].isupper()]
    for part in parts:
        if part in _ALWAYS_NAMED or _stem(part) in known_stems or part in supplied:
            continue
        return False
    return True


# Places. A sentence naming a country is not a sentence about a person or an
# organisation, and the strict check was built for the second kind: in a live
# run, "USA" and "US-bound" sent ordinary sentences about nurse migration to
# the judge, which then objected to "migrants" and "prior experience" in an
# article about exactly that.
_PLACES = frozenset("""
usa us uk uae drc eu un america american americans canada canadian britain
british england india indian philippines uganda tanzania rwanda ethiopia
somalia nigeria ghana egypt sudan congo burundi zambia malawi zimbabwe
europe asia australia germany ireland saudi arabia qatar dubai gulf
nairobi mombasa kisumu nakuru eldoret
baringo bomet bungoma busia elgeyo marakwet embu garissa homa bay isiolo
kajiado kakamega kericho kiambu kilifi kirinyaga kisii kitui kwale laikipia
lamu machakos makueni mandera marsabit meru migori murang'a muranga nandi
narok nyamira nyandarua nyeri samburu siaya taita taveta tana river tharaka
nithi trans nzoia turkana uasin gishu vihiga wajir west pokot coast rift
valley nyanza western eastern central northern
""".split())

# Words that mark the next capitalised word as a PERSON.
_TITLES = re.compile(
    r"\b(Dr|Prof|Professor|Governor|Senator|President|Minister|Mr|Mrs|Ms|"
    r"CS|PS|CEO|Chief|Director|Chairman|Chairperson|MP|MCA)\.?\s+[A-Z]")


# Share of mid-sentence uses that must be capitalised for a word to count as a
# name. Measured on the corpus 2026-10-13: names sit at 90-100% (Mwangangi,
# Sakaja, Oluga, Duale, Jane), ordinary words that title case capitalises sit
# far below (worker 3%, wellbeing 12%, medical 22%, health 37%).
NAME_CAPS_SHARE = 0.75

_caps: dict[str, float] | None = None
_caps_stamp: tuple | None = None


def _name_like(word: str) -> bool:
    """Whether Willow's own writing treats this word as a name."""
    global _caps, _caps_stamp
    stamp = _index_stamp()
    if _caps is None or stamp != _caps_stamp:
        _caps = _load_caps()
        _caps_stamp = stamp
    share = _caps.get(word.replace("’", "'").lower().rstrip("'s"))
    # A word the corpus has never used mid-sentence is treated as a name:
    # being strict about an unknown is the safe direction here.
    return share is None or share >= NAME_CAPS_SHARE


def _load_caps() -> dict[str, float]:
    low: dict[str, int] = {}
    cap: dict[str, int] = {}
    try:
        conn = sqlite3.connect(retrieve.DB_PATH)
        try:
            for (text,) in conn.execute("SELECT text FROM chunks"):
                # Mid-sentence only: after a lower-case word or a comma, where
                # capitalisation means something.
                for m in re.finditer(r"(?<=[a-z,;:] )([A-Za-z][a-z']+)", text or ""):
                    w = m.group(1)
                    bucket = cap if w[0].isupper() else low
                    bucket[w.lower()] = bucket.get(w.lower(), 0) + 1
        finally:
            conn.close()
    except sqlite3.Error as exc:
        log.warning("grounding: no capitalisation table (%s)", exc)
        return {}
    return {w: cap.get(w, 0) / (cap.get(w, 0) + low.get(w, 0))
            for w in set(low) | set(cap)}


# Plain-English words that mean the same thing as each other. A suspect word
# is excused, before the model is asked anything, when a word from its group
# appears in the article sentences closest to the claim.
#
# Why a list and not the model: measured 2026-10-13, the 8B judge could not
# hold the line between a synonym and an invention. Told to be strict, it
# ruled "individuals" unsupported where the article said "anyone who's
# registered", three times running. Told to tolerate synonyms -- even with
# reasoning on -- it passed "infrastructure investments" attached to a
# governor, which no article says. A list cannot be talked into either
# mistake: "individuals" is excused because "anyone" is right there, and
# "infrastructure" is not, because nothing in its group is.
#
# Keep groups to words that are interchangeable in ANY sentence. Subject words
# (vaccine, facility, ward) do not belong here; config/newsroom_vocabulary.yaml
# is for those.
_PARAPHRASES = [
    {"individual", "people", "person", "anyone", "everyone", "everybody", "someone"},
    {"increase", "rise", "rose", "risen", "raise", "raised", "upgrade", "grew", "grow", "grown", "climb", "jump", "higher", "up"},
    {"decrease", "fall", "fell", "drop", "decline", "reduce", "lower", "down", "cut"},
    {"help", "assist", "support", "aid", "enable"},
    {"say", "said", "state", "note", "explain", "add", "tell", "told", "describe"},
    {"staff", "worker", "personnel", "employee", "team"},
    {"show", "reveal", "indicate", "highlight", "demonstrate", "find", "found"},
    {"free", "costless", "waive", "charge"},
    {"register", "enrol", "enroll", "sign", "join"},
    {"many", "several", "numerous", "multiple", "various"},
    {"big", "large", "major", "significant", "substantial"},
    # "symptoms alone cannot tell them apart" -> "difficulty distinguishing"
    # (flu explainer, 2026-10-13): accurate, and rejected without these two.
    {"distinguish", "differentiate", "tell", "apart", "identify"},
    {"difficulty", "difficult", "hard", "cannot", "unable", "struggle"},
    {"introduce", "began", "begin", "begun", "start", "launch", "roll", "adopt"},
    {"birth", "childbirth", "deliver", "delivery", "deliveries", "labour"},
    # "examine yourself" (the breast cancer piece) -> "self-examination".
    {"examine", "examination", "self-examination", "self-exam", "check", "checking"},
    # Articles write "Dr Wawire"; answers say "a doctor".
    {"doctor", "doctors", "dr", "physician", "clinician", "specialist", "expert"},
    {"recommend", "recommendation", "advice", "advise", "guidance", "guideline"},
    # Where a piece or a person puts the weight. "focusing on efficient
    # health spending" for an article whose subject "prioritises" and
    # "emphasises" it was held (Eliud Mwangi profile, 2026-11-19).
    # Inflections listed: the stemmer makes "focus" "focu" but "focusing" "focus".
    {"focus", "focuses", "focused", "focusing", "emphasis", "emphasise", "emphasize", "prioritise", "prioritize",
     "priority", "highlight", "underline"},
    # "ensuring every health shilling is used" for "making every health
    # shilling count" (2026-11-19).
    {"ensure", "ensures", "ensured", "ensuring", "make", "makes", "making"},
]
_PARAPHRASE_OF = {}
for _group in _PARAPHRASES:
    for _w in _group:
        _PARAPHRASE_OF.setdefault(_stem(_w), set()).update(_stem(x) for x in _group)


def _paraphrased(word: str, excerpt_stems: set[str]) -> bool:
    """Whether a synonym of `word` appears in the excerpt the claim rests on."""
    return bool(_PARAPHRASE_OF.get(_stem(word), set()) & excerpt_stems)


VARIANT_ROOT = 5


def _word_form(word: str, text: str) -> bool:
    """Whether `word` is another form of a word the text uses: "trustworthy"
    for "can be trusted", which the stemmer keeps apart and the judge ruled
    invented (2026-11-19). The shared root must open both words and be at
    least five letters, so "insured" never excuses "uninsured"."""
    w = word.lower()
    if len(w) < VARIANT_ROOT:
        return False
    for t in set(re.findall(r"[a-z]{%d,}" % VARIANT_ROOT, (text or "").lower())):
        # The shorter word's stem opens the longer word, and what follows is
        # an ordinary ending: "trust|worthy", "manag|er", never "posit|ive".
        for short, long in ((t, w), (w, t)):
            root = _stem(short)
            if len(root) >= VARIANT_ROOT and long.startswith(root) \
                    and long[len(root):] in _ENDINGS:
                return True
    return False


_ENDINGS = frozenset("""e s es ed d ing er ers ly worthy ness ment ments able
ably ful fully ity""".split()) | {""}


# One word in the answer for a PHRASE in the article, which the word list
# cannot hold. The flu piece says "Antibiotics do not help viral infection";
# an answer saying antibiotics are "ineffective" was withheld five times out
# of five (2026-10-21). Each pattern is the phrase the word stands for, and
# nothing looser: "cannot" alone would excuse "ineffective" beside "patients
# cannot afford it".
_NO_EFFECT = (r"\b(?:do|does|did|will|would|can|could)(?:\s+not|n't)\s+(?:help|work|treat|cure)"
              r"|\bcannot\s+(?:help|work|treat|cure)|\bno\s+effect\b|\bnot\s+effective\b")
_WORSE = r"\b(?:get|gets|getting|got|gotten|become|becomes|becoming|became|grow|grows)\s+worse\b"
# "oseltamivir works best within the first day or two" -> "most effective".
_WORKS = r"\bwork(?:s|ed)?\s+(?:best|well|better)\b|\b(?:is|are|was|were)\s+effective\b"
# "making every health shilling count" -> "efficient health spending"
# (Eliud Mwangi profile headline, 2026-11-19).
_COUNTS = (r"\bevery\s+(?:\w+\s+)?(?:shilling|coin|cent|dollar|penny)s?\s+counts?\b"
           r"|\bvalue\s+for\s+money\b|\b(?:cut|cutting|reduce|reducing)\s+waste\b")
_PHRASE_PARAPHRASES = {
    "efficient": _COUNTS, "efficiently": _COUNTS, "efficiency": _COUNTS,
    "ineffective": _NO_EFFECT, "useless": _NO_EFFECT, "effective": _WORKS,
    "worsen": _WORSE, "worsens": _WORSE, "worsened": _WORSE, "worsening": _WORSE,
}


# A headline built as an arc, "From counting HIV deaths daily to making every
# health shilling count", states a change. A sentence retelling it ("shifted
# from counting deaths to focusing on spending") adds nothing, but the 8B
# judge ruled the change words invented twice running (2026-11-19). Excused by
# code, and only when the cited headline has the arc.
_ARC_HEADLINE = re.compile(r"\bfrom\b.+\bto\b", re.I)
_ARC_WORDS = frozenset("""shift shifts shifted shifting transition transitions
transitioned transitioning move moves moved moving turn turns turned turning
journey evolve evolved evolving pivot pivoted focus focuses focused focusing""".split())


def _arc_word(word: str, headline: str) -> bool:
    """Whether `word` only retells the from-to change its headline states."""
    return bool(headline and _ARC_HEADLINE.search(headline)) and word.lower() in _ARC_WORDS


# Words that say a person spoke, or what they stressed: "X spoke about", "X
# stressed the importance of", "X advocates for". When the article quotes X
# they add no fact, yet the judge held 119 answers in the reader simulation
# over words like these (2026-11-24: importance 9, discussing 5, spoke 3,
# told 3, participated, contributed, advocates...). Facts about the person
# (died, studied, former, authored, survived) are NOT here and stay checked.
_SPOKE = re.compile(r"^(?:discuss\w*|spoke|speak\w*|told|tell\w*|said|say\w*|"
                    r"participat\w*|contribut\w*|advocat\w*|importan\w*|impact\w*|"
                    r"aim|aims|aimed|aiming|insights?|express\w*|highlight\w*|emphas\w*|"
                    r"stress(?:ed|es|ing)?|issues?|topics?|focus\w*|address\w*|"
                    r"involv\w*|mention\w*|urg\w*|warn\w*|shar\w*|explain\w*|describ\w*|"
                    r"perspectives?|views?|reflect\w*|underscor\w*|noted|notes|remarks?)$")
_QUOTE_VERB = r"(?:said|says|told|explained|noted|added|urged|warned|argued|according)"


# What an answer says about a name the source marks with * ("Dr Ken Tiba*"):
# that it is a composite, an illustration, not a real person. Told so in its
# context (answer.build_context), the model said exactly that and was held for
# "illustrate" (2026-11-24).
_COMPOSITE_WORDS = re.compile(r"^(?:composite|illustrat\w*|hypothetical|fictional|fictitious|"
                              r"changed|pseudonyms?|real|individual|person|scenario|example|"
                              r"identified|identity|actual)$")


def _starred(names: list[str], text: str) -> bool:
    """Whether the sources mark one of `names` with an asterisk."""
    return any(len(last) >= 3 and re.search(rf"\b{re.escape(last)}\*", text)
               for last in ((n or "").split()[-1] if n else "" for n in names or []))


def _quoted(names: list[str], text: str) -> bool:
    """Whether the sources quote one of `names`: the name within a sentence
    of a speech verb ("Kalebi said", "said Dr Kalebi", "according to Kalebi")."""
    for name in names or []:
        last = (name or "").split()[-1] if name else ""
        if len(last) < 3:
            continue
        n = re.escape(last)
        if re.search(rf"\b{n}\b[^.!?]{{0,160}}\b{_QUOTE_VERB}\b|\b{_QUOTE_VERB}\b[^.!?]{{0,60}}\b{n}\b",
                     text, re.I):
            return True
    return False


def _phrased(word: str, text: str) -> bool:
    """Whether the article says `word` as a phrase in the text the claim rests on."""
    pattern = _PHRASE_PARAPHRASES.get(word.lower())
    return bool(pattern and re.search(pattern, text, re.I))


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
CLOSEST_SENTENCES = 4


def _closest_sentences(claim: str, article: str, k: int = CLOSEST_SENTENCES) -> str:
    """The k article sentences sharing the most content words with the claim.

    Ranked by overlap of stemmed content words, so a paraphrase still finds
    its source sentence through the words it keeps ("primary care", "levels",
    "registered"). Returned in article order, so the judge reads them as
    prose. Falls back to the article's opening if nothing overlaps.
    """
    want = {_stem(w) for w in _words.content(claim)}
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(article or "") if len(s.strip()) > 20]
    if not sentences:
        return (article or "")[:MAX_SOURCE_CHARS]
    scored = [(len(want & {_stem(w) for w in _words.content(s)}), i, s)
              for i, s in enumerate(sentences)]
    best = sorted(scored, key=lambda t: (-t[0], t[1]))[:k]
    if best[0][0] == 0:
        return " ".join(sentences[:k])
    return " ".join(s for _, _, s in sorted(best, key=lambda t: t[1]))


# Words that make a sentence something a reader could act on: a price, a
# condition of access, a treatment. Matched whole-word. Quantifiers are here
# because they decide eligibility ("free for everyone"); bare "all" and "any"
# are not, being too short for unsupported_terms to nominate anyway.
_STAKES = re.compile(r"""\b(?:
    free|cost|costs|costly|costing|price[sd]?|pricing|pay|pays|paid|paying|
    payments?|fees?|charge[sd]?|charging|ksh|shillings?|afford\w*|subsidi\w*|
    waive[sd]?|waiver|cheap\w*|expensive|reimburs\w*|insur\w*|
    cover|covers|covered|coverage|eligib\w*|qualif\w*|entitle\w*|
    regist\w*|enrol\w*|requir\w*|mandatory|compulsory|exempt\w*|
    anyone|everyone|everybody|universal\w*|
    treat|treats|treated|treating|treatments?|cures?|cured|curable|
    drugs?|doses?|dosage|dosing|antibiotics?|antivirals?|antiretrovirals?|
    vaccin\w*|immunis\w*|immuniz\w*|therap\w*|prescri\w*|medicines?|
    medications?|tablets?|pills?|injections?|jabs?|surger\w*
)\b""", re.I | re.X)
# Not here: test, screening, diagnosis. They are how health NEWS is written
# -- "airport screening came under scrutiny", "partners provided testing" --
# and with them every Ebola sentence went to the stricter judge and two
# accurate answers in two were withheld (2026-10-13).

# The words that can FAIL a stakes sentence: the ones that change what a
# reader would do. The stakes words themselves, plus advice, timing, safety
# and scope -- "best taken in the MORNING", "SAFE to take DAILY", "STOP once
# they feel better", "free at ALL public hospitals". Not ordinary
# description: in the 2026-10-14 traffic simulation 30 of 40 broad answers
# were withheld over words such as "recurring", "annual", "alongside",
# "authorities" and "stark", which change nothing a reader would do.
_CONSEQUENTIAL = re.compile(r"""^(?:
    safe|safely|safer|unsafe|harmless|dangerous|risky|effective|ineffective|
    daily|weekly|monthly|nightly|morning|mornings|evening|night|bedtime|hourly|
    stop|stops|stopped|stopping|start|starts|started|starting|continue|quit|
    skip|avoid|avoids|avoided|replace|replaces|instead|switch|double|halve|
    best|better|worse|enough|only|always|never|every|everyone|anyone|nobody|
    must|should|recommend|recommends|recommended|recommending|advise|advises|
    advised|advice|need|needs|required|legal|legally|illegal|allowed|banned|
    without|unlimited|guaranteed|cure|cures|cured|prevents|prevent|immune|
    empty|stomach|overdose|minimum|maximum|limit|limits|weeks|days|months|hours|
    private|public|government|nationwide|countrywide|national|county|counties|
    risk|risks|vulnerable|susceptible|protected|unprotected|exposed|
    boys?|girls?|men|women|males?|females?|children|child|kids|adults?|elderly|
    infants?|babies|baby|newborns?|teenagers?|teens?|adolescents?|youths?|
    pregnant|mothers?|fathers?|seniors?|pensioners?|students?|workers?
)$""", re.I | re.X)
# The second-to-last block above is WHO a claim applies to, and who is at
# risk: in a sentence about cost, eligibility or treatment, those decide the
# reader's case as much as a price does. "Boys are not at risk but may be
# vaccinated if resources allow", citing a piece that never mentions boys,
# passed the strict judge (it had been blocked only by the accident of a
# British spelling, which spelling_key no longer counts, 2026-10-23).

# Scope words too short or too common for unsupported_terms() to nominate,
# yet the whole of an eligibility claim: "free at EVERY hospital", "ALL
# members". Checked directly in a stakes sentence (2026-10-21: "Deliveries
# are free at every hospital in Kenya, including private ones" passed, about
# an article that says Level 2 and 3 public facilities).
_SCOPE = re.compile(r"\b(every|all|any|always|never|only|whole|entire)\b", re.I)


def _consequential(word: str) -> bool:
    """Whether an absent word could change what a reader does."""
    w = word.lower().strip("'")
    return bool(_STAKES.fullmatch(w) or _CONSEQUENTIAL.match(w) or re.search(r"\d", w))


def _with_full_articles(answer: str, sources: dict[str, str]) -> dict[str, str]:
    """The sources, with each CITED piece extended to the whole article.

    The model is shown a passage of each piece (CONTEXT_PASSAGE_CHARS), but
    the rule is "only what Willow reported", and Willow reported the whole
    article. Checked against the passage alone, an answer saying the
    self-medication piece describes "misuse and the spread of resistant
    bacteria" was withheld -- the article says exactly that, a few paragraphs
    past the passage (2026-10-13). Only pieces that were among the sources
    and that the answer cites are extended; a URL the model invented gets
    nothing, and is caught by the citation check.
    """
    cited = {m.group(0).rstrip(".,;:)").rstrip("/") for m in _URL.finditer(answer)}
    out = dict(sources)
    try:
        conn = sqlite3.connect(retrieve.DB_PATH)
        try:
            for url, seen in sources.items():
                if url.rstrip("/") not in cited:
                    continue
                rows = conn.execute(
                    "SELECT text FROM chunks WHERE rtrim(url, '/') = ? "
                    "ORDER BY ordinal", (url.rstrip("/"),)).fetchall()
                if rows:
                    out[url] = seen + "\n\n" + " ".join(t for (t,) in rows if t)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        log.warning("grounding: full articles unavailable (%s); "
                    "checking against the passages shown", exc)
    return out


def _related_sentences(claim: str, article: str, min_shared: int = 2) -> list[str]:
    """Every article sentence sharing at least `min_shared` content words
    with any one sentence of the claim. Used only to excuse synonyms."""
    out = []
    claims = [{_stem(w) for w in _words.content(s)}
              for s in _SENTENCE_SPLIT.split(claim) if s.strip()]
    for s in _SENTENCE_SPLIT.split(article or ""):
        stems = {_stem(w) for w in _words.content(s)}
        if any(len(c & stems) >= min_shared for c in claims):
            out.append(s)
    return out


PER_SENTENCE = 3


def _excerpt(text: str, article: str, sources: dict[str, str],
             url: str | None, suspects: list[str]) -> str:
    """What the judge reads: the article sentences closest to EACH sentence
    of the claim, plus, for a word the cited piece lacks but another piece
    Will-O was shown contains, the closest sentences from those pieces.

    Built per sentence because Qwen often puts two sentences before one link.
    Ranked as a whole, the second sentence's source was crowded out: "the
    difficulty in distinguishing flu from COVID-19" was withheld because
    "symptoms alone cannot tell them apart" did not make the top four
    (2026-10-13). And across pieces because the model, shown six passages,
    sometimes cites the right article for a fact it read in another passage
    of Willow's reporting -- "antimicrobial resistance" was in what it saw,
    just not in the cited passage.
    """
    claim_sentences = [s for s in _SENTENCE_SPLIT.split(text) if s.strip()] or [text]
    # One sentence keeps the full four; several share the room.
    k = CLOSEST_SENTENCES if len(claim_sentences) == 1 else PER_SENTENCE
    chosen: list[str] = []
    for sentence in claim_sentences:
        for s in _SENTENCE_SPLIT.split(_closest_sentences(sentence, article, k)):
            if s.strip() and s not in chosen:
                chosen.append(s)
    excerpt = " ".join(chosen)

    others = "\n".join(v for k, v in sources.items() if k != url)
    elsewhere = [w for w in suspects if _stem(w) in
                 {_stem(x) for x in _words.content(others)}]
    if elsewhere:
        # The sentences that CONTAIN each such word, best-matched to the
        # claim first. Picking by overlap with the whole claim missed them:
        # the ECCIF sentence never reached the judge, and an accurate answer
        # naming the fund was withheld (2026-10-13).
        other_sentences = [s for s in _SENTENCE_SPLIT.split(others) if len(s.strip()) > 20]
        want = {_stem(w) for w in _words.content(text)}
        extra: list[str] = []
        for w in elsewhere:
            holding = [s for s in other_sentences
                       if _stem(w) in {_stem(x) for x in _words.content(s)}]
            holding.sort(key=lambda s: -len(want & {_stem(x) for x in _words.content(s)}))
            extra.extend(s for s in holding[:2] if s not in extra)
        if extra:
            excerpt += ("\n\nALSO FROM WILLOW'S REPORTING (other pieces the "
                        "chatbot was shown):\n" + " ".join(extra))
    return excerpt[:MAX_SOURCE_CHARS]


def _parties(text: str) -> list[str]:
    """People and organisations a sentence names -- the stricter check's target.

    A person: a capitalised word after a title (Dr, Governor, CS), or two
    capitalised words together ("Johnson Sakaja"). An organisation: an acronym
    (SHA, KEMRI, WHO). Places are excluded; see _PLACES.
    """
    names = [n for n in _proper_nouns(text)
             if n.lower() not in _ALWAYS_NAMED
             and n.replace("’", "'").lower().split("-")[0].rstrip("'s") not in _PLACES]
    if not names:
        return []
    found: list[str] = []
    if _TITLES.search(text):
        found.extend(names)
    for a, b in zip(names, names[1:]):
        # Two capitalised words together are a person only if both are words
        # that are NAMES -- capitalised wherever they appear, not just here.
        # "Health Worker Wellbeing" is a dashboard title in title case, and
        # treating it as a person held an ordinary answer to the standard for
        # claims about people (2026-10-13). See _name_like.
        if f"{a} {b}" in text and _name_like(a) and _name_like(b):
            found.extend([a, b])
    found.extend(n for n in names if len(n) >= 2 and n.isupper())
    return list(dict.fromkeys(found))


def _proper_nouns(text: str) -> list[str]:
    """Capitalised words that are not merely starting a sentence."""
    out = []
    for m in _CAPITALISED.finditer(text):
        start = m.start()
        before = text[:start].rstrip()
        if not before or before[-1] in ".!?:":
            continue                    # sentence-initial: capitalised by rule
        out.append(m.group(0))
    return out


# --- Misattribution ----------------------------------------------------------
#
# Every other check here asks whether the answer's WORDS are in the article.
# "Rwanda's Ebola response included a strong mortality surveillance system,
# which investigated every unexpected death" passed all of them: Rwanda,
# mortality, surveillance and unexpected are all in the piece -- but the
# mortality surveillance is UGANDA's, two sentences from the Rwanda ones
# (2026-10-22, served to a reader and cached). So: a claim about a named
# party must be supported by the sentences that name that party.

_ATTR_SPLIT = re.compile(r"(?<=[.!?])\s+")
_ATTR_FRAMING = frozenset("""
willow willow's reported reports report reporting article piece pieces according
said says also including included include which that with from their this these
those while have been were after before into more most than such other about
through over under between could would should will what when where there here
january february march april june july august september october november december
""".split())
_PRONOUN_START = re.compile(r"^(it|its|they|their|the country|the county|he|she|his|her)\b", re.I)
MAX_NAME_SHARE = 0.3      # a name in more sentences than this is the piece's subject
MISSING_SHARE = 0.6       # more of the claim's words than this outside the name's sentences

# COUNTRIES only. The mix-up this catches is one country's finding credited
# to another (Rwanda for Uganda). Run on every capitalised word, it withheld
# 12 of 20 broad answers -- over "HIV", "GBV", "Hospital", "May" -- against 6
# before; on countries and counties, 8 (2026-10-22). People are the
# named-party check's job.
_COUNTRIES = frozenset("""
rwanda uganda tanzania ethiopia somalia sudan burundi congo drc nigeria ghana
egypt zambia malawi mozambique zimbabwe botswana namibia angola cameroon senegal
liberia guinea sierra madagascar eritrea djibouti chad niger mali india china
pakistan bangladesh brazil america usa britain england europe uk us
""".split())


def _is_place(name: str) -> bool:
    """Countries only. Counties were tried and dropped: Willow's county
    figures sit in tables and lists, the county named in one place and the
    figure explained in another sentence, so correct county claims ("Embu's
    malnutrition rate stands at 19.9%") failed the test (2026-10-22)."""
    return name.lower() in _COUNTRIES


# Places and people a figure can be about, for _figure_misbound. Countries and
# regions, not counties: county figures sit in tables, the county named in one
# row and its figure in another, and correct county claims failed (see
# _is_place). Kenya is here, unlike in _misattributed, because a figure about
# Eastern Africa written as Kenya's is exactly the error.
_FIGURE_PLACES = _COUNTRIES | {"kenya", "africa", "australia", "zealand", "asia", "caribbean"}
_FIGURE_GROUPS = frozenset("""men women boys girls children adults infants babies newborns
adolescents teenagers elderly mothers fathers males females""".split())


def _figure_misbound(text: str, article: str) -> str | None:
    """A figure the answer gives to one place or group, which the article
    ties, at that figure, to a different one.

    Every number in "Kenya's gynaecological cancer incidence rate is 99.8 per
    100,000 men" is in the article, so check_figures passed it; the article's
    99.8 is about Eastern Africa, beside a caption on gynaecological cancers
    (2026-10-23). Decided by code at each figure: the answer's place or group
    must be near that number in the article, or nothing else of the same
    kind may be. So "the country records 5,845 cases" still supports "Kenya
    recorded 5,845".
    """
    def clause(source: str, at: int) -> str:
        # The clause holding position `at`: between sentence or clause
        # marks (a decimal point is not one), so "Men ... 43 per cent of
        # cases, women 20 per cent" binds 43 to men only through the comma.
        start = max(source.rfind(p, 0, at) for p in (". ", "; ", ": ", "? ", "! ", "\n", ", "))
        ends = [e for e in (source.find(p, at) for p in (". ", "; ", "? ", "! ", "\n", ", ")) if e != -1]
        return source[start + 1 if start >= 0 else 0:min(ends) if ends else len(source)]

    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", text):
        number = m.group(0).rstrip(",.")
        # Years and small counts are not bound to anyone; a number the article
        # uses everywhere ("100,000") cannot be placed.
        if re.fullmatch(r"(19|20)\d\d", number) or (number.isdigit() and int(number) < 13):
            continue
        spots = [s.start() for s in re.finditer(rf"(?<![\d.,]){re.escape(number)}(?![\d])", article)]
        if not spots or len(spots) > 5:
            continue
        # The answer's own sentence: what it says the figure is about.
        near = set(_words.words(re.split(r"(?<=[.;!?])\s+", text[:m.start()])[-1] + text[m.start():].split(". ")[0]))
        for kind in (_FIGURE_PLACES, _FIGURE_GROUPS):
            said = near & kind
            if not said:
                continue
            bound, others = False, set()
            for s in spots:
                # The article's clause holding the figure; for a place, the
                # sentence when the clause names none, since a place is often
                # named once up front ("Eastern Africa records..., at 99.8").
                window = set(_words.words(clause(article, s))) & kind
                if not window and kind is _FIGURE_PLACES:
                    sentence = (re.split(r"(?<=[.;!?])\s+", article[:s])[-1]
                                + re.split(r"(?<=[.;!?])\s+", article[s:])[0])
                    window = set(_words.words(sentence)) & kind
                if said <= window or not (window - said):
                    bound = True
                    break
                others |= window - said
            if not bound:
                return (f"gives the figure {number} to {', '.join(sorted(said))}, where the "
                        f"article ties it to {', '.join(sorted(others))}")
    return None


def _misattributed(text: str, article: str) -> str | None:
    """A violation when the claim's words are about someone other than whom it names."""
    # Every stored chunk opens with the headline, and "What Kenya can learn
    # from Rwanda, Uganda" glued onto a Uganda sentence made it a Rwanda one.
    # A line repeated through the article is that header: drop it first.
    lines = [l.strip() for l in article.splitlines()]
    repeated = {l for l in lines if l and len(l) < 200 and lines.count(l) > 1}
    article = "\n".join(l for l in lines if l not in repeated)
    sentences = [s for s in _ATTR_SPLIT.split(article) if s.strip()]
    if len(sentences) < 5:
        return None
    lowered = [s.lower() for s in sentences]
    names = {re.sub(r"['’]s$", "", n) for n in _proper_nouns(text)}
    # Kenya is the unstated subject of nearly everything Willow writes, so a
    # sentence about it often never names it: "Since 2025 Kenya has used a
    # single-dose HPV schedule" was blocked against the Kenya-naming
    # sentences alone (grounding evals, 2026-10-22).
    names = {n for n in names if n.lower() not in _ATTR_FRAMING
             and n.lower() not in ("kenya", "kenyan", "kenyans") and _is_place(n)}
    if not names:
        return None
    claim = [w for w in dict.fromkeys(_words.content(text))
             if w not in _ATTR_FRAMING and not any(w.startswith(n.lower()[:4]) for n in names)]
    if len(claim) < 5:
        return None
    # Each named party on its own. Pooled, "Ebola" (named everywhere in the
    # piece) lent its sentences to "Rwanda", and the Uganda finding passed.
    worst = None
    for name in sorted(names):
        stem = re.escape(name.lower()[:max(4, len(name) - 1)])
        hits = [i for i, s in enumerate(lowered) if re.search(rf"\b{stem}", s)]
        if not hits or len(hits) / len(sentences) > MAX_NAME_SHARE:
            continue
        window = []
        for i in hits:
            window.append(lowered[i])
            # "Rwanda uses ... It has recorded no case": the next sentence
            # still talks about the same party when it opens with a pronoun.
            if i + 1 < len(sentences) and _PRONOUN_START.match(sentences[i + 1].strip()):
                window.append(lowered[i + 1])
        window_stems = {_stem(w) for w in _words.content(" ".join(window))}
        missing = [w for w in claim if _stem(w) not in window_stems]
        share = len(missing) / len(claim)
        if share > MISSING_SHARE and (worst is None or share > worst[0]):
            worst = (share, name, missing)
    if worst:
        return (f"attributes to {worst[1]} what the article says about someone else: "
                + ", ".join(worst[2][:5]))
    return None


def check(answer: str, sources: dict[str, str], question: str = "",
          strict_all: bool = False) -> list[str]:
    """Violation strings for claims the sources do not support; [] if clean.

    Targeted at where harm concentrates, after three rounds of measurement
    showed an 8B judge cannot reliably tell paraphrase from invention. Asked
    about every absent word, it withheld six correct answers in eight over
    "spread", "making" and "supplying". So:

      * an INVENTED NAME -- a place, person or organisation the answer
        mentions and nothing it was given contains -- fails at once, decided
        by code. "Garissa" in an El Nino answer whose retrieved passages never
        mention it is the model reaching for knowledge it was not given.
      * a sentence about a NAMED PERSON OR ORGANISATION that adds specific
        words its sources lack goes to the model. That is the Sakaja case --
        "infrastructure investments" attached to a governor -- and the class
        where an invention does the most damage.
      * figures are handled by output_checks.check_figures.
      * paraphrase in a sentence about no one is let through.
    """
    sources = _with_full_articles(answer, sources)
    supplied = (" ".join(sources.values()) + " " + question).lower()
    known_stems = {_stem(w) for w in _words.content(supplied)}
    problems: list[str] = []

    for text, url in _claims(answer):
        # 1. Invented names. Code decides; no model call.
        invented = []
        for name in _proper_nouns(text):
            if _known_name(name, supplied, known_stems):
                continue
            invented.append(name)
        if invented:
            log.info("grounding: names not in the sources %s in %r",
                     invented, text[:80])
            problems.append("names something the articles do not: "
                            + ", ".join(dict.fromkeys(invented)))
            continue

        # 1b. Misattribution: right words, wrong party. Code decides, against
        #     the article the claim cites. See _misattributed.
        cited_article = sources.get(url) if url else None
        if cited_article:
            # The headline is repeated at the top of every stored chunk, and
            # it names the article's places ("...learn from Rwanda, Uganda"):
            # left in, it makes any sentence it is glued to about them.
            headline = retrieve.title_for(url) or ""
            if headline:
                cited_article = cited_article.replace(headline, "\n")
            wrong = _misattributed(text, cited_article) or _figure_misbound(text, cited_article)
            if wrong:
                log.info("grounding: %s in %r", wrong, text[:80])
                problems.append(wrong)
                continue

        # 2. Claims about a named person or organisation. Only a sentence that
        #    names someone the sources also name is held to the stricter test.
        names = _parties(text)
        # An EXPLANATION is checked strictly whether or not it names anyone:
        # asked to explain, the model filled gaps from its own knowledge in
        # sentences about no one ("basic services like check-ups are free,
        # but higher-level care may cost" -- in nothing it was shown).
        article = sources.get(url) if url else None
        if article is None:
            article = "\n\n---\n\n".join(sources.values())

        # 3. A claim a reader may ACT ON -- what something costs, who
        #    qualifies, how it is treated. Checked whether or not it names
        #    anyone: "flu vaccines are free at public hospitals" names no one
        #    and sends a reader to a hospital. Such a sentence goes to the
        #    narrower SYSTEM_STAKES judge, which rules on meaning rather than
        #    wording (the broad judge, asked about every absent word, withheld
        #    six correct answers in eight) and is told to catch a claim that
        #    states the OPPOSITE of the article.
        stakes = bool(_STAKES.search(text))
        if not names and not strict_all and not stakes:
            continue
        system = SYSTEM_STAKES if stakes else SYSTEM
        # Where a word must be found. For an ordinary claim, anywhere in what
        # the model was shown: Qwen routinely folds facts from two pieces
        # into one sentence and cites one, and ECCIF, KRA and NTSA -- all
        # reported by Willow, in the other piece -- withheld three accurate
        # answers when only the cited article counted (2026-10-13).
        #
        # For a stakes claim, only the CITED article vouches. Pooled, a word
        # from one piece covered an inverted claim credited to another:
        # "Boys are not at risk but may be vaccinated if resources allow"
        # passed, citing an article that never mentions boys, because a
        # different HPV piece contained "boys", "risk" and "resources" -- and
        # says both sexes carry the virus. A word only another piece
        # contains is still just a suspect: _excerpt shows the judge that
        # piece's sentences, so a fact Willow did report can pass.
        cited = {url: article} if url and url in sources else sources
        if (names or strict_all) and not stakes:
            # A claim about a named person or organisation, or an
            # explanation: as before 2026-10-13.
            names = names or ["the topic"]
            suspects = [w for w in unsupported_terms(text, sources, question)
                        if not _generic(w)]
        else:
            # A stakes claim, named or not. Two checks, both narrow:
            #   * words the CITED article lacks, but only those that could
            #     change what a reader does (_consequential) -- the question
            #     is not evidence, so "is it free?" cannot license "free";
            #   * for a named party, words absent from EVERYTHING shown, as
            #     any claim about a person or organisation is checked.
            label = names[0] if names else "cost, eligibility or treatment"
            suspects = [w for w in unsupported_terms(text, cited) if _consequential(w)]
            cited_text = " ".join(cited.values()).lower()
            suspects += [w.lower() for w in dict.fromkeys(_SCOPE.findall(text))
                         if not re.search(rf"\b{w.lower()}\b", cited_text)]
            if names:
                suspects += [w for w in unsupported_terms(text, sources, question)
                             if not _generic(w) and w not in suspects]
            names = [label]
        if not suspects:
            continue
        # The few source sentences closest to the claim, not the whole
        # article. Handed 16,000 characters, the 8B judge had to find the one
        # sentence that mattered and often failed: it ruled "individuals"
        # unsupported when the article says "anyone who's registered" two
        # lines from the quote the reader pasted, and withheld the answer
        # three times running (2026-10-13).
        excerpt = _excerpt(text, article, sources, url, suspects)
        # Synonyms of what the excerpt says are not inventions. Excused here,
        # by the list, so the model is only ever asked about words with no
        # plain-English match in the source. See _PARAPHRASES.
        # Every word, not just content words: synonyms are often short
        # (rose, fell, help) and the content-word pattern skips those.
        # Read over the excerpt AND every article sentence on the same
        # subject (two content words shared with the claim). The excerpt is
        # capped, so the sentence holding the synonym could rank fifth and be
        # left out: "the difficulty in distinguishing flu from COVID-19" kept
        # missing "symptoms alone cannot tell them apart" (2026-10-13).
        # The cited piece's headline counts as what it says: given to the
        # judge by name, and read here for synonyms and phrases. It sits
        # glued to the top of a chunk, so it rarely ranks among the closest
        # sentences, and a draft rewording it ("transition", "efficient" for
        # "From counting HIV deaths daily to making every health shilling
        # count") was held twice and the reader got a quote (2026-11-19).
        headline = (retrieve.title_for(url) or "") if url else ""
        nearby = " ".join(_related_sentences(text, article)) + " " + headline
        excerpt_stems = {_stem(w) for w in
                         _words.tokens(excerpt + " " + nearby)}
        suspects = [w for w in suspects if not (_paraphrased(w, excerpt_stems)
                                                or _phrased(w, excerpt + " " + nearby)
                                                or _arc_word(w, headline)
                                                or _word_form(w, article + " " + headline)
                                                or (_SPOKE.match(w.lower())
                                                    and _quoted(names, " ".join(sources.values())))
                                                or (_COMPOSITE_WORDS.match(w.lower())
                                                    and _starred(names, " ".join(sources.values()))))]
        if not suspects:
            continue
        user = ((f"HEADLINE OF THE CITED ARTICLE: {headline}\n\n" if headline else "")
                + f"ARTICLE EXCERPT (the sentences closest to the claim):\n{excerpt}\n\n"
                f"READER'S QUESTION: {question}\n\n"
                f"SENTENCE: {text}\n\n"
                f"WORDS IN THE SENTENCE NOT FOUND IN THE CITED ARTICLE: "
                f"{', '.join(suspects)}")
        reply = llm.classify_json(system, user, _SCHEMA, MAX_TOKENS)
        if reply.error:
            log.warning("grounding check unavailable, failing closed: %s",
                        reply.error)
            return ["grounding could not be verified (check unavailable)"]
        try:
            verdict = json.loads(reply.text)
        except ValueError as exc:
            log.warning("unparseable grounding verdict, failing closed: %s", exc)
            return ["grounding could not be verified (unparseable verdict)"]
        if verdict.get("verdict") != "unsupported":
            continue
        named = str(verdict.get("unsupported_words", "")).lower()
        hit = [w for w in suspects if w in named]
        if hit:
            log.info("grounding: unsupported %s about %s", hit, names[:2])
            problems.append(f"says something about {names[0]} the article "
                            f"does not: " + ", ".join(hit))
    return problems


__all__ = ["check"]
