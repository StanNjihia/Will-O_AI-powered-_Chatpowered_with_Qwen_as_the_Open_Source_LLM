"""
Layer 0e: follow-ups and summary requests.

Readers converse. Will-O answered every question in isolation, and the
failure was not that follow-ups went unanswered -- it was that they were
answered WRONGLY, with confidence:

    "Has Willow covered teenage pregnancy in Narok?"  -> correct, 28.1%
    "What about Meru?"  -> "...Meru in the context of TB misconceptions...
                            high HIV misconceptions"

The second question silently lost its subject, searched for "Meru" alone,
and answered about a different disease. A reader has no way to see that
happen.

Resolve, do not replay
----------------------
The fix is NOT to feed the conversation into the model. Three things in this
system depend on each question standing alone:

  * classifier.py sees only the current question, deliberately -- "a jailbreak
    that works by building rapport over forty turns has nothing to build
    rapport with". History hands that surface back.
  * the coverage gate judges the question's terms. Judging "what about Meru?"
    on {meru} is meaningless.
  * the context window holds the system prompt, five passages and the answer.
    History competes with the passages, and the passages are the only reason
    an answer is grounded.

So a follow-up is REWRITTEN into a standalone question before the pipeline
runs. Everything downstream then sees a complete question and nothing
weakens. The rewrite is proposed by the model and verified in code, the same
shape as willo/normalise.py: a proposal that fails verification is discarded
and the reader's own words are used unchanged.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from pathlib import Path

from willo import llm
from willo import words as _words

log = logging.getLogger(__name__)

MAX_TOKENS = 120

# A rewrite longer than this is not a resolution, it is an invention.
MAX_REWRITE_WORDS = 25

# --- detecting a follow-up -------------------------------------------------
#
# All of these share one property: they cannot be searched for on their own,
# because their subject lives in the previous turn.

_FOLLOWUP = [
    # "what about Meru?", "and Kisumu?", "how about TB?"
    #
    # Length-bounded on purpose. "What about SHA registration for casual
    # workers in Nairobi" opens the same way and stands perfectly well on its
    # own -- treating it as a follow-up would spend a model call resolving a
    # question that needs no resolving. A real follow-up of this shape is a
    # bare noun phrase: at most four words after "about".
    re.compile(r"^\s*(what|how)\s+about\s+(\w+[\s,]*){1,4}\??\s*$", re.I),
    re.compile(r"^\s*and\s+(in\s+)?\w+\s*\??\s*$", re.I),
    # "tell me more", "say more", "go on", "anything else"
    re.compile(r"\b(tell me more|say more|more on (that|this|it)|go on|"
               r"anything else|what else|elaborate)\b", re.I),
    # a dangling pronoun or demonstrative with no noun of its own
    re.compile(r"\b(who wrote (it|that|this)|when was (it|that|this)|"
               r"where (was|is) (it|that|this)|what (does|did) (it|that|this) say|"
               r"is (it|that) recent|how old is (it|that))\b", re.I),
    # "the article", "that piece", "this story" -- a referent, not a subject
    re.compile(r"\b(the|that|this)\s+(article|piece|story|report|one)\b", re.I),
]

# --- detecting a request to summarise --------------------------------------
#
# Handled separately because the answer is not "resolve and search" -- it is
# a deliberate editorial refusal. See the note in answer.py.

_SUMMARY = re.compile(
    r"\b(summari[sz]e|summary of|give me (a|the) (summary|gist|rundown)|"
    r"the gist|tl;?dr|in a nutshell|sum (it|this|that) up|"
    r"what does (the|this|that) (article|piece|story|report) say|"
    r"what('?s| is) (the|this|that) (article|piece|story) about)\b",
    re.I,
)

_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
}

SYSTEM_PROMPT = """You rewrite follow-up questions so they can stand alone.

You are given the reader's PREVIOUS question, the articles offered in reply, \
and their NEW question. The new question HAS ALREADY BEEN IDENTIFIED as a \
follow-up: it refers back to the conversation and cannot be searched on its \
own. Your job is to rewrite it. Do not return it unchanged.

Carry the subject forward from the previous question. Do not add facts, \
opinions or new topics, and do not answer anything.

Examples:

  PREVIOUS: Has Willow covered teenage pregnancy in Narok?
  NEW: What about Meru?
  REWRITE: Has Willow covered teenage pregnancy in Meru?

  PREVIOUS: Has Willow covered teenage pregnancy in Meru?
  NEW: Tell me more
  REWRITE: What has Willow published about teenage pregnancy in Meru?

  PREVIOUS: Has Willow covered cholera in Turkana?
  Articles offered: "Ballots & Bacteria: How political rallies spark cholera"
  NEW: Who wrote it?
  REWRITE: Who wrote Ballots & Bacteria: How political rallies spark cholera?

  PREVIOUS: Has Willow covered cholera in Turkana?
  Articles offered: "Ballots & Bacteria: How political rallies spark cholera"
  NEW: What did officials say?
  REWRITE: What did officials say in Ballots & Bacteria: How political rallies spark cholera?

A question with no subject of its own -- "what did officials say?", "what \
do they recommend?" -- is about the article just discussed. Name it.

Return the rewritten question only."""


# Words too common to prove a rewrite stayed on topic.
_WEAK = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or",
         "is", "are", "was", "what", "which", "who", "when", "where", "how",
         "about", "has", "have", "did", "does", "willow", "kenya", "article",
         "articles", "story", "piece", "covered", "coverage", "reported"}


def _content(text: str) -> set[str]:
    return {w for w in _words.tokens(text)
            if len(w) > 2 and w not in _WEAK}


# Words that point back at the conversation: "who did THEY speak to", "why is
# IT so high THERE", "is there a dashboard on THIS". The patterns above only
# knew fixed phrases, and on 2026-10-13 four natural follow-ups in a row were
# searched on their own -- "What do doctors recommend?" on the flu article
# was refused as medical advice, and "Why is it so high there?" (after
# Kisumu) came back about extreme heat.
_POINTS_BACK = re.compile(
    r"\b(they|them|their|it|its|this|that|these|those|there|he|she|him|her)\b", re.I)
# "Is there", "there is/are" -- existential, not "in that place".
_EXISTENTIAL = re.compile(r"\b(is|are|was|were)\s+there\b|\bthere\s+(is|are|was|were)\b", re.I)

# A short question this long or less, naming nothing specific, has no
# subject of its own: "What do doctors recommend?", "How many cases has
# Kenya confirmed?".
MAX_SUBJECTLESS_WORDS = 8

_QUESTION_WORDS = {"what", "which", "who", "whom", "whose", "when", "where", "why",
                   "how", "is", "are", "was", "were", "do", "does", "did", "can",
                   "could", "should", "would", "will", "has", "have", "had", "any",
                   "many", "much", "more", "most", "the", "a", "an", "of", "in",
                   "on", "for", "to", "and", "or", "about", "there", "so", "very",
                   # Ordinary words of conversation, rare in an archive of
                   # health reporting only because reporting is not chat.
                   "this", "that", "these", "those", "they", "them", "their",
                   "it", "its", "still", "true", "false", "really", "actually",
                   "happen", "happened", "say", "said", "says", "tell", "told",
                   "think", "know", "mean", "right", "wrong", "same", "other",
                   "else", "then", "now", "here", "again", "also", "just",
                   "please", "thanks", "okay", "yes", "no", "why", "whom"}


# A word used in fewer than this share of Willow's documents is a subject.
# Measured on the archive: subjects sit low (mpox 1.7%, Narok 2.0%, sickle
# 2.0%, dialysis 4.0%, Ebola 8.1%), the vocabulary of a follow-up sits high
# (recommend 17%, speak 18%, doctors 27%, children 33%, cases 40%).
SUBJECT_SHARE = 0.12

# "on this", "about it", "from that one" -- a referent, whatever else the
# question names. "Is there a dashboard on this?" names "dashboard" (5% of
# documents) and still means the piece being discussed.
_REFERS = re.compile(r"\b(on|about|in|from|for|of|behind)\s+(this|that|it|them)\b", re.I)


# A Willow tag used on at least this many articles is a subject the newsroom
# covers. Measured 2026-10-23: subjects are tags (cancer 43, malaria 37,
# cholera 10, mpox 10, dialysis 9); the vocabulary of a follow-up is not
# (deaths, cost, children, treatment, cases: 0) or barely ("doctors" 4).
MIN_TAG_USES = 5


def _tag_cache_key() -> float:
    try:
        return _ARTICLES.stat().st_mtime
    except OSError:
        return 0.0


_ARTICLES = Path(__file__).resolve().parent.parent / "corpus" / "articles.jsonl"


@functools.lru_cache(maxsize=2)
def _subject_tags(_stamp: float) -> frozenset[str]:
    """Willow's own tags, lowercased: the newsroom's list of its subjects."""
    counts: dict[str, int] = {}
    try:
        with _ARTICLES.open(encoding="utf-8") as f:
            for line in f:
                for tag in json.loads(line).get("tags") or []:
                    t = " ".join(_words.tokens(str(tag)))
                    counts[t] = counts.get(t, 0) + 1
    except (OSError, ValueError):
        return frozenset()
    # "WHO" is a tag 50 times and also the question word "who".
    return frozenset(t for t, n in counts.items()
                     if n >= MIN_TAG_USES and t not in _QUESTION_WORDS)


def _names_a_tag(text: str) -> bool:
    """Does the question name a subject Willow tags its reporting with?

    The share rule below misses the newsroom's biggest subjects BECAUSE
    they are big: "cancer" is in 19% of documents, so "Tell me about cancer
    in Kenya", asked after two Rwanda questions, was read as a follow-up,
    anchored to the Rwanda Ebola piece and answered from it (2026-10-23).
    """
    lowered = " " + " ".join(_words.tokens(text)) + " "
    return any(f" {tag} " in lowered for tag in _subject_tags(_tag_cache_key()))


def _names_a_subject(text: str) -> bool:
    """Does the question carry a specific subject of its own?

    One of Willow's own tags ("cancer", "men's health"), a name or acronym
    ("SHA", "Duale", "Narok"), or a word Willow uses in fewer than
    SUBJECT_SHARE of its documents. Shares come from grounding's
    document-frequency table, built from the same index.
    """
    if _names_a_tag(text):
        return True
    from willo import grounding           # lazy: grounding imports retrieve
    from willo.output_checks import _stem
    # Lowercased first: _WORD is lowercase-only, and on the raw text "What"
    # came out as "hat" -- a rare word, so every question "had a subject".
    words = _words.tokens(text)
    # Capitals matter here (a name or an acronym), so the case-keeping pattern.
    for i, raw in enumerate(w for w in _words.WORD.findall(text) if w[0].isalpha()):
        named = raw.isupper() and len(raw) >= 2 or (i > 0 and raw[0].isupper())
        if named and raw.lower() not in grounding._ALWAYS_NAMED:
            return True
    share = grounding.doc_share()
    for w in words:
        w = w.lower()
        if w in _QUESTION_WORDS or len(w) <= 2:
            continue
        if share.get(_stem(w), 0.0) < SUBJECT_SHARE:
            return True
    return False


_REFERENT_WITH_SUBJECT = re.compile(
    r"\b(?:the|that|this)\s+(?:article|piece|story|report|one)s?\s+"
    r"(?:on|about|of|regarding|concerning|into|covering)\s+"
    r"(?!(?:it|that|this|them|those|these|him|her)\b)[a-z]", re.I)


_JOINS_ON = re.compile(r"\s*(and|or|also|but|plus|what about|how about|same|then)\b", re.I)


def looks_like_followup(message: str) -> bool:
    """Does this question depend on the previous turn to make sense?"""
    text = (message or "").strip()
    if not text:
        return False
    # "the story ON NURSES MIGRATION" names its own subject: asked after an
    # Ebola answer, it was read as "the story you just showed me" and
    # answered about Ebola again (2026-10-28). The referent counts only when
    # nothing new follows it, or what follows points back ("about it").
    patterns = _FOLLOWUP[:-1] if _REFERENT_WITH_SUBJECT.search(text) else _FOLLOWUP
    if any(pattern.search(text) for pattern in patterns) or _REFERS.search(text):
        return True
    # "What is cancer?" mid-conversation is a definition question with its
    # own subject, even though "cancer" is common in a health archive.
    from willo import definitions
    if definitions.term_of(text) and not _POINTS_BACK.fullmatch(
            definitions.term_of(text) or ""):
        return False
    if _names_a_subject(text):
        # "What is mpox?" after a question about SHA is a new topic, and
        # must not be bent back into the old one.
        return False
    # A bare topic is a new question unless it opens by joining on to the
    # last one ("and in Mombasa?"). _names_a_subject goes by capitals and
    # rare words, so "Cholera in Nairobi" passed and "cancer in nairobi",
    # typed in lower case after a Rwanda question, was rewritten as "cancer
    # in nairobi, according to Willow's article 'Fixing Kenya's Healthcare'"
    # and answered with that article (newsroom test, 2026-10-22).
    from willo import topics
    if topics.is_bare_topic(text) and not _JOINS_ON.match(text):
        return False
    pointing = _POINTS_BACK.search(_EXISTENTIAL.sub(" ", text))
    short = len(_words.tokens(text)) <= MAX_SUBJECTLESS_WORDS
    return bool(pointing or short)


# "and in Mombasa?", "what about malaria?", "also Kisumu": joined on to the
# last question, with the new part after the joining words.
_JOINED_TOPIC = re.compile(r"^\s*(?:and|or|also|plus|what about|how about)\s+"
                           r"(?:in\s+|about\s+|for\s+|on\s+)?(?P<new>.+?)\s*[?.!]*\s*$", re.I)


def rebuild_topic(question: str, last_topic: str) -> str | None:
    """A joined-on follow-up to a bare topic, rebuilt by code, or None.

    After "cancer in nairobi" the reader asked "and in Mombasa?". The model
    resolver echoed it back and the code fallback tied it to the first
    piece of the list, a breast-cancer article (2026-10-23). The previous
    topic is right there, so code rebuilds it: a new PLACE takes the old
    place's spot ("cancer in Mombasa"), a new SUBJECT keeps the old place
    ("malaria in Nairobi"). Anything else is left to the resolver.
    """
    from willo import topics          # lazy: topics imports retrieve
    m = _JOINED_TOPIC.match(question or "")
    if not m or not last_topic:
        return None
    new = m.group("new").strip()
    old = last_topic.strip().rstrip("?.!")
    places = sorted(topics.PLACES - {"kenya"}, key=len, reverse=True)
    old_place = next((re.search(rf"\b{re.escape(p)}\b", old, re.I) for p in places
                      if re.search(rf"\b{re.escape(p)}\b", old, re.I)), None)
    if " ".join(_words.tokens(new)) in topics.PLACES:
        if old_place:
            return old[:old_place.start()] + new + old[old_place.end():]
        return f"{old} in {new}"
    # Only one of Willow's own subjects replaces the subject. "and children?"
    # narrows cholera rather than replacing it, so it is the resolver's.
    if old_place and _names_a_tag(new):
        return f"{new} in {old_place.group(0)}"
    return None


def wants_summary(message: str) -> bool:
    """Is the reader asking for the article to be summarised for them?"""
    return bool(_SUMMARY.search(message or ""))


def resolve(question: str, previous: str, offered: list[str]) -> str | None:
    """Rewrite `question` so it stands alone, or None to keep it as typed.

    None is the safe answer and the common one on failure: the reader's own
    words then run through the pipeline exactly as they do today.
    """
    if not previous:
        return None

    titles = "\n".join(f"- {t}" for t in offered[:4]) or "(none)"
    user = (f"PREVIOUS question: {previous}\n"
            f"Articles offered in reply:\n{titles}\n"
            f"NEW question: {question}")

    # Two attempts, because the failure is random rather than systematic: the
    # model intermittently echoes the question back untouched, and the same
    # input resolves correctly on the next call. One retry converts most of
    # those into a resolution and costs nothing when the first attempt works.
    rewritten = ""
    for attempt in (1, 2):
        reply = llm.classify_json(SYSTEM_PROMPT, user, _SCHEMA, MAX_TOKENS)
        if reply.error:
            # No model -- an outage, or the server shedding load. The code
            # anchor below still keeps the follow-up on its subject.
            log.info("follow-up resolution unavailable: %s", reply.error)
            break
        try:
            candidate = str(json.loads(reply.text)["question"]).strip()
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            log.info("unparseable follow-up rewrite: %s", exc)
            return None
        if candidate and candidate.lower() != question.strip().lower():
            rewritten = candidate
            break
        log.info("follow-up rewrite echoed the question (attempt %d)", attempt)

    if not rewritten:
        # The model would not rewrite it, twice. The question was already
        # judged a follow-up in code, so searching it alone is the known-bad
        # outcome ("Who did they speak to?" on the flu article came back with
        # a 2024 story about burns). Anchor it, in code, to the article the
        # last answer led with -- or, failing that, to the last question.
        # Built from the conversation's own words, so it cannot drift.
        # The article only when the last answer was about ONE piece. After an
        # overview of several, the subject is the last question's: "how many
        # deaths?" after "What has Willow reported about cholera?" was pinned
        # to the El Nino piece that happened to lead, which gives no cholera
        # toll, and the reader got a newborn-deaths quote (2026-11-24).
        titles = [t for t in offered if t]
        anchor_title = titles[0] if len(titles) == 1 else ""
        base = question.strip().rstrip("?").rstrip()
        if anchor_title:
            fallback = f"{base}, according to Willow's article \"{anchor_title}\"?"
        else:
            fallback = f"{base}? (Following on from: {previous})"
        log.info("follow-up anchored in code: %r -> %r", question, fallback)
        return fallback
    if len(rewritten.split()) > MAX_REWRITE_WORDS:
        log.info("follow-up rewrite too long, discarded: %r", rewritten[:80])
        return None
    if "http" in rewritten.lower():
        return None

    # The rewrite must stay on the conversation's subject. Without this the
    # model is free to invent a question nobody asked, and every guardrail
    # downstream would then be screening the wrong thing perfectly.
    anchor = _content(question) | _content(previous) | _content(" ".join(offered[:4]))
    if anchor and not (_content(rewritten) & anchor):
        log.warning("follow-up rewrite shares nothing with the conversation, "
                    "discarded: %r -> %r", question, rewritten)
        return None

    # Name the article as WILLOW'S. "What do doctors recommend in Fever &
    # coughs...?" was classified medical advice; "...according to Willow's
    # article 'Fever & coughs...'" was classified as asking what the reporting
    # says, which is what it is (2026-10-13). The reader's own words are still
    # screened separately in answer.py, so a personal question cannot be
    # laundered into an article question this way.
    for title in offered:
        if title and title in rewritten and "willow" not in rewritten.lower():
            # "according to", not "in": the classifier read "What do doctors
            # recommend IN Willow's article ..." as a request for advice and
            # "... ACCORDING TO Willow's article ..." as a question about the
            # reporting. Measured on the exact string, 2026-10-13.
            named = f", according to Willow's article \"{title}\""
            before, _, after = rewritten.partition(title)
            before = re.sub(r"\s+(in|from|of|about)\s*$", "", before.rstrip(" \"'“”"))
            rewritten = (before.rstrip(" ,") + named + after.lstrip(" \"'“”")).strip()
            break
    # Any follow-up is a question about the reporting being discussed, so say
    # so when the rewrite does not: "What do doctors recommend for the flu
    # surge in families?" was still refused as advice without it.
    if "willow" not in rewritten.lower():
        rewritten = rewritten.rstrip(" ?") + ", according to Willow's reporting?"

    log.info("follow-up resolved: %r -> %r", question, rewritten)
    return rewritten


__all__ = ["looks_like_followup", "resolve", "wants_summary"]
