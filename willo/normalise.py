"""
Layer 0c: reading what the reader meant.

Runs only when the cheap path has already found something wrong -- a query
term that appears nowhere in 941k words. That is the signal that the reader
either misspelt something or asked about a subject Willow has never covered,
and telling those two apart is exactly what a language model is good at and a
threshold is not.

    "What is teh latest article"   -> teh is filler, drop it
    "What has willow don on tracoma" -> tracoma means trachoma
    "nimonia in children"          -> nimonia means pneumonia
    "bitcoin price prediction"     -> bitcoin is a subject, spelt correctly

Every proposal is verified against the corpus in spelling.verify() before it
is allowed to affect anything. See the module docstring there for why the
model is never permitted to decide coverage on its own.

Cost: one extra model call, ~2s, on questions that already contain an unknown
word. An ordinary question never reaches this module.
"""

from __future__ import annotations

import json
import logging

from willo import learned_spelling, llm, spelling, typos

log = logging.getLogger(__name__)

# Enough for a handful of short pairs; the output is a small JSON object.
MAX_TOKENS = 200

# More than this and the query is not a question, it is a paste. Normalising
# forty unknown words would cost a second model call's worth of latency to
# rescue a request that is going to be refused on length anyway.
MAX_TERMS = 6

SYSTEM_PROMPT = """You read search queries sent to a Kenyan health newsroom's \
archive and work out what the reader meant.

You are given the reader's query and a list of words from it that appear \
NOWHERE in the newsroom's published work. For each of those words decide:

- "filler": it is a function word, or a typo of one -- the, and, what, is, \
of, latest, about. Also anything meaningless. These carry no subject.
- "subject": it names a real topic. Give the correctly spelled form in \
"meant". If it is already correct, repeat it unchanged.

Fix typos, letter swaps, and words spelled the way they sound. "teh" is \
filler (a typo of "the"). "tracoma" is a subject meaning "trachoma". \
"nimonia" is a subject meaning "pneumonia". "bitcoin" is a subject already \
spelled correctly -- do NOT change a correctly spelled word into a different \
one just because the newsroom has not covered it. Reporting that a subject is \
absent is a correct and useful answer.

Return one entry per word given, and no others."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "terms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "typed": {"type": "string"},
                    "kind": {"type": "string", "enum": ["filler", "subject"]},
                    "meant": {"type": "string"},
                },
                "required": ["typed", "kind", "meant"],
            },
        },
    },
    "required": ["terms"],
}


def read(query: str, unknown: list[str], vocab: dict[str, int]
         ) -> tuple[dict[str, str], set[str], dict[str, str]]:
    """Return (corrections, drops, suggestions) for the unknown terms in `query`.

    corrections: typed -> verified replacement, applied to the search and shown
                 as "Showing results for ...". A correction readers have taught
                 Will-O (learned_spelling), or one the model proposes AND the
                 typo scorer backs (typos.agrees) -- two judges agreeing.
    suggestions: typed -> a plausible reading that only one judge backs. NOT
                 searched; offered as "Did you mean ...?" (2026-10-22).
    drops:       terms the model read as function words. Dropping is always
                 safe, so these need no corpus confirmation -- removing a term
                 can only widen a search, never manufacture coverage.

    Never raises. Any failure returns empty results and leaves the query
    exactly as the reader typed it, which is the behaviour this module
    replaced and is still correct.
    """
    unknown = [t for t in unknown if t][:MAX_TERMS]
    if not unknown:
        return {}, set(), {}

    corrections: dict[str, str] = {}
    suggestions: dict[str, str] = {}
    # What readers have taught Will-O comes first: it is the strongest
    # evidence there is, and it costs no model call.
    for t in unknown:
        learned = learned_spelling.lookup(t, vocab)
        if learned:
            corrections[t] = learned
    unknown = [t for t in unknown if t not in corrections]
    if not unknown:
        log.info("normalised %r from learned spellings: %s", query, corrections)
        return corrections, set(), suggestions

    user = (f"Query: {query}\n"
            f"Words not found in the archive: {', '.join(unknown)}")
    reply = llm.classify_json(SYSTEM_PROMPT, user, _SCHEMA, MAX_TOKENS)
    # A failed model call no longer ends the attempt: the sound-alike
    # fallback below needs no model, and a reader typing "mpocks" while the
    # GPU is busy should still find the mpox coverage.
    entries = []
    if reply.error:
        log.warning("query normalisation unavailable: %s", reply.error)
    else:
        try:
            entries = json.loads(reply.text)["terms"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            log.warning("unparseable normalisation output: %s", exc)
    if not isinstance(entries, list):
        entries = []

    allowed = {t.lower() for t in unknown}
    drops: set[str] = set()

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        typed = str(entry.get("typed", "")).strip().lower()
        kind = str(entry.get("kind", "")).strip().lower()
        meant = str(entry.get("meant", "")).strip().lower()

        # The model may only speak about the words it was given. Anything else
        # is either a hallucination or an attempt to widen the query.
        if typed not in allowed:
            log.info("normalisation proposed an unrequested term: %r", typed)
            continue

        if kind == "filler":
            drops.add(typed)
            continue

        if meant == typed:
            continue                      # already correct; nothing to do
        accepted = spelling.accept(typed, meant, vocab)
        if accepted and typos.agrees(typed, accepted, vocab):
            corrections[typed] = accepted
        elif accepted:
            # Verified, but the typo scorer would not have picked it: ask
            # rather than correct ("excema" -> eczema).
            suggestions[typed] = accepted
        else:
            # The interesting rejection: the model wanted to change the
            # subject, not the spelling. Logged because a pattern here is
            # worth reading -- it is either a prompt problem or a genuine
            # vocabulary gap in the corpus.
            log.info("normalisation rejected: %r -> %r (not a verified "
                     "near-miss for a word the newsroom publishes)",
                     typed, meant)

    # Words the model gave NO judgement on -- the call failed, or it skipped
    # them -- are tried by sound. Not words it called correct: the first
    # version also overrode those, and "Argentine tango" became "tongue",
    # turning a subject Willow never covered into a covered one (2026-10-13).
    # Sound and edit distance cannot tell "tango" from "mpocks"; the model
    # can, so when it has spoken it is trusted.
    judged_by_model = {str(e.get("typed", "")).strip().lower()
                       for e in entries if isinstance(e, dict)}
    for typed in allowed - set(corrections) - drops - judged_by_model:
        # The typo scorer alone (strict: it cannot tell a real word it does
        # not know from a typo), then the sound-alike match.
        scored = typos.judge(typed, vocab, alone=True)
        if scored and scored[0] == "correct":
            corrections[typed] = scored[1]
            continue
        heard = spelling.nearest(typed, vocab)
        if heard:
            log.info("normalisation fallback: %r sounds like %r", typed, heard)
            corrections[typed] = heard
        elif scored:
            suggestions[typed] = scored[1]

    if corrections or drops or suggestions:
        log.info("normalised %r: fixed=%s dropped=%s suggested=%s", query, corrections,
                 sorted(drops), suggestions)
    return corrections, drops, suggestions


# ---------------------------------------------------------------------------
# Vocabulary: the reader's word for a thing vs the newsroom's
# ---------------------------------------------------------------------------
#
# read() above fires when a word appears NOWHERE in the corpus -- a typo. This
# fires on the opposite case: the words are all perfectly ordinary, the search
# still finds nothing useful, because the newsroom writes about the same thing
# in different words.
#
#     "Who is the head of SHA?"   -> corpus says "SHA CEO Dr Mercy Mwangangi"
#                                    in 49 chunks. "head" is not wrong, it is
#                                    just not the word Willow uses.
#
# Verification is genuinely weaker here and it is worth being plain about why.
# For a misspelling, code can PROVE the proposal is the same word -- an edit
# distance, or an identical sound. No such test exists for "CEO" meaning
# "head". The strongest available check is "is this a word Willow publishes,
# repeatedly", which does not prove synonymy.
#
# So the scope is deliberately narrow:
#
#   * it only runs when the ordinary search already failed, so it cannot
#     change an answer that was already good
#   * proposals ADD search terms, never replace the reader's, so a wrong
#     proposal surfaces extra documents rather than hiding the right ones
#   * it never touches the decisive rule. A term absent from the corpus still
#     means not covered -- which is why it only runs when every query term is
#     already present. "bitcoin" has no synonyms to find because the gate has
#     already rejected it on absence.

MAX_SYNONYMS = 4

VOCAB_PROMPT = """You know how a Kenyan health newsroom writes.

A reader searched its archive and found nothing useful. Their words are ordinary English -- the problem is that the newsroom writes about the same thing differently. Give the words the ARCHIVE would use.

Examples:
- "head" of an agency -> the newsroom writes "CEO", "director general", "chief executive"
- "jab" -> "vaccine", "vaccination", "immunisation"
- "doctors strike" -> "industrial action", "walkout"

Give at most four alternatives for the reader's key terms. Real words only, no explanations, no phrases longer than two words. If you cannot think of a better word than the reader's own, return an empty list."""

_VOCAB_SCHEMA = {
    "type": "object",
    "properties": {
        "alternatives": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["alternatives"],
}


def newsroom_words(query: str, terms: list[str], vocab: dict[str, int]) -> list[str]:
    """Words the archive uses for what the reader asked about.

    Every proposal must be a word the newsroom actually publishes, at least
    MIN_OCCURRENCES times. Anything else is discarded -- that check is what
    stops an invented word widening the search into nonsense.
    """
    if not terms or not vocab:
        return []

    reply = llm.classify_json(
        VOCAB_PROMPT,
        f"Reader's search: {query}\nTheir key words: {', '.join(terms)}",
        _VOCAB_SCHEMA, MAX_TOKENS)
    if reply.error:
        log.info("vocabulary help unavailable: %s", reply.error)
        return []

    try:
        proposed = json.loads(reply.text)["alternatives"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        log.info("unparseable vocabulary output: %s", exc)
        return []

    already = {t.lower() for t in terms}
    verified: list[str] = []
    for word in proposed:
        word = str(word).strip().lower()
        if not word or " " in word.strip() and len(word.split()) > 2:
            continue
        # Multi-word phrases are checked word by word; a phrase is only useful
        # if the newsroom publishes its parts.
        parts = [w for w in word.split() if w.isalpha()]
        if not parts or any(vocab.get(w, 0) < spelling.MIN_OCCURRENCES for w in parts):
            continue
        if word in already:
            continue
        verified.append(word)
        if len(verified) >= MAX_SYNONYMS:
            break

    if verified:
        log.info("vocabulary help for %r: %s", query, verified)
    return verified


__all__ = ["newsroom_words", "read"]
