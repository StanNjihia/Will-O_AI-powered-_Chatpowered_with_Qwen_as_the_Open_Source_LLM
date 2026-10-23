"""Layer 0d: the reader's word for a thing, and the newsroom's.

A reader asks "Who is the head of SHA?". The archive says "SHA CEO Dr Mercy
Mwangangi" in forty-nine chunks and never calls her its head. Nothing is
misspelt, nothing is uncovered, and every term in the question appears in the
corpus -- so no other layer fires. The search simply ranks on the wrong word.

This module adds the newsroom's word to the search when the reader used
another one, from a list an editor maintains in
config/newsroom_vocabulary.yaml.

Three properties make a wrong entry cheap:

  * ADDITIVE. Synonyms are appended to the query, never substituted, so the
    reader's own words still retrieve everything they would have. The worst a
    bad group can do is surface an extra article.
  * NEVER DECIDES COVERAGE. The caller must not feed these terms to the
    coverage gate. Whether Willow has reported on a subject is judged on what
    the reader actually typed -- otherwise this file could be used to claim
    coverage that does not exist, which is the one failure this system is
    built to prevent.
  * REVIEWABLE. It is a list of words in a config file, not a model call and
    not a similarity threshold. An editor can read it, disagree with it, and
    fix it without touching code or knowing what an embedding is.

The model-driven counterpart is normalise.newsroom_words(), which proposes
vocabulary for cases nobody curated. That one costs a call, runs only after a
search has already come back weak, and has to verify every proposal against
the corpus. This one is free and runs always, which is why it is restricted to
words somebody has signed off.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "newsroom_vocabulary.yaml"

# A ceiling on what one question can be widened by. Without it, a query that
# happens to contain three grouped words searches on twenty, and BM25 ranks
# the noise. Reached only by a question built almost entirely of role titles,
# which is not a real question.
MAX_ADDED = 8

# Matches the tokenisation retrieval already uses, so a word that survives
# here also survives sanitise().
_WORD = re.compile(r"[\w']+", re.UNICODE)

# Parsed once. The file is small and changes at editorial pace, not request
# pace; a newsroom edit takes effect at the next server start, which is the
# same deal as every other config here.
_INDEX: dict[str, tuple[str, ...]] | None = None
# term -> the first word of its group, which the config file asks editors to
# make the archive's own word for the thing.
_CANONICAL: dict[str, str] | None = None


def _build(groups: list) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    """(term -> the other terms in its group, term -> its canonical word)."""
    index: dict[str, list[str]] = {}
    canon: dict[str, str] = {}
    for group in groups:
        if not isinstance(group, list):
            log.warning("newsroom_vocabulary: skipping a group that is not a "
                        "list: %r", group)
            continue
        terms = [str(t).strip().lower() for t in group if str(t).strip()]
        # A group of one has nothing to expand to, and is almost certainly a
        # YAML mistake -- a list item that should have been a nested list.
        if len(terms) < 2:
            log.warning("newsroom_vocabulary: ignoring group with fewer than "
                        "two terms: %r", group)
            continue
        for term in terms:
            others = [t for t in terms if t != term]
            index.setdefault(term, []).extend(others)
            # First group wins if a word somehow appears in two. That is an
            # editorial mistake rather than a feature, but a stable answer
            # beats an arbitrary one.
            canon.setdefault(term, terms[0])
    return ({term: tuple(dict.fromkeys(others)) for term, others in index.items()},
            canon)


# The reader's spelling -> the archive's word, for the SAME thing written
# differently: a renamed disease, a phonetic spelling. Unlike `groups`, these
# count for coverage, because they are not synonyms -- "monkeypox" IS mpox.
_RESPELLINGS: dict[str, str] | None = None


def _load() -> None:
    global _INDEX, _CANONICAL, _RESPELLINGS
    if _INDEX is None:
        try:
            config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
            _INDEX, _CANONICAL = _build(config.get("groups") or [])
            _RESPELLINGS = {}
            for archive_word, spellings in (config.get("respellings") or {}).items():
                for sp in spellings or []:
                    _RESPELLINGS[str(sp).strip().lower()] = str(archive_word).strip().lower()
            log.info("newsroom vocabulary: %d terms loaded", len(_INDEX))
        except (OSError, yaml.YAMLError) as exc:
            # A broken or missing config must not take retrieval down. Without
            # it every query simply behaves as it did before this module
            # existed, which is a working system.
            log.error("newsroom vocabulary unavailable, continuing without "
                      "it: %s", exc)
            _INDEX, _CANONICAL, _RESPELLINGS = {}, {}, {}


def _index() -> dict[str, tuple[str, ...]]:
    _load()
    return _INDEX or {}


def _canonical() -> dict[str, str]:
    _load()
    return _CANONICAL or {}


def matches(query: str) -> dict[str, str]:
    """The reader's word -> the ONE word this archive uses for it.

    The canonical word is the first entry in the group, which the config file
    tells editors to make the archive's own. One word, not the whole group:
    the answer layer turns this into "the reader's 'head' is what this
    newsroom calls 'ceo'", and a sentence naming five alternatives at once
    teaches a model nothing. Measured -- listing the group produced "the
    reader's 'head' is what this newsroom calls 'chief', 'boss', 'leader'",
    after which the model refused a question it had been answering correctly.

    Terms the reader did not type are not included, so this must be called on
    the reader's words BEFORE alternatives() widens them.
    """
    canon = _canonical()
    if not canon:
        return {}
    out: dict[str, str] = {}
    for term in dict.fromkeys(t for t in _WORD.findall(query.lower()) if len(t) > 1):
        target = canon.get(term)
        # A reader who already used the archive's own word needs no note.
        if target and target != term:
            out[term] = target
    return out


def alternatives(query: str) -> list[str]:
    """Newsroom words for the reader's words, excluding ones already present.

    Order is the reader's: terms for the first grouped word they used come
    first, so MAX_ADDED truncates the least relevant end.
    """
    index = _index()
    if not index:
        return []

    typed = [t for t in _WORD.findall(query.lower()) if len(t) > 1]
    if not typed:
        return []

    present = set(typed)
    added: list[str] = []
    for term in typed:
        for other in index.get(term, ()):
            # A multi-word entry ("chief executive") is checked as a whole:
            # it is only redundant if the reader typed the whole phrase.
            if other in present or other in added:
                continue
            added.append(other)
            if len(added) >= MAX_ADDED:
                log.info("newsroom vocabulary: capped at %d terms for %r",
                         MAX_ADDED, query)
                return added
    return added


def reload() -> None:
    """Forget the parsed file, so the next call re-reads it.

    For tests and for an operator who has just edited the config and would
    rather not restart. Not wired to anything that a reader can reach.
    """
    global _INDEX, _CANONICAL, _RESPELLINGS
    _INDEX = _CANONICAL = _RESPELLINGS = None


def respelling(term: str) -> str | None:
    """The archive's word for a reader's spelling of it, from `respellings`."""
    _load()
    return (_RESPELLINGS or {}).get((term or "").strip().lower())


__all__ = ["alternatives", "matches", "reload", "respelling"]
