"""
Layer 1: retrieval.

Retrieval is not a ranking convenience here -- it is the guardrail that makes
"never claim anything outside the published work" mechanical. The answer layer
may only use what this module returns, so two behaviours matter more than
ranking quality:

1. Anything without a URL is never returned. Layer 3 rejects uncited links, so
   surfacing an uncitable document just produces an answer that gets withheld.
2. When nothing scores above threshold, this module says so explicitly rather
   than returning the least-bad match. A confident answer built on rank-8
   noise is the failure mode that puts invented claims under the newsroom's
   name; `Results.covered` is False and the answer layer must say "we haven't
   reported on that."

Two-stage: lexical, then semantic
---------------------------------
BM25 over SQLite FTS5 fetches candidates, with the Swahili glossary expanding
the query first. A local embedding model then reranks them by meaning, fusing
the two orderings with Reciprocal Rank Fusion.

Both stages are needed. BM25 alone cannot tell that "money that never reached
hospitals" and "disbursements lagging by two quarters" are the same story. The
embedding model alone is vaguer than BM25 on the exact vocabulary this corpus
runs on -- KHIS, SHA, DHIS2, Elgeyo-Marakwet.

Semantic reranking never touches the coverage decision. An embedding model
always returns a nearest neighbour, so cosine similarity would happily rank
something for "bitcoin price prediction"; deciding whether Willow covered a
subject stays with the term gate below, and is computed before reranking runs.

Everything here works offline with no API key. If the embedding dependency is
missing, retrieval degrades to lexical order rather than failing.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import contextvars

from willo.multilingual import english_equivalents, expand
from willo import normalise, spelling, vocabulary
from willo import words as _words
from willo.output_checks import without_titles

log = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "index" / "willo.db"

# Reciprocal Rank Fusion constant. 60 is the value from the original RRF paper
# and the de-facto default; it damps the influence of the very top ranks so one
# ranker cannot dominate on a single confident hit.
RRF_K = 60

# How much "newest first" counts in rerank() for a BROAD question, relative
# to the lexical and semantic rankers (1.0 each). Applied to broad questions
# only: swept on 2026-10-14, any weight that moved the median age of the lead
# piece also broke specific searches -- at 0.5, a search on an article's own
# headline found that article first 72.5% of the time instead of 97.5%; at
# 1.0, 25%. A reader asking for one piece must get that piece.
RECENCY_WEIGHT = float(os.environ.get("WILLO_RECENCY_WEIGHT", "1.0"))
# Willow's beat for news ABOUT the newsroom, as the CMS tags it.
NEWSROOM_BEAT = "Corporate Ward"

# BM25 column weights. Title is weighted heavily because these headlines are
# written to carry the subject ("41 deaths a day: Inside Kenya's road safety
# emergency"), and because the title is prepended to every chunk, a title hit
# is evidence about the whole document rather than one passage.
WEIGHTS = {"title": 8.0, "text": 1.0, "beats": 4.0, "counties": 6.0}

# ---------------------------------------------------------------------------
# Deciding that Willow has NOT covered something
# ---------------------------------------------------------------------------
#
# This is the most important behaviour in the module and the easiest to get
# wrong. A raw BM25 cutoff does not work: scores are unbounded and corpus-
# relative, terms are OR'd, so a single common word carries a query. Measured
# on this corpus, a score threshold let every one of these through as
# "covered":
#
#   "bitcoin price prediction"          -> 16.8 on a health-insurance article
#   "quantum computing error correction"-> 21.1 on "Goodbye Errors: Technology..."
#   "cricket world cup final"           -> 25.1 on a World Cup sleep story
#
# Each looks like a confident answer and is entirely spurious -- exactly the
# failure the grounding rule exists to prevent.
#
# The gate is therefore about TERMS, not scores, and asks two questions a
# person would ask:
#
#   1. Does the corpus contain the distinctive words at all? "bitcoin" and
#      "snowboarding" appear nowhere in 941k words, so the subject is absent
#      regardless of what else ranked.
#   2. Does the best document actually contain most of the query's content
#      words, or did it win on one of them?
#
# Both are explainable to an editor, which a tuned float is not.

# Fraction of a query's content terms the top document must contain.
MIN_TERM_COVERAGE = 0.5

# Retained only as a floor against degenerate matches; the term gate does the
# real work.
#
# (A DISTINCTIVE_DF constant used to live here, from an earlier version of the
# gate that weighed rare terms against common ones. That logic was replaced by
# the simpler and stricter "any zero-frequency term is decisive" rule below.
# The constant was left behind with a comment describing behaviour the code no
# longer had -- removed, because a stale comment is worse than no comment.)
MIN_SCORE = 1.0

# Set for one request when the reader chose "Search instead for ...": no
# spelling correction, their words exactly as typed. See answer.Session.ask.
exact: contextvars.ContextVar[bool] = contextvars.ContextVar("exact", default=False)

# Words that carry no subject. Without this, "how do I use the X dashboard"
# would be judged on "how", "do", "i" and "use".
_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is",
    "are", "was", "were", "be", "been", "do", "does", "did", "have", "has",
    "had", "i", "you", "we", "they", "it", "this", "that", "these", "those",
    "what", "which", "who", "when", "where", "how", "why", "there", "here",
    "about", "any", "some", "all", "more", "most", "can", "could", "would",
    "should", "will", "your", "my", "me", "us", "from", "with", "by", "as",
    "show", "shows", "tell", "give", "find", "use", "using", "used", "get",
    "covered", "cover", "coverage", "article", "articles", "story", "stories",
    "willow", "please", "kenya", "kenyan",
    # Filler that survives the list above and gets judged as a subject word.
    # "Do you have anything on tuberculosis in Kenya?" was judged on
    # {anything, tuberculosis}: the disease was found in the leading piece and
    # "anything" was not, which is half the terms missing and enough to mark a
    # well-covered subject as thin. These carry no subject, exactly like
    # "covered" and "article" above.
    "anything", "something", "reported", "reporting", "report", "published",
    "publish", "done", "know", "anyone", "written", "write",
    # Contractions and story-framing words, same failure (2026-10-22): "What's
    # the story behind rural diabetes?" was judged on {what's, behind, rural,
    # diabetes}, marked thin, and told the reader Willow had not covered it
    # while citing the piece headed "how 'rural diabetes' steals lives".
    "what's", "whats", "who's", "where's", "how's", "that's", "there's", "it's",
    "behind", "background", "context", "explain", "piece", "pieces", "latest",
    # Definition framing: "What does 'stockout' mean?" was judged on
    # {'stockout', mean} and told the reader Willow had not covered
    # stockouts, which it has many times (2026-10-22).
    "mean", "meaning", "define", "definition", "stand", "stands",
    # How-and-how-well framing: "How did Rwanda handle Ebola better?" was
    # judged on {rwanda, handle, ebola, better}, marked thin, and answered
    # "Willow has not covered Rwanda's handling of Ebola" above the piece
    # that does exactly that (2026-10-22).
    "handle", "handled", "handling", "better", "worse", "best", "worst",
    "manage", "managed", "managing", "deal", "dealt", "dealing", "approach",
    # How-much and how-recent framing: "Has Willow done much reporting on
    # dialysis lately?" was judged on {much, dialysis, lately} and answered
    # "I couldn't find Willow reporting on that" (2026-10-22).
    "much", "lot", "lots", "plenty", "lately", "recently", "recent", "often", "ever",
    "many", "number",
}

# FTS5 operators and quotes in reader text are syntax errors, not searches.
_FTS_RESERVED = {"and", "or", "not", "near"}


def _merged(pairs) -> dict[str, str]:
    """URL -> every retrieved text for that URL, joined, never overwritten.

    A dashboard is cited by its article's URL (config/dashboard_map.yaml), so
    one retrieval can return two documents with the same URL. A plain dict
    comprehension kept only the LAST: the dashboard's control labels replaced
    the article's prose, and every check that reads these texts -- figures,
    grounding, verbatim, the quote budget -- judged the answer against text
    with the article's numbers missing. Will-O was then refusing its own
    correct answers: "states a figure not in the sources: 96" for a figure
    the article states, which the model had been shown.
    """
    out: dict[str, str] = {}
    for url, text in pairs:
        out[url] = (out[url] + "\n\n" + text) if url in out else text
    return out


def _human_date(iso: str | None) -> str:
    """'2026-09-29' -> '29 September 2026', the form the model is shown and
    therefore the form it writes. An answer dated "September 2026" was judged
    invented while the check compared it against the ISO string."""
    if not iso:
        return ""
    try:
        from datetime import date
        d = date.fromisoformat(str(iso)[:10])
        return f"{d.day} {d.strftime('%B')} {d.year}"
    except ValueError:
        return str(iso)


# How much of each piece the model is shown. answer.build_context() and
# Results.as_seen() both read this, so the grounding check judges an answer
# against precisely what its writer could see.
CONTEXT_PASSAGE_CHARS = 1800

@dataclass
class Hit:
    """One retrieved document, with the passage that matched."""

    doc_id: str
    doc_type: str
    title: str
    url: str
    published: str | None
    beats: list[str]
    counties: list[str]
    videos: list[dict]
    video_led: bool
    score: float
    passages: list[str] = field(default_factory=list)
    chunk_kinds: list[str] = field(default_factory=list)
    # Ids of the chunks that matched, so the reranker can look up their
    # precomputed vectors instead of re-embedding text at query time.
    chunk_ids: list[int] = field(default_factory=list)
    # Populated by rerank() when semantic reranking runs.
    semantic_score: float | None = None
    lexical_rank: int | None = None

    @property
    def has_video(self) -> bool:
        return bool(self.videos)


@dataclass
class Results:
    """What retrieval found, plus whether it found anything at all."""

    query: str
    expanded_query: str
    translated_terms: dict[str, list[str]]
    hits: list[Hit]
    covered: bool
    # Why coverage was accepted or refused, in words. Lets the answer layer
    # say "we have nothing on snowboarding" instead of a generic "not yet",
    # and tells the newsroom what readers ask for that it does not publish.
    coverage_reason: str = ""
    # Reader's word -> the newsroom's words for it, from
    # config/newsroom_vocabulary.yaml, for the terms this query actually
    # matched. Carried to the answer layer because retrieving the right
    # passages is only half the job: a model handed "Health CS Aden Duale"
    # for a question about the "minister" wrote "Willow has not covered who
    # the minister of health is" and then named him in the same sentence.
    newsroom_words: dict[str, str] = field(default_factory=dict)
    # Every URL the answer layer is permitted to cite this turn. Passed
    # straight into output_checks.screen_response().
    allowed_urls: set[str] = field(default_factory=set)
    # True when the piece Will-O leads with does not clearly address what was
    # asked. See assess_subject_thin.
    subject_thin: bool = False
    # Reader's word -> corpus word, where a query term was a near-miss for a
    # word the newsroom uses. Surfaced, never applied silently: a reader who
    # is quietly redirected to a different subject has been misled.
    corrected_terms: dict[str, str] = field(default_factory=dict)
    # Reader's word -> a reading only one judge backed. NOT searched; offered
    # as "Did you mean ...?" (willo/normalise.py, 2026-10-22).
    suggested_terms: dict[str, str] = field(default_factory=dict)
    # Words the archive never uses that were left as typed. Kept for one turn
    # so learned_spelling can notice the reader correcting themselves.
    unrecognised: list[str] = field(default_factory=list)

    def as_seen(self) -> dict[str, str]:
        """URL -> exactly the text the model was shown for that piece.

        Headline included, passage cut where build_context() cuts it. This is
        the right yardstick for "did the answer say anything it was not
        given?" -- and the wrong one for verbatim copying, which is why
        sources() below exists separately and strips headlines.

        Getting this wrong cost four answers in five on the first run of the
        grounding check: it was handed sources(), with the headlines removed
        and everything past 6,000 characters truncated, so "pacific" in an
        answer about "From the Pacific to Kenya" looked invented.
        """
        # The publication date too: build_context() shows the model a
        # "published:" line, and an answer dated "September 2026" was judged
        # invented when this left it out.
        return _merged(
            (h.url, f"{h.title}. Published {_human_date(h.published)}. "
                    + " ".join(h.passages)[:CONTEXT_PASSAGE_CHARS])
            for h in self.hits)

    def sources(self) -> dict[str, str]:
        """URL -> matched text, for the verbatim and quote-budget checks.

        The article's own headline is excised: it is the piece's name, which
        Will-O must be able to say, not prose it must not reproduce. See
        output_checks.without_title. This covers the quote budget as well as
        the run detector -- naming an article should not spend a reader's
        allowance against it either.
        """
        titles = [h.title for h in self.hits]
        return _merged(
            (h.url, without_titles(" ".join(h.passages), titles))
            for h in self.hits)

    def ordered_urls(self) -> list[str]:
        """Citable URLs in RELEVANCE order -- the order retrieval ranked them.

        Not sorted. `allowed_urls` is a set and sorting it alphabetises by
        URL, which put "against-the-odds..." above the piece an answer
        actually led with and made the widget's citation list read like a
        filing cabinet. Worse, the answer layer used the first of that list as
        the referent for "summarise the article", so a follow-up resolved to
        whichever headline happened to sort first.
        """
        seen, out = set(), []
        for hit in self.hits:
            if hit.url and hit.url not in seen:
                seen.add(hit.url)
                out.append(hit.url)
        return out

    def titles(self) -> dict[str, str]:
        """URL -> the piece's published headline.

        So a client can label a link with the article's real title instead of
        reconstructing one from the URL slug. A slug has lost the punctuation
        and the casing ("hidden-pregnancies-alone-at-14" cannot be turned back
        into "Hidden pregnancies: Alone at 14"), and a reader scanning for a
        piece they half-remember is matching against what the site shows them.
        """
        # A dashboard and its article share the article's URL, and that URL is
        # the article's page -- so the article's headline names it, whichever
        # of the two ranked first. Otherwise a reader is shown "Teenage
        # Pregnancy in Kenya's 47 Counties" on a link to the written piece.
        out: dict[str, str] = {}
        for h in sorted(self.hits, key=lambda h: h.doc_type == "dashboard"):
            out.setdefault(h.url, h.title)
        return out

    def videos(self) -> list[dict]:
        """Distinct videos across the hits, so Will-O can point at the film too.

        Willow publishes on YouTube and 340 articles carry an embed, so "is
        there a video?" is a normal reader question, not an edge case.
        """
        seen, out = set(), []
        for hit in self.hits:
            for video in hit.videos:
                if video["id"] not in seen:
                    seen.add(video["id"])
                    out.append({**video, "article": hit.title, "article_url": hit.url})
        return out


def sanitise(query: str) -> str:
    """Turn reader text into a safe FTS5 MATCH expression.

    A reader's question is not a query language. An apostrophe, a quote, a
    stray `*` or the word "OR" will raise sqlite3.OperationalError, and a bare
    hyphen is parsed as NOT -- which silently *excludes* the term the reader
    most cared about. Every token is therefore quoted, and FTS5 keywords are
    dropped rather than passed through.

    Terms are OR'd. AND is wrong here: "teenage pregnancy Narok" should still
    find the strong Narok piece even if it says "adolescent" rather than
    "teenage", and BM25 already rewards documents matching more terms.
    """
    # A possessive or plural apostrophe is dropped and the word split where
    # the index's tokenizer splits it. Quoted whole, "CHP's" became the
    # phrase "chp s", which matches nothing: "How many CHP's are there in
    # Kenya?" lost its subject and searched for "many" (2026-10-23).
    tokens = [t for t in _words.index_tokens(query) if len(t) > 1]
    tokens = [t for t in tokens if t not in _FTS_RESERVED]
    if not tokens:
        return ""
    # Double any embedded quote, then wrap: FTS5 string-literal escaping.
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)


def _weights_clause() -> str:
    return ", ".join(str(WEIGHTS[c]) for c in ("title", "text", "beats", "counties"))


def title_for(url: str, db_path: Path | None = None) -> str | None:
    """The published headline for a URL, or None if the index has no such page.

    Lets the answer layer name the piece a reader is actually looking at.
    "Summarise the article" names no article; the widget already sends the
    page they are on, so the referent is sitting there unused.
    """
    if not url:
        return None
    normalised = url.split("?")[0].split("#")[0].rstrip("/").lower()
    conn = sqlite3.connect(db_path or DB_PATH)
    try:
        row = conn.execute(
            "SELECT title FROM documents "
            "WHERE lower(rtrim(url, '/')) = ? LIMIT 1",
            (normalised,),
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    return row[0] if row else None


def is_indexed(url: str, db_path: Path | None = None) -> bool:
    """Whether this exact page is in the index.

    Used to answer "do you know the article I am reading?". Exact URL lookup
    rather than a publish-date comparison: dates are a proxy and a backdated
    or edited post breaks them, where the URL is the thing retrieval actually
    keys on.
    """
    if not url:
        return False
    normalised = url.split("?")[0].split("#")[0].rstrip("/").lower()
    conn = sqlite3.connect(db_path or DB_PATH)
    try:
        row = conn.execute(
            "SELECT 1 FROM documents "
            "WHERE lower(rtrim(url, '/')) = ? LIMIT 1",
            (normalised,),
        ).fetchone()
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    return row is not None


def indexed_through(db_path: Path | None = None) -> str | None:
    """Publication date of the most recent document in the index.

    This is Will-O's freshness, and it is the honest thing to tell a reader
    who is looking at something newer than that.
    """
    conn = sqlite3.connect(db_path or DB_PATH)
    try:
        row = conn.execute(
            "SELECT MAX(published) FROM documents WHERE published IS NOT NULL"
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    # The date only. The index keeps publication times to the second (for
    # ordering), and the full time here made the health check's corpus age
    # null, which silently switched off the "no new articles" alert
    # (2026-10-26).
    return row[0][:10] if row and row[0] else None


def content_terms(query: str) -> list[str]:
    """Subject-bearing words in a query, stopwords and short tokens removed.

    Except a two-letter ACRONYM typed in capitals: "TB" is the subject of a
    whole run of Willow's reporting, and dropped as a short token it left
    "What has Willow reported about TB?" with no subject at all -- answered
    "Willow hasn't covered this subject" above a list of TB articles
    (2026-10-21).
    """
    acronyms = {a.lower() for a in re.findall(r"\b[A-Z]{2}\b", query or "")}
    seen, out = set(), []
    # _words.words(): quote marks off ("'stockout'" is stockout), the
    # possessive dropped ("men's health" is about men; the count once
    # answered "no pieces about men's health", 2026-10-22), either
    # apostrophe read the same.
    for token in _words.words(query):
        if ((len(token) > 2 or token in acronyms)
                and token not in _STOPWORDS and token not in seen):
            seen.add(token)
            out.append(token)
    return out


def judged_terms(query: str, translated: dict[str, list[str]]) -> list[str]:
    """Query terms to judge coverage on, after translation.

    A Swahili source word is replaced by its English equivalents rather than
    kept alongside them: the corpus is English, so keeping "kifua" guarantees a
    zero-frequency term and a false "not covered" for every Swahili query.
    """
    source_words = {w for term in translated for w in term.lower().split()}
    kept = [t for t in content_terms(query) if t not in source_words]
    english = [t for values in translated.values() for v in values
               for t in content_terms(v)]
    seen, out = set(), []
    for term in kept + english:
        if term not in seen:
            seen.add(term)
            out.append(term)
    return out



def _fold(text: str) -> str:
    """Accents removed, so "Nino" and "Nino" with a tilde are the same word.

    Mirrors the FTS index's `remove_diacritics 2`. Readers do not type
    diacritics and a Kenyan health corpus is full of them.
    """
    return _words.fold(text)


def term_frequencies(conn: sqlite3.Connection, terms: list[str]) -> dict[str, int]:
    """How many chunks contain each term. 0 means the corpus has never used it."""
    freqs = {}
    for term in terms:
        escaped = '"' + term.replace('"', '""') + '"'
        try:
            freqs[term] = conn.execute(
                "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (escaped,)
            ).fetchone()[0]
        except sqlite3.OperationalError:
            freqs[term] = 0
    return freqs


def assess_coverage(
    terms: list[str], freqs: dict[str, int], candidate_texts: list[str]
) -> tuple[bool, str]:
    """Decide whether the corpus genuinely covers the query's subject.

    Returns (covered, reason). The reason is returned rather than logged so the
    answer layer can be specific -- "we have nothing on snowboarding" is a
    better 'not yet' than a generic one, and it tells the newsroom what readers
    are asking for that they do not publish.
    """
    if not terms:
        return False, "no subject terms in the query"

    # 1. A term the corpus has never used, anywhere, is decisive. "snowboarding"
    #    and "bitcoin" do not occur once in 941k words, so whatever ranked did
    #    so on the other words and is not about the subject.
    #
    #    This is strict on purpose. A typo also lands here and returns "we have
    #    nothing on that" -- which is honest, and logging these queries is the
    #    cheapest way to find both real gaps and the words readers actually use.
    #
    #    NOTE: `terms` must already be the TRANSLATED terms for a Swahili query.
    #    Judging "mgomo wa madaktari" on its own words rejects every Swahili
    #    query outright, since none of them appear in an English corpus.
    absent = [t for t in terms if freqs.get(t, 0) == 0]
    if absent:
        return False, f"no coverage of {', '.join(absent)}"

    # 2. Does a leading document actually contain the query's terms, or did the
    #    ranking win on one of them? Assessed across the top few candidates and
    #    scored on the best, so the verdict does not depend on which document
    #    happens to sort first -- that would make coverage a function of
    #    ranking, and reranking would silently change it.
    best_present: list[str] = []
    for text in candidate_texts:
        # Folded for the same reason the FTS index is: the corpus writes "El
        # Nino" with a tilde and the reader does not, and without this the
        # gate reported "best match is missing nino" about the very article
        # retrieval had just put first.
        lowered = _fold(text).lower()
        present = [t for t in terms if _words.appears(t, lowered)]
        if len(present) > len(best_present):
            best_present = present

    ratio = len(best_present) / len(terms)
    if ratio < MIN_TERM_COVERAGE:
        missing = [t for t in terms if t not in best_present]
        return False, f"best match is missing {', '.join(missing)}"

    return True, f"matched {len(best_present)}/{len(terms)} terms"


def recent(limit: int = 3, db_path: Path | None = None) -> list[dict]:
    """The newest published reporting, as {url, title, published}.

    This is Will-O's version of the homepage Spotlight strip: the newsroom
    already decided that showing recent work to arriving readers is worth a
    section of its own, and a reader who has just finished a conversation is
    a better-qualified audience for it than a passer-by.

    Read from the index rather than scraped from the homepage, so a
    recommendation can only ever be a piece Will-O actually holds -- the same
    rule as every other link it gives out. It therefore lags the real
    Spotlight by one overnight rebuild, which is the right way round: better
    to omit this morning's piece than to link one the index cannot discuss.

    Videos and dashboards are excluded. They are legitimate coverage, but the
    Spotlight is about reading, and "here is something recent" pointing at a
    dashboard is a stranger offer than it sounds.
    """
    conn = sqlite3.connect(db_path or DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT title, url, published FROM documents
             WHERE doc_type IN ('posts', 'photo_essay')
               AND url IS NOT NULL AND published IS NOT NULL
             ORDER BY published DESC, doc_id
             LIMIT ?
            """,
            (limit,),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        log.warning("recent() unavailable: %s", exc)
        return []
    finally:
        conn.close()
    return [{"url": r["url"], "title": r["title"], "published": r["published"]}
            for r in rows]


def assess_subject_thin(judged: list[str], top: "Hit | None",
                        newsroom: dict[str, str] | None = None) -> bool:
    """Does the piece Will-O leads with actually address the question?

    The coverage gate asks whether the corpus holds the subject. This asks a
    narrower question the gate cannot: whether the DOCUMENT being led with is
    about what was asked. The two come apart, and the gap is where the worst
    answers live.

    Measured case: "Trachoma in Narok". Willow has covered trachoma (neglected
    tropical disease pieces) and covered Narok (a TB story), but never trachoma
    in Narok. One NTD article happens to name trachoma and Narok in the same
    chunk without being about either together, so the gate passed it -- and the
    answer came back as a confident claim about TB stigma, with the word
    "trachoma" absent from it entirely. A reader would conclude Willow had
    reported something it never reported.

    The test is a strict majority of the question's terms in the leading hit.
    Exactly half is the signature of this failure: one term anchors the place,
    the other names a subject the piece does not cover.

    This deliberately sets FRAMING, not coverage. It never refuses and never
    removes a link -- it asks for "the closest published piece is..." instead
    of "Yes -- Willow reported...". That matters because the test has a known
    false positive: a reader's word can differ from the newsroom's ("tuberculosis"
    where the corpus writes "TB"), and the glossary does not bridge every pair.
    When it misfires, the reader still gets the right article with slightly more
    cautious wording, which is a cost worth paying to never again get a
    confident answer about the wrong disease.

    `newsroom` closes the largest known instance of that false positive: the
    reader/archive word pairs an editor has signed off in
    config/newsroom_vocabulary.yaml. "Who is the head of SHA?" led with the
    piece naming Dr Mercy Mwangangi CEO -- the right article, found by that
    very file -- and was then marked thin because it does not contain the word
    "head", so the answer opened "Willow hasn't covered who the head of SHA
    is" and named her in the next clause. A word the newsroom has declared
    equivalent counts as the term being present.
    """
    if not top or not judged:
        return False
    # Folded, to agree with the FTS index. That is built with
    # remove_diacritics so a reader typing "El Nino" matches the piece
    # spelt with the tilde; without the same folding here, retrieval
    # would find the article and this test would then call it thin
    # because the exact bytes "nino" are not in it.
    body = _fold(" ".join(top.passages) + " " + top.title).lower()
    # A term counts as present in any form the newsroom uses for it. Without
    # this, "tuberculosis" is judged absent from a piece headed "TB: We treat
    # lungs, but leave fear, falsehoods and fallacies untouched" -- the subject
    # Willow has covered most, marked thin on vocabulary alone.
    synonyms = english_equivalents()
    newsroom = newsroom or {}
    judged = [_fold(t) for t in judged]
    present = sum(
        1 for t in judged
        if _words.appears(t, body)
        or _root(t) in body
        or any(_words.appears(alt, body) for alt in synonyms.get(t, ()))
        or (_words.appears(newsroom[t], body) if newsroom.get(t) else False)
    )
    return present / len(judged) <= MIN_TERM_COVERAGE


# The root rule lives in words.py; the name stays for its callers.
_root = _words.root


def _drop_translated_sources(expanded: str, translated: dict[str, list[str]]) -> str:
    """The expanded query with successfully translated source words removed.

    Only words the glossary actually translated are dropped. Anything it did
    not recognise is left alone -- an unknown Swahili word should still search
    for itself, because the alternative is searching for nothing.
    """
    if not translated:
        return expanded
    # A word that is its own translation is kept. The glossary maps
    # "malaria" to "malaria" and "polio" to "polio", so dropping sources
    # deleted the subject itself: "How is malaria prevented in Kenya?"
    # searched for "How is prevented in Kenya?" and found preventable child
    # deaths (2026-10-22). Every malaria and polio question had been
    # searching without its disease.
    targets = {w for words in translated.values() for t in words for w in t.lower().split()}
    sources = {w for term in translated for w in term.lower().split()} - targets
    kept = [w for w in expanded.split() if w.lower() not in sources]
    return " ".join(kept) or expanded


def search(
    query: str,
    limit: int = 6,
    *,
    doc_type: str | None = None,
    beat: str | None = None,
    county: str | None = None,
    since: str | None = None,
    _second_pass: bool = False,
    db_path: Path | None = None,
) -> Results:
    """Retrieve documents for a reader question.

    Args:
        query: the reader's words, in any of English, Swahili or Sheng.
        limit: maximum documents (not chunks) to return.
        doc_type: restrict to 'dashboard', 'posts', 'photo_essay', ...
        beat: restrict to an editorial category.
        county: restrict to a county named in the document.
        since: ISO date; only documents published on or after it.

    Returns Results. Check `.covered` before using `.hits` -- an empty or
    below-threshold result is a real answer ("we haven't reported on that"),
    not an error.
    """
    expanded, translated = expand(query)

    # Search on the ENGLISH, not on both languages. expand() appends the
    # translation and keeps the source words, and those source words then
    # dominate BM25: they are rare in an English corpus, so they score
    # enormously on the five Swahili articles Willow has published, and drag
    # them to the top of every Swahili query regardless of subject.
    #
    # Measured: "afya ya akili" (mental health) ranked "Jinsi ya kujisajili
    # kwa SHA" first -- because of "afya" in its title -- and the gate then
    # judged coverage on that piece and reported no mental-health coverage at
    # all, to a Swahili speaker, about a subject Willow covers heavily.
    # "chanjo ya watoto" (child vaccination) led with "How to add more wives
    # to SHA". With the source words dropped, both lead with the right
    # article.
    #
    # This mirrors judged_terms(), which already drops translated source words
    # for exactly this reason. Retrieval and judging now agree: a translated
    # query is an English query. Words the glossary could NOT translate stay,
    # so an unknown Swahili term still searches for itself.
    searched = _drop_translated_sources(expanded, translated)
    if not sanitise(searched):
        return Results(query, expanded, translated, [], covered=False)

    conn = sqlite3.connect(db_path or DB_PATH)
    conn.row_factory = sqlite3.Row
    # try/finally, not three hand-placed close() calls. Any exception
    # between here and the last one leaked an open handle to the index --
    # invisible on Linux, and on Windows it stops the overnight rebuild
    # dead, because a file another process holds open cannot be deleted.
    # That exact failure has already happened once, from a leak in
    # embeddings.fingerprint_index().
    try:

        # Spelling recovery runs BEFORE retrieval, not after a failed one: a
        # misspelt subject does not merely rank badly, it retrieves the wrong
        # documents entirely, and the zero-frequency rule then reports honest-
        # looking "no coverage" for a subject the newsroom has covered.
        #
        # The corrected word is ADDED to the query rather than replacing the
        # reader's, so a correction can only ever widen what is found. If the
        # suggestion is wrong, the original term still retrieves whatever it would
        # have retrieved.
        # Frequencies first, because they are what tells us something is
        # wrong: a query term appearing NOWHERE in 941k words is either a
        # misspelling or a subject the newsroom has never covered. Only then
        # is the model worth waking -- an ordinary question never gets here.
        freqs = term_frequencies(conn, content_terms(query) + content_terms(expanded))
        judged = judged_terms(query, translated)
        vocab = spelling.vocabulary(conn, str(db_path or DB_PATH))

        # American spelling, British newsroom. A table lookup, no model: a
        # reader typing "diarrhea" or "tumor" has not misspelt anything, so
        # the typo path below never sees them -- "diarrhea" appears once in
        # the archive and found one piece in a hundred (2026-10-13).
        corrected: dict[str, str] = {}
        for t in judged:
            uk = spelling.british(t, vocab) or vocabulary.respelling(t)
            if uk:
                corrected[t] = uk
        unknown = [t for t in judged if not freqs.get(t) and t not in corrected]

        dropped: set[str] = set()
        suggested: dict[str, str] = {}
        if exact.get():
            # "Search instead for ..." -- the reader overruled a correction,
            # so search their words exactly as typed (2026-10-22).
            corrected = {}
        elif unknown:
            read, dropped, suggested = normalise.read(query, unknown, vocab)
            corrected.update(read)

        if corrected:
            # ADDED to the query, never substituted for the reader's word, so
            # a correction can only widen what is found. If the reading was
            # wrong, the original term still retrieves whatever it would have.
            fixed = " " + " ".join(corrected.values())
            expanded += fixed
            searched += fixed
            # The gate has to know the corrected words exist, or it would
            # judge "trachoma" absent and report no coverage of the very
            # thing the corrected search just found.
            freqs.update(term_frequencies(conn, list(corrected.values())))

        # Layer 0d: the newsroom's word for what the reader asked about. Runs
        # unconditionally -- it is a table lookup, not a model call, and the
        # case it exists for ("head" of SHA) is invisible to every other
        # layer: nothing is misspelt, and every term IS in the corpus, so the
        # coverage gate is satisfied and the weak-result second pass never
        # fires. By the time anything noticed, the answer had already been
        # built on the wrong articles.
        #
        # Added to `searched` and to NOTHING ELSE. Not to `freqs`, which is
        # what the coverage gate reads: a curated synonym must never be able
        # to make Will-O claim coverage the corpus does not hold. Not to
        # `expanded` either, so the query recorded on Results stays the
        # reader's question plus its translation.
        # Not on the second pass. That query already carries the model's
        # proposed vocabulary, and expanding an expansion compounds: a
        # question about SHA's chief executive came back around as
        # "boss ... chief executive director general executive director head"
        # and was widened again. More terms is not more relevance.
        # Pairs FIRST, on the reader's words. Computed after the widening
        # below, matches() would report the words this code had just added as
        # though the reader had typed them.
        curated_pairs = {} if _second_pass else vocabulary.matches(searched)
        alternatives = [] if _second_pass else vocabulary.alternatives(searched)
        if alternatives:
            searched += " " + " ".join(alternatives)
            log.info("newsroom vocabulary added %s to %r", alternatives, query)
        curated = list(alternatives)

        match = sanitise(searched)
        if not match:
            return Results(query, expanded, translated, [], covered=False)

        sql = f"""
            SELECT c.chunk_id, c.doc_id, c.doc_type, c.title, c.url, c.published,
                   c.beats, c.counties, c.videos, c.video_led, c.chunk_kind, c.text,
                   bm25(chunks_fts, {_weights_clause()}) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
              AND c.url IS NOT NULL
        """
        params: list = [match]
        if doc_type:
            sql += " AND c.doc_type = ?"
            params.append(doc_type)
        if beat:
            sql += " AND c.beats LIKE ?"
            params.append(f"%{beat}%")
        if county:
            sql += " AND c.counties LIKE ?"
            params.append(f"%{county}%")
        if since:
            sql += " AND c.published >= ?"
            params.append(since)

        # Over-fetch chunks so that document-level grouping still has depth.
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit * 12)

        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            # sanitise() should prevent this. Failing closed is right -- no results
            # means "we haven't reported on that", which is safe, where raising
            # takes the service down.
            #
            # But it MUST be loud. Silently returning "not covered" on a malformed
            # query is indistinguishable, from the reader's side, from Willow
            # genuinely not having covered the subject. A systematic failure here
            # would look like honest coverage reporting and could run for weeks
            # unnoticed. If this line appears in the logs, sanitise() has a hole.
            log.error("FTS query rejected for %r (expanded: %r): %s -- "
                      "this is a sanitise() bug, not a missing-coverage result",
                      query, expanded, exc)
            return Results(query, expanded, translated, [], covered=False,
                           coverage_reason="query could not be parsed")

    finally:
        # Close here and ONLY here. A `return` inside a finally block swallows
        # every other return in the function -- which is exactly what an
        # earlier version of this cleanup did, turning every query into
        # "query could not be parsed".
        conn.close()

    # Group chunks into documents. FTS5 bm25() returns NEGATIVE scores with
    # more-negative meaning better, so it is negated here to make "higher is
    # better" hold everywhere above this line.
    docs: dict[str, dict] = {}
    for row in rows:
        score = -row["rank"]
        entry = docs.setdefault(row["doc_id"], {"row": row, "score": 0.0,
                                                "passages": [], "kinds": [],
                                                "chunk_ids": []})
        # Best chunk dominates; extra matching chunks add a little, so an
        # article that is about the subject throughout outranks one that
        # mentions it once.
        entry["score"] = max(entry["score"], score) + 0.15 * score
        if len(entry["passages"]) < 3:
            entry["passages"].append(row["text"])
            entry["kinds"].append(row["chunk_kind"])
            entry["chunk_ids"].append(row["chunk_id"])

    hits = []
    for doc_id, entry in docs.items():
        row = entry["row"]
        hits.append(Hit(
            doc_id=doc_id,
            doc_type=row["doc_type"],
            title=row["title"],
            url=row["url"],
            published=row["published"],
            beats=json.loads(row["beats"] or "[]"),
            counties=json.loads(row["counties"] or "[]"),
            videos=json.loads(row["videos"] or "[]"),
            video_led=bool(row["video_led"]),
            score=entry["score"],
            passages=entry["passages"],
            chunk_kinds=entry["kinds"],
            chunk_ids=entry["chunk_ids"],
        ))

    hits.sort(key=lambda h: -h.score)
    for position, hit in enumerate(hits):
        hit.lexical_rank = position + 1

    # Coverage is judged BEFORE reranking and across the top lexical hits, so
    # the verdict cannot change just because the reranker reordered things.
    # Whether Willow covered a subject is a fact about the corpus, not about
    # which of five real articles sorts first.
    gate_texts = [" ".join(h.passages) + " " + h.title for h in hits[:3]]

    # Reranked on what the reader MEANT. The keyword search was given the
    # corrections, but the embedding still read "astma": a misspelt question
    # found two asthma pieces in five where the spelt one found five
    # (2026-10-13). The embedding model has no idea "astma" is asthma.
    meant = query
    for typed, fixed in corrected.items():
        meant = re.sub(rf"\b{re.escape(typed)}\b", fixed, meant, flags=re.I)
    # Newest first only for a question about a body of work ("What has
    # Willow reported about SHA?"), never for one asking for a particular
    # piece or fact. See RECENCY_WEIGHT.
    from willo import overview
    broad = (overview.wants_overview(query)
             and not any(_headline_in(h.title, query) for h in hits))
    hits = rerank(meant, hits, RECENCY_WEIGHT if broad else 0.0)
    # A word the newsroom vocabulary rewrites ("boss" -> CEO) is a role, not
    # a name, whatever headline case does to it ("No Job, No Boss").
    hits = rare_first(hits, [corrected.get(t, t) for t in judged
                             if t not in dropped and t not in curated_pairs], freqs)[:limit]

    if not hits:
        return Results(query, expanded, translated, [], covered=False,
                       coverage_reason="nothing matched")

    # The term gate, not the score, decides coverage. See the note above
    # MIN_TERM_COVERAGE for why a score threshold cannot do this job.
    # Judge on the terms the corpus could actually contain: drop any source
    # word the glossary translated, and judge on its English equivalents
    # instead. Keeping "mgomo" in the judged set would reject every Swahili
    # query, because no Swahili word appears in an English corpus.
    judged = judged_terms(query, translated)
    # Judge on what the reader meant. Leaving the misspelling in guarantees a
    # zero-frequency term, and the gate would report "no coverage of tracoma"
    # while the corrected search sits right there having found four articles.
    # Judge on what the reader meant. Leaving a misspelling in guarantees a
    # zero-frequency term, and the gate would report "no coverage of tracoma"
    # while the corrected search sits right there having found four articles.
    # Words the model read as filler are removed entirely: "What is teh latest
    # article" was judged on {teh, latest} and answered "Willow hasn't covered
    # 'teh' in any of our published pieces."
    judged = [corrected.get(t, t) for t in judged if t not in dropped]
    # A two-letter acronym counts only if the archive uses it. "TB" does, and
    # is the whole subject of its question; "ED" (in "ED wait times") does
    # not, and judged anyway it turned an answerable question into "no
    # coverage of ed" (2026-10-21).
    # (Frequencies were counted for every content term, acronyms included.)
    judged = [t for t in judged if len(t) > 2 or freqs.get(t)]

    covered, reason = assess_coverage(judged, freqs, gate_texts)
    if covered and hits[0].score < MIN_SCORE:
        covered, reason = False, "best match scored below the floor"

    # Only meaningful where the answer layer would otherwise assert coverage;
    # a not-covered result already uses the closest-reporting framing.
    subject_thin = covered and assess_subject_thin(
        judged, hits[0] if hits else None, curated_pairs)

    # Second pass: the reader's words are all real, the search still came back
    # weak. That is the vocabulary case -- "head of SHA" against a corpus that
    # writes "SHA CEO". Ask the model what the archive calls it, verify every
    # proposal is a word the newsroom publishes, and search again.
    #
    # Guarded three ways. It runs ONLY when every judged term is already in
    # the corpus, so it can never rescue a genuinely absent subject -- bitcoin
    # was rejected on absence before this point and never reaches here. It
    # runs only once. And it keeps the better of the two results, so a second
    # pass can improve an answer but never degrade one.
    weak = subject_thin or not covered
    all_terms_present = bool(judged) and all(freqs.get(t) for t in judged)
    # A REVIEWED synonym outranks a guessed one. When the curated file already
    # fired, an editor has said what this archive calls the thing, and the
    # model must not be given a second opinion: "who is the health minister?"
    # expanded correctly to CS/cabinet secretary and ranked Aden Duale first,
    # then the second pass proposed "health ministry, health department,
    # health portfolio", retrieved primary-care explainers instead, passed the
    # not-thin test and replaced a right answer with a wrong one.
    # And only when a missing word could be a NAME for the thing ("head" for
    # "CEO"). A verb form the top piece does not use ("How is malaria
    # PREVENTED in Kenya?") is not a vocabulary gap, yet it made the search
    # look weak and cost a 3-second model call on most questions (profiled
    # 2026-10-22).
    if weak and not covered:
        nameable = True
    else:
        top_text = ((hits[0].title or "") + " " + " ".join(hits[0].passages)).lower() if hits else ""
        missing = [t for t in judged if t not in top_text]
        nameable = any(not re.search(r"(ed|ing|ly|es)$", t) for t in missing)
    if weak and nameable and all_terms_present and not _second_pass and not curated:
        extra = normalise.newsroom_words(query, judged, spelling.vocabulary(
            sqlite3.connect(str(db_path or DB_PATH)), str(db_path or DB_PATH)))
        if extra:
            retry = search(f"{query} {' '.join(extra)}", limit=limit,
                           db_path=db_path, doc_type=doc_type, beat=beat,
                           county=county, since=since, _second_pass=True)
            if retry.covered and not retry.subject_thin:
                log.info("vocabulary second pass improved %r via %s", query, extra)
                # The reader asked their question, not ours: keep their words
                # on the Results so logs and the answer layer see the original.
                retry.query = query
                return retry
    if subject_thin:
        log.info("subject thin for %r: leading piece %r does not clearly "
                 "address it", query, hits[0].title)

    return Results(
        query=query,
        expanded_query=expanded,
        translated_terms=translated,
        hits=hits if covered else hits[:3],
        covered=covered,
        coverage_reason=reason,
        newsroom_words=curated_pairs,
        # URLs stay available even when the subject is not covered, because the
        # house redirect pattern is "we have not reported on that -- the
        # closest is this piece". The answer layer owns that framing; this
        # check exists only to stop invented links, and withholding the real
        # ones would force it to offer nothing at all.
        allowed_urls={h.url for h in hits},
        subject_thin=subject_thin,
        corrected_terms=corrected,
        suggested_terms=suggested,
        unrecognised=[t for t in unknown if t not in corrected and t not in dropped],
    )


# A word in at most this many passages (of about 5,500) is the reader's
# specific subject: a name (Moorthy 2, Oluga 78), a rare condition (dementia
# 32, dialysis 73). Broad words (Ebola 500, Kisumu 188) are left to ranking.
RARE_TERM_MAX = 100


def rare_first(hits: list[Hit], judged: list[str], freqs: dict[str, int]) -> list[Hit]:
    """Pieces holding the question's rare words lead, in their fused order.

    "Who is Dr Moorthy?": the one piece naming him ranked first on words and
    low on meaning, while doctor profiles ranked first on meaning, so fusion
    put four profiles ahead of it, the cut to six dropped it, and Will-O said
    "Willow hasn't covered Dr Moorthy" (reader simulation, 2026-11-24; the
    same for Chamla, Galadanci, Berkley, Mutwa). A piece that does not
    contain the rare word the reader typed cannot be about it.
    """
    # Names only: words Willow's own writing capitalises (Moorthy, Baringo,
    # Atwine), or terms with a digit (GLP-1). Ordinary words that are merely
    # uncommon ("boss" 19, "bad" 77, untranslated "kwa") lifted pieces that
    # repeat them over the ones that answer, and cost three labelled
    # retrieval cases (2026-11-24).
    from willo import grounding      # here: grounding imports this module
    rare = [t for t in judged if 0 < freqs.get(t, 0) <= RARE_TERM_MAX
            and (re.search(r"\d", t) or grounding._name_like(t))]
    if not rare:
        return hits

    # purpose: how many of the rare words a piece's matched text holds
    def holds(hit: Hit) -> int:
        text = _fold((hit.title or "") + " " + " ".join(hit.passages))
        return sum(1 for t in rare if re.search(rf"\b{re.escape(_fold(t))}", text))

    # Rare words only. Counting every subject word as well put pieces that
    # repeat ordinary words ("bad water made people ill") ahead of the ones
    # that mean it, and cost four labelled retrieval cases (2026-11-24).
    # "malnutrition" (86) is itself rare, so "malnutrition in Uasin Gishu"
    # still leads with pieces holding both.
    order = {id(h): i for i, h in enumerate(hits)}
    return sorted(hits, key=lambda h: (-holds(h), order[id(h)]))


def _headline_in(title: str | None, text: str) -> bool:
    """Whether `text` contains a whole headline -- long enough to be one."""
    title = (title or "").strip().lower()
    return len(title) >= 25 and title in (text or "").lower()


def headline_named(question: str, results: "Results | None") -> str:
    """The headline of the retrieved piece the question names, or ""."""
    if results is None:
        return ""
    return next((h.title for h in results.hits if _headline_in(h.title, question)), "")


def names_a_headline(question: str, results: "Results | None") -> bool:
    """Does the question name one of the retrieved pieces by its headline?"""
    return bool(headline_named(question, results))


def rerank(query: str, hits: list[Hit], recency_weight: float = 0.0) -> list[Hit]:
    """Reorder lexical hits by meaning, using precomputed chunk embeddings.

    Reranking rather than replacing BM25, for a reason that is specific to this
    corpus: lexical search is *better* than a general-purpose embedding model
    at the vocabulary Willow runs on -- KHIS, SHA, DHIS2, capitation,
    Elgeyo-Marakwet. A model that has barely seen Kenyan health administration
    is vague on exactly those, while BM25 matches them exactly. Dense retrieval
    earns its place on paraphrase, which is where BM25 is blind.

    Fusion is Reciprocal Rank Fusion rather than a weighted sum of scores.
    BM25 is unbounded and corpus-relative; cosine is bounded [-1, 1]. Adding
    them requires normalising two incomparable scales and inventing a weight.
    RRF uses only the RANKS, so there is no scale to normalise and no
    coefficient to tune:

        score = sum over rankers of  1 / (K + rank)

    Degrades to the identity function when embeddings are unavailable, so
    retrieval keeps working with the dependency uninstalled.
    """
    if len(hits) < 2:
        return hits

    from willo import embeddings

    if not embeddings.is_available():
        return hits

    try:
        import numpy as np

        vectors, row_of = embeddings.load_vectors()
        query_vector = embeddings.encode_query(query)
    except Exception as exc:  # noqa: BLE001 -- ranking must never break search
        log.warning("semantic rerank unavailable, using lexical order: %s", exc)
        return hits

    # Best-matching chunk represents the document: an article is relevant if
    # any passage in it is, and averaging would dilute a strong passage inside
    # a long piece.
    for hit in hits:
        rows = [row_of[c] for c in hit.chunk_ids if c in row_of]
        if rows:
            # Vectors are normalised at build time, so a dot product is cosine.
            hit.semantic_score = float(np.max(vectors[rows] @ query_vector))
        else:
            hit.semantic_score = -1.0

    semantic_order = sorted(hits, key=lambda h: -(h.semantic_score or -1.0))
    semantic_rank = {id(h): i + 1 for i, h in enumerate(semantic_order)}

    # A third, lighter ranker: newest first. Among pieces that are ALREADY
    # relevant -- these are the lexical candidates -- the newer one should
    # lead. Willow is a newsroom; a reader asking about SHA wants this
    # month's reporting before a 2024 explainer when both answer the
    # question. Weighted below the other two so it reorders near-ties and
    # never outranks a clear relevance gap (the weight is set against
    # evals/run_retrieval_evals.py; see RECENCY_WEIGHT). Undated pieces rank
    # last on this list, and only on this list. Zero unless the question is
    # broad -- see RECENCY_WEIGHT and search().
    # Newsroom announcements ("Corporate Ward": awards, partnerships, Willow
    # at UNGA81) get no recency lift. They are recent and name many subjects
    # in passing, so with it "What has Willow reported about mental health?"
    # led with an award notice (2026-10-14). They are still found on
    # relevance -- a reader asking about Willow's awards gets them.
    newest_order = sorted(
        hits, key=lambda h: "" if NEWSROOM_BEAT in (h.beats or []) else (h.published or ""),
        reverse=True)
    recency_rank = {id(h): i + 1 for i, h in enumerate(newest_order)}

    def fused(hit: Hit) -> float:
        lexical = hit.lexical_rank or (len(hits) + 1)
        return (1.0 / (RRF_K + lexical) + 1.0 / (RRF_K + semantic_rank[id(hit)])
                + recency_weight / (RRF_K + recency_rank[id(hit)]))

    return sorted(hits, key=lambda h: -fused(h))


def covered_summary(results: Results) -> str:
    """One line on what was found, for logging and for the 'not yet' answer."""
    if not results.covered:
        return f"No Willow coverage found for {results.query!r}."
    top = results.hits[0]
    return (f"{len(results.hits)} documents; best: {top.title!r} "
            f"({top.published}, score {top.score:.2f})")
