"""
Layer 2: the answer loop.

This is the only module that calls a generative model, and it is deliberately
the thinnest part of the system. Everything load-bearing happens around it:

    crisis.handle()        halts before anything else runs
    classifier + policy    decide whether the question may reach retrieval
    retrieve.search()      decides what may be said
    screen_response()      decides whether what was written may be sent

The model's job is narrow: turn retrieved passages into a readable answer. It
does not decide what is true, what is citable, or what is refusable. If this
module were replaced with a worse model tomorrow, every guardrail would still
hold -- which is the property the whole design exists to produce.

    from willo.answer import Session
    session = Session()
    print(session.ask("Has Willow covered teenage pregnancy in Narok?").text)
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import time
import dataclasses
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from willo import (classifier, crisis, definitions, dodges, emoji, followup, grounding, llm, load,
                   recency,
                   answer_cache, overview, reasoning, retrieve, smalltalk, suggest,
                   temporal, topics, intent_model, draft_pairs, learned_spelling, typos,
                   findings, archive, tools)
from willo.output_checks import (MAX_ANSWER_WORDS, MAX_OVERVIEW_WORDS,
                                 CheckResult, QuoteLedger, screen_copy,
                                 screen_response, strip_markdown,
                                 without_reader_quote)
from willo.multilingual import english_equivalents
from willo.policy import SOFT_LIMITS, Intent, Redirect, screen_request

log = logging.getLogger(__name__)

# Which model answers is now a provider-layer decision (willo/llm.py), set by
# WILLO_PROVIDER. Kept as a name for logs and /health rather than a constant
# the call site reads.
MODEL = llm.describe()

# The conversation is remembered for one sitting, not for the life of the
# server session. Same quiet period that closes a visit on the dashboard
# (service/config.py, WILLO_VISIT_IDLE): a reader back after half an hour has
# moved on, and "what about children?" must not attach to a topic from an
# hour ago. The session itself, and its quote budget, live on for two hours.
CONTEXT_IDLE_SECONDS = int(os.environ.get("WILLO_VISIT_IDLE", "1800"))

# Retry a draft the checks withheld, with reasoning? Off by default: see
# Session._produce. On, a failed draft costs a reader 25-40 s more.
RETRY_WITHHELD = os.environ.get("WILLO_RETRY_WITHHELD", "0") == "1"

# The archive tools in the answer call (willo/tools.py). WILLO_TOOLS=0 turns
# them off and Will-O answers from the passages alone, as before 2026-10-22.
TOOLS_ON = os.environ.get("WILLO_TOOLS", "1") != "0"

# Will-O answers are short by design: a couple of sentences, a link, a date.
# The usual advice is not to lowball max_tokens, but a deliberately short
# output is one of the stated exceptions.
#
# Sized to sit just above output_checks.MAX_ANSWER_WORDS. Generating 900 words
# and then rejecting them for length would burn tokens on text nobody reads,
# and the model writes to the space it is given -- a generous cap invites the
# exhaustive summary that the length check exists to prevent.
MAX_TOKENS = 350

# Effort "low" suits the task. This is grounded summarisation against supplied
# passages under fixed rules, not open-ended reasoning. Thinking stays ON
# (adaptive) rather than disabled -- it costs little at this effort and avoids
# the failure modes that come with turning thinking off.
EFFORT = "low"

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "system.md"

# Appended only under a local model. The main prompt explains WHY answers are
# short, which is the right instruction for a frontier model and the wrong one
# for an 8B: measured against Qwen3-8B, the reasoning alone produced answers
# that intermittently breached MAX_ANSWER_WORDS and quoted headlines verbatim,
# both of which output_checks withholds. This appendix restates the same rules
# as a copyable shape with a worked wrong/right pair. It is NOT loaded for the
# Anthropic provider, where it would be redundant instruction that crowds out
# the reasoning the main prompt is built on.
LOCAL_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "local_model.md"
CRISIS_CONFIG = Path(__file__).resolve().parent.parent / "config" / "crisis_resources.yaml"


@dataclass
class Answer:
    """What the pipeline produced, and how it got there."""

    text: str
    # Where the answer came from: crisis | courtesy | recent | refusal |
    # not_covered | generated | withheld | quick | topic. Logged so the newsroom can see the shape of traffic
    # without reading transcripts.
    kind: str
    intent: str | None = None
    citations: list[str] = field(default_factory=list)
    # URL -> published headline, for the URLs in `citations`. Kept beside the
    # URL list rather than replacing it: `citations` stays the plain, checked
    # list every existing caller and log line reads, and a client that wants
    # to label a link properly reads `sources` instead.
    citation_titles: dict[str, str] = field(default_factory=dict)
    videos: list[dict] = field(default_factory=list)
    coverage_reason: str = ""
    # False when the reader is on a Willow page the index does not yet hold --
    # a piece published since the last nightly update. Surfaced so the client
    # can present it differently, and so the newsroom can see how often it
    # happens.
    page_indexed: bool = True
    # {label, question} for the prompt that waits in the reader's input box,
    # or None when there is nothing honest to offer -- and always None after a
    # crisis reply. See willo/suggest.py.
    suggestion: dict | None = None
    # Whether the model reasoned for this answer. Recorded so the dashboard
    # can show the split and what it costs in seconds.
    reasoned: bool = False
    # Served from the answer cache rather than generated. Recorded so the
    # dashboard can show the hit rate and the GPU time it saved.
    cached: bool = False
    violations: list[str] = field(default_factory=list)
    regenerated: bool = False
    usage: dict | None = None
    # A topic reading list (kind "topic"): [{label, items: [{url, title,
    # published}]}], drawn by the widget under its own headings. See
    # willo/topics.py.
    groups: list[dict] = field(default_factory=list)
    # Reader's word -> the word searched instead ("Showing results for"), so
    # the client can offer "Search instead for <reader's word>".
    corrected: dict[str, str] = field(default_factory=dict)

    @property
    def sources(self) -> list[dict]:
        """Citations as {url, title}, in citation order.

        Derived rather than stored so the two can never drift apart. `title`
        is "" when the index has no headline for a URL; a client must treat
        that as "label it yourself" rather than rendering an empty link.
        """
        return [{"url": url, "title": self.citation_titles.get(url, "")}
                for url in self.citations]


# Only pages on the newsroom's own domain are checked. A reader could be on
# any site with the widget embedded in a test page, and "this article is not in
# my index" would be nonsense there.
WILLOW_HOSTS = {"willowhealthmedia.org", "www.willowhealthmedia.org"}


_LINK = re.compile(r"https?://[^\s<>\"')\]]+")


def _first_link(text: str) -> str:
    """The first URL the answer actually printed, trailing punctuation off."""
    match = _LINK.search(text or "")
    return match.group(0).rstrip(".,;:)") if match else ""


def _is_willow_page(url: str) -> bool:
    try:
        from urllib.parse import urlparse
        return (urlparse(url).hostname or "").lower() in WILLOW_HOSTS
    except ValueError:
        return False


def _secure_channel_pointer() -> str:
    """Where to send someone offering documents.

    Reads config/crisis_resources.yaml. If the newsroom has not configured and
    approved a secure channel, this returns the ordinary contact page WITH an
    explicit warning that it is not confidential -- never a named secure
    channel that does not exist. A source who believes they are protected and
    is not is the worst outcome this project could produce.
    """
    try:
        config = yaml.safe_load(CRISIS_CONFIG.read_text(encoding="utf-8"))
        tips = config.get("secure_tips") or {}
    except (OSError, yaml.YAMLError):
        tips = {}

    if tips.get("newsroom_approved") and tips.get("address"):
        channel = tips.get("channel", "secure channel")
        return f"For anything sensitive, use our {channel}: {tips['address']}"

    contact = tips.get("fallback_contact", "https://willowhealthmedia.org/contact-us/")
    warning = (tips.get("fallback_warning") or "").strip()
    return f"You can reach the newsroom at {contact}. But note: {warning}"



# ---------------------------------------------------------------------------
# Drafted copy: the model writes, code screens, fixed copy is the floor
# ---------------------------------------------------------------------------
#
# Used for replies whose FACTS are already decided by code -- a refusal of a
# known kind, a courtesy reply, a list of the newest articles. The model only
# chooses words. Every draft is screened by output_checks.screen_copy(), and
# anything that fails is discarded in favour of the fixed copy.
#
# Why this is safe where free generation was not: measured, a model told "you
# must not give medical advice" returned paediatric rehydration guidance twice
# out of two. It was never screened. With the screen, that draft is rejected
# and the reader gets the reviewed copy instead -- so the worst case here is
# exactly the behaviour this replaced.
#
# Crisis is deliberately NOT drafted. Its failure mode is open-ended sympathy
# ("Let's talk, I'm here to listen" -- a promise Will-O cannot keep, made to
# someone who has just said they want to die), and that is not a list anyone
# can finish enumerating. Fixed copy, permanently.

# Drafts are short. A refusal that runs long has started explaining itself.
DRAFT_MAX_TOKENS = 160


_DRAFT_CACHE: dict[str, str] = {}
DRAFT_CACHE_MAX = 500

# Withheld answers, by answer-cache key: (expires, Answer). See _ask().
_WITHHELD: dict[str, tuple] = {}
WITHHELD_HOLD_SECONDS = int(os.environ.get("WILLO_WITHHELD_HOLD", "3600"))


def _drafted(system: str, user: str, fallback: str,
             must_contain: tuple[str, ...] = (), max_words: int = 60) -> str:
    """A model-written line, or `fallback` if it cannot be trusted.

    Never raises and never blocks: an unreachable model is simply a fallback,
    which is why the three paths using this still work with no model at all.

    Accepted drafts are kept and reused for the same input. Every reader is
    now offered "What's the latest article by Willow?" first, so the line
    introducing the newest pieces is the most-requested text Will-O writes;
    drafting it per reader spent a model call each time on identical input.
    The input for that line is the list of newest headlines, so it changes --
    and the line with it -- the moment something new is published.
    """
    key = hashlib.sha256((system + "\0" + user).encode("utf-8")).hexdigest()
    hit = _DRAFT_CACHE.get(key)
    if hit is not None:
        return hit

    reply = llm.generate(system, user, DRAFT_MAX_TOKENS)
    if reply.error:
        log.info("draft unavailable (%s); using fixed copy", reply.error)
        return fallback

    draft = strip_markdown(reply.text).strip()
    if not draft:
        return fallback

    problems = screen_copy(draft, must_contain, max_words=max_words)
    if problems:
        # Logged at WARNING, not INFO: a pattern here means the prompt is
        # asking for something the screen forbids, and that is worth fixing
        # rather than absorbing silently.
        log.warning("drafted copy rejected (%s) -- using fixed copy: %r",
                    "; ".join(problems), draft[:120])
        return fallback
    if len(_DRAFT_CACHE) >= DRAFT_CACHE_MAX:
        _DRAFT_CACHE.pop(next(iter(_DRAFT_CACHE)))      # oldest first
    _DRAFT_CACHE[key] = draft
    return draft


_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]


def _long_date(iso: str) -> str:
    """"2026-10-21" -> "21 October 2026"; "" if it is not a date."""
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", iso or "")
    if not m or not 1 <= int(m.group(2)) <= 12:
        return ""
    return f"{int(m.group(3))} {_MONTHS[int(m.group(2)) - 1]} {m.group(1)}"


def _newest_piece() -> dict | None:
    """Willow's newest article, {title, url}, or None. Never raises."""
    try:
        picks = retrieve.recent(limit=1)
        return picks[0] if picks else None
    except Exception as exc:                      # noqa: BLE001
        log.warning("newest piece unavailable: %s", exc)
        return None


_TITLE_WORD = re.compile(r"[a-z0-9]+")
_TITLE_FILLER = {"the", "a", "an", "of", "in", "on", "and", "to", "for", "how", "why",
                 "what", "is", "are", "with", "s"}
# "me" is left out on purpose: "tell me about..." is how readers ask.
_ABOUT_SELF = re.compile(r"\b(i|i'm|im|i've|my|mine|myself|we|our|wangu|yangu|nina|naumwa)\b", re.I)


def _headline_shown(question: str, titles: list[str]) -> str:
    """The headline among `titles` the question names, or "".

    Named means: the headline's lead phrase (before the colon, two words or
    more) appears in the question, or three or more of its words appear in
    the same order, not counting filler. The longest match wins.
    """
    # About the reader themselves, it is not a headline lookup, whatever it
    # shares with one: "I think I have a missed diagnosis" stays with the
    # medical screen.
    if _ABOUT_SELF.search(question or ""):
        return ""
    q = _TITLE_WORD.findall((question or "").lower().replace("’", "'").replace("&", " and "))
    q_text = " " + " ".join(q) + " "
    best, best_len = "", 0
    for title in titles or []:
        if not title:
            continue
        original = title           # returned as shown, ampersand and all
        title = title.replace("&", " and ")
        lead = _TITLE_WORD.findall(title.split(":")[0].lower().replace("’", "'"))
        if lead and lead[0] == "the":
            lead = lead[1:]
        if len(lead) >= 2 and f" {' '.join(lead)} " in q_text:
            if len(lead) > best_len:
                best, best_len = original, len(lead)
            continue
        words = _TITLE_WORD.findall(title.lower().replace("’", "'"))
        for size in range(len(words), 2, -1):
            if size <= best_len:
                break
            found = False
            for i in range(len(words) - size + 1):
                run = words[i:i + size]
                if sum(w not in _TITLE_FILLER for w in run) >= 3 and f" {' '.join(run)} " in q_text:
                    best, best_len, found = original, size, True
                    break
            if found:
                break
    return best


def render_redirect(redirect: Redirect, results: retrieve.Results | None) -> str:
    """Turn a policy Redirect into reader-facing text.

    The house pattern: acknowledge, orient, point somewhere specific.

    Only the ACKNOWLEDGEMENT is drafted, and only if it survives screening.
    The pointer -- the clinician, the emergency number, the secure channel or
    its absence -- is always the reviewed string, because that is the part a
    reader acts on and the part a lawyer signs off. The reviewed
    acknowledgement is the fallback, so a refusal is never worse than it was.

    The screen is not decoration here. Told in plain words not to give medical
    advice, the model produced paediatric rehydration guidance twice out of
    two attempts; `must_contain` and the directive patterns in
    output_checks.screen_copy() are what make the instruction binding.
    """
    pointer = redirect.pointer
    if pointer == "__SECURE_CHANNEL__":
        pointer = _secure_channel_pointer()

    acknowledgement = _drafted(
        system=("You are Will-O, a guide to Willow Health Media's published "
                "journalism. You are DECLINING a reader's request. Write ONE "
                "short sentence that declines plainly and warmly, and says "
                "what you are instead. Never give medical, clinical or "
                "personal advice of any kind. Never tell the reader what to "
                "do about their own situation. Never name a phone number, a "
                "helpline or a clinic. Never offer to listen or to keep "
                "talking. Plain text."),
        user=(f"The reason for declining, in the newsroom's own words: "
              f"{redirect.orientation!r}. Write your one sentence."),
        fallback=redirect.orientation,
        max_words=45,
    )

    parts = [acknowledgement, pointer]

    # The "smallest honest orientation" half: offer related published work,
    # but only where the policy allows it. For TIP_PROBE it never does --
    # showing related coverage can itself signal that a subject is live.
    #
    # Only a lead-in line goes in the prose. The articles themselves travel in
    # the `citations` field, because every client already renders those: putting
    # raw URLs in the text as well produced each link twice in the widget, once
    # as unclickable text and once as a link. Prose stays prose; links stay
    # structured data.
    if redirect.allow_retrieval and results and results.hits:
        parts.append("Here's the closest published reporting:")

    return "\n\n".join(parts)


def build_context(results: retrieve.Results) -> str:
    """Format retrieved passages for the model.

    Each source is numbered and carries its URL, publication date and any
    staleness caveat, so the model can attribute and date claims without
    inventing either. The caveat text is computed here rather than left to the
    model: whether a 2021 cholera figure needs hedging is a fact about the
    date, not a judgement call.
    """
    blocks = []
    for i, hit in enumerate(results.hits, 1):
        provenance = temporal.assess({"title": hit.title, "url": hit.url,
                                      "published": hit.published,
                                      "categories": hit.beats})
        lines = [
            f"[{i}] {hit.title}",
            f"    type: {hit.doc_type}",
            f"    url: {hit.url}",
            f"    published: {provenance.citation()}",
        ]
        if provenance.caveat():
            lines.append(f"    CAVEAT: {provenance.caveat()}")
        if hit.doc_type == "photo_essay":
            lines.append("    NOTE: photo essay -- images with a short standfirst. "
                         "Do not summarise beyond the standfirst.")
        if hit.videos:
            lines.append(f"    video: {hit.videos[0]['url']}")
        lines.append("    passage: "
                     + " ".join(hit.passages)[:retrieve.CONTEXT_PASSAGE_CHARS])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)



# When the reader asks for a summary but nothing says WHICH piece -- no
# article page, no previous turn -- the honest answer is to ask. The
# alternative is what shipped for one afternoon: searching the archive for
# "summarise article", landing on whatever ranked, and announcing that
# Willow has not covered it. A question Will-O cannot answer should read as
# a question, not as a coverage gap.
def _headline_with(words: list[str]) -> str | None:
    """The newest headline holding every one of these words (or their root)."""
    roots = [retrieve._root(w) for w in words if w]
    if not roots:
        return None
    clause = " AND ".join("lower(title) LIKE ?" for _ in roots)
    with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
        row = conn.execute(
            f"SELECT title FROM documents WHERE {clause} AND url IS NOT NULL "
            f"ORDER BY published DESC LIMIT 1", [f"%{r}%" for r in roots]).fetchone()
    return row[0] if row else None


SUMMARY_NO_REFERENT = ("Which piece do you mean? Name it, or ask me about a "
                       "subject and I'll point you at the reporting.")
# The words of a summary request itself; anything else the reader wrote is
# the subject they want summarised.
_SUMMARY_FRAMING = {
    "summarise", "summarize", "summarised", "summarized", "summary", "summaries",
    "sum", "gist", "highlights", "key", "points", "main", "tldr", "brief",
    "briefly", "article", "articles", "piece", "story", "report", "post", "video",
    "give", "tell", "short", "quick", "nipe", "muhtasari", "makala", "habari",
    "please", "can", "could", "willow", "this", "that", "it",
}

# A request to explain a passage rather than to find reporting.
_EXPLAIN = re.compile(
    r"\b(what does (this|that|it) mean|what is meant by|explain (this|that|what)|"
    r"meaning of (this|that)|in (plain|simple) (words|english|terms)|"
    r"what do(es)? (they|he|she) mean)\b", re.I)


def build_user_turn(question: str, results: retrieve.Results,
                    page_unindexed_since: str | None = None,
                    summary_request: bool = False,
                    overview: bool = False,
                    definition: "definitions.Definition | None" = None,
                    piece: str = "") -> str:
    """The per-request half of the prompt.

    Kept separate from the system prompt so the stable text stays a cacheable
    prefix and only this varies.
    """
    parts = []

    if definition:
        parts.append(definitions.instruction(definition))

    if piece:
        # The reader chose ONE article -- usually by accepting a suggestion.
        # Asked "what has Willow published about <headline>?", the model
        # described what such a piece would cover ("explains breast cancer
        # types, early detection and care strategies"); the article, a
        # woman's fifteen-year wait for a diagnosis, says none of that, and
        # the answer was rightly withheld (2026-10-14).
        parts.append(
            f"IMPORTANT: the reader chose the piece \"{piece}\". Tell them what "
            "THIS piece reports: who is in it and what happened, in one or two "
            "sentences, using only its passage below. Do not describe what it "
            "'covers' or 'explains' in general terms, and do not add topics, "
            "advice or background it does not contain. If the reader asks "
            "what doctors or experts recommend, give ONLY the advice the piece "
            "itself attributes to them, close to the piece's own words, and "
            "name who gave it. Add no other medicines, warnings, or general "
            "health advice, however standard."
        )

    if page_unindexed_since:
        # The reader is looking at a Willow article that is newer than the
        # index. Without this the bot would answer "Willow has not reported on
        # that" about a piece the reader is currently reading -- not merely
        # unhelpful but false, and it undermines every other honest "not
        # covered" answer the system gives.
        parts.append(
            "IMPORTANT: the reader is on a Willow article that was published "
            f"after this index was last updated (index covers up to "
            f"{page_unindexed_since}). If their question is about the piece "
            "they are reading, do NOT say Willow has not covered it -- that is "
            "false and they can see it is false. Say plainly that the article "
            "is too recent to be in your index yet, that you are updated "
            "overnight, and that they can read it on the page they are on. "
            "Then offer help with anything else Willow has published."
        )

    if results.newsroom_words:
        # The reader's word and the newsroom's word for the same thing.
        # Retrieval alone was not enough here: handed articles about "Health
        # CS Aden Duale" for a question about the health "minister", the model
        # wrote "Willow has not covered who the minister of health is" and
        # then named him in the very next clause. The passages were right; the
        # model would not accept that they answered the question.
        pairs = "; ".join(
            "'{}' means '{}'".format(typed, canonical)
            for typed, canonical in list(results.newsroom_words.items())[:2])
        parts.append(
            "VOCABULARY: in this archive, " + pairs + ". Same thing, different "
            "word. Passages using the archive's word DO answer the reader's "
            "question -- answer it in their words. Do not say Willow has not "
            "covered it."
        )

    if _EXPLAIN.search(question or ""):
        # The reader pasted a passage and asked what it means. Restating it is
        # not an answer: measured 2026-10-13, asked to explain a sentence about
        # SHA registration, Will-O repeated it back almost word for word. The
        # explanation still has to come from Willow's reporting -- other
        # passages often define the very terms the quoted one assumes (CHPs,
        # Levels 2-4, means testing).
        #
        # First version measured too loose: it expanded "CHPs" as "community
        # health workers" where Willow writes "Community Health Promoters",
        # and added "check-ups" and "higher-level care may cost", neither in
        # anything it was shown. Explaining invites the model to fill gaps
        # from its own knowledge, so the instruction now forbids exactly the
        # three ways it did, and _screen() checks every sentence strictly.
        parts.append(
            "IMPORTANT: the reader quoted a passage and asked what it MEANS. "
            "Do not just restate it. Explain each unfamiliar term ONLY if a "
            "passage below explains it, and use the passage's own words for "
            "it -- copy an expansion exactly as written (for example, write "
            "out an acronym the way the passage writes it out). Do NOT add "
            "examples, consequences or costs that no passage states. If no "
            "passage explains a term, say plainly that Willow's reporting "
            "here does not define it."
        )

    if overview:
        # The reader asked what the newsroom has DONE on a subject, and the
        # archive holds several pieces. The honest answer is the shape of that
        # coverage, not one fact from whichever piece ranked first.
        #
        # The word budget goes on more articles, not more of any article: a
        # sentence each, which is less about every individual piece than a
        # normal answer gives. Spelling out "one fact per angle" is what keeps
        # it that way -- without it the model writes three sentences about the
        # top hit, which is the summary this system refuses to write.
        parts.append(
            "IMPORTANT: this reader asked what Willow has covered on a "
            "subject, and several pieces match. Give TWO OR THREE DISTINCT "
            "angles from DIFFERENT articles, one sentence each, with the date "
            "in the sentence and that article's full URL on its own line "
            "after it. COPY each URL character for character from the source "
            "list above -- do not build one out of the headline, and do not "
            "cite a piece that is not listed. Exactly one fact per angle -- "
            "never more, or you have written the article for them. Do not "
            "summarise any single piece. Plain text: no bullets, no bold, no "
            "numbered references."
        )
        # The allowed URLs again, as a flat list. Asked for three links at
        # once, the model started GUESSING slugs -- and a Willow slug is
        # guessable, so one invention landed on a real article that simply was
        # not in this search. check_citations() caught it and the whole answer
        # was withheld, which costs the reader a good answer to punish one bad
        # line. Restating the list is cheaper than losing the answer.
        parts.append(
            "The ONLY URLs you may cite, exactly as written:\n"
            + "\n".join(results.ordered_urls())
        )

    if summary_request:
        # The reader asked to be spared the article. They are getting one
        # finding and a link instead, and the client has already told them
        # why -- so the model must not apologise, explain, or hedge its way
        # into summarising anyway.
        parts.append(
            "IMPORTANT: the reader asked for a summary. Do NOT summarise. "
            "Give exactly ONE finding -- the single most striking fact in the "
            "passages, with its date -- then the link. Do not list other "
            "points. Do not explain that you are not summarising; that has "
            "already been said."
        )

    if results.corrected_terms:
        pairs = "; ".join(f"{typed!r} as {fixed!r}"
                          for typed, fixed in results.corrected_terms.items())
        fixed_words = ", ".join(results.corrected_terms.values())
        # Told, never applied silently. A reader who typed "tracoma" and gets
        # trachoma coverage back with no explanation cannot tell whether Willow
        # covers their subject or whether the bot quietly answered a different
        # question -- and if the correction is wrong, they have no way to see
        # that it happened.
        parts.append(
            f"NOTE: the reader's spelling was read as a near-miss for a word "
            f"Willow uses: {pairs}. The search used the corrected word, so "
            f"answer about {fixed_words}. Do NOT mention the correction "
            f"yourself -- the client says so above your answer."
        )

    if results.subject_thin:
        # Retrieval found the reader's words but the leading piece is not about
        # their subject. Left alone, the model writes up whatever the passages
        # DO cover as though it answered the question -- measured: "Trachoma in
        # Narok" returned a confident claim about TB stigma. Naming the gap is
        # the honest answer and still gives the reader somewhere to go.
        parts.append(
            "IMPORTANT: the passages below matched the reader's words, but the "
            "leading piece does not clearly cover the specific subject they "
            "asked about. Do NOT answer as though it does. Say plainly that "
            "Willow has not covered that specific subject, then say what the "
            "closest published piece IS about and give its link. Never present "
            "a fact about a different subject as the answer."
        )

    if results.translated_terms:
        terms = ", ".join(sorted(results.translated_terms))
        parts.append(
            f"NOTE: the reader wrote in Swahili or Sheng. These terms were "
            f"translated to search Willow's English coverage: {terms}. "
            f"Mention briefly that you searched the English coverage."
        )

    if not results.covered:
        parts.append(
            "IMPORTANT: Willow has NOT covered this subject. "
            f"Reason: {results.coverage_reason}. "
            "Say so plainly. Do not present the sources below as an answer to "
            "the question -- offer the closest published piece only as the "
            "nearest thing we have. You may say readers can suggest the story "
            "to Willow's newsroom, but give no link for that: the only links "
            "you may use are the ones listed below."
            # It said "point to the tips page" without giving the page, and
            # the model invented one; the URL check then withheld every such
            # answer ("bitcoin", "excema", 2026-10-21/22).
        )

    parts.append(f"Reader's question: {question}")
    parts.append("Sources you may use (and nothing else):\n\n" + build_context(results))
    return "\n\n".join(parts)


class Session:
    """One reader conversation.

    Holds the QuoteLedger, which is why sessions exist at all: the salami
    defence needs per-session state. Dies with the conversation by design --
    persisting it would mean building a profile of what each reader has read.
    """

    def __init__(self, use_classifier: bool = True) -> None:
        self.ledger = QuoteLedger()
        # Answers sent so far. The wave is a greeting, and a greeting works
        # once -- so the emoji policy needs to know which turn this is.
        self.turns = 0
        # Just enough to resolve a follow-up, and deliberately no more. NOT a
        # transcript: the conversation is never replayed into the model, so
        # this is two short strings rather than a history, and it dies with
        # the session like everything else here.
        self.last_question: str = ""
        # When the visit began, for the anonymous visit-length row written
        # when the session ends. See service/app.py _record_visit.
        self.started: float = time.time()
        self.last_titles: list[str] = []
        # This turn's retrieval, kept only long enough to build the follow-up
        # suggestion from the hits the answer did not lead with.
        self.last_results: "retrieve.Results | None" = None
        # The suggestion sent with the last answer, and the headline that
        # answer led with. Kept so /suggestion can rewrite the LABEL in better
        # words without re-running retrieval or changing what gets asked.
        self.last_suggestion: dict | None = None
        self.last_led_with: str = ""
        # Summary dodges already shown, so asking twice gets a new joke.
        self.dodges_used: list[int] = []
        self.use_classifier = use_classifier
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        if llm.provider() == "ollama":
            self.system_prompt += LOCAL_PROMPT_PATH.read_text(encoding="utf-8")

    def quick(self, question: str, page_url: str | None = None) -> Answer:
        """An answer with the model held back, for when the server is
        overloaded (willo/load.py). Same pipeline, same memory, same crisis
        and refusal screens -- with the intent classifier, itself a model
        call, replaced by the regex floor it already falls back to.

        What the reader gets: a cached answer if one exists (the full answer,
        checked when it was made), Willow's own definition for a definition
        question, the newest pieces for "what's latest", and otherwise the
        matching reporting as headlines, dates and links. Never "try again".
        """
        token = llm.model_off.set(True)
        saved = self.use_classifier
        self.use_classifier = False
        try:
            return self.ask(question, page_url=page_url)
        finally:
            self.use_classifier = saved
            llm.model_off.reset(token)

    def ask(self, question: str, dry_run: bool = False,
            page_url: str | None = None, exact: bool = False) -> Answer:
        """Run one reader question through the pipeline, then offer the next.

        A thin wrapper around _ask() so the suggestion is attached in ONE
        place. The pipeline returns from a dozen branches -- crisis, courtesy,
        refusal, recency, withheld, generated -- and adding this to each of
        them is how a feature ends up present on five paths and missing on the
        other seven.

        exact=True is "Search instead for ...": the reader overruled a
        spelling correction, so their words are searched as typed.
        """
        # Typos of everyday words ("teh", "waht", "artcle"), fixed silently
        # before anything reads the question. See willo/typos.py.
        if not exact:
            question = typos.fix_common(question)
        self._learn_spelling(question)
        token = retrieve.exact.set(exact)
        try:
            answer = self._ask(question, dry_run=dry_run, page_url=page_url)
        finally:
            retrieve.exact.reset(token)
        results = self.last_results
        self._unrecognised = ((results.unrecognised, time.time())
                              if results is not None and results.unrecognised else None)
        answer.corrected = dict(results.corrected_terms) if results is not None else {}

        # Never after a crisis reply. Someone who has just said they want to
        # die is not a reader to be moved along to the next article, and an
        # inviting "Dig into Willow's latest piece?" sitting under that
        # response would be the single worst thing this widget could show.
        if answer.kind == "crisis":
            return answer
        # Nor after a medical-advice refusal: an article offered in the box
        # under "I have a headache, what should I do?" points the reader at
        # reporting as though it answered the symptom (2026-10-14).
        if answer.kind == "refusal" and answer.intent == "medical_advice":
            answer.suggestion = None
            self.last_suggestion = None
            return answer

        # "Did you mean cancer?" when a reading was plausible but not certain
        # enough to search (willo/normalise.py). It takes the suggestion box:
        # one tap asks the corrected question. Google's second level.
        meant = self._did_you_mean(question, results)
        if meant:
            answer.suggestion = meant
            self.last_suggestion = meant
            return answer

        try:
            if answer.intent == "recency" and answer.citations:
                # A list of the newest pieces: go deeper into the first.
                # See suggest.deeper().
                lead = answer.citations[0]
                answer.suggestion = (suggest.deeper((answer.citation_titles or {}).get(lead, ""))
                                     or suggest.after_answer(None, answer.citations, page_url))
            elif answer.kind == "courtesy" and not self.last_question:
                # "Hello" before the reader has asked about anything: the
                # conversation has no subject yet, so offer the opening
                # question, not the key finding of the page they are on
                # (2026-10-14).
                answer.suggestion = suggest.opening(page_url)
            elif answer.kind == "courtesy" and self.last_titles:
                # "Thanks!" mid-conversation: carry on with what was being
                # discussed -- the next piece the last answer showed, or the
                # one it led with -- not the page they happen to be on.
                answer.suggestion = (
                    suggest.deeper(self.last_titles[1] if len(self.last_titles) > 1
                                   else self.last_titles[0])
                    or suggest.opening(page_url))
            else:
                answer.suggestion = suggest.after_answer(
                    self.last_results, answer.citations, page_url)
            self.last_suggestion = answer.suggestion
            self.last_led_with = (self.last_titles[0] if self.last_titles
                                  else "")
        except Exception as exc:
            # A missing suggestion is a blank input box. An exception here
            # would cost the reader an answer they had already earned.
            log.warning("suggestion unavailable: %s", exc)
        return answer

    def _did_you_mean(self, question: str, results) -> dict | None:
        """The suggestion for a reading only one judge backed, or None."""
        if results is None or not results.suggested_terms:
            return None
        fixed = question
        for typed, meant in results.suggested_terms.items():
            fixed = re.sub(rf"\b{re.escape(typed)}\b", meant, fixed, flags=re.I)
        if fixed == question:
            return None
        words = ", ".join(sorted(set(results.suggested_terms.values())))
        return {"label": f"Did you mean {words}?", "question": fixed,
                "kind": "did_you_mean", "terms": dict(results.suggested_terms)}

    def _learn_spelling(self, question: str) -> None:
        """Let readers teach Will-O their spellings. See learned_spelling.py.

        Two signals: the reader took a "Did you mean ...?" offer, or they
        re-asked within minutes using a known word that looks or sounds like
        one Will-O did not recognise last turn. Never raises.
        """
        try:
            offered = self.last_suggestion or {}
            if (offered.get("kind") == "did_you_mean"
                    and question.strip().lower() == offered.get("question", "").strip().lower()):
                for typed, meant in (offered.get("terms") or {}).items():
                    learned_spelling.accepted(typed, meant)
            previous = getattr(self, "_unrecognised", None)
            if previous:
                learned_spelling.observe(previous[0], previous[1], question)
        except Exception as exc:                 # noqa: BLE001
            log.warning("spelling learning skipped: %s", exc)

    def _ask(self, question: str, dry_run: bool = False,
             page_url: str | None = None) -> Answer:
        """Run one reader question through the whole pipeline."""
        # Cleared per question: a suggestion must come from THIS turn's
        # search, not the one before it.
        self.last_results = None

        # A new sitting starts with no conversation. See CONTEXT_IDLE_SECONDS.
        now = time.time()
        last_active = getattr(self, "last_active", None)
        if (self.last_question and last_active is not None
                and now - last_active > CONTEXT_IDLE_SECONDS):
            log.info("conversation context expired after %d s of quiet",
                     int(now - last_active))
            self.last_question = ""
            self.last_titles = []
            self.last_led_with = ""
            self.last_suggestion = None
        self.last_active = now

        # Layer -1: crisis. Never reaches retrieval or the model.
        crisis_response = crisis.handle(question)
        if crisis_response is not None:
            return Answer(text=crisis_response.text, kind="crisis",
                          intent=crisis_response.kind.value)

        # Layer 0a: courtesy. Runs before retrieval because the damage happens
        # IN retrieval: "Bye" matched "Bye Bye, Capsules: How to dump unused,
        # expired medications at home" on the literal word and handed a
        # departing reader five unrelated articles. Crisis runs first; a
        # message is never both.
        courtesy = smalltalk.handle(question)
        if courtesy is not None:
            picks = retrieve.recent(3) if courtesy.suggest_recent else []
            # Drafted, because a courtesy reply has no facts to get wrong and
            # a bot that says the same four words forever reads like a vending
            # machine. Screened anyway: asked this unsupervised, the model
            # added a stray emoji the policy forbids.
            text = _drafted(
                system=("You are Will-O, a guide to Willow Health Media's "
                        "published journalism. Reply to the reader in ONE "
                        "short, warm sentence. No emoji. No questions back. "
                        "Do not offer help you cannot give -- you only find "
                        "published articles. Plain text."),
                user=(f"The reader said: {question!r}. This is a "
                      f"{courtesy.kind.value} message. Reply."),
                fallback=courtesy.text,
                max_words=30,
            )
            if picks:
                text += "\n\nBefore you go, here is some of Willow's latest:"
            return Answer(
                text=text,
                kind="courtesy",
                intent=courtesy.kind.value,
                citations=[p["url"] for p in picks],
                citation_titles={p["url"]: p["title"] for p in picks},
            )

        # Layer 0c': a question about the archive itself ("How many stories
        # about cancer has Willow covered?"). Counted by code across the whole
        # index; the model only ever sees five passages. See willo/archive.py.
        counted = archive.answer(question)
        if counted:
            lead, groups = counted
            items = [i for g in groups for i in g["items"]]
            self.last_question = question
            self.last_titles = [i["title"] for i in items][:4]
            return Answer(text=lead, kind="topic", intent="find_coverage",
                          citations=[i["url"] for i in items],
                          citation_titles={i["url"]: i["title"] for i in items},
                          groups=groups)

        # Layer 0d: recency. Not a search -- "what is the latest article"
        # sent through retrieval looks for the WORD "latest", finds nothing
        # meaningful, and answers "Willow hasn't covered the latest article
        # specifically" while citing a video. The index knows which pieces are
        # newest; only the sentence introducing them is the model's to write.
        if recency.wants_recent(question):
            picks = retrieve.recent(recency.DEFAULT_LIMIT)
            # The newest piece by name, date and key finding, then its link;
            # the rest of the latest are listed beneath by the client. Code,
            # not the model: the drafted sentence ("Willow Health Media's
            # latest articles explore critical health issues facing mothers
            # and communities...") named no piece, no finding and no date,
            # which is the newsroom's rule for every answer (2026-10-22).
            text = recency.fallback_text(picks)
            if picks:
                newest = picks[0]
                when = _long_date(newest.get("published") or "")
                sentence = findings.key_sentence(newest["url"])
                text = (f"Willow's newest piece{', published ' + when if when else ''}, is "
                        f"\"{newest['title']}\".")
                if sentence:
                    text += f" It reports: “{sentence}”"
                    self.ledger.record(text, {newest["url"]: sentence})
                text += f"\n{newest['url']}"
                if len(picks) > 1:
                    text += "\n\nMore of Willow's latest is listed below."
            # Remembered like any other turn, so "tell me more about the
            # first one" or "what about the flu piece?" knows the list.
            self.last_question = "What has Willow published most recently?"
            self.last_titles = [p["title"] for p in picks][:4]
            return Answer(
                text=text,
                kind="recent",
                intent="recency",
                citations=[p["url"] for p in picks],
                citation_titles={p["url"]: p["title"] for p in picks},
            )

        # Layer 0e: resolve a follow-up into a standalone question, BEFORE
        # anything screens or searches it. "What about Meru?" carries no
        # subject of its own, and the coverage gate judging it on {meru} is
        # how a teenage-pregnancy conversation came back answering about TB.
        #
        # Crisis, courtesy and recency deliberately run on the reader's own
        # words above this: none of them is ever a follow-up, and a resolved
        # question would only blur them.
        asked = question
        self._own_words_masked = None     # set when a headline shown is named

        # A request to summarise is answered, but not with a summary: a
        # playful dodge, one finding, the link. See willo/dodges.py.
        # The regex catches the usual phrasings; the fine-tuned classifier
        # catches the rest ("give me the highlights", "nipe muhtasari").
        summary_request = followup.wants_summary(asked) or intent_model.says_summary(asked)

        # "Summarise the article" names no article, so code names it: the
        # piece the reader is reading, or failing that the one the last answer
        # LED WITH. This runs BEFORE the general resolver on purpose. The
        # resolver is a model call and on this phrasing it reliably echoes the
        # question back -- but when it does return something, it used to win,
        # and a resolved-but-vague question then went to search and came back
        # about a different article entirely. A deterministic referent is
        # better than a model guess here, so it goes first.
        if summary_request:
            # The CONVERSATION outranks the page. A reader sitting on an
            # article who has since asked about something else means the piece
            # the last answer showed them -- the one on screen they can
            # already read is the least likely thing they want summarised.
            # The page is the referent only on a first turn, when there is no
            # conversation to inherit from.
            # A subject the reader names outranks both: "Summarise the
            # article on Ebola in Kenya" was asked "Which piece do you mean?"
            # on a first turn (2026-10-22).
            named = [t for t in retrieve.content_terms(asked) if t not in _SUMMARY_FRAMING]
            target = ""
            if named:
                question = f"What has Willow published about {' '.join(named)}?"
                log.info("summary request names its subject: %r", named)
            elif self.last_titles:
                target = self.last_titles[0]
            if not named and not target and page_url and _is_willow_page(page_url):
                target = retrieve.title_for(page_url) or ""
            if named:
                pass
            elif target:
                question = f"What has Willow published about {target}?"
                log.info("summary request resolved to %r", target)
            else:
                # Nothing names the article: not on a Willow page, and no
                # previous turn to inherit from. Ask, rather than search for
                # the words "summarise the article" and report a coverage gap
                # about whatever happened to rank.
                log.info("summary request with no referent; asking which piece")
                return Answer(text=SUMMARY_NO_REFERENT, kind="courtesy",
                              intent="summary_no_referent")

        # A headline Will-O has just shown, named by its opening words: "Tell
        # me about the missed diagnosis" after a list holding "The Missed
        # Diagnosis: Journey of Kenya's Ebola Patient Zero". Read alone, it
        # was refused as medical advice (2026-10-22). Resolved by code to that
        # piece, the headline in quotation marks so the screens mask it and
        # judge only the reader's own words.
        elif (shown := _headline_shown(question, self.last_titles)):
            question = f"What has Willow published in \"{shown}\"?"
            log.info("question names a headline just shown: %r", shown)
            # The reader's own words are re-screened below; the headline's
            # words in them are Willow's, not a symptom ("diagnosis").
            shown_words = set(_TITLE_WORD.findall(shown.lower().replace("’", "'"))) - _TITLE_FILLER
            self._own_words_masked = re.sub(
                r"[A-Za-z0-9'’]+",
                lambda m: "" if m.group(0).lower().replace("’", "'") in shown_words else m.group(0),
                asked)

        # Layer 0e: resolve any OTHER follow-up into a standalone question,
        # BEFORE anything screens or searches it. "What about Meru?" carries
        # no subject of its own, and the coverage gate judging it on {meru} is
        # how a teenage-pregnancy conversation came back answering about TB.
        #
        # Crisis, courtesy and recency deliberately run on the reader's own
        # words above this: none of them is ever a follow-up, and a resolved
        # question would only blur them.
        elif followup.looks_like_followup(question):
            # The conversation first; on a first turn, the article the reader
            # is reading. "What do doctors recommend?" asked on the flu piece
            # means that piece -- searched alone, it was refused as medical
            # advice (2026-10-13).
            previous, offered = self.last_question, self.last_titles
            if not previous and page_url and _is_willow_page(page_url):
                title = retrieve.title_for(page_url) or ""
                if title:
                    previous = f"What has Willow published in \"{title}\"?"
                    offered = [title]
            if previous:
                resolved = followup.resolve(question, previous, offered)
                if resolved:
                    question = resolved

        # Layer 0: intent. Runs BEFORE retrieval so a medical question never
        # shares a context window with treatment articles.
        verdict_intent = None
        if self.use_classifier:
            # A question the code rewrote around a headline is classified with
            # the headline masked, like the screens below: classified whole,
            # 'What has Willow published in "The Missed Diagnosis: ..."?' was
            # medical advice (2026-10-22). The reader's own words are still
            # screened in full further down.
            to_classify = (re.sub(r"[\"“][^\"”]{8,240}[\"”]", "\"the article\"", question)
                           if asked != question else question)
            verdict = classifier.classify(to_classify)
            verdict_intent = verdict.intent
            # A bare topic names no person and asks for nothing, so it is a
            # search, whatever the classifier makes of a disease beside a
            # patient group: "Diarrhea in children." was refused as medical
            # advice on the newsroom test's first day (2026-10-21). The regex
            # floor still runs in screen_request and is not overruled.
            if (verdict_intent == Intent.MEDICAL_ADVICE and asked == question
                    and topics.is_bare_topic(asked)):
                log.info("bare topic %r: classifier said medical_advice; searching", asked)
                verdict_intent = Intent.FIND_COVERAGE
            if verdict.blocks_on_failure:
                return Answer(
                    text=("I can't answer that safely right now. The check that "
                          "screens questions is unavailable. Please try again shortly."),
                    kind="refusal", intent="classifier_unavailable")

        if asked != question:
            # A rewritten follow-up carries a headline the CODE inserted --
            # Willow's words, not the reader's. Screened with the headline in
            # it, "Tell me more about the first one" was refused as medical
            # advice because the headline read "15 years without answers & a
            # journey through breast cancer" (2026-10-14). The reader's own
            # words are still screened in full just below.
            masked = re.sub(r"[\"“][^\"”]{8,240}[\"”]", "\"the article\"", question)
            screening = screen_request(masked, classifier_intent=verdict_intent)
        else:
            screening = screen_request(question, classifier_intent=verdict_intent)
        if asked != question and not screening.blocked:
            # A rewritten follow-up is screened as rewritten AND as the reader
            # typed it. Naming the article makes "what do doctors recommend?"
            # a question about reporting -- correctly -- but "what should I
            # give my child?" must stay refused however it was rewritten.
            own_words = screen_request(self._own_words_masked or asked,
                                       classifier_intent=None)
            if own_words.blocked:
                screening = own_words

        # Layer 1: retrieval. Skipped entirely where a refusal forbids it.
        results = None
        if not (screening.redirect and not screening.redirect.allow_retrieval):
            results = retrieve.search(question, limit=5)

        # The policy module's sets decide what refuses, and nothing else does.
        # This used to name BULK_TEXT, FORECAST and RANKING itself, so
        # emptying SOFT_LIMITS in policy.py would have left all three still
        # refusing from here -- two lists claiming to be the policy, and the
        # one people edit not being the one that runs.
        if screening.blocked or screening.intent in SOFT_LIMITS:
            return Answer(
                text=(dodges.medical(bool(page_url and _is_willow_page(page_url)),
                                     self.dodges_used, _newest_piece())
                      if screening.intent == Intent.MEDICAL_ADVICE
                      else render_redirect(screening.redirect, results)),
                kind="refusal",
                intent=screening.intent.value,
                citations=[h.url for h in (results.hits[:3] if results else [])],
                citation_titles=results.titles() if results else {},
            )

        assert results is not None

        # Remember this turn's subject NOW, not only after a generated
        # answer. The memory used to be written at the very end of the
        # success path, so a withheld or not-covered answer erased the
        # conversation: "Has Willow covered teenage pregnancy in Narok?" was
        # withheld, and "What about Meru?" then had nothing to attach to
        # (2026-10-13). A generated answer refines last_titles below, putting
        # first the piece it actually led with.
        self.last_question = question
        self.last_titles = [results.titles().get(u, "")
                            for u in results.ordered_urls()][:4]
        # And the results, for the next suggestion: a withheld answer returns
        # before the end of this method, and with no results its suggestion
        # fell back to "What's the latest article by Willow?" -- back to the
        # start of a conversation the reader was in the middle of.
        self.last_results = results

        # Does the index hold the page the reader is actually looking at?
        # Checked here rather than in the client so the answer can be shaped by
        # it, and so a client that forgets to send page_url simply loses the
        # nicety rather than behaving differently.
        page_indexed = True
        unindexed_since = None
        if page_url and _is_willow_page(page_url):
            page_indexed = retrieve.is_indexed(page_url)
            if not page_indexed:
                unindexed_since = retrieve.indexed_through()
                log.info("reader is on an unindexed page: %s", page_url)

        # A definition question: Willow's own definition, found by code, or
        # an honest "not explained" -- never a textbook answer from the
        # model's memory. See willo/definitions.py.
        self._definition = None
        self._defining = False
        # Read by _fallback(): a withheld summary still gets a dodge.
        self._summary = summary_request
        term = (definitions.term_of(asked)
                if screening.intent == Intent.DEFINITION or verdict_intent is None
                else None)
        english = definitions.english_for(term) if term else None
        if english:
            # Swahili term: search, define and answer on the English one.
            results = retrieve.search(f"What is {english}?", limit=5)
            self._term = f"{term} ({english})"
            term = english
        else:
            self._term = definitions.display(term, results.corrected_terms) if term else None
        if term:
            self._defining = True
            self._definition = definitions.find(term, results, results.corrected_terms)
            if self._definition and english:
                self._definition.term = self._term    # "kifua kikuu (tuberculosis)"
            # "Not explained" only when not one of the term's words appears in
            # the reporting found. A term Willow uses in other words gets a
            # normal answer, checked strictly, rather than a false "not
            # covered" (2026-10-14 simulation).
            if (self._definition is None
                    and not definitions.mentioned(term, results, results.corrected_terms)
                    and not definitions.touched(term, results, results.corrected_terms)):
                log.info("definition: %r is in no retrieved piece", term)
                return Answer(text=definitions.not_covered(self._term), kind="not_covered",
                              intent=screening.intent.value,
                              coverage_reason="term not in Willow's reporting")
            # Willow's own definition, found by code: quoted with its link, by
            # code. The model only ever added risk here -- told it might add
            # one sentence of context, it paraphrased the definition ("SHA
            # uses means testing to calculate...") and was withheld twice
            # running (2026-10-22). Instant, and nothing to withhold.
            d = self._definition
            if d is not None and not dry_run:
                if d.kind == "expansion":
                    text = (f"Willow's reporting writes {self._term or d.term} out as "
                            f"\"{d.sentence}\", in \"{d.title}\".\n{d.url}")
                else:
                    text = (f"\"{d.sentence}\"\nThat is how Willow's reporting explains "
                            f"it, in \"{d.title}\".\n{d.url}")
                if results.corrected_terms:
                    shown = ", ".join(sorted(set(results.corrected_terms.values())))
                    text = f"Showing results for {shown}.\n\n{text}"
                self.ledger.record(text, results.sources())
                return Answer(text=text, kind="generated", intent=screening.intent.value,
                              citations=[d.url], citation_titles={d.url: d.title},
                              page_indexed=page_indexed)
            # Willow uses the term but never explains it: say so, and list the
            # pieces that use it. Code, not the model -- with no definition to
            # quote, the model wrote "Willow has not covered stockouts", which
            # it has, many times (2026-10-22).
            if self._definition is None and not dry_run:
                using = definitions.pieces_using(term, results, results.corrected_terms)
                # The glossary's equivalents count: "kifua kikuu" is searched
                # as "tuberculosis", and Willow's headlines say "TB".
                for alt in sorted(english_equivalents().get(term.lower(), ())):
                    if using:
                        break
                    using = definitions.pieces_using(alt, results, results.corrected_terms)
                if using:
                    lines = [f"Willow's reporting uses the term {self._term or term}, but I "
                             "couldn't find where it explains what it means. These pieces use it:"]
                    lines += [f"- {h.title}\n  {h.url}" for h in using[:3]]
                    return Answer(text="\n".join(lines), kind="not_covered",
                                  intent=screening.intent.value,
                                  coverage_reason="term used but not explained",
                                  citations=[h.url for h in using[:3]],
                                  citation_titles={h.url: h.title for h in using[:3]})

        # A bare topic Willow has covered -- "Cholera in Nairobi" -- gets a
        # reading list: the latest pieces about it, newest first, and related
        # stories. Code-written, so it needs no model and cannot misquote.
        # See willo/topics.py.
        bare_topic = (asked == question and not summary_request and not self._defining
                      and not dry_run
                      and screening.intent in (Intent.FIND_COVERAGE, Intent.OTHER)
                      and topics.is_bare_topic(asked))
        # The same for a full question whose subject the archive never uses:
        # "What has Willow reported about bitcoin?" went to the model, which
        # wrote "Willow hasn't covered bitcoin" once per search hit, each with
        # an unrelated "closest piece" (2026-10-23).
        if (not bare_topic and not results.covered and not summary_request
                and not self._defining and not dry_run and asked == question
                and screening.intent in (Intent.FIND_COVERAGE, Intent.OTHER)):
            subjects = [t for t in retrieve.content_terms(asked) if t not in archive._FRAMING]
            if subjects:
                with closing(sqlite3.connect(retrieve.DB_PATH)) as conn:
                    unused = not any(retrieve.term_frequencies(conn, subjects).values())
                if unused:
                    return Answer(text=(f"Willow hasn't reported on {archive._as_typed(asked, subjects)}. "
                                        "Everything Willow publishes is at willowhealthmedia.org."),
                                  kind="not_covered", intent=screening.intent.value,
                                  coverage_reason=results.coverage_reason, page_indexed=page_indexed)
        if bare_topic and not results.covered:
            # Nothing to list, and nothing for the model to add: asked to
            # write "not covered", it invented a link to cite instead and the
            # answer was withheld ("bitcoin", 2026-10-21).
            return Answer(text=(f"Willow hasn't reported on {asked.strip().rstrip('.?!')}. "
                                "Everything Willow publishes is at willowhealthmedia.org."),
                          kind="not_covered", intent=screening.intent.value,
                          coverage_reason=results.coverage_reason, page_indexed=page_indexed)
        if bare_topic:
            listing = topics.browse(question, results)
            if listing:
                text = listing.lead
                if results.corrected_terms:
                    shown = ", ".join(sorted(set(results.corrected_terms.values())))
                    text = f"Showing results for {shown}.\n\n{text}"
                self.last_titles = [t for t in listing.titles().values()][:4]
                return Answer(text=text, kind="topic", intent=screening.intent.value,
                              citations=listing.urls(), citation_titles=listing.titles(),
                              groups=listing.groups, page_indexed=page_indexed)

        # A summary request: the newsroom's dodge, the piece's key finding in
        # the model's own words (_summary_teaser, checked against that piece
        # alone), the link, and related pieces beneath. Willow's own sentence,
        # quoted, only when the teaser cannot pass the checks (2026-10-23).
        if summary_request and not dry_run and results.covered and results.hits:
            # The piece the reader named leads: of the top five, the one
            # whose headline holds most of their words. "Summarise the piece
            # on Rwanda's healthcare" led with the Rwanda Ebola piece, with
            # "Fixing Kenya's Healthcare: What Rwanda got right" fifth
            # (2026-10-23).
            named = [t for t in retrieve.content_terms(asked) if t not in _SUMMARY_FRAMING]
            def _in_title(hit):
                title = retrieve._fold(hit.title or "").lower()
                return sum(1 for t in named if t in title or retrieve._root(t) in title)
            best = max(results.hits[:5], key=_in_title)
            if named and _in_title(best) < len(named):
                # Not in the top five at all: look the headline up. Search
                # ranked "Fixing Kenya's Healthcare: What Rwanda got right"
                # fifth on one run and sixth on the next (2026-10-23).
                titled = _headline_with(named)
                if titled:
                    found = retrieve.search(titled, limit=5)
                    if found.covered and found.hits and _in_title(found.hits[0]) > _in_title(best):
                        results, best = found, found.hits[0]
            if named and _in_title(best) > _in_title(results.hits[0]):
                results = dataclasses.replace(
                    results, hits=[best] + [h for h in results.hits if h is not best])
            # The newsroom's order (2026-10-23): the witty line, the key
            # finding in the model's own words, the link to the piece, then
            # other pieces on the same subject beneath.
            teaser = self._summary_teaser(question, results)
            if teaser:
                draft, piece = teaser
                related = [u for u in results.ordered_urls() if u != piece]
                self.last_titles = [results.titles().get(piece, "")]
                return Answer(text=dodges.wrap(draft, "", self.dodges_used), kind="generated",
                              intent=screening.intent.value,
                              citations=[piece] + related, citation_titles=results.titles())
            body, sentence = findings.fallback_text(results, question)
            if sentence and not self.ledger.would_exceed(body, results.sources()):
                self.ledger.record(body, results.sources())
                return Answer(text=dodges.wrap(body, "", self.dodges_used), kind="generated",
                              intent=screening.intent.value,
                              citations=results.ordered_urls(), citation_titles=results.titles())

        # Layer 2: generation.
        #
        # An overview answer, when the reader asked about a body of work AND
        # the archive actually holds one. Both halves are required: coverage-
        # shaped phrasing with two articles behind it would promise angles
        # that do not exist, which is how a bot starts inventing them.
        # A question that names a piece by its headline is about THAT piece.
        # "What has Willow published about <headline>?" -- the question every
        # suggestion sends -- matched the overview pattern, so a reader who
        # chose one article got three, and three times the claims to verify
        # (2026-10-14).
        names_a_piece = retrieve.names_a_headline(question, results)
        wants_shape = (overview.wants_overview(asked)
                       and overview.available(results)
                       and not summary_request
                       and not names_a_piece)
        user_turn = build_user_turn(question, results, unindexed_since,
                                    summary_request=summary_request,
                                    overview=wants_shape,
                                    definition=self._definition,
                                    piece=retrieve.headline_named(question, results))
        if dry_run:
            # Kept for training/preference/sample_pairs.py, which drafts and
            # judges answers for this exact prompt outside the reader path.
            self._prepared = {"question": question, "results": results,
                              "user_turn": user_turn, "overview": wants_shape}
            return Answer(text=user_turn, kind="dry_run",
                          intent=screening.intent.value,
                          coverage_reason=results.coverage_reason,
                          citations=results.ordered_urls(),
                          citation_titles=results.titles(),
                          videos=results.videos())

        # Layer 3 inputs, needed by the cache as well as by the checks.
        sources = results.sources()
        word_cap = (MAX_OVERVIEW_WORDS if wants_shape else MAX_ANSWER_WORDS)

        # The answer cache. Everything above -- crisis, the classifier, the
        # refusal policy, retrieval -- has run, so a cached answer can never
        # skip a safety gate. Only generation and its checks are skipped, for
        # a question whose every input matches one already answered. See
        # willo/answer_cache.py.
        cache_key = answer_cache.key(MODEL, self.system_prompt, question, user_turn)
        held = _WITHHELD.get(cache_key)
        if held and held[0] > time.time():
            # This exact question was withheld within the hour; asking the
            # model again would spend 30 s of GPU to reach the same links.
            return dataclasses.replace(held[1])
        produced = self._from_cache(cache_key, sources, question)
        if produced is None:
            # One generation per question in flight: a reader asking the same
            # thing a moment later waits here, then finds it cached.
            with answer_cache.generating(cache_key):
                produced = self._from_cache(cache_key, sources, question)
                if produced is None:
                    started = time.perf_counter()
                    produced = self._produce(user_turn, question, asked, results,
                                             screening, wants_shape, sources,
                                             word_cap)
                    if isinstance(produced, Answer):
                        if produced.kind == "withheld" and not llm.model_off.get():
                            # Held for an hour, not cached for a week: the
                            # links are safe to repeat, and an hour is long
                            # enough to spare the GPU through a traffic peak
                            # but short enough that a later attempt can still
                            # produce the written answer (2026-10-14: the
                            # newest piece was withheld during warming, and
                            # the next reader paid 29 s to get the same links).
                            if len(_WITHHELD) >= 2000:
                                _WITHHELD.pop(next(iter(_WITHHELD)))
                            _WITHHELD[cache_key] = (time.time() + WITHHELD_HOLD_SECONDS,
                                                    dataclasses.replace(produced))
                        return produced
                    answer_cache.put(cache_key, produced[0], reasoned=produced[3],
                                     gen_ms=int((time.perf_counter() - started) * 1000))
        text, usage, regenerated, think, from_cache = produced

        # Markdown the model wrote but no client renders. Applied before the
        # emoji policy so the two normalisations run in one place, and after
        # the checks so removing an asterisk can never change a verdict.
        text = strip_markdown(text)
        # House style: no em or en dashes. The model copied "Yes — Willow
        # reported" from its own prompt's example in about 15 logged answers
        # (history mining, 2026-10-22); the prompt is fixed, and this makes
        # it true regardless. A comma, never a hyphen, takes the dash's place.
        # Between numbers it is a range: "aged 15–19" reads "aged 15 to 19".
        text = re.sub(r"(\d)\s*[–—]\s*(\d)", r"\1 to \2", text)
        text = re.sub(r"\s*[–—]\s*", ", ", text)
        # One "hasn't covered" is the answer; the model repeated it once per
        # passage, each with another "closest piece" (bitcoin, 2026-10-23).
        if not results.covered:
            blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
            if len(blocks) > 1 and all("hasn't covered" in b for b in blocks):
                text = blocks[0]

        # Emoji policy, enforced rather than requested. The prompt already
        # states the rules; this makes them true. Repairs rather than rejects,
        # and logs what it changed -- if it is constantly fixing the same
        # thing, the prompt needs work and silent repair would hide that.
        text, emoji_notes = emoji.normalise(
            text,
            kind="generated" if results.covered else "not_covered",
            first_message=self.turns == 0,
        )
        if emoji_notes:
            log.info("emoji policy applied: %s", "; ".join(emoji_notes))

        # The spelling notice is assembled here rather than generated, for the
        # same reason the refusal copy is: asked for in the prompt, the model
        # produced it once and silently dropped it the next time, which leaves
        # a reader reading about a subject they did not type with no sign that
        # anything was changed. Added AFTER the output checks so it cannot push
        # a legitimate answer over the length cap.
        # After the emoji policy, which governs what the model writes: the
        # dodge's emoji are the newsroom's own lines. Before the spelling
        # notice, so "Showing results for..." still comes first.
        if summary_request:
            led = _first_link(text)
            text = dodges.wrap(text, results.titles().get(led, ""), self.dodges_used)

        if results.corrected_terms:
            shown = ", ".join(sorted(set(results.corrected_terms.values())))
            text = f"Showing results for {shown}.\n\n{text}"

        # Remember just enough to resolve the NEXT follow-up. The resolved
        # question is stored, not the reader's shorthand, so a chain of them
        # ("what about Meru?" then "and Kisumu?") keeps its subject instead of
        # decaying one turn at a time.
        self.last_question = question
        # last_titles[0] must be the piece THIS ANSWER LED WITH, because that
        # is the only thing "the article" can mean to someone who has just
        # read it. Rank order is the fallback, not the answer: the top hit and
        # the piece the prose chose to link are often different, and the whole
        # context bug was the memory pointing at one while the reader meant
        # the other.
        titles = results.titles()
        ordered = results.ordered_urls()
        led_with = _first_link(text)
        if led_with in titles:
            ordered = [led_with] + [u for u in ordered if u != led_with]
        self.last_titles = [titles.get(u, "") for u in ordered][:4]
        # For the "read something else" suggestion, which needs the hits the
        # answer did NOT lead with.
        self.last_results = results
        # The same order goes to the reader. A citation list whose first entry
        # is not the piece the answer just linked reads like a different
        # answer's sources.

        # Only charge the ledger for an answer that is actually sent.
        self.ledger.record(without_reader_quote(text, question), sources)
        self.turns += 1

        return Answer(
            text=text,
            kind="generated" if results.covered else "not_covered",
            intent=screening.intent.value,
            page_indexed=page_indexed,
            citations=ordered,
            citation_titles=results.titles(),
            videos=results.videos(),
            coverage_reason=results.coverage_reason,
            regenerated=regenerated,
            reasoned=think,
            cached=from_cache,
            usage=usage,
        )

    def _from_cache(self, cache_key: str, sources: dict, question: str = ""):
        """A cached answer this reader may receive, or None.

        The quote budget is per reader, so it is checked here even though the
        answer passed every check when first produced: a reader must not be
        able to rebuild an article from cached answers any more than from
        fresh ones. A hit that would exceed it is treated as a miss.
        """
        entry = answer_cache.get(cache_key)
        if entry is None:
            return None
        if self.ledger.would_exceed(without_reader_quote(entry.text, question), sources):
            log.info("cache hit refused: over this reader's quote budget")
            return None
        log.info("answer served from cache (hit %d, saved ~%d s)",
                 entry.hits, entry.gen_ms // 1000)
        return entry.text, None, False, entry.reasoned, True

    def _produce(self, user_turn: str, question: str, asked: str,
                 results: "retrieve.Results", screening, wants_shape: bool,
                 sources: dict, word_cap: int):
        """Generate, check, retry once. The expensive part, and the part cached.

        Returns (text, usage, regenerated, reasoned, False) for an answer that
        passed every check, or an Answer to send as it is -- withheld, or the
        model unreachable -- which is never cached.
        """
        # Reason only where there is something to work out. See
        # willo/reasoning.py: a name or a finding needs none, and spending
        # 15-80 s of GPU on it is what capped the service at ~130 answers an
        # hour.
        think, think_why = reasoning.needs_reasoning(
            asked, results, screening.intent.value, wants_shape)
        log.info("reasoning %s: %s", "on" if think else "off", think_why)
        if llm.model_off.get():
            # Shedding load (see willo/load.py and quick()): no model answer,
            # but not nothing. A definition the code already found is quoted
            # as it stands -- it is Willow's own sentence, with its link -- and
            # anything else gets the reporting itself, at once.
            d = getattr(self, "_definition", None)
            if d is not None and d.kind == "definition":
                text = f"Willow's reporting explains it this way: \"{d.sentence}\"\n{d.url}"
            elif d is not None:
                text = (f"Willow's reporting writes {d.term} out as \"{d.sentence}\".\n{d.url}")
            elif not results.covered:
                # Never a list of unrelated pieces dressed as an answer.
                text = ("I couldn't find Willow reporting on that. Everything "
                        "Willow publishes is at willowhealthmedia.org.")
            else:
                lines = ["Lots of readers are asking Will-O right now, so here is "
                         "Willow's reporting on that straight away:"]
                for hit in results.hits[:3]:
                    when = f" ({hit.published})" if hit.published else ""
                    lines.append(f"- {hit.title}{when}\n  {hit.url}")
                text = "\n".join(lines)
            return Answer(text=text, kind="quick", intent=screening.intent.value,
                          citations=results.ordered_urls(),
                          citation_titles=results.titles(), videos=results.videos())

        # The archive tools travel in the same call (willo/tools.py): the
        # model answers from the passages or asks for a tool, and a tool's
        # answer is written by code from the archive. A call that fails the
        # tool checks is dropped and the model asked again without tools.
        text, usage, error, call = self._generate_or_tool(user_turn, think)
        if call and not error:
            done = tools.execute(call, asked, self.dodges_used)
            if done:
                log.info("answered by tool %s", done.tool)
                return Answer(text=done.text, kind=done.kind, intent=screening.intent.value,
                              citations=done.citations, citation_titles=done.titles,
                              groups=done.groups)
            text, usage, error = self._generate(user_turn, think=think)
        if error:
            # The model could not be reached: Ollama down, restarting or
            # updating itself. Not a verdict on the answer, so it is NOT
            # "withheld" -- withheld answers are held for an hour, and on
            # 2026-10-22 an Ollama self-update made every reader asking for
            # the same summary get "I can't reach my systems" for that hour,
            # long after the model was back. And not a dead end: the
            # reporting is still here, so the reader gets it as links.
            log.warning("model unreachable, answering with links: %s", error)
            if results.covered and results.hits:
                lines = ["Will-O's writing model is restarting, so here is Willow's "
                         "reporting on that straight away:"]
                for hit in results.hits[:3]:
                    when = f" ({hit.published})" if hit.published else ""
                    lines.append(f"- {hit.title}{when}\n  {hit.url}")
                text = "\n".join(lines)
            else:
                text = ("Will-O's writing model is restarting. Everything Willow "
                        "publishes is at willowhealthmedia.org in the meantime.")
            return Answer(text=text, kind="quick", intent=screening.intent.value,
                          citations=results.ordered_urls() if results.covered else [],
                          citation_titles=results.titles() if results.covered else {},
                          violations=[error])

        check = self._screen(text, sources, results, word_cap, question)
        regenerated = False

        # A draft held only for borrowing the article's wording, or for
        # length, is a good answer badly phrased: it gets one quick rewrite
        # in the model's own words. Quoting Willow's sentence is the last
        # resort, not the default (the newsroom, 2026-10-22): "What
        # strategies did Rwanda share with Kenya?" had a draft naming the
        # strategies, held for a 17-word run of the article's list, and the
        # reader got a quoted sentence that named none of them.
        rephrase_only = (not check.ok and bool(check.violations) and all(
            v.startswith(("verbatim run of", "answer is ")) or re.match(r"\d+ words \(limit", v)
            for v in check.violations))

        if (not check.ok and not RETRY_WITHHELD and not load.shedding()
                and not rephrase_only):
            # Not retried, by default since 2026-10-22: the reasoned retry
            # took 25-40 s (profiled: the slowest thing Will-O does), and the
            # reader now gets the piece's key finding in Willow's own words
            # instead (findings.py), which the newsroom marked good. The
            # draft is kept for preference training; the overnight pair run
            # does the retries. WILLO_RETRY_WITHHELD=1 restores them.
            log.warning("answer withheld, not retried: %s", check.violations)
            draft_pairs.save(asked, self.system_prompt, user_turn, text, check.violations, None)
            return Answer(text=self._fallback(results), kind="withheld",
                          intent=screening.intent.value,
                          violations=check.violations,
                          citations=results.ordered_urls(),
                          citation_titles=results.titles())

        if not check.ok and load.shedding():
            # Readers are queueing. The retry is the slowest thing Will-O
            # does -- a reasoned second draft, 30-45 s on the 8GB card -- and
            # under load it holds a slot others are waiting for. This reader
            # gets the reporting as links now; the queue moves. Measured
            # 2026-10-14: the two retried answers in an eight-reader burst took
            # 53 and 64 s and ended as links anyway.
            log.warning("answer withheld, not retried (readers queueing): %s",
                        check.violations)
            return Answer(text=self._fallback(results), kind="withheld",
                          intent=screening.intent.value,
                          violations=check.violations,
                          citations=results.ordered_urls(),
                          citation_titles=results.titles())

        if not check.ok:
            log.warning("answer withheld: %s", check.violations)
            regenerated = True
            # The retry ALWAYS reasons. Measured 2026-10-09: answering
            # without reasoning saved only ~3 s on a simple question, but the
            # model strayed from the passages more, failed the grounding check,
            # and two answers that passed cleanly WITH reasoning were withheld
            # without it -- after 47-62 s of failed attempts. Reasoning keeps an
            # answer on its sources, not just its sums. So: fast first, and
            # only an answer that has already failed pays for the slow path.
            # A rewrite in other words needs no reasoning: about 5 s, where
            # the reasoned retry took 25 to 40.
            think = not rephrase_only or RETRY_WITHHELD
            repair = check.repair_instruction
            if rephrase_only:
                repair += ("\n\nExplain what the piece found in your own words. Do not "
                           "copy any run of the article's sentences or lists; describe "
                           "them plainly instead.")
            repaired, usage2, error2 = self._generate(think=think, user_turn=
                user_turn + "\n\n" + repair
            )
            if not error2:
                recheck = self._screen(repaired, sources, results,
                                       word_cap, question)
                # Both drafts, for preference tuning (willo/draft_pairs.py;
                # off unless the newsroom test turns it on).
                draft_pairs.save(asked, self.system_prompt, user_turn, text,
                                 check.violations, repaired if recheck.ok else None)
                if recheck.ok:
                    text, usage, check = repaired, usage2, recheck
                else:
                    # Two failures is not bad luck. Fall back to fixed copy
                    # rather than trying again -- a third attempt on the same
                    # context tends to fail the same way.
                    return Answer(
                        text=self._fallback(results),
                        kind="withheld", intent=screening.intent.value,
                        violations=recheck.violations, regenerated=True,
                        reasoned=True,
                        citations=results.ordered_urls(),
                        citation_titles=results.titles())
            else:
                return Answer(text=self._fallback(results), kind="withheld",
                              intent=screening.intent.value,
                              violations=check.violations, regenerated=True)

        return text, usage, regenerated, think, False

    def _fallback(self, results: retrieve.Results) -> str:
        """Fixed copy for when generation cannot be made to pass the checks.

        Still follows the house pattern: it hands the reader something.
        """
        term = getattr(self, "_term", None)
        if getattr(self, "_defining", False) and term:
            # A definition the checks would not pass is one Willow does not
            # give: the model reached past the passages for it. Say so, and
            # list only pieces that USE the term -- the ones a reader can
            # learn it from in context (2026-10-13: DALY, stockout).
            using = definitions.pieces_using(term, results, results.corrected_terms)
            if using:
                lines = [f"Willow's reporting uses the term {term}, but I couldn't "
                         "find where it explains what it means. These pieces use it:"]
                for hit in using[:3]:
                    lines.append(f"- {hit.title}\n  {hit.url}")
                return "\n".join(lines)
        if getattr(self, "_summary", False) and results.hits:
            # The agreed format even when the model's finding was withheld:
            # a dodge, the piece's key finding in Willow's own words, the push
            # to read on, the link (the newsroom's ask, 2026-10-22).
            body, sentence = findings.fallback_text(results, self.last_question)
            if sentence and not self.ledger.would_exceed(body, results.sources()):
                self.ledger.record(body, results.sources())
                return dodges.wrap(body, "", self.dodges_used)
            return dodges.without_finding(results.hits, self.dodges_used)
        if not results.covered:
            # Not covered, and the model's "not covered" did not pass (it
            # tends to invent a tips-page link to point to). Say it plainly:
            # "I can point you to the reporting" is wrong when there is none
            # ("bitcoin", "excema", 2026-10-21/22).
            lines = ["I couldn't find Willow reporting on that."]
            if results.hits:
                lines[0] += " The closest published piece is:"
                lines.append(f"- {results.hits[0].title}\n  {results.hits[0].url}")
            return "\n".join(lines)
        # Willow's own key sentence, quoted, dated and linked: the finding the
        # withheld answer was meant to give. A bare list of links here was the
        # newsroom's "terrible" example ("How did Rwanda handle Ebola
        # better?", 2026-10-22). Charged to the quote budget like any quote;
        # past the budget, the links alone.
        # last_question is the resolved question, so a summary request is
        # matched against the headline it named.
        text, sentence = findings.fallback_text(results, self.last_question)
        if sentence and not self.ledger.would_exceed(text, results.sources()):
            self.ledger.record(text, results.sources())
            return text
        # No quote on the reader's subject: say so, and list only pieces whose
        # headline names it. Off-subject links dressed as an answer were the
        # newsroom's "terrible" examples (2026-10-22, 2026-10-23).
        subjects = [t for t in retrieve.content_terms(self.last_question)
                    if t not in findings._NOT_SUBJECTS]
        on_subject = [h for h in results.hits[:5]
                      if any(t in (h.title or "").lower() or retrieve._root(t) in (h.title or "").lower()
                             for t in subjects)]
        if not on_subject:
            return "I couldn't find a clear answer to that in Willow's reporting."
        lines = ["I couldn't find a clear answer to that in Willow's reporting. "
                 "These pieces come closest:"]
        for hit in on_subject[:3]:
            lines.append(f"- {hit.title}\n  {hit.url}")
        return "\n".join(lines)

    def _screen(self, text: str, sources: dict, results: "retrieve.Results",
                word_cap: int, question: str) -> CheckResult:
        """Every output check, cheapest first.

        The deterministic checks run before grounding because grounding costs
        a model call, and an answer that already fails on length or a
        fabricated URL is going to be regenerated anyway. Grounding only runs
        on an answer that has passed everything else.
        """
        # A definition the code found and handed over may be quoted: masked
        # from the verbatim check the way a passage the reader pasted is.
        # One sentence, at most MAX_DEFINITION_WORDS, and still charged to the
        # session's quote budget when the answer is sent.
        defined = getattr(self, "_definition", None)
        permitted = question + ("\n" + defined.sentence if defined else "")
        # Headlines may be quoted -- "in 'The Price of Protection'" -- and
        # sources() strips them, so the misquote check is told them here.
        permitted += "\n" + "\n".join(results.titles().values())
        check = screen_response(text, sources, results.allowed_urls,
                                self.ledger, max_words=word_cap,
                                question=permitted)
        if not check.ok:
            return check
        # Judged against what the model actually saw, headlines included --
        # not `sources`, which strips headlines for the verbatim check.
        # Definition questions are judged strictly: a definition names no one
        # and claims no cost, so neither strict path ran, and textbook
        # definitions of CHP and DALY went out unchecked (2026-10-13).
        # A count of Willow's own pieces, checked against the archive (the
        # tool layer's rule, applied to the model's prose too).
        wrong_count = archive.check_claim(text, question)
        if wrong_count:
            return CheckResult(ok=False, violations=[wrong_count], repair_instruction=(
                "Your previous answer stated how many pieces Willow has published, "
                "and the archive disagrees. Do not state a count of Willow's pieces; "
                "answer from the passages only."))
        problems = grounding.check(text, results.as_seen(), question,
                                   strict_all=bool(_EXPLAIN.search(question or ""))
                                   or getattr(self, "_defining", False))
        if not problems:
            return check
        return CheckResult(
            ok=False,
            violations=problems,
            repair_instruction=(
                "Your previous answer said things Willow's articles do not "
                "say. " + "; ".join(problems) + ". Rewrite it using ONLY what "
                "the passages state. Do not add detail, context, or "
                "characterisation, and say nothing about any person that the "
                "passages do not say about them. Put each fact directly "
                "before the link to the piece that states it: a cost, who "
                "qualifies, or how something is treated is checked against "
                "the piece its link points to, so a fact from a second "
                "piece needs its own sentence and that piece's link."),
        )

    def _summary_teaser(self, question: str, results: retrieve.Results
                        ) -> tuple[str, str] | None:
        """(finding and link, the piece's URL) for the summary dodge, or None.

        The newsroom's ask (2026-10-23): the finding of THE ARTICLE, phrased
        to make the reader want the rest, never a retelling and never the
        article's own sentence. So the model is shown that one piece alone,
        and the teaser is held to every output check against it: borrowed
        wording, figures, claims the piece does not make. A teaser that
        fails gets one rewrite if only its wording was wrong; otherwise the
        caller quotes Willow's key sentence, the last resort.
        """
        top = next((h for h in results.hits[:3]
                    if h.url and len(" ".join(h.passages)) > 200), None)
        if top is None:
            return None
        one = dataclasses.replace(results, hits=[top])
        user_turn = (
            build_context(one) + "\n\n"
            "The reader asked for a summary of the piece above. Do not summarise "
            "it and do not retell it. Write ONE sentence, at most 35 words: the "
            "single most striking thing this piece found, in your own words, "
            "phrased so the reader wants to read the rest. Every fact in it must "
            "come from the passage above, and nothing else: no figure, name, "
            "place or claim the passage does not state. Do not copy any run of "
            "the article's words. No link, no headline, no greeting.")
        sources = one.sources()
        for attempt in range(2):
            text, _usage, error = self._generate(user_turn, think=False)
            if error or not text.strip():
                return None
            # Code places the one link; one the model wrote in showed twice.
            teaser = re.sub(r"https?://\S+", "", strip_markdown(text))
            teaser = " ".join(teaser.split())
            # House style, as for every answer: no em or en dashes.
            teaser = re.sub(r"(\d)\s*[–—]\s*(\d)", r"\1 to \2", teaser)
            teaser = re.sub(r"\s*[–—]\s*", ", ", teaser)
            draft = f"{teaser}\n{top.url}"
            check = self._screen(draft, sources, one, 45, question)
            if check.ok:
                log.info("summary teaser written in the model's words (attempt %d)", attempt + 1)
                return draft, top.url
            log.info("summary teaser held: %s", check.violations)
            # One rewrite whatever the failure. Asked to intrigue, the model
            # reaches for commentary the piece does not make ("missed",
            # "despite"); told so, it usually drops it (2026-10-23).
            user_turn += ("\n\n" + check.repair_instruction + " Keep it to one "
                          "intriguing sentence in your own words, from this piece only.")
        return None

    def _generate_or_tool(self, user_turn: str, think: bool = True
                          ) -> tuple[str, dict | None, str | None, dict | None]:
        """One model call with the archive tools offered. Returns (text,
        usage, error, tool_call); tool_call is set when the model chose a
        tool, and text is then empty."""
        if not TOOLS_ON:
            text, usage, error = self._generate(user_turn, think=think)
            return text, usage, error, None
        reply = llm.generate(system=self.system_prompt, user=user_turn,
                             max_tokens=MAX_TOKENS, think=think, tools=tools.specs())
        if reply.error:
            return "", None, reply.error, None
        return reply.text, reply.usage, None, reply.tool_call

    def _generate(self, user_turn: str, think: bool = True
                  ) -> tuple[str, dict | None, str | None]:
        """One model call. Returns (text, usage, error).

        Which model, and which vendor serves it, is willo/llm.py's business.
        This method exists to keep the answer loop's signature stable across
        that choice, and to keep the tuple shape the callers already expect.
        """
        # The caller decides, per answer: see willo/reasoning.py.
        reply = llm.generate(
            system=self.system_prompt,
            user=user_turn,
            max_tokens=MAX_TOKENS,
            think=think,
        )
        if reply.error:
            return "", None, reply.error
        return reply.text, reply.usage, None
