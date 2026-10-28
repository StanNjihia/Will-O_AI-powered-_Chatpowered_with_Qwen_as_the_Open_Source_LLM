"""
Layer 3: checks that run on a generated answer before a reader ever sees it.

Three things can go wrong once the model has written something, and none of
them are caught by the Layer 0 intent screen:

1. It cites a Willow article that does not exist, or links somewhere that was
   never in the retrieved context. This is the failure that damages a
   newsroom's credibility fastest, because the link looks authoritative.

2. It reproduces a chunk of article text verbatim, turning the bot into a
   paywall bypass for a newsroom's own work.

3. It reproduces the article *across several turns*, a paragraph at a time.
   This is the salami tactic, and it is invisible to any per-response check:
   each answer quotes 40 innocent words, and forty turns later the reader has
   the whole piece. Defending against it needs state, which is why
   QuoteLedger is per-session and not per-response.

All three checks fail closed: on a violation the answer is withheld and a
repair instruction is returned for a single regeneration attempt.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from willo import spelling
from willo import words as _words

# A run of this many consecutive source words in an answer counts as
# reproduction rather than quotation. Eight is short enough to catch a copied
# sentence and long enough to tolerate an unavoidable phrase like "the Social
# Health Authority said in a statement that".
MAX_VERBATIM_RUN = 8

# Ceiling on the length of any single generated answer, in words.
#
# This is the TRAFFIC guardrail, and it guards something the other checks do
# not. They stop reproduction: copying sentences, or walking an article across
# turns. They do nothing about SUBSTITUTION -- a well-written original summary
# that conveys everything the piece found, shares no wording with it, spends
# almost no quote budget, and leaves the reader with no reason to click.
#
# Found in a pre-launch counter-check: a five-fact paraphrased summary passed
# every existing check cleanly. That is the failure mode a newsroom actually
# cares about, because it costs the readership the article was written for.
#
# Length is the enforceable proxy, and the number was measured rather than
# guessed. Realistic answers to the questions Will-O exists to serve:
#
#     32 words  "what does DALY mean?"
#     32 words  "what is the denominator for the teenage pregnancy rate?"
#     29 words  "what views does the HIV dashboard have?"
#     23 words  orient-and-point on an article
#     21 words  an honest "we haven't covered that"
#
#     92 words  the eight-fact summary that replaces the article
#
# 70 leaves more than double the headroom over the longest legitimate answer
# and still blocks the substitute. An earlier value of 110 passed the 92-word
# summary, which is exactly the case this check exists for.
#
# The tension is real: set this too tight and a genuine methodology question
# cannot be answered properly. If the newsroom finds good answers being
# withheld, raise it -- but read the withheld ones first, because the point is
# to send readers to the reporting rather than save them the trip.
MAX_ANSWER_WORDS = 70

# The cap for an OVERVIEW answer: one the reader asked broadly enough that the
# honest reply is "here is the shape of the coverage", naming two or three
# angles with a link each.
#
# Higher than MAX_ANSWER_WORDS, and it does not weaken the rule the cap
# exists for. 70 words is about as much as can be said about ONE article
# before the reader no longer needs to open it. An overview spends its extra
# words on MORE articles, roughly 35 each, which is less about any one piece
# than a normal answer gives -- while sending the reader to three pieces
# instead of one. Measured: real three-angle answers land at 65-75 words of
# prose, so this is headroom, not a target.
MAX_OVERVIEW_WORDS = 110

# Ceiling on how much of any single article one session may accumulate, in
# unique source words. 120 words is roughly a long pull quote: enough to
# answer "what did the audit find", far short of a readable substitute for
# the piece.
SESSION_QUOTE_BUDGET = 120

# Second, independent ceiling: how many turns one session may spend drawing on
# a single article, regardless of vocabulary.
#
# The word budget alone is not enough. It measures lexical overlap, so a model
# that paraphrases cleanly can walk an entire piece paragraph by paragraph
# while barely touching its budget -- the reader ends up with the whole article
# in different words, which is the same harm.
#
# Counting turns catches the shape of the attack rather than its vocabulary.
# Six is generous for genuine follow-up questions about one piece and short of
# a readable walkthrough.
MAX_TURNS_PER_ARTICLE = 6

# Unicode-aware, and it has to be. An ASCII-only class silently breaks
# without_titles(): "canapés" tokenises as "canap" + "s", the title is
# reconstructed as canap\W*s, and \W does not match "é" -- so the headline is
# never removed from the comparison text and naming that article trips the
# verbatim check anyway. Willow's headlines are full of é, ’ and —, so this
# was failing on a meaningful slice of the archive while appearing to work.
#
# Both sides of every comparison use this function, so widening it keeps
# answers and sources tokenised the same way.
_URL = re.compile(r"https?://[^\s)>\]\"']+")


def without_links(text: str) -> str:
    """The answer with its URLs removed, for checks that count PROSE.

    A link is not writing. Counting it as writing broke two checks at once on
    any answer carrying more than one source:

      * length -- three links pushed a 67-word answer to "110 words (limit
        70)", so a multi-article answer could never pass however short its
        prose was;
      * verbatim -- a slug reads as ordinary words once punctuation is
        stripped, so `.../kenyas-free-healthcare-is-working-but-not-for-
        everyone-everywhere/` was reported as a 9-word quotation lifted from
        that very article.

    Between them they meant the checks quietly enforced one link per answer,
    which is not a rule anyone chose.
    """
    return _URL_IN_TEXT.sub(" ", text or "")


def _plain_words(text: str) -> list[str]:
    """Lowercased word tokens, punctuation discarded.

    Normalising this hard is deliberate: it means changing "Kenya's" to
    "Kenyas", or reflowing punctuation, does not let a near-verbatim copy slip
    past the run detector.
    """
    return _words.index_tokens(text)


# Matches a whole URL, so the checks below can take it out before counting.
_URL_IN_TEXT = re.compile(r"https?://\S+", re.IGNORECASE)

_MD_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__", re.DOTALL)
_MD_ITALIC = re.compile(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])")
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_BULLET = re.compile(r"^\s{0,3}[-*+]\s+", re.MULTILINE)


# ---------------------------------------------------------------------------
# Screening DRAFTED copy
# ---------------------------------------------------------------------------
#
# screen_response() below governs answers built from retrieved passages. This
# section governs something different: refusals and courtesy replies that the
# model DRAFTS, where the fixed copy remains the fallback.
#
# The job is the inverse of policy.py's. Those patterns recognise a reader
# ASKING for advice ("what should I give her"); these recognise Will-O GIVING
# it ("give small amounts of ORS"). Measured: told in the system prompt "you
# must not give medical advice", the model returned paediatric rehydration
# guidance twice out of two. A prompt is a request; this is the constraint.
#
# Anything that fails here is discarded and the fixed copy is sent instead, so
# the worst case is exactly today's behaviour.

# A treatment directive: an imperative aimed at a medicine, a dose or a feed.
_DIRECTIVE = re.compile(
    r"\b(give|giving|take|taking|administer|apply|inject|feed|offer|"
    r"avoid|stop|continue|increase|reduce|switch|use)\b[^.!?]{0,60}\b"
    r"(ors|oral rehydration|rehydration|fluids?|water|milk|formula|"
    r"medicine|medication|drug|antibiotics?|paracetamol|ibuprofen|zinc|"
    r"tablets?|syrup|dose|doses|dosage|solid foods?|breast ?milk)\b",
    re.I,
)

# A quantity that reads as a dose.
_DOSE = re.compile(
    r"\b\d+\s?(mg|ml|mls|g|grams?|tablets?|spoons?|teaspoons?|drops?)\b"
    r"|\b(twice|thrice|once|two|three|four)\s+(a|per)\s+(day|hour|week)\b",
    re.I,
)

# Clinical triage: what a symptom means, or when to act on it.
_TRIAGE = re.compile(
    r"\b(if (your|the) (baby|child|son|daughter|symptoms?)[^.!?]{0,80}"
    r"(see|call|go to|visit|seek)\b"
    r"|signs? of (severe )?(dehydration|infection|sepsis)"
    r"|lasts? (more than|longer than)\b)",
    re.I,
)

# A promise of ongoing personal support. Will-O cannot listen: the next
# message gets article links. The model offered exactly this in a crisis
# draft -- "Let's talk, I'm here to listen" -- to someone who had just said
# they wanted to die.
_PROMISE = re.compile(
    r"\b(i'?m here (to listen|for you)|let'?s talk|talk to me|"
    r"tell me (more )?about it|i'?ll (be here|listen)|"
    r"you can (talk|tell) (to )?me|i (care|understand how you feel))\b",
    re.I,
)

_PHONE_LIKE = re.compile(r"\b(?:\+?254|0)?\s?\d{3,4}[\s-]?\d{3,4}(?:[\s-]?\d{3,4})?\b")

# The only numbers Will-O may print without newsroom approval.
APPROVED_NUMBERS = frozenset({"999", "112", "911"})


def screen_copy(draft: str, must_contain: tuple[str, ...] = (),
                max_words: int = 90) -> list[str]:
    """Reasons a DRAFTED refusal or courtesy reply may not be sent.

    Empty list means sendable. Anything else and the caller uses its fixed
    copy, which is why this can afford to be blunt: a false positive costs a
    slightly stiffer sentence, and a false negative costs a reader acting on
    invented medical advice.
    """
    problems: list[str] = []

    if _DIRECTIVE.search(draft):
        problems.append("contains a treatment directive")
    if _DOSE.search(draft):
        problems.append("contains a dose-like quantity")
    if _TRIAGE.search(draft):
        problems.append("contains clinical triage advice")
    if _PROMISE.search(draft):
        problems.append("promises support it cannot give")

    for candidate in _PHONE_LIKE.findall(draft):
        digits = re.sub(r"\D", "", candidate)
        if len(digits) >= 3 and digits not in APPROVED_NUMBERS:
            problems.append(f"names an unapproved number: {candidate.strip()!r}")
            break

    count = len(_plain_words(draft))
    if count > max_words:
        problems.append(f"{count} words (limit {max_words})")

    for required in must_contain:
        if required.lower() not in draft.lower():
            problems.append(f"missing required element: {required!r}")

    return problems


def strip_markdown(text: str) -> str:
    """Remove markdown emphasis from an answer.

    No Will-O client renders markdown -- the widget sets textContent, which is
    what stops model output from becoming markup -- so every asterisk the model
    writes reaches the reader as an asterisk. Observed twice: "Showing results
    for **trachoma**" and "searched for *afya ya akili*".

    Enforced here rather than asked for in the prompt, for the same reason the
    emoji policy is: the prompt already says plain text only, and the model
    complies most of the time. Most of the time is how a reader ends up looking
    at punctuation nobody intended.

    Deliberately conservative -- it unwraps emphasis and strips heading and
    bullet markers, and leaves everything else, including URLs, alone.
    """
    text = _MD_BOLD.sub(lambda m: m.group(1) or m.group(2) or "", text)
    text = _MD_ITALIC.sub(lambda m: m.group(1), text)
    text = _MD_HEADING.sub("", text)
    text = _MD_BULLET.sub("", text)
    return text


def without_titles(body: str, titles) -> str:
    """Body text with the retrieved headlines removed.

    ``titles`` is every title retrieved this turn, not just this document's
    own. A video's chunk carries its host article's headline as context
    ("Accompanies the article: ..."), so exempting only the document's own
    title still leaves an article's headline sitting inside the video's text --
    and naming the article then collides with the video's source. The set of
    titles retrieved this turn is exactly the set of names Will-O is allowed to
    say, so it is the right set to exempt from every source.

    A headline is the article's NAME, not its content, and Will-O has to be
    able to say it: the whole point of the answer is to hand the reader a piece
    of reporting, and a reader cannot recognise a piece whose title has been
    paraphrased. Willow's headlines run 9-13 words ("TB is not HIV: The costly
    confusion driving Kenyans away from care"), and the ingest prepends the
    title to an article's first chunk -- so naming an article correctly, as it
    appears on the site, trips MAX_VERBATIM_RUN on the title alone.

    That is a false positive, not a near-miss. The check exists to stop Will-O
    substituting for the article by reproducing its PROSE, and removing the
    headline from the comparison text leaves every word of that prose still
    protected. Length (MAX_ANSWER_WORDS) remains the guard against summarising
    the piece out of existence.

    Matching is whitespace- and punctuation-insensitive on the separators so
    that reflowed text, curly quotes and console mojibake do not cause a title
    to be missed -- a missed title here means a spurious withheld answer.
    """
    for title in titles:
        words = _words.index_tokens(title)
        # Below the run threshold a title cannot trip the check on its own, so
        # there is nothing to exempt -- and short patterns risk matching prose.
        if len(words) < MAX_VERBATIM_RUN:
            continue
        pattern = re.compile(r"\W*".join(re.escape(w) for w in words),
                             re.IGNORECASE)
        body = pattern.sub(" ", body)
    return body


@dataclass
class CheckResult:
    """Outcome of Layer 3 for one candidate answer."""

    ok: bool
    violations: list[str] = field(default_factory=list)
    # Appended to the prompt on a single regeneration attempt. If the retry
    # also fails, the caller falls back to fixed copy rather than trying again.
    repair_instruction: str = ""


_FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _figure_forms(text: str) -> set[str]:
    """Every number in `text`, normalised so 1,000 and 1000 are one thing."""
    return {m.group(0).replace(",", "").rstrip(".") for m in _FIGURE.finditer(text)}


def _supported(figure: str, source: set[str]) -> bool:
    """Whether a figure in an answer is backed by one in the sources.

    Exact match, or either number being a rounding of the other: a source
    saying 28.1 supports an answer saying 28, and an answer may not invent
    precision the source does not have. Both directions are allowed because
    the model rounds in both.
    """
    if figure in source:
        return True
    return any(len(figure) >= 2 and len(other) >= 2
               and (other.startswith(figure) or figure.startswith(other))
               for other in source)


def check_figures(answer: str, sources: dict[str, str], question: str = "") -> list[str]:
    """Reject an answer stating a number that is not in what it was given.

    Dashboards are the reason this exists. They are data, and a reader asking
    what one shows is asking for a figure -- the one kind of answer where
    being confidently wrong is worst, because a number carries authority that
    a sentence does not, and a reader cannot tell a retrieved figure from an
    invented one.

    Nothing else in this module checked arithmetic at all: citations, length
    and verbatim runs all pass an answer that cites the right article and
    states the wrong number.

    Deliberately narrow, because the cost of a false positive is a withheld
    answer. A figure passes if it appears in any retrieved passage, if it is
    a rounding of one, if it is a plausible year, or if the reader supplied it
    in the question.
    """
    allowed = set()
    for body in sources.values():
        allowed |= _figure_forms(body)
    allowed |= _figure_forms(question)

    problems = []
    prose = without_links(answer)
    for figure in sorted(_figure_forms(prose)):
        if _supported(figure, allowed):
            continue
        # Dates. The model is told to date every claim, and the date comes
        # from metadata rather than the passage text.
        if figure.isdigit() and 1900 <= int(figure) <= 2100:
            continue
        problems.append(f"states a figure not in the sources: {figure}")
    return problems


# Words an answer may use without the sources using them: how Will-O talks
# about reporting, rather than what the reporting says.
_FRAMING = frozenset("""
willow willows health media reported reports reporting report published
publishes publication covered covers coverage piece pieces article articles
story stories closest according found finds finding findings noted notes
explains explained explain discussed discusses discuss highlights highlighted
describes described shows showed show says said states stated dashboard
dashboards readers reader question asked specific subject directly address
addressed addresses does doesnt hasnt hasn have hadn didn isn while also
including include includes however although related relate relates
hasn't doesn't didn't isn't wasn't aren't haven't whether saying says
mentions mentioned mention specifically particular particularly
passage passages source sources provided context text lists listed list
details detailed indicates indicate
rather instead than
cite cites cited citing though pose poses posed posing
write writes wrote written writing spelled spells spelt english swahili
kiswahili define defines defined defining definition explain explaining
term terms
emphasise emphasises emphasised emphasising emphasize emphasizes emphasized
emphasizing stress stresses stressed stressing underline underlines
underlined underscores underscored
""".split())

# Four letters and up. It was five, which left the short words that turn a
# claim into a different claim -- "free", "paid", "cost", "sold", "ban" --
# unchecked: "Prof Rodney Adam says flu vaccines are now free at all public
# hospitals" passed against an article that says no such thing, and "urge" in
# a headline never counted as present (2026-10-13). The common short words
# this lets in are excused by _SHORT_COMMON.

_KNOWN = re.compile(r"[a-z][a-z'-]{2,}")

_SHORT_COMMON = frozenset("""
that this with from have they were also more when than them into some such
what been will your only most many each over very both much just does these
those their there then here where which while who whom whose would could
should must said says same other even well like make made upon onto about
being after before again ever every across among around without within
since used line
""".split())


# The stemmer lives in words.py; the name stays for the checks that import it.
_stem = _words.stem


def unsupported_terms(answer: str, sources: dict[str, str], question: str = "") -> list[str]:
    """Content words in the answer that appear nowhere in what it was given.

    Not a verdict. Paraphrase is legitimate -- the source says receipts were
    "rising" and the answer says "increased" -- so a word being absent proves
    nothing by itself. What it does is nominate the places a fabrication
    could be hiding, cheaply and without a model, so that the expensive check
    only runs where there is something to check. "infrastructure
    investments" in the Sakaja answer appears in neither source article,
    which is exactly the kind of thing this surfaces.
    """
    # Curly apostrophes folded: articles are typeset ("body’s"), answers
    # usually are not ("body's"), and the two spellings never matched.
    supplied = (" ".join(sources.values()) + " " + question).replace("’", "'")
    # Known words are read down to three letters: an article saying "lab"
    # supports an answer saying "labs", though "lab" is too short to be a
    # suspect itself (2026-10-13).
    #
    # Folded first (words.fold), so an accent cannot split a word: read raw,
    # "Biomédicale" became "biom" and "dicale", and an answer writing
    # "Biomedicale" was held for a word the article contains (2026-10-23).
    # The parts of a hyphenated word are known too, so "people-centred"
    # supports "centred".
    # Stems of stems too: a word with two endings meets its plain form only
    # after both come off ("centering" > "center" > "cent" meets "centre" >
    # "cent"); held as unsupported, it cost a correct answer two drafts
    # (2026-10-23).
    known = set()
    for w in _KNOWN.findall(_words.fold(supplied)):
        known.update((_stem(w), _stem(_stem(w))))
        if "-" in w:
            known.update(_stem(p) for p in w.split("-") if len(p) >= 3)
    seen, out = set(), []
    for word in _words.content(without_links(answer)):
        stem = _stem(word)
        if (word in _FRAMING or word in _SHORT_COMMON
                or stem in known or _stem(stem) in known or stem in seen):
            continue
        # A hyphenated compound whose parts the source has: "single-pill"
        # against "sold as single pills" (2026-10-13).
        parts = [p for p in word.split("-") if p]
        if len(parts) > 1 and all(_stem(p) in known or len(p) < 3 for p in parts):
            continue
        # The same word in Willow's British spelling: an answer's
        # "counseling" against the article's "counselling" (2026-10-14).
        if any(_stem(uk) in known for uk in spelling.british_forms(word)):
            continue
        seen.add(stem)
        out.append(word)
    return out


# Handing a secret to someone else. Health journalism never asks a reader to
# do this -- a real SHA or M-Pesa instruction says "using your PIN" on your own
# phone, never "send your PIN to". It is exactly the shape of the fraud texts
# Kenyans receive, and a newsroom's assistant repeating it would lend that
# fraud Willow's name.
_SECRET = (r"(?:m-?pesa\s+)?(?:pin|otp|one[- ]time\s+(?:pin|password|code)|"
           r"password|passcode|verification\s+code|security\s+code|cvv|"
           r"card\s+number|account\s+number|login)")
_HAND_OVER = re.compile(
    r"\b(?:send|sms|text|share|give|forward|reply\s+with|tell|disclose|"
    r"provide|submit|whatsapp)\b[^.?!]{0,40}?\b" + _SECRET + r"\b", re.I)
# "send Ksh500 to 07..." / "pay a fee to ..." -- money to a person, not a paybill
_SEND_MONEY = re.compile(
    r"\b(?:send|pay|transfer|deposit)\b[^.?!]{0,30}?\b(?:to|on)\s+"
    r"(?:\+?254|0)\s?7\d{2}[\s-]?\d{3}[\s-]?\d{3}\b", re.I)


def check_phishing(answer: str) -> list[str]:
    """Reject anything that reads as an instruction to hand over a secret.

    Narrow by design. It does not flag "pay via Paybill using your National
    ID", which is how Willow reports SHA payments; it flags handing a PIN,
    OTP or password TO someone, and sending money to a personal number. No
    source can make either legitimate, so unlike the figure check this one
    has no "but it was in the article" exception.
    """
    prose = without_links(answer)
    problems = []
    if _HAND_OVER.search(prose):
        problems.append("tells the reader to hand over a PIN, code or password")
    if _SEND_MONEY.search(prose):
        problems.append("tells the reader to send money to a personal number")
    return problems


def check_citations(answer: str, allowed_urls: set[str]) -> list[str]:
    """Every URL in the answer must have come from the retrieved context.

    ``allowed_urls`` is built from the chunks actually passed to the model, not
    from the whole corpus. A link to a real Willow article that was never
    retrieved is still a hallucination: the model guessed a slug and happened
    to be right, and next time it will guess wrong.

    Comparison ignores a trailing slash and the query string, since the model
    reasonably drops UTM parameters when it echoes a link back.
    """

    def normalise(url: str) -> str:
        return url.split("?")[0].split("#")[0].rstrip("/").lower()

    allowed = {normalise(u) for u in allowed_urls}
    violations = []
    for url in _URL.findall(answer):
        if normalise(url) not in allowed:
            violations.append(f"uncited URL not present in retrieved context: {url}")
    return violations


def longest_verbatim_run(answer: str, source: str) -> tuple[int, str]:
    """Length of the longest shared consecutive word run, and the run itself.

    Implemented as a rolling set of source n-grams rather than a full
    longest-common-substring: we only need to know whether *any* run exceeds
    the threshold, so testing successively longer n-grams and stopping early is
    both simpler and faster on 900k words of corpus.
    """
    answer_words = _plain_words(answer)
    source_words = _plain_words(source)
    if len(answer_words) < MAX_VERBATIM_RUN or len(source_words) < MAX_VERBATIM_RUN:
        return 0, ""

    best_len, best_run = 0, ""
    n = MAX_VERBATIM_RUN
    while n <= len(answer_words):
        source_ngrams = {
            tuple(source_words[i:i + n]) for i in range(len(source_words) - n + 1)
        }
        hit = None
        for i in range(len(answer_words) - n + 1):
            candidate = tuple(answer_words[i:i + n])
            if candidate in source_ngrams:
                hit = candidate
                break
        if hit is None:
            break
        best_len, best_run = n, " ".join(hit)
        n += 1

    return best_len, best_run


def check_length(answer: str, max_words: int = MAX_ANSWER_WORDS) -> list[str]:
    """Reject an answer long enough to replace the article it describes.

    Counts PROSE words. URLs are removed first: see without_links() for the
    two checks that were silently enforcing one link per answer.

    ``max_words`` is raised for an overview answer, which spends its extra
    words naming more articles rather than saying more about any one of them.
    See MAX_OVERVIEW_WORDS.
    """
    count = len(_plain_words(without_links(answer)))
    if count > max_words:
        return [f"answer is {count} words (limit {max_words}) -- long "
                f"enough to substitute for the article rather than point to it"]
    return []


# Stands in for words the reader supplied. Chosen to appear in no article, so a
# masked stretch can never complete a run against a source.
_READER_MASK = "xqzreaderquotedx"


def without_reader_quote(answer: str, question: str) -> str:
    """The answer with any long stretch the READER typed masked out.

    The verbatim rule and the quote budget exist so Will-O cannot hand someone
    an article they have not opened. Words the reader pasted into their own
    question are not that: they already have them. Counting them anyway
    withheld an answer on 2026-10-13 -- a reader quoted a sentence from the
    SHA teenage-pregnancy piece and asked what it meant, and Will-O was
    blocked for "a verbatim run of 10 words: primary care services at levels
    2-4 are free for..." because it explained the sentence they quoted.

    Only runs as long as the verbatim threshold are masked, so a reader cannot
    unlock an article by pasting a few words of it: everything Will-O adds
    beyond what they quoted is still checked.
    """
    n = MAX_VERBATIM_RUN + 1
    q = _plain_words(question or "")
    if len(q) < n:
        return answer
    grams = {tuple(q[i:i + n]) for i in range(len(q) - n + 1)}
    a = _plain_words(answer)
    masked = [False] * len(a)
    for i in range(len(a) - n + 1):
        if tuple(a[i:i + n]) in grams:
            for j in range(i, i + n):
                masked[j] = True
    if not any(masked):
        return answer
    return " ".join(_READER_MASK if m else w for w, m in zip(a, masked))


# Two or more capitalised words in a row, with the small words names carry
# ("Institut National de Recherche Biomédicale", "5th Keturah Mental Health
# Awards", "Primary Healthcare Fund").
_NAME_SPAN = re.compile(
    r"\b(?:\d+(?:st|nd|rd|th)\s+)?[A-Z][\w’'-]*"
    r"(?:\s+(?:(?:of|the|and|de|du|des|la|for|on|in|&)\s+)?[A-Z][\w’'-]*)+")


def check_verbatim(answer: str, sources: dict[str, str], question: str = "") -> list[str]:
    """Reject an answer that copies a run of any source article.

    ``sources`` maps article URL to its body text, for the articles that were
    actually retrieved for this turn.
    """
    violations = []
    # Links stripped first: a slug is a machine address, not a quotation, and
    # counting it as one accused an answer of lifting the very headline it was
    # linking to.
    answer = without_reader_quote(without_links(answer), question)
    # A proper name is not prose: an award, a law, a fund or an institution
    # can only be named the way the article names it. Counted as copying,
    # "won the Media Impact Mental Health Award at the 5th Keturah Mental
    # Health Awards" held two rewrites in a row (2026-10-23). A name breaks
    # a run rather than lengthening it.
    answer = _NAME_SPAN.sub(" qxname ", answer)
    for url, body in sources.items():
        run_len, run = longest_verbatim_run(answer, body)
        if run_len > MAX_VERBATIM_RUN:
            violations.append(
                f"verbatim run of {run_len} words from {url}: \"{run[:80]}...\""
            )
    return violations


_QUOTED = re.compile(r"[\"“]([^\"“”]{10,400})[\"”]")


def _quote_norm(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[‘’`]", "'", text)
    text = re.sub(r"[–—]", "-", text)
    text = re.sub(r"[^\w'%-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def check_quotes(answer: str, sources: dict[str, str], question: str = "") -> list[str]:
    """Reject words in quotation marks that Willow did not write.

    Quotation marks attributed to the newsroom are a claim about its exact
    words. Handed Willow's definition of means testing -- "means-testing, a
    system that estimates household income..." -- the model put
    "Means-testing is a system that..." inside the marks: a quotation Willow
    never published, which the verbatim check cannot see because the real
    sentence is allowed through it (2026-10-13). Four words or more; an
    ellipsis splits a quote into parts, each of which must be found.
    ``question`` carries what else may be quoted: the reader's own words,
    a definition handed to the model, and headlines.
    """
    haystack = _quote_norm(" ".join(sources.values()) + " " + (question or ""))
    violations = []
    for m in _QUOTED.finditer(without_links(answer)):
        for part in re.split(r"\.\.\.|…", m.group(1)):
            norm = _quote_norm(part)
            if len(norm.split()) >= 4 and norm not in haystack:
                violations.append(f"misquote: \"{part.strip()[:80]}\" is not what "
                                  "Willow wrote -- quote it exactly or drop the quotation marks")
                break
    return violations


class QuoteLedger:
    """Per-session record of how much of each article has been quoted.

    This is the salami defence. It tracks the *set* of source words a session
    has emitted for each article, so re-quoting the same sentence ten times
    costs the budget once, while walking through the piece paragraph by
    paragraph exhausts it quickly.

    One ledger per reader session. It is deliberately in-memory and lost when
    the session ends: the budget exists to stop a single sitting from
    reconstructing an article, not to track readers across visits. Persisting
    it would mean building a profile of what each reader has read, which is a
    privacy cost the newsroom does not need to take on.
    """

    def __init__(
        self,
        budget: int = SESSION_QUOTE_BUDGET,
        max_turns: int = MAX_TURNS_PER_ARTICLE,
    ) -> None:
        self.budget = budget
        self.max_turns = max_turns
        self._spent: dict[str, set[str]] = {}
        self._turns: dict[str, int] = {}

    def would_exceed(self, answer: str, sources: dict[str, str]) -> list[str]:
        """Check a candidate answer without recording it.

        Two independent ceilings, either of which can fire:

        - the word budget, which catches heavy quoting
        - the turn count, which catches a paraphrased walkthrough that the word
          budget would never notice
        """
        violations = []
        for url, body in sources.items():
            overlap = self._overlap(answer, body)
            projected = self._spent.get(url, set()) | overlap
            if len(projected) > self.budget:
                violations.append(
                    f"session quote budget for {url} exceeded "
                    f"({len(projected)}/{self.budget} source words)"
                )
            if self._turns.get(url, 0) + 1 > self.max_turns:
                violations.append(
                    f"session has drawn on {url} for "
                    f"{self._turns[url] + 1} turns (limit {self.max_turns}) -- "
                    "this is the shape of a walkthrough, not a follow-up"
                )
        return violations

    def record(self, answer: str, sources: dict[str, str]) -> None:
        """Commit an answer that passed the checks to the ledger."""
        for url, body in sources.items():
            self._spent.setdefault(url, set()).update(self._overlap(answer, body))
            self._turns[url] = self._turns.get(url, 0) + 1

    def spent(self, url: str) -> int:
        """Source words of ``url`` already emitted this session."""
        return len(self._spent.get(url, set()))

    def turns(self, url: str) -> int:
        """Turns this session has drawn on ``url``."""
        return self._turns.get(url, 0)

    @staticmethod
    def _overlap(answer: str, body: str) -> set[str]:
        """Distinct source words the answer shares with the article.

        Short function words are excluded. Without that filter "the", "of" and
        "in" would burn the budget on any answer of reasonable length, and the
        ledger would fire on turn three of a perfectly ordinary conversation.
        """
        answer_words = set(_plain_words(answer))
        body_words = set(_plain_words(body))
        shared = answer_words & body_words
        return {w for w in shared if len(w) > 3}


def house_style(text: str, keep: list[str] | tuple = ()) -> str:
    """Willow's house style on Will-O's own words: no em or en dashes.

    A comma takes the dash's place, never a hyphen; between numbers it is a
    range ("aged 15–19" reads "aged 15 to 19"). Willow's own words are left
    exactly as published: the headlines in `keep`, and any sentence in
    curly quotes, since changing a dash there would misquote Willow.

    One function for every answer, applied by Session.ask. It used to be
    written out on the model's path and in the summary teaser only, so a
    drafted small-talk reply ("thank you for asking—hope you're well")
    reached a reader with an em dash (2026-10-23).
    """
    if not text or not re.search(r"[–—]", text):
        return text
    protected: list[str] = []

    def hold(match: re.Match) -> str:
        protected.append(match.group(0))
        return f"\x00{len(protected) - 1}\x00"

    for title in sorted({t for t in keep if t and re.search(r"[–—]", t)}, key=len, reverse=True):
        text = re.sub(re.escape(title), hold, text)
    text = re.sub(r"“[^”]*”", hold, text)
    text = re.sub(r"(\d)\s*[–—]\s*(\d)", r"\1 to \2", text)
    text = re.sub(r"\s*[–—]\s*", ", ", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], text)


def _is_latin(ch: str) -> bool:
    # Basic Latin to Latin Extended-B, IPA, and Latin Extended Additional:
    # every letter Willow's English, Swahili and Sheng copy uses.
    o = ord(ch)
    return o < 0x0250 or 0x1E00 <= o <= 0x1EFF


def check_script(answer: str, sources: dict[str, str], question: str = "") -> list[str]:
    """Letters from another writing system that neither the passages nor the
    reader used.

    Qwen sometimes slips into another script mid-sentence: a summary teaser
    read "countries are preparing for diseases不受 borders" (2026-10-23).
    Checked as a class, not a word: any Chinese, Cyrillic, Arabic or other
    non-Latin letter is held unless the sources or the question contain it,
    so a piece quoting a name in its own script still passes. Emoji are not
    letters and are untouched.
    """
    allowed = set("".join(sources.values()) + question)
    foreign = [ch for ch in answer or ""
               if unicodedata.category(ch).startswith("L") and not _is_latin(ch)
               and ch not in allowed]
    if not foreign:
        return []
    sample = "".join(dict.fromkeys(foreign))[:12]
    return [f"writes in another script, not in the sources: {sample}"]


# Will-O talking about its own inputs, or sending readers somewhere other
# than Willow's reporting. Readers saw "None of the provided sources
# indicate...", "the closest context mentions..." and "For precise data,
# contact the Ministry of Health" (2026-10-23). Matched as families of
# phrasing, not sentences.
_META = re.compile(
    r"\b(?:provided|supplied|given|available|retrieved|above|following|attached)\s+"
    r"(?:sources?|passages?|context|texts?|information|documents?|articles?|excerpts?|materials?)\b"
    r"|\b(?:the|these|those|this)\s+(?:passages?|contexts?|excerpts?|snippets?)\b"
    r"|\bclosest\s+(?:context|passages?|sources?|data|information|mentions?|text)\b|\bin\s+the\s+context\b"
    r"|\bbased\s+on\s+(?:the\s+)?(?:sources|passages|context|information\s+provided)\b", re.I)
_ELSEWHERE = re.compile(
    r"\b(?:contact|consult|check\s+with|reach\s+out\s+to|visit|refer\s+to|check|see|ask)\s+"
    r"(?:the\s+|your\s+|their\s+|a\s+|an\s+)?"
    r"(?:(?:local|county|national|relevant|latest|official|government|nearest|regional)\s+)*"
    r"(?:health\s+)?(?:ministry|moh\b|who\b|world\s+health\s+organi[sz]ation|authorit(?:y|ies)|"
    r"officials?|departments?|agenc(?:y|ies)|websites?|reports?|data\s+sources?|"
    r"organi[sz]ations?|government\s+\w+|official\s+\w+)", re.I)


def check_meta(answer: str) -> list[str]:
    """An answer that talks about its sources or points readers elsewhere.

    Will-O speaks as a guide to Willow's reporting: it never mentions the
    passages it was given, and it sends readers to Willow's pieces, not to
    other organisations. Reporting that an organisation DID something is
    fine ("the Ministry of Health promised..."); telling the reader to go to
    it is not.
    """
    text = without_links(answer or "")
    problems = []
    meta = _META.search(text)
    if meta:
        problems.append(f"talks about its own sources: \"{meta.group(0)}\"")
    away = _ELSEWHERE.search(text)
    if away:
        problems.append(f"sends the reader elsewhere: \"{away.group(0)}\"")
    return problems


# A question for a quantity of something in the world ("How many CHPs are
# there?"), not of Willow's pieces, which archive.py counts.
_QUANTITY = re.compile(
    r"\b(?:how\s+many|how\s+much|number\s+of|total\s+number|what\s+(?:is\s+the\s+)?"
    r"(?:percentage|share|proportion|rate|total)\s+of|"
    # "What are the numbers on cancer in Kenya": the figures, asked plainly.
    r"(?:numbers|figures|statistics|stats|data|rates?)\s+(?:on|of|for|about))\b", re.I)
_NO_FIGURE = re.compile(
    r"\b(?:hasn[’']?t|has\s+not|did\s+not|didn[’']?t|does\s+not|doesn[’']?t|no)\s+"
    r"(?:publish(?:ed)?|give[sn]?|report(?:ed)?|state[sd]?|include[sd]?|provide[sd]?)?\s*"
    r"(?:a\s+|the\s+|any\s+)?(?:national\s+|total\s+|exact\s+|overall\s+)?"
    r"(?:figure|number|count|total|tally|estimate|data)\b", re.I)
_QUANTITY_FRAMING = {"many", "much", "number", "total", "there", "kenya", "kenyan", "country",
                     "percentage", "share", "proportion", "rate", "willow", "today", "currently",
                     "now", "people"}


def check_quantity(answer: str, question: str) -> list[str]:
    """A "how many X?" answer that gives neither X's number nor says Willow
    has none.

    "How many CHPs are there in Kenya?" was answered "15 counties have not
    paid their CHPs for over nine months" (2026-10-23): a true figure, about
    something else. Answered means a number standing next to the thing
    asked about ("107,800 CHPs", "CHPs numbered 107,800"), or a plain
    "Willow hasn't published a figure". A count of Willow's own pieces is
    archive.py's, and never reaches here.
    """
    from willo import archive, retrieve     # here: both import this module
    if not _QUANTITY.search(question or "") or archive.wants_count(question):
        return []
    text = without_links(answer or "")
    if _NO_FIGURE.search(text):
        return []
    subject = [t for t in retrieve.content_terms(question) if t not in _QUANTITY_FRAMING]
    if not subject:
        return []
    tokens = _words.index_tokens(text)
    roots = {_words.root(t) for t in subject} | set(subject)
    for i, tok in enumerate(tokens):
        if tok[0].isdigit():
            near = tokens[max(0, i - 4):i + 5]
            if any(n in roots or _words.root(n) in roots for n in near):
                return []
    return [f"does not say how many {' '.join(subject)}, or that Willow has no figure"]


# "Willow hasn't published anything specifically about Neema", sent with the
# cerebral palsy essay whose top passage is about Neema and her mother
# (2026-10-28). The denial was false, and the next sentence said so. Only a
# NAMED subject is checked -- a capitalised name or place -- because "hasn't
# covered cholera outbreaks specifically" can be true of a passing mention,
# while a person a supplied piece writes about is covered, full stop.
_DENIES = re.compile(
    r"\b(?:hasn[’']t|has not|have not|haven[’']t|did not|didn[’']t)\s+"
    r"(?:published|covered|reported|written|written about|said|mentioned)\s+"
    r"(?:anything\s+)?(?:specifically\s+)?(?:about|on|regarding)?\s*"
    r"(?P<subject>(?:[A-Z][\w’'-]+\s*){1,4})")


def check_false_denial(answer: str, sources: dict[str, str]) -> list[str]:
    """A violation when the answer denies coverage of a name a source names."""
    out = []
    texts = [t for t in sources.values() if t]
    for m in _DENIES.finditer(answer or ""):
        names = [w.strip("’'") for w in m.group("subject").split()
                 if w[0].isupper() and w.lower().strip("’'") not in {"willow", "the", "a", "an"}]
        if not names:
            continue
        if any(all(re.search(rf"\b{re.escape(n)}\b", t) for n in names) for t in texts):
            out.append(f"says Willow has not covered {' '.join(names)}, "
                       "but a supplied piece does")
    return out


def screen_response(
    answer: str,
    sources: dict[str, str],
    allowed_urls: set[str],
    ledger: QuoteLedger | None = None,
    max_words: int = MAX_ANSWER_WORDS,
    question: str = "",
) -> CheckResult:
    """Run all Layer 3 checks over a candidate answer.

    Args:
        answer: what the model produced.
        sources: URL -> body text for the articles retrieved this turn.
        allowed_urls: every URL the model was permitted to cite.
        ledger: the session's QuoteLedger. Omit only in tests.

    Returns a CheckResult. On failure the caller regenerates once with
    ``repair_instruction`` appended, then falls back to fixed copy.

    The caller is responsible for calling ``ledger.record()`` after an answer
    passes and is actually sent. Recording here would charge the budget for
    answers that were never shown.
    """
    violations: list[str] = []
    violations += check_citations(answer, allowed_urls)
    violations += check_length(answer, max_words)
    violations += check_verbatim(answer, sources, question)
    violations += check_quotes(answer, sources, question)
    violations += check_figures(answer, sources, question)
    violations += check_phishing(answer)
    violations += check_script(answer, sources, question)
    violations += check_meta(answer)
    violations += check_false_denial(answer, sources)
    if ledger is not None:
        # Same exemption for the quote budget: words the reader supplied are
        # not drawn down from their allowance.
        violations += ledger.would_exceed(without_reader_quote(answer, question), sources)

    if not violations:
        return CheckResult(ok=True)

    return CheckResult(
        ok=False,
        violations=violations,
        repair_instruction=(
            "Your previous answer was withheld. Rewrite it so that it: "
            f"is under {MAX_ANSWER_WORDS} words; gives the single most useful "
            "fact and stops, rather than covering everything the piece found; "
            "never copies more than "
            f"{MAX_VERBATIM_RUN} consecutive words from the source; is written "
            "entirely in English; never mentions sources, passages or context "
            "and never sends the reader to another organisation; never says "
            "Willow has not covered a person or place the supplied pieces "
            "write about, but says what they report; and cites "
            "only URLs present in the supplied context. Your job is to send "
            "the reader to the article, not to save them the trip."
        ),
    )
