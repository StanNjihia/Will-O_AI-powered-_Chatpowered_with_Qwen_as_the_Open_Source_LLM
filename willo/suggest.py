"""What to ask next: the prompt that sits waiting in the input box.

A reader who has just been answered usually stops, because they have run out
of questions rather than out of interest. This module writes the next one for
them. It is the only part of Will-O whose job is to move a reader ON, and it
exists to serve the newsroom's actual interest: Willow is read, not summarised.

Three situations, three different offers:

    arriving, not on an article   -> the newest piece in the archive
    arriving, on an article       -> the finding in the piece they are reading
    after an answer               -> a DIFFERENT piece that the search also found

WHY EVERY SUGGESTION IS BUILT FROM AN INDEXED HEADLINE

A suggestion is a promise. Offer "What did Willow find about mental health in
Turkana?" and a reader who taps it and gets "Willow hasn't covered that" has
been told the bot does not know its own archive -- worse than never having
been asked, because they did not choose the question. So a suggestion is only
ever built from a document that is IN the index, with its real title, and the
question is phrased so that retrieval on that title finds it again.

That is also why the model never CHOOSES here. Asked for three good follow-ups
it produces three plausible questions about subjects nobody has covered, and
verifying them would cost a search apiece to reject most of them. Reading a
headline off the index costs nothing and cannot be wrong.

What the model IS allowed to do is rewrite the label -- the words, never the
article and never the question that gets sent. See polish() at the bottom.

LABEL VS QUESTION

Each suggestion carries both. The `label` is what the reader sees greyed in
the input box, written as an invitation. The `question` is what is actually
sent when they accept it, written as something retrieval can work with. They
differ on purpose: "Dig into Willow's latest piece?" is inviting and would
retrieve nothing, while "What has Willow published most recently?" retrieves
correctly and reads like homework.
"""

from __future__ import annotations

import logging
import re

from willo import llm, load, retrieve
from willo import words as _words
from willo.output_checks import screen_copy
from willo.policy import HARD_STOPS, SOFT_LIMITS, prescreen

log = logging.getLogger(__name__)

# The widget shows a suggestion on up to two lines at a step below body size
# (three on a phone), which holds about this much. Raised from 52 on
# 2026-10-13: at one line the offer read "Also: TB: We treat lungs, but
# leave..." -- cut before it said anything, which defeats its purpose of
# showing a reader where they could go next.
MAX_LABEL = 96

# A headline longer than this is cut at a word boundary. Most of Willow's run
# 9-13 words and now fit whole.
MAX_TITLE = 72


# Headline labels that say what KIND of piece it is, never what it is about.
_KICKERS = frozenset("""
exclusive explainer explained opinion op-ed oped analysis breaking editorial
interview update live watch listen video photos photo essay podcast feature
special report investigation factcheck fact-check fact check comment
""".split()) | {"photo essay", "special report", "fact check", "watch live"}


def _shorten(title: str, limit: int = MAX_TITLE) -> str:
    """A headline trimmed to fit inside a question, on a word boundary.

    Willow's headlines are mostly "Hook: the actual subject", and the hook is
    the half that names the thing -- "SHA Town Hall", "Teenage pregnancy in
    Kenya". Taking the other half instead produced "Also: Numbers tell half
    the story?", an offer with no subject in it, and truncating the whole
    headline produced "Also: SHA Town Hall: It was three hours…?", which is a
    colon inside a colon.

    The hook is not always informative ("Trailblazer Alert"), so a hook that
    is too short to carry meaning falls through to the subject half.
    """
    title = (title or "").strip()
    if len(title) <= limit and ":" not in title:
        return title

    if ":" in title:
        hook, _, rest = title.partition(":")
        hook, rest = hook.strip(), rest.strip()
        # A kicker is a label, not a subject: "Exclusive: One year after
        # Willow's KNH exposé" offered "Also: Exclusive?" (2026-10-14).
        if hook.lower() in _KICKERS:
            return _shorten(rest, limit)
        # A hook long enough to name the subject is the cleanest offer
        # ("SHA Town Hall").
        if 8 <= len(hook) <= limit:
            return hook
        # A short hook is often the subject itself ("TB"), so it must not be
        # dropped: the whole headline if it fits, rather than "We treat lungs,
        # but leave fear..." with no sign of what it is about.
        if len(title) <= limit:
            return title
        if 8 <= len(rest) <= limit:
            return rest

    cut = title[:limit].rsplit(" ", 1)[0]
    return (cut or title[:limit]).rstrip(",;:-&") + "…"


def _fits(label: str) -> bool:
    return bool(label) and len(label) <= MAX_LABEL


def _suggestion(label: str, question: str) -> dict | None:
    # A headline that is itself a question ("...what changed?") must not
    # come out as "...what changed??".
    label = re.sub(r"\?{2,}$", "?", label)
    question = re.sub(r"\?{2,}$", "?", question)
    return {"label": label, "question": question} if _fits(label) else None


def newest() -> dict | None:
    """Point an arriving reader at the most recent piece.

    Deliberately does NOT name the headline. A reader who has just opened the
    widget has no context to judge a title against, and "Dig into Willow's
    latest piece?" is a smaller thing to agree to than a subject they have
    never heard of. retrieve.recent() is still called, so the offer is only
    made when there is something to offer.
    """
    try:
        latest = retrieve.recent(limit=1)
    except Exception as exc:                      # index unavailable, mid-rebuild
        log.info("no suggestion, recent() failed: %s", exc)
        return None
    if not latest:
        return None
    # Named, since 2026-10-14. The unnamed offer was the safer thing to agree
    # to, but it told the reader nothing about what is new, and the newsroom
    # wants the newest reporting in front of readers: the label is meant to
    # give them an idea of what is interesting. The watcher (scripts/watch.py)
    # now indexes a piece within minutes of publication, so "latest" here is
    # genuinely today's.
    # The reader's own question, word for word, as the newsroom asked
    # (2026-10-14): it is what a reader would type, it is recognised by
    # recency.wants_recent(), and the answer lists the newest pieces with a
    # suggestion into the first -- so the conversation starts at today's
    # reporting and moves on from there. polish() leaves it alone: the
    # question names no headline, so there is nothing to reword.
    return _suggestion("What's the latest article by Willow?",
                       "What's the latest article by Willow?")


def in_piece(page_url: str) -> dict | None:
    """Point a reader who is ON an article at the finding inside it.

    Returns None when the page is not in the index -- an article published
    since the last overnight rebuild, or a page that is not an article at all.
    Silence is correct there: the alternative is offering to discuss a piece
    Will-O cannot retrieve.
    """
    title = retrieve.title_for(page_url) if page_url else None
    if not title:
        return None
    short = _shorten(title)
    return (_suggestion("What's the key finding here?",
                        "What is the key finding in " + title + "?")
            or _suggestion("Key finding in " + short + "?",
                           "What is the key finding in " + title + "?"))


def elsewhere(results: "retrieve.Results", cited: list[str]) -> dict | None:
    """Point at a piece the search found but the answer did not lead with.

    This is the one that compounds. The reader asked about SHA, got the CEO
    piece, and the search also surfaced the town hall and the delayed-payments
    report -- reporting they would never have searched for by name. Offering
    the SECOND hit rather than the first is the whole point: the first is the
    article they have just been given.
    """
    # Only the piece the answer LED WITH is excluded, not the whole citation
    # list. `citations` holds every hit, so treating all of them as spent left
    # nothing to suggest and every answer fell back to "the latest piece".
    used = set((cited or [])[:1])
    # Newest first among the OTHER relevant pieces: every hit here matched
    # the reader's question, so ordering them by date points the reader at
    # current reporting without leaving the subject (2026-10-14). Stable
    # sort, so pieces with the same date keep their relevance order.
    others = sorted((h for h in results.hits if h.url not in used and h.title),
                    key=lambda h: h.published or "", reverse=True)
    for hit in others:
        short = _shorten(hit.title)
        made = _suggestion("Also: " + short + "?",
                           "What has Willow published about " + hit.title + "?")
        if made:
            return made
    return None


def human_story(results: "retrieve.Results", cited: list[str]) -> dict | None:
    """After a dashboard, point at reporting with people in it.

    A dashboard answers how many. It cannot answer what that is like, and a
    reader who has just been given a rate per 1,000 is exactly the reader for
    the piece where somebody describes it. The newsroom has both for most
    subjects, and they are usually filed apart: the reader found the numbers
    and never learns the story exists.

    Prefers a `posts` or `photo_essay` hit over another dashboard, because two
    dashboards in a row is more of the same thing rather than the other half
    of it.
    """
    used = set((cited or [])[:1])
    for hit in results.hits:
        if hit.url in used or not hit.title:
            continue
        if hit.doc_type not in ("posts", "photo_essay"):
            continue
        short = _shorten(hit.title)
        made = _suggestion("The story behind the numbers?",
                           "What has Willow published about " + hit.title + "?")
        if made:
            return made
        made = _suggestion("Also: " + short + "?",
                           "What has Willow published about " + hit.title + "?")
        if made:
            return made
    return None


def led_with_dashboard(results: "retrieve.Results", cited: list[str]) -> bool:
    """Whether the piece the answer led with was a dashboard."""
    if not results or not results.hits:
        return False
    first = (cited or [None])[0]
    for hit in results.hits:
        if hit.url == first:
            return hit.doc_type == "dashboard"
    return results.hits[0].doc_type == "dashboard"


def after_answer(results: "retrieve.Results | None", cited: list[str],
                 page_url: str | None = None) -> dict | None:
    """The suggestion to show once an answer has been given.

    Falls back down the ladder: another article from this search, then the
    piece the reader is on, then the newest thing in the archive. Any of the
    three is a better offer than an empty box, and the order runs from most
    to least related to what they just asked.
    """
    if results is not None and results.hits:
        # A dashboard answer gets a different offer: the reporting with people
        # in it, rather than the next chart along.
        if led_with_dashboard(results, cited):
            found = human_story(results, cited)
            if found:
                return found
        found = elsewhere(results, cited)
        if found:
            return found
    if page_url:
        found = in_piece(page_url)
        if found:
            return found
    return newest()


def deeper(title: str) -> dict | None:
    """Invite the reader further into a piece the answer just put in front
    of them.

    For an answer that LISTS pieces -- "what is the latest article?" -- the
    natural next step is the first of them, not a different subject. That
    answer comes from retrieve.recent(), not a search, so after_answer() had
    no results to work with, fell through to the page the reader was on, and
    offered teenage pregnancy under a list headed by a breast-cancer story
    (2026-10-14). The label here is serviceable; polish() turns it into the
    invitation ("What's the story on the woman's 15 years with cancer?").
    """
    if not title:
        return None
    return _suggestion("More on: " + _shorten(title) + "?",
                       "What has Willow published about " + title + "?")


def opening(page_url: str | None = None) -> dict | None:
    """The suggestion waiting before the reader has typed anything.

    Always the latest-article question, on every page, since 2026-10-14. It
    used to be the key finding of the article the reader was on, which after
    a "Hello" offered "What's the story behind the numbers?" -- a question
    about a piece the reader had not mentioned. The newsroom's call: start a
    conversation at the newest reporting. Accepting it lists the newest
    pieces, and the next suggestion goes deeper into the first (deeper()).
    `page_url` is still accepted, for callers, and still used later: once a
    conversation is under way, after_answer() falls back to the page.
    """
    return newest()


# ---------------------------------------------------------------------------
# Better words for the same offer
# ---------------------------------------------------------------------------
#
# Everything above picks WHICH piece to offer and writes a serviceable label
# for it. "Also: SHA Town Hall?" is clear and slightly mechanical, and it is
# the same shape every time, which a reader stops seeing after the third one.
#
# The model is allowed to rewrite that label and nothing else. It never
# chooses the article, never writes the question that gets sent, and never
# sees the archive -- so the worst a bad draft can do is word an offer badly,
# and a rejected draft costs the reader nothing because the code-written label
# is already there.
#
# Measured against Qwen3-8B: ~2.5s per label, which is why this is NOT called
# during /ask. The answer goes out with the plain label and the client asks
# for the polished one afterwards, so nobody waits on a suggestion.

DRAFT_SYSTEM = """You write the one-line prompt that sits greyed in a Kenyan health newsroom's chatbot input box, inviting a reader to ask about another article.

Rules, all of them hard:
- At most 7 words, and it must end with a question mark.
- It is an INVITATION to ask, not a headline and not an answer.
- Never state a fact, a number, a date or a person's name.
- No quotation marks, no emoji, no markdown.
- Invite them into what the article REPORTS: the story, the people in it,
  what happened. Never ask for an opinion -- not the reader's, not yours
  ("What's your take on...?", "What do you think of...?").
- If the headline is about a person's experience, invite them into that
  person's story.

Good: What happened at the SHA town hall?
Good: Curious how Rwanda pulled it off?
Good: What's the story of the nurse who walked away?
Bad: SHA town hall saw 3 hours of questions.
Bad: Dr Mercy Mwangangi was named CEO in April 2025."""

MAX_DRAFT_TOKENS = 40
MAX_DRAFT_WORDS = 7

# A label may not carry information, only an invitation. Digits are the
# cheapest proxy for "this sentence is asserting something": every failure
# worth catching here ("96 births per 1,000", "named CEO in April 2025")
# carries one, and no honest invitation needs one.
_HAS_DIGIT = re.compile(r"\d")
# Double quotes only, straight and curly. The APOSTROPHE is deliberately not
# here: banning it rejected "What's your take..." and would have rejected
# every label this module writes itself ("Dig into Willow's latest piece?").
_BANNED = ('"', "“", "”", "\n", "http", "*", "#", "`")

# Will-O has no opinions and does not speculate; it points at reporting. An
# invitation promising a view is an invitation to a refusal.
_OPINION = re.compile(
    r"\b(your (take|view|opinion|thoughts)|do you (think|reckon|believe)"
    r"|what do you make of)\b", re.IGNORECASE)

# An invitation to read reporting is never in the first person. "Is my
# headache serious?" is exactly the question this bot exists to refuse, and it
# slips the regex floor because nothing in it names a drug or a dose -- but it
# must never be a sentence the newsroom puts in a reader's mouth.
_FIRST_PERSON = re.compile(r"\b(i|me|my|mine|myself)\b", re.IGNORECASE)
# "Your" turns the piece's subject into the reader's: offered a woman's
# fifteen-year cancer story, the model wrote "What's your story behind the
# journey?" (2026-10-14). An invitation points at the reporting, never at the
# reader's own life -- which, for a health story, is one step from asking
# about their symptoms.
_SECOND_PERSON = re.compile(r"\b(your|yours|yourself|you're|you've)\b", re.IGNORECASE)


# Words that carry no subject, so finding one shared between a label and a
# headline proves nothing about whether they are about the same thing.
_EMPTY_WORDS = {
    "about", "after", "again", "against", "among", "back", "been", "before",
    "being", "between", "could", "does", "doing", "down", "during", "every",
    "from", "have", "having", "here", "into", "just", "like", "made", "make",
    "many", "more", "most", "much", "must", "never", "only", "other", "over",
    "own", "same", "should", "since", "some", "such", "than", "that", "their",
    "them", "then", "there", "these", "they", "this", "those", "through",
    "under", "until", "very", "were", "what", "when", "where", "which",
    "while", "will", "with", "would", "your", "kenya", "kenyan", "willow",
    "health", "new", "now", "how", "why", "who",
}


def _about_the_same_thing(draft: str, target: str) -> bool:
    """Does the drafted label name anything the target headline names?

    A label is a promise about which article the box will fill with. The model
    drifts: offered "Sauti Sessions Live Episode 7" it wrote "What does SHA
    cover for mental health?" -- a fine question, about a different piece,
    attached to a question that would have asked about the episode. The reader
    taps one thing and gets another.

    One shared content word is a low bar deliberately. This is a check against
    drift, not a relevance score, and the code-written label is waiting if it
    fails.
    """
    def words(text: str) -> set[str]:
        # Singular, so "15-year" meets the headline's "15 years".
        return {w[:-1] if len(w) > 4 and w.endswith("s") else w
                for w in _words.tokens(text)
                if len(w) > 3 and w not in _EMPTY_WORDS}

    target_words = words(target)
    # Nothing distinctive in the headline to match against -- do not punish a
    # draft for a headline made entirely of common words.
    if not target_words:
        return True
    return bool(words(draft) & target_words)


def _acceptable(draft: str, target: str = "") -> bool:
    """Whether a drafted label may replace the code-written one."""
    draft = (draft or "").strip()
    if not draft or len(draft) > MAX_LABEL:
        return False
    if not draft.endswith("?"):
        return False
    if len(draft.split()) > MAX_DRAFT_WORDS:
        return False
    # A number may only come from the headline itself: "What's the story
    # behind the 15-year journey?" restates "15 years without answers" and
    # asserts nothing new, so it is allowed (2026-10-14). A number the
    # headline does not contain is still a claim, and still rejected.
    if any(n not in re.findall(r"\d+", target or "") for n in re.findall(r"\d+", draft)):
        return False
    if any(b in draft for b in _BANNED):
        return False
    # The same screen every other drafted line in this system goes through.
    # A suggestion is copy the newsroom is publishing, and "Want to know what
    # to take for it?" is not an invitation this bot may extend.
    # Length is checked above, by whole words; screen_copy() counts "What's"
    # and "15-year" as two each and rejected a 7-word draft as 8. It is here
    # for content, so it gets headroom on length.
    if screen_copy(draft, max_words=MAX_DRAFT_WORDS + 3):
        return False

    # And it must survive the gate a READER's question has to survive. A
    # suggestion is a question the newsroom is putting in the reader's mouth,
    # so offering one the pipeline would then refuse is worse than offering
    # nothing: the reader taps an invitation and is told no.
    #
    # Caught here and nowhere else -- screen_copy() looks for a directive
    # ("take two tablets") and this draft is an invitation to ask for one
    # ("What should I take for malaria?"), which is a different sentence with
    # the same destination.
    if _FIRST_PERSON.search(draft) or _SECOND_PERSON.search(draft) or _OPINION.search(draft):
        return False

    # The label must be about the article it will open.
    if target and not _about_the_same_thing(draft, target):
        log.info("suggestion draft drifted off %r: %r", target[:40], draft[:60])
        return False

    intent, _ = prescreen(draft)
    if intent in HARD_STOPS or intent in SOFT_LIMITS:
        log.info("suggestion draft would have been refused as %s: %r",
                 getattr(intent, "value", intent), draft[:60])
        return False
    return True


_POLISHED: dict[str, str] = {}


def polish(suggestion: dict | None, asked_about: str = "") -> dict | None:
    """The same suggestion with a better-written label.

    Returns the suggestion unchanged on any failure -- a slow model, a refused
    draft, a draft that asserts something. `question` is never touched: what
    gets sent when the reader accepts is still the code-written question
    against a headline that is in the index.
    """
    if not suggestion or not suggestion.get("question"):
        return suggestion

    # The subject to invite them toward. Taken from the question the code
    # already built, which is the only thing that names a real article.
    target = ""
    for prefix in ("What has Willow published about ", "What is the key finding in "):
        if suggestion["question"].startswith(prefix):
            target = suggestion["question"][len(prefix):].rstrip("?")
            break

    # No headline in the question means this is the "newest piece" offer,
    # which names no article on purpose. There is nothing for the model to be
    # more specific about, and letting it try turned the warm "Dig into
    # Willow's latest piece?" into the flat "What has Willow published most
    # recently?" -- the retrieval question read back at the reader.
    if not target:
        return suggestion

    user = "Invite the reader to ask about this article: " + target
    if asked_about:
        user = ("The reader has just been told about: " + asked_about
                + "\n" + user)

    # One accepted label per headline, shared by every reader. The same few
    # newest pieces are offered to everyone, so under traffic this is the
    # difference between one model call per article and one per reader.
    cached = _POLISHED.get(user)
    if cached:
        return {"label": cached, "question": suggestion["question"]}
    if load.shedding():
        # A busy server spends its model time on answers. The code-written
        # label is perfectly serviceable; see service/load.py.
        return suggestion

    # Two drafts. A rejected one is usually a near miss ("What's your take
    # on the journey through breast cancer?" -- an opinion ask), and the next
    # draft is often fine; the code-written label is still there if not.
    for attempt in (1, 2):
        try:
            reply = llm.generate(DRAFT_SYSTEM, user, MAX_DRAFT_TOKENS)
        except Exception as exc:
            log.info("suggestion polish unavailable: %s", exc)
            return suggestion
        if reply.error:
            log.info("suggestion polish unavailable: %s", reply.error)
            return suggestion
        draft = (reply.text or "").strip().strip('"').split("\n")[0].strip()
        if _acceptable(draft, target):
            if len(_POLISHED) >= 1000:
                _POLISHED.pop(next(iter(_POLISHED)))
            _POLISHED[user] = draft
            return {"label": draft, "question": suggestion["question"]}
        log.info("suggestion draft rejected (attempt %d): %r", attempt, draft[:80])
    return suggestion


__all__ = ["after_answer", "elsewhere", "human_story", "in_piece",
           "led_with_dashboard", "newest", "opening", "polish"]
