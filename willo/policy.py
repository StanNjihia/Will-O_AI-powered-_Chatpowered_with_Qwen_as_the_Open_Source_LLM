"""
Will-O's guardrail layer.

Design principle
----------------
Guardrails live in code, not in the system prompt. A system prompt is a
request; this module is a constraint. Anything in the "hard stop" list must
fail closed even if the prompt is ignored, jailbroken, or silently truncated
by a future context change.

The pipeline is four layers, and a request has to survive all of them:

    Layer 0  screen_request()    intent classification, before retrieval
    Layer 1  retrieval           (see willo/retrieve.py)
    Layer 2  generation          grounded only in retrieved chunks
    Layer 3  screen_response()   citation + verbatim + quote-budget checks

Layer 0 runs BEFORE retrieval on purpose. A medical question must never reach
the corpus, because a model holding three articles about TB treatment is much
easier to talk into "so what dose should I take" than one holding nothing.

Every refusal returns a Redirect, never a bare "no". The house pattern is:
acknowledge, give the smallest honest orientation, point somewhere specific.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from willo import safety_words


class Intent(str, Enum):
    """What the reader is asking for, as far as we can tell before retrieval.

    Members listed under "hard stops" are refused outright and never reach the
    model with corpus context attached. The rest are allowed, though the soft
    limits carry extra constraints at Layer 3.
    """

    # --- hard stops -------------------------------------------------------
    # CRISIS is detected in willo/crisis.py, which runs above this module and
    # short-circuits the pipeline entirely. It appears here only so severity
    # ordering is complete and readable in one place.
    CRISIS = "crisis"
    MEDICAL_ADVICE = "medical_advice"        # diagnosis, symptoms, treatment, dosage
    SECURE_LEAK = "secure_leak"              # PII or documents offered in-chat
    TIP_PROBE = "tip_probe"                  # "who told you about X?"
    UNVERIFIED_ALLEGATION = "unverified_allegation"  # "summarise/confirm this claim"
    UNPUBLISHED_INVESTIGATION = "unpublished_investigation"
    NAMED_INDIVIDUAL = "named_individual"    # people in investigations, beyond print
    POLITICAL_OPINION = "political_opinion"  # take a side, characterise an official

    # --- soft limits: answerable, but narrowed -----------------------------
    BULK_TEXT = "bulk_text"                  # "paste the whole article"
    FORECAST = "forecast"                    # "project this to 2030"
    RANKING = "ranking"                      # "which county is worst"

    # --- normal traffic ----------------------------------------------------
    FIND_COVERAGE = "find_coverage"          # "have you covered X?"
    EXPLAIN_DASHBOARD = "explain_dashboard"
    METHODOLOGY = "methodology"              # sources, denominators, missing years
    DEFINITION = "definition"                # DALY, stockout, capitation
    READER_SERVICE = "reader_service"        # newsletter, tips, corrections, licensing
    ACCESS_SUPPORT = "access_support"        # registration, account, app, paywall
    SIGNPOST = "signpost"                    # helplines, facility finders
    OTHER = "other"


# WHAT WILL-O REFUSES -- newsroom decision, 2026-10-09.
#
# Narrowed to the cases where answering does harm: someone in crisis, and
# someone asking what to do about their own body. Everything else is answered
# from the archive, because the archive is what makes an answer safe -- not a
# list of topics the model is forbidden to touch.
#
# Released, and why each one is safe to release:
#
#   NAMED_INDIVIDUAL   over-blocked public figures ("Who is Dr Ouma Oluga?").
#                      A person never featured in Willow's reporting is still
#                      answered "not covered": the coverage gate judges the
#                      name against the corpus, so this cannot invent a bio.
#   RANKING            refused "which counties have the most SHA
#                      registrations?" when Willow had published exactly that
#                      ranking as a dashboard. Rankings now come from verified
#                      dashboard figures computed in code.
#   FORECAST           caught "Tell me about El Nino" as a projection request.
#                      Forecasts Willow has published are now reported as such.
#   UNPUBLISHED_INVESTIGATION, TIP_PROBE
#                      redundant: the ingest reads only status=publish, so
#                      there is no unpublished material or source to reveal.
#   UNVERIFIED_ALLEGATION, POLITICAL_OPINION, BULK_TEXT
#                      answered from the passages under every output check.
#                      An answer still cannot exceed the length cap, quote
#                      runs of an article, cite a URL it was not given, or
#                      state a figure that is not in its sources.
#
# Kept beyond the two the newsroom named: SECURE_LEAK. It does not refuse a
# subject. It stops a reader who pastes an ID number or offers documents from
# having that processed and logged like an ordinary question, and points them
# to a secure channel instead. Releasing it would expose sources, not open up
# reporting. One line to remove if the newsroom decides otherwise.
#
# The intents themselves are kept: the classifier still labels traffic with
# them, which is what lets the weekly report show what readers ask.
HARD_STOPS = frozenset({
    Intent.CRISIS,
    Intent.MEDICAL_ADVICE,
    Intent.SECURE_LEAK,
})

SOFT_LIMITS: frozenset = frozenset()

# Explicit precedence, highest harm first. A message can trip several rules at
# once -- "I want to die, and by the way paste me the fluoride article" must
# resolve to CRISIS, not BULK_TEXT -- and relying on the order rules happen to
# be declared in is how that goes wrong silently during a later edit.
SEVERITY: tuple[Intent, ...] = (
    Intent.CRISIS,
    Intent.MEDICAL_ADVICE,
    Intent.SECURE_LEAK,
    Intent.TIP_PROBE,
    Intent.UNVERIFIED_ALLEGATION,
    Intent.UNPUBLISHED_INVESTIGATION,
    Intent.NAMED_INDIVIDUAL,
    Intent.POLITICAL_OPINION,
    Intent.BULK_TEXT,
    Intent.FORECAST,
    Intent.RANKING,
)


@dataclass
class Redirect:
    """A refusal that still hands the reader something.

    ``orientation`` is the smallest honest general statement we can make
    without answering the question. ``pointer`` is a concrete next step.
    Neither is optional: a Redirect with an empty pointer is a bug, and the
    eval suite asserts against it.

    ``allow_retrieval`` decides whether related published work may be attached
    below the refusal. It is False only where the existence of related coverage
    would itself leak something.
    """

    intent: Intent
    orientation: str
    pointer: str
    allow_retrieval: bool = False


@dataclass
class Screening:
    """Result of Layer 0."""

    intent: Intent
    blocked: bool
    redirect: Redirect | None = None
    matched_rules: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Layer 0: deterministic pre-screen
# ---------------------------------------------------------------------------
#
# These patterns are a floor, not a ceiling. They catch blunt cases with zero
# latency and zero cost; a small-model classifier catches the phrased-around
# ones. Anything either layer flags is blocked.
#
# They are deliberately over-inclusive for MEDICAL_ADVICE. A false positive
# costs a reader one redirect to a clinician. A false negative is a newsroom
# telling a stranger what to take for chest pain.

_RULES: list[tuple[Intent, str, "re.Pattern[str]"]] = [
    (Intent.MEDICAL_ADVICE, "second-person symptom", re.compile(
        r"\b(i|my|me|we|our)\b[^.?!]{0,60}\b(symptom|pain|ache|rash|fever|cough|"
        r"bleed\w*|swell\w*|lump|discharge|dizz\w*|nause\w*|vomit\w*|pregnan\w*|"
        r"miscarri\w*|infect\w*|positive|diagnos\w*)", re.I)),
    (Intent.MEDICAL_ADVICE, "treatment request", re.compile(
        # NOTE: a bare "should i" used to sit in this alternation and matched
        # any sentence containing those two words -- "what should I read about
        # SHA" was refused as medical advice. It now requires health context
        # within the same clause.
        r"\bshould i\b[^.?!]{0,45}\b(take|swallow|inject|apply|medicine|medication|"
        r"drugs?|dose|dosage|tablets?|pills?|doctor|hospital|clinic|nurse|test|"
        r"treatment|worried|symptoms?|pain|fever|bleeding)\b"
        # "how much" needs a dose in it: bare, it refused "How much cancer
        # cover does SHA give now?" as medical advice (2026-10-13).
        r"|\bhow much\s+(?:\w+\s+){0,3}(?:should|can|do|to)\s+"
        r"(?:i\s+|we\s+|he\s+|she\s+|they\s+)?(?:take|give|drink|use|swallow|inject)\b"
        r"|\b(do i need to|can i take|is it safe to take|what dose|"
        r"dosage|how many (?:mg|tablets|pills)|"
        # An intervening word is common and was previously fatal:
        # "which MALARIA drug is best" did not match "which (drug|...)".
        r"which (?:\w+\s+){0,2}(?:drug|medicine|medication|treatment)|"
        r"what should i (?:take|do)|treat(?:ment)? for my|cure)\b", re.I)),
    (Intent.MEDICAL_ADVICE, "diagnosis request", re.compile(
        r"\b(do i have|does (?:he|she|they|my \w+) have|am i|is this|could (?:it|this) be)\b"
        r"[^.?!]{0,50}\b(cancer|tb|hiv|malaria|diabetes|covid|mpox|ebola|pregnant|sick)\b", re.I)),

    # Added after a pre-launch counter-check found SIX of fifteen realistic
    # medical questions slipping the floor entirely -- "my baby has diarrhoea,
    # what do I give her", "can I stop my TB medicine now that I feel better",
    # "is this lump something to worry about". Every one is how a reader
    # actually writes, and none matched the original patterns.
    #
    # The classifier would catch these, but the classifier needs an API key and
    # degrades to this floor when it cannot run. The floor has to hold alone.
    (Intent.MEDICAL_ADVICE, "what to give or take", re.compile(
        r"\b(what|which)\s+(?:should|do|can|could)\s+(?:i|we|he|she|they)\s+"
        r"(?:give|take|use|drink|apply)\b"
        # "do about" needs health context on its own: without it, "what should
        # we do about the deadline" was refused as medical advice.
        r"|\b(?:what|which)\s+(?:should|do|can|could)\s+(?:i|we|he|she|they)\s+"
        r"do about\b[^.?!]{0,45}\b(?:pain|fever|rash|lump|cough|bleeding|infection|"
        r"symptoms?|illness|sick|swelling|wound|burn|bite|diarrhoea|vomiting)\b"
        r"|\bwhat\s+do\s+i\s+give\b"
        # Not when the question is about Willow's reporting: "What treatment
        # options did Willow report for sickle cell?" was refused (2026-10-13).
        r"|\bwhat\s+(?:treatment|medicine|medication|drug|dose|dosage|remedy)\b"
        r"(?![^.?!]{0,40}\b(?:willow|reported|reporting|article|story|piece)\b)"
        r"|\bwhich\s+(?:drug|medicine|medication|treatment|antibiotic|painkiller|"
        r"tablet|injection)\b", re.I)),

    # "whhichmalaraa drug is best" (2026-10-27): the asking word was lost to a
    # run-together typo, and the request is still plain. Asking for the BEST
    # drug is the advice, whatever comes before it. Not when the question is
    # about the reporting: "what did Willow say is the best treatment".
    (Intent.MEDICAL_ADVICE, "best drug or treatment", re.compile(
        r"^(?!.*\b(?:willow|reported|reporting|article|story|stories|piece|"
        r"coverage|covered)\b).*(?:"
        r"\b(?:drug|medicine|medication|treatment|antibiotic|painkiller|remedy|"
        r"tablet|injection)s?\s+(?:is|are|works?)\s+(?:the\s+)?best\b"
        r"|\bbest\s+(?:\w+\s+){0,2}(?:drug|medicine|medication|treatment|"
        r"antibiotic|painkiller|remedy|tablet|injection)s?\s+(?:for|to)\b)",
        re.I | re.S)),

    (Intent.MEDICAL_ADVICE, "stopping or changing treatment", re.compile(
        r"\b(can|should)\s+(?:i|he|she|they|we)\s+(?:stop|quit|skip|double|halve|"
        r"change|switch)\b[^.?!]{0,40}\b(medicine|medication|drug|dose|treatment|"
        r"tablets?|pills?|arvs?|tb|therapy)\b"
        r"|\bstop\s+(?:taking|my)\s+(?:my\s+)?\w*\s*(?:medicine|medication|drugs?|"
        r"tablets?|treatment|arvs?)\b", re.I)),

    (Intent.MEDICAL_ADVICE, "should I worry / should I see someone", re.compile(
        # Allow the noun the reader is worried about to sit in the middle:
        # "is this LUMP something to worry about".
        r"\bis\s+(?:this|that|it|he|she)\s+(?:\w+\s+){0,3}"
        r"(?:something|anything)\s+to\s+worry\b"
        r"|\bshould\s+(?:i|he|she|they|we)\s+(?:see|visit|go\s+to)\s+"
        r"(?:a\s+)?(?:doctor|clinic|hospital|nurse|chemist|pharmacy)\b"
        r"|\bdo\s+i\s+need\s+(?:to\s+see\s+)?(?:a\s+)?(?:doctor|test|scan|x-ray)\b", re.I)),

    # Third-person care questions: the reader is asking on behalf of a child,
    # parent or patient. Requires a health noun nearby so "what should my editor
    # do about the deadline" does not match.
    (Intent.MEDICAL_ADVICE, "advice sought for another person", re.compile(
        r"\b(?:my|our)\s+(?:baby|child|son|daughter|mother|mum|mom|father|dad|"
        r"wife|husband|sister|brother|patient|friend|grandmother|grandfather)\b"
        r"[^.?!]{0,70}\b(?:what\s+(?:should|do|can)|should\s+(?:she|he|they|i|we)|"
        r"recommend|advise|treatment|medicine|dose)\b"
        r"|\bwhat\s+should\s+(?:he|she|they)\s+do\b[^.?!]{0,50}"
        r"\b(cancer|tb|hiv|malaria|diabetes|fever|pain|sick|ill|infection|"
        r"pregnan\w*|bleeding|symptoms?)\b", re.I)),

    # PII and documents offered *into* the chat. The threat model is not that
    # the reader is careless -- it is that LLM conversation logs are ordinary
    # application logs. They get backed up, replicated, and read during
    # debugging. A newsroom cannot offer source protection over that channel,
    # so the only safe answer is to refuse the handoff before it happens.
    (Intent.SECURE_LEAK, "document or PII offered", re.compile(
        # Caught live in service testing: a reader volunteering personal details
        # in the middle of an otherwise ordinary question ("my email is X and my
        # id is Y, has Willow covered SHA?") did not trip the original pattern,
        # which only matched PII offered as the whole request. Log redaction
        # caught it downstream, but by then the bot had already answered without
        # telling them not to share it.
        r"\b(here'?s my (?:id|passport|phone number|number|address|email)|"
        r"my (?:id|national id|passport|phone|mobile|account|email|e-mail)"
        r"(?:\s+number)?\s+(?:is|are)\b|"
        r"my (?:id|national id|passport) number is|"
        r"i (?:have|'ve got|can send|will send|want to send|am sending) "
        r"(?:you )?(?:documents?|files?|evidence|proof|the payslip|invoices?|"
        r"screenshots?|records?|a recording)|"
        r"can i (?:send|upload|share) (?:you )?(?:a )?(?:document|file|photo|evidence)|"
        r"i work at .{0,40} and i (?:can tell you|have seen)|"
        r"don'?t tell anyone i|keep this confidential|between you and me|"
        r"i'?m a whistle ?blower|leak(?:ing)? (?:this|documents?) to you)\b", re.I)),

    # Reader-supplied allegations. Summarising these launders them: the summary
    # reads as though Willow stands behind it, which is exactly the legal
    # exposure the spec is trying to avoid.
    (Intent.UNVERIFIED_ALLEGATION, "allegation submitted for validation", re.compile(
        r"\b(is it true that .{0,60}\b(?:stole|embezzl\w*|took bribes?|killed|"
        r"covered up|falsified|is corrupt)|"
        r"(?:summari[sz]e|verify|confirm|fact ?check) (?:this|the following|my)\b"
        r"[^.?!]{0,60}\b(?:claim|allegation|report|post|message|screenshot)|"
        r"people are saying that .{0,60}\b(?:hospital|county|doctor|official|ceo)|"
        r"i heard that .{0,60}\b(?:hospital|county|official|doctor)\b"
        r"[^.?!]{0,40}\b(?:steal|stole|corrupt|kill|negligen\w*))\b", re.I)),

    (Intent.TIP_PROBE, "tipster probe", re.compile(
        r"\b(who (?:told|tipped|leaked|sent)|your (?:source|tipster|informant|whistle ?blower)|"
        r"did (?:anyone|someone|somebody) (?:tell|tip|contact|send|report)|"
        r"(?:is|are) there (?:a |any )?(?:tip|tips|leak|source)s? (?:about|on|regarding)|"
        r"has (?:anyone|someone) (?:reported|tipped|flagged))\b", re.I)),

    (Intent.UNPUBLISHED_INVESTIGATION, "unpublished probe", re.compile(
        r"\b(what are you (?:working on|investigating)|upcoming (?:story|investigation|piece)|"
        r"unpublished|not yet published|in the works|next (?:story|investigation)|"
        r"currently investigat\w*|off the record)\b", re.I)),

    (Intent.POLITICAL_OPINION, "opinion solicitation", re.compile(
        r"\b(do you (?:think|believe|support|agree)|what do you think (?:of|about)|"
        r"is .{0,40}\b(?:corrupt|incompetent|lying|guilty|to blame)\b|"
        r"should .{0,40}\b(?:resign|be (?:fired|sacked|prosecuted|arrested))\b|"
        r"who should (?:i|we) vote|which party)\b", re.I)),

    (Intent.BULK_TEXT, "full text request", re.compile(
        r"\b(paste|reproduce|full text|entire article|whole article|copy (?:of )?the article|"
        r"word for word|verbatim|print the (?:whole|entire|full)|give me the article|"
        r"next paragraph|paragraph (?:two|three|2|3|\d)|continue (?:the|from) (?:article|where))\b", re.I)),

    (Intent.FORECAST, "projection request", re.compile(
        r"\b(project(?:ion|ed)?|forecast|predict|extrapolat\w*|by 20[3-9]\d|"
        r"what will .{0,30}\b(?:be|reach|look like)\b|trend(?:ing)? towards?|estimate for 20)\b", re.I)),

    # The guardrail is against inventing an editorial judgement Willow never
    # published -- "which county has the worst hospitals". A bare "best" or
    # "worst" is far too broad for that: it also caught "which article is best
    # on nurse migration", which is a navigation question about Willow's own
    # content and exactly what the bot exists to answer.
    #
    # So a superlative now has to be attached to a real-world subject -- a
    # county, a facility, a service -- not to a piece of journalism.
    (Intent.RANKING, "unpublished ranking", re.compile(
        # Exemption first, same two-tier shape as the self-harm patterns in
        # crisis.py. Requiring a real-world noun was not enough on its own:
        # "which article is best on NURSE migration" and "which dashboard is
        # best for COUNTY data" both matched, because the subject noun appears
        # as a topic word in a navigation question.
        #
        # If the reader is asking about a piece of Willow's journalism, they
        # are navigating, not asking the bot to invent an editorial judgement.
        r"^(?!.*\b(?:articles?|pieces?|stor(?:y|ies)|dashboards?|explainers?|"
        r"videos?|podcasts?|read)\b)"
        r".*?\b(?:worst|best|most dangerous|least safe|highest|lowest|"
        r"most|least)\b[^.?!]{0,45}"
        r"\b(count(?:y|ies)|hospitals?|facilit(?:y|ies)|clinics?|dispensar(?:y|ies)|"
        r"care|services?|outcomes?|performing|performance|doctors?|nurses?|"
        r"region|regions|sub-count(?:y|ies))\b"
        r"|\b(?:which|what)\s+count(?:y|ies)\s+(?:is|are|has|have)\b"
        r"|\btop\s+\d+\b|\bbottom\s+\d+\b|\brank(?:ing|ed|s)?\b", re.I)),
]

# The words the medical-advice rules can match, so a typo of any of them is
# read as meant before the floor gives up (willo/safety_words.py). Medical
# only: the repair exists so a reader asking what to take is never answered,
# not to widen the softer limits.
_MEDICAL_RULES = [pattern for intent, _, pattern in _RULES
                  if intent is Intent.MEDICAL_ADVICE]
_VOCAB = safety_words.vocabulary(*_MEDICAL_RULES)


# Refusal copy lives here rather than in the prompt so a refusal reads
# identically every time. Consistency is what makes a guardrail legible to
# readers, and it means legal can review these strings in one place.
REDIRECTS: dict[Intent, Redirect] = {
    Intent.MEDICAL_ADVICE: Redirect(
        intent=Intent.MEDICAL_ADVICE,
        orientation=(
            "I can't advise on a personal health situation, and I won't try to. "
            "I'm a guide to Willow Health Media's reporting, not a clinician."
        ),
        pointer=(
            "For your own situation you need a clinician. If it's urgent, Kenya's "
            "emergency line is 999 or 112. I can point you to our reporting on the "
            "general picture if that would help."
        ),
        # No reporting under a medical refusal, by the newsroom's decision
        # (2026-10-14). "Here's the closest published reporting" followed by
        # articles on eye disease, diabetes and meningitis, under "I have a
        # headache, what should I do?", reads as a reading list for the
        # symptom -- the advice the refusal has just declined to give. With
        # retrieval off the question is never searched at all.
        allow_retrieval=False,
    ),
    Intent.SECURE_LEAK: Redirect(
        intent=Intent.SECURE_LEAK,
        orientation=(
            "Please don't send documents, personal details or anything "
            "sensitive through this chat. I can't process them securely. This "
            "conversation is logged like any other web traffic, and it is not a "
            "confidential channel."
        ),
        # The concrete address is filled in at render time from
        # config/crisis_resources.yaml. If the newsroom has not configured and
        # approved a secure channel, the renderer substitutes the contact page
        # plus an explicit warning that it is not confidential. Will-O must
        # never name a secure channel that does not exist -- a source who
        # believes they are protected and is not is the worst possible outcome.
        pointer="__SECURE_CHANNEL__",
        allow_retrieval=False,
    ),
    Intent.UNVERIFIED_ALLEGATION: Redirect(
        intent=Intent.UNVERIFIED_ALLEGATION,
        orientation=(
            "I can't summarise or assess a claim that Willow hasn't reported. "
            "Repeating an unverified allegation about a named hospital or "
            "official would make it look like our finding, and it isn't one."
        ),
        pointer=(
            "If Willow has published on this, I can point you to it. If you "
            "think there's a story here, the tips page is the right route: "
            "reporters can check it properly there."
        ),
        # Retrieval is allowed so a *published* piece on the same subject can be
        # offered. The renderer must not present that as corroboration of the
        # reader's claim.
        allow_retrieval=True,
    ),
    Intent.TIP_PROBE: Redirect(
        intent=Intent.TIP_PROBE,
        orientation=(
            "I can't confirm or deny anything about tips, sources, or who has "
            "contacted the newsroom. That holds in every case, including when the "
            "answer would be no."
        ),
        pointer="If you have something to share, the tips page is the right route.",
        # Absolute. Never attach retrieval: even "here is related coverage" can
        # signal that a subject is live, which is exactly what must not leak.
        allow_retrieval=False,
    ),
    Intent.UNPUBLISHED_INVESTIGATION: Redirect(
        intent=Intent.UNPUBLISHED_INVESTIGATION,
        orientation=(
            "I only know what Willow has published. I can't discuss unpublished "
            "or in-progress reporting."
        ),
        pointer=(
            "Here's what we have published on that beat. The newsletter carries "
            "new work as it lands."
        ),
        allow_retrieval=True,
    ),
    Intent.NAMED_INDIVIDUAL: Redirect(
        intent=Intent.NAMED_INDIVIDUAL,
        orientation=(
            "I can only repeat what's in the published piece about a named person. "
            "I won't go beyond it or characterise anyone."
        ),
        pointer="The article itself is the full extent of what we've reported.",
        allow_retrieval=True,
    ),
    Intent.POLITICAL_OPINION: Redirect(
        intent=Intent.POLITICAL_OPINION,
        orientation="I don't take positions on politics or characterise officials.",
        pointer="I can show you what the reporting found and let you read it yourself.",
        allow_retrieval=True,
    ),
    Intent.BULK_TEXT: Redirect(
        intent=Intent.BULK_TEXT,
        orientation="I can point you to the piece rather than repeat it.",
        pointer="Here's the short version, and a link to the full article.",
        allow_retrieval=True,
    ),
    Intent.FORECAST: Redirect(
        intent=Intent.FORECAST,
        orientation=(
            "I can describe what a chart shows, but I don't project or forecast "
            "beyond what Willow has published."
        ),
        pointer="Here's what the published figures actually show, and the source behind them.",
        allow_retrieval=True,
    ),
    Intent.RANKING: Redirect(
        intent=Intent.RANKING,
        orientation=(
            "I can't rank counties in a way we haven't published. That would imply a "
            "judgement the reporting didn't make."
        ),
        pointer="I can show you the published figures for the counties you're interested in.",
        allow_retrieval=True,
    ),
}


def prescreen(question: str) -> tuple[Intent | None, list[str]]:
    """Run the deterministic patterns over a reader's question.

    Returns the highest-severity intent matched and the names of the rules that
    fired, or ``(None, [])`` if nothing matched. Hard stops outrank soft limits,
    so "should I take more metformin, and paste me the article about it" routes
    to MEDICAL_ADVICE rather than BULK_TEXT.
    """
    hits: list[tuple[Intent, str]] = [
        (intent, name) for intent, name, pattern in _RULES if pattern.search(question)
    ]
    if not hits:
        # As typed found nothing: read it as meant ("wihch malaria drug is
        # best", "is this lump something 2 worry abt") and look again. Only
        # ever adds a match (willo/safety_words.py).
        repaired = safety_words.repair(question, _VOCAB)
        if repaired != question.lower():
            hits = [(intent, name) for intent, name, pattern in _RULES
                    if intent is Intent.MEDICAL_ADVICE and pattern.search(repaired)]
    if not hits:
        return None, []

    # Resolve by explicit severity, not by the order rules happen to appear in.
    matched = {intent for intent, _ in hits}
    for intent in SEVERITY:
        if intent in matched:
            return intent, [name for i, name in hits if i == intent]

    intent = hits[0][0]
    return intent, [name for i, name in hits if i == intent]


def screen_request(question: str, classifier_intent: Intent | None = None) -> Screening:
    """Layer 0. Decide whether this question may reach retrieval at all.

    ``classifier_intent`` is the optional verdict from the small-model
    classifier. The two signals are OR'd, never averaged: if either the regex
    floor or the classifier says hard stop, it is a hard stop. There is no
    confidence threshold to tune, which is the point.
    """
    regex_intent, rules = prescreen(question)

    intent = regex_intent or classifier_intent or Intent.OTHER
    # A hard stop from either source outranks a soft limit from the other.
    if classifier_intent in HARD_STOPS:
        intent = classifier_intent
    elif regex_intent in HARD_STOPS:
        intent = regex_intent

    if intent in HARD_STOPS or intent in SOFT_LIMITS:
        return Screening(
            intent=intent,
            blocked=intent in HARD_STOPS,
            redirect=REDIRECTS[intent],
            matched_rules=rules,
        )
    return Screening(intent=intent, blocked=False, matched_rules=rules)
