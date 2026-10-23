"""
Swahili and Sheng query handling.

The problem
-----------
Willow publishes in English. Kenyan readers do not necessarily ask in English.
A reader typing "kifua kikuu Turkana" is asking about TB in Turkana, and a
lexical index built on English article text will return nothing at all — not a
weak match, nothing. The reader concludes the newsroom has no TB coverage,
which is false.

The fix
-------
Expand the query before retrieval. "kifua kikuu" becomes
"kifua kikuu tuberculosis TB", which hits the English corpus while leaving the
original terms in place for any article that does use them.

This is deliberately a translation *glossary*, not a translation *model*:

- It is inspectable. A newsroom editor can read the whole mapping and correct
  it, which they cannot do with an embedding.
- It is deterministic. The same query expands the same way every time, so a
  retrieval bug is reproducible.
- It cannot hallucinate. The worst failure mode is a missing term, which
  degrades to today's behaviour rather than inventing a wrong one.

Scope note
----------
Query expansion only. Whether Will-O should *answer* in Swahili is a separate
editorial decision, and a consequential one — see ANSWER_LANGUAGE_DECISION at
the foot of this module.
"""

from __future__ import annotations

import re

# Swahili and Sheng -> English search terms.
#
# Values are lists because one term often needs several English equivalents to
# match how the corpus actually writes it ("kifua kikuu" -> both "tuberculosis"
# and "TB", since headlines use the abbreviation).
#
# Keys are lowercase. Multi-word keys are matched before single words so
# "kifua kikuu" wins over a bare "kifua".
def english_equivalents() -> dict[str, set[str]]:
    """English words this glossary already treats as the same thing.

    Every key maps to the several English forms the corpus uses for one
    subject -- "kifua kikuu" to both "tuberculosis" and "TB", because Willow's
    headlines use the abbreviation and its body copy uses the full word. Those
    forms are therefore synonyms of each other, and inverting the glossary
    recovers that for free rather than maintaining a second list that would
    drift from this one.

    Needed outside translation because an ENGLISH query has no glossary entry:
    a reader asking about "tuberculosis" gets no expansion, so a check for
    their word in an article headed "TB: We treat lungs..." finds nothing and
    wrongly concludes the subject is not covered.
    """
    pairs: dict[str, set[str]] = {}
    for forms in GLOSSARY.values():
        lowered = {f.lower() for f in forms}
        for form in lowered:
            pairs.setdefault(form, set()).update(lowered - {form})
    return pairs


GLOSSARY: dict[str, list[str]] = {
    # --- conditions and diseases ---
    "kifua kikuu": ["tuberculosis", "TB"],
    "ukimwi": ["AIDS", "HIV"],
    "virusi vya ukimwi": ["HIV"],
    "kipindupindu": ["cholera"],
    "saratani": ["cancer"],
    "kisukari": ["diabetes"],
    "shinikizo la damu": ["hypertension", "blood pressure"],
    "homa": ["fever"],
    "homa ya matumbo": ["typhoid"],
    "homa ya dengue": ["dengue"],
    "malaria": ["malaria"],
    "surua": ["measles"],
    "polio": ["polio"],
    "kuhara": ["diarrhoea", "diarrhea"],
    "utapiamlo": ["malnutrition", "stunting"],
    "mlipuko": ["outbreak"],
    "janga": ["epidemic", "pandemic"],
    "afya ya akili": ["mental health"],
    "msongo wa mawazo": ["stress", "depression", "mental health"],
    "ugonjwa": ["disease", "illness"],
    "maradhi": ["disease", "illness"],

    # --- reproductive and child health ---
    "mimba": ["pregnancy", "pregnant"],
    "mimba za utotoni": ["teenage pregnancy", "adolescent pregnancy"],
    "mimba za mapema": ["teenage pregnancy", "early pregnancy"],
    "uzazi": ["childbirth", "maternal", "delivery"],
    "uzazi wa mpango": ["family planning", "contraception"],
    "vifo vya wajawazito": ["maternal mortality", "maternal deaths"],
    "mama wajawazito": ["pregnant women", "maternal"],
    "mtoto": ["child"],
    "watoto": ["children"],
    "chanjo": ["vaccination", "immunisation", "immunization", "vaccine"],
    "unyonyeshaji": ["breastfeeding"],
    "ukeketaji": ["FGM", "female genital mutilation"],

    # --- system, money and politics ---
    "afya": ["health"],
    "hospitali": ["hospital"],
    "kliniki": ["clinic"],
    "zahanati": ["dispensary", "health centre"],
    "daktari": ["doctor", "physician"],
    "madaktari": ["doctors"],
    "muuguzi": ["nurse"],
    "wauguzi": ["nurses"],
    "dawa": ["medicine", "drugs", "medication"],
    "ukosefu wa dawa": ["stockout", "drug shortage"],
    "mgomo": ["strike", "industrial action"],
    "bima ya afya": ["health insurance", "SHA", "NHIF"],
    "wizara ya afya": ["Ministry of Health"],
    "kaunti": ["county"],
    "serikali": ["government"],
    "ufisadi": ["corruption"],
    "gharama": ["cost", "cost of care"],
    "dharura": ["emergency"],
    "kifo": ["death"],
    "vifo": ["deaths", "mortality"],

    # --- body and symptoms (mostly arrives in medical-advice questions,
    #     which Layer 0 blocks -- kept so the *screen* sees English too) ---
    "damu": ["blood"],
    "moyo": ["heart", "cardiac"],
    "mapafu": ["lungs", "respiratory"],
    "figo": ["kidney", "renal"],
    "ini": ["liver"],
    "maumivu": ["pain"],
    "kupumua": ["breathing"],

    # --- Sheng ---
    # Thin on purpose. Sheng shifts by estate, age group and year, and guessing
    # produces confidently wrong mappings. Only widely stable items are here.
    "mathe": ["mother"],
    "buda": ["father"],
    "mtoi": ["child"],
    "ndai": ["vehicle", "ambulance"],
    "dinga": ["vehicle"],
    "mzee": ["elderly", "older man"],
}

# Longest keys first so multi-word phrases match before their components.
_ORDERED_TERMS = sorted(GLOSSARY, key=lambda t: -len(t.split()))

# Cheap signal that a query is not English. Used to decide whether to bother
# expanding and, later, whether to tell the reader the coverage is in English.
_MARKERS = re.compile(
    r"\b(na|ya|wa|kwa|za|la|ni|si|katika|kuhusu|gani|nini|lini|wapi|"
    r"habari|mbona|sana|tafadhali|nataka|kuna|hakuna)\b",
    re.I,
)


def looks_non_english(question: str) -> bool:
    """Rough check for Swahili/Sheng function words or a glossary hit.

    Not a language identifier. It only has to be right often enough to decide
    whether expansion is worth attempting, and expansion is harmless when the
    query was English anyway.
    """
    if _MARKERS.search(question):
        return True
    lowered = question.lower()
    return any(term in lowered for term in GLOSSARY)


def expand(question: str) -> tuple[str, dict[str, list[str]]]:
    """Append English equivalents for any glossary terms found.

    Returns the expanded query and a record of what was mapped. The record is
    for the answer layer: when a reader asks in Swahili and gets English
    articles back, Will-O should say that it searched in English, rather than
    leaving them to wonder why the results changed language.

    The original wording is always preserved. Expansion adds; it never
    replaces.
    """
    lowered = question.lower()
    applied: dict[str, list[str]] = {}
    additions: list[str] = []

    consumed: list[tuple[int, int]] = []
    for term in _ORDERED_TERMS:
        # "malaria" and "polio" are the same word in both languages: there is
        # nothing to translate, and recording one told an English reader
        # "I searched Willow's English coverage for malaria" (2026-10-22).
        if {t.lower() for t in GLOSSARY[term]} == {term.lower()}:
            continue
        for match in re.finditer(rf"\b{re.escape(term)}\b", lowered):
            span = match.span()
            # Skip a single word already covered by a longer phrase match.
            if any(start <= span[0] and span[1] <= end for start, end in consumed):
                continue
            consumed.append(span)
            if term not in applied:
                applied[term] = GLOSSARY[term]
                additions.extend(GLOSSARY[term])

    if not additions:
        return question, {}

    # De-duplicate while preserving order, so the expansion is reproducible.
    seen: set[str] = set()
    unique = [t for t in additions if not (t.lower() in seen or seen.add(t.lower()))]
    return f"{question} {' '.join(unique)}", applied


def language_note(applied: dict[str, list[str]]) -> str:
    """One line telling the reader what happened, when a mapping was used.

    Omitted when nothing was expanded.
    """
    if not applied:
        return ""
    terms = ", ".join(sorted(applied))
    return (
        f"Nilitafuta kwa Kiingereza ({terms}). Willow huchapisha kwa Kiingereza. "
        "I searched Willow's English coverage for those terms."
    )


# -----------------------------------------------------------------------------
ANSWER_LANGUAGE_DECISION = """
Open editorial question for the newsroom, not a technical one.

Will-O currently understands Swahili queries and answers in English. The
alternative is answering in the language it was asked in, which is warmer and
almost certainly better for reach.

The argument for waiting: every guardrail string in policy.py and crisis.py is
written and reviewed in English. If Will-O answers in Swahili, someone has to
translate the refusal and crisis copy and a Swahili-speaking reviewer has to
sign it off, because a mistranslated crisis response is worse than an English
one. The distress patterns in crisis.py already carry the same caveat.

Recommended sequence: ship English answers with Swahili comprehension, get the
distress patterns and refusal copy reviewed by a Swahili speaker, then turn on
Swahili answers.
"""

NEEDS_LANGUAGE_REVIEW = """
This glossary was assembled without a native-speaker review and covers standard
Swahili far better than Sheng. Two specific gaps to close before launch:

1. Sheng health vocabulary is almost absent. Readers who use it are
   disproportionately young, which overlaps with the adolescent-health
   coverage Willow publishes most.
2. Regional variants and common misspellings are not handled. Readers type
   fast and phonetically.

Cheapest fix once live: log queries that retrieve nothing, and read them
weekly. Real failed queries beat a guessed glossary.
"""
