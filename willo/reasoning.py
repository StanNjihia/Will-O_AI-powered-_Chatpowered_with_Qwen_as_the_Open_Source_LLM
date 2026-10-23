"""Does this answer need the model to reason, or just to write?

Reasoning fixed the arithmetic. Measured 2026-10-09 on the 47-county SHA
table: 0 of 4 questions right without it, 4 of 4 with it, including the exact
16,610,410 national total. It also costs 15-80 s of GPU per answer, and with
two answers allowed at once that puts the ceiling at about 130 answers an
hour.

Most questions have nothing to calculate. "Who is the head of SHA?" spent 14 s
reasoning its way to a name the passage states in one line. So reasoning is
switched on where there is something to work out, and off where there is a
fact to report.

ON when any of these hold:
  * the reader asks for a quantity, a comparison or a ranking -- "how many",
    "which county has the most", "compare", "trend", "per cent";
  * retrieval leads with a dashboard, which is figures by definition;
  * the classifier labelled it a ranking, forecast, dashboard or methodology
    question.

OFF otherwise: who someone is, what Willow covered, what a piece found.

Overviews ("What has Willow reported about SHA?") were ON until 2026-10-22,
then measured on four: 0 of 4 drafts passed the checks with reasoning, at
21 s an answer; 1 of 4 without, at 10 s. Choosing angles is not arithmetic,
and the reader got the code-written fallback either way, so it is OFF.

The deciding is deterministic and costs nothing. A wrong OFF is still caught
downstream -- check_figures rejects any number not in the sources and the
answer is regenerated -- so the failure mode of guessing wrong is a slower
answer, not a wrong one.
"""

from __future__ import annotations

import re

# A request for a number or a comparison between numbers.
_NUMERIC = re.compile(
    r"\b(how\s+(many|much|often|big|large|long)|what\s+(share|percentage|"
    r"proportion|rate|number|figure|total|amount)|total|per\s?cent|percentage|"
    r"rate|ratio|average|median|statistic|figures?|numbers?|data|"
    r"compare|comparison|versus|vs|difference|more\s+than|less\s+than|"
    r"highest|lowest|most|least|best|worst|top|bottom|rank|ranking|"
    r"increase|decrease|rise|fall|trend|change|growth|declin\w*|"
    r"between\s+\d{4}\s+and\s+\d{4}|since\s+\d{4})\b",
    re.I)

# Intents that are about figures whatever the wording.
_DATA_INTENTS = frozenset({"ranking", "forecast", "explain_dashboard",
                           "methodology"})


def needs_reasoning(question: str, results=None, intent: str | None = None,
                    overview: bool = False) -> tuple[bool, str]:
    """(think?, why) for one answer. `why` is logged, so the split is visible."""
    if intent in _DATA_INTENTS:
        return True, f"intent {intent}"
    if _NUMERIC.search(question or ""):
        return True, "asks for a quantity or comparison"
    if results is not None and getattr(results, "hits", None):
        if results.hits[0].doc_type == "dashboard":
            return True, "leads with a dashboard"
    return False, "a fact to report, nothing to calculate"


__all__ = ["needs_reasoning"]
