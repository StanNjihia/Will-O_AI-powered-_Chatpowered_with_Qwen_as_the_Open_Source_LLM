"""
Temporal context: dating every claim, and saying so when a claim has aged out.

The failure this prevents
-------------------------
A reader asks about cholera. Will-O surfaces a well-written piece, the reader
reads it as current, and it is from 2021. In health coverage that is not a
cosmetic problem: it can produce panic about an outbreak that ended, or
complacency about one that did not.

So every figure and every article Will-O surfaces carries its publication date,
and anything past its useful life carries an explicit caveat.

Why staleness is not one number
-------------------------------
"Is this still true?" has a different answer for an outbreak sitrep than for a
piece on how capitation works. An active-outbreak case count is stale in a
fortnight. An explainer on the structure of county health financing is still
broadly accurate five years on.

So the half-life is chosen per beat. The thresholds below are editorial
judgements, not measurements -- they are in one table so the newsroom can argue
with them and change them in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum

# Days after which a piece on a given beat should carry a caveat. Matched
# against the article's categories, most specific first; the default applies to
# anything unmatched.
#
# These are deliberately conservative. Over-caveating costs a clause; under-
# caveating costs a reader acting on a dead number.
BEAT_HALF_LIFE: dict[str, int] = {
    # Fast-moving: live outbreaks and anything with a running case count.
    "Ebola Outbreak": 30,
    "Health Briefs": 90,
    "US Aid Freeze": 90,
    "SHA Rollout": 120,
    # Policy and programme coverage: real shelf life, but rollouts change.
    "SHA": 180,
    "Corporate Ward": 365,
    "Data Centre": 365,
    # Structural, explanatory and human-interest work ages slowly.
    "In-Depth": 730,
    "Fact Check & Explainers": 730,
    "Willow Stories": 1095,
    "White Coat Diaries": 1095,
    "Photo Essays": 1095,
    "Opinions": 1095,
}
DEFAULT_HALF_LIFE = 545  # ~18 months


class Staleness(Enum):
    """How much hedging a piece needs when it is surfaced."""

    CURRENT = "current"      # within half-life; no caveat needed
    AGEING = "ageing"        # 1-2x half-life; date stated prominently
    STALE = "stale"          # >2x half-life; explicit caveat required


@dataclass
class Provenance:
    """Everything needed to date a claim in one line of prose."""

    title: str
    url: str
    published: date | None
    beats: list[str]
    staleness: Staleness
    age_days: int | None

    def citation(self) -> str:
        """A dateline suitable for inline use.

        Returns e.g. ``Willow Health Media, 14 March 2024``. Undated documents
        say so rather than silently omitting the date -- a missing date should
        be visible, because it is itself a reason to treat a figure carefully.
        """
        if self.published is None:
            return "Willow Health Media, date not recorded"
        return f"Willow Health Media, {self.published.strftime('%-d %B %Y') if _supports_dash() else self.published.strftime('%d %B %Y').lstrip('0')}"

    def caveat(self) -> str:
        """The sentence to attach when the piece has aged. Empty if current."""
        if self.published is None:
            return (
                "I can't confirm when this was published, so treat any figures "
                "in it as undated."
            )
        if self.staleness is Staleness.CURRENT:
            return ""
        years = (self.age_days or 0) / 365.25
        when = f"{years:.1f} years old" if years >= 1 else f"{self.age_days} days old"
        if self.staleness is Staleness.AGEING:
            return (
                f"This piece is {when}, so check whether anything has moved since."
            )
        return (
            f"This piece is {when} and the figures in it describe that period, "
            "not today. Willow may not have published newer data on this."
        )


def _supports_dash() -> bool:
    """``%-d`` is POSIX-only; Windows raises on it.

    Detected once at call time rather than assumed, because this code is
    developed on Windows and will very likely be deployed on Linux.
    """
    try:
        date(2024, 3, 4).strftime("%-d")
        return True
    except ValueError:
        return False


def parse_published(value: str | None) -> date | None:
    """Parse the WordPress ``date`` field, which is ISO-8601 without a zone."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        return None


def half_life_for(beats: list[str]) -> int:
    """Shortest half-life among a document's beats.

    Shortest, not average: a piece filed under both "In-Depth" and "Ebola
    Outbreak" contains outbreak numbers, and those are what will mislead.
    """
    lives = [BEAT_HALF_LIFE[b] for b in beats if b in BEAT_HALF_LIFE]
    return min(lives) if lives else DEFAULT_HALF_LIFE


def assess(doc: dict, today: date | None = None) -> Provenance:
    """Build the Provenance record for one corpus document.

    Args:
        doc: a record from ``corpus/articles.jsonl``.
        today: injectable for testing.
    """
    today = today or date.today()
    published = parse_published(doc.get("published"))
    beats = doc.get("categories") or []

    if published is None:
        return Provenance(
            title=doc.get("title", ""),
            url=doc.get("url", ""),
            published=None,
            beats=beats,
            staleness=Staleness.STALE,
            age_days=None,
        )

    age = (today - published).days
    half_life = half_life_for(beats)
    if age <= half_life:
        staleness = Staleness.CURRENT
    elif age <= half_life * 2:
        staleness = Staleness.AGEING
    else:
        staleness = Staleness.STALE

    return Provenance(
        title=doc.get("title", ""),
        url=doc.get("url", ""),
        published=published,
        beats=beats,
        staleness=staleness,
        age_days=age,
    )


def coverage_gap_notice(latest: date | None, subject: str, today: date | None = None) -> str:
    """Copy for "that dashboard only covers up to 2023".

    Used when a reader asks for a period later than anything Willow holds. The
    honest answer names the boundary and says what happens next, rather than
    quietly answering with older data as though it were current.
    """
    today = today or date.today()
    if latest is None:
        return (
            f"I can't find published Willow data on {subject}. "
            "If you know of a source, the tips page is the place to send it."
        )
    return (
        f"Willow's published data on {subject} runs to {latest.year}. "
        f"We haven't published anything more recent, so I can't tell you about "
        f"{today.year} from our own reporting. The newsletter flags new data "
        "when it lands."
    )
