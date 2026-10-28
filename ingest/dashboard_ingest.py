"""
Build corpus records for the standalone HTML dashboards.

Why this is a separate ingest from wp_ingest.py
-----------------------------------------------
The Data Centre articles already describe what each dashboard *found* -- they
are 1,200-2,100 words each and are already in the corpus. What they do not
contain is the dashboard's *interaction layer*: which tabs exist, what each
view shows, which filters do what, and what period the data covers.

That is the half Will-O needs for "explain what a dashboard shows and how to
use its controls, filters, and legend", and it exists only in the HTML.

What makes these files hostile to naive extraction
--------------------------------------------------
They are self-contained single-page apps, and two different kinds of bloat
will wreck an index if you just read the text:

1. Base64 data URIs. The HIV dashboard is 943KB of which 18KB is script -- the
   rest is an encoded background image. Some files are 97-98% base64.
2. Raw inline data. Kenya_Hospitals_Railways_Map.html is 15MB with almost no
   base64 at all, because it carries GeoJSON inline.

Either one buries the handful of sentences that actually matter. Both are
stripped before anything is read.

Citations
---------
A dashboard file on disk has no citable URL, and Layer 3 refuses any link that
is not in the retrieved context. Each dashboard is therefore mapped to its
published Data Centre post via config/dashboard_map.yaml, and that post's URL
is what Will-O cites. A dashboard with no mapping is ingested but marked
uncitable, and the answer layer must not surface it.

    python ingest/dashboard_ingest.py
    python ingest/dashboard_ingest.py --draft-map   # propose config/dashboard_map.yaml
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from collections import Counter
from urllib.parse import quote

import dashboard_data
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIRS = [
    Path(r"C:\Users\Stanley\Desktop\Data_Analysis_Projects\Dashboards"),
    Path(r"C:\Users\Stanley\Desktop\Data_Analysis_Projects\Dashboards\Published"),
]
OUT = ROOT / "corpus" / "dashboards.jsonl"
MAP_PATH = ROOT / "config" / "dashboard_map.yaml"
ARTICLES = ROOT / "corpus" / "articles.jsonl"

# Files that are experiments or demos rather than published journalism.
EXCLUDE = {
    "cynical-genius-illusion.html", "cynical-genius-illusion-webgl.html",
    # The phone layout of kenya_medical_claims_pc.html, same data in a
    # different shape. Skipped rather than left unmapped: an unmapped file is
    # already unsurfaceable, but its text still counts toward the corpus term
    # frequencies the coverage gate reads, so a duplicate quietly makes its
    # subject look twice as covered as it is.
    "kenya_medical_claims_mobile.html",
}

# Directory names never worth walking into: build output, assets, tooling.
SKIP_DIRS = {"images", "img", "assets", "node_modules", "__pycache__", "cache"}

# --- strippers, applied in this order before any text is read ---------------
_BASE64_URI = re.compile(r"data:[a-zA-Z0-9/+.-]+;base64,[A-Za-z0-9+/=\s]+")
_SVG_PATH = re.compile(r'\sd="[Mm][^"]{200,}"')          # long path geometry
_STYLE = re.compile(r"<style\b[^>]*>.*?</style>", re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_SCRIPT = re.compile(r"<script\b[^>]*>(.*?)</script>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")

# Arrays long enough to be data rather than configuration.
_BIG_ARRAY = re.compile(r"\[[\s\d.,eE+-]{400,}\]")
_GEOJSON = re.compile(r'\{"type"\s*:\s*"(?:Feature|FeatureCollection)".*?\}\s*(?=[,;\]])', re.S)


def strip_payload(raw: str) -> str:
    """Remove everything that is data rather than description."""
    text = _BASE64_URI.sub(" ", raw)
    text = _GEOJSON.sub(" ", text)
    text = _BIG_ARRAY.sub(" ", text)
    text = _SVG_PATH.sub(" ", text)
    text = _COMMENT.sub(" ", text)
    return text


def visible_text(cleaned: str) -> str:
    """Text a reader would see: markup stripped, styles and scripts removed."""
    text = _STYLE.sub(" ", cleaned)
    text = _SCRIPT.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


# --- field extractors -------------------------------------------------------

def _tags(cleaned: str, pattern: str, limit: int = 40) -> list[str]:
    out, seen = [], set()
    for match in re.finditer(pattern, cleaned, re.I | re.S):
        value = html.unescape(_TAG.sub("", match.group(1))).strip()
        value = re.sub(r"\s+", " ", value)
        if value and len(value) < 200 and value.lower() not in seen:
            seen.add(value.lower())
            out.append(value)
        if len(out) >= limit:
            break
    return out


def extract_title(cleaned: str, fallback: str) -> str:
    match = re.search(r"<title\b[^>]*>(.*?)</title>", cleaned, re.I | re.S)
    if match:
        title = html.unescape(_TAG.sub("", match.group(1))).strip()
        if title:
            return re.sub(r"\s+", " ", title)
    headings = _tags(cleaned, r"<h1\b[^>]*>(.*?)</h1>", 1)
    return headings[0] if headings else fallback


def extract_sections(cleaned: str) -> list[str]:
    """h2/h3 text.

    On these dashboards the section headings are editorial findings, not
    labels -- "The rate fell mostly because the population grew", "The 2025
    funding withdrawal is not in this dataset". They are the highest-value
    text in the file and the main thing worth indexing.
    """
    found = _tags(cleaned, r"<h2\b[^>]*>(.*?)</h2>", 25) + _tags(
        cleaned, r"<h3\b[^>]*>(.*?)</h3>", 25
    )
    # A heading built by script is a template, not a finding: the Ebola
    # patient-zero story indexed "'+s.title+'" as its findings (2026-10-28).
    return [s for s in found if not _TEMPLATE.search(s)]


_TEMPLATE = re.compile(r"'\s*\+|\+\s*'|\$\{|\b[a-z]\.[a-z]+\s*\+")


# --- the story ----------------------------------------------------------------
#
# A Data Centre scrollytelling piece is prose, not a chart. "The Missed
# Diagnosis: Journey of Kenya's Ebola Patient Zero" holds its whole story --
# Buta, Ateki, Likati, Bondo, the flight to Nairobi -- in its script, as the
# text of each scroll step, and the article that embeds it is a 21-word
# standfirst. Only headings were ever indexed, so Will-O could not say where
# Kenya's first Ebola patient came from (reported 2026-10-28).
#
# The rule is about the SHAPE of prose, never a page's field names, so every
# scrolly and every dashboard with written paragraphs is read the same way:
#   - <p> text in the page, and
#   - string literals in its scripts that read as sentences: eight words or
#     more, mostly letters, nothing that looks like code.
# A library pasted inline (MapLibre is 1.2 MB of script) is skipped by size:
# its strings are error messages, not journalism.

_PARA = re.compile(r"<p\b[^>]*>(.*?)</p>", re.S | re.I)
_LITERAL = re.compile(r"'((?:[^'\\\n]|\\.){40,})'|\"((?:[^\"\\\n]|\\.){40,})\"|`((?:[^`\\]|\\.){40,})`")
_CODEISH = re.compile(r"function\b|=>|[{};]|\bvar\(|rgba?\(|\bpx\b|document\.|window\.|"
                      r"\$\{|\b(?:const|let|return|null|undefined)\b|https?://|\.js\b|\.css\b|"
                      # A constant's name is a note to the developer ("set
                      # SHARE_URL in the page"); "blob:" a code comment; the
                      # copyright line is the footer.
                      r"\b[A-Z]+_[A-Z_]+\b|\bblob:|©")
LIBRARY_SCRIPT_CHARS = 150_000
STORY_WORD_LIMIT = 8000


def _prose(fragment: str) -> str:
    text = fragment.replace("\\'", "'").replace('\\"', '"').replace("\\n", " ")
    text = re.sub(r"\\(.)", r"\1", text)
    text = html.unescape(_TAG.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip()


def _reads_as_prose(text: str) -> bool:
    words = text.split()
    if len(words) < 8 or _CODEISH.search(text):
        return False
    letters = sum(ch.isalpha() or ch.isspace() for ch in text)
    return letters / len(text) >= 0.85


def extract_story(cleaned: str) -> list[str]:
    """The page's written paragraphs, in page order, from markup and script."""
    out, seen, words = [], set(), 0

    def keep(text: str) -> None:
        nonlocal words
        key = text.lower()
        if key in seen or not _reads_as_prose(text) or words > STORY_WORD_LIMIT:
            return
        seen.add(key)
        out.append(text)
        words += len(text.split())

    for match in _PARA.finditer(_SCRIPT.sub(" ", _STYLE.sub(" ", cleaned))):
        keep(_prose(match.group(1)))
    for script in _SCRIPT.finditer(cleaned):
        body = script.group(1)
        if len(body) > LIBRARY_SCRIPT_CHARS:
            continue
        for lit in _LITERAL.finditer(body):
            keep(_prose(next(g for g in lit.groups() if g is not None)))
    return out


def extract_controls(cleaned: str) -> dict[str, list[str]]:
    """Tabs, dropdown options, buttons, and legend labels.

    This is what answers "how do I use the filters", and it is the reason this
    ingest exists at all -- none of it appears in the Data Centre article.
    """
    tabs = _tags(cleaned, r"<button[^>]*data-tab=[^>]*>(.*?)</button>", 20)
    if not tabs:
        tabs = _tags(cleaned, r'<button[^>]*class="[^"]*tab[^"]*"[^>]*>(.*?)</button>', 20)

    options = _tags(cleaned, r"<option\b[^>]*>(.*?)</option>", 60)
    buttons = [b for b in _tags(cleaned, r"<button\b[^>]*>(.*?)</button>", 30) if b not in tabs]
    labels = _tags(cleaned, r"<label\b[^>]*>(.*?)</label>", 25)

    return {
        "tabs": tabs,
        "filter_options": options,
        "buttons": buttons,
        "labels": labels,
    }


_SOURCE_LINE = re.compile(
    r"((?:source|sources|data)\s*[:\u2014-][^.|]{6,180})", re.I
)
# Acronyms are matched CASE-SENSITIVELY. Matching "WHO" case-insensitively
# turns every occurrence of the English word "who" into a citation of the World
# Health Organization -- which it did, producing "WHO" 13 / "Who" 6 / "who" 5
# on the first run. Same trap for SHA, GBD and MoH.
_SOURCE_ACRONYMS = re.compile(
    r"\b(KHIS|KDHS|KNBS|DHIS2|WHO|UNAIDS|UNICEF|IHME|GBD|MoH|SHA|NHIF)\b"
)
# Multi-word names are safe to match case-insensitively -- they have no common
# English homograph.
_SOURCE_NAMES = re.compile(
    r"\b(World Bank|Ministry of Health|Demographic and Health Survey|"
    r"Global Burden of Disease|county treasury|Kenya National Bureau of Statistics)\b",
    re.I,
)


def extract_sources(text: str) -> dict[str, list[str]]:
    """Source attributions, needed because Will-O must name a source per figure."""
    lines, seen = [], set()
    for match in _SOURCE_LINE.finditer(text):
        line = re.sub(r"\s+", " ", match.group(1)).strip(" :-\u2014")
        if line.lower() not in seen and len(line) > 10:
            seen.add(line.lower())
            lines.append(line)
    named = {m.group(0) for m in _SOURCE_ACRONYMS.finditer(text)}
    # Title-case the multi-word hits so "world bank" and "World Bank" collapse.
    named |= {m.group(0).title() for m in _SOURCE_NAMES.finditer(text)}
    named = sorted(named, key=str.lower)
    return {"source_lines": lines[:12], "named_sources": named}


def extract_period(raw: str, filename: str = "") -> dict[str, int | None]:
    """Earliest and latest year the dashboard appears to cover.

    Feeds temporal.coverage_gap_notice(), so Will-O can say "that dashboard
    only covers up to 2023" rather than answering a 2026 question with 2023
    figures.

    This is a heuristic and it is NOT reliable in either direction. An early
    version reported the HIV dashboard as 1990-2026 when its own title says
    35 years from 1990, because a "2025 shock" section heading and a footer
    date both parse as years.

    Three guards narrow it: a year must recur at least three times, the range
    is clamped to [1950, current year] so nothing claims to cover the future,
    and an explicit range in the title wins outright. It is still an estimate,
    which is what `period_confidence` records -- the answer layer should hedge
    accordingly rather than stating the range as fact.
    """
    this_year = date.today().year
    RANGE = r"\b(19[5-9]\d|20[0-3]\d)\s*[-–—_]\s*(19[5-9]\d|20[0-3]\d)\b"

    # The filename is the most reliable signal when it carries a range.
    # Maternal_Mortality_2000_2023 is unambiguous, and the newsroom's naming
    # convention puts the period there deliberately -- whereas the body text
    # of that same file yields 1958-2025, which is simply wrong.
    if filename:
        # NOT the RANGE pattern above: `\b` does not match between "_" and a
        # digit, because underscore is a word character -- so `\b` silently
        # fails on exactly the convention these filenames use
        # ("Maternal_Mortality_2000_2023"). Digit lookarounds instead.
        named = re.search(
            r"(?<!\d)(19[5-9]\d|20[0-3]\d)[\s_\-–—]+(19[5-9]\d|20[0-3]\d)(?!\d)",
            filename,
        )
        if named:
            lo, hi = int(named.group(1)), int(named.group(2))
            if 1950 <= lo <= hi <= this_year:
                return {"year_min": lo, "year_max": hi,
                        "period_confidence": "stated in filename"}

    # Then an explicit range stated in the document itself.
    explicit = re.search(RANGE, raw)
    if explicit:
        lo, hi = int(explicit.group(1)), int(explicit.group(2))
        if 1950 <= lo <= hi <= this_year:
            return {"year_min": lo, "year_max": hi, "period_confidence": "stated in document"}

    years = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-3]\d)\b", raw)]
    counted = {y: years.count(y) for y in set(years)}
    # Three occurrences, not one: a single mention in prose should not widen
    # the range, and axis labels repeat.
    solid = [y for y, n in counted.items() if n >= 3 and 1950 <= y <= this_year]
    if not solid:
        return {"year_min": None, "year_max": None, "period_confidence": "none"}
    return {
        "year_min": min(solid),
        "year_max": max(solid),
        "period_confidence": "estimated from contents",
    }


_LIBS = {
    "Chart.js": re.compile(r"chart\.js|new Chart\(", re.I),
    "Leaflet": re.compile(r"leaflet", re.I),
    "Plotly": re.compile(r"plotly", re.I),
    "D3": re.compile(r"\bd3\.(?:select|scale|json)", re.I),
}

COUNTIES = [
    "Baringo", "Bomet", "Bungoma", "Busia", "Elgeyo-Marakwet", "Embu", "Garissa",
    "Homa Bay", "Isiolo", "Kajiado", "Kakamega", "Kericho", "Kiambu", "Kilifi",
    "Kirinyaga", "Kisii", "Kisumu", "Kitui", "Kwale", "Laikipia", "Lamu",
    "Machakos", "Makueni", "Mandera", "Marsabit", "Meru", "Migori", "Mombasa",
    "Murang'a", "Nairobi", "Nakuru", "Nandi", "Narok", "Nyamira", "Nyandarua",
    "Nyeri", "Samburu", "Siaya", "Taita-Taveta", "Tana River", "Tharaka-Nithi",
    "Trans Nzoia", "Turkana", "Uasin Gishu", "Vihiga", "Wajir", "West Pokot",
]


def _slug(text: str) -> str:
    """A filesystem path reduced to a stable id fragment."""
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


def ingest_file(path: Path, mapping: dict, ambiguous: set | None = None,
                key: str | None = None, entry: dict | None = None) -> dict:
    """One dashboard's record. key and entry are given for a copy read from
    the website: its /data-centre/ path, and the article that embeds it."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = strip_payload(raw)
    text = visible_text(cleaned)

    if entry is None:
        entry = lookup(mapping, path, ambiguous or set())
    key = key or map_key(path)
    counties = [c for c in COUNTIES if re.search(rf"\b{re.escape(c)}\b", text)]

    record = {
        # Folder-qualified, because the stem alone is not unique: four
        # projects in the tree have an index.html, and "dashboard-index" for
        # all of them failed the index build on a UNIQUE constraint. That is
        # the good outcome -- the previous behaviour was to silently keep one
        # and drop the rest.
        "id": "dashboard-" + _slug(key.rsplit(".", 1)[0]),
        "type": "dashboard",
        "file": str(path),
        "filename": path.name,
        "map_key": key,
        "title": extract_title(cleaned, path.stem.replace("_", " ")),
        "sections": extract_sections(cleaned),
        "story": extract_story(cleaned),
        "controls": extract_controls(cleaned),
        "libraries": [name for name, pat in _LIBS.items() if pat.search(cleaned)],
        "counties": counties,
        "summary_text": text[:6000],
        "bytes_raw": len(raw),
        "bytes_after_strip": len(text),
        # Citation target. None means Will-O must not surface this dashboard.
        "url": entry.get("url"),
        "article_title": entry.get("article_title"),
        "published": entry.get("published"),
        "citable": bool(entry.get("url")),
    }
    # The dashboard's own numbers, where the file proves what they are. Empty
    # for most of them, which is the intended behaviour: see dashboard_data.
    # `text` is the page as a reader sees it, which is where the column
    # labels live. Passing it is what lets the model name metric1.
    record["data_summary"] = dashboard_data.summarise(raw, record["title"], text)
    record.update(extract_sources(text))
    record.update(extract_period(cleaned, path.name))
    return record


# --- draft mapping ----------------------------------------------------------

_STOP = {
    "the", "of", "in", "and", "a", "to", "for", "kenya", "kenyas", "dashboard",
    "how", "why", "what", "is", "are", "on", "at", "by", "with", "from", "one",
}


def _tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in _STOP}


def draft_map(files: list[Path]) -> None:
    """Propose a dashboard -> Data Centre post mapping for a human to check.

    Deliberately a *draft*. The filename dates are build dates and run weeks
    ahead of publication, so date matching is unreliable and title overlap is
    only a hint. Thirty reviewed lines beat any heuristic, and a wrong mapping
    means Will-O cites the wrong article -- which is exactly the failure the
    citation guardrail exists to prevent.
    """
    articles = [json.loads(l) for l in ARTICLES.open(encoding="utf-8")]
    data_centre = [a for a in articles if "Data Centre" in (a.get("categories") or [])]

    proposed = {}
    for path in files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        title = extract_title(strip_payload(raw), path.stem)
        want = _tokens(title) | _tokens(path.stem.replace("_", " "))

        scored = sorted(
            ((len(want & _tokens(a["title"])), a) for a in data_centre),
            key=lambda t: -t[0],
        )
        best_score, best = scored[0] if scored else (0, None)
        # Always propose the top candidate when there is any overlap at all, and
        # let the confidence label carry the warning. Suppressing a plausible
        # match turns a yes/no review into a research task, and the reviewer is
        # the safety mechanism either way -- nothing here is used until checked.
        propose = best is not None and best_score >= 1
        confidence = (
            "likely" if best_score >= 3
            else "check" if best_score == 2
            else "weak -- verify or clear" if best_score == 1
            else "no candidate found"
        )
        proposed[path.name] = {
            "url": best["url"] if propose else None,
            "article_title": best["title"] if propose else None,
            "published": (best.get("published") or "")[:10] if propose else None,
            "dashboard_title": title,
            "confidence": confidence,
            "_candidates": [f"[{s}] {a['title'][:66]}" for s, a in scored[:3]],
        }

    MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Dashboard -> published Data Centre post.\n"
        "#\n"
        "# GENERATED DRAFT. Every entry needs a human check before Will-O uses it.\n"
        "# A wrong mapping makes Will-O cite the wrong article under the newsroom's\n"
        "# name, which is the exact failure the citation guardrail exists to stop.\n"
        "#\n"
        "# Set `url` to the published post. Delete `_candidates` and `confidence`\n"
        "# once checked. A dashboard with url: null is ingested but never surfaced.\n"
        f"# Drafted {date.today().isoformat()}.\n\n"
    )
    MAP_PATH.write_text(header + yaml.safe_dump(proposed, sort_keys=True, allow_unicode=True),
                        encoding="utf-8")
    print(f"Wrote draft mapping for {len(proposed)} dashboards to {MAP_PATH}")
    print("Review it before the answer layer uses any of these.")


def collect_files() -> list[Path]:
    """Every dashboard under the configured roots, including subfolders.

    Recursive, because it has to be. An earlier version globbed each root
    directory only, and silently missed three dashboards filed in project
    subfolders -- among them SHIF_Payments_Dashboard.html, which has a
    published Data Centre article and should always have been retrievable.
    Nothing reported the omission; the ingest simply counted 32 and looked
    healthy.
    """
    files, seen = [], set()
    for directory in DASHBOARD_DIRS:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.html")):
            # Skip tooling and asset folders: .claude, images, node_modules.
            if any(part.startswith(".") or part in SKIP_DIRS for part in path.parts):
                continue
            if path.name in EXCLUDE:
                continue
            # Deduplicate on the FULL path, not the filename.
            #
            # Keyed on the filename, the first index.html found won and every
            # other one was dropped without a word: four projects in the tree
            # (El-Nino, Fluorosis, The Shot-GLP's, an assets folder) share
            # that name, and 56 files on disk silently became 51 dashboards.
            # Now that every Data Centre project lands in this tree, and every
            # project has an index.html, that would quietly drop real
            # dashboards -- the exact failure the docstring above describes,
            # repeated one level down.
            key = path.resolve()
            if key in seen:
                continue
            seen.add(key)
            files.append(path)
    return files


def map_key(path: Path) -> str:
    """The map key for a dashboard: its path below the Dashboards root.

    "The Shot-GLP's/index.html" rather than "index.html", so two projects can
    each have one. A bare filename is still accepted when it is unambiguous,
    which is what keeps the newsroom's own hand-written map working.
    """
    for root in DASHBOARD_DIRS:
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            continue
    return path.name


def lookup(mapping: dict, path: Path, ambiguous: set[str]) -> dict:
    """The mapping entry for this dashboard, or {}.

    Tries the full relative key first, then the bare filename -- but NEVER a
    filename shared by more than one file on disk. Resolving `index.html` to
    one project's article would make three other projects cite it too, which
    is a wrong citation under the newsroom's name rather than a missing one.
    """
    entry = mapping.get(map_key(path))
    if entry is not None:
        return entry or {}
    if path.name in ambiguous:
        if mapping.get(path.name):
            print(f"  NOT MAPPED: {map_key(path)} -- several dashboards are "
                  f"named {path.name!r}, so a filename mapping would be "
                  f"guesswork. Key it by its folder instead.")
        return {}
    return mapping.get(path.name) or {}


ARTICLES = ROOT / "corpus" / "articles.jsonl"


# Two naming habits that make the uploaded file and the file on disk differ,
# both exact and both stripped before matching. Measured 2026-10-13: 8 of the
# dashboards embedded on the site carried one or the other, so none of them
# could be matched to its file by name.
#   * WordPress renames a re-upload: "tb_knowledge_dashboard 4.html",
#     "kdhs_2022_fertility_dashboard (1).html".
#   * Files on disk are dated by hand: "19th May - KDHS_2022_Fertility_...".
# Deliberately NOT a fuzzy match. "Immunization" on the site and
# "Immunisation" on disk stay unmatched: a near-miss guess is how a dashboard
# ends up citing someone else's article.
_WP_COPY = re.compile(r"(?:\s+\d+|\s*\(\d+\))$")
_DATE_PREFIX = re.compile(r"^\d{1,2}(?:st|nd|rd|th)\s+[a-z]+\s*-\s*", re.IGNORECASE)


def _match_name(filename: str) -> str:
    # An embed may carry its folder ("El-Nino/El Nino.html"); a file on disk
    # is matched by its name.
    filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    stem = filename.rsplit(".", 1)[0].strip()
    stem = _WP_COPY.sub("", stem)
    stem = _DATE_PREFIX.sub("", stem)
    return re.sub(r"[\s_-]+", "_", stem).lower()


def embedded_in_articles() -> dict[str, dict]:
    """Dashboard filename (lower-case) -> the published article that embeds it.

    Read from corpus/articles.jsonl, which wp_ingest fills with the
    /data-centre/<file>.html embeds of each post. A dashboard carried by more
    than one article is credited to the EARLIEST: that is the piece it was
    built for, and later pieces that re-embed it are follow-ups pointing back.
    """
    found: dict[str, dict] = {}
    if not ARTICLES.exists():
        return found
    for line in ARTICLES.read_text(encoding="utf-8").splitlines():
        try:
            art = json.loads(line)
        except ValueError:
            continue
        for name in art.get("dashboards") or []:
            key = _match_name(name)
            here = {"url": art.get("url"), "article_title": art.get("title"),
                    "published": (art.get("published") or "")[:10]}
            if not here["url"]:
                continue
            if key not in found or here["published"] < found[key]["published"]:
                found[key] = here
    return found


# --- the website as the source ---------------------------------------------
#
# Will-O is going on a server, and the Dashboards folders exist only on the
# newsroom PC. On the server those folders are absent, and an update would
# have written an empty dashboard list and dropped the whole Data Centre from
# the index. The website already serves every dashboard readers can see, at
# /data-centre/<path>, and each Data Centre post names the one it embeds
# (wp_ingest.extract_dashboards). So the site is read directly:
#
#   WILLO_DASHBOARDS=site   the server: what the posts embed, nothing else
#   WILLO_DASHBOARDS=local  the folders on this PC only (the old behaviour)
#   WILLO_DASHBOARDS=both   default: the site, plus local files the site does
#                           not carry (drafts, never cited)
#
# Each file is kept in cache/dashboards with its ETag and Last-Modified, and
# asked for again conditionally: an unchanged dashboard costs a 304, not
# megabytes, which matters on a host whose firewall has blocked the office
# before.
SOURCE = os.environ.get("WILLO_DASHBOARDS", "both").strip().lower()
DATA_CENTRE = "https://willowhealthmedia.org/data-centre/"
SITE_CACHE = ROOT / "cache" / "dashboards"
FETCH_PAUSE = 1.0

# Refuse to replace the dashboard list with one that has lost this share of
# its citable dashboards: a blocked or unreachable site must not empty the
# Data Centre. update.py then keeps the previous list.
DROP_LIMIT = 0.8


def site_embeds() -> dict[str, dict]:
    """/data-centre/ path -> the earliest published article embedding it."""
    found: dict[str, dict] = {}
    if not ARTICLES.exists():
        return found
    for line in ARTICLES.read_text(encoding="utf-8").splitlines():
        try:
            art = json.loads(line)
        except ValueError:
            continue
        for path in art.get("dashboards") or []:
            here = {"url": art.get("url"), "article_title": art.get("title"),
                    "published": (art.get("published") or "")[:10],
                    "source": "read from the website"}
            if not here["url"]:
                continue
            key = path.lower()
            if key not in found or here["published"] < found[key]["published"]:
                found[key] = {**here, "path": path}
    return found


def _session():
    from wp_ingest import SESSION          # here: wp_ingest is only needed online
    return SESSION


def fetch_site(path: str) -> Path | None:
    """The website's copy of one dashboard, refreshed only if it changed."""
    local = SITE_CACHE / path
    meta_path = local.parent / (local.name + ".meta.json")
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError:
            meta = {}
    headers = {}
    if local.exists():
        if meta.get("etag"):
            headers["If-None-Match"] = meta["etag"]
        if meta.get("last_modified"):
            headers["If-Modified-Since"] = meta["last_modified"]
    try:
        r = _session().get(DATA_CENTRE + quote(path), headers=headers, timeout=60)
    except Exception as exc:                 # network trouble: keep the last copy
        print(f"  could not fetch {path}: {exc.__class__.__name__}")
        return local if local.exists() else None
    finally:
        time.sleep(FETCH_PAUSE)
    if r.status_code == 304 and local.exists():
        return local
    if r.status_code != 200 or "html" not in r.headers.get("Content-Type", "html"):
        print(f"  {path}: HTTP {r.status_code}"
              + (" (kept the last copy)" if local.exists() else ""))
        return local if local.exists() else None
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(r.content)
    meta_path.write_text(json.dumps({
        "etag": r.headers.get("ETag"), "last_modified": r.headers.get("Last-Modified"),
        "bytes": len(r.content)}), encoding="utf-8")
    return local


def site_marker(embeds: dict[str, dict] | None = None) -> str:
    """What changes when a dashboard on the site changes: each file's ETag,
    date and size, from HEAD requests only. Used by scripts/watch.py."""
    parts = []
    for item in (embeds or site_embeds()).values():
        try:
            r = _session().head(DATA_CENTRE + quote(item["path"]), timeout=30,
                                allow_redirects=True)
            parts.append("|".join([item["path"], r.headers.get("ETag", ""),
                                   r.headers.get("Last-Modified", ""),
                                   r.headers.get("Content-Length", "")]))
        except Exception:
            parts.append(item["path"] + "|unreachable")
        time.sleep(FETCH_PAUSE / 2)
    return "\n".join(sorted(parts))


def _previous_citable() -> int:
    if not OUT.exists():
        return 0
    n = 0
    for line in OUT.read_text(encoding="utf-8").splitlines():
        try:
            n += bool(json.loads(line).get("citable"))
        except ValueError:
            continue
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft-map", action="store_true",
                    help="propose config/dashboard_map.yaml and exit")
    ap.add_argument("--accept-drop", action="store_true",
                    help="write the list even if many citable dashboards disappeared")
    args = ap.parse_args()
    if SOURCE not in ("site", "local", "both"):
        sys.exit(f"WILLO_DASHBOARDS must be site, local or both, not {SOURCE!r}")

    files = collect_files() if SOURCE in ("local", "both") else []
    print(f"Found {len(files)} dashboards in the local folders"
          + ("" if SOURCE != "site" else " (not read: WILLO_DASHBOARDS=site)"))

    site: list[tuple[str, Path, dict]] = []
    if SOURCE in ("site", "both") and not args.draft_map:
        embeds = site_embeds()
        print(f"Reading {len(embeds)} dashboards from the website's Data Centre")
        for item in embeds.values():
            copy = fetch_site(item["path"])
            if copy:
                site.append((item["path"], copy, item))
        print(f"  {len(site)} of {len(embeds)} read")

    if args.draft_map:
        draft_map(files)
        return

    mapping = {}
    if MAP_PATH.exists():
        mapping = yaml.safe_load(MAP_PATH.read_text(encoding="utf-8")) or {}
    else:
        print(f"No {MAP_PATH.name} -- run with --draft-map first. "
              "Ingesting without citation targets.")

    # Filenames shared by more than one dashboard. A map entry keyed on a bare
    # filename must not be applied to any of them; see lookup().
    counts = Counter(p.name for p in files)
    ambiguous = {name for name, n in counts.items() if n > 1}
    if ambiguous:
        print(f"  {len(ambiguous)} filename(s) used by more than one dashboard: "
              f"{', '.join(sorted(ambiguous))}")
        print("  Those must be mapped by folder, e.g. \"El-Nino/index.html\".")

    # Where the hand-kept map gives no URL, the published article that embeds
    # the file supplies one. The site is the authority on which article
    # carries which dashboard -- it is what readers actually see.
    embeds = embedded_in_articles()
    adopted, disagree = [], []
    for path in files:
        hit = embeds.get(_match_name(path.name))
        if not hit or path.name in ambiguous:
            continue
        entry = lookup(mapping, path, ambiguous)
        if entry.get("url"):
            if entry["url"].rstrip("/") != hit["url"].rstrip("/"):
                disagree.append((path.name, entry["url"], hit["url"]))
            continue
        mapping[map_key(path)] = {**(entry or {}), **hit,
                                  "source": "embedded in the published article"}
        adopted.append((path.name, hit["article_title"]))
    if adopted:
        print(f"  {len(adopted)} dashboard(s) linked from the article that embeds them:")
        for name, title in adopted:
            print(f"    {name}  ->  {title}")
    if disagree:
        # Not overridden: the map may be right and the embed a re-use. But it
        # is shown, because a wrong map cites the wrong article under the
        # newsroom's name and nothing else would surface it.
        print(f"  {len(disagree)} dashboard(s) where config/dashboard_map.yaml "
              "and the website disagree (map kept):")
        for name, mapped, embedded in disagree:
            print(f"    {name}")
            print(f"      map:     {mapped}")
            print(f"      website: {embedded}")

    # The website's copy wins: it is what readers see, under the article that
    # embeds it. A local file is set aside when the site carries the same
    # dashboard, or when the site embeds a different one in the article the
    # local file is mapped to -- the map was then guessing, and the site is
    # the authority (US_Healthcare_Investments_in_Kenya.html was mapped to the
    # PHC funds article, which embeds Kenya_Healthcare_PHC_Dashboard).
    if site:
        site_names = {_match_name(p) for p, _, _ in site}
        site_urls = {e["url"].rstrip("/") for _, _, e in site}
        kept = []
        for p in files:
            url = (lookup(mapping, p, ambiguous).get("url") or "").rstrip("/")
            if _match_name(p.name) in site_names or (url and url in site_urls):
                continue
            kept.append(p)
        print(f"  {len(files) - len(kept)} local file(s) set aside for the website's copy")
        files = kept

    records = [ingest_file(p, mapping, ambiguous) for p in files]
    records += [ingest_file(copy, mapping, key="site/" + path, entry=entry)
                for path, copy, entry in site]

    citable_now = sum(r["citable"] for r in records)
    before = _previous_citable()
    if before >= 5 and citable_now < before * DROP_LIMIT and not args.accept_drop:
        sys.exit(f"REFUSED: only {citable_now} citable dashboards, down from {before}. "
                 f"Is the website reachable? The previous list is kept. "
                 f"Run with --accept-drop if the drop is real.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    citable = sum(r["citable"] for r in records)
    no_controls = [r["filename"] for r in records if not any(r["controls"].values())]
    no_period = [r["filename"] for r in records if r["year_min"] is None]
    saved = sum(r["bytes_raw"] - r["bytes_after_strip"] for r in records)

    print(f"\nWrote {len(records)} dashboards to {OUT}")
    print(f"  {saved / 1e6:.1f}MB of base64 and inline data stripped")
    print(f"  {citable}/{len(records)} have a citation target")
    if no_controls:
        print(f"  {len(no_controls)} with no controls detected: {no_controls[:5]}")
    if no_period:
        print(f"  {len(no_period)} with no detectable period: {no_period[:5]}")


if __name__ == "__main__":
    main()
