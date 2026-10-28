"""
Build the search index from the corpus files.

    python ingest/build_index.py

Reads corpus/articles.jsonl and corpus/dashboards.jsonl, chunks them, and
writes index/willo.db -- a SQLite database with an FTS5 full-text index.

Why SQLite FTS5 rather than a vector database
---------------------------------------------
About 1,100 documents is small. FTS5 gives BM25 ranking with no service to run, no
dependency to install, and an index that is a single file anyone can inspect
with the sqlite3 CLI. For a newsroom tool that has to be maintainable by
whoever is around in two years, that matters more than a few points of recall.

The dense/semantic half is deliberately a separate, pluggable step (see
willo/retrieve.py). Lexical search plus the Swahili glossary already answers
most real queries; embeddings are an upgrade, not a prerequisite, and adding
them should not block everything else.

Chunking
--------
Articles are split into ~300-word passages on paragraph boundaries, with the
title prepended to every chunk. Prepending matters: a passage in the middle of
an article rarely repeats the subject, so "Turkana" may appear only in the
headline and the chunk about the clinic would otherwise never match it.

Dashboards are chunked by purpose rather than by length -- one chunk for what
it shows, one for how to use it -- because those are different questions.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTICLES = ROOT / "corpus" / "articles.jsonl"
DASHBOARDS = ROOT / "corpus" / "dashboards.jsonl"
VIDEOS = ROOT / "corpus" / "videos.jsonl"
DB_PATH = ROOT / "index" / "willo.db"

TARGET_WORDS = 300
# Below this a chunk is usually a stray heading; it pollutes results without
# ever being the best answer to anything.
MIN_WORDS = 25

SCHEMA = """
PRAGMA journal_mode = WAL;

-- One row per retrievable passage.
CREATE TABLE chunks (
    chunk_id     INTEGER PRIMARY KEY,
    doc_id       TEXT NOT NULL,
    doc_type     TEXT NOT NULL,     -- article | page | photo_essay | dashboard
    chunk_kind   TEXT NOT NULL,     -- body | summary | findings | controls
    ordinal      INTEGER NOT NULL,  -- position within the document
    title        TEXT NOT NULL,
    text         TEXT NOT NULL,
    url          TEXT,              -- NULL means uncitable: never surface it
    published    TEXT,
    beats        TEXT,              -- JSON array
    counties     TEXT,              -- JSON array
    videos       TEXT,              -- JSON array
    video_led    INTEGER DEFAULT 0,
    word_count   INTEGER
);

CREATE INDEX idx_chunks_doc ON chunks(doc_id);
CREATE INDEX idx_chunks_type ON chunks(doc_type);
-- published keeps the time, to the second ("2026-10-24T20:51:23"): with the
-- date alone, two pieces from one day tied, and "the latest article" named
-- the morning's piece over the evening's (2026-10-26). Readers are shown the
-- date; ordering uses the time.
CREATE INDEX idx_chunks_published ON chunks(published);

-- External-content FTS: the text lives in `chunks`, FTS5 holds only the index.
-- Keeps the database about half the size and means there is one copy of the
-- truth rather than two that can drift.
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    title,
    text,
    beats,
    counties,
    content='chunks',
    content_rowid='chunk_id',
    -- remove_diacritics 2 folds accents, so "El Nino" finds "El Nino" spelt
    -- with the tilde. Without it the coverage gate saw a query term that
    -- appears nowhere in the corpus, applied the zero-frequency rule, and
    -- answered "Willow hasn't covered El Nino" while citing the El Nino
    -- article in the next sentence. Readers do not type diacritics, and a
    -- Kenyan health corpus is full of them: El Nino, dengue, canapes.
    --
    -- Level 2 rather than 1: level 1 is the legacy version that leaves some
    -- Latin-1 characters alone.
    tokenize='porter unicode61 remove_diacritics 2'
);

-- Document-level metadata, so "has Willow covered X" can answer without
-- reassembling documents from their chunks.
CREATE TABLE documents (
    doc_id      TEXT PRIMARY KEY,
    doc_type    TEXT NOT NULL,
    title       TEXT NOT NULL,
    url         TEXT,
    published   TEXT,
    beats       TEXT,
    counties    TEXT,
    videos      TEXT,
    video_led   INTEGER DEFAULT 0,
    word_count  INTEGER,
    n_chunks    INTEGER
);
"""


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def chunk_body(title: str, body: str) -> list[str]:
    """Split an article into ~TARGET_WORDS passages on paragraph boundaries.

    The title is prepended to every chunk. Without it, a passage about a clinic
    in the middle of a Turkana story contains no occurrence of "Turkana" and
    can never match a query naming the county.
    """
    out, current, count = [], [], 0
    for para in paragraphs(body):
        words = len(para.split())
        if count and count + words > TARGET_WORDS:
            out.append(" ".join(current))
            current, count = [], 0
        current.append(para)
        count += words
    if current:
        out.append(" ".join(current))

    return [f"{title}\n\n{chunk}" for chunk in out if len(chunk.split()) >= MIN_WORDS]


def article_rows(record: dict) -> list[dict]:
    """Chunks for one article, page or photo essay."""
    title = record["title"]
    body = record.get("body") or ""
    doc_type = record.get("content_type") or record.get("type") or "article"

    texts = chunk_body(title, body)

    # Photo essays and other thin documents have no body worth chunking, but
    # they still need one retrievable row -- otherwise Will-O would report
    # "not covered" for a piece the newsroom definitely published.
    if not texts:
        standfirst = record.get("excerpt") or body or title
        texts = [f"{title}\n\n{standfirst}".strip()]
        kind = "summary"
    else:
        kind = "body"

    common = {
        "doc_id": record["id"],
        "doc_type": doc_type,
        "title": title,
        "url": record.get("url"),
        "published": (record.get("published") or "")[:19] or None,
        "beats": json.dumps(record.get("categories") or []),
        "counties": json.dumps([]),
        "videos": json.dumps(record.get("videos") or []),
        "video_led": int(bool(record.get("video_led"))),
    }
    return [
        {**common, "chunk_kind": kind, "ordinal": i, "text": t, "word_count": len(t.split())}
        for i, t in enumerate(texts)
    ]


def dashboard_rows(record: dict) -> list[dict]:
    """Chunks for one dashboard: what it shows, and how to use it.

    Split by purpose rather than length. "What does the HIV dashboard show?"
    and "how do I change the view?" are different questions, and mixing the
    findings with the control labels makes one chunk that answers neither well.
    """
    title = record["title"]
    controls = record.get("controls") or {}
    # The period a dashboard covers, stated as plainly or as cautiously as it
    # was actually determined.
    #
    # This sentence goes into the model's context as retrieved text, so a
    # guess written as a fact becomes a fact in the answer. The immunising-
    # facilities dashboard read "Covers 1992 to 1992." -- 1992 was a stray
    # number in the file, and nothing marked it as inferred. A reader asking
    # what period that dashboard covers would have been told 1992, flatly.
    #
    # So: a period STATED in the document or its filename is asserted; one
    # estimated from a scan of the contents is hedged, and a degenerate
    # estimate (a single year, which is what a stray number produces) is
    # dropped rather than hedged -- there is nothing useful left in it.
    period = ""
    lo, hi = record.get("year_min"), record.get("year_max")
    confidence = record.get("period_confidence") or ""
    if lo and hi:
        stated = confidence.startswith("stated")
        if stated:
            period = f"Covers {lo} to {hi}."
        elif lo != hi:
            period = f"Appears to cover {lo} to {hi}, inferred from its contents."

    rows = []
    common = {
        "doc_id": record["id"],
        "doc_type": "dashboard",
        "title": title,
        # None where the draft mapping has no confirmed article. Retrieval
        # filters these out rather than citing a file path.
        "url": record.get("url"),
        "published": (record.get("published") or "")[:19] or None,
        "beats": json.dumps(["Data Centre"]),
        "counties": json.dumps(record.get("counties") or []),
        "videos": json.dumps([]),
        "video_led": 0,
    }

    findings = " ".join(record.get("sections") or [])
    sources = ", ".join(record.get("named_sources") or [])
    shows = " ".join(filter(None, [
        f"{title}.",
        f"Dashboard findings: {findings}" if findings else "",
        f"Sources: {sources}." if sources else "",
        period,
    ]))
    rows.append({**common, "chunk_kind": "findings", "ordinal": 0,
                 "text": shows, "word_count": len(shows.split())})

    parts = []
    if controls.get("tabs"):
        parts.append("Views you can switch between: " + "; ".join(controls["tabs"]) + ".")
    if controls.get("filter_options"):
        parts.append("Filter options: " + "; ".join(controls["filter_options"][:40]) + ".")
    if controls.get("labels"):
        parts.append("Controls: " + "; ".join(controls["labels"][:20]) + ".")
    if controls.get("buttons"):
        parts.append("Buttons: " + "; ".join(controls["buttons"][:15]) + ".")

    if parts:
        how = f"How to use the {title} dashboard. " + " ".join(parts)
        rows.append({**common, "chunk_kind": "controls", "ordinal": 1,
                     "text": how, "word_count": len(how.split())})

    # The dashboard's own figures, as their own chunk. A reader asking what a
    # dashboard SHOWS and one asking how to USE it want different text, and
    # mixing numbers into the findings chunk buries them under control labels.
    # Present only where the ingest could prove what the columns mean; see
    # ingest/dashboard_data.py.
    figures = record.get("data_summary")
    if figures:
        text = f"{title}. {figures}"
        rows.append({**common, "chunk_kind": "figures", "ordinal": 2,
                     "text": text, "word_count": len(text.split())})

    # The written story, split into passages the way an article is. A Data
    # Centre scrolly is mostly this: "Where did Kenya's first Ebola patient
    # come from?" is answered in the patient-zero story's steps, which were
    # never indexed (2026-10-28; see ingest/dashboard_ingest.extract_story).
    story = record.get("story") or []
    for i, passage in enumerate(chunk_body(title, "\n\n".join(story))):
        rows.append({**common, "chunk_kind": "story", "ordinal": 3 + i,
                     "text": passage, "word_count": len(passage.split())})

    return rows


def video_rows(record: dict) -> list[dict]:
    """One chunk per video: title, description, and the articles it appears in.

    Videos are indexed as first-class documents so "is there a video on X?" is
    answerable directly, rather than only as a side-effect of finding an
    article that happens to embed one.

    `is_willow` matters: three of these are embedded from other channels. The
    text says so explicitly, so Will-O cannot describe a partner's film as
    Willow's own work.
    """
    articles = record.get("articles") or []
    attribution = (
        "Published on Willow Health Media's YouTube channel."
        if record.get("is_willow")
        else f"Video by {record.get('author', 'another channel')}, embedded in Willow reporting."
    )
    companion = ""
    if articles:
        companion = " Accompanies the article: " + "; ".join(
            a["title"] for a in articles[:3]
        ) + "."

    text = " ".join(filter(None, [
        f"Video: {record['title']}.",
        record.get("description", ""),
        attribution,
        companion,
    ]))
    return [{
        "doc_id": record["id"],
        "doc_type": "video",
        "chunk_kind": "video",
        "ordinal": 0,
        "title": record["title"],
        "text": text,
        "url": record["url"],
        "published": (record.get("published") or "")[:19] or None,
        "beats": json.dumps(record.get("beats") or []),
        "counties": json.dumps([]),
        "videos": json.dumps([{"id": record["video_id"], "url": record["url"]}]),
        "video_led": 1,
        "word_count": len(text.split()),
    }]


def _parse_args() -> None:
    """Accept no options, but fail loudly on any that are passed.

    Without this the script ignores argv entirely, so `--help` does not print
    help -- it silently runs the whole job. That was found in the pre-launch
    audit: `python ingest/build_vectors.py --help` spent five minutes
    re-embedding the corpus and rewrote the vector index. A typo on a
    production box would do the same.
    """
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()


def build() -> None:
    _parse_args()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Built beside the live index and swapped in at the end. Deleting the
    # live file first was harmless overnight; with the watcher rebuilding
    # during the day, every question asked in those seconds hit a missing
    # or half-built database.
    building = DB_PATH.with_suffix(".db.building")
    if building.exists():
        building.unlink()

    conn = sqlite3.connect(building)
    conn.executescript(SCHEMA)

    rows, docs = [], []

    for line in ARTICLES.open(encoding="utf-8"):
        record = json.loads(line)
        chunks = article_rows(record)
        rows.extend(chunks)
        docs.append((
            record["id"],
            record.get("content_type") or record.get("type") or "article",
            record["title"], record.get("url"),
            (record.get("published") or "")[:19] or None,
            json.dumps(record.get("categories") or []),
            json.dumps([]),
            json.dumps(record.get("videos") or []),
            int(bool(record.get("video_led"))),
            record.get("word_count", 0), len(chunks),
        ))

    if DASHBOARDS.exists():
        for line in DASHBOARDS.open(encoding="utf-8"):
            record = json.loads(line)
            chunks = dashboard_rows(record)
            rows.extend(chunks)
            docs.append((
                record["id"], "dashboard", record["title"], record.get("url"),
                (record.get("published") or "")[:19] or None,
                json.dumps(["Data Centre"]),
                json.dumps(record.get("counties") or []),
                json.dumps([]), 0,
                sum(c["word_count"] for c in chunks), len(chunks),
            ))

    if VIDEOS.exists():
        for line in VIDEOS.open(encoding="utf-8"):
            record = json.loads(line)
            chunks = video_rows(record)
            rows.extend(chunks)
            docs.append((
                record["id"], "video", record["title"], record["url"],
                (record.get("published") or "")[:19] or None,
                json.dumps(record.get("beats") or []),
                json.dumps([]),
                json.dumps([{"id": record["video_id"], "url": record["url"]}]), 1,
                sum(c["word_count"] for c in chunks), len(chunks),
            ))

    conn.executemany(
        "INSERT INTO chunks (doc_id, doc_type, chunk_kind, ordinal, title, text, url,"
        " published, beats, counties, videos, video_led, word_count)"
        " VALUES (:doc_id, :doc_type, :chunk_kind, :ordinal, :title, :text, :url,"
        " :published, :beats, :counties, :videos, :video_led, :word_count)",
        rows,
    )
    conn.executemany("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?)", docs)

    # Populate the external-content FTS index from `chunks`.
    conn.execute(
        "INSERT INTO chunks_fts(rowid, title, text, beats, counties)"
        " SELECT chunk_id, title, text, beats, counties FROM chunks"
    )
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
    conn.commit()

    total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    uncitable = conn.execute(
        "SELECT COUNT(*) FROM documents WHERE url IS NULL"
    ).fetchone()[0]
    by_type = conn.execute(
        "SELECT doc_type, COUNT(*) FROM documents GROUP BY doc_type ORDER BY 2 DESC"
    ).fetchall()

    conn.close()
    _swap_in(building, DB_PATH)

    print(f"Indexed {len(docs)} documents into {total} chunks -> {DB_PATH}")
    for doc_type, count in by_type:
        print(f"  {count:>4}  {doc_type}")
    print(f"  {DB_PATH.stat().st_size / 1e6:.1f}MB on disk")
    if uncitable:
        print(f"  {uncitable} documents have no URL and will never be surfaced "
              f"(check config/dashboard_map.yaml)")


def _swap_in(new: Path, live: Path, attempts: int = 20) -> None:
    """Replace the live index with the new one in a single rename.

    On Windows a rename onto a file another process has open fails, and the
    API opens the index briefly for every question. Its connections are
    short, so waiting a moment and trying again is enough; the old index
    keeps serving until the swap succeeds.
    """
    for attempt in range(attempts):
        try:
            os.replace(new, live)
            return
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
    raise RuntimeError(f"could not swap {new} into place; the previous index is unchanged")


if __name__ == "__main__":
    build()
