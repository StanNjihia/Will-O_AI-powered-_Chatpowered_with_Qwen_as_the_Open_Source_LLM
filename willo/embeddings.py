"""
Dense embeddings for semantic reranking.

What this fixes
---------------
BM25 matches words, not meaning. Measured on this corpus:

    "the one about missing county funds"
       #2  Hidden Testis: Why more boys have missing testicles in central...

    "money that never reached hospitals"
       #1  'Black Tax' can trigger depression, hypertension, suicidal...
       #2  Kenya's Primary Healthcare Funds: Who gets the money

"Missing testicles" ranks for "missing funds" on the shared word. The actually
relevant funding piece loses to an article that merely says "money". No amount
of lexical tuning fixes that, because the signal is semantic.

Local, not API
--------------
bge-small-en-v1.5: 33M parameters, ~130MB on disk, CPU-only. Runs offline with
no key and no per-query cost, which suits a newsroom tool that has to keep
working without a billing relationship. ~4,000 chunks embed in about five
minutes on CPU and the vectors are a ~6MB .npy file.

The model is asymmetric: BGE expects a short instruction prefix on the QUERY
and none on the documents. Omitting it costs real accuracy, and it is the
single easiest thing to get wrong when wiring this up.
"""

from __future__ import annotations

import functools

import json
import logging
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
ROOT = Path(__file__).resolve().parent.parent
VECTORS = ROOT / "index" / "chunk_vectors.npy"
CHUNK_IDS = ROOT / "index" / "chunk_ids.npy"
META = ROOT / "index" / "chunk_vectors.meta.json"
DB_PATH = ROOT / "index" / "willo.db"

# BGE's documented query instruction. Documents are embedded bare.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None


def get_model():
    """Load the encoder once per process.

    Deferred so importing this module -- which retrieve.py does unconditionally
    -- neither loads 130MB of weights nor fails when the optional dependency is
    absent.
    """
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        log.info("loading %s", MODEL_NAME)
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def is_available(db_path: Path | None = None) -> bool:
    """Whether semantic reranking can run AND should be trusted.

    Three conditions, all required:
      - the optional dependency is installed
      - the vector files exist
      - those vectors were built from the index currently on disk

    The third is the one that matters operationally. Mismatched vectors do not
    fail loudly; they produce confident, wrong rankings. Returning False here
    drops retrieval to lexical order, which is correct, tested, and obviously
    better than scoring passages against someone else's embeddings.
    """
    try:
        import sentence_transformers  # noqa: F401 -- imported to prove availability
    except ImportError:
        return False
    if not (VECTORS.exists() and CHUNK_IDS.exists()):
        return False

    db = db_path or DB_PATH
    if not db.exists():
        return False
    if not vectors_match_index(db):
        log.warning(
            "vector index is stale (built for %s, current index is %s) -- "
            "semantic reranking disabled, serving lexical order. "
            "Run: python ingest/build_vectors.py",
            stored_fingerprint(), fingerprint_index(db),
        )
        return False
    return True


def encode_documents(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Embed passages. No query prefix -- BGE documents are embedded bare."""
    model = get_model()
    return model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        # Normalised so cosine similarity is a plain dot product, which keeps
        # the scoring in retrieve.py a single matrix multiply.
        normalize_embeddings=True,
        show_progress_bar=True,
    )


def encode_query(query: str) -> np.ndarray:
    """Embed one reader question, with the BGE query instruction attached.

    Repeat questions reuse their vector: a question is embedded up to three
    times in one answer (search, the topic check, the coverage pass), and
    the watcher asks the same warming questions every hour. A copy is
    returned, so no caller can change the cached vector.
    """
    return _encode_cached(" ".join((query or "").split()).lower()).copy()


@functools.lru_cache(maxsize=2048)
def _encode_cached(query: str) -> np.ndarray:
    model = get_model()
    return model.encode(
        [QUERY_PREFIX + query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]


def fingerprint_index(db_path: Path) -> str:
    """A cheap content fingerprint of the chunks table.

    Vectors are keyed by `chunk_id`, which is an INTEGER PRIMARY KEY that
    build_index.py reassigns from 1 on every rebuild. So a vector file built
    against a previous index is not merely stale -- it is actively WRONG: id 5
    now addresses a different passage, and reranking scores new text against
    old embeddings. The scores look perfectly plausible.

    That window is real in production. `scripts/update.py` rebuilds the index
    in seconds and then spends about five minutes re-embedding, and a nightly
    cron would put the service in that state every night with nothing in the
    logs to show for it.

    Count plus total text length is sensitive to any edit that matters --
    added, removed or rewritten chunks -- and costs a single scan.
    """
    # closing(), not a bare `with sqlite3.connect(...)`. A sqlite3 connection
    # used as a context manager commits or rolls back the transaction and
    # leaves the connection OPEN -- it is not the file handle's scope, which
    # is the opposite of what the shape suggests.
    #
    # This is called from is_available(), which runs on every search, so the
    # leak was one permanently-open handle to willo.db per query. On Linux
    # that is invisible. On Windows it stops the overnight rebuild dead:
    # build_index.py deletes and recreates the index, and Windows will not
    # delete a file another process holds open, so every scheduled update
    # failed with PermissionError while the service was up.
    with closing(sqlite3.connect(db_path)) as conn:
        count, total = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(text)), 0) FROM chunks"
        ).fetchone()
    return f"{count}:{total}"


def load_vectors() -> tuple[np.ndarray, dict[int, int]]:
    """Return the vector matrix and a chunk_id -> row index map."""
    vectors = np.load(VECTORS)
    chunk_ids = np.load(CHUNK_IDS)
    return vectors, {int(cid): i for i, cid in enumerate(chunk_ids)}


def stored_fingerprint() -> str | None:
    """The index fingerprint the current vector file was built against."""
    if not META.exists():
        return None
    try:
        return json.loads(META.read_text(encoding="utf-8")).get("index_fingerprint")
    except (OSError, ValueError):
        return None


def vectors_match_index(db_path: Path) -> bool:
    """Whether the vectors on disk belong to the index on disk."""
    stored = stored_fingerprint()
    if stored is None:
        # Vectors built before fingerprinting existed. Refuse to trust them
        # rather than guess -- one re-run of build_vectors.py fixes it.
        return False
    return stored == fingerprint_index(db_path)


def save_vectors(chunk_ids: list[int], vectors: np.ndarray, fingerprint: str) -> None:
    """Write vectors, ids and the fingerprint of the index they describe.

    Written to temporary files and renamed into place. A process killed
    mid-write would otherwise leave a truncated .npy that np.load cannot read,
    taking reranking down until someone noticed; os.replace is atomic on the
    same filesystem, so a reader sees either the old file or the new one.
    """
    VECTORS.parent.mkdir(parents=True, exist_ok=True)

    tmp_vec = VECTORS.with_suffix(".npy.tmp")
    tmp_ids = CHUNK_IDS.with_suffix(".npy.tmp")
    tmp_meta = META.with_suffix(".json.tmp")

    # Written through open file handles, not paths. np.save APPENDS ".npy" to
    # any path that does not already end in it, so np.save("x.npy.tmp", ...)
    # silently creates "x.npy.tmp.npy" and the rename below then fails with
    # FileNotFoundError. Passing a handle disables that helpfulness.
    with tmp_vec.open("wb") as fh:
        np.save(fh, vectors.astype(np.float32))
    with tmp_ids.open("wb") as fh:
        np.save(fh, np.asarray(chunk_ids, dtype=np.int64))
    tmp_meta.write_text(json.dumps({
        "index_fingerprint": fingerprint,
        "model": MODEL_NAME,
        "count": len(chunk_ids),
    }), encoding="utf-8")

    # Fingerprint last: while it is absent or old, vectors_match_index() is
    # False and retrieval falls back to lexical order, which is correct and
    # safe. It becomes true only once both arrays are fully in place.
    os.replace(tmp_vec, VECTORS)
    os.replace(tmp_ids, CHUNK_IDS)
    os.replace(tmp_meta, META)
