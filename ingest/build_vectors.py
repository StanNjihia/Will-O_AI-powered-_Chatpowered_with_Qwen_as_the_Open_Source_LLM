"""
Embed every indexed chunk for semantic reranking.

    python ingest/build_vectors.py

Run this AFTER ingest/build_index.py -- it reads the chunks out of
index/willo.db and writes index/chunk_vectors.npy alongside it.

Takes about five minutes on CPU for ~4,000 chunks. Re-run whenever the index
is rebuilt: vectors are keyed by chunk_id, which build_index.py reassigns from
1 each time, so vectors from a previous index address the wrong passages
entirely. scripts/update.py handles the ordering for you.

That mismatch is now detected rather than trusted. The vector files carry a
fingerprint of the index they were built from; willo/embeddings.is_available()
compares it against the live index and disables semantic reranking if they
disagree, so a half-finished update degrades to lexical order instead of
ranking against the wrong embeddings.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from willo.embeddings import (  # noqa: E402
    MODEL_NAME, encode_documents, fingerprint_index, save_vectors,
)

DB_PATH = ROOT / "index" / "willo.db"
VECTORS = ROOT / "index" / "chunk_vectors.npy"
# One text hash per vector row, so the next build can tell which passages
# changed. Written alongside the vectors; see main().
HASHES = ROOT / "index" / "chunk_vectors.hashes.npy"


def _parse_args() -> None:
    """Accept no options, but fail loudly on any that are passed.

    Without this the script ignores argv entirely, so `--help` does not print
    help -- it silently runs the whole job. That was found in the pre-launch
    audit: `python ingest/build_vectors.py --help` spent five minutes
    re-embedding the corpus and rewrote the vector index. A typo on a
    production box would do the same.
    """
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()


def main() -> int:
    _parse_args()
    if not DB_PATH.exists():
        print(f"No index at {DB_PATH}. Run ingest/build_index.py first.", file=sys.stderr)
        return 1

    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT chunk_id, text FROM chunks ORDER BY chunk_id"
    ).fetchall()
    conn.close()

    if not rows:
        print("Index has no chunks.", file=sys.stderr)
        return 1

    chunk_ids = [r[0] for r in rows]
    # Cap passage length: bge-small truncates at 512 tokens anyway, and feeding
    # it more just costs time. ~2000 characters is comfortably past that.
    texts = [r[1][:2000] for r in rows]

    # Fingerprint the index BEFORE embedding. If someone rebuilds the index
    # while this runs, the stamp will not match afterwards and retrieval will
    # correctly refuse to use these vectors rather than mis-rank with them.
    fingerprint = fingerprint_index(DB_PATH)

    # Reuse every vector whose passage text is unchanged. The same text
    # through the same model gives the same vector, so this is exact, not an
    # approximation -- and it turns a five-minute re-embed of the whole
    # corpus into seconds for one new article. That matters now the watcher
    # (scripts/watch.py) rebuilds whenever something is published, during
    # the day, while readers are being answered.
    hashes = [hashlib.sha1((MODEL_NAME + "\0" + t).encode("utf-8")).hexdigest() for t in texts]
    previous: dict[str, np.ndarray] = {}
    try:
        old_vectors = np.load(VECTORS)
        old_hashes = np.load(HASHES, allow_pickle=False)
        if len(old_hashes) == len(old_vectors):
            previous = {str(h): old_vectors[i] for i, h in enumerate(old_hashes)}
    except (OSError, ValueError):
        pass                                   # first run, or an older build
    todo = [i for i, h in enumerate(hashes) if h not in previous]
    print(f"{len(texts) - len(todo)} of {len(texts)} passages unchanged; "
          f"embedding {len(todo)} with {MODEL_NAME} (CPU)...")
    fresh = encode_documents([texts[i] for i in todo]) if todo else None
    dim = fresh.shape[1] if fresh is not None else next(iter(previous.values())).shape[0]
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, i in enumerate(todo):
        vectors[i] = fresh[row]
    for i, h in enumerate(hashes):
        if h in previous:
            vectors[i] = previous[h]

    save_vectors(chunk_ids, vectors, fingerprint)
    tmp = HASHES.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, np.asarray(hashes))
    os.replace(tmp, HASHES)

    size = (ROOT / "index" / "chunk_vectors.npy").stat().st_size
    print(f"\nWrote {vectors.shape[0]} x {vectors.shape[1]} vectors "
          f"({size / 1e6:.1f}MB) to index/chunk_vectors.npy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
