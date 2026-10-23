"""Look at or empty the answer cache.

    python scripts/cache.py           # what it holds and what it has saved
    python scripts/cache.py --clear   # empty it

Clearing is never needed for correctness: an answer is only reused when its
question, evidence, model, prompts and checks all match, and changing any of
those changes the key. Clear it if you want to see Will-O answer something
fresh, or after editing a prompt file that is not fingerprinted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from willo import answer_cache                                   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clear", action="store_true", help="remove every cached answer")
    args = ap.parse_args()

    if args.clear:
        print(f"Removed {answer_cache.clear()} cached answers.")
        return 0

    s = answer_cache.stats()
    mins, secs = divmod(s["gpu_seconds_saved"], 60)
    print(f"Cached answers : {s['entries']:,}")
    print(f"Times reused   : {s['hits']:,}")
    print(f"GPU time saved : {mins} min {secs} s")
    print(f"Enabled        : {answer_cache.ENABLED}  (WILLO_ANSWER_CACHE_ENABLED)")
    print(f"Expires after  : {answer_cache.MAX_AGE_DAYS:g} days  (WILLO_ANSWER_CACHE_DAYS)")
    print(f"File           : {answer_cache.DB_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
