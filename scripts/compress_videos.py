"""
Crop and compress the widget videos.

    python scripts/compress_videos.py

Reads the masters from widget/src/ and writes web-ready files to widget/.
Uses the ffmpeg bundled with imageio-ffmpeg, so there is nothing to install
on PATH:  pip install imageio-ffmpeg

Why this exists
---------------
The source artwork is a wide illustrated scene at up to 1112x834 and 3.4MB a
file. The launcher displays an 84px circle. Shipping the originals meant a
reader who opened the panel pulled 6.6MB of decorative video -- on a site whose
audience is largely paying for Kenyan mobile data, that is a real cost for
something purely ornamental.

Two savings, applied together:

1. CROP to the character in the encode rather than in CSS. The circle only ever
   shows the child, so everything else is pixels nobody sees. Doing it here
   also means the widget needs no transform, and the panel avatar and launcher
   stay in sync automatically.
2. SCALE to 256x256. The launcher renders at 84px, 168px on a 2x display, so
   256 leaves headroom and still throws away most of the source resolution.

Result: 6.63MB -> 131KB, a 98% reduction, with no visible difference at the
size these are actually displayed.

The crop boxes were chosen by rendering candidates at 168px -- the real retina
size -- and comparing them, rather than by eye at full size where everything
looks fine.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "widget" / "src"
OUT = ROOT / "widget"

# (filename, crop w:h:x:y) -- the still is a different resolution from the
# other two, so it needs its own box.
JOBS = [
    ("will-o-still.mp4", "420:420:462:190"),      # source 1112x834
    ("will-o-speaking.mp4", "284:282:312:128"),   # source 752x560
    ("will-o-smiling.mp4", "284:282:312:128"),    # source 752x560
]

SIZE = 256
CRF = 30  # visually lossless at this display size; 23 would triple the size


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
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        print("pip install imageio-ffmpeg", file=sys.stderr)
        return 1

    if not SRC.is_dir():
        print(f"No masters in {SRC}. Put the original .mp4 files there.", file=sys.stderr)
        return 1

    total_before = total_after = 0
    for name, crop in JOBS:
        source = SRC / name
        if not source.exists():
            print(f"  skip {name}: not in widget/src/")
            continue
        target = OUT / name
        subprocess.run([
            ffmpeg, "-y", "-loglevel", "error", "-i", str(source),
            "-vf", f"crop={crop},scale={SIZE}:{SIZE}",
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
            "-crf", str(CRF), "-preset", "slow",
            "-an",                      # silent by design; audio would be dead weight
            "-movflags", "+faststart",  # metadata first, so it starts without a full download
            str(target),
        ], check=True)
        before, after = source.stat().st_size, target.stat().st_size
        total_before += before
        total_after += after
        print(f"  {name:<24} {before/1e6:6.2f}MB -> {after/1e3:5.0f}KB  "
              f"({100 - after/before*100:.1f}% smaller)")

    if total_before:
        print(f"\n  {'TOTAL':<24} {total_before/1e6:6.2f}MB -> {total_after/1e3:5.0f}KB  "
              f"({100 - total_after/total_before*100:.1f}% smaller)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
