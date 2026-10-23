"""The overnight preference-pair run, for Windows Task Scheduler.

    python scripts/overnight_pairs.py

Runs training/preference/sample_pairs.py over every question (resumable:
anything already sampled is skipped), then build_pairs.py, and writes both
outputs to logs/overnight-pairs-YYYY-MM-DD.log. Scheduled for a night when
the newsroom is not testing: it shares the GPU with the API, which keeps
serving throughout.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    log = ROOT / "logs" / f"overnight-pairs-{date.today().isoformat()}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    code = 0
    with log.open("a", encoding="utf-8") as out:
        for script in ("sample_pairs.py", "build_pairs.py"):
            out.write(f"\n=== {script} started {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
            out.flush()
            result = subprocess.run([sys.executable, "-u", str(ROOT / "training" / "preference" / script)],
                                    cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
            out.write(f"=== {script} finished {time.strftime('%Y-%m-%d %H:%M:%S')} exit {result.returncode} ===\n")
            code = code or result.returncode
    return code


if __name__ == "__main__":
    raise SystemExit(main())
