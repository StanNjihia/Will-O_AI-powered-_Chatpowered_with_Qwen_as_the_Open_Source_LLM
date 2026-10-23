"""Measure how many readers this server can answer, before launch.

    python scripts/capacity_test.py                 # bursts of 1, 2, 4, 8, 16
    python scripts/capacity_test.py --sizes 4 8     # chosen burst sizes
    python scripts/capacity_test.py --api http://server:8079

Run it ON THE SERVER WILL-O WILL LIVE ON, against the API with its real model,
outside reader hours. Every reader in a burst asks a different question at
the same moment. Clear the answer cache first -- python scripts/cache.py
--clear -- or a repeat run measures the cache rather than the GPU.

Every burst here comes from one address, and a reader past the per-address
backstop (WILLO_RATE_LIMIT, 300 per 5 minutes) gets a quick answer -- which
this test would count as the GPU being full. The default run sends 31
questions, well inside it; for bigger runs, start the API with
WILLO_RATE_LIMIT=5000 and put it back afterwards.

WHAT THE NUMBERS MEAN

    full      a model answer -- what a reader gets when there is room
    quick     the reporting as links, no model (willo/load.py): what a reader
              gets past capacity instead of an error
    refused   anything else non-200 -- should be zero; if not, read the log

Pick WILLO_MAX_CONCURRENT_ANSWERS as the largest burst whose full answers
still arrive in a wait readers will accept (the newsroom's call: 30 seconds
is a sensible ceiling for a chat box). Match Ollama to it:
OLLAMA_NUM_PARALLEL = WILLO_MAX_CONCURRENT_ANSWERS + 1 (the +1 is for the
short classification calls that run alongside answers). See docs/RUNBOOK.md,
"Traffic".
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import statistics
import time
import urllib.error
import urllib.request

QUESTIONS = [
    "What has Willow reported about typhoid in schools?",
    "Has Willow covered hepatitis B in Kenya?",
    "What did Willow report about obesity in Nairobi?",
    "Has Willow covered road accident injuries?",
    "What has Willow reported about kidney disease?",
    "Has Willow covered stroke in young adults?",
    "What did Willow report on hearing loss?",
    "What has Willow reported about lead poisoning?",
    "Has Willow covered dementia care in Kenya?",
    "What did Willow report about hospital fires?",
    "What has Willow reported about cholera in Turkana?",
    "How is Kenya tracing Ebola contacts?",
    "What did Willow report about pharmacists without jobs?",
    "What has Willow published on maternal deaths in Kenya?",
    "What did Willow report about the HPV vaccine rollout?",
    "Has Willow covered mental health among students?",
    "What did Willow report on meningitis warning signs?",
    "What has Willow reported about dialysis in Kisumu?",
    "Has Willow covered snakebite treatment?",
    "What did Willow report about health worker burnout in Ghana?",
    "What has Willow reported on tobacco use among young people?",
    "Has Willow covered sickle cell in Kenya?",
    "What has Willow reported about diabetes in Kenya?",
    "Has Willow covered cervical cancer screening?",
]
QUICK_MARKERS = ("Lots of readers are asking", "I couldn't find Willow reporting")


def ask(api: str, question: str) -> tuple[str, float]:
    started = time.time()
    body = json.dumps({"question": question}).encode()
    req = urllib.request.Request(api.rstrip("/") + "/ask", body,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            text = json.loads(r.read()).get("answer", "")
            kind = "quick" if text.startswith(QUICK_MARKERS) else "full"
    except urllib.error.HTTPError as e:
        kind = f"refused {e.code}"
    except Exception as e:                          # noqa: BLE001
        kind = f"error {e.__class__.__name__}"
    return kind, time.time() - started


def burst(api: str, n: int, offset: int) -> None:
    qs = [QUESTIONS[(offset + i) % len(QUESTIONS)] for i in range(n)]
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(lambda q: ask(api, q), qs))
    full = [s for k, s in results if k == "full"]
    quick = [s for k, s in results if k == "quick"]
    other = [k for k, _ in results if k not in ("full", "quick")]
    line = f"{n:>3} readers at once:  {len(full):>2} full"
    if full:
        line += f" (median {statistics.median(full):.0f}s, slowest {max(full):.0f}s)"
    line += f",  {len(quick):>2} quick"
    if quick:
        line += f" (slowest {max(quick):.1f}s)"
    line += f",  {len(other)} refused   [burst took {time.time() - t0:.0f}s]"
    print(line)
    if other:
        print(f"      refused: {sorted(set(other))}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--api", default="http://127.0.0.1:8079")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    args = ap.parse_args()
    print(f"Capacity test against {args.api}")
    print("Clear the answer cache first (python scripts/cache.py --clear), or a\n"
          "repeat run measures the cache, not the GPU.\n")
    offset = 0
    for n in args.sizes:
        burst(args.api, n, offset)
        offset += n
        time.sleep(5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
