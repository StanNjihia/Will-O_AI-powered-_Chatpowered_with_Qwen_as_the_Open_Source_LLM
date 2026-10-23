"""Monte Carlo model of Will-O under traffic, calibrated on measured answers.

    python scripts/montecarlo.py                 # full study, ~10 minutes
    python scripts/montecarlo.py --reps 50       # quicker, rougher

WHY A MODEL AS WELL AS A LIVE TEST

scripts/simulate_traffic.py drives the real service, which is the truth but
slow: one GPU gives a handful of runs, all on one machine, at one traffic
level. This simulates the same admission rules thousands of times, with the
uncertain things drawn at random each run -- how readers arrive, what they
ask, how long they read, how fast the server is -- so the answer is a range
with odds attached, not one number from one afternoon.

WHAT IS MODELLED (mirrors service/app.py and willo/load.py)

  * C answer slots (the GPU gate). Every question takes a slot, even a
    cached one, which holds it for a tenth of a second.
  * A question arriving when WILLO_MAX_ANSWER_QUEUE readers are already
    waiting gets a quick answer at once. Otherwise it waits up to
    WILLO_ANSWER_QUEUE_SECONDS for a slot, then gets a quick answer.
  * A quick answer is the full answer if it is cached, links otherwise.
  * A model answer's time is drawn from the measured times of real answers
    (logs/events-*.jsonl): reasoned, unreasoned, and withheld after a retry.
  * Under load (slots full, readers waiting) a withheld draft is not retried.
  * Readers are agents: a persona, a number of questions, a reading pause
    between them, a chance each question is already cached.

WHAT IS UNCERTAIN, AND DRAWN FRESH EACH RUN

  persona mix, questions per visit, reading time, cache hit rates,
  withhold rate, share of questions needing reasoning, and -- for the 16GB
  server -- how much faster or slower each answer is than on this 8GB card.

Results go to logs/montecarlo/ as JSON, read by the report.
"""

from __future__ import annotations

import argparse
import glob
import heapq
import json
import math
import random
import statistics
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "logs" / "montecarlo"

CACHED_SECONDS = 0.1
QUICK_SECONDS = 0.2


# ---------------------------------------------------------------------------
# Measured answer times
# ---------------------------------------------------------------------------

def load_pools() -> dict[str, list[float]]:
    """Seconds per answer, by kind, from every real answer logged.

    Answers under a second are excluded: those were served from a cache or a
    held withhold, and the model draws cache hits separately.
    """
    pools = {"plain": [], "reasoned": [], "withheld": []}
    for f in sorted(glob.glob(str(ROOT / "logs" / "events-*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("kind") not in ("generated", "withheld"):
                continue
            if e.get("cached") or e.get("shed") or not e.get("ms") or e["ms"] < 1000:
                continue
            s = e["ms"] / 1000
            if e["kind"] == "withheld":
                pools["withheld"].append(s)
            elif e.get("reasoned"):
                pools["reasoned"].append(s)
            else:
                pools["plain"].append(s)
    return pools


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

@dataclass
class Params:
    capacity: int = 2
    queue_seconds: float = 20.0
    max_queue: int = 4
    speed: float = 1.0               # answer-time multiplier vs the 8GB card
    p_withheld: float = 0.25         # chance an uncached model answer is withheld
    p_reason: float = 0.5            # chance it needs reasoning
    cache_follow: float = 0.7        # cache hit, reader taking a suggestion
    cache_own: float = 0.08          # cache hit, reader's own question
    predicted_shed: bool = False     # policy: shed at once if the wait is hopeless


PERSONAS = {
    # name: (share of readers, follows suggestions?, extra chance of reasoning)
    "follower": (0.45, True, -0.3),     # taps "What's the latest..." and onward
    "page": (0.25, False, 0.0),         # asks about the article they are on
    "own": (0.20, False, 0.0),          # types their own question
    "data": (0.10, False, 0.4),         # figures and dashboards: reasons
}


def model_time(p: Params, pools, rng: random.Random, shedding: bool, reason_bias: float):
    """(seconds, withheld?) for one uncached model answer."""
    if rng.random() < p.p_withheld:
        if shedding:
            # Not retried under load: one attempt, then links.
            pool = pools["reasoned"] if rng.random() < 0.5 else pools["plain"]
            return rng.choice(pool) * p.speed, True
        return rng.choice(pools["withheld"]) * p.speed, True
    reason = rng.random() < min(1.0, max(0.0, p.p_reason + reason_bias))
    return rng.choice(pools["reasoned" if reason else "plain"]) * p.speed, False


def run(arrivals: list[float], p: Params, pools, rng: random.Random, horizon: float,
        visit_lambda: float, read_median: float, mix: dict[str, float],
        fixed_questions: int | None = None) -> dict:
    """Simulate one traffic pattern. `arrivals` are reader start times (s)."""
    events: list = []                      # (time, seq, kind, payload)
    seq = 0

    def push(t, kind, payload):
        nonlocal seq
        seq += 1
        heapq.heappush(events, (t, seq, kind, payload))

    names = list(mix)
    weights = [mix[n] for n in names]
    for t in arrivals:
        persona = rng.choices(names, weights)[0]
        n_q = fixed_questions or 1 + _poisson(rng, visit_lambda)
        push(t, "ask", {"persona": persona, "left": n_q, "first": True})

    in_progress = 0
    waiting: deque = deque()               # (deadline, question)
    out = {"written": 0, "withheld": 0, "quick_links": 0, "quick_cached": 0,
           "waits": [], "answer_times": [], "quick_delays": [], "busy_seconds": 0.0}
    last_t = 0.0

    def finish_question(t, q):
        q["left"] -= 1
        if q["left"] > 0:
            pause = rng.lognormvariate(math.log(read_median), 0.6)
            push(t + pause, "ask", {"persona": q["persona"], "left": q["left"], "first": False})

    def start_service(t, q):
        nonlocal in_progress
        in_progress += 1
        follower = PERSONAS[q["persona"]][1]
        hit = rng.random() < (p.cache_follow if follower else p.cache_own)
        if hit:
            dur, withheld = CACHED_SECONDS, False
        else:
            shedding = in_progress >= p.capacity and len(waiting) > 0
            dur, withheld = model_time(p, pools, rng, shedding, PERSONAS[q["persona"]][2])
        q["outcome"] = "withheld" if withheld else "written"
        out["waits"].append(t - q["arrived"])
        push(t + dur, "done", q)

    def quick(t, q):
        follower = PERSONAS[q["persona"]][1]
        hit = rng.random() < (p.cache_follow if follower else p.cache_own)
        out["quick_cached" if hit else "quick_links"] += 1
        out["answer_times"].append(t - q["arrived"] + QUICK_SECONDS)
        out["quick_delays"].append(t - q["arrived"] + QUICK_SECONDS)
        finish_question(t + QUICK_SECONDS, q)

    mean_service = None
    while events:
        t, _, kind, q = heapq.heappop(events)
        if t > horizon * 3:
            break
        out["busy_seconds"] += in_progress * (t - last_t)
        last_t = t
        if kind == "ask":
            # A fresh object per question: the queue is searched by identity,
            # and two questions with the same contents must not be confused.
            q = dict(q, uid=seq)
            q["arrived"] = t
            if len(waiting) >= p.max_queue:
                quick(t, q)
                continue
            if p.predicted_shed and len(waiting) >= p.capacity:
                # Wait estimated from the queue ahead and a typical answer:
                # if a slot cannot come free in time, answer quickly now.
                if mean_service is None:
                    mean_service = statistics.mean(pools["plain"] + pools["reasoned"]) * p.speed
                if (len(waiting) + 1) / p.capacity * mean_service > p.queue_seconds:
                    quick(t, q)
                    continue
            if in_progress < p.capacity:
                start_service(t, q)
            else:
                waiting.append(q)
                push(t + p.queue_seconds, "timeout", q)
        elif kind == "timeout":
            if q in waiting:
                waiting.remove(q)
                quick(t, q)
        elif kind == "done":
            in_progress -= 1
            out[q["outcome"]] += 1
            out["answer_times"].append(t - q["arrived"])
            finish_question(t, q)
            if waiting:
                start_service(t, waiting.popleft())
    total = out["written"] + out["withheld"] + out["quick_links"] + out["quick_cached"]
    return {
        "questions": total,
        "written": out["written"] + out["quick_cached"],
        "withheld": out["withheld"],
        "quick_links": out["quick_links"],
        "p_written": (out["written"] + out["quick_cached"]) / total if total else 0,
        "p_quick_links": out["quick_links"] / total if total else 0,
        "p_withheld": out["withheld"] / total if total else 0,
        "answer_p50": _pct(out["answer_times"], .5),
        "answer_p95": _pct(out["answer_times"], .95),
        "wait_p95": _pct(out["waits"], .95),
        # How long a reader who got quick links waited for them.
        "quick_delay_mean": statistics.mean(out["quick_delays"]) if out["quick_delays"] else 0.0,
        "utilisation": out["busy_seconds"] / (p.capacity * max(last_t, 1)),
    }


def _poisson(rng, lam):
    L, k, prod = math.exp(-lam), 0, rng.random()
    while prod > L:
        k += 1
        prod *= rng.random()
    return k


def _pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1)))]


# ---------------------------------------------------------------------------
# Traffic patterns
# ---------------------------------------------------------------------------

def steady(rate_per_hour: float, horizon: float, rng) -> list[float]:
    t, out = 0.0, []
    while True:
        t += rng.expovariate(rate_per_hour / 3600)
        if t > horizon:
            return out
        out.append(t)


def spike(readers: int, rng, half_life: float = 240.0) -> list[float]:
    """A piece shared on WhatsApp: arrivals decaying from the moment of sharing."""
    return sorted(rng.expovariate(math.log(2) / half_life) for _ in range(readers))


# ---------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------

HARDWARE = {
    # capacity, answer-time multiplier range (drawn per run)
    "8GB": (2, (1.0, 1.0)),
    "16GB": (4, (0.6, 1.3)),     # faster card, or similar card shared four ways
}
POLICIES = {
    "today": dict(predicted_shed=False, withheld=(0.15, 0.35)),
    "shed_early": dict(predicted_shed=True, withheld=(0.15, 0.35)),
    "shed_early_and_fixed_checks": dict(predicted_shed=True, withheld=(0.05, 0.15)),
}
STEADY_RATES = [30, 60, 120, 240, 480]          # readers per hour, at the peak hour
SPIKE_SIZES = [100, 300, 600]                   # readers arriving after one share


def draw_params(hw: str, policy: str, rng) -> tuple[Params, dict]:
    cap, (lo, hi) = HARDWARE[hw]
    pol = POLICIES[policy]
    p = Params(capacity=cap, max_queue=2 * cap, speed=rng.uniform(lo, hi),
               p_withheld=rng.uniform(*pol["withheld"]),
               p_reason=rng.uniform(0.35, 0.6),
               # Measured in the live spike: ~44 of 48 suggestion-path questions
               # came from a cache once warmed. Real readers stray more than the
               # scripted ones, hence the lower end.
               cache_follow=rng.uniform(0.70, 0.95), cache_own=rng.uniform(0.02, 0.15),
               predicted_shed=pol["predicted_shed"])
    raw = {k: max(0.01, rng.gauss(v[0], v[0] * 0.25)) for k, v in PERSONAS.items()}
    total = sum(raw.values())
    behaviour = {"mix": {k: v / total for k, v in raw.items()},
                 "visit_lambda": rng.uniform(0.6, 1.6),     # 1.6-2.6 questions a visit
                 "read_median": rng.uniform(25, 90)}        # seconds reading between
    return p, behaviour


def summarise(runs: list[dict]) -> dict:
    def band(key):
        xs = sorted(r[key] for r in runs)
        return {"p05": xs[int(.05 * (len(xs) - 1))], "p50": xs[len(xs) // 2],
                "p95": xs[int(.95 * (len(xs) - 1))]}
    with_quick = [r for r in runs if r["quick_links"] > 0]
    return {k: band(k) for k in ("p_written", "p_quick_links", "p_withheld",
                                 "answer_p50", "answer_p95", "wait_p95", "utilisation",
                                 "questions")} | {
        "quick_delay_mean": (statistics.mean(r["quick_delay_mean"] for r in with_quick)
                             if with_quick else 0.0),
        "chance_quick_over_10pct": sum(r["p_quick_links"] > .10 for r in runs) / len(runs),
        "chance_answer_p95_over_60s": sum(r["answer_p95"] > 60 for r in runs) / len(runs)}


def calibrate(pools, reps: int, rng) -> dict:
    """Replay the live simulation's two loaded scenarios and compare."""
    out = {}
    # Exam week, measured live: 8 researchers in 30 s, a follow-up each;
    # 16 questions -> 6 quick links (38%), answer p95 46 s.
    # Each agent asked a question, read the answer for 6-18 s, then asked a
    # follow-up -- replayed with two questions per reader, the second asked
    # after the first is ANSWERED (a first version sent it 12 s after the
    # first was ASKED, which crammed in congestion the live test never had).
    sims2 = []
    for _ in range(reps):
        p = Params(capacity=2, max_queue=4, p_withheld=rng.uniform(.15, .35),
                   p_reason=rng.uniform(.6, .9), cache_follow=0, cache_own=0)
        arr = sorted(rng.uniform(0, 30) for _ in range(8))
        sims2.append(run(arr, p, pools, rng, 600, visit_lambda=0, read_median=12,
                         mix={"data": 1.0}, fixed_questions=2))
    out["exam_week"] = {"measured": {"p_quick_links": 6 / 16, "answer_p95": 46.1},
                        "model": summarise(sims2)}
    # The spike, measured live: 16 followers + 3 others in ~60 s, 55
    # questions -> 1 quick link (2%), answer p50 0.1 s, p95 10.3 s.
    sims3 = []
    for _ in range(reps):
        p = Params(capacity=2, max_queue=4, p_withheld=rng.uniform(.15, .35),
                   p_reason=rng.uniform(.35, .6), cache_follow=rng.uniform(.80, .97),
                   cache_own=rng.uniform(.02, .15))
        arr = sorted(rng.expovariate(1 / 18) % 60 for _ in range(19))
        sims3.append(run(arr, p, pools, rng, 600, visit_lambda=0, read_median=12,
                         mix={"follower": 16 / 19, "page": 2 / 19, "own": 1 / 19},
                         fixed_questions=3))
    out["spike"] = {"measured": {"p_quick_links": 1 / 55, "answer_p50": 0.1, "answer_p95": 10.3},
                    "model": summarise(sims3)}
    return out


def _two_step(first, p, pools, rng):
    arr = sorted(first + [t + 12 + rng.uniform(0, 6) for t in first])
    return run(arr, p, pools, rng, 600, visit_lambda=1e-9, read_median=12, mix={"data": 1.0})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--calibrate-only", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    pools = load_pools()
    print({k: len(v) for k, v in pools.items()}, "measured answers in the pools")
    started = time.time()
    result = {"pools": {k: {"n": len(v), "p50": statistics.median(v)} for k, v in pools.items()},
              "reps": args.reps, "calibration": calibrate(pools, args.reps, rng),
              "steady": [], "spike": []}
    print("calibration done", round(time.time() - started), "s")
    for name, c in result["calibration"].items():
        print(f"  {name}: measured {c['measured']}")
        print(f"    model quick links {c['model']['p_quick_links']}  answer p95 {c['model']['answer_p95']}")
    if args.calibrate_only:
        return 0
    for hw in HARDWARE:
        for policy in POLICIES:
            for rate in STEADY_RATES:
                runs = []
                for _ in range(args.reps):
                    p, b = draw_params(hw, policy, rng)
                    arr = steady(rate, 3600, rng)
                    runs.append(run(arr, p, pools, rng, 3600, b["visit_lambda"],
                                    b["read_median"], b["mix"]))
                s = summarise(runs)
                result["steady"].append({"hardware": hw, "policy": policy, "rate": rate, **s})
                print(f"{hw:4s} {policy:28s} {rate:4d}/h  written {s['p_written']['p50']:.0%} "
                      f"quick {s['p_quick_links']['p50']:.0%}  p95 {s['answer_p95']['p50']:.0f}s  "
                      f"quick after {s['quick_delay_mean']:.1f}s  P(quick>10%) {s['chance_quick_over_10pct']:.0%}")
            for size in SPIKE_SIZES:
                runs = []
                for _ in range(args.reps):
                    p, b = draw_params(hw, policy, rng)
                    mix = {"follower": 0.75, "page": 0.15, "own": 0.08, "data": 0.02}
                    runs.append(run(spike(size, rng), p, pools, rng, 3600, b["visit_lambda"],
                                    b["read_median"], mix))
                s = summarise(runs)
                result["spike"].append({"hardware": hw, "policy": policy, "readers": size, **s})
                print(f"{hw:4s} {policy:28s} spike {size:4d}  written {s['p_written']['p50']:.0%} "
                      f"quick {s['p_quick_links']['p50']:.0%}  p95 {s['answer_p95']['p50']:.0f}s")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"montecarlo_{datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\n{len(HARDWARE) * len(POLICIES) * (len(STEADY_RATES) + len(SPIKE_SIZES)) * args.reps:,} "
          f"simulated runs in {time.time() - started:.0f}s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
