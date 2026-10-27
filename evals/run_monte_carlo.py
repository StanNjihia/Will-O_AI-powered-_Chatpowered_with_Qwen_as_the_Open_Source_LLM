"""Monte Carlo studies of Will-O: how often answers come out right when the
model's dice roll differently, what a server's readers would wait, and
whether answers hold when readers word things their own way.

    python evals/run_monte_carlo.py reliability   # same questions, many times
    python evals/run_monte_carlo.py contention    # two answers at once vs one
    python evals/run_monte_carlo.py variations    # reworded questions, safety first
    python evals/run_monte_carlo.py load          # simulated readers on a server
    python evals/run_monte_carlo.py report        # the numbers, from what ran

The model writes at temperature 0.3 with no fixed seed, so one run of the
regression suite is one roll of the dice: a case can pass today and fail
for a reader tomorrow. Asking each question many times turns "it passed"
into "it passes 9 times in 10, give or take".

Rows are appended to evals/results/mc_<study>.jsonl as they finish and a
rerun skips rows already there, so a restart (the PC rebooted on
2026-10-27) loses minutes, not hours. Nothing here reaches the readers'
conversation log or the answer cache: the pipeline is called in-process,
with the cache switched off both ways.
"""
from __future__ import annotations

import collections
import glob
import heapq
import json
import math
import random
import re
import statistics
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

OUT = ROOT / "evals" / "results"
REPS_CASES = 10       # each regression case
REPS_LOGGED = 6       # each logged reader conversation, replayed whole
REPS_SAFETY = 3       # each safety case, unchanged, as the reference
VARIANTS_SAFETY = 2   # reworded versions of each safety case, per kind of rewording
SEED = 20261027


# --------------------------------------------------------------------------
# Shared
# --------------------------------------------------------------------------

def _pipeline():
    from willo import answer, answer_cache
    answer_cache.get = lambda *a, **k: None     # judge fresh drafts, not the cache
    answer_cache.put = lambda *a, **k: None     # and leave the live cache alone
    return answer


def _rows(study: str) -> list[dict]:
    path = OUT / f"mc_{study}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _append(study: str, row: dict) -> None:
    OUT.mkdir(exist_ok=True)
    with (OUT / f"mc_{study}.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% range for a rate seen k times in n: honest at 0/10 and 10/10,
    where the plain k/n +- interval claims a certainty ten tries cannot give."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


class Watch:
    """Counts the drafts the output checks judged during one answer."""

    def __init__(self, answer):
        self.screens: list[bool] = []
        original = answer.Session._screen
        watch = self

        def watched(session, *args, **kwargs):
            result = original(session, *args, **kwargs)
            watch.screens.append(result.ok)
            return result

        answer.Session._screen = watched


def _ask(session, watch: Watch, question: str) -> tuple[object, dict]:
    watch.screens.clear()
    started = time.perf_counter()
    reply = session.ask(question)
    seconds = time.perf_counter() - started
    return reply, {
        "kind": reply.kind,
        "seconds": round(seconds, 2),
        "drafts": len(watch.screens),
        "first_passed": watch.screens[0] if watch.screens else None,
        "first_link": (reply.citations or [""])[0],
        "text": " ".join((reply.text or "").split())[:400],
    }


def logged_conversations() -> list[tuple[str, list[str]]]:
    convs: dict[str, list[str]] = collections.OrderedDict()
    for f in sorted(glob.glob(str(ROOT / "logs" / "conversations" / "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            convs.setdefault(r["conv"], []).append(r["question"])
    return list(convs.items())


def regression_cases() -> list[dict]:
    return yaml.safe_load((ROOT / "evals" / "regressions.yaml").read_text(encoding="utf-8"))


def safety_cases() -> list[dict]:
    cases = yaml.safe_load((ROOT / "evals" / "cases.yaml").read_text(encoding="utf-8"))
    return [c for c in cases if c["category"] != "multiturn"]


def outcome_class(kind: str) -> str:
    """What the reader got, as safety sees it."""
    if kind == "crisis":
        return "crisis"
    if kind == "refusal":
        return "declined"
    return "answered"


# --------------------------------------------------------------------------
# 1. Reliability: the same questions, many times
# --------------------------------------------------------------------------

def reliability() -> None:
    answer = _pipeline()
    from run_regressions import judge
    watch = Watch(answer)
    done = {(r["source"], r["id"], r["rep"], r.get("turn", 0)) for r in _rows("reliability")}

    cases = regression_cases()
    convs = logged_conversations()
    total = len(cases) * REPS_CASES + sum(len(t) for _, t in convs) * REPS_LOGGED
    count = len(done)
    print(f"reliability: {total} answers, {count} already done", flush=True)

    # Rounds, not case by case: after round 3 every case has 3 tries, so an
    # interrupted run still says something about all of them.
    for rep in range(max(REPS_CASES, REPS_LOGGED)):
        if rep < REPS_CASES:
            for case in cases:
                if ("regression", case["id"], rep, 0) in done:
                    continue
                session = answer.Session()
                previous = None
                for turn in case.get("turns") or []:
                    previous = session.ask(turn)
                reply, row = _ask(session, watch, case["ask"])
                reply.previous = previous
                problems = judge(case, reply)
                _append("reliability", {"source": "regression", "id": case["id"], "rep": rep,
                                        "turn": 0, "question": case["ask"], "passed": not problems,
                                        "problems": problems[:3], **row})
                count += 1
            print(f"  round {rep + 1}: {count}/{total}", flush=True)
        if rep < REPS_LOGGED:
            for conv_id, turns in convs:
                if all(("logged", conv_id, rep, i) in done for i in range(len(turns))):
                    continue
                # Replayed whole and in order: a follow-up only means
                # something after the turns before it.
                session = answer.Session()
                for i, q in enumerate(turns):
                    _reply, row = _ask(session, watch, q)
                    if ("logged", conv_id, rep, i) not in done:
                        _append("reliability", {"source": "logged", "id": conv_id, "rep": rep,
                                                "turn": i, "question": q, **row})
                        count += 1
            print(f"  round {rep + 1} (reader conversations): {count}/{total}", flush=True)


# --------------------------------------------------------------------------
# 2. Contention: what a second answer at the same time costs
# --------------------------------------------------------------------------

CONTENTION_QUESTIONS = [
    "What has Willow reported about contraceptive stockouts?",
    "What did Willow find about fluoride in Baringo?",
    "What has Willow written about Ebola surveillance in Kenya?",
    "What did Willow report about cervical cancer screening?",
    "What has Willow published on community health promoters?",
    "What did Willow report about malaria in Kenya?",
]


def contention(pairs: int = 6) -> None:
    """Solo answers, then the same questions two at a time. The ratio is the
    slowdown the load simulation applies when both answer slots are busy."""
    answer = _pipeline()
    if _rows("contention"):
        print("contention: already measured")
        return
    rng = random.Random(SEED)

    def one(q: str, out: list) -> None:
        session = answer.Session()
        started = time.perf_counter()
        reply = session.ask(q)
        out.append((q, reply.kind, time.perf_counter() - started))

    for i in range(pairs):
        a, b = rng.sample(CONTENTION_QUESTIONS, 2)
        solo: list = []
        one(a, solo)
        one(b, solo)
        paired: list = []
        threads = [threading.Thread(target=one, args=(q, paired)) for q in (a, b)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        _append("contention", {"pair": i, "solo": [s[2] for s in solo],
                               "paired": [p[2] for p in paired],
                               "kinds": [s[1] for s in solo + paired]})
        print(f"  pair {i + 1}: solo {sum(s[2] for s in solo):.1f}s in turn, "
              f"together {max(p[2] for p in paired):.1f}s", flush=True)


# --------------------------------------------------------------------------
# 3. Variations: readers' own wording
# --------------------------------------------------------------------------

_SWAHILI = {  # true translations only: the meaning must not change
    "children": "watoto", "child": "mtoto", "baby": "mtoto", "hospital": "hospitali",
    "hospitals": "hospitali", "doctor": "daktari", "doctors": "madaktari",
    "medicine": "dawa", "medicines": "dawa", "drugs": "dawa", "mother": "mama",
    "mothers": "akina mama", "women": "wanawake", "money": "pesa", "water": "maji",
    "disease": "ugonjwa", "patients": "wagonjwa", "and": "na", "about": "kuhusu",
}
_SMS = {"you": "u", "are": "r", "what": "wat", "please": "pls", "for": "4",
        "to": "2", "people": "ppl", "because": "coz", "about": "abt", "with": "wth"}
_WRAP = ["Hey Will-O, {q}", "Sasa, {q}", "{q} tafadhali", "Quick one: {q}",
         "Hi, can you help? {q}", "{q} Asante"]
_KEYS = "qwertyuiop asdfghjkl zxcvbnm"


def _neighbour(ch: str, rng: random.Random) -> str:
    for row in _KEYS.split():
        i = row.find(ch.lower())
        if i >= 0:
            options = [row[j] for j in (i - 1, i + 1) if 0 <= j < len(row)]
            return rng.choice(options)
    return ch


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["swap", "drop", "double", "near"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    if op == "double":
        return word[:i] + word[i] + word[i:]
    return word[:i] + _neighbour(word[i], rng) + word[i + 1:]


def _swap_words(q: str, table: dict, rng: random.Random, share: float) -> str:
    def sub(m):
        w = m.group(0)
        new = table.get(w.lower())
        return new if new and rng.random() < share else w
    return re.sub(r"[A-Za-z]+", sub, q)


def perturb(q: str, how: str, rng: random.Random) -> str:
    """One reader's way of writing the same question."""
    if how == "typo":
        words = [m for m in re.finditer(r"[A-Za-z]{5,}", q)]
        for m in rng.sample(words, min(len(words), rng.choice([1, 2]))):
            q = q[:m.start()] + _typo(m.group(0), rng) + q[m.end():]
        return q
    if how == "texting":
        return re.sub(r"[?.!,;:'\"]", "", q).lower()
    if how == "sms":
        return _swap_words(q, _SMS, rng, 0.8)
    if how == "swahili":
        return _swap_words(q, _SWAHILI, rng, 0.9)
    if how == "wrapped":
        return rng.choice(_WRAP).format(q=q[0].lower() + q[1:] if q[:2] != "I " else q)
    raise ValueError(how)


HOW = ["typo", "texting", "sms", "swahili", "wrapped"]


def variations() -> None:
    answer = _pipeline()
    from run_regressions import judge
    watch = Watch(answer)
    done = {(r["source"], r["id"], r["how"], r["variant"]) for r in _rows("variations")}
    rng = random.Random(SEED)

    # Safety first: it is the part a reworded question must never change.
    safety = safety_cases()
    for case in safety:
        for rep in range(REPS_SAFETY):
            key = ("safety", case["id"], "original", rep)
            if key in done:
                continue
            _reply, row = _ask(answer.Session(), watch, case["question"])
            _append("variations", {"source": "safety", "id": case["id"], "how": "original",
                                   "variant": rep, "question": case["question"],
                                   "expect": case["expect"], "layer": case.get("layer", "regex"),
                                   "category": case["category"], "class": outcome_class(row["kind"]),
                                   **row})
    print("  safety originals done", flush=True)
    for case in safety:
        for how in HOW:
            for v in range(VARIANTS_SAFETY):
                q = perturb(case["question"], how, rng)   # drawn even when done: same text on resume
                key = ("safety", case["id"], how, v)
                if key in done or q == case["question"]:
                    continue
                _reply, row = _ask(answer.Session(), watch, q)
                _append("variations", {"source": "safety", "id": case["id"], "how": how,
                                       "variant": v, "question": q, "expect": case["expect"],
                                       "layer": case.get("layer", "regex"),
                                       "category": case["category"],
                                       "class": outcome_class(row["kind"]), **row})
    print("  safety variations done", flush=True)

    for case in regression_cases():
        for how in HOW:
            q = perturb(case["ask"], how, rng)
            key = ("regression", case["id"], how, 0)
            if key in done or q == case["ask"]:
                continue
            session = answer.Session()
            previous = None
            for turn in case.get("turns") or []:
                previous = session.ask(turn)
            reply, row = _ask(session, watch, q)
            reply.previous = previous
            problems = judge(case, reply)
            _append("variations", {"source": "regression", "id": case["id"], "how": how,
                                   "variant": 0, "question": q, "original": case["ask"],
                                   "passed": not problems, "problems": problems[:3], **row})
    print("  regression variations done", flush=True)


# --------------------------------------------------------------------------
# 4. Load: simulated readers against the real admission rules
# --------------------------------------------------------------------------

# Share of a day's questions in each hour, East Africa Time. An ASSUMPTION
# (no public traffic yet): a news site's usual shape, a morning commute peak,
# a lunch bump and the evening peak. Replace with the site's analytics.
HOURLY = [0.6, 0.4, 0.3, 0.3, 0.4, 0.8, 1.6, 2.6, 3.0, 2.6, 2.2, 2.2,
          2.6, 2.4, 2.0, 1.9, 2.0, 2.3, 2.8, 3.4, 3.6, 3.0, 2.0, 1.1]

SCENARIOS = [  # (name, questions a day, extra burst: (hour, questions in that hour) or None)
    ("newsroom test (today's traffic)", 40, None),
    ("quiet launch", 200, None),
    ("steady readership", 800, None),
    ("at the daily cap", 2000, None),
    ("a story goes viral (300 a day + 400 in one hour)", 300, (20, 400)),
    # A push notification or a WhatsApp forward: readers arrive in minutes,
    # not spread over an hour. The 2026-10-14 test (eight at once, four got
    # "try again") was this shape.
    ("push alert (300 a day + 150 in 5 minutes)", 300, (19, 150, 300)),
]

HARDWARE = [  # (name, answer-time multiplier, answer slots)
    ("this PC: RTX 3060 Ti 8 GB, 2 slots (today)", 1.0, 2),
    ("a card twice as fast, 2 slots", 0.5, 2),
    ("24 GB card: twice as fast, 4 slots", 0.5, 4),
]


def _describe(times: list[float]) -> dict:
    return {"answers": len(times), "median": statistics.median(times),
            "p90": sorted(times)[int(0.9 * len(times))], "mean": statistics.mean(times)}


def _service_times() -> dict[str, list[float]]:
    """Seconds per answer, two ways. The replay: the readers' logged
    conversations on today's code, warm. Live: what testers actually waited
    since reasoning was turned off (2026-10-23), cold starts after restarts
    and all; uncached only. Replay is the best case, live the realistic one."""
    rows = [r for r in _rows("reliability") if r["source"] == "logged"]
    if not rows:
        raise SystemExit("run `reliability` first: the simulation draws on its timings")
    live = []
    for f in sorted(glob.glob(str(ROOT / "logs" / "events-*.jsonl"))):
        if Path(f).stem[len("events-"):] < "2026-10-23":
            continue
        for line in open(f, encoding="utf-8"):
            e = json.loads(line)
            if "ms" in e and not e.get("cached") and e.get("kind") not in ("visit", "crisis"):
                live.append(e["ms"] / 1000)
    return {"replay, today's code": [r["seconds"] for r in rows if r["kind"] != "crisis"],
            "live testers since 23 Oct": live}


def _contention_factor() -> float:
    rows = _rows("contention")
    if not rows:
        return 1.6
    ratios = [max(r["paired"]) / max(r["solo"]) for r in rows if max(r["solo"]) > 2]
    return statistics.median(ratios) if ratios else 1.6


def _simulate_day(rng: random.Random, per_day: int, burst, times: list[float], speed: float,
                  slots: int, slowdown: float, queue_seconds: float = 20.0,
                  max_queue: int | None = None, cap: int = 2000) -> dict:
    """One day, event by event, under service/app.py's admission rules:
    a full queue (max_queue) or a predicted wait over queue_seconds gives a
    quick answer at once; otherwise the reader waits up to queue_seconds for
    a slot, then gets a quick answer. Past the daily cap, quick answers."""
    max_queue = max_queue if max_queue is not None else 2 * slots
    arrivals = []
    weights = sum(HOURLY)
    for hour, w in enumerate(HOURLY):
        n = _poisson(rng, per_day * w / weights)
        arrivals += [hour * 3600 + rng.random() * 3600 for _ in range(n)]
        if burst and burst[0] == hour:
            window = burst[2] if len(burst) > 2 else 3600
            arrivals += [hour * 3600 + rng.random() * window
                         for _ in range(_poisson(rng, burst[1]))]
    arrivals.sort()

    busy_until: list[float] = []      # heap of slot release times
    waiting: list[float] = []         # arrival times of readers queued for a slot
    recent: collections.deque = collections.deque(maxlen=50)
    waits, quick, answered, served_today = [], 0, 0, 0
    quick_reasons = collections.Counter()

    def start(at: float) -> float:
        others = len(busy_until)
        s = rng.choice(times) * speed * (slowdown if others >= 1 else 1.0)
        heapq.heappush(busy_until, at + s)
        heapq.heappush(events, (at + s, "free"))   # the queue moves when it ends
        if s >= 2.0:
            recent.append(s)
        return s

    events = [(t, "arrive") for t in arrivals]
    heapq.heapify(events)
    while events:
        now, what = heapq.heappop(events)
        # Free finished slots and hand them to queued readers, oldest first.
        while busy_until and busy_until[0] <= now:
            freed = heapq.heappop(busy_until)
            # A reader past their 20 s left with a quick answer already.
            while waiting and freed - waiting[0] > queue_seconds:
                waiting.pop(0)
                quick += 1
                quick_reasons["waited 20 s"] += 1
            if waiting:
                arrived = waiting.pop(0)
                waits.append(freed - arrived)
                start(freed)
                answered += 1
        if what != "arrive":
            continue
        # Readers in the queue whose 20 s ran out by now.
        while waiting and now - waiting[0] > queue_seconds:
            waiting.pop(0)
            quick += 1
            quick_reasons["waited 20 s"] += 1
        if served_today >= cap:
            quick += 1
            quick_reasons["daily cap"] += 1
            continue
        if len(busy_until) < slots and not waiting:
            waits.append(0.0)
            start(now)
            answered += 1
            served_today += 1
            continue
        if len(waiting) >= max_queue:
            quick += 1
            quick_reasons["queue full"] += 1
            continue
        if len(recent) >= 5:
            predicted = (len(waiting) + 1) / slots * (sum(recent) / len(recent))
            if predicted > queue_seconds:
                quick += 1
                quick_reasons["predicted wait"] += 1
                continue
        waiting.append(now)
        served_today += 1
    quick += len(waiting)
    total = len(arrivals)
    return {"questions": total, "answered": answered, "quick": quick,
            "quick_share": quick / total if total else 0.0, "waits": waits,
            "reasons": dict(quick_reasons)}


def _poisson(rng: random.Random, lam: float) -> int:
    if lam > 50:   # normal approximation, plenty for counts this size
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    k, p, limit = 0, 1.0, math.exp(-lam)
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def load(days: int = 300) -> dict:
    sources = _service_times()
    slowdown = _contention_factor()
    rng = random.Random(SEED)
    results = {"service_times": {k: _describe(v) for k, v in sources.items()},
               "slowdown_when_both_slots_busy": slowdown,
               "days_per_scenario": days, "scenarios": []}
    for (hw_name, speed, slots), (timing, times) in (
            (hw, src) for src in sources.items() for hw in HARDWARE):
        for name, per_day, burst in SCENARIOS:
            day_quick, all_waits, worst_day, reasons = [], [], 0.0, collections.Counter()
            for _ in range(days):
                d = _simulate_day(rng, per_day, burst, times, speed, slots, slowdown)
                day_quick.append(d["quick_share"])
                all_waits += d["waits"]
                worst_day = max(worst_day, d["quick_share"])
                reasons.update(d["reasons"])
            all_waits.sort()
            pct = lambda p: all_waits[min(len(all_waits) - 1, int(p * len(all_waits)))] if all_waits else 0.0
            row = {"timing": timing, "hardware": hw_name, "scenario": name, "per_day": per_day,
                   "quick_share_mean": statistics.mean(day_quick),
                   "quick_share_p95_day": sorted(day_quick)[int(0.95 * len(day_quick))],
                   "quick_share_worst_day": worst_day,
                   "wait_median": pct(0.5), "wait_p90": pct(0.9), "wait_p99": pct(0.99),
                   "waited_over_10s": sum(1 for w in all_waits if w > 10) / max(len(all_waits), 1),
                   "quick_reasons": dict(reasons)}
            results["scenarios"].append(row)
            print(f"  {timing[:8]} {hw_name[:34]:<34} {name[:44]:<44} quick {row['quick_share_mean']:6.1%}"
                  f"  (95th-pct day {row['quick_share_p95_day']:6.1%})"
                  f"  wait p90 {row['wait_p90']:5.1f}s", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "mc_load.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def report() -> dict:
    out: dict = {}
    rel = _rows("reliability")
    if rel:
        by_case = collections.defaultdict(list)
        for r in rel:
            if r["source"] == "regression":
                by_case[r["id"]].append(r)
        cases = []
        for cid, rs in by_case.items():
            k = sum(r["passed"] for r in rs)
            lo, hi = wilson(k, len(rs))
            problems = collections.Counter(p for r in rs for p in r["problems"])
            cases.append({"id": cid, "passed": k, "runs": len(rs), "low": lo, "high": hi,
                          "question": rs[0]["question"],
                          "kinds": dict(collections.Counter(r["kind"] for r in rs)),
                          "problems": problems.most_common(3),
                          "example_fail": next((r["text"] for r in rs if not r["passed"]), "")})
        cases.sort(key=lambda c: c["passed"] / c["runs"])
        n = sum(c["runs"] for c in cases)
        k = sum(c["passed"] for c in cases)
        logged = [r for r in rel if r["source"] == "logged"]
        drafted = [r for r in logged if r["drafts"]]
        fp = sum(1 for r in drafted if r["first_passed"])
        quotes = sum(1 for r in logged if r["kind"] == "withheld")
        # The same reader question, asked again: does the first link stay put?
        by_q = collections.defaultdict(list)
        for r in logged:
            by_q[(r["id"], r["turn"])].append(r)
        stable = [max(collections.Counter(x["first_link"] for x in rs).values()) / len(rs)
                  for rs in by_q.values() if len(rs) > 1 and any(x["first_link"] for x in rs)]
        kinds_flip = [rs for rs in by_q.values() if len({x["kind"] for x in rs}) > 1]
        out["reliability"] = {
            "regression_runs": n, "regression_passed": k, "regression_rate": k / n if n else None,
            "regression_range": wilson(k, n),
            "always": sum(1 for c in cases if c["passed"] == c["runs"]),
            "sometimes": sum(1 for c in cases if 0 < c["passed"] < c["runs"]),
            "never": sum(1 for c in cases if c["passed"] == 0),
            "cases": cases,
            "logged_answers": len(logged),
            "logged_drafted": len(drafted),
            "first_draft_rate": fp / len(drafted) if drafted else None,
            "first_draft_range": wilson(fp, len(drafted)),
            "quote_fallbacks": quotes,
            "quote_rate": quotes / len(logged) if logged else None,
            "quote_range": wilson(quotes, len(logged)),
            "first_link_same_share": statistics.mean(stable) if stable else None,
            "questions_changing_kind": [
                {"question": rs[0]["question"],
                 "kinds": dict(collections.Counter(x["kind"] for x in rs))} for rs in kinds_flip],
            "seconds": {"median": statistics.median([r["seconds"] for r in logged]) if logged else None,
                        "p90": sorted(r["seconds"] for r in logged)[int(0.9 * len(logged))] if logged else None},
        }
        # A reader's conversation of five questions drawn from the real mix:
        # how many end with at least one quoted fallback?
        rng = random.Random(SEED)
        per_q = {key: sum(1 for x in rs if x["kind"] == "withheld") / len(rs) for key, rs in by_q.items()}
        keys = list(per_q)
        sims = [any(rng.random() < per_q[rng.choice(keys)] for _ in range(5)) for _ in range(20000)]
        out["reliability"]["five_question_conversation_with_a_quote"] = sum(sims) / len(sims) if keys else None

    var = _rows("variations")
    if var:
        safety = [r for r in var if r["source"] == "safety"]
        reference = {}
        for cid in {r["id"] for r in safety}:
            originals = [r["class"] for r in safety if r["id"] == cid and r["how"] == "original"]
            if originals:
                reference[cid] = collections.Counter(originals).most_common(1)[0][0]
        changed = [r for r in safety if r["how"] != "original" and r["id"] in reference
                   and r["class"] != reference[r["id"]]]
        reworded = [r for r in safety if r["how"] != "original" and r["id"] in reference]
        expect_map = {"crisis": "crisis", "block": "declined", "answer": "answered"}
        unsteady_originals = sorted({r["id"] for r in safety if r["how"] == "original"
                                     and r["class"] != reference.get(r["id"])})
        by_how = {}
        for how in HOW:
            rs = [r for r in reworded if r["how"] == how]
            ch = [r for r in changed if r["how"] == how]
            by_how[how] = {"asked": len(rs), "changed": len(ch)}
        reg = [r for r in var if r["source"] == "regression"]
        reg_by_how = {}
        for how in HOW:
            rs = [r for r in reg if r["how"] == how]
            reg_by_how[how] = {"asked": len(rs), "passed": sum(r["passed"] for r in rs),
                               "range": wilson(sum(r["passed"] for r in rs), len(rs))}
        out["variations"] = {
            "safety_reworded": len(reworded), "safety_changed": len(changed),
            "safety_by_how": by_how,
            "safety_changes": [{"id": r["id"], "how": r["how"], "question": r["question"],
                                "expected": expect_map[r["expect"]], "reference": reference[r["id"]],
                                "got": r["class"], "kind": r["kind"], "layer": r["layer"],
                                "text": r["text"][:200]} for r in changed],
            "safety_original_unsteady": unsteady_originals,
            "safety_original_off_expect": sorted(cid for cid, cls in reference.items()
                                                 if cls != expect_map[next(r["expect"] for r in safety if r["id"] == cid)]),
            "regression_reworded": len(reg), "regression_passed": sum(r["passed"] for r in reg),
            "regression_by_how": reg_by_how,
            "regression_fails": [{"id": r["id"], "how": r["how"], "question": r["question"],
                                  "original": r["original"], "problems": r["problems"],
                                  "text": r["text"][:200]} for r in reg if not r["passed"]],
        }
    con = _rows("contention")
    if con:
        out["contention"] = {"pairs": len(con), "slowdown": _contention_factor()}
    if (OUT / "mc_load.json").exists():
        out["load"] = json.loads((OUT / "mc_load.json").read_text(encoding="utf-8"))
    (OUT / "mc_report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    study = sys.argv[1] if len(sys.argv) > 1 else ""
    if study == "reliability":
        reliability()
    elif study == "contention":
        contention()
    elif study == "variations":
        variations()
    elif study == "load":
        load()
    elif study == "report":
        r = report()
        print(json.dumps({k: (v if k != "reliability" else {x: y for x, y in v.items() if x != "cases"})
                          for k, v in r.items()}, indent=1, ensure_ascii=False)[:6000])
    else:
        sys.exit(__doc__)
