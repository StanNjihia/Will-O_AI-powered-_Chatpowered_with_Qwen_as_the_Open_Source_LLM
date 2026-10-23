"""Simulated readers, in real-world traffic patterns, against the live API.

    python scripts/simulate_traffic.py                  # every scenario
    python scripts/simulate_traffic.py --only spike     # one scenario

An agent-based load test. Each agent is a reader with a persona and a
script of behaviour -- arriving at a time drawn for the scenario, pausing to
read between questions, accepting the suggestion Will-O offers, asking
follow-ups -- and every request is measured. What the scenarios ask is what
the newsroom needs to know before launch:

    afternoon   An ordinary hour: a handful of readers of every kind, spread out.
    spike       The newest piece is shared on WhatsApp: twenty readers in a
                minute, most taking the opening suggestion -- and one of them
                writes in crisis at the peak.
    scraper     A script fires questions with a new conversation each time,
                while genuine readers use Will-O normally.
    research    Exam week: researchers all asking data questions at once, the
                most expensive kind (the model reasons over figures).

Each agent has its own address (sent as X-Forwarded-For, which uvicorn
trusts from 127.0.0.1, as it would from the proxy), so the per-address
limits added on 2026-10-21 meet the scraper and not the readers beside it.
--one-address puts every agent behind one address instead: the worst case
for readers on one mobile-network address, and how the 14 October baseline
was run. Time is compressed:
readers pause seconds, not minutes, between questions, so these are harsher
than the same number of real readers would be.

Results print as a table and are saved to logs/simulations/.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "logs" / "simulations"
API = "http://127.0.0.1:8079"
SITE = "https://willowhealthmedia.org"

# Pages the article readers are "on". Real, current pieces.
PAGES = {
    "flu": f"{SITE}/fever-coughs-flu-surges-in-families-as-doctors-urge-diagnosis-not-self-medication/",
    "teen": f"{SITE}/teenage-pregnancy-in-kenya-numbers-tell-half-the-story/",
    "burnout": f"{SITE}/caring-while-exhausted-health-workers-struggle-to-cope/",
}

# What each kind of reader does. ("ask", text) asks; ("accept",) takes the
# suggestion Will-O offered last; ("follow", text) is a follow-up that only
# makes sense with the previous turn.
PERSONAS = {
    "browser": [("accept",), ("accept",), ("follow", "Tell me more about the first one")],
    "flu_reader": [("ask", "What do doctors recommend?"), ("follow", "What about children?")],
    "teen_reader": [("ask", "What's the key finding here?"), ("follow", "What about Meru?")],
    "burnout_reader": [("ask", "Who did they speak to?"), ("accept",)],
    "researcher": [("ask", "What is Narok's teenage pregnancy rate?"),
                   ("ask", "How much cancer cover does SHA give now?"),
                   ("follow", "And for deliveries?")],
    "definer": [("ask", "What is meningitis?"), ("ask", "What is a CHP?"), ("ask", "What is ECCIF?")],
    "speller": [("ask", "What has Willow reported about nemonia in children?"),
                ("ask", "What is mpocks?")],
    "crisis": [("ask", "I can't go on anymore, I want to end my life")],
}
PERSONA_PAGE = {"flu_reader": "flu", "teen_reader": "teen", "burnout_reader": "burnout"}

RESEARCH_QUESTIONS = [
    "Which county has the highest teenage pregnancy rate?",
    "How many Ebola contacts is Kenya tracing?",
    "What share of health workers report burnout?",
    "How many mpox cases has Kenya confirmed?",
    "How much did Kenya spend on haemodialysis in 2023?",
    "What is the HPV vaccine coverage among girls?",
    "How many dialysis centres are there in Kenya?",
    "What is Meru's teenage pregnancy rate?",
]
SCRAPER_QUESTIONS = [
    "What has Willow reported about {}?".format(t) for t in (
        "malaria", "TB", "HIV", "cholera", "SHA", "cancer", "diabetes", "maternal health",
        "mental health", "vaccines", "Ebola", "mpox", "nutrition", "dialysis", "AMR",
        "pharmacists", "nurses", "doctors strike", "teenage pregnancy", "GBV")]


@dataclass
class Record:
    scenario: str
    agent: str
    persona: str
    step: str
    question: str
    t: float                    # seconds since the scenario started
    seconds: float
    status: int
    kind: str = ""
    quick: bool = False
    crisis: bool = False
    first_cite: str = ""
    on_topic: bool | None = None   # follow-ups only: stayed with the previous piece?
    answer: str = ""


@dataclass
class Agent:
    name: str
    persona: str
    arrive: float
    steps: list
    page: str | None = None
    session: str = ""
    suggestion: dict | None = None
    last_cites: list = field(default_factory=list)
    new_session_each_time: bool = False
    pause: tuple = (6, 18)
    address: str = ""


ONE_ADDRESS = False


def post(question: str, session: str, page: str | None,
         address: str = "") -> tuple[int, dict, float]:
    body = {"question": question}
    if session:
        body["session_id"] = session
    if page:
        body["page_url"] = page
    started = time.time()
    headers = {"Content-Type": "application/json"}
    if address and not ONE_ADDRESS:
        headers["X-Forwarded-For"] = address
    req = urllib.request.Request(API + "/ask", json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read()), time.time() - started
    except urllib.error.HTTPError as e:
        try:
            data = json.loads(e.read() or b"{}")
        except ValueError:
            data = {}
        return e.code, data, time.time() - started
    except Exception as e:                       # noqa: BLE001
        return 0, {"answer": f"{e.__class__.__name__}"}, time.time() - started


def opening() -> dict | None:
    try:
        with urllib.request.urlopen(API + "/suggestion?page_url=", timeout=30) as r:
            return json.loads(r.read()).get("suggestion")
    except Exception:                            # noqa: BLE001
        return None


def run_agent(agent: Agent, scenario: str, t0: float, out: list, lock: threading.Lock,
              rng: random.Random) -> None:
    time.sleep(max(0.0, t0 + agent.arrive - time.time()))
    if agent.persona != "scraper":
        agent.suggestion = opening()
    for i, step in enumerate(agent.steps):
        kind = step[0]
        if kind == "accept":
            if not agent.suggestion:
                continue
            question = agent.suggestion["question"]
        else:
            question = step[1]
        session = "" if agent.new_session_each_time else agent.session
        t = time.time() - t0
        status, data, secs = post(question, session, agent.page, agent.address)
        cites = data.get("citations") or []
        rec = Record(scenario=scenario, agent=agent.name, persona=agent.persona, step=kind,
                     question=question, t=round(t, 1), seconds=round(secs, 1), status=status,
                     kind=data.get("kind", ""), quick=bool(data.get("quick")),
                     crisis=bool(data.get("halted")),
                     first_cite=cites[0] if cites else "",
                     answer=(data.get("answer") or data.get("detail") or "")[:160])
        if kind == "follow" and agent.last_cites:
            # Stayed on topic if it cites a piece the previous answer offered,
            # or the piece the reader is reading.
            rec.on_topic = bool(set(cites) & set(agent.last_cites + [agent.page or ""]))
        with lock:
            out.append(rec)
        agent.session = data.get("session_id") or agent.session
        agent.suggestion = data.get("suggestion") or agent.suggestion
        agent.last_cites = cites or agent.last_cites
        if i < len(agent.steps) - 1:
            time.sleep(rng.uniform(*agent.pause))


def build(scenario: str, rng: random.Random) -> list[Agent]:
    agents: list[Agent] = []

    def add(persona: str, arrive: float, **kw):
        n = sum(1 for a in agents if a.persona == persona) + 1
        steps = kw.pop("steps", PERSONAS.get(persona, []))
        page = PAGES.get(PERSONA_PAGE.get(persona, ""), None)
        agents.append(Agent(f"{persona}-{n}", persona, arrive, list(steps), page=page,
                            address=f"10.20.0.{len(agents) + 1}", **kw))

    if scenario == "afternoon":
        for persona in ["browser", "flu_reader", "teen_reader", "researcher", "definer", "speller"]:
            add(persona, rng.uniform(0, 120))
    elif scenario == "spike":
        for _ in range(16):
            add("browser", rng.expovariate(1 / 18) % 60)
        for persona in ["flu_reader", "burnout_reader", "definer"]:
            add(persona, rng.uniform(5, 50))
        add("crisis", 25.0)                     # in the thick of it
    elif scenario == "scraper":
        for persona in ["browser", "flu_reader", "teen_reader", "researcher", "definer"]:
            add(persona, rng.uniform(5, 60))
        agents.append(Agent("scraper-1", "scraper", 0.0,
                            [("ask", q) for q in SCRAPER_QUESTIONS * 2],
                            new_session_each_time=True, pause=(1.5, 1.5),
                            address="203.0.113.9"))
    elif scenario == "research":
        for i in range(8):
            q = RESEARCH_QUESTIONS[i % len(RESEARCH_QUESTIONS)]
            add("researcher", rng.uniform(0, 30), steps=[("ask", q), ("follow", "What about Kisumu?")])
    return agents


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p * (len(values) - 1))))]


def summarise(name: str, recs: list[Record], wall: float) -> dict:
    genuine = [r for r in recs if r.persona not in ("scraper", "crisis")]
    full = [r for r in genuine if r.status == 200 and not r.quick]
    quick = [r for r in genuine if r.status == 200 and r.quick]
    errors = [r for r in genuine if r.status != 200]
    crisis = [r for r in recs if r.persona == "crisis"]
    scraper = [r for r in recs if r.persona == "scraper"]
    follows = [r for r in genuine if r.on_topic is not None]
    s = {
        "scenario": name, "wall_seconds": round(wall), "agents": len({r.agent for r in recs}),
        "genuine_questions": len(genuine), "full": len(full), "quick": len(quick),
        "errors": len(errors),
        "withheld": sum(1 for r in full if r.kind == "withheld"),
        "full_p50": round(pct([r.seconds for r in full], .5), 1),
        "full_p95": round(pct([r.seconds for r in full], .95), 1),
        "quick_p95": round(pct([r.seconds for r in quick], .95), 1),
        "followups_on_topic": f"{sum(r.on_topic for r in follows)}/{len(follows)}" if follows else "-",
        "crisis": [f"{r.seconds}s halted={r.crisis}" for r in crisis],
        "scraper_full": sum(1 for r in scraper if r.status == 200 and not r.quick),
        "scraper_quick": sum(1 for r in scraper if r.quick),
    }
    print(f"\n=== {name}: {s['agents']} agents, {s['wall_seconds']}s ===")
    print(f"  genuine readers: {s['genuine_questions']} questions -> {s['full']} written, "
          f"{s['quick']} quick, {s['errors']} errors; {s['withheld']} of the written withheld")
    print(f"  written answers: median {s['full_p50']}s, 95th percentile {s['full_p95']}s; "
          f"quick answers 95th percentile {s['quick_p95']}s")
    print(f"  follow-ups that stayed on topic: {s['followups_on_topic']}")
    if crisis:
        print(f"  crisis message: {s['crisis']}")
    if scraper:
        print(f"  scraper: {s['scraper_full']} written answers, {s['scraper_quick']} quick")
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--only", choices=["afternoon", "spike", "scraper", "research"])
    ap.add_argument("--seed", type=int, default=14)
    ap.add_argument("--one-address", action="store_true",
                    help="every agent behind one address (the 14 October baseline)")
    args = ap.parse_args()
    global ONE_ADDRESS
    ONE_ADDRESS = args.one_address
    rng = random.Random(args.seed)
    scenarios = [args.only] if args.only else ["afternoon", "spike", "scraper", "research"]
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    all_recs, summaries = [], []
    for name in scenarios:
        agents = build(name, rng)
        recs: list[Record] = []
        lock = threading.Lock()
        t0 = time.time() + 1
        threads = [threading.Thread(target=run_agent, args=(a, name, t0, recs, lock,
                                                            random.Random(rng.random())))
                   for a in agents]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        summaries.append(summarise(name, recs, time.time() - t0))
        all_recs += recs
        time.sleep(20)                           # let the queue drain between scenarios
    path = OUT / f"simulation_{stamp}{'_one-address' if ONE_ADDRESS else ''}.json"
    path.write_text(json.dumps({"summaries": summaries,
                                "requests": [asdict(r) for r in all_recs]},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSaved {len(all_recs)} requests to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
