"""Watch one question go through Will-O, step by step. For debugging.

    from willo import trace
    steps = trace.run("How many CHP's are there in Kenya?")
    trace.show(steps)

Used by docs/walkthrough.ipynb. While the question runs, each step's
function is watched: what went in, what came out, and which step answered.
Nothing about the answer changes; the real code runs, so this cannot fall
out of date. When a step is renamed or moved, the watch list below is the
one place to update, and run() says which watched name it could not find.

The answer cache is skipped by default, so the question is answered fresh,
as a tester's first ask would be.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from willo import (answer, answer_cache, archive, classifier, crisis, definitions, fallback,
                   followup, llm, not_covered, recency, retrieve, smalltalk, summary, tools,
                   topics, typos)


@dataclass
class Step:
    order: int
    name: str
    owner: str
    went_in: str
    came_out: str
    seconds: float
    answered: bool = False


@dataclass
class Trace:
    question: str
    steps: list[Step] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    reply: object = None
    missing: list[str] = field(default_factory=list)


def _short(value, limit: int = 160) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _results(r) -> str:
    if r is None:
        return "None"
    hits = "; ".join(f"{i + 1}. {h.title[:60]}" for i, h in enumerate(r.hits[:5]))
    return (f"covered={r.covered} thin={getattr(r, 'subject_thin', None)} "
            f"corrected={r.corrected_terms or {}} | {hits or 'no hits'}")


def _reply(r) -> str:
    if r is None:
        return "None"
    if hasattr(r, "tool_call") and r.tool_call:
        return f"asked for tool {r.tool_call}"
    if hasattr(r, "text"):
        return _short(getattr(r, "text", "") or getattr(r, "error", ""), 220)
    return _short(r)


# What is watched: (module or class, function name, step name, owner file,
# how to show what came out). In pipeline order; see docs/PIPELINE.md.
_WATCH = [
    (typos, "fix_common", "Typos", "typos.py", _short),
    (crisis, "handle", "-1 Crisis", "crisis.py", lambda r: "no crisis" if r is None else "CRISIS REPLY"),
    (smalltalk, "handle", "0a Courtesy", "smalltalk.py", lambda r: "not small talk" if r is None else _short(r)),
    (archive, "answer", "0c Archive count", "archive.py",
     lambda r: "not a count question" if r is None else _short(r[0])),
    (recency, "wants_recent", "0d Recency", "recency.py", _short),
    (summary, "named_subject", "Summary: which piece", "summary.py", _short),
    (followup, "looks_like_followup", "0e Is it a follow-up?", "followup.py", _short),
    (followup, "resolve", "0e Follow-up rewritten", "followup.py", _short),
    (classifier, "classify", "0 Intent classifier", "classifier.py / intent_model.py",
     lambda v: f"{getattr(v.intent, 'value', v.intent)} (by {getattr(v, 'source', '?')}, "
               f"confidence {getattr(v, 'confidence', '?')})"),
    (answer, "screen_request", "0 Policy screen", "policy.py",
     lambda s: f"intent={s.intent.value} blocked={s.blocked} "
               f"redirect={'yes' if s.redirect else 'no'} rules={s.matched_rules}"),
    (retrieve, "search", "1 Search", "retrieve.py", _results),
    (definitions, "term_of", "Definition term", "definitions.py", _short),
    (topics, "is_bare_topic", "Bare topic?", "topics.py", _short),
    (topics, "browse", "Bare topic list", "topics.py", lambda r: "None" if r is None else _short(r.lead)),
    (not_covered, "unused_subject", "Not covered", "not_covered.py", _short),
    (summary, "answer", "Summary answer", "summary.py", lambda r: "None" if r is None else _short(r[0], 220)),
    (llm, "generate", "2 Model call", "llm.py", _reply),
    (tools, "execute", "2 Tool run by code", "tools.py",
     lambda r: "dropped by the checks on the call" if r is None else _short(r.text, 220)),
    (answer.Session, "_screen", "3 Checks on the draft", "output_checks.py / grounding.py / archive.py",
     lambda c: "PASSED" if c.ok else "HELD: " + "; ".join(c.violations)),
    (fallback, "withheld", "Fallback (draft withheld)", "fallback.py", lambda r: _short(r, 220)),
]


def _went_in(args, kwargs) -> str:
    shown = [a for a in args if not isinstance(a, answer.Session)]
    if shown and isinstance(shown[0], str):
        return _short(shown[0], 120)
    if "user" in kwargs:                      # llm.generate
        return (f"think={kwargs.get('think')} tools={'yes' if kwargs.get('tools') else 'no'} "
                f"| prompt ends: ...{_short(kwargs['user'][-160:], 160)}")
    if shown and hasattr(shown[0], "get"):    # a tool call
        return _short(shown[0], 120)
    return _short(shown[0], 120) if shown else ""


class _Logs(logging.Handler):
    def __init__(self, sink: list[str]):
        super().__init__(logging.INFO)
        self.sink = sink

    def emit(self, record):
        if record.name.startswith("willo"):
            self.sink.append(f"{record.name.split('.')[-1]}: {record.getMessage()}")


def run(question: str, earlier: list[str] | None = None, page_url: str | None = None,
        use_cache: bool = False) -> Trace:
    """Ask the question (after any earlier turns, in the same conversation)
    and return every watched step, in the order it ran."""
    out = Trace(question=question)
    session = answer.Session()
    for turn in earlier or []:
        session.ask(turn, page_url=page_url)

    saved, counter = [], [0]
    for owner_obj, attr, name, owner, show in _WATCH:
        original = getattr(owner_obj, attr, None)
        if original is None:
            out.missing.append(f"{getattr(owner_obj, '__name__', owner_obj)}.{attr}")
            continue

        def watched(*args, _orig=original, _name=name, _owner=owner, _show=show, **kwargs):
            started = time.perf_counter()
            result = _orig(*args, **kwargs)
            counter[0] += 1
            try:
                came_out = _show(result)
            except Exception as exc:          # a display problem must not break the run
                came_out = f"(could not display: {exc})"
            out.steps.append(Step(counter[0], _name, _owner, _went_in(args, kwargs), came_out,
                                  round(time.perf_counter() - started, 2)))
            return result

        saved.append((owner_obj, attr, original))
        setattr(owner_obj, attr, watched)

    cache_get = answer_cache.get
    if not use_cache:
        answer_cache.get = lambda *a, **k: None
    handler = _Logs(out.log)
    willo_log = logging.getLogger("willo")
    old_level = willo_log.level
    willo_log.addHandler(handler)
    willo_log.setLevel(logging.INFO)
    try:
        out.reply = session.ask(question, page_url=page_url)
    finally:
        for owner_obj, attr, original in saved:
            setattr(owner_obj, attr, original)
        answer_cache.get = cache_get
        willo_log.removeHandler(handler)
        willo_log.setLevel(old_level)
    _mark_answering_step(out)
    return out


def _mark_answering_step(t: Trace) -> None:
    """Flag the step whose output became the answer."""
    kind = getattr(t.reply, "kind", "")
    wanted = {"crisis": "-1 Crisis", "courtesy": "0a Courtesy", "refusal": "0 Policy screen",
              "withheld": "Fallback (draft withheld)", "not_covered": "Not covered"}.get(kind)
    for step in reversed(t.steps):
        if wanted and step.name == wanted:
            step.answered = True
            return
        if not wanted and step.name in ("Summary answer", "2 Tool run by code", "Bare topic list",
                                        "0c Archive count", "3 Checks on the draft") \
                and "None" not in step.came_out[:4] and "not a count" not in step.came_out \
                and "dropped" not in step.came_out:
            step.answered = True
            return


def show(t: Trace) -> None:
    """Print the trace for reading in the notebook."""
    print(f"QUESTION: {t.question}\n")
    if t.missing:
        print("Not watched (renamed or moved? update _WATCH in willo/trace.py):",
              ", ".join(t.missing), "\n")
    for s in t.steps:
        mark = "  <== ANSWERED HERE" if s.answered else ""
        print(f"{s.order:>2}. {s.name}  [{s.owner}]  {s.seconds}s{mark}")
        if s.went_in:
            print(f"      in : {s.went_in}")
        print(f"      out: {s.came_out}")
    if t.log:
        print("\nWHAT THE PIPELINE LOGGED (its own reasons):")
        for line in t.log:
            print("   ", _short(line, 240))
    r = t.reply
    print(f"\nANSWER  kind={getattr(r, 'kind', '?')}  "
          f"violations={getattr(r, 'violations', None) or 'none'}\n")
    print(getattr(r, "text", r))
    cites = getattr(r, "citations", None) or []
    if cites:
        titles = getattr(r, "citation_titles", {}) or {}
        print("\nLINKS:")
        for u in cites[:5]:
            print(f"  - {titles.get(u, '')[:70]}  {u}")


__all__ = ["Step", "Trace", "run", "show"]
