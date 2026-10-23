"""
The provider layer: the only module that knows which vendor serves the model.

Will-O was built against the Anthropic API and then moved to a local Qwen3-8B
served by Ollama. Both are still supported, selected by WILLO_PROVIDER, because
the choice is an operational one rather than an architectural one -- the
guardrails above and below this layer do not know or care which model wrote the
text they screen.

Two call shapes exist, and only two, because the system only ever asks a model
for two things:

    generate()       prose, from retrieved passages       (willo/answer.py)
    classify_json()  one label, against a JSON schema     (willo/classifier.py)

Every function here returns a Reply and NEVER raises. A provider outage must
surface as a degraded answer chosen by code upstream, not as a traceback out of
a reader-facing request.

    WILLO_PROVIDER=ollama|anthropic   default: ollama
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

log = logging.getLogger(__name__)

DEFAULT_PROVIDER = "ollama"

# Q4_K_M rather than Q8_0, and the reason is measured, not preferred. On the
# 8 GB RTX 3060 Ti this was built against, Q8_0 (8.7 GB of weights) does not
# fit: Ollama splits it 59% CPU / 41% GPU and generates at 7.3 tok/s, which is
# ~13 seconds of generation for one 70-word answer. Q4_K_M is 5.4 GB, sits
# 100% on the GPU, and runs at 62-73 tok/s -- the same answer in under two
# seconds. On a card with 12 GB or more, Q8_0 is the better model and this
# default is worth revisiting.
OLLAMA_MODEL = os.environ.get("WILLO_OLLAMA_MODEL", "hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M")

# The classifier emits a single enum label. It does not need a second model,
# and a second model would mean a second set of weights competing for the same
# 8 GB -- Ollama would evict one to load the other on every alternating call.
OLLAMA_CLASSIFIER_MODEL = os.environ.get("WILLO_OLLAMA_CLASSIFIER_MODEL", OLLAMA_MODEL)

OLLAMA_HOST = os.environ.get("WILLO_OLLAMA_HOST", "http://localhost:11434").rstrip("/")

# Must hold the system prompt (~2,400 tokens) plus five retrieved passages plus
# the question plus the answer. 8192 leaves real headroom; the KV cache for it
# still fits alongside 5.4 GB of weights on an 8 GB card. Raising this past
# what VRAM allows is silently expensive -- Ollama starts offloading layers to
# CPU and the speed advantage measured above disappears.
OLLAMA_NUM_CTX = int(os.environ.get("WILLO_OLLAMA_NUM_CTX", "8192"))

# Keep the weights resident between questions. A cold load costs ~13 seconds of
# the 15.7s first-call latency measured on this machine; a warm model answers
# in ~2.7s. For a reader-facing widget that difference is the whole experience.
OLLAMA_KEEP_ALIVE = os.environ.get("WILLO_OLLAMA_KEEP_ALIVE", "30m")

# Generous: it covers a cold model load on a slow disk. This is an upper bound
# on how long a reader can be left waiting, not an expected duration.
OLLAMA_TIMEOUT = int(os.environ.get("WILLO_OLLAMA_TIMEOUT", "120"))

# Grounded summarisation against supplied passages. The model is not being
# asked to be interesting, it is being asked not to drift from the source, so
# this sits below Qwen3's recommended 0.7 for non-thinking mode.
TEMPERATURE = float(os.environ.get("WILLO_TEMPERATURE", "0.3"))

# Qwen3 is a hybrid-reasoning model: left alone it reasons before answering.
# Suppressing that correctly is fiddly, and the two call shapes need OPPOSITE
# settings. All four combinations were measured against this exact GGUF:
#
#   think key   /no_think   format?   result
#   ---------   ---------   -------   ------------------------------------------
#   absent      no          no        clean content, reasoning split into the
#                                     separate `thinking` field. Safe but slow.
#   false       no          no        DANGEROUS. Ollama stops PARSING the
#                                     reasoning but the model still reasons, so
#                                     raw chain-of-thought lands in `content`
#                                     with no tags to strip.
#   absent      yes         no        clean, fast, no reasoning. <-- prose path
#   absent      -           yes       `content` empty: thinking consumes the
#                                     whole num_predict budget and the JSON is
#                                     never emitted.
#   false       -           yes       clean constrained JSON. <-- schema path
#
# So: the grammar constraint is only applied when Ollama is NOT parsing
# thinking, which makes `think: false` mandatory for classify_json() and
# forbidden for generate(). `/no_think` is appended in both cases; it is what
# actually stops the model reasoning, rather than merely hiding it.
NO_THINK = "/no_think"

# Reasoning ON for answers. Measured 2026-10-09 on the SHA registration table
# (47 counties): with /no_think, Qwen3-8B got 0 of 4 arithmetic questions
# right -- it returned Nairobi's figure as the national total, a factor of
# ten out -- and every wrong answer was built from real numbers in the table,
# so nothing downstream could catch it. With reasoning ON it got 4 of 4,
# including the exact 16,610,410 total. Willow's reporting is dense with
# figures that have to be compared and broken down, and that is the work
# reasoning is for.
#
# The cost is time and tokens. Reasoning runs in Ollama's separate
# `thinking` field (row one of the table above), so the answer stays clean,
# but it spends num_predict before a word of the answer is written. Measured:
# 350-1,300 words of reasoning, 17-81 s on hard arithmetic. A budget sized
# for the answer alone starves it and returns nothing, so reasoning calls get
# this much headroom on top of whatever the caller asked for.
THINK_BUDGET = int(os.environ.get("WILLO_THINK_BUDGET", "4096"))

# And a longer leash. 81 s was measured on a 47-row sum; the default 120 s
# timeout would cut a slower question off mid-thought.
THINK_TIMEOUT = int(os.environ.get("WILLO_THINK_TIMEOUT", "300"))

# Defence in depth for the prose path. If a future model or template change
# puts tags back in `content`, a reasoning block reaching output_checks would
# be screened as if it were the answer -- blowing MAX_ANSWER_WORDS and leaking
# the model's deliberation to a reader.
_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_ORPHAN_THINK = re.compile(r"^\s*</?think>\s*", re.IGNORECASE)


@dataclass
class Reply:
    """One model call's result. `error` is None on success, a string otherwise.

    text and error are mutually exclusive by construction: callers branch on
    error and never need to check whether text is also populated.
    """

    text: str = ""
    usage: dict | None = None
    error: str | None = None
    # {"name", "arguments"} when the model asked for a tool instead of
    # answering (willo/tools.py). text is then empty, and that is not an error.
    tool_call: dict | None = None


def provider() -> str:
    return os.environ.get("WILLO_PROVIDER", DEFAULT_PROVIDER).strip().lower()


def describe() -> str:
    """One-line provider summary, for /health and logs. Never includes a key."""
    if provider() == "ollama":
        return f"ollama {OLLAMA_MODEL} @ {OLLAMA_HOST}"
    return f"anthropic {_ANTHROPIC_MODEL}"


def strip_thinking(text: str) -> str:
    """Remove Qwen-style reasoning blocks. Safe on text that has none."""
    return _ORPHAN_THINK.sub("", _THINK_BLOCK.sub("", text)).strip()


# -----------------------------------------------------------------------------
# Public call shapes
# -----------------------------------------------------------------------------


# Set for one request when the server is shedding load (service/load.py):
# every call below returns an error at once instead of joining the GPU queue.
# Every caller already treats an unreachable model as "use the code path" --
# a fixed label, a deterministic spelling fix, a links-only answer -- so this
# is the same graceful degradation as an outage, chosen deliberately.
model_off: contextvars.ContextVar[bool] = contextvars.ContextVar("model_off", default=False)


def generate(system: str, user: str, max_tokens: int, think: bool = False,
             tools: list[dict] | None = None) -> Reply:
    """Prose from retrieved passages.

    `think=True` for answers, where the model has figures to compare and
    reasoning measurably fixes the arithmetic. Left False for short drafted
    lines -- a seven-word suggestion label, a courtesy reply -- where there is
    nothing to reason about and a minute of thinking would only be latency.

    `tools`: tool definitions the model may call instead of answering, in
    the same call (willo/tools.py). Ollama only; ignored elsewhere.
    """
    if model_off.get():
        return Reply(error="model held back: shedding load")
    if provider() == "ollama":
        return _ollama_chat(OLLAMA_MODEL, system, user, max_tokens, schema=None,
                            think=think, tools=tools)
    return _anthropic_generate(system, user, max_tokens)


def classify_json(system: str, user: str, schema: dict, max_tokens: int) -> Reply:
    """One label, constrained to `schema`.

    The schema is enforced by the provider (Ollama's `format`, Anthropic's
    json_schema output_config), but the caller validates the label against the
    Intent enum anyway. Provider-side constraint is a convenience; it is not a
    security property and is not treated as one.
    """
    if model_off.get():
        return Reply(error="model held back: shedding load")
    if provider() == "ollama":
        return _ollama_chat(OLLAMA_CLASSIFIER_MODEL, system, user, max_tokens,
                            schema=schema)
    return _anthropic_classify(system, user, schema, max_tokens)


def is_available() -> bool:
    """Whether a call can currently be attempted.

    For Ollama this is a live check against the server rather than an env-var
    guess: a local model that is not running is the normal failure, and it is
    cheap to ask.
    """
    if provider() == "ollama":
        try:
            with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=3) as r:
                tags = json.loads(r.read())
        except Exception:  # noqa: BLE001 -- an unreachable server is the answer
            return False
        names = {m.get("name", "") for m in tags.get("models", [])}
        # Ollama reports some models with an implicit ":latest" suffix.
        return OLLAMA_MODEL in names or f"{OLLAMA_MODEL}:latest" in names
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY")
                or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


# -----------------------------------------------------------------------------
# Ollama
# -----------------------------------------------------------------------------


def _ollama_chat(model: str, system: str, user: str, max_tokens: int,
                 schema: dict | None, think: bool = False,
                 tools: list[dict] | None = None) -> Reply:
    # Reasoning is only ever allowed on the prose path. The schema path needs
    # think:false for the grammar to apply at all (table above), so a caller
    # asking for both gets the schema behaviour.
    think = think and schema is None
    if think:
        max_tokens = max_tokens + THINK_BUDGET
    body = {
        "model": model,
        "messages": [
            # /no_think is what stops the model reasoning, rather than merely
            # hiding it. Omitted when reasoning is wanted. The `think` key
            # stays absent either way on this path: that is the combination
            # that splits reasoning into its own field instead of leaking it
            # into the answer.
            {"role": "system",
             "content": system.rstrip() if think
             else f"{system.rstrip()}\n\n{NO_THINK}"},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": max_tokens,
            "temperature": TEMPERATURE,
        },
    }
    if tools and schema is None:
        body["tools"] = tools
    if schema is not None:
        body["format"] = schema
        # Mandatory here, and only here: Ollama applies the grammar constraint
        # only when it is not parsing thinking. Without this the model reasons
        # until num_predict runs out and returns empty content. See the table
        # at the top of this module.
        body["think"] = False
        # A label needs no variation, and sampling one is how an enum gets
        # missed by a model that knows the right answer.
        body["options"]["temperature"] = 0.0

    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(
                req, timeout=THINK_TIMEOUT if think else OLLAMA_TIMEOUT) as resp:
            payload = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = json.loads(exc.read()).get("error", "")
        except Exception:  # noqa: BLE001 -- the error body is best-effort
            pass
        if exc.code == 404:
            return Reply(error=f"model not pulled: {model} ({detail})")
        return Reply(error=f"ollama error {exc.code}: {detail or exc.reason}")
    except urllib.error.URLError as exc:
        return Reply(error=f"connection error: ollama unreachable at "
                           f"{OLLAMA_HOST} ({exc.reason})")
    except TimeoutError:
        return Reply(error=f"timed out after {OLLAMA_TIMEOUT}s")
    except Exception as exc:  # noqa: BLE001 -- never take the service down
        return Reply(error=f"unexpected: {exc.__class__.__name__}: {exc}")

    message = payload.get("message", {})
    text = strip_thinking(message.get("content", ""))

    calls = message.get("tool_calls") or []
    if calls:
        fn = (calls[0] or {}).get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        return Reply(text=text, tool_call={"name": fn.get("name", ""), "arguments": args},
                     usage={"input": payload.get("prompt_eval_count", 0),
                            "output": payload.get("eval_count", 0),
                            "cache_read": 0, "cache_write": 0})

    # A truncated answer is not a shorter answer, it is a sentence that stops
    # mid-word. num_predict is sized above the length check, so hitting it
    # means the model ignored the brief rather than that the cap is too tight.
    if payload.get("done_reason") == "length":
        log.warning("ollama hit num_predict=%d; answer truncated", max_tokens)

    if not text:
        # Distinguish the two ways this happens, because they need different
        # fixes: the model reasoned instead of answering (raise num_predict or
        # check that /no_think is reaching it), or it genuinely said nothing.
        if message.get("thinking"):
            return Reply(error="model reasoned but produced no answer "
                               f"(num_predict={max_tokens})")
        return Reply(error="empty response from model")

    return Reply(text=text, usage={
        "input": payload.get("prompt_eval_count", 0),
        "output": payload.get("eval_count", 0),
        # No prompt caching locally. Ollama does reuse the KV cache for a
        # shared prefix across requests, which is the same win, but it reports
        # no counter for it -- so these stay zero rather than guess.
        "cache_read": 0,
        "cache_write": 0,
    })


# -----------------------------------------------------------------------------
# Anthropic
# -----------------------------------------------------------------------------

_ANTHROPIC_MODEL = os.environ.get("WILLO_ANTHROPIC_MODEL", "claude-sonnet-5")
_ANTHROPIC_CLASSIFIER = os.environ.get("WILLO_ANTHROPIC_CLASSIFIER",
                                       "claude-haiku-4-5")
# Grounded summarisation under fixed rules, not open-ended reasoning. Thinking
# stays ON (adaptive) rather than disabled -- it costs little at this effort
# and avoids the failure modes that come with turning thinking off.
_EFFORT = "low"
_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic

        # Zero-arg: resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an
        # `ant auth login` profile, in that order.
        _client = anthropic.Anthropic()
    return _client


def _anthropic_call(**kwargs):
    """Shared error mapping for both Anthropic call shapes."""
    try:
        import anthropic
    except ImportError:
        return None, "anthropic SDK not installed"
    try:
        return _get_client().messages.create(**kwargs), None
    except anthropic.AuthenticationError:
        return None, "authentication failed -- no valid API key"
    except anthropic.RateLimitError:
        return None, "rate limited"
    except anthropic.APIConnectionError as exc:
        return None, f"connection error: {exc}"
    except anthropic.APIStatusError as exc:
        return None, f"api error {exc.status_code}: {exc.message}"
    except Exception as exc:  # noqa: BLE001 -- never take the service down
        return None, f"unexpected: {exc.__class__.__name__}: {exc}"


def _usage_of(response) -> dict:
    return {
        "input": response.usage.input_tokens,
        "output": response.usage.output_tokens,
        "cache_read": getattr(response.usage, "cache_read_input_tokens", 0),
        "cache_write": getattr(response.usage, "cache_creation_input_tokens", 0),
    }


def _anthropic_generate(system: str, user: str, max_tokens: int) -> Reply:
    response, error = _anthropic_call(
        model=_ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        # Identical on every request, so this is the cacheable prefix. Verify
        # via usage.cache_read_input_tokens -- a short prefix may fall under
        # the minimum cacheable length, making this a no-op not an error.
        system=[{"type": "text", "text": system,
                 "cache_control": {"type": "ephemeral"}}],
        thinking={"type": "adaptive"},
        output_config={"effort": _EFFORT},
        messages=[{"role": "user", "content": user}],
    )
    if error:
        return Reply(error=error)

    # stop_details is populated only on a refusal; guard before reading it.
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None)
        return Reply(error=f"model declined the request ({category})")

    text = "".join(b.text for b in response.content if b.type == "text")
    return Reply(text=text, usage=_usage_of(response))


def _anthropic_classify(system: str, user: str, schema: dict,
                        max_tokens: int) -> Reply:
    response, error = _anthropic_call(
        model=_ANTHROPIC_CLASSIFIER,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    if error:
        return Reply(error=error)
    try:
        text = next(b.text for b in response.content if b.type == "text")
    except StopIteration:
        return Reply(error="no text block in classifier response")
    return Reply(text=text, usage=_usage_of(response))


__all__ = ["Reply", "classify_json", "describe", "generate", "is_available",
           "provider", "strip_thinking"]
