# Will-O widget

A floating launcher and chat panel, in one script tag with no dependencies.

```html
<script src="/willo/willo-widget.js" defer
        data-api="https://api.willowhealthmedia.org"
        data-video-idle="/willo/will-o-still.mp4"
        data-video-hover="/willo/will-o-speaking.mp4"></script>
```

## Behaviour

At rest the **still** loop plays silently in an 84px circle, with the label
*"Hello 👋, I'm Will-O, how can I help?"* **always visible beneath it**. On hover —
or keyboard focus, which gets the identical state — it cross-fades to the
**speaking** loop. Clicking opens the panel. Once an ordinary answer lands, the
panel avatar plays the **smiling** loop for one pass, then settles back.

### Where the launcher appears

**Will-O does not appear on articles it has no information about.** The index
is rebuilt overnight, so a piece published this morning is invisible to it
until tonight — and a bot sitting on that article telling readers "Willow
hasn't covered that" is worse than no bot, because it is demonstrably false to
someone looking at the page. It also poisons every other honest "not covered"
answer.

So on an article page the widget asks `GET /coverage?url=…` before rendering
anything:

| page | launcher |
|---|---|
| indexed article | shown |
| article newer than the index | **hidden** |
| homepage, category, about | shown — no "piece I'm reading" to be wrong about |
| API unreachable | **hidden** — `/ask` would fail too |

Only article pages are gated, on `og:type="article"`. The URL comes from
`og:url` rather than `location.href`, so tracking parameters and trailing
slashes do not cause a false miss.

Cost: one small request per article view. `data-hide-if-unindexed="false"`
turns the gate off and instead lets Will-O explain its own freshness — useful
if you would rather keep the launcher on high-traffic new articles.

### Why the label is never hidden

The usual pattern reveals a launcher label on hover. That assumes the reader
already knows a floating circle is a button — an assumption that fails for
anyone with limited literacy, or who has simply never used a chat widget. The
label is the only thing that says what this is, so it is not hidden behind an
interaction.

The cost is honest: on a 375px phone it occupies about 60% of the width and
sits over body copy for the whole visit. It is trimmed on small screens rather
than hidden, because the readers most likely to need the explanation are the
ones on those phones.

### Emoji

**One emoji exists: 👋**, used only as a greeting, only in the first message of
a conversation, and only immediately after the greeting word. Everything else
pictographic is stripped.

The rules are in `willo/prompts/system.md` but ENFORCED in `willo/emoji.py`,
which normalises every outgoing answer. That is deliberate: the model was told
to write "Hello 👋, I'm Will-O" and produced a trailing wave instead, which is
the ordinary failure mode of prompt instructions.

**Never** in a refusal, a crisis response, or anything touching death, serious
illness, bereavement or sexual violence. A cheerful mark beside bad news reads
as though the newsroom is not paying attention. Refusal copy in
`willo/policy.py` is deliberately emoji-free, and the opening wave is fixed
copy rather than model-generated — the greeting is the one message guaranteed
to be safe for it, since nobody has said anything yet.

### When Will-O smiles

Only after `generated` and `not_covered` answers. **Never** after `crisis`,
`refusal`, or `withheld`. Smiling at someone who has just said they want to die
would be grotesque; beaming while declining to discuss a source is merely
wrong. An honest "we haven't covered that" is a helpful answer and can carry a
smile. The list is `SMILE_AFTER` in the widget source.

## Tuning without editing code

| attribute | default | what it does |
|---|---|---|
| `data-api` | `http://127.0.0.1:8000` | backend base URL |
| `data-video-idle` | — | the at-rest loop |
| `data-video-hover` | — | the on-hover loop |
| `data-video-smile` | — | played in the panel after an ordinary answer |
| `data-hide-if-unindexed` | `true` | hide on articles the index does not hold |
| `data-video-zoom` | `1` | CSS crop; not needed, videos ship pre-cropped |
| `data-video-focus` | `50% 50%` | what a CSS crop would centre on |
| `data-label` | `Hello 👋, I'm Will-O, how can I help?` | always-visible launcher label |
| `data-greeting` | `Hello 👋, I'm Will-O, how can I be of help to you?` | first panel message |

**Why the crop exists.** The artwork is a wide illustrated scene — a child
reading under a willow — not a portrait. Dropped into an 84px circle untouched,
the whole composition is an unreadable smudge.

The crop now happens in the ENCODE, not in CSS (`scripts/compress_videos.py`),
so the shipped videos are 256x256 squares already centred on the character and
`data-video-zoom` defaults to `1`. Cropping at encode time also stops us
shipping pixels nobody sees. The knobs remain for anyone dropping in an
uncropped video of their own.

## Bandwidth

Willow's readers are largely on Kenyan mobile data, so:

- nothing loads until the page itself has finished loading
- the **speaking** video is fetched only on first hover, and **smiling** only
  when an answer lands — a reader who never opens the panel pays 53KB, and one
  who asks a question pays 131KB in total
- no video at all on 2G, or when the reader has asked for data-saver, or when
  they prefer reduced motion
- in every fallback case the circle shows a static mark, which is a complete
  launcher in its own right

## What the widget is not

It holds **no guardrails, no prompt, no API key**, and no knowledge of what
Will-O may or may not say. Anyone can call the API directly without ever
loading this file, so a check implemented here would be decoration. Everything
that matters runs behind the endpoint.

Citations are rendered from the URLs the **server** returned, never parsed out
of the answer text — the server has already verified each one came from
retrieved context.

## Accessibility

- the launcher is a real `<button>` with an `aria-label`; videos are
  `aria-hidden` decoration
- keyboard focus produces the same state as hover, including the label
- the message log is an `aria-live` region, so answers are announced
- `Esc` closes the panel and returns focus to the launcher
- `prefers-reduced-motion` disables the loops and every transition
- on touch devices, which have no hover, the label is always visible — it is
  the only cue that the circle is interactive

## Local demo

```bash
# terminal 1
uvicorn service.app:app --port 8079
# terminal 2
python -m http.server 8090 --directory widget
# then open http://localhost:8090/demo.html
```
