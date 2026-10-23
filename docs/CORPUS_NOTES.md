# Corpus notes — willowhealthmedia.org

What the ingest found, and the traps that will bite anyone who re-runs it.
Figures from the 2026-09-11 full pull.

## Shape

| | |
|---|---|
| Posts | 847 |
| Pages | 31 (12 dropped as navigation) |
| Documents indexed | 866 |
| Words | 941,444 |
| Categories | 63 (37 real beats + 26 A–Z index terms) |
| Tags | 1,565 |

Top beats: Health Briefs (271), In-Depth (108), Women's Health (102),
Opinions (95), Children's Health (84), Fact Check & Explainers (81),
Willow Stories (56), Ebola Outbreak (44), Corporate Ward (40),
US Aid Freeze (38).

## Trap 1 — the A–Z categories are not beats

26 categories are named `A`, `B`, `C` … `Z`, all children of category **1489,
named "A-Z"**. They are an alphabetical site index, and some carry real weight:
`E` has 47 posts, `P` 38, `H` 27.

Left in, they wreck beat-based retrieval — "E" is not a subject. The ingest
routes any category whose parent is 1489 into a separate `index_terms` field
and keeps `categories` for real beats only.

If the site adds another index taxonomy under a different parent id, this
filter will silently stop working. Check the category list after any theme
change.

## Trap 2 — Elementor posts return an empty body over REST

Some posts are built with Elementor. For these, `content.rendered` from the
WordPress REST API returns only the Elementor wrapper `<div>` — about 1,500
characters of layout markup and no article text.

Three recovery routes were tested and all failed:

- **RSS feed** — the site's feed omits `content:encoded` entirely.
- **Rendered HTML** — the page ships a `Loading article details…` placeholder;
  the body is fetched client-side.
- **Post meta** — only BeyondWords/SpeechKit audio keys are exposed. Elementor's
  `_elementor_data` is not registered for REST.

So the text is genuinely not retrievable through any public endpoint.

## Trap 3 — but most of those posts have no body to recover anyway

Before building a headless-browser scraper for Trap 2, check what is actually
missing. Of the 46 short posts, **32 are Photo Essays**: a ~40-word standfirst
and a set of images. A rendered page for one of them has 46 images with
**zero captions and zero alt text**.

There is no hidden body. These articles are image-led by design.

Consequence for Will-O: for photo essays it can surface the piece and repeat
the standfirst, and that is all. It must not be asked to summarise them. The
ingest flags them as `content_type: "photo_essay"` so the answer layer can say
so honestly rather than appearing to know less than it should.

**Separately, this is an accessibility problem for the site itself.** 46 images
with no alt text are invisible to screen readers, and the Will-O spec lists
"text alternatives for the visualisations" as a reader service. Will-O cannot
provide alt text that was never written. Worth a pass on the photo essays
independently of this project.

## Trap 4 — 21 remaining thin documents

Non-photo-essay posts under 50 words. Mostly "In Numbers" infographics and
list pages that are image- or embed-led in the same way:

- `ebola-in-numbers-tracking-the-bundibugyo-outbreak` (23w)
- `in-numbers-hiv-in-kenya-and-the-1999-aids-epidemic` (0w)
- `registered-chemists-and-pharmacies` (8w)
- `athlete-injuries-breaking-down-the-impact` (0w)
- `from-bloat-to-blow-the-truth-about-gas` (0w)

Known gap, not yet chased. Run `python ingest/wp_ingest.py` and read the
"non-photo documents under 50 words" report to see the current list — if that
number grows after a new publishing push, something has changed on the site.

## Trap 5 — dashboards hide in subfolders

The ingest originally globbed `Dashboards/` and `Dashboards/Published/` only,
and silently missed three dashboards filed in project subfolders:

- `Mirna/fp2030_network_dashboard_dull-blue.html`
- `Published/SHA_Project/shif_dashboard/SHIF_Payments_Dashboard.html`
- `Site_Construction_Timeline/Site_Construction_Satellite_Timeline.html`

The SHIF one has a published Data Centre article ("SHIF billions"), so it
should always have been retrievable. Nothing reported the omission — the ingest
counted 32, printed a healthy summary, and looked correct.

Now recursive, skipping `images/`, `assets/`, `node_modules/` and dot-folders.
**If you file a dashboard in a new subfolder it is picked up automatically; it
still needs a line in `config/dashboard_map.yaml` before Will-O will cite it.**

## Not a trap — the mojibake is your console

Titles display as `Kenya�s` in a Windows terminal. The stored codepoint is
U+2019, the correct curly apostrophe. The file is clean UTF-8; `cmd.exe` is
not. Do not "fix" it.

## Dropped pages

Navigation furniture, excluded by slug so Will-O can never cite "Cancel" or
"My Bookmarks" as a source: `tags`, `categories`, `locations`, `events`,
`cancel`, `success`, `my-bookings`, `my-bookmarks`, `subscribe`, `articles`,
`test-page`, `customize-interests`.

## Re-running

```bash
python ingest/wp_ingest.py                            # full pull, ~2 min
python ingest/wp_ingest.py --since 2026-09-01T00:00:00  # incremental merge
```

The incremental path merges into the existing `corpus/articles.jsonl` by `id`,
so it will not drop documents that were not returned by the filtered query.
