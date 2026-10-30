"""
Pull the Willow Health Media corpus from the WordPress REST API.

Writes corpus/articles.jsonl -- one JSON object per published post, with the
HTML stripped to clean text and the taxonomy resolved to names.

The whole retrieval layer downstream trusts this file, so everything Will-O
can ever say about a Willow article has to survive this script first. Anything
not captured here does not exist as far as the bot is concerned.

    python ingest/wp_ingest.py            # full pull
    python ingest/wp_ingest.py --since 2026-09-01T00:00:00   # incremental
"""

import argparse
import html
import itertools
import json
import re
import sys
import time
from pathlib import Path

import requests
from urllib.parse import unquote
from bs4 import BeautifulSoup

SITE = "https://willowhealthmedia.org"
API = f"{SITE}/wp-json/wp/v2"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "corpus" / "articles.jsonl"
PER_PAGE = 100


def api_json(response):
    """Parse a REST response that may have markup printed in front of it.

    WordPress returns Content-Type: application/json and HTTP 200, and a
    plugin then prints ahead of the payload. Measured on 2026-09-29:
    /wp/v2/posts came back with 296 bytes of Elementor <style> before the
    JSON array, and every update run died on "Expecting value: line 1
    column 1".

    The junk is a rendering side effect, not data. The JSON behind it is
    intact, so this finds where it starts and parses from there rather than
    failing the whole nightly update over a plugin's stray stylesheet.

    It is deliberately NOISY. A REST API that emits markup is broken and
    somebody should fix the site; silently working around it forever is how
    a warning becomes permanent. It is also deliberately narrow: it only
    skips to the first byte that begins valid JSON. A truncated, empty or
    genuinely non-JSON body still raises, because those mean the ingest
    really cannot proceed and must not write a half-corpus.
    """
    try:
        return response.json()
    except ValueError:
        pass

    text = response.text or ""

    # Skipping to the first "[" or "{" does NOT work here, and the reason is
    # worth keeping: the injected junk is CSS, which is made of braces, and
    # `[data-theme="dark"]` is a perfectly ordinary attribute selector. The
    # first bracket in the body belongs to the stylesheet, not the payload.
    #
    # So: step past the markup first (everything up to the last closing tag),
    # then try each plausible JSON start until one parses.
    candidates = []
    tail = text.rfind("</style>")
    if tail != -1:
        candidates.append(tail + len("</style>"))
    tail = text.rfind("-->")
    if tail != -1:
        candidates.append(tail + len("-->"))

    # A WordPress collection is a list of objects and an error is an object,
    # so real payloads start `[{"` or `{"`. Bounded so a large body cannot
    # turn this into a parsing marathon.
    for match in itertools.islice(re.finditer(r'[\[{]\s*[\[{"]', text), 40):
        candidates.append(match.start())

    seen = set()
    for start in candidates:
        if start in seen or start <= 0 or start >= len(text):
            continue
        seen.add(start)
        try:
            payload = json.loads(text[start:].strip())
        except ValueError:
            continue
        print("  WARNING: %d bytes of markup before the JSON from %s -- a "
              "plugin is printing into the REST API. Parsed anyway; the site "
              "needs fixing." % (start, response.url.split("?")[0]),
              file=sys.stderr)
        return payload

    raise ValueError(
        "response from %s is not JSON and no JSON could be found in it "
        "(%d bytes)" % (response.url.split("?")[0], len(text)))


TIMEOUT = 45

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "Will-O corpus ingest (Willow Health Media)"


def get(url, **params):
    """GET with a couple of retries -- the host is nginx behind a CDN and
    occasionally 502s on the bigger per_page=100 pulls."""
    for attempt in range(4):
        try:
            r = SESSION.get(url, params=params, timeout=TIMEOUT)
            if r.status_code == 200:
                return r
            if r.status_code in (400, 404):
                return r
        except requests.RequestException as exc:
            if attempt == 3:
                raise
            print(f"  retry {attempt + 1} after {exc.__class__.__name__}", file=sys.stderr)
        time.sleep(2 * (attempt + 1))
    return r


# Children of the "A-Z" category (id 1489) are a 26-term alphabetical index --
# categories literally named "E", "P", "H". They are site navigation furniture,
# not editorial beats, and they poison beat-based retrieval if left in.
AZ_INDEX_PARENT = 1489

# Pages that exist to hold UI, not reporting. Indexing them means Will-O can
# cite "Cancel" or "My Bookmarks" as a source, which is worse than useless.
NAV_PAGE_SLUGS = {
    "tags", "categories", "locations", "events", "cancel", "success",
    "my-bookings", "my-bookmarks", "subscribe", "articles", "test-page",
    "customize-interests",
    # The homepage. Found in use: Will-O cited https://willowhealthmedia.org/
    # as the source for an answer about peripheral neuropathy. It is 982 words
    # of teasers and standfirsts pulled from other articles, so it matches
    # topically and ranks -- while being a link that takes a reader to a
    # front page rather than to the reporting the answer came from. A
    # citation has to be a destination.
    "home",
    # Year archives: listing pages made of other articles' headlines, with
    # the same problem for the same reason.
    "2026jan-june", "2025jan-dec", "2024last-quarter",
    # Leftover scaffolding.
    "awards-test-page",
}


def fetch_taxonomy(kind):
    """categories / tags -> {id: {name, parent}}. Needed so 'has Willow
    covered TB?' can match on the newsroom's own beat labels, not just body
    text -- and so the A-Z index terms can be stripped back out."""
    out, page = {}, 1
    while True:
        r = get(f"{API}/{kind}", per_page=PER_PAGE, page=page)
        if r.status_code != 200:
            break
        batch = api_json(r)
        if not batch:
            break
        for term in batch:
            out[term["id"]] = {
                "name": html.unescape(term["name"]),
                "parent": term.get("parent", 0),
            }
        if len(batch) < PER_PAGE:
            break
        page += 1
    return out


def clean(raw_html):
    """WordPress block markup -> plain text, preserving paragraph breaks.

    Drops scripts, styles, figure captions of embedded ads, and the related-
    posts blocks some themes inject, which otherwise pollute chunks with the
    titles of unrelated articles and cause bad citations.
    """
    soup = BeautifulSoup(raw_html or "", "html.parser")
    for tag in soup(["script", "style", "noscript", "iframe", "form"]):
        tag.decompose()
    for tag in soup.select(".sharedaddy, .jp-relatedposts, .wp-block-embed__wrapper"):
        tag.decompose()

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "blockquote"]):
        block.append("\n\n")

    text = html.unescape(soup.get_text())
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def extract_links(raw_html):
    """Outbound links in the body. These are how Will-O answers 'where is the
    raw data' -- KHIS/KNBS/MoH PDF and XLSX links live in the article text."""
    soup = BeautifulSoup(raw_html or "", "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("http://", "https://")):
            links.append({"url": href, "text": " ".join(a.get_text().split())[:200]})
    seen, unique = set(), []
    for link in links:
        if link["url"] not in seen:
            seen.add(link["url"])
            unique.append(link)
    return unique


# Willow publishes on YouTube as well, and 41 articles already carry a video
# link. Pulling those out as a first-class field lets Will-O answer "is there a
# video about this?" and point readers at it -- without a YouTube API key,
# because the links are already in the article bodies we fetch.
_YOUTUBE = re.compile(
    r"https?://(?:www\.)?(?:youtube\.com/(?:watch\?v=|live/|embed/|shorts/)|youtu\.be/)"
    r"([A-Za-z0-9_-]{11})",
    re.I,
)

# Categories whose posts are video-led: the article is a companion to the
# video, not the other way round. Worth flagging so Will-O leads with the video.
VIDEO_LED_BEATS = {"Willow Podcasts", "Lifeline Dialogues"}


def extract_videos(raw_html, body):
    """YouTube references in an article, de-duplicated by video id.

    Reads both the rendered HTML (covers <iframe> embeds and <a> hrefs) and the
    plain text (covers bare URLs pasted into copy). The canonical watch URL is
    rebuilt from the id so that tracking parameters and ?t= timestamps do not
    produce three records for one video.
    """
    ids, videos = set(), []
    for source in (raw_html or "", body or ""):
        for match in _YOUTUBE.finditer(source):
            video_id = match.group(1)
            if video_id in ids:
                continue
            ids.add(video_id)
            videos.append({
                "id": video_id,
                "url": f"https://www.youtube.com/watch?v={video_id}",
                # Preserve the original, which may carry a ?t= start time the
                # newsroom chose deliberately when linking to a moment.
                "as_linked": match.group(0),
            })
    return videos


# A Data Centre dashboard embedded in a post. Willow hosts every dashboard at
# /data-centre/<file>.html and drops it into the article as an iframe, so the
# filename in that src is the SAME filename as the dashboard on disk.
#
# The path below /data-centre/ is kept whole, folders and apostrophes
# included. A bare filename missed 8 of 32 citable dashboards (2026-10-28):
# El Nino is /data-centre/El-Nino/El Nino.html, SHIF is
# /data-centre/shif_dashboard/..., and "Ebola's_History_and_Timeline.html"
# stopped at its apostrophe. The quote that opens the attribute is the one
# that ends it, so an apostrophe inside a double-quoted src is part of it.
_DASHBOARD_EMBED = re.compile(
    r"""(?:src|href)=(["'])(?:https?://(?:www\.)?willowhealthmedia\.org)?"""
    r"""/data-centre/((?:(?!\1)[^?#<>])+?\.html)""", re.IGNORECASE)


def extract_dashboards(raw_html):
    """Filenames of the Data Centre dashboards this post embeds or links.

    This is what lets a new dashboard reach Will-O without anyone editing
    config/dashboard_map.yaml: the published article itself says which
    dashboard it carries. Measured 2026-10-13 -- "Caring while exhausted"
    embeds /data-centre/Health_Worker_Wellbeing_WBI7_Dashboard.html, the exact
    file on disk, which the hand-maintained map had pointed at the wrong
    article and then cleared.
    """
    seen, out = set(), []
    for match in _DASHBOARD_EMBED.finditer(raw_html or ""):
        # Decoded twice over: HTML entities, then URL escapes. Several of the
        # older dashboards have spaces in their names ("5th May - Teenage..."),
        # which arrive as %20 and would otherwise never match the file.
        name = unquote(html.unescape(match.group(2)))
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


# A Shorthand story drawn into a post: the embed script
# (stories.willowhealthmedia.org/<story>/embed.js), an iframe, or a link to
# it. Kept as the story's own address.
_STORY_EMBED = re.compile(
    r"""https?://((?:stories\.willowhealthmedia\.org|[a-z0-9-]+\.shorthandstories\.com)"""
    r"""/[^/"'\s?#<>]+)/""", re.IGNORECASE)
STORY_CACHE = ROOT / "cache" / "stories"


def extract_stories(raw_html):
    """Addresses of the Shorthand stories this post draws in."""
    seen, out = set(), []
    for match in _STORY_EMBED.finditer(html.unescape(raw_html or "")):
        url = f"https://{match.group(1)}/"
        if url.lower() not in seen:
            seen.add(url.lower())
            out.append(url)
    return out


def _story_text(url):
    """The story's prose, read like a Data Centre page (dashboard_ingest's
    extract_story: markup and script, by the shape of prose). Cached, and
    asked for again only if the story changed."""
    from dashboard_ingest import extract_story, strip_payload

    name = re.sub(r"[^a-z0-9]+", "-", url.split("://", 1)[-1].lower()).strip("-")
    local = STORY_CACHE / f"{name}.html"
    meta_path = STORY_CACHE / f"{name}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    headers = {"If-Modified-Since": meta["last_modified"]} if local.exists() and meta.get("last_modified") else {}
    try:
        r = SESSION.get(url, headers=headers, timeout=TIMEOUT)
    except requests.RequestException as exc:
        print(f"  story {url}: {exc.__class__.__name__}", file=sys.stderr)
        r = None
    if r is not None and r.status_code == 200:
        STORY_CACHE.mkdir(parents=True, exist_ok=True)
        local.write_bytes(r.content)
        meta_path.write_text(json.dumps({"last_modified": r.headers.get("Last-Modified")}),
                             encoding="utf-8")
    elif r is not None and r.status_code != 304:
        print(f"  story {url}: HTTP {r.status_code}", file=sys.stderr)
    if not local.exists():
        return ""
    raw = local.read_text(encoding="utf-8", errors="replace")
    return "\n\n".join(extract_story(strip_payload(raw)))


def read_stories(records):
    """Add each embedded story's text to the post that carries it, so the
    essay is searched, quoted and cited as the Willow post readers open."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    read = 0
    for rec in records:
        if not rec.get("stories"):
            continue
        texts = [t for t in (_story_text(u) for u in rec["stories"]) if t]
        time.sleep(0.5)
        if not texts:
            continue
        rec["body"] = "\n\n".join([rec["body"], *texts]).strip()
        rec["word_count"] = len(rec["body"].split())
        read += 1
    return read


def harvest(post_type, categories, tags, since=None, since_field="modified_after"):
    page, records = 1, []
    while True:
        params = dict(per_page=PER_PAGE, page=page, status="publish", _embed="1")
        if since:
            params[since_field] = since
        r = get(f"{API}/{post_type}", **params)
        if r.status_code != 200:
            break
        batch = api_json(r)
        if not isinstance(batch, list) or not batch:
            break

        for post in batch:
            body_html = post.get("content", {}).get("rendered", "")
            body = clean(body_html)
            embedded = post.get("_embedded", {})
            authors = [a.get("name") for a in embedded.get("author", []) if a.get("name")]

            beats, index_terms = [], []
            for cid in post.get("categories", []):
                term = categories.get(cid)
                if not term:
                    continue
                if term["parent"] == AZ_INDEX_PARENT:
                    index_terms.append(term["name"])
                else:
                    beats.append(term["name"])

            # Photo essays: in WordPress, a standfirst and nothing else. The
            # essay itself -- text, photographs, captions -- is a Shorthand
            # story on stories.willowhealthmedia.org that a script draws into
            # the page, so it is in neither the post content nor the page's
            # markup. read_stories() below fetches it (2026-10-28: "Behind
            # locked doors" went from 62 words to 1,400).
            is_photo_essay = "Photo Essays" in beats
            media = embedded.get("wp:featuredmedia", [{}])
            image = media[0].get("source_url") if media and isinstance(media[0], dict) else None

            records.append({
                "id": f"{post_type}-{post['id']}",
                "wp_id": post["id"],
                "type": post_type,
                "title": html.unescape(clean(post.get("title", {}).get("rendered", ""))),
                "url": post.get("link"),
                "slug": post.get("slug"),
                "published": post.get("date"),
                "modified": post.get("modified"),
                "authors": authors,
                "categories": beats,
                "index_terms": index_terms,
                "tags": [tags[i]["name"] for i in post.get("tags", []) if i in tags],
                "content_type": "photo_essay" if is_photo_essay else post_type,
                "excerpt": clean(post.get("excerpt", {}).get("rendered", "")),
                "body": body,
                "word_count": len(body.split()),
                "links": extract_links(body_html),
                "videos": extract_videos(body_html, body),
                "dashboards": extract_dashboards(body_html),
                "stories": extract_stories(body_html),
                "video_led": bool(set(beats) & VIDEO_LED_BEATS),
                "image": image,
            })

        print(f"  {post_type} page {page}: {len(batch)} (total {len(records)})")
        if len(batch) < PER_PAGE:
            break
        page += 1
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="ISO date; only posts modified after it")
    ap.add_argument("--types", default="posts,pages", help="comma-separated WP post types")
    args = ap.parse_args()

    print("Resolving taxonomy...")
    categories = fetch_taxonomy("categories")
    tags = fetch_taxonomy("tags")
    print(f"  {len(categories)} categories, {len(tags)} tags")

    records = []
    for post_type in args.types.split(","):
        print(f"Harvesting {post_type}...")
        records.extend(harvest(post_type.strip(), categories, tags, args.since))
        if args.since:
            # And everything PUBLISHED since then. A scheduled story keeps
            # the date it was last edited: "When memory fades" was saved on
            # 11 October and went live on 29 October, so "modified since"
            # never returned it and Will-O missed it (2026-10-30).
            have = {r["id"] for r in records}
            records.extend(r for r in harvest(post_type.strip(), categories, tags,
                                              args.since, since_field="after")
                           if r["id"] not in have)

    dropped = [r for r in records if r["type"] == "pages" and r["slug"] in NAV_PAGE_SLUGS]
    records = [r for r in records if not (r["type"] == "pages" and r["slug"] in NAV_PAGE_SLUGS)]
    print(f"Dropped {len(dropped)} navigational pages")

    with_story = [r for r in records if r.get("stories")]
    if with_story:
        print(f"Reading {len(with_story)} embedded Shorthand stories...")
        print(f"  {read_stories(records)} read")

    # Incremental runs merge into whatever is already on disk, keyed by id.
    existing = {}
    if args.since and OUT.exists():
        with OUT.open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                existing[rec["id"]] = rec
    for rec in records:
        existing[rec["id"]] = rec
    final = list(existing.values()) if args.since else records

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for rec in final:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    words = sum(r["word_count"] for r in final)
    photo = [r for r in final if r.get("content_type") == "photo_essay"]
    # Photo essays are expected to be short; anything else that is short is a
    # genuine ingest failure and should be looked at before indexing.
    thin = [r for r in final
            if r["word_count"] < 50 and r.get("content_type") != "photo_essay"]

    print()
    print(f"Wrote {len(final)} documents ({words:,} words) to {OUT}")
    short = [r for r in photo if r["word_count"] < 100]
    print(f"  {len(photo)} photo essays, {len(photo) - len(short)} with their "
          f"Shorthand story read" + (f"; {len(short)} still standfirst only" if short else ""))
    if thin:
        print(f"  {len(thin)} non-photo documents under 50 words -- inspect these:")
        for r in thin[:12]:
            print(f"    {r['word_count']:>3}w  {r['url']}")


if __name__ == "__main__":
    main()
