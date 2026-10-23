"""
Build corpus records for Willow's YouTube videos.

    python ingest/youtube_ingest.py

Writes corpus/videos.jsonl by combining two free sources -- no API key, no
quota, no OAuth:

1. The channel RSS feed
   https://www.youtube.com/feeds/videos.xml?channel_id=<id>
   Gives title, publish date and a ~500-character description, but ONLY for
   the 15 most recent uploads. YouTube caps it there and no parameter widens
   it.

2. oEmbed, once per video id found embedded in an article
   https://www.youtube.com/oembed?url=<watch url>&format=json
   Gives title and author_name for any public video, at any age. This is what
   recovers the back catalogue: 340 articles carry an embed, so the corpus
   already knows ~410 video ids -- it just had no titles for them.

Why author_name matters
-----------------------
Not every video embedded in a Willow article is a Willow video. Some are WHO,
Ministry of Health, or partner footage. `author_name` separates them, so
Will-O can say "our film on this" rather than implying the newsroom made
something it merely embedded. Getting that wrong is a small attribution
failure, which is exactly the kind a newsroom cannot afford.

Known gap
---------
Videos that are on the channel, are older than the last 15 uploads, and are
not embedded in any article remain invisible. Closing that needs the YouTube
Data API (an API key and a quota) or scraping the uploads playlist. Worth doing
only if the newsroom confirms such videos exist -- the article embeds plus the
recent feed may already be the whole picture.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
from pathlib import Path

import requests

CHANNEL_ID = "UCOHa7G9shjPGH3w8BS6WKWA"
CHANNEL_URL = "https://www.youtube.com/@WillowHealthMedia"
CHANNEL_NAME = "Willow Health Media"

FEED = f"https://www.youtube.com/feeds/videos.xml?channel_id={CHANNEL_ID}"
OEMBED = "https://www.youtube.com/oembed"

ROOT = Path(__file__).resolve().parent.parent
ARTICLES = ROOT / "corpus" / "articles.jsonl"
OUT = ROOT / "corpus" / "videos.jsonl"

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "Will-O corpus ingest (Willow Health Media)"

# Politeness delay between oEmbed calls. These are unauthenticated requests to
# a public endpoint; hammering it would be rude and risks a block.
DELAY = 0.25


def _text(pattern: str, blob: str) -> str:
    match = re.search(pattern, blob, re.S)
    return html.unescape(match.group(1)).strip() if match else ""


def fetch_feed() -> dict[str, dict]:
    """The 15 most recent uploads, with descriptions."""
    response = SESSION.get(FEED, timeout=30)
    response.raise_for_status()
    videos = {}
    for entry in re.findall(r"<entry>(.*?)</entry>", response.text, re.S):
        video_id = _text(r"<yt:videoId>(.*?)</yt:videoId>", entry)
        if not video_id:
            continue
        videos[video_id] = {
            "id": video_id,
            "title": _text(r"<title>(.*?)</title>", entry),
            "description": _text(r"<media:description>(.*?)</media:description>", entry),
            "published": _text(r"<published>(.*?)</published>", entry)[:10] or None,
            "source": "channel_feed",
        }
    return videos


CHANNEL_VIDEOS = f"{CHANNEL_URL}/videos"
# YouTube serves a consent interstitial to cookieless European-looking
# requests; this cookie skips it. A browser User-Agent gets the full page
# rather than a stripped one with no video ids in it.
_PAGE_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                 "Accept-Language": "en-GB,en;q=0.9"}
_PAGE_COOKIES = {"CONSENT": "YES+1"}


def fetch_channel_page() -> list[str]:
    """The channel's ~30 most recent upload ids, newest first.

    The fallback for the RSS feed, which has returned 404 for every channel
    since at least 2026-10 -- and because a failed feed used to abort this
    whole script, NO new video reached Will-O: on 2026-10-14 four Willow
    uploads were missing, three of them embedded in no article, so nothing
    else could find them.
    """
    response = requests.get(CHANNEL_VIDEOS, headers=_PAGE_HEADERS,
                            cookies=_PAGE_COOKIES, timeout=30)
    response.raise_for_status()
    return list(dict.fromkeys(re.findall(r'"videoId":"([\w-]{11})"', response.text)))[:30]


def fetch_watch_details(video_id: str) -> dict:
    """Title, description and publish date from a video's own page -- what
    the feed used to give and oEmbed does not."""
    response = requests.get(f"https://www.youtube.com/watch?v={video_id}",
                            headers=_PAGE_HEADERS, cookies=_PAGE_COOKIES, timeout=30)
    response.raise_for_status()
    page = response.text

    def json_string(key: str) -> str:
        m = re.search(r'"' + key + r'":"((?:[^"\\]|\\.)*)"', page)
        if not m:
            return ""
        try:
            return json.loads('"' + m.group(1) + '"')
        except ValueError:
            return ""

    published = (_text(r'itemprop="datePublished" content="([^"]+)"', page)
                 or _text(r'"uploadDate":"([^"]+)"', page) or json_string("publishDate"))
    return {"title": json_string("title") or _text(r"<title>(.*?) - YouTube</title>", page),
            "description": json_string("shortDescription"),
            "published": published[:10] or None}


def fetch_oembed(video_id: str) -> dict | None:
    """Title and author for one video. Returns None if it is gone or private."""
    try:
        response = SESSION.get(
            OEMBED,
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=20,
        )
    except requests.RequestException:
        return None
    if response.status_code != 200:
        # 404 means deleted or private. Worth surfacing: a dead embed in a
        # published article is a broken link the newsroom would want to know
        # about.
        return None
    try:
        data = response.json()
    except ValueError:
        return None
    return {
        "title": data.get("title", ""),
        "author": data.get("author_name", ""),
        "thumbnail": data.get("thumbnail_url"),
    }


def article_video_ids() -> dict[str, list[dict]]:
    """video id -> the articles that embed it."""
    index: dict[str, list[dict]] = {}
    if not ARTICLES.exists():
        return index
    for line in ARTICLES.open(encoding="utf-8"):
        record = json.loads(line)
        for video in record.get("videos") or []:
            index.setdefault(video["id"], []).append({
                "title": record["title"],
                "url": record["url"],
                "published": (record.get("published") or "")[:10] or None,
                "beats": record.get("categories") or [],
                "video_led": bool(record.get("video_led")),
            })
    return index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-oembed", action="store_true",
                    help="feed only; skip the per-video title lookup")
    args = ap.parse_args()

    print("Fetching channel feed...")
    try:
        feed = fetch_feed()
        print(f"  {len(feed)} recent uploads (YouTube caps this feed at 15)")
    except requests.RequestException as exc:
        # Not fatal any more. See fetch_channel_page().
        feed = {}
        print(f"  feed unavailable ({exc}); using the channel page instead")

    # Recent uploads the feed did not give us, from the channel page. Details
    # already fetched on an earlier run are reused, so a video's page is
    # requested once, not on every update.
    known = {}
    if OUT.exists():
        for line in OUT.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("description") or r.get("published"):
                known[r["video_id"]] = r
    try:
        recent = fetch_channel_page()
        print(f"  {len(recent)} recent uploads on the channel page")
    except requests.RequestException as exc:
        recent = []
        print(f"  channel page unavailable ({exc})")
    for video_id in recent:
        if video_id in feed:
            continue
        if video_id in known:
            k = known[video_id]
            feed[video_id] = {"id": video_id, "title": k["title"],
                              "description": k.get("description", ""),
                              "published": k.get("published"), "source": "channel_page"}
            continue
        try:
            details = fetch_watch_details(video_id)
            time.sleep(DELAY)
        except requests.RequestException:
            continue
        feed[video_id] = {"id": video_id, "source": "channel_page", **details}
        print(f"  new upload: {details['title'][:70]} ({details['published']})")

    embedded = article_video_ids()
    print(f"  {len(embedded)} distinct videos embedded across articles")

    # Once seen, kept. The feed and the channel page only ever show the most
    # recent uploads, so a video embedded in no article used to vanish from
    # Will-O as soon as it aged off them -- four did, "What you need to know
    # about Ebola" among them, the moment the source changed (2026-10-14).
    # oEmbed below still drops one that has been deleted or made private.
    for video_id, k in known.items():
        if video_id not in feed and k.get("is_willow"):
            feed[video_id] = {"id": video_id, "title": k["title"],
                              "description": k.get("description", ""),
                              "published": k.get("published"),
                              "source": k.get("source", "earlier_run")}

    all_ids = sorted(set(feed) | set(embedded))
    print(f"  {len(all_ids)} distinct videos in total")

    records, missing, foreign = [], [], []
    for i, video_id in enumerate(all_ids, 1):
        base = feed.get(video_id, {})
        title = base.get("title", "")
        author = CHANNEL_NAME if video_id in feed else ""

        if not args.skip_oembed and (not title or not author):
            meta = fetch_oembed(video_id)
            time.sleep(DELAY)
            if meta is None:
                missing.append(video_id)
            else:
                title = title or meta["title"]
                author = author or meta["author"]
        if i % 50 == 0:
            print(f"  ...{i}/{len(all_ids)}")

        is_willow = author.strip().lower() == CHANNEL_NAME.lower()
        if author and not is_willow:
            foreign.append((video_id, author))

        articles = embedded.get(video_id, [])
        records.append({
            "id": f"video-{video_id}",
            "video_id": video_id,
            "type": "video",
            "title": title or f"YouTube video {video_id}",
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "description": base.get("description", ""),
            "published": base.get("published") or (articles[0]["published"] if articles else None),
            "author": author or "unknown",
            # False means the newsroom embedded someone else's video. Will-O
            # must not describe it as Willow's own work.
            "is_willow": is_willow,
            "in_feed": video_id in feed,
            "articles": articles,
            "beats": sorted({b for a in articles for b in a["beats"]}),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    willow = sum(r["is_willow"] for r in records)
    titled = sum(1 for r in records if not r["title"].startswith("YouTube video "))
    linked = sum(1 for r in records if r["articles"])

    print(f"\nWrote {len(records)} videos to {OUT}")
    print(f"  {willow} published by {CHANNEL_NAME}; {len(records) - willow} embedded from elsewhere")
    print(f"  {titled} have a real title; {linked} are linked to an article")
    if foreign:
        print(f"\n  Videos embedded from other channels ({len(foreign)}):")
        for video_id, author in foreign[:10]:
            print(f"    {video_id}  {author}")
    if missing:
        print(f"\n  {len(missing)} unavailable (deleted or private) -- these are "
              f"broken embeds in published articles:")
        for video_id in missing[:10]:
            for article in embedded.get(video_id, [])[:1]:
                print(f"    {video_id}  in: {article['title'][:58]}")


if __name__ == "__main__":
    main()
