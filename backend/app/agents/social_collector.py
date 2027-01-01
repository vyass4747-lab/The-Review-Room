import re
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/122 Safari/537.36"
)


def _safe_text(value):
    return " ".join(str(value or "").split()).strip()


def _meta(soup, *names):
    for name in names:
        tag = soup.find("meta", attrs={"property": name}) or soup.find(
            "meta", attrs={"name": name}
        )
        if tag and tag.get("content"):
            return _safe_text(tag["content"])
    return ""


def extract_public_social_content(post):
    url = str(post.get("post_url") or "").strip()
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    result = dict(post)
    result["thumbnail_url"] = None
    result["collection_status"] = "content_inaccessible"
    result["collection_error"] = None
    result["comments"] = []
    result["comment_count"] = 0
    result["comment_limitations"] = []

    try:
        if "youtube.com" in host or host == "youtu.be":
            video_id = ""
            if host == "youtu.be":
                video_id = parsed.path.strip("/").split("/")[0]
            else:
                match = re.search(r"[?&]v=([^&]+)", parsed.query)
                video_id = match.group(1) if match else ""
            oembed = requests.get(
                "https://www.youtube.com/oembed",
                params={"url": url, "format": "json"},
                headers={"User-Agent": USER_AGENT},
                timeout=15,
            )
            if oembed.ok:
                payload = oembed.json()
                result["title"] = _safe_text(payload.get("title")) or result.get("title")
                result["creator_name"] = _safe_text(payload.get("author_name"))
                result["thumbnail_url"] = _safe_text(payload.get("thumbnail_url"))
                result["collection_status"] = "content_collected"
            if video_id:
                result["thumbnail_url"] = result["thumbnail_url"] or (
                    f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
                )
            result["comment_limitations"] = [
                "YouTube comments require an authorized API or an accessible public comment source."
            ]
            return result

        response = requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            timeout=20,
            allow_redirects=True,
        )
        if not response.ok:
            result["collection_error"] = f"HTTP {response.status_code}"
            return result

        soup = BeautifulSoup(response.text, "html.parser")
        title = _meta(
            soup,
            "og:title",
            "twitter:title",
        )
        description = _meta(
            soup,
            "og:description",
            "twitter:description",
            "description",
        )
        thumbnail = _meta(
            soup,
            "og:image",
            "og:image:url",
            "twitter:image",
            "twitter:image:src",
        )
        if title or description or thumbnail:
            result["title"] = title or result.get("title")
            result["content"] = description or result.get("content")
            result["thumbnail_url"] = thumbnail or None
            result["collection_status"] = "content_collected"
        else:
            result["collection_error"] = "Public page metadata was not available"

        if "instagram.com" in host:
            result["comment_limitations"] = [
                "Instagram comments/reels are unavailable without authorized Instagram Graph API access."
            ]
        elif "x.com" in host or "twitter.com" in host:
            result["comment_limitations"] = [
                "X public post replies require an authorized API or a separately accessible reply source."
            ]
        return result
    except Exception as exc:
        result["collection_error"] = f"{type(exc).__name__}: {exc}"
        return result
