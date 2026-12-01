"""Pure parsing helpers: URL normalisation and turning Threads' embedded JSON into a ThreadPost."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

# Matches https://www.threads.com/@user/post/CODE, https://threads.net/t/CODE, with or without query strings.
_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?threads\.(?:net|com)/(?:@(?P<user>[\w.]+)/post|t)/(?P<code>[A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
# Share links (https://www.threads.com/share/E-IIp3yII) 302-redirect to the real /@user/post/CODE URL.
_SHARE_RE = re.compile(r"^(?:https?://)?(?:www\.)?threads\.(?:net|com)/share/(?P<id>[A-Za-z0-9_-]+)", re.IGNORECASE)
_JSON_SCRIPT_RE = re.compile(r'<script type="application/json"[^>]*>(.*?)</script>', re.DOTALL)

# Threads media_type values
MEDIA_IMAGE = 1
MEDIA_VIDEO = 2
MEDIA_CAROUSEL = 8
MEDIA_TEXT = 19


class InvalidThreadsUrl(ValueError):
    pass


class PostNotFound(LookupError):
    pass


@dataclass
class Media:
    type: str  # "image" | "video"
    url: str
    width: int | None = None
    height: int | None = None
    thumbnail_url: str | None = None  # videos only
    alt_text: str | None = None


@dataclass
class ThreadPost:
    shortcode: str
    url: str
    author: str | None
    author_name: str | None
    text: str
    taken_at: int | None
    media: list[Media] = field(default_factory=list)
    pk: str | None = None
    reply_to_pk: str | None = None  # parent post's pk when this post is a reply
    reply_to_author: str | None = None
    # Posts this one replies to, root first, immediate parent last. If the chain could not be completed
    # (parent deleted or private), ancestors[0].reply_to_pk (or self.reply_to_pk when empty) is still set.
    ancestors: list["ThreadPost"] = field(default_factory=list)
    author_avatar: str | None = None
    author_verified: bool = False
    like_count: int | None = None
    reply_count: int | None = None
    repost_count: int | None = None
    reshare_count: int | None = None
    # Direct replies/comments to this post embedded in the page (ranked order from Threads).
    replies: list["ThreadPost"] = field(default_factory=list)

    @property
    def ancestors_complete(self) -> bool:
        top = self.ancestors[0] if self.ancestors else self
        return top.reply_to_pk is None

    @property
    def images(self) -> list[Media]:
        return [m for m in self.media if m.type == "image"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"ancestors_complete": self.ancestors_complete}


_SHORTCODE_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


def pk_to_shortcode(pk: str | int) -> str:
    """Threads (like Instagram) shortcodes are the post's numeric pk written in base 64."""
    n = int(pk)
    if n <= 0:
        raise ValueError(f"Invalid post pk: {pk!r}")
    code = ""
    while n:
        n, r = divmod(n, 64)
        code = _SHORTCODE_ALPHABET[r] + code
    return code


def post_url(shortcode: str, username: str | None = None) -> str:
    return f"https://www.threads.com/@{username}/post/{shortcode}" if username else f"https://www.threads.com/t/{shortcode}"


def share_url(url: str) -> str | None:
    """Return the normalised https share URL if `url` is a Threads share link, else None."""
    m = _SHARE_RE.match(url.strip())
    return f"https://www.threads.com/share/{m.group('id')}" if m else None


def parse_threads_url(url: str) -> tuple[str, str]:
    """Return (canonical_url, shortcode) for a Threads post link, or raise InvalidThreadsUrl."""
    m = _URL_RE.match(url.strip())
    if not m:
        raise InvalidThreadsUrl(f"Not a Threads post link: {url!r}")
    code = m.group("code")
    user = m.group("user")
    return post_url(code, user), code


def _walk(obj: Any) -> Iterator[dict]:
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def _is_post(node: dict) -> bool:
    return "code" in node and "caption" in node and "user" in node


def _json_blobs(html: str) -> Iterator[Any]:
    for blob in _JSON_SCRIPT_RE.findall(html):
        if '"code"' not in blob:
            continue
        try:
            yield json.loads(blob)
        except json.JSONDecodeError:
            continue


def index_posts(html: str) -> dict[str, dict]:
    """Every full post object embedded in the page, keyed by pk.

    A reply's page embeds its ancestors (text_post_app_info.containing_thread), some of its replies, and
    unrelated suggested posts; callers pick what they need by following reply_to_post_id."""
    posts: dict[str, dict] = {}
    for data in _json_blobs(html):
        for node in _walk(data):
            if _is_post(node) and node.get("pk"):
                pk = str(node["pk"])
                existing = posts.get(pk)
                if existing is None or (existing.get("like_count") is None and node.get("like_count") is not None):
                    posts[pk] = node
    return posts


def find_post_json(html: str, shortcode: str) -> dict:
    """Find the post object whose `code` matches `shortcode` inside the page's embedded JSON blobs."""
    needle = re.compile(r'"code":\s*"' + re.escape(shortcode) + '"')
    for blob in _JSON_SCRIPT_RE.findall(html):
        if not needle.search(blob):
            continue
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            continue
        for node in _walk(data):
            if node.get("code") == shortcode and _is_post(node):
                return node
    raise PostNotFound(f"Post {shortcode} not found in page (deleted, private, or Threads changed its markup)")


def _best_image(item: dict) -> dict | None:
    candidates = (item.get("image_versions2") or {}).get("candidates") or []
    if not candidates:
        return None
    return max(candidates, key=lambda c: (c.get("width") or 0) * (c.get("height") or 0))


def _media_from_item(item: dict) -> Media | None:
    img = _best_image(item)
    videos = item.get("video_versions") or []
    if videos:
        return Media(
            type="video",
            url=videos[0]["url"],
            width=item.get("original_width"),
            height=item.get("original_height"),
            thumbnail_url=img["url"] if img else None,
        )
    if img:
        return Media(
            type="image",
            url=img["url"],
            width=img.get("width"),
            height=img.get("height"),
            alt_text=item.get("accessibility_caption"),
        )
    return None


def _extract_text(post: dict) -> str:
    caption = post.get("caption") or {}
    if caption.get("text"):
        return caption["text"]
    # Fallback: rebuild from text fragments (plaintext / mentions / links).
    frags = ((post.get("text_post_app_info") or {}).get("text_fragments") or {}).get("fragments") or []
    return "".join(f.get("plaintext") or "" for f in frags)


def _opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def post_from_json(post: dict, url: str | None = None) -> ThreadPost:
    user = post.get("user") or {}
    items = post.get("carousel_media") or [post]
    media = [m for m in (_media_from_item(i) for i in items) if m is not None]
    info = post.get("text_post_app_info") or {}
    reply_to_pk = info.get("reply_to_post_id")
    reply_to_author = info.get("reply_to_author")
    if isinstance(reply_to_author, dict):
        reply_to_author = reply_to_author.get("username")
    return ThreadPost(
        shortcode=post["code"],
        url=url or post_url(post["code"], user.get("username")),
        author=user.get("username"),
        author_name=user.get("full_name"),
        text=_extract_text(post),
        taken_at=post.get("taken_at"),
        media=media,
        pk=str(post["pk"]) if post.get("pk") else None,
        reply_to_pk=str(reply_to_pk) if reply_to_pk else None,
        reply_to_author=reply_to_author or None,
        author_avatar=user.get("profile_pic_url") or None,
        author_verified=bool(user.get("is_verified")),
        like_count=_opt_int(post.get("like_count")),
        reply_count=_opt_int(info.get("direct_reply_count")),
        repost_count=_opt_int(info.get("repost_count")),
        reshare_count=_opt_int(info.get("reshare_count")),
    )


def ancestors_from_index(post: ThreadPost, posts: dict[str, dict], max_depth: int = 200) -> list[ThreadPost]:
    """Follow reply_to_pk upward through `posts` (from index_posts). Returns root first; stops at the
    first parent that is not in `posts`, leaving that gap visible via the top post's reply_to_pk."""
    chain: list[ThreadPost] = []
    seen = {post.pk}
    parent_pk = post.reply_to_pk
    while parent_pk and parent_pk in posts and parent_pk not in seen and len(chain) < max_depth:
        seen.add(parent_pk)
        parent = post_from_json(posts[parent_pk])
        chain.append(parent)
        parent_pk = parent.reply_to_pk
    chain.reverse()
    return chain


def replies_from_index(post: ThreadPost, posts: dict[str, dict], max_replies: int = 20) -> list[ThreadPost]:
    """Collect direct replies to `post` embedded in `posts`, preserving Threads' page ranking order."""
    if not post.pk:
        return []
    exclude = {post.pk, *(a.pk for a in post.ancestors if a.pk)}
    out: list[ThreadPost] = []
    for pk, node in posts.items():
        if pk in exclude:
            continue
        info = node.get("text_post_app_info") or {}
        parent_pk = info.get("reply_to_post_id")
        if parent_pk is not None and str(parent_pk) == post.pk:
            reply = post_from_json(node)
            if reply.text.strip() or reply.media:
                out.append(reply)
                if len(out) >= max_replies:
                    break
    return out


def parse_post_html(html: str, url: str, with_ancestors: bool = True, with_replies: bool = True) -> ThreadPost:
    canonical, code = parse_threads_url(url)
    post = post_from_json(find_post_json(html, code), canonical)
    if (with_ancestors and post.reply_to_pk) or (with_replies and post.pk):
        indexed = index_posts(html)
        if with_ancestors and post.reply_to_pk:
            post.ancestors = ancestors_from_index(post, indexed)
        if with_replies and post.pk:
            post.replies = replies_from_index(post, indexed)
    return post
