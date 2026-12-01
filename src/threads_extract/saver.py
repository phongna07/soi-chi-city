"""Save an extracted post to disk: text, metadata JSON, avatars, and downloaded media."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .parser import ThreadPost

_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def _ext(url: str, default: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".webp", ".heic", ".mp4"} else default


async def _download_media(
    client: httpx.AsyncClient, post: ThreadPost, folder: Path, prefix: str = ""
) -> tuple[list[str], list[str | None]]:
    files: list[str] = []
    thumbs: list[str | None] = []
    for i, m in enumerate(post.media, 1):
        name = f"{prefix}{i:02d}{_ext(m.url, '.mp4' if m.type == 'video' else '.jpg')}"
        try:
            resp = await client.get(m.url)
            resp.raise_for_status()
            (folder / name).write_bytes(resp.content)
            files.append(name)
        except httpx.HTTPError:
            files.append("")

        thumb_name: str | None = None
        if m.type == "video" and m.thumbnail_url:
            tname = f"{prefix}{i:02d}-thumb{_ext(m.thumbnail_url, '.jpg')}"
            try:
                tresp = await client.get(m.thumbnail_url)
                tresp.raise_for_status()
                (folder / tname).write_bytes(tresp.content)
                thumb_name = tname
            except httpx.HTTPError:
                thumb_name = None
        thumbs.append(thumb_name)
    return files, thumbs


async def _download_avatar(client: httpx.AsyncClient, url: str | None, folder: Path, name: str) -> str | None:
    if not url:
        return None
    filename = f"{name}{_ext(url, '.jpg')}"
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        (folder / filename).write_bytes(resp.content)
        return filename
    except httpx.HTTPError:
        return None


def thread_text(post: ThreadPost) -> str:
    """The reply chain as plain text, root first, ending with `post`."""
    blocks = []
    if not post.ancestors_complete:
        blocks.append("[earlier posts in this thread are unavailable]")
    for depth, p in enumerate([*post.ancestors, post]):
        marker = ">>> " if p is post else ""
        blocks.append(f"{marker}[{depth}] @{p.author}  {p.url}\n{p.text}")
    return "\n\n".join(blocks) + "\n"


def _apply_saved(entry: dict, files: list[str], thumbs: list[str | None], avatar_file: str | None) -> None:
    entry["files"] = files
    entry["avatar_file"] = avatar_file
    for m, thumb in zip(entry.get("media") or [], thumbs):
        if thumb:
            m["thumb_file"] = thumb


def attach_local_urls(meta: dict, shortcode: str) -> dict:
    """Attach `/output/<shortcode>/...` local URLs to a post.json dict (and its ancestors & replies)."""
    entries = [meta, *(meta.get("ancestors") or []), *(meta.get("replies") or [])]
    for entry in entries:
        avatar_file = entry.get("avatar_file")
        if avatar_file:
            entry["author_avatar_local"] = f"/output/{shortcode}/{avatar_file}"
        for m, name in zip(entry.get("media") or [], entry.get("files") or []):
            if name:
                m["local_url"] = f"/output/{shortcode}/{name}"
            if m.get("thumb_file"):
                m["local_thumbnail_url"] = f"/output/{shortcode}/{m['thumb_file']}"
    return meta


async def save_post(
    post: ThreadPost, out_root: Path, download_media: bool = True
) -> tuple[Path, list[str], list[list[str]]]:
    """Write output/<shortcode>/{post.txt, post.json, avatar.jpg, 01.jpg, ...}. For a reply, also
    thread.txt (the full chain) and each ancestor's media as a1-01.jpg, a2-01.jpg, ... (a1 = thread root).
    Replies below the post are saved as r1-01.jpg, r1-avatar.jpg, ...

    Returns (folder, the post's media file names in post.media order, each ancestor's media file names)."""
    folder = out_root / post.shortcode
    folder.mkdir(parents=True, exist_ok=True)

    files: list[str] = []
    thumbs: list[str | None] = []
    avatar_file: str | None = None
    ancestor_files: list[list[str]] = [[] for _ in post.ancestors]
    ancestor_thumbs: list[list[str | None]] = [[] for _ in post.ancestors]
    ancestor_avatars: list[str | None] = [None for _ in post.ancestors]
    reply_files: list[list[str]] = [[] for _ in post.replies]
    reply_thumbs: list[list[str | None]] = [[] for _ in post.replies]
    reply_avatars: list[str | None] = [None for _ in post.replies]

    has_assets = any(
        p.media or p.author_avatar for p in [post, *post.ancestors, *post.replies]
    )
    if download_media and has_assets:
        async with httpx.AsyncClient(headers={"User-Agent": _UA}, follow_redirects=True, timeout=60) as client:
            files, thumbs = await _download_media(client, post, folder)
            avatar_file = await _download_avatar(client, post.author_avatar, folder, "avatar")
            for n, a in enumerate(post.ancestors, 1):
                ancestor_files[n - 1], ancestor_thumbs[n - 1] = await _download_media(client, a, folder, prefix=f"a{n}-")
                ancestor_avatars[n - 1] = await _download_avatar(client, a.author_avatar, folder, f"a{n}-avatar")
            for n, r in enumerate(post.replies, 1):
                reply_files[n - 1], reply_thumbs[n - 1] = await _download_media(client, r, folder, prefix=f"r{n}-")
                reply_avatars[n - 1] = await _download_avatar(client, r.author_avatar, folder, f"r{n}-avatar")

    (folder / "post.txt").write_text(post.text, encoding="utf-8")
    if post.ancestors or post.reply_to_pk:
        (folder / "thread.txt").write_text(thread_text(post), encoding="utf-8")

    meta = post.to_dict()
    _apply_saved(meta, files, thumbs, avatar_file)
    for a, a_files, a_thumbs, a_avatar in zip(meta["ancestors"], ancestor_files, ancestor_thumbs, ancestor_avatars):
        _apply_saved(a, a_files, a_thumbs, a_avatar)
    for r, r_files, r_thumbs, r_avatar in zip(meta["replies"], reply_files, reply_thumbs, reply_avatars):
        _apply_saved(r, r_files, r_thumbs, r_avatar)

    (folder / "post.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder, files, ancestor_files
