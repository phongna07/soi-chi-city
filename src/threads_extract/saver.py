"""Save an extracted post to disk: text, metadata JSON, and downloaded media."""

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


async def _download(client: httpx.AsyncClient, post: ThreadPost, folder: Path, prefix: str = "") -> list[str]:
    files: list[str] = []
    for i, m in enumerate(post.media, 1):
        name = f"{prefix}{i:02d}{_ext(m.url, '.mp4' if m.type == 'video' else '.jpg')}"
        resp = await client.get(m.url)
        resp.raise_for_status()
        (folder / name).write_bytes(resp.content)
        files.append(name)
    return files


def thread_text(post: ThreadPost) -> str:
    """The reply chain as plain text, root first, ending with `post`."""
    blocks = []
    if not post.ancestors_complete:
        blocks.append("[earlier posts in this thread are unavailable]")
    for depth, p in enumerate([*post.ancestors, post]):
        marker = ">>> " if p is post else ""
        blocks.append(f"{marker}[{depth}] @{p.author}  {p.url}\n{p.text}")
    return "\n\n".join(blocks) + "\n"


async def save_post(
    post: ThreadPost, out_root: Path, download_media: bool = True
) -> tuple[Path, list[str], list[list[str]]]:
    """Write output/<shortcode>/{post.txt, post.json, 01.jpg, ...}. For a reply, also thread.txt (the full
    chain) and each ancestor's media as a1-01.jpg, a2-01.jpg, ... (a1 = thread root).

    Returns (folder, the post's media file names in post.media order, each ancestor's media file names)."""
    folder = out_root / post.shortcode
    folder.mkdir(parents=True, exist_ok=True)

    files: list[str] = []
    ancestor_files: list[list[str]] = [[] for _ in post.ancestors]
    if download_media and (post.media or any(a.media for a in post.ancestors)):
        async with httpx.AsyncClient(headers={"User-Agent": _UA}, follow_redirects=True, timeout=60) as client:
            files = await _download(client, post, folder)
            for n, a in enumerate(post.ancestors, 1):
                ancestor_files[n - 1] = await _download(client, a, folder, prefix=f"a{n}-")

    (folder / "post.txt").write_text(post.text, encoding="utf-8")
    if post.ancestors or post.reply_to_pk:
        (folder / "thread.txt").write_text(thread_text(post), encoding="utf-8")
    meta = post.to_dict() | {"files": files}
    for a, a_files in zip(meta["ancestors"], ancestor_files):
        a["files"] = a_files
    (folder / "post.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder, files, ancestor_files
