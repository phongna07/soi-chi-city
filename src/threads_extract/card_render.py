"""Render Threads-style UI cards (post or comment) as high-DPI transparent PNGs via Playwright."""

from __future__ import annotations

import base64
import html
import mimetypes
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from playwright.async_api import Browser, async_playwright

CARD_WIDTH = 960  # on a 1080px-wide 9:16 video -> 60px side margin on each side
CARD_PAD = 28  # transparent outer gutter so drop shadow is never clipped


@dataclass(frozen=True)
class CardData:
    author: str
    text: str
    taken_at: int | None = None
    author_verified: bool = False
    avatar_path: Path | None = None
    image_paths: list[tuple[Path, bool]] = ()  # (path, is_video_thumb)
    like_count: int | None = None
    reply_count: int | None = None
    repost_count: int | None = None
    reshare_count: int | None = None
    reply_to_author: str | None = None
    badge_label: str | None = None  # e.g. "Comment 1/3" or "Post 1/2"
    show_thread_line: bool = False


def format_count(n: int | None) -> str:
    """Format Threads engagement counts compactly: 207 -> '207', 1420 -> '1.4K', 1200000 -> '1.2M'."""
    if n is None or n <= 0:
        return ""
    if n >= 1_000_000:
        s = f"{n / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{s}M"
    if n >= 10_000:
        s = f"{n / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{s}K"
    if n >= 1_000:
        s = f"{n / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{s}K"
    return str(n)


def format_relative_time(taken_at: int | None, now: float | None = None) -> str:
    """Convert Unix timestamp to Threads compact relative time ('15h', '2d', '3w')."""
    if not taken_at:
        return ""
    ref = time.time() if now is None else now
    delta = max(0, int(ref - taken_at))
    if delta < 60:
        return "now"
    if delta < 3600:
        return f"{delta // 60}m"
    if delta < 86400:
        return f"{delta // 3600}h"
    if delta < 86400 * 7:
        return f"{delta // 86400}d"
    if delta < 86400 * 365:
        return f"{delta // (86400 * 7)}w"
    return f"{delta // (86400 * 365)}y"


def _file_to_data_uri(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    mime, _ = mimetypes.guess_type(path.name)
    if not mime:
        mime = "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def png_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) directly from a PNG's IHDR chunk."""
    header = path.read_bytes()[:24]
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG file: {path}")
    return struct.unpack(">II", header[16:24])


def _avatar_gradient(username: str) -> str:
    palettes = [
        ("#6366f1", "#8b5cf6"),
        ("#ec4899", "#f43f5e"),
        ("#0ea5e9", "#2563eb"),
        ("#10b981", "#059669"),
        ("#f59e0b", "#ea580c"),
        ("#14b8a6", "#0284c7"),
    ]
    idx = sum(ord(c) for c in (username or "t")) % len(palettes)
    c1, c2 = palettes[idx]
    return f"linear-gradient(135deg, {c1}, {c2})"


def _font_size_for_card(text: str, has_images: bool) -> tuple[int, float]:
    n = len(text)
    if has_images:
        if n > 500:
            return 25, 1.32
        if n > 240:
            return 28, 1.35
        return 31, 1.37
    if n > 900:
        return 23, 1.28
    if n > 550:
        return 26, 1.32
    if n > 280:
        return 30, 1.36
    return 34, 1.38


# Clean Threads-style inline SVG icons (matching the Threads app UI)
_SVG_VERIFIED = (
    '<svg class="verified" viewBox="0 0 24 24" width="28" height="28" aria-hidden="true">'
    '<path fill="#0095f6" d="M12 2.2l2.2 1.6 2.7-.2 1.2 2.4 2.4 1.2-.2 2.7L21.8 12l-1.6 2.2.2 2.7-2.4 1.2-1.2 2.4-2.7-.2L12 21.8l-2.2-1.6-2.7.2-1.2-2.4-2.4-1.2.2-2.7L2.2 12l1.6-2.2-.2-2.7 2.4-1.2 1.2-2.4 2.7.2L12 2.2z"/>'
    '<path fill="#fff" d="M10.3 15.6l-3-3 1.3-1.3 1.7 1.7 4.7-4.7 1.3 1.3-6 6z"/>'
    "</svg>"
)

_SVG_DOTS = (
    '<svg class="dots" viewBox="0 0 24 24" width="32" height="32" fill="currentColor" aria-hidden="true">'
    '<circle cx="5" cy="12" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="12" r="2"/>'
    "</svg>"
)

_SVG_HEART = (
    '<svg viewBox="0 0 24 24" width="32" height="32" fill="none" stroke="currentColor" stroke-width="1.9" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 20.4s-7.4-4.7-9.4-8.8C1.2 8.7 2.8 5 6.4 4.5c2-.3 3.8.7 4.8 2.2l.8 1.2.8-1.2c1-1.5 2.8-2.5 4.8-2.2 3.6.5 5.2 4.2 3.8 7.1-2 4.1-9.4 8.8-9.4 8.8z"/>'
    "</svg>"
)

_SVG_COMMENT = (
    '<svg viewBox="0 0 24 24" width="31" height="31" fill="none" stroke="currentColor" stroke-width="1.9" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M20.2 12c0 4.5-3.8 8.2-8.4 8.2-1.4 0-2.8-.3-4-.9l-4.2 1.1 1.2-3.8c-.9-1.3-1.4-2.9-1.4-4.6 0-4.5 3.8-8.2 8.4-8.2s8.4 3.7 8.4 8.2z"/>'
    "</svg>"
)

_SVG_REPOST = (
    '<svg viewBox="0 0 24 24" width="33" height="33" fill="none" stroke="currentColor" stroke-width="1.9" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M17 2l3 3-3 3"/><path d="M4 11V9a4 4 0 0 1 4-4h12"/>'
    '<path d="M7 22l-3-3 3-3"/><path d="M20 13v2a4 4 0 0 1-4 4H4"/>'
    "</svg>"
)

_SVG_SHARE = (
    '<svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor" stroke-width="1.9" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M21 3L10 14"/><path d="M21 3l-6.6 18-3.4-7.5L3.5 10 21 3z"/>'
    "</svg>"
)


def build_card_html(card: CardData, theme: Literal["light", "dark"] = "light", now: float | None = None) -> str:
    """Build self-contained HTML for a single Threads card."""
    is_dark = theme == "dark"
    bg = "#181818" if is_dark else "#ffffff"
    fg = "#f5f5f5" if is_dark else "#0c0c0c"
    muted = "#999999" if is_dark else "#8e8e93"
    sub_fg = "#d1d1d6" if is_dark else "#262626"
    border = "rgba(255,255,255,0.12)" if is_dark else "rgba(0,0,0,0.06)"
    pill_bg = "rgba(255,255,255,0.09)" if is_dark else "rgba(0,0,0,0.055)"
    plus_bg = "#ffffff" if is_dark else "#0c0c0c"
    plus_fg = "#0c0c0c" if is_dark else "#ffffff"
    line_color = "#3a3a3c" if is_dark else "#e0e0e0"

    avatar_uri = _file_to_data_uri(card.avatar_path)
    initial = html.escape((card.author or "T")[:1].upper())
    if avatar_uri:
        avatar_inner = f'<img class="avatar-img" src="{avatar_uri}" alt="">'
    else:
        avatar_inner = f'<div class="avatar-fallback" style="background:{_avatar_gradient(card.author)}">{initial}</div>'

    media_uris: list[tuple[str, bool]] = []
    for img_path, is_vid in card.image_paths:
        uri = _file_to_data_uri(img_path)
        if uri:
            media_uris.append((uri, is_vid))

    font_px, line_h = _font_size_for_card(card.text, has_images=bool(media_uris))

    media_block = ""
    if media_uris:
        shown = media_uris[:4]
        extra = len(media_uris) - len(shown)
        if len(shown) == 1:
            uri, is_vid = shown[0]
            play = '<div class="play-badge">▶</div>' if is_vid else ""
            media_block = f'<div class="media single"><div class="tile"><img src="{uri}" alt="">{play}</div></div>'
        else:
            tiles = []
            for idx, (uri, is_vid) in enumerate(shown):
                play = '<div class="play-badge">▶</div>' if is_vid else ""
                more = f'<div class="more-badge">+{extra}</div>' if (idx == len(shown) - 1 and extra > 0) else ""
                tiles.append(f'<div class="tile"><img src="{uri}" alt="">{play}{more}</div>')
            cls = "grid-2" if len(shown) == 2 else "grid-4"
            media_block = f'<div class="media {cls}">{"".join(tiles)}</div>'

    rel_time = format_relative_time(card.taken_at, now=now)
    verified_html = _SVG_VERIFIED if card.author_verified else ""
    time_html = f'<span class="time">{html.escape(rel_time)}</span>' if rel_time else ""

    top_meta_parts = []
    if card.reply_to_author:
        top_meta_parts.append(f'<span class="reply-context">Replying to <b>@{html.escape(card.reply_to_author)}</b></span>')
    if card.badge_label:
        top_meta_parts.append(f'<span class="badge-pill">{html.escape(card.badge_label)}</span>')
    top_meta_html = f'<div class="top-meta">{"".join(top_meta_parts)}</div>' if top_meta_parts else ""

    likes = format_count(card.like_count)
    replies = format_count(card.reply_count)
    reposts = format_count(card.repost_count)
    shares = format_count(card.reshare_count)

    def _stat(svg: str, val: str) -> str:
        num = f'<span class="cnt">{val}</span>' if val else ""
        return f'<span class="stat">{svg}{num}</span>'

    text_html = html.escape(card.text.strip()) if card.text.strip() else ""
    text_block = f'<div class="body-text">{text_html}</div>' if text_html else ""
    thread_line = '<div class="thread-line"></div>' if card.show_thread_line else ""

    return f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent;
    width: {CARD_WIDTH + CARD_PAD * 2}px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans", "Helvetica Neue", Arial, "Liberation Sans", "Apple Color Emoji", "Segoe UI Emoji", "Noto Color Emoji", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    padding: {CARD_PAD}px;
    width: {CARD_WIDTH + CARD_PAD * 2}px;
  }}
  .card {{
    background: {bg};
    color: {fg};
    border-radius: 18px;
    border: 1px solid {border};
    box-shadow: 0 18px 46px rgba(0, 0, 0, 0.32);
    padding: 32px 34px 28px 30px;
    width: {CARD_WIDTH}px;
  }}
  .top-meta {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid {border};
    font-size: 24px;
    color: {muted};
  }}
  .reply-context b {{ color: {sub_fg}; font-weight: 600; }}
  .badge-pill {{
    background: {pill_bg};
    color: {sub_fg};
    font-size: 22px;
    font-weight: 600;
    padding: 4px 14px;
    border-radius: 999px;
    margin-left: auto;
  }}
  .row {{
    display: flex;
    align-items: stretch;
    gap: 22px;
  }}
  .left {{
    width: 96px;
    flex: 0 0 96px;
    display: flex;
    flex-direction: column;
    align-items: center;
  }}
  .avatar-wrap {{
    position: relative;
    width: 92px;
    height: 92px;
    flex: 0 0 92px;
  }}
  .avatar-img, .avatar-fallback {{
    width: 92px;
    height: 92px;
    border-radius: 50%;
    object-fit: cover;
    display: block;
    border: 1px solid {border};
  }}
  .avatar-fallback {{
    display: flex;
    align-items: center;
    justify-content: center;
    color: #fff;
    font-size: 40px;
    font-weight: 700;
  }}
  .plus-badge {{
    position: absolute;
    right: -4px;
    bottom: -4px;
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: {plus_bg};
    color: {plus_fg};
    border: 4px solid {bg};
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 24px;
    font-weight: 800;
    line-height: 1;
  }}
  .thread-line {{
    width: 3px;
    flex: 1 1 auto;
    min-height: 24px;
    background: {line_color};
    border-radius: 2px;
    margin-top: 14px;
  }}
  .right {{
    flex: 1 1 auto;
    min-width: 0;
  }}
  .header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
  }}
  .user-line {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }}
  .username {{
    font-size: 33px;
    font-weight: 700;
    color: {fg};
    letter-spacing: -0.01em;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .verified {{ flex: 0 0 auto; }}
  .time {{
    font-size: 30px;
    font-weight: 400;
    color: {muted};
    flex: 0 0 auto;
  }}
  .dots {{
    color: {muted};
    flex: 0 0 auto;
  }}
  .body-text {{
    font-size: {font_px}px;
    line-height: {line_h};
    color: {fg};
    white-space: pre-wrap;
    word-break: break-word;
    overflow-wrap: anywhere;
  }}
  .media {{
    margin-top: 18px;
  }}
  .media .tile {{
    position: relative;
    overflow: hidden;
    border-radius: 16px;
    border: 1px solid {border};
    background: {pill_bg};
  }}
  .media.single .tile {{
    display: inline-block;
    max-width: 100%;
  }}
  .media.single img {{
    display: block;
    max-width: 100%;
    max-height: 520px;
    width: auto;
    height: auto;
    object-fit: contain;
  }}
  .media.grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  .media.grid-2 img {{
    width: 100%;
    height: 330px;
    object-fit: cover;
    display: block;
  }}
  .media.grid-4 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  .media.grid-4 img {{
    width: 100%;
    height: 240px;
    object-fit: cover;
    display: block;
  }}
  .play-badge {{
    position: absolute;
    inset: 0;
    margin: auto;
    width: 68px;
    height: 68px;
    border-radius: 50%;
    background: rgba(0,0,0,0.62);
    color: #fff;
    font-size: 28px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding-left: 5px;
  }}
  .more-badge {{
    position: absolute;
    inset: 0;
    background: rgba(0,0,0,0.48);
    color: #fff;
    font-size: 40px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .actions {{
    margin-top: 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    color: {sub_fg};
  }}
  .stats {{
    display: flex;
    align-items: center;
    gap: 28px;
    flex-wrap: wrap;
  }}
  .stat {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 27px;
    font-weight: 400;
    color: {sub_fg};
  }}
  .reply-label {{
    font-size: 29px;
    font-weight: 400;
    color: {sub_fg};
  }}
</style>
</head>
<body>
  <div class="wrap" id="card-root">
    <div class="card">
      {top_meta_html}
      <div class="row">
        <div class="left">
          <div class="avatar-wrap">
            {avatar_inner}
            <div class="plus-badge">+</div>
          </div>
          {thread_line}
        </div>
        <div class="right">
          <div class="header">
            <div class="user-line">
              <span class="username">{html.escape(card.author or "threads")}</span>
              {verified_html}
              {time_html}
            </div>
            {_SVG_DOTS}
          </div>
          {text_block}
          {media_block}
          <div class="actions">
            <div class="stats">
              {_stat(_SVG_HEART, likes)}
              {_stat(_SVG_COMMENT, replies)}
              {_stat(_SVG_REPOST, reposts)}
              {_stat(_SVG_SHARE, shares)}
            </div>
            <span class="reply-label">Reply</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</body>
</html>"""


def card_from_post_dict(
    entry: dict[str, Any],
    folder: Path,
    *,
    reply_to_author: str | None = None,
    badge_label: str | None = None,
    show_thread_line: bool = False,
) -> CardData:
    """Build a CardData object from a saved `post.json` entry (post, ancestor, or reply)."""
    avatar_file = entry.get("avatar_file")
    avatar_path = (folder / avatar_file) if avatar_file else None
    if avatar_path and not avatar_path.is_file():
        avatar_path = None

    image_paths: list[tuple[Path, bool]] = []
    media_list = entry.get("media") or []
    files_list = entry.get("files") or []
    for idx, m in enumerate(media_list):
        mtype = m.get("type", "image")
        if mtype == "video":
            thumb = m.get("thumb_file")
            if thumb and (folder / thumb).is_file():
                image_paths.append((folder / thumb, True))
        else:
            fname = files_list[idx] if idx < len(files_list) else ""
            if fname and (folder / fname).is_file():
                image_paths.append((folder / fname, False))

    return CardData(
        author=entry.get("author") or "threads",
        text=entry.get("text") or "",
        taken_at=entry.get("taken_at"),
        author_verified=bool(entry.get("author_verified")),
        avatar_path=avatar_path,
        image_paths=image_paths,
        like_count=entry.get("like_count"),
        reply_count=entry.get("reply_count"),
        repost_count=entry.get("repost_count"),
        reshare_count=entry.get("reshare_count"),
        reply_to_author=reply_to_author,
        badge_label=badge_label,
        show_thread_line=show_thread_line,
    )


async def render_cards_png(
    cards: list[CardData],
    out_dir: Path,
    *,
    theme: Literal["light", "dark"] = "light",
    browser: Browser | None = None,
) -> list[tuple[Path, int, int]]:
    """Render each CardData to a transparent PNG in `out_dir`. Returns [(path, width, height), ...]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    own_pw = None
    own_browser = None
    active_browser = browser
    if active_browser is not None:
        is_conn = getattr(active_browser, "is_connected", None)
        if callable(is_conn) and not is_conn():
            active_browser = None
    if active_browser is None:
        own_pw = await async_playwright().start()
        own_browser = await own_pw.chromium.launch()
        active_browser = own_browser

    results: list[tuple[Path, int, int]] = []
    try:
        context = await active_browser.new_context(
            viewport={"width": CARD_WIDTH + CARD_PAD * 2, "height": 1800},
            device_scale_factor=1,
        )
        try:
            page = await context.new_page()
            now = time.time()
            for idx, card in enumerate(cards):
                doc = build_card_html(card, theme=theme, now=now)
                await page.set_content(doc, wait_until="load")
                loc = page.locator("#card-root")
                png_path = out_dir / f"card-{idx:02d}.png"
                await loc.screenshot(path=str(png_path), omit_background=True)
                w, h = png_dimensions(png_path)
                results.append((png_path, w, h))
        finally:
            await context.close()
    finally:
        if own_browser is not None:
            await own_browser.close()
        if own_pw is not None:
            await own_pw.stop()
    return results
