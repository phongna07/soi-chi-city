"""Offline tests for rich Threads parsing (counts/replies), card HTML, backgrounds, and video composition."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from threads_extract.backgrounds import list_backgrounds, pick_background, probe_video, save_uploaded_background
from threads_extract.card_render import (
    CardData,
    build_card_html,
    card_from_post_dict,
    format_count,
    format_relative_time,
    png_dimensions,
)
from threads_extract.parser import parse_post_html, pk_to_shortcode, post_url
from threads_extract.tts import Narrator
from threads_extract.video import (
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    _synthesize_timeline,
    _write_wav_pcm16,
    build_ffmpeg_command,
    select_entries,
)


def _page(*posts: dict) -> str:
    blobs = [{"require": [{"__bbox": {"result": {"data": {"media": p}}}}]} for p in posts]
    return "<html>" + "".join(f'<script type="application/json">{json.dumps(b)}</script>' for b in blobs) + "</html>"


def test_parser_extracts_counts_avatar_verified_and_replies():
    root_pk = 4042196197461688295
    rep1_pk = 4042220118096423983
    rep2_pk = 4042221043302240268
    other_pk = 4019410594146892104

    root = {
        "pk": str(root_pk),
        "code": pk_to_shortcode(root_pk),
        "user": {
            "username": "puchibilabu",
            "full_name": "Puchi",
            "profile_pic_url": "https://cdn.example/avatar.jpg",
            "is_verified": True,
        },
        "caption": {"text": "đang ngủ tự dưng tỉnh dậy vì chuột rút"},
        "taken_at": 1_700_000_000,
        "like_count": 207,
        "text_post_app_info": {
            "direct_reply_count": 12,
            "repost_count": 4,
            "reshare_count": 9,
            "reply_to_post_id": None,
        },
    }
    rep1 = {
        "pk": str(rep1_pk),
        "code": pk_to_shortcode(rep1_pk),
        "user": {"username": "commenter1", "profile_pic_url": "https://cdn.example/c1.jpg"},
        "caption": {"text": "trời ơi thương quá"},
        "like_count": 33,
        "text_post_app_info": {"direct_reply_count": 1, "reply_to_post_id": str(root_pk)},
    }
    rep2 = {
        "pk": str(rep2_pk),
        "code": pk_to_shortcode(rep2_pk),
        "user": {"username": "commenter2"},
        "caption": {"text": "tui cũng bị suốt"},
        "like_count": 5,
        "text_post_app_info": {"direct_reply_count": 0, "reply_to_post_id": str(root_pk)},
    }
    unrelated = {
        "pk": str(other_pk),
        "code": pk_to_shortcode(other_pk),
        "user": {"username": "stranger"},
        "caption": {"text": "suggested post"},
        "text_post_app_info": {"reply_to_post_id": None},
    }

    p = parse_post_html(_page(root, rep1, rep2, unrelated), post_url(root["code"], "puchibilabu"))
    assert p.author_avatar == "https://cdn.example/avatar.jpg"
    assert p.author_verified is True
    assert p.like_count == 207
    assert p.reply_count == 12
    assert p.repost_count == 4
    assert p.reshare_count == 9
    assert [r.author for r in p.replies] == ["commenter1", "commenter2"]
    assert [r.like_count for r in p.replies] == [33, 5]


@pytest.mark.parametrize("n, expected", [
    (None, ""),
    (0, ""),
    (5, "5"),
    (207, "207"),
    (1_200, "1.2K"),
    (15_000, "15K"),
    (2_350_000, "2.4M"),
])
def test_format_count(n, expected):
    assert format_count(n) == expected


def test_format_relative_time():
    now = 1_700_100_000
    assert format_relative_time(None, now=now) == ""
    assert format_relative_time(now - 30, now=now) == "now"
    assert format_relative_time(now - 900, now=now) == "15m"
    assert format_relative_time(now - 15 * 3600, now=now) == "15h"
    assert format_relative_time(now - 3 * 86400, now=now) == "3d"
    assert format_relative_time(now - 14 * 86400, now=now) == "2w"


def test_build_card_html_contains_threads_elements(tmp_path: Path):
    # Minimal 1x1 PNG so data-URI embedding works offline
    png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
        b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    img = tmp_path / "01.png"
    img.write_bytes(png_1x1)
    assert png_dimensions(img) == (1, 1)

    card = CardData(
        author="puchibilabu",
        text="nhớ có đợt đang ngủ rất ngon",
        taken_at=1_700_000_000,
        author_verified=True,
        avatar_path=img,
        image_paths=[(img, False)],
        like_count=207,
        reply_count=2,
        repost_count=3,
        reshare_count=4,
        reply_to_author="other_user",
        badge_label="Comment 1/2",
    )
    doc_light = build_card_html(card, theme="light", now=1_700_054_000)
    assert "puchibilabu" in doc_light
    assert "15h" in doc_light
    assert "207" in doc_light
    assert "Replying to <b>@other_user</b>" in doc_light
    assert "Comment 1/2" in doc_light
    assert "data:image/png;base64," in doc_light
    assert "background: #ffffff" in doc_light
    assert '"Noto Sans"' in doc_light
    assert '"Noto Color Emoji"' in doc_light

    doc_dark = build_card_html(card, theme="dark", now=1_700_054_000)
    assert "background: #181818" in doc_dark


def test_backgrounds_upload_list_and_pick(tmp_path: Path):
    clip = save_uploaded_background("My Parkour Clip.mp4", b"fake-mp4-bytes", bg_dir=tmp_path)
    assert clip.name == "my-parkour-clip.mp4"
    assert clip.label == "My Parkour Clip"
    assert len(list_backgrounds(tmp_path)) == 1
    assert pick_background("random", bg_dir=tmp_path, auto_download=False) == clip.path
    assert pick_background("my-parkour-clip.mp4", bg_dir=tmp_path, auto_download=False) == clip.path
    assert pick_background("my-parkour-clip", bg_dir=tmp_path, auto_download=False) == clip.path

    with pytest.raises(ValueError):
        save_uploaded_background("bad.txt", b"hello", bg_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        pick_background("../escape.mp4", bg_dir=tmp_path, auto_download=False)


class _FakeVieneu:
    sample_rate = 48_000
    _default_voice = "Trúc Ly"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self._presets = {
            "Trúc Ly": {"description": "Nữ · Bắc", "gender": "female", "region": "north", "featured": 1},
            "Hải Đăng": {"description": "Nam · Bắc", "gender": "male", "region": "north", "featured": 2},
        }

    def resolve_voice_name(self, name: str | None) -> str | None:
        return name if name in self._presets else None

    def infer(self, text: str, voice: str):
        self.calls.append((text, voice))
        t = np.linspace(0.0, 0.8, int(self.sample_rate * 0.8), endpoint=False, dtype=np.float32)
        return (0.3 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    def save(self, audio, path):
        path.write_bytes(b"RIFF")


def test_select_entries_and_timeline_with_comments(tmp_path: Path):
    meta = {
        "shortcode": "POST1",
        "author": "op_user",
        "text": "bài viết chính rất hay",
        "like_count": 207,
        "reply_count": 2,
        "ancestors": [
            {"shortcode": "ANC1", "author": "root_user", "text": "bài gốc"},
        ],
        "replies": [
            {"shortcode": "REP1", "author": "fan1", "text": "bình luận số 1", "like_count": 50},
            {"shortcode": "REP2", "author": "fan2", "text": "", "media": []},  # empty text -> visual hold
        ],
    }

    items = select_entries(meta, tmp_path, include_ancestors=True, reply_shortcodes=["REP1", "REP2"])
    assert [k for k, _, _ in items] == ["ancestor", "post", "reply", "reply"]
    assert items[2][2].reply_to_author == "op_user"
    assert items[2][2].badge_label == "Comment 1/2"

    narrator = Narrator()
    narrator._tts = _FakeVieneu()

    segments, full_audio, sr, main_v, comment_v = _synthesize_timeline(
        narrator,
        items,
        voice="Trúc Ly",
        comment_voice="Hải Đăng",
        pace=1.0,
        expand_slang=True,
    )
    assert main_v == "Trúc Ly"
    assert comment_v == "Hải Đăng"
    assert sr == 48_000
    assert len(segments) == 4
    assert segments[0].start == 0.0
    assert segments[1].voice == "Trúc Ly"
    assert segments[2].voice == "Hải Đăng"
    # Continuous visual scenes with zero gaps
    for prev, nxt in zip(segments, segments[1:]):
        assert prev.end == pytest.approx(nxt.start, abs=1e-6)
    assert segments[-1].end == pytest.approx(len(full_audio) / sr, abs=1e-4)


def test_ffmpeg_compositing_produces_valid_vertical_mp4(tmp_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available")

    # 1. Generate a tiny 2-second synthetic background video (640x360)
    bg = tmp_path / "bg.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(bg),
        ],
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    # 2. Generate a valid transparent card PNG (960x400) via ffmpeg
    card_png = tmp_path / "card-00.png"
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=white@0.95:s=960x400:d=0.1",
            "-frames:v", "1", str(card_png),
        ],
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    # 3. Generate a 1.5s narration wav
    wav = tmp_path / "narration.wav"
    sr = 48_000
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    _write_wav_pcm16(wav, 0.25 * np.sin(2 * np.pi * 440 * t), sr)

    card = card_from_post_dict({"author": "test", "text": "hello"}, tmp_path)
    from threads_extract.video import VideoSegment

    seg = VideoSegment(
        kind="post", shortcode="X", author="test", text="hello",
        voice="Trúc Ly", start=0.0, end=1.5, card=card,
    )
    out = tmp_path / "out.mp4"
    cmd = build_ffmpeg_command(
        ffmpeg=ffmpeg,
        bg_path=bg,
        bg_duration=2.0,
        card_pngs=[(card_png, 960, 400)],
        segments=[seg],
        audio_path=wav,
        out_path=out,
        total_duration=1.5,
        start_offset=0.2,
    )
    subprocess.run(cmd, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert out.is_file() and out.stat().st_size > 10_000
    dur, w, h = probe_video(out)
    assert (w, h) == (VIDEO_WIDTH, VIDEO_HEIGHT)
    assert dur == pytest.approx(1.5, abs=0.2)


def test_web_backgrounds_and_video_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient
    from threads_extract import web

    out_dir = tmp_path / "output"
    bg_dir = tmp_path / "bgs"
    out_dir.mkdir()
    bg_dir.mkdir()

    monkeypatch.setattr(web, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(web, "BACKGROUNDS_DIR", bg_dir)

    client = TestClient(web.app)
    r = client.get("/")
    assert r.status_code == 200
    assert "Generate Video" in r.text

    r = client.get("/api/backgrounds")
    assert r.status_code == 200
    assert r.json()["backgrounds"] == []

    r = client.post(
        "/api/backgrounds/upload",
        files={"file": ("parkour.mp4", b"dummy-video-bytes", "video/mp4")},
    )
    assert r.status_code == 200
    assert r.json()["added"]["name"] == "parkour.mp4"
    assert len(r.json()["backgrounds"]) == 1


@pytest.mark.asyncio
async def test_threads_fetcher_restarts_disconnected_browser():
    from playwright.async_api import Error as PlaywrightError
    from threads_extract.fetcher import ThreadsFetcher

    class _FakePage:
        def __init__(self, should_crash: bool):
            self.should_crash = should_crash

        async def goto(self, *args, **kwargs):
            if self.should_crash:
                raise PlaywrightError("Target page, context or browser has been closed")

        async def wait_for_function(self, *args, **kwargs):
            pass

        async def content(self) -> str:
            return "<html>ok</html>"

    class _FakeContext:
        def __init__(self, should_crash: bool):
            self.should_crash = should_crash

        async def new_page(self):
            return _FakePage(self.should_crash)

        async def close(self):
            pass

    class _FakeBrowser:
        def __init__(self, connected: bool = True, crash_on_goto: bool = False):
            self.connected = connected
            self.crash_on_goto = crash_on_goto
            self.closed = False

        def is_connected(self) -> bool:
            return self.connected

        async def new_context(self, **kwargs):
            if self.crash_on_goto:
                self.connected = False
            return _FakeContext(self.crash_on_goto)

        async def close(self):
            self.closed = True

    fetcher = ThreadsFetcher()
    dead_browser = _FakeBrowser(connected=False)
    crashing_browser = _FakeBrowser(connected=True, crash_on_goto=True)
    healthy_browser = _FakeBrowser(connected=True, crash_on_goto=False)
    queue = [crashing_browser, healthy_browser]
    starts = 0

    async def fake_start():
        nonlocal starts
        starts += 1
        fetcher._browser = queue.pop(0)  # type: ignore[assignment]

    fetcher._browser = dead_browser  # type: ignore[assignment]
    fetcher.start = fake_start  # type: ignore[method-assign]

    # 1. Disconnected browser triggers automatic restart on ensure_browser()
    b1 = await fetcher.ensure_browser()
    assert b1 is crashing_browser
    assert dead_browser.closed is True
    assert starts == 1

    # 2. Mid-load browser crash triggers one automatic restart + retry
    html = await fetcher._load("https://www.threads.com/@a/post/CODE", "CODE")
    assert html == "<html>ok</html>"
    assert fetcher._browser is healthy_browser
    assert starts == 2

