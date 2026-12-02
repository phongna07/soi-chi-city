"""Tests for copyright-free background music management, FFmpeg audio mixing, history migration, and web API."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from threads_extract import web
from threads_extract.backgrounds import probe_video
from threads_extract.card_render import card_from_post_dict
from threads_extract.history import HistoryStore
from threads_extract.music import (
    DEFAULT_MUSIC_VOLUME,
    list_music,
    pick_music,
    resolve_music_file,
    save_uploaded_music,
    validate_music_volume,
)
from threads_extract.tts import Narrator
from threads_extract.video import (
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    VideoResult,
    VideoSegment,
    _write_wav_pcm16,
    build_ffmpeg_command,
)


def test_music_upload_list_pick_and_validation(tmp_path: Path):
    track = save_uploaded_music("Chill TikTok Beat.mp3", b"fake-mp3-bytes", music_dir=tmp_path)
    assert track.name == "chill-tiktok-beat.mp3"
    assert track.label == "Chill Tiktok Beat"
    assert track.to_dict()["url"] == "/api/music/file/chill-tiktok-beat.mp3"
    assert len(list_music(tmp_path)) == 1

    assert pick_music("random", music_dir=tmp_path, auto_download=False) == track.path
    assert pick_music(None, music_dir=tmp_path, auto_download=False) == track.path
    assert pick_music("chill-tiktok-beat.mp3", music_dir=tmp_path, auto_download=False) == track.path
    assert pick_music("chill-tiktok-beat", music_dir=tmp_path, auto_download=False) == track.path
    assert resolve_music_file("chill-tiktok-beat.mp3", music_dir=tmp_path) == track.path

    with pytest.raises(ValueError):
        save_uploaded_music("bad.txt", b"hello", music_dir=tmp_path)
    with pytest.raises(ValueError):
        save_uploaded_music("empty.mp3", b"", music_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        pick_music("../escape.mp3", music_dir=tmp_path, auto_download=False)
    with pytest.raises(FileNotFoundError):
        resolve_music_file("../escape.mp3", music_dir=tmp_path)

    assert validate_music_volume(0.18) == 0.18
    assert validate_music_volume(0) == 0.0
    assert validate_music_volume(1) == 1.0
    with pytest.raises(ValueError):
        validate_music_volume(-0.1)
    with pytest.raises(ValueError):
        validate_music_volume(1.5)


def test_ffmpeg_compositing_with_background_music(tmp_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("ffmpeg/ffprobe not available")

    # 1. Tiny 2s synthetic background video
    bg = tmp_path / "bg.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(bg),
        ],
        check=True,
    )

    # 2. Card PNG
    card_png = tmp_path / "card-00.png"
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=white@0.95:s=960x400:d=0.1",
            "-frames:v", "1", str(card_png),
        ],
        check=True,
    )

    # 3. Silent 2.0s narration WAV so we can prove background music is mixed into output audio!
    sr = 48_000
    narration_wav = tmp_path / "narration.wav"
    _write_wav_pcm16(narration_wav, np.zeros(int(sr * 2.0), dtype=np.float32), sr)

    # 4. 1.0s synthetic music WAV (shorter than video -> exercises looping + loudnorm + fade)
    bgm_wav = tmp_path / "bgm.wav"
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    _write_wav_pcm16(bgm_wav, 0.35 * np.sin(2.0 * np.pi * 220.0 * t), sr)

    card = card_from_post_dict({"author": "test", "text": "hello"}, tmp_path)
    seg = VideoSegment(
        kind="post", shortcode="X", author="test", text="hello",
        voice="Trúc Ly", start=0.0, end=2.0, card=card,
    )
    out = tmp_path / "out_bgm.mp4"
    cmd = build_ffmpeg_command(
        ffmpeg=ffmpeg,
        bg_path=bg,
        bg_duration=2.0,
        card_pngs=[(card_png, 960, 400)],
        segments=[seg],
        audio_path=narration_wav,
        out_path=out,
        total_duration=2.0,
        music_path=bgm_wav,
        music_duration=1.0,
        music_volume=DEFAULT_MUSIC_VOLUME,
    )
    subprocess.run(cmd, check=True)
    assert out.is_file() and out.stat().st_size > 10_000

    dur, w, h = probe_video(out)
    assert (w, h) == (VIDEO_WIDTH, VIDEO_HEIGHT)
    assert dur == pytest.approx(2.0, abs=0.25)

    # Verify stereo audio stream and non-silent signal from the mixed background music
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "json", str(out)],
        capture_output=True, text=True, check=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    assert streams[0]["channels"] == 2

    vol = subprocess.run(
        [ffmpeg, "-i", str(out), "-af", "volumedetect", "-vn", "-sn", "-dn", "-f", "null", "/dev/null"],
        capture_output=True, text=True,
    )
    assert "mean_volume:" in vol.stderr
    # With silent narration + normalized BGM at ~0.18 volume, output should be audible (> -60 dB), not -91 dB silence
    for line in vol.stderr.splitlines():
        if "mean_volume:" in line:
            mean_db = float(line.split("mean_volume:")[1].strip().split()[0])
            assert mean_db > -55.0


def test_history_store_migrates_legacy_db_and_stores_music(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    # Create legacy schema without music / music_volume columns
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE clips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL DEFAULT 'video',
                shortcode TEXT NOT NULL,
                post_url TEXT NOT NULL DEFAULT '',
                author TEXT NOT NULL DEFAULT '',
                author_name TEXT NOT NULL DEFAULT '',
                post_text TEXT NOT NULL DEFAULT '',
                filename TEXT NOT NULL,
                rel_url TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_size INTEGER,
                duration REAL NOT NULL DEFAULT 0.0,
                width INTEGER,
                height INTEGER,
                voice TEXT NOT NULL DEFAULT '',
                comment_voice TEXT NOT NULL DEFAULT '',
                pace REAL NOT NULL DEFAULT 1.1,
                theme TEXT NOT NULL DEFAULT 'light',
                background TEXT NOT NULL DEFAULT '',
                include_ancestors INTEGER NOT NULL DEFAULT 0,
                use_ai INTEGER NOT NULL DEFAULT 0,
                ai_model TEXT,
                reply_shortcodes_json TEXT NOT NULL DEFAULT '[]',
                segments_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO clips (shortcode, filename, rel_url, file_path, created_at)
            VALUES ('OLD1', 'old.mp4', '/output/OLD1/videos/old.mp4', '/tmp/old.mp4', '2026-01-01T00:00:00Z')
            """
        )

    store = HistoryStore(db_path)
    items, total = store.list_clips()
    assert total == 1
    assert items[0].music == ""

    vid_file = tmp_path / "NEW1" / "videos" / "new.mp4"
    vid_file.parent.mkdir(parents=True)
    vid_file.write_bytes(b"mp4")
    vres = VideoResult(
        path=vid_file,
        filename="new.mp4",
        duration=5.0,
        width=1080,
        height=1920,
        voice="Trúc Ly",
        comment_voice="Trúc Ly",
        pace=1.1,
        theme="light",
        background="parkour.mp4",
        segments=[],
        music="lofi-ambient-gold.mp3",
        music_volume=0.18,
    )
    rec = store.record_video(meta={"shortcode": "NEW1", "author": "alice", "text": "hi"}, result=vres)
    assert rec.music == "lofi-ambient-gold.mp3"
    assert rec.music_volume == pytest.approx(0.18)

    found, n = store.list_clips(query="ambient-gold")
    assert n == 1 and found[0].id == rec.id


def test_web_music_endpoints_and_default_enabled_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out_dir = tmp_path / "output"
    bg_dir = tmp_path / "bgs"
    music_dir = tmp_path / "music"
    out_dir.mkdir()
    bg_dir.mkdir()
    music_dir.mkdir()

    monkeypatch.delenv("THREADS_HISTORY_DB", raising=False)
    monkeypatch.setattr(web, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(web, "BACKGROUNDS_DIR", bg_dir)
    monkeypatch.setattr(web, "MUSIC_DIR", music_dir)
    web._HISTORY_STORES.clear()

    post_dir = out_dir / "BGM1"
    post_dir.mkdir()
    (post_dir / "post.json").write_text(
        json.dumps({"shortcode": "BGM1", "author": "tester", "text": "xin chào", "replies": []}),
        encoding="utf-8",
    )

    web.app.state.narrator = Narrator()
    web.app.state.fetcher = None

    captured_calls: list[dict] = []

    async def fake_generate_video(meta_arg, folder, narrator_arg, **kwargs):
        captured_calls.append(dict(kwargs))
        vdir = folder / "videos"
        vdir.mkdir(parents=True, exist_ok=True)
        out_mp4 = vdir / "bgm-clip.mp4"
        out_mp4.write_bytes(b"mp4")
        enabled = kwargs.get("music_enabled", True)
        return VideoResult(
            path=out_mp4,
            filename=out_mp4.name,
            duration=3.0,
            width=1080,
            height=1920,
            voice="Trúc Ly",
            comment_voice="Trúc Ly",
            pace=1.1,
            theme="light",
            background="minecraft-parkour-1.mp4",
            segments=[],
            music="lofi-ambient-gold.mp3" if enabled else None,
            music_volume=kwargs.get("music_volume", DEFAULT_MUSIC_VOLUME) if enabled else 0.0,
        )

    monkeypatch.setattr(web, "generate_video", fake_generate_video)

    client = TestClient(web.app)

    # Studio HTML has background music checkbox enabled by default
    r = client.get("/")
    assert r.status_code == 200
    assert 'id="vidMusicEnabled" checked' in r.text

    # Music list & upload & streaming preview
    r = client.get("/api/music")
    assert r.status_code == 200
    assert r.json()["tracks"] == []

    r = client.post(
        "/api/music/upload",
        files={"file": ("chill-beat.mp3", b"ID3dummy-mp3", "audio/mpeg")},
    )
    assert r.status_code == 200
    assert r.json()["added"]["name"] == "chill-beat.mp3"
    assert len(r.json()["tracks"]) == 1

    r = client.get("/api/music/file/chill-beat.mp3")
    assert r.status_code == 200
    assert r.content == b"ID3dummy-mp3"

    assert client.get("/api/music/file/missing.mp3").status_code == 404

    # /api/video has music_enabled=True by default
    r = client.post("/api/video", json={"shortcode": "BGM1"})
    assert r.status_code == 200
    assert captured_calls[-1]["music_enabled"] is True
    assert captured_calls[-1]["music_volume"] == pytest.approx(DEFAULT_MUSIC_VOLUME)
    assert r.json()["music"] == "lofi-ambient-gold.mp3"

    # /api/video respects music_enabled=False
    r = client.post("/api/video", json={"shortcode": "BGM1", "music_enabled": False})
    assert r.status_code == 200
    assert captured_calls[-1]["music_enabled"] is False
    assert r.json()["music"] is None


@pytest.mark.asyncio
async def test_generate_video_passes_randomized_music_start_offset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from threads_extract import video as video_mod

    folder = tmp_path / "OFF1"
    folder.mkdir()
    bg_file = tmp_path / "bg.mp4"
    bg_file.write_bytes(b"bg")
    bgm_file = tmp_path / "bgm.mp3"
    bgm_file.write_bytes(b"bgm")
    card_png = tmp_path / "card.png"
    card_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

    monkeypatch.setattr(video_mod.shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)
    monkeypatch.setattr(video_mod, "pick_background", lambda *a, **kw: bg_file)
    monkeypatch.setattr(video_mod, "probe_video", lambda p: (60.0, 1080, 1920))
    monkeypatch.setattr(video_mod, "pick_music", lambda *a, **kw: bgm_file)
    monkeypatch.setattr(video_mod, "probe_audio", lambda p: 120.0)
    monkeypatch.setattr(video_mod.random, "uniform", lambda a, b: 17.5)

    async def fake_render_cards(cards, out_dir, **kw):
        return [(card_png, 960, 400) for _ in cards]

    monkeypatch.setattr(video_mod, "render_cards_png", fake_render_cards)

    captured_cmd_kwargs: dict = {}
    orig_build = video_mod.build_ffmpeg_command

    def spy_build(**kwargs):
        captured_cmd_kwargs.update(kwargs)
        return orig_build(**kwargs)

    monkeypatch.setattr(video_mod, "build_ffmpeg_command", spy_build)

    def fake_run(cmd, **kw):
        Path(cmd[-1]).write_bytes(b"mp4data")

        class _Proc:
            returncode = 0
            stdout = ""
            stderr = ""

        return _Proc()

    monkeypatch.setattr(video_mod.subprocess, "run", fake_run)

    class _FakeVieneu:
        sample_rate = 48_000
        _default_voice = "Trúc Ly"

        def resolve_voice_name(self, name):
            return "Trúc Ly"

        def infer(self, text, voice):
            return np.zeros(48_000, dtype=np.float32)

    narrator = Narrator()
    narrator._tts = _FakeVieneu()

    res = await video_mod.generate_video(
        {"shortcode": "OFF1", "author": "alice", "text": "xin chào", "replies": []},
        folder,
        narrator,
        pace=1.0,
        music_enabled=True,
        music="bgm.mp3",
    )
    assert res.music == "bgm.mp3"
    assert captured_cmd_kwargs["music_start_offset"] == pytest.approx(17.5)

    cmd = orig_build(**captured_cmd_kwargs)
    bgm_idx = cmd.index(str(bgm_file))
    assert cmd[bgm_idx - 3 : bgm_idx] == ["-ss", "17.500", "-i"]
