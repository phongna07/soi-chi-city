"""Tests for local SQLite clip history and custom comment ordering in videos."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from threads_extract import web
from threads_extract.card_render import card_from_post_dict
from threads_extract.cli import resolve_comment_order
from threads_extract.history import HistoryStore
from threads_extract.normalizer import NormalizeResult
from threads_extract.tts import Narrator
from threads_extract.video import VideoResult, VideoSegment, _synthesize_timeline, select_entries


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
        t = np.linspace(0.0, 0.4, int(self.sample_rate * 0.4), endpoint=False, dtype=np.float32)
        return (0.2 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    def save(self, audio, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"RIFFWAVE")


def _sample_meta() -> dict:
    return {
        "shortcode": "POST123",
        "url": "https://www.threads.com/@op_author/post/POST123",
        "author": "op_author",
        "author_name": "OP Author",
        "text": "bài viết chính",
        "like_count": 120,
        "reply_count": 3,
        "ancestors": [],
        "replies": [
            {"shortcode": "R1", "author": "alice", "text": "bình luận một", "like_count": 10},
            {"shortcode": "R2", "author": "bob", "text": "bình luận hai", "like_count": 90},
            {"shortcode": "R3", "author": "charlie", "text": "bình luận ba", "like_count": 30},
        ],
    }


def test_select_entries_and_tts_respect_arranged_comment_order(tmp_path: Path):
    meta = _sample_meta()

    # Custom order: R3 first, then R1, then R2 (with duplicate R1 ignored)
    items = select_entries(
        meta,
        tmp_path,
        include_ancestors=False,
        reply_shortcodes=["R3", "R1", "R3", "R2"],
    )
    assert [k for k, _, _ in items] == ["post", "reply", "reply", "reply"]
    assert [e["shortcode"] for _, e, _ in items] == ["POST123", "R3", "R1", "R2"]
    assert [c.badge_label for _, _, c in items] == [None, "Comment 1/3", "Comment 2/3", "Comment 3/3"]

    narrator = Narrator()
    fake = _FakeVieneu()
    narrator._tts = fake

    segments, _audio, _sr, main_v, comment_v = _synthesize_timeline(
        narrator,
        items,
        voice="Trúc Ly",
        comment_voice="Hải Đăng",
        pace=1.0,
        expand_slang=True,
    )
    assert main_v == "Trúc Ly"
    assert comment_v == "Hải Đăng"
    # Visual segments AND TTS calls must follow exact arranged order: Post -> R3 -> R1 -> R2
    assert [s.shortcode for s in segments] == ["POST123", "R3", "R1", "R2"]
    assert [s.author for s in segments] == ["op_author", "charlie", "alice", "bob"]
    assert [text for text, _ in fake.calls] == [
        "bài viết chính.",
        "bình luận ba.",
        "bình luận một.",
        "bình luận hai.",
    ]
    assert [voice for _, voice in fake.calls] == ["Trúc Ly", "Hải Đăng", "Hải Đăng", "Hải Đăng"]
    # Timestamps strictly increasing in arranged order
    assert segments[0].start < segments[1].start < segments[2].start < segments[3].start


def test_cli_resolve_comment_order():
    replies = _sample_meta()["replies"]
    assert resolve_comment_order(replies, "3,1,2") == ["R3", "R1", "R2"]
    assert resolve_comment_order(replies, "R2, 1, R2") == ["R2", "R1"]
    assert resolve_comment_order(replies, "") == []

    with pytest.raises(ValueError, match="out of range"):
        resolve_comment_order(replies, "5")
    with pytest.raises(ValueError, match="Unknown comment selector"):
        resolve_comment_order(replies, "NOPE")


def test_history_store_crud_search_persistence_and_delete(tmp_path: Path):
    out_dir = tmp_path / "output"
    db_path = out_dir / "history.db"
    vid_file = out_dir / "POST123" / "videos" / "clip-1.mp4"
    aud_file = out_dir / "POST123" / "voices" / "truc-ly.wav"
    outside_file = tmp_path / "outside.mp4"
    vid_file.parent.mkdir(parents=True, exist_ok=True)
    aud_file.parent.mkdir(parents=True, exist_ok=True)
    vid_file.write_bytes(b"0" * 2048)
    aud_file.write_bytes(b"1" * 512)
    outside_file.write_bytes(b"keep-me")

    store = HistoryStore(db_path)
    meta = _sample_meta()

    card = card_from_post_dict(meta, out_dir / "POST123")
    seg_post = VideoSegment(kind="post", shortcode="POST123", author="op_author", text="bài viết chính", voice="Trúc Ly", start=0.0, end=2.0, card=card)
    seg_r3 = VideoSegment(kind="reply", shortcode="R3", author="charlie", text="bình luận ba", voice="Hải Đăng", start=2.0, end=4.0, card=card)
    seg_r1 = VideoSegment(kind="reply", shortcode="R1", author="alice", text="bình luận một", voice="Hải Đăng", start=4.0, end=6.0, card=card)
    vres = VideoResult(
        path=vid_file,
        filename=vid_file.name,
        duration=6.0,
        width=1080,
        height=1920,
        voice="Trúc Ly",
        comment_voice="Hải Đăng",
        pace=1.1,
        theme="dark",
        background="parkour.mp4",
        segments=[seg_post, seg_r3, seg_r1],
    )

    rec_v = store.record_video(
        meta=meta,
        result=vres,
        include_ancestors=False,
        reply_shortcodes=["R3", "R1"],
        use_ai=True,
        ai_model="qwen3.5:9b",
    )
    rec_a = store.record_audio(
        meta=meta,
        path=aud_file,
        url="/output/POST123/voices/truc-ly.wav",
        voice="Trúc Ly",
        pace=1.1,
        duration=2.5,
    )

    # Reopen from disk to verify persistence in SQLite
    reopened = HistoryStore(db_path)
    assert reopened.counts() == {"all": 2, "video": 1, "audio": 1}

    all_items, total = reopened.list_clips()
    assert total == 2
    assert {r.id for r in all_items} == {rec_v.id, rec_a.id}

    vids, vtotal = reopened.list_clips(kind="video")
    assert vtotal == 1
    assert vids[0].reply_shortcodes == ["R3", "R1"]
    assert [s["shortcode"] for s in vids[0].segments] == ["POST123", "R3", "R1"]
    assert vids[0].use_ai is True
    assert vids[0].ai_model == "qwen3.5:9b"
    assert vids[0].file_size == 2048

    # Search filtering
    found, ftotal = reopened.list_clips(query="parkour")
    assert ftotal == 1 and found[0].id == rec_v.id
    found_author, _ = reopened.list_clips(query="op_author")
    assert len(found_author) == 2

    # Delete audio entry without deleting file
    assert reopened.delete(rec_a.id, delete_file=False, allowed_root=out_dir) is True
    assert aud_file.is_file()
    assert reopened.get(rec_a.id) is None

    # Delete video entry WITH delete_file=True removes file inside allowed_root
    assert reopened.delete(rec_v.id, delete_file=True, allowed_root=out_dir) is True
    assert not vid_file.exists()

    # Safety: refuse to unlink a file outside allowed_root
    rec_out = reopened.add(
        kind="video",
        shortcode="OUT",
        filename="outside.mp4",
        url="/output/OUT/videos/outside.mp4",
        path=outside_file,
    )
    assert reopened.delete(rec_out.id, delete_file=True, allowed_root=out_dir) is True
    assert outside_file.is_file()


def test_history_store_import_existing_idempotent(tmp_path: Path):
    out_dir = tmp_path / "output"
    post_dir = out_dir / "ABC99"
    vids_dir = post_dir / "videos"
    vids_dir.mkdir(parents=True)
    (post_dir / "post.json").write_text(
        json.dumps({"shortcode": "ABC99", "author": "someone", "text": "hello world", "url": "https://threads.com/@someone/post/ABC99"}),
        encoding="utf-8",
    )
    mp4 = vids_dir / "truc-ly-2c-dark-12345.mp4"
    mp4.write_bytes(b"fake-mp4-data")

    store = HistoryStore(out_dir / "history.db")
    assert store.import_existing(out_dir) == 1
    assert store.import_existing(out_dir) == 0  # idempotent

    items, total = store.list_clips()
    assert total == 1
    assert items[0].shortcode == "ABC99"
    assert items[0].author == "someone"
    assert items[0].theme == "dark"
    assert items[0].url == "/output/ABC99/videos/truc-ly-2c-dark-12345.mp4"


def test_web_history_posts_and_ordered_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out_dir = tmp_path / "output"
    bg_dir = tmp_path / "bgs"
    out_dir.mkdir()
    bg_dir.mkdir()

    monkeypatch.delenv("THREADS_HISTORY_DB", raising=False)
    monkeypatch.setattr(web, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(web, "BACKGROUNDS_DIR", bg_dir)
    web._HISTORY_STORES.clear()

    meta = _sample_meta()
    post_dir = out_dir / meta["shortcode"]
    post_dir.mkdir(parents=True)
    (post_dir / "post.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    # Fake narrator on app.state
    narrator = Narrator()
    narrator._tts = _FakeVieneu()
    web.app.state.narrator = narrator
    web.app.state.fetcher = None

    # Mock generate_video so we don't need Playwright/ffmpeg here, while verifying ordered reply_shortcodes
    captured_order: list[str] = []

    async def fake_generate_video(meta_arg, folder, narrator_arg, **kwargs):
        codes = list(kwargs.get("reply_shortcodes") or [])
        captured_order.extend(codes)
        vdir = folder / "videos"
        vdir.mkdir(parents=True, exist_ok=True)
        out_mp4 = vdir / "test-clip.mp4"
        out_mp4.write_bytes(b"mp4bytes")
        card = card_from_post_dict(meta_arg, folder)
        by_code = {r["shortcode"]: r for r in meta_arg["replies"]}
        segs = [
            VideoSegment(kind="post", shortcode=meta_arg["shortcode"], author=meta_arg["author"], text=meta_arg["text"], voice="Trúc Ly", start=0.0, end=1.0, card=card)
        ]
        t = 1.0
        for code in codes:
            rep = by_code[code]
            segs.append(VideoSegment(kind="reply", shortcode=code, author=rep["author"], text=rep["text"], voice="Hải Đăng", start=t, end=t + 1.0, card=card))
            t += 1.0
        return VideoResult(
            path=out_mp4,
            filename=out_mp4.name,
            duration=t,
            width=1080,
            height=1920,
            voice="Trúc Ly",
            comment_voice="Hải Đăng",
            pace=1.1,
            theme=kwargs.get("theme", "light"),
            background="minecraft-parkour-1.mp4",
            segments=segs,
        )

    monkeypatch.setattr(web, "generate_video", fake_generate_video)

    client = TestClient(web.app)

    # 1. Index page has History tab & comment order UI
    r = client.get("/")
    assert r.status_code == 200
    assert "Speaking & Video Order" in r.text
    assert "tabHistory" in r.text

    # 2. Saved post endpoint loads post.json
    r = client.get("/api/posts/POST123")
    assert r.status_code == 200
    assert r.json()["author"] == "op_author"
    assert client.get("/api/posts/MISSING").status_code == 404

    # 3. /api/normalize preserves custom comment order & deduplicates
    def fake_norm(text, *, context=None, model=None, client=None):
        return NormalizeResult(raw=text, normalized=f"NORM:{text}", model="qwen3.5:9b", elapsed_s=0.1, eval_tokens=12)

    monkeypatch.setattr(web, "normalize_text_ai_detailed", fake_norm)
    r = client.post(
        "/api/normalize",
        json={"shortcode": "POST123", "include_replies": True, "reply_shortcodes": ["R3", "R1", "R3"]},
    )
    assert r.status_code == 200
    items = r.json()["items"]
    assert [it["shortcode"] for it in items] == ["POST123", "R3", "R1"]

    # 4. /api/video saves to SQLite history with ordered reply_shortcodes
    r = client.post(
        "/api/video",
        json={
            "shortcode": "POST123",
            "voice": "Trúc Ly",
            "comment_voice": "Hải Đăng",
            "reply_shortcodes": ["R3", "R1", "R2"],
            "theme": "dark",
            "use_ai": True,
        },
    )
    assert r.status_code == 200
    vdata = r.json()
    assert captured_order == ["R3", "R1", "R2"]
    assert vdata["reply_shortcodes"] == ["R3", "R1", "R2"]
    assert vdata["download_url"] == "/api/download/POST123/videos/test-clip.mp4"
    assert isinstance(vdata["history_id"], int)

    # 4b. /api/download serves video with attachment + octet-stream + nosniff (iOS Safari fix)
    r_dl = client.get(vdata["download_url"])
    assert r_dl.status_code == 200
    assert r_dl.content == b"mp4bytes"
    assert r_dl.headers["content-type"] == "application/octet-stream"
    assert 'attachment; filename="test-clip.mp4"' in r_dl.headers["content-disposition"]
    assert r_dl.headers["x-content-type-options"] == "nosniff"
    assert r_dl.headers["cache-control"] == "no-store"

    r_head = client.head(vdata["download_url"])
    assert r_head.status_code == 200
    assert r_head.headers["content-type"] == "application/octet-stream"
    assert 'attachment; filename="test-clip.mp4"' in r_head.headers["content-disposition"]

    # Security: refuse DB, JSON, missing files, and path traversal / escaping symlinks
    assert client.get("/api/download/history.db").status_code == 404
    assert client.get("/api/download/POST123/post.json").status_code == 404
    assert client.get("/api/download/POST123/videos/missing.mp4").status_code == 404
    assert client.get("/api/download/../../etc/passwd").status_code == 404
    secret_mp4 = tmp_path / "secret.mp4"
    secret_mp4.write_bytes(b"secret")
    escape_link = post_dir / "videos" / "escape.mp4"
    escape_link.symlink_to(secret_mp4)
    assert client.get("/api/download/POST123/videos/escape.mp4").status_code == 404
    escape_link.unlink()

    # 5. /api/speak also records audio clip to SQLite history and exposes download_url
    r = client.post("/api/speak", json={"shortcode": "POST123", "voice": "Trúc Ly", "pace": 1.0})
    assert r.status_code == 200
    sdata = r.json()
    assert isinstance(sdata["history_id"], int)
    assert sdata["download_url"].startswith("/api/download/POST123/voices/")
    r_wav = client.get(sdata["download_url"])
    assert r_wav.status_code == 200
    assert r_wav.content == b"RIFFWAVE"
    assert r_wav.headers["content-type"] == "application/octet-stream"
    assert "attachment;" in r_wav.headers["content-disposition"]

    # 6. /api/history lists both clips with accurate counts & metadata
    r = client.get("/api/history")
    assert r.status_code == 200
    hdata = r.json()
    assert hdata["total"] == 2
    assert hdata["counts"] == {"all": 2, "video": 1, "audio": 1}

    r_vid = client.get("/api/history?kind=video")
    assert r_vid.status_code == 200
    v_entry = r_vid.json()["items"][0]
    assert v_entry["id"] == vdata["history_id"]
    assert v_entry["download_url"] == "/api/download/POST123/videos/test-clip.mp4"
    assert v_entry["reply_shortcodes"] == ["R3", "R1", "R2"]
    assert v_entry["file_exists"] is True
    assert v_entry["post_available"] is True

    # 7. GET single item + DELETE with file removal
    r_one = client.get(f"/api/history/{vdata['history_id']}")
    assert r_one.status_code == 200
    assert r_one.json()["filename"] == "test-clip.mp4"

    r_del = client.delete(f"/api/history/{vdata['history_id']}?delete_file=true")
    assert r_del.status_code == 200
    assert r_del.json()["counts"] == {"all": 1, "video": 0, "audio": 1}
    assert not (post_dir / "videos" / "test-clip.mp4").exists()
    assert client.get(f"/api/history/{vdata['history_id']}").status_code == 404

    # 8. /api/history/sync imports an untracked MP4 placed on disk
    untracked = post_dir / "videos" / "manual-clip-light-99999.mp4"
    untracked.parent.mkdir(parents=True, exist_ok=True)
    untracked.write_bytes(b"manual-mp4")
    r_sync = client.post("/api/history/sync")
    assert r_sync.status_code == 200
    assert r_sync.json()["added"] == 1
    assert r_sync.json()["counts"] == {"all": 2, "video": 1, "audio": 1}
