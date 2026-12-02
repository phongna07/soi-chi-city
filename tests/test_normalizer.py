"""Offline tests for AI text normalization (Ollama / Qwen3.5-9B) and TTS/video/web integration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from threads_extract.normalizer import (
    AINormalizerError,
    SYSTEM_PROMPT,
    check_ollama_status,
    clean_tts_output,
    normalize_text_ai,
    normalize_text_ai_detailed,
    ollama_base_url,
)
from threads_extract.tts import Narrator, prepare_text_for_tts
from threads_extract.video import _synthesize_timeline, select_entries


def test_system_prompt_preserves_common_english_terms():
    assert "KHÔNG dịch" in SYSTEM_PROMPT
    assert "viết app" in SYSTEM_PROMPT
    assert "shop online" in SYSTEM_PROMPT
    assert "VIỆT HÓA TỪ TIẾNG ANH" not in SYSTEM_PROMPT


def test_ollama_base_url_normalizes_scheme():
    assert ollama_base_url("127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert ollama_base_url("http://localhost:11434/") == "http://localhost:11434"
    assert ollama_base_url("https://ollama.example.com/") == "https://ollama.example.com"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('"Tao đang nghe cái gì vậy?"', "Tao đang nghe cái gì vậy?"),
        ("Chuẩn hóa: Ê tụi bây ơi, cho tao hỏi ké 😩😩", "Ê tụi bây ơi, cho tao hỏi ké."),
        ("```text\nXin chào mọi người :))\n```", "Xin chào mọi người."),
        ("**Đoạn 1**\nĐoạn 2", "Đoạn 1. Đoạn 2."),
        ("T còn đi lần đầu đây", "Tao còn đi lần đầu đây."),
        ("   ", ""),
    ],
)
def test_clean_tts_output(raw: str, expected: str):
    assert clean_tts_output(raw) == expected


def test_normalize_text_ai_uses_ollama_chat_payload_with_think_false():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Tao đang nghe cái gì vậy?"},
                "eval_count": 9,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = normalize_text_ai_detailed(
        "T dg nghe cái j v:)",
        context="bài đăng gốc",
        model="qwen3.5:9b",
        base_url="http://127.0.0.1:11434",
        client=client,
    )
    assert res.normalized == "Tao đang nghe cái gì vậy?"
    assert res.eval_tokens == 9
    assert res.model == "qwen3.5:9b"
    assert captured[0]["think"] is False
    assert captured[0]["stream"] is False
    assert "bài đăng gốc" in captured[0]["messages"][1]["content"]


def test_prepare_text_for_tts_falls_back_to_regex_when_ollama_fails(monkeypatch: pytest.MonkeyPatch):
    def fake_fail(*args, **kwargs):
        raise AINormalizerError("connection refused")

    monkeypatch.setattr("threads_extract.normalizer.normalize_text_ai", fake_fail)
    out = prepare_text_for_tts("t đi r :)))", use_ai=True, ai_fallback=True)
    assert out == "tao đi rồi."

    with pytest.raises(AINormalizerError):
        prepare_text_for_tts("t đi r", use_ai=True, ai_fallback=False)


def test_check_ollama_status_reports_installed_model(monkeypatch: pytest.MonkeyPatch):
    def fake_get(url: str, timeout: float = 3.0):
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen3.5:9b"}, {"name": "bge-m3:latest"}]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    st = check_ollama_status(model="qwen3.5:9b", base_url="http://127.0.0.1:11434")
    assert st["available"] is True
    assert st["model_ready"] is True
    assert st["error"] is None

    st_missing = check_ollama_status(model="other:7b", base_url="http://127.0.0.1:11434")
    assert st_missing["available"] is True
    assert st_missing["model_ready"] is False
    assert "ollama pull other:7b" in st_missing["error"]


class _FakeVieneu:
    sample_rate = 48_000
    _default_voice = "Trúc Ly"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self._presets = {"Trúc Ly": {"description": "Nữ · Bắc"}}

    def resolve_voice_name(self, name: str | None) -> str | None:
        return name if name in self._presets else None

    def infer(self, text: str, voice: str):
        self.calls.append((text, voice))
        t = np.linspace(0.0, 0.5, int(self.sample_rate * 0.5), endpoint=False, dtype=np.float32)
        return (0.2 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    def save(self, audio, path):
        path.write_bytes(b"RIFF")


def test_video_timeline_passes_post_context_to_ai_normalizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seen: list[tuple[str, str | None]] = []

    def fake_norm(text: str, *, context: str | None = None, model: str | None = None, **kw) -> str:
        seen.append((text, context))
        return "Tao đi hẹn hò." if context is None else "Tao đang nghe cái gì vậy?"

    monkeypatch.setattr("threads_extract.normalizer.normalize_text_ai", fake_norm)

    meta = {
        "shortcode": "P1",
        "author": "op",
        "text": "t đi date",
        "replies": [{"shortcode": "R1", "author": "u1", "text": "T dg nghe cái j v:)"}],
    }
    items = select_entries(meta, tmp_path, reply_shortcodes=["R1"])
    narrator = Narrator()
    fake_tts = _FakeVieneu()
    narrator._tts = fake_tts

    segments, _, _, _, _ = _synthesize_timeline(
        narrator,
        items,
        voice="Trúc Ly",
        comment_voice=None,
        pace=1.0,
        expand_slang=True,
        use_ai=True,
        ai_model="qwen3.5:9b",
    )
    assert seen == [("t đi date", None), ("T dg nghe cái j v:)", "t đi date")]
    assert [s.spoken_text for s in segments] == ["Tao đi hẹn hò.", "Tao đang nghe cái gì vậy?"]
    assert [c[0] for c in fake_tts.calls] == ["Tao đi hẹn hò.", "Tao đang nghe cái gì vậy?"]


def test_web_ai_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient
    from threads_extract import web
    from threads_extract.normalizer import NormalizeResult

    monkeypatch.setattr(web, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(
        web,
        "check_ollama_status",
        lambda model=None: {
            "available": True,
            "model_ready": True,
            "model": model or "qwen3.5:9b",
            "base_url": "http://127.0.0.1:11434",
            "installed_models": ["qwen3.5:9b"],
            "error": None,
        },
    )
    monkeypatch.setattr(
        web,
        "normalize_text_ai_detailed",
        lambda text, context=None, model=None, client=None: NormalizeResult(
            raw=text,
            normalized="Tao đang nghe cái gì vậy?",
            model=model or "qwen3.5:9b",
            elapsed_s=1.2,
            eval_tokens=8,
        ),
    )

    client = TestClient(web.app)
    r = client.get("/api/ai/status")
    assert r.status_code == 200
    assert r.json()["model_ready"] is True

    r = client.post("/api/normalize", json={"text": "T dg nghe cái j v:)"})
    assert r.status_code == 200
    data = r.json()
    assert data["model"] == "qwen3.5:9b"
    assert data["items"][0]["normalized"] == "Tao đang nghe cái gì vậy?"


def test_video_timeline_uses_custom_scripts_and_reuses_single_http_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seen_clients: list[object] = []
    seen_texts: list[str] = []

    def fake_norm(text: str, *, context: str | None = None, model: str | None = None, client=None, **kw) -> str:
        seen_clients.append(client)
        seen_texts.append(text)
        return f"AI:{text}"

    monkeypatch.setattr("threads_extract.normalizer.normalize_text_ai", fake_norm)

    meta = {
        "shortcode": "P1",
        "author": "op",
        "text": "t đi date",
        "replies": [
            {"shortcode": "R1", "author": "u1", "text": "cmt 1"},
            {"shortcode": "R2", "author": "u2", "text": "cmt 2"},
        ],
    }
    items = select_entries(meta, tmp_path, reply_shortcodes=["R1", "R2"])
    narrator = Narrator()
    fake_tts = _FakeVieneu()
    narrator._tts = fake_tts

    segments, _, _, _, _ = _synthesize_timeline(
        narrator,
        items,
        voice="Trúc Ly",
        comment_voice=None,
        pace=1.0,
        expand_slang=True,
        use_ai=True,
        custom_scripts={"post:P1": "Tao đã chỉnh tay kịch bản bài chính."},
    )
    # Post used custom script directly (not sent to Ollama); R1 & R2 shared one httpx.Client
    assert seen_texts == ["cmt 1", "cmt 2"]
    assert len(seen_clients) == 2
    assert isinstance(seen_clients[0], httpx.Client)
    assert seen_clients[0] is seen_clients[1]
    assert [s.spoken_text for s in segments] == [
        "Tao đã chỉnh tay kịch bản bài chính.",
        "AI:cmt 1",
        "AI:cmt 2",
    ]


def test_web_normalize_supports_ancestors_and_video_forwards_custom_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient
    from threads_extract import web
    from threads_extract.normalizer import NormalizeResult
    from threads_extract.video import VideoResult

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    monkeypatch.delenv("THREADS_HISTORY_DB", raising=False)
    monkeypatch.setattr(web, "OUTPUT_DIR", out_dir)
    web._HISTORY_STORES.clear()

    post_dir = out_dir / "P99"
    post_dir.mkdir()
    (post_dir / "post.json").write_text(
        json.dumps(
            {
                "shortcode": "P99",
                "author": "op",
                "text": "bài chính",
                "ancestors": [{"shortcode": "A1", "author": "root", "text": "bài gốc"}],
                "replies": [{"shortcode": "R1", "author": "c1", "text": "bình luận"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        web,
        "normalize_text_ai_detailed",
        lambda text, context=None, model=None, client=None: NormalizeResult(
            raw=text, normalized=f"OK:{text}", model="qwen3.5:9b", elapsed_s=0.1, eval_tokens=5
        ),
    )

    captured: dict = {}

    async def fake_generate_video(meta_arg, folder, narrator_arg, **kwargs):
        captured.update(kwargs)
        vdir = folder / "videos"
        vdir.mkdir(parents=True, exist_ok=True)
        mp4 = vdir / "out.mp4"
        mp4.write_bytes(b"mp4")
        return VideoResult(
            path=mp4,
            filename=mp4.name,
            duration=2.0,
            width=1080,
            height=1920,
            voice="Trúc Ly",
            comment_voice="Trúc Ly",
            pace=1.1,
            theme="light",
            background="bg.mp4",
            segments=[],
        )

    web.app.state.narrator = Narrator()
    web.app.state.fetcher = None
    monkeypatch.setattr(web, "generate_video", fake_generate_video)

    client = TestClient(web.app)
    r = client.post(
        "/api/normalize",
        json={"shortcode": "P99", "include_ancestors": True, "include_replies": True, "reply_shortcodes": ["R1"]},
    )
    assert r.status_code == 200
    assert [(it["kind"], it["shortcode"]) for it in r.json()["items"]] == [
        ("ancestor", "A1"),
        ("post", "P99"),
        ("reply", "R1"),
    ]

    r = client.post(
        "/api/video",
        json={
            "shortcode": "P99",
            "use_ai": True,
            "custom_scripts": {"post:P99": "Kịch bản đã sửa"},
        },
    )
    assert r.status_code == 200
    assert captured["custom_scripts"] == {"post:P99": "Kịch bản đã sửa"}
