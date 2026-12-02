"""Offline tests for read-aloud. The VieNeu model itself is never loaded here."""

import math
from pathlib import Path

import numpy as np
import pytest

from threads_extract.parser import ThreadPost
from threads_extract.tts import (
    DEFAULT_PACE,
    DEFAULT_VOICE,
    Narrator,
    _atempo_chain,
    change_pace,
    post_script,
    prepare_text,
    slug,
    validate_pace,
)
from threads_extract.web import SpeakRequest


def _post(text: str, **kw) -> ThreadPost:
    return ThreadPost(shortcode="X", url="u", author="a", author_name=None, text=text, taken_at=None, **kw)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("t check var cả lò nhà nó r", "tao check var cả lò nhà nó rồi."),
        ("nma chắc th này n vớ vẩn", "nhưng mà chắc thằng này nó vớ vẩn."),
        ("đáng sợ vl", "đáng sợ vê lờ."),
        ("Ko đc đâu mng", "không được đâu mọi người."),
        # not slang: part of a word, a number unit, a mention or a hashtag
        ("expert 50k @t #r", "expert 50k @t #r."),
    ],
)
def test_prepare_text_expands_slang(raw, expected):
    assert prepare_text(raw) == expected


def test_prepare_text_strips_links_and_emoticons_and_joins_lines():
    raw = "mới mua claude pro :)))\n\nxem https://example.com/x đi =))\nhay ghê!"
    assert prepare_text(raw) == "mới mua claude pro. xem đi. hay ghê!"


def test_prepare_text_strips_unicode_emojis():
    raw = "ê tụi bây ơi 😩😩 đi chơi 🔥🚀 không ❤️?"
    assert prepare_text(raw) == "ê tụi bây ơi đi chơi không?"


def test_prepare_text_can_keep_slang():
    assert prepare_text("t đi r", expand_slang=False) == "t đi r."


def test_post_script_reads_reply_or_whole_thread():
    root, mid = _post("gốc"), _post("")
    reply = _post("trả lời", ancestors=[root, mid])
    assert post_script(reply) == "trả lời"
    assert post_script(reply, include_thread=True) == "gốc\ntrả lời"


def test_slug():
    assert slug("Hải Đăng") == "hai-dang"
    assert slug("Thiền Tâm Đức") == "thien-tam-duc"
    assert slug("Adam bựa") == "adam-bua"
    assert slug("Trúc Ly") == "truc-ly"


def test_defaults():
    assert DEFAULT_VOICE == "Trúc Ly"
    assert DEFAULT_PACE == 1.1
    req = SpeakRequest(shortcode="ABC")
    assert req.voice is None
    assert req.pace == 1.1


@pytest.mark.parametrize("bad", [0, -1, 0.1, 5.0, math.nan, math.inf, "fast"])
def test_validate_pace_rejects_invalid(bad):
    with pytest.raises(ValueError):
        validate_pace(bad)


def test_atempo_chain():
    assert _atempo_chain(1.1) == "atempo=1.1"
    assert _atempo_chain(2.5) == "atempo=2.0,atempo=1.25"
    assert _atempo_chain(0.4) == "atempo=0.5,atempo=0.8"


def test_change_pace_keeps_audio_at_1x_and_speeds_up_at_1_1x():
    sr = 48_000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    same = change_pace(sine, sr, 1.0)
    assert same is sine

    faster = change_pace(sine, sr, 1.1)
    assert faster.dtype == np.float32
    assert len(faster) / sr == pytest.approx(1.0 / 1.1, abs=0.05)


class _FakeVieneu:
    sample_rate = 48_000
    _default_voice = "Hải Đăng"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.saved: list[tuple[Path, int]] = []
        self._presets = {
            "Hải Đăng": {"description": "Nam · Bắc", "gender": "male", "region": "north", "featured": 5},
            "Trúc Ly": {"description": "Nữ · Bắc", "gender": "female", "region": "north", "featured": 2},
        }

    def resolve_voice_name(self, name: str | None) -> str | None:
        return name if name in self._presets else None

    def list_preset_voices(self):
        return [(v["description"], k) for k, v in self._presets.items()]

    def get_preset_voice(self, name: str):
        return self._presets[name]

    def infer(self, text: str, voice: str):
        self.calls.append((text, voice))
        t = np.linspace(0.0, 1.0, self.sample_rate, endpoint=False, dtype=np.float32)
        return (0.4 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    def save(self, audio: np.ndarray, path: Path) -> None:
        self.saved.append((path, len(audio)))
        path.write_bytes(b"RIFF")


def test_narrator_defaults_to_truc_ly_and_1_1x(tmp_path: Path):
    fake = _FakeVieneu()
    narrator = Narrator()
    narrator._tts = fake

    assert narrator.default_voice == "Trúc Ly"
    assert narrator.default_pace == 1.1
    assert narrator.resolve(None) == "Trúc Ly"
    assert narrator.resolve("") == "Trúc Ly"
    assert narrator.resolve("default") == "Trúc Ly"
    assert narrator.resolve("Hải Đăng") == "Hải Đăng"

    out_default = tmp_path / "default.wav"
    secs_default = narrator.synthesize("xin chào", None, out_default)
    assert fake.calls[-1] == ("xin chào.", "Trúc Ly")
    assert secs_default == pytest.approx(1.0 / 1.1, abs=0.05)

    out_normal = tmp_path / "normal.wav"
    secs_normal = narrator.synthesize("xin chào", "Trúc Ly", out_normal, pace=1.0)
    assert secs_normal == pytest.approx(1.0, abs=1e-4)

    results = narrator.read_post(_post("một bài viết"), tmp_path)
    assert len(results) == 1
    voice_name, path, secs = results[0]
    assert voice_name == "Trúc Ly"
    assert path == tmp_path / "voices" / "truc-ly.wav"
    assert secs == pytest.approx(1.0 / 1.1, abs=0.05)


def test_web_voices_and_speak_use_project_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import json
    from threads_extract import web

    fake = _FakeVieneu()
    narrator = Narrator()
    narrator._tts = fake
    monkeypatch.setattr(web, "OUTPUT_DIR", tmp_path)
    web.app.state.narrator = narrator

    v = web.voices()
    assert v["default"] == "Trúc Ly"
    assert v["default_pace"] == 1.1

    post_dir = tmp_path / "ABC"
    post_dir.mkdir()
    (post_dir / "post.json").write_text(json.dumps({"text": "xin chào", "ancestors": []}), encoding="utf-8")

    res = web.speak(SpeakRequest(shortcode="ABC"))
    assert res["voice"] == "Trúc Ly"
    assert res["pace"] == 1.1
    assert res["url"] == "/output/ABC/voices/truc-ly.wav"
    assert res["seconds"] == pytest.approx(round(1.0 / 1.1, 1), abs=0.1)

    # Subsequent calls with different pace, AI mode, or repeated defaults must NOT overwrite earlier wav files
    res_repeat = web.speak(SpeakRequest(shortcode="ABC"))
    assert res_repeat["url"] == "/output/ABC/voices/truc-ly-2.wav"

    res_fast = web.speak(SpeakRequest(shortcode="ABC", pace=1.3))
    assert res_fast["url"] == "/output/ABC/voices/truc-ly-1.3x.wav"

    res_ai = web.speak(SpeakRequest(shortcode="ABC", use_ai=True))
    assert res_ai["url"] == "/output/ABC/voices/truc-ly-ai.wav"

    assert len({res["url"], res_repeat["url"], res_fast["url"], res_ai["url"]}) == 4
    for u in (res["url"], res_repeat["url"], res_fast["url"], res_ai["url"]):
        assert (tmp_path / u.removeprefix("/output/")).is_file()
