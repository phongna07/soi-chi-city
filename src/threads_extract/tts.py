"""Read a fetched post aloud with VieNeu-TTS (Vietnamese, 48 kHz, runs on CPU via ONNX).

The model is loaded once, on first use (about 10 s, plus a one-time weight download), and then reused.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .parser import ThreadPost

# Threads teen-code the VieNeu normalizer would otherwise spell letter by letter ("t" -> "tê",
# "nma" -> "en em ây"). Whole words only, case-insensitive. Where an abbreviation is ambiguous the most
# common reading in casual posts wins. Swear abbreviations are read out letter by letter, the way people say
# them aloud, instead of being expanded.
SLANG: dict[str, str] = {
    "t": "tao", "m": "mày", "n": "nó", "r": "rồi",
    "nma": "nhưng mà", "nhma": "nhưng mà", "nhg": "nhưng",
    "th": "thằng",
    "k": "không", "ko": "không", "kh": "không", "khum": "không", "hong": "không", "hok": "không",
    "dc": "được", "đc": "được", "dk": "được", "đk": "được",
    "ng": "người", "mng": "mọi người", "mn": "mọi người", "ny": "người yêu",
    "vs": "với", "j": "gì", "cx": "cũng", "trc": "trước", "ms": "mới", "lm": "làm", "bt": "biết",
    "ck": "chồng", "vk": "vợ", "bn": "bao nhiêu", "sn": "sinh nhật", "tn": "thế nào", "ntn": "như thế nào",
    "oke": "ô kê", "ok": "ô kê", "okela": "ô kê la",
    "vl": "vê lờ", "vcl": "vê cờ lờ", "vkl": "vê ca lờ", "cmn": "cờ mờ nờ", "đm": "đê mờ", "dm": "đê mờ",
}
_WORD = re.compile(r"(?<![\w@#])(" + "|".join(sorted(map(re.escape, SLANG), key=len, reverse=True)) + r")(?![\w])",
                   re.IGNORECASE)
_EMOTICON = re.compile(r"(?<!\w)[:;=xX]-?[)(DPpvV]+(?!\w)|[)(]{2,}")  # ":)))", "=))", "))))"
_EMOJI = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0001F1E0-\U0001F1FF"
    "\u200d"
    "]+",
    flags=re.UNICODE,
)
_URL = re.compile(r"https?://\S+|www\.\S+")

DEFAULT_VOICE = "Trúc Ly"
DEFAULT_PACE = 1.1
MIN_PACE = 0.25
MAX_PACE = 4.0

# A spread of the model's editors' picks: male/female, North/Central/South, casual/news/storytelling.
SAMPLE_VOICES = [
    "Trúc Ly", "Hải Đăng", "Adam bựa", "Thiện Minh", "Ngọc Huyền", "Mai Anh",
    "Thùy Dung", "Mỹ Duyên", "Adam", "Quang Sơn", "Ngọc Trân",
]


def validate_pace(pace: float) -> float:
    """Validate and return a speaking pace multiplier (1.0 = normal, 1.1 = 10% faster)."""
    try:
        value = float(pace)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid pace {pace!r}: must be a number.") from e
    if not math.isfinite(value) or not (MIN_PACE <= value <= MAX_PACE):
        raise ValueError(f"Pace must be between {MIN_PACE:g} and {MAX_PACE:g} (got {pace!r}).")
    return value


def _atempo_chain(pace: float) -> str:
    """Build an ffmpeg `atempo` filter chain for any positive pace (each filter takes 0.5..2.0)."""
    parts: list[str] = []
    rem = pace
    while rem > 2.0:
        parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.6g}")
    return ",".join(parts)


def change_pace(audio, sample_rate: int, pace: float):
    """Time-stretch mono audio by `pace` (>1 faster, <1 slower) while keeping pitch natural."""
    rate = validate_pace(pace)
    if abs(rate - 1.0) < 1e-4 or len(audio) == 0:
        return audio

    import numpy as np

    samples = np.ascontiguousarray(audio, dtype=np.float32)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        try:
            proc = subprocess.run(
                [
                    ffmpeg, "-v", "error",
                    "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
                    "-filter:a", _atempo_chain(rate),
                    "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "pipe:1",
                ],
                input=samples.astype("<f4", copy=False).tobytes(),
                capture_output=True,
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.stdout:
                out = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32, copy=True)
                return np.clip(out, -1.0, 1.0, out=out)
        except (OSError, subprocess.CalledProcessError):
            pass

    import librosa

    out = librosa.effects.time_stretch(samples, rate=rate).astype(np.float32, copy=False)
    return np.clip(out, -1.0, 1.0)


def prepare_text(text: str, expand_slang: bool = True) -> str:
    """Turn a post's raw text into something the TTS reads naturally."""
    text = _URL.sub(" ", text)
    text = _EMOJI.sub(" ", text)
    text = _EMOTICON.sub(" ", text)
    if expand_slang:
        text = _WORD.sub(lambda m: SLANG[m.group(1).lower()], text)
    # Line breaks in posts are sentence breaks when read aloud.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    text = " ".join(ln if ln[-1] in ".!?…,;:" else ln + "." for ln in lines)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def prepare_text_for_tts(
    text: str,
    *,
    expand_slang: bool = True,
    use_ai: bool = False,
    context: str | None = None,
    ai_model: str | None = None,
    ai_fallback: bool = True,
    ai_client=None,
) -> str:
    """Prepare raw Threads text for VieNeu-TTS, optionally normalizing via local Ollama (Qwen3.5-9B)."""
    if not text or not text.strip():
        return ""
    if use_ai:
        from .normalizer import AINormalizerError, normalize_text_ai

        try:
            kwargs = {"context": context, "model": ai_model}
            if ai_client is not None:
                kwargs["client"] = ai_client
            normalized = normalize_text_ai(text, **kwargs)
            if normalized:
                return normalized
        except AINormalizerError:
            if not ai_fallback:
                raise
    return prepare_text(text, expand_slang)


def post_script(post: ThreadPost, include_thread: bool = False) -> str:
    """The text to read: the post itself, or for a reply optionally the whole chain from the root down."""
    posts = [*post.ancestors, post] if include_thread else [post]
    return "\n".join(p.text for p in posts if p.text.strip())


def slug(voice: str) -> str:
    """'Hải Đăng' -> 'hai-dang', for file names."""
    s = unicodedata.normalize("NFD", voice.replace("Đ", "D").replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def unique_voice_path(
    voices_dir: Path,
    voice: str,
    *,
    include_thread: bool = False,
    pace: float | None = None,
    use_ai: bool = False,
) -> Path:
    """Build a descriptive, collision-safe `.wav` path inside `voices_dir` so earlier clips are not overwritten."""
    parts: list[str] = []
    if include_thread:
        parts.append("thread")
    parts.append(slug(voice) or "voice")
    eff_pace = DEFAULT_PACE if pace is None else validate_pace(pace)
    if abs(eff_pace - DEFAULT_PACE) > 1e-4:
        parts.append(f"{eff_pace:g}x")
    if use_ai:
        parts.append("ai")
    stem = "-".join(parts)

    candidate = voices_dir / f"{stem}.wav"
    if not candidate.exists():
        return candidate
    n = 2
    while True:
        candidate = voices_dir / f"{stem}-{n}.wav"
        if not candidate.exists():
            return candidate
        n += 1


@dataclass(frozen=True)
class Voice:
    name: str
    description: str  # e.g. "Nam · Bắc · Phong cách tự nhiên" (gender · region · style)
    gender: str | None
    region: str | None
    featured: bool

    def to_dict(self) -> dict:
        return {"name": self.name, "slug": slug(self.name), "description": self.description,
                "gender": self.gender, "region": self.region, "featured": self.featured}


class Narrator:
    """Thread-safe wrapper around one loaded VieNeu model."""

    def __init__(self, mode: str = "v3turbo", default_voice: str = DEFAULT_VOICE,
                 default_pace: float = DEFAULT_PACE, **model_kwargs) -> None:
        self._mode = mode
        self._default_voice = default_voice
        self._default_pace = validate_pace(default_pace)
        self._kwargs = model_kwargs
        self._tts = None
        self._lock = threading.Lock()

    def _model(self):
        if self._tts is None:
            from vieneu import Vieneu  # heavy import; keep it off the plain extract path

            self._tts = Vieneu(mode=self._mode, **self._kwargs)
        return self._tts

    def _resolve_locked(self, tts, voice: str | None) -> str:
        if voice in (None, "", "default"):
            return tts.resolve_voice_name(self._default_voice) or tts._default_voice
        name = tts.resolve_voice_name(voice)
        if name is None:
            raise ValueError(f"Unknown voice {voice!r}. Run `threads-extract --list-voices` to see them.")
        return name

    @property
    def sample_rate(self) -> int:
        return self._model().sample_rate

    @property
    def default_voice(self) -> str | None:
        with self._lock:
            tts = self._model()
            return tts.resolve_voice_name(self._default_voice) or tts._default_voice

    @property
    def default_pace(self) -> float:
        return self._default_pace

    def resolve(self, voice: str | None) -> str:
        """Canonical preset name for `voice` (accepts aliases; None or "default" = the project default)."""
        with self._lock:
            return self._resolve_locked(self._model(), voice)

    def voices(self) -> list[Voice]:
        with self._lock:
            tts = self._model()
            out = []
            for _, name in tts.list_preset_voices():
                v = tts.get_preset_voice(name)
                out.append(Voice(name, v.get("description", name), v.get("gender"), v.get("region"),
                                 bool(v.get("featured"))))
            return out

    def synthesize_audio(
        self,
        text: str,
        voice: str | None,
        expand_slang: bool = True,
        pace: float | None = None,
        *,
        use_ai: bool = False,
        ai_model: str | None = None,
        context: str | None = None,
        ai_fallback: bool = True,
    ):
        """Synthesize `text` spoken by preset `voice`. Returns (resolved_voice, float32_audio, sample_rate)."""
        script = prepare_text_for_tts(
            text,
            expand_slang=expand_slang,
            use_ai=use_ai,
            context=context,
            ai_model=ai_model,
            ai_fallback=ai_fallback,
        )
        if not script:
            raise ValueError("Nothing to read: the post has no text.")
        rate = validate_pace(self._default_pace if pace is None else pace)
        with self._lock:
            tts = self._model()
            resolved_voice = self._resolve_locked(tts, voice)
            audio = tts.infer(script, voice=resolved_voice)
            audio = change_pace(audio, tts.sample_rate, rate)
            return resolved_voice, audio, tts.sample_rate

    def synthesize(
        self,
        text: str,
        voice: str | None,
        path: Path,
        expand_slang: bool = True,
        pace: float | None = None,
        *,
        use_ai: bool = False,
        ai_model: str | None = None,
        context: str | None = None,
        ai_fallback: bool = True,
    ) -> float:
        """Write `text` spoken by preset `voice` to a .wav at `path`. Returns seconds of audio."""
        _, audio, sample_rate = self.synthesize_audio(
            text,
            voice,
            expand_slang,
            pace=pace,
            use_ai=use_ai,
            ai_model=ai_model,
            context=context,
            ai_fallback=ai_fallback,
        )
        with self._lock:
            tts = self._model()
            path.parent.mkdir(parents=True, exist_ok=True)
            tts.save(audio, path)
            return len(audio) / sample_rate

    def read_post(
        self,
        post: ThreadPost,
        folder: Path,
        voices: list[str] | None = None,
        include_thread: bool = False,
        expand_slang: bool = True,
        pace: float | None = None,
        *,
        use_ai: bool = False,
        ai_model: str | None = None,
        ai_fallback: bool = True,
    ) -> list[tuple[str, Path, float]]:
        """Read `post` once per voice into folder/voices/<voice>.wav (thread-<voice>.wav for the whole chain).
        Returns (voice, path, seconds) for each."""
        text = post_script(post, include_thread)
        # Normalize once even when generating multiple voices.
        prepared = prepare_text_for_tts(
            text,
            expand_slang=expand_slang,
            use_ai=use_ai,
            ai_model=ai_model,
            ai_fallback=ai_fallback,
        )
        eff_pace = self._default_pace if pace is None else validate_pace(pace)
        voices_dir = folder / "voices"
        targets = [None] if voices is None else voices
        out = []
        for voice in targets:
            name = self.resolve(voice)
            path = unique_voice_path(
                voices_dir,
                name,
                include_thread=include_thread,
                pace=eff_pace,
                use_ai=use_ai,
            )
            out.append((name, path, self.synthesize(prepared, name, path, expand_slang=False, pace=eff_pace)))
        return out

    def close(self) -> None:
        if self._tts is not None:
            self._tts.close()
            self._tts = None
