"""Manage copyright-free TikTok-friendly background music tracks for generated Threads videos."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus"}

DEFAULT_MUSIC_VOLUME = 0.18
MIN_MUSIC_VOLUME = 0.0
MAX_MUSIC_VOLUME = 1.0

# Curated 100% copyright-free / DMCA-safe (no attribution required) instrumental tracks
# suited for TikTok / Reels / Shorts storytelling videos (StreamBeats by Harris Heller
# and YouTube Audio Library no-attribution tracks).
DEFAULT_MUSIC_URLS: list[tuple[str, str]] = [
    ("lofi-ambient-gold", "https://www.youtube.com/watch?v=tdKMWXN4rIw"),
    ("lofi-white-lie", "https://www.youtube.com/watch?v=o_84Ld9EVNU"),
    ("ambient-serenity", "https://www.youtube.com/watch?v=mlxet_DSu98"),
    ("chill-forever-ever", "https://www.youtube.com/watch?v=MWmL_61o-K8"),
]


def default_music_dir() -> Path:
    env = os.environ.get("THREADS_MUSIC_DIR")
    if env:
        return Path(env).resolve()
    cwd_dir = Path("assets/music")
    if cwd_dir.exists():
        return cwd_dir.resolve()
    # Fall back to repo root (src/threads_extract/music.py -> ../../assets/music)
    repo_dir = Path(__file__).resolve().parents[2] / "assets" / "music"
    return repo_dir


def validate_music_volume(volume: float) -> float:
    try:
        val = float(volume)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid music volume {volume!r}: expected a number between 0.0 and 1.0.") from e
    if not (MIN_MUSIC_VOLUME <= val <= MAX_MUSIC_VOLUME):
        raise ValueError(f"Music volume {val} out of range [{MIN_MUSIC_VOLUME}, {MAX_MUSIC_VOLUME}].")
    return round(val, 3)


@dataclass(frozen=True)
class MusicTrack:
    name: str  # filename, e.g. "lofi-ambient-gold.mp3"
    label: str  # human-friendly label, e.g. "Lofi Ambient Gold"
    path: Path
    duration: float | None
    size_mb: float

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "url": f"/api/music/file/{self.name}",
            "duration": round(self.duration, 1) if self.duration is not None else None,
            "size_mb": round(self.size_mb, 2),
        }


def _friendly_label(filename: str) -> str:
    stem = Path(filename).stem
    return re.sub(r"[-_]+", " ", stem).strip().title() or filename


def _safe_stem(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower()
    return cleaned[:64] or "bgm-track"


def probe_audio(path: Path) -> float | None:
    """Return audio duration in seconds using ffprobe, or None if unavailable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.is_file():
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        data = json.loads(proc.stdout or "{}")
        dur_raw = (data.get("format") or {}).get("duration")
        return float(dur_raw) if dur_raw is not None else None
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, json.JSONDecodeError):
        return None


def list_music(music_dir: Path | None = None) -> list[MusicTrack]:
    folder = (music_dir or default_music_dir()).resolve()
    if not folder.is_dir():
        return []
    tracks: list[MusicTrack] = []
    for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            continue
        dur = probe_audio(p)
        tracks.append(
            MusicTrack(
                name=p.name,
                label=_friendly_label(p.name),
                path=p,
                duration=dur,
                size_mb=p.stat().st_size / (1024 * 1024),
            )
        )
    return tracks


def download_youtube_music(
    url: str | None = None,
    music_dir: Path | None = None,
    name: str | None = None,
) -> MusicTrack:
    """Download an audio-only MP3 track via yt-dlp into `music_dir`.

    If `url` is omitted, downloads the next not-yet-present track from DEFAULT_MUSIC_URLS.
    """
    ytdlp = shutil.which("yt-dlp")
    if not ytdlp:
        raise RuntimeError(
            "yt-dlp is not installed on PATH. Install yt-dlp or add an .mp3/.wav file to assets/music/."
        )

    folder = (music_dir or default_music_dir()).resolve()
    folder.mkdir(parents=True, exist_ok=True)

    chosen_name = name
    if not url:
        existing = {p.stem.lower() for p in folder.iterdir() if p.is_file()}
        for default_stem, default_url in DEFAULT_MUSIC_URLS:
            if default_stem not in existing:
                url = default_url
                chosen_name = chosen_name or default_stem
                break
        if not url:
            default_stem, url = random.choice(DEFAULT_MUSIC_URLS)
            chosen_name = chosen_name or f"{default_stem}-{random.randint(100, 999)}"
    else:
        url = url.strip()
        if not re.match(r"^https?://", url, re.IGNORECASE):
            raise ValueError("Music URL must start with http:// or https://")

    stem = _safe_stem(chosen_name or f"bgm-{random.randint(1000, 9999)}")
    out_path = folder / f"{stem}.mp3"
    if out_path.exists() and name is None:
        out_path = folder / f"{stem}-{random.randint(100, 999)}.mp3"

    # yt-dlp's -x --audio-format mp3 appends .mp3 to the template stem
    out_template = str(out_path.with_suffix(".%(ext)s"))
    cmd = [
        ytdlp,
        url,
        "-x",
        "--audio-format", "mp3",
        "--audio-quality", "192K",
        "--no-warnings",
        "--no-playlist",
        "-o", out_template,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0 or not out_path.is_file():
        err = (proc.stderr or proc.stdout or "yt-dlp failed").strip()
        raise RuntimeError(f"Could not download background music: {err[-400:]}")

    dur = probe_audio(out_path)
    return MusicTrack(
        name=out_path.name,
        label=_friendly_label(out_path.name),
        path=out_path,
        duration=dur,
        size_mb=out_path.stat().st_size / (1024 * 1024),
    )


def save_uploaded_music(filename: str, content: bytes, music_dir: Path | None = None) -> MusicTrack:
    """Persist a user-uploaded audio track into `music_dir`."""
    ext = Path(filename).suffix.lower()
    if ext not in AUDIO_EXTS:
        raise ValueError(f"Unsupported audio format {ext!r}. Use one of: {', '.join(sorted(AUDIO_EXTS))}")
    if not content:
        raise ValueError("Uploaded file is empty.")

    folder = (music_dir or default_music_dir()).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(Path(filename).stem)
    out_path = folder / f"{stem}{ext}"
    if out_path.exists():
        out_path = folder / f"{stem}-{random.randint(100, 999)}{ext}"
    out_path.write_bytes(content)

    dur = probe_audio(out_path)
    return MusicTrack(
        name=out_path.name,
        label=_friendly_label(out_path.name),
        path=out_path,
        duration=dur,
        size_mb=out_path.stat().st_size / (1024 * 1024),
    )


def resolve_music_file(filename: str, music_dir: Path | None = None) -> Path:
    """Safely resolve a filename inside `music_dir` (preventing path traversal)."""
    folder = (music_dir or default_music_dir()).resolve()
    candidate = (folder / Path(filename).name).resolve()
    if candidate.parent != folder or not candidate.is_file() or candidate.suffix.lower() not in AUDIO_EXTS:
        raise FileNotFoundError(f"Music track not found: {filename!r}")
    return candidate


def pick_music(
    selector: str | None = None,
    music_dir: Path | None = None,
    auto_download: bool = True,
) -> Path:
    """Resolve a music selector: explicit path, filename/stem in music_dir, or None/'random'."""
    if selector and selector.strip().lower() not in ("random", "auto", "default"):
        raw = selector.strip()
        direct = Path(raw)
        if direct.is_file():
            return direct.resolve()
        folder = (music_dir or default_music_dir()).resolve()
        candidate = (folder / Path(raw).name).resolve()
        if candidate.parent == folder and candidate.is_file():
            return candidate
        for track in list_music(folder):
            if track.path.stem.lower() == raw.lower():
                return track.path
        raise FileNotFoundError(f"Background music track not found: {selector!r}")

    tracks = list_music(music_dir)
    if not tracks and auto_download:
        track = download_youtube_music(music_dir=music_dir)
        return track.path
    if not tracks:
        raise FileNotFoundError(
            f"No background music tracks in {music_dir or default_music_dir()}. "
            "Download a copyright-free track or drop an .mp3/.wav file into assets/music/."
        )
    return random.choice(tracks).path
