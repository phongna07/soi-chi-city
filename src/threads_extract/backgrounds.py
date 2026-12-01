"""Manage Minecraft (or custom) vertical background videos for generated Threads videos."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv"}

# Curated royalty-free / no-copyright vertical 1080x1920 Minecraft parkour gameplay clips.
DEFAULT_MINECRAFT_URLS: list[tuple[str, str]] = [
    ("minecraft-parkour-1", "https://www.youtube.com/watch?v=7yl7Wc1dtWc"),
    ("minecraft-parkour-2", "https://www.youtube.com/watch?v=tCBOhczn6Ok"),
    ("minecraft-parkour-3", "https://www.youtube.com/watch?v=s600FYgI5-s"),
]


def default_backgrounds_dir() -> Path:
    env = os.environ.get("THREADS_BACKGROUNDS_DIR")
    if env:
        return Path(env).resolve()
    cwd_dir = Path("assets/backgrounds")
    if cwd_dir.exists():
        return cwd_dir.resolve()
    # Fall back to repo root (src/threads_extract/backgrounds.py -> ../../assets/backgrounds)
    repo_dir = Path(__file__).resolve().parents[2] / "assets" / "backgrounds"
    return repo_dir


@dataclass(frozen=True)
class BackgroundClip:
    name: str  # filename, e.g. "minecraft-parkour-1.mp4"
    label: str  # human-friendly label, e.g. "Minecraft Parkour 1"
    path: Path
    duration: float | None
    width: int | None
    height: int | None
    size_mb: float

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "duration": round(self.duration, 1) if self.duration is not None else None,
            "width": self.width,
            "height": self.height,
            "size_mb": round(self.size_mb, 1),
        }


def _friendly_label(filename: str) -> str:
    stem = Path(filename).stem
    return re.sub(r"[-_]+", " ", stem).strip().title() or filename


def _safe_stem(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower()
    return cleaned[:64] or "minecraft-bg"


def probe_video(path: Path) -> tuple[float | None, int | None, int | None]:
    """Return (duration_seconds, width, height) using ffprobe, or Nones if unavailable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.is_file():
        return None, None, None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height:format=duration",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        data = json.loads(proc.stdout or "{}")
        streams = data.get("streams") or []
        width = int(streams[0]["width"]) if streams and streams[0].get("width") else None
        height = int(streams[0]["height"]) if streams and streams[0].get("height") else None
        dur_raw = (data.get("format") or {}).get("duration")
        duration = float(dur_raw) if dur_raw is not None else None
        return duration, width, height
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, json.JSONDecodeError):
        return None, None, None


def list_backgrounds(bg_dir: Path | None = None) -> list[BackgroundClip]:
    folder = (bg_dir or default_backgrounds_dir()).resolve()
    if not folder.is_dir():
        return []
    clips: list[BackgroundClip] = []
    for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        dur, w, h = probe_video(p)
        clips.append(
            BackgroundClip(
                name=p.name,
                label=_friendly_label(p.name),
                path=p,
                duration=dur,
                width=w,
                height=h,
                size_mb=p.stat().st_size / (1024 * 1024),
            )
        )
    return clips


def download_youtube_background(
    url: str | None = None,
    bg_dir: Path | None = None,
    name: str | None = None,
    start_sec: int = 20,
    duration_sec: int = 90,
) -> BackgroundClip:
    """Download a vertical/HD Minecraft clip (video-only MP4) via yt-dlp into `bg_dir`.

    If `url` is omitted, downloads the next not-yet-present clip from DEFAULT_MINECRAFT_URLS.
    """
    ytdlp = shutil.which("yt-dlp")
    if not ytdlp:
        raise RuntimeError("yt-dlp is not installed on PATH. Install yt-dlp or add an .mp4 file to assets/backgrounds/.")

    folder = (bg_dir or default_backgrounds_dir()).resolve()
    folder.mkdir(parents=True, exist_ok=True)

    chosen_name = name
    if not url:
        existing = {p.stem.lower() for p in folder.iterdir() if p.is_file()}
        for default_stem, default_url in DEFAULT_MINECRAFT_URLS:
            if default_stem not in existing:
                url = default_url
                chosen_name = chosen_name or default_stem
                break
        if not url:
            default_stem, url = random.choice(DEFAULT_MINECRAFT_URLS)
            chosen_name = chosen_name or f"{default_stem}-{random.randint(100, 999)}"
    else:
        url = url.strip()
        if not re.match(r"^https?://", url, re.IGNORECASE):
            raise ValueError("Background URL must start with http:// or https://")

    stem = _safe_stem(chosen_name or f"minecraft-{random.randint(1000, 9999)}")
    out_path = folder / f"{stem}.mp4"
    # Avoid clobbering an existing file unless explicitly same name requested
    if out_path.exists() and name is None:
        out_path = folder / f"{stem}-{random.randint(100, 999)}.mp4"

    end_sec = max(start_sec + 10, start_sec + duration_sec)
    start_str = f"{start_sec // 3600:02d}:{(start_sec % 3600) // 60:02d}:{start_sec % 60:02d}"
    end_str = f"{end_sec // 3600:02d}:{(end_sec % 3600) // 60:02d}:{end_sec % 60:02d}"

    cmd = [
        ytdlp,
        url,
        "--download-sections", f"*{start_str}-{end_str}",
        "-f", "bv*[vcodec^=avc1][height<=1920]/bv*[ext=mp4][height<=1920]/bv*",
        "--force-keyframes-at-cuts",
        "--merge-output-format", "mp4",
        "-o", str(out_path),
        "--no-warnings",
        "--no-playlist",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0 or not out_path.is_file():
        err = (proc.stderr or proc.stdout or "yt-dlp failed").strip()
        raise RuntimeError(f"Could not download background video: {err[-400:]}")

    dur, w, h = probe_video(out_path)
    return BackgroundClip(
        name=out_path.name,
        label=_friendly_label(out_path.name),
        path=out_path,
        duration=dur,
        width=w,
        height=h,
        size_mb=out_path.stat().st_size / (1024 * 1024),
    )


def save_uploaded_background(filename: str, content: bytes, bg_dir: Path | None = None) -> BackgroundClip:
    """Persist a user-uploaded background video into `bg_dir`."""
    ext = Path(filename).suffix.lower()
    if ext not in VIDEO_EXTS:
        raise ValueError(f"Unsupported video format {ext!r}. Use one of: {', '.join(sorted(VIDEO_EXTS))}")
    if not content:
        raise ValueError("Uploaded file is empty.")

    folder = (bg_dir or default_backgrounds_dir()).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(Path(filename).stem)
    out_path = folder / f"{stem}{ext}"
    if out_path.exists():
        out_path = folder / f"{stem}-{random.randint(100, 999)}{ext}"
    out_path.write_bytes(content)

    dur, w, h = probe_video(out_path)
    return BackgroundClip(
        name=out_path.name,
        label=_friendly_label(out_path.name),
        path=out_path,
        duration=dur,
        width=w,
        height=h,
        size_mb=out_path.stat().st_size / (1024 * 1024),
    )


def pick_background(
    selector: str | None = None,
    bg_dir: Path | None = None,
    auto_download: bool = True,
) -> Path:
    """Resolve a background selector: explicit path, filename/stem in bg_dir, or None/'random'."""
    if selector and selector.strip().lower() not in ("random", "auto", "default"):
        raw = selector.strip()
        direct = Path(raw)
        if direct.is_file():
            return direct.resolve()
        folder = (bg_dir or default_backgrounds_dir()).resolve()
        # Prevent path traversal when matching inside bg_dir
        candidate = (folder / Path(raw).name).resolve()
        if candidate.parent == folder and candidate.is_file():
            return candidate
        for clip in list_backgrounds(folder):
            if clip.path.stem.lower() == raw.lower():
                return clip.path
        raise FileNotFoundError(f"Background video not found: {selector!r}")

    clips = list_backgrounds(bg_dir)
    if not clips and auto_download:
        clip = download_youtube_background(bg_dir=bg_dir)
        return clip.path
    if not clips:
        raise FileNotFoundError(
            f"No background videos in {bg_dir or default_backgrounds_dir()}. "
            "Download a Minecraft clip or drop an .mp4 file into assets/backgrounds/."
        )
    return random.choice(clips).path
