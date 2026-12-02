"""Manage copyright-free TikTok-friendly background music tracks for generated Threads videos."""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus"}

DEFAULT_MUSIC_VOLUME = 0.18
MIN_MUSIC_VOLUME = 0.0
MAX_MUSIC_VOLUME = 1.0

# Reference RMS level (dBFS) that the chosen BGM slice is statically gain-matched to
# before applying the user's music_volume multiplier. Static gain avoids the pumping
# artifacts of FFmpeg's single-pass dynamic loudnorm filter.
TARGET_BGM_RMS_DB = -16.0
MAX_STATIC_GAIN_DB = 12.0

_ANALYSIS_SR = 8000
_PEAK_BINS = 64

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
    if not math.isfinite(val) or not (MIN_MUSIC_VOLUME <= val <= MAX_MUSIC_VOLUME):
        raise ValueError(f"Music volume {val} out of range [{MIN_MUSIC_VOLUME}, {MAX_MUSIC_VOLUME}].")
    return round(val, 3)


def validate_music_start(start: float | None) -> float | None:
    if start is None:
        return None
    try:
        val = float(start)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid music start offset {start!r}: expected seconds >= 0.") from e
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Music start offset {val} must be >= 0 seconds.")
    return round(val, 2)


@dataclass(frozen=True)
class MusicAnalysis:
    duration: float
    highlight_start: float
    peaks: tuple[float, ...]
    rms_db: tuple[float, ...]
    sec_score: tuple[float, ...]
    onset_times: tuple[float, ...]


# In-memory cache keyed by (resolved_path, mtime_ns, size_bytes)
_ANALYSIS_CACHE: dict[tuple[str, int, int], MusicAnalysis | None] = {}


@dataclass(frozen=True)
class MusicTrack:
    name: str  # filename, e.g. "lofi-ambient-gold.mp3"
    label: str  # human-friendly label, e.g. "Lofi Ambient Gold"
    path: Path
    duration: float | None
    size_mb: float
    highlight_start: float | None = None
    peaks: tuple[float, ...] = ()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "url": f"/api/music/file/{self.name}",
            "duration": round(self.duration, 1) if self.duration is not None else None,
            "size_mb": round(self.size_mb, 2),
            "highlight_start": round(self.highlight_start, 1) if self.highlight_start is not None else None,
            "peaks": [round(p, 3) for p in self.peaks],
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


def _norm_robust(values: np.ndarray) -> np.ndarray:
    lo = float(np.percentile(values, 15))
    hi = float(np.percentile(values, 90))
    if hi - lo < 1e-6:
        return np.full_like(values, 0.5, dtype=np.float64)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.2)


def _select_best_start(
    rms_db: np.ndarray,
    sec_score: np.ndarray,
    onset_times: tuple[float, ...],
    duration: float,
    target_duration: float,
) -> float:
    """Find the strongest musical hook/chorus window for `target_duration`, skipping intros and breakdowns."""
    n_sec = len(rms_db)
    if n_sec < 4:
        return 0.0

    # For clips longer than the track, still pick the strongest hook region (which will loop smoothly)
    effective_target = min(max(12.0, float(target_duration)), max(12.0, n_sec * 0.65))
    w = min(max(1, int(round(effective_target))), max(1, n_sec - 1))
    max_start = max(0, n_sec - w)
    if max_start == 0:
        return 0.0

    p85_rms = float(np.percentile(rms_db, 85))
    # Penalize quiet sections (breakdowns / sparse intros / fade-outs) below p85 - 5.5 dB
    quiet_pen = np.maximum(0.0, (p85_rms - 5.5) - rms_db) / 9.0

    # Gentle preference away from the very first few seconds so tracks with slow intros
    # decisively jump to the beat drop, while tracks that start strong at 0s can still win.
    intro_guard = min(14, max(4, int(n_sec * 0.12)))
    entry_w = min(8, w)
    first_half_w = max(entry_w, w // 2)

    best_t = 0
    best_score = -1e9
    for t in range(0, max_start + 1):
        win_sc = float(np.mean(sec_score[t : t + w]))
        entry_sc = float(np.mean(sec_score[t : t + entry_w]))
        dip_mean = float(np.mean(quiet_pen[t : t + w]))
        dip_first_half = float(np.mean(quiet_pen[t : t + first_half_w]))
        dip_entry = float(np.max(quiet_pen[t : t + min(4, w)]))

        intro_p = 0.18 * max(0.0, (intro_guard - t) / max(1, intro_guard))

        # Strongly avoid windows whose tail runs into the outro fade-out / silence
        tail_start = max(t, t + w - 5)
        tail_min_rms = float(np.min(rms_db[tail_start : t + w]))
        outro_p = max(0.0, (p85_rms - 9.0) - tail_min_rms) / 7.0

        score = (
            0.55 * win_sc
            + 0.45 * entry_sc
            - 0.45 * dip_mean
            - 0.35 * dip_first_half
            - 0.40 * dip_entry
            - intro_p
            - outro_p
        )
        if score > best_score:
            best_score = score
            best_t = t

    chosen = float(best_t)

    # Snap cleanly onto a nearby beat / onset transient so the music doesn't fade in awkwardly mid-beat.
    # Avoid snapping backward into a quiet intro second.
    if onset_times:
        min_snap = chosen - (0.6 if best_t > 0 and rms_db[best_t - 1] >= rms_db[best_t] - 2.5 else 0.0)
        max_snap = min(float(max_start), chosen + 1.1)
        candidates = [ot for ot in onset_times if min_snap <= ot <= max_snap]
        if candidates:
            chosen = min(candidates, key=lambda ot: abs(ot - chosen))

    return round(max(0.0, min(chosen, max(0.0, duration - 1.0))), 2)


def analyze_music(path: Path) -> MusicAnalysis | None:
    """Decode a music track at low sample rate and extract its energy profile & best hook timestamp.

    Results are cached in memory by `(path, mtime_ns, size)` so repeated calls are instant.
    """
    resolved = Path(path).resolve()
    if not resolved.is_file():
        return None
    try:
        st = resolved.stat()
    except OSError:
        return None
    cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
    if cache_key in _ANALYSIS_CACHE:
        return _ANALYSIS_CACHE[cache_key]

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None

    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-v", "error",
                "-i", str(resolved),
                "-vn", "-sn", "-dn",
                "-ac", "1",
                "-ar", str(_ANALYSIS_SR),
                "-f", "f32le",
                "-",
            ],
            capture_output=True,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.CalledProcessError):
        _ANALYSIS_CACHE[cache_key] = None
        return None

    raw = proc.stdout
    if not raw or len(raw) < _ANALYSIS_SR * 4 * 2:  # < 2 seconds of float32 samples
        _ANALYSIS_CACHE[cache_key] = None
        return None

    y = np.frombuffer(raw, dtype=np.float32)
    duration = len(y) / float(_ANALYSIS_SR)
    n_sec = int(duration)
    if n_sec < 2:
        _ANALYSIS_CACHE[cache_key] = None
        return None

    frames = y[: n_sec * _ANALYSIS_SR].reshape(n_sec, _ANALYSIS_SR)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms)

    # 50ms sub-frame envelope flux (20 hops/sec) captures rhythmic drums / groove
    hops_per_sec = 20
    hop_len = _ANALYSIS_SR // hops_per_sec
    sub = frames.reshape(n_sec, hops_per_sec, hop_len)
    sub_rms = np.sqrt(np.mean(sub * sub, axis=2) + 1e-12)
    sub_diff = np.maximum(np.diff(sub_rms, axis=1), 0.0)
    flux = np.mean(sub_diff, axis=1) / (rms + 1e-6)

    # Low-end groove band (50-250 Hz) distinguishes full beat/chorus from sparse intro pads
    hann = np.hanning(_ANALYSIS_SR).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * hann, axis=1)) ** 2
    freqs = np.fft.rfftfreq(_ANALYSIS_SR, 1.0 / _ANALYSIS_SR)
    bass_mask = (freqs >= 50.0) & (freqs <= 250.0)
    bass_db = 10.0 * np.log10(np.mean(spec[:, bass_mask], axis=1) + 1e-12)

    sec_score = 0.50 * _norm_robust(rms_db) + 0.30 * _norm_robust(bass_db) + 0.20 * _norm_robust(flux)

    # Detect crisp local beat/attack onsets across the 50ms envelope for clean start alignment
    flat_env = sub_rms.reshape(-1)
    env_diff = np.maximum(np.diff(flat_env, prepend=flat_env[0]), 0.0)
    onset_thresh = float(np.percentile(env_diff, 80))
    onset_list: list[float] = []
    if onset_thresh > 1e-6:
        for i in range(1, len(env_diff) - 1):
            v = float(env_diff[i])
            if v >= onset_thresh and v >= float(env_diff[i - 1]) and v >= float(env_diff[i + 1]):
                t_sec = round(i / float(hops_per_sec), 2)
                if not onset_list or t_sec - onset_list[-1] >= 0.25:
                    onset_list.append(t_sec)
    onset_times = tuple(onset_list)

    # Compact 64-bin normalized energy profile for UI waveform visualization
    # Blend RMS level with groove score so silent/intro bars look visibly quieter than choruses.
    visual_raw = 0.65 * _norm_robust(rms_db) + 0.35 * np.clip(sec_score, 0.0, 1.0)
    p85 = float(np.percentile(rms_db, 85))
    silence_attenuation = np.clip((rms_db - (p85 - 24.0)) / 24.0, 0.0, 1.0)
    visual_curve = np.clip(visual_raw * silence_attenuation, 0.0, 1.0)

    edges = np.linspace(0, n_sec, _PEAK_BINS + 1)
    peaks: list[float] = []
    for i in range(_PEAK_BINS):
        a = int(math.floor(edges[i]))
        b = max(a + 1, int(math.ceil(edges[i + 1])))
        b = min(b, n_sec)
        val = float(np.mean(visual_curve[a:b])) if a < b else 0.0
        peaks.append(round(max(0.04, min(1.0, val)), 3))

    highlight_start = _select_best_start(rms_db, sec_score, onset_times, duration, target_duration=35.0)
    analysis = MusicAnalysis(
        duration=duration,
        highlight_start=highlight_start,
        peaks=tuple(peaks),
        rms_db=tuple(round(float(x), 2) for x in rms_db),
        sec_score=tuple(round(float(x), 4) for x in sec_score),
        onset_times=onset_times,
    )
    _ANALYSIS_CACHE[cache_key] = analysis
    return analysis


def pick_music_start_offset(
    path: Path,
    target_duration: float,
    *,
    duration: float | None = None,
    explicit_start: float | None = None,
) -> float:
    """Choose the start offset (seconds) for a background music track.

    - If `explicit_start` is given, validates and clamps it within the track duration.
    - Otherwise analyzes the audio and picks the strongest musical hook/chorus window
      for `target_duration`, skipping slow intros, quiet breakdowns, and fade-out outros.
    - Falls back gracefully to a safe middle-section random offset if audio cannot be decoded.
    """
    validated = validate_music_start(explicit_start)
    if validated is not None:
        if duration is not None and duration > 1.0:
            return round(min(validated, max(0.0, duration - 0.5)), 2)
        return validated

    analysis = analyze_music(path)
    if analysis is not None:
        return _select_best_start(
            np.asarray(analysis.rms_db, dtype=np.float64),
            np.asarray(analysis.sec_score, dtype=np.float64),
            analysis.onset_times,
            analysis.duration,
            target_duration,
        )

    # Graceful fallback (e.g., stub files in unit tests or missing ffmpeg):
    # avoid the first 18% intro and last 12% outro when enough headroom exists.
    if duration is not None and duration > target_duration + 2.0:
        intro_skip = min(20.0, duration * 0.18)
        outro_guard = min(12.0, duration * 0.12)
        hi = duration - target_duration - max(1.0, outro_guard)
        lo = min(intro_skip, max(0.0, hi))
        if hi > lo:
            return round(random.uniform(lo, hi), 2)
        return round(random.uniform(0.0, max(0.0, duration - target_duration - 1.0)), 2)
    return 0.0


def estimate_segment_gain_db(
    path: Path,
    start_offset: float,
    target_duration: float,
    *,
    target_rms_db: float = TARGET_BGM_RMS_DB,
) -> float:
    """Compute a clean static gain adjustment (dB) so the chosen music slice hits `target_rms_db`."""
    analysis = analyze_music(path)
    if analysis is None or not analysis.rms_db:
        return 0.0
    n_sec = len(analysis.rms_db)
    start_i = max(0, int(round(start_offset))) % n_sec
    length = max(1, int(round(target_duration)))
    rms_arr = np.asarray(analysis.rms_db, dtype=np.float64)
    # Sample with wrap-around in case the track loops
    indices = (np.arange(length) + start_i) % n_sec
    seg_db = rms_arr[indices]
    # Compute power-averaged RMS (ignoring pure silence frames < -60 dB)
    active = seg_db[seg_db > -60.0]
    if len(active) == 0:
        return 0.0
    mean_power = float(np.mean(10.0 ** (active / 10.0)))
    seg_rms_db = 10.0 * math.log10(max(mean_power, 1e-12))
    gain = target_rms_db - seg_rms_db
    return round(max(-MAX_STATIC_GAIN_DB, min(MAX_STATIC_GAIN_DB, gain)), 2)


def _track_from_path(p: Path, *, include_analysis: bool = True) -> MusicTrack:
    analysis = analyze_music(p) if include_analysis else None
    dur = analysis.duration if analysis is not None else probe_audio(p)
    return MusicTrack(
        name=p.name,
        label=_friendly_label(p.name),
        path=p,
        duration=dur,
        size_mb=p.stat().st_size / (1024 * 1024),
        highlight_start=analysis.highlight_start if analysis is not None else None,
        peaks=analysis.peaks if analysis is not None else (),
    )


def list_music(music_dir: Path | None = None, *, include_analysis: bool = True) -> list[MusicTrack]:
    folder = (music_dir or default_music_dir()).resolve()
    if not folder.is_dir():
        return []
    tracks: list[MusicTrack] = []
    for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            continue
        tracks.append(_track_from_path(p, include_analysis=include_analysis))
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

    return _track_from_path(out_path, include_analysis=True)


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

    return _track_from_path(out_path, include_analysis=True)


def resolve_music_file(filename: str, music_dir: Path | None = None) -> Path:
    """Safely resolve a filename inside `music_dir` (preventing path traversal)."""
    folder = (music_dir or default_music_dir()).resolve()
    candidate = (folder / Path(filename).name).resolve()
    if candidate.parent != folder or not candidate.is_file() or candidate.suffix.lower() not in AUDIO_EXTS:
        raise FileNotFoundError(f"Music track not found: {filename!r}")
    return candidate


def delete_music(filename: str, music_dir: Path | None = None) -> Path:
    """Safely delete a music track inside `music_dir`."""
    target = resolve_music_file(filename, music_dir)
    resolved_str = str(target.resolve())
    target.unlink()
    for key in [k for k in _ANALYSIS_CACHE if k[0] == resolved_str]:
        _ANALYSIS_CACHE.pop(key, None)
    return target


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
        for track in list_music(folder, include_analysis=False):
            if track.path.stem.lower() == raw.lower():
                return track.path
        raise FileNotFoundError(f"Background music track not found: {selector!r}")

    tracks = list_music(music_dir, include_analysis=False)
    if not tracks and auto_download:
        track = download_youtube_music(music_dir=music_dir)
        return track.path
    if not tracks:
        raise FileNotFoundError(
            f"No background music tracks in {music_dir or default_music_dir()}. "
            "Download a copyright-free track or drop an .mp3/.wav file into assets/music/."
        )
    return random.choice(tracks).path
