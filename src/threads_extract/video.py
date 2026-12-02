"""Compose 9:16 vertical Threads videos: Minecraft gameplay background + Threads UI cards + VieNeu-TTS audio."""

from __future__ import annotations

import asyncio
import random
import shutil
import subprocess
import tempfile
import time
import wave
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from playwright.async_api import Browser

from .backgrounds import pick_background, probe_video
from .card_render import CardData, card_from_post_dict, render_cards_png
from .music import (
    DEFAULT_MUSIC_VOLUME,
    estimate_segment_gain_db,
    pick_music,
    pick_music_start_offset,
    probe_audio,
    validate_music_start,
    validate_music_volume,
)
from .tts import DEFAULT_PACE, Narrator, prepare_text, prepare_text_for_tts, slug, validate_pace

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
VIDEO_FPS = 30
MAX_CARD_HEIGHT = 1660

INTRO_PAD_S = 0.25
GAP_PAD_S = 0.35
TAIL_PAD_S = 0.45
IMAGE_ONLY_S = 2.6


@dataclass(frozen=True)
class VideoSegment:
    kind: Literal["ancestor", "post", "reply"]
    shortcode: str
    author: str
    text: str
    voice: str
    start: float
    end: float
    card: CardData
    spoken_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "shortcode": self.shortcode,
            "author": self.author,
            "text": self.text,
            "voice": self.voice,
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "duration": round(self.end - self.start, 2),
        }
        if self.spoken_text is not None:
            out["spoken_text"] = self.spoken_text
        return out


@dataclass(frozen=True)
class VideoResult:
    path: Path
    filename: str
    duration: float
    width: int
    height: int
    voice: str
    comment_voice: str
    pace: float
    theme: str
    background: str
    segments: list[VideoSegment]
    music: str | None = None
    music_volume: float = DEFAULT_MUSIC_VOLUME
    music_start: float | None = None

    def to_dict(self, shortcode: str) -> dict[str, Any]:
        return {
            "url": f"/output/{shortcode}/videos/{self.filename}",
            "download_url": f"/api/download/{shortcode}/videos/{self.filename}",
            "filename": self.filename,
            "path": str(self.path),
            "duration": round(self.duration, 1),
            "width": self.width,
            "height": self.height,
            "voice": self.voice,
            "comment_voice": self.comment_voice,
            "pace": self.pace,
            "theme": self.theme,
            "background": self.background,
            "music": self.music,
            "music_volume": self.music_volume if self.music else 0.0,
            "music_start": round(self.music_start, 1) if (self.music and self.music_start is not None) else None,
            "segments": [s.to_dict() for s in self.segments],
        }


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def select_entries(
    meta: dict[str, Any],
    folder: Path,
    *,
    include_ancestors: bool = False,
    reply_shortcodes: list[str] | None = None,
    max_replies: int = 0,
) -> list[tuple[Literal["ancestor", "post", "reply"], dict[str, Any], CardData]]:
    """Build the ordered sequence of (kind, entry_dict, CardData) scenes for the video."""
    items: list[tuple[Literal["ancestor", "post", "reply"], dict[str, Any], CardData]] = []

    ancestors = list(meta.get("ancestors") or []) if include_ancestors else []
    thread_total = len(ancestors) + 1

    # Ancestors (root first)
    for idx, anc in enumerate(ancestors):
        parent_author = ancestors[idx - 1].get("author") if idx > 0 else anc.get("reply_to_author")
        badge = f"Thread {idx + 1}/{thread_total}" if thread_total > 1 else None
        card = card_from_post_dict(
            anc,
            folder,
            reply_to_author=parent_author if idx > 0 else None,
            badge_label=badge,
            show_thread_line=True,
        )
        items.append(("ancestor", anc, card))

    # Main post
    main_reply_to = ancestors[-1].get("author") if ancestors else (meta.get("reply_to_author") if include_ancestors else None)
    main_badge = f"Thread {thread_total}/{thread_total}" if thread_total > 1 else None
    all_replies = list(meta.get("replies") or [])
    chosen_replies: list[dict[str, Any]] = []
    if reply_shortcodes is not None:
        by_code = {str(r.get("shortcode")): r for r in all_replies if r.get("shortcode")}
        seen: set[str] = set()
        for code in reply_shortcodes:
            key = str(code)
            if key in by_code and key not in seen:
                seen.add(key)
                chosen_replies.append(by_code[key])
    elif max_replies > 0:
        chosen_replies = all_replies[:max_replies]

    main_card = card_from_post_dict(
        meta,
        folder,
        reply_to_author=main_reply_to,
        badge_label=main_badge,
        show_thread_line=bool(chosen_replies),
    )
    items.append(("post", meta, main_card))

    # Selected comments / replies
    n_replies = len(chosen_replies)
    for idx, rep in enumerate(chosen_replies, 1):
        badge = f"Comment {idx}/{n_replies}" if n_replies > 1 else "Top Comment"
        card = card_from_post_dict(
            rep,
            folder,
            reply_to_author=meta.get("author"),
            badge_label=badge,
            show_thread_line=False,
        )
        items.append(("reply", rep, card))

    return items


def _lookup_custom_script(
    custom_scripts: dict[str, str] | None,
    kind: Literal["ancestor", "post", "reply"],
    shortcode: str,
) -> str | None:
    if not custom_scripts or not shortcode:
        return None
    for key in (f"{kind}:{shortcode}", shortcode):
        val = custom_scripts.get(key)
        if isinstance(val, str) and val.strip():
            return prepare_text(val, expand_slang=False)
    return None


def _synthesize_timeline(
    narrator: Narrator,
    items: list[tuple[Literal["ancestor", "post", "reply"], dict[str, Any], CardData]],
    *,
    voice: str | None,
    comment_voice: str | None,
    pace: float,
    expand_slang: bool,
    use_ai: bool = False,
    ai_model: str | None = None,
    ai_fallback: bool = True,
    custom_scripts: dict[str, str] | None = None,
) -> tuple[list[VideoSegment], np.ndarray, int, str, str]:
    """Synthesize each segment's audio and build the combined mono track + exact scene timestamps."""
    resolved_main = narrator.resolve(voice)
    resolved_comment = narrator.resolve(comment_voice) if comment_voice else resolved_main
    rate = validate_pace(pace)

    main_context = next((str(e.get("text") or "") for k, e, _ in items if k == "post"), None)

    sr: int | None = None
    raw_clips: list[
        tuple[Literal["ancestor", "post", "reply"], dict[str, Any], CardData, str, str, np.ndarray | None]
    ] = []

    with ExitStack() as stack:
        ai_client: httpx.Client | None = None
        for kind, entry, card in items:
            seg_voice = resolved_comment if kind == "reply" else resolved_main
            shortcode = str(entry.get("shortcode") or "")
            override = _lookup_custom_script(custom_scripts, kind, shortcode)
            if override is not None:
                script = override
            else:
                ctx = main_context if kind == "reply" else None
                if use_ai and ai_client is None and str(entry.get("text") or "").strip():
                    ai_client = stack.enter_context(httpx.Client())
                script = prepare_text_for_tts(
                    entry.get("text") or "",
                    expand_slang=expand_slang,
                    use_ai=use_ai,
                    context=ctx,
                    ai_model=ai_model,
                    ai_fallback=ai_fallback,
                    ai_client=ai_client,
                )
            if script:
                _, audio, sample_rate = narrator.synthesize_audio(script, seg_voice, expand_slang=False, pace=rate)
                sr = sample_rate
                raw_clips.append((kind, entry, card, seg_voice, script, np.asarray(audio, dtype=np.float32)))
            else:
                raw_clips.append((kind, entry, card, seg_voice, "", None))

    if sr is None:
        sr = 48_000

    intro_samples = int(round(INTRO_PAD_S * sr))
    gap_samples = int(round(GAP_PAD_S * sr))
    tail_samples = int(round(TAIL_PAD_S * sr))
    image_only_samples = int(round(IMAGE_ONLY_S * sr))

    chunks: list[np.ndarray] = [np.zeros(intro_samples, dtype=np.float32)]
    speech_spans: list[tuple[float, float]] = []
    cursor = intro_samples

    for idx, (kind, entry, card, seg_voice, _script, audio) in enumerate(raw_clips):
        if idx > 0:
            chunks.append(np.zeros(gap_samples, dtype=np.float32))
            cursor += gap_samples
        if audio is None or len(audio) == 0:
            clip = np.zeros(image_only_samples, dtype=np.float32)
        else:
            clip = audio
        start_s = cursor / sr
        chunks.append(clip)
        cursor += len(clip)
        end_s = cursor / sr
        speech_spans.append((start_s, end_s))

    chunks.append(np.zeros(tail_samples, dtype=np.float32))
    cursor += tail_samples
    total_duration = cursor / sr

    # Convert speech spans into continuous visual scene spans with zero dead gaps between cards.
    segments: list[VideoSegment] = []
    n = len(raw_clips)
    for idx, ((kind, entry, card, seg_voice, script, _), (sp_start, sp_end)) in enumerate(zip(raw_clips, speech_spans)):
        vis_start = 0.0 if idx == 0 else (speech_spans[idx - 1][1] + sp_start) / 2.0
        vis_end = total_duration if idx == n - 1 else (sp_end + speech_spans[idx + 1][0]) / 2.0
        segments.append(
            VideoSegment(
                kind=kind,
                shortcode=str(entry.get("shortcode") or ""),
                author=str(entry.get("author") or "threads"),
                text=str(entry.get("text") or ""),
                voice=seg_voice,
                start=vis_start,
                end=vis_end,
                card=card,
                spoken_text=script or None,
            )
        )

    full_audio = np.concatenate(chunks) if chunks else np.zeros(sr, dtype=np.float32)
    return segments, full_audio, sr, resolved_main, resolved_comment


def _card_y_position(height: int) -> int:
    """Compute vertical placement matching the Threads-over-Minecraft composition."""
    eff_h = min(height, MAX_CARD_HEIGHT)
    if eff_h <= 960:
        # Upper-middle so Minecraft gameplay stays prominent in the lower half.
        return max(140, int((VIDEO_HEIGHT - eff_h) * 0.34))
    return max(80, (VIDEO_HEIGHT - eff_h) // 2)


def build_ffmpeg_command(
    *,
    ffmpeg: str,
    bg_path: Path,
    bg_duration: float | None,
    card_pngs: list[tuple[Path, int, int]],
    segments: list[VideoSegment],
    audio_path: Path,
    out_path: Path,
    total_duration: float,
    start_offset: float = 0.0,
    music_path: Path | None = None,
    music_duration: float | None = None,
    music_volume: float = DEFAULT_MUSIC_VOLUME,
    music_start_offset: float = 0.0,
    music_gain_db: float = 0.0,
    music_ducking: bool = True,
) -> list[str]:
    """Build the FFmpeg command to composite background + animated Threads cards + narration (+ optional BGM)."""
    cmd: list[str] = [ffmpeg, "-y", "-v", "error"]

    # Input 0: Minecraft background (loop if shorter than narration, else seek to start_offset)
    if bg_duration is not None and bg_duration > total_duration + 1.5 and start_offset > 0:
        cmd += ["-ss", f"{start_offset:.3f}", "-i", str(bg_path)]
    else:
        cmd += ["-stream_loop", "-1", "-i", str(bg_path)]

    # Inputs 1..N: Pre-rendered Threads card PNGs
    for png_path, _, _ in card_pngs:
        cmd += ["-loop", "1", "-framerate", str(VIDEO_FPS), "-t", f"{total_duration:.3f}", "-i", str(png_path)]

    # Input N+1: Narration audio
    audio_idx = len(card_pngs) + 1
    cmd += ["-i", str(audio_path)]

    # Optional Input N+2: Background music track
    mix_music = music_path is not None and music_volume > 0.0
    music_idx: int | None = None
    music_loop_trim_start = 0.0
    if mix_music:
        music_idx = audio_idx + 1
        remaining = (music_duration - music_start_offset) if music_duration is not None else None
        if remaining is not None and remaining >= total_duration + 0.5:
            if music_start_offset > 0:
                cmd += ["-ss", f"{music_start_offset:.3f}", "-i", str(music_path)]
            else:
                cmd += ["-i", str(music_path)]
        else:
            cmd += ["-stream_loop", "-1", "-i", str(music_path)]
            if music_start_offset > 0:
                music_loop_trim_start = music_start_offset

    # Build filter_complex graph
    filters: list[str] = [
        f"[0:v]scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT},setsar=1,fps={VIDEO_FPS},format=yuv420p[bg0]"
    ]

    for i, ((_, _, h), seg) in enumerate(zip(card_pngs, segments)):
        in_idx = i + 1
        y_pos = _card_y_position(h)
        st = max(0.0, seg.start)
        en = max(st + 0.1, seg.end)

        card_chain = f"[{in_idx}:v]format=rgba"
        if h > MAX_CARD_HEIGHT:
            card_chain += f",scale=-1:{MAX_CARD_HEIGHT}"
        card_chain += f",fade=t=in:st={st:.3f}:d=0.14:alpha=1[c{i}]"
        filters.append(card_chain)

        # Gentle 22px upward settle over 0.16s as each card appears
        y_expr = f"{y_pos}+22*(1-min(1,max(0,(t-{st:.3f})/0.16)))"
        filters.append(
            f"[bg{i}][c{i}]overlay=x=(W-w)/2:y='{y_expr}':enable='between(t,{st:.3f},{en:.3f})':shortest=0[bg{i + 1}]"
        )

    final_v = f"[bg{len(card_pngs)}]"
    audio_map = f"{audio_idx}:a"
    if mix_music and music_idx is not None:
        fade_in = min(0.8, total_duration * 0.15)
        fade_out = min(1.5, total_duration * 0.25)
        fade_out_start = max(0.0, total_duration - fade_out)

        trim_expr = (
            f"atrim=start={music_loop_trim_start:.3f}:duration={total_duration:.3f}"
            if music_loop_trim_start > 0
            else f"atrim=0:{total_duration:.3f}"
        )
        gain_expr = f"volume={music_gain_db:.2f}dB," if abs(music_gain_db) >= 0.05 else ""
        bgm_chain = (
            f"[{music_idx}:a]{trim_expr},asetpts=PTS-STARTPTS,"
            f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"highpass=f=35,"
            f"equalizer=f=2200:t=q:w=1.2:g=-3.0,"
            f"{gain_expr}"
            f"volume={music_volume:.3f},"
            f"afade=t=in:st=0:d={fade_in:.2f}:curve=qsin,"
            f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.2f}:curve=hsin"
        )

        if music_ducking:
            filters.append(
                f"[{audio_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"asplit=2[narr][narr_sc]"
            )
            filters.append(f"{bgm_chain}[bgm_pre]")
            filters.append(
                "[bgm_pre][narr_sc]sidechaincompress=threshold=0.05:ratio=2.2:attack=40:release=320:makeup=1[bgm]"
            )
        else:
            filters.append(
                f"[{audio_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[narr]"
            )
            filters.append(f"{bgm_chain}[bgm]")

        filters.append(
            "[narr][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            "alimiter=limit=0.95:attack=5:release=50[aout]"
        )
        audio_map = "[aout]"

    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", final_v,
        "-map", audio_map,
        "-t", f"{total_duration:.3f}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-movflags", "+faststart",
        str(out_path),
    ]
    return cmd


async def generate_video(
    meta: dict[str, Any],
    folder: Path,
    narrator: Narrator,
    *,
    voice: str | None = None,
    comment_voice: str | None = None,
    pace: float = DEFAULT_PACE,
    expand_slang: bool = True,
    use_ai: bool = False,
    ai_model: str | None = None,
    ai_fallback: bool = True,
    custom_scripts: dict[str, str] | None = None,
    include_ancestors: bool = False,
    reply_shortcodes: list[str] | None = None,
    max_replies: int = 0,
    background: str | None = None,
    bg_dir: Path | None = None,
    theme: Literal["light", "dark"] = "light",
    browser: Browser | None = None,
    auto_download_bg: bool = True,
    music_enabled: bool = True,
    music: str | None = None,
    music_volume: float = DEFAULT_MUSIC_VOLUME,
    music_start: float | None = None,
    music_dir: Path | None = None,
    auto_download_music: bool = True,
) -> VideoResult:
    """Generate a 9:16 Threads-over-Minecraft narrated MP4 video into `folder/videos/`."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is not installed on PATH. Install ffmpeg to generate videos.")

    if theme not in ("light", "dark"):
        raise ValueError(f"Unsupported theme {theme!r}: expected 'light' or 'dark'.")

    resolved_music_vol = validate_music_volume(music_volume)
    resolved_music_start = validate_music_start(music_start)

    items = select_entries(
        meta,
        folder,
        include_ancestors=include_ancestors,
        reply_shortcodes=reply_shortcodes,
        max_replies=max_replies,
    )
    if not items:
        raise ValueError("Nothing to render: post has no content.")

    bg_path = await asyncio.to_thread(pick_background, background, bg_dir, auto_download_bg)
    bg_duration, _, _ = await asyncio.to_thread(probe_video, bg_path)

    use_music = (
        bool(music_enabled)
        and resolved_music_vol > 0.0
        and (music is None or music.strip().lower() not in ("none", "off"))
    )
    music_path: Path | None = None
    music_duration: float | None = None
    if use_music:
        music_path = await asyncio.to_thread(pick_music, music, music_dir, auto_download_music)
        music_duration = await asyncio.to_thread(probe_audio, music_path)

    # 1. Synthesize Vietnamese narration per segment (CPU-heavy -> worker thread)
    segments, full_audio, sr, resolved_main, resolved_comment = await asyncio.to_thread(
        _synthesize_timeline,
        narrator,
        items,
        voice=voice,
        comment_voice=comment_voice,
        pace=pace,
        expand_slang=expand_slang,
        use_ai=use_ai,
        ai_model=ai_model,
        ai_fallback=ai_fallback,
        custom_scripts=custom_scripts,
    )
    total_duration = len(full_audio) / sr

    videos_dir = folder / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    n_replies = sum(1 for s in segments if s.kind == "reply")
    tag_parts = [slug(resolved_main)]
    if include_ancestors and meta.get("ancestors"):
        tag_parts.append("thread")
    if n_replies:
        tag_parts.append(f"{n_replies}c")
    tag_parts.append(theme)
    tag_parts.append(f"{int(time.time()) % 100000:05d}")
    filename = "-".join(tag_parts) + ".mp4"
    out_path = videos_dir / filename

    start_offset = 0.0
    if bg_duration is not None and bg_duration > total_duration + 2.0:
        start_offset = random.uniform(0.0, bg_duration - total_duration - 1.0)

    music_start_offset = 0.0
    music_gain_db = 0.0
    if music_path is not None:
        music_start_offset = await asyncio.to_thread(
            pick_music_start_offset,
            music_path,
            total_duration,
            duration=music_duration,
            explicit_start=resolved_music_start,
        )
        music_gain_db = await asyncio.to_thread(
            estimate_segment_gain_db,
            music_path,
            music_start_offset,
            total_duration,
        )

    with tempfile.TemporaryDirectory(prefix="threads-video-") as tmp:
        tmp_dir = Path(tmp)
        audio_path = tmp_dir / "narration.wav"
        _write_wav_pcm16(audio_path, full_audio, sr)

        # 2. Render Threads-style UI card PNGs (transparent, crisp Vietnamese typography + images)
        card_pngs = await render_cards_png(
            [s.card for s in segments],
            tmp_dir / "cards",
            theme=theme,
            browser=browser,
        )

        # 3. Composite with FFmpeg
        cmd = build_ffmpeg_command(
            ffmpeg=ffmpeg,
            bg_path=bg_path,
            bg_duration=bg_duration,
            card_pngs=card_pngs,
            segments=segments,
            audio_path=audio_path,
            out_path=out_path,
            total_duration=total_duration,
            start_offset=start_offset,
            music_path=music_path,
            music_duration=music_duration,
            music_volume=resolved_music_vol,
            music_start_offset=music_start_offset,
            music_gain_db=music_gain_db,
        )

        def _run_ffmpeg() -> None:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode != 0 or not out_path.is_file():
                err = (proc.stderr or proc.stdout or "ffmpeg failed").strip()
                raise RuntimeError(f"Video rendering failed: {err[-500:]}")

        await asyncio.to_thread(_run_ffmpeg)

    return VideoResult(
        path=out_path,
        filename=filename,
        duration=total_duration,
        width=VIDEO_WIDTH,
        height=VIDEO_HEIGHT,
        voice=resolved_main,
        comment_voice=resolved_comment,
        pace=validate_pace(pace),
        theme=theme,
        background=bg_path.name,
        segments=segments,
        music=music_path.name if music_path else None,
        music_volume=resolved_music_vol if music_path else 0.0,
        music_start=music_start_offset if music_path else None,
    )
