"""Local web UI: paste a Threads link, extract content, read aloud, and generate Minecraft Shorts/Reels videos."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .backgrounds import (
    default_backgrounds_dir,
    download_youtube_background,
    list_backgrounds,
    save_uploaded_background,
)
from .fetcher import ThreadsFetcher
from .parser import InvalidThreadsUrl, PostNotFound
from .saver import attach_local_urls, save_post
from .tts import DEFAULT_PACE, SAMPLE_VOICES, Narrator, slug
from .video import generate_video

OUTPUT_DIR = Path(os.environ.get("THREADS_OUTPUT_DIR", "output")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BACKGROUNDS_DIR = default_backgrounds_dir()
BACKGROUNDS_DIR.mkdir(parents=True, exist_ok=True)
_INDEX = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.fetcher = ThreadsFetcher()
    app.state.narrator = Narrator()  # the voice model loads on the first /api/voices, /api/speak, or /api/video call
    await app.state.fetcher.start()
    yield
    await app.state.fetcher.close()
    app.state.narrator.close()


app = FastAPI(title="Threads Extract", lifespan=lifespan)
app.mount("/output", StaticFiles(directory=OUTPUT_DIR), name="output")


class ExtractRequest(BaseModel):
    url: str
    ancestors: bool = True


class SpeakRequest(BaseModel):
    shortcode: str
    voice: str | None = None  # None = project default ("Trúc Ly")
    thread: bool = False  # for a reply, read the whole chain from the root post down
    pace: float = DEFAULT_PACE


class VideoRequest(BaseModel):
    shortcode: str
    voice: str | None = None
    comment_voice: str | None = None  # optional separate voice for replies/comments
    pace: float = DEFAULT_PACE
    include_ancestors: bool = False
    reply_shortcodes: list[str] = []
    background: str | None = None  # None or "random" = pick a random Minecraft clip
    theme: Literal["light", "dark"] = "light"
    expand_slang: bool = True


class YoutubeBackgroundRequest(BaseModel):
    url: str | None = None  # omit to fetch a default no-copyright Minecraft parkour clip
    name: str | None = None
    start_sec: int = 20
    duration_sec: int = 90


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return _INDEX


@app.post("/api/extract")
async def extract(req: ExtractRequest) -> dict:
    try:
        post = await app.state.fetcher.fetch(req.url, with_ancestors=req.ancestors)
    except InvalidThreadsUrl as e:
        raise HTTPException(400, str(e))
    except PostNotFound as e:
        raise HTTPException(404, str(e))
    folder, _, _ = await save_post(post, OUTPUT_DIR)
    data = json.loads((folder / "post.json").read_text(encoding="utf-8"))
    attach_local_urls(data, post.shortcode)
    data["folder"] = str(folder)
    return data


@app.get("/api/voices")
def voices() -> dict:
    narrator: Narrator = app.state.narrator
    return {
        "default": narrator.default_voice,
        "default_pace": narrator.default_pace,
        "samples": SAMPLE_VOICES,
        "voices": [v.to_dict() for v in narrator.voices()],
    }


@app.post("/api/speak")
def speak(req: SpeakRequest) -> dict:
    """Read an already-extracted post (from its saved post.json) aloud. Writes output/<code>/voices/<voice>.wav."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", req.shortcode):
        raise HTTPException(400, "Bad shortcode")
    meta_path = OUTPUT_DIR / req.shortcode / "post.json"
    if not meta_path.is_file():
        raise HTTPException(404, "Extract the post first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    posts = [*meta.get("ancestors", []), meta] if req.thread else [meta]
    text = "\n".join(p["text"] for p in posts if p.get("text", "").strip())

    narrator: Narrator = app.state.narrator
    try:
        voice = narrator.resolve(req.voice)
        name = f"{'thread-' if req.thread else ''}{slug(voice)}.wav"
        seconds = narrator.synthesize(text, voice, OUTPUT_DIR / req.shortcode / "voices" / name, pace=req.pace)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {
        "voice": voice,
        "pace": req.pace,
        "seconds": round(seconds, 1),
        "url": f"/output/{req.shortcode}/voices/{name}",
    }


@app.get("/api/backgrounds")
def backgrounds() -> dict:
    clips = list_backgrounds(BACKGROUNDS_DIR)
    return {
        "backgrounds": [c.to_dict() for c in clips],
        "ytdlp_available": shutil.which("yt-dlp") is not None,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "directory": str(BACKGROUNDS_DIR),
    }


@app.post("/api/backgrounds/youtube")
async def add_youtube_background(req: YoutubeBackgroundRequest) -> dict:
    try:
        clip = await asyncio.to_thread(
            download_youtube_background,
            req.url,
            BACKGROUNDS_DIR,
            req.name,
            req.start_sec,
            req.duration_sec,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    return {
        "added": clip.to_dict(),
        "backgrounds": [c.to_dict() for c in list_backgrounds(BACKGROUNDS_DIR)],
    }


@app.post("/api/backgrounds/upload")
async def upload_background(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    try:
        clip = await asyncio.to_thread(
            save_uploaded_background,
            file.filename or "background.mp4",
            content,
            BACKGROUNDS_DIR,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {
        "added": clip.to_dict(),
        "backgrounds": [c.to_dict() for c in list_backgrounds(BACKGROUNDS_DIR)],
    }


@app.post("/api/video")
async def create_video(req: VideoRequest) -> dict:
    """Generate a 9:16 Threads-over-Minecraft narrated video for an extracted post."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", req.shortcode):
        raise HTTPException(400, "Bad shortcode")
    folder = OUTPUT_DIR / req.shortcode
    meta_path = folder / "post.json"
    if not meta_path.is_file():
        raise HTTPException(404, "Extract the post first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    narrator: Narrator = app.state.narrator
    fetcher = getattr(app.state, "fetcher", None)
    browser = getattr(fetcher, "_browser", None) if fetcher is not None else None
    try:
        result = await generate_video(
            meta,
            folder,
            narrator,
            voice=req.voice,
            comment_voice=req.comment_voice or None,
            pace=req.pace,
            expand_slang=req.expand_slang,
            include_ancestors=req.include_ancestors,
            reply_shortcodes=req.reply_shortcodes,
            background=req.background,
            bg_dir=BACKGROUNDS_DIR,
            theme=req.theme,
            browser=browser,
        )
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    return result.to_dict(req.shortcode)


def main() -> None:
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Threads Extract web UI.")
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "0.0.0.0"),
        help="Interface to bind to (default: $HOST or 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8080")),
        help="Port to listen on (default: $PORT or 8080)",
    )
    args = parser.parse_args()

    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"Listening on http://{args.host}:{args.port} (local: http://{display_host}:{args.port})")
    uvicorn.run(app, host=args.host, port=args.port)
