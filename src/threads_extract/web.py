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

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .backgrounds import (
    default_backgrounds_dir,
    download_youtube_background,
    list_backgrounds,
    save_uploaded_background,
)
from .fetcher import ThreadsFetcher
from .history import HistoryStore
from .music import (
    DEFAULT_MUSIC_VOLUME,
    default_music_dir,
    delete_music,
    download_youtube_music,
    list_music,
    resolve_music_file,
    save_uploaded_music,
)
from .normalizer import (
    AINormalizerError,
    check_ollama_status,
    normalize_text_ai_detailed,
)
from .parser import InvalidThreadsUrl, PostNotFound
from .saver import attach_local_urls, save_post
from .tts import DEFAULT_PACE, SAMPLE_VOICES, Narrator, prepare_text, unique_voice_path
from .video import generate_video

OUTPUT_DIR = Path(os.environ.get("THREADS_OUTPUT_DIR", "output")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BACKGROUNDS_DIR = default_backgrounds_dir()
BACKGROUNDS_DIR.mkdir(parents=True, exist_ok=True)
MUSIC_DIR = default_music_dir()
MUSIC_DIR.mkdir(parents=True, exist_ok=True)
_INDEX = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
_HISTORY_STORES: dict[Path, HistoryStore] = {}
_DOWNLOADABLE_SUFFIXES = frozenset(
    {".mp4", ".mov", ".webm", ".mkv", ".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".jpg", ".jpeg", ".png", ".webp"}
)


def _download_url_for(rel_url: str) -> str:
    prefix = "/output/"
    if rel_url.startswith(prefix):
        return f"/api/download/{rel_url[len(prefix):]}"
    return rel_url


def get_history_store() -> HistoryStore:
    """Return the SQLite HistoryStore for the current OUTPUT_DIR (or THREADS_HISTORY_DB)."""
    env_path = os.environ.get("THREADS_HISTORY_DB")
    db_path = Path(env_path).resolve() if env_path else (OUTPUT_DIR / "history.db").resolve()
    store = _HISTORY_STORES.get(db_path)
    if store is None:
        is_new = not db_path.exists()
        store = HistoryStore(db_path)
        if is_new:
            store.import_existing(OUTPUT_DIR)
        _HISTORY_STORES[db_path] = store
    return store


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_history_store()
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
    use_ai: bool = False
    ai_model: str | None = None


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
    use_ai: bool = False
    ai_model: str | None = None
    custom_scripts: dict[str, str] | None = None  # optional pre-normalized / user-edited TTS scripts by shortcode
    music_enabled: bool = True
    music: str | None = None  # None or "random" = pick a random copyright-free TikTok track
    music_volume: float = DEFAULT_MUSIC_VOLUME
    music_start: float | None = None  # None = auto-pick best hook/chorus; >= 0 = explicit start seconds


class NormalizeRequest(BaseModel):
    text: str | None = None
    context: str | None = None
    shortcode: str | None = None
    reply_shortcodes: list[str] | None = None
    include_ancestors: bool = False
    include_replies: bool = True
    model: str | None = None


class YoutubeBackgroundRequest(BaseModel):
    url: str | None = None  # omit to fetch a default no-copyright Minecraft parkour clip
    name: str | None = None
    start_sec: int = 20
    duration_sec: int = 90


class YoutubeMusicRequest(BaseModel):
    url: str | None = None  # omit to fetch a default no-copyright TikTok lofi track
    name: str | None = None


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return _INDEX


@app.api_route("/api/download/{file_path:path}", methods=["GET", "HEAD"])
def download_output_file(file_path: str) -> FileResponse:
    """Force-download an output media file (prevents iOS Safari from opening fullscreen AVPlayer)."""
    root = OUTPUT_DIR.resolve()
    candidate = (root / file_path).resolve()
    if (
        not candidate.is_relative_to(root)
        or not candidate.is_file()
        or candidate.suffix.lower() not in _DOWNLOADABLE_SUFFIXES
    ):
        raise HTTPException(404, "File not found")
    return FileResponse(
        candidate,
        media_type="application/octet-stream",
        filename=candidate.name,
        content_disposition_type="attachment",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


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


@app.get("/api/posts/{shortcode}")
def get_saved_post(shortcode: str) -> dict:
    """Load an already-extracted post from disk without re-scraping Threads."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", shortcode):
        raise HTTPException(400, "Bad shortcode")
    folder = OUTPUT_DIR / shortcode
    meta_path = folder / "post.json"
    if not meta_path.is_file():
        raise HTTPException(404, "Saved post not found")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    attach_local_urls(data, shortcode)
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

    store = get_history_store()
    narrator: Narrator = app.state.narrator
    try:
        voice = narrator.resolve(req.voice)
        out_path = unique_voice_path(
            OUTPUT_DIR / req.shortcode / "voices",
            voice,
            include_thread=req.thread,
            pace=req.pace,
            use_ai=req.use_ai,
        )
        seconds = narrator.synthesize(
            text,
            voice,
            out_path,
            pace=req.pace,
            use_ai=req.use_ai,
            ai_model=req.ai_model,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    url = f"/output/{req.shortcode}/voices/{out_path.name}"
    record = store.record_audio(
        meta=meta,
        path=out_path,
        url=url,
        voice=voice,
        pace=req.pace,
        duration=seconds,
        include_ancestors=req.thread,
        use_ai=req.use_ai,
        ai_model=req.ai_model,
    )
    return {
        "history_id": record.id,
        "created_at": record.created_at,
        "voice": voice,
        "pace": req.pace,
        "seconds": round(seconds, 1),
        "url": url,
        "download_url": _download_url_for(url),
    }


@app.get("/api/ai/status")
async def ai_status(model: str | None = None) -> dict:
    return await asyncio.to_thread(check_ollama_status, model=model)


@app.post("/api/normalize")
async def normalize_endpoint(req: NormalizeRequest) -> dict:
    """Normalize raw text or an extracted post + selected replies into clean Vietnamese TTS text via Ollama."""
    import httpx

    if req.text is not None:
        try:
            res = await asyncio.to_thread(
                normalize_text_ai_detailed,
                req.text,
                context=req.context,
                model=req.model,
            )
        except AINormalizerError as e:
            raise HTTPException(503, str(e))
        return {
            "model": res.model,
            "items": [
                {
                    "kind": "text",
                    "raw": res.raw,
                    "regex": prepare_text(res.raw),
                    "normalized": res.normalized,
                    "elapsed_s": round(res.elapsed_s, 2),
                }
            ],
        }

    if not req.shortcode or not re.fullmatch(r"[A-Za-z0-9_-]+", req.shortcode):
        raise HTTPException(400, "Provide either `text` or a valid `shortcode`.")
    meta_path = OUTPUT_DIR / req.shortcode / "post.json"
    if not meta_path.is_file():
        raise HTTPException(404, "Extract the post first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    def _run_batch() -> dict:
        main_text = str(meta.get("text") or "")
        items: list[dict] = []
        used_model = req.model or ""
        with httpx.Client() as client:
            if req.include_ancestors:
                for anc in list(meta.get("ancestors") or []):
                    atext = str(anc.get("text") or "")
                    if not atext.strip():
                        continue
                    res = normalize_text_ai_detailed(atext, model=req.model, client=client)
                    used_model = res.model
                    items.append(
                        {
                            "kind": "ancestor",
                            "shortcode": anc.get("shortcode"),
                            "author": anc.get("author"),
                            "raw": res.raw,
                            "regex": prepare_text(res.raw),
                            "normalized": res.normalized,
                            "elapsed_s": round(res.elapsed_s, 2),
                        }
                    )
            if main_text.strip():
                res = normalize_text_ai_detailed(main_text, model=req.model, client=client)
                used_model = res.model
                items.append(
                    {
                        "kind": "post",
                        "shortcode": meta.get("shortcode"),
                        "author": meta.get("author"),
                        "raw": res.raw,
                        "regex": prepare_text(res.raw),
                        "normalized": res.normalized,
                        "elapsed_s": round(res.elapsed_s, 2),
                    }
                )
            if req.include_replies:
                replies = list(meta.get("replies") or [])
                if req.reply_shortcodes is not None:
                    by_code = {str(r.get("shortcode")): r for r in replies if r.get("shortcode")}
                    seen: set[str] = set()
                    ordered: list[dict] = []
                    for code in req.reply_shortcodes:
                        key = str(code)
                        if key in by_code and key not in seen:
                            seen.add(key)
                            ordered.append(by_code[key])
                    replies = ordered
                for rep in replies:
                    rtext = str(rep.get("text") or "")
                    if not rtext.strip():
                        continue
                    res = normalize_text_ai_detailed(
                        rtext,
                        context=main_text or None,
                        model=req.model,
                        client=client,
                    )
                    used_model = res.model
                    items.append(
                        {
                            "kind": "reply",
                            "shortcode": rep.get("shortcode"),
                            "author": rep.get("author"),
                            "raw": res.raw,
                            "regex": prepare_text(res.raw),
                            "normalized": res.normalized,
                            "elapsed_s": round(res.elapsed_s, 2),
                        }
                    )
        return {"model": used_model, "items": items}

    try:
        return await asyncio.to_thread(_run_batch)
    except AINormalizerError as e:
        raise HTTPException(503, str(e))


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


@app.get("/api/music")
async def music_tracks() -> dict:
    tracks = await asyncio.to_thread(list_music, MUSIC_DIR)
    return {
        "tracks": [t.to_dict() for t in tracks],
        "default_volume": DEFAULT_MUSIC_VOLUME,
        "ytdlp_available": shutil.which("yt-dlp") is not None,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "directory": str(MUSIC_DIR),
    }


@app.api_route("/api/music/file/{filename}", methods=["GET", "HEAD"])
def get_music_file(filename: str) -> FileResponse:
    try:
        path = resolve_music_file(filename, MUSIC_DIR)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    return FileResponse(path)


@app.delete("/api/music/{filename}")
async def remove_music_file(filename: str) -> dict:
    try:
        await asyncio.to_thread(delete_music, filename, MUSIC_DIR)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    tracks = await asyncio.to_thread(list_music, MUSIC_DIR)
    return {
        "deleted": filename,
        "tracks": [t.to_dict() for t in tracks],
    }


@app.post("/api/music/youtube")
async def add_youtube_music(req: YoutubeMusicRequest) -> dict:
    try:
        track = await asyncio.to_thread(
            download_youtube_music,
            req.url,
            MUSIC_DIR,
            req.name,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    return {
        "added": track.to_dict(),
        "tracks": [t.to_dict() for t in list_music(MUSIC_DIR)],
    }


@app.post("/api/music/upload")
async def upload_music(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    try:
        track = await asyncio.to_thread(
            save_uploaded_music,
            file.filename or "track.mp3",
            content,
            MUSIC_DIR,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {
        "added": track.to_dict(),
        "tracks": [t.to_dict() for t in list_music(MUSIC_DIR)],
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

    store = get_history_store()
    narrator: Narrator = app.state.narrator
    fetcher = getattr(app.state, "fetcher", None)
    browser = await fetcher.ensure_browser() if fetcher is not None else None
    try:
        result = await generate_video(
            meta,
            folder,
            narrator,
            voice=req.voice,
            comment_voice=req.comment_voice or None,
            pace=req.pace,
            expand_slang=req.expand_slang,
            use_ai=req.use_ai,
            ai_model=req.ai_model,
            custom_scripts=req.custom_scripts,
            include_ancestors=req.include_ancestors,
            reply_shortcodes=req.reply_shortcodes,
            background=req.background,
            bg_dir=BACKGROUNDS_DIR,
            theme=req.theme,
            browser=browser,
            music_enabled=req.music_enabled,
            music=req.music,
            music_volume=req.music_volume,
            music_start=req.music_start,
            music_dir=MUSIC_DIR,
        )
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(500, str(e))

    record = await asyncio.to_thread(
        store.record_video,
        meta=meta,
        result=result,
        include_ancestors=req.include_ancestors,
        reply_shortcodes=req.reply_shortcodes,
        use_ai=req.use_ai,
        ai_model=req.ai_model,
    )
    payload = result.to_dict(req.shortcode)
    payload["history_id"] = record.id
    payload["created_at"] = record.created_at
    payload["reply_shortcodes"] = record.reply_shortcodes
    return payload


@app.get("/api/history")
def list_history(
    kind: Literal["all", "video", "audio"] = Query("all"),
    q: str | None = Query(None),
    shortcode: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict:
    """List saved clip history from the local SQLite database, newest first."""
    store = get_history_store()
    kind_filter = None if kind == "all" else kind
    records, total = store.list_clips(
        kind=kind_filter,
        shortcode=shortcode,
        query=q,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [r.to_dict(output_dir=OUTPUT_DIR) for r in records],
        "total": total,
        "counts": store.counts(),
        "limit": limit,
        "offset": offset,
        "db_path": str(store.db_path),
    }


@app.get("/api/history/{clip_id}")
def get_history_item(clip_id: int) -> dict:
    """Fetch one clip record by ID."""
    record = get_history_store().get(clip_id)
    if record is None:
        raise HTTPException(404, "History entry not found")
    return record.to_dict(output_dir=OUTPUT_DIR)


@app.delete("/api/history/{clip_id}")
def delete_history_item(clip_id: int, delete_file: bool = Query(False)) -> dict:
    """Delete a clip entry from SQLite history (and optionally remove the file on disk)."""
    store = get_history_store()
    deleted = store.delete(clip_id, delete_file=delete_file, allowed_root=OUTPUT_DIR)
    if not deleted:
        raise HTTPException(404, "History entry not found")
    return {"deleted": True, "id": clip_id, "counts": store.counts()}


@app.post("/api/history/sync")
def sync_history() -> dict:
    """Scan OUTPUT_DIR for any generated clips not yet recorded in SQLite."""
    store = get_history_store()
    added = store.import_existing(OUTPUT_DIR)
    return {"added": added, "counts": store.counts()}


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
