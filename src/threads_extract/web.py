"""Local web UI: paste a Threads link, see the text and images. Run with `threads-extract-web`."""

from __future__ import annotations

import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .fetcher import ThreadsFetcher
from .parser import InvalidThreadsUrl, PostNotFound
from .saver import save_post
from .tts import DEFAULT_PACE, SAMPLE_VOICES, Narrator, slug

OUTPUT_DIR = Path(os.environ.get("THREADS_OUTPUT_DIR", "output")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_INDEX = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.fetcher = ThreadsFetcher()
    app.state.narrator = Narrator()  # the voice model loads on the first /api/voices or /api/speak call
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
    folder, files, ancestor_files = await save_post(post, OUTPUT_DIR)
    data = post.to_dict()
    # Serve downloaded copies; Threads' CDN links expire and may block hotlinking.
    for entry, names in [(data, files), *zip(data["ancestors"], ancestor_files)]:
        for m, name in zip(entry["media"], names):
            m["local_url"] = f"/output/{post.shortcode}/{name}"
    data["folder"] = str(folder)
    return data


@app.get("/api/voices")
def voices() -> dict:
    narrator: Narrator = app.state.narrator
    return {"default": narrator.default_voice, "default_pace": narrator.default_pace,
            "samples": SAMPLE_VOICES, "voices": [v.to_dict() for v in narrator.voices()]}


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
    return {"voice": voice, "pace": req.pace, "seconds": round(seconds, 1),
            "url": f"/output/{req.shortcode}/voices/{name}"}


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"Open http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
