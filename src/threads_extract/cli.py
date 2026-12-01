"""Command line: `threads-extract <url> [...]`, or run with no URL to paste links interactively."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .fetcher import ThreadsFetcher
from .normalizer import DEFAULT_AI_MODEL, AINormalizerError, normalize_text_ai_detailed
from .parser import InvalidThreadsUrl, PostNotFound, ThreadPost
from .saver import save_post
from .tts import DEFAULT_PACE, DEFAULT_VOICE, SAMPLE_VOICES, Narrator, prepare_text, validate_pace
from .video import generate_video


def _fmt_counts(post: ThreadPost) -> str:
    parts = []
    if post.like_count is not None:
        parts.append(f"♥ {post.like_count}")
    if post.reply_count is not None:
        parts.append(f"💬 {post.reply_count}")
    if post.repost_count is not None:
        parts.append(f"↻ {post.repost_count}")
    if post.reshare_count is not None:
        parts.append(f"↗ {post.reshare_count}")
    return "  ".join(parts)


def _print_ancestors(post: ThreadPost) -> None:
    if not post.ancestors and post.ancestors_complete:
        return
    print(f"\nThread ({len(post.ancestors)} post(s) above this reply):")
    if not post.ancestors_complete:
        print("  [earlier posts unavailable]")
    for depth, a in enumerate(post.ancestors):
        pad = "  " * depth
        media = f"  [{len(a.media)} media]" if a.media else ""
        print(f"{pad}@{a.author}  —  {a.url}{media}")
        for line in (a.text or "(no text)").splitlines():
            print(f"{pad}  │ {line}")


def _print_post(post: ThreadPost, folder: Path | None) -> None:
    _print_ancestors(post)
    print(f"\n@{post.author}  —  {post.url}")
    counts = _fmt_counts(post)
    if counts:
        print(counts)
    print("-" * 60)
    print(post.text or "(no text)")
    print("-" * 60)
    for i, m in enumerate(post.media, 1):
        print(f"[{i}] {m.type} {m.width}x{m.height}  {m.url[:100]}…")
    if not post.media:
        print("(no images)")
    if post.replies:
        print(f"\nTop comments ({len(post.replies)} extracted):")
        for idx, r in enumerate(post.replies[:5], 1):
            snippet = (r.text or "(media)").replace("\n", " ")[:90]
            likes = f" (♥ {r.like_count})" if r.like_count else ""
            print(f"  {idx}. @{r.author}{likes}: {snippet}")
    if folder:
        print(f"Saved to: {folder.resolve()}")


def _speak(narrator: Narrator, post: ThreadPost, folder: Path, voices: list[str], whole_thread: bool,
           pace: float = DEFAULT_PACE, use_ai: bool = False, ai_model: str | None = None) -> None:
    print(f"Reading aloud with {len(voices)} voice(s) at {pace:g}x"
          + (f" [AI: {ai_model or DEFAULT_AI_MODEL}]" if use_ai else "") + "…"
          + (" (loading the voice model first)" if narrator._tts is None else ""))
    for name, path, seconds in narrator.read_post(
        post, folder, voices, include_thread=whole_thread, pace=pace, use_ai=use_ai, ai_model=ai_model
    ):
        print(f"  {name:<16} {seconds:5.1f}s  {path.resolve()}")


def _preview_normalize(post: ThreadPost, max_comments: int, ai_model: str | None) -> None:
    import httpx

    model_name = ai_model or DEFAULT_AI_MODEL
    print(f"\nAI Normalization Preview (Ollama: {model_name}):")
    with httpx.Client() as client:
        if post.text.strip():
            res = normalize_text_ai_detailed(post.text, model=model_name, client=client)
            print(f"\n[POST] @{post.author} ({res.elapsed_s:.2f}s)")
            print(f"  RAW  : {post.text}")
            print(f"  REGEX: {prepare_text(post.text)}")
            print(f"  AI   : {res.normalized}")
        replies = post.replies[:max_comments] if max_comments > 0 else post.replies
        for idx, rep in enumerate(replies, 1):
            if not rep.text.strip():
                continue
            res = normalize_text_ai_detailed(rep.text, context=post.text or None, model=model_name, client=client)
            print(f"\n[COMMENT {idx}/{len(replies)}] @{rep.author} ({res.elapsed_s:.2f}s)")
            print(f"  RAW  : {rep.text}")
            print(f"  REGEX: {prepare_text(rep.text)}")
            print(f"  AI   : {res.normalized}")


async def _run(urls: list[str], out: Path, download: bool, as_json: bool, ancestors: bool = True,
               narrator: Narrator | None = None, voices: list[str] | None = None, whole_thread: bool = False,
               pace: float = DEFAULT_PACE, make_video: bool = False, comments: int = 0,
               comment_voice: str | None = None, bg: str | None = None, theme: str = "light",
               use_ai: bool = False, ai_model: str | None = None, preview_normalize: bool = False) -> int:
    failures = 0
    async with ThreadsFetcher() as fetcher:

        async def handle(url: str) -> None:
            nonlocal failures
            try:
                post = await fetcher.fetch(url, with_ancestors=ancestors)
                need_save = download or make_video
                folder = (await save_post(post, out))[0] if need_save else None
                if as_json:
                    print(json.dumps(post.to_dict(), ensure_ascii=False, indent=2))
                else:
                    _print_post(post, folder)
                if preview_normalize:
                    await asyncio.to_thread(_preview_normalize, post, comments, ai_model)
                if narrator and voices and not make_video:
                    await asyncio.to_thread(
                        _speak, narrator, post, folder or out / post.shortcode, voices, whole_thread, pace, use_ai, ai_model
                    )
                if make_video and narrator and folder is not None:
                    meta = json.loads((folder / "post.json").read_text(encoding="utf-8"))
                    chosen_voice = voices[0] if voices else None
                    print(f"Generating 9:16 video ({theme} card, {pace:g}x pace"
                          + (f", +{comments} comment(s)" if comments else "")
                          + (f", AI={ai_model or DEFAULT_AI_MODEL}" if use_ai else "") + ")…")
                    res = await generate_video(
                        meta,
                        folder,
                        narrator,
                        voice=chosen_voice,
                        comment_voice=comment_voice,
                        pace=pace,
                        use_ai=use_ai,
                        ai_model=ai_model,
                        include_ancestors=whole_thread,
                        max_replies=comments,
                        background=bg,
                        theme=theme,  # type: ignore[arg-type]
                        browser=fetcher._browser,
                    )
                    print(f"  Video ({res.duration:.1f}s, bg={res.background}): {res.path.resolve()}")
            except (InvalidThreadsUrl, PostNotFound, AINormalizerError, ValueError, FileNotFoundError, RuntimeError) as e:
                failures += 1
                print(f"Error: {e}", file=sys.stderr)

        if urls:
            for url in urls:
                await handle(url)
        else:
            print("Paste a Threads post link and press Enter (empty line or Ctrl+C to quit).")
            loop = asyncio.get_running_loop()
            while True:
                line = (await loop.run_in_executor(None, input, "> ")).strip()
                if not line:
                    break
                await handle(line)
    return 1 if failures else 0


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # Windows console + non-ASCII captions

    p = argparse.ArgumentParser(prog="threads-extract", description="Extract text, images, voice, and 9:16 videos from Threads posts.")
    p.add_argument("urls", nargs="*", help="Threads post link(s). Omit to paste links interactively.")
    p.add_argument("-o", "--out", type=Path, default=Path("output"), help="Output folder (default: ./output)")
    p.add_argument("--no-download", action="store_true", help="Only print; don't save text/images to disk")
    p.add_argument("--json", action="store_true", help="Print the result as JSON")
    p.add_argument("--no-ancestors", action="store_true", help="For a reply, skip fetching the posts above it")

    tts = p.add_argument_group("voice (VieNeu-TTS)")
    tts.add_argument("--voice", action="append", nargs="?", const="default", metavar="NAME",
                     help=f'Read the post aloud with this voice (default: {DEFAULT_VOICE}), e.g. --voice "Hải Đăng". '
                          'Repeatable. Omit NAME or use "default" for the default voice.')
    tts.add_argument("--pace", type=float, default=None, metavar="X",
                     help=f"Speaking pace multiplier, e.g. 1.0 or 1.2 (default: {DEFAULT_PACE:g})")
    tts.add_argument("--voice-samples", nargs="?", const="picks", choices=["picks", "all"],
                     help=f"Read the post with several voices to compare: picks = {len(SAMPLE_VOICES)} varied voices "
                          "(default), all = every preset voice")
    tts.add_argument("--read-thread", action="store_true",
                     help="For a reply, read/show the whole chain from the root post down, not just the reply")
    tts.add_argument("--list-voices", action="store_true", help="List the available voices and exit")

    vid = p.add_argument_group("video (9:16 Minecraft + Threads card)")
    vid.add_argument("--video", action="store_true",
                     help="Generate a 9:16 vertical MP4 video with Minecraft gameplay + Threads UI card + voice")
    vid.add_argument("--comments", type=int, default=0, metavar="N",
                     help="Include up to N top comments/replies after the post in the video (default: 0)")
    vid.add_argument("--comment-voice", default=None, metavar="NAME",
                     help="Optional separate voice for reading comments in --video")
    vid.add_argument("--bg", default=None, metavar="PATH_OR_NAME",
                     help="Minecraft background video path, filename in assets/backgrounds/, or 'random'")
    vid.add_argument("--theme", choices=["light", "dark"], default="light",
                     help="Threads card theme in --video (default: light)")

    ai = p.add_argument_group("AI text normalization (Ollama / Qwen3.5-9B)")
    ai.add_argument("--ai", action="store_true",
                    help=f"Use local Ollama ({DEFAULT_AI_MODEL}) to convert Vietnamese slang/abbreviations into natural TTS text")
    ai.add_argument("--ai-model", default=None, metavar="MODEL",
                    help=f"Ollama model for AI normalization (default: {DEFAULT_AI_MODEL})")
    ai.add_argument("--normalize", action="store_true",
                    help="Print before/after AI normalization preview for the post and its comments")

    args = p.parse_args()

    if args.list_voices:
        narrator = Narrator()
        default = narrator.default_voice
        for v in narrator.voices():
            mark = "*" if v.name == default else ("+" if v.featured else " ")
            print(f"{mark} {v.name:<16} {v.description}")
        print(f"\n* default ({default}, {DEFAULT_PACE:g}x pace)   + editors' pick")
        return

    try:
        pace = validate_pace(DEFAULT_PACE if args.pace is None else args.pace)
    except ValueError as e:
        p.error(str(e))

    wants_video = bool(args.video or (args.comments > 0 and not args.normalize) or args.comment_voice or args.bg)
    wants_tts = bool(wants_video or args.voice or args.voice_samples or args.read_thread or args.pace is not None)
    narrator = Narrator() if wants_tts else None
    voices: list[str] = []
    comment_voice: str | None = None
    if narrator:
        requested = list(args.voice or [])
        if not requested and not args.voice_samples:
            requested = ["default"]
        try:
            voices = [narrator.resolve(v) for v in requested]  # fail before fetching anything
            if args.comment_voice:
                comment_voice = narrator.resolve(args.comment_voice)
        except ValueError as e:
            p.error(str(e))
        if args.voice_samples == "picks":
            voices += SAMPLE_VOICES
        elif args.voice_samples == "all":
            voices += [v.name for v in narrator.voices()]
    try:
        sys.exit(asyncio.run(_run(
            args.urls,
            args.out,
            not args.no_download,
            args.json,
            not args.no_ancestors,
            narrator,
            list(dict.fromkeys(voices)),
            args.read_thread,
            pace,
            make_video=wants_video,
            comments=max(0, args.comments),
            comment_voice=comment_voice,
            bg=args.bg,
            theme=args.theme,
            use_ai=bool(args.ai),
            ai_model=args.ai_model,
            preview_normalize=bool(args.normalize),
        )))
    except (KeyboardInterrupt, EOFError):
        pass
