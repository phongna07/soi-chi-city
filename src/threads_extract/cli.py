"""Command line: `threads-extract <url> [...]`, or run with no URL to paste links interactively."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .fetcher import ThreadsFetcher
from .history import HistoryStore
from .music import DEFAULT_MUSIC_VOLUME, validate_music_start, validate_music_volume
from .normalizer import DEFAULT_AI_MODEL, AINormalizerError, normalize_text_ai_detailed
from .parser import InvalidThreadsUrl, PostNotFound, ThreadPost
from .saver import save_post
from .tts import DEFAULT_PACE, DEFAULT_VOICE, SAMPLE_VOICES, Narrator, prepare_text, validate_pace
from .video import generate_video


def resolve_comment_order(replies: list[dict], spec: str) -> list[str]:
    """Parse a comma-separated list of 1-based comment numbers or shortcodes into ordered reply shortcodes."""
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not tokens:
        return []
    by_code = {str(r.get("shortcode")): str(r.get("shortcode")) for r in replies if r.get("shortcode")}
    ordered: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        code: str | None = None
        if tok.isdigit():
            idx = int(tok)
            if 1 <= idx <= len(replies):
                raw_code = replies[idx - 1].get("shortcode")
                code = str(raw_code) if raw_code else None
            else:
                raise ValueError(f"Comment #{idx} is out of range (only {len(replies)} comment(s) extracted).")
        elif tok in by_code:
            code = by_code[tok]
        else:
            raise ValueError(f"Unknown comment selector {tok!r}: use 1-based numbers (e.g. 3,1,2) or reply shortcodes.")
        if code and code not in seen:
            seen.add(code)
            ordered.append(code)
    return ordered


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
           pace: float = DEFAULT_PACE, use_ai: bool = False, ai_model: str | None = None,
           history: HistoryStore | None = None) -> None:
    print(f"Reading aloud with {len(voices)} voice(s) at {pace:g}x"
          + (f" [AI: {ai_model or DEFAULT_AI_MODEL}]" if use_ai else "") + "…"
          + (" (loading the voice model first)" if narrator._tts is None else ""))
    meta = post.to_dict()
    for name, path, seconds in narrator.read_post(
        post, folder, voices, include_thread=whole_thread, pace=pace, use_ai=use_ai, ai_model=ai_model
    ):
        if history is not None:
            history.record_audio(
                meta=meta,
                path=path,
                url=f"/output/{post.shortcode}/voices/{path.name}",
                voice=name,
                pace=pace,
                duration=seconds,
                include_ancestors=whole_thread,
                use_ai=use_ai,
                ai_model=ai_model,
            )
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
               comment_order: str | None = None,
               comment_voice: str | None = None, bg: str | None = None, theme: str = "light",
               music_enabled: bool = True, music: str | None = None, music_volume: float = DEFAULT_MUSIC_VOLUME,
               music_start: float | None = None,
               use_ai: bool = False, ai_model: str | None = None, preview_normalize: bool = False) -> int:
    failures = 0
    history = HistoryStore(out / "history.db") if (make_video or (narrator and voices)) else None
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
                        _speak, narrator, post, folder or out / post.shortcode, voices, whole_thread, pace, use_ai, ai_model, history
                    )
                if make_video and narrator and folder is not None:
                    meta = json.loads((folder / "post.json").read_text(encoding="utf-8"))
                    chosen_voice = voices[0] if voices else None
                    ordered_codes: list[str] | None = None
                    if comment_order:
                        ordered_codes = resolve_comment_order(list(meta.get("replies") or []), comment_order)
                    n_comments = len(ordered_codes) if ordered_codes is not None else comments
                    print(f"Generating 9:16 video ({theme} card, {pace:g}x pace"
                          + (f", +{n_comments} comment(s)" if n_comments else "")
                          + (f", order={comment_order}" if comment_order else "")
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
                        reply_shortcodes=ordered_codes,
                        max_replies=comments if ordered_codes is None else 0,
                        background=bg,
                        theme=theme,  # type: ignore[arg-type]
                        browser=await fetcher.ensure_browser(),
                        music_enabled=music_enabled,
                        music=music,
                        music_volume=music_volume,
                        music_start=music_start,
                    )
                    if history is not None:
                        history.record_video(
                            meta=meta,
                            result=res,
                            include_ancestors=whole_thread,
                            reply_shortcodes=ordered_codes,
                            use_ai=use_ai,
                            ai_model=ai_model,
                        )
                    if res.music:
                        at = f"@{int(res.music_start // 60)}:{int(res.music_start % 60):02d}" if res.music_start is not None else ""
                        music_note = f", bgm={res.music}{at}"
                    else:
                        music_note = ", bgm=off"
                    print(f"  Video ({res.duration:.1f}s, bg={res.background}{music_note}): {res.path.resolve()}")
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
    vid.add_argument("--comment-order", default=None, metavar="LIST",
                     help="Comma-separated 1-based comment numbers or shortcodes in exact playback order, e.g. 3,1,2")
    vid.add_argument("--comment-voice", default=None, metavar="NAME",
                     help="Optional separate voice for reading comments in --video")
    vid.add_argument("--bg", default=None, metavar="PATH_OR_NAME",
                     help="Minecraft background video path, filename in assets/backgrounds/, or 'random'")
    vid.add_argument("--music", default=None, metavar="PATH_OR_NAME",
                     help="Background music path, filename in assets/music/, or 'random' (enabled by default)")
    vid.add_argument("--no-music", action="store_true",
                     help="Disable background music in --video")
    vid.add_argument("--music-volume", type=float, default=DEFAULT_MUSIC_VOLUME, metavar="VOL",
                     help=f"Background music volume 0.0-1.0 (default: {DEFAULT_MUSIC_VOLUME:g})")
    vid.add_argument("--music-start", type=float, default=None, metavar="SEC",
                     help="Background music start timestamp in seconds (default: auto-detect best hook/chorus)")
    vid.add_argument("--theme", choices=["light", "dark"], default="light",
                     help="Threads card theme in --video (default: light)")
    vid.add_argument("--history", nargs="?", const=20, type=int, metavar="N",
                     help="Show the N most recent generated clips saved in SQLite history (default: 20) and exit")

    ai = p.add_argument_group("AI text normalization (Ollama / Qwen3.5-9B)")
    ai.add_argument("--ai", action="store_true",
                    help=f"Use local Ollama ({DEFAULT_AI_MODEL}) to convert Vietnamese slang/abbreviations into natural TTS text")
    ai.add_argument("--ai-model", default=None, metavar="MODEL",
                    help=f"Ollama model for AI normalization (default: {DEFAULT_AI_MODEL})")
    ai.add_argument("--normalize", action="store_true",
                    help="Print before/after AI normalization preview for the post and its comments")

    args = p.parse_args()

    if args.history is not None:
        store = HistoryStore(args.out / "history.db")
        records, total = store.list_clips(limit=max(1, args.history))
        if not records:
            print(f"No clips in history ({store.db_path}).")
            return
        print(f"Clip history ({len(records)} of {total}) — {store.db_path}\n")
        for r in records:
            kind_tag = "VID" if r.kind == "video" else "AUD"
            author = f"@{r.author}" if r.author else r.shortcode
            snippet = (r.post_text or "").replace("\n", " ")[:60]
            print(f"#{r.id:<4} [{kind_tag}] {r.created_at}  {r.duration:5.1f}s  {author:<18}  {r.filename}")
            if snippet:
                print(f"       {snippet}")
        return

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
        music_volume = validate_music_volume(args.music_volume)
        music_start = validate_music_start(args.music_start)
    except ValueError as e:
        p.error(str(e))

    wants_video = bool(
        args.video or args.comment_order or (args.comments > 0 and not args.normalize) or args.comment_voice or args.bg
    )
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
            comment_order=args.comment_order,
            comment_voice=comment_voice,
            bg=args.bg,
            theme=args.theme,
            music_enabled=not args.no_music,
            music=args.music,
            music_volume=music_volume,
            music_start=music_start,
            use_ai=bool(args.ai),
            ai_model=args.ai_model,
            preview_normalize=bool(args.normalize),
        )))
    except (KeyboardInterrupt, EOFError):
        pass
