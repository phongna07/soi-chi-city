# threads-extract

Paste a Threads post link, get its text and images.

Threads renders posts with JavaScript, so a plain HTTP request returns an empty page. This tool opens the
post in headless Chromium (Playwright) as a normal logged-out visitor, reads the post JSON that the page
embeds, and saves the caption plus the highest-resolution version of every image (carousels and videos too).

## Setup (once)

```powershell
uv sync
uv run playwright install chromium
```

## Use

Web page: paste a link and it extracts immediately.

```powershell
uv run threads-extract-web
# or choose host/port (defaults: HOST=0.0.0.0, PORT=8080)
uv run threads-extract-web --host 0.0.0.0 --port 8080
```

Then open http://127.0.0.1:8080 (or `http://<server-ip>:8080` from another machine).

Command line:

```powershell
uv run threads-extract https://www.threads.com/@zuck/post/C27tpcvx77t
uv run threads-extract              # interactive: paste links one per line
uv run threads-extract URL --json --no-download
uv run threads-extract URL --no-ancestors   # for a reply, skip the posts above it
```

Output goes to `output/<shortcode>/`: `post.txt`, `post.json` (author, text, media URLs and sizes), and
`01.webp`, `02.jpg`, … in post order.

Replies: if the link points at a comment (at any nesting depth), every post above it is fetched too, from
the thread's root down to the comment's direct parent. They appear in `post.json` under `ancestors` (root
first), in `thread.txt` as the whole conversation, and their media is saved as `a1-01.jpg`, `a2-01.jpg`, …
(`a1` is the root). Threads embeds a reply's ancestors in its page; if a deep thread leaves some out, the
missing parent's own page is loaded (up to 50 ancestors). If a parent was deleted or is private, the chain
stops there and `ancestors_complete` is `false`.

## Read aloud (VieNeu-TTS)

Posts can be read aloud in Vietnamese with [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) (v3 Turbo,
48 kHz). It runs on the CPU, so no GPU is needed. The first use downloads the model and takes about 10 s to load.
After that, a sentence takes about a second. Default voice is **Trúc Ly** at **1.1x** pace.

```powershell
uv run threads-extract --list-voices                       # 25 preset voices: gender · region · style
uv run threads-extract URL --voice                         # read the post with the default voice (Trúc Ly, 1.1x)
uv run threads-extract URL --voice "Hải Đăng" --pace 1.0   # pick another voice or pace
uv run threads-extract URL --voice-samples                 # same post, 11 varied voices, to compare
uv run threads-extract URL --voice-samples all             # every preset voice
uv run threads-extract URL --voice-samples --read-thread   # for a reply: read root post → reply
```

Audio goes to `output/<shortcode>/voices/<voice>.wav` (`thread-<voice>.wav` with `--read-thread`). In the
web page, each extracted post has a voice picker, pace selector (default `1.1x`), **Read aloud** and **Compare
voices** buttons, and a player for each clip.

Before reading, the text is tidied: links and emoticons like `:)))` are dropped, line breaks become sentence
breaks, and common teen-code is expanded (`t` → tao, `r` → rồi, `nma` → nhưng mà, `k`/`ko` → không,
`đc` → được, …). Swear abbreviations are read letter by letter (`vl` → "vê lờ"). The list is `SLANG` in
`tts.py`. Pass `expand_slang=False` to `Narrator.synthesize` to read the raw text.

### AI Vietnamese Normalization (Local Ollama · Qwen3.5-9B)

For heavy Threads slang, abbreviations, missing diacritics, and special characters that the static regex
list cannot catch (`cvien 10p`, `đy xm`, `ik chang`, `conan`, `Thât a`, phone numbers…) — while preserving
common English words used inline like `viết app` or `shop online` — enable local AI
normalization via [Ollama](https://ollama.com) with `qwen3.5:9b`:

```bash
ollama pull qwen3.5:9b
uv run threads-extract URL --normalize --comments 5      # preview raw vs regex vs AI text
uv run threads-extract URL --voice --ai                  # TTS using Qwen3.5-9B normalized text
uv run threads-extract URL --video --comments 3 --ai     # 9:16 video using Qwen3.5-9B narration
```

In the web UI (`uv run threads-extract-web`), **AI chuẩn hóa tiếng Việt (`qwen3.5:9b`)** is enabled
automatically when Ollama has the model ready, with a **Preview AI script** button before rendering.
Configure via `OLLAMA_HOST` (default `http://127.0.0.1:11434`) and `THREADS_AI_MODEL` (default `qwen3.5:9b`).

## Generate 9:16 Video (Minecraft + Threads UI + Voice)

Turn any extracted post (plus its images, engagement counts, and selected comments) into a vertical 1080×1920 MP4
video with Minecraft parkour gameplay in the background, a crisp Threads-style card overlay, and synced Vietnamese
narration. Requires `ffmpeg` (and `yt-dlp` if auto-downloading Minecraft clips from YouTube).

In the web UI (`uv run threads-extract-web`), check any extracted comments you want included, drag (`⋮⋮`) or use
`↑` / `↓` (plus `Sort by likes`, `Reverse`, `Reset order`) in **Speaking & Video Order** to arrange the exact order
they appear and are spoken, choose voices, card theme (`Light` or `Dark`), and Minecraft background (random, YouTube
download, or upload), then click **Generate Video**. All generated video and audio clips are saved automatically to a
local SQLite database (`output/history.db`, override with `THREADS_HISTORY_DB`) and can be browsed, searched, played,
re-opened in Studio, or deleted from the **History** tab.

From the command line:

```powershell
uv run threads-extract URL --video
uv run threads-extract URL --video --comments 3 --voice "Trúc Ly" --comment-voice "Hải Đăng"
uv run threads-extract URL --video --comment-order 3,1,2   # custom comment appearance & narration order
uv run threads-extract URL --video --read-thread --theme dark --bg minecraft-parkour-1.mp4
uv run threads-extract --history                           # view recent clips from output/history.db
```

Generated videos are saved to `output/<shortcode>/videos/*.mp4`, and clip history is stored in `output/history.db`. Background clips live in `assets/backgrounds/`.

From Python:

```python
from threads_extract import fetch_post
post = await fetch_post("https://www.threads.net/@user/post/CODE")
post.text, [m.url for m in post.images]
post.like_count, post.reply_count, post.repost_count, post.reshare_count
[(a.author, a.text) for a in post.ancestors]   # reply chain above it, root first
[(r.author, r.text) for r in post.replies]     # top replies/comments below it
```

Accepted links: `threads.com` or `threads.net`, `/@user/post/CODE`, `/t/CODE`, or share links
`/share/ID` (from the app's Share button), with or without query strings. Share links are resolved by
following Threads' HTTP redirect, with a headless-browser fallback if that ever stops working.

## Tests

```powershell
uv run pytest            # offline parser, TTS, card & video tests
uv run pytest -m live    # hits threads.com
```

## Limits

- Public posts only; private or deleted posts return "not found".
- Read-aloud: the teen-code list picks one reading for ambiguous abbreviations (`t` → tao, not tôi;
  `th` → thằng), so some posts will read slightly off.
- Replies below a post are limited to the top replies embedded in the initial page payload (~15–20 comments).
- Relies on Threads' page structure; if Meta changes it, `parser.py` is the place to adjust.
