"""Local SQLite history store for generated video and audio clips."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .backgrounds import probe_video
from .music import DEFAULT_MUSIC_VOLUME

if TYPE_CHECKING:
    from .video import VideoResult

ClipKind = Literal["video", "audio"]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL DEFAULT 'video',
    shortcode TEXT NOT NULL,
    post_url TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    author_name TEXT NOT NULL DEFAULT '',
    post_text TEXT NOT NULL DEFAULT '',
    filename TEXT NOT NULL,
    rel_url TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_size INTEGER,
    duration REAL NOT NULL DEFAULT 0.0,
    width INTEGER,
    height INTEGER,
    voice TEXT NOT NULL DEFAULT '',
    comment_voice TEXT NOT NULL DEFAULT '',
    pace REAL NOT NULL DEFAULT 1.1,
    theme TEXT NOT NULL DEFAULT 'light',
    background TEXT NOT NULL DEFAULT '',
    music TEXT NOT NULL DEFAULT '',
    music_volume REAL NOT NULL DEFAULT 0.18,
    music_start REAL,
    include_ancestors INTEGER NOT NULL DEFAULT 0,
    use_ai INTEGER NOT NULL DEFAULT 0,
    ai_model TEXT,
    reply_shortcodes_json TEXT NOT NULL DEFAULT '[]',
    segments_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clips_created_at ON clips (created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_clips_shortcode ON clips (shortcode);
CREATE INDEX IF NOT EXISTS idx_clips_kind ON clips (kind);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts_to_utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_json_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except json.JSONDecodeError:
        return []


@dataclass(frozen=True)
class ClipRecord:
    id: int
    kind: ClipKind
    shortcode: str
    post_url: str
    author: str
    author_name: str
    post_text: str
    filename: str
    url: str
    path: str
    file_size: int | None
    duration: float
    width: int | None
    height: int | None
    voice: str
    comment_voice: str
    pace: float
    theme: str
    background: str
    music: str
    music_volume: float
    music_start: float | None
    include_ancestors: bool
    use_ai: bool
    ai_model: str | None
    reply_shortcodes: list[str]
    segments: list[dict[str, Any]]
    created_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "ClipRecord":
        kind_raw = row["kind"]
        kind: ClipKind = "audio" if kind_raw == "audio" else "video"
        keys = set(row.keys())
        music_val = str(row["music"] or "") if "music" in keys else ""
        music_vol_val = (
            float(row["music_volume"])
            if "music_volume" in keys and row["music_volume"] is not None
            else (DEFAULT_MUSIC_VOLUME if music_val else 0.0)
        )
        music_start_val = (
            float(row["music_start"])
            if "music_start" in keys and row["music_start"] is not None
            else None
        )
        return cls(
            id=int(row["id"]),
            kind=kind,
            shortcode=str(row["shortcode"]),
            post_url=str(row["post_url"] or ""),
            author=str(row["author"] or ""),
            author_name=str(row["author_name"] or ""),
            post_text=str(row["post_text"] or ""),
            filename=str(row["filename"]),
            url=str(row["rel_url"]),
            path=str(row["file_path"]),
            file_size=int(row["file_size"]) if row["file_size"] is not None else None,
            duration=float(row["duration"] or 0.0),
            width=int(row["width"]) if row["width"] is not None else None,
            height=int(row["height"]) if row["height"] is not None else None,
            voice=str(row["voice"] or ""),
            comment_voice=str(row["comment_voice"] or ""),
            pace=float(row["pace"] if row["pace"] is not None else 1.1),
            theme=str(row["theme"] or "light"),
            background=str(row["background"] or ""),
            music=music_val,
            music_volume=music_vol_val,
            music_start=music_start_val,
            include_ancestors=bool(row["include_ancestors"]),
            use_ai=bool(row["use_ai"]),
            ai_model=row["ai_model"],
            reply_shortcodes=[str(x) for x in _safe_json_list(row["reply_shortcodes_json"])],
            segments=[x for x in _safe_json_list(row["segments_json"]) if isinstance(x, dict)],
            created_at=str(row["created_at"]),
        )

    def to_dict(self, *, output_dir: Path | None = None, check_files: bool = True) -> dict[str, Any]:
        file_exists = False
        size = self.file_size
        if check_files:
            p = Path(self.path)
            if p.is_file():
                file_exists = True
                if size is None:
                    try:
                        size = p.stat().st_size
                    except OSError:
                        pass
            elif output_dir is not None:
                # Fallback lookup by relative URL under current output_dir (if directory moved)
                prefix = "/output/"
                if self.url.startswith(prefix):
                    candidate = output_dir / self.url[len(prefix) :]
                    if candidate.is_file():
                        file_exists = True
                        if size is None:
                            try:
                                size = candidate.stat().st_size
                            except OSError:
                                pass

        post_available = False
        if check_files and output_dir is not None and self.shortcode:
            post_available = (output_dir / self.shortcode / "post.json").is_file()
        elif check_files and self.path:
            # video lives in output/<code>/videos/<file>, audio in output/<code>/voices/<file>
            post_available = (Path(self.path).parent.parent / "post.json").is_file()

        download_url = (
            f"/api/download/{self.url[len('/output/'):]}"
            if self.url.startswith("/output/")
            else self.url
        )

        return {
            "id": self.id,
            "kind": self.kind,
            "shortcode": self.shortcode,
            "post_url": self.post_url,
            "author": self.author,
            "author_name": self.author_name,
            "post_text": self.post_text,
            "filename": self.filename,
            "url": self.url,
            "download_url": download_url,
            "path": self.path,
            "file_size": size,
            "size_mb": round(size / (1024 * 1024), 2) if size is not None else None,
            "file_exists": file_exists,
            "post_available": post_available,
            "duration": round(self.duration, 1),
            "width": self.width,
            "height": self.height,
            "voice": self.voice,
            "comment_voice": self.comment_voice,
            "pace": self.pace,
            "theme": self.theme,
            "background": self.background,
            "music": self.music,
            "music_volume": self.music_volume,
            "music_start": round(self.music_start, 1) if self.music_start is not None else None,
            "include_ancestors": self.include_ancestors,
            "use_ai": self.use_ai,
            "ai_model": self.ai_model,
            "reply_shortcodes": list(self.reply_shortcodes),
            "segments": list(self.segments),
            "created_at": self.created_at,
        }


class HistoryStore:
    """SQLite-backed store of generated video & audio clips."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA_SQL)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(clips)").fetchall()}
            if "music" not in cols:
                conn.execute("ALTER TABLE clips ADD COLUMN music TEXT NOT NULL DEFAULT ''")
            if "music_volume" not in cols:
                conn.execute(f"ALTER TABLE clips ADD COLUMN music_volume REAL NOT NULL DEFAULT {DEFAULT_MUSIC_VOLUME}")
            if "music_start" not in cols:
                conn.execute("ALTER TABLE clips ADD COLUMN music_start REAL")

    def add(
        self,
        *,
        kind: ClipKind,
        shortcode: str,
        filename: str,
        url: str,
        path: Path | str,
        duration: float = 0.0,
        post_url: str = "",
        author: str = "",
        author_name: str = "",
        post_text: str = "",
        file_size: int | None = None,
        width: int | None = None,
        height: int | None = None,
        voice: str = "",
        comment_voice: str = "",
        pace: float = 1.1,
        theme: str = "light",
        background: str = "",
        music: str = "",
        music_volume: float = 0.0,
        music_start: float | None = None,
        include_ancestors: bool = False,
        use_ai: bool = False,
        ai_model: str | None = None,
        reply_shortcodes: list[str] | None = None,
        segments: list[dict[str, Any]] | None = None,
        created_at: str | None = None,
    ) -> ClipRecord:
        file_path = Path(path).resolve()
        size = file_size
        if size is None and file_path.is_file():
            try:
                size = file_path.stat().st_size
            except OSError:
                size = None
        ts = created_at or _utc_now_iso()
        ordered_replies = [str(c) for c in (reply_shortcodes or [])]
        segs = list(segments or [])

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO clips (
                    kind, shortcode, post_url, author, author_name, post_text,
                    filename, rel_url, file_path, file_size,
                    duration, width, height,
                    voice, comment_voice, pace, theme, background, music, music_volume, music_start,
                    include_ancestors, use_ai, ai_model,
                    reply_shortcodes_json, segments_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kind,
                    shortcode,
                    post_url,
                    author,
                    author_name,
                    post_text,
                    filename,
                    url,
                    str(file_path),
                    size,
                    float(duration),
                    width,
                    height,
                    voice,
                    comment_voice,
                    float(pace),
                    theme,
                    background,
                    music,
                    float(music_volume),
                    float(music_start) if music_start is not None else None,
                    1 if include_ancestors else 0,
                    1 if use_ai else 0,
                    ai_model,
                    json.dumps(ordered_replies, ensure_ascii=False),
                    json.dumps(segs, ensure_ascii=False),
                    ts,
                ),
            )
            clip_id = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        assert row is not None
        return ClipRecord.from_row(row)

    def record_video(
        self,
        *,
        meta: dict[str, Any],
        result: VideoResult,
        include_ancestors: bool = False,
        reply_shortcodes: list[str] | None = None,
        use_ai: bool = False,
        ai_model: str | None = None,
    ) -> ClipRecord:
        shortcode = str(meta.get("shortcode") or result.path.parent.parent.name)
        seg_dicts = [s.to_dict() for s in result.segments]
        # Preserve the exact ordered reply shortcodes actually used in the video.
        used_replies = (
            [s.shortcode for s in result.segments if s.kind == "reply" and s.shortcode]
            if result.segments
            else list(reply_shortcodes or [])
        )
        return self.add(
            kind="video",
            shortcode=shortcode,
            post_url=str(meta.get("url") or ""),
            author=str(meta.get("author") or ""),
            author_name=str(meta.get("author_name") or ""),
            post_text=str(meta.get("text") or ""),
            filename=result.filename,
            url=f"/output/{shortcode}/videos/{result.filename}",
            path=result.path,
            duration=result.duration,
            width=result.width,
            height=result.height,
            voice=result.voice,
            comment_voice=result.comment_voice,
            pace=result.pace,
            theme=result.theme,
            background=result.background,
            music=result.music or "",
            music_volume=result.music_volume if result.music else 0.0,
            music_start=result.music_start if result.music else None,
            include_ancestors=include_ancestors,
            use_ai=use_ai,
            ai_model=ai_model if use_ai else None,
            reply_shortcodes=used_replies,
            segments=seg_dicts,
        )

    def record_audio(
        self,
        *,
        meta: dict[str, Any],
        path: Path,
        url: str,
        voice: str,
        pace: float,
        duration: float,
        include_ancestors: bool = False,
        use_ai: bool = False,
        ai_model: str | None = None,
    ) -> ClipRecord:
        shortcode = str(meta.get("shortcode") or path.parent.parent.name)
        return self.add(
            kind="audio",
            shortcode=shortcode,
            post_url=str(meta.get("url") or ""),
            author=str(meta.get("author") or ""),
            author_name=str(meta.get("author_name") or ""),
            post_text=str(meta.get("text") or ""),
            filename=path.name,
            url=url,
            path=path,
            duration=duration,
            voice=voice,
            comment_voice="",
            pace=pace,
            theme="",
            background="",
            include_ancestors=include_ancestors,
            use_ai=use_ai,
            ai_model=ai_model if use_ai else None,
            reply_shortcodes=[],
            segments=[],
        )

    def get(self, clip_id: int) -> ClipRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        return ClipRecord.from_row(row) if row is not None else None

    def list_clips(
        self,
        *,
        kind: str | None = None,
        shortcode: str | None = None,
        query: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ClipRecord], int]:
        where: list[str] = []
        params: list[Any] = []

        if kind in ("video", "audio"):
            where.append("kind = ?")
            params.append(kind)
        if shortcode:
            where.append("shortcode = ?")
            params.append(shortcode)
        if query and query.strip():
            like = f"%{query.strip().lower()}%"
            where.append(
                "("
                "lower(author) LIKE ? OR lower(author_name) LIKE ? OR lower(post_text) LIKE ? "
                "OR lower(shortcode) LIKE ? OR lower(filename) LIKE ? OR lower(voice) LIKE ? "
                "OR lower(comment_voice) LIKE ? OR lower(background) LIKE ? OR lower(music) LIKE ?"
                ")"
            )
            params.extend([like] * 9)

        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        safe_limit = max(1, min(int(limit), 200))
        safe_offset = max(0, int(offset))

        with self._connect() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) FROM clips {where_sql}", params).fetchone()[0])
            rows = conn.execute(
                f"SELECT * FROM clips {where_sql} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                [*params, safe_limit, safe_offset],
            ).fetchall()
        return [ClipRecord.from_row(r) for r in rows], total

    def counts(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT kind, COUNT(*) AS cnt FROM clips GROUP BY kind").fetchall()
        video = 0
        audio = 0
        for row in rows:
            if row["kind"] == "video":
                video = int(row["cnt"])
            elif row["kind"] == "audio":
                audio = int(row["cnt"])
        return {"all": video + audio, "video": video, "audio": audio}

    def delete(
        self,
        clip_id: int,
        *,
        delete_file: bool = False,
        allowed_root: Path | None = None,
    ) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT file_path FROM clips WHERE id = ?", (clip_id,)).fetchone()
            if row is None:
                return False
            file_path = Path(row["file_path"])
            conn.execute("DELETE FROM clips WHERE id = ?", (clip_id,))

        if delete_file:
            try:
                resolved = file_path.resolve()
                if allowed_root is not None:
                    root = allowed_root.resolve()
                    if resolved.is_relative_to(root) and resolved.is_file():
                        resolved.unlink(missing_ok=True)
                elif resolved.is_file():
                    resolved.unlink(missing_ok=True)
            except OSError:
                pass
        return True

    def import_existing(self, output_dir: Path) -> int:
        """Scan `output_dir/*/videos/*.mp4` and register any clips not yet in SQLite."""
        root = Path(output_dir).resolve()
        if not root.is_dir():
            return 0

        with self._connect() as conn:
            existing_paths = {
                str(Path(r["file_path"]).resolve())
                for r in conn.execute("SELECT file_path FROM clips").fetchall()
            }

        added = 0
        for post_dir in sorted(root.iterdir()):
            if not post_dir.is_dir():
                continue
            shortcode = post_dir.name
            videos_dir = post_dir / "videos"
            if not videos_dir.is_dir():
                continue

            meta: dict[str, Any] = {}
            meta_path = post_dir / "post.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    meta = {}

            for mp4 in sorted(videos_dir.glob("*.mp4")):
                resolved = mp4.resolve()
                if str(resolved) in existing_paths:
                    continue
                try:
                    st = resolved.stat()
                except OSError:
                    continue
                dur, w, h = probe_video(resolved)
                theme = "dark" if "-dark-" in mp4.name else "light"
                voice_guess = ""
                m = re.match(r"^([a-z0-9-]+?)(?:-(?:thread|\d+c|light|dark))-", mp4.name)
                if m:
                    voice_guess = m.group(1).replace("-", " ").title()
                self.add(
                    kind="video",
                    shortcode=str(meta.get("shortcode") or shortcode),
                    post_url=str(meta.get("url") or ""),
                    author=str(meta.get("author") or ""),
                    author_name=str(meta.get("author_name") or ""),
                    post_text=str(meta.get("text") or ""),
                    filename=mp4.name,
                    url=f"/output/{shortcode}/videos/{mp4.name}",
                    path=resolved,
                    file_size=st.st_size,
                    duration=dur or 0.0,
                    width=w,
                    height=h,
                    voice=voice_guess,
                    comment_voice=voice_guess,
                    theme=theme,
                    include_ancestors="-thread-" in mp4.name,
                    created_at=_ts_to_utc_iso(st.st_mtime),
                )
                existing_paths.add(str(resolved))
                added += 1
        return added
