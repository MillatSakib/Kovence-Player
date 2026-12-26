"""Content-addressed ASR, translation, and TTS caches with LRU eviction."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _sha1_hex(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def make_asr_key(
    file_fingerprint: str,
    model_id: str,
    src_lang: str,
    buffer_seconds: int,
    startup_window_seconds: int,
    window_start: float,
    audio_track: int = 0,
) -> str:
    # v6: includes audio_track and invalidates pre-fix wrong-language/runaway ASR windows
    raw = f"v6|{file_fingerprint}|{model_id}|{src_lang}|{int(audio_track)}|{buffer_seconds}|{startup_window_seconds}|{window_start:.3f}"
    return _sha1_hex(raw)


def make_translate_key(text: str, src: str, dst: str, provider: str) -> str:
    return _sha1_hex(f"{text}|{src}|{dst}|{provider}")


def make_tts_key(text: str, voice: str, rate: str, pitch: str, volume: str) -> str:
    # v2: invalidates pre-trim MP3 clips that contained hidden leading/trailing dead silence
    return _sha1_hex(f"v2|{text}|{voice}|{rate}|{pitch}|{volume}")


def make_dub_state_key(
    file_fingerprint: str,
    target_lang: str,
    audio_track: int,
    source_lang_cfg: str = "auto",
) -> str:
    return _sha1_hex(f"ds1|{file_fingerprint}|{target_lang}|{int(audio_track)}|{source_lang_cfg}")


def measure_mp3_bytes_duration(data: bytes) -> float:
    """Measure in-memory MP3 duration in seconds using mutagen; returns 0.0 on corrupt/invalid."""
    if not data:
        return 0.0
    try:
        from mutagen.mp3 import MP3
        info = MP3(fileobj=io.BytesIO(data)).info
        dur = float(getattr(info, "length", 0.0) or 0.0)
        return dur if (math.isfinite(dur) and dur > 0.0) else 0.0
    except Exception:
        return 0.0


def measure_mp3_duration(source: Path | bytes) -> float:
    """Measure MP3 duration in seconds from either Path or raw bytes; returns 0.0 on corrupt/invalid."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return measure_mp3_bytes_duration(bytes(source))
    path = Path(source)
    if not path.exists() or path.stat().st_size <= 0:
        return 0.0
    try:
        from mutagen.mp3 import MP3
        info = MP3(str(path)).info
        dur = float(getattr(info, "length", 0.0) or 0.0)
        return dur if (math.isfinite(dur) and dur > 0.0) else 0.0
    except Exception:
        return 0.0


class CacheManager:
    """Manages ASR window cache, translation cache, and TTS clip cache with LRU eviction."""

    def __init__(self, cache_dir: Path, max_gb: float = 2.0) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Legacy directory attribute kept for compatibility; real clips now live inside the single DB file.
        self.tts_dir = self.cache_dir / "tts_clips"
        self._cleanup_stale_temp_files()
        self.max_bytes = max(10 * 1024 * 1024, int(max_gb * 1024 * 1024 * 1024))
        self._lock = threading.RLock()
        self._db_path = self.cache_dir / "livedub_cache.db"
        self._conn: sqlite3.Connection | None = None
        self._closed: bool = False
        self._active_state_key: str | None = None
        self._evict_write_counter: int = 0
        self._open_and_init_db()

    def _cleanup_stale_temp_files(self) -> None:
        """Remove any leftover transient temp files (.*.part / .*.mp3) without disturbing cached assets."""
        try:
            for d in (self.cache_dir, self.tts_dir):
                if not d.exists():
                    continue
                with os.scandir(d) as it:
                    for ent in it:
                        name = ent.name
                        if (
                            name.startswith("livedub_preview_")
                            or (name.startswith(".") and (name.endswith(".part") or name.endswith(".mp3") or name.endswith(".tmp")))
                        ):
                            try:
                                Path(ent.path).unlink(missing_ok=True)
                            except OSError:
                                pass
        except OSError:
            pass

    @staticmethod
    def _configure_single_file_pragmas(conn: sqlite3.Connection) -> None:
        """Keep SQLite strictly in single-file mode (no -wal / -shm / -journal files on disk)."""
        try:
            mode_row = conn.execute("PRAGMA journal_mode").fetchone()
            if mode_row and str(mode_row[0]).lower() == "wal":
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:
            pass
        try:
            av_row = conn.execute("PRAGMA auto_vacuum").fetchone()
            has_tables = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1"
            ).fetchone()
            if av_row and int(av_row[0]) == 0 and has_tables is None:
                conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
        except Exception:
            pass
        conn.execute("PRAGMA journal_mode=MEMORY")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA synchronous=NORMAL")

    def _open_and_init_db(self) -> None:
        def _safe_unlink(p: Path) -> None:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

        try:
            self._conn = sqlite3.connect(str(self._db_path), timeout=10.0, check_same_thread=False)
            self._configure_single_file_pragmas(self._conn)
            for suffix in ("-wal", "-shm", "-journal"):
                _safe_unlink(Path(f"{self._db_path}{suffix}"))
            self._init_db()
        except sqlite3.DatabaseError as exc:
            msg = str(exc).lower()
            is_corrupt = (not isinstance(exc, sqlite3.OperationalError)) or any(
                tok in msg for tok in ("malformed", "not a database", "corrupt", "file is encrypted")
            )
            if not is_corrupt:
                self.close()
                raise
            logger.warning("Corrupt SQLite cache (%s); resetting %s", exc, self._db_path)
            self.close()
            try:
                if self._db_path.exists():
                    corrupt_bak = self._db_path.with_suffix(".db.corrupt")
                    _safe_unlink(corrupt_bak)
                    self._db_path.replace(corrupt_bak)
            except OSError:
                _safe_unlink(self._db_path)
            for suffix in ("-wal", "-shm", "-journal"):
                _safe_unlink(Path(f"{self._db_path}{suffix}"))
            self._closed = False
            self._conn = sqlite3.connect(str(self._db_path), timeout=10.0, check_same_thread=False)
            self._configure_single_file_pragmas(self._conn)
            self._init_db()

    def set_max_gb(self, max_gb: float) -> None:
        with self._lock:
            self.max_bytes = max(10 * 1024 * 1024, int(max_gb * 1024 * 1024 * 1024))

    def _connect(self) -> sqlite3.Connection:
        # Return the single persistent connection. Never resurrect after explicit close().
        if self._closed:
            raise RuntimeError("CacheManager is closed")
        if self._conn is None:
            self._conn = sqlite3.connect(str(self._db_path), timeout=10.0, check_same_thread=False)
            self._configure_single_file_pragmas(self._conn)
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._closed = True
            try:
                if self._conn is not None:
                    self._conn.close()
            except Exception:
                pass
            finally:
                self._conn = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def set_active_dub_state_key(self, state_key: str | None) -> None:
        with self._lock:
            self._active_state_key = state_key

    def _maybe_evict_throttled(self, weight: int = 1) -> None:
        should_check = False
        with self._lock:
            if self._closed:
                return
            self._evict_write_counter += max(1, int(weight))
            if self._evict_write_counter >= 16:
                self._evict_write_counter = 0
                should_check = True
        if not should_check:
            try:
                if self._db_path.exists() and self._db_path.stat().st_size > self.max_bytes:
                    should_check = True
            except OSError:
                pass
        if should_check:
            self.evict_if_needed()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS asr_cache (
                    key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    last_used REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translate_cache (
                    key TEXT PRIMARY KEY,
                    dst_text TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    last_used REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tts_index (
                    key TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    duration REAL NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    last_used REAL NOT NULL,
                    audio_data BLOB
                )
                """
            )
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(tts_index)").fetchall()}
            if "audio_data" not in cols:
                conn.execute("ALTER TABLE tts_index ADD COLUMN audio_data BLOB")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dub_state (
                    state_key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    # --- ASR cache ---

    def get_asr_window(self, key: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT payload FROM asr_cache WHERE key = ?", (key,)).fetchone()
            if not row:
                return None
            try:
                data = json.loads(row[0])
                if not isinstance(data, dict) or "sentences" not in data or "next_start" not in data:
                    raise ValueError("Invalid ASR cache entry")
                conn.execute("UPDATE asr_cache SET last_used = ? WHERE key = ?", (now, key))
                conn.commit()
                return data
            except Exception:
                conn.execute("DELETE FROM asr_cache WHERE key = ?", (key,))
                conn.commit()
                return None

    def put_asr_window(self, key: str, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False)
        now = time.time()
        size = len(raw.encode("utf-8"))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO asr_cache (key, payload, size_bytes, last_used)
                VALUES (?, ?, ?, ?)
                """,
                (key, raw, size, now),
            )
            conn.commit()
        self.evict_if_needed()

    # --- Translation cache ---

    def get_translation(self, text: str, src: str, dst: str, provider: str) -> str | None:
        key = make_translate_key(text, src, dst, provider)
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT dst_text FROM translate_cache WHERE key = ?", (key,)).fetchone()
            if not row:
                return None
            conn.execute("UPDATE translate_cache SET last_used = ? WHERE key = ?", (now, key))
            conn.commit()
            return str(row[0])

    def put_translation(self, text: str, src: str, dst: str, provider: str, dst_text: str) -> None:
        key = make_translate_key(text, src, dst, provider)
        now = time.time()
        size = len(dst_text.encode("utf-8"))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO translate_cache (key, dst_text, size_bytes, last_used)
                VALUES (?, ?, ?, ?)
                """,
                (key, dst_text, size, now),
            )
            conn.commit()
        self._maybe_evict_throttled(weight=1)

    # --- Persistent Dub Session State (single container DB) ---

    def get_dub_state(self, state_key: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT payload FROM dub_state WHERE state_key = ?", (state_key,)).fetchone()
            if not row:
                return None
            try:
                data = json.loads(row[0])
                return data if isinstance(data, dict) else None
            except Exception:
                conn.execute("DELETE FROM dub_state WHERE state_key = ?", (state_key,))
                conn.commit()
                return None

    def put_dub_state(self, state_key: str, payload: dict[str, Any], *, skip_evict: bool = False) -> None:
        raw = json.dumps(payload, ensure_ascii=False)
        now = time.time()
        size = len(raw.encode("utf-8"))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO dub_state (state_key, payload, size_bytes, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (state_key, raw, size, now),
            )
            conn.commit()
        if not skip_evict:
            self._maybe_evict_throttled(weight=4)

    def delete_dub_state(self, state_key: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM dub_state WHERE state_key = ?", (state_key,))
            conn.commit()

    # --- TTS clip cache (single-file BLOB store + legacy path compatibility) ---

    def tts_clip_path(self, key: str) -> Path:
        self.tts_dir.mkdir(parents=True, exist_ok=True)
        return self.tts_dir / f"{key}.mp3"

    def has_tts_bytes(self, key: str) -> bool:
        """Return True if a valid TTS clip exists for `key` (in single DB or legacy file)."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT duration, size_bytes, (audio_data IS NOT NULL), filename FROM tts_index WHERE key = ?",
                (key,),
            ).fetchone()
            if row:
                dur = float(row[0] or 0.0)
                if math.isfinite(dur) and dur >= 0.20 and bool(row[2]) and int(row[1] or 0) > 0:
                    return True
            fname = str(row[3]) if (row and row[3]) else f"{key}.mp3"
        legacy = self.tts_dir / fname
        try:
            return legacy.exists() and legacy.stat().st_size > 0 and measure_mp3_duration(legacy) >= 0.20
        except OSError:
            return False

    def get_tts_bytes(self, key: str) -> tuple[bytes, float] | None:
        """Return `(mp3_bytes, duration)` from single DB (lazily migrating any legacy external MP3)."""
        def _safe_unlink(p: Path) -> None:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT audio_data, duration, filename FROM tts_index WHERE key = ?",
                (key,),
            ).fetchone()
            if row and row[0] is not None:
                data = bytes(row[0])
                raw_dur = float(row[1] or 0.0)
                dur = raw_dur if (math.isfinite(raw_dur) and raw_dur > 0.0) else measure_mp3_bytes_duration(data)
                if not data or not math.isfinite(dur) or dur < 0.20:
                    conn.execute("DELETE FROM tts_index WHERE key = ?", (key,))
                    conn.commit()
                    return None
                conn.execute("UPDATE tts_index SET last_used = ? WHERE key = ?", (now, key))
                conn.commit()
                return data, dur
            fname = str(row[2]) if (row and row[2]) else f"{key}.mp3"
            legacy_path = self.tts_dir / fname
            try:
                exists_ok = legacy_path.exists() and legacy_path.stat().st_size > 0
            except OSError:
                exists_ok = False
            if not exists_ok:
                if row:
                    conn.execute("DELETE FROM tts_index WHERE key = ?", (key,))
                    conn.commit()
                _safe_unlink(legacy_path)
                return None
            try:
                data = legacy_path.read_bytes()
            except OSError:
                return None
            raw_dur = float(row[1]) if (row and row[1] is not None) else 0.0
            dur = raw_dur if (math.isfinite(raw_dur) and raw_dur > 0.0) else measure_mp3_bytes_duration(data)
            if not data or not math.isfinite(dur) or dur < 0.20:
                conn.execute("DELETE FROM tts_index WHERE key = ?", (key,))
                conn.commit()
                _safe_unlink(legacy_path)
                return None
            # Fold legacy on-disk clip into the single SQLite DB container and remove external file
            conn.execute(
                """
                INSERT OR REPLACE INTO tts_index (key, filename, duration, size_bytes, last_used, audio_data)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, "", dur, len(data), now, sqlite3.Binary(data)),
            )
            conn.commit()
            _safe_unlink(legacy_path)
            return data, dur

    def put_tts_bytes(self, key: str, data: bytes, duration: float) -> None:
        """Persist synthesized MP3 clip bytes directly inside the single DB container."""
        dur = float(duration)
        if not data or not math.isfinite(dur) or dur < 0.20:
            return
        size = len(data)
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO tts_index (key, filename, duration, size_bytes, last_used, audio_data)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, "", dur, size, now, sqlite3.Binary(data)),
            )
            conn.commit()
        try:
            legacy = self.tts_dir / f"{key}.mp3"
            if legacy.exists():
                legacy.unlink(missing_ok=True)
        except OSError:
            pass
        self.evict_if_needed()

    def get_tts_clip(self, key: str) -> tuple[Path, float] | None:
        """Return `(path, duration)` for legacy external-file callers; deletes invalid files."""
        def _safe_unlink(p: Path) -> None:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

        path = self.tts_dir / f"{key}.mp3"
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT duration, (audio_data IS NOT NULL) FROM tts_index WHERE key = ?", (key,)).fetchone()
            try:
                exists_ok = path.exists() and path.stat().st_size > 0
            except OSError:
                exists_ok = False
            if not exists_ok:
                if row and not row[1]:
                    conn.execute("DELETE FROM tts_index WHERE key = ?", (key,))
                    conn.commit()
                _safe_unlink(path)
                return None

            dur = float(row[0]) if (row and row[0] is not None) else measure_mp3_duration(path)
            if not math.isfinite(dur) or dur < 0.20:
                conn.execute("DELETE FROM tts_index WHERE key = ?", (key,))
                conn.commit()
                _safe_unlink(path)
                return None

            if not row:
                try:
                    sz = path.stat().st_size
                except OSError:
                    return None
                conn.execute(
                    "INSERT OR REPLACE INTO tts_index (key, filename, duration, size_bytes, last_used, audio_data) VALUES (?, ?, ?, ?, ?, NULL)",
                    (key, path.name, dur, sz, now),
                )
            else:
                conn.execute("UPDATE tts_index SET last_used = ? WHERE key = ?", (now, key))
            conn.commit()
            return path, dur

    def put_tts_clip(self, key: str, path: Path, duration: float) -> None:
        dur = float(duration)
        if not path.exists() or not math.isfinite(dur) or dur < 0.20:
            return
        try:
            size = path.stat().st_size
        except OSError:
            return
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO tts_index (key, filename, duration, size_bytes, last_used, audio_data)
                VALUES (?, ?, ?, ?, ?, NULL)
                """,
                (key, path.name, dur, size, now),
            )
            conn.commit()
        self.evict_if_needed()

    def delete_tts_entry(self, key: str) -> None:
        """Delete a single TTS entry from SQLite (and remove any legacy MP3)."""
        if not key:
            return
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT filename FROM tts_index WHERE key = ?",
                (key,),
            ).fetchone()
            conn.execute("DELETE FROM tts_index WHERE key = ?", (key,))
            conn.commit()
        fname = str(row[0]) if (row and row[0]) else f"{key}.mp3"
        try:
            (self.tts_dir / fname).unlink(missing_ok=True)
        except OSError:
            pass

    # --- Size & LRU Eviction ---

    def get_cache_size_bytes(self) -> int:
        total = 0
        if self._db_path.exists():
            total += self._db_path.stat().st_size
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM tts_index WHERE audio_data IS NULL AND filename != ''"
            ).fetchone()
            if row and row[0]:
                total += int(row[0])
        return total

    def evict_if_needed(self) -> None:
        with self._lock:
            if self._closed:
                return
            current = self.get_cache_size_bytes()
            if current <= self.max_bytes:
                return

            evicted_blob = False
            with self._connect() as conn:
                payload_row = conn.execute(
                    "SELECT "
                    "(SELECT COALESCE(SUM(size_bytes), 0) FROM tts_index) + "
                    "(SELECT COALESCE(SUM(size_bytes), 0) FROM asr_cache) + "
                    "(SELECT COALESCE(SUM(size_bytes), 0) FROM translate_cache) + "
                    "(SELECT COALESCE(SUM(size_bytes), 0) FROM dub_state)"
                ).fetchone()
                removable_bytes = int(payload_row[0] or 0) if payload_row else 0
                page_size = int((conn.execute("PRAGMA page_size").fetchone() or (4096,))[0] or 4096)
                free_pages = int((conn.execute("PRAGMA freelist_count").fetchone() or (0,))[0] or 0)
                live_current = max(0, current - (free_pages * page_size))
                if live_current <= self.max_bytes:
                    self._reclaim_db_space_locked()
                    return
                current = live_current
                fixed_db_bytes = max(0, current - removable_bytes)
                target = min(
                    self.max_bytes,
                    fixed_db_bytes + int(max(0, self.max_bytes - fixed_db_bytes) * 0.85),
                )

                while current > target:
                    rows = conn.execute(
                        "SELECT key, filename, size_bytes, (audio_data IS NOT NULL) "
                        "FROM tts_index ORDER BY last_used ASC LIMIT 250"
                    ).fetchall()
                    if not rows:
                        break
                    del_keys: list[tuple[str]] = []
                    for key, fname, sz, has_blob in rows:
                        if current <= target:
                            break
                        if not has_blob and fname:
                            p = self.tts_dir / fname
                            try:
                                if p.exists():
                                    p.unlink()
                            except OSError:
                                pass
                        else:
                            evicted_blob = True
                        del_keys.append((key,))
                        current -= int(sz or 0)
                    if not del_keys:
                        break
                    conn.executemany("DELETE FROM tts_index WHERE key = ?", del_keys)

                def _evict_simple_table(sql_select: str, sql_delete: str, *params: object) -> None:
                    nonlocal current, evicted_blob
                    while current > target:
                        batch = conn.execute(sql_select, params).fetchall()
                        if not batch:
                            break
                        del_keys: list[tuple[str]] = []
                        for k, sz in batch:
                            if current <= target:
                                break
                            del_keys.append((k,))
                            current -= int(sz or 0)
                            evicted_blob = True
                        if not del_keys:
                            break
                        conn.executemany(sql_delete, del_keys)

                if current > target:
                    _evict_simple_table(
                        "SELECT key, size_bytes FROM asr_cache ORDER BY last_used ASC LIMIT 250",
                        "DELETE FROM asr_cache WHERE key = ?",
                    )
                if current > target:
                    _evict_simple_table(
                        "SELECT key, size_bytes FROM translate_cache ORDER BY last_used ASC LIMIT 250",
                        "DELETE FROM translate_cache WHERE key = ?",
                    )
                if current > target:
                    if self._active_state_key:
                        _evict_simple_table(
                            "SELECT state_key, size_bytes FROM dub_state WHERE state_key != ? ORDER BY updated_at ASC LIMIT 250",
                            "DELETE FROM dub_state WHERE state_key = ?",
                            self._active_state_key,
                        )
                    else:
                        _evict_simple_table(
                            "SELECT state_key, size_bytes FROM dub_state ORDER BY updated_at ASC LIMIT 250",
                            "DELETE FROM dub_state WHERE state_key = ?",
                        )

                conn.commit()
            if evicted_blob:
                self._reclaim_db_space_locked()

    def _reclaim_db_space_locked(self) -> None:
        try:
            with self._connect() as conn:
                av_row = conn.execute("PRAGMA auto_vacuum").fetchone()
                if av_row and int(av_row[0]) == 2:
                    # Reclaim freelist pages cleanly in bounded batches so large shrinks don't leave
                    # bloated free space behind.
                    for _ in range(16):
                        before_fp = int((conn.execute("PRAGMA freelist_count").fetchone() or (0,))[0] or 0)
                        if before_fp <= 0:
                            break
                        conn.execute("PRAGMA incremental_vacuum(4096)").fetchall()
                        after_fp = int((conn.execute("PRAGMA freelist_count").fetchone() or (0,))[0] or 0)
                        if after_fp >= before_fp:
                            break
                    conn.commit()
                    return
                page_size = int((conn.execute("PRAGMA page_size").fetchone() or (4096,))[0] or 4096)
                free_pages = int((conn.execute("PRAGMA freelist_count").fetchone() or (0,))[0] or 0)
                free_bytes = free_pages * page_size
                db_size = self._db_path.stat().st_size if self._db_path.exists() else 0
                if free_bytes >= max(8 * 1024 * 1024, db_size // 4):
                    conn.execute("PRAGMA temp_store=FILE")
                    try:
                        conn.execute("VACUUM")
                    finally:
                        conn.execute("PRAGMA temp_store=MEMORY")
        except Exception:
            pass

    def clear_all(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self.tts_dir.exists():
                shutil.rmtree(self.tts_dir, ignore_errors=True)
            with self._connect() as conn:
                conn.execute("DELETE FROM asr_cache")
                conn.execute("DELETE FROM translate_cache")
                conn.execute("DELETE FROM tts_index")
                conn.execute("DELETE FROM dub_state")
                conn.commit()
            try:
                with self._connect() as conn:
                    conn.execute("PRAGMA temp_store=FILE")
                    try:
                        conn.execute("VACUUM")
                    finally:
                        conn.execute("PRAGMA temp_store=MEMORY")
            except Exception:
                pass
