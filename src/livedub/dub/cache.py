"""Content-addressed ASR, translation, and TTS caches with LRU eviction."""

from __future__ import annotations

import hashlib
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
) -> str:
    # v2: invalidates pre-fix comma-split / mid-sentence ASR cache entries
    raw = f"v2|{file_fingerprint}|{model_id}|{src_lang}|{buffer_seconds}|{startup_window_seconds}|{window_start:.3f}"
    return _sha1_hex(raw)


def make_translate_key(text: str, src: str, dst: str, provider: str) -> str:
    return _sha1_hex(f"{text}|{src}|{dst}|{provider}")


def make_tts_key(text: str, voice: str, rate: str, pitch: str, volume: str) -> str:
    # v2: invalidates pre-trim MP3 clips that contained hidden leading/trailing dead silence
    return _sha1_hex(f"v2|{text}|{voice}|{rate}|{pitch}|{volume}")


def measure_mp3_duration(path: Path) -> float:
    """Measure MP3 duration in seconds using mutagen; returns 0.0 on corrupt/invalid."""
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
        self.tts_dir = self.cache_dir / "tts_clips"
        self.tts_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max(10 * 1024 * 1024, int(max_gb * 1024 * 1024 * 1024))
        self._lock = threading.RLock()
        self._db_path = self.cache_dir / "livedub_cache.db"
        self._conn: sqlite3.Connection | None = None
        self._open_and_init_db()

    def _open_and_init_db(self) -> None:
        try:
            self._conn = sqlite3.connect(str(self._db_path), timeout=10.0, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._init_db()
        except sqlite3.DatabaseError as exc:
            logger.warning("Corrupt SQLite cache (%s); resetting %s", exc, self._db_path)
            self.close()
            try:
                if self._db_path.exists():
                    corrupt_bak = self._db_path.with_suffix(".db.corrupt")
                    corrupt_bak.unlink(missing_ok=True)
                    self._db_path.replace(corrupt_bak)
            except OSError:
                self._db_path.unlink(missing_ok=True)
            for suffix in ("-wal", "-shm"):
                Path(f"{self._db_path}{suffix}").unlink(missing_ok=True)
            self._conn = sqlite3.connect(str(self._db_path), timeout=10.0, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._init_db()

    def set_max_gb(self, max_gb: float) -> None:
        with self._lock:
            self.max_bytes = max(10 * 1024 * 1024, int(max_gb * 1024 * 1024 * 1024))

    def _connect(self) -> sqlite3.Connection:
        # Return the single persistent connection. Reconnect if it was closed.
        if self._conn is None:
            self._conn = sqlite3.connect(str(self._db_path), timeout=10.0, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
        return self._conn

    def close(self) -> None:
        with self._lock:
            try:
                if self._conn is not None:
                    self._conn.close()
            except Exception:
                pass
            finally:
                self._conn = None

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
                    last_used REAL NOT NULL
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

    # --- TTS clip cache ---

    def tts_clip_path(self, key: str) -> Path:
        return self.tts_dir / f"{key}.mp3"

    def get_tts_clip(self, key: str) -> tuple[Path, float] | None:
        """Return (path, duration) if cached clip exists and is valid; delete if corrupt."""
        path = self.tts_clip_path(key)
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT duration FROM tts_index WHERE key = ?", (key,)).fetchone()
            if not path.exists() or path.stat().st_size <= 0:
                if row:
                    conn.execute("DELETE FROM tts_index WHERE key = ?", (key,))
                    conn.commit()
                if path.exists():
                    path.unlink(missing_ok=True)
                return None

            dur = float(row[0]) if row else measure_mp3_duration(path)
            if dur <= 0.25:
                # Corrupt entry or micro-clip (e.g. broken G2P single-phoneme pop): delete and force regenerate
                conn.execute("DELETE FROM tts_index WHERE key = ?", (key,))
                conn.commit()
                path.unlink(missing_ok=True)
                return None

            if not row:
                conn.execute(
                    "INSERT OR REPLACE INTO tts_index (key, filename, duration, size_bytes, last_used) VALUES (?, ?, ?, ?, ?)",
                    (key, path.name, dur, path.stat().st_size, now),
                )
            else:
                conn.execute("UPDATE tts_index SET last_used = ? WHERE key = ?", (now, key))
            conn.commit()
            return path, dur

    def put_tts_clip(self, key: str, path: Path, duration: float) -> None:
        if not path.exists() or duration <= 0.25:
            return
        size = path.stat().st_size
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO tts_index (key, filename, duration, size_bytes, last_used)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, path.name, float(duration), size, now),
            )
            conn.commit()
        self.evict_if_needed()

    # --- Size & LRU Eviction ---

    def get_cache_size_bytes(self) -> int:
        total = 0
        if self._db_path.exists():
            total += self._db_path.stat().st_size
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COALESCE(SUM(size_bytes), 0) FROM tts_index").fetchone()
            if row and row[0]:
                total += int(row[0])
        return total

    def evict_if_needed(self) -> None:
        with self._lock:
            current = self.get_cache_size_bytes()
            if current <= self.max_bytes:
                return

            target = int(self.max_bytes * 0.85)
            with self._connect() as conn:
                # Evict oldest TTS clips first (largest consumers)
                rows = conn.execute(
                    "SELECT key, filename, size_bytes FROM tts_index ORDER BY last_used ASC"
                ).fetchall()
                for key, fname, sz in rows:
                    if current <= target:
                        break
                    p = self.tts_dir / fname
                    try:
                        if p.exists():
                            p.unlink()
                    except OSError:
                        pass
                    conn.execute("DELETE FROM tts_index WHERE key = ?", (key,))
                    current -= int(sz or 0)

                # Evict oldest ASR entries if still above target
                if current > target:
                    asr_rows = conn.execute(
                        "SELECT key, size_bytes FROM asr_cache ORDER BY last_used ASC"
                    ).fetchall()
                    for key, sz in asr_rows:
                        if current <= target:
                            break
                        conn.execute("DELETE FROM asr_cache WHERE key = ?", (key,))
                        current -= int(sz or 0)

                # Evict oldest translations if still above target
                if current > target:
                    tr_rows = conn.execute(
                        "SELECT key, size_bytes FROM translate_cache ORDER BY last_used ASC"
                    ).fetchall()
                    for key, sz in tr_rows:
                        if current <= target:
                            break
                        conn.execute("DELETE FROM translate_cache WHERE key = ?", (key,))
                        current -= int(sz or 0)

                conn.commit()

    def clear_all(self) -> None:
        with self._lock:
            if self.tts_dir.exists():
                shutil.rmtree(self.tts_dir, ignore_errors=True)
            self.tts_dir.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.execute("DELETE FROM asr_cache")
                conn.execute("DELETE FROM translate_cache")
                conn.execute("DELETE FROM tts_index")
                conn.commit()
            try:
                with self._connect() as conn:
                    conn.execute("VACUUM")
            except Exception:
                pass
