"""Rotating file and console logging setup."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


class _SafeRotatingFileHandler(RotatingFileHandler):
    """Avoid crashing log writes on Windows when another process briefly holds the log file."""

    def doRollover(self) -> None:
        try:
            super().doRollover()
        except PermissionError:
            pass


class _SafeStreamHandler(logging.StreamHandler):
    """Prevent UnicodeEncodeError tracebacks on cp1252/ASCII stderr streams."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            super().emit(record)
        except UnicodeEncodeError:
            try:
                msg = self.format(record)
                stream = self.stream
                enc = getattr(stream, "encoding", None) or "utf-8"
                safe_msg = msg.encode(enc, errors="replace").decode(enc, errors="replace")
                stream.write(safe_msg + self.terminator)
                self.flush()
            except Exception:
                pass


def setup_logging(logs_dir: Path, level_name: str = "INFO", debug_cli: bool = False) -> Path:
    """Configure root logger with rotating file handler and stderr stream."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "livedub.log"

    level = logging.DEBUG if debug_cli else getattr(logging, level_name.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(level)

    # Clear existing handlers to avoid duplicates and leaked FDs on re-init
    for h in list(root.handlers):
        root.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s (%(threadName)s): %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = _SafeRotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    if sys.stderr is not None:
        stream_handler = _SafeStreamHandler(sys.stderr)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(fmt)
        root.addHandler(stream_handler)

    # Quiet noisy third-party loggers unless debugging
    if level > logging.DEBUG:
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("faster_whisper").setLevel(logging.WARNING)

    return log_file


def set_log_level(level_name: str) -> None:
    """Update root and handler log levels dynamically."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)
    for h in root.handlers:
        h.setLevel(level)
