"""Whisper model download, verification, resume, and lifecycle management."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Signal

from ..constants import MODEL_REGISTRY
from ..utils.net import create_session
from .asr import ASREngine

logger = logging.getLogger(__name__)


@dataclass
class RemoteModelFile:
    path: str
    size: int
    sha256: str | None = None


def list_repo_files(
    repo: str,
    hf_endpoint: str = "https://huggingface.co",
    session=None,
) -> list[RemoteModelFile]:
    """Query HuggingFace Hub API for the file list of `repo` (never hard-coded)."""
    sess = session or create_session()
    endpoint = hf_endpoint.rstrip("/")
    url = f"{endpoint}/api/models/{repo}/tree/main"
    resp = sess.get(url, timeout=15)
    resp.raise_for_status()
    items = resp.json()
    files: list[RemoteModelFile] = []
    for item in items:
        if item.get("type") != "file":
            continue
        path = str(item.get("path", ""))
        if not path:
            continue
        size = int(item.get("size") or 0)
        lfs = item.get("lfs")
        sha256 = None
        if isinstance(lfs, dict) and lfs.get("oid"):
            sha256 = str(lfs["oid"])
            if not size and lfs.get("size"):
                size = int(lfs["size"])
        files.append(RemoteModelFile(path=path, size=size, sha256=sha256))
    return files


def check_free_disk_space(target_dir: Path, required_bytes: int) -> tuple[bool, int]:
    """Return (has_enough_space, free_bytes) requiring size + 10% headroom."""
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(target_dir))
    needed = int(required_bytes * 1.10)
    return usage.free >= needed, usage.free


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ModelDownloadTask(QObject):
    """Background resumable downloader for a model in MODEL_REGISTRY."""

    progress = Signal(str, int, int, float, float, float)  # model_id, done, total, pct, speed_bps, eta_s
    status_changed = Signal(str, str)  # model_id, status_text
    finished = Signal(str, bool, str)  # model_id, success, message

    def __init__(
        self,
        model_id: str,
        target_dir: Path,
        hf_endpoint: str,
        asr_device: str = "auto",
        asr_compute: str = "auto",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.model_id = model_id
        self.target_dir = target_dir
        self.hf_endpoint = hf_endpoint.rstrip("/")
        self.asr_device = asr_device
        self.asr_compute = asr_compute
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._cancel_event.clear()
        self._pause_event.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"ModelDL-{self.model_id}", daemon=True
        )
        self._thread.start()

    def pause(self) -> None:
        self._pause_event.set()

    def resume(self) -> None:
        self._pause_event.clear()

    def cancel(self) -> None:
        self._cancel_event.set()
        self._pause_event.clear()

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def _run(self) -> None:
        info = MODEL_REGISTRY[self.model_id]
        repo = info["repo"]
        sess = create_session()

        try:
            self.status_changed.emit(self.model_id, "Fetching file list…")
            files = list_repo_files(repo, self.hf_endpoint, session=sess)
            if not files:
                raise RuntimeError("No files returned from model repository")

            total_bytes = sum(f.size for f in files)
            already_bytes = 0
            for f in files:
                dest = self.target_dir / f.path
                part = self.target_dir / f"{f.path}.part"
                if dest.exists() and (f.size == 0 or dest.stat().st_size == f.size):
                    already_bytes += dest.stat().st_size
                elif part.exists():
                    already_bytes += part.stat().st_size

            remaining = max(0, total_bytes - already_bytes)
            ok_space, free_bytes = check_free_disk_space(self.target_dir, remaining)
            if not ok_space:
                raise RuntimeError(
                    f"Not enough disk space: need {remaining * 1.1 / (1024**2):.0f} MB, "
                    f"only {free_bytes / (1024**2):.0f} MB free."
                )

            done_bytes = already_bytes
            start_t = time.monotonic()
            session_bytes = 0

            target_root = self.target_dir.resolve()
            for f in files:
                if self._cancel_event.is_set():
                    self.finished.emit(self.model_id, False, "Cancelled")
                    return

                dest = (self.target_dir / f.path).resolve()
                if not dest.is_relative_to(target_root):
                    raise RuntimeError(f"Unsafe repository file path rejected: {f.path}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = Path(f"{dest}.part")

                if dest.exists() and (f.size == 0 or dest.stat().st_size == f.size):
                    if f.sha256 and sha256_file(dest) == f.sha256:
                        continue
                    elif not f.sha256:
                        continue

                url = f"{self.hf_endpoint}/{repo}/resolve/main/{f.path}"
                downloaded_for_file = part.stat().st_size if part.exists() else 0

                for attempt in range(4):
                    if self._cancel_event.is_set():
                        self.finished.emit(self.model_id, False, "Cancelled")
                        return
                    try:
                        headers = {}
                        mode = "wb"
                        if downloaded_for_file > 0:
                            headers["Range"] = f"bytes={downloaded_for_file}-"
                            mode = "ab"

                        with sess.get(url, headers=headers, stream=True, timeout=20) as resp:
                            if resp.status_code == 416:
                                # Already complete
                                break
                            if resp.status_code == 200 and downloaded_for_file > 0:
                                # Server ignored Range; restart this file
                                done_bytes -= downloaded_for_file
                                downloaded_for_file = 0
                                mode = "wb"
                            resp.raise_for_status()

                            with part.open(mode) as out_f:
                                for chunk in resp.iter_content(chunk_size=128 * 1024):
                                    while self._pause_event.is_set() and not self._cancel_event.is_set():
                                        self.status_changed.emit(self.model_id, "Paused")
                                        time.sleep(0.2)
                                    if self._cancel_event.is_set():
                                        self.finished.emit(self.model_id, False, "Cancelled")
                                        return
                                    if not chunk:
                                        continue
                                    out_f.write(chunk)
                                    clen = len(chunk)
                                    downloaded_for_file += clen
                                    done_bytes += clen
                                    session_bytes += clen
                                    elapsed = max(0.05, time.monotonic() - start_t)
                                    speed = session_bytes / elapsed
                                    pct = (done_bytes / total_bytes * 100.0) if total_bytes > 0 else 0.0
                                    eta = ((total_bytes - done_bytes) / speed) if speed > 1 else 0.0
                                    self.progress.emit(
                                        self.model_id,
                                        done_bytes,
                                        total_bytes,
                                        min(100.0, pct),
                                        speed,
                                        eta,
                                    )
                        break
                    except Exception as exc:
                        if attempt < 3 and not self._cancel_event.is_set():
                            logger.warning("Download retry %d for %s: %s", attempt + 1, f.path, exc)
                            time.sleep(1.0 * (attempt + 1))
                            downloaded_for_file = part.stat().st_size if part.exists() else 0
                        else:
                            raise

                # Verify size & sha256
                if not part.exists():
                    raise RuntimeError(f"Missing downloaded temporary file for {f.path}")
                if f.size > 0 and part.stat().st_size != f.size:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Size mismatch for {f.path}: expected {f.size}, got {part.stat().st_size}"
                    )
                if f.sha256:
                    self.status_changed.emit(self.model_id, f"Verifying {f.path}…")
                    actual = sha256_file(part)
                    if actual != f.sha256:
                        part.unlink(missing_ok=True)
                        raise RuntimeError(f"Checksum mismatch for {f.path}")

                for replace_try in range(3):
                    try:
                        os.replace(part, dest)
                        break
                    except PermissionError:
                        if replace_try == 2:
                            raise
                        time.sleep(0.2 * (replace_try + 1))

            # Write manifest
            manifest = {
                "model_id": self.model_id,
                "repo": repo,
                "revision": "main",
                "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
                "installed_at": datetime.now(timezone.utc).isoformat(),
            }
            (self.target_dir / "model.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

            # Verify / test-load in worker thread
            if info.get("format") == "ctranslate2":
                self.status_changed.emit(self.model_id, "Verifying model load…")
                ASREngine.instance().test_load(
                    self.target_dir,
                    device=self.asr_device,
                    compute_type=self.asr_compute,
                )
            elif info.get("format") == "mithi":
                if not (self.target_dir / "inference.py").exists():
                    raise RuntimeError("Mithi v1 Flash files incomplete (missing inference.py)")
                try:
                    from .tts import MithiProvider
                    MithiProvider.patch_model_dir(self.target_dir)
                except Exception as p_err:
                    logger.warning("Could not patch Mithi on install: %s", p_err)

            self.finished.emit(self.model_id, True, "Installed")
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                self.finished.emit(self.model_id, False, "Disk full while downloading model.")
            else:
                logger.exception("Model download OS error for %s", self.model_id)
                self.finished.emit(self.model_id, False, str(exc))
        except Exception as exc:
            logger.exception("Model download failed for %s", self.model_id)
            self.finished.emit(self.model_id, False, str(exc))
        finally:
            try:
                sess.close()
            except Exception:
                pass


class ModelManager(QObject):
    """Manages local Whisper models: status checks, downloads, deletion, custom folder."""

    _STATUS_CACHE_TTL_S = 5.0

    def __init__(self, models_root: Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.models_root = Path(models_root)
        self.models_root.mkdir(parents=True, exist_ok=True)
        self._tasks: dict[str, ModelDownloadTask] = {}
        self._tasks_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._status_cache: dict[tuple[str, str], tuple[float, str]] = {}

    def invalidate_cache(self, model_id: str | None = None) -> None:
        with self._status_lock:
            if model_id is None:
                self._status_cache.clear()
            else:
                for k in [k for k in self._status_cache if k[0] == model_id]:
                    self._status_cache.pop(k, None)

    def get_model_dir(self, model_id: str, custom_dir: str = "") -> Path:
        if custom_dir and Path(custom_dir).exists():
            return Path(custom_dir)
        return self.models_root / model_id

    def get_status(self, model_id: str, custom_dir: str = "") -> str:
        """Return one of: 'not_installed', 'downloading', 'paused', 'installed', 'corrupted'."""
        task = self._tasks.get(model_id)
        if task is not None:
            return "paused" if task.is_paused else "downloading"

        cache_key = (model_id, str(custom_dir or ""))
        now = time.monotonic()
        with self._status_lock:
            cached = self._status_cache.get(cache_key)
            if cached is not None and (now - cached[0]) < self._STATUS_CACHE_TTL_S:
                return cached[1]

        status = self._compute_status(model_id, custom_dir)
        with self._status_lock:
            self._status_cache[cache_key] = (time.monotonic(), status)
        return status

    def _compute_status(self, model_id: str, custom_dir: str = "") -> str:
        mdir = self.get_model_dir(model_id, custom_dir)
        if not mdir.exists():
            return "not_installed"

        # Check core model files based on format
        fmt = MODEL_REGISTRY.get(model_id, {}).get("format", "ctranslate2")
        manifest = mdir / "model.json"
        if manifest.exists():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                for f in data.get("files", []):
                    fp = mdir / f["path"]
                    if not fp.exists():
                        return "corrupted"
                    if f.get("size") and fp.stat().st_size != int(f["size"]):
                        return "corrupted"
                return "installed"
            except Exception:
                return "corrupted"

        if fmt == "mithi":
            if (mdir / "inference.py").exists():
                return "installed"
        else:
            model_bin = mdir / "model.bin"
            if model_bin.exists() and model_bin.stat().st_size > 0 and (mdir / "config.json").exists():
                return "installed"
        try:
            if any(mdir.iterdir()):
                return "corrupted"
        except OSError:
            return "corrupted"
        return "not_installed"

    def is_installed(self, model_id: str, custom_dir: str = "") -> bool:
        return self.get_status(model_id, custom_dir) == "installed"

    def start_download(
        self,
        model_id: str,
        hf_endpoint: str,
        asr_device: str = "auto",
        asr_compute: str = "auto",
    ) -> ModelDownloadTask:
        self.invalidate_cache(model_id)
        with self._tasks_lock:
            existing = self._tasks.pop(model_id, None)
        if existing is not None:
            existing.cancel()
            th = getattr(existing, "_thread", None)
            if th is not None and th.is_alive():
                th.join(timeout=1.5)
        target_dir = self.models_root / model_id
        task = ModelDownloadTask(
            model_id=model_id,
            target_dir=target_dir,
            hf_endpoint=hf_endpoint,
            asr_device=asr_device,
            asr_compute=asr_compute,
            parent=self,
        )
        with self._tasks_lock:
            self._tasks[model_id] = task

        def _on_done(mid: str, _ok: bool, _msg: str) -> None:
            with self._tasks_lock:
                if self._tasks.get(mid) is task:
                    self._tasks.pop(mid, None)
            self.invalidate_cache(mid)
            try:
                task.setParent(None)
                task.deleteLater()
            except RuntimeError:
                pass

        task.finished.connect(_on_done)
        task.start()
        return task

    def get_task(self, model_id: str) -> ModelDownloadTask | None:
        with self._tasks_lock:
            return self._tasks.get(model_id)

    def delete_model(self, model_id: str, custom_dir: str = "") -> None:
        self.invalidate_cache(model_id)
        with self._tasks_lock:
            task = self._tasks.pop(model_id, None)
        if task is not None:
            task.cancel()
            th = getattr(task, "_thread", None)
            if th is not None and th.is_alive():
                th.join(timeout=2.0)
        ASREngine.instance().unload()
        if MODEL_REGISTRY.get(model_id, {}).get("format") == "mithi":
            try:
                from .tts import MithiProvider
                with MithiProvider._lock:
                    MithiProvider._model = None
                    MithiProvider._loaded_dir = ""
            except Exception:
                pass
        mdir = self.get_model_dir(model_id, custom_dir)
        if mdir.exists():
            shutil.rmtree(mdir, ignore_errors=True)
            if mdir.exists():
                logger.warning("Could not completely remove model directory %s (files may be in use)", mdir)
