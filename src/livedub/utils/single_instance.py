"""Cross-platform single-instance IPC using Qt QLocalServer/QLocalSocket.

Works natively across Linux (Unix domain sockets), Windows (Named Pipes), and macOS
(Unix domain sockets) with per-user access isolation so opening a second media file
from the OS file manager replaces playback in the existing Kovence Player window.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

from PySide6.QtCore import QObject, QTimer, Signal, Slot
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from .win_shell import allow_windows_set_foreground

logger = logging.getLogger(__name__)


def normalize_open_args(files: list[str] | None, cwd: Path | None = None) -> list[str]:
    """Normalize CLI/file-manager arguments into absolute local paths or clean URLs.

    - Decodes `file://` URIs passed by Linux/macOS desktop launchers (`%U`).
    - Resolves relative local paths against the launching process's CWD before IPC handoff.
    - Preserves network stream URLs (`http://`, `https://`, `rtsp://`, etc.).
    """
    if not files:
        return []
    base = cwd if cwd is not None else Path.cwd()
    out: list[str] = []
    for raw in files:
        s = (raw or "").strip()
        if not s:
            continue
        if s.lower().startswith("file://"):
            raw_after = s[7:]
            # Preserve raw '#' and '?' in unescaped local file:// URIs (e.g. "Lecture #1.mp4")
            parsed = urlparse(s)
            netloc = parsed.netloc
            if len(netloc) == 2 and netloc[0].isalpha() and netloc[1] == ":":
                # Two-slash Windows file URI: file://C:/Users/video.mp4
                local = unquote(raw_after)
            elif netloc and netloc.lower() != "localhost":
                local = f"//{netloc}{unquote(parsed.path)}"
            else:
                path_part = raw_after[len(netloc):] if netloc else raw_after
                local = unquote(path_part)
                if len(local) >= 3 and local[0] == "/" and local[1].isalpha() and local[2] == ":":
                    local = local[1:]
            s = local
        if "://" in s:
            out.append(s)
        else:
            p = Path(s).expanduser()
            if not p.is_absolute():
                p = base / p
            try:
                out.append(str(p.resolve()))
            except OSError:
                out.append(str(p))
    return out


def default_server_name(config_path: str | None = None) -> str:
    """Return a deterministic per-user IPC server name scoped to the active config."""
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USER") or os.environ.get("USERNAME") or "default"
    uid = str(os.getuid()) if hasattr(os, "getuid") else ""
    cfg_scope = os.path.normcase(str(Path(config_path).resolve())) if config_path else "default"
    raw = f"kovence-player:{user}:{uid}:{cfg_scope}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"kovence-player-{digest}"


class SingleInstanceManager(QObject):
    """Coordinates single-instance startup and forwards file-open requests over local IPC."""

    message_received = Signal(list)  # list[str] normalized paths/URLs (empty = focus window)

    def __init__(self, server_name: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._server_name = server_name
        self._server: QLocalServer | None = None
        self._buffers: dict[QLocalSocket, bytearray] = {}
        self._sockets: set[QLocalSocket] = set()

    @property
    def server_name(self) -> str:
        return self._server_name

    @property
    def is_listening(self) -> bool:
        return self._server is not None and self._server.isListening()

    def try_send_to_existing(self, files: list[str], timeout_ms: int = 500) -> bool:
        """Connect to a running instance, deliver `files`, and return True on acknowledgment."""
        sock = QLocalSocket()
        sock.connectToServer(self._server_name)
        if not sock.waitForConnected(timeout_ms):
            sock.abort()
            return False

        payload = (json.dumps({"files": list(files)}, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            import time

            deadline = time.monotonic() + (timeout_ms / 1000.0)
            sock.write(payload)
            sock.flush()
            while (
                sock.bytesToWrite() > 0
                and sock.state() == QLocalSocket.LocalSocketState.ConnectedState
            ):
                rem_ms = int((deadline - time.monotonic()) * 1000)
                if rem_ms <= 0 or not sock.waitForBytesWritten(rem_ms):
                    break
            rem_ms = max(1, int((deadline - time.monotonic()) * 1000))
            while sock.bytesAvailable() <= 0 and sock.state() == QLocalSocket.LocalSocketState.ConnectedState:
                slice_ms = min(25, max(1, int((deadline - time.monotonic()) * 1000)))
                if sock.waitForReadyRead(slice_ms):
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.005)
            ack = bytes(sock.readAll()).decode("utf-8", errors="ignore").strip()
            if not ack.startswith("OK"):
                return False
            parts = ack.split()
            if len(parts) >= 2 and parts[1].isdigit():
                allow_windows_set_foreground(int(parts[1]))
            return True
        except Exception as exc:
            logger.debug("Single-instance send failed: %s", exc)
            return False
        finally:
            try:
                sock.disconnectFromServer()
            except Exception:
                pass
            sock.close()

    def start_server(self) -> bool:
        """Bind the single-instance local IPC server, recovering from stale crash sockets."""
        self.stop()
        # Probe first so we never unlink/steal a live peer's Unix socket (Qt6 on Linux may
        # otherwise allow listen() over an active peer during concurrent launches).
        probe = QLocalSocket()
        probe.connectToServer(self._server_name)
        if probe.waitForConnected(150):
            probe.disconnectFromServer()
            probe.close()
            return False
        probe.abort()
        probe.close()

        srv = QLocalServer(self)
        srv.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)

        if not srv.listen(self._server_name):
            # Likely a stale Unix socket file left after an unclean exit on Linux/macOS
            QLocalServer.removeServer(self._server_name)
            if not srv.listen(self._server_name):
                logger.warning(
                    "Could not bind single-instance server %s: %s",
                    self._server_name,
                    srv.errorString(),
                )
                return False

        srv.newConnection.connect(self._on_new_connection)
        self._server = srv
        return True

    def stop(self) -> None:
        if self._server is not None:
            srv = self._server
            self._server = None
            try:
                srv.close()
            except Exception:
                pass
            try:
                srv.deleteLater()
            except Exception:
                pass
        for sock in list(self._sockets):
            try:
                sock.readyRead.disconnect(self._on_ready_read)
            except Exception:
                pass
            try:
                sock.disconnected.disconnect(self._on_disconnected)
            except Exception:
                pass
            try:
                sock.abort()
                sock.close()
            except Exception:
                pass
        self._sockets.clear()
        self._buffers.clear()

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            if sock is None:
                continue
            self._sockets.add(sock)
            self._buffers[sock] = bytearray()
            # Connect directly without capturing `sock` in a Python closure to avoid
            # Shiboken reference cycles during QLocalSocket::deleteLater() destruction.
            sock.readyRead.connect(self._on_ready_read)
            sock.disconnected.connect(self._on_disconnected)
            if sock.bytesAvailable() > 0:
                self._process_ready_socket(sock)

    @Slot()
    def _on_ready_read(self) -> None:
        sender = self.sender()
        if isinstance(sender, QLocalSocket):
            self._process_ready_socket(sender)

    def _process_ready_socket(self, sock: QLocalSocket) -> None:
        buf = self._buffers.get(sock)
        if buf is None:
            return
        buf.extend(bytes(sock.readAll()))
        if len(buf) > 1024 * 1024 and b"\n" not in buf:
            self._buffers.pop(sock, None)
            sock.abort()
            return
        if b"\n" not in buf:
            return
        line, _sep, _rest = buf.partition(b"\n")
        self._buffers.pop(sock, None)
        files: list[str] = []
        try:
            data = json.loads(line.decode("utf-8"))
            raw_files = data.get("files", [])
            if isinstance(raw_files, list):
                files = [str(f) for f in raw_files if isinstance(f, str) and f.strip()]
        except Exception as exc:
            logger.debug("Invalid single-instance IPC payload: %s", exc)
        try:
            sock.write(f"OK {os.getpid()}\n".encode("ascii"))
            sock.flush()
            if sock.bytesToWrite() > 0 and sock.state() == QLocalSocket.LocalSocketState.ConnectedState:
                sock.waitForBytesWritten(200)
        except Exception:
            pass
        sock.disconnectFromServer()
        if sys.platform.startswith("win"):
            QTimer.singleShot(20, self, lambda f=files: self.message_received.emit(f))
        else:
            self.message_received.emit(files)

    @Slot()
    def _on_disconnected(self) -> None:
        sock = self.sender()
        if not isinstance(sock, QLocalSocket):
            return
        self._buffers.pop(sock, None)
        self._sockets.discard(sock)
        try:
            sock.readyRead.disconnect(self._on_ready_read)
        except Exception:
            pass
        try:
            sock.disconnected.disconnect(self._on_disconnected)
        except Exception:
            pass
        sock.deleteLater()
