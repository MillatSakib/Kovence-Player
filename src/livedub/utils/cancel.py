"""Thread-safe cancellation tokens with subprocess termination."""

from __future__ import annotations

import subprocess
import threading


class CancelledError(Exception):
    """Raised when an operation is cancelled via CancellationToken."""


class CancellationToken:
    """Cooperative cancellation token that can also kill registered subprocesses."""

    def __init__(self, generation: int = 0) -> None:
        self.generation = generation
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._procs: list[subprocess.Popen] = []

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise CancelledError(f"Operation cancelled (gen={self.generation})")

    def sleep(self, seconds: float) -> None:
        """Sleep up to `seconds`, waking immediately with CancelledError if cancelled."""
        if seconds <= 0.0:
            self.raise_if_cancelled()
            return
        if self._event.wait(timeout=seconds):
            raise CancelledError(f"Operation cancelled (gen={self.generation})")

    def register_process(self, proc: subprocess.Popen) -> None:
        with self._lock:
            if self._event.is_set():
                try:
                    proc.kill()
                except OSError:
                    pass
                raise CancelledError(f"Operation cancelled (gen={self.generation})")
            self._procs.append(proc)

    def unregister_process(self, proc: subprocess.Popen) -> None:
        with self._lock:
            if proc in self._procs:
                self._procs.remove(proc)

    def cancel(self) -> None:
        self._event.set()
        with self._lock:
            procs = list(self._procs)
        for proc in procs:
            try:
                if proc.poll() is None:
                    proc.kill()
            except OSError:
                pass
