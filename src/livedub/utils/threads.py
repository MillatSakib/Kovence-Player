"""Background worker helpers and daemon thread pools for Qt."""

from __future__ import annotations

import logging
import queue
import threading
import traceback
from concurrent.futures import Executor, Future
from typing import Any, Callable

from PySide6.QtCore import QCoreApplication, QObject, Signal

logger = logging.getLogger(__name__)

# Keep active workers + WorkerSignals alive until Qt finishes queued slot delivery.
# Callers frequently invoke run_in_thread(...) without storing its return value; without
# a strong reference here, PySide6/Shiboken may GC the worker and silently drop callbacks.
_ACTIVE_WORKERS_LOCK = threading.Lock()
_ACTIVE_WORKERS: set[_RunnableWorker] = set()


class DaemonThreadPool(Executor):
    """ThreadPoolExecutor drop-in whose worker threads are strictly daemon=True.

    CPython's stdlib ThreadPoolExecutor spawns non-daemon worker threads and registers an
    atexit hook (`concurrent.futures.thread._python_exit`) that unconditionally joins every
    worker with no timeout even after `shutdown(wait=False, cancel_futures=True)`.
    This pool uses only daemon threads and clears completed task references immediately so
    application exit is instant and leak-free on both Windows and Linux.
    """

    def __init__(self, max_workers: int = 4, thread_name_prefix: str = "Worker") -> None:
        self._max_workers = max(1, int(max_workers))
        self._prefix = thread_name_prefix or "Worker"
        self._lock = threading.Lock()
        self._queue: queue.SimpleQueue[tuple[Future, Callable[..., Any], tuple, dict] | None] = (
            queue.SimpleQueue()
        )
        self._idle_semaphore = threading.Semaphore(0)
        self._threads: list[threading.Thread] = []
        self._shutdown = False

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        fut: Future = Future()
        with self._lock:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self._queue.put((fut, fn, args, kwargs))
            if not self._idle_semaphore.acquire(blocking=False):
                if len(self._threads) < self._max_workers:
                    idx = len(self._threads)
                    t = threading.Thread(
                        target=self._worker_loop,
                        name=f"{self._prefix}_{idx}",
                        daemon=True,
                    )
                    self._threads.append(t)
                    t.start()
        return fut

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            fut, fn, args, kwargs = item
            try:
                if fut.set_running_or_notify_cancel():
                    try:
                        res = fn(*args, **kwargs)
                    except BaseException as exc:
                        fut.set_exception(exc)
                        del exc
                    else:
                        fut.set_result(res)
                        del res
            finally:
                # Release all references before going idle so no payload is retained in RAM.
                del item, fut, fn, args, kwargs
            self._idle_semaphore.release()

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        with self._lock:
            self._shutdown = True
            threads = list(self._threads)
            if cancel_futures:
                while True:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is not None:
                        fut = item[0]
                        fut.cancel()
                        fut.set_running_or_notify_cancel()
            for _ in range(len(threads)):
                self._queue.put(None)
            if not wait:
                self._threads.clear()
        if wait:
            cur = threading.current_thread()
            for t in threads:
                if t is not cur and t.is_alive():
                    t.join()
            with self._lock:
                self._threads.clear()


class WorkerSignals(QObject):
    finished = Signal(object)
    error = Signal(str)
    progress = Signal(object)


class _RunnableWorker:
    def __init__(
        self,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        has_callbacks: bool,
    ) -> None:
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.has_callbacks = has_callbacks
        self.signals = WorkerSignals()
        self._thread: threading.Thread | None = None
        self._ok_slot: Callable[[Any], None] | None = None
        self._err_slot: Callable[[str], None] | None = None
        self._release_lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._release_lock:
            if self._released:
                return
            self._released = True
            ok_slot = self._ok_slot
            err_slot = self._err_slot
            self._ok_slot = None
            self._err_slot = None
            self.fn = None  # type: ignore[assignment]
            self.args = ()
            self.kwargs = {}
        with _ACTIVE_WORKERS_LOCK:
            _ACTIVE_WORKERS.discard(self)
        if ok_slot is not None:
            try:
                self.signals.finished.disconnect(ok_slot)
            except Exception:
                pass
        if err_slot is not None:
            try:
                self.signals.error.disconnect(err_slot)
            except Exception:
                pass

    def run(self) -> None:
        fn = self.fn
        args = self.args
        kwargs = self.kwargs
        if fn is None:
            self.release()
            return
        emitted = False
        try:
            res = fn(*args, **kwargs)
            if self.has_callbacks:
                app = QCoreApplication.instance()
                if app is not None and not app.closingDown():
                    try:
                        self.signals.finished.emit(res)
                        emitted = True
                    except RuntimeError:
                        emitted = False
        except Exception as exc:
            logger.debug("Worker error: %s\n%s", exc, traceback.format_exc())
            if self.has_callbacks:
                app = QCoreApplication.instance()
                if app is not None and not app.closingDown():
                    try:
                        self.signals.error.emit(str(exc))
                        emitted = True
                    except RuntimeError:
                        emitted = False
        finally:
            if not emitted:
                self.release()


def clear_active_workers() -> None:
    """Release all tracked background worker references (e.g. on application shutdown)."""
    with _ACTIVE_WORKERS_LOCK:
        workers = list(_ACTIVE_WORKERS)
        _ACTIVE_WORKERS.clear()
    for w in workers:
        w.release()


def run_in_thread(
    fn: Callable[..., Any],
    *args: Any,
    on_finished: Callable[[Any], None] | None = None,
    on_error: Callable[[str], None] | None = None,
    **kwargs: Any,
) -> _RunnableWorker:
    """Run a callable on a daemon thread and deliver Qt signals cleanly on the caller thread.

    Using daemon threads (rather than QThreadPool.globalInstance()) prevents ~QApplication's
    unbounded QThreadPool::waitForDone() from freezing process exit if slow I/O or model loading
    is still running when the user closes the window.
    """
    has_callbacks = on_finished is not None or on_error is not None
    worker = _RunnableWorker(fn, args, kwargs, has_callbacks=has_callbacks)
    with _ACTIVE_WORKERS_LOCK:
        _ACTIVE_WORKERS.add(worker)

    if has_callbacks:
        def _on_ok(res: Any) -> None:
            try:
                if on_finished is not None:
                    on_finished(res)
            finally:
                worker.release()

        def _on_err(err: str) -> None:
            try:
                if on_error is not None:
                    on_error(err)
            finally:
                worker.release()

        worker._ok_slot = _on_ok
        worker._err_slot = _on_err
        worker.signals.finished.connect(_on_ok)
        worker.signals.error.connect(_on_err)

    th = threading.Thread(
        target=worker.run,
        name=f"UiBg-{getattr(fn, '__name__', 'task')}",
        daemon=True,
    )
    worker._thread = th
    th.start()
    return worker
