"""QApplication bootstrap and libmpv availability check."""

from __future__ import annotations

import locale
import logging
import os
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QEvent, QLoggingCategory, Qt, QtMsgType, Signal, qInstallMessageHandler
from PySide6.QtGui import QFileOpenEvent, QGuiApplication, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from .config import load_config
from .constants import APP_ID, APP_NAME
from .logging_setup import setup_logging
from .paths import AppPaths, migrate_legacy_appdata
from .ui.dialogs import show_missing_libmpv_dialog
from .ui.icons import load_app_icon
from .ui.theme import apply_theme
from .utils.net import apply_ssl_env_for_windows
from .utils.single_instance import (
    SingleInstanceManager,
    default_server_name,
    normalize_open_args,
)
from .utils.win_shell import set_windows_app_user_model_id

logger = logging.getLogger(__name__)


class _KovenceApplication(QApplication):
    """QApplication subclass that catches macOS Finder QFileOpenEvent."""

    file_open_requested = Signal(str)

    def event(self, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.FileOpen and isinstance(ev, QFileOpenEvent):
            target = ev.file() or ev.url().toString()
            if target:
                self.file_open_requested.emit(target)
                return True
        return super().event(ev)


def _configure_bundled_runtime_env() -> None:
    """Ensure SSL certificates and bundled tools (deno, yt-dlp, ffmpeg) are on PATH."""
    apply_ssl_env_for_windows()
    candidates: list[Path] = []
    try:
        candidates.append(Path(sys.executable).resolve().parent)
    except Exception:
        pass
    try:
        import deno

        deno_bin = Path(deno.find_deno_bin())
        if deno_bin.exists():
            candidates.append(deno_bin.parent)
    except Exception:
        pass
    cur_path = os.environ.get("PATH", "")
    parts = cur_path.split(os.pathsep) if cur_path else []
    for c in reversed(candidates):
        s = str(c)
        if s and s not in parts:
            parts.insert(0, s)
    if parts:
        os.environ["PATH"] = os.pathsep.join(parts)


def _install_exception_hooks() -> None:
    """Ensure uncaught exceptions on main or background threads reach livedub.log."""
    prev_excepthook = sys.excepthook

    def _sys_hook(exc_type, exc_val, exc_tb) -> None:
        logger.critical("Uncaught exception", exc_info=(exc_type, exc_val, exc_tb))
        prev_excepthook(exc_type, exc_val, exc_tb)

    sys.excepthook = _sys_hook

    if hasattr(threading, "excepthook"):
        prev_thread_hook = threading.excepthook

        def _thread_hook(args) -> None:
            logger.error(
                "Uncaught exception in thread %s",
                getattr(args.thread, "name", "?"),
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
            prev_thread_hook(args)

        threading.excepthook = _thread_hook


def _should_suppress_qt_message(category: str, message: str) -> bool:
    """Filter known harmless Qt6 Wayland text-input and font-fallback diagnostic spam."""
    if "QWaylandTextInputv3::disableSurface" in message:
        return True
    if category == "qt.qpa.wayland.textinput" and "Trying to disable" in message:
        return True
    if "OpenType support missing for" in message and (
        not category or category.startswith("qt.text.font")
    ):
        return True
    return False


def install_qt_message_handler() -> None:
    """Install a Qt message handler filtering noisy harmless Wayland/font warnings while logging real Qt errors."""
    qt_logger = logging.getLogger("livedub.qt")

    def _qt_handler(msg_type: QtMsgType, context, message: str) -> None:
        category = (getattr(context, "category", None) or "") if context is not None else ""
        if _should_suppress_qt_message(category, message):
            return
        prefix = f"[{category}] " if category and category != "default" else ""
        text = f"{prefix}{message}"
        if msg_type == QtMsgType.QtDebugMsg:
            qt_logger.debug("%s", text)
        elif msg_type == QtMsgType.QtInfoMsg:
            qt_logger.info("%s", text)
        elif msg_type == QtMsgType.QtWarningMsg:
            qt_logger.warning("%s", text)
        elif msg_type == QtMsgType.QtCriticalMsg:
            qt_logger.error("%s", text)
        elif msg_type == QtMsgType.QtFatalMsg:
            qt_logger.critical("%s", text)
        else:
            qt_logger.warning("%s", text)

    try:
        QLoggingCategory.setFilterRules("qt.qpa.wayland.textinput.warning=false")
    except Exception:
        pass
    qInstallMessageHandler(_qt_handler)


def run_app(
    files: list[str] | None = None,
    no_dub: bool = False,
    debug: bool = False,
    config_path: str | None = None,
    new_window: bool = False,
) -> int:
    _configure_bundled_runtime_env()
    normalized_files = normalize_open_args(files)
    paths = AppPaths(config_override=Path(config_path) if config_path else None)
    migrate_legacy_appdata(paths)
    cfg = load_config(paths.config_file)
    setup_logging(paths.logs_dir, level_name=cfg.ui.log_level, debug_cli=debug)
    _install_exception_hooks()
    install_qt_message_handler()

    set_windows_app_user_model_id()

    if QApplication.instance() is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        if os.environ.get("QT_QPA_PLATFORM") not in ("offscreen", "minimal"):
            fmt = QSurfaceFormat.defaultFormat()
            fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
            fmt.setSwapInterval(1)
            QSurfaceFormat.setDefaultFormat(fmt)
    app = _KovenceApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    app.setDesktopFileName(APP_ID)

    # Single-instance handoff BEFORE importing libmpv or constructing MainWindow:
    # opening another video from the OS file manager reuses the running window cleanly.
    instance_mgr: SingleInstanceManager | None = None
    if not new_window:
        instance_mgr = SingleInstanceManager(default_server_name(config_path), parent=app)
        if instance_mgr.try_send_to_existing(normalized_files):
            logger.info("Forwarded %d item(s) to existing Kovence Player instance.", len(normalized_files))
            return 0
        if not instance_mgr.start_server():
            # Lost a concurrent startup race (e.g. multi-file open in Explorer) -> retry handoff once
            if instance_mgr.try_send_to_existing(normalized_files):
                return 0

    app_icon = load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    # Required by libmpv on all platforms after QApplication creation (§13)
    try:
        locale.setlocale(locale.LC_NUMERIC, "C")
    except locale.Error:
        pass

    apply_theme(app, cfg.ui.theme, cfg.ui.language)

    # Verify libmpv is loadable before constructing MainWindow
    try:
        import mpv  # noqa: F401
    except Exception as exc:
        logger.critical("Failed to import python-mpv / libmpv: %s", exc)
        if instance_mgr is not None:
            instance_mgr.stop()
        show_missing_libmpv_dialog(str(exc))
        return 1

    from .ui.main_window import MainWindow

    try:
        win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=no_dub, initial_files=normalized_files)
    except Exception:
        if instance_mgr is not None:
            instance_mgr.stop()
        raise
    if instance_mgr is not None:
        instance_mgr.message_received.connect(win.open_external_sources)
        app.aboutToQuit.connect(instance_mgr.stop)
    app.file_open_requested.connect(
        lambda target: win.open_external_sources(normalize_open_args([target]))
    )
    win.show()
    return app.exec()
