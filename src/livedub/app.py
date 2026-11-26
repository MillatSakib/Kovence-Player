"""QApplication bootstrap and libmpv availability check."""

from __future__ import annotations

import locale
import logging
import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from .config import load_config
from .constants import APP_ID, APP_NAME
from .logging_setup import setup_logging
from .paths import AppPaths, migrate_legacy_appdata
from .ui.dialogs import show_missing_libmpv_dialog
from .ui.icons import load_app_icon
from .ui.theme import PreventInputScrollFilter, apply_theme
from .utils.net import apply_ssl_env_for_windows
from .utils.win_shell import set_windows_app_user_model_id

logger = logging.getLogger(__name__)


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


def run_app(
    files: list[str] | None = None,
    no_dub: bool = False,
    debug: bool = False,
    config_path: str | None = None,
) -> int:
    _configure_bundled_runtime_env()
    paths = AppPaths(config_override=Path(config_path) if config_path else None)
    migrate_legacy_appdata(paths)
    cfg = load_config(paths.config_file)
    setup_logging(paths.logs_dir, level_name=cfg.ui.log_level, debug_cli=debug)

    set_windows_app_user_model_id()

    if QApplication.instance() is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    app.setDesktopFileName(APP_ID)

    app_icon = load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    # Required by libmpv on all platforms after QApplication creation (§13)
    try:
        locale.setlocale(locale.LC_NUMERIC, "C")
    except locale.Error:
        pass

    apply_theme(app, cfg.ui.theme, cfg.ui.language)
    wheel_filter = PreventInputScrollFilter(app)
    app.installEventFilter(wheel_filter)
    app._input_scroll_filter_installed = True

    # Verify libmpv is loadable before constructing MainWindow
    try:
        import mpv  # noqa: F401
    except Exception as exc:
        logger.critical("Failed to import python-mpv / libmpv: %s", exc)
        show_missing_libmpv_dialog(str(exc))
        return 1

    from .ui.main_window import MainWindow

    win = MainWindow(cfg=cfg, paths=paths, no_dub_cli=no_dub, initial_files=files or [])
    win.show()
    return app.exec()
