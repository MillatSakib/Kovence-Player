"""QApplication bootstrap and libmpv availability check."""

from __future__ import annotations

import locale
import logging
import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from .config import load_config
from .constants import APP_ID, APP_NAME
from .logging_setup import setup_logging
from .paths import AppPaths, get_resources_dir, migrate_legacy_appdata
from .ui.dialogs import show_missing_libmpv_dialog
from .ui.theme import PreventInputScrollFilter, apply_theme

logger = logging.getLogger(__name__)


def run_app(
    files: list[str] | None = None,
    no_dub: bool = False,
    debug: bool = False,
    config_path: str | None = None,
) -> int:
    paths = AppPaths(config_override=Path(config_path) if config_path else None)
    migrate_legacy_appdata(paths)
    cfg = load_config(paths.config_file)
    setup_logging(paths.logs_dir, level_name=cfg.ui.log_level, debug_cli=debug)

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    app.setDesktopFileName(APP_ID)

    icon_svg = get_resources_dir() / "icons" / "kovence-player.svg"
    if icon_svg.exists():
        app.setWindowIcon(QIcon(str(icon_svg)))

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
