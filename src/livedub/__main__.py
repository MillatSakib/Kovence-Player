"""CLI entry point with Wayland XWayland and Windows DLL path fixes before QApplication/mpv."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _apply_pre_qt_platform_fixes() -> None:
    # Linux: prefer native Wayland when running in a Wayland session (paired with
    # libmpv's OpenGL render context, this avoids XWayland/Mutter fullscreen input
    # desync / click-through issues), falling back to xcb if needed.
    # Only unset WAYLAND_DISPLAY when the user explicitly forces xcb so wid-mode
    # embedding stays inside the Qt window instead of spawning a separate window.
    if sys.platform.startswith("linux"):
        if (
            os.environ.get("XDG_SESSION_TYPE") == "wayland"
            and os.environ.get("WAYLAND_DISPLAY")
            and not os.environ.get("QT_QPA_PLATFORM")
        ):
            os.environ["QT_QPA_PLATFORM"] = "wayland;xcb"
        if os.environ.get("QT_QPA_PLATFORM") == "xcb":
            os.environ.pop("WAYLAND_DISPLAY", None)
        rules = os.environ.get("QT_LOGGING_RULES", "").strip()
        extra_rule = "qt.qpa.wayland.textinput.warning=false"
        if extra_rule not in rules:
            os.environ["QT_LOGGING_RULES"] = f"{rules};{extra_rule}" if rules else extra_rule

    # Windows: detach taskbar identity from python.exe/pythonw.exe BEFORE Qt/HWND init,
    # and add <app>/bin to DLL search path and PATH before importing mpv (§2, §13)
    if sys.platform.startswith("win"):
        from .utils.win_shell import set_windows_app_user_model_id

        set_windows_app_user_model_id()

        from .paths import get_bin_dir
        bin_dir: Path = get_bin_dir()
        if bin_dir.exists():
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def main(argv: list[str] | None = None) -> int:
    _apply_pre_qt_platform_fixes()

    parser = argparse.ArgumentParser(prog="livedub", description="LiveDub Player")
    parser.add_argument("files", nargs="*", help="Media files or URLs to open")
    parser.add_argument("--no-dub", action="store_true", help="Start with live dubbing disabled")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    parser.add_argument("--config", type=str, default=None, help="Path to custom config.json")
    parser.add_argument(
        "--new-window",
        action="store_true",
        help="Open in a separate window instead of reusing the running player instance",
    )
    args = parser.parse_args(argv)

    from .app import run_app

    return run_app(
        files=args.files,
        no_dub=args.no_dub,
        debug=args.debug,
        config_path=args.config,
        new_window=args.new_window,
    )


if __name__ == "__main__":
    raise SystemExit(main())
