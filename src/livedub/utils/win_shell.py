"""Windows Shell integration helpers safe to import before PySide6."""

from __future__ import annotations

import argparse
import ctypes
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from ..constants import APP_NAME, APP_USER_MODEL_ID
from ..paths import get_app_root, get_resources_dir

logger = logging.getLogger(__name__)

_FUNCTYPE = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)

_VT_LPWSTR = 31
_GPS_READWRITE = 2
_COINIT_APARTMENTTHREADED = 0x2
_RPC_E_CHANGED_MODE = -2147417850

_PID_RELAUNCH_COMMAND = 2
_PID_RELAUNCH_ICON = 3
_PID_RELAUNCH_DISPLAY_NAME = 4
_PID_APP_USER_MODEL_ID = 5


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [
        ("fmtid", _GUID),
        ("pid", ctypes.c_uint32),
    ]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_uint16),
        ("wReserved1", ctypes.c_uint16),
        ("wReserved2", ctypes.c_uint16),
        ("wReserved3", ctypes.c_uint16),
        ("pwszVal", ctypes.c_wchar_p),
        ("_pad", ctypes.c_void_p),
    ]


class _IPropertyStoreVtbl(ctypes.Structure):
    _fields_ = [
        (
            "QueryInterface",
            _FUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)),
        ),
        ("AddRef", _FUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)),
        ("Release", _FUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)),
        ("GetCount", _FUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))),
        ("GetAt", _FUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_PROPERTYKEY))),
        (
            "GetValue",
            _FUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT)),
        ),
        (
            "SetValue",
            _FUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT)),
        ),
        ("Commit", _FUNCTYPE(ctypes.c_long, ctypes.c_void_p)),
    ]


class _IPropertyStore(ctypes.Structure):
    _fields_ = [("lpVtbl", ctypes.POINTER(_IPropertyStoreVtbl))]


# {886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}
_IID_IPropertyStore = _GUID(
    0x886D8EEB,
    0x8CF2,
    0x4446,
    (ctypes.c_ubyte * 8)(0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99),
)

# {9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}
_FMTID_APP_USER_MODEL = _GUID(
    0x9F4C2855,
    0x9F79,
    0x4B39,
    (ctypes.c_ubyte * 8)(0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3),
)


@contextmanager
def _com_initialized() -> Iterator[None]:
    ole32 = getattr(getattr(ctypes, "windll", None), "ole32", None)
    if ole32 is None:
        yield
        return
    should_uninit = False
    try:
        fn = ole32.CoInitializeEx
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        fn.restype = ctypes.c_long
        hr = int(fn(None, _COINIT_APARTMENTTHREADED))
        should_uninit = hr in (0, 1)
        if hr < 0 and hr != _RPC_E_CHANGED_MODE:
            raise OSError(f"CoInitializeEx failed: 0x{hr & 0xFFFFFFFF:08X}")
    except Exception:
        should_uninit = False
    try:
        yield
    finally:
        if should_uninit:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def _write_property_store_strings(
    raw_store: ctypes.c_void_p,
    entries: list[tuple[int, str]],
    require_commit_ok: bool,
) -> bool:
    store = ctypes.cast(raw_store, ctypes.POINTER(_IPropertyStore))
    vtbl = store.contents.lpVtbl.contents
    try:
        kept_buffers: list[ctypes.Array[ctypes.c_wchar]] = []
        for pid, value in entries:
            key = _PROPERTYKEY(_FMTID_APP_USER_MODEL, pid)
            buf = ctypes.create_unicode_buffer(value)
            kept_buffers.append(buf)
            pv = _PROPVARIANT()
            pv.vt = _VT_LPWSTR
            pv.pwszVal = ctypes.cast(buf, ctypes.c_wchar_p)
            hr = int(vtbl.SetValue(raw_store, ctypes.byref(key), ctypes.byref(pv)))
            if hr < 0:
                return False
        hr_commit = int(vtbl.Commit(raw_store))
        if require_commit_ok and hr_commit < 0:
            return False
        return True
    finally:
        vtbl.Release(raw_store)


def resolve_windows_relaunch_spec() -> tuple[str, str, str, str | None]:
    """Return (AppUserModelID, RelaunchCommand, DisplayName, IconResource) for Windows Shell."""
    app_root = get_app_root()
    launcher_exe = app_root / "KovencePlayer.exe"
    if launcher_exe.exists():
        resolved_exe = str(launcher_exe.resolve())
        return (APP_USER_MODEL_ID, f'"{resolved_exe}"', APP_NAME, f"{resolved_exe},0")

    exe_path = Path(sys.executable)
    pyw_path = exe_path.with_name("pythonw.exe")
    target_py = str(pyw_path if pyw_path.exists() else exe_path)
    relaunch_cmd = f'"{target_py}" -m livedub'

    ico_path = get_resources_dir() / "icons" / "kovence-player.ico"
    icon_res = f"{ico_path.resolve()},0" if ico_path.exists() else None
    return (APP_USER_MODEL_ID, relaunch_cmd, APP_NAME, icon_res)


def set_windows_app_user_model_id(app_id: str = APP_USER_MODEL_ID) -> bool:
    """Assign an explicit Windows AppUserModelID before QApplication/HWND creation."""
    if not sys.platform.startswith("win") or not app_id:
        return False
    try:
        shell32 = getattr(getattr(ctypes, "windll", None), "shell32", None)
        if shell32 is None:
            return False
        fn = shell32.SetCurrentProcessExplicitAppUserModelID
        fn.argtypes = [ctypes.c_wchar_p]
        fn.restype = ctypes.c_long
        hr = int(fn(app_id))
        return hr >= 0
    except Exception:
        logger.debug("Failed to set Windows AppUserModelID", exc_info=True)
        return False


def set_windows_window_app_properties(hwnd: int) -> bool:
    """Attach Kovence Player AppUserModel + Relaunch metadata to a native HWND.

    Setting PKEY_AppUserModel_ID together with RelaunchCommand,
    RelaunchDisplayNameResource, and RelaunchIconResource ensures the Windows
    taskbar right-click Jump List and 'Pin to taskbar' action use Kovence Player's
    name, orange icon, and KovencePlayer.exe launcher instead of pythonw.exe.
    """
    if not sys.platform.startswith("win") or not hwnd:
        return False
    try:
        shell32 = getattr(getattr(ctypes, "windll", None), "shell32", None)
        if shell32 is None:
            return False

        fn = shell32.SHGetPropertyStoreForWindow
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        fn.restype = ctypes.c_long

        app_id, relaunch_cmd, display_name, icon_res = resolve_windows_relaunch_spec()
        entries: list[tuple[int, str]] = [
            (_PID_APP_USER_MODEL_ID, app_id),
            (_PID_RELAUNCH_COMMAND, relaunch_cmd),
            (_PID_RELAUNCH_DISPLAY_NAME, display_name),
        ]
        if icon_res:
            entries.append((_PID_RELAUNCH_ICON, icon_res))

        raw_store = ctypes.c_void_p()
        hr = int(fn(ctypes.c_void_p(hwnd), ctypes.byref(_IID_IPropertyStore), ctypes.byref(raw_store)))
        if hr < 0 or not raw_store.value:
            return False
        return _write_property_store_strings(raw_store, entries, require_commit_ok=False)
    except Exception:
        logger.debug("Failed to set window AppUserModel properties", exc_info=True)
        return False


def set_windows_shortcut_app_id(lnk_path: str | Path, app_id: str = APP_USER_MODEL_ID) -> bool:
    """Stamp PKEY_AppUserModel_ID onto a Windows .lnk shortcut file."""
    if not sys.platform.startswith("win") or not app_id:
        return False
    target = Path(lnk_path)
    if not target.exists():
        return False
    try:
        shell32 = getattr(getattr(ctypes, "windll", None), "shell32", None)
        if shell32 is None:
            return False

        fn = shell32.SHGetPropertyStoreFromParsingName
        fn.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        fn.restype = ctypes.c_long

        with _com_initialized():
            raw_store = ctypes.c_void_p()
            hr = int(
                fn(
                    str(target.resolve()),
                    None,
                    _GPS_READWRITE,
                    ctypes.byref(_IID_IPropertyStore),
                    ctypes.byref(raw_store),
                )
            )
            if hr < 0 or not raw_store.value:
                return False
            return _write_property_store_strings(
                raw_store,
                [(_PID_APP_USER_MODEL_ID, app_id)],
                require_commit_ok=True,
            )
    except Exception:
        logger.debug("Failed to stamp shortcut AppUserModelID on %s", lnk_path, exc_info=True)
        return False


def allow_windows_set_foreground(pid: int) -> bool:
    """Grant foreground activation rights to the running Kovence Player PID on Windows."""
    if not sys.platform.startswith("win") or pid <= 0:
        return False
    try:
        user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
        if user32 is None:
            return False
        fn = user32.AllowSetForegroundWindow
        fn.argtypes = [ctypes.c_uint32]
        fn.restype = ctypes.c_int
        return bool(fn(int(pid)))
    except Exception:
        logger.debug("AllowSetForegroundWindow failed", exc_info=True)
        return False


def bring_windows_window_to_front(hwnd: int) -> bool:
    """Restore (if minimized) and foreground a native HWND on Windows."""
    if not sys.platform.startswith("win") or not hwnd:
        return False
    try:
        user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
        if user32 is None:
            return False
        h = ctypes.c_void_p(int(hwnd))
        if user32.IsIconic(h):
            user32.ShowWindow(h, 9)  # SW_RESTORE
        return bool(user32.SetForegroundWindow(h))
    except Exception:
        logger.debug("bring_windows_window_to_front failed", exc_info=True)
        return False


def set_windows_fullscreen_border_hint(
    hwnd: int, enabled: bool, *, always_on_top: bool = False
) -> bool:
    """Prevent Windows OpenGL exclusive-fullscreen lockup on QOpenGLWidget windows.

    Adding WS_BORDER in fullscreen keeps the WGL swapchain in smooth DWM borderless
    composition instead of triggering an exclusive-mode monitor flip, while setting
    DWMWA_BORDER_COLOR to DWMWA_COLOR_NONE hides any visible 1px frame on Windows 11.
    On exit (`enabled=False`), explicitly clear any temporary WS_BORDER/WS_POPUP/TOPMOST
    style and trigger SWP_FRAMECHANGED so DWM exits fullscreen presentation cleanly.
    """
    if not sys.platform.startswith("win") or not hwnd:
        return False
    try:
        windll = getattr(ctypes, "windll", None)
        user32 = getattr(windll, "user32", None)
        dwmapi = getattr(windll, "dwmapi", None)
        h = ctypes.c_void_p(int(hwnd))
        ok = False

        if user32 is not None:
            gwl_style = -16
            gwl_exstyle = -20
            ws_border = 0x00800000
            ws_dlgframe = 0x00400000
            ws_popup = 0x80000000
            ws_overlappedwindow = 0x00CF0000
            ws_ex_topmost = 0x00000008
            swp_base = 0x0001 | 0x0002 | 0x0010 | 0x0020  # NOSIZE|NOMOVE|NOACTIVATE|FRAMECHANGED
            swp_nozorder = 0x0004
            hwnd_notopmost = ctypes.c_void_p(-2 & ((1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1))

            get_long = getattr(user32, "GetWindowLongPtrW", None) or getattr(user32, "GetWindowLongW", None)
            set_long = getattr(user32, "SetWindowLongPtrW", None) or getattr(user32, "SetWindowLongW", None)
            set_pos = getattr(user32, "SetWindowPos", None)
            if set_pos is not None:
                set_pos.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint,
                ]
                set_pos.restype = ctypes.c_int

            if get_long is not None and set_long is not None:
                get_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
                get_long.restype = ctypes.c_ssize_t
                set_long.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
                set_long.restype = ctypes.c_ssize_t
                style = int(get_long(h, gwl_style))

                if enabled:
                    if not (style & ws_border):
                        set_long(h, gwl_style, style | ws_border)
                        if set_pos is not None:
                            set_pos(h, None, 0, 0, 0, 0, swp_base | swp_nozorder)
                else:
                    new_style = style
                    if style & ws_popup:
                        new_style = (style & ~ws_popup) | ws_overlappedwindow
                    elif (style & ws_border) and not (style & ws_dlgframe):
                        new_style = style & ~ws_border
                    if new_style != style:
                        set_long(h, gwl_style, new_style)
                    ex_style = int(get_long(h, gwl_exstyle))
                    drop_topmost = (not always_on_top) and bool(ex_style & ws_ex_topmost)
                    if set_pos is not None:
                        if drop_topmost:
                            set_pos(h, hwnd_notopmost, 0, 0, 0, 0, swp_base)
                        else:
                            set_pos(h, None, 0, 0, 0, 0, swp_base | swp_nozorder)
                ok = True

        if dwmapi is not None:
            set_attr = getattr(dwmapi, "DwmSetWindowAttribute", None)
            if set_attr is not None:
                set_attr.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
                set_attr.restype = ctypes.c_long
                dwmwa_border_color = 34
                color_val = ctypes.c_uint32(0xFFFFFFFE if enabled else 0xFFFFFFFF)
                set_attr(h, dwmwa_border_color, ctypes.byref(color_val), ctypes.sizeof(color_val))
                ok = True

        return ok
    except Exception:
        logger.debug("set_windows_fullscreen_border_hint failed", exc_info=True)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Windows Shell shortcut helpers")
    parser.add_argument("--shortcut-appid", action="append", default=[], help="Path to .lnk shortcut")
    args = parser.parse_args(argv)
    ok = True
    for lnk in args.shortcut_appid:
        ok = set_windows_shortcut_app_id(lnk) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
