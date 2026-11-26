"""Windows Shell integration helpers safe to import before PySide6."""

from __future__ import annotations

import logging
import sys

from ..constants import APP_USER_MODEL_ID

logger = logging.getLogger(__name__)


def set_windows_app_user_model_id(app_id: str = APP_USER_MODEL_ID) -> bool:
    """Assign an explicit Windows AppUserModelID before QApplication/HWND creation.

    Without an explicit AppUserModelID, Windows groups windows started via
    python.exe / pythonw.exe under the Python interpreter's taskbar icon instead
    of showing the Kovence Player icon on the taskbar.
    """
    if not sys.platform.startswith("win") or not app_id:
        return False
    try:
        import ctypes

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
