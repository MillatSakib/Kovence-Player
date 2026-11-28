"""Cross-platform intelligent multi-monitor window placement & restoration.

Handles Windows (mixed-DPI, negative coordinates, DISPLAY1/2 renumbering),
Linux (X11 & Wayland output names/serials), and macOS reliably.
"""

from __future__ import annotations

from typing import Any, Sequence

from PySide6.QtCore import QPoint, QRect
from PySide6.QtGui import QCursor, QGuiApplication, QScreen

from ..config import WindowConfig


def _safe_str(obj: Any, method: str) -> str:
    fn = getattr(obj, method, None)
    if callable(fn):
        try:
            return str(fn() or "").strip()
        except Exception:
            return ""
    return ""


def screen_identity(screen: Any) -> dict[str, Any]:
    """Extract stable cross-OS monitor identification metadata from a QScreen."""
    if screen is None:
        return {"name": "", "serial": "", "model": "", "geometry": []}
    name = _safe_str(screen, "name")
    serial = _safe_str(screen, "serialNumber")
    manufacturer = _safe_str(screen, "manufacturer")
    model = _safe_str(screen, "model")
    full_model = " ".join(p for p in (manufacturer, model) if p).strip()
    geom_list: list[int] = []
    try:
        g = screen.geometry()
        if g.isValid():
            geom_list = [int(g.x()), int(g.y()), int(g.width()), int(g.height())]
    except Exception:
        pass
    return {
        "name": name,
        "serial": serial,
        "model": full_model,
        "geometry": geom_list,
    }


def _rect_from_list(vals: Sequence[int] | None) -> QRect | None:
    if not vals or len(vals) != 4:
        return None
    try:
        x, y, w, h = (int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3]))
    except (TypeError, ValueError, OverflowError):
        return None
    if w <= 0 or h <= 0:
        return None
    return QRect(x, y, w, h)


def _overlap_area(a: QRect, b: QRect) -> int:
    inter = a.intersected(b)
    if inter.isEmpty():
        return 0
    return int(inter.width()) * int(inter.height())


def _screen_containing_point(screens: Sequence[Any], pt: QPoint) -> Any | None:
    for scr in screens:
        try:
            if scr.geometry().contains(pt):
                return scr
        except Exception:
            continue
    return None


def resolve_target_screen(
    screens: Sequence[Any],
    window_cfg: WindowConfig,
    *,
    cursor_pos: QPoint | None = None,
    primary_screen: Any | None = None,
) -> tuple[Any | None, bool]:
    """Intelligently select the target monitor for restoring or opening the window.

    Returns `(screen, matched_saved)` where `matched_saved` is True when the saved monitor
    from the previous session was found and False when falling back (e.g. disconnected display
    or first launch).
    """
    active_screens = [s for s in screens if s is not None]
    if not active_screens:
        return primary_screen, False

    if window_cfg.remember_geometry:
        identities = [(s, screen_identity(s)) for s in active_screens]

        # 1. Hardware serial match (survives Windows DISPLAY1/DISPLAY2 renumbering & dock replugs)
        saved_serial = (window_cfg.screen_serial or "").strip()
        if saved_serial:
            serial_matches = [s for s, ident in identities if ident["serial"] == saved_serial]
            if len(serial_matches) == 1:
                return serial_matches[0], True
            if len(serial_matches) > 1:
                # Disambiguate identical serials by name or model
                for s in serial_matches:
                    if _safe_str(s, "name") == window_cfg.screen_name:
                        return s, True
                return serial_matches[0], True

        # 2. Exact OS output name match (e.g. "HDMI-1", "DP-2", "\\\\.\\DISPLAY2")
        saved_name = (window_cfg.screen_name or "").strip()
        if saved_name:
            for s, ident in identities:
                if ident["name"] == saved_name:
                    return s, True

        # 3. Manufacturer + model match (preferring same resolution if duplicated)
        saved_model = (window_cfg.screen_model or "").strip()
        saved_srect = _rect_from_list(window_cfg.screen_geometry)
        if saved_model:
            model_matches = [s for s, ident in identities if ident["model"] == saved_model]
            if len(model_matches) == 1:
                return model_matches[0], True
            if len(model_matches) > 1 and saved_srect is not None:
                for s in model_matches:
                    if s.geometry().size() == saved_srect.size():
                        return s, True
                return model_matches[0], True

        # 4 & 5. Geometric matching ONLY when no explicit monitor identity was saved
        # (e.g. legacy config upgraded from Qt base64 geometry). When an explicit serial/name/model
        # was saved and none of the active screens match, that display was unplugged -> fall through
        # to the intelligent cursor-monitor fallback.
        has_saved_identity = bool(saved_serial or saved_name or saved_model)
        if not has_saved_identity:
            saved_wrect = _rect_from_list(window_cfg.window_rect)
            if saved_wrect is not None:
                hit = _screen_containing_point(active_screens, saved_wrect.center())
                if hit is not None:
                    return hit, True

            if saved_srect is not None:
                best_scr = None
                best_area = 0
                for s in active_screens:
                    area = _overlap_area(s.geometry(), saved_srect)
                    if area > best_area:
                        best_area = area
                        best_scr = s
                if best_scr is not None:
                    return best_scr, True

    # 6. Intelligent fallback (disconnected monitor or first run): monitor under mouse cursor
    pt = cursor_pos
    if pt is None:
        try:
            pt = QCursor.pos()
        except Exception:
            pt = None
    if pt is not None:
        cur_scr = _screen_containing_point(active_screens, pt)
        if cur_scr is not None:
            return cur_scr, False

    return (primary_screen if primary_screen in active_screens else active_screens[0]), False


def compute_restored_rect(
    target_screen: Any,
    saved_window_rect: Sequence[int] | None,
    saved_screen_geom: Sequence[int] | None,
    *,
    matched_saved: bool,
    default_size: tuple[int, int] = (1120, 680),
    min_size: tuple[int, int] = (720, 480),
) -> QRect:
    """Compute a safe, visible QRect inside `target_screen.availableGeometry()`."""
    if target_screen is None:
        return QRect(100, 100, default_size[0], default_size[1])
    try:
        avail: QRect = target_screen.availableGeometry()
        scr_geom: QRect = target_screen.geometry()
    except Exception:
        return QRect(100, 100, default_size[0], default_size[1])
    if not avail.isValid() or avail.width() <= 0 or avail.height() <= 0:
        avail = scr_geom if (scr_geom.isValid() and scr_geom.width() > 0) else QRect(100, 100, default_size[0], default_size[1])

    wrect = _rect_from_list(saved_window_rect)
    srect = _rect_from_list(saved_screen_geom)

    if wrect is not None:
        w = max(min_size[0], wrect.width())
        h = max(min_size[1], wrect.height())
    else:
        w, h = default_size

    w = min(w, max(1, avail.width()))
    h = min(h, max(1, avail.height()))

    if matched_saved and wrect is not None:
        if srect is not None and srect == scr_geom:
            x, y = wrect.x(), wrect.y()
        elif srect is not None and srect.width() > 0 and srect.height() > 0:
            # Monitor moved in virtual desktop (e.g. left <-> right) or DPI changed:
            # preserve relative offset inside the target monitor cleanly.
            rel_x = (wrect.x() - srect.x()) / float(srect.width())
            rel_y = (wrect.y() - srect.y()) / float(srect.height())
            x = avail.x() + int(round(rel_x * avail.width()))
            y = avail.y() + int(round(rel_y * avail.height()))
        else:
            x, y = wrect.x(), wrect.y()
    else:
        # Fallback screen or first launch: center comfortably on target monitor
        x = avail.x() + (avail.width() - w) // 2
        y = avail.y() + (avail.height() - h) // 2

    max_x = avail.x() + max(0, avail.width() - w)
    max_y = avail.y() + max(0, avail.height() - h)
    x = max(avail.x(), min(x, max_x))
    y = max(avail.y(), min(y, max_y))
    return QRect(x, y, w, h)


def detect_window_screen(window: Any) -> QScreen | None:
    """Determine which QScreen currently hosts `window` accurately across X11, Wayland, Windows, macOS."""
    platform = (QGuiApplication.platformName() or "").lower()
    win_handle = window.windowHandle() if hasattr(window, "windowHandle") else None

    if platform.startswith("wayland"):
        scr = window.screen()
        if scr is not None:
            return scr
        if win_handle is not None and win_handle.screen() is not None:
            return win_handle.screen()
        return QGuiApplication.primaryScreen()

    try:
        frame = window.frameGeometry()
        if frame.isValid():
            scr = QGuiApplication.screenAt(frame.center())
            if scr is not None:
                return scr
            # If window center is somehow between monitors, pick monitor with largest overlap
            best_scr = None
            best_area = 0
            for cand in QGuiApplication.screens():
                area = _overlap_area(cand.geometry(), frame)
                if area > best_area:
                    best_area = area
                    best_scr = cand
            if best_scr is not None:
                return best_scr
    except Exception:
        pass

    scr = window.screen()
    if scr is not None:
        return scr
    if win_handle is not None and win_handle.screen() is not None:
        return win_handle.screen()
    return QGuiApplication.primaryScreen()


def capture_window_placement(
    window: Any,
    window_cfg: WindowConfig,
    *,
    pre_fullscreen_geom: QRect | None = None,
    pre_fullscreen_maximized: bool = False,
) -> None:
    """Persist current monitor identity, normal geometry, and maximized state into `window_cfg`."""
    if not window_cfg.remember_geometry:
        return

    scr = detect_window_screen(window)
    if scr is not None:
        ident = screen_identity(scr)
        window_cfg.screen_name = ident["name"]
        window_cfg.screen_serial = ident["serial"]
        window_cfg.screen_model = ident["model"]
        window_cfg.screen_geometry = ident["geometry"]

    is_fs = bool(window.isFullScreen())
    is_max = bool(pre_fullscreen_maximized) if is_fs else bool(window.isMaximized())
    window_cfg.maximized = is_max

    norm_rect: QRect | None = None
    if is_fs and pre_fullscreen_geom is not None and pre_fullscreen_geom.isValid():
        norm_rect = pre_fullscreen_geom
    elif is_max:
        ng = window.normalGeometry()
        if ng.isValid() and ng.width() >= 200 and ng.height() >= 200:
            norm_rect = ng
    else:
        g = window.geometry()
        if g.isValid() and g.width() >= 200 and g.height() >= 200:
            norm_rect = g

    if norm_rect is not None:
        window_cfg.window_rect = [
            int(norm_rect.x()),
            int(norm_rect.y()),
            int(norm_rect.width()),
            int(norm_rect.height()),
        ]

    if not is_fs:
        try:
            window_cfg.geometry = bytes(window.saveGeometry().toBase64()).decode("ascii")
        except Exception:
            pass
