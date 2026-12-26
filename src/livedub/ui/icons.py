"""Crisp, resolution-independent vector SVG icons for cross-platform player controls."""

from __future__ import annotations

from collections import OrderedDict

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from ..paths import get_resources_dir

_ICON_SVGS: dict[str, str] = {
    "play": (
        '<svg viewBox="0 0 24 24" fill="none">'
        '<polygon points="8.6,5.8 18.2,12 8.6,18.2" '
        'fill="{color}" stroke="{color}" stroke-width="3.6" stroke-linejoin="round" stroke-linecap="round"/>'
        "</svg>"
    ),
    "pause": (
        '<svg viewBox="0 0 24 24" fill="none">'
        '<rect x="6.5" y="4.75" width="4.1" height="14.5" rx="1.7" fill="{color}"/>'
        '<rect x="13.4" y="4.75" width="4.1" height="14.5" rx="1.7" fill="{color}"/>'
        "</svg>"
    ),
    "stop": (
        '<svg viewBox="0 0 24 24" fill="none">'
        '<rect x="5.5" y="5.5" width="13" height="13" rx="2.2" fill="{color}"/>'
        "</svg>"
    ),
    "prev": (
        '<svg viewBox="0 0 24 24" fill="none">'
        '<rect x="5" y="5.5" width="2.5" height="13" rx="1.1" fill="{color}"/>'
        '<path d="M18 6.2C18 5.45 17.16 5.01 16.54 5.43L9.3 10.35C8.76 10.72 8.76 11.52 9.3 11.89L16.54 16.81C17.16 17.23 18 16.79 18 16.04V6.2Z" transform="translate(0 0.85)" fill="{color}"/>'
        "</svg>"
    ),
    "next": (
        '<svg viewBox="0 0 24 24" fill="none">'
        '<rect x="16.5" y="5.5" width="2.5" height="13" rx="1.1" fill="{color}"/>'
        '<path d="M6 6.2C6 5.45 6.84 5.01 7.46 5.43L14.7 10.35C15.24 10.72 15.24 11.52 14.7 11.89L7.46 16.81C6.84 17.23 6 16.79 6 16.04V6.2Z" transform="translate(0 0.85)" fill="{color}"/>'
        "</svg>"
    ),
    "volume_high": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M11 5L6 9H3V15H6L11 19V5Z" fill="{color}"/>'
        '<path d="M15.5 8.5C16.9 9.9 16.9 14.1 15.5 15.5"/>'
        '<path d="M18.6 5.9C21.4 8.9 21.4 15.1 18.6 18.1"/>'
        "</svg>"
    ),
    "volume_low": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M11 5L6 9H3V15H6L11 19V5Z" fill="{color}"/>'
        '<path d="M15.8 8.8C17.1 10.2 17.1 13.8 15.8 15.2"/>'
        "</svg>"
    ),
    "volume_muted": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M11 5L6 9H3V15H6L11 19V5Z" fill="{color}"/>'
        '<line x1="21" y1="9" x2="15.5" y2="15"/>'
        '<line x1="15.5" y1="9" x2="21" y2="15"/>'
        "</svg>"
    ),
    "subtitles": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="2.75" y="4.75" width="18.5" height="14.5" rx="3"/>'
        '<path d="M10.5 9.8C10 9.3 9.3 9 8.5 9C7.1 9 6.2 10.1 6.2 12C6.2 13.9 7.1 15 8.5 15C9.3 15 10 14.7 10.5 14.2"/>'
        '<path d="M17.5 9.8C17 9.3 16.3 9 15.5 9C14.1 9 13.2 10.1 13.2 12C13.2 13.9 14.1 15 15.5 15C16.3 15 17 14.7 17.5 14.2"/>'
        "</svg>"
    ),
    "playlist": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" y1="6.5" x2="17" y2="6.5"/>'
        '<line x1="4" y1="12" x2="14" y2="12"/>'
        '<line x1="4" y1="17.5" x2="11" y2="17.5"/>'
        '<path d="M16 14.2L20.5 16.8L16 19.4V14.2Z" fill="{color}" stroke="none"/>'
        "</svg>"
    ),
    "fullscreen": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M8 4H4V8"/>'
        '<path d="M16 4H20V8"/>'
        '<path d="M4 16V20H8"/>'
        '<path d="M20 16V20H16"/>'
        "</svg>"
    ),
    "fullscreen_exit": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 9H9V4"/>'
        '<path d="M20 9H15V4"/>'
        '<path d="M9 20V15H4"/>'
        '<path d="M15 20V15H20"/>'
        "</svg>"
    ),
    "shuffle": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="16 3 21 3 21 8"/>'
        '<line x1="4" y1="20" x2="21" y2="3"/>'
        '<polyline points="21 16 21 21 16 21"/>'
        '<line x1="15" y1="15" x2="21" y2="21"/>'
        '<line x1="4" y1="4" x2="9" y2="9"/>'
        "</svg>"
    ),
    "repeat": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="17 2 21 6 17 10"/>'
        '<path d="M3 11V9A4 4 0 0 1 7 5H21"/>'
        '<polyline points="7 22 3 18 7 14"/>'
        '<path d="M21 13V15A4 4 0 0 1 17 19H3"/>'
        "</svg>"
    ),
    "repeat_one": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="17 2 21 6 17 10"/>'
        '<path d="M3 11V9A4 4 0 0 1 7 5H21"/>'
        '<polyline points="7 22 3 18 7 14"/>'
        '<path d="M21 13V15A4 4 0 0 1 17 19H3"/>'
        '<path d="M11.5 10L12.6 9.2V14.8" stroke-width="1.9"/>'
        "</svg>"
    ),
    "dub_wave": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round">'
        '<line x1="4" y1="10" x2="4" y2="14"/>'
        '<line x1="8" y1="6.5" x2="8" y2="17.5"/>'
        '<line x1="12" y1="4" x2="12" y2="20"/>'
        '<line x1="16" y1="7" x2="16" y2="17"/>'
        '<line x1="20" y1="9.5" x2="20" y2="14.5"/>'
        "</svg>"
    ),
    "download": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 4V15"/>'
        '<polyline points="7.5 11.5 12 16 16.5 11.5"/>'
        '<path d="M4.5 19.5H19.5"/>'
        "</svg>"
    ),
    "trash": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="3.5 6 20.5 6"/>'
        '<path d="M8.5 6V4.2A1.2 1.2 0 0 1 9.7 3H14.3A1.2 1.2 0 0 1 15.5 4.2V6"/>'
        '<path d="M6.5 6L7.5 19.2A1.6 1.6 0 0 0 9.1 20.7H14.9A1.6 1.6 0 0 0 16.5 19.2L17.5 6"/>'
        "</svg>"
    ),
    "folder": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3.5 6.5A2 2 0 0 1 5.5 4.5H9.6L11.6 7H18.5A2 2 0 0 1 20.5 9V17.5A2 2 0 0 1 18.5 19.5H5.5A2 2 0 0 1 3.5 17.5V6.5Z"/>'
        "</svg>"
    ),
    "close": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round">'
        '<line x1="6" y1="6" x2="18" y2="18"/>'
        '<line x1="18" y1="6" x2="6" y2="18"/>'
        "</svg>"
    ),
    "seek_forward": (
        '<svg viewBox="0 0 24 24" fill="none">'
        '<path d="M3.6 6.7C3.6 5.85 4.54 5.34 5.25 5.8L12.15 10.35C12.78 10.76 12.78 11.68 12.15 12.1L5.25 16.65C4.54 17.11 3.6 16.6 3.6 15.75V6.7Z" transform="translate(0 0.78)" fill="{color}"/>'
        '<path d="M12.4 6.7C12.4 5.85 13.34 5.34 14.05 5.8L20.95 10.35C21.58 10.76 21.58 11.68 20.95 12.1L14.05 16.65C13.34 17.11 12.4 16.6 12.4 15.75V6.7Z" transform="translate(0 0.78)" fill="{color}"/>'
        "</svg>"
    ),
    "seek_backward": (
        '<svg viewBox="0 0 24 24" fill="none">'
        '<path d="M20.4 6.7C20.4 5.85 19.46 5.34 18.75 5.8L11.85 10.35C11.22 10.76 11.22 11.68 11.85 12.1L18.75 16.65C19.46 17.11 20.4 16.6 20.4 15.75V6.7Z" transform="translate(0 0.78)" fill="{color}"/>'
        '<path d="M11.6 6.7C11.6 5.85 10.66 5.34 9.95 5.8L3.05 10.35C2.42 10.76 2.42 11.68 3.05 12.1L9.95 16.65C10.66 17.11 11.6 16.6 11.6 15.75V6.7Z" transform="translate(0 0.78)" fill="{color}"/>'
        "</svg>"
    ),
    "replay": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3.5 12A8.5 8.5 0 1 0 6 6L3.5 8.5"/>'
        '<polyline points="3.5 3.5 3.5 8.5 8.5 8.5"/>'
        "</svg>"
    ),
    "speed": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4.2 16.8A9 9 0 1 1 19.8 16.8"/>'
        '<path d="M12 13.5L16.2 9.3"/>'
        '<circle cx="12" cy="14" r="1.6" fill="{color}" stroke="none"/>'
        "</svg>"
    ),
}

_MAX_ICON_CACHE_ENTRIES = 256
_CACHE: OrderedDict[tuple[str, str, int, str], QIcon] = OrderedDict()
_PIXMAP_CACHE: OrderedDict[tuple[str, str, int, float], QPixmap] = OrderedDict()
_APP_ICON_CACHE: QIcon | None = None
_APP_ICON_SIZES: tuple[int, ...] = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def _lru_put(cache: OrderedDict, key, val) -> None:
    cache[key] = val
    cache.move_to_end(key)
    while len(cache) > _MAX_ICON_CACHE_ENTRIES:
        cache.popitem(last=False)


def clear_icon_caches() -> None:
    """Release cached SVG QIcon and QPixmap objects (e.g. on theme switch or shutdown)."""
    _CACHE.clear()
    _PIXMAP_CACHE.clear()


def _render_pixmap(svg_text: str, size: int, dpr: float) -> QPixmap:
    px_size = max(1, int(round(size * dpr)))
    pm = QPixmap(px_size, px_size)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(dpr)

    renderer = QSvgRenderer(QByteArray(svg_text.encode("utf-8")))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0.0, 0.0, float(size), float(size)))
    painter.end()
    return pm


def make_icon(
    name: str,
    color: str = "#e2e8f0",
    size: int = 18,
    disabled_color: str = "#64748b",
) -> QIcon:
    """Return a cached, high-DPI QIcon rendered cleanly from vector SVG."""
    key = (name, color, size, disabled_color)
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        return cached

    template = _ICON_SVGS.get(name)
    if template is None:
        return QIcon()

    icon = QIcon()
    normal_svg = template.format(color=color)
    disabled_svg = template.format(color=disabled_color)
    for dpr in (1.0, 1.5, 2.0):
        normal_pm = _render_pixmap(normal_svg, size, dpr)
        icon.addPixmap(normal_pm, QIcon.Mode.Normal, QIcon.State.Off)
        icon.addPixmap(normal_pm, QIcon.Mode.Normal, QIcon.State.On)
        icon.addPixmap(_render_pixmap(disabled_svg, size, dpr), QIcon.Mode.Disabled, QIcon.State.Off)
    _lru_put(_CACHE, key, icon)
    return icon


def make_pixmap(
    name: str,
    color: str = "#ffffff",
    size: int = 20,
    dpr: float = 2.0,
) -> QPixmap:
    """Return a cached high-DPI QPixmap rendered cleanly from vector SVG."""
    quant_dpr = round(max(1.0, float(dpr)) * 2.0) / 2.0
    key = (name, color, int(size), quant_dpr)
    cached = _PIXMAP_CACHE.get(key)
    if cached is not None:
        _PIXMAP_CACHE.move_to_end(key)
        return cached
    template = _ICON_SVGS.get(name)
    if template is None:
        return QPixmap()
    pm = _render_pixmap(template.format(color=color), int(size), quant_dpr)
    _lru_put(_PIXMAP_CACHE, key, pm)
    return pm


def load_app_icon() -> QIcon:
    """Return a multi-resolution QIcon for window titlebars and the Windows taskbar."""
    global _APP_ICON_CACHE
    if _APP_ICON_CACHE is not None and not _APP_ICON_CACHE.isNull():
        return _APP_ICON_CACHE

    icons_dir = get_resources_dir() / "icons"
    svg_path = icons_dir / "kovence-player.svg"
    ico_path = icons_dir / "kovence-player.ico"

    icon = QIcon()
    if svg_path.exists():
        try:
            svg_bytes = QByteArray(svg_path.read_bytes())
            renderer = QSvgRenderer(svg_bytes)
            if renderer.isValid():
                for sz in _APP_ICON_SIZES:
                    pm = QPixmap(sz, sz)
                    pm.fill(Qt.GlobalColor.transparent)
                    painter = QPainter(pm)
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    renderer.render(painter, QRectF(0.0, 0.0, float(sz), float(sz)))
                    painter.end()
                    icon.addPixmap(pm)
        except Exception:
            pass

    if icon.isNull() and ico_path.exists():
        icon = QIcon(str(ico_path))

    if not icon.isNull():
        _APP_ICON_CACHE = icon
    return icon
