"""Studio-grade cross-platform dark/light/system themes, palettes, and Bangla font selection."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import Literal

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPalette
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QSlider, QWidget

_CHECK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
    '<path d="M3.4 8.3 L6.5 11.4 L12.6 4.7" fill="none" stroke="#ffffff" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


def _chevron_svg(color: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
        f'<path d="M4.2 6 L8 9.8 L11.8 6" fill="none" stroke="{color}" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )


def _ensure_qss_asset(filename: str, svg_xml: str) -> str:
    """Write a crisp vector SVG asset to a user-writable temp folder and return its QSS POSIX URL."""
    for base in (Path(tempfile.gettempdir()), Path.home()):
        asset_dir = base / "kovence_ui_assets"
        try:
            asset_dir.mkdir(parents=True, exist_ok=True)
            target = asset_dir / filename
            if not target.exists() or target.read_text(encoding="utf-8") != svg_xml:
                target.write_text(svg_xml, encoding="utf-8")
            return target.resolve().as_posix()
        except OSError:
            continue
    return ""


def _inject_qss_assets(template: str, *, is_dark: bool) -> str:
    check_url = _ensure_qss_asset("checkbox_check_white.svg", _CHECK_SVG)
    arrow_url = _ensure_qss_asset(
        "combo_down_dark.svg" if is_dark else "combo_down_light.svg",
        _chevron_svg("#94a3b8" if is_dark else "#475569"),
    )
    check_rule = f'    image: url("{check_url}");\n' if check_url else ""
    arrow_rule = (
        f'QComboBox::down-arrow {{\n    image: url("{arrow_url}");\n    width: 12px;\n    height: 12px;\n}}'
        if arrow_url
        else ""
    )
    return template.replace("    __CHECK_IMAGE__\n", check_rule).replace("__COMBO_ARROW__", arrow_rule)


_DARK_QSS_TEMPLATE = """
QMainWindow, QDialog {
    background-color: #0e1117;
    color: #e6edf5;
}
QWidget {
    color: #e6edf5;
    font-size: 13px;
}
QMenuBar {
    background-color: #131720;
    color: #cbd5e1;
    border-bottom: 1px solid #222938;
    padding: 3px 6px;
}
QMenuBar::item {
    background: transparent;
    padding: 5px 11px;
    border-radius: 6px;
    margin: 1px 2px;
}
QMenuBar::item:selected {
    background-color: #ea580c;
    color: #ffffff;
}
QMenu {
    background-color: #171c26;
    color: #e2e8f0;
    border: 1px solid #2a3344;
    border-radius: 8px;
    padding: 5px;
}
QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: #ea580c;
    color: #ffffff;
}
QMenu::separator {
    height: 1px;
    background: #273041;
    margin: 4px 8px;
}

ControlBar {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #171c26, stop:1 #0f131a);
    border-top: 1px solid #262e3f;
}
QFrame#ControlDivider {
    background-color: #2a3344;
    max-width: 1px;
    min-width: 1px;
}

QPushButton, QToolButton {
    background-color: #1e2432;
    color: #e2e8f0;
    border: 1px solid #2f384b;
    border-radius: 8px;
    padding: 5px 12px;
    min-height: 22px;
    font-weight: 500;
}
QPushButton:hover, QToolButton:hover {
    background-color: #283145;
    border-color: #4b5d80;
    color: #ffffff;
}
QPushButton:pressed, QToolButton:pressed {
    background-color: #33405a;
}
QPushButton:disabled, QToolButton:disabled {
    background-color: #161a24;
    color: #64748b;
    border-color: #232938;
}

QToolButton#TransportBtn {
    background-color: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 8px;
    padding: 0px;
}
QToolButton#TransportBtn:hover {
    background-color: rgba(255, 255, 255, 0.11);
    border-color: rgba(148, 163, 184, 0.35);
}
QToolButton#TransportBtn:pressed {
    background-color: rgba(255, 255, 255, 0.17);
}

QPushButton#PlayHeroBtn {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #FF8A00, stop:0.55 #FF5E00, stop:1 #E04300);
    border: 1px solid #FF9D3B;
    border-radius: 20px;
    min-width: 40px;
    max-width: 40px;
    min-height: 40px;
    max-height: 40px;
    padding: 0px;
}
QPushButton#PlayHeroBtn:hover {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #FFA02E, stop:0.55 #FF721C, stop:1 #EA580C);
    border-color: #FFB36B;
}
QPushButton#PlayHeroBtn:pressed {
    background-color: #C2410C;
    border-color: #EA580C;
}
QPushButton#PlayHeroBtn:disabled {
    background-color: #1f2533;
    border-color: #2d3548;
}

QToolButton#UtilToggleBtn {
    background-color: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 8px;
    padding: 0px;
}
QToolButton#UtilToggleBtn:hover {
    background-color: rgba(255, 255, 255, 0.11);
    border-color: rgba(148, 163, 184, 0.35);
}
QToolButton#UtilToggleBtn:checked {
    background-color: rgba(249, 115, 22, 0.24);
    border-color: #f97316;
}
QToolButton#UtilToggleBtn:checked:hover {
    background-color: rgba(249, 115, 22, 0.36);
}

QPushButton#SpeedBtn {
    background-color: rgba(255, 255, 255, 0.05);
    color: #e2e8f0;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 8px;
    padding: 0px 10px;
    font-size: 12px;
    font-weight: 600;
    min-height: 30px;
}
QPushButton#SpeedBtn:hover {
    background-color: rgba(255, 255, 255, 0.12);
    border-color: rgba(148, 163, 184, 0.38);
}

QLabel#TimeElapsedLabel {
    color: #f8fafc;
    font-size: 12.5px;
    font-weight: 600;
    padding-left: 2px;
}
QLabel#TimeSepLabel, ClickableTimeLabel#TimeTotalLabel {
    color: #94a3b8;
    font-size: 12.5px;
    font-weight: 500;
}
ClickableTimeLabel#TimeTotalLabel:hover {
    color: #cbd5e1;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget, QTableWidget, QPlainTextEdit, QTextEdit {
    background-color: #141923;
    color: #e6edf5;
    border: 1px solid #2b3446;
    border-radius: 7px;
    padding: 4px 9px;
    selection-background-color: #ea580c;
    selection-color: #ffffff;
}
QLineEdit, QComboBox {
    min-height: 22px;
}
QComboBox {
    padding-right: 26px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {
    border-color: #f97316;
}
QSpinBox, QDoubleSpinBox {
    min-height: 22px;
    padding: 4px 8px;
}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    width: 18px;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
__COMBO_ARROW__
QListWidget::item {
    padding: 6px 8px;
    border-radius: 5px;
}
QListWidget::item:selected {
    background-color: #ea580c;
    color: #ffffff;
}
QListWidget::item:hover:!selected {
    background-color: #1f2636;
}
QGroupBox {
    border: 1px solid #273042;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 12px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #cbd5e1;
}
QCheckBox {
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: #141923;
}
QCheckBox::indicator:hover {
    border-color: #f97316;
}
QCheckBox::indicator:checked {
    background-color: #ea580c;
    border-color: #f97316;
    __CHECK_IMAGE__
}
QCheckBox::indicator:checked:hover {
    background-color: #f97316;
    border-color: #fb923c;
    __CHECK_IMAGE__
}
QCheckBox::indicator:checked:disabled {
    background-color: #9a3412;
    border-color: #9a3412;
    __CHECK_IMAGE__
}

QTabWidget::pane {
    border: 1px solid #262f40;
    background-color: #131822;
    border-radius: 8px;
}
QTabBar::tab {
    background-color: #1a202c;
    color: #94a3b8;
    padding: 7px 11px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    margin-right: 3px;
    font-weight: 500;
}
QTabBar::tab:hover:!selected {
    background-color: #222a3a;
    color: #e2e8f0;
}
QTabBar::tab:selected {
    background-color: #ea580c;
    color: #ffffff;
    font-weight: 600;
}

QStatusBar {
    background-color: #11151d;
    color: #94a3b8;
    border-top: 1px solid #202736;
    font-size: 12px;
    min-height: 28px;
    padding: 2px 6px;
}
QStatusBar::item {
    border: none;
}
QSplitter::handle {
    background-color: #222938;
    width: 2px;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #2b3344;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #f97316;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #f8fafc;
    border: 2px solid #f97316;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #ffffff;
    border-color: #fb923c;
}
QProgressBar {
    background-color: #1f2636;
    border: 1px solid #2b3446;
    border-radius: 5px;
    text-align: center;
    color: #f8fafc;
    min-height: 14px;
    font-size: 11px;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: #f97316;
    border-radius: 4px;
}

QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #334155;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #475569;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
}
QToolTip {
    background-color: #1e2432;
    color: #f8fafc;
    border: 1px solid #3b465c;
    border-radius: 6px;
    padding: 4px 8px;
}
"""

_LIGHT_QSS_TEMPLATE = """
QMainWindow, QDialog {
    background-color: #f3f5f9;
    color: #0f172a;
}
QWidget {
    color: #0f172a;
    font-size: 13px;
}
QMenuBar {
    background-color: #ffffff;
    color: #1e293b;
    border-bottom: 1px solid #dce2ec;
    padding: 3px 6px;
}
QMenuBar::item {
    background: transparent;
    padding: 5px 11px;
    border-radius: 6px;
    margin: 1px 2px;
}
QMenuBar::item:selected {
    background-color: #ea580c;
    color: #ffffff;
}
QMenu {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cfd7e3;
    border-radius: 8px;
    padding: 5px;
}
QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: #ea580c;
    color: #ffffff;
}
QMenu::separator {
    height: 1px;
    background: #e2e8f0;
    margin: 4px 8px;
}

ControlBar {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #ffffff, stop:1 #f1f5f9);
    border-top: 1px solid #d8e0ec;
}
QFrame#ControlDivider {
    background-color: #cbd5e1;
    max-width: 1px;
    min-width: 1px;
}

QPushButton, QToolButton {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 5px 12px;
    min-height: 22px;
    font-weight: 500;
}
QPushButton:hover, QToolButton:hover {
    background-color: #fff7ed;
    border-color: #fdba74;
    color: #0f172a;
}
QPushButton:pressed, QToolButton:pressed {
    background-color: #e2e8f0;
}
QPushButton:disabled, QToolButton:disabled {
    background-color: #f1f5f9;
    color: #94a3b8;
    border-color: #e2e8f0;
}

QToolButton#TransportBtn {
    background-color: rgba(15, 23, 42, 0.04);
    border: 1px solid rgba(15, 23, 42, 0.09);
    border-radius: 8px;
    padding: 0px;
}
QToolButton#TransportBtn:hover {
    background-color: rgba(15, 23, 42, 0.10);
    border-color: rgba(100, 116, 139, 0.45);
}
QToolButton#TransportBtn:pressed {
    background-color: rgba(15, 23, 42, 0.16);
}

QPushButton#PlayHeroBtn {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #FF8A00, stop:0.55 #FF5E00, stop:1 #E04300);
    border: 1px solid #D9480F;
    border-radius: 20px;
    min-width: 40px;
    max-width: 40px;
    min-height: 40px;
    max-height: 40px;
    padding: 0px;
}
QPushButton#PlayHeroBtn:hover {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #FF981A, stop:0.55 #FF6B14, stop:1 #EA580C);
    border-color: #C2410C;
}
QPushButton#PlayHeroBtn:pressed {
    background-color: #C2410C;
}
QPushButton#PlayHeroBtn:disabled {
    background-color: #e2e8f0;
    border-color: #cbd5e1;
}

QToolButton#UtilToggleBtn {
    background-color: rgba(15, 23, 42, 0.04);
    border: 1px solid rgba(15, 23, 42, 0.09);
    border-radius: 8px;
    padding: 0px;
}
QToolButton#UtilToggleBtn:hover {
    background-color: rgba(15, 23, 42, 0.10);
    border-color: rgba(100, 116, 139, 0.45);
}
QToolButton#UtilToggleBtn:checked {
    background-color: rgba(234, 88, 12, 0.14);
    border-color: #ea580c;
}
QToolButton#UtilToggleBtn:checked:hover {
    background-color: rgba(234, 88, 12, 0.22);
}

QPushButton#SpeedBtn {
    background-color: rgba(15, 23, 42, 0.04);
    color: #0f172a;
    border: 1px solid rgba(15, 23, 42, 0.11);
    border-radius: 8px;
    padding: 0px 10px;
    font-size: 12px;
    font-weight: 600;
    min-height: 30px;
}
QPushButton#SpeedBtn:hover {
    background-color: rgba(15, 23, 42, 0.10);
    border-color: rgba(100, 116, 139, 0.45);
}

QLabel#TimeElapsedLabel {
    color: #0f172a;
    font-size: 12.5px;
    font-weight: 600;
    padding-left: 2px;
}
QLabel#TimeSepLabel, ClickableTimeLabel#TimeTotalLabel {
    color: #64748b;
    font-size: 12.5px;
    font-weight: 500;
}
ClickableTimeLabel#TimeTotalLabel:hover {
    color: #334155;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget, QTableWidget, QPlainTextEdit, QTextEdit {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 4px 9px;
    selection-background-color: #ea580c;
    selection-color: #ffffff;
}
QLineEdit, QComboBox {
    min-height: 22px;
}
QComboBox {
    padding-right: 26px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {
    border-color: #ea580c;
}
QSpinBox, QDoubleSpinBox {
    min-height: 22px;
    padding: 4px 8px;
}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    width: 18px;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
__COMBO_ARROW__
QListWidget::item {
    padding: 6px 8px;
    border-radius: 5px;
}
QListWidget::item:selected {
    background-color: #ea580c;
    color: #ffffff;
}
QListWidget::item:hover:!selected {
    background-color: #fff7ed;
}
QGroupBox {
    border: 1px solid #d5dde8;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 12px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #334155;
}
QCheckBox {
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #94a3b8;
    background-color: #ffffff;
}
QCheckBox::indicator:hover {
    border-color: #ea580c;
}
QCheckBox::indicator:checked {
    background-color: #ea580c;
    border-color: #c2410c;
    __CHECK_IMAGE__
}
QCheckBox::indicator:checked:hover {
    background-color: #f97316;
    border-color: #ea580c;
    __CHECK_IMAGE__
}
QCheckBox::indicator:checked:disabled {
    background-color: #fdba74;
    border-color: #fb923c;
    __CHECK_IMAGE__
}

QTabWidget::pane {
    border: 1px solid #d0d7e2;
    background-color: #ffffff;
    border-radius: 8px;
}
QTabBar::tab {
    background-color: #e6ebf2;
    color: #475569;
    padding: 7px 11px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    margin-right: 3px;
    font-weight: 500;
}
QTabBar::tab:hover:!selected {
    background-color: #dce3ee;
    color: #0f172a;
}
QTabBar::tab:selected {
    background-color: #ea580c;
    color: #ffffff;
    font-weight: 600;
}

QStatusBar {
    background-color: #f8fafc;
    color: #475569;
    border-top: 1px solid #dce2ec;
    font-size: 12px;
    min-height: 28px;
    padding: 2px 6px;
}
QStatusBar::item {
    border: none;
}
QSplitter::handle {
    background-color: #dce2ec;
    width: 2px;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #cbd5e1;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #ea580c;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #ffffff;
    border: 2px solid #ea580c;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    border-color: #c2410c;
}
QProgressBar {
    background-color: #e2e8f0;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    text-align: center;
    color: #0f172a;
    min-height: 14px;
    font-size: 11px;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: #ea580c;
    border-radius: 4px;
}

QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #cbd5e1;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #94a3b8;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
}
QToolTip {
    background-color: #0f172a;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 8px;
}
"""


def get_theme_qss(is_dark: bool) -> str:
    """Return theme QSS with materialized vector SVG checkmark & dropdown arrow paths."""
    return _inject_qss_assets(_DARK_QSS_TEMPLATE if is_dark else _LIGHT_QSS_TEMPLATE, is_dark=is_dark)


DARK_QSS = get_theme_qss(True)
LIGHT_QSS = get_theme_qss(False)


def _detect_windows_dark_mode() -> bool | None:
    if not sys.platform.startswith("win"):
        return None
    try:
        import winreg  # type: ignore[import-not-found]
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return int(val) == 0
    except Exception:
        return None


def resolve_theme_mode(theme: str) -> Literal["dark", "light"]:
    """Resolve 'dark', 'light', or 'system' into an explicit 'dark' or 'light' mode."""
    if theme == "dark":
        return "dark"
    if theme == "light":
        return "light"

    # System mode: inspect Qt colorScheme first, then Windows registry, else standard palette
    try:
        hints = QGuiApplication.styleHints()
        scheme = hints.colorScheme()
        if scheme == Qt.ColorScheme.Dark:
            return "dark"
        if scheme == Qt.ColorScheme.Light:
            return "light"
    except Exception:
        pass

    win_dark = _detect_windows_dark_mode()
    if win_dark is not None:
        return "dark" if win_dark else "light"

    app = QApplication.instance()
    if isinstance(app, QApplication):
        base_pal = app.style().standardPalette()
        bg = base_pal.color(QPalette.ColorRole.Window)
        if bg.isValid() and bg.lightness() > 140:
            return "light"
    return "dark"


def is_dark_theme(theme: str | None = None) -> bool:
    """Return True when the effective theme mode is dark."""
    if theme is not None:
        return resolve_theme_mode(theme) == "dark"
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return bool(app.property("_kovence_is_dark") if app.property("_kovence_is_dark") is not None else True)
    return True


def _build_palette(is_dark: bool) -> QPalette:
    pal = QPalette()
    if is_dark:
        pal.setColor(QPalette.ColorRole.Window, QColor("#0e1117"))
        pal.setColor(QPalette.ColorRole.WindowText, QColor("#e6edf5"))
        pal.setColor(QPalette.ColorRole.Base, QColor("#141923"))
        pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#1a202c"))
        pal.setColor(QPalette.ColorRole.Text, QColor("#e6edf5"))
        pal.setColor(QPalette.ColorRole.Button, QColor("#1e2432"))
        pal.setColor(QPalette.ColorRole.ButtonText, QColor("#e2e8f0"))
        pal.setColor(QPalette.ColorRole.Highlight, QColor("#ea580c"))
        pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
        pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#1e2432"))
        pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#f8fafc"))
    else:
        pal.setColor(QPalette.ColorRole.Window, QColor("#f3f5f9"))
        pal.setColor(QPalette.ColorRole.WindowText, QColor("#0f172a"))
        pal.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
        pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#f1f5f9"))
        pal.setColor(QPalette.ColorRole.Text, QColor("#0f172a"))
        pal.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
        pal.setColor(QPalette.ColorRole.ButtonText, QColor("#1e293b"))
        pal.setColor(QPalette.ColorRole.Highlight, QColor("#ea580c"))
        pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
        pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#0f172a"))
        pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#f8fafc"))
    return pal


def apply_theme(app: QApplication, theme: str, ui_lang: str) -> None:
    """Apply Fusion style, dark/light/system stylesheet, palette, and crisp UI font."""
    mode = resolve_theme_mode(theme)
    is_dark = mode == "dark"

    app.setStyle("Fusion")
    app.setPalette(_build_palette(is_dark))
    app.setProperty("_kovence_is_dark", is_dark)
    app.setStyleSheet(get_theme_qss(is_dark))

    if ui_lang == "bn":
        family = "Nirmala UI" if sys.platform.startswith("win") else "Noto Sans Bengali"
        app.setFont(QFont(family, 10))
    elif sys.platform.startswith("win"):
        app.setFont(QFont("Segoe UI", 10))
    else:
        app.setFont(QFont())


class PreventInputScrollFilter(QObject):
    """Event filter preventing unintended value changes when scrolling over input widgets.

    Ignores mouse wheel events on QComboBox (when closed), QAbstractSpinBox,
    and QSlider widgets (and their child components).
    """

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() != QEvent.Type.Wheel:
            return False
        if isinstance(watched, QComboBox):
            if watched.view() and watched.view().isVisible():
                return False
            event.ignore()
            return True
        if isinstance(watched, (QAbstractSpinBox, QSlider)):
            event.ignore()
            return True
        if isinstance(watched, QWidget) and isinstance(watched.parent(), (QAbstractSpinBox, QComboBox)):
            event.ignore()
            return True
        return False
