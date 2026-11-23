"""Dark/light/system QSS themes and Bangla font selection."""

from __future__ import annotations

import sys
from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QSlider, QWidget

DARK_QSS = """
QMainWindow, QDialog {
    background-color: #12151c;
    color: #e6e9ef;
}
QWidget {
    color: #e6e9ef;
    font-size: 13px;
}
QMenuBar {
    background-color: #181c24;
    color: #dce2ec;
    border-bottom: 1px solid #262c38;
    padding: 2px 4px;
}
QMenuBar::item {
    padding: 4px 10px;
    border-radius: 4px;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #2f6fed;
    color: #ffffff;
}
QMenu {
    background-color: #1b2029;
    border: 1px solid #2f3644;
    padding: 4px;
}
ControlBar {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1b2029, stop:1 #14171f);
    border-top: 1px solid #282e3b;
}
QPushButton, QToolButton {
    background-color: #232834;
    border: 1px solid #323949;
    border-radius: 6px;
    padding: 5px 10px;
    min-height: 22px;
}
QPushButton:hover, QToolButton:hover {
    background-color: #2e3545;
    border-color: #4f648a;
}
QPushButton:pressed, QToolButton:pressed {
    background-color: #3a4357;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget, QTableWidget, QPlainTextEdit {
    background-color: #181c24;
    border: 1px solid #2f3644;
    border-radius: 5px;
    padding: 5px 7px;
    selection-background-color: #2f6fed;
}
QTabWidget::pane {
    border: 1px solid #282e3b;
    background-color: #161920;
    border-radius: 4px;
}
QTabBar::tab {
    background-color: #1e232d;
    padding: 7px 14px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #2f6fed;
    color: #ffffff;
}
QStatusBar {
    background-color: #151820;
    color: #9aa5b8;
    border-top: 1px solid #232834;
    font-size: 12px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #2a303d;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #3b82f6;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #f8fafc;
    border: 2px solid #3b82f6;
    width: 13px;
    height: 13px;
    margin: -4px 0;
    border-radius: 7px;
}
"""

LIGHT_QSS = """
QMainWindow, QDialog {
    background-color: #f4f6f9;
    color: #1e2229;
}
QWidget {
    color: #1e2229;
    font-size: 13px;
}
QMenuBar {
    background-color: #ffffff;
    border-bottom: 1px solid #d7dce5;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #2f6fed;
    color: #ffffff;
}
QMenu {
    background-color: #ffffff;
    border: 1px solid #cfd6e0;
}
QPushButton, QToolButton {
    background-color: #ffffff;
    border: 1px solid #ccd3de;
    border-radius: 5px;
    padding: 5px 10px;
}
QPushButton:hover, QToolButton:hover {
    background-color: #eef2f8;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget, QTableWidget {
    background-color: #ffffff;
    border: 1px solid #ccd3de;
    border-radius: 4px;
    padding: 4px 6px;
}
QTabWidget::pane {
    border: 1px solid #d0d7e2;
    background-color: #ffffff;
}
QTabBar::tab {
    background-color: #e8ecf2;
    padding: 7px 14px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #2f6fed;
    color: #ffffff;
}
QStatusBar {
    background-color: #ffffff;
    border-top: 1px solid #d7dce5;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #d5dce6;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #2f6fed;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #2f6fed;
    width: 12px;
    height: 12px;
    margin: -3px 0;
    border-radius: 6px;
}
"""


def apply_theme(app: QApplication, theme: str, ui_lang: str) -> None:
    """Apply dark/light/system stylesheet and Bangla-capable font when needed."""
    if theme == "dark":
        app.setStyleSheet(DARK_QSS)
    elif theme == "light":
        app.setStyleSheet(LIGHT_QSS)
    else:
        app.setStyleSheet("")

    if ui_lang == "bn":
        family = "Nirmala UI" if sys.platform.startswith("win") else "Noto Sans Bengali"
        app.setFont(QFont(family, 10))
    else:
        app.setFont(QFont())


class PreventInputScrollFilter(QObject):
    """Event filter preventing unintended value changes when scrolling over input widgets.

    Ignores mouse wheel events on QComboBox (when closed), QAbstractSpinBox,
    and QSlider widgets (and their child components).
    """

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel:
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
        return super().eventFilter(watched, event)
