"""Right-side playlist dock panel with drag-reorder, shuffle/repeat, and .m3u save/load."""

from __future__ import annotations

import random
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..i18n import tr
from .icons import make_icon
from .theme import is_dark_theme


class PlaylistPanel(QWidget):
    """Playlist manager panel."""

    item_activated = Signal(str)  # path or URL
    repeat_changed = Signal(str)  # off | one | all
    shuffle_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(240)
        self.setMaximumWidth(380)
        self._repeat = "off"
        self._shuffle = False
        self._current_row = -1
        self._is_dark = is_dark_theme()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(6)
        title_lbl = QLabel(f"<b>{tr('playlist.title')}</b>")
        title_lbl.setStyleSheet("font-size: 13.5px;")
        header.addWidget(title_lbl)
        header.addStretch(1)
        self.btn_shuffle = QPushButton()
        self.btn_shuffle.setObjectName("UtilToggleBtn")
        self.btn_shuffle.setFixedSize(32, 30)
        self.btn_shuffle.setIconSize(QSize(16, 16))
        self.btn_shuffle.setCheckable(True)
        self.btn_shuffle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_shuffle.setToolTip(tr("menu.shuffle"))
        self.btn_shuffle.toggled.connect(self._on_shuffle_toggled)

        self.btn_repeat = QPushButton("Off")
        self.btn_repeat.setFixedHeight(30)
        self.btn_repeat.setIconSize(QSize(16, 16))
        self.btn_repeat.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_repeat.setToolTip(tr("menu.repeat"))
        self.btn_repeat.clicked.connect(self._cycle_repeat)

        header.addWidget(self.btn_shuffle)
        header.addWidget(self.btn_repeat)
        layout.addLayout(header)

        self.list_widget = QListWidget()
        self.list_widget.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_widget.itemDoubleClicked.connect(self._on_double_click)
        layout.addWidget(self.list_widget, 1)

        btns = QHBoxLayout()
        self.btn_remove = QPushButton(tr("playlist.remove"))
        self.btn_clear = QPushButton(tr("playlist.clear"))
        self.btn_save = QPushButton(tr("playlist.save_m3u"))
        self.btn_load = QPushButton(tr("playlist.load_m3u"))

        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_clear.clicked.connect(self.clear)
        self.btn_save.clicked.connect(self._save_m3u)
        self.btn_load.clicked.connect(self._load_m3u)

        for b in (self.btn_remove, self.btn_clear, self.btn_save, self.btn_load):
            b.setFixedHeight(30)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            btns.addWidget(b)
        layout.addLayout(btns)
        self.refresh_theme(self._is_dark)

    def refresh_theme(self, is_dark: bool) -> None:
        self._is_dark = bool(is_dark)
        fg = "#e2e8f0" if self._is_dark else "#1e293b"
        dis = "#64748b" if self._is_dark else "#94a3b8"
        self.btn_shuffle.setIcon(make_icon("shuffle", fg, 16, dis))
        self.set_repeat_mode(self._repeat)

    def add_items(self, paths: list[str], play_first: bool = False) -> None:
        first_row = self.list_widget.count()
        for p in paths:
            name = Path(p).name if "://" not in p else p
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, p)
            item.setToolTip(p)
            self.list_widget.addItem(item)
        if play_first and self.list_widget.count() > first_row:
            self.play_row(first_row)

    def set_items(self, paths: list[str]) -> None:
        self.clear()
        self.add_items(paths, play_first=False)

    def clear(self) -> None:
        self.list_widget.clear()
        self._current_row = -1

    def remove_selected(self) -> None:
        for item in self.list_widget.selectedItems():
            row = self.list_widget.row(item)
            self.list_widget.takeItem(row)
            if row == self._current_row:
                self._current_row = -1
            elif row < self._current_row:
                self._current_row -= 1

    def set_current_source(self, source: str) -> None:
        for i in range(self.list_widget.count()):
            it = self.list_widget.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == source:
                self._current_row = i
                self.list_widget.setCurrentRow(i)
                return

    def play_row(self, row: int) -> None:
        if 0 <= row < self.list_widget.count():
            self._current_row = row
            self.list_widget.setCurrentRow(row)
            src = self.list_widget.item(row).data(Qt.ItemDataRole.UserRole)
            self.item_activated.emit(src)

    def next_source(self, auto_advance: bool = False) -> str | None:
        count = self.list_widget.count()
        if count == 0:
            return None
        if auto_advance and self._repeat == "one" and 0 <= self._current_row < count:
            return self.list_widget.item(self._current_row).data(Qt.ItemDataRole.UserRole)
        if self._shuffle:
            nxt = random.randrange(count)
            self._current_row = nxt
            self.list_widget.setCurrentRow(nxt)
            return self.list_widget.item(nxt).data(Qt.ItemDataRole.UserRole)
        nxt = self._current_row + 1
        if nxt >= count:
            if self._repeat == "all":
                nxt = 0
            else:
                return None
        self._current_row = nxt
        self.list_widget.setCurrentRow(nxt)
        return self.list_widget.item(nxt).data(Qt.ItemDataRole.UserRole)

    def prev_source(self) -> str | None:
        count = self.list_widget.count()
        if count == 0:
            return None
        prv = self._current_row - 1
        if prv < 0:
            prv = count - 1 if self._repeat == "all" else 0
        self._current_row = prv
        self.list_widget.setCurrentRow(prv)
        return self.list_widget.item(prv).data(Qt.ItemDataRole.UserRole)

    def set_repeat_mode(self, mode: str) -> None:
        self._repeat = mode if mode in ("off", "one", "all") else "off"
        labels = {"off": "Off", "one": "One", "all": "All"}
        fg = "#e2e8f0" if self._is_dark else "#1e293b"
        muted = "#94a3b8" if self._is_dark else "#64748b"
        if self._repeat == "one":
            self.btn_repeat.setIcon(make_icon("repeat_one", "#60a5fa" if self._is_dark else "#2563eb", 16))
        elif self._repeat == "all":
            self.btn_repeat.setIcon(make_icon("repeat", "#60a5fa" if self._is_dark else "#2563eb", 16))
        else:
            self.btn_repeat.setIcon(make_icon("repeat", muted, 16, fg))
        self.btn_repeat.setText(labels[self._repeat])

    def set_shuffle_mode(self, enabled: bool) -> None:
        self._shuffle = bool(enabled)
        self.btn_shuffle.blockSignals(True)
        self.btn_shuffle.setChecked(self._shuffle)
        self.btn_shuffle.blockSignals(False)

    def _on_double_click(self, item: QListWidgetItem) -> None:
        self.play_row(self.list_widget.row(item))

    def _on_shuffle_toggled(self, checked: bool) -> None:
        self._shuffle = checked
        self.shuffle_changed.emit(checked)

    def _cycle_repeat(self) -> None:
        order = ("off", "one", "all")
        nxt = order[(order.index(self._repeat) + 1) % len(order)]
        self.set_repeat_mode(nxt)
        self.repeat_changed.emit(nxt)

    def _save_m3u(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Playlist", "", "M3U Playlist (*.m3u)")
        if not path:
            return
        lines = ["#EXTM3U"]
        for i in range(self.list_widget.count()):
            lines.append(str(self.list_widget.item(i).data(Qt.ItemDataRole.UserRole)))
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _load_m3u(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Playlist", "", "Playlists (*.m3u *.m3u8)")
        if not path:
            return
        lines = [
            ln.strip()
            for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if lines:
            self.add_items(lines, play_first=True)
