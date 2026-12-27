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
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..constants import is_dub_sidecar_file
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
        self._current_source_ref: str = ""
        self.list_widget.model().rowsMoved.connect(self._on_rows_moved)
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
        self.list_widget.setUpdatesEnabled(False)
        try:
            for p in paths:
                name = Path(p).name if "://" not in p else p
                item = QListWidgetItem(name)
                item.setData(Qt.ItemDataRole.UserRole, p)
                item.setToolTip(p)
                self.list_widget.addItem(item)
        finally:
            self.list_widget.setUpdatesEnabled(True)
        if play_first and self.list_widget.count() > first_row:
            self.play_row(first_row)

    def set_items(self, paths: list[str]) -> None:
        self.list_widget.setUpdatesEnabled(False)
        try:
            self.clear()
            for p in paths:
                name = Path(p).name if "://" not in p else p
                item = QListWidgetItem(name)
                item.setData(Qt.ItemDataRole.UserRole, p)
                item.setToolTip(p)
                self.list_widget.addItem(item)
        finally:
            self.list_widget.setUpdatesEnabled(True)

    def _on_rows_moved(self, *_args) -> None:
        if not self._current_source_ref:
            return
        for i in range(self.list_widget.count()):
            it = self.list_widget.item(i)
            if it is not None and it.data(Qt.ItemDataRole.UserRole) == self._current_source_ref:
                self._current_row = i
                return

    def clear(self) -> None:
        self.list_widget.clear()
        self._current_row = -1
        self._current_source_ref = ""

    def remove_selected(self) -> None:
        cur_item = self.list_widget.item(self._current_row) if 0 <= self._current_row < self.list_widget.count() else None
        rows_desc = sorted((self.list_widget.row(it) for it in self.list_widget.selectedItems()), reverse=True)
        self.list_widget.setUpdatesEnabled(False)
        try:
            for row in rows_desc:
                if row == self._current_row:
                    cur_item = None
                self.list_widget.takeItem(row)
        finally:
            self.list_widget.setUpdatesEnabled(True)
        self._current_row = self.list_widget.row(cur_item) if cur_item is not None else -1
        if self._current_row < 0:
            self._current_source_ref = ""

    def set_current_source(self, source: str) -> None:
        self._current_source_ref = source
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
            self._current_source_ref = str(src or "")
            self.item_activated.emit(src)

    def _item_source(self, row: int) -> str:
        it = self.list_widget.item(row)
        return str(it.data(Qt.ItemDataRole.UserRole) or "") if it is not None else ""

    def next_source(self, auto_advance: bool = False) -> str | None:
        count = self.list_widget.count()
        if count == 0:
            return None
        if auto_advance and self._repeat == "one" and 0 <= self._current_row < count:
            cur_src = self._item_source(self._current_row)
            if cur_src and not is_dub_sidecar_file(cur_src):
                return cur_src
        if self._shuffle:
            valid = [
                idx for idx in range(count)
                if not is_dub_sidecar_file(self._item_source(idx))
            ]
            if not valid:
                return None
            if len(valid) > 1 and self._current_row in valid:
                candidates = [idx for idx in valid if idx != self._current_row]
                nxt = random.choice(candidates)
            else:
                nxt = random.choice(valid)
            self._current_row = nxt
            self.list_widget.setCurrentRow(nxt)
            return self._item_source(nxt)
        nxt = self._current_row + 1
        steps = 0
        while steps < count:
            if nxt >= count:
                if self._repeat == "all":
                    nxt = 0
                else:
                    return None
            src = self._item_source(nxt)
            if src and not is_dub_sidecar_file(src):
                self._current_row = nxt
                self.list_widget.setCurrentRow(nxt)
                return src
            nxt += 1
            steps += 1
        return None

    def prev_source(self) -> str | None:
        count = self.list_widget.count()
        if count == 0:
            return None
        prv = self._current_row - 1
        steps = 0
        while steps < count:
            if prv < 0:
                if self._repeat == "all":
                    prv = count - 1
                else:
                    prv = 0
                    src0 = self._item_source(0)
                    if src0 and not is_dub_sidecar_file(src0):
                        self._current_row = 0
                        self.list_widget.setCurrentRow(0)
                        return src0
                    break
            src = self._item_source(prv)
            if src and not is_dub_sidecar_file(src):
                self._current_row = prv
                self.list_widget.setCurrentRow(prv)
                return src
            prv -= 1
            steps += 1
        return None

    def set_repeat_mode(self, mode: str) -> None:
        self._repeat = mode if mode in ("off", "one", "all") else "off"
        labels = {"off": "Off", "one": "One", "all": "All"}
        fg = "#e2e8f0" if self._is_dark else "#1e293b"
        muted = "#94a3b8" if self._is_dark else "#64748b"
        if self._repeat == "one":
            self.btn_repeat.setIcon(make_icon("repeat_one", "#fb923c" if self._is_dark else "#ea580c", 16))
        elif self._repeat == "all":
            self.btn_repeat.setIcon(make_icon("repeat", "#fb923c" if self._is_dark else "#ea580c", 16))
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
        save_path = Path(path)
        if save_path.suffix.lower() not in (".m3u", ".m3u8"):
            save_path = save_path.with_suffix(".m3u")
        lines = ["#EXTM3U"]
        for i in range(self.list_widget.count()):
            lines.append(str(self.list_widget.item(i).data(Qt.ItemDataRole.UserRole)))
        try:
            save_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, tr("playlist.title"), f"Could not save playlist:\n{exc}")

    def _load_m3u(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Playlist", "", "Playlists (*.m3u *.m3u8)")
        if not path:
            return
        m3u_path = Path(path)
        try:
            raw_bytes = m3u_path.read_bytes()
            try:
                raw_text = raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                raw_text = raw_bytes.decode("cp1252", errors="replace")
        except OSError as exc:
            QMessageBox.warning(self, tr("playlist.title"), f"Could not read playlist:\n{exc}")
            return
        base_dir = m3u_path.parent
        lines: list[str] = []
        for ln in raw_text.splitlines():
            entry = ln.strip()
            if not entry or entry.startswith("#"):
                continue
            if "://" not in entry:
                p = Path(entry).expanduser()
                if not p.is_absolute():
                    entry = str((base_dir / p).resolve())
            if is_dub_sidecar_file(entry):
                continue
            lines.append(entry)
        if lines:
            self.add_items(lines, play_first=True)
