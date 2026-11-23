"""Video display surface hosting mpv wid, mouse/wheel/drop interactions, captions, toast, and loading overlay."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QIcon, QMouseEvent, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import QLabel, QMenu, QVBoxLayout, QWidget

from ..constants import APP_NAME
from ..paths import get_resources_dir
from .loading_overlay import LoadingOverlay


class VideoWidget(QWidget):
    """Embeds libmpv via native window ID and provides overlays + mouse/drop handling."""

    clicked = Signal()
    double_clicked = Signal()
    wheel_delta = Signal(int)
    files_dropped = Signal(list)   # list[str] local paths or URLs
    context_menu_requested = Signal(object)  # QPoint global
    mouse_moved = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DontCreateNativeAncestors, True)
        self.setStyleSheet("background-color: #000000;")
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setMinimumSize(480, 270)

        # Native surface child for mpv so Qt overlays can float cleanly above it
        self.video_surface = QWidget(self)
        self.video_surface.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.video_surface.setStyleSheet("background-color: #000000;")
        self.video_surface.setMouseTracking(True)
        self.video_surface.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        # Dub caption label (85% wide dynamic cinema subtitle, 70% transparent background, minimal padding)
        self.caption_label = QLabel(self)
        self.caption_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption_label.setWordWrap(True)
        self.caption_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.caption_label.setStyleSheet(
            "background-color: rgba(0, 0, 0, 77); color: #ffffff; "
            "padding: 4px 10px; border-radius: 5px; font-size: 20px; font-weight: 600;"
        )
        self.caption_label.hide()

        # Toast notification
        self.toast_label = QLabel(self)
        self.toast_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.toast_label.setStyleSheet(
            "background-color: rgba(24, 28, 38, 225); color: #f8fafc; "
            "border: 1px solid #475569; padding: 6px 14px; border-radius: 6px; font-size: 13px;"
        )
        self.toast_label.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self.toast_label.hide)

        # Minimal center OSD badge (for fullscreen volume / seek / speed / replay)
        self.osd_label = QLabel(self)
        self.osd_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.osd_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.osd_label.setStyleSheet(
            "background-color: rgba(15, 23, 42, 0.85); color: #ffffff; "
            "padding: 10px 24px; border-radius: 12px; font-size: 20px; font-weight: 700; "
            "border: 1px solid rgba(255, 255, 255, 0.18);"
        )
        self.osd_label.hide()
        self._osd_timer = QTimer(self)
        self._osd_timer.setSingleShot(True)
        self._osd_timer.timeout.connect(self.osd_label.hide)

        # Loading overlay bar (over bottom/control edge, not full-screen)
        self.loading_overlay = LoadingOverlay(self)

        # Idle center logo overlay (shown when no video is loaded)
        self.idle_widget = QWidget(self)
        self.idle_widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.idle_widget.setStyleSheet("background: transparent;")
        idle_layout = QVBoxLayout(self.idle_widget)
        idle_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        idle_layout.setSpacing(10)

        self._idle_icon_lbl = QLabel(self.idle_widget)
        self._idle_icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_path = get_resources_dir() / "icons" / "kovence-player.svg"
        if icon_path.exists():
            pm = QIcon(str(icon_path)).pixmap(112, 112)
            self._idle_icon_lbl.setPixmap(pm)

        self._idle_title_lbl = QLabel(APP_NAME, self.idle_widget)
        self._idle_title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._idle_title_lbl.setStyleSheet("color: #f8fafc; font-size: 22px; font-weight: 700;")

        self._idle_hint_lbl = QLabel("Drop a video here or press Ctrl+O to play", self.idle_widget)
        self._idle_hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._idle_hint_lbl.setStyleSheet("color: #94a3b8; font-size: 13px;")

        idle_layout.addWidget(self._idle_icon_lbl)
        idle_layout.addWidget(self._idle_title_lbl)
        idle_layout.addWidget(self._idle_hint_lbl)
        self.idle_widget.show()
        self.idle_widget.raise_()

    def set_idle(self, idle: bool) -> None:
        self.idle_widget.setVisible(idle)
        if idle:
            self.idle_widget.raise_()

    def sizeHint(self) -> QSize:
        return QSize(960, 540)

    def get_wid(self) -> int:
        return int(self.video_surface.winId())

    def show_toast(self, text: str, duration_ms: int = 3000) -> None:
        if not text:
            return
        self.toast_label.setText(text)
        self.toast_label.adjustSize()
        self._position_overlays()
        self.toast_label.show()
        self.toast_label.raise_()
        self._toast_timer.start(duration_ms)

    def show_osd(self, text: str, duration_ms: int = 800) -> None:
        if not text:
            return
        self.osd_label.setText(text)
        self.osd_label.adjustSize()
        self._position_overlays()
        self.osd_label.show()
        self.osd_label.raise_()
        self._osd_timer.start(duration_ms)

    def set_caption(self, dst_text: str, src_text: str = "") -> None:
        parts = [p for p in (dst_text.strip(), src_text.strip()) if p]
        if not parts:
            self.caption_label.hide()
            return
        self.caption_label.setText("\n".join(parts))
        self._position_overlays()
        self.caption_label.show()
        self.caption_label.raise_()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.video_surface.setGeometry(self.rect())
        self._position_overlays()

    def _position_overlays(self) -> None:
        w, h = self.width(), self.height()
        self.idle_widget.setGeometry(0, 0, w, h)
        # Loading overlay near bottom edge
        ov_w = min(560, max(280, w - 40))
        ov_h = 46
        self.loading_overlay.setGeometry((w - ov_w) // 2, max(10, h - ov_h - 14), ov_w, ov_h)
        self.loading_overlay.raise_()

        # Caption above bottom (up to 85% of video width, minimal tight padding)
        if self.caption_label.text():
            cap_w = max(280, int(w * 0.85))
            fm = self.caption_label.fontMetrics()
            rect = fm.boundingRect(
                0, 0, cap_w - 22, 1000,
                Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter,
                self.caption_label.text(),
            )
            target_w = max(120, min(cap_w, rect.width() + 24))
            target_h = max(28, rect.height() + 10)
            self.caption_label.setFixedSize(target_w, target_h)
            bottom_margin = 72 if self.loading_overlay.isVisible() else 22
            self.caption_label.move((w - target_w) // 2, max(10, h - target_h - bottom_margin))

        # Toast at top-center
        if self.toast_label.text():
            self.toast_label.adjustSize()
            tw = self.toast_label.width()
            self.toast_label.move((w - tw) // 2, 16)

        # Center minimal OSD badge
        if self.osd_label.text():
            self.osd_label.adjustSize()
            ow = self.osd_label.width()
            oh = self.osd_label.height()
            self.osd_label.move((w - ow) // 2, (h - oh) // 2)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.context_menu_requested.emit(event.globalPosition().toPoint())
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self.mouse_moved.emit()
        super().mouseMoveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self.wheel_delta.emit(1 if delta > 0 else -1)
        event.accept()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() or event.mimeData().hasText():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        items: list[str] = []
        if event.mimeData().hasUrls():
            for u in event.mimeData().urls():
                items.append(u.toLocalFile() if u.isLocalFile() else u.toString())
        elif event.mimeData().hasText():
            txt = event.mimeData().text().strip()
            if txt:
                items.append(txt)
        if items:
            self.files_dropped.emit(items)
            event.acceptProposedAction()
