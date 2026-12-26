"""Video display surface hosting libmpv OpenGL render context (or WID fallback), overlays, and input."""

from __future__ import annotations

import logging
import math
import os
import re
import unicodedata
import weakref
from typing import Callable, TYPE_CHECKING

from PySide6.QtCore import QMetaObject, QSize, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import (
    QDragEnterEvent,
    QDropEvent,
    QGuiApplication,
    QIcon,
    QMouseEvent,
    QOpenGLContext,
    QResizeEvent,
    QTextLayout,
    QTextOption,
    QWheelEvent,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..constants import APP_NAME
from ..paths import get_resources_dir
from .icons import make_pixmap
from .loading_overlay import LoadingOverlay

if TYPE_CHECKING:
    from ..player.mpv_backend import MpvBackend

_CAPTION_SENT_SPLIT_RE = re.compile(r"(?<=[।৷?!؟])(?:\s+|$)|(?<=\.)(?=\s+)")
_CAPTION_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;—–:،])\s+")
_CAPTION_ABBREV_RE = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|st|vs|etc|e\.g|i\.e|u\.s|u\.k))\.$", re.IGNORECASE)


def _split_caption_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    raw_parts = [p.strip() for p in _CAPTION_SENT_SPLIT_RE.split(clean) if p.strip()]
    merged: list[str] = []
    for part in raw_parts:
        if merged and (
            _CAPTION_ABBREV_RE.search(merged[-1])
            or (merged[-1].endswith(".") and part and part[0].islower())
        ):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _pack_words_balanced(words: list[str], fits_fn: Callable[[str], bool]) -> list[str]:
    if not words:
        return []
    greedy: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        if cur and not fits_fn(cand):
            greedy.append(cur)
            if fits_fn(w):
                cur = w
            else:
                # Hard-wrap an unusually long unbroken token along grapheme boundaries (preserving Indic combining marks).
                clusters: list[str] = []
                for ch in w:
                    if clusters and (
                        unicodedata.category(ch).startswith("M")
                        or clusters[-1].endswith("\u09cd")
                    ):
                        clusters[-1] += ch
                    else:
                        clusters.append(ch)
                piece = ""
                for cl in clusters:
                    ch_cand = piece + cl
                    if piece and not fits_fn(ch_cand):
                        greedy.append(piece)
                        piece = cl
                    else:
                        piece = ch_cand
                cur = piece
        else:
            cur = cand
    if cur:
        greedy.append(cur)
    if len(greedy) < 2:
        return greedy
    # Avoid a 1-2 word orphan on the final cue by balancing lengths across the same cue count.
    if len(greedy[-1].split()) <= 2 or len(greedy[-1]) < max(10, int(len(greedy[-2]) * 0.38)):
        n_chunks = len(greedy)
        target = sum(len(w) for w in words) / float(n_chunks)
        balanced: list[str] = []
        idx = 0
        for ci in range(n_chunks):
            rem_chunks = n_chunks - ci
            if rem_chunks == 1:
                tail = " ".join(words[idx:]).strip()
                if tail and fits_fn(tail):
                    balanced.append(tail)
                    idx = len(words)
                else:
                    return greedy
                break
            chunk_words: list[str] = []
            while idx < len(words) - (rem_chunks - 1):
                nxt = words[idx]
                cand = " ".join([*chunk_words, nxt])
                if chunk_words and not fits_fn(cand):
                    break
                cur_len = len(" ".join(chunk_words))
                if chunk_words and cur_len >= target:
                    break
                chunk_words.append(nxt)
                idx += 1
            if not chunk_words:
                return greedy
            balanced.append(" ".join(chunk_words))
        if idx == len(words) and len(balanced) == n_chunks:
            return balanced
    return greedy


def paginate_caption_text(text: str, fits_fn: Callable[[str], bool]) -> list[str]:
    """Split text into natural sentence/clause cues where each cue fits within the line budget."""
    sents = _split_caption_sentences(text)
    if not sents:
        return []
    atomic_units: list[str] = []
    for sent in sents:
        if fits_fn(sent):
            atomic_units.append(sent)
            continue
        clauses = [c.strip() for c in _CAPTION_CLAUSE_SPLIT_RE.split(sent) if c.strip()]
        if len(clauses) >= 2:
            cur_c = ""
            for cl in clauses:
                cand_c = f"{cur_c} {cl}".strip() if cur_c else cl
                if cur_c and not fits_fn(cand_c):
                    atomic_units.append(cur_c)
                    if fits_fn(cl):
                        cur_c = cl
                    else:
                        atomic_units.extend(_pack_words_balanced(cl.split(), fits_fn))
                        cur_c = ""
                elif fits_fn(cand_c):
                    cur_c = cand_c
                else:
                    atomic_units.extend(_pack_words_balanced(cl.split(), fits_fn))
                    cur_c = ""
            if cur_c:
                atomic_units.append(cur_c)
        else:
            atomic_units.extend(_pack_words_balanced(sent.split(), fits_fn))

    # Greedily combine consecutive short cues up to the 1-2 line budget so captions never flicker.
    pages: list[str] = []
    cur = ""
    for unit in atomic_units:
        cand = f"{cur} {unit}".strip() if cur else unit
        if cur and fits_fn(cand):
            cur = cand
        else:
            if cur:
                pages.append(cur)
            cur = unit
    if cur:
        pages.append(cur)
    return pages


def pick_caption_cue(cues: list[str], progress: float | None) -> str:
    """Select the active cue by character-weighted playback progress."""
    if not cues:
        return ""
    if len(cues) == 1 or progress is None:
        return cues[0]
    pf = float(progress)
    p = max(0.0, min(1.0, pf)) if math.isfinite(pf) else 0.0
    if p >= 1.0:
        return cues[-1]
    weights = [max(4, len(c)) for c in cues]
    total = float(sum(weights))
    cum = 0.0
    for cue, w in zip(cues, weights):
        cum += w
        if p < (cum / total):
            return cue
    return cues[-1]

logger = logging.getLogger(__name__)


def _should_use_render_context(prefer_render_context: bool) -> bool:
    if not prefer_render_context:
        return False
    app = QGuiApplication.instance()
    platform = app.platformName() if app is not None else ""
    if platform in ("offscreen", "minimal"):
        return False
    if platform == "xcb" and os.environ.get("QT_XCB_GL_INTEGRATION") == "none":
        return False
    return True


class GLVideoSurface(QOpenGLWidget):
    """OpenGL surface rendering libmpv frames via MpvRenderContext inside Qt's widget tree."""

    render_context_failed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._backend: MpvBackend | None = None
        self._bound_context: QOpenGLContext | None = None
        self._redraw_queued: bool = False
        self.frameSwapped.connect(self._on_frame_swapped)

    def bind_mpv(self, backend: MpvBackend) -> None:
        self._backend = backend
        if self.isValid():
            self.makeCurrent()
            try:
                self._attach_backend_ctx()
            finally:
                self.doneCurrent()
            self.update()

    def _attach_backend_ctx(self) -> None:
        if self._backend is None:
            return
        gl_ctx = QOpenGLContext.currentContext()
        if gl_ctx is None or not gl_ctx.isValid():
            logger.warning("OpenGL context unavailable; falling back to native WID.")
            self.render_context_failed.emit()
            return

        if self._bound_context is not gl_ctx:
            if self._bound_context is not None:
                try:
                    self._bound_context.aboutToBeDestroyed.disconnect(self._on_gl_context_destroyed)
                except Exception:
                    pass
            self._bound_context = gl_ctx
            gl_ctx.aboutToBeDestroyed.connect(
                self._on_gl_context_destroyed, Qt.ConnectionType.DirectConnection
            )

        wl_display = None
        app = QGuiApplication.instance()
        if app is not None and app.platformName().startswith("wayland"):
            ni = app.nativeInterface()
            if ni is not None and hasattr(ni, "display"):
                try:
                    wl_display = int(ni.display())
                except Exception:
                    wl_display = None

        surf_ref = weakref.ref(self)

        def _get_proc(_ctx, name: bytes) -> int:
            addr = gl_ctx.getProcAddress(name)
            return int(addr) if addr else 0

        def _on_mpv_update() -> None:
            surf = surf_ref()
            if surf is None or surf._redraw_queued or surf._backend is None:
                return
            surf._redraw_queued = True
            try:
                QMetaObject.invokeMethod(
                    surf, "_schedule_redraw", Qt.ConnectionType.QueuedConnection
                )
            except RuntimeError:
                surf._redraw_queued = False

        ok = self._backend.attach_render_context(
            get_proc_address=_get_proc,
            update_cb=_on_mpv_update,
            wl_display=wl_display,
        )
        if not ok:
            self.render_context_failed.emit()

    @Slot()
    def _schedule_redraw(self) -> None:
        self._redraw_queued = False
        self.update()

    @Slot()
    def _on_frame_swapped(self) -> None:
        if self._backend is not None:
            self._backend.report_swap()

    def _on_gl_context_destroyed(self) -> None:
        if self._backend is not None:
            try:
                self.makeCurrent()
                self._backend.detach_render_context()
            except Exception:
                self._backend.detach_render_context()
            finally:
                try:
                    self.doneCurrent()
                except Exception:
                    pass
        self._bound_context = None

    def initializeGL(self) -> None:
        self._attach_backend_ctx()

    def paintGL(self) -> None:
        gl_ctx = QOpenGLContext.currentContext()
        if gl_ctx is not None:
            funcs = gl_ctx.functions()
            funcs.glClearColor(0.0, 0.0, 0.0, 1.0)
            funcs.glClear(0x00004000)  # GL_COLOR_BUFFER_BIT
        if self._backend is not None:
            dpr = self.devicePixelRatio()
            self._backend.render_frame(
                width=int(round(self.width() * dpr)),
                height=int(round(self.height() * dpr)),
                fbo=self.defaultFramebufferObject(),
            )

    def shutdown(self) -> None:
        ctx = self._bound_context
        self._bound_context = None
        if ctx is not None:
            try:
                ctx.aboutToBeDestroyed.disconnect(self._on_gl_context_destroyed)
            except Exception:
                pass
        backend = self._backend
        self._backend = None
        self._redraw_queued = False
        if backend is not None and self.isValid():
            try:
                self.makeCurrent()
                backend.detach_render_context()
            except Exception:
                backend.detach_render_context()
            finally:
                try:
                    self.doneCurrent()
                except Exception:
                    pass
        elif backend is not None:
            backend.detach_render_context()


class VideoWidget(QWidget):
    """Hosts video output surface (QOpenGLWidget + MpvRenderContext, or WID fallback) + overlays."""

    clicked = Signal()
    double_clicked = Signal()
    wheel_delta = Signal(int)
    files_dropped = Signal(list)   # list[str] local paths or URLs
    context_menu_requested = Signal(object)  # QPoint global
    mouse_moved = Signal()

    def __init__(self, parent: QWidget | None = None, prefer_render_context: bool = True) -> None:
        super().__init__(parent)
        self._use_render_context = _should_use_render_context(prefer_render_context)
        self._backend: MpvBackend | None = None

        if not self._use_render_context:
            app = QGuiApplication.instance()
            platform = app.platformName() if app is not None else ""
            if platform not in ("offscreen", "minimal"):
                self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
                self.setAttribute(Qt.WidgetAttribute.WA_DontCreateNativeAncestors, True)

        self.setStyleSheet("background-color: #000000;")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setMinimumSize(480, 270)

        if self._use_render_context:
            gl_surf = GLVideoSurface(self)
            gl_surf.render_context_failed.connect(self._fallback_to_native_surface)
            self.video_surface: QWidget = gl_surf
        else:
            self.video_surface = self._create_native_surface()

        # Dub / Whisper cinema subtitle pill: ~71% dark scrim keeps text legible even over solid white video frames.
        self.caption_label = QLabel(self)
        self.caption_label.setTextFormat(Qt.TextFormat.PlainText)
        self.caption_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption_label.setWordWrap(True)
        self.caption_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.caption_label.setStyleSheet(
            "background-color: rgba(8, 10, 14, 180); color: #f8fafc; "
            "border: 1px solid rgba(255, 255, 255, 24); "
            "padding: 8px 12px; border-radius: 8px; font-size: 20px; font-weight: 600;"
        )
        self.caption_label.hide()

        # Toast notification (mouse-transparent so clicking video is never blocked)
        self.toast_label = QLabel(self)
        self.toast_label.setTextFormat(Qt.TextFormat.PlainText)
        self.toast_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.toast_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.toast_label.setStyleSheet(
            "background-color: rgba(24, 28, 38, 225); color: #f8fafc; "
            "border: 1px solid #475569; padding: 6px 14px; border-radius: 6px; font-size: 13px;"
        )
        self.toast_label.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self.toast_label.hide)
        self._last_caption_text: str | None = None
        self._raw_caption_dst: str = ""
        self._raw_caption_src: str = ""
        self._caption_progress: float = 0.0
        self._caption_cache_key: tuple | None = None
        self._caption_dst_cues: list[str] = []
        self._caption_src_cues: list[str] = []
        self._last_osd_key: tuple[str, str | None, str] | None = None

        # Studio-grade center OSD pill with crisp SVG vector icon + clean typography
        self.osd_badge = QFrame(self)
        self.osd_badge.setObjectName("VideoOsdBadge")
        self.osd_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.osd_badge.setStyleSheet(
            "QFrame#VideoOsdBadge { "
            "background-color: rgba(15, 23, 42, 224); "
            "border: 1px solid rgba(255, 255, 255, 0.16); "
            "border-radius: 18px; "
            "}"
        )
        osd_lay = QHBoxLayout(self.osd_badge)
        osd_lay.setContentsMargins(18, 10, 20, 10)
        osd_lay.setSpacing(10)

        self._osd_icon_lbl = QLabel(self.osd_badge)
        self._osd_icon_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._osd_icon_lbl.setStyleSheet("background: transparent; border: none;")
        self._osd_icon_lbl.setFixedSize(22, 22)
        self._osd_icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._osd_icon_lbl.hide()

        self.osd_label = QLabel(self.osd_badge)
        self.osd_label.setTextFormat(Qt.TextFormat.PlainText)
        self.osd_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.osd_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.osd_label.setStyleSheet(
            "background: transparent; border: none; color: #f8fafc; "
            "font-size: 18px; font-weight: 700; letter-spacing: 0.2px;"
        )

        self._osd_sep_lbl = QFrame(self.osd_badge)
        self._osd_sep_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._osd_sep_lbl.setFixedSize(1, 16)
        self._osd_sep_lbl.setStyleSheet("background-color: rgba(255, 255, 255, 0.22); border: none;")
        self._osd_sep_lbl.hide()

        self._osd_detail_lbl = QLabel(self.osd_badge)
        self._osd_detail_lbl.setTextFormat(Qt.TextFormat.PlainText)
        self._osd_detail_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._osd_detail_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._osd_detail_lbl.setStyleSheet(
            "background: transparent; border: none; color: #cbd5e1; "
            "font-size: 15px; font-weight: 600;"
        )
        self._osd_detail_lbl.hide()

        osd_lay.addWidget(self._osd_icon_lbl)
        osd_lay.addWidget(self.osd_label)
        osd_lay.addWidget(self._osd_sep_lbl)
        osd_lay.addWidget(self._osd_detail_lbl)
        self.osd_badge.hide()
        self._osd_timer = QTimer(self)
        self._osd_timer.setSingleShot(True)
        self._osd_timer.timeout.connect(self.osd_badge.hide)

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

    def _create_native_surface(self) -> QWidget:
        surf = QWidget(self)
        app = QGuiApplication.instance()
        platform = app.platformName() if app is not None else ""
        if platform not in ("offscreen", "minimal"):
            surf.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        surf.setStyleSheet("background-color: #000000;")
        surf.setMouseTracking(True)
        surf.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        surf.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        return surf

    @property
    def uses_render_context(self) -> bool:
        return self._use_render_context

    def bind_mpv(self, backend: MpvBackend) -> None:
        self._backend = backend
        if isinstance(self.video_surface, GLVideoSurface):
            self.video_surface.bind_mpv(backend)

    def _fallback_to_native_surface(self) -> None:
        app = QGuiApplication.instance()
        platform = app.platformName() if app is not None else ""
        if platform.startswith("wayland"):
            # Native Wayland has no cross-process WID; keep GL surface.
            return
        if not self._use_render_context:
            return
        self._use_render_context = False
        old_surface = self.video_surface
        if isinstance(old_surface, GLVideoSurface):
            old_surface.shutdown()
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DontCreateNativeAncestors, True)
        new_surface = self._create_native_surface()
        new_surface.setGeometry(self.rect())
        new_surface.show()
        new_surface.lower()
        self.video_surface = new_surface
        old_surface.hide()
        old_surface.deleteLater()
        if self._backend is not None:
            self._backend.fallback_to_wid(int(new_surface.winId()))

    def shutdown(self) -> None:
        if isinstance(self.video_surface, GLVideoSurface):
            self.video_surface.shutdown()

    def set_idle(self, idle: bool) -> None:
        self.idle_widget.setVisible(idle)
        if idle:
            self.idle_widget.raise_()

    def sizeHint(self) -> QSize:
        return QSize(960, 540)

    def get_wid(self) -> int:
        if self._use_render_context:
            return 0
        return int(self.video_surface.winId())

    def show_toast(self, text: str, duration_ms: int = 3000) -> None:
        if not text:
            return
        self.toast_label.setText(text)
        self._position_toast()
        self.toast_label.show()
        self.toast_label.raise_()
        self._toast_timer.start(duration_ms)

    def show_osd(
        self,
        text: str,
        duration_ms: int = 800,
        *,
        icon_name: str | None = None,
        detail: str = "",
        icon_color: str = "#f8fafc",
    ) -> None:
        if not text:
            return
        key = (text, icon_name, detail)
        if key != self._last_osd_key or not self.osd_badge.isVisible():
            self._last_osd_key = key
            if icon_name:
                dpr = max(1.0, float(self.devicePixelRatioF()))
                pm = make_pixmap(icon_name, icon_color, 20, dpr)
                if not pm.isNull():
                    self._osd_icon_lbl.setPixmap(pm)
                    self._osd_icon_lbl.show()
                else:
                    self._osd_icon_lbl.hide()
            else:
                self._osd_icon_lbl.hide()
            self.osd_label.setText(text)
            if detail:
                self._osd_detail_lbl.setText(detail)
                self._osd_sep_lbl.show()
                self._osd_detail_lbl.show()
            else:
                self._osd_sep_lbl.hide()
                self._osd_detail_lbl.hide()
            self._position_osd()
            self.osd_badge.show()
            self.osd_badge.raise_()
        self._osd_timer.start(duration_ms)

    def _caption_layout_width(self) -> int:
        cap_w = min(self.width(), max(280, int(self.width() * 0.85)))
        return max(80, cap_w - 30)

    def _text_fits_lines(self, text: str, max_width: int, max_lines: int) -> bool:
        font = self.caption_label.font()
        opt = QTextOption(Qt.AlignmentFlag.AlignCenter)
        opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        layout = QTextLayout(text, font)
        layout.setTextOption(opt)
        layout.beginLayout()
        count = 0
        while True:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(float(max_width))
            count += 1
            if count > max_lines:
                break
        layout.endLayout()
        return count <= max_lines

    def _render_caption_cue(self) -> None:
        raw_dst = self._raw_caption_dst
        raw_src = self._raw_caption_src
        if not raw_dst and not raw_src:
            if self.caption_label.isVisible():
                self.caption_label.hide()
            self._last_caption_text = ""
            return
        self.caption_label.ensurePolished()
        font = self.caption_label.font()
        layout_w = self._caption_layout_width()
        cache_key = (
            raw_dst,
            raw_src,
            layout_w,
            round(float(self.devicePixelRatioF()), 2),
            font.family(),
            font.pointSize(),
            font.pixelSize(),
            int(font.weight()),
            font.italic(),
            font.styleName(),
        )
        if cache_key != self._caption_cache_key:
            self._caption_cache_key = cache_key
            dual = bool(raw_dst and raw_src)
            dst_max_lines = 1 if dual else 2
            src_max_lines = 1
            self._caption_dst_cues = (
                paginate_caption_text(
                    raw_dst,
                    lambda t, mw=layout_w, ml=dst_max_lines: self._text_fits_lines(t, mw, ml),
                )
                if raw_dst
                else []
            )
            self._caption_src_cues = (
                paginate_caption_text(
                    raw_src,
                    lambda t, mw=layout_w, ml=src_max_lines: self._text_fits_lines(t, mw, ml),
                )
                if raw_src
                else []
            )
        dst_cue = pick_caption_cue(self._caption_dst_cues, self._caption_progress)
        src_cue = pick_caption_cue(self._caption_src_cues, self._caption_progress)
        joined = "\n".join(p for p in (dst_cue, src_cue) if p)
        if joined == self._last_caption_text and self.caption_label.isVisible():
            return
        self._last_caption_text = joined
        self.caption_label.setText(joined)
        self._position_caption()
        self.caption_label.show()
        self.caption_label.raise_()

    def set_caption(self, dst_text: str, src_text: str = "", *, progress: float | None = None) -> None:
        raw_dst = (dst_text or "").strip()
        raw_src = (src_text or "").strip()
        text_changed = (raw_dst != self._raw_caption_dst) or (raw_src != self._raw_caption_src)
        self._raw_caption_dst = raw_dst
        self._raw_caption_src = raw_src
        if progress is not None:
            pf = float(progress)
            self._caption_progress = max(0.0, min(1.0, pf)) if math.isfinite(pf) else 0.0
        elif text_changed:
            self._caption_progress = 0.0
        self._render_caption_cue()

    def set_caption_progress(self, progress: float) -> None:
        if not self._raw_caption_dst and not self._raw_caption_src:
            return
        pf = float(progress)
        if not math.isfinite(pf):
            return
        self._caption_progress = max(0.0, min(1.0, pf))
        self._render_caption_cue()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.video_surface.setGeometry(self.rect())
        self._position_overlays()

    def _position_caption(self) -> None:
        w, h = self.width(), self.height()
        if self.caption_label.text():
            cap_w = min(w, max(280, int(w * 0.85)))
            fm = self.caption_label.fontMetrics()
            rect = fm.boundingRect(
                0, 0, max(80, cap_w - 28), 1000,
                Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter,
                self.caption_label.text(),
            )
            target_w = max(min(120, cap_w), min(cap_w, rect.width() + 30))
            target_h = max(36, rect.height() + 18)
            self.caption_label.setFixedSize(target_w, target_h)
            bottom_margin = 72 if self.loading_overlay.isVisible() else 22
            self.caption_label.move((w - target_w) // 2, max(10, h - target_h - bottom_margin))

    def _position_toast(self) -> None:
        if self.toast_label.text():
            self.toast_label.adjustSize()
            tw = self.toast_label.width()
            self.toast_label.move((self.width() - tw) // 2, 16)

    def _position_osd(self) -> None:
        if self.osd_label.text():
            self.osd_badge.adjustSize()
            ow = self.osd_badge.width()
            oh = self.osd_badge.height()
            self.osd_badge.move((self.width() - ow) // 2, (self.height() - oh) // 2)

    def _position_overlays(self) -> None:
        w, h = self.width(), self.height()
        self.idle_widget.setGeometry(0, 0, w, h)
        # Loading overlay near bottom edge
        ov_w = min(w, min(560, max(280, w - 40)))
        ov_h = 46
        self.loading_overlay.setGeometry((w - ov_w) // 2, max(10, h - ov_h - 14), ov_w, ov_h)
        self.loading_overlay.raise_()
        if self._raw_caption_dst or self._raw_caption_src:
            self._render_caption_cue()
        self._position_caption()
        if self.caption_label.isVisible():
            self.caption_label.raise_()
        self._position_toast()
        self._position_osd()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        if event.button() == Qt.MouseButton.RightButton:
            self.context_menu_requested.emit(event.globalPosition().toPoint())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
            event.accept()
            return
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
                val = (u.toLocalFile() if u.isLocalFile() else u.toString()).strip()
                if val:
                    items.append(val)
        elif event.mimeData().hasText():
            for line in event.mimeData().text().splitlines():
                txt = line.strip()
                if not txt:
                    continue
                if txt.lower().startswith("file://"):
                    u = QUrl(txt)
                    txt = (u.toLocalFile() if u.isLocalFile() else txt).strip()
                if txt:
                    items.append(txt)
        if items:
            self.files_dropped.emit(items)
            event.acceptProposedAction()
