"""Interactive secondary Overlay / Layer 2 track widget synced 1:1 with the main waveform."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPen,
    QWheelEvent,
)
from PyQt6.QtWidgets import QMenu, QWidget

from ..models import OverlayClip, SUPPORTED_AUDIO_EXTENSIONS, format_time

INTERNAL_AUDIO_MIME = "application/x-blmt-audio-path"
INTERNAL_AUDIO_DUR_MIME = "application/x-blmt-audio-dur"


class OverlayTrackWidget(QWidget):
    """Secondary audio layer canvas aligned to the main waveform's timeline."""

    seek_requested = pyqtSignal(float)
    zoom_requested = pyqtSignal(float, float)  # factor, anchor_sec
    pan_requested = pyqtSignal(float)  # delta_sec
    clip_selected = pyqtSignal(object)  # clip_id: str | None
    clip_drag_started = pyqtSignal(str)  # undo label
    clip_moved = pyqtSignal(str, float)  # clip_id, offset_sec (live during drag)
    clip_move_finished = pyqtSignal(str, float)  # clip_id, offset_sec (on mouse release)
    clip_delete_requested = pyqtSignal(str)
    clip_duplicate_requested = pyqtSignal(str)
    clip_mute_toggle_requested = pyqtSignal(str)
    paste_at_requested = pyqtSignal(float)  # timestamp_sec
    add_file_at_requested = pyqtSignal(float)  # timestamp_sec
    files_dropped_at = pyqtSignal(list, float)  # paths, timestamp_sec

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setMinimumHeight(88)
        self.setMaximumHeight(130)

        self._duration_sec: float = 0.0  # total visual timeline end (including slack)
        self._audio_end_sec: float = 0.0  # actual Track 1 audio duration
        self._view_start: float = 0.0
        self._view_end: float = 1.0
        self._playhead_sec: float = 0.0
        self._layer_muted: bool = False

        self._clips: list[OverlayClip] = []
        self._selected_clip_id: Optional[str] = None
        self._drop_preview: Optional[tuple[float, float]] = None  # (start_sec, duration_sec)

        self._dragging_clip_id: Optional[str] = None
        self._drag_anchor_sec: float = 0.0
        self._drag_orig_offset: float = 0.0
        self._panning: bool = False
        self._pan_last_x: float = 0.0

    # ------------------------------------------------------------------
    # State setters (synced from MainWindow / WaveformEditorWidget)
    # ------------------------------------------------------------------
    def set_view_range(
        self,
        view_start: float,
        view_end: float,
        duration: float,
        audio_end_sec: Optional[float] = None,
    ) -> None:
        self._view_start = view_start
        self._view_end = max(view_start + 0.05, view_end)
        self._duration_sec = max(0.0, duration)
        if audio_end_sec is not None:
            self._audio_end_sec = max(0.0, audio_end_sec)
        self.update()

    def set_playhead(self, seconds: float) -> None:
        clamped = max(0.0, seconds)
        if abs(clamped - self._playhead_sec) < 1e-4:
            return
        self._playhead_sec = clamped
        self.update()

    def set_clips(
        self, clips: list[OverlayClip], selected_clip_id: Optional[str] = None
    ) -> None:
        self._clips = list(clips)
        if selected_clip_id is not None:
            self._selected_clip_id = selected_clip_id
        elif self._selected_clip_id and not any(
            c.id == self._selected_clip_id for c in self._clips
        ):
            self._selected_clip_id = None
        self.update()

    def set_selected_clip(self, clip_id: Optional[str]) -> None:
        self._selected_clip_id = clip_id
        self.update()

    def set_layer_muted(self, muted: bool) -> None:
        self._layer_muted = bool(muted)
        self.update()

    def set_external_drop_preview(self, preview: Optional[tuple[float, float]]) -> None:
        """Show/hide a live violet drop ghost (start_sec, duration_sec) while dragging onto Layer 2."""
        if preview == self._drop_preview:
            return
        self._drop_preview = preview
        self.update()

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------
    def _sec_to_x(self, sec: float) -> float:
        span = max(1e-6, self._view_end - self._view_start)
        return ((sec - self._view_start) / span) * max(1, self.width())

    def _x_to_sec(self, x: float) -> float:
        span = max(1e-6, self._view_end - self._view_start)
        sec = self._view_start + (x / max(1, self.width())) * span
        return max(0.0, min(self._duration_sec, sec)) if self._duration_sec > 0 else max(0.0, sec)

    def _hit_test_clip(self, x: float) -> Optional[OverlayClip]:
        # Selected clip gets top hit priority when clips overlap
        ordered = sorted(
            self._clips,
            key=lambda c: c.id == self._selected_clip_id,
            reverse=True,
        )
        for clip in ordered:
            x1 = self._sec_to_x(clip.offset_sec)
            x2 = self._sec_to_x(clip.end_sec)
            if x1 <= x <= max(x1 + 8.0, x2):
                return clip
        return None

    # ------------------------------------------------------------------
    # Drag & Drop Audio Files (from OS or Left Track List) onto Layer 2
    # ------------------------------------------------------------------
    def _extract_dropped_paths(self, mime) -> tuple[list[str], float]:
        preview_dur = 0.0
        if mime.hasFormat(INTERNAL_AUDIO_DUR_MIME):
            try:
                preview_dur = max(0.0, float(bytes(mime.data(INTERNAL_AUDIO_DUR_MIME)).decode("utf-8")))
            except (ValueError, UnicodeDecodeError):
                preview_dur = 0.0
        if mime.hasFormat(INTERNAL_AUDIO_MIME):
            raw = bytes(mime.data(INTERNAL_AUDIO_MIME)).decode("utf-8", errors="ignore").strip()
            paths = [p for p in raw.splitlines() if p and Path(p).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS]
            if paths:
                return paths, preview_dur
        if mime.hasUrls():
            paths = [
                url.toLocalFile()
                for url in mime.urls()
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
            ]
            if paths:
                return paths, preview_dur
        return [], 0.0

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if self._duration_sec > 0:
            paths, preview_dur = self._extract_dropped_paths(event.mimeData())
            if paths:
                drop_sec = self._x_to_sec(event.position().x())
                self._drop_preview = (drop_sec, preview_dur)
                self.update()
                event.acceptProposedAction()
                return
        event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:  # noqa: N802
        if self._duration_sec > 0:
            paths, preview_dur = self._extract_dropped_paths(event.mimeData())
            if paths:
                drop_sec = self._x_to_sec(event.position().x())
                self._drop_preview = (drop_sec, preview_dur)
                self.update()
                event.acceptProposedAction()
                return
        event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:  # noqa: N802
        if self._drop_preview is not None:
            self._drop_preview = None
            self.update()
        event.accept()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        self._drop_preview = None
        self.update()
        if self._duration_sec <= 0:
            event.ignore()
            return
        paths, _ = self._extract_dropped_paths(event.mimeData())
        if paths:
            drop_sec = self._x_to_sec(event.position().x())
            self.files_dropped_at.emit(paths, drop_sec)
            event.acceptProposedAction()
        else:
            event.ignore()

    # ------------------------------------------------------------------
    # Mouse & Wheel Events
    # ------------------------------------------------------------------
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._duration_sec <= 0:
            return
        delta_y = event.angleDelta().y()
        if delta_y == 0:
            return
        steps = delta_y / 120.0
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            span = self._view_end - self._view_start
            self.pan_requested.emit(-steps * span * 0.14)
        else:
            factor = 0.78 ** steps
            anchor = self._x_to_sec(event.position().x())
            self.zoom_requested.emit(factor, anchor)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._duration_sec <= 0:
            return
        x = event.position().x()
        sec = self._x_to_sec(x)

        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_last_x = x
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            return

        if event.button() == Qt.MouseButton.RightButton:
            self._open_context_menu(event)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        hit = self._hit_test_clip(x)
        if hit is not None:
            self._selected_clip_id = hit.id
            self.clip_selected.emit(hit.id)
            self.clip_drag_started.emit(f"Move Layer 2 '{hit.name}'")
            self._dragging_clip_id = hit.id
            self._drag_anchor_sec = sec
            self._drag_orig_offset = hit.offset_sec
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            self.update()
            return

        # Clicking empty layer track unselects clip & seeks playhead
        if self._selected_clip_id is not None:
            self._selected_clip_id = None
            self.clip_selected.emit(None)
        self._playhead_sec = sec
        self.seek_requested.emit(sec)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._duration_sec <= 0:
            return
        x = event.position().x()
        sec = self._x_to_sec(x)

        if self._panning:
            dx = x - self._pan_last_x
            self._pan_last_x = x
            span = self._view_end - self._view_start
            self.pan_requested.emit(-(dx / max(1, self.width())) * span)
            return

        if self._dragging_clip_id is not None:
            clip = next((c for c in self._clips if c.id == self._dragging_clip_id), None)
            if clip is not None:
                delta = sec - self._drag_anchor_sec
                max_off = max(0.0, self._duration_sec - 0.1)
                new_off = max(0.0, min(max_off, self._drag_orig_offset + delta))
                clip.offset_sec = new_off
                self.clip_moved.emit(clip.id, new_off)
                self.update()
            return

        hit = self._hit_test_clip(x)
        if hit is not None:
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._panning:
            self._panning = False
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
            return

        if self._dragging_clip_id is not None:
            cid = self._dragging_clip_id
            self._dragging_clip_id = None
            clip = next((c for c in self._clips if c.id == cid), None)
            if clip is not None:
                self.clip_move_finished.emit(cid, clip.offset_sec)
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
            self.update()

    def cancel_active_drag(self) -> tuple[bool, bool, str]:
        """Cancel an in-progress Layer 2 clip drag (Escape key)."""
        if self._dragging_clip_id is None:
            return False, False, ""
        cid = self._dragging_clip_id
        self._dragging_clip_id = None
        clip = next((c for c in self._clips if c.id == cid), None)
        desc = "Move Layer 2 Clip"
        if clip is not None:
            clip.offset_sec = self._drag_orig_offset
            desc = f"Move Layer 2 '{clip.name}'"
            self.clip_moved.emit(clip.id, clip.offset_sec)
        self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        self.update()
        return True, True, desc

    def _open_context_menu(self, event: QMouseEvent) -> None:
        x = event.position().x()
        sec = self._x_to_sec(x)
        hit = self._hit_test_clip(x)

        menu = QMenu(self)
        if hit is not None:
            self._selected_clip_id = hit.id
            self.clip_selected.emit(hit.id)
            self.update()

            dup_act = menu.addAction("Duplicate Overlay Clip")
            dup_act.triggered.connect(lambda: self.clip_duplicate_requested.emit(hit.id))

            mute_act = menu.addAction("Unmute Clip" if hit.muted else "Mute Clip")
            mute_act.triggered.connect(lambda: self.clip_mute_toggle_requested.emit(hit.id))

            to_ph = menu.addAction(f"Move Start to Playhead ({format_time(self._playhead_sec, False)})")
            to_ph.triggered.connect(
                lambda: self._move_clip_direct(hit.id, self._playhead_sec)
            )

            to_zero = menu.addAction("Reset Start to 00:00")
            to_zero.triggered.connect(lambda: self._move_clip_direct(hit.id, 0.0))

            menu.addSeparator()
            del_act = menu.addAction("Delete Overlay Clip")
            del_act.triggered.connect(lambda: self.clip_delete_requested.emit(hit.id))
        else:
            paste_act = menu.addAction(f"Paste Copied Audio at {format_time(sec, False)}")
            paste_act.triggered.connect(lambda: self.paste_at_requested.emit(sec))
            add_act = menu.addAction(f"Add Audio File at {format_time(sec, False)}...")
            add_act.triggered.connect(lambda: self.add_file_at_requested.emit(sec))

        menu.exec(event.globalPosition().toPoint())

    def _move_clip_direct(self, clip_id: str, new_offset: float) -> None:
        clip = next((c for c in self._clips if c.id == clip_id), None)
        if clip is None:
            return
        self.clip_drag_started.emit(f"Move Layer 2 '{clip.name}'")
        clip.offset_sec = max(0.0, new_offset)
        self.clip_move_finished.emit(clip_id, clip.offset_sec)
        self.update()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        w = self.width()
        h = self.height()

        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0.0, QColor("#0d0b18"))
        bg.setColorAt(1.0, QColor("#090812"))
        painter.fillRect(0, 0, w, h, bg)

        # Center guide line
        painter.setPen(QPen(QColor(88, 28, 135, 70), 1, Qt.PenStyle.DashLine))
        painter.drawLine(0, int(h * 0.55), w, int(h * 0.55))

        # Subtle shaded slack area past Track 1 end, synced with waveform above
        if self._audio_end_sec > 0 and self._duration_sec > self._audio_end_sec:
            x_end = self._sec_to_x(self._audio_end_sec)
            if x_end < w:
                sx = max(0.0, x_end)
                painter.fillRect(QRectF(sx, 0, w - sx, h), QColor(5, 8, 15, 95))
                if 0.0 <= x_end <= w:
                    painter.setPen(QPen(QColor("#475569"), 1.2, Qt.PenStyle.DashLine))
                    painter.drawLine(QPointF(x_end, 0), QPointF(x_end, h))

        if self._duration_sec <= 0:
            painter.setPen(QColor("#475569"))
            painter.setFont(QFont("Inter", 9))
            painter.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignmentFlag.AlignCenter,
                "Layer 2 (Overlay Track) — Load a main track above to start layering clips",
            )
            painter.setPen(QPen(QColor("#1e293b"), 1))
            painter.drawRect(0, 0, w - 1, h - 1)
            return

        if not self._clips and self._drop_preview is None:
            painter.setPen(QColor("#7e5ea8"))
            painter.setFont(QFont("Inter", 9))
            painter.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignmentFlag.AlignCenter,
                "Layer 2 (Overlay) — Drag an edit slice down here, drag a track from Audio Files, or drop MP3/WAV/FLAC here",
            )
        elif self._clips:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for clip in self._clips:
                self._paint_clip(painter, clip, w, h)

        # Live glowing drop preview when dragging an editable slice or a track onto Layer 2
        if self._drop_preview is not None:
            drop_sec, drop_dur = self._drop_preview
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.fillRect(0, 0, w, h, QColor(192, 132, 252, 26))
            gx1 = max(0.0, min(float(w), self._sec_to_x(drop_sec)))
            if drop_dur > 0.05:
                gx2 = max(gx1 + 6.0, min(float(w), self._sec_to_x(drop_sec + drop_dur)))
                ghost_rect = QRectF(gx1, 5.0, gx2 - gx1, h - 10.0)
                painter.fillRect(ghost_rect, QColor(192, 132, 252, 72))
                pen = QPen(QColor("#e879f9"), 2.0, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(ghost_rect)
            else:
                painter.setPen(QPen(QColor("#e879f9"), 2.4))
                painter.drawLine(QPointF(gx1, 2.0), QPointF(gx1, h - 2.0))

            badge_txt = f"⬇ DROP ON LAYER 2 ({format_time(drop_sec, False)})"
            badge_w = 196.0
            bx = max(6.0, min(w - badge_w - 6.0, gx1 + 6.0))
            badge = QRectF(bx, max(6.0, (h - 22.0) * 0.5), badge_w, 22.0)
            painter.setPen(QPen(QColor("#e879f9"), 1.3))
            painter.setBrush(QColor(28, 12, 52, 240))
            painter.drawRoundedRect(badge, 5.0, 5.0)
            painter.setFont(QFont("JetBrains Mono", 8, QFont.Weight.Bold))
            painter.setPen(QColor("#f5d0fe"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, badge_txt)

        # Continuous vertical playhead synced with Track 1
        px = self._sec_to_x(self._playhead_sec)
        if -2 <= px <= w + 2:
            painter.setPen(QPen(QColor(248, 250, 252, 65), 4))
            painter.drawLine(QPointF(px, 0), QPointF(px, h))
            painter.setPen(QPen(QColor("#f8fafc"), 1.6))
            painter.drawLine(QPointF(px, 0), QPointF(px, h))

        # Muted layer subtle tint
        if self._layer_muted and self._clips:
            painter.fillRect(0, 0, w, h, QColor(9, 13, 22, 110))
            painter.setFont(QFont("Inter", 8, QFont.Weight.Bold))
            painter.setPen(QColor("#f87171"))
            painter.drawText(w - 92, 16, "LAYER MUTED")

        border_col = QColor("#e879f9") if self._drop_preview is not None else QColor("#2e1f47")
        painter.setPen(QPen(border_col, 2.0 if self._drop_preview is not None else 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(0, 0, w - 1, h - 1)

    def _paint_clip(self, painter: QPainter, clip: OverlayClip, w: int, h: int) -> None:
        x1 = self._sec_to_x(clip.offset_sec)
        x2 = self._sec_to_x(clip.end_sec)
        if x2 < 0 or x1 > w:
            return

        dx1 = max(0.0, x1)
        dx2 = min(float(w), x2)
        rw = max(4.0, dx2 - dx1)

        is_sel = clip.id == self._selected_clip_id
        muted = clip.muted or self._layer_muted
        base = QColor("#64748b") if muted else QColor("#c084fc")

        body_rect = QRectF(dx1, 4.0, rw, h - 8.0)
        fill = QColor(base)
        fill.setAlpha(72 if is_sel else 46)
        painter.fillRect(body_rect, fill)

        # Draw mini waveform inside the clip block
        if clip.peaks_min is not None and clip.peaks_max is not None and len(clip.peaks_max) > 0 and clip.duration_sec > 0:
            p_min = np.asarray(clip.peaks_min, dtype=np.float32)
            p_max = np.asarray(clip.peaks_max, dtype=np.float32)
            total_bins = p_max.size
            # Compute visible sub-slice of this clip
            vis_start = max(clip.offset_sec, self._view_start) - clip.offset_sec
            vis_end = min(clip.end_sec, self._view_end) - clip.offset_sec
            b0 = max(0, min(total_bins - 1, int((vis_start / clip.duration_sec) * total_bins)))
            b1 = max(b0 + 1, min(total_bins, int((vis_end / clip.duration_sec) * total_bins)))
            cols = max(2, int(rw // 2))
            idx = np.clip(np.linspace(b0, b1 - 1, cols).astype(np.int64), 0, total_bins - 1)
            s_min = p_min[idx]
            s_max = p_max[idx]

            wave_top = 24.0
            wave_bot = h - 6.0
            mid_y = 0.5 * (wave_top + wave_bot)
            amp = 0.45 * (wave_bot - wave_top)
            step = rw / float(cols)

            xs = dx1 + (np.arange(cols, dtype=np.float64) + 0.5) * step
            yt = mid_y - s_max * amp
            yb = mid_y - s_min * amp
            lines = [QLineF(x, a, x, b) for x, a, b in zip(xs.tolist(), yt.tolist(), yb.tolist())]

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            w_col = QColor("#94a3b8") if muted else QColor("#e879f9")
            w_col.setAlpha(190 if is_sel else 145)
            painter.setPen(QPen(w_col, max(1.0, step)))
            painter.drawLines(lines)
            painter.restore()

        # Header pill
        pill_h = 18.0
        pill_rect = QRectF(dx1, 4.0, rw, pill_h)
        hdr = QColor(base)
        hdr.setAlpha(215 if is_sel else 160)
        painter.fillRect(pill_rect, hdr)

        vol_pct = int(round(clip.volume * 100))
        mute_tag = " [MUTED]" if clip.muted else ""
        label = f"{clip.name} · {vol_pct}%{mute_tag}"
        painter.save()
        painter.setClipRect(pill_rect.adjusted(2, 0, -2, 0))
        painter.setFont(QFont("Inter", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#090d16"))
        painter.drawText(
            QRectF(dx1 + 5, 4.0, max(0.0, rw - 8), pill_h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            label,
        )
        painter.restore()

        # Border
        border_col = QColor("#f8fafc") if is_sel else QColor(base)
        painter.setPen(QPen(border_col, 2.0 if is_sel else 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(body_rect)

        # Live drag offset badge
        if self._dragging_clip_id == clip.id:
            txt = f"Offset: {format_time(clip.offset_sec, False)}"
            bx = max(6.0, min(w - 110.0, dx1 + 4.0))
            badge = QRectF(bx, 26.0, 102.0, 19.0)
            painter.setPen(QPen(QColor("#e879f9"), 1))
            painter.setBrush(QColor(24, 12, 42, 235))
            painter.drawRoundedRect(badge, 4.0, 4.0)
            painter.setFont(QFont("JetBrains Mono", 8, QFont.Weight.Bold))
            painter.setPen(QColor("#f5d0fe"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, txt)
