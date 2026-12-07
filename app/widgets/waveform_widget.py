"""Interactive zoomable waveform editor with draggable/resizable BeardLib phase regions."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PyQt6.QtWidgets import QMenu, QWidget

from ..audio_engine import compute_slice_peaks
from ..models import (
    ALL_PHASES,
    AudioFileEntry,
    MusicPhase,
    PHASE_INFO,
    PhaseRegion,
    RegionRole,
    evaluate_fade_curve,
    format_time,
)

RULER_HEIGHT = 26
EDGE_GRAB_PX = 8
FADE_GRAB_PX = 11
MIN_REGION_SEC = 0.08


class WaveformEditorWidget(QWidget):
    """Interactive audio waveform canvas supporting zoom, pan, seeking, and phase regions."""

    seek_requested = pyqtSignal(float)
    region_selected = pyqtSignal(object)  # region_id: str | None
    region_created = pyqtSignal(object, object, float, float)  # phase, role, start_sec, end_sec
    region_changed = pyqtSignal(str, float, float)  # region_id, start_sec, end_sec
    region_fade_changed = pyqtSignal(str, int, int)  # region_id, fade_in_ms, fade_out_ms
    region_drag_started = pyqtSignal(str)  # human-readable label for undo history
    region_change_finished = pyqtSignal(str)  # human-readable summary for status bar
    region_delete_requested = pyqtSignal(str)
    region_play_requested = pyqtSignal(str)
    region_role_toggle_requested = pyqtSignal(str)
    region_phase_change_requested = pyqtSignal(str, object)  # region_id, MusicPhase
    region_snap_requested = pyqtSignal(str)
    region_duplicate_requested = pyqtSignal(str)
    region_split_requested = pyqtSignal(str)
    selection_changed = pyqtSignal(object)  # (start_sec, end_sec) | None
    selection_play_requested = pyqtSignal()
    selection_cut_out_requested = pyqtSignal()
    selection_trim_requested = pyqtSignal()
    selection_copy_requested = pyqtSignal()
    selection_cut_clipboard_requested = pyqtSignal()
    selection_move_to_playhead_requested = pyqtSignal()
    selection_move_requested = pyqtSignal(float, float, float)  # src_start, src_end, dest_sec
    selection_drag_over_layer = pyqtSignal(object)  # (drop_sec, duration_sec) | None
    selection_drop_to_layer_requested = pyqtSignal(float, float, float)  # src_start, src_end, drop_sec
    selection_silence_requested = pyqtSignal()
    view_range_changed = pyqtSignal(float, float, float)  # view_start, view_end, duration

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(210)

        self._audio: Optional[AudioFileEntry] = None
        self._regions: list[PhaseRegion] = []
        self._selected_region_id: Optional[str] = None
        self._playhead_sec: float = 0.0
        self._follow_playhead: bool = False

        # Audio editing selection (start_sec, end_sec)
        self._edit_mode: bool = False
        self._audio_selection: Optional[tuple[float, float]] = None
        self._sel_drag_new_start: Optional[float] = None
        self._sel_drag_over_layer: bool = False
        self._last_drag_summary: str = ""

        # View window in seconds
        self._view_start: float = 0.0
        self._view_end: float = 1.0
        self._extra_timeline_end: float = 0.0

        # Active brush: None = Select/Seek mode, MusicPhase = Draw mode
        self._brush_phase: Optional[MusicPhase] = None
        self._brush_role: RegionRole = RegionRole.LOOP

        # Interaction state
        self._drag_mode: Optional[str] = None  # "seek", "draw", "edit_sel", "edit_sel_l", "edit_sel_r", "move", "resize_l", "resize_r", "pan"
        self._drag_region_id: Optional[str] = None
        self._drag_anchor_sec: float = 0.0
        self._drag_orig_start: float = 0.0
        self._drag_orig_end: float = 0.0
        self._drag_orig_fade_in: int = 0
        self._drag_orig_fade_out: int = 0
        self._drag_orig_sel: Optional[tuple[float, float]] = None
        self._drag_current_sec: float = 0.0
        self._pan_start_x: float = 0.0
        self._pan_orig_view_start: float = 0.0
        self._pan_orig_view_end: float = 1.0

        # Cached waveform slice peaks + rendered static base QPixmap for 60 FPS performance
        self._cache_key: Optional[tuple] = None
        self._cached_min: Optional[np.ndarray] = None
        self._cached_max: Optional[np.ndarray] = None
        self._cached_rms: Optional[np.ndarray] = None
        self._base_pixmap: Optional[QPixmap] = None
        self._base_pixmap_key: Optional[tuple] = None

    def timeline_end_sec(self) -> float:
        """Total visual timeline length including generous slack past the end of the audio clip."""
        if not self._audio or self._audio.duration_sec <= 0:
            return 0.0
        dur = self._audio.duration_sec
        slack = max(5.0, min(30.0, dur * 0.12))
        return max(dur + slack, self._extra_timeline_end + slack * 0.5)

    def set_extra_timeline_end(self, end_sec: float) -> None:
        """Expand visual timeline slack if Layer 2 overlay clips extend past the main track."""
        new_extra = max(0.0, float(end_sec))
        if abs(new_extra - self._extra_timeline_end) < 0.05:
            return
        old_tl = self.timeline_end_sec()
        self._extra_timeline_end = new_extra
        new_tl = self.timeline_end_sec()
        if self._audio and self._audio.duration_sec > 0:
            # If user was zoomed to fit, stay zoomed to fit cleanly
            if self._view_start <= 0.01 and abs(self._view_end - old_tl) < 0.05:
                self._view_end = new_tl
            elif self._view_end > new_tl:
                span = min(new_tl, max(0.05, self._view_end - self._view_start))
                self._view_end = new_tl
                self._view_start = max(0.0, new_tl - span)
            self._cache_key = None
            self._base_pixmap_key = None
            self._emit_view_changed()
            self.update()

    # ------------------------------------------------------------------
    # Public state setters
    # ------------------------------------------------------------------
    def set_audio(self, audio: Optional[AudioFileEntry], regions: list[PhaseRegion]) -> None:
        self._audio = audio
        self._regions = list(regions)
        self._selected_region_id = None
        self._audio_selection = None
        self._playhead_sec = 0.0
        self._drag_mode = None
        self._extra_timeline_end = 0.0
        self._cache_key = None
        self._base_pixmap = None
        self._base_pixmap_key = None

        if audio is not None and audio.duration_sec > 0:
            self._view_start = 0.0
            self._view_end = self.timeline_end_sec()
        else:
            self._view_start = 0.0
            self._view_end = 1.0

        self.selection_changed.emit(None)
        self._emit_view_changed()
        self.update()

    def refresh_audio_keep_view(
        self,
        audio: AudioFileEntry,
        regions: list[PhaseRegion],
        keep_selection: Optional[tuple[float, float]] = None,
        keep_playhead_sec: Optional[float] = None,
    ) -> None:
        """Reload waveform data after an in-place audio edit while preserving zoom & playhead."""
        self._audio = audio
        self._regions = list(regions)
        self._audio_selection = keep_selection
        self._sel_drag_new_start = None
        self._cache_key = None
        self._base_pixmap = None
        self._base_pixmap_key = None

        dur = max(0.05, audio.duration_sec)
        tl_end = max(dur, self.timeline_end_sec())
        span = min(tl_end, max(0.05, self._view_end - self._view_start))
        if keep_playhead_sec is not None:
            self._playhead_sec = max(0.0, min(dur, keep_playhead_sec))
        else:
            self._playhead_sec = max(0.0, min(dur, self._playhead_sec))

        # Keep existing zoom span smoothly clamped inside [0, tl_end]
        if self._view_start > tl_end - span:
            self._view_start = max(0.0, tl_end - span)
        self._view_end = min(tl_end, self._view_start + span)
        if self._view_end - self._view_start < 0.05:
            self._view_start = 0.0
            self._view_end = tl_end

        self.selection_changed.emit(self._audio_selection)
        self._emit_view_changed()
        self.update()

    def set_edit_mode(self, enabled: bool) -> None:
        self._edit_mode = enabled
        if enabled:
            self._brush_phase = None
            self.setCursor(QCursor(Qt.CursorShape.IBeamCursor))
        else:
            self.setCursor(
                QCursor(Qt.CursorShape.CrossCursor)
                if self._brush_phase is not None
                else QCursor(Qt.CursorShape.ArrowCursor)
            )
        self.update()

    def set_audio_selection(self, sel: Optional[tuple[float, float]]) -> None:
        self._audio_selection = sel
        self.selection_changed.emit(sel)
        self.update()

    def audio_selection(self) -> Optional[tuple[float, float]]:
        return self._audio_selection

    def set_regions(
        self, regions: list[PhaseRegion], selected_region_id: Optional[str] = None
    ) -> None:
        self._regions = list(regions)
        if selected_region_id is not None:
            self._selected_region_id = selected_region_id
        elif self._selected_region_id and not any(
            r.id == self._selected_region_id for r in self._regions
        ):
            self._selected_region_id = None
        self.update()

    def set_selected_region(self, region_id: Optional[str]) -> None:
        self._selected_region_id = region_id
        self.update()

    def set_follow_playhead(self, enabled: bool) -> None:
        self._follow_playhead = bool(enabled)

    def set_playhead(self, seconds: float) -> None:
        clamped = max(0.0, seconds)
        if abs(clamped - self._playhead_sec) < 1e-4:
            return
        self._playhead_sec = clamped
        # Auto-page view gently if Follow Playhead is enabled and zoomed in
        if self._follow_playhead and self._audio and self._audio.duration_sec > 0:
            tl_end = self.timeline_end_sec()
            span = self._view_end - self._view_start
            if span < tl_end - 0.01:
                if self._playhead_sec > self._view_end:
                    new_start = min(tl_end - span, self._playhead_sec - span * 0.1)
                    self._set_view_range(new_start, new_start + span)
                elif self._playhead_sec < self._view_start:
                    new_start = max(0.0, self._playhead_sec - span * 0.1)
                    self._set_view_range(new_start, new_start + span)
        self.update()

    def set_brush(self, phase: Optional[MusicPhase], role: RegionRole) -> None:
        self._brush_phase = phase
        self._brush_role = role
        if phase is not None:
            self._edit_mode = False
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        elif self._edit_mode:
            self.setCursor(QCursor(Qt.CursorShape.IBeamCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        self.update()

    def zoom_by(self, factor: float, anchor_sec: Optional[float] = None) -> None:
        """Zoom horizontally; factor < 1 zooms in, factor > 1 zooms out."""
        if not self._audio or self._audio.duration_sec <= 0:
            return
        tl_end = self.timeline_end_sec()
        old_span = max(0.05, self._view_end - self._view_start)
        new_span = max(min(tl_end, 0.35), min(tl_end, old_span * factor))

        if anchor_sec is None:
            anchor_sec = (
                self._playhead_sec
                if self._view_start <= self._playhead_sec <= self._view_end
                else 0.5 * (self._view_start + self._view_end)
            )
        ratio = (anchor_sec - self._view_start) / old_span
        new_start = anchor_sec - ratio * new_span
        new_end = new_start + new_span
        if new_start < 0.0:
            new_start = 0.0
            new_end = min(tl_end, new_span)
        if new_end > tl_end:
            new_end = tl_end
            new_start = max(0.0, tl_end - new_span)
        self._set_view_range(new_start, new_end)

    def zoom_fit(self) -> None:
        if not self._audio or self._audio.duration_sec <= 0:
            return
        self._set_view_range(0.0, self.timeline_end_sec())

    def set_view_start_fraction(self, fraction: float) -> None:
        """Called by external horizontal scrollbar to pan the visible window."""
        if not self._audio or self._audio.duration_sec <= 0:
            return
        tl_end = self.timeline_end_sec()
        span = self._view_end - self._view_start
        max_start = max(0.0, tl_end - span)
        new_start = max(0.0, min(max_start, fraction * max_start))
        if abs(new_start - self._view_start) < 1e-4:
            return
        self._set_view_range(new_start, new_start + span, emit_signal=False)

    def focus_region(self, region: PhaseRegion) -> None:
        """Ensure a region is comfortably visible in the viewport."""
        if not self._audio or self._audio.duration_sec <= 0:
            return
        if region.start_sec >= self._view_start and region.end_sec <= self._view_end:
            return
        tl_end = self.timeline_end_sec()
        span = max(self._view_end - self._view_start, region.duration * 1.4)
        span = min(tl_end, span)
        center = 0.5 * (region.start_sec + region.end_sec)
        new_start = max(0.0, min(tl_end - span, center - span * 0.5))
        self._set_view_range(new_start, new_start + span)

    # ------------------------------------------------------------------
    # Coordinate transforms
    # ------------------------------------------------------------------
    def _set_view_range(self, start: float, end: float, emit_signal: bool = True) -> None:
        self._view_start = start
        self._view_end = max(start + 0.05, end)
        self._cache_key = None
        self._base_pixmap_key = None
        if emit_signal:
            self._emit_view_changed()
        self.update()

    def _emit_view_changed(self) -> None:
        tl_end = self.timeline_end_sec()
        self.view_range_changed.emit(self._view_start, self._view_end, tl_end)

    def _sec_to_x(self, sec: float) -> float:
        span = max(1e-6, self._view_end - self._view_start)
        return ((sec - self._view_start) / span) * max(1, self.width())

    def _x_to_sec(self, x: float) -> float:
        dur = self._audio.duration_sec if self._audio else 0.0
        span = max(1e-6, self._view_end - self._view_start)
        sec = self._view_start + (x / max(1, self.width())) * span
        return max(0.0, min(dur, sec))

    def _x_to_timeline_sec(self, x: float) -> float:
        tl_end = self.timeline_end_sec()
        span = max(1e-6, self._view_end - self._view_start)
        sec = self._view_start + (x / max(1, self.width())) * span
        return max(0.0, min(tl_end, sec))

    def _fade_handle_positions(self, region: PhaseRegion) -> tuple[float, float, float]:
        """Return (fade_in_x, fade_out_x, handle_y) in widget pixels for a region."""
        x1 = self._sec_to_x(region.start_sec)
        x2 = self._sec_to_x(region.end_sec)
        fi_sec = max(0.0, min(region.duration, region.fade_in_ms / 1000.0))
        fo_sec = max(0.0, min(region.duration, region.fade_out_ms / 1000.0))
        fi_x = self._sec_to_x(region.start_sec + fi_sec)
        fo_x = self._sec_to_x(region.end_sec - fo_sec)
        # Offset zero-ms handle slightly inward so it never clashes with resize edge
        if region.fade_in_ms == 0 and x2 - x1 > 28:
            fi_x = x1 + 8.0
        if region.fade_out_ms == 0 and x2 - x1 > 28:
            fo_x = x2 - 8.0
        handle_y = RULER_HEIGHT + (47.0 if region.role == RegionRole.INTRO else 26.0)
        return fi_x, fo_x, handle_y

    def _region_header_y_bounds(self, region: PhaseRegion) -> tuple[float, float]:
        """Return vertical (y_top, y_bottom) grab bounds for a region's top header pill."""
        if region.role == RegionRole.INTRO:
            return RULER_HEIGHT + 21.0, RULER_HEIGHT + 45.0
        return float(RULER_HEIGHT), RULER_HEIGHT + 24.0

    def _hit_test_region(self, x: float, y: float) -> tuple[Optional[PhaseRegion], Optional[str]]:
        """Return (region, hit_part) where hit_part is 'fade_in', 'fade_out', 'resize_l', 'resize_r', 'header', or 'body'."""
        if y < RULER_HEIGHT:
            return None, None

        ordered = sorted(
            self._regions,
            key=lambda r: (r.id == self._selected_region_id, r.role == RegionRole.INTRO),
            reverse=True,
        )
        # Check fade handles first so top-corner fade diamonds are effortless to grab
        for region in ordered:
            x1 = self._sec_to_x(region.start_sec)
            x2 = self._sec_to_x(region.end_sec)
            if x2 - x1 < 22:
                continue
            fi_x, fo_x, hy = self._fade_handle_positions(region)
            if abs(y - hy) <= FADE_GRAB_PX:
                if abs(x - fi_x) <= FADE_GRAB_PX:
                    return region, "fade_in"
                if abs(x - fo_x) <= FADE_GRAB_PX:
                    return region, "fade_out"

        # Check left/right resize edges and top header pills before falling back to body
        for region in ordered:
            x1 = self._sec_to_x(region.start_sec)
            x2 = self._sec_to_x(region.end_sec)
            if abs(x - x1) <= EDGE_GRAB_PX and x2 - x1 >= 4:
                return region, "resize_l"
            if abs(x - x2) <= EDGE_GRAB_PX and x2 - x1 >= 4:
                return region, "resize_r"
            if x1 <= x <= x2:
                hy_top, hy_bot = self._region_header_y_bounds(region)
                if hy_top <= y <= hy_bot:
                    return region, "header"

        for region in ordered:
            x1 = self._sec_to_x(region.start_sec)
            x2 = self._sec_to_x(region.end_sec)
            if x1 <= x <= x2:
                return region, "body"
        return None, None

    # ------------------------------------------------------------------
    # Mouse & Wheel Events
    # ------------------------------------------------------------------
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if not self._audio or self._audio.duration_sec <= 0:
            return
        delta_y = event.angleDelta().y()
        if delta_y == 0:
            return

        steps = delta_y / 120.0
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            # Smooth horizontal pan across full timeline including end slack
            span = self._view_end - self._view_start
            shift = -steps * span * 0.14
            tl_end = self.timeline_end_sec()
            new_start = max(0.0, min(tl_end - span, self._view_start + shift))
            self._set_view_range(new_start, new_start + span)
        else:
            # Smooth proportional zoom centered on cursor (works in slack area too)
            factor = 0.78 ** steps
            anchor = self._x_to_timeline_sec(event.position().x())
            self.zoom_by(factor, anchor)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._audio or self._audio.duration_sec <= 0:
            return

        x = event.position().x()
        y = event.position().y()
        sec = self._x_to_sec(x)
        tl_sec = self._x_to_timeline_sec(x)

        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag_mode = "pan"
            self._pan_start_x = x
            self._pan_orig_view_start = self._view_start
            self._pan_orig_view_end = self._view_end
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            return

        if event.button() == Qt.MouseButton.RightButton:
            self._open_context_menu(event)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        # Clicking in the top time ruler always seeks the playhead
        if y < RULER_HEIGHT:
            self._drag_mode = "seek"
            self._playhead_sec = sec
            self.seek_requested.emit(sec)
            self.update()
            return

        # Audio Edit Mode: resize edges, drag interior to move audio, or drag outside to draw new selection
        if self._edit_mode:
            if self._audio_selection is not None:
                sx1 = self._sec_to_x(self._audio_selection[0])
                sx2 = self._sec_to_x(self._audio_selection[1])
                if abs(x - sx1) <= EDGE_GRAB_PX:
                    self._drag_mode = "edit_sel_l"
                    self._drag_orig_sel = self._audio_selection
                    return
                if abs(x - sx2) <= EDGE_GRAB_PX:
                    self._drag_mode = "edit_sel_r"
                    self._drag_orig_sel = self._audio_selection
                    return
                if sx1 < x < sx2:
                    self._drag_mode = "edit_sel_move"
                    self._drag_orig_sel = self._audio_selection
                    self._drag_anchor_sec = sec
                    self._drag_orig_start = self._audio_selection[0]
                    self._drag_orig_end = self._audio_selection[1]
                    self._sel_drag_new_start = self._audio_selection[0]
                    self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
                    self.update()
                    return
            self._drag_mode = "edit_sel"
            self._drag_orig_sel = None
            self._drag_anchor_sec = sec
            self._drag_current_sec = sec
            self._audio_selection = None
            self.selection_changed.emit(None)
            self.update()
            return

        # In Select mode, allow directly dragging or resizing an active Audio Edit Selection!
        if self._brush_phase is None and self._audio_selection is not None:
            sx1 = self._sec_to_x(self._audio_selection[0])
            sx2 = self._sec_to_x(self._audio_selection[1])
            if abs(x - sx1) <= EDGE_GRAB_PX:
                self._drag_mode = "edit_sel_l"
                self._drag_orig_sel = self._audio_selection
                return
            if abs(x - sx2) <= EDGE_GRAB_PX:
                self._drag_mode = "edit_sel_r"
                self._drag_orig_sel = self._audio_selection
                return
            if sx1 < x < sx2:
                self._drag_mode = "edit_sel_move"
                self._drag_orig_sel = self._audio_selection
                self._drag_anchor_sec = sec
                self._drag_orig_start = self._audio_selection[0]
                self._drag_orig_end = self._audio_selection[1]
                self._sel_drag_new_start = self._audio_selection[0]
                self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
                self.update()
                return

        hit_region, hit_part = self._hit_test_region(x, y)

        # Always allow dragging fade handles or edge resizing even while a phase brush is active
        if hit_region is not None and hit_part in ("fade_in", "fade_out", "resize_l", "resize_r"):
            self._selected_region_id = hit_region.id
            self.region_selected.emit(hit_region.id)
            p_name = PHASE_INFO[hit_region.phase].short_label
            label_map = {
                "fade_in": f"Adjust {p_name} Fade In",
                "fade_out": f"Adjust {p_name} Fade Out",
                "resize_l": f"Trim {p_name} Start",
                "resize_r": f"Trim {p_name} End",
            }
            self._last_drag_summary = label_map[hit_part]
            self.region_drag_started.emit(self._last_drag_summary)
            self._drag_mode = hit_part
            self._drag_region_id = hit_region.id
            self._drag_orig_start = hit_region.start_sec
            self._drag_orig_end = hit_region.end_sec
            self._drag_orig_fade_in = hit_region.fade_in_ms
            self._drag_orig_fade_out = hit_region.fade_out_ms
            self.update()
            return

        # If a phase brush is selected, draw a new region (can extend into slack past END)
        if self._brush_phase is not None:
            self._drag_mode = "draw"
            self._drag_anchor_sec = tl_sec
            self._drag_current_sec = tl_sec
            self.update()
            return

        # Select / Move existing region ONLY when grabbing its top header pill
        # (clicking the waveform body below the top bar moves the playhead cleanly!)
        if hit_region is not None and hit_part == "header":
            self._selected_region_id = hit_region.id
            self.region_selected.emit(hit_region.id)
            if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                self._drag_orig_sel = self._audio_selection
                self._audio_selection = (hit_region.start_sec, hit_region.end_sec)
                self.selection_changed.emit(self._audio_selection)
                self._drag_mode = "edit_sel_move"
                self._drag_anchor_sec = tl_sec
                self._drag_orig_start = hit_region.start_sec
                self._drag_orig_end = hit_region.end_sec
                self._sel_drag_new_start = hit_region.start_sec
                self._sel_drag_over_layer = False
                self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
                self.update()
                return
            p_name = PHASE_INFO[hit_region.phase].short_label
            self._last_drag_summary = f"Move {p_name} Region"
            self.region_drag_started.emit(self._last_drag_summary)
            self._drag_mode = "move"
            self._drag_region_id = hit_region.id
            self._drag_anchor_sec = tl_sec
            self._drag_orig_start = hit_region.start_sec
            self._drag_orig_end = hit_region.end_sec
            self._drag_orig_fade_in = hit_region.fade_in_ms
            self._drag_orig_fade_out = hit_region.fade_out_ms
            self.update()
            return

        # Clicking empty space (outside any region) unselects; clicking waveform body seeks playhead
        if hit_region is None and self._selected_region_id is not None:
            self._selected_region_id = None
            self.region_selected.emit(None)
        self._drag_mode = "seek"
        self._playhead_sec = sec
        self.seek_requested.emit(sec)
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._audio or event.button() != Qt.MouseButton.LeftButton:
            return
        hit_region, hit_part = self._hit_test_region(event.position().x(), event.position().y())
        if hit_region is not None and hit_part == "header":
            self._selected_region_id = hit_region.id
            self.region_selected.emit(hit_region.id)
            self.region_play_requested.emit(hit_region.id)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._audio or self._audio.duration_sec <= 0:
            return

        x = event.position().x()
        y = event.position().y()
        dur = self._audio.duration_sec
        tl_end = self.timeline_end_sec()
        sec = self._x_to_sec(x)
        tl_sec = self._x_to_timeline_sec(x)

        if self._drag_mode == "pan":
            dx_frac = (x - self._pan_start_x) / max(1, self.width())
            span = self._pan_orig_view_end - self._pan_orig_view_start
            new_start = self._pan_orig_view_start - dx_frac * span
            new_start = max(0.0, min(tl_end - span, new_start))
            self._set_view_range(new_start, new_start + span)
            return

        if self._drag_mode == "seek":
            self._playhead_sec = sec
            self.seek_requested.emit(sec)
            self.update()
            return

        if self._drag_mode == "draw":
            self._drag_current_sec = tl_sec
            self.update()
            return

        if self._drag_mode == "edit_sel":
            self._drag_current_sec = sec
            s1 = min(self._drag_anchor_sec, self._drag_current_sec)
            s2 = max(self._drag_anchor_sec, self._drag_current_sec)
            if s2 - s1 >= 0.02:
                self._audio_selection = (s1, s2)
                self.selection_changed.emit(self._audio_selection)
            self.update()
            return

        if self._drag_mode == "edit_sel_l" and self._audio_selection is not None:
            s2 = self._audio_selection[1]
            s1 = max(0.0, min(s2 - MIN_REGION_SEC, sec))
            self._audio_selection = (s1, s2)
            self.selection_changed.emit(self._audio_selection)
            self.update()
            return

        if self._drag_mode == "edit_sel_r" and self._audio_selection is not None:
            s1 = self._audio_selection[0]
            s2 = min(dur, max(s1 + MIN_REGION_SEC, sec))
            self._audio_selection = (s1, s2)
            self.selection_changed.emit(self._audio_selection)
            self.update()
            return

        if self._drag_mode == "edit_sel_move" and self._audio_selection is not None:
            length = self._drag_orig_end - self._drag_orig_start
            over_layer = y > float(self.height())
            self._sel_drag_over_layer = over_layer
            tl_delta = tl_sec - self._drag_anchor_sec
            if over_layer:
                max_drop = max(0.0, tl_end - 0.1)
                drop_sec = max(0.0, min(max_drop, self._drag_orig_start + tl_delta))
                self._sel_drag_new_start = drop_sec
                self.selection_drag_over_layer.emit((drop_sec, length))
            else:
                # Allow placing the slice's start anywhere up to tl_end even if length > slack
                max_start = max(0.0, tl_end - 0.1)
                new_start = max(0.0, min(max_start, self._drag_orig_start + tl_delta))
                self._sel_drag_new_start = new_start
                self.selection_drag_over_layer.emit(None)
            self.update()
            return

        if self._drag_mode in ("fade_in", "fade_out", "resize_l", "resize_r", "move") and self._drag_region_id:
            region = next((r for r in self._regions if r.id == self._drag_region_id), None)
            if region is None:
                return
            if self._drag_mode == "fade_in":
                max_fi = max(0.0, region.duration - (region.fade_out_ms / 1000.0))
                new_fi_sec = max(0.0, min(max_fi, tl_sec - region.start_sec))
                # Snap cleanly to 0ms when dragged within 4px of region left edge
                if tl_sec - region.start_sec <= 0.015:
                    new_fi_sec = 0.0
                region.fade_in_ms = int(round(new_fi_sec * 1000.0))
                self.region_fade_changed.emit(region.id, region.fade_in_ms, region.fade_out_ms)
            elif self._drag_mode == "fade_out":
                max_fo = max(0.0, region.duration - (region.fade_in_ms / 1000.0))
                new_fo_sec = max(0.0, min(max_fo, region.end_sec - tl_sec))
                if region.end_sec - tl_sec <= 0.015:
                    new_fo_sec = 0.0
                region.fade_out_ms = int(round(new_fo_sec * 1000.0))
                self.region_fade_changed.emit(region.id, region.fade_in_ms, region.fade_out_ms)
            elif self._drag_mode == "resize_l":
                new_start = max(0.0, min(region.end_sec - MIN_REGION_SEC, tl_sec))
                region.start_sec = new_start
                self.region_changed.emit(region.id, region.start_sec, region.end_sec)
            elif self._drag_mode == "resize_r":
                new_end = min(tl_end, max(region.start_sec + MIN_REGION_SEC, tl_sec))
                region.end_sec = new_end
                self.region_changed.emit(region.id, region.start_sec, region.end_sec)
            elif self._drag_mode == "move":
                delta = tl_sec - self._drag_anchor_sec
                length = self._drag_orig_end - self._drag_orig_start
                max_start = max(0.0, tl_end - 0.1)
                new_start = max(0.0, min(max_start, self._drag_orig_start + delta))
                region.start_sec = new_start
                region.end_sec = new_start + length
                self.region_changed.emit(region.id, region.start_sec, region.end_sec)
            self.update()
            return

        # Hover cursor feedback
        if (self._edit_mode or self._brush_phase is None) and y >= RULER_HEIGHT:
            if self._audio_selection is not None:
                sx1 = self._sec_to_x(self._audio_selection[0])
                sx2 = self._sec_to_x(self._audio_selection[1])
                if abs(x - sx1) <= EDGE_GRAB_PX or abs(x - sx2) <= EDGE_GRAB_PX:
                    self.setCursor(QCursor(Qt.CursorShape.SizeHorCursor))
                    return
                if sx1 < x < sx2:
                    self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
                    return
            if self._edit_mode:
                self.setCursor(QCursor(Qt.CursorShape.IBeamCursor))
                return

        _, hit_part = self._hit_test_region(x, y)
        if hit_part in ("fade_in", "fade_out", "resize_l", "resize_r"):
            self.setCursor(QCursor(Qt.CursorShape.SizeHorCursor))
        elif self._brush_phase is not None and y >= RULER_HEIGHT:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        elif hit_part == "header":
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        finished_region_drag = self._drag_mode in (
            "fade_in",
            "fade_out",
            "resize_l",
            "resize_r",
            "move",
        )
        finished_summary = self._last_drag_summary if finished_region_drag else ""
        pending_sel_move: Optional[tuple[float, float, float]] = None
        pending_layer_drop: Optional[tuple[float, float, float]] = None

        if self._drag_mode == "draw" and self._brush_phase is not None:
            start = min(self._drag_anchor_sec, self._drag_current_sec)
            end = max(self._drag_anchor_sec, self._drag_current_sec)
            if end - start >= MIN_REGION_SEC:
                self.region_created.emit(self._brush_phase, self._brush_role, start, end)
        elif self._drag_mode == "edit_sel":
            start = min(self._drag_anchor_sec, self._drag_current_sec)
            end = max(self._drag_anchor_sec, self._drag_current_sec)
            if end - start < MIN_REGION_SEC:
                # Simple click in Edit mode moves the playhead cleanly
                self._audio_selection = None
                self.selection_changed.emit(None)
                self._playhead_sec = self._drag_anchor_sec
                self.seek_requested.emit(self._drag_anchor_sec)
            else:
                self._audio_selection = (start, end)
                self.selection_changed.emit(self._audio_selection)
        elif self._drag_mode == "edit_sel_move" and self._sel_drag_new_start is not None:
            orig_s1 = self._drag_orig_start
            orig_s2 = self._drag_orig_end
            length = orig_s2 - orig_s1
            new_s1 = self._sel_drag_new_start
            if self._sel_drag_over_layer:
                pending_layer_drop = (orig_s1, orig_s2, new_s1)
            elif abs(new_s1 - orig_s1) >= 0.05:
                # Convert desired final slice start into move_range dest_sec in original coordinates
                dest_sec = new_s1 if new_s1 < orig_s1 else (new_s1 + length)
                pending_sel_move = (orig_s1, orig_s2, dest_sec)

        was_over_layer = self._sel_drag_over_layer
        self._drag_mode = None
        self._drag_region_id = None
        self._sel_drag_new_start = None
        self._sel_drag_over_layer = False
        if was_over_layer:
            self.selection_drag_over_layer.emit(None)
        if finished_region_drag:
            self.region_change_finished.emit(finished_summary)
        if pending_layer_drop is not None:
            self.selection_drop_to_layer_requested.emit(*pending_layer_drop)
        elif pending_sel_move is not None:
            self.selection_move_requested.emit(*pending_sel_move)
        if self._edit_mode:
            self.setCursor(QCursor(Qt.CursorShape.IBeamCursor))
        elif self._brush_phase is not None:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        self.update()

    def cancel_active_drag(self) -> tuple[bool, bool, str]:
        """Cancel any in-progress mouse drag (Escape key).

        Returns (was_cancelled, pushed_undo_snapshot, description).
        """
        mode = self._drag_mode
        if mode is None or mode in ("seek", "pan"):
            return False, False, ""

        pushed_undo = False
        desc = ""

        if mode == "draw":
            p_name = PHASE_INFO[self._brush_phase].short_label if self._brush_phase else "Phase"
            desc = f"Add {p_name} Region"
        elif mode in ("move", "resize_l", "resize_r", "fade_in", "fade_out"):
            pushed_undo = True
            desc = self._last_drag_summary or "Region Edit"
            region = next((r for r in self._regions if r.id == self._drag_region_id), None)
            if region is not None:
                region.start_sec = self._drag_orig_start
                region.end_sec = self._drag_orig_end
                region.fade_in_ms = self._drag_orig_fade_in
                region.fade_out_ms = self._drag_orig_fade_out
                self.region_changed.emit(region.id, region.start_sec, region.end_sec)
                self.region_fade_changed.emit(region.id, region.fade_in_ms, region.fade_out_ms)
        elif mode in ("edit_sel", "edit_sel_l", "edit_sel_r", "edit_sel_move"):
            desc = "Audio Selection" if mode == "edit_sel" else "Move/Resize Audio Selection"
            self._audio_selection = None if mode == "edit_sel" else self._drag_orig_sel
            self.selection_changed.emit(self._audio_selection)
            if self._sel_drag_over_layer:
                self.selection_drag_over_layer.emit(None)

        self._drag_mode = None
        self._drag_region_id = None
        self._sel_drag_new_start = None
        self._sel_drag_over_layer = False
        self._last_drag_summary = ""
        if self._edit_mode:
            self.setCursor(QCursor(Qt.CursorShape.IBeamCursor))
        elif self._brush_phase is not None:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        self.update()
        return True, pushed_undo, desc

    def _open_context_menu(self, event: QMouseEvent) -> None:
        if not self._audio:
            return
        x = event.position().x()
        y = event.position().y()
        sec = self._x_to_sec(x)
        tl_sec = self._x_to_timeline_sec(x)
        hit_region, _ = self._hit_test_region(x, y)

        menu = QMenu(self)
        if self._audio_selection is not None and self._audio_selection[0] <= sec <= self._audio_selection[1]:
            play_sel = menu.addAction("▶ Play & Loop Audio Selection")
            play_sel.triggered.connect(self.selection_play_requested.emit)
            menu.addSeparator()
            cut_out = menu.addAction("✂ Cut Out / Delete Selection (Ripple)")
            cut_out.triggered.connect(self.selection_cut_out_requested.emit)
            trim_act = menu.addAction("✂ Trim Audio (Keep Only Selection)")
            trim_act.triggered.connect(self.selection_trim_requested.emit)
            menu.addSeparator()
            copy_act = menu.addAction("Copy Audio Selection (Ctrl+C)")
            copy_act.triggered.connect(self.selection_copy_requested.emit)
            cut_cb = menu.addAction("Cut Audio Selection to Clipboard (Ctrl+X)")
            cut_cb.triggered.connect(self.selection_cut_clipboard_requested.emit)
            move_act = menu.addAction("⇄ Move Audio Selection to Playhead")
            move_act.triggered.connect(self.selection_move_to_playhead_requested.emit)
            sil_act = menu.addAction("Mute / Silence Selection")
            sil_act.triggered.connect(self.selection_silence_requested.emit)
            menu.addSeparator()
            clr_act = menu.addAction("Clear Audio Selection")
            clr_act.triggered.connect(lambda: self.set_audio_selection(None))
            menu.exec(event.globalPosition().toPoint())
            return

        if hit_region is not None:
            self._selected_region_id = hit_region.id
            self.region_selected.emit(hit_region.id)
            self.update()

            info = PHASE_INFO[hit_region.phase]
            play_act = menu.addAction(f"Play & Loop '{info.short_label}'")
            play_act.triggered.connect(lambda: self.region_play_requested.emit(hit_region.id))

            next_role = "Intro (start_source)" if hit_region.role == RegionRole.LOOP else "Main Loop (source)"
            role_act = menu.addAction(f"Switch Role to {next_role}")
            role_act.triggered.connect(lambda: self.region_role_toggle_requested.emit(hit_region.id))

            phase_menu = menu.addMenu("Change Phase To")
            for p in ALL_PHASES:
                p_info = PHASE_INFO[p]
                act = phase_menu.addAction(p_info.label)
                act.triggered.connect(
                    lambda checked=False, phase_val=p, rid=hit_region.id: self.region_phase_change_requested.emit(
                        rid, phase_val
                    )
                )

            split_act = menu.addAction("Split Region at Playhead (S)")
            split_act.triggered.connect(lambda: self.region_split_requested.emit(hit_region.id))

            sel_audio_act = menu.addAction("✂ Select Region Audio to Cut / Drag-Move")
            sel_audio_act.triggered.connect(
                lambda checked=False, s=hit_region.start_sec, e=hit_region.end_sec: self.set_audio_selection((s, e))
            )

            snap_act = menu.addAction("Snap Edges to Zero-Crossing (Anti-Click)")
            snap_act.triggered.connect(lambda: self.region_snap_requested.emit(hit_region.id))

            dup_act = menu.addAction("Duplicate Region")
            dup_act.triggered.connect(lambda: self.region_duplicate_requested.emit(hit_region.id))

            menu.addSeparator()
            del_act = menu.addAction("Delete Region")
            del_act.triggered.connect(lambda: self.region_delete_requested.emit(hit_region.id))
        else:
            add_menu = menu.addMenu(f"Add Phase Region at {format_time(sec, False)}")
            dur = self._audio.duration_sec
            default_len = min(15.0, max(2.0, dur * 0.2))
            r_start = max(0.0, min(dur - 0.2, sec))
            r_end = min(dur, r_start + default_len)
            for p in ALL_PHASES:
                p_info = PHASE_INFO[p]
                act = add_menu.addAction(f"{p_info.label} (Loop)")
                act.triggered.connect(
                    lambda checked=False, phase_val=p, s=r_start, e=r_end: self.region_created.emit(
                        phase_val, RegionRole.LOOP, s, e
                    )
                )
            menu.addSeparator()
            fit_act = menu.addAction("Zoom to Fit Whole Track")
            fit_act.triggered.connect(self.zoom_fit)

        menu.exec(event.globalPosition().toPoint())

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def _ensure_slice_peaks(self, start_sec: float, end_sec: float, cols: int) -> None:
        if not self._audio or self._audio.pcm_mono is None or cols <= 0 or end_sec <= start_sec:
            self._cached_min = None
            self._cached_max = None
            self._cached_rms = None
            return

        key = (
            self._audio.id,
            self._audio.path,
            round(start_sec, 4),
            round(end_sec, 4),
            cols,
        )
        if key == self._cache_key:
            return

        p_min, p_max, p_rms = compute_slice_peaks(
            self._audio.pcm_mono,
            self._audio.pcm_sample_rate,
            start_sec,
            end_sec,
            cols,
            peak_pyramid=self._audio.peak_pyramid,
        )
        self._cached_min = p_min
        self._cached_max = p_max
        self._cached_rms = p_rms
        self._cache_key = key

    def _ensure_base_pixmap(self, w: int, h: int) -> None:
        """Render background, grid, ruler, and anti-aliased waveform into a cached QPixmap."""
        if not self._audio or self._audio.duration_sec <= 0 or w <= 0 or h <= 0:
            self._base_pixmap = None
            self._base_pixmap_key = None
            return

        dpr = float(self.devicePixelRatioF())
        key = (
            self._audio.id,
            self._audio.path,
            round(self._view_start, 4),
            round(self._view_end, 4),
            w,
            h,
            round(dpr, 2),
        )
        if key == self._base_pixmap_key and self._base_pixmap is not None:
            return

        pix = QPixmap(int(round(w * dpr)), int(round(h * dpr)))
        pix.setDevicePixelRatio(dpr)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        wave_top = RULER_HEIGHT
        wave_h = max(10, h - wave_top)
        mid_y = wave_top + wave_h * 0.5

        p.fillRect(0, 0, w, RULER_HEIGHT, QColor("#0d1320"))
        p.fillRect(0, wave_top, w, wave_h, QColor("#090d16"))

        # Subtle grid & center line
        p.setPen(QPen(QColor("#1e293b"), 1))
        p.drawLine(0, wave_top, w, wave_top)
        p.setPen(QPen(QColor(51, 65, 85, 110), 1, Qt.PenStyle.DashLine))
        p.drawLine(0, int(mid_y), w, int(mid_y))
        p.setPen(QPen(QColor(30, 41, 59, 90), 1))
        p.drawLine(0, int(wave_top + wave_h * 0.25), w, int(wave_top + wave_h * 0.25))
        p.drawLine(0, int(wave_top + wave_h * 0.75), w, int(wave_top + wave_h * 0.75))

        self._paint_ruler(p, w, wave_top, h)
        self._paint_waveform(p, w, wave_top, wave_h)

        # Subtle shaded slack area past the end of the main audio clip
        x_end = self._sec_to_x(self._audio.duration_sec)
        if x_end < w:
            sx = max(0.0, x_end)
            slack_rect = QRectF(sx, wave_top, w - sx, wave_h)
            p.fillRect(slack_rect, QColor(5, 8, 15, 130))
            p.fillRect(slack_rect, QBrush(QColor(51, 65, 85, 32), Qt.BrushStyle.BDiagPattern))
            if 0.0 <= x_end <= w:
                p.setPen(QPen(QColor("#475569"), 1.2, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(x_end, wave_top), QPointF(x_end, h))
                p.setFont(QFont("JetBrains Mono", 7, QFont.Weight.Bold))
                p.setPen(QColor("#64748b"))
                if x_end + 32 < w:
                    p.drawText(int(x_end) + 5, wave_top + 13, "END")
        p.end()

        self._base_pixmap = pix
        self._base_pixmap_key = key

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)

        w = self.width()
        h = self.height()
        wave_top = RULER_HEIGHT
        wave_h = max(10, h - wave_top)

        if not self._audio or self._audio.duration_sec <= 0:
            painter.fillRect(0, 0, w, RULER_HEIGHT, QColor("#0d1320"))
            painter.fillRect(0, wave_top, w, wave_h, QColor("#090d16"))
            self._paint_empty_state(painter, w, h)
            return

        # Blit cached static waveform + ruler pixmap (<0.2ms!)
        self._ensure_base_pixmap(w, h)
        if self._base_pixmap is not None:
            painter.drawPixmap(0, 0, self._base_pixmap)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Existing phase regions + draggable fade curves
        for region in self._regions:
            self._paint_region(painter, region, wave_top, wave_h)

        # Active rubber-band region being drawn
        if self._drag_mode == "draw" and self._brush_phase is not None:
            start = min(self._drag_anchor_sec, self._drag_current_sec)
            end = max(self._drag_anchor_sec, self._drag_current_sec)
            if end - start > 0.01:
                preview = PhaseRegion(
                    id="__preview__",
                    audio_id=self._audio.id,
                    phase=self._brush_phase,
                    role=self._brush_role,
                    start_sec=start,
                    end_sec=end,
                )
                self._paint_region(painter, preview, wave_top, wave_h, is_preview=True)

        # Audio Edit Selection overlay (if active)
        if self._audio_selection is not None:
            self._paint_audio_selection(painter, self._audio_selection[0], self._audio_selection[1], wave_top, wave_h)

        # Playhead line & ruler handle
        self._paint_playhead(painter, h)

        # Outer border
        painter.setPen(QPen(QColor("#1e293b"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(0, 0, w - 1, h - 1)

    def _paint_empty_state(self, painter: QPainter, w: int, h: int) -> None:
        painter.setPen(QPen(QColor("#1e293b"), 1))
        painter.drawRect(0, 0, w - 1, h - 1)

        painter.setPen(QColor("#64748b"))
        title_font = QFont("Inter", 13, QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.drawText(
            QRectF(0, h * 0.36, w, 28),
            Qt.AlignmentFlag.AlignCenter,
            "Drop MP3 / WAV / OGG / FLAC files here, or click '+ Add Audio'",
        )

        sub_font = QFont("Inter", 10)
        painter.setFont(sub_font)
        painter.setPen(QColor("#475569"))
        painter.drawText(
            QRectF(0, h * 0.36 + 32, w, 24),
            Qt.AlignmentFlag.AlignCenter,
            "You can add multiple songs and paint Setup, Control, Anticipation, Assault, or Menu phases across them.",
        )

    def _paint_ruler(self, painter: QPainter, w: int, wave_top: int, h: int) -> None:
        span = max(0.05, self._view_end - self._view_start)
        # Pick clean step spacing targeting ~95 px per major tick
        raw_step = span / max(1.0, w / 95.0)
        nice_steps = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0]
        step = nice_steps[-1]
        for candidate in nice_steps:
            if candidate >= raw_step:
                step = candidate
                break

        first_tick = math.floor(self._view_start / step) * step
        font = QFont("JetBrains Mono", 8)
        painter.setFont(font)

        tick = first_tick
        while tick <= self._view_end + step * 0.01:
            x = self._sec_to_x(tick)
            if -20 <= x <= w + 20:
                # Subtle vertical grid line in waveform area
                painter.setPen(QPen(QColor(30, 41, 59, 85), 1))
                painter.drawLine(int(x), wave_top, int(x), h)

                # Major tick in ruler
                painter.setPen(QPen(QColor("#475569"), 1))
                painter.drawLine(int(x), wave_top - 8, int(x), wave_top)

                label = format_time(tick, include_ms=(step < 1.0))
                if step < 1.0:
                    label = label[:-2]  # MM:SS.d
                painter.setPen(QColor("#94a3b8"))
                painter.drawText(int(x) + 4, wave_top - 10, label)

            # Minor half-tick
            half_x = self._sec_to_x(tick + step * 0.5)
            if 0 <= half_x <= w:
                painter.setPen(QPen(QColor("#334155"), 1))
                painter.drawLine(int(half_x), wave_top - 4, int(half_x), wave_top)

            tick += step

    def _paint_waveform(self, painter: QPainter, w: int, wave_top: int, wave_h: int) -> None:
        if not self._audio or self._audio.duration_sec <= 0:
            return
        vis_start = max(0.0, self._view_start)
        vis_end = min(self._audio.duration_sec, self._view_end)
        if vis_end <= vis_start:
            return

        ax1 = max(0.0, self._sec_to_x(vis_start))
        ax2 = min(float(w), self._sec_to_x(vis_end))
        audio_w = max(1.0, ax2 - ax1)
        cols = max(32, int(round(audio_w)) // 2)

        self._ensure_slice_peaks(vis_start, vis_end, cols)
        if self._cached_min is None or self._cached_min.size == 0:
            return

        mid_y = wave_top + wave_h * 0.5
        amp = wave_h * 0.44
        n = self._cached_min.size
        step_x = audio_w / float(n)
        pen_w = max(1.0, step_x)

        xs = ax1 + (np.arange(n, dtype=np.float64) + 0.5) * step_x
        y_top = mid_y - self._cached_max * amp
        y_bot = mid_y - self._cached_min * amp
        r_top = mid_y - self._cached_rms * amp
        r_bot = mid_y + self._cached_rms * amp

        peak_lines = [QLineF(x, yt, x, yb) for x, yt, yb in zip(xs.tolist(), y_top.tolist(), y_bot.tolist())]
        rms_lines = [QLineF(x, rt, x, rb) for x, rt, rb in zip(xs.tolist(), r_top.tolist(), r_bot.tolist())]

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        peak_grad = QLinearGradient(0, wave_top, 0, wave_top + wave_h)
        peak_grad.setColorAt(0.0, QColor(56, 189, 248, 185))
        peak_grad.setColorAt(0.5, QColor(14, 165, 233, 215))
        peak_grad.setColorAt(1.0, QColor(56, 189, 248, 185))
        painter.setPen(QPen(QBrush(peak_grad), pen_w))
        painter.drawLines(peak_lines)

        painter.setPen(QPen(QColor(186, 230, 253, 130), pen_w))
        painter.drawLines(rms_lines)
        painter.restore()

    def _paint_region(
        self,
        painter: QPainter,
        region: PhaseRegion,
        wave_top: int,
        wave_h: int,
        is_preview: bool = False,
    ) -> None:
        x1 = self._sec_to_x(region.start_sec)
        x2 = self._sec_to_x(region.end_sec)
        if x2 < 0 or x1 > self.width():
            return

        draw_x1 = max(0.0, x1)
        draw_x2 = min(float(self.width()), x2)
        rect_w = max(2.0, draw_x2 - draw_x1)

        info = PHASE_INFO[region.phase]
        base = QColor(info.color_hex)
        is_selected = region.id == self._selected_region_id

        # Region fill
        fill = QColor(base)
        fill.setAlpha(95 if is_selected else (75 if is_preview else 58))
        region_rect = QRectF(draw_x1, wave_top + 1, rect_w, wave_h - 2)
        painter.fillRect(region_rect, fill)

        # Diagonal hatch overlay for INTRO (start_source) regions so they stand out visually
        if region.role == RegionRole.INTRO:
            hatch_color = QColor(base)
            hatch_color.setAlpha(90)
            painter.fillRect(region_rect, QBrush(hatch_color, Qt.BrushStyle.BDiagPattern))

        # Top header bar inside region (offset Intro slightly if overlapping a Loop)
        pill_h = 20.0
        pill_y = wave_top + (22.0 if region.role == RegionRole.INTRO else 1.0)
        header_color = QColor(base)
        header_color.setAlpha(220 if is_selected else 175)
        pill_rect = QRectF(draw_x1, pill_y, rect_w, pill_h)
        painter.fillRect(pill_rect, header_color)

        # Label text clipped cleanly inside the pill
        role_tag = " · INTRO" if region.role == RegionRole.INTRO else ""
        dur_tag = f" ({region.duration:.1f}s)" if rect_w > 115 else ""
        label = f"{info.short_label.upper()}{role_tag}{dur_tag}"
        painter.save()
        painter.setClipRect(pill_rect.adjusted(2, 0, -2, 0))
        painter.setFont(QFont("Inter", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#090d16"))
        painter.drawText(
            QRectF(draw_x1 + 5, pill_y, max(0.0, rect_w - 8), pill_h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            label,
        )
        painter.restore()

        # Crisp left & right boundary lines
        edge_color = QColor(base).lighter(135) if is_selected else QColor(base)
        edge_pen = QPen(edge_color, 2.5 if is_selected else 1.5)
        if is_preview:
            edge_pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(edge_pen)
        if 0 <= x1 <= self.width():
            painter.drawLine(QPointF(x1, wave_top + 1), QPointF(x1, wave_top + wave_h - 1))
        if 0 <= x2 <= self.width():
            painter.drawLine(QPointF(x2, wave_top + 1), QPointF(x2, wave_top + wave_h - 1))

        # Bottom selection bar + small grip pills when selected
        if is_selected:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(edge_color)
            painter.drawRect(QRectF(draw_x1, wave_top + wave_h - 3, rect_w, 3))
            handle_y = wave_top + wave_h * 0.5 - 14
            if 0 <= x1 <= self.width():
                painter.drawRoundedRect(QRectF(x1 - 3, handle_y, 6, 28), 2, 2)
            if 0 <= x2 <= self.width():
                painter.drawRoundedRect(QRectF(x2 - 3, handle_y, 6, 28), 2, 2)

        # Draggable Fade-In & Fade-Out curves + corner diamond handles
        if not is_preview and (x2 - x1) >= 22:
            self._paint_region_fades(painter, region, x1, x2, wave_top, wave_h, base, is_selected)

    def _paint_region_fades(
        self,
        painter: QPainter,
        region: PhaseRegion,
        x1: float,
        x2: float,
        wave_top: int,
        wave_h: int,
        base: QColor,
        is_selected: bool,
    ) -> None:
        fi_x, fo_x, hy = self._fade_handle_positions(region)
        curve_top = hy
        curve_bot = float(wave_top + wave_h - 3)
        curve_h = max(10.0, curve_bot - curve_top)
        steps = 24

        shade_brush = QColor(5, 8, 15, 135)
        curve_pen = QPen(QColor("#f8fafc") if is_selected else QColor(base).lighter(145), 2.0 if is_selected else 1.5)

        # Fade-In curve & shaded attenuation mask
        if region.fade_in_ms > 0:
            fi_end_x = min(x2, self._sec_to_x(region.start_sec + region.fade_in_ms / 1000.0))
            if fi_end_x > x1 + 1.0:
                mask_path = QPainterPath()
                curve_path = QPainterPath()
                mask_path.moveTo(x1, curve_top)
                mask_path.lineTo(fi_end_x, curve_top)
                for i in range(steps, -1, -1):
                    t = i / float(steps)
                    px = x1 + t * (fi_end_x - x1)
                    py = curve_bot - evaluate_fade_curve(t, region.fade_curve) * curve_h
                    mask_path.lineTo(px, py)
                    if i == steps:
                        curve_path.moveTo(px, py)
                    else:
                        curve_path.lineTo(px, py)
                mask_path.closeSubpath()
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(shade_brush)
                painter.drawPath(mask_path)
                painter.setPen(curve_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(curve_path)

        # Fade-Out curve & shaded attenuation mask
        if region.fade_out_ms > 0:
            fo_start_x = max(x1, self._sec_to_x(region.end_sec - region.fade_out_ms / 1000.0))
            if x2 > fo_start_x + 1.0:
                mask_path = QPainterPath()
                curve_path = QPainterPath()
                mask_path.moveTo(fo_start_x, curve_top)
                mask_path.lineTo(x2, curve_top)
                for i in range(steps, -1, -1):
                    # t=1 at fo_start_x (full volume), t=0 at x2 (silent)
                    u = i / float(steps)  # 1 -> 0 along right-to-left
                    px = fo_start_x + u * (x2 - fo_start_x)
                    py = curve_bot - evaluate_fade_curve(1.0 - u, region.fade_curve) * curve_h
                    mask_path.lineTo(px, py)
                    if i == steps:
                        curve_path.moveTo(px, py)
                    else:
                        curve_path.lineTo(px, py)
                mask_path.closeSubpath()
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(shade_brush)
                painter.drawPath(mask_path)
                painter.setPen(curve_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(curve_path)

        # Corner draggable fade diamonds (visible on selected region or whenever fade > 0)
        show_fi = is_selected or region.fade_in_ms > 0
        show_fo = is_selected or region.fade_out_ms > 0
        r = 5.5 if is_selected else 4.0

        def _draw_diamond(cx: float, cy: float, active: bool) -> None:
            if cx < -10 or cx > self.width() + 10:
                return
            dia = QPolygonF(
                [
                    QPointF(cx, cy - r),
                    QPointF(cx + r, cy),
                    QPointF(cx, cy + r),
                    QPointF(cx - r, cy),
                ]
            )
            painter.setPen(QPen(QColor("#090d16"), 1.5))
            painter.setBrush(QColor("#ffffff") if active else QColor(base).lighter(140))
            painter.drawPolygon(dia)

        dragging_this = self._drag_region_id == region.id
        if show_fi:
            _draw_diamond(fi_x, hy, dragging_this and self._drag_mode == "fade_in")
        if show_fo:
            _draw_diamond(fo_x, hy, dragging_this and self._drag_mode == "fade_out")

        # Live numeric tooltip badge while dragging a fade handle
        if dragging_this and self._drag_mode in ("fade_in", "fade_out"):
            is_in = self._drag_mode == "fade_in"
            ms_val = region.fade_in_ms if is_in else region.fade_out_ms
            txt = f"Fade {'In' if is_in else 'Out'}: {ms_val} ms"
            tx = max(6.0, min(self.width() - 124.0, (fi_x if is_in else fo_x) - 55.0))
            ty = hy + 10.0
            badge = QRectF(tx, ty, 118.0, 20.0)
            painter.setPen(QPen(QColor("#38bdf8"), 1))
            painter.setBrush(QColor(15, 23, 42, 235))
            painter.drawRoundedRect(badge, 4.0, 4.0)
            painter.setFont(QFont("JetBrains Mono", 8, QFont.Weight.Bold))
            painter.setPen(QColor("#f8fafc"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, txt)

    def _paint_audio_selection(
        self,
        painter: QPainter,
        start_sec: float,
        end_sec: float,
        wave_top: int,
        wave_h: int,
    ) -> None:
        x1 = self._sec_to_x(start_sec)
        x2 = self._sec_to_x(end_sec)
        if x2 < 0 or x1 > self.width():
            return

        dx1 = max(0.0, x1)
        dx2 = min(float(self.width()), x2)
        rw = max(2.0, dx2 - dx1)

        sel_rect = QRectF(dx1, wave_top + 1, rw, wave_h - 2)
        painter.fillRect(sel_rect, QColor(248, 250, 252, 48))

        pen = QPen(QColor("#f8fafc"), 2.0, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(sel_rect)

        # Bottom label pill so it never clashes with top phase pills
        pill_h = 20.0
        pill_y = wave_top + wave_h - pill_h - 2
        pill_rect = QRectF(dx1, pill_y, rw, pill_h)
        painter.fillRect(pill_rect, QColor(15, 23, 42, 225))
        painter.save()
        painter.setClipRect(pill_rect.adjusted(2, 0, -2, 0))
        painter.setFont(QFont("Inter", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#38bdf8"))
        dur = end_sec - start_sec
        painter.drawText(
            QRectF(dx1 + 6, pill_y, max(0.0, rw - 10), pill_h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            f"✂ EDIT SLICE · DRAG TO MOVE  {format_time(start_sec, False)}–{format_time(end_sec, False)} ({dur:.2f}s)",
        )
        painter.restore()

        # Live ghost preview while dragging the audio slice (cyan on Track 1, violet when dropping onto Layer 2!)
        if self._drag_mode == "edit_sel_move" and self._sel_drag_new_start is not None:
            gs1 = self._sel_drag_new_start
            gs2 = gs1 + dur
            gx1 = max(0.0, self._sec_to_x(gs1))
            gx2 = min(float(self.width()), self._sec_to_x(gs2))
            gw = max(2.0, gx2 - gx1)
            if self._sel_drag_over_layer:
                badge_w = 185.0
                bx = max(6.0, min(self.width() - badge_w - 6.0, gx1 + 4.0))
                by = float(wave_top + wave_h - 32.0)
                badge = QRectF(bx, by, badge_w, 22.0)
                painter.setPen(QPen(QColor("#e879f9"), 1.5))
                painter.setBrush(QColor(46, 16, 77, 245))
                painter.drawRoundedRect(badge, 5.0, 5.0)
                painter.setFont(QFont("JetBrains Mono", 8, QFont.Weight.Bold))
                painter.setPen(QColor("#fae8ff"))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, f"⬇ DROP ON LAYER 2 ({format_time(gs1, False)})")
            else:
                ghost_rect = QRectF(gx1, wave_top + 1, gw, wave_h - 2)
                painter.fillRect(ghost_rect, QColor(56, 189, 248, 70))
                painter.setPen(QPen(QColor("#38bdf8"), 2.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(ghost_rect)

                drop_x = self._sec_to_x(gs1 if gs1 < start_sec else gs2)
                painter.setPen(QPen(QColor("#22d3ee"), 3.0))
                painter.drawLine(QPointF(drop_x, wave_top), QPointF(drop_x, wave_top + wave_h))

                badge_w = 156.0
                bx = max(6.0, min(self.width() - badge_w - 6.0, gx1 + 4.0))
                by = wave_top + 28.0
                badge = QRectF(bx, by, badge_w, 22.0)
                painter.setPen(QPen(QColor("#38bdf8"), 1.5))
                painter.setBrush(QColor(8, 47, 73, 240))
                painter.drawRoundedRect(badge, 5.0, 5.0)
                painter.setFont(QFont("JetBrains Mono", 8, QFont.Weight.Bold))
                painter.setPen(QColor("#e0f2fe"))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, f"⇄ DROP AT {format_time(gs1, False)}")

    def _paint_playhead(self, painter: QPainter, h: int) -> None:
        px = self._sec_to_x(self._playhead_sec)
        if px < -2 or px > self.width() + 2:
            return

        # Glow line
        painter.setPen(QPen(QColor(248, 250, 252, 70), 5))
        painter.drawLine(QPointF(px, RULER_HEIGHT), QPointF(px, h))

        painter.setPen(QPen(QColor("#f8fafc"), 1.8))
        painter.drawLine(QPointF(px, 0), QPointF(px, h))

        # Triangular scrubber cap in ruler
        tri = QPolygonF(
            [
                QPointF(px - 6, 0),
                QPointF(px + 6, 0),
                QPointF(px + 6, 9),
                QPointF(px, 16),
                QPointF(px - 6, 9),
            ]
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#38bdf8"))
        painter.drawPolygon(tri)
