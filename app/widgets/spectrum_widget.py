"""Real-time 48-bar FFT music visualizer widget with peak-hold caps and phase tinting."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import QWidget


class SpectrumVisualizerWidget(QWidget):
    """Smooth frequency-bar audio visualizer synced to playhead PCM analysis."""

    def __init__(self, num_bars: int = 48, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._num_bars = num_bars
        self._bars = np.zeros(num_bars, dtype=np.float32)
        self._peaks = np.zeros(num_bars, dtype=np.float32)
        self._accent = QColor("#38bdf8")
        self._track_label = "NO AUDIO LOADED"
        self._phase_label = ""
        self._is_playing = False
        self.setMinimumHeight(76)
        self.setMaximumHeight(96)

    def set_accent(
        self,
        hex_color: str,
        phase_label: str = "",
        track_label: str | None = None,
    ) -> None:
        new_color = QColor(hex_color)
        new_track = self._track_label if track_label is None else track_label
        if (
            new_color == self._accent
            and phase_label == self._phase_label
            and new_track == self._track_label
        ):
            return
        self._accent = new_color
        self._phase_label = phase_label
        self._track_label = new_track
        self.update()

    def update_spectrum(self, target_bars: np.ndarray | None, is_playing: bool) -> None:
        was_playing = self._is_playing
        self._is_playing = is_playing
        if target_bars is None or not is_playing or target_bars.size != self._num_bars:
            if not was_playing and float(self._peaks.max()) == 0.0 and float(self._bars.max()) == 0.0:
                return
            # Smooth gravity decay when paused/stopped
            self._bars *= 0.80
            self._peaks *= 0.90
            if float(self._peaks.max()) < 0.005:
                self._bars.fill(0.0)
                self._peaks.fill(0.0)
        else:
            # Fast attack, smooth release
            attack = np.maximum(target_bars, self._bars * 0.72 + target_bars * 0.28)
            self._bars = np.clip(attack, 0.0, 1.0)
            self._peaks = np.maximum(self._bars, self._peaks - 0.018)
            self._peaks = np.clip(self._peaks, 0.0, 1.0)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect()
        w = rect.width()
        h = rect.height()

        # Background card
        bg_grad = QLinearGradient(0, 0, 0, h)
        bg_grad.setColorAt(0.0, QColor("#0c1220"))
        bg_grad.setColorAt(1.0, QColor("#090d16"))
        painter.fillRect(rect, bg_grad)

        # Subtle horizontal grid lines
        grid_pen = QPen(QColor(30, 41, 59, 130))
        grid_pen.setWidth(1)
        painter.setPen(grid_pen)
        for frac in (0.25, 0.5, 0.75):
            y = int(h * frac)
            painter.drawLine(0, y, w, y)

        # Draw spectrum bars
        pad_x = 10.0
        pad_top = 18.0
        pad_bottom = 8.0
        usable_w = max(10.0, w - 2.0 * pad_x)
        usable_h = max(10.0, h - pad_top - pad_bottom)
        slot_w = usable_w / self._num_bars
        gap = max(2.0, slot_w * 0.24)
        bar_w = max(2.0, slot_w - gap)

        top_color = QColor(self._accent)
        top_color.setAlpha(240)
        mid_color = QColor(self._accent).darker(125)
        mid_color.setAlpha(210)
        low_color = QColor(self._accent).darker(230)
        low_color.setAlpha(150)

        bar_grad = QLinearGradient(0, pad_top, 0, h - pad_bottom)
        bar_grad.setColorAt(0.0, top_color)
        bar_grad.setColorAt(0.55, mid_color)
        bar_grad.setColorAt(1.0, low_color)

        peak_color = QColor(self._accent).lighter(145)
        peak_color.setAlpha(230)

        painter.setPen(Qt.PenStyle.NoPen)
        for i in range(self._num_bars):
            val = float(self._bars[i])
            peak = float(self._peaks[i])
            x = pad_x + i * slot_w + gap * 0.5
            bar_h = max(2.0, val * usable_h) if (val > 0.01 or self._is_playing) else 2.0
            y = h - pad_bottom - bar_h

            painter.setBrush(bar_grad if val > 0.01 else QColor(30, 41, 59, 150))
            painter.drawRoundedRect(QRectF(x, y, bar_w, bar_h), 2.0, 2.0)

            if peak > 0.03:
                peak_y = h - pad_bottom - peak * usable_h
                painter.setBrush(peak_color)
                painter.drawRoundedRect(QRectF(x, peak_y - 2.5, bar_w, 2.5), 1.0, 1.0)

        # Header label inside top-left & always-visible track filename top-right
        font = QFont("Inter", 8, QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(QColor("#64748b"))
        painter.drawText(10, 13, "SPECTRUM VISUALIZER")

        fm = painter.fontMetrics()
        max_track_w = max(80, w - 180)
        track_text = fm.elidedText(self._track_label.upper(), Qt.TextElideMode.ElideMiddle, max_track_w)
        tw = fm.horizontalAdvance(track_text)
        track_color = QColor("#cbd5e1") if self._track_label != "NO AUDIO LOADED" else QColor("#64748b")
        painter.setPen(track_color)
        painter.drawText(w - tw - 12, 13, track_text)

        # Active phase badge directly below the track filename when playing inside a phase
        if self._phase_label:
            phase_text = self._phase_label.upper()
            pw = fm.horizontalAdvance(phase_text)
            pill_w = pw + 12.0
            pill_h = 16.0
            pill_x = max(10.0, w - pill_w - 10.0)
            pill_y = 18.0
            pill_rect = QRectF(pill_x, pill_y, pill_w, pill_h)
            bg_pill = QColor(9, 13, 22, 205)
            border_pill = QColor(self._accent)
            border_pill.setAlpha(185)
            painter.setBrush(bg_pill)
            painter.setPen(QPen(border_pill, 1.0))
            painter.drawRoundedRect(pill_rect, 4.0, 4.0)
            painter.setPen(QColor(self._accent))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, phase_text)

        # Border
        painter.setPen(QPen(QColor("#1e293b"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect.adjusted(0, 0, -1, -1))
