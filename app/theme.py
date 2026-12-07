"""Dark studio / Crime.Net-inspired Qt theme for BeardLib Music Tool."""

from __future__ import annotations


DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #0b0f17;
    color: #e2e8f0;
    font-family: "Inter", "Segoe UI", "Noto Sans", sans-serif;
    font-size: 13px;
}

QWidget {
    color: #e2e8f0;
}

QSplitter::handle {
    background-color: #1e293b;
}
QSplitter::handle:horizontal {
    width: 2px;
}
QSplitter::handle:vertical {
    height: 2px;
}

QFrame#Card, QGroupBox {
    background-color: #111827;
    border: 1px solid #1f2937;
    border-radius: 8px;
}

QGroupBox {
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #94a3b8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: #cbd5e1;
    background-color: #111827;
}

QLabel#SectionTitle {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.8px;
    color: #94a3b8;
}

QLabel#SubtleText {
    color: #64748b;
    font-size: 12px;
}

QLabel#TimeReadout {
    font-family: "JetBrains Mono", "Fira Code", "Consolas", monospace;
    font-size: 12px;
    font-weight: 600;
    color: #38bdf8;
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 5px 8px;
}

QPushButton {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #273549;
    border-color: #475569;
}

QPushButton:pressed {
    background-color: #0f172a;
}

QPushButton:disabled {
    background-color: #141b28;
    color: #475569;
    border-color: #1e293b;
}

QPushButton:checked {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
}

QPushButton#PrimaryButton {
    background-color: #0ea5e9;
    color: #082f49;
    border: 1px solid #38bdf8;
    font-weight: 700;
    padding: 9px 16px;
    font-size: 14px;
}

QPushButton#PrimaryButton:hover {
    background-color: #38bdf8;
    color: #042f2e;
}

QPushButton#PrimaryButton:disabled {
    background-color: #1e293b;
    color: #475569;
    border-color: #334155;
}

QPushButton#DangerButton {
    background-color: #3b141a;
    color: #fca5a5;
    border: 1px solid #7f1d1d;
}

QPushButton#DangerButton:hover {
    background-color: #5c1922;
    border-color: #ef4444;
    color: #ffffff;
}

QPushButton#SmallIconBtn {
    padding: 4px 6px;
    font-size: 12px;
    border-radius: 5px;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {
    background-color: #0f172a;
    color: #f1f5f9;
    border: 1px solid #2a374b;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #0284c7;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {
    border-color: #38bdf8;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #0f172a;
    border: 1px solid #334155;
    selection-background-color: #0284c7;
}

QListWidget, QTreeWidget {
    background-color: #0d131f;
    border: 1px solid #1f2937;
    border-radius: 6px;
    outline: none;
    padding: 3px;
}

QListWidget::item {
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 6px 8px;
    margin: 2px 0;
}

QListWidget::item:selected {
    background-color: #17253b;
    border: 1px solid #38bdf8;
}

QListWidget::item:hover:!selected {
    background-color: #151e2e;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #38bdf8;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #e2e8f0;
    border: 2px solid #0ea5e9;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}

QProgressBar {
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 5px;
    text-align: center;
    color: #e2e8f0;
    height: 18px;
}

QProgressBar::chunk {
    background-color: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #0284c7, stop:1 #22d3ee
    );
    border-radius: 4px;
}

QScrollBar:horizontal, QScrollBar:vertical {
    background-color: #0b0f17;
    border: none;
    height: 10px;
    width: 10px;
}

QScrollBar::handle:horizontal, QScrollBar::handle:vertical {
    background-color: #334155;
    border-radius: 5px;
    min-width: 24px;
    min-height: 24px;
}

QScrollBar::handle:horizontal:hover, QScrollBar::handle:vertical:hover {
    background-color: #475569;
}

QScrollBar::add-line, QScrollBar::sub-line {
    width: 0px;
    height: 0px;
}

QStatusBar {
    background-color: #090d14;
    border-top: 1px solid #1e293b;
    color: #94a3b8;
}

QMenuBar {
    background-color: #090d14;
    border-bottom: 1px solid #1e293b;
}

QMenuBar::item:selected {
    background-color: #1e293b;
}

QMenu {
    background-color: #111827;
    border: 1px solid #334155;
}

QMenu::item:selected {
    background-color: #0284c7;
}

QToolTip {
    background-color: #1e293b;
    color: #f8fafc;
    border: 1px solid #475569;
    padding: 5px 8px;
    border-radius: 4px;
}
"""
