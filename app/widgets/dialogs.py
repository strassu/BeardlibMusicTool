"""Helper dialogs for BeardLib XML preview and PAYDAY 2 music phase guide."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..exporter import ExportPlan
from ..models import ALL_PHASES, PHASE_INFO, format_time
from ..youtube_importer import (
    DOWNLOAD_FORMATS,
    download_audio_from_url,
    download_local_ytdlp,
    find_ytdlp,
    is_probably_youtube_url,
    validate_url,
)


class ExportPreviewDialog(QDialog):
    """Inspect generated BeardLib main.xml, loc/en.txt, and clip list before exporting."""

    def __init__(self, plan: ExportPlan, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("BeardLib Mod Export Preview")
        self.resize(740, 520)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        header = QLabel(f"Target mod_overrides folder: <b>{plan.mod_dir}</b>")
        header.setWordWrap(True)
        layout.addWidget(header)

        if plan.errors:
            err_lbl = QLabel(
                "<b>Errors (must fix before exporting):</b><br>• "
                + "<br>• ".join(plan.errors)
            )
            err_lbl.setWordWrap(True)
            err_lbl.setStyleSheet(
                "background:#3b141a; color:#fecaca; border:1px solid #991b1b; "
                "border-radius:6px; padding:8px;"
            )
            layout.addWidget(err_lbl)

        if plan.warnings:
            warn_lbl = QLabel(
                "<b>Notices:</b><br>• " + "<br>• ".join(plan.warnings)
            )
            warn_lbl.setWordWrap(True)
            warn_lbl.setStyleSheet(
                "background:#36280d; color:#fde68a; border:1px solid #92400e; "
                "border-radius:6px; padding:8px;"
            )
            layout.addWidget(warn_lbl)

        tabs = QTabWidget()
        mono = QFont("JetBrains Mono", 10)

        xml_edit = QPlainTextEdit()
        xml_edit.setReadOnly(True)
        xml_edit.setFont(mono)
        xml_edit.setPlainText(plan.main_xml or "(No XML generated due to errors)")
        tabs.addTab(xml_edit, "main.xml")

        loc_edit = QPlainTextEdit()
        loc_edit.setReadOnly(True)
        loc_edit.setFont(mono)
        loc_edit.setPlainText(plan.loc_json or "(No localization generated)")
        tabs.addTab(loc_edit, "loc/en.txt")

        clips_lines = []
        for c in plan.clips:
            clips_lines.append(
                f"sounds/{c.output_filename:<26} | {c.label:<26} | "
                f"{format_time(c.region.start_sec)} -> {format_time(c.region.end_sec)} "
                f"({c.region.duration:.2f}s) | src: {c.source_path}"
            )
        clips_edit = QPlainTextEdit()
        clips_edit.setReadOnly(True)
        clips_edit.setFont(mono)
        clips_edit.setPlainText("\n".join(clips_lines) or "(No audio clips planned)")
        tabs.addTab(clips_edit, f"Audio Clips ({len(plan.clips)})")

        layout.addWidget(tabs, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class PhaseGuideDialog(QDialog):
    """Quick reference explaining PAYDAY 2 BeardLib music phases and editor controls."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("PAYDAY 2 / BeardLib Music Phase Guide")
        self.resize(620, 500)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "<h3>PAYDAY 2 Heist Music Phases (BeardLib)</h3>"
            "<p style='color:#94a3b8'>Each custom heist track in PAYDAY 2 switches dynamically between "
            "4 core phases. You can place each phase on the <b>same</b> audio file or spread them across "
            "<b>multiple</b> audio files.</p>"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        for phase in ALL_PHASES:
            info = PHASE_INFO[phase]
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(8, 6, 8, 6)
            row.setStyleSheet(
                f"background:#111827; border:1px solid #1f2937; "
                f"border-left:4px solid {info.color_hex}; border-radius:6px;"
            )
            lbl = QLabel(
                f"<b style='color:{info.color_hex}'>{info.label}</b> "
                f"<span style='color:#64748b'>(BeardLib event: <code>{info.beardlib_event}</code>)</span><br>"
                f"<span style='color:#cbd5e1'>{info.description}</span>"
            )
            lbl.setWordWrap(True)
            row_layout.addWidget(lbl)
            layout.addWidget(row)

        tips = QLabel(
            "<h4>Loop vs Intro (Optional)</h4>"
            "<ul style='color:#cbd5e1'>"
            "<li><b>Main Loop (source)</b>: Plays repeatedly for the entire duration of that phase.</li>"
            "<li><b>Intro (start_source)</b>: Optional one-shot transition clip (e.g., an assault drop or "
            "control fade-out) that plays <i>once</i> right before the Main Loop begins.</li>"
            "<li><b>Multiple Loops</b>: Adding 2+ loops to the same phase (even from different files) "
            "automatically creates BeardLib randomized <code>&lt;track&gt;</code> variants!</li>"
            "</ul>"
            "<h4>Editor Shortcuts</h4>"
            "<p style='color:#94a3b8'>"
            "<b>V / 1</b>: Select mode &nbsp;|&nbsp; "
            "<b>E / 2</b>: Edit Audio (Cut/Move) mode &nbsp;|&nbsp; "
            "<b>3–7</b>: Phase brushes &nbsp;|&nbsp; "
            "<b>Esc</b>: Unselect all<br>"
            "<b>Space</b>: Play / Pause &nbsp;|&nbsp; "
            "<b>L</b>: Loop &nbsp;|&nbsp; "
            "<b>S</b>: Split / Cut at playhead &nbsp;|&nbsp; "
            "<b>[</b> / <b>]</b>: Set Start / End at playhead<br>"
            "<b>Ctrl+C / X / V</b>: Copy / Cut / Paste audio &nbsp;|&nbsp; "
            "<b>Ctrl+Z / Ctrl+Shift+Z</b>: Undo / Redo &nbsp;|&nbsp; "
            "<b>Delete</b>: Cut selection or delete region &nbsp;|&nbsp; "
            "<b>Wheel</b>: Zoom &nbsp;|&nbsp; <b>Shift+Wheel</b>: Pan"
            "</p>"
        )
        tips.setWordWrap(True)
        layout.addWidget(tips)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class _YtDlpInstallWorker(QThread):
    """Background worker to fetch standalone yt-dlp into tool_root/bin/yt-dlp."""

    progress = pyqtSignal(int, str)
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, tool_root: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tool_root = tool_root

    def run(self) -> None:
        try:
            dest = download_local_ytdlp(
                self._tool_root,
                progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
            )
            self.finished_ok.emit(str(dest))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class _YouTubeDownloadWorker(QThread):
    """Background worker to download and extract audio from a YouTube URL."""

    progress = pyqtSignal(int, str)
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        url: str,
        tool_root: Path,
        downloads_dir: Path,
        audio_format: str,
        no_playlist: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._url = url
        self._tool_root = tool_root
        self._downloads_dir = downloads_dir
        self._audio_format = audio_format
        self._no_playlist = no_playlist
        self._cancelled = False
        self._proc: Optional[subprocess.Popen] = None

    def cancel(self) -> None:
        self._cancelled = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def _set_proc(self, proc: Optional[subprocess.Popen]) -> None:
        self._proc = proc

    def run(self) -> None:
        try:
            path = download_audio_from_url(
                url=self._url,
                tool_root=self._tool_root,
                downloads_dir=self._downloads_dir,
                audio_format=self._audio_format,
                no_playlist=self._no_playlist,
                progress_callback=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_check=lambda: self._cancelled,
                process_callback=self._set_proc,
            )
            self.finished_ok.emit(str(path))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class YouTubeImportDialog(QDialog):
    """Dialog for downloading an audio track directly from a YouTube URL."""

    def __init__(
        self,
        tool_root: Path,
        downloads_dir: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tool_root = tool_root
        self._downloads_dir = downloads_dir
        self._dl_worker: Optional[_YouTubeDownloadWorker] = None
        self._install_worker: Optional[_YtDlpInstallWorker] = None
        self.downloaded_path: Optional[Path] = None

        self.setWindowTitle("Import Audio from YouTube")
        self.resize(560, 320)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "<b>Import Audio from YouTube URL</b><br>"
            "<span style='color:#94a3b8'>Paste a YouTube (or YouTube Music) link. "
            "Audio is extracted via <code>yt-dlp</code> + <code>FFmpeg</code> and saved into "
            "<code>downloads/</code> so your projects stay reproducible.</span>"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # yt-dlp availability banner
        self.ytdlp_banner = QFrame()
        banner_h = QHBoxLayout(self.ytdlp_banner)
        banner_h.setContentsMargins(10, 8, 10, 8)
        banner_h.setSpacing(8)
        self.ytdlp_status_lbl = QLabel("")
        self.ytdlp_status_lbl.setWordWrap(True)
        self.install_ytdlp_btn = QPushButton("Download yt-dlp Locally")
        self.install_ytdlp_btn.clicked.connect(self._install_local_ytdlp)
        banner_h.addWidget(self.ytdlp_status_lbl, 1)
        banner_h.addWidget(self.install_ytdlp_btn)
        layout.addWidget(self.ytdlp_banner)

        # URL input row
        url_row = QHBoxLayout()
        url_row.setSpacing(6)
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("https://www.youtube.com/watch?v=...  or  https://youtu.be/...")
        self.url_edit.returnPressed.connect(self._start_download)
        paste_btn = QPushButton("Paste")
        paste_btn.setFixedWidth(64)
        paste_btn.clicked.connect(self._paste_clipboard)
        url_row.addWidget(self.url_edit, 1)
        url_row.addWidget(paste_btn)
        layout.addLayout(url_row)

        # Options row
        opts_row = QHBoxLayout()
        opts_row.setSpacing(10)
        opts_row.addWidget(QLabel("Extract Format:"))
        self.format_combo = QComboBox()
        for fmt_code, fmt_label in DOWNLOAD_FORMATS:
            self.format_combo.addItem(fmt_label, fmt_code)
        opts_row.addWidget(self.format_combo, 1)
        layout.addLayout(opts_row)

        self.no_playlist_chk = QCheckBox("Single video only (ignore playlist parameter in URL)")
        self.no_playlist_chk.setChecked(True)
        layout.addWidget(self.no_playlist_chk)

        # Progress bar & status
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setObjectName("SubtleText")
        layout.addWidget(self.status_lbl)

        layout.addStretch(1)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        self.download_btn = QPushButton("Download & Import")
        self.download_btn.setObjectName("PrimaryButton")
        self.download_btn.clicked.connect(self._start_download)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.download_btn)
        layout.addLayout(btn_row)

        # Auto-fill clipboard if it already holds a YouTube URL
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clip_text = clipboard.text().strip()
            if is_probably_youtube_url(clip_text):
                self.url_edit.setText(clip_text)

        self._refresh_ytdlp_status()

    def _paste_clipboard(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            self.url_edit.setText(clipboard.text().strip())

    def _refresh_ytdlp_status(self) -> None:
        backend = find_ytdlp(self._tool_root)
        if backend is not None:
            self.ytdlp_banner.setStyleSheet(
                "QFrame { background:#0c241b; border:1px solid #166534; border-radius:6px; }"
            )
            self.ytdlp_status_lbl.setStyleSheet("color:#86efac; border:none; background:transparent;")
            self.ytdlp_status_lbl.setText(f"yt-dlp ready ({backend.source}): {backend.display_path}")
            self.install_ytdlp_btn.setVisible(False)
            self.download_btn.setEnabled(True)
        else:
            self.ytdlp_banner.setStyleSheet(
                "QFrame { background:#36280d; border:1px solid #92400e; border-radius:6px; }"
            )
            self.ytdlp_status_lbl.setStyleSheet("color:#fde68a; border:none; background:transparent;")
            self.ytdlp_status_lbl.setText(
                "yt-dlp is not installed yet. Click 'Download yt-dlp Locally' "
                "or install yt-dlp on your system PATH."
            )
            self.install_ytdlp_btn.setVisible(True)
            self.install_ytdlp_btn.setEnabled(True)
            self.download_btn.setEnabled(False)

    def _install_local_ytdlp(self) -> None:
        if self._install_worker and self._install_worker.isRunning():
            return
        self.install_ytdlp_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Downloading official yt-dlp binary...")

        self._install_worker = _YtDlpInstallWorker(self._tool_root, self)
        self._install_worker.progress.connect(self._on_progress)
        self._install_worker.finished_ok.connect(self._on_install_ok)
        self._install_worker.failed.connect(self._on_install_failed)
        self._install_worker.start()

    def _on_install_ok(self, dest_path: str) -> None:
        self.progress_bar.setVisible(False)
        self.status_lbl.setText(f"Installed yt-dlp to {dest_path}")
        self._refresh_ytdlp_status()

    def _on_install_failed(self, err: str) -> None:
        self.progress_bar.setVisible(False)
        self.install_ytdlp_btn.setEnabled(True)
        self.status_lbl.setText("Failed to download yt-dlp.")
        QMessageBox.critical(
            self,
            "yt-dlp Download Failed",
            f"Could not download yt-dlp automatically:\n\n{err}\n\n"
            "You can also install yt-dlp manually from https://github.com/yt-dlp/yt-dlp "
            "or via your OS package manager (e.g. winget/scoop on Windows, apt/dnf/pacman on Linux).",
        )

    def _start_download(self) -> None:
        if self._dl_worker and self._dl_worker.isRunning():
            return
        if find_ytdlp(self._tool_root) is None:
            QMessageBox.warning(
                self,
                "yt-dlp Required",
                "Install yt-dlp first by clicking 'Download yt-dlp Locally' or installing "
                "yt-dlp onto your system PATH.",
            )
            return
        try:
            url = validate_url(self.url_edit.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid URL", str(exc))
            return

        fmt = str(self.format_combo.currentData() or "flac")
        no_playlist = self.no_playlist_chk.isChecked()

        self._set_busy(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Starting download...")

        self._dl_worker = _YouTubeDownloadWorker(
            url=url,
            tool_root=self._tool_root,
            downloads_dir=self._downloads_dir,
            audio_format=fmt,
            no_playlist=no_playlist,
            parent=self,
        )
        self._dl_worker.progress.connect(self._on_progress)
        self._dl_worker.finished_ok.connect(self._on_download_ok)
        self._dl_worker.failed.connect(self._on_download_failed)
        self._dl_worker.start()

    def _set_busy(self, busy: bool) -> None:
        self.url_edit.setEnabled(not busy)
        self.format_combo.setEnabled(not busy)
        self.no_playlist_chk.setEnabled(not busy)
        self.download_btn.setEnabled(not busy and find_ytdlp(self._tool_root) is not None)

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        self.status_lbl.setText(msg)

    def _on_download_ok(self, filepath: str) -> None:
        self._set_busy(False)
        self.downloaded_path = Path(filepath)
        self.accept()

    def _on_download_failed(self, err: str) -> None:
        self._set_busy(False)
        self.progress_bar.setVisible(False)
        self.status_lbl.setText(err.splitlines()[0] if err else "Download failed.")
        if "cancelled" not in err.lower():
            QMessageBox.critical(self, "YouTube Import Failed", err)

    def _on_cancel_clicked(self) -> None:
        if self._dl_worker and self._dl_worker.isRunning():
            self.status_lbl.setText("Cancelling download...")
            self._dl_worker.cancel()
            self._dl_worker.wait(2500)
        self.reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._dl_worker and self._dl_worker.isRunning():
            self._dl_worker.cancel()
            self._dl_worker.wait(2500)
        super().closeEvent(event)
