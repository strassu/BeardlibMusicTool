"""Main window for BeardLib Music Tool."""

from __future__ import annotations

import copy
import os
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from PyQt6.QtCore import QEvent, QMimeData, QTimer, QThread, QUrl, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QDesktopServices, QDragEnterEvent, QDropEvent, QKeySequence
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollBar,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .audio_editor import (
    adjust_regions_after_delete,
    adjust_regions_after_insert,
    adjust_regions_after_move,
    adjust_regions_after_trim,
    dedupe_edit_file,
    delete_range,
    extract_range,
    insert_clip,
    move_range,
    prune_unused_edits,
    render_overlay_mix,
    silence_range,
)
from .audio_engine import (
    DecodedAudio,
    check_ffmpeg_available,
    compute_spectrum_bars,
    decode_audio_for_analysis,
    find_nearest_zero_crossing,
)
from .exporter import ExportResult, build_export_plan, export_beardlib_mod
from .models import (
    ALL_PHASES,
    AudioFileEntry,
    FADE_CURVES,
    HEIST_PHASES,
    LOUDNESS_PRESETS,
    MusicPhase,
    OverlayClip,
    PHASE_INFO,
    PhaseRegion,
    ProjectState,
    RegionRole,
    SUPPORTED_AUDIO_EXTENSIONS,
    evaluate_region_fade_gain,
    format_time,
    slugify_track_id,
)
from .widgets.dialogs import ExportPreviewDialog, PhaseGuideDialog, YouTubeImportDialog
from .widgets.overlay_track_widget import (
    INTERNAL_AUDIO_DUR_MIME,
    INTERNAL_AUDIO_MIME,
    OverlayTrackWidget,
)
from .widgets.spectrum_widget import SpectrumVisualizerWidget
from .widgets.waveform_widget import WaveformEditorWidget


class DraggableAudioListWidget(QListWidget):
    """Audio Files list that allows dragging any loaded track onto Layer 2 (Overlay)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setDefaultDropAction(Qt.DropAction.CopyAction)

    def mimeData(self, items: list[QListWidgetItem]) -> QMimeData:  # noqa: N802
        mime = QMimeData()
        paths: list[str] = []
        first_dur: float = 0.0
        for item in items:
            path = item.data(Qt.ItemDataRole.UserRole + 1)
            if path:
                paths.append(str(path))
                if first_dur <= 0.0:
                    dur = item.data(Qt.ItemDataRole.UserRole + 2)
                    if isinstance(dur, (int, float)) and dur > 0:
                        first_dur = float(dur)
        if paths:
            mime.setData(INTERNAL_AUDIO_MIME, "\n".join(paths).encode("utf-8"))
            if first_dur > 0.0:
                mime.setData(INTERNAL_AUDIO_DUR_MIME, f"{first_dur:.3f}".encode("utf-8"))
            mime.setUrls([QUrl.fromLocalFile(p) for p in paths])
        return mime


class AudioDecodeWorker(QThread):
    """Background worker that decodes one or more audio files via FFmpeg."""

    file_decoded = pyqtSignal(str, object)  # filepath, DecodedAudio
    file_failed = pyqtSignal(str, str)  # filepath, error_msg
    all_done = pyqtSignal()

    def __init__(self, filepaths: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._filepaths = filepaths

    def run(self) -> None:
        for path in self._filepaths:
            try:
                decoded = decode_audio_for_analysis(path)
                self.file_decoded.emit(path, decoded)
            except Exception as exc:  # noqa: BLE001
                self.file_failed.emit(path, str(exc))
        self.all_done.emit()


class AudioEditWorker(QThread):
    """Background worker that executes a lossless FFmpeg audio edit and re-decodes PCM."""

    finished_ok = pyqtSignal(str, str, object)  # audio_id, new_path, DecodedAudio
    failed = pyqtSignal(str)

    def __init__(
        self,
        audio_id: str,
        edit_fn: Callable[[], Path],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._audio_id = audio_id
        self._edit_fn = edit_fn

    def run(self) -> None:
        try:
            new_path = self._edit_fn()
            new_path = dedupe_edit_file(new_path, prefix=f"edit_{self._audio_id}")
            decoded = decode_audio_for_analysis(str(new_path))
            self.finished_ok.emit(self._audio_id, str(new_path), decoded)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class OverlayDecodeWorker(QThread):
    """Background worker that decodes overview peaks for one or more Layer 2 overlay clips."""

    clip_decoded = pyqtSignal(str, object)  # clip_id, DecodedAudio
    clip_failed = pyqtSignal(str, str)  # clip_id, error
    all_done = pyqtSignal()

    def __init__(self, items: list[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items = items

    def run(self) -> None:
        for clip_id, path in self._items:
            try:
                decoded = decode_audio_for_analysis(path, num_bins=1200)
                self.clip_decoded.emit(clip_id, decoded)
            except Exception as exc:  # noqa: BLE001
                self.clip_failed.emit(clip_id, str(exc))
        self.all_done.emit()


class OverlayMixWorker(QThread):
    """Background worker that mixes base audio + Layer 2 overlays into a synced WAV preview."""

    finished_ok = pyqtSignal(int, str, str)  # generation, audio_id, wav_path
    failed = pyqtSignal(int, str)  # generation, error

    def __init__(
        self,
        generation: int,
        audio_id: str,
        base_path: str,
        overlays: list[OverlayClip],
        dst_wav: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._generation = generation
        self._audio_id = audio_id
        self._base_path = base_path
        self._overlays = list(overlays)
        self._dst_wav = dst_wav

    def run(self) -> None:
        try:
            out = render_overlay_mix(self._base_path, self._overlays, self._dst_wav)
            self.finished_ok.emit(self._generation, self._audio_id, str(out))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(self._generation, str(exc))


class ExportWorker(QThread):
    """Background worker that slices & encodes OGG files and writes BeardLib mod files."""

    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object)  # ExportResult
    failed = pyqtSignal(str)

    def __init__(
        self,
        project: ProjectState,
        default_output_dir: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._project = project
        self._default_output_dir = default_output_dir

    def run(self) -> None:
        try:
            result = export_beardlib_mod(
                self._project,
                self._default_output_dir,
                progress_callback=lambda cur, tot, msg: self.progress.emit(cur, tot, msg),
            )
            self.finished_ok.emit(result)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """BeardLib Music Tool main desktop GUI window."""

    def __init__(self, tool_root: Path) -> None:
        super().__init__()
        self._tool_root = tool_root
        self._default_output_dir = tool_root / "output"
        self._downloads_dir = tool_root / "downloads"
        self._edits_dir = tool_root / "edits"
        self._jsons_dir = tool_root / "jsons"
        self._default_output_dir.mkdir(parents=True, exist_ok=True)
        self._jsons_dir.mkdir(parents=True, exist_ok=True)
        # Reclaim orphaned working edits from previous unsaved sessions (protects all saved jsons/)
        prune_unused_edits(self._edits_dir, self._jsons_dir)

        self._project = ProjectState(output_dir=str(self._default_output_dir))
        self._project_filepath: Optional[Path] = None
        self._track_id_manually_edited = False

        self._active_audio_id: Optional[str] = None
        self._selected_region_id: Optional[str] = None
        self._updating_inspector = False
        self._updating_scrollbar = False
        self._pending_load_paths: dict[str, Optional[AudioFileEntry]] = {}
        self._workers: list[QThread] = []

        # Audio editing state: clipboard clip + undo/redo snapshots
        self._edit_rev_counter = 0
        self._clipboard_clip_path: Optional[Path] = None
        self._clipboard_clip_dur: float = 0.0
        self._undo_stack: list[dict] = []
        self._redo_stack: list[dict] = []
        self._pending_edit_post_fn: Optional[Callable[[], None]] = None
        self._pending_edit_target_pos: Optional[float] = None
        self._pending_edit_selection: Optional[tuple[float, float]] = None
        self._last_inspector_undo_at: float = 0.0
        self._last_inspector_undo_region: Optional[str] = None

        # Layer 2 (Overlay Track) state & debounced live preview mixer
        self._selected_overlay_id: Optional[str] = None
        self._layer_muted: bool = False
        self._overlay_mix_paths: dict[str, str] = {}  # audio_id -> rendered preview mix wav
        self._overlay_mix_gen: int = 0
        self._overlay_mix_timer = QTimer(self)
        self._overlay_mix_timer.setSingleShot(True)
        self._overlay_mix_timer.setInterval(180)
        self._overlay_mix_timer.timeout.connect(self._rebuild_active_overlay_mix)
        self._updating_overlay_controls = False

        # Playback sequence queue & interactive Heist Simulator state
        # Each queue item: (audio_id, start_sec, end_sec, should_loop, label)
        self._preview_queue: list[tuple[str, float, float, bool, str]] = []
        self._heist_sim_phase: Optional[MusicPhase] = None
        self._pending_seek_ms: Optional[int] = None
        self._pending_autoplay: bool = False
        self._awaiting_source_loading: bool = False
        self._swap_resume_gen: int = 0
        self._seek_guard_until: float = 0.0
        self._loop_selection_active: bool = False

        # QtMultimedia audio player
        self._master_volume: float = 0.85
        self._last_applied_audio_vol: float = -1.0
        self._last_readout_ms: int = -1
        self._audio_output = QAudioOutput(self)
        self._audio_output.setVolume(self._master_volume)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_output)
        self._player.playbackStateChanged.connect(self._on_playback_state_changed)
        self._player.mediaStatusChanged.connect(self._on_media_status_changed)
        self._player.errorOccurred.connect(self._on_player_error)

        # 60 FPS UI timer for playhead, loop boundary checking, and FFT spectrum visualizer
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(16)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start()

        self.setWindowTitle("BeardLib Music Tool — PAYDAY 2 Custom Soundtrack Maker")
        self.resize(1380, 840)
        self.setMinimumSize(1060, 680)
        self.setAcceptDrops(True)

        self._build_menu_bar()
        self._build_ui()
        self._setup_shortcuts()
        self._refresh_all_views()

        # Verify ffmpeg availability on startup
        ok, msg = check_ffmpeg_available()
        if not ok:
            QMessageBox.warning(self, "FFmpeg Not Found", msg)
            self.statusBar().showMessage(msg)
        else:
            self.statusBar().showMessage(
                "Ready — Drop MP3/WAV/OGG/FLAC files or click '+ Add Audio' to begin."
            )

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_menu_bar(self) -> None:
        mb = self.menuBar()

        file_menu = mb.addMenu("&File")
        add_act = QAction("&Add Audio Files...", self)
        add_act.setShortcut(QKeySequence("Ctrl+O"))
        add_act.triggered.connect(self._browse_add_audio)
        file_menu.addAction(add_act)

        yt_act = QAction("Import from &YouTube...", self)
        yt_act.setShortcut(QKeySequence("Ctrl+Y"))
        yt_act.triggered.connect(self._import_from_youtube)
        file_menu.addAction(yt_act)

        file_menu.addSeparator()

        open_proj_act = QAction("&Open Project...", self)
        open_proj_act.setShortcut(QKeySequence("Ctrl+Shift+O"))
        open_proj_act.triggered.connect(self._open_project)
        file_menu.addAction(open_proj_act)

        save_proj_act = QAction("&Save Project", self)
        save_proj_act.setShortcut(QKeySequence("Ctrl+S"))
        save_proj_act.triggered.connect(self._save_project)
        file_menu.addAction(save_proj_act)

        save_as_act = QAction("Save Project &As...", self)
        save_as_act.setShortcut(QKeySequence("Ctrl+Shift+S"))
        save_as_act.triggered.connect(self._save_project_as)
        file_menu.addAction(save_as_act)

        file_menu.addSeparator()

        open_out_act = QAction("Open Output Folder", self)
        open_out_act.triggered.connect(self._open_output_folder)
        file_menu.addAction(open_out_act)

        quit_act = QAction("&Quit", self)
        quit_act.setShortcut(QKeySequence("Ctrl+Q"))
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        edit_menu = mb.addMenu("&Edit")
        self.undo_act = QAction("&Undo", self)
        self.undo_act.setShortcut(QKeySequence("Ctrl+Z"))
        self.undo_act.triggered.connect(self._undo)
        edit_menu.addAction(self.undo_act)

        self.redo_act = QAction("&Redo", self)
        self.redo_act.setShortcut(QKeySequence("Ctrl+Shift+Z"))
        self.redo_act.triggered.connect(self._redo)
        edit_menu.addAction(self.redo_act)

        edit_menu.addSeparator()

        cut_cb_act = QAction("Cut Audio Selection to Clipboard", self)
        cut_cb_act.setShortcut(QKeySequence("Ctrl+X"))
        cut_cb_act.triggered.connect(self._cut_audio_selection_to_clipboard)
        edit_menu.addAction(cut_cb_act)

        copy_cb_act = QAction("Copy Audio Selection", self)
        copy_cb_act.setShortcut(QKeySequence("Ctrl+C"))
        copy_cb_act.triggered.connect(self._copy_audio_selection)
        edit_menu.addAction(copy_cb_act)

        paste_cb_act = QAction("Paste Audio Clip at Playhead", self)
        paste_cb_act.setShortcut(QKeySequence("Ctrl+V"))
        paste_cb_act.triggered.connect(self._paste_clipboard_at_playhead)
        edit_menu.addAction(paste_cb_act)

        edit_menu.addSeparator()

        cut_out_act = QAction("Cut Out / Ripple-Delete Selection", self)
        cut_out_act.triggered.connect(self._delete_audio_selection)
        edit_menu.addAction(cut_out_act)

        trim_act = QAction("Trim Audio to Selection", self)
        trim_act.triggered.connect(self._trim_audio_to_selection)
        edit_menu.addAction(trim_act)

        move_act = QAction("Move Audio Selection to Playhead", self)
        move_act.triggered.connect(self._move_audio_selection_to_playhead)
        edit_menu.addAction(move_act)

        split_reg_act = QAction("Split Region at Playhead\tS", self)
        split_reg_act.triggered.connect(self._split_selected_region_at_playhead)
        edit_menu.addAction(split_reg_act)

        select_all_act = QAction("Select Entire Track\tCtrl+A", self)
        select_all_act.triggered.connect(self._select_all_track)
        edit_menu.addAction(select_all_act)

        unselect_act = QAction("Unselect All\tEsc", self)
        unselect_act.triggered.connect(self._unselect_all)
        edit_menu.addAction(unselect_act)

        edit_menu.addSeparator()
        clean_cache_act = QAction("Clean Unused Edit Cache", self)
        clean_cache_act.triggered.connect(self._clean_unused_edit_cache)
        edit_menu.addAction(clean_cache_act)

        help_menu = mb.addMenu("&Help")
        guide_act = QAction("PAYDAY 2 Music Phases & Shortcuts Guide", self)
        guide_act.setShortcut(QKeySequence("F1"))
        guide_act.triggered.connect(self._show_phase_guide)
        help_menu.addAction(guide_act)

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(10, 8, 10, 8)
        root_layout.setSpacing(8)
        self.setCentralWidget(root)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root_layout.addWidget(splitter, 1)

        # ---- LEFT COLUMN: Audio Files + Phase Coverage ----
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)
        left_panel.setMinimumWidth(260)
        left_panel.setMaximumWidth(350)

        # Audio Sources Group
        files_box = QGroupBox("Audio Files (Multi-Track Sources)")
        files_layout = QVBoxLayout(files_box)
        files_layout.setSpacing(6)

        file_btn_row = QHBoxLayout()
        file_btn_row.setSpacing(5)
        self.add_audio_btn = QPushButton("+ Add Audio")
        self.add_audio_btn.clicked.connect(self._browse_add_audio)
        self.yt_import_btn = QPushButton("+ YouTube")
        self.yt_import_btn.setToolTip("Download & import audio directly from a YouTube URL (Ctrl+Y)")
        self.yt_import_btn.setStyleSheet(
            "QPushButton { background-color:#2c1418; color:#fda4af; border:1px solid #9f1239; font-weight:600; }"
            "QPushButton:hover { background-color:#4c1d24; border-color:#f43f5e; color:#ffffff; }"
        )
        self.yt_import_btn.clicked.connect(self._import_from_youtube)
        self.remove_audio_btn = QPushButton("✕")
        self.remove_audio_btn.setObjectName("DangerButton")
        self.remove_audio_btn.setFixedWidth(32)
        self.remove_audio_btn.setToolTip("Remove selected audio file")
        self.remove_audio_btn.clicked.connect(self._remove_selected_audio)
        file_btn_row.addWidget(self.add_audio_btn, 1)
        file_btn_row.addWidget(self.yt_import_btn, 1)
        file_btn_row.addWidget(self.remove_audio_btn)
        files_layout.addLayout(file_btn_row)

        self.audio_list = DraggableAudioListWidget()
        self.audio_list.setWordWrap(True)
        self.audio_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.audio_list.setToolTip(
            "Click a track to edit it, or drag any track onto Layer 2 below to overlay it."
        )
        self.audio_list.currentItemChanged.connect(self._on_audio_list_changed)
        self.audio_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.audio_list.customContextMenuRequested.connect(self._on_audio_list_context_menu)
        files_layout.addWidget(self.audio_list, 1)

        self.assign_whole_btn = QPushButton("Use Whole Selected File As Phase...")
        self.assign_whole_btn.setObjectName("SmallIconBtn")
        self.assign_whole_btn.clicked.connect(self._show_assign_whole_file_menu)
        files_layout.addWidget(self.assign_whole_btn)

        left_layout.addWidget(files_box, 1)

        # Phase Assignment Overview Group
        phases_box = QGroupBox("Heist / Menu Phase Assignments")
        phases_layout = QVBoxLayout(phases_box)
        phases_layout.setSpacing(6)

        self._phase_status_labels: dict[MusicPhase, QLabel] = {}
        self._phase_play_btns: dict[MusicPhase, QPushButton] = {}

        for phase in ALL_PHASES:
            info = PHASE_INFO[phase]
            row_frame = QFrame()
            row_frame.setStyleSheet(
                f"QFrame {{ background:#0d1320; border:1px solid #1e293b; "
                f"border-left:4px solid {info.color_hex}; border-radius:6px; }}"
            )
            row_frame.setToolTip(f"{info.label} (event: {info.beardlib_event})\n{info.description}")
            row_h = QHBoxLayout(row_frame)
            row_h.setContentsMargins(8, 5, 6, 5)
            row_h.setSpacing(6)

            text_col = QVBoxLayout()
            text_col.setSpacing(1)
            title_lbl = QLabel(f"<b style='color:{info.color_hex}'>{info.label}</b>")
            title_lbl.setStyleSheet("border:none; background:transparent;")
            status_lbl = QLabel("Unassigned")
            status_lbl.setWordWrap(True)
            status_lbl.setStyleSheet("color:#64748b; font-size:11px; border:none; background:transparent;")
            text_col.addWidget(title_lbl)
            text_col.addWidget(status_lbl)
            row_h.addLayout(text_col, 1)

            play_btn = QPushButton("▶")
            play_btn.setObjectName("SmallIconBtn")
            play_btn.setFixedWidth(30)
            play_btn.setToolTip(f"Preview {info.label} (Intro → Loop)")
            play_btn.clicked.connect(lambda checked=False, p=phase: self._preview_phase(p))
            row_h.addWidget(play_btn)

            self._phase_status_labels[phase] = status_lbl
            self._phase_play_btns[phase] = play_btn
            phases_layout.addWidget(row_frame)

        left_layout.addWidget(phases_box)
        splitter.addWidget(left_panel)

        # ---- CENTER COLUMN: Visualizer + Brush Toolbar + Waveform + Inspector ----
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(4, 0, 4, 0)
        center_layout.setSpacing(8)

        # Live Spectrum Visualizer
        self.spectrum_widget = SpectrumVisualizerWidget(num_bars=48)
        center_layout.addWidget(self.spectrum_widget)

        # Brush & Tool Strip
        brush_frame = QFrame()
        brush_frame.setObjectName("Card")
        brush_layout = QHBoxLayout(brush_frame)
        brush_layout.setContentsMargins(8, 6, 8, 6)
        brush_layout.setSpacing(5)

        self._brush_group = QButtonGroup(self)
        self._brush_group.setExclusive(True)

        self._brush_buttons: dict[Optional[MusicPhase], QPushButton] = {}

        sel_btn = QPushButton("Select (V)")
        sel_btn.setCheckable(True)
        sel_btn.setChecked(True)
        sel_btn.setToolTip("Select / Seek mode (Shortcut: V or 1). Click to seek, drag regions or fade corners.")
        self._brush_group.addButton(sel_btn)
        self._brush_buttons[None] = sel_btn
        sel_btn.clicked.connect(lambda: self._on_brush_changed())
        brush_layout.addWidget(sel_btn)

        self.edit_audio_btn = QPushButton("✂ Edit Audio (E)")
        self.edit_audio_btn.setCheckable(True)
        self.edit_audio_btn.setToolTip(
            "Audio Edit mode (Shortcut: E or 2). Drag anywhere on the waveform to select an audio slice "
            "to Cut Out, Trim, Copy, Paste, or Move."
        )
        self.edit_audio_btn.setStyleSheet(
            "QPushButton { border-color:#475569; color:#e2e8f0; font-weight:600; }"
            "QPushButton:checked { background-color:#f8fafc; color:#090d16; border-color:#f8fafc; }"
        )
        self._brush_group.addButton(self.edit_audio_btn)
        self.edit_audio_btn.clicked.connect(lambda: self._on_brush_changed())
        brush_layout.addWidget(self.edit_audio_btn)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.Shape.VLine)
        sep1.setStyleSheet("color:#1e293b;")
        brush_layout.addWidget(sep1)

        for phase in ALL_PHASES:
            info = PHASE_INFO[phase]
            btn = QPushButton(f"● {info.short_label}")
            btn.setCheckable(True)
            btn.setToolTip(
                f"Draw {info.label} region on waveform (BeardLib: {info.beardlib_event})\n"
                f"{info.description}"
            )
            btn.setStyleSheet(
                f"QPushButton {{ border-color:#334155; color:{info.color_hex}; font-weight:600; }}"
                f"QPushButton:checked {{ background-color:{info.color_hex}; color:#090d16; border-color:{info.color_hex}; }}"
            )
            self._brush_group.addButton(btn)
            self._brush_buttons[phase] = btn
            btn.clicked.connect(lambda: self._on_brush_changed())
            brush_layout.addWidget(btn)

        brush_layout.addStretch(1)

        role_lbl = QLabel("Draw as:")
        role_lbl.setObjectName("SubtleText")
        brush_layout.addWidget(role_lbl)

        self.brush_role_combo = QComboBox()
        self.brush_role_combo.addItem("Loop (source)", RegionRole.LOOP)
        self.brush_role_combo.addItem("Intro (start_source)", RegionRole.INTRO)
        self.brush_role_combo.setToolTip(
            "Loop: repeats during the phase. Intro: plays once right before the phase Loop starts."
        )
        self.brush_role_combo.currentIndexChanged.connect(lambda: self._on_brush_changed())
        brush_layout.addWidget(self.brush_role_combo)

        guide_btn = QPushButton("?")
        guide_btn.setObjectName("SmallIconBtn")
        guide_btn.setFixedWidth(30)
        guide_btn.setToolTip("PAYDAY 2 Phase Guide & Shortcuts (F1)")
        guide_btn.clicked.connect(self._show_phase_guide)
        brush_layout.addWidget(guide_btn)

        center_layout.addWidget(brush_frame)

        # Compact Audio Editing Bar (Cut, Trim, Copy/Paste, Move, Split, Undo/Redo)
        edit_bar = QFrame()
        edit_bar.setObjectName("Card")
        edit_layout = QHBoxLayout(edit_bar)
        edit_layout.setContentsMargins(8, 4, 8, 4)
        edit_layout.setSpacing(5)

        edit_lbl = QLabel("Audio Edit:")
        edit_lbl.setObjectName("SubtleText")
        edit_layout.addWidget(edit_lbl)

        self.btn_cut_out = QPushButton("✂ Cut Out")
        self.btn_cut_out.setObjectName("SmallIconBtn")
        self.btn_cut_out.setToolTip("Ripple-delete the selected audio range (removes it and joins cleanly)")
        self.btn_cut_out.clicked.connect(self._delete_audio_selection)
        edit_layout.addWidget(self.btn_cut_out)

        self.btn_trim = QPushButton("Trim")
        self.btn_trim.setObjectName("SmallIconBtn")
        self.btn_trim.setToolTip("Keep ONLY the selected audio range and discard the rest")
        self.btn_trim.clicked.connect(self._trim_audio_to_selection)
        edit_layout.addWidget(self.btn_trim)

        self.btn_copy_audio = QPushButton("Copy")
        self.btn_copy_audio.setObjectName("SmallIconBtn")
        self.btn_copy_audio.setToolTip("Copy selected audio slice to clipboard (Ctrl+C)")
        self.btn_copy_audio.clicked.connect(self._copy_audio_selection)
        edit_layout.addWidget(self.btn_copy_audio)

        self.btn_cut_audio = QPushButton("Cut")
        self.btn_cut_audio.setObjectName("SmallIconBtn")
        self.btn_cut_audio.setToolTip("Cut selected audio slice to clipboard (Ctrl+X)")
        self.btn_cut_audio.clicked.connect(self._cut_audio_selection_to_clipboard)
        edit_layout.addWidget(self.btn_cut_audio)

        self.btn_paste_audio = QPushButton("Paste @ Playhead")
        self.btn_paste_audio.setObjectName("SmallIconBtn")
        self.btn_paste_audio.setToolTip("Insert copied/cut audio slice at current playhead (Ctrl+V)")
        self.btn_paste_audio.clicked.connect(self._paste_clipboard_at_playhead)
        edit_layout.addWidget(self.btn_paste_audio)

        self.btn_move_audio = QPushButton("⇄ Move to Playhead")
        self.btn_move_audio.setObjectName("SmallIconBtn")
        self.btn_move_audio.setToolTip(
            "Move the selected audio slice directly to the current playhead timestamp"
        )
        self.btn_move_audio.clicked.connect(self._move_audio_selection_to_playhead)
        edit_layout.addWidget(self.btn_move_audio)

        self.btn_silence_audio = QPushButton("Silence")
        self.btn_silence_audio.setObjectName("SmallIconBtn")
        self.btn_silence_audio.setToolTip("Mute the selected audio range without changing track length")
        self.btn_silence_audio.clicked.connect(self._silence_audio_selection)
        edit_layout.addWidget(self.btn_silence_audio)

        sep_edit = QFrame()
        sep_edit.setFrameShape(QFrame.Shape.VLine)
        sep_edit.setStyleSheet("color:#1e293b;")
        edit_layout.addWidget(sep_edit)

        self.btn_split_region = QPushButton("Split Region")
        self.btn_split_region.setObjectName("SmallIconBtn")
        self.btn_split_region.setToolTip("Split the selected phase region into two at the playhead (S)")
        self.btn_split_region.clicked.connect(self._split_selected_region_at_playhead)
        edit_layout.addWidget(self.btn_split_region)

        edit_layout.addStretch(1)

        self.btn_undo = QPushButton("↶ Undo")
        self.btn_undo.setObjectName("SmallIconBtn")
        self.btn_undo.setToolTip("Undo last audio/region edit (Ctrl+Z)")
        self.btn_undo.clicked.connect(self._undo)
        edit_layout.addWidget(self.btn_undo)

        self.btn_redo = QPushButton("↷ Redo")
        self.btn_redo.setObjectName("SmallIconBtn")
        self.btn_redo.setToolTip("Redo (Ctrl+Shift+Z)")
        self.btn_redo.clicked.connect(self._redo)
        edit_layout.addWidget(self.btn_redo)

        center_layout.addWidget(edit_bar)

        # Waveform Editor + Pan Scrollbar
        wave_container = QWidget()
        wave_v = QVBoxLayout(wave_container)
        wave_v.setContentsMargins(0, 0, 0, 0)
        wave_v.setSpacing(3)

        self.waveform = WaveformEditorWidget()
        self.waveform.seek_requested.connect(self._on_waveform_seek)
        self.waveform.region_selected.connect(self._on_region_selected)
        self.waveform.region_created.connect(self._on_region_created)
        self.waveform.region_changed.connect(self._on_region_changed)
        self.waveform.region_fade_changed.connect(self._on_region_fade_changed)
        self.waveform.region_drag_started.connect(self._push_undo_snapshot)
        self.waveform.region_change_finished.connect(self._on_region_change_finished)
        self.waveform.region_delete_requested.connect(self._delete_region)
        self.waveform.region_play_requested.connect(self._play_and_loop_region)
        self.waveform.region_role_toggle_requested.connect(self._toggle_region_role)
        self.waveform.region_phase_change_requested.connect(self._change_region_phase)
        self.waveform.region_snap_requested.connect(self._snap_region_zero_crossing)
        self.waveform.region_duplicate_requested.connect(self._duplicate_region)
        self.waveform.region_split_requested.connect(self._split_region_at_playhead)
        self.waveform.selection_changed.connect(self._on_audio_selection_changed)
        self.waveform.selection_play_requested.connect(self._play_and_loop_selection)
        self.waveform.selection_cut_out_requested.connect(self._delete_audio_selection)
        self.waveform.selection_trim_requested.connect(self._trim_audio_to_selection)
        self.waveform.selection_copy_requested.connect(self._copy_audio_selection)
        self.waveform.selection_cut_clipboard_requested.connect(self._cut_audio_selection_to_clipboard)
        self.waveform.selection_move_to_playhead_requested.connect(self._move_audio_selection_to_playhead)
        self.waveform.selection_move_requested.connect(self._move_audio_slice)
        self.waveform.selection_silence_requested.connect(self._silence_audio_selection)
        self.waveform.view_range_changed.connect(self._on_waveform_view_changed)
        wave_v.addWidget(self.waveform, 3)

        # Compact Layer 2 (Overlay Track) Controls Bar
        layer_bar = QFrame()
        layer_bar.setObjectName("Card")
        layer_bar.setStyleSheet(
            "QFrame#Card { background-color:#130f22; border:1px solid #2e1f47; border-radius:6px; }"
        )
        layer_h = QHBoxLayout(layer_bar)
        layer_h.setContentsMargins(8, 3, 8, 3)
        layer_h.setSpacing(5)

        layer_title = QLabel("<b>LAYER 2 (OVERLAY)</b>")
        layer_title.setStyleSheet("color:#c084fc; font-size:11px; letter-spacing:0.6px;")
        layer_h.addWidget(layer_title)

        self.btn_layer_dup = QPushButton("Dup")
        self.btn_layer_dup.setObjectName("SmallIconBtn")
        self.btn_layer_dup.setToolTip("Duplicate selected overlay clip")
        self.btn_layer_dup.clicked.connect(
            lambda: self._selected_overlay_id and self._duplicate_overlay_clip(self._selected_overlay_id)
        )
        layer_h.addWidget(self.btn_layer_dup)

        self.btn_layer_mute_clip = QPushButton("Mute Clip")
        self.btn_layer_mute_clip.setObjectName("SmallIconBtn")
        self.btn_layer_mute_clip.setCheckable(True)
        self.btn_layer_mute_clip.setToolTip("Mute/unmute the selected overlay clip without stopping playback")
        self.btn_layer_mute_clip.clicked.connect(
            lambda: self._selected_overlay_id and self._toggle_overlay_clip_mute(self._selected_overlay_id)
        )
        layer_h.addWidget(self.btn_layer_mute_clip)

        ov_vol_lbl = QLabel("Vol:")
        ov_vol_lbl.setObjectName("SubtleText")
        layer_h.addWidget(ov_vol_lbl)

        self.ov_vol_spin = QDoubleSpinBox()
        self.ov_vol_spin.setRange(0.05, 2.5)
        self.ov_vol_spin.setSingleStep(0.05)
        self.ov_vol_spin.setValue(0.85)
        self.ov_vol_spin.setFixedWidth(68)
        self.ov_vol_spin.setToolTip("Volume multiplier for the selected Layer 2 overlay clip")
        self.ov_vol_spin.valueChanged.connect(self._on_overlay_vol_changed)
        layer_h.addWidget(self.ov_vol_spin)

        self.btn_layer_del_clip = QPushButton("✕")
        self.btn_layer_del_clip.setObjectName("DangerButton")
        self.btn_layer_del_clip.setFixedWidth(28)
        self.btn_layer_del_clip.setToolTip("Delete selected overlay clip")
        self.btn_layer_del_clip.clicked.connect(
            lambda: self._selected_overlay_id and self._delete_overlay_clip(self._selected_overlay_id)
        )
        layer_h.addWidget(self.btn_layer_del_clip)

        layer_h.addStretch(1)

        self.btn_layer_mute_all = QPushButton("Mute Layer")
        self.btn_layer_mute_all.setObjectName("SmallIconBtn")
        self.btn_layer_mute_all.setCheckable(True)
        self.btn_layer_mute_all.setToolTip("Mute entire Layer 2 to A/B compare with and without overlay")
        self.btn_layer_mute_all.toggled.connect(self._on_layer_mute_toggled)
        layer_h.addWidget(self.btn_layer_mute_all)

        self.btn_layer_toggle = QPushButton("▾")
        self.btn_layer_toggle.setObjectName("SmallIconBtn")
        self.btn_layer_toggle.setFixedWidth(26)
        self.btn_layer_toggle.setCheckable(True)
        self.btn_layer_toggle.setChecked(True)
        self.btn_layer_toggle.setToolTip("Show / Collapse Layer 2 overlay track")
        self.btn_layer_toggle.toggled.connect(self._on_layer_visibility_toggled)
        layer_h.addWidget(self.btn_layer_toggle)

        wave_v.addWidget(layer_bar)

        # Secondary Layer 2 Overlay Track View (synced 1:1 with Main Waveform!)
        self.overlay_track = OverlayTrackWidget()
        self.waveform.selection_drag_over_layer.connect(self.overlay_track.set_external_drop_preview)
        self.waveform.selection_drop_to_layer_requested.connect(self._drop_slice_to_layer)
        self.overlay_track.seek_requested.connect(self._on_waveform_seek)
        self.overlay_track.zoom_requested.connect(self.waveform.zoom_by)
        self.overlay_track.pan_requested.connect(self._on_overlay_pan_requested)
        self.overlay_track.clip_selected.connect(self._on_overlay_clip_selected)
        self.overlay_track.clip_drag_started.connect(self._push_undo_snapshot)
        self.overlay_track.clip_move_finished.connect(self._on_overlay_clip_moved)
        self.overlay_track.clip_delete_requested.connect(self._delete_overlay_clip)
        self.overlay_track.clip_duplicate_requested.connect(self._duplicate_overlay_clip)
        self.overlay_track.clip_mute_toggle_requested.connect(self._toggle_overlay_clip_mute)
        self.overlay_track.paste_at_requested.connect(self._paste_to_layer_at)
        self.overlay_track.add_file_at_requested.connect(self._browse_add_layer_file_at)
        self.overlay_track.files_dropped_at.connect(self._add_layer_files_at)
        wave_v.addWidget(self.overlay_track, 1)

        self.wave_scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self.wave_scrollbar.setRange(0, 0)
        self.wave_scrollbar.valueChanged.connect(self._on_scrollbar_moved)
        wave_v.addWidget(self.wave_scrollbar)

        center_layout.addWidget(wave_container, 1)

        # Transport & Zoom Bar
        transport_frame = QFrame()
        transport_frame.setObjectName("Card")
        transport_layout = QHBoxLayout(transport_frame)
        transport_layout.setContentsMargins(8, 6, 8, 6)
        transport_layout.setSpacing(6)

        self.play_btn = QPushButton("▶ Play")
        self.play_btn.setMinimumWidth(80)
        self.play_btn.clicked.connect(self._toggle_play_pause)
        transport_layout.addWidget(self.play_btn)

        self.stop_btn = QPushButton("■ Stop")
        self.stop_btn.clicked.connect(self._stop_playback)
        transport_layout.addWidget(self.stop_btn)

        self.loop_region_btn = QPushButton("↻ Loop")
        self.loop_region_btn.setCheckable(True)
        self.loop_region_btn.setToolTip("Loop the currently selected phase region (Shortcut: L)")
        transport_layout.addWidget(self.loop_region_btn)

        self.follow_playhead_btn = QPushButton("↦ Follow")
        self.follow_playhead_btn.setCheckable(True)
        self.follow_playhead_btn.setChecked(False)
        self.follow_playhead_btn.setToolTip(
            "Auto-scroll the waveform to follow the playhead when zoomed in (Shortcut: F)"
        )
        self.follow_playhead_btn.toggled.connect(self.waveform.set_follow_playhead)
        transport_layout.addWidget(self.follow_playhead_btn)

        self.heist_preview_btn = QPushButton("⚡ Heist Sim")
        self.heist_preview_btn.setCheckable(True)
        self.heist_preview_btn.setToolTip(
            "Interactive Heist Simulator: loops each phase naturally and lets you trigger "
            "Setup → Control → Anticipation → Assault transitions on demand."
        )
        self.heist_preview_btn.clicked.connect(self._toggle_heist_simulator)
        transport_layout.addWidget(self.heist_preview_btn)

        self.time_readout = QLabel("00:00.000 / 00:00.000")
        self.time_readout.setObjectName("TimeReadout")
        self.time_readout.setMinimumWidth(168)
        self.time_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        transport_layout.addWidget(self.time_readout)

        transport_layout.addStretch(1)

        zoom_out_btn = QPushButton("−")
        zoom_out_btn.setObjectName("SmallIconBtn")
        zoom_out_btn.setFixedWidth(28)
        zoom_out_btn.setToolTip("Zoom Out")
        zoom_out_btn.clicked.connect(lambda: self.waveform.zoom_by(1.35))
        zoom_in_btn = QPushButton("+")
        zoom_in_btn.setObjectName("SmallIconBtn")
        zoom_in_btn.setFixedWidth(28)
        zoom_in_btn.setToolTip("Zoom In")
        zoom_in_btn.clicked.connect(lambda: self.waveform.zoom_by(0.74))
        zoom_fit_btn = QPushButton("Fit")
        zoom_fit_btn.setObjectName("SmallIconBtn")
        zoom_fit_btn.setToolTip("Zoom to Fit Whole Track")
        zoom_fit_btn.clicked.connect(self.waveform.zoom_fit)

        transport_layout.addWidget(zoom_out_btn)
        transport_layout.addWidget(zoom_in_btn)
        transport_layout.addWidget(zoom_fit_btn)

        vol_lbl = QLabel("Vol")
        vol_lbl.setObjectName("SubtleText")
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(85)
        self.vol_slider.setFixedWidth(72)
        self.vol_slider.valueChanged.connect(self._on_master_volume_changed)
        transport_layout.addWidget(vol_lbl)
        transport_layout.addWidget(self.vol_slider)

        center_layout.addWidget(transport_frame)

        # Interactive Heist Simulator Strip (visible when Heist Sim is active)
        self.heist_sim_bar = QFrame()
        self.heist_sim_bar.setObjectName("Card")
        self.heist_sim_bar.setStyleSheet(
            "QFrame#Card { background-color:#0f172a; border:1px solid #0284c7; border-radius:8px; }"
        )
        sim_layout = QHBoxLayout(self.heist_sim_bar)
        sim_layout.setContentsMargins(10, 5, 10, 5)
        sim_layout.setSpacing(6)

        sim_title = QLabel("<b>HEIST SIM:</b>")
        sim_title.setStyleSheet("color:#38bdf8;")
        sim_layout.addWidget(sim_title)

        self._sim_phase_btns: dict[MusicPhase, QPushButton] = {}
        for idx, phase in enumerate(HEIST_PHASES):
            info = PHASE_INFO[phase]
            pbtn = QPushButton(info.short_label)
            pbtn.setObjectName("SmallIconBtn")
            pbtn.setCheckable(True)
            pbtn.setStyleSheet(
                f"QPushButton {{ border-color:#334155; color:{info.color_hex}; font-weight:600; }}"
                f"QPushButton:checked {{ background-color:{info.color_hex}; color:#090d16; border-color:{info.color_hex}; }}"
            )
            pbtn.clicked.connect(lambda checked=False, p=phase: self._heist_sim_jump(p))
            self._sim_phase_btns[phase] = pbtn
            sim_layout.addWidget(pbtn)
            if idx < len(HEIST_PHASES) - 1:
                arr = QLabel("→")
                arr.setObjectName("SubtleText")
                sim_layout.addWidget(arr)

        sim_layout.addStretch(1)

        self.sim_next_btn = QPushButton("Next Phase →")
        self.sim_next_btn.setObjectName("SmallIconBtn")
        self.sim_next_btn.setStyleSheet(
            "QPushButton { background-color:#0ea5e9; color:#082f49; border-color:#38bdf8; font-weight:700; padding:4px 10px; }"
            "QPushButton:hover { background-color:#38bdf8; }"
        )
        self.sim_next_btn.clicked.connect(self._heist_sim_next)
        sim_layout.addWidget(self.sim_next_btn)

        sim_exit_btn = QPushButton("Close")
        sim_exit_btn.setObjectName("SmallIconBtn")
        sim_exit_btn.clicked.connect(self._exit_heist_simulator)
        sim_layout.addWidget(sim_exit_btn)

        self.heist_sim_bar.setVisible(False)
        center_layout.addWidget(self.heist_sim_bar)

        # Selected Region Inspector
        self.inspector_box = QGroupBox("Selected Phase Region Inspector")
        insp_grid = QGridLayout(self.inspector_box)
        insp_grid.setHorizontalSpacing(10)
        insp_grid.setVerticalSpacing(6)

        self.insp_phase_combo = QComboBox()
        for p in ALL_PHASES:
            self.insp_phase_combo.addItem(PHASE_INFO[p].label, p)
        self.insp_phase_combo.currentIndexChanged.connect(self._on_inspector_edited)

        self.insp_role_combo = QComboBox()
        self.insp_role_combo.addItem("Main Loop (source)", RegionRole.LOOP)
        self.insp_role_combo.addItem("Intro (start_source)", RegionRole.INTRO)
        self.insp_role_combo.currentIndexChanged.connect(self._on_inspector_edited)

        self.insp_start_spin = QDoubleSpinBox()
        self.insp_start_spin.setDecimals(3)
        self.insp_start_spin.setSingleStep(0.1)
        self.insp_start_spin.setSuffix(" s")
        self.insp_start_spin.setRange(0.0, 99999.0)
        self.insp_start_spin.valueChanged.connect(self._on_inspector_edited)

        self.insp_end_spin = QDoubleSpinBox()
        self.insp_end_spin.setDecimals(3)
        self.insp_end_spin.setSingleStep(0.1)
        self.insp_end_spin.setSuffix(" s")
        self.insp_end_spin.setRange(0.0, 99999.0)
        self.insp_end_spin.valueChanged.connect(self._on_inspector_edited)

        self.insp_set_start_btn = QPushButton("[ Set Start")
        self.insp_set_start_btn.setObjectName("SmallIconBtn")
        self.insp_set_start_btn.setToolTip("Set region start to current playhead (Shortcut: [)")
        self.insp_set_start_btn.clicked.connect(self._set_selected_start_to_playhead)

        self.insp_set_end_btn = QPushButton("Set End ]")
        self.insp_set_end_btn.setObjectName("SmallIconBtn")
        self.insp_set_end_btn.setToolTip("Set region end to current playhead (Shortcut: ])")
        self.insp_set_end_btn.clicked.connect(self._set_selected_end_to_playhead)

        self.insp_dur_lbl = QLabel("Duration: —")
        self.insp_dur_lbl.setObjectName("SubtleText")

        self.insp_fade_in = QSpinBox()
        self.insp_fade_in.setRange(0, 60000)
        self.insp_fade_in.setSingleStep(50)
        self.insp_fade_in.setSuffix(" ms")
        self.insp_fade_in.setToolTip("Fade-in duration (also draggable via the top-left corner diamond on the waveform).")
        self.insp_fade_in.valueChanged.connect(self._on_inspector_edited)

        self.insp_fade_out = QSpinBox()
        self.insp_fade_out.setRange(0, 60000)
        self.insp_fade_out.setSingleStep(50)
        self.insp_fade_out.setSuffix(" ms")
        self.insp_fade_out.setToolTip("Fade-out duration (also draggable via the top-right corner diamond on the waveform).")
        self.insp_fade_out.valueChanged.connect(self._on_inspector_edited)

        self.insp_fade_curve = QComboBox()
        for c_code, c_label in FADE_CURVES:
            self.insp_fade_curve.addItem(c_label, c_code)
        self.insp_fade_curve.setToolTip("Shape of the fade-in / fade-out curve (heard live & matched in FFmpeg export).")
        self.insp_fade_curve.currentIndexChanged.connect(self._on_inspector_edited)

        self.insp_vol = QDoubleSpinBox()
        self.insp_vol.setRange(0.1, 2.5)
        self.insp_vol.setSingleStep(0.05)
        self.insp_vol.setValue(1.0)
        self.insp_vol.setToolTip("Per-clip volume multiplier baked during export.")
        self.insp_vol.valueChanged.connect(self._on_inspector_edited)

        self.insp_weight = QSpinBox()
        self.insp_weight.setRange(1, 100)
        self.insp_weight.setValue(1)
        self.insp_weight.setToolTip("Random selection weight when a phase has 2+ loops.")
        self.insp_weight.valueChanged.connect(self._on_inspector_edited)

        self.insp_snap_btn = QPushButton("Snap Zero-Cross")
        self.insp_snap_btn.setObjectName("SmallIconBtn")
        self.insp_snap_btn.setToolTip("Snap start & end to nearest zero-crossing to eliminate loop clicks")
        self.insp_snap_btn.clicked.connect(
            lambda: self._selected_region_id and self._snap_region_zero_crossing(self._selected_region_id)
        )

        self.insp_delete_btn = QPushButton("Delete Region")
        self.insp_delete_btn.setObjectName("DangerButton")
        self.insp_delete_btn.clicked.connect(
            lambda: self._selected_region_id and self._delete_region(self._selected_region_id)
        )

        # Row 0
        insp_grid.addWidget(QLabel("Phase:"), 0, 0)
        insp_grid.addWidget(self.insp_phase_combo, 0, 1)
        insp_grid.addWidget(QLabel("Role:"), 0, 2)
        insp_grid.addWidget(self.insp_role_combo, 0, 3)
        insp_grid.addWidget(QLabel("Start:"), 0, 4)
        insp_grid.addWidget(self.insp_start_spin, 0, 5)
        insp_grid.addWidget(self.insp_set_start_btn, 0, 6)

        # Row 1
        insp_grid.addWidget(QLabel("Fade In:"), 1, 0)
        insp_grid.addWidget(self.insp_fade_in, 1, 1)
        insp_grid.addWidget(QLabel("Fade Out:"), 1, 2)
        insp_grid.addWidget(self.insp_fade_out, 1, 3)
        insp_grid.addWidget(QLabel("End:"), 1, 4)
        insp_grid.addWidget(self.insp_end_spin, 1, 5)
        insp_grid.addWidget(self.insp_set_end_btn, 1, 6)

        # Row 2
        insp_grid.addWidget(QLabel("Curve:"), 2, 0)
        insp_grid.addWidget(self.insp_fade_curve, 2, 1)
        insp_grid.addWidget(QLabel("Clip Vol:"), 2, 2)
        insp_grid.addWidget(self.insp_vol, 2, 3)
        insp_grid.addWidget(QLabel("Weight:"), 2, 4)
        insp_grid.addWidget(self.insp_weight, 2, 5)
        insp_grid.addWidget(self.insp_delete_btn, 2, 6)

        # Row 3 (compact utility footer)
        insp_grid.addWidget(self.insp_dur_lbl, 3, 0, 1, 4)
        insp_grid.addWidget(self.insp_snap_btn, 3, 4, 1, 3)

        center_layout.addWidget(self.inspector_box)
        splitter.addWidget(center_panel)

        # ---- RIGHT COLUMN: Mod Settings & BeardLib Export ----
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(8)
        right_panel.setMinimumWidth(265)
        right_panel.setMaximumWidth(340)

        mod_box = QGroupBox("BeardLib Mod Settings")
        mod_v = QVBoxLayout(mod_box)
        mod_v.setSpacing(6)

        proj_row = QHBoxLayout()
        proj_row.setSpacing(6)
        open_proj_btn = QPushButton("Open Project")
        open_proj_btn.setObjectName("SmallIconBtn")
        open_proj_btn.setToolTip("Open a saved .json project from jsons/ (Ctrl+Shift+O)")
        open_proj_btn.clicked.connect(self._open_project)
        save_proj_btn = QPushButton("Save Project")
        save_proj_btn.setObjectName("SmallIconBtn")
        save_proj_btn.setToolTip("Save current project to jsons/ (Ctrl+S)")
        save_proj_btn.clicked.connect(self._save_project)
        proj_row.addWidget(open_proj_btn, 1)
        proj_row.addWidget(save_proj_btn, 1)
        mod_v.addLayout(proj_row)

        mod_v.addWidget(QLabel("Mod / Jukebox Display Name:"))
        self.mod_name_edit = QLineEdit(self._project.mod_name)
        self.mod_name_edit.setPlaceholderText("e.g. Razormind Remix")
        self.mod_name_edit.textChanged.connect(self._on_mod_name_changed)
        mod_v.addWidget(self.mod_name_edit)

        mod_v.addWidget(QLabel("BeardLib Track ID:"))
        self.track_id_edit = QLineEdit(self._project.track_id)
        self.track_id_edit.setPlaceholderText("e.g. razormind_remix")
        self.track_id_edit.textEdited.connect(self._on_track_id_manually_edited)
        self.track_id_edit.textChanged.connect(self._on_track_id_changed)
        mod_v.addWidget(self.track_id_edit)

        vol_q_row = QHBoxLayout()
        vol_q_row.setSpacing(8)
        vol_col = QVBoxLayout()
        vol_col.setSpacing(2)
        vol_col.addWidget(QLabel("Track Volume:"))
        self.global_vol_spin = QDoubleSpinBox()
        self.global_vol_spin.setRange(0.1, 3.0)
        self.global_vol_spin.setSingleStep(0.05)
        self.global_vol_spin.setValue(self._project.global_volume)
        self.global_vol_spin.setToolTip(
            "Overall volume multiplier baked into exported .ogg clips (with safety limiter)."
        )
        self.global_vol_spin.valueChanged.connect(
            lambda v: setattr(self._project, "global_volume", float(v))
        )
        vol_col.addWidget(self.global_vol_spin)

        q_col = QVBoxLayout()
        q_col.setSpacing(2)
        q_col.addWidget(QLabel("OGG Quality (1-10):"))
        self.ogg_quality_spin = QSpinBox()
        self.ogg_quality_spin.setRange(1, 10)
        self.ogg_quality_spin.setValue(self._project.ogg_quality)
        self.ogg_quality_spin.setToolTip("Ogg Vorbis quality (6-8 recommended for PAYDAY 2).")
        self.ogg_quality_spin.valueChanged.connect(
            lambda q: setattr(self._project, "ogg_quality", int(q))
        )
        q_col.addWidget(self.ogg_quality_spin)

        vol_q_row.addLayout(vol_col, 1)
        vol_q_row.addLayout(q_col, 1)
        mod_v.addLayout(vol_q_row)

        mod_v.addWidget(QLabel("In-Game Loudness Normalization:"))
        self.loudness_combo = QComboBox()
        for lufs_val, lufs_label in LOUDNESS_PRESETS:
            self.loudness_combo.addItem(lufs_label, lufs_val)
        self.loudness_combo.setToolTip(
            "Normalizes quiet YouTube/music files up to official PAYDAY 2 OST loudness "
            "with a transparent true-peak limiter (prevents clipping)."
        )
        self.loudness_combo.currentIndexChanged.connect(self._on_loudness_changed)
        mod_v.addWidget(self.loudness_combo)

        mod_v.addWidget(QLabel("Output Folder:"))
        out_row = QHBoxLayout()
        out_row.setSpacing(4)
        self.output_dir_edit = QLineEdit(self._project.output_dir)
        self.output_dir_edit.textChanged.connect(
            lambda t: setattr(self._project, "output_dir", t.strip())
        )
        browse_out_btn = QPushButton("...")
        browse_out_btn.setObjectName("SmallIconBtn")
        browse_out_btn.setFixedWidth(30)
        browse_out_btn.clicked.connect(self._browse_output_dir)
        out_row.addWidget(self.output_dir_edit, 1)
        out_row.addWidget(browse_out_btn)
        mod_v.addLayout(out_row)

        right_layout.addWidget(mod_box)

        # Regions list for quick navigation across ALL files
        all_regions_box = QGroupBox("All Configured Regions")
        all_reg_layout = QVBoxLayout(all_regions_box)
        all_reg_layout.setSpacing(4)

        self.all_regions_list = QListWidget()
        self.all_regions_list.itemClicked.connect(self._on_all_regions_clicked)
        self.all_regions_list.itemDoubleClicked.connect(self._on_all_regions_double_clicked)
        all_reg_layout.addWidget(self.all_regions_list, 1)
        right_layout.addWidget(all_regions_box, 1)

        # Export Box
        export_box = QGroupBox("Export to mod_overrides")
        export_layout = QVBoxLayout(export_box)
        export_layout.setSpacing(8)

        self.export_hint_lbl = QLabel(
            "Exports ready-to-drop <code>main.xml</code>, <code>loc/en.txt</code>, and "
            "44.1kHz Ogg Vorbis <code>sounds/*.ogg</code> files."
        )
        self.export_hint_lbl.setWordWrap(True)
        self.export_hint_lbl.setObjectName("SubtleText")
        export_layout.addWidget(self.export_hint_lbl)

        self.export_progress = QProgressBar()
        self.export_progress.setValue(0)
        self.export_progress.setVisible(False)
        export_layout.addWidget(self.export_progress)

        self.export_status_lbl = QLabel("")
        self.export_status_lbl.setWordWrap(True)
        self.export_status_lbl.setObjectName("SubtleText")
        export_layout.addWidget(self.export_status_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.preview_xml_btn = QPushButton("Preview XML")
        self.preview_xml_btn.clicked.connect(self._preview_export_xml)
        self.open_output_btn = QPushButton("Open Output")
        self.open_output_btn.clicked.connect(self._open_output_folder)
        btn_row.addWidget(self.preview_xml_btn)
        btn_row.addWidget(self.open_output_btn)
        export_layout.addLayout(btn_row)

        self.export_btn = QPushButton("Export BeardLib Mod")
        self.export_btn.setObjectName("PrimaryButton")
        self.export_btn.clicked.connect(self._start_export)
        export_layout.addWidget(self.export_btn)

        right_layout.addWidget(export_box)
        splitter.addWidget(right_panel)

        splitter.setSizes([290, 790, 300])

    def _setup_shortcuts(self) -> None:
        # Install a focus-aware key filter on the application so single-key DAW shortcuts
        # work anywhere in the window without stealing keystrokes while typing in text inputs.
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def _is_text_input_focused(self) -> bool:
        fw = QApplication.focusWidget()
        return isinstance(fw, (QLineEdit, QAbstractSpinBox, QPlainTextEdit))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.KeyPress and self.isActiveWindow():
            key = event.key()
            mods = event.modifiers()

            # Escape cancels any in-progress mouse drag first; otherwise unselects & clears input focus
            if key == Qt.Key.Key_Escape and mods == Qt.KeyboardModifier.NoModifier:
                cancelled, pop_undo, desc = self.waveform.cancel_active_drag()
                if not cancelled:
                    cancelled, pop_undo, desc = self.overlay_track.cancel_active_drag()
                if cancelled:
                    if pop_undo and self._undo_stack:
                        self._undo_stack.pop()
                    self._refresh_inspector()
                    self._refresh_phase_dashboard()
                    self._refresh_all_regions_list()
                    self._update_edit_buttons_state()
                    self.statusBar().showMessage(f"Cancelled: {desc}.")
                    return True
                fw = QApplication.focusWidget()
                if isinstance(fw, (QLineEdit, QAbstractSpinBox, QPlainTextEdit)):
                    fw.clearFocus()
                self._unselect_all()
                return True

            # Skip shortcuts while user is typing in a text field or spinbox
            if self._is_text_input_focused():
                return super().eventFilter(obj, event)

            if key == Qt.Key.Key_A and mods == Qt.KeyboardModifier.ControlModifier:
                self._select_all_track()
                return True

            if mods == Qt.KeyboardModifier.NoModifier:
                if key == Qt.Key.Key_Space:
                    self._toggle_play_pause()
                    return True
                if key in (Qt.Key.Key_V, Qt.Key.Key_1):
                    self._activate_select_mode()
                    return True
                if key in (Qt.Key.Key_E, Qt.Key.Key_2):
                    self._activate_edit_audio_mode()
                    return True
                if key in (
                    Qt.Key.Key_3,
                    Qt.Key.Key_4,
                    Qt.Key.Key_5,
                    Qt.Key.Key_6,
                    Qt.Key.Key_7,
                ):
                    idx = key - Qt.Key.Key_3
                    if 0 <= idx < len(ALL_PHASES):
                        self._activate_phase_brush(ALL_PHASES[idx])
                        return True
                if key == Qt.Key.Key_L:
                    self.loop_region_btn.setChecked(not self.loop_region_btn.isChecked())
                    return True
                if key == Qt.Key.Key_F:
                    self.follow_playhead_btn.setChecked(not self.follow_playhead_btn.isChecked())
                    return True
                if key == Qt.Key.Key_S:
                    self._split_selected_region_at_playhead()
                    return True
                if key == Qt.Key.Key_BracketLeft:
                    self._set_selected_start_to_playhead()
                    return True
                if key == Qt.Key.Key_BracketRight:
                    self._set_selected_end_to_playhead()
                    return True
                if key == Qt.Key.Key_Delete:
                    self._delete_active_selection_or_region()
                    return True

        return super().eventFilter(obj, event)

    def _activate_select_mode(self) -> None:
        self._brush_buttons[None].setChecked(True)
        self._on_brush_changed()

    def _activate_edit_audio_mode(self) -> None:
        self.edit_audio_btn.setChecked(True)
        self._on_brush_changed()

    def _activate_phase_brush(self, phase: MusicPhase) -> None:
        btn = self._brush_buttons.get(phase)
        if btn is not None:
            btn.setChecked(True)
            self._on_brush_changed()

    def _select_all_track(self) -> None:
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if not audio or audio.duration_sec <= 0:
            return
        if self._selected_overlay_id is not None:
            self._selected_overlay_id = None
            self.overlay_track.set_selected_clip(None)
            self._update_overlay_controls()
        self.waveform.set_audio_selection((0.0, audio.duration_sec))
        self._update_edit_buttons_state()
        self.statusBar().showMessage(
            f"Selected entire track '{audio.filename}' ({format_time(audio.duration_sec, False)}) "
            f"— press Delete to remove, Ctrl+C to copy, or drag onto Layer 2."
        )

    def _unselect_all(self) -> None:
        changed = False
        if self._selected_region_id is not None:
            self._selected_region_id = None
            self.waveform.set_selected_region(None)
            changed = True
        if self.waveform.audio_selection() is not None:
            self.waveform.set_audio_selection(None)
            changed = True
        if self._selected_overlay_id is not None:
            self._selected_overlay_id = None
            self.overlay_track.set_selected_clip(None)
            changed = True
        self.all_regions_list.clearSelection()
        self._refresh_inspector()
        self._update_edit_buttons_state()
        self._update_overlay_controls()
        if changed:
            self.statusBar().showMessage(
                "Unselected — press S to split any region under the playhead, or E to drag-cut anywhere."
            )

    def _delete_active_selection_or_region(self) -> None:
        if self._selected_overlay_id is not None:
            self._delete_overlay_clip(self._selected_overlay_id)
        elif self.waveform.audio_selection() is not None:
            self._delete_audio_selection()
        elif self._selected_region_id is not None:
            self._delete_region(self._selected_region_id)

    # ------------------------------------------------------------------
    # Drag & Drop Audio Files
    # ------------------------------------------------------------------
    def _is_pos_over_waveform(self, event) -> bool:
        wf_rect = self.waveform.rect()
        top_left = self.waveform.mapTo(self, wf_rect.topLeft())
        wf_in_win = wf_rect.translated(top_left)
        return wf_in_win.contains(event.position().toPoint())

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasFormat(INTERNAL_AUDIO_MIME):
            event.acceptProposedAction()
            return
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasFormat(INTERNAL_AUDIO_MIME):
            if self._is_pos_over_waveform(event):
                event.acceptProposedAction()
            else:
                event.ignore()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        if event.mimeData().hasFormat(INTERNAL_AUDIO_MIME):
            if self._is_pos_over_waveform(event):
                raw = bytes(event.mimeData().data(INTERNAL_AUDIO_MIME)).decode("utf-8", errors="ignore").strip()
                first_path = next((p for p in raw.splitlines() if p), None)
                if first_path:
                    norm = os.path.abspath(first_path)
                    existing = next(
                        (a for a in self._project.audio_files if os.path.abspath(a.path) == norm),
                        None,
                    )
                    if existing is not None:
                        self._select_audio(existing.id)
                        self.statusBar().showMessage(f"Loaded '{existing.filename}' onto main track.")
                        event.acceptProposedAction()
                        return
            event.ignore()
            return
        paths = [
            url.toLocalFile()
            for url in event.mimeData().urls()
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
        ]
        if paths:
            self._load_audio_files(paths)

    # ------------------------------------------------------------------
    # Audio File Management
    # ------------------------------------------------------------------
    def _browse_add_audio(self) -> None:
        ext_filter = " ".join(f"*{e}" for e in SUPPORTED_AUDIO_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Audio Files",
            "",
            f"Audio Files ({ext_filter});;All Files (*)",
        )
        if files:
            self._load_audio_files(files)

    def _import_from_youtube(self) -> None:
        dlg = YouTubeImportDialog(
            tool_root=self._tool_root,
            downloads_dir=self._downloads_dir,
            parent=self,
        )
        if dlg.exec() and dlg.downloaded_path is not None:
            self._load_audio_files([str(dlg.downloaded_path)])

    def _load_audio_files(self, filepaths: list[str], existing_entries: Optional[dict[str, AudioFileEntry]] = None) -> None:
        to_decode: list[str] = []
        for path in filepaths:
            norm = os.path.abspath(path)
            if existing_entries and norm in existing_entries:
                self._pending_load_paths[norm] = existing_entries[norm]
                to_decode.append(norm)
                continue

            # Avoid duplicate identical path
            existing = next((a for a in self._project.audio_files if os.path.abspath(a.path) == norm), None)
            if existing is not None:
                self._select_audio(existing.id)
                continue
            self._pending_load_paths[norm] = None
            to_decode.append(norm)

        if not to_decode:
            return

        self.statusBar().showMessage(f"Decoding {len(to_decode)} audio file(s) with FFmpeg...")
        worker = AudioDecodeWorker(to_decode, self)
        worker.file_decoded.connect(self._on_audio_decoded)
        worker.file_failed.connect(self._on_audio_decode_failed)
        worker.all_done.connect(lambda w=worker: self._on_decode_batch_done(w))
        self._workers.append(worker)
        worker.start()

    def _on_audio_decoded(self, filepath: str, decoded: DecodedAudio) -> None:
        existing_entry = self._pending_load_paths.pop(filepath, None)
        if existing_entry is not None:
            entry = existing_entry
        else:
            entry = AudioFileEntry(id=uuid.uuid4().hex[:10], path=filepath)
            self._project.audio_files.append(entry)

        entry.duration_sec = decoded.probe.duration_sec
        entry.sample_rate = decoded.probe.sample_rate
        entry.channels = decoded.probe.channels
        entry.codec = decoded.probe.codec
        entry.pcm_mono = decoded.pcm_mono
        entry.pcm_sample_rate = decoded.pcm_sample_rate
        entry.peaks_min = decoded.peaks_min
        entry.peaks_max = decoded.peaks_max
        entry.peaks_rms = decoded.peaks_rms
        entry.peak_pyramid = decoded.peak_pyramid

        # If this is the very first file and mod name is still default, suggest filename stem!
        if (
            len(self._project.audio_files) == 1
            and self._project.mod_name == "My Custom Heist Music"
            and not self._track_id_manually_edited
        ):
            nice_name = Path(filepath).stem.replace("_", " ").replace("-", " ").strip()
            if nice_name:
                self.mod_name_edit.setText(nice_name)

        self._refresh_audio_list()
        if self._active_audio_id is None or existing_entry is None:
            self._select_audio(entry.id)
        elif self._active_audio_id == entry.id:
            self.waveform.set_audio(entry, self._project.regions_for_audio(entry.id))

        self.statusBar().showMessage(
            f"Loaded {entry.filename} ({format_time(entry.duration_sec, False)}, {entry.codec}, {entry.sample_rate}Hz)"
        )

    def _on_audio_decode_failed(self, filepath: str, err: str) -> None:
        self._pending_load_paths.pop(filepath, None)
        QMessageBox.critical(
            self,
            "Failed to Load Audio",
            f"Could not decode '{os.path.basename(filepath)}':\n\n{err}",
        )

    def _on_decode_batch_done(self, worker: QThread) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()
        self._refresh_all_views()

    def _remove_selected_audio(self) -> None:
        if not self._active_audio_id:
            return
        audio = self._project.get_audio(self._active_audio_id)
        if not audio:
            return

        attached = self._project.regions_for_audio(audio.id)
        if attached:
            reply = QMessageBox.question(
                self,
                "Remove Audio File",
                f"'{audio.filename}' has {len(attached)} phase region(s) assigned to it.\n"
                "Removing the file will also delete those regions. Continue?",
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._stop_playback()
        self._project.regions = [r for r in self._project.regions if r.audio_id != audio.id]
        self._project.overlay_clips = [c for c in self._project.overlay_clips if c.host_audio_id != audio.id]
        self._overlay_mix_paths.pop(audio.id, None)
        self._project.audio_files = [a for a in self._project.audio_files if a.id != audio.id]

        if self._selected_region_id and not self._project.get_region(self._selected_region_id):
            self._selected_region_id = None
        if self._selected_overlay_id and not self._project.get_overlay(self._selected_overlay_id):
            self._selected_overlay_id = None

        next_id = self._project.audio_files[0].id if self._project.audio_files else None
        self._select_audio(next_id)
        self._refresh_all_views()

    def _playback_path_for_audio(self, audio: AudioFileEntry) -> str:
        """Return rendered Layer 2 mix WAV if active & unmuted, otherwise clean base track."""
        if not self._layer_muted:
            has_unmuted = any(
                not c.muted and c.volume > 0.001 for c in self._project.overlays_for_audio(audio.id)
            )
            mix_path = self._overlay_mix_paths.get(audio.id)
            if has_unmuted and mix_path and os.path.isfile(mix_path):
                return mix_path
        return audio.path

    def _select_audio(self, audio_id: Optional[str], autoplay: bool = False, seek_sec: Optional[float] = None) -> None:
        if audio_id is None:
            self._active_audio_id = None
            self._player.stop()
            self._player.setSource(QUrl())
            self.waveform.set_audio(None, [])
            self.overlay_track.set_clips([], None)
            self.overlay_track.set_view_range(0.0, 1.0, 0.0)
            self._refresh_inspector()
            self._update_overlay_controls()
            return

        audio = self._project.get_audio(audio_id)
        if audio is None:
            return

        switching = audio_id != self._active_audio_id
        self._active_audio_id = audio_id

        # Highlight in audio list without re-triggering
        self.audio_list.blockSignals(True)
        for i in range(self.audio_list.count()):
            item = self.audio_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == audio_id:
                self.audio_list.setCurrentRow(i)
                break
        self.audio_list.blockSignals(False)

        if switching:
            self._player.stop()
            self.waveform.set_audio(audio, self._project.regions_for_audio(audio.id))
            self._pending_seek_ms = int(seek_sec * 1000) if seek_sec is not None else 0
            self._pending_autoplay = autoplay
            self._awaiting_source_loading = True
            self._seek_guard_until = time.monotonic() + 0.6
            self._player.setSource(QUrl.fromLocalFile(self._playback_path_for_audio(audio)))
            self._refresh_overlay_track()
        else:
            self.waveform.set_regions(
                self._project.regions_for_audio(audio.id), self._selected_region_id
            )
            if seek_sec is not None:
                self._seek_guard_until = time.monotonic() + 0.35
                self._player.setPosition(int(seek_sec * 1000))
                self.waveform.set_playhead(seek_sec)
                self.overlay_track.set_playhead(seek_sec)
            if autoplay:
                self._player.play()

        # Keep selected region only if it belongs to this audio
        sel = self._project.get_region(self._selected_region_id) if self._selected_region_id else None
        if sel is None or sel.audio_id != audio_id:
            self._selected_region_id = None
            self.waveform.set_selected_region(None)
        self._refresh_inspector()

    def _on_audio_list_changed(self, current: Optional[QListWidgetItem], _prev) -> None:
        if current is None:
            return
        audio_id = current.data(Qt.ItemDataRole.UserRole)
        if audio_id and audio_id != self._active_audio_id:
            self._preview_queue.clear()
            self._select_audio(audio_id)

    def _on_audio_list_context_menu(self, pos) -> None:
        item = self.audio_list.itemAt(pos)
        if not item:
            return
        audio_id = item.data(Qt.ItemDataRole.UserRole)
        self._select_audio(audio_id)
        self._show_assign_whole_file_menu(self.audio_list.mapToGlobal(pos))

    def _show_assign_whole_file_menu(self, global_pos=None) -> None:
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if not audio or audio.duration_sec <= 0:
            QMessageBox.information(self, "No Audio Selected", "Load and select an audio file first.")
            return

        menu = QMenu(self)
        for phase in ALL_PHASES:
            info = PHASE_INFO[phase]
            sub = menu.addMenu(info.label)
            loop_act = sub.addAction("As Main Loop (source)")
            loop_act.triggered.connect(
                lambda checked=False, p=phase: self._on_region_created(
                    p, RegionRole.LOOP, 0.0, audio.duration_sec
                )
            )
            intro_act = sub.addAction("As Intro (start_source)")
            intro_act.triggered.connect(
                lambda checked=False, p=phase: self._on_region_created(
                    p, RegionRole.INTRO, 0.0, audio.duration_sec
                )
            )

        if global_pos is None or not hasattr(global_pos, "x"):
            global_pos = self.assign_whole_btn.mapToGlobal(self.assign_whole_btn.rect().bottomLeft())
        menu.exec(global_pos)

    # ------------------------------------------------------------------
    # Brush & Region Editing
    # ------------------------------------------------------------------
    def _on_brush_changed(self) -> None:
        if self.edit_audio_btn.isChecked():
            self.waveform.set_edit_mode(True)
            self.statusBar().showMessage(
                "Audio Edit Mode: Drag to select an audio slice, then click Cut Out, Trim, Copy/Cut/Paste, or Move to Playhead."
            )
            return

        self.waveform.set_edit_mode(False)
        active_phase: Optional[MusicPhase] = None
        for phase, btn in self._brush_buttons.items():
            if btn.isChecked():
                active_phase = phase
                break
        role = self.brush_role_combo.currentData() or RegionRole.LOOP
        self.waveform.set_brush(active_phase, role)
        if active_phase is not None:
            info = PHASE_INFO[active_phase]
            self.statusBar().showMessage(
                f"Draw Mode: Drag on the waveform to mark '{info.label}' ({role.value}). "
                f"Right-click any region for options."
            )
        else:
            self.statusBar().showMessage(
                "Select / Seek Mode: Click waveform to seek; drag a phase's top header bar to move, or drag edges/fade corners."
            )

    def _on_region_created(
        self, phase: MusicPhase, role: RegionRole, start_sec: float, end_sec: float
    ) -> None:
        if not self._active_audio_id:
            return
        info = PHASE_INFO[phase]
        self._push_undo_snapshot(f"Add {info.short_label} ({role.value})")
        region = PhaseRegion(
            id=uuid.uuid4().hex[:10],
            audio_id=self._active_audio_id,
            phase=phase,
            role=role,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        self._project.regions.append(region)
        self._selected_region_id = region.id
        self._refresh_all_views()
        self.statusBar().showMessage(
            f"Added {info.label} ({role.value}): {format_time(start_sec)} -> {format_time(end_sec)}"
        )

    def _on_region_selected(self, region_id: Optional[str]) -> None:
        self._selected_region_id = region_id
        self._refresh_inspector()
        self._highlight_in_all_regions_list()
        self._update_edit_buttons_state()

    def _on_region_changed(self, region_id: str, start_sec: float, end_sec: float) -> None:
        region = self._project.get_region(region_id)
        if not region:
            return
        region.start_sec = start_sec
        region.end_sec = end_sec
        if region_id == self._selected_region_id:
            # Lightweight spinbox sync only during drag (no heavy sidebar rebuild!)
            self._updating_inspector = True
            try:
                self.insp_start_spin.setValue(region.start_sec)
                self.insp_end_spin.setValue(region.end_sec)
                self.insp_dur_lbl.setText(f"Duration: {region.duration:.2f}s")
            finally:
                self._updating_inspector = False

    def _on_region_fade_changed(self, region_id: str, fade_in_ms: int, fade_out_ms: int) -> None:
        region = self._project.get_region(region_id)
        if not region:
            return
        region.fade_in_ms = fade_in_ms
        region.fade_out_ms = fade_out_ms
        if region_id == self._selected_region_id:
            self._updating_inspector = True
            try:
                self.insp_fade_in.setValue(fade_in_ms)
                self.insp_fade_out.setValue(fade_out_ms)
            finally:
                self._updating_inspector = False

    def _on_region_change_finished(self, summary: str = "") -> None:
        self._sync_extra_timeline_end()
        self._refresh_phase_dashboard()
        self._refresh_all_regions_list()
        if summary:
            self.statusBar().showMessage(summary)

    def _delete_region(self, region_id: str) -> None:
        reg = self._project.get_region(region_id)
        label = PHASE_INFO[reg.phase].short_label if reg else "Phase"
        self._push_undo_snapshot(f"Delete {label} Region")
        self._project.regions = [r for r in self._project.regions if r.id != region_id]
        if self._selected_region_id == region_id:
            self._selected_region_id = None
        self._refresh_all_views()
        self.statusBar().showMessage(f"Deleted {label} region.")

    # ------------------------------------------------------------------
    # Audio Editing (Cut, Trim, Copy/Paste, Move, Silence, Split, Undo/Redo)
    # ------------------------------------------------------------------
    def _capture_snapshot(self, label: str = "Edit") -> dict:
        audio_snaps = {}
        for a in self._project.audio_files:
            audio_snaps[a.id] = {
                "path": a.path,
                "duration_sec": a.duration_sec,
                "sample_rate": a.sample_rate,
                "channels": a.channels,
                "codec": a.codec,
                "pcm_mono": a.pcm_mono,
                "pcm_sample_rate": a.pcm_sample_rate,
                "peaks_min": a.peaks_min,
                "peaks_max": a.peaks_max,
                "peaks_rms": a.peaks_rms,
                "peak_pyramid": a.peak_pyramid,
            }
        return {
            "label": label,
            "audio_entries": list(self._project.audio_files),
            "active_audio_id": self._active_audio_id,
            "audio": audio_snaps,
            "regions": copy.deepcopy(self._project.regions),
            "selected_region_id": self._selected_region_id,
            "overlay_clips": copy.deepcopy(self._project.overlay_clips),
            "selected_overlay_id": self._selected_overlay_id,
        }

    def _current_playhead_sec(self) -> float:
        """Return the live playhead timestamp without jumping to 0 when paused/loading."""
        if self._pending_seek_ms is not None:
            return self._pending_seek_ms / 1000.0
        pos_ms = self._player.position()
        if pos_ms > 0 or self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            return pos_ms / 1000.0
        return float(self.waveform._playhead_sec)

    def _apply_snapshot(self, snap: dict) -> None:
        saved_pos_sec = self._current_playhead_sec()
        active_before = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        old_active_id = self._active_audio_id
        old_active_path = active_before.path if active_before is not None else None

        if "audio_entries" in snap:
            self._project.audio_files = list(snap["audio_entries"])

        audio_snaps = snap["audio"]
        for a in self._project.audio_files:
            if a.id in audio_snaps:
                s = audio_snaps[a.id]
                a.path = s["path"]
                a.duration_sec = s["duration_sec"]
                a.sample_rate = s["sample_rate"]
                a.channels = s["channels"]
                a.codec = s["codec"]
                a.pcm_mono = s["pcm_mono"]
                a.pcm_sample_rate = s["pcm_sample_rate"]
                a.peaks_min = s["peaks_min"]
                a.peaks_max = s["peaks_max"]
                a.peaks_rms = s["peaks_rms"]
                a.peak_pyramid = s.get("peak_pyramid")
        old_overlays_sig = [
            (c.id, c.offset_sec, c.volume, c.muted, c.source_path)
            for c in self._project.overlays_for_audio(self._active_audio_id)
        ] if self._active_audio_id else []

        # Preserve current Layer 2 clip mute toggles so Ctrl+Z never reverts mute state
        current_overlay_mutes = {c.id: c.muted for c in self._project.overlay_clips}

        self._project.regions = copy.deepcopy(snap["regions"])
        self._selected_region_id = snap["selected_region_id"]
        restored_overlays = copy.deepcopy(snap.get("overlay_clips", []))
        for c in restored_overlays:
            if c.id in current_overlay_mutes:
                c.muted = current_overlay_mutes[c.id]
        self._project.overlay_clips = restored_overlays
        self._selected_overlay_id = snap.get("selected_overlay_id")

        restored_active_id = snap.get("active_audio_id", self._active_audio_id)
        if restored_active_id and self._project.get_audio(restored_active_id) is None:
            restored_active_id = self._project.audio_files[0].id if self._project.audio_files else None

        new_overlays_sig = [
            (c.id, c.offset_sec, c.volume, c.muted, c.source_path)
            for c in self._project.overlays_for_audio(restored_active_id)
        ] if restored_active_id else []

        if restored_active_id != old_active_id:
            self._select_audio(restored_active_id)
            if restored_active_id and new_overlays_sig:
                self._schedule_overlay_mix()
        elif self._active_audio_id:
            active = self._project.get_audio(self._active_audio_id)
            if active is not None:
                if active.path != old_active_path:
                    # Audio file itself changed (undoing cut/trim/move/paste): reload while keeping playhead!
                    self._preview_queue.clear()
                    self._player.pause()
                    self._overlay_mix_paths.pop(active.id, None)
                    target_pos = max(0.0, min(active.duration_sec, saved_pos_sec))
                    self._pending_seek_ms = int(target_pos * 1000)
                    self._pending_autoplay = False
                    self._awaiting_source_loading = True
                    self._seek_guard_until = time.monotonic() + 0.5
                    self._player.setSource(QUrl.fromLocalFile(active.path))
                    self.waveform.refresh_audio_keep_view(
                        active,
                        self._project.regions_for_audio(active.id),
                        keep_playhead_sec=target_pos,
                    )
                    self.overlay_track.set_playhead(target_pos)
                    self._update_time_readout(target_pos)
                    if new_overlays_sig:
                        self._schedule_overlay_mix()
                else:
                    # Only regions/fades/overlays changed: DO NOT interrupt playback!
                    self.waveform.set_regions(
                        self._project.regions_for_audio(active.id),
                        self._selected_region_id,
                    )
                    if new_overlays_sig != old_overlays_sig:
                        self._schedule_overlay_mix()
        self._refresh_all_views()

    def _push_undo_snapshot(self, label: str = "Edit") -> None:
        self._undo_stack.append(self._capture_snapshot(label=label))
        trimmed = False
        if len(self._undo_stack) > 25:
            self._undo_stack.pop(0)
            trimmed = True
        self._redo_stack.clear()
        self._update_edit_buttons_state()
        if trimmed:
            self._prune_session_edit_cache()

    def _active_referenced_edit_paths(self) -> set[str]:
        """Collect all file paths currently referenced by this session's project, undo/redo, clipboard, or playback."""
        keep: set[str] = set()
        for a in self._project.audio_files:
            if a.path:
                keep.add(os.path.abspath(a.path))
            if a.original_path:
                keep.add(os.path.abspath(a.original_path))
        for c in self._project.overlay_clips:
            if c.source_path:
                keep.add(os.path.abspath(c.source_path))
        for stack in (self._undo_stack, self._redo_stack):
            for snap in stack:
                for s in snap.get("audio", {}).values():
                    p = s.get("path")
                    if p:
                        keep.add(os.path.abspath(p))
                for c in snap.get("overlay_clips", []):
                    if getattr(c, "source_path", ""):
                        keep.add(os.path.abspath(c.source_path))
        if self._clipboard_clip_path:
            keep.add(os.path.abspath(str(self._clipboard_clip_path)))
        for p in self._overlay_mix_paths.values():
            if p:
                keep.add(os.path.abspath(p))
        cur_url = self._player.source().toLocalFile()
        if cur_url:
            keep.add(os.path.abspath(cur_url))
        return keep

    def _prune_session_edit_cache(self) -> tuple[int, int]:
        extra = [self._project_filepath] if self._project_filepath else None
        return prune_unused_edits(
            self._edits_dir,
            self._jsons_dir,
            keep_paths=self._active_referenced_edit_paths(),
            extra_project_files=extra,
        )

    def _clean_unused_edit_cache(self) -> None:
        removed, freed = self._prune_session_edit_cache()
        if removed == 0:
            self.statusBar().showMessage("Edit cache is already clean (no unused files).")
        else:
            mb = freed / (1024.0 * 1024.0)
            self.statusBar().showMessage(
                f"Cleaned {removed} unused edit cache file(s) — freed {mb:.1f} MB."
            )

    def _undo(self) -> None:
        if not self._undo_stack:
            return
        snap = self._undo_stack.pop()
        action_label = str(snap.get("label") or "last edit")
        self._redo_stack.append(self._capture_snapshot(label=action_label))
        self._apply_snapshot(snap)
        self.statusBar().showMessage(f"Undid: {action_label}")

    def _redo(self) -> None:
        if not self._redo_stack:
            return
        snap = self._redo_stack.pop()
        action_label = str(snap.get("label") or "edit")
        self._undo_stack.append(self._capture_snapshot(label=action_label))
        self._apply_snapshot(snap)
        self.statusBar().showMessage(f"Redid: {action_label}")

    def _next_edit_path(self, audio_id: str) -> Path:
        self._edit_rev_counter += 1
        self._edits_dir.mkdir(parents=True, exist_ok=True)
        return self._edits_dir / f"{audio_id}_rev{self._edit_rev_counter:03d}.flac"

    def _on_audio_selection_changed(self, _sel) -> None:
        self._update_edit_buttons_state()

    def _update_edit_buttons_state(self) -> None:
        has_audio = self._active_audio_id is not None
        has_audio_sel = has_audio and self.waveform.audio_selection() is not None
        sel_region = (
            self._project.get_region(self._selected_region_id)
            if self._selected_region_id
            else None
        )
        has_active_region = bool(sel_region and sel_region.audio_id == self._active_audio_id)
        has_cut_range = has_audio_sel or has_active_region
        has_clip = (
            has_audio
            and self._clipboard_clip_path is not None
            and self._clipboard_clip_path.is_file()
        )

        for btn in (
            self.btn_cut_out,
            self.btn_trim,
            self.btn_copy_audio,
            self.btn_cut_audio,
            self.btn_move_audio,
            self.btn_silence_audio,
        ):
            btn.setEnabled(has_cut_range)

        self.btn_paste_audio.setEnabled(has_clip)
        if has_clip:
            self.btn_paste_audio.setText(f"Paste ({self._clipboard_clip_dur:.1f}s)")
        else:
            self.btn_paste_audio.setText("Paste @ Playhead")

        self.btn_split_region.setEnabled(has_audio)
        self.btn_undo.setEnabled(bool(self._undo_stack))
        self.btn_redo.setEnabled(bool(self._redo_stack))
        self.undo_act.setEnabled(bool(self._undo_stack))
        self.redo_act.setEnabled(bool(self._redo_stack))

    def _require_selection_and_audio(self) -> Optional[tuple[AudioFileEntry, float, float]]:
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if not audio:
            return None
        sel = self.waveform.audio_selection()
        if sel is not None:
            return audio, sel[0], sel[1]
        # Fallback: if a phase region is selected on this audio, allow cutting/moving its range directly
        if self._selected_region_id:
            region = self._project.get_region(self._selected_region_id)
            if region and region.audio_id == audio.id:
                return audio, region.start_sec, region.end_sec
        self.statusBar().showMessage(
            "Press E (Edit Audio) and drag on the waveform — or use [ and ] at the playhead — to select a cut range."
        )
        return None

    def _run_audio_edit(
        self,
        audio: AudioFileEntry,
        description: str,
        edit_fn: Callable[[], Path],
        post_regions_fn: Optional[Callable[[], None]] = None,
        target_playhead_sec: Optional[float] = None,
        result_selection: Optional[tuple[float, float]] = None,
    ) -> None:
        saved_pos = self._current_playhead_sec()
        self._preview_queue.clear()
        self._loop_selection_active = False
        self._exit_heist_simulator(stop_audio=False)
        self._player.pause()
        self._push_undo_snapshot(description)
        self._pending_edit_post_fn = post_regions_fn
        self._pending_edit_target_pos = saved_pos if target_playhead_sec is None else target_playhead_sec
        self._pending_edit_selection = result_selection
        self.statusBar().showMessage(f"Applying audio edit: {description}...")

        worker = AudioEditWorker(audio.id, edit_fn, self)
        worker.finished_ok.connect(
            lambda aid, new_path, dec, w=worker, desc=description: self._on_audio_edit_done(
                aid, new_path, dec, w, desc
            )
        )
        worker.failed.connect(
            lambda err, w=worker: self._on_audio_edit_failed(err, w)
        )
        self._workers.append(worker)
        worker.start()

    def _on_audio_edit_done(
        self,
        audio_id: str,
        new_path: str,
        decoded: DecodedAudio,
        worker: QThread,
        description: str,
    ) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()

        audio = self._project.get_audio(audio_id)
        if audio is None:
            return

        audio.path = new_path
        audio.duration_sec = decoded.probe.duration_sec
        audio.sample_rate = decoded.probe.sample_rate
        audio.channels = decoded.probe.channels
        audio.codec = decoded.probe.codec
        audio.pcm_mono = decoded.pcm_mono
        audio.pcm_sample_rate = decoded.pcm_sample_rate
        audio.peaks_min = decoded.peaks_min
        audio.peaks_max = decoded.peaks_max
        audio.peaks_rms = decoded.peaks_rms
        audio.peak_pyramid = decoded.peak_pyramid

        if self._pending_edit_post_fn is not None:
            fn = self._pending_edit_post_fn
            self._pending_edit_post_fn = None
            fn()

        target_pos = self._pending_edit_target_pos
        result_sel = self._pending_edit_selection
        self._pending_edit_target_pos = None
        self._pending_edit_selection = None

        if self._selected_region_id and not self._project.get_region(self._selected_region_id):
            self._selected_region_id = None

        if self._active_audio_id == audio.id:
            clamped_pos = max(0.0, min(audio.duration_sec, target_pos if target_pos is not None else 0.0))
            if result_sel is not None:
                rs1 = max(0.0, min(audio.duration_sec, result_sel[0]))
                rs2 = max(rs1, min(audio.duration_sec, result_sel[1]))
                result_sel = (rs1, rs2) if rs2 - rs1 >= 0.05 else None

            self._overlay_mix_paths.pop(audio.id, None)
            self._pending_seek_ms = int(clamped_pos * 1000)
            self._pending_autoplay = False
            self._awaiting_source_loading = True
            self._seek_guard_until = time.monotonic() + 0.5
            self._player.setSource(QUrl.fromLocalFile(audio.path))
            self.waveform.refresh_audio_keep_view(
                audio,
                self._project.regions_for_audio(audio.id),
                keep_selection=result_sel,
                keep_playhead_sec=clamped_pos,
            )
            self.overlay_track.set_playhead(clamped_pos)
            self._update_time_readout(clamped_pos)
            if self._project.overlays_for_audio(audio.id):
                self._schedule_overlay_mix()

        self._refresh_all_views()
        self.statusBar().showMessage(
            f"{description} — new duration: {format_time(audio.duration_sec, False)} (Ctrl+Z to undo)"
        )

    def _on_audio_edit_failed(self, err: str, worker: QThread) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()
        self._pending_edit_post_fn = None
        self._pending_edit_target_pos = None
        self._pending_edit_selection = None
        if self._undo_stack:
            self._undo_stack.pop()
        self._update_edit_buttons_state()
        QMessageBox.critical(self, "Audio Edit Failed", err)

    def _play_and_loop_selection(self) -> None:
        req = self._require_selection_and_audio()
        if not req:
            return
        audio, s1, _s2 = req
        self._preview_queue.clear()
        self._exit_heist_simulator(stop_audio=False)
        self._loop_selection_active = True
        self.loop_region_btn.setChecked(True)
        self._select_audio(audio.id, autoplay=True, seek_sec=s1)

    def _delete_entire_active_track(self, audio: AudioFileEntry) -> None:
        """Clear the active track from the main view while keeping it in the Audio Files sidebar."""
        self._push_undo_snapshot(f"Clear Track '{audio.filename}'")
        self._stop_playback()
        self._project.regions = [r for r in self._project.regions if r.audio_id != audio.id]
        self._project.overlay_clips = [
            c for c in self._project.overlay_clips if c.host_audio_id != audio.id
        ]
        self._overlay_mix_paths.pop(audio.id, None)
        self._selected_region_id = None
        self._selected_overlay_id = None
        self._select_audio(None)
        self._refresh_all_views()
        self.statusBar().showMessage(
            f"Cleared '{audio.filename}' from main track (kept in Audio Files list · Ctrl+Z to undo)."
        )

    def _delete_audio_selection(self) -> None:
        req = self._require_selection_and_audio()
        if not req:
            return
        audio, s1, s2 = req
        # If the whole track is selected (e.g. via Ctrl+A), delete the track & return to empty drop prompt!
        if s1 < 0.05 and (audio.duration_sec - s2) < 0.05:
            self._delete_entire_active_track(audio)
            return

        dst = self._next_edit_path(audio.id)
        src = audio.path
        dur = audio.duration_sec

        def _do() -> Path:
            return delete_range(src, dst, dur, s1, s2)

        def _post() -> None:
            self._project.regions = adjust_regions_after_delete(
                self._project.regions, audio.id, s1, s2
            )

        self._run_audio_edit(
            audio,
            f"Cut out {format_time(s1, False)}–{format_time(s2, False)}",
            _do,
            _post,
            target_playhead_sec=s1,
        )

    def _trim_audio_to_selection(self) -> None:
        req = self._require_selection_and_audio()
        if not req:
            return
        audio, s1, s2 = req
        dst = self._next_edit_path(audio.id)
        src = audio.path
        rel_pos = max(0.0, min(s2 - s1, self._current_playhead_sec() - s1))

        def _do() -> Path:
            return extract_range(src, dst, s1, s2)

        def _post() -> None:
            self._project.regions = adjust_regions_after_trim(
                self._project.regions, audio.id, s1, s2
            )

        self._run_audio_edit(
            audio,
            f"Trimmed audio to {format_time(s1, False)}–{format_time(s2, False)}",
            _do,
            _post,
            target_playhead_sec=rel_pos,
        )

    def _extract_or_reuse_slice(self, audio: AudioFileEntry, s1: float, s2: float, prefix: str) -> Path:
        """Reuse audio.path directly when the slice is the whole track; otherwise extract & dedupe."""
        if s1 < 0.05 and (audio.duration_sec - s2) < 0.05 and os.path.isfile(audio.path):
            return Path(audio.path)
        self._edits_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self._edits_dir / f"{prefix}_{uuid.uuid4().hex[:8]}.flac"
        extract_range(audio.path, tmp_path, s1, s2)
        return dedupe_edit_file(tmp_path, prefix=prefix)

    def _copy_audio_selection(self) -> None:
        req = self._require_selection_and_audio()
        if not req:
            return
        audio, s1, s2 = req
        try:
            clip_path = self._extract_or_reuse_slice(audio, s1, s2, prefix="clip")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Copy Failed", str(exc))
            return
        self._clipboard_clip_path = clip_path
        self._clipboard_clip_dur = s2 - s1
        self._update_edit_buttons_state()
        self.statusBar().showMessage(
            f"Copied {self._clipboard_clip_dur:.2f}s slice to clipboard. Click anywhere on the ruler & press Ctrl+V to paste."
        )

    def _cut_audio_selection_to_clipboard(self) -> None:
        req = self._require_selection_and_audio()
        if not req:
            return
        audio, s1, s2 = req
        try:
            clip_path = self._extract_or_reuse_slice(audio, s1, s2, prefix="clip")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Cut Failed", str(exc))
            return
        self._clipboard_clip_path = clip_path
        self._clipboard_clip_dur = s2 - s1
        self._update_edit_buttons_state()
        self._delete_audio_selection()

    def _paste_clipboard_at_playhead(self) -> None:
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if not audio or not self._clipboard_clip_path or not self._clipboard_clip_path.is_file():
            self.statusBar().showMessage("Clipboard is empty. Copy or Cut an audio selection first.")
            return
        insert_at = max(0.0, min(audio.duration_sec, self._current_playhead_sec()))
        dst = self._next_edit_path(audio.id)
        src = audio.path
        clip_src = str(self._clipboard_clip_path)
        clip_dur = self._clipboard_clip_dur
        dur = audio.duration_sec

        def _do() -> Path:
            return insert_clip(src, clip_src, dst, dur, insert_at)

        def _post() -> None:
            self._project.regions = adjust_regions_after_insert(
                self._project.regions, audio.id, insert_at, clip_dur
            )

        self._run_audio_edit(
            audio,
            f"Pasted {clip_dur:.2f}s clip at {format_time(insert_at, False)}",
            _do,
            _post,
            target_playhead_sec=insert_at,
            result_selection=(insert_at, insert_at + clip_dur),
        )

    def _move_audio_slice(self, s1: float, s2: float, dest: float) -> None:
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if not audio:
            return
        dur = audio.duration_sec
        length = s2 - s1
        max_dest = max(dur, self.waveform.timeline_end_sec()) + length
        dest = max(0.0, min(max_dest, dest))
        if s1 <= dest <= s2:
            self.statusBar().showMessage("Drop the audio slice outside its original bounds to move it.")
            return

        dst = self._next_edit_path(audio.id)
        src = audio.path
        new_start = dest if dest < s1 else max(0.0, dest - length)
        new_end = new_start + length

        def _do() -> Path:
            return move_range(src, dst, dur, s1, s2, dest)

        def _post() -> None:
            self._project.regions, _, _ = adjust_regions_after_move(
                self._project.regions, audio.id, s1, s2, dest
            )

        self._run_audio_edit(
            audio,
            f"Moved {format_time(s1, False)}–{format_time(s2, False)} to {format_time(new_start, False)}",
            _do,
            _post,
            target_playhead_sec=new_start,
            result_selection=(new_start, new_end),
        )

    def _move_audio_selection_to_playhead(self) -> None:
        req = self._require_selection_and_audio()
        if not req:
            return
        audio, s1, s2 = req
        dest = max(0.0, min(audio.duration_sec, self._current_playhead_sec()))
        if s1 <= dest <= s2:
            QMessageBox.information(
                self,
                "Set Move Destination",
                "Either drag the selected slice directly in Select (V) / Edit Audio (E) mode, "
                "or click the top time ruler to move the playhead outside the selection first.",
            )
            return
        self._move_audio_slice(s1, s2, dest)

    def _silence_audio_selection(self) -> None:
        req = self._require_selection_and_audio()
        if not req:
            return
        audio, s1, s2 = req
        dst = self._next_edit_path(audio.id)
        src = audio.path

        def _do() -> Path:
            return silence_range(src, dst, s1, s2)

        self._run_audio_edit(
            audio,
            f"Silenced {format_time(s1, False)}–{format_time(s2, False)}",
            _do,
            target_playhead_sec=self._current_playhead_sec(),
        )

    def _split_selected_region_at_playhead(self) -> None:
        if not self._active_audio_id:
            return
        split_sec = self._current_playhead_sec()

        # 1. If a region is selected and contains the playhead, split it
        if self._selected_region_id:
            sel = self._project.get_region(self._selected_region_id)
            if sel and sel.audio_id == self._active_audio_id:
                if sel.start_sec + 0.1 < split_sec < sel.end_sec - 0.1:
                    self._split_region_at_playhead(sel.id)
                    return

        # 2. Otherwise (nothing selected, or playhead is inside another region), auto-split
        #    whichever region sits under the playhead!
        for r in self._project.regions_for_audio(self._active_audio_id):
            if r.start_sec + 0.1 < split_sec < r.end_sec - 0.1:
                self._split_region_at_playhead(r.id)
                return

        # 3. No region under playhead: drop/update an audio cut-selection edge right at playhead
        audio = self._project.get_audio(self._active_audio_id)
        if audio and audio.duration_sec > 0.2:
            cur_sel = self.waveform.audio_selection()
            if cur_sel is None:
                end = min(audio.duration_sec, split_sec + min(5.0, max(0.5, audio.duration_sec - split_sec)))
                if end - split_sec >= 0.08:
                    self.waveform.set_audio_selection((split_sec, end))
                    self.statusBar().showMessage(
                        f"Started cut selection at {format_time(split_sec)} — move playhead & press ] to set end, or drag handles in Edit Audio (E)."
                    )
                    return
            elif split_sec > cur_sel[0] + 0.08:
                self.waveform.set_audio_selection((cur_sel[0], split_sec))
                self.statusBar().showMessage(
                    f"Cut selection set: {format_time(cur_sel[0])} – {format_time(split_sec)} (press Delete or click ✂ Cut Out)."
                )
                return

        self.statusBar().showMessage(
            "Move the playhead inside any phase region to split it (S), or press E to drag-cut audio anywhere."
        )

    def _split_region_at_playhead(self, region_id: str) -> None:
        region = self._project.get_region(region_id)
        if not region or region.audio_id != self._active_audio_id:
            return
        split_sec = self._current_playhead_sec()
        if split_sec <= region.start_sec + 0.1 or split_sec >= region.end_sec - 0.1:
            self.statusBar().showMessage(
                "Move the playhead inside the selected phase region before splitting (Shortcut: S)."
            )
            return
        self._push_undo_snapshot(f"Split {PHASE_INFO[region.phase].short_label} Region")
        orig_end = region.end_sec
        region.end_sec = split_sec
        second = PhaseRegion(
            id=uuid.uuid4().hex[:10],
            audio_id=region.audio_id,
            phase=region.phase,
            role=region.role,
            start_sec=split_sec,
            end_sec=orig_end,
            fade_in_ms=region.fade_in_ms,
            fade_out_ms=region.fade_out_ms,
            fade_curve=region.fade_curve,
            volume=region.volume,
            weight=region.weight,
        )
        self._project.regions.append(second)
        self._selected_region_id = second.id
        self._refresh_all_views()
        self.statusBar().showMessage(
            f"Split {PHASE_INFO[region.phase].short_label} region at {format_time(split_sec)}."
        )

    def _toggle_region_role(self, region_id: str) -> None:
        region = self._project.get_region(region_id)
        if not region:
            return
        self._push_undo_snapshot(f"Switch {PHASE_INFO[region.phase].short_label} Role")
        region.role = RegionRole.INTRO if region.role == RegionRole.LOOP else RegionRole.LOOP
        self._refresh_all_views()
        self.statusBar().showMessage(
            f"Switched {PHASE_INFO[region.phase].short_label} role to {region.role.value}."
        )

    def _change_region_phase(self, region_id: str, new_phase: MusicPhase) -> None:
        region = self._project.get_region(region_id)
        if not region:
            return
        old_lbl = PHASE_INFO[region.phase].short_label
        new_lbl = PHASE_INFO[new_phase].short_label
        self._push_undo_snapshot(f"Change {old_lbl} to {new_lbl}")
        region.phase = new_phase
        self._refresh_all_views()
        self.statusBar().showMessage(f"Changed region phase: {old_lbl} → {new_lbl}.")

    def _snap_region_zero_crossing(self, region_id: str) -> None:
        region = self._project.get_region(region_id)
        if not region:
            return
        audio = self._project.get_audio(region.audio_id)
        if not audio or audio.pcm_mono is None:
            return
        new_start = find_nearest_zero_crossing(audio.pcm_mono, audio.pcm_sample_rate, region.start_sec)
        new_end = find_nearest_zero_crossing(audio.pcm_mono, audio.pcm_sample_rate, region.end_sec)
        if new_end - new_start >= 0.08:
            self._push_undo_snapshot(f"Snap {PHASE_INFO[region.phase].short_label} to Zero-Cross")
            region.start_sec = new_start
            region.end_sec = new_end
            self._refresh_all_views()
            self.statusBar().showMessage("Snapped region edges to nearest zero-crossings.")

    def _duplicate_region(self, region_id: str) -> None:
        region = self._project.get_region(region_id)
        if not region:
            return
        lbl = PHASE_INFO[region.phase].short_label
        self._push_undo_snapshot(f"Duplicate {lbl} Region")
        audio = self._project.get_audio(region.audio_id)
        dur = audio.duration_sec if audio else region.end_sec
        offset = min(region.duration * 0.25, max(0.5, dur - region.end_sec))
        new_start = min(max(0.0, dur - region.duration), region.start_sec + offset)
        new_end = min(dur, new_start + region.duration)
        dup = PhaseRegion(
            id=uuid.uuid4().hex[:10],
            audio_id=region.audio_id,
            phase=region.phase,
            role=region.role,
            start_sec=new_start,
            end_sec=new_end,
            fade_in_ms=region.fade_in_ms,
            fade_out_ms=region.fade_out_ms,
            fade_curve=region.fade_curve,
            volume=region.volume,
            weight=region.weight,
        )
        self._project.regions.append(dup)
        self._selected_region_id = dup.id
        self._refresh_all_views()
        self.statusBar().showMessage(f"Duplicated {lbl} region.")

    def _on_inspector_edited(self) -> None:
        if self._updating_inspector or not self._selected_region_id:
            return
        region = self._project.get_region(self._selected_region_id)
        if not region:
            return

        # Coalesce rapid spinbox ticks into one clean undo step so Ctrl+Z restores fades & edits
        now = time.monotonic()
        if (
            self._last_inspector_undo_region != region.id
            or (now - self._last_inspector_undo_at) > 0.85
        ):
            self._push_undo_snapshot(f"Edit {PHASE_INFO[region.phase].short_label} Settings")
            self._last_inspector_undo_region = region.id
        self._last_inspector_undo_at = now

        audio = self._project.get_audio(region.audio_id)
        max_dur = (
            max(audio.duration_sec, self.waveform.timeline_end_sec())
            if audio and audio.duration_sec > 0
            else 99999.0
        )

        region.phase = self.insp_phase_combo.currentData() or region.phase
        region.role = self.insp_role_combo.currentData() or region.role
        start = max(0.0, min(max_dur - 0.08, self.insp_start_spin.value()))
        end = max(start + 0.08, min(max_dur, self.insp_end_spin.value()))
        region.start_sec = start
        region.end_sec = end
        region.fade_in_ms = self.insp_fade_in.value()
        region.fade_out_ms = self.insp_fade_out.value()
        region.fade_curve = str(self.insp_fade_curve.currentData() or "qsin")
        region.volume = self.insp_vol.value()
        region.weight = self.insp_weight.value()

        self.insp_dur_lbl.setText(f"Duration: {region.duration:.2f}s")
        self._refresh_waveform_regions()
        self._refresh_audio_list()
        self._refresh_phase_dashboard()
        self._refresh_all_regions_list()
        self.statusBar().showMessage(
            f"Updated {PHASE_INFO[region.phase].short_label} "
            f"(In: {region.fade_in_ms}ms · Out: {region.fade_out_ms}ms · Vol: {region.volume:.2f}x)."
        )

    def _set_selected_start_to_playhead(self) -> None:
        if not self._active_audio_id:
            return
        pos = self._current_playhead_sec()
        # In Edit Audio mode OR when no phase region is selected, '[' sets Audio Cut Selection start!
        if self.edit_audio_btn.isChecked() or not self._selected_region_id:
            audio = self._project.get_audio(self._active_audio_id)
            if not audio or audio.duration_sec <= 0.1:
                return
            cur = self.waveform.audio_selection()
            end = cur[1] if (cur and cur[1] > pos + 0.08) else min(audio.duration_sec, pos + 5.0)
            if end - pos >= 0.08:
                self.waveform.set_audio_selection((pos, end))
                self.statusBar().showMessage(
                    f"Cut selection start set to {format_time(pos)} (press ] to set end)."
                )
            return

        region = self._project.get_region(self._selected_region_id)
        if not region or region.audio_id != self._active_audio_id:
            return
        if pos < region.end_sec - 0.08:
            lbl = PHASE_INFO[region.phase].short_label
            self._push_undo_snapshot(f"Set {lbl} Start")
            region.start_sec = pos
            self._refresh_all_views()
            self.statusBar().showMessage(f"Set {lbl} start to {format_time(pos)}.")

    def _set_selected_end_to_playhead(self) -> None:
        if not self._active_audio_id:
            return
        pos = self._current_playhead_sec()
        # In Edit Audio mode OR when no phase region is selected, ']' sets Audio Cut Selection end!
        if self.edit_audio_btn.isChecked() or not self._selected_region_id:
            cur = self.waveform.audio_selection()
            start = cur[0] if (cur and cur[0] < pos - 0.08) else max(0.0, pos - 5.0)
            if pos - start >= 0.08:
                self.waveform.set_audio_selection((start, pos))
                self.statusBar().showMessage(
                    f"Cut selection set: {format_time(start)} – {format_time(pos)} (press Delete or click ✂ Cut Out)."
                )
            return

        region = self._project.get_region(self._selected_region_id)
        if not region or region.audio_id != self._active_audio_id:
            return
        if pos > region.start_sec + 0.08:
            lbl = PHASE_INFO[region.phase].short_label
            self._push_undo_snapshot(f"Set {lbl} End")
            region.end_sec = pos
            self._refresh_all_views()
            self.statusBar().showMessage(f"Set {lbl} end to {format_time(pos)}.")

    def _on_all_regions_clicked(self, item: QListWidgetItem) -> None:
        region_id = item.data(Qt.ItemDataRole.UserRole)
        region = self._project.get_region(region_id)
        if not region:
            return
        self._preview_queue.clear()
        self._selected_region_id = region.id
        self._select_audio(region.audio_id, autoplay=False, seek_sec=region.start_sec)
        self.waveform.set_selected_region(region.id)
        self.waveform.focus_region(region)
        self._refresh_inspector()

    def _on_all_regions_double_clicked(self, item: QListWidgetItem) -> None:
        region_id = item.data(Qt.ItemDataRole.UserRole)
        if region_id:
            self._play_and_loop_region(region_id)

    # ------------------------------------------------------------------
    # Playback, Loop & Multi-File Phase Sequence Previews
    # ------------------------------------------------------------------
    def _on_waveform_seek(self, seconds: float) -> None:
        self._preview_queue.clear()
        self._loop_selection_active = False
        if self._active_audio_id:
            self._seek_guard_until = time.monotonic() + 0.2
            self._player.setPosition(int(seconds * 1000))
            self.waveform.set_playhead(seconds)
            self.overlay_track.set_playhead(seconds)
            self._update_time_readout(seconds)

    def _on_waveform_view_changed(self, view_start: float, view_end: float, duration: float) -> None:
        audio_end = self.waveform._audio.duration_sec if self.waveform._audio else 0.0
        self.overlay_track.set_view_range(view_start, view_end, duration, audio_end_sec=audio_end)
        self._updating_scrollbar = True
        try:
            span = view_end - view_start
            if duration <= 0 or span >= duration - 0.01:
                self.wave_scrollbar.setRange(0, 0)
                self.wave_scrollbar.setValue(0)
            else:
                max_steps = 1000
                page = max(10, int((span / duration) * max_steps))
                self.wave_scrollbar.setRange(0, max_steps)
                self.wave_scrollbar.setPageStep(page)
                frac = view_start / max(1e-6, duration - span)
                self.wave_scrollbar.setValue(int(frac * max_steps))
        finally:
            self._updating_scrollbar = False

    def _on_scrollbar_moved(self, value: int) -> None:
        if self._updating_scrollbar or self.wave_scrollbar.maximum() <= 0:
            return
        frac = value / float(self.wave_scrollbar.maximum())
        self.waveform.set_view_start_fraction(frac)
        tl_end = self.waveform.timeline_end_sec()
        audio_end = self.waveform._audio.duration_sec if self.waveform._audio else 0.0
        self.overlay_track.set_view_range(
            self.waveform._view_start, self.waveform._view_end, tl_end, audio_end_sec=audio_end
        )

    def _toggle_play_pause(self) -> None:
        if not self._active_audio_id:
            return
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._swap_resume_gen += 1
            self._pending_autoplay = False
            self._player.pause()
        else:
            # If loop mode is on and an audio selection is active in Edit mode, loop selection
            sel_range = self.waveform.audio_selection()
            if self.loop_region_btn.isChecked() and self.edit_audio_btn.isChecked() and sel_range:
                self._loop_selection_active = True
                pos_sec = self._player.position() / 1000.0
                if pos_sec < sel_range[0] or pos_sec >= sel_range[1] - 0.05:
                    self._seek_guard_until = time.monotonic() + 0.3
                    self._player.setPosition(int(sel_range[0] * 1000))
            # Otherwise if loop mode is on and playhead is outside selected region, jump to its start
            elif self.loop_region_btn.isChecked() and self._selected_region_id:
                self._loop_selection_active = False
                region = self._project.get_region(self._selected_region_id)
                if region and region.audio_id == self._active_audio_id:
                    pos_sec = self._player.position() / 1000.0
                    if pos_sec < region.start_sec or pos_sec >= region.end_sec - 0.05:
                        self._seek_guard_until = time.monotonic() + 0.3
                        self._player.setPosition(int(region.start_sec * 1000))
            self._player.play()

    def _stop_playback(self) -> None:
        self._swap_resume_gen += 1
        self._pending_autoplay = False
        self._preview_queue.clear()
        self._loop_selection_active = False
        self._exit_heist_simulator(stop_audio=False)
        self._player.stop()
        self.waveform.set_playhead(0.0)
        self.overlay_track.set_playhead(0.0)
        self._update_time_readout(0.0)

    def _play_and_loop_region(self, region_id: str) -> None:
        region = self._project.get_region(region_id)
        if not region:
            return
        self._preview_queue.clear()
        self._loop_selection_active = False
        self._exit_heist_simulator(stop_audio=False)
        self._selected_region_id = region.id
        self.loop_region_btn.setChecked(True)
        self._select_audio(region.audio_id, autoplay=True, seek_sec=region.start_sec)
        self.waveform.set_selected_region(region.id)
        self.waveform.focus_region(region)
        self._refresh_inspector()

    def _preview_phase(self, phase: MusicPhase) -> None:
        """Preview a phase: plays Intro (if set) straight into looping its Main Loop."""
        intros = self._project.regions_for_phase(phase, RegionRole.INTRO)
        loops = self._project.regions_for_phase(phase, RegionRole.LOOP)
        info = PHASE_INFO[phase]

        queue: list[tuple[str, float, float, bool, str]] = []
        if intros:
            r = intros[0]
            queue.append((r.audio_id, r.start_sec, r.end_sec, False, f"{info.label} (Intro)"))
        if loops:
            r = loops[0]
            queue.append((r.audio_id, r.start_sec, r.end_sec, True, f"{info.label} (Loop)"))

        if not queue:
            self.statusBar().showMessage(f"No regions assigned to {info.label} yet.")
            return

        self._loop_selection_active = False
        self._start_preview_queue(queue)

    def _available_heist_phases(self) -> list[MusicPhase]:
        return [
            p
            for p in HEIST_PHASES
            if self._project.regions_for_phase(p, RegionRole.LOOP)
            or self._project.regions_for_phase(p, RegionRole.INTRO)
        ]

    def _toggle_heist_simulator(self) -> None:
        if not self.heist_preview_btn.isChecked():
            self._exit_heist_simulator(stop_audio=True)
            return

        available = self._available_heist_phases()
        if not available:
            self.heist_preview_btn.setChecked(False)
            QMessageBox.information(
                self,
                "Nothing to Simulate",
                "Assign at least one Heist phase (Setup, Control, Anticipation, or Assault) first.",
            )
            return

        self.heist_sim_bar.setVisible(True)
        self._heist_sim_jump(available[0])

    def _heist_sim_jump(self, phase: MusicPhase) -> None:
        """Play and loop the chosen heist phase naturally until user triggers the next phase."""
        available = self._available_heist_phases()
        if phase not in available:
            return
        self._heist_sim_phase = phase
        self.heist_sim_bar.setVisible(True)
        self.heist_preview_btn.setChecked(True)
        self._refresh_heist_sim_bar()
        self._preview_phase(phase)

    def _heist_sim_next(self) -> None:
        available = self._available_heist_phases()
        if not available:
            self._exit_heist_simulator(stop_audio=True)
            return
        if self._heist_sim_phase not in available:
            self._heist_sim_jump(available[0])
            return
        idx = available.index(self._heist_sim_phase)
        next_phase = available[(idx + 1) % len(available)]
        self._heist_sim_jump(next_phase)

    def _exit_heist_simulator(self, stop_audio: bool = True) -> None:
        self._heist_sim_phase = None
        if hasattr(self, "heist_sim_bar"):
            self.heist_sim_bar.setVisible(False)
        if hasattr(self, "heist_preview_btn"):
            self.heist_preview_btn.setChecked(False)
        if stop_audio:
            self._preview_queue.clear()
            self._player.stop()

    def _refresh_heist_sim_bar(self) -> None:
        if not hasattr(self, "_sim_phase_btns"):
            return
        available = set(self._available_heist_phases())
        for phase, btn in self._sim_phase_btns.items():
            btn.setEnabled(phase in available)
            btn.setChecked(phase == self._heist_sim_phase)

    def _start_preview_queue(self, queue: list[tuple[str, float, float, bool, str]]) -> None:
        self._preview_queue = list(queue)
        self.loop_region_btn.setChecked(False)
        self._advance_preview_queue()

    def _advance_preview_queue(self) -> None:
        if not self._preview_queue:
            self._player.stop()
            return
        audio_id, start_sec, _end_sec, _should_loop, label = self._preview_queue[0]
        self.statusBar().showMessage(f"Playing: {label}")
        self._seek_guard_until = time.monotonic() + 0.5
        self._select_audio(audio_id, autoplay=True, seek_sec=start_sec)

    def _on_media_status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        if status == QMediaPlayer.MediaStatus.LoadingMedia:
            self._awaiting_source_loading = False
            return
        if status in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
        ):
            # Ignore stale teardown LoadedMedia fired synchronously for the previous source
            # right before LoadingMedia arrives for the newly requested source.
            if self._awaiting_source_loading:
                return
            seek_ms = self._pending_seek_ms
            if seek_ms is not None:
                self._pending_seek_ms = None
                self._seek_guard_until = time.monotonic() + 0.35
                self._player.setPosition(seek_ms)
                self.waveform.set_playhead(seek_ms / 1000.0)
                self.overlay_track.set_playhead(seek_ms / 1000.0)
            if self._pending_autoplay:
                self._pending_autoplay = False
                self._player.play()
                gen = self._swap_resume_gen
                QTimer.singleShot(35, lambda g=gen: self._ensure_swap_resumed(g))
        elif status == QMediaPlayer.MediaStatus.EndOfMedia:
            if self._preview_queue:
                _audio_id, start_sec, _end_sec, should_loop, _lbl = self._preview_queue[0]
                if should_loop:
                    self._seek_guard_until = time.monotonic() + 0.35
                    self._player.setPosition(int(start_sec * 1000))
                    self._player.play()
                else:
                    self._preview_queue.pop(0)
                    self._advance_preview_queue()

    def _ensure_swap_resumed(self, gen: int) -> None:
        """Guard against Qt6 FFmpeg backend dropping play() right after a hot source swap."""
        if gen != self._swap_resume_gen or self._awaiting_source_loading:
            return
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            return
        if self._player.mediaStatus() in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
            QMediaPlayer.MediaStatus.BufferingMedia,
        ):
            if self._pending_seek_ms is not None:
                seek_ms = self._pending_seek_ms
                self._pending_seek_ms = None
                self._seek_guard_until = time.monotonic() + 0.35
                self._player.setPosition(seek_ms)
            self._pending_autoplay = False
            self._player.play()

    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play_btn.setText("⏸ Pause" if playing else "▶ Play")

    def _on_player_error(self, error, error_str: str) -> None:
        if error_str:
            self.statusBar().showMessage(f"Audio playback notice: {error_str}")

    def _on_master_volume_changed(self, val: int) -> None:
        self._master_volume = max(0.0, min(1.0, val / 100.0))
        self._last_applied_audio_vol = -1.0
        self._audio_output.setVolume(self._master_volume)

    def _apply_live_audio_volume(self, fade_gain: float) -> None:
        target = max(0.0, min(1.0, self._master_volume * fade_gain))
        if abs(target - self._last_applied_audio_vol) > 0.002:
            self._last_applied_audio_vol = target
            self._audio_output.setVolume(target)

    def _on_ui_tick(self) -> None:
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        is_playing = self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

        if not audio:
            self.spectrum_widget.update_spectrum(None, False)
            self.spectrum_widget.set_accent("#38bdf8", "", track_label="NO AUDIO LOADED")
            return

        if not is_playing:
            # Decay spectrum smoothly to zero, keeping the active filename visible!
            self.spectrum_widget.update_spectrum(None, False)
            self.spectrum_widget.set_accent("#38bdf8", "", track_label=audio.filename)
            self._apply_live_audio_volume(1.0)
            return

        pos_sec = self._player.position() / 1000.0
        now = time.monotonic()
        seek_ready = (self._pending_seek_ms is None) and (now >= self._seek_guard_until)

        # Handle preview queue segment transitions (protected by seek_ready guard!)
        if seek_ready and self._preview_queue:
            q_audio, q_start, q_end, q_loop, _q_label = self._preview_queue[0]
            if q_audio == audio.id and pos_sec >= q_end - 0.03:
                if q_loop:
                    self._seek_guard_until = now + 0.35
                    self._player.setPosition(int(q_start * 1000))
                    pos_sec = q_start
                else:
                    self._preview_queue.pop(0)
                    self._advance_preview_queue()
                    return
        # Handle audio selection loop
        elif seek_ready and self._loop_selection_active and self.loop_region_btn.isChecked():
            sel_range = self.waveform.audio_selection()
            if sel_range and pos_sec >= sel_range[1] - 0.03:
                self._seek_guard_until = now + 0.35
                self._player.setPosition(int(sel_range[0] * 1000))
                pos_sec = sel_range[0]
        # Handle single-region loop toggle
        elif seek_ready and self.loop_region_btn.isChecked() and self._selected_region_id:
            sel = self._project.get_region(self._selected_region_id)
            if sel and sel.audio_id == audio.id and pos_sec >= sel.end_sec - 0.03:
                self._seek_guard_until = now + 0.35
                self._player.setPosition(int(sel.start_sec * 1000))
                pos_sec = sel.start_sec

        self.waveform.set_playhead(pos_sec)
        self.overlay_track.set_playhead(pos_sec)
        self._update_time_readout(pos_sec)

        # Determine active phase(s) under playhead for visualizer accent + LIVE audible fade curve
        overlapping = [
            r for r in self._project.regions_for_audio(audio.id) if r.start_sec <= pos_sec <= r.end_sec
        ]
        active_region = None
        if overlapping:
            active_region = next(
                (r for r in overlapping if r.id == self._selected_region_id),
                overlapping[0],
            )

        fade_gain = 1.0
        if active_region is not None:
            fade_gain = evaluate_region_fade_gain(active_region, pos_sec)
            info = PHASE_INFO[active_region.phase]
            labels: list[str] = []
            seen_lbl: set[str] = set()
            for r in [active_region, *[o for o in overlapping if o.id != active_region.id]]:
                r_info = PHASE_INFO[r.phase]
                r_role = " (INTRO)" if r.role == RegionRole.INTRO else ""
                lbl = f"{r_info.label}{r_role}"
                if lbl not in seen_lbl:
                    seen_lbl.add(lbl)
                    labels.append(lbl)
            fade_txt = f" · {int(round(fade_gain * 100))}%" if fade_gain < 0.995 else ""
            self.spectrum_widget.set_accent(
                info.color_hex,
                f"{' + '.join(labels)}{fade_txt}",
                track_label=audio.filename,
            )
        else:
            self.spectrum_widget.set_accent("#38bdf8", "", track_label=audio.filename)

        # Apply live audible fade envelope to QAudioOutput
        self._apply_live_audio_volume(fade_gain)

        bars = (
            compute_spectrum_bars(audio.pcm_mono, audio.pcm_sample_rate, pos_sec, num_bars=48)
            if audio.pcm_mono is not None
            else None
        )
        if bars is not None and fade_gain < 0.999:
            bars = bars * float(fade_gain)
        self.spectrum_widget.update_spectrum(bars, True)

    def _update_time_readout(self, pos_sec: float) -> None:
        pos_ms = int(pos_sec * 1000)
        if pos_ms == self._last_readout_ms:
            return
        self._last_readout_ms = pos_ms
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        total = audio.duration_sec if audio else 0.0
        self.time_readout.setText(f"{format_time(pos_sec)} / {format_time(total)}")

    # ------------------------------------------------------------------
    # Mod Settings, Project Save/Load, Export
    # ------------------------------------------------------------------
    def _on_mod_name_changed(self, text: str) -> None:
        self._project.mod_name = text
        if not self._track_id_manually_edited:
            slug = slugify_track_id(text)
            self.track_id_edit.blockSignals(True)
            self.track_id_edit.setText(slug)
            self.track_id_edit.blockSignals(False)
            self._project.track_id = slug

    def _on_track_id_manually_edited(self, _text: str) -> None:
        self._track_id_manually_edited = True

    def _on_track_id_changed(self, text: str) -> None:
        self._project.track_id = slugify_track_id(text) if text.strip() else ""

    def _on_loudness_changed(self) -> None:
        self._project.normalize_preset = str(self.loudness_combo.currentData() or "pd2_punchy")

    def _browse_output_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", self.output_dir_edit.text() or str(self._default_output_dir)
        )
        if chosen:
            self.output_dir_edit.setText(chosen)

    def _open_output_folder(self) -> None:
        out_dir = Path(self.output_dir_edit.text().strip() or self._default_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir)))

    def _preview_export_xml(self) -> None:
        plan = build_export_plan(self._project, self._default_output_dir)
        dlg = ExportPreviewDialog(plan, self)
        dlg.exec()

    def _show_phase_guide(self) -> None:
        dlg = PhaseGuideDialog(self)
        dlg.exec()

    def _start_export(self) -> None:
        plan = build_export_plan(self._project, self._default_output_dir)
        if plan.errors:
            QMessageBox.warning(
                self,
                "Cannot Export Yet",
                "Please fix the following before exporting:\n\n• " + "\n• ".join(plan.errors),
            )
            return

        self.export_btn.setEnabled(False)
        self.export_progress.setVisible(True)
        self.export_progress.setRange(0, max(1, len(plan.clips) + 1))
        self.export_progress.setValue(0)
        self.export_status_lbl.setText("Starting FFmpeg export...")

        worker = ExportWorker(self._project, self._default_output_dir, self)
        worker.progress.connect(self._on_export_progress)
        worker.finished_ok.connect(lambda res, w=worker: self._on_export_done(res, w))
        worker.failed.connect(lambda err, w=worker: self._on_export_failed(err, w))
        self._workers.append(worker)
        worker.start()

    def _on_export_progress(self, cur: int, total: int, msg: str) -> None:
        self.export_progress.setRange(0, max(1, total))
        self.export_progress.setValue(cur)
        self.export_status_lbl.setText(msg)
        self.statusBar().showMessage(msg)

    def _on_export_done(self, result: ExportResult, worker: QThread) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()

        self.export_btn.setEnabled(True)
        self.export_progress.setValue(self.export_progress.maximum())
        self.export_status_lbl.setText(
            f"Exported {result.clips_exported} clip(s) to:\n{result.mod_dir}"
        )
        self.statusBar().showMessage(f"Export complete: {result.mod_dir}")

        warn_block = ""
        if result.warnings:
            warn_block = "\n\nNotices:\n• " + "\n• ".join(result.warnings)

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("BeardLib Mod Exported!")
        box.setText(
            f"Successfully created BeardLib music mod ({result.clips_exported} .ogg clip(s))!\n\n"
            f"Output folder:\n{result.mod_dir}\n\n"
            f"To install in PAYDAY 2:\n"
            f"Copy the '{result.mod_dir.name}' folder directly into:\n"
            f"PAYDAY 2/assets/mod_overrides/{warn_block}"
        )
        open_btn = box.addButton("Open Mod Folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() == open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(result.mod_dir)))

    def _on_export_failed(self, err: str, worker: QThread) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()
        self.export_btn.setEnabled(True)
        self.export_progress.setVisible(False)
        self.export_status_lbl.setText("Export failed.")
        QMessageBox.critical(self, "Export Failed", err)

    def _save_project(self) -> None:
        if self._project_filepath is None:
            self._save_project_as()
            return
        self._project.save(self._project_filepath)
        self.statusBar().showMessage(f"Saved project to {self._project_filepath}")

    def _save_project_as(self) -> None:
        self._jsons_dir.mkdir(parents=True, exist_ok=True)
        default_name = f"{slugify_track_id(self._project.mod_name)}.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save BeardLib Music Project",
            str(self._jsons_dir / default_name),
            "JSON Project Files (*.json);;All Files (*)",
        )
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        self._project_filepath = Path(path)
        self._project.save(self._project_filepath)
        self.statusBar().showMessage(f"Saved project to {self._project_filepath}")

    def _open_project(self) -> None:
        self._jsons_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open BeardLib Music Project",
            str(self._jsons_dir),
            "JSON Project Files (*.json);;All Files (*)",
        )
        if not path:
            return
        try:
            loaded = ProjectState.load(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to Open Project", str(exc))
            return

        self._stop_playback()
        self._project = loaded
        if not self._project.output_dir:
            self._project.output_dir = str(self._default_output_dir)
        self._project_filepath = Path(path)
        self._active_audio_id = None
        self._selected_region_id = None
        self._track_id_manually_edited = True

        self.mod_name_edit.blockSignals(True)
        self.mod_name_edit.setText(self._project.mod_name)
        self.mod_name_edit.blockSignals(False)
        self.track_id_edit.blockSignals(True)
        self.track_id_edit.setText(self._project.track_id)
        self.track_id_edit.blockSignals(False)
        self.global_vol_spin.setValue(self._project.global_volume)
        self.ogg_quality_spin.setValue(self._project.ogg_quality)
        self.output_dir_edit.setText(self._project.output_dir)
        idx_preset = self.loudness_combo.findData(self._project.normalize_preset)
        if idx_preset >= 0:
            self.loudness_combo.setCurrentIndex(idx_preset)
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._prune_session_edit_cache()

        self._refresh_all_views()

        # Re-decode existing audio files in background to restore waveforms & visualizer
        existing_map: dict[str, AudioFileEntry] = {}
        missing: list[str] = []
        for entry in self._project.audio_files:
            if os.path.isfile(entry.path):
                existing_map[os.path.abspath(entry.path)] = entry
            else:
                missing.append(entry.path)

        if existing_map:
            self._load_audio_files(list(existing_map.keys()), existing_entries=existing_map)
        if self._project.overlay_clips:
            self._decode_overlay_clips(self._project.overlay_clips)
        if missing:
            QMessageBox.warning(
                self,
                "Missing Audio Files",
                "Some audio files referenced by this project were not found:\n• "
                + "\n• ".join(missing),
            )

    # ------------------------------------------------------------------
    # Layer 2 (Overlay Track) Management & Live Mixing
    # ------------------------------------------------------------------
    def _on_layer_visibility_toggled(self, visible: bool) -> None:
        self.overlay_track.setVisible(visible)
        self.btn_layer_toggle.setText("▾" if visible else "▸")

    def _on_layer_mute_toggled(self, muted: bool) -> None:
        self._layer_muted = bool(muted)
        self.overlay_track.set_layer_muted(self._layer_muted)
        if self._layer_muted:
            self._swap_active_playback_source()
            self.statusBar().showMessage("Muted Layer 2 (playing clean main track).")
        else:
            audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
            if audio is not None:
                has_unmuted = any(
                    not c.muted and c.volume > 0.001
                    for c in self._project.overlays_for_audio(audio.id)
                )
                mix_path = self._overlay_mix_paths.get(audio.id)
                if has_unmuted and (not mix_path or not os.path.isfile(mix_path)):
                    self._schedule_overlay_mix()
                else:
                    self._swap_active_playback_source()
            self.statusBar().showMessage("Unmuted Layer 2.")

    def _on_overlay_pan_requested(self, delta_sec: float) -> None:
        if not self.waveform._audio:
            return
        tl_end = self.waveform.timeline_end_sec()
        span = self.waveform._view_end - self.waveform._view_start
        new_start = max(0.0, min(tl_end - span, self.waveform._view_start + delta_sec))
        self.waveform._set_view_range(new_start, new_start + span)

    def _drop_slice_to_layer(self, s1: float, s2: float, drop_sec: float) -> None:
        """Drop a dragged editable audio slice from Track 1 onto Layer 2 as an overlaid copy."""
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if not audio or s2 - s1 < 0.05:
            return
        length = s2 - s1
        try:
            persisted = self._extract_or_reuse_slice(audio, s1, s2, prefix="overlay")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Layer Drop Failed", str(exc))
            return

        clip_name = f"Slice ({length:.1f}s)"
        max_off = max(audio.duration_sec, self.waveform.timeline_end_sec() - 0.1)
        offset = max(0.0, min(max_off, drop_sec))
        self._push_undo_snapshot(f"Drop {clip_name} on Layer 2")
        clip = OverlayClip(
            id=uuid.uuid4().hex[:10],
            host_audio_id=audio.id,
            source_path=str(persisted),
            name=clip_name,
            offset_sec=offset,
            duration_sec=length,
            volume=0.85,
        )
        self._project.overlay_clips.append(clip)
        self._selected_overlay_id = clip.id
        self.btn_layer_toggle.setChecked(True)
        self._refresh_overlay_track()
        self._decode_overlay_clips([clip])
        self.statusBar().showMessage(
            f"Dropped {length:.1f}s slice onto Layer 2 at {format_time(offset, False)}."
        )

    def _paste_to_layer_at(self, offset_sec: float) -> None:
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if not audio:
            self.statusBar().showMessage("Load a main audio track first before adding to Layer 2.")
            return

        persisted: Optional[Path] = None
        clip_name = "Copied Slice"

        # If clipboard has a copied/cut clip, reuse it directly (immutable/content-hashed) without duplicating!
        if self._clipboard_clip_path and self._clipboard_clip_path.is_file():
            persisted = self._clipboard_clip_path
            clip_name = f"Slice ({self._clipboard_clip_dur:.1f}s)"
        else:
            sel = self.waveform.audio_selection()
            if sel is None and self._selected_region_id:
                reg = self._project.get_region(self._selected_region_id)
                if reg and reg.audio_id == audio.id:
                    sel = (reg.start_sec, reg.end_sec)
            if sel is not None:
                try:
                    persisted = self._extract_or_reuse_slice(audio, sel[0], sel[1], prefix="overlay")
                except Exception as exc:  # noqa: BLE001
                    QMessageBox.critical(self, "Layer Paste Failed", str(exc))
                    return
                clip_name = f"Slice ({sel[1] - sel[0]:.1f}s)"

        if persisted is None:
            self.statusBar().showMessage(
                "Drag an edit slice down onto Layer 2, drag a track from Audio Files, or copy a slice (Ctrl+C) first."
            )
            return

        max_off = max(audio.duration_sec, self.waveform.timeline_end_sec() - 0.1)
        offset = max(0.0, min(max_off, offset_sec))
        self._push_undo_snapshot(f"Paste {clip_name} on Layer 2")
        clip = OverlayClip(
            id=uuid.uuid4().hex[:10],
            host_audio_id=audio.id,
            source_path=str(persisted),
            name=clip_name,
            offset_sec=offset,
            volume=0.85,
        )
        self._project.overlay_clips.append(clip)
        self._selected_overlay_id = clip.id
        self.btn_layer_toggle.setChecked(True)
        self._refresh_overlay_track()
        self._decode_overlay_clips([clip])
        self.statusBar().showMessage(
            f"Pasted {clip_name} onto Layer 2 at {format_time(offset, False)}."
        )

    def _browse_add_layer_file_at(self, offset_sec: float) -> None:
        if not self._active_audio_id:
            self.statusBar().showMessage("Load a main audio track first before adding to Layer 2.")
            return
        ext_filter = " ".join(f"*{e}" for e in SUPPORTED_AUDIO_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Audio Track to Layer 2 (Overlay)",
            "",
            f"Audio Files ({ext_filter});;All Files (*)",
        )
        if files:
            self._add_layer_files_at(files, offset_sec)

    def _add_layer_files_at(self, filepaths: list[str], offset_sec: float) -> None:
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if not audio or not filepaths:
            return
        valid_paths = [os.path.abspath(p) for p in filepaths if os.path.isfile(os.path.abspath(p))]
        if not valid_paths:
            return
        first_name = Path(valid_paths[0]).stem[:32]
        undo_lbl = (
            f"Add '{first_name}' to Layer 2"
            if len(valid_paths) == 1
            else f"Add {len(valid_paths)} Tracks to Layer 2"
        )
        self._push_undo_snapshot(undo_lbl)
        max_off = max(audio.duration_sec, self.waveform.timeline_end_sec() - 0.1)
        offset = max(0.0, min(max_off, offset_sec))
        added: list[OverlayClip] = []
        for norm in valid_paths:
            clip = OverlayClip(
                id=uuid.uuid4().hex[:10],
                host_audio_id=audio.id,
                source_path=norm,
                name=Path(norm).stem[:32],
                offset_sec=offset,
                volume=0.85,
            )
            self._project.overlay_clips.append(clip)
            added.append(clip)
            self._selected_overlay_id = clip.id
        if added:
            self.btn_layer_toggle.setChecked(True)
            self._refresh_overlay_track()
            self._decode_overlay_clips(added)
            self.statusBar().showMessage(
                f"Added '{added[0].name}' to Layer 2 at {format_time(offset, False)}."
                if len(added) == 1
                else f"Added {len(added)} tracks to Layer 2 at {format_time(offset, False)}."
            )

    def _decode_overlay_clips(self, clips: list[OverlayClip]) -> None:
        items = [(c.id, c.source_path) for c in clips if os.path.isfile(c.source_path)]
        if not items:
            return
        worker = OverlayDecodeWorker(items, self)
        worker.clip_decoded.connect(self._on_overlay_clip_decoded)
        worker.clip_failed.connect(
            lambda cid, err: self.statusBar().showMessage(f"Overlay decode failed: {err}")
        )
        worker.all_done.connect(lambda w=worker: self._on_overlay_decode_done(w))
        self._workers.append(worker)
        worker.start()

    def _on_overlay_clip_decoded(self, clip_id: str, decoded: DecodedAudio) -> None:
        clip = self._project.get_overlay(clip_id)
        if clip is None:
            return
        clip.duration_sec = decoded.probe.duration_sec
        clip.peaks_min = decoded.peaks_min
        clip.peaks_max = decoded.peaks_max
        clip.peaks_rms = decoded.peaks_rms
        self._refresh_overlay_track()

    def _on_overlay_decode_done(self, worker: QThread) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()
        self._refresh_overlay_track()
        self._schedule_overlay_mix()

    def _on_overlay_clip_selected(self, clip_id: Optional[str]) -> None:
        self._selected_overlay_id = clip_id
        self._update_overlay_controls()

    def _on_overlay_clip_moved(self, clip_id: str, new_offset: float) -> None:
        clip = self._project.get_overlay(clip_id)
        if clip is None:
            return
        clip.offset_sec = new_offset
        self._refresh_overlay_track()
        self.statusBar().showMessage(
            f"Moved Layer 2 '{clip.name}' to {format_time(new_offset, False)}."
        )
        self._schedule_overlay_mix()

    def _duplicate_overlay_clip(self, clip_id: str) -> None:
        clip = self._project.get_overlay(clip_id)
        if clip is None:
            return
        max_off = max(0.0, self.waveform.timeline_end_sec() - 0.1)
        new_off = min(max_off, clip.end_sec)
        self._push_undo_snapshot(f"Duplicate Layer 2 '{clip.name}'")
        dup = OverlayClip(
            id=uuid.uuid4().hex[:10],
            host_audio_id=clip.host_audio_id,
            source_path=clip.source_path,
            name=clip.name,
            offset_sec=new_off,
            duration_sec=clip.duration_sec,
            volume=clip.volume,
            fade_in_ms=clip.fade_in_ms,
            fade_out_ms=clip.fade_out_ms,
            muted=clip.muted,
            peaks_min=clip.peaks_min,
            peaks_max=clip.peaks_max,
            peaks_rms=clip.peaks_rms,
        )
        self._project.overlay_clips.append(dup)
        self._selected_overlay_id = dup.id
        self._refresh_overlay_track()
        self._schedule_overlay_mix()
        self.statusBar().showMessage(
            f"Duplicated Layer 2 '{clip.name}' at {format_time(new_off, False)}."
        )

    def _toggle_overlay_clip_mute(self, clip_id: str) -> None:
        clip = self._project.get_overlay(clip_id)
        if clip is None:
            return
        # Mute is a live monitoring toggle — intentionally NOT pushed to Undo stack
        clip.muted = not clip.muted
        self._refresh_overlay_track()
        state_word = "Muted" if clip.muted else "Unmuted"
        self.statusBar().showMessage(f"{state_word} Layer 2 clip '{clip.name}'.")

        # If all clips on this track are now muted, swap back to clean main track immediately
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if audio is not None:
            has_unmuted = any(
                not c.muted and c.volume > 0.001 and os.path.isfile(c.source_path)
                for c in self._project.overlays_for_audio(audio.id)
            )
            if not has_unmuted:
                self._overlay_mix_timer.stop()
                self._overlay_mix_paths.pop(audio.id, None)
                self._swap_active_playback_source()
                return
        self._schedule_overlay_mix()

    def _on_overlay_vol_changed(self, value: float) -> None:
        if self._updating_overlay_controls or not self._selected_overlay_id:
            return
        clip = self._project.get_overlay(self._selected_overlay_id)
        if clip is None:
            return
        clip.volume = float(value)
        self.overlay_track.update()
        self.statusBar().showMessage(
            f"Set Layer 2 '{clip.name}' volume to {int(round(clip.volume * 100))}%."
        )
        self._schedule_overlay_mix()

    def _delete_overlay_clip(self, clip_id: str) -> None:
        clip = self._project.get_overlay(clip_id)
        clip_name = clip.name if clip else "clip"
        self._push_undo_snapshot(f"Delete Layer 2 '{clip_name}'")
        self._project.overlay_clips = [c for c in self._project.overlay_clips if c.id != clip_id]
        if self._selected_overlay_id == clip_id:
            self._selected_overlay_id = None
        self._refresh_overlay_track()
        self._schedule_overlay_mix()
        self.statusBar().showMessage(f"Deleted Layer 2 clip '{clip_name}'.")

    def _schedule_overlay_mix(self) -> None:
        if not self._active_audio_id:
            return
        self._overlay_mix_timer.start()

    def _rebuild_active_overlay_mix(self) -> None:
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if audio is None:
            return
        active_overlays = [
            c
            for c in self._project.overlays_for_audio(audio.id)
            if not c.muted and c.volume > 0.001 and os.path.isfile(c.source_path)
        ]
        if not active_overlays:
            self._overlay_mix_paths.pop(audio.id, None)
            self._swap_active_playback_source()
            return

        self._overlay_mix_gen += 1
        gen = self._overlay_mix_gen
        self._edits_dir.mkdir(parents=True, exist_ok=True)
        # Alternate filenames so QMediaPlayer always reloads cleanly without file locking
        slot = gen % 2
        dst_wav = self._edits_dir / f"_layer_mix_{audio.id}_{slot}.wav"

        worker = OverlayMixWorker(gen, audio.id, audio.path, active_overlays, dst_wav, self)
        worker.finished_ok.connect(
            lambda g, aid, wav_path, w=worker: self._on_overlay_mix_ready(g, aid, wav_path, w)
        )
        worker.failed.connect(
            lambda g, err, w=worker: self._on_overlay_mix_failed(g, err, w)
        )
        self._workers.append(worker)
        worker.start()

    def _on_overlay_mix_ready(self, gen: int, audio_id: str, wav_path: str, worker: QThread) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()
        if gen != self._overlay_mix_gen:
            return
        self._overlay_mix_paths[audio_id] = wav_path
        if audio_id == self._active_audio_id:
            self._swap_active_playback_source()

    def _on_overlay_mix_failed(self, _gen: int, err: str, worker: QThread) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()
        self.statusBar().showMessage(f"Layer 2 mix failed: {err}")

    def _swap_active_playback_source(self) -> None:
        """Swap QMediaPlayer between clean base track and mixed Layer 2 WAV without stopping playback."""
        audio = self._project.get_audio(self._active_audio_id) if self._active_audio_id else None
        if audio is None:
            return
        target_path = self._playback_path_for_audio(audio)
        cur_url = self._player.source().toLocalFile()
        if cur_url and os.path.abspath(cur_url) == os.path.abspath(target_path):
            return

        was_playing = (
            self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
            or self._pending_autoplay
        )
        saved_pos = self._current_playhead_sec()
        self._pending_seek_ms = int(saved_pos * 1000)
        self._pending_autoplay = was_playing
        self._awaiting_source_loading = True
        self._swap_resume_gen += 1
        resume_gen = self._swap_resume_gen
        self._seek_guard_until = time.monotonic() + 0.5
        self._player.setSource(QUrl.fromLocalFile(target_path))
        if was_playing:
            QTimer.singleShot(80, lambda g=resume_gen: self._ensure_swap_resumed(g))

    def _sync_extra_timeline_end(self) -> None:
        if not self._active_audio_id:
            self.waveform.set_extra_timeline_end(0.0)
            return
        max_ov = max((c.end_sec for c in self._project.overlays_for_audio(self._active_audio_id)), default=0.0)
        max_reg = max((r.end_sec for r in self._project.regions_for_audio(self._active_audio_id)), default=0.0)
        self.waveform.set_extra_timeline_end(max(max_ov, max_reg))

    def _refresh_overlay_track(self) -> None:
        if not self._active_audio_id:
            self.overlay_track.set_clips([], None)
            self._update_overlay_controls()
            return
        clips = self._project.overlays_for_audio(self._active_audio_id)
        if self._selected_overlay_id and not any(c.id == self._selected_overlay_id for c in clips):
            self._selected_overlay_id = None
        self._sync_extra_timeline_end()
        self.overlay_track.set_clips(clips, self._selected_overlay_id)
        tl_end = self.waveform.timeline_end_sec()
        audio_end = self.waveform._audio.duration_sec if self.waveform._audio else 0.0
        self.overlay_track.set_view_range(
            self.waveform._view_start, self.waveform._view_end, tl_end, audio_end_sec=audio_end
        )
        self._update_overlay_controls()

    def _update_overlay_controls(self) -> None:
        clip = self._project.get_overlay(self._selected_overlay_id) if self._selected_overlay_id else None
        has_clip = clip is not None

        self.btn_layer_dup.setEnabled(has_clip)
        self.btn_layer_mute_clip.setEnabled(has_clip)
        self.ov_vol_spin.setEnabled(has_clip)
        self.btn_layer_del_clip.setEnabled(has_clip)

        if clip is not None:
            self._updating_overlay_controls = True
            try:
                self.ov_vol_spin.setValue(clip.volume)
                self.btn_layer_mute_clip.setChecked(clip.muted)
            finally:
                self._updating_overlay_controls = False
        else:
            self.btn_layer_mute_clip.setChecked(False)

    # ------------------------------------------------------------------
    # Refresh Helpers
    # ------------------------------------------------------------------
    def _refresh_all_views(self) -> None:
        self._refresh_audio_list()
        self._refresh_waveform_regions()
        self._refresh_overlay_track()
        self._refresh_phase_dashboard()
        self._refresh_all_regions_list()
        self._refresh_inspector()
        self._refresh_heist_sim_bar()
        self._update_edit_buttons_state()

    def _refresh_audio_list(self) -> None:
        self.audio_list.blockSignals(True)
        self.audio_list.clear()
        for entry in self._project.audio_files:
            regs = self._project.regions_for_audio(entry.id)
            phase_tags = []
            seen = set()
            for r in regs:
                tag = PHASE_INFO[r.phase].short_label
                if tag not in seen:
                    seen.add(tag)
                    phase_tags.append(tag)
            tags_str = f"  [{', '.join(phase_tags)}]" if phase_tags else "  [No phases yet]"
            dur_str = format_time(entry.duration_sec, False) if entry.duration_sec > 0 else "..."
            edited_tag = " (edited)" if entry.is_edited else ""
            item = QListWidgetItem(f"{entry.filename}{edited_tag}\n{dur_str}{tags_str}")
            item.setData(Qt.ItemDataRole.UserRole, entry.id)
            item.setData(Qt.ItemDataRole.UserRole + 1, entry.path)
            item.setData(Qt.ItemDataRole.UserRole + 2, float(entry.duration_sec))
            item.setToolTip(f"{entry.path}\nDrag onto Layer 2 below to overlay on the active track.")
            self.audio_list.addItem(item)
            if entry.id == self._active_audio_id:
                self.audio_list.setCurrentItem(item)
        self.audio_list.blockSignals(False)

    def _refresh_waveform_regions(self) -> None:
        if self._active_audio_id:
            self.waveform.set_regions(
                self._project.regions_for_audio(self._active_audio_id),
                self._selected_region_id,
            )

    def _refresh_phase_dashboard(self) -> None:
        for phase in ALL_PHASES:
            loops = self._project.regions_for_phase(phase, RegionRole.LOOP)
            intros = self._project.regions_for_phase(phase, RegionRole.INTRO)
            lbl = self._phase_status_labels[phase]
            btn = self._phase_play_btns[phase]

            parts: list[str] = []
            if intros:
                r = intros[0]
                a = self._project.get_audio(r.audio_id)
                fname = a.filename if a else "?"
                parts.append(
                    f"Intro: {format_time(r.start_sec, False)}–{format_time(r.end_sec, False)} ({fname})"
                )
            if loops:
                if len(loops) == 1:
                    r = loops[0]
                    a = self._project.get_audio(r.audio_id)
                    fname = a.filename if a else "?"
                    parts.append(
                        f"Loop: {format_time(r.start_sec, False)}–{format_time(r.end_sec, False)} ({fname})"
                    )
                else:
                    parts.append(f"{len(loops)} randomized loop variants")

            if parts:
                lbl.setText("\n".join(parts))
                lbl.setStyleSheet("color:#cbd5e1; font-size:11px; border:none; background:transparent;")
                btn.setEnabled(True)
            else:
                lbl.setText("Unassigned")
                lbl.setStyleSheet("color:#64748b; font-size:11px; border:none; background:transparent;")
                btn.setEnabled(False)

    def _refresh_all_regions_list(self) -> None:
        self.all_regions_list.blockSignals(True)
        self.all_regions_list.clear()
        phase_order = {p: i for i, p in enumerate(ALL_PHASES)}
        sorted_regions = sorted(
            self._project.regions,
            key=lambda r: (phase_order.get(r.phase, 99), r.role != RegionRole.INTRO, r.start_sec),
        )
        for r in sorted_regions:
            info = PHASE_INFO[r.phase]
            audio = self._project.get_audio(r.audio_id)
            fname = audio.filename if audio else "?"
            role_txt = "Intro" if r.role == RegionRole.INTRO else "Loop"
            item = QListWidgetItem(
                f"● {info.short_label} ({role_txt})  "
                f"{format_time(r.start_sec, False)}–{format_time(r.end_sec, False)}\n"
                f"    {fname}"
            )
            item.setForeground(QColor(info.color_hex))
            item.setData(Qt.ItemDataRole.UserRole, r.id)
            self.all_regions_list.addItem(item)
            if r.id == self._selected_region_id:
                self.all_regions_list.setCurrentItem(item)
        self.all_regions_list.blockSignals(False)

    def _highlight_in_all_regions_list(self) -> None:
        self.all_regions_list.blockSignals(True)
        for i in range(self.all_regions_list.count()):
            item = self.all_regions_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == self._selected_region_id:
                self.all_regions_list.setCurrentRow(i)
                break
        self.all_regions_list.blockSignals(False)

    def _refresh_inspector(self) -> None:
        region = self._project.get_region(self._selected_region_id) if self._selected_region_id else None
        enabled = region is not None
        for w in (
            self.insp_phase_combo,
            self.insp_role_combo,
            self.insp_start_spin,
            self.insp_end_spin,
            self.insp_set_start_btn,
            self.insp_set_end_btn,
            self.insp_fade_in,
            self.insp_fade_out,
            self.insp_fade_curve,
            self.insp_vol,
            self.insp_weight,
            self.insp_snap_btn,
            self.insp_delete_btn,
        ):
            w.setEnabled(enabled)

        if not region:
            self.insp_dur_lbl.setText("Duration: —")
            return

        self._updating_inspector = True
        try:
            idx_p = self.insp_phase_combo.findData(region.phase)
            if idx_p >= 0:
                self.insp_phase_combo.setCurrentIndex(idx_p)
            idx_r = self.insp_role_combo.findData(region.role)
            if idx_r >= 0:
                self.insp_role_combo.setCurrentIndex(idx_r)
            idx_c = self.insp_fade_curve.findData(region.fade_curve)
            if idx_c >= 0:
                self.insp_fade_curve.setCurrentIndex(idx_c)
            self.insp_start_spin.setValue(region.start_sec)
            self.insp_end_spin.setValue(region.end_sec)
            self.insp_fade_in.setValue(region.fade_in_ms)
            self.insp_fade_out.setValue(region.fade_out_ms)
            self.insp_vol.setValue(region.volume)
            self.insp_weight.setValue(region.weight)
            self.insp_dur_lbl.setText(f"Duration: {region.duration:.2f}s")
        finally:
            self._updating_inspector = False

    def closeEvent(self, event) -> None:  # noqa: N802
        self._ui_timer.stop()
        self._overlay_mix_timer.stop()
        self._player.stop()
        for w in list(self._workers):
            if w.isRunning():
                w.quit()
                w.wait(1500)
        # Clean up temporary Layer 2 mix WAVs & any unsaved/orphaned working edits
        # (files referenced by saved .json projects in jsons/ are always preserved!)
        extra = [self._project_filepath] if self._project_filepath else None
        prune_unused_edits(self._edits_dir, self._jsons_dir, extra_project_files=extra)
        super().closeEvent(event)
