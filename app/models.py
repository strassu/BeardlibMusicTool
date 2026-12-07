"""Core data models for BeardLib Music Tool."""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class MusicPhase(str, Enum):
    """PAYDAY 2 / BeardLib music phases."""

    SETUP = "setup"
    CONTROL = "control"
    ANTICIPATION = "anticipation"
    ASSAULT = "assault"
    MENU = "menu"


class RegionRole(str, Enum):
    """Whether a region is the main loop (source) or one-shot intro (start_source)."""

    LOOP = "loop"
    INTRO = "intro"


@dataclass(frozen=True)
class PhaseInfo:
    """Display metadata and BeardLib documentation for a music phase."""

    phase: MusicPhase
    label: str
    short_label: str
    beardlib_event: str
    color_hex: str
    description: str
    is_heist_phase: bool = True


PHASE_INFO: dict[MusicPhase, PhaseInfo] = {
    MusicPhase.SETUP: PhaseInfo(
        phase=MusicPhase.SETUP,
        label="Setup / Stealth",
        short_label="Setup",
        beardlib_event="setup",
        color_hex="#22c55e",
        description="Plays during Stealth / quiet planning before the alarm goes off.",
        is_heist_phase=True,
    ),
    MusicPhase.CONTROL: PhaseInfo(
        phase=MusicPhase.CONTROL,
        label="Control / Fade",
        short_label="Control",
        beardlib_event="control",
        color_hex="#38bdf8",
        description="Plays after an assault wave fades (lull/cooldown) or right as loud begins.",
        is_heist_phase=True,
    ),
    MusicPhase.ANTICIPATION: PhaseInfo(
        phase=MusicPhase.ANTICIPATION,
        label="Anticipation / Build",
        short_label="Build",
        beardlib_event="anticipation",
        color_hex="#f59e0b",
        description="Tension buildup right before a police assault wave drops (~30s in-game).",
        is_heist_phase=True,
    ),
    MusicPhase.ASSAULT: PhaseInfo(
        phase=MusicPhase.ASSAULT,
        label="Assault",
        short_label="Assault",
        beardlib_event="assault",
        color_hex="#ef4444",
        description="High-intensity main combat loop during active police assault waves.",
        is_heist_phase=True,
    ),
    MusicPhase.MENU: PhaseInfo(
        phase=MusicPhase.MENU,
        label="Menu Music",
        short_label="Menu",
        beardlib_event="menu",
        color_hex="#a855f7",
        description="Optional Main Menu / Lobby soundtrack (BeardLib MenuMusic module).",
        is_heist_phase=False,
    ),
}

HEIST_PHASES: tuple[MusicPhase, ...] = (
    MusicPhase.SETUP,
    MusicPhase.CONTROL,
    MusicPhase.ANTICIPATION,
    MusicPhase.ASSAULT,
)

ALL_PHASES: tuple[MusicPhase, ...] = (
    MusicPhase.SETUP,
    MusicPhase.CONTROL,
    MusicPhase.ANTICIPATION,
    MusicPhase.ASSAULT,
    MusicPhase.MENU,
)

SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (
    ".mp3",
    ".wav",
    ".ogg",
    ".flac",
    ".m4a",
    ".opus",
    ".aac",
    ".wma",
    ".aiff",
    ".aif",
)


def slugify_track_id(text: str) -> str:
    """Convert a human-readable mod name into a valid BeardLib lowercase ID."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    cleaned = cleaned.strip("_")
    if not cleaned:
        return "custom_heist_track"
    if cleaned[0].isdigit():
        cleaned = f"track_{cleaned}"
    return cleaned


def sanitize_folder_name(text: str) -> str:
    """Convert a mod name into a safe cross-platform directory name."""
    cleaned = text.strip()
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(". ")
    return cleaned or "Custom BeardLib Music"


def format_time(seconds: float, include_ms: bool = True) -> str:
    """Format seconds as MM:SS.mmm or MM:SS."""
    seconds = max(0.0, float(seconds))
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    if include_ms:
        return f"{mins:02d}:{rem:06.3f}"
    return f"{mins:02d}:{int(rem):02d}"


FADE_CURVES: tuple[tuple[str, str], ...] = (
    ("qsin", "Smooth (Sine)"),
    ("hsin", "S-Curve"),
    ("tri", "Linear"),
    ("exp", "Exponential"),
    ("log", "Logarithmic"),
)

_VALID_FADE_CURVES = {code for code, _ in FADE_CURVES}


def evaluate_fade_curve(t: float, curve: str = "qsin") -> float:
    """Evaluate a normalized fade ramp at t in [0.0, 1.0] -> gain in [0.0, 1.0].

    Matches FFmpeg's afade curve shapes visually and audibly.
    """
    t = max(0.0, min(1.0, float(t)))
    if curve == "tri":
        return t
    if curve == "hsin":
        return 0.5 * (1.0 - math.cos(math.pi * t))
    if curve == "exp":
        return t * t * t
    if curve == "log":
        return math.sqrt(t)
    # Default: "qsin" (quarter sine wave — smooth equal-power feel)
    return math.sin(0.5 * math.pi * t)


def evaluate_region_fade_gain(region: PhaseRegion, pos_sec: float) -> float:
    """Compute live fade envelope multiplier (0.0..1.0) for a region at pos_sec."""
    if pos_sec < region.start_sec or pos_sec > region.end_sec:
        return 1.0
    duration = region.duration
    if duration <= 0.0:
        return 1.0

    fade_in_sec = max(0.0, region.fade_in_ms / 1000.0)
    fade_out_sec = max(0.0, region.fade_out_ms / 1000.0)
    if fade_in_sec + fade_out_sec > duration:
        scale = duration / (fade_in_sec + fade_out_sec)
        fade_in_sec *= scale
        fade_out_sec *= scale

    gain = 1.0
    rel = pos_sec - region.start_sec
    if fade_in_sec > 0.001 and rel < fade_in_sec:
        gain = min(gain, evaluate_fade_curve(rel / fade_in_sec, region.fade_curve))
    rem = region.end_sec - pos_sec
    if fade_out_sec > 0.001 and rem < fade_out_sec:
        gain = min(gain, evaluate_fade_curve(rem / fade_out_sec, region.fade_curve))
    return max(0.0, min(1.0, gain))


@dataclass
class PhaseRegion:
    """A time range on a specific audio file assigned to a BeardLib music phase."""

    id: str
    audio_id: str
    phase: MusicPhase
    role: RegionRole = RegionRole.LOOP
    start_sec: float = 0.0
    end_sec: float = 10.0
    fade_in_ms: int = 0
    fade_out_ms: int = 0
    fade_curve: str = "qsin"
    volume: float = 1.0
    weight: int = 1

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "audio_id": self.audio_id,
            "phase": self.phase.value,
            "role": self.role.value,
            "start_sec": round(self.start_sec, 4),
            "end_sec": round(self.end_sec, 4),
            "fade_in_ms": int(self.fade_in_ms),
            "fade_out_ms": int(self.fade_out_ms),
            "fade_curve": self.fade_curve if self.fade_curve in _VALID_FADE_CURVES else "qsin",
            "volume": round(float(self.volume), 3),
            "weight": int(self.weight),
        }

    @classmethod
    def from_dict(cls, data: dict) -> PhaseRegion:
        curve = str(data.get("fade_curve", "qsin"))
        if curve not in _VALID_FADE_CURVES:
            curve = "qsin"
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:10]),
            audio_id=str(data["audio_id"]),
            phase=MusicPhase(data["phase"]),
            role=RegionRole(data.get("role", RegionRole.LOOP.value)),
            start_sec=float(data.get("start_sec", 0.0)),
            end_sec=float(data.get("end_sec", 0.0)),
            fade_in_ms=int(data.get("fade_in_ms", 0)),
            fade_out_ms=int(data.get("fade_out_ms", 0)),
            fade_curve=curve,
            volume=float(data.get("volume", 1.0)),
            weight=max(1, int(data.get("weight", 1))),
        )


@dataclass
class AudioFileEntry:
    """A loaded source audio file plus its decoded analysis metadata."""

    id: str
    path: str
    original_path: str = ""
    duration_sec: float = 0.0
    sample_rate: int = 44100
    channels: int = 2
    codec: str = ""
    # Runtime-only fields (not serialized to JSON)
    pcm_mono: Optional[object] = field(default=None, repr=False, compare=False)
    pcm_sample_rate: int = field(default=22050, repr=False, compare=False)
    peaks_min: Optional[object] = field(default=None, repr=False, compare=False)
    peaks_max: Optional[object] = field(default=None, repr=False, compare=False)
    peaks_rms: Optional[object] = field(default=None, repr=False, compare=False)
    peak_pyramid: Optional[object] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.original_path:
            self.original_path = self.path

    @property
    def filename(self) -> str:
        return os.path.basename(self.original_path or self.path)

    @property
    def is_edited(self) -> bool:
        return bool(self.original_path and os.path.abspath(self.path) != os.path.abspath(self.original_path))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "path": self.path,
            "original_path": self.original_path,
            "duration_sec": round(self.duration_sec, 4),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "codec": self.codec,
        }

    @classmethod
    def from_dict(cls, data: dict) -> AudioFileEntry:
        path = str(data["path"])
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:10]),
            path=path,
            original_path=str(data.get("original_path") or path),
            duration_sec=float(data.get("duration_sec", 0.0)),
            sample_rate=int(data.get("sample_rate", 44100)),
            channels=int(data.get("channels", 2)),
            codec=str(data.get("codec", "")),
        )


LOUDNESS_PRESETS: tuple[tuple[str, str], ...] = (
    ("pd2_punchy", "PD2 Punchy (Loud -6.5 / Stealth -16.5)"),
    ("pd2_loud", "PD2 Loud (All -7.5 LUFS)"),
    ("balanced", "Balanced (All -10 LUFS)"),
    ("gentle", "Gentle (All -14 LUFS)"),
    ("off", "Off (Original Volume)"),
)


@dataclass
class OverlayClip:
    """An audio clip placed on the secondary Layer 2 overlay track beneath a host audio file."""

    id: str
    host_audio_id: str
    source_path: str
    name: str
    offset_sec: float = 0.0
    duration_sec: float = 0.0
    volume: float = 0.85
    fade_in_ms: int = 0
    fade_out_ms: int = 0
    muted: bool = False
    # Runtime-only overview peaks for fast rendering inside clip block
    peaks_min: Optional[object] = field(default=None, repr=False, compare=False)
    peaks_max: Optional[object] = field(default=None, repr=False, compare=False)
    peaks_rms: Optional[object] = field(default=None, repr=False, compare=False)

    @property
    def end_sec(self) -> float:
        return self.offset_sec + max(0.0, self.duration_sec)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "host_audio_id": self.host_audio_id,
            "source_path": self.source_path,
            "name": self.name,
            "offset_sec": round(float(self.offset_sec), 4),
            "duration_sec": round(float(self.duration_sec), 4),
            "volume": round(float(self.volume), 3),
            "fade_in_ms": int(self.fade_in_ms),
            "fade_out_ms": int(self.fade_out_ms),
            "muted": bool(self.muted),
        }

    @classmethod
    def from_dict(cls, data: dict) -> OverlayClip:
        src = str(data["source_path"])
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:10]),
            host_audio_id=str(data["host_audio_id"]),
            source_path=src,
            name=str(data.get("name") or os.path.basename(src)),
            offset_sec=max(0.0, float(data.get("offset_sec", 0.0))),
            duration_sec=max(0.0, float(data.get("duration_sec", 0.0))),
            volume=float(data.get("volume", 0.85)),
            fade_in_ms=int(data.get("fade_in_ms", 0)),
            fade_out_ms=int(data.get("fade_out_ms", 0)),
            muted=bool(data.get("muted", False)),
        )


@dataclass
class ProjectState:
    """Complete serializable state of a BeardLib Music Tool project."""

    mod_name: str = "My Custom Heist Music"
    track_id: str = "my_custom_heist_music"
    global_volume: float = 1.0
    normalize_preset: str = "pd2_punchy"
    ogg_quality: int = 7
    output_dir: str = ""
    audio_files: list[AudioFileEntry] = field(default_factory=list)
    regions: list[PhaseRegion] = field(default_factory=list)
    overlay_clips: list[OverlayClip] = field(default_factory=list)

    def get_audio(self, audio_id: str) -> Optional[AudioFileEntry]:
        for entry in self.audio_files:
            if entry.id == audio_id:
                return entry
        return None

    def get_region(self, region_id: str) -> Optional[PhaseRegion]:
        for region in self.regions:
            if region.id == region_id:
                return region
        return None

    def get_overlay(self, overlay_id: str) -> Optional[OverlayClip]:
        for clip in self.overlay_clips:
            if clip.id == overlay_id:
                return clip
        return None

    def regions_for_audio(self, audio_id: str) -> list[PhaseRegion]:
        return [r for r in self.regions if r.audio_id == audio_id]

    def overlays_for_audio(self, audio_id: str) -> list[OverlayClip]:
        return [c for c in self.overlay_clips if c.host_audio_id == audio_id]

    def regions_for_phase(
        self, phase: MusicPhase, role: Optional[RegionRole] = None
    ) -> list[PhaseRegion]:
        result = [r for r in self.regions if r.phase == phase]
        if role is not None:
            result = [r for r in result if r.role == role]
        return result

    def save(self, filepath: str | Path) -> None:
        payload = {
            "version": 3,
            "mod_name": self.mod_name,
            "track_id": self.track_id,
            "global_volume": round(float(self.global_volume), 3),
            "normalize_preset": self.normalize_preset,
            "ogg_quality": int(self.ogg_quality),
            "output_dir": self.output_dir,
            "audio_files": [a.to_dict() for a in self.audio_files],
            "regions": [r.to_dict() for r in self.regions],
            "overlay_clips": [c.to_dict() for c in self.overlay_clips],
        }
        Path(filepath).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, filepath: str | Path) -> ProjectState:
        raw = json.loads(Path(filepath).read_text(encoding="utf-8"))
        preset = raw.get("normalize_preset")
        if preset is None:
            # Backward-compatible migration from v1/v2 projects
            old_lufs = raw.get("normalize_lufs", "missing")
            if old_lufs is None:
                preset = "off"
            elif isinstance(old_lufs, (int, float)) and old_lufs <= -13.0:
                preset = "gentle"
            elif isinstance(old_lufs, (int, float)) and old_lufs <= -10.5:
                preset = "balanced"
            else:
                preset = "pd2_punchy"
        valid_presets = {k for k, _ in LOUDNESS_PRESETS}
        if preset not in valid_presets:
            preset = "pd2_punchy"

        state = cls(
            mod_name=str(raw.get("mod_name", "My Custom Heist Music")),
            track_id=str(raw.get("track_id", "my_custom_heist_music")),
            global_volume=float(raw.get("global_volume", 1.0)),
            normalize_preset=str(preset),
            ogg_quality=int(raw.get("ogg_quality", 7)),
            output_dir=str(raw.get("output_dir", "")),
            audio_files=[
                AudioFileEntry.from_dict(item) for item in raw.get("audio_files", [])
            ],
            regions=[
                PhaseRegion.from_dict(item) for item in raw.get("regions", [])
            ],
            overlay_clips=[
                OverlayClip.from_dict(item) for item in raw.get("overlay_clips", [])
            ],
        )
        valid_audio_ids = {a.id for a in state.audio_files}
        state.regions = [r for r in state.regions if r.audio_id in valid_audio_ids]
        state.overlay_clips = [c for c in state.overlay_clips if c.host_audio_id in valid_audio_ids]
        return state
