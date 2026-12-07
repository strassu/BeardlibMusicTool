"""Lossless FFmpeg-backed audio editing operations (cut, trim, copy/paste, move, silence)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Iterable, Optional

from .models import OverlayClip, PhaseRegion
from .runtime import get_ffmpeg_executable, subprocess_kwargs


MIN_SLICE_SEC = 0.05
# 16-bit compressed lossless FLAC: halves working file sizes vs accidental 24-bit float-upscaled FLAC
# while preserving full CD/stream quality for PAYDAY 2 44.1kHz Ogg Vorbis export.
FLAC_ENCODE_ARGS = ["-c:a", "flac", "-sample_fmt", "s16", "-compression_level", "6"]


def _run_ffmpeg(cmd: list[str], action_name: str) -> None:
    resolved_cmd = list(cmd)
    if resolved_cmd and resolved_cmd[0] == "ffmpeg":
        resolved_cmd[0] = get_ffmpeg_executable()
    proc = subprocess.run(
        resolved_cmd,
        capture_output=True,
        text=True,
        check=False,
        **subprocess_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Audio edit '{action_name}' failed:\n{proc.stderr.strip() or 'unknown ffmpeg error'}"
        )


def _concat_filter(labels: list[str], out_label: str, crossfade_sec: float = 0.008) -> str:
    """Concatenate labeled audio streams with tiny anti-click crossfades."""
    if len(labels) == 1:
        return f"[{labels[0]}]anull[{out_label}]"

    if crossfade_sec <= 0.0:
        joined = "".join(f"[{lbl}]" for lbl in labels)
        return f"{joined}concat=n={len(labels)}:v=0:a=1[{out_label}]"

    parts: list[str] = []
    cur = labels[0]
    for idx, nxt in enumerate(labels[1:], start=1):
        target = out_label if idx == len(labels) - 1 else f"xf{idx}"
        parts.append(
            f"[{cur}][{nxt}]acrossfade=d={crossfade_sec:.4f}:c1=tri:c2=tri[{target}]"
        )
        cur = target
    return ";".join(parts)


def extract_range(src_path: str, dst_path: Path, start_sec: float, end_sec: float) -> Path:
    """Extract [start_sec, end_sec] into a standalone lossless FLAC clip (for Copy/Cut/Trim)."""
    if end_sec - start_sec < MIN_SLICE_SEC:
        raise ValueError("Selection is too short (minimum 0.05s).")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    af = f"atrim=start={start_sec:.6f}:end={end_sec:.6f},asetpts=PTS-STARTPTS"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            src_path,
            "-vn",
            "-sn",
            "-dn",
            "-af",
            af,
            *FLAC_ENCODE_ARGS,
            str(dst_path),
        ],
        "extract_range",
    )
    return dst_path


def delete_range(
    src_path: str,
    dst_path: Path,
    duration_sec: float,
    start_sec: float,
    end_sec: float,
    crossfade_ms: float = 8.0,
) -> Path:
    """Ripple-delete [start_sec, end_sec] and smoothly join the remaining audio."""
    start = max(0.0, min(duration_sec, start_sec))
    end = max(start, min(duration_sec, end_sec))
    if end - start < MIN_SLICE_SEC:
        raise ValueError("Selection is too short to cut.")

    has_left = start >= MIN_SLICE_SEC
    has_right = (duration_sec - end) >= MIN_SLICE_SEC
    if not has_left and not has_right:
        raise ValueError("Cannot delete the entire audio file. Leave at least 0.05s of audio.")

    dst_path.parent.mkdir(parents=True, exist_ok=True)

    if has_left and not has_right:
        return extract_range(src_path, dst_path, 0.0, start)
    if has_right and not has_left:
        return extract_range(src_path, dst_path, end, duration_sec)

    xf = min(crossfade_ms / 1000.0, start * 0.25, (duration_sec - end) * 0.25)
    fc = (
        f"[0:a]atrim=start=0:end={start:.6f},asetpts=PTS-STARTPTS[a0];"
        f"[0:a]atrim=start={end:.6f}:end={duration_sec:.6f},asetpts=PTS-STARTPTS[a1];"
        + _concat_filter(["a0", "a1"], "out", crossfade_sec=xf)
    )
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            src_path,
            "-vn",
            "-sn",
            "-dn",
            "-filter_complex",
            fc,
            "-map",
            "[out]",
            *FLAC_ENCODE_ARGS,
            str(dst_path),
        ],
        "delete_range",
    )
    return dst_path


def insert_clip(
    src_path: str,
    clip_path: str,
    dst_path: Path,
    duration_sec: float,
    insert_at_sec: float,
    crossfade_ms: float = 8.0,
) -> Path:
    """Insert an external clip into src_path at insert_at_sec with anti-click crossfades."""
    pos = max(0.0, min(duration_sec, insert_at_sec))
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    has_left = pos >= MIN_SLICE_SEC
    has_right = (duration_sec - pos) >= MIN_SLICE_SEC

    parts: list[str] = []
    labels: list[str] = []

    if has_left:
        parts.append(
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"atrim=start=0:end={pos:.6f},asetpts=PTS-STARTPTS[left]"
        )
        labels.append("left")

    parts.append(
        "[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
        "asetpts=PTS-STARTPTS[clip]"
    )
    labels.append("clip")

    if has_right:
        parts.append(
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"atrim=start={pos:.6f}:end={duration_sec:.6f},asetpts=PTS-STARTPTS[right]"
        )
        labels.append("right")

    xf = crossfade_ms / 1000.0
    if has_left:
        xf = min(xf, pos * 0.25)
    if has_right:
        xf = min(xf, (duration_sec - pos) * 0.25)

    parts.append(_concat_filter(labels, "out", crossfade_sec=xf))
    fc = ";".join(parts)

    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            src_path,
            "-i",
            clip_path,
            "-vn",
            "-sn",
            "-dn",
            "-filter_complex",
            fc,
            "-map",
            "[out]",
            *FLAC_ENCODE_ARGS,
            str(dst_path),
        ],
        "insert_clip",
    )
    return dst_path


def move_range(
    src_path: str,
    dst_path: Path,
    duration_sec: float,
    src_start: float,
    src_end: float,
    dest_sec: float,
    crossfade_ms: float = 8.0,
) -> Path:
    """Cut [src_start, src_end] out of src_path and insert it at dest_sec.

    If dest_sec > duration_sec, appends silence padding past the shortened track's end
    so the slice lands cleanly at (dest_sec - (src_end - src_start)) in the slack tail.
    """
    s1 = max(0.0, min(duration_sec, src_start))
    s2 = max(s1, min(duration_sec, src_end))
    length = s2 - s1
    if length < MIN_SLICE_SEC:
        raise ValueError("Selected slice is too short to move.")

    dest = max(0.0, dest_sec)
    if s1 <= dest <= s2:
        raise ValueError("Move destination is inside the selected slice. Move the playhead outside the selection first.")

    dst_path.parent.mkdir(parents=True, exist_ok=True)

    # Case 1: Moving past the original track end (into timeline slack) -> pad silence gap before slice
    if dest > duration_sec + 0.01:
        new_start = max(0.0, dest - length)
        rem_slices: list[tuple[float, float]] = []
        for a, b in ((0.0, s1), (s2, duration_sec)):
            if b - a >= MIN_SLICE_SEC:
                rem_slices.append((a, b))
        rem_len = sum(b - a for a, b in rem_slices)
        gap_sec = max(0.0, new_start - rem_len)

        parts: list[str] = []
        labels: list[str] = []
        for idx, (a, b) in enumerate(rem_slices):
            lbl = f"r{idx}"
            parts.append(
                f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
                f"atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[{lbl}]"
            )
            labels.append(lbl)
        if gap_sec >= 0.01:
            parts.append(f"aevalsrc=0:c=stereo:s=44100:d={gap_sec:.6f}[gap]")
            labels.append("gap")
        parts.append(
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"atrim=start={s1:.6f}:end={s2:.6f},asetpts=PTS-STARTPTS[moved]"
        )
        labels.append("moved")
        parts.append(_concat_filter(labels, "out", crossfade_sec=0.0))
        fc = ";".join(parts)
        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                src_path,
                "-vn",
                "-sn",
                "-dn",
                "-filter_complex",
                fc,
                "-map",
                "[out]",
                *FLAC_ENCODE_ARGS,
                str(dst_path),
            ],
            "move_range",
        )
        return dst_path

    dest = min(duration_sec, dest)

    # Case 2: Moving within original track bounds
    slices: list[tuple[float, float]] = []
    if dest < s1:
        # [0..dest] + [s1..s2] + [dest..s1] + [s2..dur]
        candidates = [(0.0, dest), (s1, s2), (dest, s1), (s2, duration_sec)]
    else:
        # [0..s1] + [s2..dest] + [s1..s2] + [dest..dur]
        candidates = [(0.0, s1), (s2, dest), (s1, s2), (dest, duration_sec)]

    for a, b in candidates:
        if b - a >= MIN_SLICE_SEC:
            slices.append((a, b))

    min_len = min(b - a for a, b in slices)
    xf = min(crossfade_ms / 1000.0, min_len * 0.25)

    parts: list[str] = []
    labels: list[str] = []
    for idx, (a, b) in enumerate(slices):
        lbl = f"s{idx}"
        parts.append(f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[{lbl}]")
        labels.append(lbl)

    parts.append(_concat_filter(labels, "out", crossfade_sec=xf))
    fc = ";".join(parts)

    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            src_path,
            "-vn",
            "-sn",
            "-dn",
            "-filter_complex",
            fc,
            "-map",
            "[out]",
            *FLAC_ENCODE_ARGS,
            str(dst_path),
        ],
        "move_range",
    )
    return dst_path


def silence_range(
    src_path: str,
    dst_path: Path,
    start_sec: float,
    end_sec: float,
) -> Path:
    """Mute [start_sec, end_sec] in place without changing total track duration."""
    if end_sec - start_sec < MIN_SLICE_SEC:
        raise ValueError("Selection is too short to silence.")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    af = f"volume=enable='between(t,{start_sec:.6f},{end_sec:.6f})':volume=0"
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            src_path,
            "-vn",
            "-sn",
            "-dn",
            "-af",
            af,
            *FLAC_ENCODE_ARGS,
            str(dst_path),
        ],
        "silence_range",
    )
    return dst_path


# ----------------------------------------------------------------------
# Region timestamp adjustment helpers after timeline edits
# ----------------------------------------------------------------------
def adjust_regions_after_delete(
    regions: list[PhaseRegion], audio_id: str, cut_start: float, cut_end: float
) -> list[PhaseRegion]:
    """Shift/trim regions on audio_id after ripple-deleting [cut_start, cut_end]."""
    cut_len = cut_end - cut_start
    updated: list[PhaseRegion] = []
    for r in regions:
        if r.audio_id != audio_id:
            updated.append(r)
            continue
        if r.end_sec <= cut_start:
            updated.append(r)
        elif r.start_sec >= cut_end:
            r.start_sec = max(0.0, r.start_sec - cut_len)
            r.end_sec = max(r.start_sec + 0.08, r.end_sec - cut_len)
            updated.append(r)
        else:
            # Partially or fully overlapped cut
            new_start = min(r.start_sec, cut_start)
            new_end = (
                cut_start if r.end_sec <= cut_end else r.end_sec - cut_len
            )
            if new_end - new_start >= 0.08:
                r.start_sec = new_start
                r.end_sec = new_end
                updated.append(r)
    return updated


def adjust_regions_after_trim(
    regions: list[PhaseRegion], audio_id: str, keep_start: float, keep_end: float
) -> list[PhaseRegion]:
    """Shift/clamp regions on audio_id after trimming audio to [keep_start, keep_end]."""
    new_dur = keep_end - keep_start
    updated: list[PhaseRegion] = []
    for r in regions:
        if r.audio_id != audio_id:
            updated.append(r)
            continue
        s = max(0.0, r.start_sec - keep_start)
        e = min(new_dur, r.end_sec - keep_start)
        if e - s >= 0.08:
            r.start_sec = s
            r.end_sec = e
            updated.append(r)
    return updated


def adjust_regions_after_insert(
    regions: list[PhaseRegion], audio_id: str, insert_at: float, inserted_dur: float
) -> list[PhaseRegion]:
    """Shift regions after inserting inserted_dur seconds at insert_at."""
    for r in regions:
        if r.audio_id != audio_id:
            continue
        if r.start_sec >= insert_at:
            r.start_sec += inserted_dur
            r.end_sec += inserted_dur
        elif r.end_sec > insert_at:
            r.end_sec += inserted_dur
    return regions


def adjust_regions_after_move(
    regions: list[PhaseRegion],
    audio_id: str,
    src_start: float,
    src_end: float,
    dest_sec: float,
) -> tuple[list[PhaseRegion], float, float]:
    """Shift regions cleanly after moving [src_start, src_end] to dest_sec.

    Returns (updated_regions, new_slice_start, new_slice_end).
    """
    length = src_end - src_start
    if dest_sec < src_start:
        new_slice_start = dest_sec
    else:
        new_slice_start = max(0.0, dest_sec - length)
    new_slice_end = new_slice_start + length
    tol = 0.05

    for r in regions:
        if r.audio_id != audio_id:
            continue
        # Region contained inside the moved slice -> moves along with the audio slice!
        if r.start_sec >= src_start - tol and r.end_sec <= src_end + tol:
            delta = new_slice_start - src_start
            r.start_sec = max(0.0, r.start_sec + delta)
            r.end_sec = max(r.start_sec + 0.08, r.end_sec + delta)
        elif dest_sec < src_start:
            # Slice moved earlier: regions between [dest_sec, src_start] shift right by +length
            if r.start_sec >= dest_sec - tol and r.end_sec <= src_start + tol:
                r.start_sec += length
                r.end_sec += length
        else:
            # Slice moved later: regions between [src_end, dest_sec] shift left by -length
            if r.start_sec >= src_end - tol and r.end_sec <= dest_sec + tol:
                r.start_sec = max(0.0, r.start_sec - length)
                r.end_sec = max(r.start_sec + 0.08, r.end_sec - length)

    return regions, new_slice_start, new_slice_end


# ----------------------------------------------------------------------
# Dual-Track Overlay Mixing (Live Preview & BeardLib Export)
# ----------------------------------------------------------------------
def build_overlay_mix_args(
    base_path: str,
    overlays: list[OverlayClip],
    clip_window: Optional[tuple[float, float]] = None,
    post_filters: Optional[list[str]] = None,
) -> tuple[list[str], str, str]:
    """Build FFmpeg (-i inputs, filter_complex, out_label) mixing base audio + overlays.

    When clip_window=(win_start, win_end) is given, trims base & overlapping overlays to
    [win_start, win_end] aligned to t=0 before mixing.
    """
    active_overlays = [
        c for c in overlays if not c.muted and c.volume > 0.001 and os.path.isfile(c.source_path)
    ]

    if clip_window is not None:
        w_start, w_end = clip_window
        active_overlays = [
            c for c in active_overlays if c.offset_sec < w_end and c.end_sec > w_start
        ]

    inputs: list[str] = ["-i", base_path]
    parts: list[str] = []

    base_chain = ["aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"]
    if clip_window is not None:
        w_start, w_end = clip_window
        base_chain.append("apad")
        base_chain.append(f"atrim=start={w_start:.6f}:end={w_end:.6f}")
        base_chain.append("asetpts=PTS-STARTPTS")
    parts.append(f"[0:a]{','.join(base_chain)}[base]")

    mix_labels = ["base"]
    for idx, clip in enumerate(active_overlays, start=1):
        inputs.extend(["-i", clip.source_path])
        c_chain = ["aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"]

        # Optional per-clip fades applied in clip's local 0..dur coordinates
        dur = max(0.05, clip.duration_sec)
        fi = max(0.0, clip.fade_in_ms / 1000.0)
        fo = max(0.0, clip.fade_out_ms / 1000.0)
        if fi + fo > dur:
            sc = dur / (fi + fo)
            fi *= sc
            fo *= sc
        if fi > 0.001:
            c_chain.append(f"afade=t=in:st=0:d={fi:.4f}")
        if fo > 0.001:
            c_chain.append(f"afade=t=out:st={max(0.0, dur - fo):.4f}:d={fo:.4f}")

        if clip_window is not None:
            w_start, w_end = clip_window
            trim_s = max(0.0, w_start - clip.offset_sec)
            trim_e = min(dur, w_end - clip.offset_sec)
            if trim_e - trim_s < 0.01:
                continue
            c_chain.append(f"atrim=start={trim_s:.6f}:end={trim_e:.6f}")
            c_chain.append("asetpts=PTS-STARTPTS")
            delay_ms = max(0, int(round((clip.offset_sec - w_start) * 1000.0)))
        else:
            delay_ms = max(0, int(round(clip.offset_sec * 1000.0)))

        if abs(clip.volume - 1.0) > 1e-3:
            c_chain.append(f"volume={clip.volume:.4f}")
        if delay_ms > 0:
            c_chain.append(f"adelay={delay_ms}|{delay_ms}")

        lbl = f"ov{idx}"
        parts.append(f"[{idx}:a]{','.join(c_chain)}[{lbl}]")
        mix_labels.append(lbl)

    if len(mix_labels) == 1:
        mixed_label = "base"
    else:
        joined = "".join(f"[{lbl}]" for lbl in mix_labels)
        mix_dur = "first" if clip_window is not None else "longest"
        parts.append(
            f"{joined}amix=inputs={len(mix_labels)}:duration={mix_dur}:dropout_transition=0:normalize=0[mixed]"
        )
        mixed_label = "mixed"

    if post_filters:
        parts.append(f"[{mixed_label}]{','.join(post_filters)}[out]")
        out_label = "out"
    else:
        out_label = mixed_label

    return inputs, ";".join(parts), out_label


def render_overlay_mix(
    base_path: str,
    overlays: list[OverlayClip],
    dst_wav_path: Path,
) -> Path:
    """Render a fast, sample-accurate WAV mix of base_path + unmuted overlays for live playback."""
    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)
    inputs, fc, out_label = build_overlay_mix_args(
        base_path=base_path,
        overlays=overlays,
        clip_window=None,
        post_filters=["alimiter=limit=0.96:attack=3:release=40:level=false"],
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        *inputs,
        "-vn",
        "-sn",
        "-dn",
        "-filter_complex",
        fc,
        "-map",
        f"[{out_label}]",
        "-c:a",
        "pcm_s16le",
        str(dst_wav_path),
    ]
    _run_ffmpeg(cmd, "render_overlay_mix")
    return dst_wav_path


# ----------------------------------------------------------------------
# Edit Cache Deduplication & Safe Garbage Collection
# ----------------------------------------------------------------------
def _file_sha256_prefix(path: Path, hex_len: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:hex_len]


def dedupe_edit_file(path: Path, prefix: str = "edit") -> Path:
    """Content-hash deduplicate an edit/overlay FLAC inside edits/ so identical slices never duplicate."""
    if not path.is_file():
        return path
    digest = _file_sha256_prefix(path)
    canonical = path.parent / f"{prefix}_{digest}{path.suffix.lower()}"
    if os.path.abspath(str(canonical)) == os.path.abspath(str(path)):
        return canonical
    if canonical.is_file():
        try:
            path.unlink()
        except OSError:
            pass
        return canonical
    try:
        path.replace(canonical)
        return canonical
    except OSError:
        return path


def collect_saved_project_paths(
    jsons_dir: Path,
    extra_project_files: Optional[Iterable[Path]] = None,
) -> set[str]:
    """Collect every audio/overlay file path referenced by saved .json projects."""
    protected: set[str] = set()
    candidates: list[Path] = []
    if jsons_dir.is_dir():
        candidates.extend(jsons_dir.glob("*.json"))
    if extra_project_files:
        for p in extra_project_files:
            if p is not None and p.is_file():
                candidates.append(p)

    for jf in candidates:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(data, dict):
            continue
        for af in data.get("audio_files", []):
            if isinstance(af, dict):
                for key in ("path", "original_path"):
                    val = af.get(key)
                    if isinstance(val, str) and val:
                        protected.add(os.path.abspath(val))
        for ov in data.get("overlay_clips", []):
            if isinstance(ov, dict):
                val = ov.get("source_path")
                if isinstance(val, str) and val:
                    protected.add(os.path.abspath(val))
    return protected


def prune_unused_edits(
    edits_dir: Path,
    jsons_dir: Path,
    keep_paths: Optional[Iterable[str]] = None,
    extra_project_files: Optional[Iterable[Path]] = None,
) -> tuple[int, int]:
    """Delete orphaned working files inside edits/ not referenced by any saved project or active session.

    Returns (files_removed, bytes_freed).
    """
    if not edits_dir.is_dir():
        return 0, 0

    protected = collect_saved_project_paths(jsons_dir, extra_project_files)
    if keep_paths:
        for p in keep_paths:
            if p:
                protected.add(os.path.abspath(str(p)))

    removed_count = 0
    bytes_freed = 0
    for child in list(edits_dir.iterdir()):
        if not child.is_file():
            continue
        if child.suffix.lower() not in (".flac", ".wav"):
            continue
        norm = os.path.abspath(str(child))
        if norm in protected:
            continue
        try:
            size = child.stat().st_size
            child.unlink()
            removed_count += 1
            bytes_freed += size
        except OSError:
            pass
    return removed_count, bytes_freed
