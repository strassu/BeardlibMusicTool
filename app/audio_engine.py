"""Audio probing, PCM decoding, waveform peak generation, and FFT spectrum analysis."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .runtime import (
    find_binary,
    get_ffmpeg_executable,
    get_ffprobe_executable,
    subprocess_kwargs,
)


ANALYSIS_SAMPLE_RATE = 22050
DEFAULT_PEAK_BINS = 4000


@dataclass
class AudioProbeResult:
    """Metadata extracted from an audio file via ffprobe."""

    duration_sec: float
    sample_rate: int
    channels: int
    codec: str


PYRAMID_FACTORS: tuple[int, ...] = (16, 64, 256, 1024, 4096)


@dataclass
class PeakLevel:
    """One downsampled mipmap level of waveform min/max/rms peaks."""

    stride: int  # Number of PCM samples per bin
    p_min: np.ndarray
    p_max: np.ndarray
    p_rms: np.ndarray


@dataclass
class DecodedAudio:
    """Decoded mono PCM waveform + multi-resolution mipmap peak pyramid."""

    probe: AudioProbeResult
    pcm_mono: np.ndarray
    pcm_sample_rate: int
    peaks_min: np.ndarray
    peaks_max: np.ndarray
    peaks_rms: np.ndarray
    peak_pyramid: list[PeakLevel]


def check_ffmpeg_available() -> tuple[bool, str]:
    """Check whether ffmpeg and ffprobe are available in bundled bin/ or system PATH."""
    ffmpeg_path = find_binary("ffmpeg")
    ffprobe_path = find_binary("ffprobe")
    if not ffmpeg_path:
        return False, "ffmpeg not found in bundled bin/ or on PATH. Please install ffmpeg."
    if not ffprobe_path:
        return False, "ffprobe not found in bundled bin/ or on PATH. Please install ffmpeg."
    return True, ffmpeg_path


def probe_audio(filepath: str) -> AudioProbeResult:
    """Extract duration, sample rate, channels, and codec via ffprobe."""
    cmd = [
        get_ffprobe_executable(),
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,duration:format=duration",
        "-of",
        "json",
        filepath,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, **subprocess_kwargs())
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for '{filepath}': {proc.stderr.strip() or 'unknown error'}"
        )

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    stream = streams[0] if streams else {}

    duration = 0.0
    for candidate in (fmt.get("duration"), stream.get("duration")):
        if candidate is not None:
            try:
                val = float(candidate)
                if val > 0:
                    duration = val
                    break
            except (TypeError, ValueError):
                pass

    try:
        sample_rate = int(stream.get("sample_rate") or 44100)
    except (TypeError, ValueError):
        sample_rate = 44100

    try:
        channels = int(stream.get("channels") or 2)
    except (TypeError, ValueError):
        channels = 2

    codec = str(stream.get("codec_name") or "unknown")
    return AudioProbeResult(
        duration_sec=duration,
        sample_rate=sample_rate,
        channels=channels,
        codec=codec,
    )


def decode_audio_for_analysis(
    filepath: str,
    target_sr: int = ANALYSIS_SAMPLE_RATE,
    num_bins: int = DEFAULT_PEAK_BINS,
) -> DecodedAudio:
    """Decode any ffmpeg-supported audio file into mono float32 PCM and peak arrays."""
    probe = probe_audio(filepath)

    cmd = [
        get_ffmpeg_executable(),
        "-v",
        "error",
        "-i",
        filepath,
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, **subprocess_kwargs())
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg decode failed for '{filepath}': {err}")

    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    if pcm.size == 0:
        raise RuntimeError(f"No audio samples could be decoded from '{filepath}'.")

    # Copy so numpy owns a contiguous writable array and clamp extreme float spikes
    pcm = np.clip(pcm.copy(), -1.0, 1.0)

    decoded_duration = pcm.size / float(target_sr)
    if probe.duration_sec <= 0.0 or abs(probe.duration_sec - decoded_duration) > 1.0:
        probe.duration_sec = decoded_duration

    peaks_min, peaks_max, peaks_rms = compute_waveform_peaks(pcm, num_bins)
    pyramid = build_peak_pyramid(pcm)
    return DecodedAudio(
        probe=probe,
        pcm_mono=pcm,
        pcm_sample_rate=target_sr,
        peaks_min=peaks_min,
        peaks_max=peaks_max,
        peaks_rms=peaks_rms,
        peak_pyramid=pyramid,
    )


def build_peak_pyramid(pcm: np.ndarray) -> list[PeakLevel]:
    """Build hierarchical 4x-stepped min/max/rms mipmap levels for instant zoom & scroll."""
    levels: list[PeakLevel] = []
    if pcm is None or pcm.size < 32:
        return levels

    # First level: stride 16 directly from raw PCM
    cur_stride = PYRAMID_FACTORS[0]
    usable = (pcm.size // cur_stride) * cur_stride
    if usable < cur_stride:
        return levels

    blk = pcm[:usable].reshape(-1, cur_stride)
    p_min = blk.min(axis=1).astype(np.float32)
    p_max = blk.max(axis=1).astype(np.float32)
    p_rms = np.sqrt(np.mean(blk * blk, axis=1)).astype(np.float32)
    levels.append(PeakLevel(stride=cur_stride, p_min=p_min, p_max=p_max, p_rms=p_rms))

    # Higher levels reduce 4x at a time from the previous level (tiny & super fast!)
    for factor in PYRAMID_FACTORS[1:]:
        ratio = factor // cur_stride
        n = p_min.size
        usable_l = (n // ratio) * ratio
        if usable_l < ratio:
            break
        p_min = p_min[:usable_l].reshape(-1, ratio).min(axis=1)
        p_max = p_max[:usable_l].reshape(-1, ratio).max(axis=1)
        rms_blk = p_rms[:usable_l].reshape(-1, ratio)
        p_rms = np.sqrt(np.mean(rms_blk * rms_blk, axis=1)).astype(np.float32)
        cur_stride = factor
        levels.append(PeakLevel(stride=cur_stride, p_min=p_min, p_max=p_max, p_rms=p_rms))

    return levels


def _reduce_bins_exact(
    arr_min: np.ndarray,
    arr_max: np.ndarray,
    arr_rms: np.ndarray,
    bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exactly partition [0, n) into `bins` columns with zero truncation or drift."""
    n = arr_min.size
    if n == 0 or bins <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty

    if n <= bins:
        idx = np.clip(np.floor(np.linspace(0, n - 1e-6, bins)).astype(np.int64), 0, n - 1)
        return arr_min[idx].astype(np.float32), arr_max[idx].astype(np.float32), arr_rms[idx].astype(np.float32)

    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    starts = edges[:-1]
    r_min = np.minimum.reduceat(arr_min, starts).astype(np.float32)
    r_max = np.maximum.reduceat(arr_max, starts).astype(np.float32)

    # Exact RMS across each variable-width bin via prefix sum
    sq = arr_rms.astype(np.float64) * arr_rms.astype(np.float64)
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    counts = np.maximum(1, edges[1:] - starts)
    r_rms = np.sqrt((csum[edges[1:]] - csum[starts]) / counts).astype(np.float32)
    return r_min, r_max, r_rms


def compute_waveform_peaks(
    pcm: np.ndarray, num_bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Downsample PCM samples into (min, max, rms) peak buckets with exact full-span alignment."""
    n = pcm.size
    if n == 0 or num_bins <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty
    return _reduce_bins_exact(pcm, pcm, np.abs(pcm), min(num_bins, n))


def compute_slice_peaks(
    pcm: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    pixel_width: int,
    peak_pyramid: Optional[list[PeakLevel]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact pixel-aligned waveform peaks in O(pixel_width) time using mipmap pyramid."""
    if pcm is None or pcm.size == 0 or pixel_width <= 0 or end_sec <= start_sec:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty

    start_idx = max(0, min(pcm.size - 1, int(round(start_sec * sample_rate))))
    end_idx = max(start_idx + 1, min(pcm.size, int(round(end_sec * sample_rate))))
    span_samples = end_idx - start_idx
    samples_per_col = span_samples / float(pixel_width)

    # Pick the coarsest mipmap level with >= 2 bins per rendered column for sub-pixel alignment
    if peak_pyramid:
        chosen: Optional[PeakLevel] = None
        for lvl in peak_pyramid:
            if lvl.stride <= samples_per_col * 0.5:
                chosen = lvl
            else:
                break
        if chosen is not None and chosen.p_min.size > 0:
            s_bin = max(0, min(chosen.p_min.size - 1, int(round(start_idx / chosen.stride))))
            e_bin = max(s_bin + 1, min(chosen.p_min.size, int(round(end_idx / chosen.stride))))
            seg_min = chosen.p_min[s_bin:e_bin]
            seg_max = chosen.p_max[s_bin:e_bin]
            seg_rms = chosen.p_rms[s_bin:e_bin]
            return _reduce_bins_exact(seg_min, seg_max, seg_rms, pixel_width)

    segment = pcm[start_idx:end_idx]
    return _reduce_bins_exact(segment, segment, np.abs(segment), pixel_width)


_FFT_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, list[tuple[int, int]]]] = {}


def _get_fft_plan(sample_rate: int, num_bars: int, fft_size: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    key = (sample_rate, num_bars, fft_size)
    cached = _FFT_CACHE.get(key)
    if cached is not None:
        return cached

    hann = np.hanning(fft_size).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
    min_freq = 35.0
    max_freq = min(10000.0, sample_rate * 0.46)
    edges = np.geomspace(min_freq, max_freq, num_bars + 1)

    slices: list[tuple[int, int]] = []
    max_bin = freqs.size - 1
    for i in range(num_bars):
        lo_idx = int(np.searchsorted(freqs, edges[i], side="left"))
        hi_idx = int(np.searchsorted(freqs, edges[i + 1], side="left"))
        lo_idx = max(0, min(max_bin, lo_idx))
        hi_idx = max(lo_idx + 1, min(freqs.size, hi_idx))
        slices.append((lo_idx, hi_idx))

    plan = (hann, slices)
    _FFT_CACHE[key] = plan
    return plan


def compute_spectrum_bars(
    pcm: Optional[np.ndarray],
    sample_rate: int,
    position_sec: float,
    num_bars: int = 48,
    fft_size: int = 2048,
) -> np.ndarray:
    """Compute logarithmically spaced frequency magnitudes (0.0..1.0) around position_sec."""
    if pcm is None or pcm.size < 64:
        return np.zeros(num_bars, dtype=np.float32)

    center = int(position_sec * sample_rate)
    half = fft_size // 2
    start = center - half
    end = start + fft_size

    window_data = np.zeros(fft_size, dtype=np.float32)
    src_start = max(0, start)
    src_end = min(pcm.size, end)
    if src_end <= src_start:
        return np.zeros(num_bars, dtype=np.float32)

    dst_start = src_start - start
    dst_end = dst_start + (src_end - src_start)
    window_data[dst_start:dst_end] = pcm[src_start:src_end]

    hann, slices = _get_fft_plan(sample_rate, num_bars, fft_size)
    spectrum = np.abs(np.fft.rfft(window_data * hann)) * (4.0 / fft_size)

    mags = np.empty(num_bars, dtype=np.float32)
    for i, (lo_idx, hi_idx) in enumerate(slices):
        mags[i] = float(spectrum[lo_idx:hi_idx].max())

    db = 20.0 * np.log10(np.maximum(mags, 1e-6))
    return np.clip((db + 54.0) / 50.0, 0.0, 1.0).astype(np.float32)


def find_nearest_zero_crossing(
    pcm: Optional[np.ndarray],
    sample_rate: int,
    time_sec: float,
    window_ms: float = 25.0,
) -> float:
    """Snap a timestamp to the closest zero-crossing within +/- window_ms to prevent loop clicks."""
    if pcm is None or pcm.size < 4:
        return time_sec

    center = int(round(time_sec * sample_rate))
    radius = max(1, int(round((window_ms / 1000.0) * sample_rate)))
    lo = max(1, center - radius)
    hi = min(pcm.size - 1, center + radius)
    if hi <= lo:
        return time_sec

    seg = pcm[lo - 1 : hi + 1]
    crossings = np.where((seg[:-1] <= 0.0) & (seg[1:] > 0.0) | (seg[:-1] >= 0.0) & (seg[1:] < 0.0))[0]
    if crossings.size == 0:
        # Fallback: minimum absolute amplitude
        local_idx = int(np.argmin(np.abs(pcm[lo:hi])))
        return (lo + local_idx) / float(sample_rate)

    global_indices = crossings + (lo - 1)
    best_idx = int(global_indices[np.argmin(np.abs(global_indices - center))])
    return best_idx / float(sample_rate)
