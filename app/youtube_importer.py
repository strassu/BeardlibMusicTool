"""YouTube (and yt-dlp supported URL) audio downloader backend."""

from __future__ import annotations

import os
import re
import shutil
import ssl
import stat
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from .runtime import find_binary, is_frozen, subprocess_kwargs


YTDLP_RELEASE_URL_WINDOWS = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe"
YTDLP_RELEASE_URL_LINUX_BIN = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux"
YTDLP_RELEASE_URL_ZIPAPP = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp"

DOWNLOAD_FORMATS: tuple[tuple[str, str], ...] = (
    ("flac", "FLAC (Lossless — Best for editing & re-export)"),
    ("wav", "WAV (Uncompressed PCM)"),
    ("ogg", "OGG Vorbis (Compact)"),
    ("mp3", "MP3 (Universal)"),
)

_PROGRESS_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")
_FINAL_PATH_PREFIX = "FINAL_PATH:"


@dataclass
class YtDlpBackend:
    """Resolved yt-dlp execution method."""

    command_prefix: list[str]
    source: str  # "system", "local", or "python-module"
    display_path: str


def _ytdlp_download_url() -> str:
    if sys.platform == "win32":
        return YTDLP_RELEASE_URL_WINDOWS
    if is_frozen():
        return YTDLP_RELEASE_URL_LINUX_BIN
    return YTDLP_RELEASE_URL_ZIPAPP


def _is_native_executable(path: Path) -> bool:
    """Return True if path is a native PE (.exe) or ELF/Mach-O binary rather than a Python zipapp."""
    if sys.platform == "win32" or path.suffix.lower() == ".exe":
        return True
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
        return magic.startswith(b"\x7fELF") or magic.startswith(b"MZ") or magic in (
            b"\xcf\xfa\xed\xfe",
            b"\xfe\xed\xfa\xcf",
            b"\xca\xfe\xba\xbe",
        )
    except OSError:
        return False


def get_local_ytdlp_path(tool_root: Path) -> Path:
    """Return path where the optional local standalone yt-dlp binary is stored."""
    fname = "yt-dlp.exe" if sys.platform == "win32" else "yt-dlp"
    return tool_root / "bin" / fname


def find_ytdlp(tool_root: Path) -> Optional[YtDlpBackend]:
    """Locate yt-dlp from system PATH, local tool bin/, or Python yt_dlp module."""
    sys_bin = shutil.which("yt-dlp")
    if sys_bin:
        return YtDlpBackend(
            command_prefix=[sys_bin],
            source="system",
            display_path=sys_bin,
        )

    local_bin = get_local_ytdlp_path(tool_root)
    if local_bin.is_file() and local_bin.stat().st_size > 100_000:
        if _is_native_executable(local_bin):
            return YtDlpBackend(
                command_prefix=[str(local_bin)],
                source="local",
                display_path=str(local_bin),
            )
        if not is_frozen():
            return YtDlpBackend(
                command_prefix=[sys.executable, str(local_bin)],
                source="local",
                display_path=str(local_bin),
            )

    if not is_frozen():
        try:
            __import__("yt_dlp")
            return YtDlpBackend(
                command_prefix=[sys.executable, "-m", "yt_dlp"],
                source="python-module",
                display_path="python3 -m yt_dlp",
            )
        except Exception:  # noqa: BLE001
            pass
    return None


def _build_ssl_context() -> ssl.SSLContext:
    """Build a reliable SSL context across source installs, Windows, and cross-distro Linux PyInstaller bundles."""
    try:
        import certifi  # type: ignore[import-not-found]

        cafile = certifi.where()
        if cafile and os.path.isfile(cafile):
            return ssl.create_default_context(cafile=cafile)
    except Exception:  # noqa: BLE001
        pass

    for candidate in (
        "/etc/ssl/certs/ca-certificates.crt",  # Debian / Ubuntu / Arch Linux
        "/etc/pki/tls/certs/ca-bundle.crt",    # Fedora / RHEL / CentOS
        "/etc/ssl/ca-bundle.pem",              # openSUSE
        "/etc/ssl/cert.pem",                   # Alpine / macOS / BSD
    ):
        if os.path.isfile(candidate):
            return ssl.create_default_context(cafile=candidate)

    return ssl.create_default_context()


def download_local_ytdlp(
    tool_root: Path,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Path:
    """Download the official standalone yt-dlp binary into tool_root/bin/."""
    dest = get_local_ytdlp_path(tool_root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")

    if progress_callback:
        progress_callback(5, "Connecting to GitHub to download yt-dlp...")

    req = urllib.request.Request(
        _ytdlp_download_url(),
        headers={"User-Agent": "BeardlibMusicTool/1.0"},
    )
    ssl_ctx = _build_ssl_context()
    try:
        with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with open(tmp_dest, "wb") as out_f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback and total > 0:
                        pct = min(98, int((downloaded / total) * 100))
                        mb = downloaded / (1024 * 1024)
                        tot_mb = total / (1024 * 1024)
                        progress_callback(pct, f"Downloading yt-dlp... {mb:.1f} / {tot_mb:.1f} MiB")
    except Exception:
        if tmp_dest.exists():
            try:
                tmp_dest.unlink()
            except OSError:
                pass
        raise

    os.replace(tmp_dest, dest)
    if sys.platform != "win32":
        mode = dest.stat().st_mode
        dest.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    if progress_callback:
        progress_callback(100, f"Installed yt-dlp locally to {dest}")
    return dest


def validate_url(url: str) -> str:
    """Validate and normalize a user-supplied HTTP/HTTPS URL."""
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Please enter a YouTube URL.")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL must start with https:// or http:// (e.g. https://youtu.be/...).")
    return cleaned


def is_probably_youtube_url(text: str) -> bool:
    """Check whether clipboard text looks like a YouTube URL."""
    cleaned = text.strip()
    if not cleaned or "\n" in cleaned or len(cleaned) > 300:
        return False
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        return False
    host = parsed.netloc.lower()
    return any(
        domain in host
        for domain in ("youtube.com", "youtu.be", "music.youtube.com")
    )


def download_audio_from_url(
    url: str,
    tool_root: Path,
    downloads_dir: Path,
    audio_format: str = "flac",
    no_playlist: bool = True,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    process_callback: Optional[Callable[[Optional[subprocess.Popen]], None]] = None,
) -> Path:
    """Download and extract audio from a YouTube (or yt-dlp-supported) URL."""
    clean_url = validate_url(url)
    backend = find_ytdlp(tool_root)
    if backend is None:
        raise RuntimeError(
            "yt-dlp is not installed. Click 'Download yt-dlp Locally' or install yt-dlp "
            "via your package manager or https://github.com/yt-dlp/yt-dlp."
        )

    valid_formats = {fmt for fmt, _ in DOWNLOAD_FORMATS}
    fmt = audio_format.lower().strip()
    if fmt not in valid_formats:
        fmt = "flac"

    downloads_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(downloads_dir / "%(title).80s [%(id)s].%(ext)s")

    cmd: list[str] = [
        *backend.command_prefix,
        "--newline",
        "--progress",
        "--no-color",
        "--force-overwrites",
        "--restrict-filenames",
        "-f",
        "bestaudio/best",
        "-x",
        "--audio-format",
        fmt,
        "--audio-quality",
        "0",
        "-o",
        output_template,
        "--print",
        f"after_move:{_FINAL_PATH_PREFIX}%(filepath)s",
    ]

    if no_playlist:
        cmd.append("--no-playlist")

    ffmpeg_path = find_binary("ffmpeg", tool_root)
    if ffmpeg_path:
        cmd.extend(["--ffmpeg-location", str(Path(ffmpeg_path).parent)])

    cmd.extend(["--", clean_url])

    if progress_callback:
        progress_callback(0, "Fetching video info from YouTube...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        **subprocess_kwargs(),
    )
    if process_callback:
        process_callback(proc)

    final_path: Optional[Path] = None
    output_lines: list[str] = []

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if cancel_check and cancel_check():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise RuntimeError("Download cancelled.")

            line = raw_line.strip()
            if not line:
                continue
            output_lines.append(line)

            if line.startswith(_FINAL_PATH_PREFIX):
                candidate = line[len(_FINAL_PATH_PREFIX) :].strip()
                if candidate:
                    final_path = Path(candidate)
                continue

            match = _PROGRESS_RE.search(line)
            if match and progress_callback:
                pct = int(min(92.0, float(match.group(1)) * 0.92))
                progress_callback(pct, line)
            elif "[ExtractAudio]" in line and progress_callback:
                progress_callback(94, f"Converting audio to .{fmt} via FFmpeg...")
            elif "[youtube]" in line and progress_callback:
                progress_callback(5, line)

        ret = proc.wait()
    finally:
        if process_callback:
            process_callback(None)

    if cancel_check and cancel_check():
        raise RuntimeError("Download cancelled.")

    if ret != 0:
        tail = "\n".join(output_lines[-8:]) if output_lines else "Unknown yt-dlp error."
        raise RuntimeError(f"yt-dlp failed (exit code {ret}):\n{tail}")

    if final_path is None or not final_path.is_file():
        # Fallback: check for any parsed Destination line from [ExtractAudio]
        for line in reversed(output_lines):
            if "Destination:" in line:
                dest = line.split("Destination:", 1)[1].strip()
                if os.path.isfile(dest):
                    final_path = Path(dest)
                    break

    if final_path is None or not final_path.is_file():
        raise RuntimeError(
            "Download completed, but the extracted audio file path could not be located."
        )

    if progress_callback:
        progress_callback(100, f"Downloaded: {final_path.name}")
    return final_path
