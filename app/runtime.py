"""Cross-platform runtime helpers for source and PyInstaller-frozen builds."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def get_tool_root() -> Path:
    """Return writable portable root directory (next to executable when frozen, repo root in dev)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_path(*parts: str) -> Path:
    """Resolve a bundled read-only asset (works in both dev tree and PyInstaller _internal)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidate = Path(meipass).joinpath(*parts)
            if candidate.exists():
                return candidate
    return get_tool_root().joinpath(*parts)


def subprocess_kwargs() -> dict:
    """Return platform-specific subprocess kwargs (hides console popups on Windows)."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def find_binary(name: str, tool_root: Optional[Path] = None) -> Optional[str]:
    """Find an external binary, checking bundled bin/ folders first before system PATH."""
    root = tool_root if tool_root is not None else get_tool_root()
    exe_names = [f"{name}.exe", name] if sys.platform == "win32" else [name]

    search_dirs: list[Path] = [root / "bin", root]
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            search_dirs.extend([Path(meipass) / "bin", Path(meipass)])

    for directory in search_dirs:
        for fname in exe_names:
            candidate = directory / fname
            if candidate.is_file():
                return str(candidate)

    return shutil.which(name)


def get_ffmpeg_executable(tool_root: Optional[Path] = None) -> str:
    """Return path to bundled or system ffmpeg executable."""
    return find_binary("ffmpeg", tool_root) or "ffmpeg"


def get_ffprobe_executable(tool_root: Optional[Path] = None) -> str:
    """Return path to bundled or system ffprobe executable."""
    return find_binary("ffprobe", tool_root) or "ffprobe"
