#!/usr/bin/env python3
"""Build standalone PyInstaller release archives (.tar.gz on Linux, .zip on Windows).

All intermediate build files go into build/ and final release archives into dist/
(both gitignored) so the project folder stays clean.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

PACKAGING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGING_DIR.parent
SPEC_PATH = PACKAGING_DIR / "beardlib_music_tool.spec"

sys.path.insert(0, str(PROJECT_ROOT))
from app import __version__  # noqa: E402


def _platform_tag() -> str:
    if sys.platform == "win32":
        return "windows-x64"
    arch = platform.machine().lower()
    if arch in ("amd64", "x86_64"):
        arch = "x86_64"
    elif arch in ("aarch64", "arm64"):
        arch = "arm64"
    if sys.platform == "darwin":
        return f"macos-{arch}"
    return f"linux-{arch}"


def _copy_ffmpeg_binaries(ffmpeg_dir: Path, bundle_dir: Path) -> None:
    bin_dir = bundle_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".exe" if sys.platform == "win32" else ""
    copied = []
    for tool in ("ffmpeg", "ffprobe"):
        fname = f"{tool}{suffix}"
        matches = list(ffmpeg_dir.rglob(fname))
        if not matches:
            raise FileNotFoundError(f"Could not find '{fname}' inside {ffmpeg_dir}")
        dst = bin_dir / fname
        shutil.copy2(matches[0], dst)
        if sys.platform != "win32":
            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        copied.append(dst.name)
    print(f"Bundled FFmpeg tools into {bin_dir}: {', '.join(copied)}")


def _create_tar_gz(bundle_dir: Path, archive_path: Path, root_name: str) -> None:
    with tarfile.open(archive_path, "w:gz", compresslevel=6) as tf:
        tf.add(bundle_dir, arcname=root_name)


def _create_zip(bundle_dir: Path, archive_path: Path, root_name: str) -> None:
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if file_path.is_dir():
                continue
            rel = file_path.relative_to(bundle_dir)
            zf.write(file_path, arcname=str(Path(root_name) / rel))


def main() -> int:
    parser = argparse.ArgumentParser(description="Build BeardLib Music Tool release archive.")
    parser.add_argument(
        "--version",
        default=f"v{__version__}",
        help="Release version tag used in archive filename (default: v<app.__version__>).",
    )
    parser.add_argument(
        "--ffmpeg-dir",
        type=Path,
        default=None,
        help="Optional directory containing ffmpeg/ffprobe binaries to bundle into <release>/bin/.",
    )
    parser.add_argument(
        "--skip-pyinstaller",
        action="store_true",
        help="Re-archive existing dist/BeardLibMusicTool without re-running PyInstaller.",
    )
    args = parser.parse_args()

    version_tag = args.version if args.version.startswith("v") else f"v{args.version}"
    dist_dir = PROJECT_ROOT / "dist"
    build_dir = PROJECT_ROOT / "build"
    bundle_dir = dist_dir / "BeardLibMusicTool"

    if not args.skip_pyinstaller:
        cmd = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(dist_dir),
            "--workpath",
            str(build_dir),
            str(SPEC_PATH),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    if not bundle_dir.is_dir():
        raise RuntimeError(f"Expected PyInstaller bundle at {bundle_dir}, but it was not found.")

    # Include README and GPL-3.0 LICENSE at the top level of the portable release folder
    for doc_name in ("README.md", "LICENSE"):
        src_doc = PROJECT_ROOT / doc_name
        if src_doc.is_file():
            shutil.copy2(src_doc, bundle_dir / doc_name)

    if args.ffmpeg_dir is not None:
        _copy_ffmpeg_binaries(args.ffmpeg_dir.resolve(), bundle_dir)

    plat_tag = _platform_tag()
    release_folder_name = f"BeardLibMusicTool-{version_tag}-{plat_tag}"

    if sys.platform == "win32":
        archive_path = dist_dir / f"{release_folder_name}.zip"
        if archive_path.exists():
            archive_path.unlink()
        _create_zip(bundle_dir, archive_path, release_folder_name)
    else:
        archive_path = dist_dir / f"{release_folder_name}.tar.gz"
        if archive_path.exists():
            archive_path.unlink()
        _create_tar_gz(bundle_dir, archive_path, release_folder_name)

    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"Created release archive: {archive_path} ({size_mb:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
