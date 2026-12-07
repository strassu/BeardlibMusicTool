# BeardLib Music Tool

A native PyQt6 desktop GUI for building **PAYDAY 2 (Diesel 3.0 / 64-bit) BeardLib** custom heist and menu music mods from `MP3`, `WAV`, `OGG`, `FLAC`, `M4A`, `OPUS`, `AAC`, `WMA`, or `AIFF` files.

Licensed under **GNU GPL-3.0**.

---

## Features

- **Multi-file workflow**: Load one or more local audio tracks or **import directly from a YouTube URL** (`+ YouTube` / `Ctrl+Y`), and assign different music phases across multiple audio files.
- **Interactive Waveform + Live FFT Spectrum Visualizer**:
  - Smooth cached waveform rendering (`Mouse Wheel` zoom, `Shift+Wheel` / `Middle Drag` pan, `↦ Follow` playhead toggle, end-of-track visual slack).
  - Paint colored phase regions directly onto the waveform, drag a phase's top header bar to move it, click the waveform body to seek cleanly, drag top-corner diamond handles to shape **Fade-In / Fade-Out curves** (heard live during playback and synced with the `ms` spinboxes), or snap edges to zero-crossings for click-free loops.
- **Full PAYDAY 2 / BeardLib Phase Support**:
  - **Setup / Stealth** (`setup`), **Control / Fade** (`control`), **Anticipation / Build** (`anticipation`), **Assault** (`assault`), and optional **Menu Music** (`<MenuMusic>`).
  - Supports **Main Loop (`source`)**, optional one-shot **Intro (`start_source`)**, and multiple **randomized `<track>` variants** per phase.
- **Built-in Audio Editing & Layer 2 Overlay Track**:
  - Ripple-delete (`✂ Cut Out`), trim, drag-move audio slices directly on the waveform, copy/cut/paste slices across tracks, split phase regions (`S`), select full track (`Ctrl+A`), and cancel any drag mid-action (`Esc`).
  - **Layer 2 (Overlay)**: Drag editable slices downward or drag tracks from the **Audio Files** sidebar onto Layer 2 to hear them overlaid live (with seamless non-stopping **Mute Clip** / **Mute Layer** toggles) and bake them directly into exported BeardLib `.ogg` clips — all with named Undo/Redo (`Ctrl+Z` / `Ctrl+Shift+Z`) and automatic edit-cache deduplication & cleanup.
- **In-App Preview & Interactive Heist Simulator**:
  - Loop any individual region or audio selection (`L` or double-click header).
  - Preview a phase's `Intro → Loop` seam seamlessly.
  - **⚡ Heist Sim** loops each phase naturally and lets you trigger `Setup → Control → Anticipation → Assault` transitions on demand.
- **One-Click BeardLib Export (Loudness-Mastered)**:
  - Sample-accurate FFmpeg slicing (`atrim` + `asetpts`), phase-aware PAYDAY 2 loudness mastering (`PD2 Punchy`: Loud `-6.5 LUFS` with gentle bus compression + limiter / Stealth `-16.5 LUFS`), cover-art stripping, silence sanity check, and 44.1 kHz stereo Ogg Vorbis (`.ogg`) encoding.
  - Save/reopen editable `.json` projects in `jsons/`.
  - Generates `main.xml`, `loc/en.txt`, and `sounds/*.ogg` inside `output/<Mod Name>/` ready to drop into `PAYDAY 2/assets/mod_overrides/`.

---

## Download & Run (Prebuilt Releases)

Download the latest release from the **GitHub Releases** page:

### Windows (`.zip` — Portable, FFmpeg Included)
1. Download `BeardLibMusicTool-vX.Y.Z-windows-x64.zip` and extract it anywhere.
2. Run **`BeardLibMusicTool.exe`** (`ffmpeg.exe` and `ffprobe.exe` are bundled in `bin/`).

### Linux (`.tar.gz` — Portable)
1. Ensure `ffmpeg` is installed on your system (e.g. `sudo pacman -S ffmpeg` or `sudo apt install ffmpeg`).
2. Extract and run:
   ```bash
   tar -xzf BeardLibMusicTool-vX.Y.Z-linux-x86_64.tar.gz
   cd BeardLibMusicTool-vX.Y.Z-linux-x86_64
   ./BeardLibMusicTool
   ```

> **Note:** Both portable builds store `downloads/`, `jsons/`, `output/`, `edits/`, and `bin/` right beside the executable.

---

## Running from Source

### Requirements
- Python **3.10+**
- `ffmpeg` and `ffprobe` on `PATH` (with `libvorbis`)
- Python packages from `requirements.txt` (`PyQt6`, `numpy`)

```bash
pip install -r requirements.txt
./run.sh
# or
python3 main.py
```

---

## Building Standalone Releases Locally

```bash
pip install -r packaging/requirements-build.txt
python3 packaging/build_release.py
```

Intermediate files are written to `build/` and the finished `.tar.gz` (Linux) or `.zip` (Windows) archive is written to `dist/` (both gitignored). Pushing a git tag like `v1.0.0` also automatically builds both Linux and Windows releases via `.github/workflows/release.yml`.

---

## Installing Exported Mods in PAYDAY 2 (Diesel 3.0 / 64-bit)

1. Install **64-bit SuperBLT** and **BeardLib v5.1.0+** (**v5.1.3+** recommended).
2. Click **Export BeardLib Mod** (outputs to `output/<Mod Name>/` by default).
3. Copy the generated `<Mod Name>` folder into:
   `PAYDAY 2/assets/mod_overrides/`
4. Launch PAYDAY 2 and pick your track in **Sound Options → Jukebox / Heist Music**.

---

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE) for details.
