# BeardLib Music Tool

A desktop GUI for making PAYDAY 2 BeardLib custom heist and menu music mods from local audio files or YouTube links.

![BeardLib Music Tool](docs/preview.png)

## What it does

- Load one or more audio files (`mp3`, `wav`, `ogg`, `flac`, `m4a`, `opus`, `aac`, `wma`, `aiff`) or grab audio directly from a YouTube URL using `yt-dlp`.
- Map PAYDAY 2 heist phases (`Setup`, `Control`, `Anticipation`, `Assault`) and optional `Menu` music directly on the waveform, including intros (`start_source`) and multiple randomized loop tracks per phase.
- Edit audio in-app: cut out sections, trim, copy/paste, drag-move slices, split regions, silence ranges, and drag fade-in/fade-out curves with live preview.
- Layer a second overlay track (`Layer 2`) underneath the main track to mix extra clips or tracks together, preview live, and bake them into exported `.ogg` files.
- Test phase transitions in-app with looping and the Heist Simulator before exporting.
- Export a ready-to-use `mod_overrides` folder (`main.xml`, `loc/en.txt`, and 44.1 kHz stereo `.ogg` files) with optional loudness normalization.
- Save and reopen projects as `.json` files.

## Download

Prebuilt releases are on the **Releases** page.

**Windows**
1. Download `BeardLibMusicTool-vX.Y.Z-windows-x64.zip` and extract it.
2. Run `BeardLibMusicTool.exe` (`ffmpeg.exe` and `ffprobe.exe` are already included in `bin/`).

**Linux**
1. Make sure `ffmpeg` is installed on your system.
2. Extract and run:
   ```bash
   tar -xzf BeardLibMusicTool-vX.Y.Z-linux-x86_64.tar.gz
   cd BeardLibMusicTool-vX.Y.Z-linux-x86_64
   ./BeardLibMusicTool
   ```

Both builds are portable and store `downloads/`, `jsons/`, `output/`, `edits/`, and `bin/` in the same folder as the executable.

## Running from source

Requires Python 3.10+ and `ffmpeg` / `ffprobe` on `PATH`.

```bash
pip install -r requirements.txt
python3 main.py
```

## Building a release locally

```bash
pip install -r packaging/requirements-build.txt
python3 packaging/build_release.py
```

Output goes to `dist/`.

## Installing exported mods

1. Make sure you have **SuperBLT** and **BeardLib** installed.
2. Click **Export BeardLib Mod** (exports to `output/<Mod Name>/` by default).
3. Copy the exported folder into `PAYDAY 2/assets/mod_overrides/`.

## License

GPL-3.0. See [LICENSE](LICENSE).
