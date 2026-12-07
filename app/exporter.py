"""BeardLib mod_overrides exporter (main.xml, loc/en.txt, and FFmpeg OGG Vorbis conversion)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
from xml.sax.saxutils import quoteattr

from .audio_editor import build_overlay_mix_args
from .runtime import get_ffmpeg_executable, subprocess_kwargs
from .models import (
    HEIST_PHASES,
    MusicPhase,
    OverlayClip,
    PHASE_INFO,
    PhaseRegion,
    ProjectState,
    RegionRole,
    sanitize_folder_name,
    slugify_track_id,
)

_LOUDNORM_JSON_RE = re.compile(r'\{\s*"input_i"[\s\S]*?\}')
_MAX_VOL_RE = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")


@dataclass
class PlannedAudioClip:
    """One OGG clip to slice/transcode with ffmpeg."""

    region: PhaseRegion
    source_path: str
    output_filename: str  # Relative inside sounds/, e.g. "assault.ogg"
    label: str


@dataclass
class ExportPlan:
    """Complete pre-flight plan and generated XML/loc previews before writing files."""

    mod_folder_name: str
    mod_dir: Path
    track_id: str
    menu_track_id: Optional[str]
    clips: list[PlannedAudioClip] = field(default_factory=list)
    main_xml: str = ""
    loc_json: str = ""
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class ExportResult:
    """Result returned after exporting a BeardLib mod."""

    mod_dir: Path
    clips_exported: int
    main_xml: str
    loc_json: str
    warnings: list[str] = field(default_factory=list)


def build_export_plan(project: ProjectState, default_output_dir: str | Path) -> ExportPlan:
    """Validate project configuration and construct the full BeardLib export plan."""
    mod_name = project.mod_name.strip() or "Custom BeardLib Music"
    folder_name = sanitize_folder_name(mod_name)
    out_root = Path(project.output_dir.strip() or default_output_dir)
    mod_dir = out_root / folder_name
    track_id = slugify_track_id(project.track_id or mod_name)

    plan = ExportPlan(
        mod_folder_name=folder_name,
        mod_dir=mod_dir,
        track_id=track_id,
        menu_track_id=None,
    )

    if not project.regions:
        plan.errors.append(
            "No music phases have been configured yet. Add at least one phase region on a waveform."
        )
        return plan

    # Validate individual regions and referenced files
    for region in project.regions:
        audio = project.get_audio(region.audio_id)
        if audio is None:
            plan.errors.append(f"Region '{region.id}' references a missing audio file.")
            continue
        if not os.path.isfile(audio.path):
            plan.errors.append(f"Audio file not found on disk: {audio.path}")
        if region.duration < 0.05:
            info = PHASE_INFO[region.phase]
            plan.errors.append(
                f"{info.label} ({region.role.value}) is shorter than 0.05s."
            )

    # Group heist phases & menu phase
    heist_xml_lines: list[str] = []
    assigned_heist_phases: list[MusicPhase] = []

    for phase in HEIST_PHASES:
        loops = project.regions_for_phase(phase, RegionRole.LOOP)
        intros = project.regions_for_phase(phase, RegionRole.INTRO)
        info = PHASE_INFO[phase]

        if not loops and not intros:
            continue

        if not loops and intros:
            plan.errors.append(
                f"{info.label} has an Intro (start_source) assigned, but no Main Loop (source). "
                f"BeardLib requires a Loop source for each event."
            )
            continue

        assigned_heist_phases.append(phase)
        event_name = info.beardlib_event

        if len(loops) == 1:
            loop_region = loops[0]
            loop_audio = project.get_audio(loop_region.audio_id)
            loop_file = f"{event_name}.ogg"
            if loop_audio:
                plan.clips.append(
                    PlannedAudioClip(
                        region=loop_region,
                        source_path=loop_audio.path,
                        output_filename=loop_file,
                        label=f"{info.label} (Loop)",
                    )
                )

            attrs = [f"name={quoteattr(event_name)}"]
            if intros:
                intro_region = intros[0]
                intro_audio = project.get_audio(intro_region.audio_id)
                intro_file = f"{event_name}_intro.ogg"
                if intro_audio:
                    plan.clips.append(
                        PlannedAudioClip(
                            region=intro_region,
                            source_path=intro_audio.path,
                            output_filename=intro_file,
                            label=f"{info.label} (Intro)",
                        )
                    )
                attrs.append(f"start_source={quoteattr(intro_file)}")
                if len(intros) > 1:
                    plan.warnings.append(
                        f"{info.label} has {len(intros)} intros but only 1 loop; only the first intro will be used."
                    )

            attrs.append(f"source={quoteattr(loop_file)}")
            heist_xml_lines.append(f"\t\t<event {' '.join(attrs)}/>")
        else:
            # Multiple loop variants -> BeardLib <event><track .../></event>
            heist_xml_lines.append(
                f'\t\t<event name={quoteattr(event_name)} play_order="random" allow_switch="true">'
            )
            for idx, loop_region in enumerate(loops, start=1):
                loop_audio = project.get_audio(loop_region.audio_id)
                loop_file = f"{event_name}_{idx}.ogg"
                if loop_audio:
                    plan.clips.append(
                        PlannedAudioClip(
                            region=loop_region,
                            source_path=loop_audio.path,
                            output_filename=loop_file,
                            label=f"{info.label} Loop #{idx}",
                        )
                    )

                t_attrs = [f"source={quoteattr(loop_file)}"]
                paired_intro: Optional[PhaseRegion] = None
                if idx - 1 < len(intros):
                    paired_intro = intros[idx - 1]
                elif len(intros) == 1:
                    paired_intro = intros[0]

                if paired_intro is not None:
                    intro_audio = project.get_audio(paired_intro.audio_id)
                    if len(intros) == 1:
                        intro_file = f"{event_name}_intro.ogg"
                        if not any(c.output_filename == intro_file for c in plan.clips):
                            if intro_audio:
                                plan.clips.append(
                                    PlannedAudioClip(
                                        region=paired_intro,
                                        source_path=intro_audio.path,
                                        output_filename=intro_file,
                                        label=f"{info.label} (Shared Intro)",
                                    )
                                )
                    else:
                        intro_file = f"{event_name}_{idx}_intro.ogg"
                        if intro_audio:
                            plan.clips.append(
                                PlannedAudioClip(
                                    region=paired_intro,
                                    source_path=intro_audio.path,
                                    output_filename=intro_file,
                                    label=f"{info.label} Intro #{idx}",
                                )
                            )
                    t_attrs.append(f"start_source={quoteattr(intro_file)}")

                if loop_region.weight != 1:
                    t_attrs.append(f"weight={quoteattr(str(max(1, loop_region.weight)))}")

                heist_xml_lines.append(f"\t\t\t<track {' '.join(t_attrs)}/>")
            heist_xml_lines.append("\t\t</event>")

    if assigned_heist_phases:
        missing = [PHASE_INFO[p].short_label for p in HEIST_PHASES if p not in assigned_heist_phases]
        if missing:
            plan.warnings.append(
                f"Heist track is missing optional phases: {', '.join(missing)}. "
                f"In-game those phases will stay silent or continue playing."
            )

    # Handle MenuMusic (optional)
    menu_loops = project.regions_for_phase(MusicPhase.MENU, RegionRole.LOOP)
    menu_intros = project.regions_for_phase(MusicPhase.MENU, RegionRole.INTRO)
    menu_xml_line: Optional[str] = None

    if menu_intros and not menu_loops:
        plan.errors.append(
            "Menu Music has an Intro assigned, but no Main Loop (source)."
        )
    elif menu_loops:
        menu_loop = menu_loops[0]
        menu_audio = project.get_audio(menu_loop.audio_id)
        menu_file = "menu.ogg"
        if menu_audio:
            plan.clips.append(
                PlannedAudioClip(
                    region=menu_loop,
                    source_path=menu_audio.path,
                    output_filename=menu_file,
                    label="Menu Music (Loop)",
                )
            )
        if len(menu_loops) > 1:
            plan.warnings.append(
                "MenuMusic only supports one main loop; only the first Menu loop will be exported."
            )

        menu_id = f"{track_id}_menu" if assigned_heist_phases else track_id
        plan.menu_track_id = menu_id
        m_attrs = [f"id={quoteattr(menu_id)}"]

        if menu_intros:
            m_intro = menu_intros[0]
            m_intro_audio = project.get_audio(m_intro.audio_id)
            m_intro_file = "menu_intro.ogg"
            if m_intro_audio:
                plan.clips.append(
                    PlannedAudioClip(
                        region=m_intro,
                        source_path=m_intro_audio.path,
                        output_filename=m_intro_file,
                        label="Menu Music (Intro)",
                    )
                )
            m_attrs.append(f"start_source={quoteattr(f'sounds/{m_intro_file}')}")

        m_attrs.append(f"source={quoteattr(f'sounds/{menu_file}')}")
        m_attrs.append('volume="1"')
        menu_xml_line = f"\t<MenuMusic {' '.join(m_attrs)}/>"

    if not assigned_heist_phases and not menu_xml_line and not plan.errors:
        plan.errors.append("No exportable Heist or Menu music phases found.")

    # Assemble main.xml (explicit volume="1"; actual gain/LUFS normalization is baked cleanly into .ogg)
    xml_parts: list[str] = [
        f"<table name={quoteattr(mod_name)}>",
        '\t<Localization directory="loc" default="en.txt"/>',
    ]

    if assigned_heist_phases:
        hm_attrs = [
            f"id={quoteattr(track_id)}",
            'directory="sounds"',
            'volume="1"',
        ]
        xml_parts.append(f"\t<HeistMusic {' '.join(hm_attrs)}>")
        xml_parts.extend(heist_xml_lines)
        xml_parts.append("\t</HeistMusic>")

    if menu_xml_line:
        xml_parts.append(menu_xml_line)

    xml_parts.append("</table>")
    plan.main_xml = "\n".join(xml_parts) + "\n"

    # Assemble loc/en.txt (BeardLib localization JSON)
    loc_entries: dict[str, str] = {}
    if assigned_heist_phases:
        loc_entries[f"menu_jukebox_{track_id}"] = mod_name
        loc_entries[f"menu_jukebox_screen_{track_id}"] = mod_name
    if plan.menu_track_id:
        menu_display = f"{mod_name} (Menu)" if assigned_heist_phases else mod_name
        loc_entries[f"menu_jukebox_screen_{plan.menu_track_id}"] = menu_display
        loc_entries[f"menu_jukebox_{plan.menu_track_id}"] = menu_display

    plan.loc_json = json.dumps(loc_entries, indent=4, ensure_ascii=False) + "\n"
    return plan


def _build_fade_only_filters(region: PhaseRegion) -> list[str]:
    """Return optional afade filters assuming stream PTS already starts at 0.0."""
    duration = region.duration
    filters: list[str] = []

    fade_in_sec = max(0.0, region.fade_in_ms / 1000.0)
    fade_out_sec = max(0.0, region.fade_out_ms / 1000.0)

    if fade_in_sec + fade_out_sec > duration and duration > 0:
        scale = duration / (fade_in_sec + fade_out_sec)
        fade_in_sec *= scale
        fade_out_sec *= scale

    curve = region.fade_curve if region.fade_curve in ("qsin", "hsin", "tri", "exp", "log") else "qsin"
    if fade_in_sec > 0.001:
        filters.append(f"afade=t=in:st=0:d={fade_in_sec:.4f}:curve={curve}")
    if fade_out_sec > 0.001:
        start_out = max(0.0, duration - fade_out_sec)
        filters.append(f"afade=t=out:st={start_out:.4f}:d={fade_out_sec:.4f}:curve={curve}")

    return filters


def _build_trim_and_fade_filters(region: PhaseRegion) -> list[str]:
    """Build sample-accurate atrim + asetpts (resets PTS to 0.0!) + optional fades.

    CRITICAL: Trimming inside the filtergraph with asetpts=PTS-STARTPTS guarantees
    that afade timestamps (st=0, st=duration-fade_out) always align to the trimmed
    clip rather than the original file's timestamps.
    """
    return [
        "apad",
        f"atrim=start={region.start_sec:.6f}:end={region.end_sec:.6f}",
        "asetpts=PTS-STARTPTS",
        *_build_fade_only_filters(region),
    ]


def _measure_clip_lufs(
    source_path: str,
    trim_filters: list[str],
    overlays: Optional[list[OverlayClip]] = None,
    clip_window: Optional[tuple[float, float]] = None,
) -> Optional[float]:
    """Measure integrated LUFS of the trimmed (and optionally overlaid) clip."""
    if overlays and clip_window is not None:
        inputs, fc, out_label = build_overlay_mix_args(
            base_path=source_path,
            overlays=overlays,
            clip_window=clip_window,
            post_filters=trim_filters + ["loudnorm=I=-11:TP=-1.0:LRA=7:print_format=json"],
        )
        cmd = [
            get_ffmpeg_executable(),
            "-v",
            "info",
            *inputs,
            "-vn",
            "-sn",
            "-dn",
            "-filter_complex",
            fc,
            "-map",
            f"[{out_label}]",
            "-f",
            "null",
            "-",
        ]
    else:
        af = ",".join(trim_filters + ["loudnorm=I=-11:TP=-1.0:LRA=7:print_format=json"])
        cmd = [
            get_ffmpeg_executable(),
            "-v",
            "info",
            "-i",
            source_path,
            "-vn",
            "-sn",
            "-dn",
            "-af",
            af,
            "-f",
            "null",
            "-",
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, **subprocess_kwargs())
    if proc.returncode != 0:
        return None
    match = _LOUDNORM_JSON_RE.search(proc.stderr or "")
    if not match:
        return None
    try:
        stats = json.loads(match.group(0))
        val = float(stats.get("input_i", "-inf"))
        if math.isfinite(val) and val > -70.0:
            return val
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    return None


def _probe_max_volume_db(audio_path: Path) -> Optional[float]:
    """Return peak volume in dB of an exported audio file for silence verification."""
    proc = subprocess.run(
        [
            get_ffmpeg_executable(),
            "-v",
            "info",
            "-i",
            str(audio_path),
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
        **subprocess_kwargs(),
    )
    match = _MAX_VOL_RE.search(proc.stderr or "")
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _resolve_mastering_profile(
    preset: str, phase: MusicPhase
) -> tuple[Optional[float], bool, float, float]:
    """Return (target_lufs, use_bus_compressor, limiter_comp_db, max_boost_db) for a preset + phase."""
    if preset == "pd2_punchy":
        if phase == MusicPhase.SETUP:
            # Keep Stealth ~9-10 dB below Loud so combat hits harder and guards/pagers stay audible
            return (-16.5, False, 0.0, 10.0)
        return (-6.5, True, 0.8, 22.0)
    if preset == "pd2_loud":
        return (-7.5, True, 0.6, 20.0)
    if preset == "balanced":
        return (-10.0, False, 0.4, 18.0)
    if preset == "gentle":
        return (-14.0, False, 0.0, 14.0)
    return (None, False, 0.0, 0.0)


def export_beardlib_mod(
    project: ProjectState,
    default_output_dir: str | Path,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> ExportResult:
    """Render all planned OGG clips via ffmpeg and write the ready-to-use BeardLib mod folder."""
    plan = build_export_plan(project, default_output_dir)
    if plan.errors:
        raise ValueError("\n".join(plan.errors))

    sounds_dir = plan.mod_dir / "sounds"
    loc_dir = plan.mod_dir / "loc"
    sounds_dir.mkdir(parents=True, exist_ok=True)
    loc_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale .ogg files from previous exports of the same mod folder
    planned_filenames = {clip.output_filename for clip in plan.clips}
    for existing in sounds_dir.glob("*.ogg"):
        if existing.name not in planned_filenames:
            try:
                existing.unlink()
            except OSError:
                pass

    total_steps = len(plan.clips) + 1
    ogg_q = max(1, min(10, int(project.ogg_quality)))
    warnings = list(plan.warnings)

    for idx, clip in enumerate(plan.clips, start=1):
        if progress_callback:
            progress_callback(
                idx - 1,
                total_steps,
                f"Mastering & encoding {clip.output_filename} ({clip.label})...",
            )

        out_path = sounds_dir / clip.output_filename
        host_overlays = [
            ov
            for ov in project.overlays_for_audio(clip.region.audio_id)
            if not ov.muted
            and ov.volume > 0.001
            and os.path.isfile(ov.source_path)
            and ov.offset_sec < clip.region.end_sec
            and ov.end_sec > clip.region.start_sec
        ]
        use_overlays = bool(host_overlays)
        clip_window = (clip.region.start_sec, clip.region.end_sec)

        post_filters = _build_fade_only_filters(clip.region) if use_overlays else _build_trim_and_fade_filters(clip.region)

        target_lufs, use_compressor, limiter_comp_db, max_boost_db = _resolve_mastering_profile(
            project.normalize_preset, clip.region.phase
        )

        # Gentle mastering bus compressor on loud presets so dynamic tracks punch through gunfire
        if use_compressor:
            post_filters.append("acompressor=threshold=-16dB:ratio=2.5:attack=10:release=120:makeup=2dB")

        gain_db = 0.0
        use_limiter = use_overlays

        if target_lufs is not None:
            measured_lufs = _measure_clip_lufs(
                clip.source_path,
                post_filters,
                overlays=host_overlays if use_overlays else None,
                clip_window=clip_window if use_overlays else None,
            )
            if measured_lufs is not None:
                norm_db = max(-14.0, min(max_boost_db, target_lufs - measured_lufs + limiter_comp_db))
                gain_db += norm_db
                use_limiter = True

        combined_vol = max(0.01, float(project.global_volume) * float(clip.region.volume))
        if abs(combined_vol - 1.0) > 1e-3:
            gain_db += 20.0 * math.log10(combined_vol)
            if combined_vol > 1.0:
                use_limiter = True

        if abs(gain_db) > 0.05:
            post_filters.append(f"volume={gain_db:.2f}dB")

        if use_limiter or gain_db > 0.05:
            # Transparent true-peak safety limiter so boosted/overlaid tracks never clip in Vorbis/XAudio
            post_filters.append("alimiter=limit=0.96:attack=3:release=40:level=false")

        if use_overlays:
            inputs, fc, out_label = build_overlay_mix_args(
                base_path=clip.source_path,
                overlays=host_overlays,
                clip_window=clip_window,
                post_filters=post_filters,
            )
            cmd = [
                get_ffmpeg_executable(),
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
                "libvorbis",
                "-q:a",
                str(ogg_q),
                "-ar",
                "44100",
                "-ac",
                "2",
                str(out_path),
            ]
        else:
            cmd = [
                get_ffmpeg_executable(),
                "-y",
                "-v",
                "error",
                "-i",
                clip.source_path,
                "-vn",
                "-sn",
                "-dn",
                "-af",
                ",".join(post_filters),
                "-c:a",
                "libvorbis",
                "-q:a",
                str(ogg_q),
                "-ar",
                "44100",
                "-ac",
                "2",
                str(out_path),
            ]

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, **subprocess_kwargs())
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg failed while exporting {clip.output_filename}:\n"
                f"{proc.stderr.strip() or 'unknown error'}"
            )

        # Sanity-check exported clip isn't completely silent
        peak_db = _probe_max_volume_db(out_path)
        if peak_db is not None and peak_db < -55.0:
            warnings.append(
                f"{clip.output_filename} ({clip.label}) exported nearly silent (peak {peak_db:.1f} dB). "
                f"Check that its region covers audible audio."
            )

    if progress_callback:
        progress_callback(len(plan.clips), total_steps, "Writing main.xml and loc/en.txt...")

    (plan.mod_dir / "main.xml").write_text(plan.main_xml, encoding="utf-8")
    (loc_dir / "en.txt").write_text(plan.loc_json, encoding="utf-8")

    if progress_callback:
        progress_callback(total_steps, total_steps, f"Done! Exported to {plan.mod_dir}")

    return ExportResult(
        mod_dir=plan.mod_dir,
        clips_exported=len(plan.clips),
        main_xml=plan.main_xml,
        loc_json=plan.loc_json,
        warnings=warnings,
    )
