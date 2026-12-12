#!/usr/bin/env python3
"""Local FFmpeg broadcast mastering and subtitle/timeline generator for VoiceStudio.

Takes `plan.json` + downloaded segment takes (`takes/s1.wav`, ...) and outputs:
- final_voiceover.wav (48kHz, 16-bit PCM mono, -16 LUFS broadcast mastered)
- final_voiceover.mp3 (192kbps stereo-compatible mono MP3)
- subtitles.srt (exact segment timestamps for video editors)
- timeline.json (exact ms offsets for HyperFrames / Remotion / motion graphics)
"""

from __future__ import annotations

import argparse
import array
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def find_ffmpeg_bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    system = platform.system()
    candidates: list[Path] = []
    if system == "Darwin":
        candidates = [Path("/opt/homebrew/bin") / name, Path("/usr/local/bin") / name]
    elif system == "Windows":
        exe = f"{name}.exe"
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        candidates = [
            local_app / "Microsoft" / "WinGet" / "Links" / exe,
            prog_files / "ffmpeg" / "bin" / exe,
            Path(r"C:\ffmpeg\bin") / exe,
        ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    hint = (
        "winget install Gyan.FFmpeg"
        if system == "Windows"
        else ("brew install ffmpeg" if system == "Darwin" else "sudo apt-get install -y ffmpeg")
    )
    raise SystemExit(f"Missing `{name}`. Install FFmpeg first: {hint}")


FFMPEG = ""
FFPROBE = ""


def run(cmd: list[str]) -> str:
    res = subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return res.stdout.strip()


def probe_duration(path: Path) -> float:
    out = run(
        [
            FFPROBE,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(out)


def count_clipped_runs(path: Path, level: int = 32700, min_run: int = 3) -> int:
    """Count flat tops: runs of >= min_run consecutive samples at or above `level` (16-bit scale).

    A take written to 16-bit after overshooting full scale shows many such runs (e.g. 100+ per
    3 s segment); a clean take shows none. Loudness normalization afterwards cannot repair this.
    """
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-ac", "1", "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    samples = array.array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    runs = cur = 0
    for v in samples:
        if v >= level or v <= -level:
            cur += 1
        else:
            if cur >= min_run:
                runs += 1
            cur = 0
    if cur >= min_run:
        runs += 1
    return runs


def fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def build_atempo_chain(factor: float) -> str:
    """Build valid FFmpeg atempo chain for any positive factor."""
    if abs(factor - 1.0) < 1e-4:
        return ""
    filters: list[str] = []
    remaining = factor
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    filters.append(f"atempo={remaining:.4f}")
    return ",".join(filters)


def default_trim_threshold(plan: dict) -> int:
    """Use gentler -58dB edge trimming for Phonon to preserve soft final consonants."""
    return -58 if plan.get("engine") == "phonon-40m-ar" else -45


def build_segment_filters(no_trim: bool, trim_threshold_db: int, atempo_filter: str) -> list[str]:
    filters: list[str] = []
    if not no_trim:
        thr = f"{trim_threshold_db}dB"
        filters.append(
            f"silenceremove=start_periods=1:start_duration=0.02:start_threshold={thr},"
            "areverse,"
            f"silenceremove=start_periods=1:start_duration=0.02:start_threshold={thr},"
            "areverse"
        )
    if atempo_filter:
        filters.append(atempo_filter)
    # Subtle 10ms fade-in to avoid DC click
    filters.append("afade=t=in:st=0:d=0.010")
    return filters


def build_master_filter(lufs: float, warm: bool = False) -> str:
    parts = ["highpass=f=75"]
    if warm:
        parts.append("equalizer=f=160:t=q:w=1.0:g=1.8")
    parts.append(f"loudnorm=I={lufs}:TP=-1.5:LRA=11")
    return ",".join(parts)


def main() -> None:
    global FFMPEG, FFPROBE
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    FFMPEG = find_ffmpeg_bin("ffmpeg")
    FFPROBE = find_ffmpeg_bin("ffprobe")
    parser = argparse.ArgumentParser(description="Master VoiceStudio takes into broadcast WAV, MP3, SRT, and timeline.json")
    parser.add_argument("--plan", required=True, help="Path to plan.json")
    parser.add_argument("--takes-dir", required=True, help="Directory containing s1.wav, s2.wav, ...")
    parser.add_argument("--out-dir", required=True, help="Output directory for final mastered assets")
    parser.add_argument("--prefix", default="final_voiceover", help="Base filename for .wav and .mp3")
    parser.add_argument("--atempo", type=float, default=None, help="Optional pitch-preserving tempo override (e.g. 0.90)")
    parser.add_argument("--lufs", type=float, default=-16.0, help="Target integrated loudness LUFS (default -16.0)")
    parser.add_argument("--no-trim", action="store_true", help="Skip edge silence trimming")
    parser.add_argument(
        "--trim-threshold-db",
        type=int,
        default=None,
        help="Edge silence trim threshold in dB (default: -58 for Phonon, -45 for Habibi)",
    )
    parser.add_argument(
        "--warm",
        action="store_true",
        help="Add subtle broadcast warmth (+1.8 dB @ 160 Hz) during mastering",
    )
    parser.add_argument("--allow-clipped", action="store_true",
                        help="Master even if a take is hard-clipped (otherwise abort)")
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    takes_dir = Path(args.takes_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clipped = []
    for seg in plan["segments"]:
        src = takes_dir / f"{seg['id']}.wav"
        if src.exists():
            n = count_clipped_runs(src)
            if n >= 3:
                clipped.append(f"{seg['id']} ({n} flat-top runs)")
    if clipped:
        msg = ("Clipped takes (audible distortion): " + ", ".join(clipped) +
               ". Regenerate with the headroom-fixed colab_worker.py, or repair with "
               "ffmpeg adeclip, or pass --allow-clipped.")
        if not args.allow_clipped:
            raise SystemExit(msg)
        print("WARNING: " + msg)

    atempo = args.atempo if args.atempo is not None else float(plan.get("post_atempo", 1.0))
    atempo_filter = build_atempo_chain(atempo)
    trim_threshold_db = (
        args.trim_threshold_db
        if args.trim_threshold_db is not None
        else default_trim_threshold(plan)
    )

    with tempfile.TemporaryDirectory(prefix="voicestudio_master_") as tmp:
        tmp_dir = Path(tmp)
        concat_entries: list[Path] = []
        timeline: list[dict] = []
        cursor_s = 0.0

        for seg in plan["segments"]:
            sid = seg["id"]
            src_wav = takes_dir / f"{sid}.wav"
            if not src_wav.exists():
                raise SystemExit(f"Missing segment audio: {src_wav}")

            proc_wav = tmp_dir / f"{sid}_clean.wav"
            filters = build_segment_filters(
                no_trim=args.no_trim,
                trim_threshold_db=trim_threshold_db,
                atempo_filter=atempo_filter,
            )

            run(
                [
                    FFMPEG,
                    "-y",
                    "-i",
                    str(src_wav),
                    "-af",
                    ",".join(filters),
                    "-ar",
                    "48000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(proc_wav),
                ]
            )

            dur_s = probe_duration(proc_wav)
            # Apply 12ms fade-out at true end
            faded_wav = tmp_dir / f"{sid}_faded.wav"
            fade_start = max(0.0, dur_s - 0.012)
            run(
                [
                    FFMPEG,
                    "-y",
                    "-i",
                    str(proc_wav),
                    "-af",
                    f"afade=t=out:st={fade_start:.4f}:d=0.012",
                    "-ar",
                    "48000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(faded_wav),
                ]
            )

            start_s = cursor_s
            end_s = start_s + dur_s
            concat_entries.append(faded_wav)

            pause_ms = int(seg.get("pause_after_ms", 0))
            pause_s = pause_ms / 1000.0
            timeline.append(
                {
                    "id": sid,
                    "text": seg["text"],
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "duration_s": round(dur_s, 3),
                    "pause_after_s": round(pause_s, 3),
                }
            )
            cursor_s = end_s

            if pause_ms > 0:
                sil_wav = tmp_dir / f"{sid}_pause.wav"
                run(
                    [
                        FFMPEG,
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        "anullsrc=r=48000:cl=mono",
                        "-t",
                        f"{pause_s:.4f}",
                        "-c:a",
                        "pcm_s16le",
                        str(sil_wav),
                    ]
                )
                concat_entries.append(sil_wav)
                cursor_s += pause_s

        # Add clean 120ms tail padding so players don't abruptly clip the final syllable
        tail_wav = tmp_dir / "tail_pad.wav"
        run(
            [
                FFMPEG,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=mono",
                "-t",
                "0.120",
                "-c:a",
                "pcm_s16le",
                str(tail_wav),
            ]
        )
        concat_entries.append(tail_wav)

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.name}'" for p in concat_entries) + "\n",
            encoding="utf-8",
        )
        raw_joined = tmp_dir / "joined.wav"
        run([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(raw_joined)])

        # Broadcast mastering: high-pass rumble cut + optional warmth + EBU R128 loudness normalization
        master_af = build_master_filter(args.lufs, warm=args.warm)
        out_wav = out_dir / f"{args.prefix}.wav"
        out_mp3 = out_dir / f"{args.prefix}.mp3"

        run(
            [
                FFMPEG,
                "-y",
                "-i",
                str(raw_joined),
                "-af",
                master_af,
                "-ar",
                "48000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
        )
        run(
            [
                FFMPEG,
                "-y",
                "-i",
                str(out_wav),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(out_mp3),
            ]
        )

    # Write SRT subtitles
    srt_lines = []
    for idx, item in enumerate(timeline, start=1):
        srt_lines.append(f"{idx}")
        srt_lines.append(f"{fmt_srt_time(item['start_s'])} --> {fmt_srt_time(item['end_s'])}")
        srt_lines.append(item["text"])
        srt_lines.append("")
    out_srt = out_dir / "subtitles.srt"
    out_srt.write_text("\n".join(srt_lines), encoding="utf-8")

    total_dur = probe_duration(out_wav)
    out_timeline = out_dir / "timeline.json"
    out_timeline.write_text(
        json.dumps(
            {
                "voice_id": plan.get("voice_id"),
                "atempo": atempo,
                "lufs": args.lufs,
                "total_duration_s": round(total_dur, 3),
                "wav": str(out_wav),
                "mp3": str(out_mp3),
                "srt": str(out_srt),
                "segments": timeline,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Mastered audio ready ({total_dur:.2f}s):")
    print(f"  WAV : {out_wav}")
    print(f"  MP3 : {out_mp3}")
    print(f"  SRT : {out_srt}")
    print(f"  JSON: {out_timeline}")


if __name__ == "__main__":
    main()
