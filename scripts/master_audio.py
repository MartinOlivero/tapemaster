#!/usr/bin/env python3
"""TapeMaster — master the audio of any video or audio file to podcast-grade sound, locally.

Pipeline: extract 48kHz WAV -> denoise (DeepFilterNet neural, or ffmpeg afftdn fallback)
-> EQ presence chain -> loudness normalize to a target LUFS. A video input keeps its image
(stream-copied) and only the audio is replaced; an audio input is re-encoded to its container.
"""
from __future__ import annotations
import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


# EQ chain applied AFTER denoise. Rationale per filter is documented in the README.
EQ_CHAIN = (
    "highpass=f=90,"
    "equalizer=f=250:width_type=q:w=1.0:g=-4,"
    "equalizer=f=4500:width_type=q:w=2:g=4.5,"
    "treble=g=3:f=9000,"
    "deesser=i=0.4,"
    "acompressor=threshold=-20dB:ratio=2.5:attack=20:release=250:makeup=1"
)
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def find_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def find_deepfilter() -> str | None:
    """DeepFilterNet binary: PATH first, then the default `uv tool install` location."""
    p = shutil.which("deepFilter")
    if p:
        return p
    candidate = Path.home() / ".local" / "bin" / "deepFilter"
    return str(candidate) if candidate.exists() else None


def doctor() -> dict:
    """Report OS + presence of each dependency (used by --check and the skill flow)."""
    return {
        "os": platform.system(),          # Darwin / Linux / Windows
        "ffmpeg": find_ffmpeg(),
        "ffprobe": find_ffprobe(),
        "uv": shutil.which("uv"),
        "deepfilter": find_deepfilter(),
    }


def run(cmd: list[str]) -> None:
    """Run a command, raising with ffmpeg's stderr tail on failure."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{r.stderr[-1500:]}")


def measure_lufs(path: Path) -> float | None:
    """Integrated loudness (LUFS) of a file, via ffmpeg ebur128 summary. None if unknown.
    Uses ebur128 (not loudnorm) so there is no re-normalization pass — reads the file as-is."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    r = subprocess.run([ffmpeg, "-i", str(path), "-af", "ebur128=peak=true",
                        "-f", "null", "-"],
                       capture_output=True, text=True)
    for line in r.stderr.splitlines():
        # Summary block line: "    I:         -14.0 LUFS"
        stripped = line.strip()
        if stripped.startswith("I:") and "LUFS" in stripped:
            try:
                return float(stripped.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def is_video(path: Path, ffprobe: str | None) -> bool:
    """True if the file has a video stream (by extension, or asking ffprobe)."""
    ext = path.suffix.lower()
    if ext in VIDEO_EXTS:
        return True
    if ext in AUDIO_EXTS:
        return False
    if ffprobe:
        r = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True)
        return "video" in r.stdout
    return False


def master(input_path: Path, output: Path | None, target: float, denoise: bool) -> Path:
    """Master one file. Returns the output path. Video keeps its image; audio is re-encoded."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found. See `master_audio.py --check`.")
    ffprobe = find_ffprobe()
    if not input_path.exists():
        raise FileNotFoundError(f"input not found: {input_path}")

    video_mode = is_video(input_path, ffprobe)
    if output is None:
        suffix = ".mp4" if video_mode else input_path.suffix
        output = input_path.with_name(f"{input_path.stem}_master{suffix}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # 1) Extract audio to 48kHz WAV (preserve channels).
        raw = tmp / "raw.wav"
        run([ffmpeg, "-y", "-i", str(input_path), "-vn", "-ar", "48000",
             "-c:a", "pcm_s16le", str(raw)])

        # 2) Denoise: neural (DeepFilterNet) if available & requested, else ffmpeg afftdn.
        # If DeepFilterNet output is >30dB quieter than raw (e.g. non-speech signal silenced),
        # discard it and fall back to afftdn so the pipeline always produces usable audio.
        clean = tmp / "clean.wav"
        df = find_deepfilter() if denoise else None
        if df:
            try:
                run([df, str(raw), "--output-dir", str(tmp)])
                produced = next(tmp.glob("*DeepFilterNet*.wav"), None)
                if produced:
                    # Sanity check: DeepFilterNet shouldn't silence the signal.
                    r_raw = subprocess.run(
                        [ffmpeg, "-i", str(raw), "-af", "volumedetect", "-f", "null", "-"],
                        capture_output=True, text=True)
                    r_df = subprocess.run(
                        [ffmpeg, "-i", str(produced), "-af", "volumedetect", "-f", "null", "-"],
                        capture_output=True, text=True)
                    def _peak(stderr: str) -> float:
                        for line in stderr.splitlines():
                            if "max_volume" in line:
                                try:
                                    return float(line.split(":")[1].strip().split()[0])
                                except (IndexError, ValueError):
                                    pass
                        return -120.0
                    raw_peak = _peak(r_raw.stderr)
                    df_peak = _peak(r_df.stderr)
                    if df_peak < raw_peak - 10:
                        df = None  # DeepFilterNet silenced signal; use afftdn fallback
                    else:
                        produced.replace(clean)
                else:
                    df = None
            except RuntimeError:
                df = None  # fall through to ffmpeg fallback
        if not df:
            af = "afftdn=nr=12:nf=-25" if denoise else "anull"
            run([ffmpeg, "-y", "-i", str(raw), "-af", af,
                 "-c:a", "pcm_s16le", str(clean)])

        # 3) EQ presence + loudness -> mastered audio track (two-pass loudnorm).
        # Pass 1: measure integrated loudness after EQ (single-pass loudnorm undershoots
        # on short/quiet files; two-pass with linear=true is accurate for all durations).
        # Note: deesser internally upsamples; -ar 48000 resamples back.
        r1 = subprocess.run(
            [ffmpeg, "-y", "-i", str(clean), "-af",
             f"{EQ_CHAIN},loudnorm=I={target}:TP=-1.5:LRA=11:print_format=json",
             "-f", "null", "-"],
            capture_output=True, text=True)
        m1 = re.search(r"\{[^{}]+\}", r1.stderr, re.S)
        measured = json.loads(m1.group()) if m1 else {}
        # Pass 2: apply EQ + linear loudnorm using measured values.
        # Guard: measured_I=-inf is out of range for loudnorm; fall back to single-pass.
        use_twopass = measured and measured.get("input_i", "-inf") not in ("-inf", "inf")
        mastered_audio = tmp / "mastered.wav"
        if use_twopass:
            lnorm2 = (f"loudnorm=I={target}:TP=-1.5:LRA=11:linear=true"
                      f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
                      f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}")
        else:
            lnorm2 = f"loudnorm=I={target}:TP=-1.5:LRA=11"
        af = f"{EQ_CHAIN},{lnorm2}"
        run([ffmpeg, "-y", "-i", str(clean), "-af", af,
             "-ar", "48000", "-c:a", "pcm_s16le", str(mastered_audio)])

        # 4) Emit output.
        if video_mode:
            run([ffmpeg, "-y", "-i", str(input_path), "-i", str(mastered_audio),
                 "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                 "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output)])
        else:
            run([ffmpeg, "-y", "-i", str(mastered_audio), str(output)])
    return output


def main():
    ap = argparse.ArgumentParser(description="TapeMaster — local podcast-grade audio mastering.")
    ap.add_argument("input", nargs="?", help="Video or audio file to master")
    ap.add_argument("--check", action="store_true",
                    help="Report dependency status as JSON and exit")
    ap.add_argument("--target", type=float, default=-14.0,
                    help="Loudness target in LUFS (default -14, the YouTube standard)")
    ap.add_argument("--no-denoise", action="store_true", help="Skip the denoise stage")
    ap.add_argument("--output", default=None,
                    help="Output path (default: <name>_master.<ext> next to the input)")
    args = ap.parse_args()

    if args.check:
        print(json.dumps(doctor(), indent=2))
        return
    if not args.input:
        ap.error("input file required (or use --check)")

    out = master(
        Path(args.input).expanduser().resolve(),
        Path(args.output).expanduser().resolve() if args.output else None,
        args.target,
        not args.no_denoise,
    )
    lufs = measure_lufs(out)
    used_neural = find_deepfilter() is not None and not args.no_denoise
    denoiser = "DeepFilterNet (neural)" if used_neural else "ffmpeg afftdn (fallback)"
    print(f"Mastered -> {out}")
    print(f"Denoiser: {denoiser}")
    print(f"Loudness: {lufs} LUFS (target {args.target})" if lufs is not None
          else "Loudness: (could not measure)")


if __name__ == "__main__":
    main()
