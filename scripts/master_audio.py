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
import shlex
import shutil
import subprocess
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

# --- dependency finders ---
# Thin PATH-lookup aliases for the two ffmpeg binaries.
find_ffmpeg = lambda: shutil.which("ffmpeg")   # noqa: E731
find_ffprobe = lambda: shutil.which("ffprobe")  # noqa: E731
def find_deepfilter() -> str | None:
    """DeepFilterNet CLI: checks PATH then the default uv tool install location.
    Returns the absolute path string, or None when the binary is not installed."""
    p = shutil.which("deepFilter")
    if p:
        return p
    candidate = Path.home() / ".local" / "bin" / "deepFilter"
    return str(candidate) if candidate.exists() else None

def doctor() -> dict:
    """Return OS + dependency paths — used by --check and the skill health flow."""
    return {
        "os": platform.system(),
        "ffmpeg": find_ffmpeg(),
        "ffprobe": find_ffprobe(),
        "uv": shutil.which("uv"),
        "deepfilter": find_deepfilter(),
    }

def run(cmd: list[str]) -> None:
    """Run a subprocess, raising RuntimeError with stderr tail on non-zero exit.
    shlex.join in the message handles paths with spaces correctly."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed: {shlex.join(cmd)}\n{r.stderr[-1500:]}")

def measure_lufs(path: Path) -> float | None:
    """Return integrated loudness (LUFS) via ebur128, or None if unmeasurable.
    ebur128 reads the file as-is — no loudnorm re-encoding side effects."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    r = subprocess.run(
        [ffmpeg, "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True)
    for line in r.stderr.splitlines():
        stripped = line.strip()
        if stripped.startswith("I:") and "LUFS" in stripped:
            try:
                return float(stripped.split()[1])
            except (IndexError, ValueError):
                return None
    return None

def is_video(path: Path, ffprobe: str | None) -> bool:
    """True if the file contains a video stream (by extension, or by asking ffprobe)."""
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

def _run_deepfilter(df: str, raw: Path, tmp: Path) -> Path | None:
    """Run DeepFilterNet and return the new .wav it wrote, or None if ambiguous.

    Uses a before/after directory snapshot instead of a hardcoded filename glob so
    this works regardless of DeepFilterNet version or output naming convention."""
    before = set(tmp.iterdir())
    run([df, str(raw), "--output-dir", str(tmp)])
    new_wavs = [f for f in tmp.iterdir() if f not in before and f.suffix == ".wav"]
    return new_wavs[0] if len(new_wavs) == 1 else None

def _denoise(ffmpeg: str, raw: Path, clean: Path, denoise: bool) -> str:
    """Write denoised audio to clean.wav and return the denoiser label used.

    Preference order: DeepFilterNet (neural) > ffmpeg afftdn (fallback) > passthrough.
    DeepFilterNet is rejected when its output is >24 dB quieter (LUFS) than the raw
    input — that indicates it silenced a non-speech signal. Real voice changes by only
    a few dB through the model; pure noise/tones get crushed by 24+ dB."""
    if not denoise:
        run([ffmpeg, "-y", "-i", str(raw), "-af", "anull", "-c:a", "pcm_s16le", str(clean)])
        return "none (denoise disabled)"
    df = find_deepfilter()
    if df:
        try:
            produced = _run_deepfilter(df, raw, clean.parent)
            if produced is not None:
                raw_lufs = measure_lufs(raw)
                df_lufs = measure_lufs(produced)
                if raw_lufs is not None and df_lufs is not None and df_lufs < raw_lufs - 24:
                    df = None  # non-speech signal silenced — fall back to afftdn
                else:
                    produced.replace(clean)
                    return "DeepFilterNet (neural)"
            else:
                df = None
        except RuntimeError:
            df = None
    # afftdn fallback: used when DeepFilterNet is absent, crashed, or failed sanity check.
    run([ffmpeg, "-y", "-i", str(raw), "-af", "afftdn=nr=12:nf=-25",
         "-c:a", "pcm_s16le", str(clean)])
    return "ffmpeg afftdn (fallback)"

def _loudnorm(ffmpeg: str, clean: Path, mastered: Path, target: float) -> None:
    """Apply EQ + two-pass loudnorm to clean.wav, writing result to mastered.wav.

    Two-pass approach: measure integrated loudness in pass 1, then apply with
    linear=true in pass 2 for accuracy on short or quiet files. Falls back to
    single-pass if pass 1 produces an unmeasurable (-inf) result.
    Regex requires 'input_i' key to match only the loudnorm summary JSON block."""
    r1 = subprocess.run(
        [ffmpeg, "-y", "-i", str(clean), "-af",
         f"{EQ_CHAIN},loudnorm=I={target}:TP=-1.5:LRA=11:print_format=json",
         "-f", "null", "-"],
        capture_output=True, text=True)
    m1 = re.search(r'\{[^{}]*"input_i"[^{}]*\}', r1.stderr, re.S)
    measured = json.loads(m1.group()) if m1 else {}
    # Guard: input_i="-inf" means the signal was silent; linear mode requires a valid value.
    use_twopass = measured and measured.get("input_i", "-inf") != "-inf"
    if use_twopass:
        lnorm2 = (f"loudnorm=I={target}:TP=-1.5:LRA=11:linear=true"
                  f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
                  f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}")
    else:
        lnorm2 = f"loudnorm=I={target}:TP=-1.5:LRA=11"
    run([ffmpeg, "-y", "-i", str(clean), "-af", f"{EQ_CHAIN},{lnorm2}",
         "-ar", "48000", "-c:a", "pcm_s16le", str(mastered)])

def master(
    input_path: Path, output: Path | None, target: float, denoise: bool
) -> tuple[Path, str]:
    """Master one file. Returns (output_path, denoiser_label_actually_used).

    Video keeps its image via stream copy; only the audio track is replaced.
    The returned denoiser label reflects what actually ran — not what was available
    on PATH — so callers get an honest report even when fallback occurred."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found. See `master_audio.py --check`.")
    if not input_path.exists():
        raise FileNotFoundError(f"input not found: {input_path}")
    ffprobe = find_ffprobe()
    video_mode = is_video(input_path, ffprobe)
    if output is None:
        suffix = ".mp4" if video_mode else input_path.suffix
        output = input_path.with_name(f"{input_path.stem}_master{suffix}")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw = tmp / "raw.wav"
        run([ffmpeg, "-y", "-i", str(input_path), "-vn", "-ar", "48000",
             "-c:a", "pcm_s16le", str(raw)])
        clean = tmp / "clean.wav"
        denoiser_used = _denoise(ffmpeg, raw, clean, denoise)
        mastered_audio = tmp / "mastered.wav"
        _loudnorm(ffmpeg, clean, mastered_audio, target)
        if video_mode:
            run([ffmpeg, "-y", "-i", str(input_path), "-i", str(mastered_audio),
                 "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                 "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output)])
        else:
            run([ffmpeg, "-y", "-i", str(mastered_audio), str(output)])
    return output, denoiser_used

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
    out, denoiser = master(
        Path(args.input).expanduser().resolve(),
        Path(args.output).expanduser().resolve() if args.output else None,
        args.target,
        not args.no_denoise,
    )
    lufs = measure_lufs(out)
    print(f"Mastered -> {out}")
    print(f"Denoiser: {denoiser}")
    print(f"Loudness: {lufs} LUFS (target {args.target})" if lufs is not None
          else "Loudness: (could not measure)")

if __name__ == "__main__":
    main()
