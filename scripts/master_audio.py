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
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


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


def main():
    ap = argparse.ArgumentParser(description="TapeMaster — local podcast-grade audio mastering.")
    ap.add_argument("input", nargs="?", help="Video or audio file to master")
    ap.add_argument("--check", action="store_true",
                    help="Report dependency status as JSON and exit")
    args = ap.parse_args()

    if args.check:
        print(json.dumps(doctor(), indent=2))
        return
    ap.error("input file required (or use --check)")


if __name__ == "__main__":
    main()
