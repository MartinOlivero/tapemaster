import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent.parent / "scripts" / "master_audio.py"

_spec = importlib.util.spec_from_file_location("master_audio", ENGINE)
master_audio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(master_audio)


def test_doctor_reports_expected_keys():
    r = subprocess.run([sys.executable, str(ENGINE), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    for key in ("os", "ffmpeg", "ffprobe", "uv", "deepfilter"):
        assert key in data
    # ffmpeg must be present in the CI/test environment.
    assert data["ffmpeg"], "ffmpeg not found on PATH"


def test_master_audio_hits_target(noisy_wav, tmp_path):
    out = tmp_path / "out.wav"
    # denoise=True with no DeepFilterNet present -> exercises the ffmpeg afftdn fallback.
    result, _denoiser = master_audio.master(noisy_wav, out, target=-14.0, denoise=True)
    assert result == out and out.exists()
    lufs = master_audio.measure_lufs(out)
    assert lufs is not None and -15.5 <= lufs <= -12.5, f"loudness off target: {lufs}"


def _make_test_video(ffmpeg, path):
    subprocess.run(
        [ffmpeg, "-y",
         "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=15",
         "-f", "lavfi", "-i", "sine=frequency=300:duration=3",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
         "-shortest", str(path)],
        check=True, capture_output=True)


def test_video_remux_keeps_video_and_replaces_audio(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not on PATH")
    src = tmp_path / "clip.mp4"
    _make_test_video(ffmpeg, src)
    out, _denoiser = master_audio.master(src, None, target=-14.0, denoise=True)
    assert out.name == "clip_master.mp4" and out.exists()
    # Output must have both a video and an audio stream.
    probe = subprocess.run(
        [shutil.which("ffprobe"), "-v", "error", "-show_entries",
         "stream=codec_type", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True).stdout
    assert "video" in probe and "audio" in probe


def test_cli_masters_a_file(noisy_wav, tmp_path):
    out = tmp_path / "cli_out.wav"
    r = subprocess.run(
        [sys.executable, str(ENGINE), str(noisy_wav),
         "--output", str(out), "--target", "-14"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert out.exists()
    assert "LUFS" in r.stdout  # final report mentions measured loudness


def test_master_raises_on_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        master_audio.master(tmp_path / "nope.wav", None, target=-14.0, denoise=False)
