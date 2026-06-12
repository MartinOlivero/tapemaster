import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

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
    result = master_audio.master(noisy_wav, out, target=-14.0, denoise=True)
    assert result == out and out.exists()
    lufs = master_audio.measure_lufs(out)
    assert lufs is not None and -15.5 <= lufs <= -12.5, f"loudness off target: {lufs}"
