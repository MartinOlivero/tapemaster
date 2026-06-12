import json
import shutil
import subprocess
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "scripts" / "master_audio.py"


def test_doctor_reports_expected_keys():
    r = subprocess.run([sys.executable, str(ENGINE), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    for key in ("os", "ffmpeg", "ffprobe", "uv", "deepfilter"):
        assert key in data
    # ffmpeg must be present in the CI/test environment.
    assert data["ffmpeg"], "ffmpeg not found on PATH"
