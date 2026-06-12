import shutil
import subprocess
import pytest


@pytest.fixture
def noisy_wav(tmp_path):
    """A 4s synthetic clip (tone + white noise) at a low level, for smoke-testing the pipeline.
    We are testing that the pipeline RUNS and hits the loudness target, not denoise quality,
    so a synthetic signal is sufficient and deterministic."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "ffmpeg required for tests"
    out = tmp_path / "sample.wav"
    subprocess.run(
        [ffmpeg, "-y",
         "-f", "lavfi", "-i", "sine=frequency=200:duration=4",
         "-f", "lavfi", "-i", "anoisesrc=duration=4:amplitude=0.05",
         "-filter_complex", "[0][1]amix=inputs=2,volume=0.3",
         "-ar", "48000", "-c:a", "pcm_s16le", str(out)],
        check=True, capture_output=True)
    return out
