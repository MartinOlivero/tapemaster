# TapeMaster — agent instructions

TapeMaster masters the audio of any video or audio file to podcast-grade sound, fully local
and free. Any agent (or a human) can use it through the CLI below — no Claude-specific features
required. (Claude Code users get a richer flow via the bundled skill in `skills/master-audio/`.)

## Tool: master audio

Engine: `scripts/master_audio.py` (Python 3, stdlib only).

1. Check dependencies:
   `python3 scripts/master_audio.py --check`  → JSON: `os`, `ffmpeg`, `ffprobe`, `uv`, `deepfilter`.
2. If `ffmpeg` is missing, install it (macOS `brew install ffmpeg`, Linux `sudo apt install ffmpeg`,
   Windows `winget install Gyan.FFmpeg`). For best denoise, install the optional neural model:
   `uv tool install deepfilternet --with torch --with torchaudio` (downloads PyTorch).
3. Master a file:
   `python3 scripts/master_audio.py "/path/to/input.mp4"`
   Flags: `--target <LUFS>` (default -14), `--no-denoise`, `--output <path>`.
4. Output is `<name>_master.<ext>`. For video, the image is copied untouched; only audio is replaced.

If DeepFilterNet is not installed, the engine automatically falls back to an ffmpeg-only denoise,
so it always produces a result.
