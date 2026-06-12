---
name: master-audio
description: Use this skill whenever the user wants to improve, clean up, master, or professionalize the AUDIO of a video or audio file — make a voice sound like a polished podcast, remove background noise, even out volume, or normalize loudness for YouTube. Trigger phrases (English) include "master the audio", "improve the audio", "clean up the audio", "make my voice sound professional", "podcast sound", "fix the audio of this video", "remove background noise", "normalize loudness". Trigger phrases (Spanish) include "mejorá el audio", "masterizá el audio", "limpiá la voz", "sonido de podcast", "sacá el ruido de fondo", "nivelá el volumen". Works fully local and free.
---

# Master Audio (TapeMaster)

Master the audio of a video or audio file to podcast-grade sound, fully local and free:
neural denoise (DeepFilterNet) + presence EQ ("voice forward") + loudness normalization
to the YouTube standard (-14 LUFS). A video keeps its image untouched; only the audio is replaced.

The engine is `${CLAUDE_PLUGIN_ROOT}/scripts/master_audio.py`. Follow this flow.

## 1. Identify the input

Find the file the user wants mastered (a video like `.mp4/.mov` or audio like `.wav/.mp3`).
If unclear, ask for the path.

## 2. Check dependencies (doctor)

Run:
```bash
python3 "${CLAUDE_PLUGIN_ROOT}/scripts/master_audio.py" --check
```
This prints JSON with `os`, `ffmpeg`, `ffprobe`, `uv`, `deepfilter`.

## 3. Offer to install what is missing (ask first)

- **ffmpeg is required.** If `ffmpeg` is null, do NOT proceed — show the install command for the
  reported OS and offer to run it:
  - macOS (Darwin): `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg` (Debian/Ubuntu; use the distro's package manager otherwise)
  - Windows: `winget install Gyan.FFmpeg` (or `choco install ffmpeg`)
- **DeepFilterNet is optional but recommended** (best denoise). If `deepfilter` is null, tell the
  user the audio will use a lighter ffmpeg-only denoise, and offer to install the neural one.
  Warn that it downloads PyTorch (several hundred MB). Requires `uv`:
  - Install uv (if `uv` is null): macOS/Linux `curl -LsSf https://astral.sh/uv/install.sh | sh`;
    Windows `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - Then: `uv tool install deepfilternet --with torch --with torchaudio`

Always ask before running any install command.

## 4. Master the file

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/scripts/master_audio.py" "/path/to/input.mp4"
```
Useful flags: `--target -16` (e.g. podcast platforms), `--no-denoise`, `--output /path/out.mp4`.

## 5. Report

Tell the user the output path (`<name>_master.<ext>`), which denoiser was used, and the final
measured loudness (the script prints all three). For a video, remind them to upload the
`_master.mp4` instead of the original.
