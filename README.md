# 🎚️ TapeMaster

Master the audio of any **video or audio file** to **podcast-grade sound** — fully **local and
free**. No cloud, no account, no quota, no watermark.

Neural denoise (DeepFilterNet) → presence EQ ("voice forward") → loudness normalization to the
YouTube standard (**-14 LUFS**). A video keeps its image untouched; only the audio is replaced.

## Why

Cloud audio services sound great but cost money and (on free tiers) inject ad bumpers. TapeMaster
runs the same class of processing on your own machine, for free, in seconds.

## Install

TapeMaster is a Claude Code plugin and a plain CLI.

### As a Claude Code plugin
```
/plugin marketplace add MartinOlivero/tapemaster
/plugin install tapemaster
```
Then just ask: *"master the audio of this video"*.

### As a CLI (any agent or terminal)
```bash
git clone https://github.com/MartinOlivero/tapemaster
python3 tapemaster/scripts/master_audio.py --check
```

## Dependencies

- **ffmpeg** (required): macOS `brew install ffmpeg` · Linux `sudo apt install ffmpeg` ·
  Windows `winget install Gyan.FFmpeg`
- **DeepFilterNet** (optional, best denoise — falls back to ffmpeg if absent):
  `uv tool install deepfilternet --with torch --with torchaudio`

Run `python3 scripts/master_audio.py --check` to see what's installed.

## Usage

```bash
python3 scripts/master_audio.py "tutorial.mp4"          # -> tutorial_master.mp4
python3 scripts/master_audio.py "voice.wav" --target -16
python3 scripts/master_audio.py "clip.mov" --no-denoise --output clean.mp4
```

## The mastering chain

| Stage | Filter | Why |
|---|---|---|
| Denoise | DeepFilterNet / ffmpeg `afftdn` | Remove background noise |
| Filter | `highpass=90` | Cut low rumble |
| EQ | `-4dB @ 250Hz` | Cut "muddy" boom |
| EQ | `+4.5dB @ 4500Hz` | Presence — voice forward |
| Air | `treble +3dB` | Brightness |
| De-ess | `deesser` | Tame harsh "s" sounds |
| Level | `acompressor` | Even out loud/soft |
| Loudness | `loudnorm I=-14` | YouTube playback level |

## Other agents

Works in any agent that reads `AGENTS.md` (opencode, Cursor, …) or via the CLI directly.
An MCP server is on the roadmap (v1.1).

## License

MIT © Martín Olivero / IamAutom
