<div align="center">

# 🟠 Kovence Player

**AI-powered video player with real-time offline dubbing**

[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Platform: Linux](https://img.shields.io/badge/Platform-Ubuntu%2022.04%2F24.04-green.svg)]()

</div>

---

Kovence Player is a desktop video player that **transcribes**, **translates**, and **dubs** your videos in real time — entirely offline (except AI translation). Watch English tutorials in Bangla without waiting for a full render. Dubbed audio syncs with the original video timeline and is cached as a compressed `.dub.opus` sidecar so the second playback is instant.

> [!IMPORTANT]
> **Never commit `config.json` to version control.** It contains your AI API key. See the [Security](#-security) section.

---

## ✨ Features

| Feature | Detail |
|---|---|
| 🎬 **mpv-based player** | Hardware-accelerated, plays virtually any format |
| 🎙️ **Offline ASR** | Whisper `small` on CPU — no cloud, no data sent |
| 🌐 **AI Translation** | OpenAI-compatible API (GPT-4o, Gemini, Claude, local LLMs) with Google Translate & MyMemory fallback |
| 🗣️ **Live Dubbing** | Edge TTS (online) or **Mithi v1 Flash** (fully offline, 11 Indian languages incl. Bengali) |
| 💾 **`.dub` Sidecar** | Translated script saved next to the video — survives app restarts |
| ⚡ **`.dub.opus` Cache** | 32 kbps Opus audio exported after first full watch — instant playback thereafter |
| 🔡 **CSE Term Transliteration** | Technical terms (API, model, neural network…) kept in English phonetics |
| 🎚️ **Sync Control** | Per-video offset slider ± 30 s, speed 0.5×–2.0×, pause-on-overflow |
| 📋 **Segment Browser** | Scrollable CC panel with original + translated text |

---

## 🚀 Installation

### Option A — Debian Package (recommended)

```bash
sudo dpkg -i kovence-player_1.0.0_amd64.deb
# Fix any missing system deps:
sudo apt-get install -f
```

Then launch from your app menu or run:

```bash
kovence-player
```

### Option B — From Source (Ubuntu 22.04 / 24.04)

```bash
# 1. Install system dependencies
sudo apt update
sudo apt install -y \
  python3-venv python3-pip \
  libmpv2 libmpv-dev \
  libxcb-cursor0 \
  fonts-noto-core

# Note: Ubuntu 22.04 → libmpv1 instead of libmpv2

# 2. Create venv and install Python packages
chmod +x setup.sh run.sh
./setup.sh

# 3. Run
./run.sh
```

### CLI Options

```bash
kovence-player [files...] [--no-dub] [--debug] [--config PATH]
```

---

## 🤖 First-Run Setup

On first launch, Kovence Player will prompt you to download the **Whisper small** model (~480 MB). Open **Tools → Model Manager** to manage models.

| Model | Size | Use |
|---|---|---|
| `whisper-small` | ~480 MB | ASR (required for dubbing) |
| `mithi-v1-flash` | ~200 MB | Fully offline TTS (Bengali, Hindi, etc.) |

Models are stored in `~/.local/share/Kovence Player/models/`.

---

## ⚙️ Configuration

Open **Tools → Settings** to configure the player.

### General
- **Target Language** — default `bn` (Bangla)
- **Auto-dub on open** — start dubbing immediately when a video is opened

### Translation
- **Provider** — `Google Translate` (free, no key needed), `AI/LLM` (best quality), `MyMemory`, `LibreTranslate`
- **AI Base URL** — any OpenAI-compatible endpoint (e.g. `https://api.openai.com/v1`, local `http://localhost:11434/v1`)
- **AI Model** — e.g. `gpt-4o-mini`, `gemini-1.5-flash`, `llama3`
- **API Key** — stored in `~/.config/Kovence Player/config.json` (never committed to git)

### Voice (TTS)
- **Engine** — `Auto` (Edge TTS → Mithi fallback), `Edge TTS` (online), `Mithi v1 Flash` (offline)
- **Voice** — select from Edge TTS voice list for your target language
- **Mithi Speaker** — voice profile for offline synthesis

### Dubbing / Sync
- **Buffer** — seconds of audio pre-generated ahead (default 90 s)
- **Startup Window** — seconds looked ahead on first open (default 20 s)
- **Max Speed** — maximum TTS playback speed-up (default 1.30×)
- **Sync Tolerance** — allowed drift before corrective pause (default 2.0 s)
- **Overflow Strategy** — `pause_video` (recommended) or `skip`

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `Space` | Play / Pause |
| `←` / `→` | Seek ±5 s |
| `↑` / `↓` | Volume ±5% |
| `D` | Toggle dubbing on/off |
| `C` | Toggle CC panel |
| `F` | Toggle fullscreen |
| `M` | Mute original audio |
| `[` / `]` | Dub sync offset −0.5 s / +0.5 s |

---

## 🗂️ Data Locations

| Path | Contents |
|---|---|
| `~/.config/Kovence Player/config.json` | ⚠️ Settings **+ API key** |
| `~/.local/share/Kovence Player/models/` | Downloaded Whisper / Mithi models |
| `~/.cache/Kovence Player/livedub_cache.db` | Translation + TTS segment cache |
| `~/.cache/Kovence Player/tts_clips/` | Cached TTS audio clips |
| `~/.local/state/Kovence Player/log/` | Application logs |
| `<video dir>/<video>.dub` | Translated script sidecar |
| `<video dir>/<video>.dub.opus` | Compressed dubbed audio (32 kbps) |

---

## 🔊 TTS Engines

### Edge TTS (default)
- Requires internet connection
- Supports 300+ voices across 60+ languages including Bangla (`bn-BD-NabanitaNeural`)
- Fallback for languages not supported offline

### Mithi v1 Flash (fully offline)
- Supported languages: 11 Indian languages including Bengali (`bn`), Hindi (`hi`), Marathi (`mr`), Tamil (`ta`), Telugu (`te`), etc.
- Requires downloading the Mithi v1 Flash model (~200 MB) from Model Manager

---

## 🛠️ Development

```bash
# Setup
./setup.sh

# Run (dev mode)
./run.sh

# Run tests
.venv/bin/pytest tests -v

# Build Debian package
./build_deb.sh
```

### Project Structure

```
player/
├── src/livedub/
│   ├── __main__.py          # Entry point, Qt app setup
│   ├── constants.py         # APP_NAME, model registry, default prompts
│   ├── paths.py             # XDG data/config/cache paths
│   ├── ui/                  # PySide6 widgets
│   │   ├── main_window.py
│   │   ├── video_widget.py
│   │   ├── control_bar.py
│   │   ├── settings_dialog.py
│   │   └── model_manager.py
│   └── dub/
│       ├── pipeline.py      # Main dubbing pipeline + .dub sidecar
│       ├── asr.py           # Whisper ASR worker
│       ├── translate.py     # Translation providers + AI prompt
│       ├── tts.py           # Edge TTS + Mithi v1 Flash providers
│       ├── controller.py    # SyncController (video ↔ dub audio sync)
│       ├── audio_export.py  # .dub.opus export via ffmpeg
│       ├── cache.py         # SQLite cache (single connection)
│       └── sentences.py     # Sentence segmentation
├── tests/                   # pytest test suite (26 tests)
├── resources/
│   └── icons/
│       └── kovence-player.svg  # Orange K logo (source of truth)
├── build_deb.sh             # Debian package builder
├── setup.sh                 # venv + dependency installer
├── run.sh                   # Dev launcher
└── pyproject.toml
```

---

## 🔒 Security

> [!CAUTION]
> `~/.config/Kovence Player/config.json` contains your **AI API key in plain text**. This file is listed in `.gitignore` and must **never** be committed.

`.gitignore` blocks the following patterns among others:
- `config.json`, `*config*.json`
- `*.env`, `.env.*`
- `*api_key*`, `*secret*`, `*credential*`, `*token*`

If you accidentally commit a secret, rotate the key immediately at your provider's dashboard.

---

## 🌐 Supported Translation Providers

| Provider | Requires Key | Quality |
|---|---|---|
| **Google Translate** (free) | No | Good |
| **AI / LLM** (OpenAI-compatible) | Yes | Best |
| **MyMemory** | No (rate-limited) | Moderate |
| **LibreTranslate** | Self-hosted | Good |

Compatible AI endpoints: OpenAI, Gemini (via proxy), Anthropic (via proxy), Groq, Together AI, Ollama, LiteLLM, any OpenAI-compatible server.

---

## 🐛 Troubleshooting

| Symptom | Fix |
|---|---|
| Black video on Wayland | App auto-sets `QT_QPA_PLATFORM=xcb`. If still black: Settings → Video Output → `x11` |
| `libmpv not found` | `sudo apt install libmpv2` (Ubuntu 24.04) or `libmpv1` (22.04) |
| `libxcb-cursor0` missing | `sudo apt install libxcb-cursor0` |
| Dubbing doesn't start | Download Whisper model from Tools → Model Manager |
| Edge TTS 403 errors | `pip install -U edge-tts` |
| AI translation fails | Check API key and Base URL in Settings → Translation |
| App crashes on long videos | Update to latest build (FD leak fix included since v1.0.0) |
| Audio gap / sync issues | Adjust Sync Offset slider in control bar; try reducing Buffer seconds |

---

## 📋 Known Limitations

- Whisper `small` accuracy drops for heavy-accented or low-quality audio
- Edge TTS and AI translation require internet (ASR + Mithi v1 Flash can run fully offline)
- First playback has a startup latency of 5–15 s on CPU while Whisper loads

---

## 📜 License

MIT © 2024 Kovence Player Contributors

---

<div align="center">
Developed by <a href="https://kovence.com">Kovence</a> · Built with ❤️ using <a href="https://mpv.io/">mpv</a>, <a href="https://github.com/SYSTRAN/faster-whisper">faster-whisper</a>, <a href="https://github.com/rany2/edge-tts">edge-tts</a>, and <a href="https://huggingface.co/mithi-ai/mithi-v1-flash">Mithi v1 Flash</a>
</div>
