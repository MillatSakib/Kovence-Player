# LiveDub Player — Full Implementation Specification

> Give this whole file to an AI coding assistant. It contains everything needed to build the complete application.
> App name `LiveDub Player` is a placeholder: keep it in one constant (`APP_NAME`) so it can be renamed.

---

## 0. Instructions to the AI that reads this file

You are a senior Python desktop-application engineer. Build the **complete, working application** described below.

1. Output **every file in full** — no placeholders, no `TODO`, no "rest of the code here", no pseudo-code in the final source.
2. APIs of `python-mpv`, `faster-whisper`, `edge-tts`, `PySide6`, `deep-translator` change over time. **Check their current documentation/signatures** before using them. `edge-tts` especially breaks when Microsoft changes its service — pin loosely (`>=`) and keep it behind an interface.
3. Where this spec is ambiguous, use the stated default and list the assumption in `README.md → Assumptions`.
4. Deliver in this order: (a) file tree, (b) `requirements.txt` / `pyproject.toml`, (c) all source files, (d) setup/run scripts for Ubuntu and Windows, (e) tests, (f) `README.md`.
5. If your response length limit is reached, stop at a file boundary and continue in the next message. Never summarise code instead of writing it.
6. After writing the code, self-review against **Section 14 (Acceptance checklist)** and fix every failing item.
7. UI must never freeze: all network, ASR, TTS and disk-heavy work runs off the Qt main thread.

---

## 1. Product summary

A cross-platform desktop **media player** (primary target **Ubuntu 22.04/24.04**, must also run on **Windows 10/11**) with a standard set of player features **plus Live Dubbing**: while a video plays, its speech is recognised offline by Whisper, translated into a chosen language (default **Bangla**), spoken with a chosen **Edge TTS** voice, and played in sync with the video.

### Requirements traceability (product owner's requirements → where specified)

| # | Requirement | Section |
|---|---|---|
| R1 | Live dubbing: hear speech of the video in another language | 6, 7, 8 |
| R2 | Optional ~480 MB Whisper model; downloaded from a **download icon** inside the app, then configured | 9 |
| R3 | After model is configured, opening a video shows a loading state for a few seconds, then playback starts | 6.2 |
| R4 | Configurable audio buffer (seconds). **Default 90** | 7.2, 4 |
| R5 | After a buffer window, text generation restarts **from the timestamp of the last full stop** in that window | 7.3 |
| R6 | Configurable target language. **Default Bangla** | 7.5, 10 |
| R7 | Configurable **max audio speed-up** used to fit the dub into the video | 8.2, 4 |
| R8 | If audio still cannot sync: configurable **pause video** or **slow video** | 8.3, 4 |
| R9 | Configurable **timestamp mismatch threshold (seconds)** above which pause/slow is applied | 8.3, 4 |
| R10 | Normal media-player options available by default | 5 |
| R11 | Ubuntu first, Windows supported | 2, 13 |
| R12 | Audio output through **edge-tts** with a **voice selector** | 10 |

---

## 2. Technology stack

| Concern | Choice | Notes |
|---|---|---|
| Language | Python 3.10 – 3.12 | Use a virtualenv (Ubuntu 24.04 blocks system-wide pip) |
| GUI | **PySide6** (Qt 6) | LGPL |
| Playback engine | **libmpv** via **python-mpv** | Main player (video + original audio) **and** a second headless mpv instance for dub clips |
| ASR | **faster-whisper** (CTranslate2) | Model repo `Systran/faster-whisper-small` (≈ 480 MB, multilingual) |
| Translation | **deep-translator** (Google Translate web endpoint, online, no key) behind a `Translator` interface | Whisper can only translate *to English*, so a separate translator is required for Bangla and other targets |
| TTS | **edge-tts** (online) behind a `TTSProvider` interface | Swappable later (e.g. offline Piper) |
| Audio extraction | **ffmpeg** via `imageio-ffmpeg` (bundled binary), fallback to system `ffmpeg` | Same code path on Linux and Windows |
| MP3 duration | `mutagen` | |
| Paths / config | `platformdirs` + JSON | |
| HTTP (model download) | `requests` with `Range` resume | |
| Tests | `pytest` | |

### Install (Ubuntu)

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip libmpv2 libmpv-dev libxcb-cursor0 fonts-noto-core
# Ubuntu 22.04 uses libmpv1 instead of libmpv2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Install (Windows)

1. Install Python 3.11 (tick "Add to PATH").
2. Download a Windows libmpv build (`libmpv-2.dll`, from an mpv "dev"/libmpv build) and put it in `<app>\bin\`. The app must call `os.add_dll_directory(<app>/bin)` and prepend the folder to `PATH` **before** `import mpv`. If the DLL is missing, show a dialog explaining exactly where to put it.
3. `py -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`.

Provide `setup.sh`, `run.sh`, `setup.ps1`, `run.bat` that do the above; provide a `.desktop` file for Ubuntu (video MIME types, "Open with").

---

## 3. Project structure

```
livedub_player/
├─ pyproject.toml / requirements.txt
├─ README.md   setup.sh  run.sh  setup.ps1  run.bat  livedub-player.desktop
├─ bin/                         # Windows: libmpv-2.dll goes here
├─ src/livedub/
│  ├─ __main__.py  app.py       # entry, QApplication, platform fixes (see §13)
│  ├─ constants.py paths.py logging_setup.py i18n.py
│  ├─ config.py                 # dataclasses, defaults, load/save/migrate/validate
│  ├─ ui/
│  │  ├─ main_window.py  video_widget.py  control_bar.py  seek_bar.py
│  │  ├─ playlist_panel.py  settings_dialog.py  model_manager_dialog.py
│  │  ├─ dub_status_chip.py  loading_overlay.py  shortcuts.py  theme.py  dialogs.py
│  ├─ player/
│  │  ├─ mpv_backend.py         # wrapper around main mpv (props, events → Qt signals)
│  │  ├─ dub_audio_player.py    # second mpv instance: plays dub clips
│  │  └─ ducking.py             # smooth volume ramps of original audio
│  ├─ dub/
│  │  ├─ pipeline.py            # orchestrator (windows, back-pressure, states)
│  │  ├─ audio_extract.py       # ffmpeg slice → 16 kHz mono float32
│  │  ├─ asr.py                 # faster-whisper wrapper (singleton model)
│  │  ├─ sentences.py           # words → sentences, full-stop logic, splitting
│  │  ├─ translate.py           # Translator interface + providers
│  │  ├─ tts.py                 # TTSProvider + EdgeTTS, voice list, previews
│  │  ├─ timeline.py            # DubSegment, DubTimeline
│  │  ├─ planner.py             # SyncPlanner (pure functions, unit-tested)
│  │  ├─ controller.py          # SyncController (runtime, tick loop)
│  │  ├─ cache.py               # content-addressed caches + LRU eviction
│  │  └─ model_manager.py       # download/verify/delete model
│  └─ utils/ threads.py cancel.py net.py
└─ tests/
```

---

## 4. Configuration

* File: `platformdirs.user_config_dir(APP_NAME)/config.json`. Models in `user_data_dir/models/`, cache in `user_cache_dir/`, logs in `user_log_dir`.
* Atomic writes (write temp + rename). `schema_version` + migration function. Unknown keys preserved. Every value validated and **clamped** to its range on load. "Reset to defaults" button per settings tab.
* Settings apply live where possible; changes that affect not-yet-played dub segments trigger a re-anchor (§12.8).

### 4.1 Dubbing settings (the owner's key options — keep these exact defaults)

| Key | Default | Range / values | Meaning |
|---|---|---|---|
| `dub.enabled` | `false` | bool | Master switch (button in control bar, key `D`) |
| `dub.target_language` | **`"bn"`** (Bangla) | ISO 639-1 | Language to generate/speak |
| `dub.source_language` | `"auto"` | `auto` or ISO code | Language of the video's speech (auto-detect on first window, then locked per file) |
| `dub.buffer_seconds` | **`90`** | 20 – 300 | Size of each transcription window, and the look-ahead target |
| `dub.startup_window_seconds` | `20` | 5 – 60 | Size of the **first** window after open/seek so playback starts quickly |
| `dub.resume_lookahead_seconds` | `8` | 2 – 60 | After an underrun, resume only when this much dub is ready ahead |
| `dub.max_audio_speed` | **`1.30`** | 1.00 – 2.00 (step 0.05) | Max tempo-up of a dub clip to fit its time slot |
| `dub.overflow_strategy` | `"pause_video"` | `pause_video` / `slow_video` / `none` | What to do when audio cannot sync even at max speed |
| `dub.sync_tolerance_seconds` | **`2.0`** | 0.5 – 10 | Timestamp mismatch (audio lag behind video) above which `overflow_strategy` is applied |
| `dub.min_video_speed` | `0.70` | 0.25 – 0.95 | Lowest video speed allowed in `slow_video` mode (rest handled by a short pause) |
| `dub.volume` | `100` | 0 – 150 | Dub loudness (%) |
| `dub.original_volume_during_speech` | `10` | 0 – 100 | Original audio level (%) while a dubbed sentence is active (auto-ducking) |
| `dub.original_volume_otherwise` | `100` | 0 – 100 | Original audio level outside speech (music, effects) |
| `dub.audio_offset_ms` | `0` | −2000 … +2000 | Manual offset of dub vs video (Bluetooth latency etc.); keys `Ctrl+[` / `Ctrl+]` = ∓100 ms |
| `dub.show_dub_captions` | `true` | bool | Show translated text as on-screen caption |
| `dub.show_source_captions` | `false` | bool | Show original recognised text |
| `dub.skip_when_same_language` | `true` | bool | If detected language == target, don't dub |
| `dub.fallback_to_original_on_failure` | `true` | bool | If a segment fails (translate/TTS), play original audio for that span |

### 4.2 Voice (Edge TTS)

| Key | Default | Notes |
|---|---|---|
| `tts.voice` | `"bn-BD-NabanitaNeural"` | Current voice |
| `tts.voice_by_language` | `{}` | Remembers the last voice per target language |
| `tts.rate` | `"+0%"` | edge-tts rate string (−50% … +100%) |
| `tts.pitch` | `"+0Hz"` | |
| `tts.volume` | `"+0%"` | |
| `tts.show_all_voices` | `false` | Show voices of all languages in the picker |
| `tts.concurrency` | `3` | Parallel synth requests |

### 4.3 Model / ASR / translation / cache

| Key | Default | Notes |
|---|---|---|
| `model.id` | `"whisper-small"` | Entry in `MODEL_REGISTRY` |
| `model.dir` | platform default | User may point to an existing model folder |
| `model.hf_endpoint` | `"https://huggingface.co"` | Editable (mirror support) |
| `asr.device` | `"auto"` | `auto` (CUDA if usable else CPU) / `cpu` / `cuda` |
| `asr.compute_type` | `"auto"` | auto → `float16` on CUDA, `int8` on CPU |
| `asr.cpu_threads` | `0` | 0 = library default |
| `asr.beam_size` | `1` | Greedy = fastest; 5 = more accurate |
| `asr.vad_filter` | `true` | Silero VAD built into faster-whisper |
| `translate.provider` | `"google"` | `google` / `mymemory` / `libretranslate` (URL + key fields) |
| `translate.timeout_s` / `retries` | `10` / `3` | |
| `cache.dir` | platform default | |
| `cache.max_gb` | `2.0` | LRU eviction |

### 4.4 General player settings

| Key | Default |
|---|---|
| `ui.language` | `"en"` (`en` / `bn`) |
| `ui.theme` | `"dark"` (`dark`/`light`/`system`) |
| `player.volume` | `80` (0–130) |
| `player.hwdec` | `"auto-safe"` |
| `player.resume_position` | `true` |
| `player.autoplay_next` | `true` |
| `player.repeat` | `"off"` (`off`/`one`/`all`) |
| `player.seek_short` / `seek_long` | `5` / `30` s |
| `player.controls_autohide_s` | `3` |
| `player.screenshot_dir` | `<Pictures>/LiveDubPlayer` |
| `player.recent_max` | `10` |
| `window.remember_geometry` | `true` |

---

## 5. Main window & standard media-player features (all ON by default)

**Layout:** menu bar (File, Playback, Audio, Video, Subtitles, **Dubbing**, View, Tools, Help) · video area · control bar · optional right-side playlist panel · status bar.

**Control bar:** Play/Pause · Stop · Prev · Next · seek bar (hover shows time + thumbnail-less tooltip) · elapsed / total (click total to toggle remaining) · volume slider + mute · speed button (0.25×–4×, presets) · **Dub status chip** (§6.3) · subtitles button · fullscreen · playlist toggle. Auto-hides in fullscreen after `controls_autohide_s`; reappears on mouse move.

**Features:**
* Open File(s) · Open Folder (adds all media) · Open URL (http/https/rtsp; use `yt-dlp` automatically if present on PATH) · **drag & drop** (files/folders/URLs) · recent files (clear option) · command-line file arguments / "Open with".
* Playlist: add/remove/reorder (drag), double-click to play, shuffle, repeat off/one/all, auto-advance, save/load `.m3u`.
* Play/pause, stop, previous/next, seek (short/long steps), **frame step** forward/back, chapter next/prev, A-B loop, repeat.
* Volume 0–130 %, mute, scroll-wheel volume, speed 0.25–4× (`[` `]` ±0.25, `Backspace` reset).
* Audio track select, subtitle track select, **load external subtitles** (.srt .ass .vtt), subtitle on/off, subtitle delay, subtitle size, audio delay.
* Aspect ratio (Auto, 16:9, 4:3, 21:9, 1:1), rotate, zoom fit/fill, **fullscreen** (double-click, `F`, `Esc` exits), always-on-top, screenshot (`S`), media-info dialog (codec, resolution, bitrate, tracks).
* **Resume position** per file (remember last position; restored on next open). Window geometry + volume remembered.
* Context menu on video with the common actions. Mouse: click = play/pause, double-click = fullscreen, wheel = volume.
* Dark/light theme. All strings through `tr()`; ship **English and Bangla (বাংলা)** UI strings. Use Noto Sans Bengali (Linux) / Nirmala UI (Windows) when UI language is Bangla.

**Default keyboard shortcuts**

| Key | Action | Key | Action |
|---|---|---|---|
| Space / K | Play/Pause | `Ctrl+O` | Open file |
| ← / → | Seek ∓5 s (Shift ∓1 s, Ctrl ∓30 s) | `Ctrl+U` | Open URL |
| ↑ / ↓ | Volume ±5 | `Ctrl+P` | Toggle playlist |
| M | Mute | `Ctrl+T` | Always on top |
| F / Esc | Fullscreen / exit | `N` / `P` | Next / Previous |
| `[` `]` | Speed −/+0.25 | `, .` | Frame back / forward |
| Backspace | Speed 1.0 | `S` | Screenshot |
| `L` | A-B loop (cycle) | `I` | Media info |
| `J` / `V` | Sub track / sub visible | `Shift+A` | Audio track |
| `Z` / `X` | Sub delay ∓100 ms | `Ctrl+Z` / `Ctrl+X` | Audio delay ∓100 ms |
| **`D`** | **Toggle live dubbing** | `Ctrl+[` / `Ctrl+]` | Dub offset ∓100 ms |
| `Shift+D` | Dubbing settings | `Ctrl+,` | Settings |
| `Ctrl+Q` | Quit | | |

---

## 6. Live Dub — user-visible behaviour

### 6.1 First-time flow
1. Dubbing is **OFF** by default. Pressing `D` / the chip without a model opens **Model Manager** (§9) with a message "Live dubbing needs the Whisper model (≈ 480 MB). Download it first."
2. After the download finishes and passes verification, ask "Enable live dubbing now?". Then the user may adjust target language, voice, buffer, sync options in **Settings → Dubbing**.

### 6.2 Opening a video with dubbing ON (R3)
1. Video loads **paused at 0 / resume position** (first frame visible).
2. `LoadingOverlay` (semi-transparent bar over the control area, not over the whole video) shows the stage: *Loading model → Extracting audio → Recognising speech → Translating → Generating voice*, with elapsed seconds, and a **"Play without dub"** button.
3. The model is **loaded once and kept in memory**; if dubbing is enabled it is pre-loaded in the background at app start, so later files skip that stage.
4. When the first **startup window** (§7.2) is fully ready (or served from cache), playback starts automatically. Target: a few seconds on cache hits/GPU, roughly 5–15 s on a typical laptop CPU for a 20 s startup window (tunable by `startup_window_seconds`).
5. The pipeline keeps working ahead during playback (§7).

### 6.3 Dub status chip (control bar)
States and tooltips: `Off` · `Loading…` · `Ready ▸ +1:12 ahead` (tooltip: tempo, current lag, voice, language) · `Buffering…` (video held because dub not ready) · `Degraded (offline)` · `Error` (click → log/diagnostics). Left-click toggles dubbing; right-click opens a quick popup: target language, voice, buffer seconds, overflow strategy.

### 6.4 Audio behaviour
* Original audio is **auto-ducked** only while a dubbed sentence is active (original speech span ±0.15 s, or while a dub clip is playing) to `original_volume_during_speech`; elsewhere it plays at `original_volume_otherwise`. Volume changes ramp over ~120 ms (no clicks).
* On-screen captions (mpv `osd-overlay` / `show-text`): translated text shown for the clip duration; optional original text.
* Dubbing auto-suspends (with a toast) when user speed > 2.0×, and resumes at ≤ 2.0×.

---

## 7. Dub pipeline

### 7.1 Stages and threads

```
ffmpeg slice ─▶ ASR (faster-whisper, 1 worker thread) ─▶ sentences ─▶ translate (pool) ─▶ TTS (asyncio loop thread) ─▶ timeline
```
* ASR runs strictly **one window at a time** (next window's start depends on the previous commit point).
* Translation + TTS of window *n* run **concurrently with ASR of window n+1**.
* Every job carries a `generation` id; seeking/opening/changing language or voice increments it; stale results are discarded. Use cancellation tokens; kill ffmpeg subprocesses on cancel.
* Never decode the whole file: use `ffmpeg -ss <start> -t <len> -i <file> -map 0:a:<track> -vn -ac 1 -ar 16000 -f f32le -` and read stdout into numpy. Memory stays bounded for 3-hour files.

### 7.2 Windows, buffer and back-pressure (R4)
* **Window length:** first window after open/seek = `startup_window_seconds` (default 20); all later windows = `buffer_seconds` (default **90**).
* **Back-pressure:** start the next window only while `ready_until − playhead < buffer_seconds` (`ready_until` = end of the contiguous region whose TTS clips are all ready). This keeps the pipeline ≈ `buffer_seconds` ahead of playback without processing the whole file.
* **Underrun:** if playhead reaches `ready_until` and the pipeline is not finished → state `BUFFERING`: pause video, show overlay "Waiting for dubbing…", resume when `ready_until − playhead ≥ resume_lookahead_seconds` (or pipeline finished).

### 7.3 Restart from the last full stop (R5)

```python
def run_window(start_t):
    length   = startup_window if first_window else buffer_seconds
    end_t    = min(start_t + length, duration)
    pcm      = extract(start_t, end_t - start_t)
    words    = asr.transcribe(pcm, language=src_lang_or_None, word_timestamps=True,
                              vad_filter=True, condition_on_previous_text=False)   # times += start_t
    sents    = group_into_sentences(words)           # see below
    last_win = end_t >= duration - 0.25

    if last_win:
        commit, next_start = sents, duration
    else:
        terminated = [s for s in sents if s.ends_with_terminator]
        if terminated:                                   # normal case
            commit     = sents[: sents.index(terminated[-1]) + 1]
            next_start = commit[-1].end                  # timestamp of the last full stop
        elif len(sents) >= 2:                            # fallback A: no full stop at all
            commit, next_start = sents[:-1], sents[-1].start
        else:                                            # fallback B: nothing usable
            commit, next_start = sents, end_t
        if next_start <= start_t + 1.0:                  # guarantee progress
            next_start = end_t
    emit(commit)                    # → translate → TTS → timeline
    return next_start               # becomes start_t of the next window
```

* The unfinished trailing text after the last full stop is **discarded** and re-recognised in the next window, so sentences are never cut in half.
* Empty/silent windows (no words) → `next_start = end_t`.
* **Terminators:** `. ? ! … । ॥ 。 ！ ？ ؟ ۔`. A `.` counts only if it is not a decimal (`3.5`), not a common abbreviation (`Mr. Dr. Mrs. e.g. i.e. vs. U.S.`), and the next word does not start with a lowercase letter.
* **Long sentences:** if a sentence is longer than `max_sentence_seconds` (default 12 s, advanced setting) split at the comma/semicolon/colon nearest the middle (use word timestamps); with no punctuation, split at the largest word gap. Each part becomes its own `DubSegment`.
* **Hallucination guards:** drop segments with `no_speech_prob > 0.6`, text that is only `[Music]`/`♪`/emoji, segments with very low `avg_logprob` and ≤ 3 words, `compression_ratio > 2.4`, and any identical sentence repeated > 3 times in a row.

### 7.4 Language detection
* `source_language = auto`: detect in the first window; lock it for the file if `language_probability ≥ 0.6`, otherwise re-detect per window and keep the majority. Store in cache metadata; user can override from the Dubbing menu (restarts pipeline).
* If detected == target and `skip_when_same_language` → toast "Audio is already in <language>", dubbing is idle for this file.

### 7.5 Translation (R6)
* `Translator.translate(texts, src, dst) -> list[str]`; batch per window, preserve order, retry with back-off, on count mismatch fall back to one-by-one. Skip when `src == dst`.
* Providers: `google` (deep-translator) default; `mymemory`; `libretranslate` (configurable URL/key). Interface allows an offline provider later.
* Translation cache: SQLite keyed by `sha1(text|src|dst|provider)`.

### 7.6 TTS (R12)
* `EdgeTTS.synthesize(text, voice, rate, pitch, volume, out_path)` using `edge_tts.Communicate(...).save(...)` (mp3). Semaphore = `tts.concurrency`; 3 retries with back-off (0.5 / 1.5 / 3 s). Handle `WSServerHandshakeError`, timeouts, SSL errors (use `certifi` bundle on Windows), proxies from env.
* Measure each clip's duration with `mutagen` → `DubSegment.clip_duration`.
* Text normalisation before TTS: strip emoji/music symbols, collapse whitespace, expand nothing else.
* TTS cache: file name = `sha1(text|voice|rate|pitch|volume).mp3`.

### 7.7 Caches (content-addressed, LRU, size-capped by `cache.max_gb`)
1. **ASR window cache** — key `(file_fingerprint, model_id, src_lang, buffer_seconds, startup_window_seconds, window_start)` → committed sentences + `next_start`. Re-opening a file with same settings gives an **almost instant start**.
2. **Translation cache** (above). 3. **TTS clip cache** (above).
Changing only the voice reuses transcript + translation and regenerates only TTS. `file_fingerprint = sha1(size + mtime + first 1 MB + last 1 MB)`. Validate cache entries on read (file exists, duration > 0); delete and regenerate corrupt ones. Settings → Cache: show size, "Clear cache".

### 7.8 Data model

```python
@dataclass
class DubSegment:
    id: int; src_start: float; src_end: float          # video timeline, seconds
    src_text: str; dst_text: str | None
    clip_path: Path | None; clip_duration: float | None
    status: Literal["pending","translated","ready","failed"]
    plan: ClipPlan | None                              # filled by SyncPlanner
```
`DubTimeline`: ordered list + `ready_until` + thread-safe `get_from(position)`; emits Qt signals `segments_ready`, `ready_until_changed`.

---

## 8. Sync engine (R7, R8, R9)

Components: `DubAudioPlayer` (plays clips) · `SyncPlanner` (pure, deterministic, unit-tested) · `SyncController` (runtime tick, 30–50 ms) · `DuckController`.

### 8.1 Dub audio output
`DubAudioPlayer` = a **second, headless mpv instance** (`video=no`, `vid=no`, `idle=yes`, `keep_open=no`, `input_default_bindings=no`). API: `play(path, tempo, volume)`, `pause()`, `resume()`, `stop()`, `is_idle`, signal `finished(seg_id)`, `set_device(name)`. Tempo uses mpv `speed` with `audio-pitch-correction=yes` (no ffmpeg `atempo` needed). The main mpv's original audio and the dub player use the same output device (selectable in Settings → Audio; list from mpv `audio-device-list`). Apply `dub.audio_offset_ms` when computing trigger times.

### 8.2 Fitting a clip into its time slot (R7)
For each sentence the **slot** is the time until the next sentence starts (silence after the sentence is usable), never shorter than the sentence's own duration. If the synthesized clip is longer than the slot, speed it up by exactly the needed ratio, capped at `dub.max_audio_speed`.

### 8.3 When it still does not fit (R8, R9)
Track `lateness` = how many seconds the dub clip would start **after** its source timestamp (it must wait for the previous clip to finish). Small lateness is tolerated (the dub simply lags a little and the lag is absorbed by natural pauses). When lateness **exceeds `sync_tolerance_seconds`**, apply `overflow_strategy` so that lateness returns to 0:
* `pause_video` — freeze the video at the sentence start until the previous clip ends, then resume and start the new clip together.
* `slow_video` — slow the video during the previous clip's span so the video arrives at the next sentence later; speed factor `r = win / (win + lateness)`, clamped to `min_video_speed`; if clamped, the remainder is handled by a short pause.
* `none` — never touch the video (dub may stay late).

### 8.4 Planner (reference algorithm)

All times below are in *video-timeline seconds at the current user speed* (`t = media_time / user_speed`); controller converts back (`media_pos = t * user_speed`). Holds/tolerance are wall-clock seconds.

```python
def plan_segments(segments, st, cfg, user_speed=1.0):
    """Incremental. st.audio_free = timeline time when the dub engine becomes free; st.prev_start = start of previous clip."""
    for i, seg in enumerate(segments):
        s = seg.src_start / user_speed
        e = seg.src_end   / user_speed
        nxt = segments[i+1].src_start / user_speed if i + 1 < len(segments) else None
        available = max(e - s, (nxt - s - 0.05)) if nxt is not None else (e - s) + 1.0
        need  = seg.clip_duration                                   # seconds at 1.0×
        tempo = 1.0 if need <= available else min(need / available, cfg.max_audio_speed)
        eff   = need / tempo                                        # wall seconds the clip occupies
        lateness = max(0.0, st.audio_free - s)
        hold, slow = 0.0, None
        if lateness > cfg.sync_tolerance and cfg.overflow_strategy != "none":
            if cfg.overflow_strategy == "pause_video":
                hold = lateness
            else:                                                   # slow_video
                win = max(0.0, s - st.prev_start)
                r = win / (win + lateness) if win > 0 else 0.0
                if r >= cfg.min_video_speed:
                    slow = Slow(from_t=st.prev_start, to_t=s, factor=r)
                else:
                    slow = Slow(from_t=st.prev_start, to_t=s, factor=cfg.min_video_speed) if win > 0 else None
                    stretched = win * (1 / cfg.min_video_speed - 1)
                    hold = max(0.0, lateness - stretched)
            lateness = 0.0                                          # corrected
        start = s + lateness
        seg.plan = ClipPlan(start=start, tempo=tempo, hold=hold, slow=slow)
        st.audio_free, st.prev_start = start + eff, start
```

Worked example (tolerance 2.0, max speed 1.30, `pause_video`): a 4.0 s slot with a 6.2 s clip → tempo 1.30 → occupies 4.77 s → overflows its slot by 0.77 s; next sentences are tolerated while cumulative lateness ≤ 2.0 s; the first sentence whose lateness would be 2.3 s gets `hold = 2.3`, video freezes 2.3 s at that sentence start and lateness resets to 0.

### 8.5 Runtime controller rules (tick 30–50 ms)
1. Read `media_pos` from mpv `time-pos`.
2. **Start a clip** when `media_pos ≥ plan.start * user_speed` (+ offset) **and** the dub engine is idle. If the engine is busy the clip waits and starts the moment the previous clip finishes (event-driven, not timer-driven).
3. **Hold:** when `media_pos` reaches the hold position, pause the main video; resume it when the dub engine becomes idle (previous clip finished) and start the pending clip at the same moment.
4. **Slow:** while `media_pos` is inside the planned slow range set main mpv `speed = user_speed * factor`; restore `user_speed` right after.
5. **Reactive safety net:** if a clip has been waiting longer than `sync_tolerance + 0.5 s` and no action was planned (real timings drifted from plan), apply the strategy immediately and replan the rest.
6. User **pause/resume** → also pause/resume the dub player and cancel pending hold timers. **Speed change** → replan with new `user_speed`; the clip currently playing is not interrupted.
7. **Seek:** stop the current clip; if the target is inside `[window_start, ready_until]` replan from the target using cached segments (skip a sentence that already started before the target) and continue; otherwise cancel in-flight work (generation++), start a new window at the target, pause video and show the loading overlay until the startup window is ready.
8. **End of file:** keep the last frame until the final clip finishes (`keep_open`), then mark finished.
9. **Ducking:** drive `DuckController` from active spans (§6.4).
10. **Captions:** show `dst_text` when a clip starts, hide when it ends (+0.3 s).

### 8.6 Failure handling inside sync
A `failed` segment is skipped; with `fallback_to_original_on_failure` the original audio is un-ducked for that span (`original_volume_during_speech` ignored there). If the network is down: state `Degraded`, video plays with original audio at normal volume, background retry every 15 s, dubbing resumes for later segments automatically.

---

## 9. Model Manager — download from a download icon (R2)

**Dialog** (also embedded in Settings → Dubbing → Model): one row per model in `MODEL_REGISTRY`; ship one entry:

```python
MODEL_REGISTRY = {
  "whisper-small": {"title": "Whisper small (multilingual)", "repo": "Systran/faster-whisper-small",
                    "approx_size_mb": 480, "format": "ctranslate2"}
}
```
Design the registry so more models (tiny/base/medium) can be added later without UI code changes; also an "Advanced → Use existing model folder…" option.

Row shows: title · size (≈ 480 MB) · status chip (*Not installed / Downloading 43 % / Installed ✓ / Corrupted*) · buttons: **⬇ Download** (icon button — this is the entry point), ⏸ Pause / ▶ Resume, ✖ Cancel, 🗑 Delete, 📂 Open folder.

**Download logic**
1. List files with `GET {hf_endpoint}/api/models/{repo}/tree/main` (name, size, `lfs.oid` sha256 when present). Never hard-code the file list.
2. Check free disk space (needs size + 10 %).
3. For each file: download `{hf_endpoint}/{repo}/resolve/main/{file}` to `<name>.part` using HTTP `Range` to **resume**; progress signals (bytes, %, speed, ETA); pause/cancel responsive within 1 s.
4. Verify size and sha256 (when `lfs.oid` is available); atomically rename to final name; retry transient errors 3× then offer "Resume".
5. Write `model.json` manifest (repo, revision, files, sizes, installed_at). On success: test-load the model in a worker thread (tiny silent clip) → status `Installed ✓`, then offer to enable dubbing.
6. `Delete` removes the folder after confirmation; if the model is in use, unload first.
7. Works behind proxies (honor `HTTP(S)_PROXY`); clear error messages (no internet, disk full, permission denied).

---

## 10. Language and Edge TTS voice selection (R6, R12)

* **Target language picker:** list shows `বাংলা (Bengali)` first, then English, Hindi, Urdu, Arabic, Spanish, French, German, Portuguese, Russian, Turkish, Japanese, Korean, Chinese and others supported by both the translator and Edge TTS. Changing it re-anchors the pipeline (§12.8).
* **Voice picker:** call `edge_tts.list_voices()`; cache the result 7 days in the cache dir; filter by locale prefix of the target language (e.g. `bn-BD`, `bn-IN`), grouped by locale, label `Name — Gender`; `Show all voices` checkbox. **Preview** button speaks an editable sample sentence in the chosen voice. Sliders for rate / pitch / volume (mapped to edge-tts strings).
* Defaults for Bangla: `bn-BD-NabanitaNeural` (female, default), `bn-BD-PradeepNeural` (male), `bn-IN-TanishaaNeural` (female), `bn-IN-BashkarNeural` (male). Changing target language picks the remembered voice for that language, else the first female voice of the first matching locale.
* Offline fallback: if `list_voices()` fails use a built-in `FALLBACK_VOICES` dict (bn, en, hi, ur, ar, es, fr, de, pt, ru, tr, ja, ko, zh with 1–2 well-known `*Neural` voices each).

---

## 11. Settings dialog (tabs)

1. **General** – language, theme, resume position, autoplay, repeat, hwdec, screenshot folder, recent files.
2. **Playback / Audio** – default volume, audio output device, audio delay, subtitle defaults.
3. **Dubbing** – enable, target/source language, **buffer seconds**, startup window, original-audio levels, dub volume, captions, same-language skip.
4. **Sync** – **max audio speed**, **overflow strategy (pause video / slow video / none)**, **mismatch threshold (seconds)**, min video speed, dub offset (ms). Each field has a one-line help text explaining the behaviour from §8.
5. **Voice** – §10.
6. **Model** – Model Manager (§9), device/compute type/beam size/threads.
7. **Translation** – provider and options.
8. **Cache & Logs** – size, clear, open folders, log level.
9. **Shortcuts** – table with editable keys, conflict detection, reset.

On first enabling dubbing show a **privacy note**: speech recognition runs locally; only the recognised **text** is sent to the translation provider and to Microsoft's Edge TTS service (internet required for dubbing).

---

## 12. Threading, errors and corner cases

1. **Threads:** Qt main thread = UI only. mpv event callbacks are marshalled to Qt via signals. ASR = single worker thread. Translation = thread pool. Edge TTS = dedicated asyncio loop thread. Shared state guarded by locks; timeline updates emitted by signals.
2. **No audio track:** dubbing disabled for that file with a toast. **Multiple audio tracks:** dub uses the currently selected track (`-map 0:a:N`); changing the track re-anchors the pipeline.
3. **Very long files:** only windows near the playhead are processed (§7.2); memory stays bounded.
4. **Offline / service errors:** §8.6; never crash, never block playback.
5. **Seek / open / settings change:** generation counter; stale results dropped; in-flight ffmpeg killed.
6. **Re-anchor (§12.8)** — changing target language, voice, rate, source language or audio track while playing: keep the clip currently playing, discard not-yet-played segments, restart the pipeline at the playhead (cached data reused where valid), no video pause unless underrun occurs.
7. **Playback speed ≠ 1:** planner uses `user_speed` (§8.4); > 2.0× suspends dubbing.
8. **Underrun & buffering** per §7.2; avoid flicker with the `resume_lookahead_seconds` hysteresis.
9. **Hallucinated / empty ASR output, music-only videos:** no dub segments → original audio plays normally (the ducking rules only act inside speech spans).
10. **Corrupt/missing cache or model files:** detect, delete, regenerate / show "Model corrupted – re-download".
11. **Disk full / permission errors:** toast + log, no crash.
12. **Bluetooth latency:** `dub.audio_offset_ms`.
13. **Shutdown:** cancel tasks, stop ffmpeg, stop both mpv instances, flush config & resume positions.
14. **Logging:** rotating log file (`INFO` default, `--debug` flag → `DEBUG`), "Open log folder" in Help menu, a **Diagnostics** dialog showing: libmpv version, ffmpeg path, model status, device (CPU/CUDA), edge-tts/translator connectivity test.
15. **CLI:** `python -m livedub [files…] [--no-dub] [--debug] [--config PATH]`.

---

## 13. Platform notes

**Ubuntu**
* GNOME runs Wayland by default; embedding mpv in a Qt widget via `wid` needs X11. In `__main__.py`, **before creating `QApplication`**, if `XDG_SESSION_TYPE == "wayland"` and `QT_QPA_PLATFORM` is unset, set `QT_QPA_PLATFORM=xcb` (runs through XWayland). `libxcb-cursor0` is required by Qt 6.5+.
* After `QApplication` is created call `locale.setlocale(locale.LC_NUMERIC, "C")` (libmpv requires it) — do this on all platforms.
* If the video area is black, fall back to `vo=x11`/`gpu` options via a Settings → Advanced "Video output" field.
* Provide `.desktop` file; icons in standard sizes.

**Windows**
* `libmpv-2.dll` in `bin/`, added to the DLL search path (§2). Use `QT_QPA_PLATFORM=windows` (default). Use `Nirmala UI` for Bangla.
* Paths via `pathlib`/`platformdirs` only; no hard-coded `/`. Optional packaging: PyInstaller spec including `bin/libmpv-2.dll`, ffmpeg from `imageio-ffmpeg`, and Qt plugins.

**Both:** CUDA is optional; if `asr.device=auto` and CUDA libs fail to load, silently fall back to CPU `int8` and show it in Diagnostics.

---

## 14. Testing and acceptance checklist

### Unit tests (pytest, no network/GUI required)
* `sentences.py`: terminator detection (decimals, abbreviations, Bangla `।`), long-sentence splitting, hallucination filters.
* `run_window` commit logic: normal case, no-full-stop fallbacks A/B, last window, silent window, progress guarantee.
* `planner.py`: table-driven cases — fits slot; needs tempo ≤ max; needs tempo > max with `pause_video`, `slow_video` (incl. clamp + remainder hold), `none`; cumulative lateness below/above tolerance; `user_speed` ≠ 1.
* `config.py`: defaults, clamping, migration, unknown keys preserved.
* `model_manager.py`: resume from `.part`, checksum failure, disk-space check (mocked HTTP).
* `cache.py`: key stability, LRU eviction, corrupt entry recovery.

### Acceptance checklist (the finished app must satisfy all)
- [ ] Runs on Ubuntu 22.04/24.04 and Windows 10/11 from the provided scripts.
- [ ] Plays common formats (mp4, mkv, webm, avi, mp3, flac, m3u8) with all features in §5 and shortcuts working.
- [ ] Dubbing is off by default; a **download icon** in Model Manager downloads the ≈ 480 MB model with progress, pause/resume, verification.
- [ ] With model configured and dubbing on, opening a video shows the loading overlay for a few seconds, then starts playing with Bangla dub.
- [ ] Defaults: buffer **90 s**, target language **Bangla**, voice `bn-BD-NabanitaNeural`; all options in §4.1 editable and persisted.
- [ ] Windows after the first are cut at the **last full stop**; no sentence is spoken twice or cut in half.
- [ ] Clips are sped up only as much as needed and never above **max audio speed**.
- [ ] When lateness exceeds the **threshold**, the chosen strategy (pause or slow) is applied and lateness resets; below threshold the video is untouched.
- [ ] Voice picker lists Edge voices for the target language, preview works, selection persists.
- [ ] Seeking inside the ready region is instant; seeking outside re-anchors with a loading state; underrun pauses with "Waiting for dubbing…" and resumes with hysteresis.
- [ ] Network loss never crashes or freezes the player; original audio is used as fallback.
- [ ] UI never freezes during model download, ASR, translation or TTS.
- [ ] Re-opening the same file with the same settings starts almost instantly (cache).
- [ ] Config, window geometry, resume positions, recent files persist across restarts.
- [ ] `pytest` passes.

---

## 15. Final deliverable format

Return: (1) short architecture overview, (2) file tree, (3) full contents of every file (one fenced block per file with its path as heading), (4) exact commands to install and run on Ubuntu and Windows, (5) `README.md` with Assumptions, Known limitations (e.g. Whisper *small* is weak for Bengali **source** speech; Edge TTS/translation need internet; first-window latency depends on CPU) and Troubleshooting (black video on Wayland, missing `libmpv`, `libxcb-cursor0`, edge-tts service errors → `pip install -U edge-tts`).
