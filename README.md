<div align="center">

<img src="docs/assets/banner.png" alt="Mimic-5: your sentences, rebuilt from everyone else's words" width="100%">

<br>

[![CI](https://github.com/5ivesaw/Mimic-5/actions/workflows/ci.yml/badge.svg)](https://github.com/5ivesaw/Mimic-5/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/5ivesaw/Mimic-5?include_prereleases&color=8b5cf6&label=release)](https://github.com/5ivesaw/Mimic-5/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-5eead4.svg)](LICENSE)
![Platforms](https://img.shields.io/badge/platforms-Linux%20%C2%B7%20Windows-a78bfa)
![Python](https://img.shields.io/badge/python-3.11%2B-fbbf24)
![No GPU](https://img.shields.io/badge/GPU-not%20needed-fb7185)

**[Download](https://github.com/5ivesaw/Mimic-5/releases)** &nbsp;·&nbsp;
**[Quick start](#-quick-start)** &nbsp;·&nbsp;
**[How it works](#-how-it-works)** &nbsp;·&nbsp;
**[Commands](#-command-line)** &nbsp;·&nbsp;
**[Limits, honestly](#-limits-honestly)**

</div>

---

## What is this?

Mimic-5 is a **real-time voice-chat ransom note**.

It quietly listens to a voice chat (Discord, a proximity-chat game, a stream, anything that comes out of your speakers),
recognises every word with timestamps, and saves each word as a tiny audio clip. Words that physically *bleed into each other*
("gonna", "what's up") are detected and kept glued together as one clip, so they never sound chopped.

Then **you type a sentence**, or hold a key and talk, and Mimic-5 stitches it together out of the clips it has collected,
in the voices of the people in the lobby, and plays it through a **virtual microphone**. Everyone hears the lobby talking.
Nobody typed anything.

> It is **not** an AI voice cloner. There is no neural text-to-speech, no GPU, no cloud and no model that
> "learns a voice". It cuts and re-arranges real recordings, the way a ransom note is cut from magazines.
> That is why it is light enough for a 2016 office laptop, and why it sounds like what it is.

<table>
<tr>
<td width="33%" valign="top">

### 🎧 Learns by listening
Always-on loopback capture, a speech-band voice detector, Vosk word timestamps, speaker clustering. Hard disk cap
(**200 MB** by default) with value-based eviction.

</td>
<td width="33%" valign="top">

### ✂️ Chain-Lock Slicer
Measures energy at every word boundary. Clean seams are cut. Bleeding seams are **locked** into one multi-word clip and
reused whole.

</td>
<td width="33%" valign="top">

### 🧵 Stitches in ~10 ms
Unit-selection search over every clip, three join costs, fades and crossfades. Missing word? It tries contractions,
homophones, synonyms and sound-alikes first.

</td>
</tr>
</table>

## ✨ Highlights

- **A small round quick-type pill.** A frameless, always-on-top text box that you can **pin** and drag anywhere. Enter speaks,
  Esc hides, ↑/↓ browse history, Tab cycles the voice mode, and a live hint tells you *which words the bank cannot say yet*
  while you type.
- **A modern desktop app** (PySide6): live level meter, activity feed, six voice modes, a searchable clip bank with pin / delete /
  export, per-voice management, guided setup, dark and light themes, tray icon.
- **Six voice modes:** `natural`, `mimic` (one person), `chaos`, `low`, `high`, `random`.
- **Half-duplex by design:** while it speaks it stops listening, so it never learns from itself.
- **Slightly 8-bit on purpose.** Clips are stored as µ-law at 12 kHz by default (about 4× smaller than 16-bit audio)
  and that crunch hides most splice seams.
- **Starter pack** for an empty lobby: record about 160 basic words once, and Mimic-5 always has something to say.
- **Works with anything.** The universal path is a *virtual microphone*, so any game or app that has a microphone setting works.
  A tiny UDP text protocol on `127.0.0.1` lets mods, Stream Decks and scripts drive it too.
- **Push-to-talk puppet mode:** talk into your real mic and your words are re-spoken in other people's voices.
- **English first, any language possible:** the speech model is just a folder (`mimic5 models fetch --url … --as de`).
- **Linux and Windows**, GUI and CLI, one folder, no installer, no admin rights.

<!-- screenshots:start -->
<!-- screenshots:end -->

## 🚀 Quick start

### Linux (Ubuntu, Pop!\_OS, Debian, Fedora, Arch, …)

```bash
# 1. Download the .tar.gz from the Releases page, then:
tar xzf Mimic-5-*-Linux-x64.tar.gz && cd Mimic-5-*-Linux-x64
./install.sh                       # menu entry + `mimic5` command, no root needed
mimic5-gui                         # or find "Mimic-5" in your app menu
```

You need PulseAudio or PipeWire (`pactl`; on Pop!\_OS and Ubuntu it is already there) and, on X11 sessions,
`sudo apt install libxcb-cursor0`. Mimic-5 creates its own virtual microphone called **"Mimic-5 Microphone"** when it starts.

### Windows 10 / 11

1. Download and unzip `Mimic-5-…-Windows-x64.zip`.
2. Install the free [VB-CABLE](https://vb-audio.com/Cable/) virtual microphone **once** (two minutes, step-by-step in
   `first-run-vbcable.md`). Mimic-5 never installs drivers behind your back.
3. Run `mimic5-gui.exe`. (SmartScreen warns about unsigned apps: *More info → Run anyway*.)

### Then, in Discord or your game

| | |
|---|---|
| **Microphone / input device** | Linux: **Mimic-5 Microphone** &nbsp;·&nbsp; Windows: **CABLE Output (VB-Audio Virtual Cable)** |
| **What you hear** | leave it as it is, Mimic-5 listens to your normal speakers or headphones |
| **Discord noise suppression** | set it to *None*, it can eat a stitched voice |

### The 60-second tour

1. Open Mimic-5 and join a voice chat. The **Home** page level meter moves and the activity feed fills with
   `● voice 2: "there is someone behind you"  +5`.
2. Press **Ctrl+Alt+Space** (or click **Quick type**) to bring up the round pill. Type, press **Enter**.
3. Everyone hears the lobby say it. The toast under the pill shows how much was said with exact words
   (`80% exact · 1.9 s · 8 ms`) and which words it had to skip.

No lobby yet? `mimic5 demo` fills a throw-away profile with synthetic voices so you can try everything first.

### From source

```bash
git clone https://github.com/5ivesaw/Mimic-5 && cd Mimic-5
python -m venv .venv && . .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -e ".[all]"                              # core is numpy-only; extras add Vosk, the GUI, audio, hotkeys
mimic5 models fetch en                               # the 40 MB English speech model
mimic5 doctor                                        # what works on this machine, what is missing and why
mimic5                                               # open the app
python -m mimic5 selftest                            # full pipeline on synthetic voices, no hardware needed
```

## 🧠 How it works

```mermaid
flowchart LR
    A["Voice chat audio<br/>(your speakers, loopback)"] --> B["VAD<br/>speech-band gate"]
    B --> C["Vosk<br/>words + timestamps"]
    C --> D["Chain-Lock Slicer<br/>clean vs bleeding seams"]
    D --> E[("Clip bank<br/>SQLite index + µ-law log<br/>hard 200 MB cap")]
    T["You type<br/>or push-to-talk"] --> F["Lexicon<br/>contractions, homophones,<br/>synonyms, sound-alikes"]
    F --> G["Unit-selection planner<br/>Viterbi over candidate clips"]
    E --> G
    G --> H["Stitcher<br/>level-match, fades, crossfades"]
    H --> I["Virtual microphone"]
    I --> J["Discord / your game"]
    H -. "mutes listening<br/>while speaking" .-> B
```

**1. Hear.** Audio is captured as mono 16 kHz. A voice-activity detector watches the 300-3400 Hz band against a tracked
noise floor and cuts utterances with pre-roll, hang time and a forced split at the quietest moment if someone talks for too long.

**2. Recognise.** Vosk (small English model, CPU only, offline) returns every word with start/end times and confidence.
Speaker identity comes from Vosk x-vectors when the speaker model is installed, otherwise from a pitch + MFCC fingerprint.

**3. Slice: the Chain-Lock.** For every word boundary, Mimic-5 finds the energy minimum within ±40 ms, then measures how deep
the dip is and how long the pause lasts.

| Seam | Rule | What happens |
|---|---|---|
| **Clean** | pause ≥ 25 ms with a deep dip, or an almost-silent dip (a stop closure like *p, t, k*) | cut here |
| **Bleeding** | the sound runs through the boundary (*"gonna"*, *"what's up"*, *"I'm"*) | **lock** both words into one phrase clip (up to 4 words, split at the least-bad seam) |

Soft consonants (*th, f, h*) look like silence to an energy meter, so cuts are clamped to the recogniser's word bounds.
Single words are *also* cut out of locked phrases as a lower-priority fallback.

**4. Store.** Clips live in an append-only, 4 MiB-segmented audio log plus a SQLite (WAL) index. Each word or phrase keeps up to five
variants with a voice-diversity bonus. When the disk cap is hit, the lowest-value *unpinned* clips go first (value = quality, recency,
uses, rarity). Pin a clip or a whole voice to keep it forever. After a crash, rows whose bytes are missing are dropped on startup.

**5. Plan.** Your text is normalised (numbers → words, contractions both ways) and searched with a Viterbi pass over a lattice of
candidate spans. Cost = how well the clip matches the target + how bad the join is + the voice-mode cost. Two clips that were neighbours in
the original recording join **for free**, so a recorded phrase is replayed exactly as spoken.

**6. Stitch.** Each clip is level-matched, then butted together as spoken (natural neighbours), separated by a short gap (clean edges) or
crossfaded (ragged edges). The result goes to the virtual microphone while listening is muted, with a 120 ms cooldown afterwards.

> Deeper dive with all the numbers: **[docs/how-it-works.md](docs/how-it-works.md)**.

## 🎛 Voice modes

| Mode | What it does |
|---|---|
| `natural` | The best stitch from everyone. Switches voice only when it has to. |
| `mimic` | Sticks to **one person** (the last speaker, or the voice you pick). Falls back to others only for words that person never said. |
| `chaos` | Hops to a different voice on almost every word. |
| `low` / `high` | Prefers the deepest / highest voices in the lobby (voices below about 135 Hz / above about 175 Hz score best; both are configurable). |
| `random` | Adds dice to the choice: unpredictable, still understandable. |

Switch from the pill (Tab), the Home page, the tray menu, or `mimic5 mode chaos`.

## ⌨️ Command line

`mimic5` with no arguments opens the app. Everything else is scriptable.

```bash
mimic5 daemon                          # run headless: listen, learn, wait for commands
mimic5 say "hello there everyone"      # speak (through the running app or daemon)
mimic5 say --mode mimic --speaker "voice 2" "i am voice two"
mimic5 quick                           # toggle the pill, bind this to a key (see Wayland below)
mimic5 mode chaos                      # natural | mimic | chaos | low | high | random
mimic5 ptt down / ptt up               # push-to-talk puppet mode through your real mic
mimic5 interrupt                       # stop talking right now
mimic5 pause / resume                  # stop / start learning (speaking keeps working)
mimic5 render "hi" -o hi.wav           # stitch offline into a WAV, no daemon needed

mimic5 stats                           # bank size, voices, counters, last speak latency
mimic5 bank list -q "hello"            # search clips        (also: voices, pin, rename, forget, export, vacuum)
mimic5 ingest talk.wav --speaker bob   # learn from a recording you already have
mimic5 ingest --starter me.wav         # your recording of `mimic5 starter words`: the fallback pack
mimic5 inspect talk.wav                # see where the slicer would cut (clean vs bleeding)

mimic5 doctor                          # audio, models, GUI toolkit: what works, what does not, why
mimic5 devices                         # list audio devices
mimic5 models fetch en                 # download models: en | spk | semantic | --url … --as de
mimic5 config show                     # every setting, with comments (config init / path / set)
mimic5 selftest                        # the whole pipeline on synthetic voices
```

Profiles keep separate banks for separate friend groups: `mimic5 --profile friends-vc daemon`.

## 🖥 Platform notes

<details>
<summary><b>Linux: PulseAudio / PipeWire, X11 / Wayland (Pop!_OS COSMIC, GNOME, KDE)</b></summary>

- Audio goes through `pactl`, `parec` and `pacat`, so it works on PulseAudio and on PipeWire (via `pipewire-pulse`).
  On start Mimic-5 creates a null sink plus a remapped source, so apps see a real microphone called **Mimic-5 Microphone**.
  On exit it removes them again (`audio.keep_virtual_devices = true` keeps them).
- To also hear Mimic-5 in your own headphones: `audio.monitor_self = true`.
- **Wayland forbids global hotkeys and "always on top" requests.** Two consequences:
  1. The built-in `Ctrl+Alt+Space` hotkey works on X11 and Windows only. On Wayland, bind a shortcut in your desktop's keyboard-shortcut
     settings (COSMIC, GNOME and KDE all have a *custom shortcut* section) to the command `mimic5 quick`.
  2. A compositor may place the pill under a fullscreen window. **Pin** keeps it open, and games in *borderless windowed* mode work best.
- If Qt complains about the `xcb` plugin: `sudo apt install libxcb-cursor0`.
</details>

<details>
<summary><b>Windows 10 / 11: WASAPI loopback + VB-CABLE</b></summary>

- Listening uses WASAPI loopback of your default output device. Speaking goes into **CABLE Input**; Discord reads **CABLE Output**.
- Install VB-CABLE once: see `first-run-vbcable.md` inside the zip (or [packaging/windows](packaging/windows/first-run-vbcable.md)).
- Exclusive-fullscreen games hide every other window, including the pill. Use borderless windowed mode.
- Builds are not code-signed, so SmartScreen shows a warning once.
</details>

<details>
<summary><b>macOS</b></summary>

Not a supported platform: nothing here has been run on a Mac. The code has a `soundcard` + BlackHole path that may work.
Treat it as a starting point; patches are welcome.
</details>

## 🎮 Games and other programs

The universal route needs no cooperation from the game: pick **Mimic-5 Microphone** (or **CABLE Output**) as the microphone.

For a tighter integration, Mimic-5 listens on a **UDP control port** on `127.0.0.1:47770`. One datagram is one command and the reply is one JSON datagram.
Plain text is spoken as is, so a game mod only needs a UDP socket:

```text
hello i am really human            ->  speaks it
say hello there                    ->  same, explicit
mode chaos | speaker bob | stats | ping | interrupt | ptt down | ptt up | pill toggle | pause | resume | show | quit
{"cmd":"say","text":"hi","mode":"mimic","speaker":"voice 2","token":"…"}
```

```python
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.sendto(b"watch your back", ("127.0.0.1", 47770))
```

- Set `control.token` in the config if other programs on your machine must not be able to make you talk. The socket is loopback-only and rate-limited.
- **Chat-to-voice bridge:** `mimic5 bridge latest.log --pattern "<(?P<name>\\w+)> (?P<text>.*)"` follows a log file and speaks every line that matches
  (for example Minecraft's `logs/latest.log`) and `… | mimic5 bridge stdin` does the same from a pipe.
- A native in-game mod is **not** included. The protocol above is all it would need; see [docs/integrations.md](docs/integrations.md).

## ⚙️ Configuration

Everything has a sane default; `mimic5 config init` writes a commented `config.toml`, `mimic5 config path` tells you where.
Highlights:

| Setting | Default | |
|---|---|---|
| `storage.cap_mb` | `200` | Hard ceiling for audio on disk |
| `storage.format` | `mulaw12k` | `pcm16k` · `mulaw16k` · `mulaw12k` · `mulaw8k` (µ-law = slightly crunchy, 2-4× smaller) |
| `storage.slots_per_text` | `5` | Variants kept per word / phrase |
| `planner.mode` | `natural` | Starting voice mode |
| `planner.substitute` | `true` | Allow contractions, homophones, synonyms, sound-alikes for missing words |
| `slicer.max_chain` | `4` | Longest locked phrase, in words |
| `audio.monitor_self` | `false` | Also play Mimic-5's voice in your headphones (Linux) |
| `asr.model` | `default-en` | Folder under the models directory (or an absolute path), so another language is just another folder |
| `control.port` / `control.token` | `47770` / empty | UDP control channel |
| `ui.pill_hotkey` | `ctrl+alt+space` | Global hotkey for the pill (X11 / Windows) |

## 🔬 What has actually been tested

Honesty matters more than hype here, so this is the real state of the project:

- **Core engine, CLI, control protocol: tested.** `pytest` and `mimic5 selftest` run the whole pipeline (VAD → slicer → store → planner →
  synth → playback → UDP control → restart persistence) on **synthetic formant voices with known word timings**, on Linux and Windows
  in CI. On a small 2-core CI-class machine: ~20 ms to learn an utterance, 5-10 ms to plan + render a sentence, ~0.3 MB for 27 s of clips.
  (The latency figure excludes audio-device buffering.)
- **Desktop app, Vosk and the packaged builds are exercised by CI** (Qt off-screen UI tests, real Vosk model, PyInstaller smoke tests of the
  frozen executable), not by hand on every platform.
- **Real human voices over a real Discord call:** this is the part only you can judge. The engine is designed around it, but expect to tune it:
  recognition accuracy depends on the Vosk model and the audio quality, and seam quality depends on how people talk.
  [Open an issue](https://github.com/5ivesaw/Mimic-5/issues) with what you hear (`mimic5 inspect your.wav` shows where it cut).

## ⚠️ Limits, honestly

- **It sounds like a ransom note.** Stitched real speech is intelligible and unmistakably *them*, but the rhythm and intonation are not natural.
  That is the effect, and also the ceiling. It will never say a sentence smoothly in a voice that has never said those words.
- **It can only say what it has heard** (plus stand-ins). A fresh lobby needs a few minutes of talking first; the starter pack covers the very basics.
- **Recognition errors become clip errors.** If Vosk hears "wreck a nice beach", the bank contains that. Low-confidence words are dropped (`asr.min_word_conf`).
- **Overlapping speakers** are recognised as one blur and usually skipped by the confidence filter.
- **Mixed game audio** (music, effects under the voices) reduces recognition quality. Voice-only channels work best.
- Wayland and exclusive-fullscreen limits are described above. They are properties of those environments, not bugs.

## 🧭 Responsible use

Mimic-5 keeps short clips of other people's voices on your disk and plays them back. Use it where everyone involved knows and is happy about it:
pranks among friends, streams, art projects, accessibility experiments, game jams. **Check the rules of the service or game you use it in**,
**never use it to deceive, impersonate or harass anyone**, and delete a person's clips on request (`mimic5 bank forget "voice 2"`).
The bank is local only: nothing is ever uploaded.

## 🛠 Development

```bash
pip install -e ".[all,dev]"
ruff check src tests                  # lint (CI runs the same)
pytest -m "not integration and not gui"   # core tests, no extras needed
pytest -m "integration or gui"            # Vosk + Qt off-screen (needs the extras and the models)
python scripts/make_icons.py          # regenerate logo, icons, banner, social preview
```

```text
src/mimic5/
  codec.py  dsp.py  vad.py  speakers.py  asr.py  align.py   signal side: µ-law, envelopes, VAD, Vosk wrapper
  slicer.py  store.py  lexicon.py  planner.py  synth.py       the Chain-Lock Slicer, clip bank, unit selection, stitching
  audio.py  engine.py  control.py  ingest.py                  PulseAudio / WASAPI backends, the threaded engine, UDP control
  cli.py  selftest.py  voicegen.py                            commands, end-to-end self-test, synthetic voices
  gui/                                                        PySide6 app: window, pages, round pill, tray (logic.py is Qt-free)
  assets/                                                     logo, icon.png / icon.ico
packaging/                                                    PyInstaller spec, Linux installer, Windows notes
.github/workflows/                                            ci.yml (lint, tests, selftest, Vosk + Qt) and release.yml (builds + publishes)
```

Releases are built by GitHub Actions: push a tag like `v0.1.0` and `release.yml` builds Linux (Ubuntu 22.04, so it runs on older glibc) and Windows
bundles with PyInstaller, smoke-tests the frozen executables, and publishes them with checksums.
Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## 📄 License

[MIT](LICENSE) © 2026 5ivesaw. Vosk models are Apache-2.0 and are downloaded separately; VB-CABLE is a separate product by VB-Audio.

<div align="center">
<br>
<img src="src/mimic5/assets/icon.png" width="72" alt="">
<br>
<sub>Mimic-5 · made out of other people's words</sub>
</div>

## v0.1.1 — Keep recorded voices across sessions (permanent-library mode)

Mimic-5 now **keeps every distinct saved clip by default**. This fixes two
unexpected ways words could disappear even with `retention_days = 0`:
previously, the 200 MB cap automatically evicted clips, and collecting a sixth
variant of the same word could replace an older recording. In v0.1.1 both
limits are **disabled by default**:

```toml
[storage]
cap_mb = 0           # unlimited; never evict for space
slots_per_text = 0   # never replace existing variants
retention_days = 0   # never expire by age
format = "pcm16k"    # preserve word audio quality
backup_interval_minutes = 60
backup_keep = 3      # rotate backup archives, not your saved clips
```

`0` means unlimited for the first three options. Existing installations
keep their old config until you migrate it, so **run
`scripts/upgrade_existing_install.sh` after extracting the new archive**. The
upgrader makes a full pre-upgrade copy of your existing profiles and
configuration in `~/Documents/Mimic-5-Backups/` before modifying the installed
program; it leaves your existing word bank and external Vosk model intact.

All recordings continue to live under
`~/.local/share/mimic5/profiles/<profile>/` on Linux, not inside the installed
Python package, so updating the app does not replace the database. New clips
are stored as 16 kHz PCM; old compressed clips remain readable.

**Automatic snapshots:** while the engine runs, it periodically writes a
consistent `.tar.gz` snapshot of `clips.db` plus its audio segments under
`~/.local/share/mimic5/backups/<profile>/`. The first snapshot happens after
approximately one minute; subsequent ones are hourly by default. You can also
click **Setup → Back up saved voices now** or, after closing the GUI, run:

```bash
mimic5 bank backup "$HOME/Documents/Mimic-5-Backups"
```

To recover from a backup, **quit Mimic-5 first** and extract the archive into
a new folder to inspect it. The archive contains `clips.db` and `audio/`;
restore these as a pair into the correct profile directory after making a copy
of any current profile. Do not merge mismatched audio segments and databases.

**Important limitations:** unlimited retention requires real disk space;
recording will stop accepting new clips when less than 64 MB of space remains,
rather than deleting existing clips. A failing/erased drive can still destroy
local recordings, so copy a backup archive to a separate drive as well. The
user can still intentionally delete clips, clear the bank or forget a voice.
Keep consented voice recordings private and obtain permission to retain/reuse
recognizable voice samples.

## v0.1.1 — Playback, recognition and safer reconstruction defaults

- Mimic mode now stays within one speaker by default; substitutes and silent
  missing-word skips are disabled by default.
- Audio self-monitoring is on by default, so both local headphones and the
  virtual microphone receive the same generated voice when configured
  correctly. The Linux backend now checks for its *specific* loopback rather
  than silently treating unrelated loopbacks as a reason to skip monitoring.
- The ASR resolver can reuse the Vosk L-Graph model already downloaded for
  VoxSplice when the user has not selected another model. No extra Vosk
  download is required for that configuration.
- For existing installations, the upgrade script persists these settings in
  `~/.config/mimic5/config.toml`; rebuilding the app alone won't reset them.

This release improves retention and configuration; it does **not** prove that
recognition or slicing is accurate on noisy game chats. Validate individual
clips using authorized reference recordings before trusting synthesized speech.

## v0.1.2 — Instant Voice-Only Echo (`latest_clip.wav`), Faster Transcription, Live UI, High-Contrast Theme & Smooth Splicing

- **Instant Echo (`latest_clip.wav`) without waiting for Vosk:** As soon as VAD detects that a speaker finished talking, Mimic-5 immediately strips leading/trailing silence, compacts dead internal pauses (>140 ms) down to short natural breaths, filters out rumble, and saves a clean voice-only `latest_clip.wav` **before** Vosk transcription runs. Trigger it anytime via the **Echo last clip** button (Sidebar, Home, Say, Quick-Type Pill, Tray), `Ctrl+E`, or `mimic5 echo` (`echo` UDP command).
- **Faster Transcription & Live Bank Updates:** Snappier VAD hang time (`280 ms` vs `420 ms`), persistent Kaldi recognizer reuse with silence pre-trimming in `VoskASR`, immediate SQLite commits on every learned utterance, and live real-time refreshes on the **Bank**, **Home**, **Say**, and **Pill** views without losing table selection or scroll position.
- **Multi-Dimensional Acoustic Variant Matching:** When multiple variants of a word exist in your permanent bank (e.g., `"hey"` + several `"there"` clips), the Viterbi planner now evaluates up to 24 candidates per span and scores join compatibility across **pitch (F0) contour**, **vocal effort / loudness (RMS dB)**, **spectral timbre / centroid**, **speaking rate / syllable duration**, **same-utterance acoustic room match**, and **seam cleanliness**.
- **Anti-Cutoff Syllable Smoothing & Phase-Locked Crossfades:** Word clips use raised-cosine onsets, natural exponential/cosine syllable release tails (`smooth_word_edges`), pitch-period phase-aligned equal-power crossfades (`phase_aligned_crossfade`), and speech-presence clarity polish (`polish_speech`) so cut words never stop dead or click in fast gaming situations.
- **Full-Duration Self-Broadcast Guard:** Playback holds half-duplex muting across the entire physical duration of the audio buffer plus a 280 ms PipeWire/PulseAudio loopback drain cooldown, drains capture pipes while muted, and rejects any delayed acoustic echo matching recent broadcasts.
- **High-Contrast Readable Theme:** Redesigned Dark and Light palettes and QSS styling with high-contrast slate surfaces, visible borders, and crisp typography so every control, table, hint, and input is effortless to read.

## v0.1.3 — Selective Engineering Merge: Permanent Library Integrity, Multi-Tier Phonetic Fallback, Adaptive Splicing & Instant Echo

Mimic-5 v0.1.3 merges and improves the strongest features from both independent v0.1.2 implementations:

1. **Zero-Data-Loss Permanent Voice Bank & Optional Managed Mode (`store.py`, `upgrade_existing_install.sh`)**:
   - **Permanent mode is the default** (`storage.policy = "permanent"`, `cap_mb = 0`, `slots_per_text = 0`, `retention_days = 0`, `format = "pcm16k"`).
   - Old `mulaw12k` clips remain decodable in-place alongside new `pcm16k` recordings without destructive conversion.
   - Database rows whose audio segments are temporarily missing are preserved (`unavailable_clips`) rather than deleted, and can be relinked/recovered via `mimic5 bank repair` or the **Repair missing audio** button in the GUI.
   - `migrate_library()` creates a WAL-consistent SQLite backup before touching the database, verifies post-migration row counts and sample clip decoding, and automatically rolls back on any failure.
   - **Optional Managed Storage Mode** with dry-run deletion preview (`mimic5 bank preview-cleanup` / **Setup → Preview proposed deletions**) and explicit confirmation before enabling automatic cleanup.
   - **Session & Backup Management:** Inspect or delete individual capture sessions (`mimic5 bank sessions` / `delete-session` or **Bank → Capture Sessions**), verify backups (`mimic5 bank verify-backup`), and restore backups safely (`mimic5 bank restore`).
2. **6-Tier Missing-Word Fallback & Adaptive Phoneme-Aware Splicing (`lexicon.py`, `planner.py`, `synth.py`, `dsp.py`)**:
   - Reconstructs missing words in priority order: (1) Exact word/phrase, (2) Contraction/homophone (`exact_equivalents`), (3) Zero-crossing subword slice from a longer recorded word (`subword_sources` + `extract_subword_slice`), (4) Compound syllable split (`syllable_decomposition`), (5) Phoneme-skeleton match (`phoneme_key`), (6) Closest recorded sound (`closest_recorded_sound`), with explicit `wanted ≈ played` reporting and an **Accurate vs Approximate** toggle.
   - Combines 4D acoustic-bucket candidate pruning (`_prune`) with 7D acoustic/prosodic join scoring and consonant-preserving joins (`is_consonant_edge` + single equal-power `phase_aligned_crossfade` + `smooth_word_edges` + `polish_speech`).
3. **Instant `latest_clip.wav` Echo, L-Graph Reuse & Stage Latency Diagnostics (`engine.py`, `asr.py`, `audio.py`)**:
   - Saves trimmed `latest_clip.wav` atomically before Vosk transcription starts, reuses your existing `~/.local/share/voxsplice/models/vosk-lgraph-en/vosk-model-en-us-0.22-lgraph` model first with a persistent `KaldiRecognizer`, blocks self-capture of `mimic5_source`/`mimic5_mic`, prevents duplicate `module-loopback` instances, and exposes per-stage latency diagnostics (`echo_ready_ms`, `asr_ms`, `align_slice_ms`, `db_commit_ms`, `ui_refresh_ms`).
   - Detailed migration and rollback guide: **[docs/migration-and-rollback.md](docs/migration-and-rollback.md)** · Full changelog: **[CHANGELOG.md](CHANGELOG.md)**.
