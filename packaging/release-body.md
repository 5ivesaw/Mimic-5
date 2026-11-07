## Mimic-5

**Your sentences, rebuilt from everyone else's words.** Mimic-5 listens to a voice chat, cuts the words people say
into tiny clips, glues together the ones that bleed into each other, and speaks what *you* type by stitching those clips
back together, through a virtual microphone. No voice-cloning model, no GPU, one folder.

### Download

| Platform | File | Needs |
|---|---|---|
| **Linux** (Ubuntu / Pop!_OS / Debian / Fedora / Arch, x86-64) | `Mimic-5-<version>-Linux-x64.tar.gz` | PulseAudio or PipeWire (`pactl`), `libxcb-cursor0` on X11 |
| **Windows 10 / 11** (x86-64) | `Mimic-5-<version>-Windows-x64.zip` | the free [VB-CABLE](https://vb-audio.com/Cable/) virtual microphone |

Verify a download with `SHA256SUMS`.

### Install

**Linux**
```bash
tar xzf Mimic-5-*-Linux-x64.tar.gz && cd Mimic-5-*-Linux-x64
./install.sh          # menu entry + `mimic5` command, no root needed
mimic5-gui
```

**Windows**: unzip, read `README-WINDOWS.txt` (two minutes: install the cable once), run `mimic5-gui.exe`.

In Discord or your game, pick the microphone **Mimic-5 Microphone** (Linux) or **CABLE Output** (Windows).

### Good to know

* The English speech model (Vosk, small) is bundled; everything runs offline on the CPU.
* Builds are not code-signed. Windows SmartScreen shows a warning: *More info -> Run anyway*.
* Be kind: only record people who know about it, follow the rules of the game or service, never deceive or harass.

The full documentation is in the [README](https://github.com/5ivesaw/Mimic-5#readme).

---
