"""Audio devices: listen to what you hear, talk through a virtual microphone.

Three backends share one tiny interface:

* ``PulseBackend``     Linux (PulseAudio *and* PipeWire, through its pulse layer). Uses the
                       stock ``pactl`` / ``parec`` / ``pacat`` tools, so there is nothing to
                       compile and no Python audio library to bundle. It creates a virtual
                       microphone on start and removes it on exit.
* ``SoundCardBackend`` Windows / macOS via the ``soundcard`` package (WASAPI loopback for
                       listening; a virtual cable such as VB-Cable for speaking).
* ``MemoryBackend``    No hardware: used by tests, ``mimic5 ingest`` and ``mimic5 render``.

Capture is always mono float32 at 16 kHz (what the recogniser wants); output is mono
float32 at ``audio.output_rate``.
"""

from __future__ import annotations

from dataclasses import dataclass
import queue
import re
import shutil
import subprocess
import sys
import threading

import numpy as np

from mimic5.codec import StreamResampler, f32_to_i16
from mimic5.config import AudioCfg

CAPTURE_RATE = 16000
VIRTUAL_SINK = "mimic5_mic"
VIRTUAL_SOURCE = "mimic5_source"
VIRTUAL_LABEL = "Mimic-5 Microphone"
CABLE_HINTS = ("cable input", "blackhole", "voicemeeter input", "vb-audio", "virtual cable")


class AudioError(RuntimeError):
    pass


class CaptureStream:
    def read(self) -> np.ndarray | None:  # blocking; None when the stream ended
        raise NotImplementedError

    def close(self) -> None:
        pass


class OutputStream:
    def write(self, x: np.ndarray) -> None:  # blocking, paced to real time by the device
        raise NotImplementedError

    def close(self) -> None:
        pass


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    critical: bool = False


class Backend:
    name = "none"

    def __init__(self, cfg: AudioCfg):
        self.cfg = cfg

    def setup(self) -> list[str]:
        """Create virtual devices. Returns human-readable notes."""
        return []

    def teardown(self) -> None:
        pass

    def devices(self) -> dict[str, list[str]]:
        return {"sources": [], "sinks": []}

    def open_capture(self, which: str = "loopback", rate: int = CAPTURE_RATE, block_ms: int = 20) -> CaptureStream:
        raise AudioError(f"the '{self.name}' backend cannot capture audio")

    def open_output(self, rate: int) -> OutputStream:
        raise AudioError(f"the '{self.name}' backend cannot play audio")

    def virtual_mic_hint(self) -> str:
        return ""

    def checks(self) -> list[Check]:
        return []

    def verify_routing(self) -> dict:
        return {
            "backend": self.name,
            "virtual_mic": self.cfg.create_virtual_devices,
            "monitor_self": self.cfg.monitor_self,
            "self_capture_blocked": True,
            "ok": True,
        }


# --------------------------------------------------------------------------- Linux: PulseAudio / PipeWire


def _run(cmd: list[str], timeout: float = 6.0) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise AudioError((r.stderr or r.stdout or f"{cmd[0]} failed").strip())
    return r.stdout.strip()


class _PipeCapture(CaptureStream):
    def __init__(self, cmd: list[str], block: int):
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.block = block * 2
        self._rest = b""

    def read(self) -> np.ndarray | None:
        out = self._rest
        while len(out) < self.block:
            chunk = self.proc.stdout.read(self.block - len(out))
            if not chunk:
                return None
            out += chunk
        self._rest = b""
        if len(out) % 2:
            self._rest, out = out[-1:], out[:-1]
        return np.frombuffer(out, "<i2").astype(np.float32) / 32768.0

    def close(self) -> None:
        try:
            self.proc.terminate()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


class _PipeOutput(OutputStream):
    def __init__(self, cmd: list[str]):
        self.cmd = cmd
        self.proc: subprocess.Popen | None = None
        self._open()

    def _open(self) -> None:
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    def write(self, x: np.ndarray) -> None:
        data = f32_to_i16(x).astype("<i2").tobytes()
        for attempt in (0, 1):
            try:
                if self.proc is None or self.proc.poll() is not None:
                    self._open()
                self.proc.stdin.write(data)
                return
            except (BrokenPipeError, OSError):
                if attempt:
                    raise AudioError("lost the connection to the audio server (pacat)") from None
                self._open()

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            self.proc = None


class PulseBackend(Backend):
    name = "pulse"

    @staticmethod
    def available() -> bool:
        return sys.platform.startswith("linux") and all(shutil.which(t) for t in ("pactl", "parec", "pacat"))

    def __init__(self, cfg: AudioCfg):
        super().__init__(cfg)
        self._loaded: list[str] = []

    # -- helpers
    def _modules(self) -> str:
        return _run(["pactl", "list", "short", "modules"])

    def default_sink(self) -> str:
        try:
            return _run(["pactl", "get-default-sink"])
        except AudioError:
            info = _run(["pactl", "info"])
            m = re.search(r"Default Sink:\s*(\S+)", info)
            if not m:
                raise AudioError("no default audio output found") from None
            return m.group(1)

    def setup(self) -> list[str]:
        notes: list[str] = []
        if not self.cfg.create_virtual_devices:
            return notes
        mods = self._modules()
        if VIRTUAL_SINK not in mods:
            self._loaded.append(_run(["pactl", "load-module", "module-null-sink", f"sink_name={VIRTUAL_SINK}",
                                      f"sink_properties=device.description={VIRTUAL_LABEL.replace(' ', '-')}-Sink"]))
            notes.append("created virtual output 'mimic5_mic'")
        if VIRTUAL_SOURCE not in mods:
            # a remapped *source* shows up as a real microphone; games and Discord hide plain monitors
            self._loaded.append(_run(["pactl", "load-module", "module-remap-source", f"master={VIRTUAL_SINK}.monitor",
                                      f"source_name={VIRTUAL_SOURCE}",
                                      f"source_properties=device.description={VIRTUAL_LABEL.replace(' ', '-')}"]))
            notes.append(f"created virtual microphone '{VIRTUAL_LABEL}'")
        # Identify our own loopback by its exact source, not merely the existence
        # of an unrelated PipeWire loopback. Never make a second monitor of our mic.
        ours = any("module-loopback" in line and f"source={VIRTUAL_SINK}.monitor" in line
                   for line in mods.splitlines())
        if self.cfg.monitor_self and not ours:
            try:
                sink = self.default_sink()
                if sink == VIRTUAL_SINK:
                    notes.append("monitoring unavailable: default output is Mimic-5; select real headphones")
                else:
                    self._loaded.append(_run(["pactl", "load-module", "module-loopback",
                                              f"source={VIRTUAL_SINK}.monitor", f"sink={sink}", "latency_msec=80"]))
                    notes.append("monitoring: the same audio goes to your headphones and Mimic-5 microphone")
            except AudioError as exc:
                notes.append(f"could not enable self-monitoring: {exc}")
        return notes

    def teardown(self) -> None:
        if self.cfg.keep_virtual_devices:
            return
        for m in reversed(self._loaded):
            try:
                _run(["pactl", "unload-module", m])
            except AudioError:
                pass
        self._loaded.clear()

    def devices(self) -> dict[str, list[str]]:
        def names(kind: str) -> list[str]:
            return [ln.split("\t")[1] for ln in _run(["pactl", "list", "short", kind]).splitlines() if "\t" in ln]

        return {"sources": names("sources"), "sinks": names("sinks")}

    def virtual_mic_hint(self) -> str:
        return f"In Discord / your game choose the microphone called '{VIRTUAL_LABEL}'."

    def _source_for(self, which: str) -> str:
        if which == "mic":
            return self.cfg.mic_source if self.cfg.mic_source != "auto" else "@DEFAULT_SOURCE@"
        if self.cfg.capture_source != "auto":
            choice = self.cfg.capture_source
            if choice in (VIRTUAL_SOURCE, VIRTUAL_SINK, f"{VIRTUAL_SINK}.monitor"):
                raise AudioError("Cannot capture Mimic-5's own output; choose a physical output monitor")
            return choice
        sink = self.default_sink()
        if sink == VIRTUAL_SINK:
            raise AudioError("your default output is the Mimic-5 virtual device; pick your headphones as the default output")
        return f"{sink}.monitor"

    def open_capture(self, which: str = "loopback", rate: int = CAPTURE_RATE, block_ms: int = 20) -> CaptureStream:
        src = self._source_for(which)
        cmd = ["parec", f"--device={src}", "--format=s16le", f"--rate={rate}", "--channels=1", "--latency-msec=30",
               "--client-name=Mimic-5", "--stream-name=listen" if which == "loopback" else "--stream-name=puppet-mic"]
        return _PipeCapture(cmd, rate * block_ms // 1000)

    def open_output(self, rate: int) -> OutputStream:
        sink = VIRTUAL_SINK if self.cfg.output_sink == "auto" else self.cfg.output_sink
        cmd = ["pacat", "--playback", f"--device={sink}", "--format=s16le", f"--rate={rate}", "--channels=1",
               "--latency-msec=40", "--client-name=Mimic-5", "--stream-name=Mimic-5 voice"]
        return _PipeOutput(cmd)

    def verify_routing(self) -> dict:
        mods = self._modules()
        loopbacks = [ln for ln in mods.splitlines() if "module-loopback" in ln and f"source={VIRTUAL_SINK}.monitor" in ln]
        sink = self.default_sink()
        cap_src = self._source_for("loopback")
        return {
            "backend": self.name,
            "default_sink": sink,
            "capture_source": cap_src,
            "virtual_sink_present": VIRTUAL_SINK in mods,
            "virtual_source_present": VIRTUAL_SOURCE in mods,
            "loopback_count": len(loopbacks),
            "self_capture_blocked": cap_src not in (VIRTUAL_SOURCE, VIRTUAL_SINK, f"{VIRTUAL_SINK}.monitor"),
            "ok": sink != VIRTUAL_SINK and len(loopbacks) <= 1,
        }

    def checks(self) -> list[Check]:
        out = [Check(t, bool(shutil.which(t)), shutil.which(t) or "not found (install pulseaudio-utils / pipewire-pulse)", True)
               for t in ("pactl", "parec", "pacat")]
        if all(c.ok for c in out):
            try:
                srv = _run(["pactl", "info"])
                m = re.search(r"Server Name:\s*(.+)", srv)
                out.append(Check("audio server", True, m.group(1).strip() if m else "ok"))
                out.append(Check("default output", True, self.default_sink()))
                mods = self._modules()
                out.append(Check("virtual microphone", VIRTUAL_SOURCE in mods,
                                 "present" if VIRTUAL_SOURCE in mods else "will be created when Mimic-5 starts"))
            except AudioError as exc:
                out.append(Check("audio server", False, str(exc), True))
        return out


# --------------------------------------------------------------------------- Windows / macOS: soundcard


class _SCCapture(CaptureStream):
    def __init__(self, rec, block: int, resampler: StreamResampler | None):
        self.rec, self.block, self.rs = rec, block, resampler

    def read(self) -> np.ndarray | None:
        try:
            d = self.rec.record(numframes=self.block)
        except Exception:
            return None
        x = d.mean(axis=1) if d.ndim == 2 else d
        x = x.astype(np.float32, copy=False)
        return self.rs.process(x) if self.rs else x

    def close(self) -> None:
        try:
            self.rec.__exit__(None, None, None)
        except Exception:
            pass


class _SCOutput(OutputStream):
    def __init__(self, player):
        self.player = player

    def write(self, x: np.ndarray) -> None:
        self.player.play(np.ascontiguousarray(x.reshape(-1, 1), dtype=np.float32))

    def close(self) -> None:
        try:
            self.player.__exit__(None, None, None)
        except Exception:
            pass


class SoundCardBackend(Backend):
    name = "soundcard"

    @staticmethod
    def available() -> bool:
        try:
            import soundcard  # noqa: F401

            return True
        except Exception:
            return False

    def __init__(self, cfg: AudioCfg):
        super().__init__(cfg)
        import soundcard as sc

        self.sc = sc

    def _cable(self):
        pat = self.cfg.output_sink.lower()
        for spk in self.sc.all_speakers():
            n = spk.name.lower()
            if (pat != "auto" and pat in n) or (pat == "auto" and any(h in n for h in CABLE_HINTS)):
                return spk
        return None

    def devices(self) -> dict[str, list[str]]:
        return {"sources": [m.name for m in self.sc.all_microphones(include_loopback=True)],
                "sinks": [s.name for s in self.sc.all_speakers()]}

    def virtual_mic_hint(self) -> str:
        if sys.platform == "win32":
            return "In Discord / your game choose the microphone 'CABLE Output (VB-Audio Virtual Cable)'."
        return "In Discord / your game choose the BlackHole device as microphone."

    def open_capture(self, which: str = "loopback", rate: int = CAPTURE_RATE, block_ms: int = 20) -> CaptureStream:
        sc = self.sc
        if which == "mic":
            mic = sc.default_microphone() if self.cfg.mic_source == "auto" else sc.get_microphone(self.cfg.mic_source)
        elif self.cfg.capture_source != "auto":
            mic = sc.get_microphone(self.cfg.capture_source, include_loopback=True)
        else:
            mic = sc.get_microphone(id=str(sc.default_speaker().name), include_loopback=True)
        block = rate * block_ms // 1000
        try:
            rec = mic.recorder(samplerate=rate, channels=1, blocksize=block * 4)
            rec.__enter__()
            return _SCCapture(rec, block, None)
        except Exception:  # device refused 16 kHz: take 48 kHz and convert ourselves
            rec = mic.recorder(samplerate=48000, channels=1, blocksize=3072)
            rec.__enter__()
            return _SCCapture(rec, 48000 * block_ms // 1000, StreamResampler(48000, rate))

    def open_output(self, rate: int) -> OutputStream:
        spk = self._cable()
        if spk is None:
            raise AudioError("no virtual cable found. Install VB-Cable (https://vb-audio.com/Cable/) and restart Mimic-5.")
        player = spk.player(samplerate=rate, channels=1, blocksize=rate // 25)
        player.__enter__()
        return _SCOutput(player)

    def checks(self) -> list[Check]:
        out = []
        try:
            spk = self.sc.default_speaker()
            out.append(Check("default output (listened to)", True, spk.name))
        except Exception as exc:
            out.append(Check("default output (listened to)", False, str(exc), True))
        cable = None
        try:
            cable = self._cable()
        except Exception:
            pass
        hint = "install VB-Cable: https://vb-audio.com/Cable/" if sys.platform == "win32" else "install BlackHole"
        out.append(Check("virtual microphone", cable is not None, cable.name if cable else hint))
        return out


# --------------------------------------------------------------------------- memory (tests, offline tools)


class _MemCapture(CaptureStream):
    def __init__(self, data: np.ndarray, block: int):
        self.data, self.block, self.pos = data, block, 0

    def read(self) -> np.ndarray | None:
        if self.pos >= self.data.size:
            return None
        blk = self.data[self.pos : self.pos + self.block]
        self.pos += self.block
        return blk if blk.size == self.block else np.pad(blk, (0, self.block - blk.size))


class _MemOutput(OutputStream):
    def __init__(self, sink: list[np.ndarray]):
        self.sink = sink

    def write(self, x: np.ndarray) -> None:
        self.sink.append(np.asarray(x, np.float32).copy())


class MemoryBackend(Backend):
    """Feed audio in, collect audio out. ``capture_data`` is played once through ``open_capture``."""

    name = "memory"

    def __init__(self, cfg: AudioCfg | None = None, capture_data: np.ndarray | None = None):
        super().__init__(cfg or AudioCfg())
        self.capture_data = np.zeros(0, np.float32) if capture_data is None else capture_data
        self.played: list[np.ndarray] = []
        self._lock = threading.Lock()

    def open_capture(self, which: str = "loopback", rate: int = CAPTURE_RATE, block_ms: int = 20) -> CaptureStream:
        return _MemCapture(self.capture_data, rate * block_ms // 1000)

    def open_output(self, rate: int) -> OutputStream:
        return _MemOutput(self.played)

    def output_audio(self) -> np.ndarray:
        return np.concatenate(self.played) if self.played else np.zeros(0, np.float32)


# --------------------------------------------------------------------------- selection


def make_backend(cfg: AudioCfg) -> Backend:
    want = cfg.backend.lower()
    if want == "memory" or want == "files":
        return MemoryBackend(cfg)
    if want in ("auto", "pulse") and PulseBackend.available():
        return PulseBackend(cfg)
    if want in ("auto", "soundcard") and SoundCardBackend.available():
        try:
            return SoundCardBackend(cfg)
        except Exception:
            pass
    return Backend(cfg)  # "none": say/render/ingest still work, live audio does not


class PlaybackQueue:
    """Small helper used by the engine's playback thread: a bounded, interruptible queue of audio buffers."""

    def __init__(self, maxsize: int = 8):
        self.q: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize)
        self.gen = 0

    def put(self, audio: np.ndarray) -> bool:
        try:
            self.q.put_nowait((self.gen, audio))
            return True
        except queue.Full:
            return False

    def interrupt(self) -> None:
        self.gen += 1
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
