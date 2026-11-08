"""The control channel: a tiny UDP protocol on 127.0.0.1 so anything can drive Mimic-5.

``mimic5 say``, ``mimic5 echo``, ``mimic5 speed``, ``mimic5 wpm``, ``mimic5 gap``, the quick-type pill,
a Stream Deck button, a shell script or a game mod all speak the same thing. One datagram = one command;
the daemon answers with one JSON datagram.

Plain text (easiest, what a game mod should send)::

    hello i am really human          -> say that
    say hello there                  -> same, explicit
    echo | repeat                    -> immediately replay the last captured voice segment (latest_clip.wav)
    speed 0.82 | wpm 115 | gap 80    -> adjust speech speed, target WPM, or word spacing (ms) live
    mode chaos | speaker bob | stats | ping | interrupt | ptt down | ptt up | pill toggle | pause | resume | show | quit

JSON (when you need options)::

    {"cmd": "say", "text": "hello", "mode": "mimic", "speaker": "voice 2", "token": "..."}
    {"cmd": "echo"}
    {"cmd": "speed", "arg": "0.80"}
    {"cmd": "wpm", "arg": "115"}
    {"cmd": "gap", "arg": "85"}

The socket is bound to loopback only. Set ``control.token`` in the config if other
programs on the machine should not be able to make you talk.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import socket
import threading
import time

from mimic5 import __version__
from mimic5.config import ControlCfg
from mimic5.engine import Engine

COMMANDS = {
    "say", "echo", "repeat", "speed", "wpm", "gap", "space", "mode", "speaker", "stats",
    "ping", "ptt", "interrupt", "pill", "pause", "resume", "quit", "bank", "show",
}
Handler = Callable[[dict], dict]


def parse_command(data: bytes) -> dict:
    s = data.decode("utf-8", "replace").strip()
    if not s:
        return {"cmd": "ping"}
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                obj.setdefault("cmd", "say" if "text" in obj else "ping")
                return obj
        except json.JSONDecodeError:
            pass
    head, _, rest = s.partition(" ")
    if head.lower() in COMMANDS:
        return {"cmd": head.lower(), "arg": rest.strip(), "text": rest.strip()}
    return {"cmd": "say", "text": s}


class ControlServer:
    def __init__(self, engine: Engine, cfg: ControlCfg | None = None):
        self.engine = engine
        self.cfg = cfg or engine.cfg.control
        self.handlers: dict[str, Handler] = {}
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._tokens = float(self.cfg.rate_limit_per_s) * 2
        self._t_last = time.monotonic()

    def on(self, cmd: str, fn: Handler) -> None:
        """Register (or override) a command handler, e.g. the GUI registers ``pill``."""
        self.handlers[cmd] = fn

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind((self.cfg.host, self.cfg.port))
        except OSError as exc:
            s.close()
            raise OSError(f"cannot listen on {self.cfg.host}:{self.cfg.port} ({exc}). Is Mimic-5 already running?") from exc
        s.settimeout(0.4)
        self._sock = s
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, name="mimic5-control", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.5)
        if self._sock:
            self._sock.close()
            self._sock = None

    # ------------------------------------------------------------------ serving
    def _allow(self) -> bool:
        now = time.monotonic()
        rate = max(0.1, float(self.cfg.rate_limit_per_s))
        self._tokens = min(rate * 2, self._tokens + (now - self._t_last) * rate)
        self._t_last = now
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return True
        return False

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(4096)
            except TimeoutError:
                continue
            except ConnectionResetError:
                continue  # Windows: a reply to a client that already went away surfaces on the next recvfrom
            except OSError:
                if self._stop.is_set() or self._sock is None:
                    return
                time.sleep(0.05)
                continue
            try:
                reply = self.handle(parse_command(data))
            except Exception as exc:
                reply = {"ok": False, "error": str(exc)}
            try:
                self._sock.sendto(json.dumps(reply).encode(), addr)
            except OSError:
                pass

    def handle(self, msg: dict) -> dict:
        if self.cfg.token and msg.get("token") != self.cfg.token:
            return {"ok": False, "error": "bad token"}
        cmd = str(msg.get("cmd", "ping")).lower()
        eng = self.engine
        if cmd in self.handlers:
            return self.handlers[cmd](msg)
        arg = str(msg.get("arg") or msg.get("text") or "").strip()
        if cmd == "ping":
            return {"ok": True, "version": __version__, "running": eng.running}
        if cmd == "say":
            if not arg:
                return {"ok": False, "error": "nothing to say"}
            if not self._allow():
                return {"ok": False, "error": "rate limited"}
            res = eng.say(arg, msg.get("mode"), msg.get("speaker"))
            return {"ok": True, **res.summary(eng.speaker_names())}
        if cmd in ("echo", "repeat"):
            if not self._allow():
                return {"ok": False, "error": "rate limited"}
            return eng.echo_last_clip()
        if cmd == "speed":
            val = float(arg) if arg else float(eng.cfg.synth.speed)
            if val > 3.0:  # allow passing percentage like 80 for 0.80
                val = val / 100.0
            val = max(0.40, min(1.60, val))
            eng.cfg.synth.speed = round(val, 2)
            eng.cfg.synth.target_wpm = int(round(135 * val))
            eng.cfg.save()
            eng.emit("pacing", speed=eng.cfg.synth.speed, target_wpm=eng.cfg.synth.target_wpm, gap_ms=eng.cfg.synth.gap_ms)
            return {"ok": True, "speed": eng.cfg.synth.speed, "target_wpm": eng.cfg.synth.target_wpm, "gap_ms": eng.cfg.synth.gap_ms}
        if cmd == "wpm":
            wpm = max(50, min(240, int(float(arg)))) if arg else int(eng.cfg.synth.target_wpm)
            eng.cfg.synth.target_wpm = wpm
            eng.cfg.synth.speed = round(max(0.40, min(1.60, wpm / 135.0)), 2)
            eng.cfg.save()
            eng.emit("pacing", speed=eng.cfg.synth.speed, target_wpm=eng.cfg.synth.target_wpm, gap_ms=eng.cfg.synth.gap_ms)
            return {"ok": True, "speed": eng.cfg.synth.speed, "target_wpm": eng.cfg.synth.target_wpm, "gap_ms": eng.cfg.synth.gap_ms}
        if cmd in ("gap", "space"):
            gap = max(0.0, min(400.0, float(arg))) if arg else float(eng.cfg.synth.gap_ms)
            eng.cfg.synth.gap_ms = round(gap, 1)
            eng.cfg.save()
            eng.emit("pacing", speed=eng.cfg.synth.speed, target_wpm=eng.cfg.synth.target_wpm, gap_ms=eng.cfg.synth.gap_ms)
            return {"ok": True, "speed": eng.cfg.synth.speed, "target_wpm": eng.cfg.synth.target_wpm, "gap_ms": eng.cfg.synth.gap_ms}
        if cmd == "mode":
            return {"ok": True, "mode": eng.set_mode(arg or str(msg.get("mode", "natural")))}
        if cmd == "speaker":
            eng.set_speaker(arg)
            return {"ok": True, "speaker": arg}
        if cmd == "stats":
            return {"ok": True, **eng.stats()}
        if cmd == "interrupt":
            eng.interrupt()
            return {"ok": True}
        if cmd == "ptt":
            state = (arg or str(msg.get("state", ""))).lower()
            if state in ("down", "start", "on", "press"):
                eng.puppet_down()
            elif state in ("up", "stop", "off", "release"):
                eng.puppet_up()
            else:
                return {"ok": False, "error": "use: ptt down | ptt up"}
            return {"ok": True, "state": state}
        if cmd in ("pause", "resume"):
            eng.learning = cmd == "resume"
            return {"ok": True, "learning": eng.learning}
        if cmd == "pill":
            return {"ok": False, "error": "no GUI is running (start `mimic5` or `mimic5 gui`)"}
        if cmd in ("quit", "show"):
            return {"ok": False, "error": f"{cmd} is only available from the GUI"}
        return {"ok": False, "error": f"unknown command '{cmd}'"}


# --------------------------------------------------------------------------- client


def send(cfg: ControlCfg, payload: dict | str, timeout: float = 1.5) -> dict | None:
    """Send one command to a running Mimic-5. Returns the reply, or ``None`` if nobody answered."""
    data = payload if isinstance(payload, str) else json.dumps(payload)
    if cfg.token and isinstance(payload, dict):
        payload = {**payload, "token": cfg.token}
        data = json.dumps(payload)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.settimeout(timeout)
        s.sendto(data.encode("utf-8"), (cfg.host, cfg.port))
        if timeout <= 0:
            return {"ok": True}
        try:
            raw, _ = s.recvfrom(65535)
        except (TimeoutError, ConnectionResetError):
            return None
        try:
            return json.loads(raw.decode("utf-8", "replace"))
        except json.JSONDecodeError:
            return {"ok": True, "raw": raw.decode("utf-8", "replace")}
    finally:
        s.close()
