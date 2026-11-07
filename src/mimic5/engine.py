"""The engine: listen -> learn -> (you type / speak) -> plan -> render -> talk.

Threads (all daemon threads, all cheap):

    capture   reads what you hear, runs the VAD, queues utterances
    learner   recogniser -> slicer -> clip bank          (the only heavy thread)
    playback  pushes rendered audio into the virtual microphone
    puppet    your real mic, only while push-to-talk is held (optional)
    janitor   flushes the database, enforces the disk cap

While Mimic-5 is talking, listening is muted (plus a short cool-down) so it can
never learn from, and then re-stitch, its own voice.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from mimic5.asr import ASR, NullASR, WordStamp, load_asr
from mimic5.audio import CAPTURE_RATE, Backend, PlaybackQueue, make_backend
from mimic5.config import Config, model_roots
from mimic5.dsp import pitch_track
from mimic5.lexicon import Lexicon, Model2VecEmbedder
from mimic5.planner import MODES, Plan, Planner
from mimic5.slicer import slice_utterance
from mimic5.speakers import features
from mimic5.store import ClipStore
from mimic5.synth import Rendered, render
from mimic5.vad import Utterance, VadSegmenter

Listener = Callable[[str, dict], None]


@dataclass
class SayResult:
    text: str
    plan: Plan
    rendered: Rendered
    plan_ms: float
    render_ms: float
    queued: bool

    @property
    def duration(self) -> float:
        return self.rendered.duration

    @property
    def total_ms(self) -> float:
        return self.plan_ms + self.render_ms

    def summary(self, names: dict[int, str] | None = None) -> dict:
        return {"text": self.text, "mode": self.plan.mode, "ms": round(self.total_ms, 1), "duration": round(self.duration, 2),
                "coverage": round(self.plan.coverage, 2), "usable": round(self.plan.usable, 2), "missing": self.plan.missing,
                "plan": self.plan.describe(names), "played": self.queued}


@dataclass
class LearnReport:
    words: int = 0
    clips: int = 0
    added: int = 0
    rejected: int = 0
    speaker: int = 0
    text: str = ""
    reason: str = ""


class Engine:
    def __init__(self, cfg: Config | None = None, *, backend: Backend | None = None, asr: ASR | None = None,
                 store: ClipStore | None = None, lexicon: Lexicon | None = None):
        self.cfg = cfg or Config.load()
        self.backend = backend or make_backend(self.cfg.audio)
        self.asr: ASR | None = asr
        self.asr_status = "custom recogniser" if asr is not None else "not loaded"
        self.store = store or ClipStore.for_config(self.cfg)
        self.lexicon = lexicon or Lexicon(self.cfg.general.language, self._make_embedder())
        self.planner = Planner(self.store, self.cfg.planner, self.lexicon)
        self.vad = VadSegmenter(self.cfg.vad)
        self.notes: list[str] = []
        self._listeners: list[Listener] = []
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._running = False
        self._learn_q: queue.Queue[Utterance] = queue.Queue(12)
        self._play = PlaybackQueue()
        self._say_lock = threading.Lock()
        self._mute_until = 0.0
        self._cap_stream = None
        self.learning = True
        self.listening = False
        self.counters = {"heard": 0, "learned": 0, "dropped": 0, "rejected_utts": 0, "said": 0}
        self.last_say_ms = 0.0
        self.last_error = ""
        self._ptt = threading.Event()
        self._ptt_buf: list[np.ndarray] = []
        self._ptt_lock = threading.Lock()
        self._mic_thread: threading.Thread | None = None
        self._last_level_emit = 0.0
        self.level_db = -100.0

    # ------------------------------------------------------------------ construction helpers
    @staticmethod
    def _make_embedder():
        for root in model_roots():
            p = root / "semantic"
            if (p / "model.safetensors").exists():
                try:
                    return Model2VecEmbedder(str(p))
                except Exception:
                    return None
        return None

    # ------------------------------------------------------------------ events
    def subscribe(self, fn: Listener) -> None:
        self._listeners.append(fn)

    def unsubscribe(self, fn: Listener) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def emit(self, kind: str, **data: Any) -> None:
        for fn in list(self._listeners):
            try:
                fn(kind, data)
            except Exception:
                pass

    def _error(self, where: str, exc: BaseException | str) -> None:
        self.last_error = f"{where}: {exc}"
        self.emit("error", where=where, message=str(exc))

    # ------------------------------------------------------------------ lifecycle
    def start(self, listen: bool = True) -> None:
        if self._running:
            return
        self._stop.clear()
        try:
            self.notes = self.backend.setup()
        except Exception as exc:
            self.notes = []
            self._error("audio setup", exc)
        if listen and self.asr is None:
            self.asr, self.asr_status = load_asr(self.cfg.asr)
        elif self.asr is None:
            self.asr = NullASR()
        self._running = True
        self._spawn(self._playback_loop, "mimic5-playback")
        self._spawn(self._janitor_loop, "mimic5-janitor")
        if listen:
            self._spawn(self._capture_loop, "mimic5-capture")
            self._spawn(self._learn_loop, "mimic5-learn")
        if self.cfg.puppet.enabled:
            self.start_puppet()
        self.emit("status", running=True)

    def _spawn(self, fn: Callable[[], None], name: str) -> threading.Thread:
        t = threading.Thread(target=fn, name=name, daemon=True)
        t.start()
        self._threads.append(t)
        return t

    def stop(self) -> None:
        if not self._running:
            self.store.flush()
            return
        self._running = False
        self._stop.set()
        self._play.interrupt()
        try:
            if self._cap_stream is not None:
                self._cap_stream.close()
        except Exception:
            pass
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()
        try:
            self.backend.teardown()
        except Exception:
            pass
        self.store.flush()
        self.listening = False
        self.emit("status", running=False)

    def close(self) -> None:
        self.stop()
        self.store.close()

    @property
    def running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------ listening
    def _muted(self) -> bool:
        return time.monotonic() < self._mute_until

    def _capture_loop(self) -> None:
        backoff = 1.0
        was_muted = False
        t_stream = 0.0
        while not self._stop.is_set():
            try:
                stream = self.backend.open_capture("loopback", CAPTURE_RATE, self.cfg.audio.block_ms)
            except Exception as exc:
                self._error("listen", exc)
                if self._stop.wait(backoff):
                    return
                backoff = min(backoff * 2, 15.0)
                continue
            self._cap_stream = stream
            self.listening = True
            backoff = 1.0
            self.emit("status", listening=True)
            while not self._stop.is_set():
                blk = stream.read()
                if blk is None:
                    break
                t_stream += blk.size / CAPTURE_RATE
                muted = self._muted()
                if muted or not self.learning:
                    was_muted = True
                    self._emit_level(-100.0, muted=True)
                    continue
                if was_muted:  # fresh start after we spoke: forget any half-heard utterance
                    self.vad.reset()
                    was_muted = False
                for utt in self.vad.push(blk):
                    self._on_utterance(utt)
                self._emit_level(self.vad.level_db, muted=False)
            try:
                stream.close()
            except Exception:
                pass
            self.listening = False
            self.emit("status", listening=False)
            if not self._stop.is_set():
                self._error("listen", "the audio stream ended; reconnecting")
                self._stop.wait(1.0)
        self.listening = False

    def _emit_level(self, level: float, muted: bool) -> None:
        now = time.monotonic()
        self.level_db = level
        if now - self._last_level_emit >= 0.1:
            self._last_level_emit = now
            self.emit("level", db=level, floor=self.vad.floor_db, speaking=self.vad._in_speech, muted=muted)

    def feed(self, block: np.ndarray) -> list[Utterance]:
        """Push audio into the VAD by hand (tests, tools). Utterances are queued for learning."""
        out = self.vad.push(block)
        for u in out:
            self._on_utterance(u)
        return out

    def flush_vad(self) -> list[Utterance]:
        """Finish a half-heard utterance (end of a file / stream)."""
        out = self.vad.flush()
        for u in out:
            self._on_utterance(u)
        return out

    def _on_utterance(self, u: Utterance) -> None:
        self.counters["heard"] += 1
        while True:
            try:
                self._learn_q.put_nowait(u)
                break
            except queue.Full:
                try:
                    self._learn_q.get_nowait()
                    self.counters["dropped"] += 1
                except queue.Empty:
                    pass
        self.emit("heard", seconds=u.duration)

    def learn_pending(self) -> int:
        """Process every queued utterance on the calling thread (tests, offline tools). Returns how many."""
        n = 0
        while True:
            try:
                u = self._learn_q.get_nowait()
            except queue.Empty:
                return n
            try:
                self.learn(u.samples, t0=u.t0)
            except Exception as exc:
                self._error("learn", exc)
            n += 1

    def _learn_loop(self) -> None:
        warned = False
        while not self._stop.is_set():
            try:
                u = self._learn_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if isinstance(self.asr, NullASR):
                if not warned:
                    self._error("learn", f"learning is off - {self.asr_status}")
                    warned = True
                continue
            try:
                self.learn(u.samples, t0=u.t0)
            except Exception as exc:  # one bad utterance must never kill the thread
                self._error("learn", exc)

    # ------------------------------------------------------------------ learning
    def learn(self, x: np.ndarray, t0: float = 0.0, words: list[WordStamp] | None = None, priority: int = 1,
              speaker_label: str = "") -> LearnReport:
        """Recognise (unless ``words`` is given), slice and bank one utterance. Synchronous."""
        cfg = self.cfg
        x = np.asarray(x, np.float32)
        rep = LearnReport()
        res = None
        if words is None:
            if self.asr is None:
                self.asr, self.asr_status = load_asr(cfg.asr)
            if hasattr(self.asr, "transcribe_ex"):
                res = self.asr.transcribe_ex(x)
                words = res.words
            else:
                words = self.asr.transcribe(x, t0)
        rep.words = len(words)
        if not words:
            rep.reason = "no words recognised"
            self.counters["rejected_utts"] += 1
            return rep
        pt = pitch_track(x)
        if pt.voiced_ratio(0.0, x.size / CAPTURE_RATE) < cfg.vad.min_voiced_ratio:
            rep.reason = "not voiced (noise / effects)"
            self.counters["rejected_utts"] += 1
            return rep
        sid = 0
        if speaker_label:  # an explicit name always wins, and never spawns stray voices
            known = self.store.book.find(speaker_label)
            if known is not None:
                sid = known.id
        if not sid:
            if not cfg.speakers.enabled:
                sid = self.store.assign_speaker(np.zeros(9, np.float32), 0.0)
            elif res is not None and res.xvector is not None:
                f0v = float(np.median(pt.f0[pt.f0 > 0])) if np.any(pt.f0 > 0) else 0.0
                sid = self.store.assign_speaker(res.xvector, f0v, "xvec")
            else:
                feat, f0 = features(x, pt)
                sid = self.store.assign_speaker(feat, f0)
            if speaker_label:
                self.store.rename_speaker(sid, speaker_label)
        sl = slice_utterance(x, words, cfg.slicer, pt, cfg.asr.min_word_conf)
        uid = self.store.new_utterance_id()
        for c in sl.clips:
            rep.clips += 1
            if self.store.add_clip(c, sid, uid, priority):
                rep.added += 1
        rep.rejected = len(sl.rejected)
        rep.speaker = sid
        rep.text = " ".join(w.word for w in sl.words if w.word)
        self.counters["learned"] += 1
        self.emit("learned", text=rep.text, added=rep.added, clips=rep.clips, speaker=sid,
                  speaker_label=(self.store.book.get(sid).label if self.store.book.get(sid) else str(sid)))
        return rep

    # ------------------------------------------------------------------ speaking
    def set_mode(self, mode: str) -> str:
        mode = mode.lower().strip()
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}' (choose: {', '.join(MODES)})")
        self.cfg.planner.mode = mode
        self.emit("mode", mode=mode)
        return mode

    def set_speaker(self, name: str) -> None:
        self.cfg.planner.speaker = name
        self.emit("speaker", speaker=name)

    def speaker_names(self) -> dict[int, str]:
        return {s.id: s.label for s in self.store.speakers()}

    def say(self, text: str, mode: str | None = None, speaker: str | int | None = None, play: bool = True) -> SayResult:
        """Stitch ``text`` from the bank and (unless ``play=False``) send it out of the virtual microphone."""
        text = text.strip()[: self.cfg.control.max_chars]
        with self._say_lock:
            t0 = time.perf_counter()
            plan = self.planner.plan(text, mode, speaker)
            t1 = time.perf_counter()
            rendered = render(plan, self.store, self.cfg.synth, self.cfg.audio.output_rate)
            t2 = time.perf_counter()
        queued = False
        if play and rendered.audio.size and self._running:
            queued = self._play.put(rendered.audio)
            if queued:
                self._mute_until = float("inf")  # mute listening from the moment we commit to talking
        res = SayResult(text, plan, rendered, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, queued)
        self.last_say_ms = res.total_ms
        self.counters["said"] += 1
        self.emit("said", **res.summary(self.speaker_names()))
        return res

    def interrupt(self) -> None:
        self._play.interrupt()
        self._mute_until = time.monotonic() + self.cfg.audio.cooldown_ms / 1000.0

    @property
    def speaking(self) -> bool:
        return self._mute_until == float("inf")

    def _playback_loop(self) -> None:
        out = None
        rate = self.cfg.audio.output_rate
        block = max(1, rate * self.cfg.audio.block_ms // 1000)
        while not self._stop.is_set():
            try:
                gen, audio = self._play.q.get(timeout=0.25)
            except queue.Empty:
                continue
            if gen != self._play.gen:
                continue
            try:
                if out is None:
                    out = self.backend.open_output(rate)
                self._mute_until = float("inf")
                self.emit("speaking", on=True, seconds=audio.size / rate)
                for a in range(0, audio.size, block):
                    if self._play.gen != gen or self._stop.is_set():
                        break
                    out.write(audio[a : a + block])
            except Exception as exc:
                self._error("speak", exc)
                try:
                    if out is not None:
                        out.close()
                except Exception:
                    pass
                out = None
            finally:
                if self._play.q.empty():
                    self._mute_until = time.monotonic() + self.cfg.audio.cooldown_ms / 1000.0
                    self.emit("speaking", on=False, seconds=0.0)
        try:
            if out is not None:
                out.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ voice puppet (push-to-talk)
    def start_puppet(self) -> None:
        if self._mic_thread is not None and self._mic_thread.is_alive():
            return
        self._mic_thread = self._spawn(self._mic_loop, "mimic5-puppet")

    def _mic_loop(self) -> None:
        try:
            stream = self.backend.open_capture("mic", CAPTURE_RATE, self.cfg.audio.block_ms)
        except Exception as exc:
            self._error("puppet mic", exc)
            return
        keep = max(1, self.cfg.puppet.preroll_ms // self.cfg.audio.block_ms)
        ring: list[np.ndarray] = []
        try:
            while not self._stop.is_set():
                blk = stream.read()
                if blk is None:
                    break
                if self._ptt.is_set():
                    with self._ptt_lock:
                        if ring:
                            self._ptt_buf.extend(ring)
                            ring.clear()
                        self._ptt_buf.append(blk)
                else:
                    ring.append(blk)
                    if len(ring) > keep:
                        ring.pop(0)
        finally:
            stream.close()

    def puppet_down(self) -> None:
        self.start_puppet()
        with self._ptt_lock:
            self._ptt_buf.clear()
        self._ptt.set()
        self.emit("puppet", state="down")

    def puppet_up(self) -> None:
        """Push-to-talk released: recognise what you said and say it with borrowed voices."""
        self._ptt.clear()
        with self._ptt_lock:
            audio = np.concatenate(self._ptt_buf) if self._ptt_buf else np.zeros(0, np.float32)
            self._ptt_buf.clear()
        self.emit("puppet", state="up")
        if audio.size < CAPTURE_RATE // 5:
            return

        def work() -> None:
            try:
                audio_ = audio[-int(self.cfg.puppet.max_s * CAPTURE_RATE) :]
                words = self.asr.transcribe(audio_) if self.asr is not None else []
                text = " ".join(w.word for w in words if w.word and not w.word.startswith("["))
                self.emit("puppet", state="heard", text=text)
                if text:
                    self.say(text)
            except Exception as exc:
                self._error("puppet", exc)

        threading.Thread(target=work, name="mimic5-puppet-say", daemon=True).start()

    # ------------------------------------------------------------------ models
    @property
    def can_hear(self) -> bool:
        """True when a real speech recogniser is loaded (otherwise Mimic-5 can speak but not learn)."""
        return self.asr is not None and not isinstance(self.asr, NullASR)

    def reload_asr(self) -> str:
        """Load the speech model again (e.g. right after downloading one); used from the next utterance on."""
        self.asr, self.asr_status = load_asr(self.cfg.asr)
        self.emit("status", asr=self.asr_status, can_hear=self.can_hear)
        return self.asr_status

    # ------------------------------------------------------------------ housekeeping
    def _janitor_loop(self) -> None:
        n = 0
        while not self._stop.wait(3.0):
            n += 1
            try:
                self.store.flush()
                if n % 10 == 0:
                    self.store.expire()
                    if self.store.disk_bytes() > self.store.cap_bytes():
                        self.store.enforce_cap()
            except Exception as exc:
                self._error("storage", exc)

    def stats(self) -> dict:
        s = self.store.stats()
        s.update({
            "mode": self.cfg.planner.mode, "target_speaker": self.cfg.planner.speaker, "running": self._running,
            "listening": self.listening, "learning": self.learning, "speaking": self.speaking,
            "level_db": round(self.level_db, 1), "asr": self.asr_status, "backend": self.backend.name,
            "last_say_ms": round(self.last_say_ms, 1), "profile": self.cfg.general.profile, **self.counters,
        })
        if self.last_error:
            s["last_error"] = self.last_error
        return s
