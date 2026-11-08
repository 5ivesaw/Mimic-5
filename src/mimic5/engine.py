"""The engine: listen -> learn -> (you type / speak / echo) -> plan -> render -> talk.

Threads (all daemon threads, all cheap):

    capture   reads what you hear, runs the VAD, saves voice-only latest_clip.wav, queues utterances
    learner   recogniser -> slicer -> clip bank          (the only heavy thread)
    playback  pushes rendered audio into the virtual microphone
    puppet    your real mic, only while push-to-talk is held (optional)
    janitor   flushes the database, enforces the disk cap (when Managed policy is active)

While Mimic-5 is talking, listening is muted for the full physical duration of playback
plus a cool-down and broadcast-text guard so it can never learn from, or echo, its own voice.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any

import numpy as np

from mimic5.asr import ASR, NullASR, WordStamp, load_asr
from mimic5.audio import CAPTURE_RATE, Backend, PlaybackQueue, make_backend
from mimic5.codec import resample
from mimic5.config import Config, cache_dir, model_roots, runtime_dir
from mimic5.dsp import clean_voice_clip, frame_signal, pitch_track
from mimic5.lexicon import Lexicon, Model2VecEmbedder, tokenize
from mimic5.planner import MODES, Plan, Planner
from mimic5.slicer import slice_utterance
from mimic5.speakers import features
from mimic5.store import ClipStore
from mimic5.synth import Rendered, render
from mimic5.vad import HOP, WIN, Utterance, VadSegmenter, band_db
from mimic5.wavio import read_wav, write_wav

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
        return {
            "text": self.text,
            "mode": self.plan.mode,
            "ms": round(self.total_ms, 1),
            "duration": round(self.duration, 2),
            "coverage": round(self.plan.coverage, 2),
            "usable": round(self.plan.usable, 2),
            "missing": self.plan.missing,
            "approximated": [{"requested": x, "played": y} for x, y in self.plan.approximated],
            "plan": self.plan.describe(names),
            "played": self.queued,
        }


@dataclass
class LearnReport:
    words: int = 0
    clips: int = 0
    added: int = 0
    rejected: int = 0
    speaker: int = 0
    text: str = ""
    reason: str = ""


def trim_latest_speech(samples: np.ndarray, floor_db: float, peak_db: float, sr: int = CAPTURE_RATE) -> np.ndarray:
    """Trim silence at edges of a completed VAD utterance, retain consonant pre/postroll.

    Note: This trims leading/trailing silence and compacts dead gaps; it is not a neural source separator.
    """
    x = np.asarray(samples, np.float32)
    if x.size < max(WIN, int(0.10 * sr)):
        return x.copy()
    levels = band_db(frame_signal(np.ascontiguousarray(x), WIN, HOP))
    threshold = max(float(floor_db) + 6.0, min(float(peak_db) - 33.0, -42.0), -58.0)
    active = np.flatnonzero(levels >= threshold)
    if active.size == 0:
        return x.copy()
    a = max(0, int(active[0] * HOP) - int(0.05 * sr))
    b = min(x.size, int(active[-1] * HOP + WIN) + int(0.05 * sr))
    trimmed = x[a:b].copy() if b - a >= sr // 10 else x.copy()
    if trimmed.size >= int(0.45 * sr):
        cleaned = clean_voice_clip(trimmed, sr, floor_db)
        if cleaned.size >= int(0.15 * sr):
            return cleaned
    return trimmed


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
        self._learn_q: queue.Queue[Utterance] = queue.Queue(16)
        self._play = PlaybackQueue()
        self._say_lock = threading.Lock()
        self._mute_until = 0.0
        self._cap_stream = None
        self.learning = True
        self.listening = False
        self.counters = {"heard": 0, "learned": 0, "dropped": 0, "rejected_utts": 0, "said": 0, "echoed": 0}
        self.last_say_ms = 0.0
        self.last_error = ""
        self._ptt = threading.Event()
        self._ptt_buf: list[np.ndarray] = []
        self._ptt_lock = threading.Lock()
        self._mic_thread: threading.Thread | None = None
        self._last_level_emit = 0.0
        self.level_db = -100.0
        self._recognizing = False
        self.last_recognition_ms = 0.0
        self.latency: dict[str, float] = {
            "speech_end_ms": 0.0,
            "echo_ready_ms": 0.0,
            "asr_ms": 0.0,
            "align_slice_ms": 0.0,
            "db_commit_ms": 0.0,
            "ui_refresh_ms": 0.0,
        }
        # Immediate replay clip (cut & cleaned by VAD before Vosk transcription)
        self._latest_lock = threading.Lock()
        self._last_heard_lock = self._latest_lock
        self._last_heard_pcm: np.ndarray | None = None
        self.latest_clip_audio: np.ndarray = np.zeros(0, np.float32)
        self.latest_clip_rate: int = CAPTURE_RATE
        self.latest_clip_duration: float = 0.0
        self.latest_clip_time: float = 0.0
        self.last_clip_path: Path = cache_dir() / "latest_clip.wav"
        self.latest_clip_path: Path = self.cfg.profile_dir() / "latest_clip.wav"
        # Recent broadcast history to block acoustic/loopback self-echoes from being learned
        self._recent_broadcasts: list[tuple[float, str]] = []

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

    def _record_broadcast(self, text: str, duration: float) -> None:
        now = time.monotonic()
        norm = " ".join(tokenize(text))
        self._recent_broadcasts = [(exp, t) for exp, t in self._recent_broadcasts if exp > now]
        if norm:
            self._recent_broadcasts.append((now + max(6.0, duration + 4.5), norm))

    def _is_self_broadcast(self, text: str) -> bool:
        if not text or not self._recent_broadcasts:
            return False
        now = time.monotonic()
        self._recent_broadcasts = [(exp, t) for exp, t in self._recent_broadcasts if exp > now]
        norm = " ".join(tokenize(text))
        if not norm:
            return False
        for _exp, spoken in self._recent_broadcasts:
            if norm == spoken or (len(norm) >= 6 and (norm in spoken or spoken in norm)):
                return True
        return False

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
                    self.vad.reset()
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

    def _save_latest_clip(self, u: Utterance) -> np.ndarray:
        """Trim silence & pauses and save ``latest_clip.wav`` atomically BEFORE Vosk transcription."""
        t0 = time.perf_counter()
        clean = trim_latest_speech(u.samples, u.floor_db, u.peak_db, CAPTURE_RATE)
        if clean.size == 0:
            return clean
        dur = round(clean.size / CAPTURE_RATE, 2)
        p_prof = self.cfg.profile_dir() / "latest_clip.wav"
        p_cache = self.last_clip_path
        p_run = runtime_dir() / "latest_clip.wav"
        with self._latest_lock:
            self._last_heard_pcm = clean
            self.latest_clip_audio = clean
            self.latest_clip_rate = CAPTURE_RATE
            self.latest_clip_duration = dur
            self.latest_clip_time = time.time()
            self.latest_clip_path = p_prof
            seen: set[Path] = set()
            for target in (p_cache, p_prof, p_run):
                try:
                    resolved = target.resolve()
                except Exception:
                    resolved = target
                if resolved in seen:
                    continue
                seen.add(resolved)
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    pending = target.with_name("latest_clip.pending.wav")
                    write_wav(pending, clean, CAPTURE_RATE)
                    os.replace(pending, target)
                except OSError as exc:
                    self._error("latest WAV", exc)
        self.latency["echo_ready_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        self.emit("latest_clip", seconds=dur, path=str(p_prof), echo_ready_ms=self.latency["echo_ready_ms"])
        return clean

    def _on_utterance(self, u: Utterance) -> None:
        if self._muted():
            return
        self.counters["heard"] += 1
        self.latency["speech_end_ms"] = float(self.cfg.vad.hang_ms)
        clean = self._save_latest_clip(u)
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
        self.emit(
            "heard",
            seconds=round(clean.size / CAPTURE_RATE, 2) if clean.size else u.duration,
            latest_seconds=self.latest_clip_duration,
            queued=self._learn_q.qsize(),
            path=str(self.latest_clip_path),
            clip_path=str(self.last_clip_path),
        )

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
                u = self._learn_q.get(timeout=0.10)
            except queue.Empty:
                continue
            if isinstance(self.asr, NullASR):
                if not warned:
                    self._error("learn", f"learning is off - {self.asr_status}")
                    warned = True
                continue
            self._recognizing = True
            self.emit("recognizing", seconds=u.duration, queued=self._learn_q.qsize())
            try:
                report = self.learn(u.samples, t0=u.t0, check_broadcast=True)
                if not report.added:
                    self.emit("rejected", reason=report.reason or "nothing extracted")
            except OSError as exc:
                # Disk critically low: pause learning safely without deleting existing clips
                self.learning = False
                self._error("storage", f"{exc} (recording paused to protect saved voices)")
                self.emit("status", learning=False)
            except Exception as exc:  # one bad utterance must never kill the thread
                self._error("learn", exc)
            finally:
                self._recognizing = False
                self.emit("recognition_done", queued=self._learn_q.qsize(), asr_ms=round(self.last_recognition_ms, 1))

    # ------------------------------------------------------------------ learning
    def learn(self, x: np.ndarray, t0: float = 0.0, words: list[WordStamp] | None = None, priority: int = 1,
              speaker_label: str = "", *, check_broadcast: bool = False) -> LearnReport:
        """Recognise (unless ``words`` is given), slice and bank one utterance. Synchronous."""
        cfg = self.cfg
        x = np.asarray(x, np.float32)
        rep = LearnReport()
        res = None
        t_asr0 = time.perf_counter()
        if words is None:
            if self.asr is None:
                self.asr, self.asr_status = load_asr(cfg.asr)
            if hasattr(self.asr, "transcribe_ex"):
                res = self.asr.transcribe_ex(x)
                words = res.words
            else:
                words = self.asr.transcribe(x, t0)
        t_asr1 = time.perf_counter()
        self.last_recognition_ms = (t_asr1 - t_asr0) * 1000.0
        self.latency["asr_ms"] = round(self.last_recognition_ms, 2)
        rep.words = len(words)
        if not words:
            rep.reason = "no words recognised"
            self.counters["rejected_utts"] += 1
            return rep
        if check_broadcast:
            candidate_text = " ".join(w.word for w in words if w.word)
            if self._is_self_broadcast(candidate_text):
                rep.reason = "ignored own broadcast"
                self.counters["rejected_utts"] += 1
                return rep
        t_slice0 = time.perf_counter()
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
        t_slice1 = time.perf_counter()
        self.latency["align_slice_ms"] = round((t_slice1 - t_slice0) * 1000.0, 2)

        t_db0 = time.perf_counter()
        uid = self.store.new_utterance_id()
        for c in sl.clips:
            rep.clips += 1
            if self.store.add_clip(c, sid, uid, priority):
                rep.added += 1
        if rep.added > 0:
            self.store.flush()
        t_db1 = time.perf_counter()
        self.latency["db_commit_ms"] = round((t_db1 - t_db0) * 1000.0, 2)

        rep.rejected = len(sl.rejected)
        rep.speaker = sid
        rep.text = " ".join(w.word for w in sl.words if w.word)
        self.counters["learned"] += 1
        t_ui0 = time.perf_counter()
        self.emit(
            "learned",
            text=rep.text,
            added=rep.added,
            clips=rep.clips,
            speaker=sid,
            speaker_label=(self.store.book.get(sid).label if self.store.book.get(sid) else str(sid)),
            asr_ms=self.latency["asr_ms"],
            slice_ms=self.latency["align_slice_ms"],
            db_ms=self.latency["db_commit_ms"],
        )
        self.latency["ui_refresh_ms"] = round((time.perf_counter() - t_ui0) * 1000.0, 2)
        return rep

    # ------------------------------------------------------------------ speaking & echo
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
            self._mute_until = float("inf")  # mute listening before queueing so zero frames leak
            self._record_broadcast(text, rendered.duration)
            queued = self._play.put(rendered.audio)
            if not queued:
                self._mute_until = time.monotonic() + self.cfg.audio.cooldown_ms / 1000.0
        res = SayResult(text, plan, rendered, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, queued)
        self.last_say_ms = res.total_ms
        self.counters["said"] += 1
        self.emit("said", **res.summary(self.speaker_names()))
        return res

    def echo_last_clip(self, play: bool = True) -> dict:
        """Immediately replay the most recently captured speech segment (`latest_clip.wav`) without waiting for ASR."""
        t0 = time.perf_counter()
        with self._latest_lock:
            audio = self.latest_clip_audio.copy()
            sr = self.latest_clip_rate
            path = self.latest_clip_path if self.latest_clip_path.is_file() else self.last_clip_path
        if audio.size == 0:
            for candidate in (self.latest_clip_path, self.last_clip_path):
                if candidate.is_file():
                    try:
                        audio, sr = read_wav(candidate)
                        path = candidate
                        break
                    except Exception:
                        audio = np.zeros(0, np.float32)
        if audio.size == 0:
            self._error("echo", "no recently completed recording yet")
            return {
                "ok": False,
                "error": "No recent voice clip captured yet",
                "text": "[Echo last clip]",
                "mode": "echo",
                "ms": 0.0,
                "duration": 0.0,
                "coverage": 0.0,
                "usable": 0.0,
                "missing": [],
                "approximated": [],
                "plan": "",
                "played": False,
                "path": str(path),
            }
        out_rate = self.cfg.audio.output_rate
        rendered_audio = resample(audio, sr, out_rate) if sr != out_rate else audio
        dur = round(rendered_audio.size / out_rate, 2)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        queued = False
        if play and rendered_audio.size and self._running:
            self._mute_until = float("inf")
            queued = self._play.put(rendered_audio)
            if not queued:
                self._mute_until = time.monotonic() + self.cfg.audio.cooldown_ms / 1000.0
                self._error("echo", "audio playback queue busy")
        self.last_say_ms = ms
        self.counters["said"] += 1
        self.counters["echoed"] = self.counters.get("echoed", 0) + 1
        summary = {
            "ok": True,
            "text": f"[Echo last clip · {dur:.1f}s]",
            "mode": "echo",
            "ms": ms,
            "duration": dur,
            "seconds": dur,
            "coverage": 1.0,
            "usable": 1.0,
            "missing": [],
            "approximated": [],
            "plan": f'"{path.name}" (trimmed speech, {dur:.2f} s)',
            "played": queued,
            "path": str(path),
        }
        self.emit("echoed", **summary)
        self.emit("said", **{k: v for k, v in summary.items() if k != "ok"})
        return summary

    def echo_last(self) -> bool:
        """Archive A compatibility wrapper for queuing the last completed VAD recording."""
        if not self._running:
            self._error("echo", "no recently completed recording or output engine not running")
            return False
        res = self.echo_last_clip(play=True)
        return bool(res.get("ok") and res.get("played"))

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
            t_start = time.monotonic()
            audio_dur = audio.size / rate if rate else 0.0
            interrupted = False
            try:
                if out is None:
                    out = self.backend.open_output(rate)
                self._mute_until = float("inf")
                self.emit("speaking", on=True, seconds=audio_dur)
                for a in range(0, audio.size, block):
                    if self._play.gen != gen or self._stop.is_set():
                        interrupted = True
                        break
                    out.write(audio[a : a + block])
                # On real OS pipes (pacat), write() finishes before physical audio drains through the sink
                # and module-loopback. Wait for the remaining wall-clock playback duration while staying muted.
                if not interrupted and self.backend.name != "memory":
                    rem = audio_dur - (time.monotonic() - t_start)
                    if rem > 0.01:
                        self._stop.wait(min(rem, 15.0))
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
                    rem_guard = 0.0
                    if not interrupted and self.backend.name != "memory":
                        rem_guard = max(0.0, audio_dur - (time.monotonic() - t_start))
                    self._mute_until = time.monotonic() + rem_guard + self.cfg.audio.cooldown_ms / 1000.0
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
        """True when a real speech recogniser is loaded (otherwise Mimic-5 can speak/echo but not index words)."""
        return self.asr is not None and not isinstance(self.asr, NullASR)

    def reload_asr(self) -> str:
        """Load the speech model again (e.g. right after downloading one); used from the next utterance on."""
        self.asr, self.asr_status = load_asr(self.cfg.asr)
        self.emit("status", asr=self.asr_status, can_hear=self.can_hear)
        return self.asr_status

    # ------------------------------------------------------------------ housekeeping
    def _janitor_loop(self) -> None:
        n = 0
        interval = max(0, self.cfg.storage.backup_interval_minutes) * 60
        last_backup = time.monotonic() - max(0, interval - 60)
        while not self._stop.wait(3.0):
            n += 1
            try:
                self.store.flush()
                if n % 10 == 0:
                    self.store.expire()
                    if self.store.cap_bytes() > 0 and self.store.disk_bytes() > self.store.cap_bytes():
                        self.store.enforce_cap()
                if interval > 0 and self.store.rows and time.monotonic() - last_backup >= interval:
                    self.store.backup(keep=self.cfg.storage.backup_keep)
                    last_backup = time.monotonic()
            except Exception as exc:
                self._error("storage", exc)

    def stats(self) -> dict:
        s = self.store.stats()
        clip_path = str(self.latest_clip_path) if self.latest_clip_path.is_file() else (
            str(self.last_clip_path) if self.last_clip_path.is_file() else str(self.latest_clip_path)
        )
        s.update({
            "mode": self.cfg.planner.mode,
            "target_speaker": self.cfg.planner.speaker,
            "running": self._running,
            "listening": self.listening,
            "learning": self.learning,
            "speaking": self.speaking,
            "level_db": round(self.level_db, 1),
            "asr": self.asr_status,
            "backend": self.backend.name,
            "last_say_ms": round(self.last_say_ms, 1),
            "queued_utterances": self._learn_q.qsize(),
            "recognizing": self._recognizing,
            "last_recognition_ms": round(self.last_recognition_ms, 1),
            "latency": dict(self.latency),
            "latest_clip_s": round(self.latest_clip_duration, 2),
            "latest_clip_path": clip_path,
            "profile": self.cfg.general.profile,
            **self.counters,
        })
        if self.last_error:
            s["last_error"] = self.last_error
        return s
