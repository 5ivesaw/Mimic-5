"""Streaming voice-activity detection: turns a continuous audio stream into utterances.

A noise-floor-tracking energy gate on the 300-3400 Hz speech band. It is not
meant to be clever - it just has to be cheap (one 512-point FFT per 10 ms) and
conservative. Non-speech that sneaks through (explosions, music hits) is
rejected later by the voiced-ratio and spectral-flatness checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mimic5.config import VadCfg
from mimic5.dsp import frame_signal

SR = 16000
HOP = SR // 100  # 10 ms
WIN = 2 * HOP  # 20 ms
NFFT = 512
_W = np.hanning(WIN).astype(np.float32)
_W2 = float(np.sum(_W**2))
_BINS = slice(int(300 * NFFT / SR), int(3400 * NFFT / SR) + 1)


@dataclass
class Utterance:
    samples: np.ndarray  # float32 mono, 16 kHz
    t0: float  # seconds since the stream started
    peak_db: float
    floor_db: float

    @property
    def duration(self) -> float:
        return self.samples.size / SR


def band_db(frames: np.ndarray) -> np.ndarray:
    """Speech-band level of each frame in dBFS (a full-scale in-band sine reads about -3 dB)."""
    X = np.abs(np.fft.rfft(frames * _W, n=NFFT, axis=1)) ** 2
    energy = (2.0 / NFFT) * X[:, _BINS].sum(axis=1)
    rms = np.sqrt(energy / _W2 + 1e-20)
    return 20.0 * np.log10(rms + 1e-10)


class VadSegmenter:
    def __init__(self, cfg: VadCfg):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._carry = np.zeros(0, np.float32)
        self._hist = np.zeros(0, np.float32)  # audio since _hist_start (absolute sample index)
        self._hist_start = 0
        self._pos = 0  # absolute index of the next frame to be analysed
        self.floor_db = -70.0
        self._warm = 0
        self._in_speech = False
        self._run = 0  # consecutive speech frames (idle) / silent frames (speech)
        self._utt_start = 0
        self._last_speech_end = 0
        self._db: list[float] = []
        self.level_db = -100.0

    # ------------------------------------------------------------------ public
    def push(self, block: np.ndarray) -> list[Utterance]:
        block = np.asarray(block, dtype=np.float32)
        if block.size == 0:
            return []
        buf = np.concatenate([self._carry, block]) if self._carry.size else block
        self._hist = np.concatenate([self._hist, block]) if self._hist.size else block.copy()
        n = 0 if buf.size < WIN else 1 + (buf.size - WIN) // HOP
        if n == 0:
            self._carry = buf
            return []
        frames = frame_signal(np.ascontiguousarray(buf), WIN, HOP)
        levels = band_db(frames)
        self._carry = buf[n * HOP :].copy()
        out: list[Utterance] = []
        for lv in levels:
            u = self._step(float(lv))
            if u is not None:
                out.append(u)
            self._pos += HOP
        self.level_db = float(levels[-1])
        self._trim()
        return out

    def flush(self) -> list[Utterance]:
        out = []
        if self._in_speech:
            u = self._finish(self._last_speech_end)
            if u is not None:
                out.append(u)
        self._in_speech = False
        self._run = 0
        return out

    # ------------------------------------------------------------------ internals
    def _is_speech(self, db: float) -> bool:
        return db > max(self.floor_db + self.cfg.margin_db, self.cfg.abs_min_db)

    def _step(self, db: float) -> Utterance | None:
        c = self.cfg
        if self._warm < 12:  # learn the room tone from the first 120 ms
            self.floor_db = db if self._warm == 0 else min(self.floor_db, 0.5 * (self.floor_db + db))
            self._warm += 1
            return None
        speech = self._is_speech(db)
        if not speech:
            k = 0.3 if db < self.floor_db else 0.04
            self.floor_db += (db - self.floor_db) * k
        elif self._in_speech:
            self.floor_db += (min(db, self.floor_db + 6) - self.floor_db) * 0.0015  # constant hum becomes the floor
        frame_end = self._pos + WIN
        if not self._in_speech:
            self._run = self._run + 1 if speech else 0
            if self._run >= max(1, c.onset_ms // 10):
                self._in_speech = True
                self._utt_start = max(self._hist_start, frame_end - self._run * HOP - WIN - c.preroll_ms * SR // 1000)
                self._last_speech_end = frame_end
                self._run = 0
                self._db = [db]
            return None
        self._db.append(db)
        if speech:
            self._run = 0
            self._last_speech_end = frame_end
        else:
            self._run += 1
            if self._run >= max(1, c.hang_ms // 10):
                return self._finish(self._last_speech_end)
        if (frame_end - self._utt_start) / SR >= c.max_utt_s:
            return self._force_split(frame_end)
        return None

    def _slice(self, a: int, b: int) -> np.ndarray:
        a = max(a, self._hist_start)
        return self._hist[a - self._hist_start : b - self._hist_start].copy()

    def _finish(self, speech_end: int) -> Utterance | None:
        c = self.cfg
        end = min(speech_end + min(c.hang_ms, 140) * SR // 1000, self._hist_start + self._hist.size)
        x = self._slice(self._utt_start, end)
        floor = self.floor_db
        peak = max(self._db) if self._db else -100.0
        t0 = self._utt_start / SR
        self._in_speech = False
        self._run = 0
        self._db = []
        if x.size < c.min_speech_ms * SR // 1000:
            return None
        return Utterance(x, t0, peak, floor)

    def _force_split(self, frame_end: int) -> Utterance | None:
        """A very long utterance is cut at its quietest recent moment, so words are not guillotined."""
        look = min(len(self._db), 200)  # last 2 s
        tail = np.asarray(self._db[-look:])
        i = int(np.argmin(tail))
        cut = frame_end - (look - i) * HOP + WIN // 2
        u = self._finish(cut)
        self._in_speech = True
        self._utt_start = cut
        self._last_speech_end = frame_end
        self._db = list(tail[i:])
        self._run = 0
        return u

    def _trim(self) -> None:
        keep_from = (self._utt_start if self._in_speech else self._pos) - (self.cfg.preroll_ms + 400) * SR // 1000
        drop = keep_from - self._hist_start
        if drop > 16000:
            self._hist = self._hist[drop:]
            self._hist_start = keep_from
