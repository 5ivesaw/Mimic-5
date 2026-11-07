"""Who is talking? A small online clusterer over pitch + timbre features.

This is deliberately modest: it tells *voice groups* apart well enough to power
``mimic`` mode ("only use his words") and ``chaos`` mode ("a different person
every chunk"). If the optional Vosk speaker model is installed its x-vectors are
used instead, which is much sharper. Either way the groups can be renamed and
pinned in the UI / CLI.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from mimic5.dsp import PitchTrack, mfcc


@dataclass
class Speaker:
    id: int
    label: str
    feat: np.ndarray
    kind: str  # "mfcc" | "xvec"
    n: int = 1
    f0: float = 0.0
    pinned: bool = False
    created: float = 0.0
    last_seen: float = 0.0


def features(x: np.ndarray, pitch: PitchTrack, sr: int = 16000) -> tuple[np.ndarray, float]:
    """(feature vector, median f0). Vector = [log2 f0, mean MFCC 1..8 over the loudest voiced frames]."""
    c, erms = mfcc(x, sr)
    f0s = pitch.f0[pitch.f0 > 0]
    f0 = float(np.median(f0s)) if f0s.size else 0.0
    if c.shape[0] == 0:
        return np.zeros(9, np.float32), f0
    thr = np.percentile(erms, 40)
    sel = erms >= thr
    m = c[sel][:, 1:9].mean(axis=0) if sel.any() else c[:, 1:9].mean(axis=0)
    v = np.concatenate([[np.log2(f0) if f0 > 0 else 0.0], m]).astype(np.float32)
    return v, f0


def _dist_mfcc(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = a[0], b[0]
    dp = abs(pa - pb) / 0.25 if (pa > 0 and pb > 0) else 1.5  # 3 semitones == 1.0
    dm = float(np.mean(((a[1:] - b[1:]) / 3.5) ** 2))
    return float(np.sqrt(dp * dp + 0.5 * dm))


def _dist_xvec(a: np.ndarray, b: np.ndarray) -> float:
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return (1.0 - cos) / 0.45  # Vosk's guidance: cosine distance ~0.4-0.5 is the same-speaker boundary


@dataclass
class SpeakerBook:
    threshold: float = 1.0
    max_speakers: int = 24
    speakers: dict[int, Speaker] = field(default_factory=dict)
    _next: int = 1
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def assign(self, feat: np.ndarray, f0: float, kind: str = "mfcc", now: float = 0.0) -> tuple[int, bool]:
        """Return ``(speaker_id, created)``; updates the winning cluster's running mean."""
        with self._lock:
            best, bd = None, 1e9
            for s in self.speakers.values():
                if s.kind != kind or s.feat.shape != feat.shape:
                    continue
                d = _dist_xvec(s.feat, feat) if kind == "xvec" else _dist_mfcc(s.feat, feat)
                if d < bd:
                    best, bd = s, d
            if best is not None and (bd <= self.threshold or len(self.speakers) >= self.max_speakers):
                w = 1.0 / min(best.n + 1, 40)
                best.feat = (best.feat * (1 - w) + feat * w).astype(np.float32)
                best.n += 1
                best.f0 = best.f0 * (1 - w) + f0 * w if f0 > 0 else best.f0
                best.last_seen = now
                return best.id, False
            sid = self._next
            self._next += 1
            self.speakers[sid] = Speaker(sid, f"voice {sid}", feat.astype(np.float32), kind, 1, f0, False, now, now)
            return sid, True

    def get(self, sid: int) -> Speaker | None:
        return self.speakers.get(sid)

    def find(self, name_or_id: str | int) -> Speaker | None:
        with self._lock:
            try:
                return self.speakers.get(int(name_or_id))
            except (TypeError, ValueError):
                pass
            q = str(name_or_id).strip().lower()
            for s in self.speakers.values():
                if s.label.lower() == q:
                    return s
            return None
