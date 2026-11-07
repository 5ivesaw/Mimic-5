"""Turn a :class:`~mimic5.planner.Plan` into audio: decode, level-match, join.

Joins follow one rule: *never disturb what is already glued*. Two clips that
were neighbours in the original utterance are butted together exactly as spoken
(with their original pause, if any). Anything else gets short fades and either a
brief gap (clean edges) or a crossfade (ragged edges), which is the audible
"ransom note" seam that makes the effect work.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mimic5.codec import resample
from mimic5.config import SynthCfg
from mimic5.dsp import crossfade_concat, fade
from mimic5.planner import Plan
from mimic5.store import ClipRow, ClipStore


@dataclass
class Rendered:
    audio: np.ndarray
    rate: int
    segments: list[tuple[float, float, str, int]] = field(default_factory=list)  # (start s, end s, text, speaker id)

    @property
    def duration(self) -> float:
        return self.audio.size / self.rate if self.rate else 0.0


def _db_to_gain(db_: float) -> float:
    return float(10.0 ** (db_ / 20.0))


def render(plan: Plan, store: ClipStore, cfg: SynthCfg, out_rate: int = 48000) -> Rendered:
    ms = out_rate / 1000.0
    fade_n = int(cfg.fade_ms * ms)
    xf_n = int(cfg.crossfade_ms * ms)
    marks: list[tuple[int, int, str, int]] = []  # sample positions in the final buffer (best effort for the UI)
    out = np.zeros(int(cfg.lead_ms * ms), np.float32)
    prev: ClipRow | None = None
    for it in plan.items:
        row = it.clip
        if row is None:
            continue
        x = resample(store.read(row), row.rate, out_rate)
        if x.size == 0:
            continue
        gain = float(np.clip(cfg.target_dbfs - row.rms_db, cfg.min_gain_db, cfg.max_gain_db))
        x = x * _db_to_gain(gain)
        store.touch(row)
        natural = prev is not None and prev.utt_id == row.utt_id and prev.w1 == row.w0 and row.utt_id != 0
        start = out.size
        if prev is None:
            x = fade(x, fade_n, 0)
            out = np.concatenate([out, x])
        elif natural:
            gap = min(row.pre_gap_ms, cfg.natural_gap_max_ms)
            if gap > 3.0:
                out = np.concatenate([out, np.zeros(int(gap * ms), np.float32)])
            out = np.concatenate([out, x])
            start = out.size - x.size
        else:
            ragged = min(prev.right_clean, row.left_clean) < 0.4
            out = fade(out, 0, fade_n) if out.size else out
            x = fade(x, fade_n, 0)
            if ragged and xf_n > 0:
                start = max(out.size - min(xf_n, out.size // 2, x.size // 2), 0)
                out = crossfade_concat(out, x, xf_n)
            else:
                out = np.concatenate([out, np.zeros(int(cfg.gap_ms * ms), np.float32)])
                start = out.size
                out = np.concatenate([out, x])
        marks.append((start, start + x.size, it.used, row.speaker))
        prev = row
    if prev is None:  # nothing could be said: return silence of length zero, not a silent file
        return Rendered(np.zeros(0, np.float32), out_rate, [])
    out = fade(out, 0, fade_n)
    out = np.concatenate([out, np.zeros(int(cfg.tail_ms * ms), np.float32)])
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.95:
        out = out * (0.95 / peak)
    segs = [(a / out_rate, b / out_rate, t, s) for a, b, t, s in marks]
    return Rendered(out.astype(np.float32), out_rate, segs)
