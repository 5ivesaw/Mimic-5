"""Turn a :class:`~mimic5.planner.Plan` into audio: decode, level-match, join.

Joins are selected adaptively based on the acoustic characteristics of each boundary:
1. *Contiguous natural neighbours* from the same utterance are joined exactly as spoken.
2. *Consonant / plosive / fricative boundaries* (e.g. s, t, k, p, f, sh) use crisp zero-crossing
   alignment and short micro-fades so consonant bursts are never smeared by long crossfades.
3. *Ragged voiced-to-voiced boundaries* use a single phase-aligned equal-power crossfade
   (searching +-5 ms for glottal-pulse phase lock) without double-fading beforehand.
4. *Clean pause boundaries* use smooth syllable tail releases and a brief natural breath gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mimic5.codec import resample
from mimic5.config import SynthCfg
from mimic5.dsp import (
    active_rms,
    db,
    extract_subword_slice,
    fade,
    is_consonant_edge,
    nearest_zero_crossing,
    phase_aligned_crossfade,
    polish_speech,
    smooth_word_edges,
)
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


def render(plan: Plan, store: ClipStore, cfg: SynthCfg | None = None, out_rate: int = 48000) -> Rendered:
    cfg = cfg or SynthCfg()
    ms = out_rate / 1000.0
    fade_n = max(1, int(cfg.fade_ms * ms))
    release_ms = getattr(cfg, "release_ms", max(cfg.fade_ms * 2.5, 14.0))
    xf_n = max(1, int(cfg.crossfade_ms * ms))
    max_shift = int(0.005 * out_rate)
    marks: list[tuple[int, int, str, int]] = []  # sample positions in the final buffer (best effort for the UI)
    out = np.zeros(int(cfg.lead_ms * ms), np.float32)
    prev: ClipRow | None = None
    prev_sub: tuple[float, float] | None = None
    prev_was_consonant_end = False

    clips = plan.clips
    for idx, it in enumerate(clips):
        r = it.clip
        assert r is not None
        raw = store.read(r)
        if it.sub_range is not None:
            raw = extract_subword_slice(raw, r.rate, it.sub_range)
        x = resample(raw, r.rate, out_rate) if r.rate != out_rate else raw.copy()
        if x.size == 0:
            continue

        # Active-speech RMS normalization so whispers and shouts match target_dbfs
        lv = db(active_rms(x))
        gain_db = float(np.clip(cfg.target_dbfs - lv, -18.0, 18.0))
        x = x * _db_to_gain(gain_db)

        natural_prev = (
            prev is not None
            and prev_sub is None
            and it.sub_range is None
            and prev.utt_id == r.utt_id
            and prev.w1 == r.w0
        )
        next_clip = clips[idx + 1].clip if idx + 1 < len(clips) else None
        next_sub = clips[idx + 1].sub_range if idx + 1 < len(clips) else None
        natural_next = (
            next_clip is not None
            and it.sub_range is None
            and next_sub is None
            and r.utt_id == next_clip.utt_id
            and r.w1 == next_clip.w0
        )

        cons_start = is_consonant_edge(x, out_rate, "left")
        cons_end = is_consonant_edge(x, out_rate, "right")

        # Determine whether this join will use a phase-aligned crossfade
        ragged_prev = (
            prev is not None
            and not natural_prev
            and not cons_start
            and not prev_was_consonant_end
            and (prev.right_clean < 0.78 or r.left_clean < 0.78 or prev.forced or r.forced or it.sub_range is not None or prev_sub is not None)
        )
        ragged_next = (
            next_clip is not None
            and not natural_next
            and not cons_end
            and (r.right_clean < 0.78 or next_clip.left_clean < 0.78 or r.forced or next_clip.forced or it.sub_range is not None or next_sub is not None)
        )

        # Avoid double-fading an edge that will immediately undergo equal-power crossfading
        in_fade_ms = 0.8 if (natural_prev or ragged_prev) else (2.2 if cons_start else cfg.fade_ms)
        out_rel_ms = 0.8 if (natural_next or ragged_next) else (3.5 if cons_end else release_ms)
        x = smooth_word_edges(
            x,
            out_rate,
            in_fade_ms,
            out_rel_ms,
            1.0 if natural_prev else r.left_clean,
            1.0 if natural_next else r.right_clean,
        )

        if prev is None:
            start = out.size
            out = np.concatenate([out, x])
            marks.append((start, out.size, r.text, r.speaker))
        elif natural_prev:
            # Spoken together in the same utterance: join at nearest zero crossing with micro-crossfade
            cut_a = nearest_zero_crossing(out, len(out) - 1, max(16, int(0.002 * out_rate)))
            if cut_a < len(out):
                out = out[:cut_a]
            start = max(0, out.size - fade_n)
            out = phase_aligned_crossfade(out, x, min(fade_n * 2, int(0.006 * out_rate)), max_shift // 2)
            marks.append((start, out.size, r.text, r.speaker))
        elif cons_start or prev_was_consonant_end:
            # Crisp consonant boundary: keep plosive/fricative onset intact with a short gap and zero-crossing align
            c_gap_ms = getattr(cfg, "consonant_gap_ms", min(cfg.gap_ms, 8.0))
            gap = np.zeros(int(c_gap_ms * ms), np.float32)
            start = out.size + gap.size
            out = np.concatenate([out, gap, x])
            marks.append((start, out.size, r.text, r.speaker))
        elif ragged_prev:
            # Forced cut or mid-vowel seam: phase-locked equal-power crossfade removes boundary click
            start = max(0, out.size - xf_n)
            out = phase_aligned_crossfade(out, x, xf_n, max_shift)
            marks.append((start, out.size, r.text, r.speaker))
        else:
            # Clean pause cut: insert a brief natural breath gap and soft overlap
            gap_dur = min(cfg.gap_ms, max(6.0, r.pre_gap_ms * 0.30)) if r.pre_gap_ms > 0 else cfg.gap_ms * 0.65
            gap = np.zeros(int(gap_dur * ms), np.float32)
            out = np.concatenate([out, gap])
            start = max(0, out.size - fade_n)
            out = phase_aligned_crossfade(out, x, fade_n, max_shift // 2)
            marks.append((start, out.size, r.text, r.speaker))

        prev = r
        prev_sub = it.sub_range
        prev_was_consonant_end = cons_end
        store.touch(r)

    if prev is None:
        return Rendered(np.zeros(0, np.float32), out_rate, [])

    out = np.concatenate([out, np.zeros(int(cfg.tail_ms * ms), np.float32)])
    if getattr(cfg, "polish", True):
        out = polish_speech(out, out_rate, presence=True)
    else:
        out = fade(out, fade_n, fade_n)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > cfg.limiter_ceiling:
            out = np.tanh(out / peak * 1.4) * (cfg.limiter_ceiling / float(np.tanh(1.4)))

    segs = [(a / out_rate, b / out_rate, t, s) for a, b, t, s in marks]
    return Rendered(out.astype(np.float32, copy=False), out_rate, segs)
