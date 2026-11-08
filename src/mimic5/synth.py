"""Turn a :class:`~mimic5.planner.Plan` into audio: decode, level-match, pace, join.

Pacing & Joining:
1. *Pitch-Preserving WSOLA Pacing*: Rushed/fast-talking word clips shorter than ``cfg.min_word_ms``
   (or faster than ``cfg.target_wpm``) and any clip when ``cfg.speed != 1.0`` are time-stretched
   using Waveform Similarity Overlap-Add (`time_stretch_wsola`) so voice pitch (F0) stays natural
   while every word is clearly articulated.
2. *Contiguous natural neighbours* from the exact same utterance are joined seamlessly as spoken.
3. *Stitched words from separate clips* have their edges smoothly tapered (`smooth_word_edges`)
   and are separated by ``cfg.gap_ms`` (the **Word Space** slider) so words never collide into
   an inaudible machine-gun blur.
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
    nearest_zero_crossing,
    phase_aligned_crossfade,
    polish_speech,
    smooth_word_edges,
    time_stretch_wsola,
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
    release_ms = getattr(cfg, "release_ms", max(cfg.fade_ms * 2.5, 16.0))
    xf_n = max(1, int(cfg.crossfade_ms * ms))
    max_shift = int(0.005 * out_rate)
    user_speed = float(np.clip(getattr(cfg, "speed", 1.0), 0.35, 2.0))
    target_wpm = int(getattr(cfg, "target_wpm", 135))
    min_word_ms = float(getattr(cfg, "min_word_ms", 210.0))
    word_space_ms = max(0.0, float(getattr(cfg, "gap_ms", 65.0)))

    marks: list[tuple[int, int, str, int]] = []  # sample positions in the final buffer (best effort for the UI)
    out = np.zeros(int(cfg.lead_ms * ms), np.float32)
    prev: ClipRow | None = None
    prev_sub: tuple[float, float] | None = None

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
        lv = db(active_rms(x, out_rate))
        gain_db = float(np.clip(cfg.target_dbfs - lv, -18.0, 18.0))
        x = x * _db_to_gain(gain_db)

        # Pitch-preserving WSOLA time-stretching:
        # 1. Expand rushed/fast-talking clips up to natural syllable duration (min_word_ms / target_wpm)
        # 2. Apply user speed multiplier (speed < 1.0 = slower & clearer; speed > 1.0 = faster)
        n_words = max(1, r.n_words if it.sub_range is None else 1)
        clip_ms = (x.size / out_rate) * 1000.0
        wpm_floor_ms = (60000.0 / max(45, target_wpm)) * 0.48 if target_wpm > 0 else 0.0
        floor_ms = max(min_word_ms, wpm_floor_ms) * n_words
        rush_speed = 1.0
        if clip_ms < floor_ms and (len(clips) > 1 or clip_ms < 220.0 or abs(user_speed - 1.0) > 0.02):
            rush_speed = max(0.50, clip_ms / floor_ms)
        eff_speed = float(np.clip(user_speed * rush_speed, 0.38, 1.85))
        if abs(eff_speed - 1.0) >= 0.03:
            x = time_stretch_wsola(x, out_rate, eff_speed)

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

        in_fade_ms = 0.8 if natural_prev else cfg.fade_ms
        out_rel_ms = 0.8 if natural_next else release_ms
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
        elif word_space_ms > 0.5:
            # Separate stitched words: insert the configured inter-word spacing so words never blur together
            gap = np.zeros(int(word_space_ms * ms), np.float32)
            start = out.size + gap.size
            out = np.concatenate([out, gap, x])
            marks.append((start, out.size, r.text, r.speaker))
        else:
            # User explicitly set Word Space to 0 ms: phase-aligned crossfade
            start = max(0, out.size - xf_n)
            out = phase_aligned_crossfade(out, x, xf_n, max_shift)
            marks.append((start, out.size, r.text, r.speaker))

        prev = r
        prev_sub = it.sub_range
        store.touch(r)

    if prev is None:
        return Rendered(np.zeros(0, np.float32), out_rate, [])

    out = np.concatenate([out, np.zeros(int(cfg.tail_ms * ms), np.float32)])
    if getattr(cfg, "polish", True):
        out = polish_speech(out, out_rate, presence=True)
    else:
        out = fade(out, fade_n, fade_n)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.95:
            out = np.tanh(out / peak * 1.4) * (0.95 / float(np.tanh(1.4)))

    segs = [(a / out_rate, b / out_rate, t, s) for a, b, t, s in marks]
    return Rendered(out.astype(np.float32, copy=False), out_rate, segs)
