"""The Chain-Lock Slicer: where may an utterance be cut without it sounding cut?

Input  : one utterance and its word timestamps (from Vosk, or from an aligner).
Output : clips - single words that can be lifted out cleanly, and *locked
         phrases* whose words are glued together by coarticulation and must travel
         together.

How a seam between two words is judged (all numpy, ~1 ms per utterance):

1. **Refine.**  ASR timestamps are good to ~30-50 ms, so each seam is snapped to
   the energy minimum of the 10 ms RMS envelope inside +-40 ms of the claimed
   boundary.
2. **Measure.**  ``depth``  = how far the envelope falls at that minimum, relative
   to the quieter word and the room-tone floor (0 = silence, 1 = no dip at all).
   ``pause`` = how long the signal stays near the floor around the minimum.
3. **Decide.**  A seam is CLEAN when there is a real pause (>= ``min_gap_ms`` and
   deep enough) *or* the energy dip is deep even with no pause at all (a stop
   consonant's closure: "ca|t" "d|og").  Otherwise it BLEEDS: the vocal cords kept
   going across the boundary ("where|is", "hell|o my").
4. **Chain.**  Words joined by bleeding seams are fused into a locked phrase (up
   to ``max_chain`` words; longer chains are split at their least-bad seam).

Everything downstream - search, join cost, gain - sees only the resulting clips.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mimic5.asr import WordStamp
from mimic5.config import SlicerCfg
from mimic5.dsp import (
    Envelope,
    PitchTrack,
    db,
    envelope,
    fade,
    nearest_zero_crossing,
    pitch_track,
    rms,
    spectral_centroid,
    spectral_flatness,
)
from mimic5.lexicon import canon

SR = 16000


@dataclass
class Seam:
    index: int  # between word[index] and word[index+1]
    t_cut: float  # energy minimum
    gap_ms: float  # what the recogniser claimed
    pause_ms: float  # measured near-silence around the minimum
    depth: float  # 0 = silent dip, 1 = no dip
    clean: bool
    score: float  # 0..1 cleanliness
    reason: str
    left_end: float = 0.0  # where the left clip should stop / the right clip start (differ when a pause is split)
    right_start: float = 0.0


@dataclass
class ClipCandidate:
    text: str
    w0: int  # index of the first word within the utterance (counting only the words the ASR gave us)
    w1: int  # one past the last
    samples: np.ndarray  # float32, 16 kHz
    f0: float
    rms_db: float
    centroid: float
    flatness: float
    voiced_ratio: float
    left_clean: float
    right_clean: float
    pre_gap_ms: float
    quality: float
    forced: bool = False
    start: float = 0.0
    end: float = 0.0

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    @property
    def duration_ms(self) -> float:
        return 1000.0 * self.samples.size / SR


@dataclass
class SliceResult:
    clips: list[ClipCandidate] = field(default_factory=list)
    seams: list[Seam] = field(default_factory=list)
    words: list[WordStamp] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)  # (text, why)


def _peak(env: Envelope, t0: float, t1: float) -> float:
    seg = env.slice(t0, t1)
    return float(np.percentile(seg, 90)) if seg.size else 0.0


def analyze_seams(x: np.ndarray, words: list[WordStamp], env: Envelope, cfg: SlicerCfg) -> list[Seam]:
    floor = float(np.percentile(env.rms, 5)) + 1e-7
    hop_ms = 1000.0 * env.hop / env.sr
    seams: list[Seam] = []
    for i in range(len(words) - 1):
        a, b = words[i], words[i + 1]
        gap_ms = 1000.0 * (b.start - a.end)
        dur_a, dur_b = max(a.end - a.start, 0.03), max(b.end - b.start, 0.03)
        lo = max(a.end - 0.040, a.start + 0.30 * dur_a)
        hi = min(b.start + 0.040, b.end - 0.30 * dur_b)
        if hi <= lo:
            lo = hi = 0.5 * (a.end + b.start)
        i0, i1 = env.index(lo), env.index(hi)
        if i1 < i0:
            i0, i1 = i1, i0
        seg = env.rms[i0 : i1 + 1]
        m = i0 + int(np.argmin(seg)) if seg.size else i0
        emin = float(env.rms[m]) if env.rms.size else 0.0
        ref = max(min(_peak(env, a.start, a.end), _peak(env, b.start, b.end)), floor * 2)
        depth = float(np.clip((emin - floor) / max(ref - floor, 1e-9), 0.0, 1.0))
        # contiguous near-silence around the minimum
        thr = floor + 0.15 * (ref - floor)
        lo = m
        while lo > 0 and env.rms[lo - 1] < thr:
            lo -= 1
        r = m
        while r < env.rms.size - 1 and env.rms[r + 1] < thr:
            r += 1
        pause_ms = (r - lo + 1) * hop_ms if env.rms[m] < thr else 0.0
        t_cut = float(env.time(m))
        pause_ok = pause_ms >= cfg.min_gap_ms and depth <= cfg.gap_depth
        dip_ok = depth <= cfg.dip_ratio
        clean = bool(pause_ok or dip_ok)
        s_gap = float(np.clip(pause_ms / 60.0, 0, 1)) * float(np.clip(1.0 - depth / max(cfg.gap_depth, 1e-6), 0, 1) ** 0.5)
        s_dip = float(np.clip(1.0 - depth / 0.6, 0, 1))
        score = max(s_gap, s_dip)
        if clean:
            score = max(score, 0.55)
        else:
            score = min(score, 0.45)
        pad = cfg.edge_pad_ms / 1000.0
        half = 0.5 * pause_ms / 1000.0
        shrink = max(half - pad, 0.0) if pause_ok else 0.0
        reason = "pause" if pause_ok else ("dip" if dip_ok else "bleed")
        l_end, r_start = t_cut - shrink, t_cut + shrink
        if pause_ok:
            # Soft consonants (th, f, h) carry so little energy that an RMS envelope calls them "silence".
            # Never trim a word tighter than the recogniser itself says it is.
            l_end = max(l_end, a.end - 0.005)
            r_start = min(r_start, b.start + 0.005)
            if l_end > r_start:
                l_end = r_start = 0.5 * (l_end + r_start)
        seams.append(Seam(i, t_cut, gap_ms, pause_ms, depth, clean, score, reason, l_end, r_start))
    return seams


def _edge_times(env: Envelope, words: list[WordStamp], floor: float, pad: float, n: int) -> tuple[float, float]:
    """Utterance onset and offset (outer edges), with a little room tone kept."""
    w0, w1 = words[0], words[-1]
    pk0 = _peak(env, w0.start, w0.end)
    thr0 = floor + 0.12 * max(pk0 - floor, 0.0)
    a = env.index(max(w0.start - 0.05, 0.0))
    b = env.index(w0.start + 0.03)
    idx = np.nonzero(env.rms[a : b + 1] > thr0)[0]
    onset = float(env.time(a + int(idx[0]))) if idx.size else w0.start
    pk1 = _peak(env, w1.start, w1.end)
    thr1 = floor + 0.12 * max(pk1 - floor, 0.0)
    a = env.index(w1.end - 0.03)
    b = env.index(min(w1.end + 0.06, (n / SR)))
    idx = np.nonzero(env.rms[a : b + 1] > thr1)[0]
    offset = float(env.time(a + int(idx[-1]))) if idx.size else w1.end
    onset, offset = min(onset, w0.start), max(offset, w1.end)  # soft first/last consonants: trust the recogniser
    return max(onset - pad, 0.0), min(offset + pad, n / SR)


def slice_utterance(
    x: np.ndarray,
    words_in: list[WordStamp],
    cfg: SlicerCfg,
    pitch: PitchTrack | None = None,
    min_conf: float = 0.0,
) -> SliceResult:
    """Cut an utterance into reusable clips. ``words_in`` may contain unknowns (they are never used, only respected)."""
    x = np.asarray(x, dtype=np.float32)
    res = SliceResult()
    words: list[WordStamp] = []
    for w in words_in:
        c = canon(w.word)
        unknown = (not c) or w.word.startswith("[") or w.conf < min_conf
        words.append(WordStamp(c if not unknown else "", w.start, w.end, w.conf))
    res.words = words
    if not words or x.size < SR // 10:
        return res
    env = envelope(x, SR, 10.0, 5.0, 3)
    floor = float(np.percentile(env.rms, 5)) + 1e-7
    pitch = pitch or pitch_track(x, SR)
    seams = analyze_seams(x, words, env, cfg)
    res.seams = seams
    pad = cfg.edge_pad_ms / 1000.0
    t_on, t_off = _edge_times(env, words, floor, pad, x.size)

    # ---- chain-lock: fuse words across bleeding seams
    chains: list[tuple[int, int]] = []
    i = 0
    while i < len(words):
        j = i
        while j < len(words) - 1 and not seams[j].clean:
            j += 1
        chains.append((i, j))
        i = j + 1
    final: list[tuple[int, int, bool]] = []  # (first, last, was_split)
    for a, b in chains:
        stack = [(a, b, False)]
        while stack:
            s, e, split = stack.pop(0)
            if e - s + 1 <= cfg.max_chain:
                final.append((s, e, split))
                continue
            k = max(range(s, e), key=lambda q: (seams[q].score, -abs(q - (s + e) / 2)))  # least-bad seam, near the middle
            stack = [(s, k, True), (k + 1, e, True), *stack]
    final.sort()

    def left_edge(w: int) -> tuple[float, float]:
        """(time, cleanliness) of the left boundary of word index w."""
        if w == 0:
            return t_on, 1.0
        sm = seams[w - 1]
        return sm.right_start, sm.score

    def right_edge(w: int) -> tuple[float, float]:
        if w == len(words) - 1:
            return t_off, 1.0
        sm = seams[w]
        return sm.left_end, sm.score

    def emit(first: int, last: int, forced: bool, t0: float, c0: float, t1: float, c1: float) -> None:
        text = " ".join(w.word for w in words[first : last + 1])
        if any(not words[k].word for k in range(first, last + 1)):
            return
        # For forced cuts out of a bleeding phrase, keep a 10 ms acoustic handle on each side
        # so the vowel/consonant transition can be smoothly crossfaded instead of sounding chopped.
        handle = 0.010 if forced else 0.0
        t0_adj = max(0.0, t0 - handle)
        t1_adj = min(x.size / SR, t1 + handle)
        s_i = nearest_zero_crossing(x, int(t0_adj * SR), int(0.004 * SR))
        e_i = nearest_zero_crossing(x, int(t1_adj * SR), int(0.004 * SR))
        if e_i <= s_i:
            return
        clip = x[s_i:e_i].copy()
        # Apply a subtle 3.5 ms raised-cosine anti-click micro-taper at storage time
        micro_in = int(0.0035 * SR) if c0 >= 0.5 else int(0.007 * SR)
        micro_out = int(0.0045 * SR) if c1 >= 0.5 else int(0.009 * SR)
        clip = fade(clip, micro_in, micro_out)
        dur_ms = 1000.0 * clip.size / SR
        n_words = last - first + 1
        if dur_ms < cfg.min_clip_ms or dur_ms > cfg.max_clip_ms * max(1, n_words):
            res.rejected.append((text, f"length {dur_ms:.0f} ms"))
            return
        e_c = envelope(clip, SR, 10.0, 5.0, 1).rms
        act = np.nonzero(e_c >= 0.15 * float(e_c.max()))[0] if e_c.size else np.zeros(0, int)
        lvl = rms(clip[int(act[0]) * 80 : int(act[-1]) * 80 + 160] if act.size else clip)
        rms_db = db(lvl)
        flat = spectral_flatness(clip, SR)
        if rms_db < cfg.min_clip_db:
            res.rejected.append((text, f"too quiet ({rms_db:.0f} dB)"))
            return
        if flat > cfg.max_flatness:
            res.rejected.append((text, f"noise-like (flatness {flat:.2f})"))
            return
        ta, tb = s_i / SR, e_i / SR
        f0 = pitch.median_f0(ta, tb)
        voiced = pitch.voiced_ratio(ta, tb)
        conf = float(np.mean([w.conf for w in words[first : last + 1]]))
        edge = 0.5 * (c0 + c1)
        level = float(np.clip((rms_db + 45.0) / 25.0, 0, 1))
        tonal = float(1.0 - np.clip(flat / max(cfg.max_flatness, 1e-6), 0, 1))
        per_word = dur_ms / max(n_words, 1)
        plaus = 1.0 if 110.0 <= per_word <= 1100.0 else 0.5
        q = 0.35 * edge + 0.20 * level + 0.20 * tonal + 0.15 * min(conf, 1.0) + 0.10 * plaus
        if forced:
            q *= 0.75
        if first == 0:
            pre_gap = 0.0
        else:
            pre_gap = max(0.0, 1000.0 * (ta - (seams[first - 1].left_end)))
        res.clips.append(ClipCandidate(text, first, last + 1, clip, f0, rms_db, spectral_centroid(clip, SR), flat, voiced,
                                       c0, c1, min(pre_gap, 400.0), float(np.clip(q, 0, 1)), forced, ta, tb))

    for first, last, _split in final:
        t0, c0 = left_edge(first)
        t1, c1 = right_edge(last)
        emit(first, last, False, t0, c0, t1, c1)
        # words lifted out of the middle of a locked phrase: lower priority, but better than nothing
        if cfg.forced_cuts and last > first:
            for k in range(first, last + 1):
                ft0, fc0 = (t0, c0) if k == first else (seams[k - 1].t_cut, seams[k - 1].score)
                ft1, fc1 = (t1, c1) if k == last else (seams[k].t_cut, seams[k].score)
                if k == first and k == last:
                    continue
                emit(k, k, True, ft0, fc0, ft1, fc1)
    return res
