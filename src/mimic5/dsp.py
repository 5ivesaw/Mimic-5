"""Signal-processing primitives. Pure numpy, vectorised, no model weights.

Everything here is designed to run in a few milliseconds per utterance on a
modest dual-core laptop: frame features are computed once per utterance and
reused by the slicer, the clip scorer and the speaker clusterer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

EPS = 1e-12
SR = 16000  # working rate for analysis


def db(a: float) -> float:
    return float(20.0 * np.log10(max(float(a), 1e-10)))


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + EPS))


def active_rms(x: np.ndarray, sr: int = SR) -> float:
    """RMS of the active voiced/speech portion of a clip, ignoring quiet padding."""
    if x.size == 0:
        return 0.0
    e = envelope(x, sr, 10.0, 5.0, 1).rms
    if e.size == 0:
        return rms(x)
    pk = float(e.max())
    if pk <= 1e-7:
        return rms(x)
    sel = e >= 0.18 * pk
    if not np.any(sel):
        return rms(x)
    return float(np.sqrt(np.mean(np.square(e[sel], dtype=np.float64)) + EPS))


def frame_signal(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    x = np.ascontiguousarray(x)
    if x.size < frame_len:
        return np.empty((0, frame_len), dtype=x.dtype)
    n = 1 + (x.size - frame_len) // hop
    s = x.strides[0]
    return np.lib.stride_tricks.as_strided(x, shape=(n, frame_len), strides=(hop * s, s), writeable=False)


# --------------------------------------------------------------------------- envelope


@dataclass
class Envelope:
    """Short-time RMS. Frame i is centred at (i*hop + win/2) samples."""

    rms: np.ndarray
    hop: int
    win: int
    sr: int

    def time(self, i: np.ndarray | int) -> np.ndarray | float:
        return (np.asarray(i) * self.hop + self.win / 2.0) / self.sr

    def index(self, t: float) -> int:
        return int(np.clip(round((t * self.sr - self.win / 2.0) / self.hop), 0, max(0, self.rms.size - 1)))

    def slice(self, t0: float, t1: float) -> np.ndarray:
        a, b = self.index(t0), self.index(t1)
        if b < a:
            a, b = b, a
        return self.rms[a : b + 1]


def envelope(x: np.ndarray, sr: int = SR, win_ms: float = 10.0, hop_ms: float = 5.0, smooth: int = 3) -> Envelope:
    win = max(2, int(sr * win_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    x = np.asarray(x, dtype=np.float64)
    if x.size < win:
        x = np.concatenate([x, np.zeros(win - x.size)])
    c = np.concatenate([[0.0], np.cumsum(np.square(x))])
    n = (x.size - win) // hop + 1
    starts = np.arange(n) * hop
    e = np.sqrt(np.maximum((c[starts + win] - c[starts]) / win, 0.0))
    if smooth > 1 and e.size >= smooth:
        k = np.ones(smooth) / smooth
        e = np.convolve(np.pad(e, (smooth // 2, smooth - 1 - smooth // 2), mode="edge"), k, mode="valid")
    return Envelope(e.astype(np.float32), hop, win, sr)


# --------------------------------------------------------------------------- pitch (YIN)


@dataclass
class PitchTrack:
    f0: np.ndarray  # Hz, 0 where unvoiced
    voicing: np.ndarray  # 0..1
    hop: int
    offset: int  # sample index of frame 0's centre
    sr: int

    def time(self, i: np.ndarray | int) -> np.ndarray | float:
        return (np.asarray(i) * self.hop + self.offset) / self.sr

    def range(self, t0: float, t1: float) -> slice:
        a = int(np.ceil((t0 * self.sr - self.offset) / self.hop))
        b = int(np.floor((t1 * self.sr - self.offset) / self.hop)) + 1
        return slice(max(a, 0), max(b, 0))

    def median_f0(self, t0: float, t1: float) -> float:
        s = self.range(t0, t1)
        f = self.f0[s]
        f = f[f > 0]
        return float(np.median(f)) if f.size else 0.0

    def voiced_ratio(self, t0: float, t1: float) -> float:
        s = self.range(t0, t1)
        v = self.voicing[s]
        return float(np.mean(v > 0.5)) if v.size else 0.0


def pitch_track(
    x: np.ndarray, sr: int = SR, hop: int = 160, fmin: float = 65.0, fmax: float = 450.0, thr: float = 0.20
) -> PitchTrack:
    """Batched YIN fundamental-frequency tracker (de Cheveigné & Kawahara, 2002)."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    W = int(0.030 * sr)
    tau_max = int(sr / fmin) + 1
    tau_min = max(2, int(sr / fmax))
    L = W + tau_max
    frames = frame_signal(x, L, hop)
    nf = len(frames)
    offset = W // 2
    if nf == 0:
        z = np.zeros(0, np.float32)
        return PitchTrack(z, z, hop, offset, sr)
    N = 1 << int(np.ceil(np.log2(L + W)))
    A = np.fft.rfft(frames[:, :W], n=N, axis=1)
    B = np.fft.rfft(frames, n=N, axis=1)
    r = np.fft.irfft(np.conj(A) * B, n=N, axis=1)[:, : tau_max + 1]
    cs = np.concatenate([np.zeros((nf, 1)), np.cumsum(np.square(frames), axis=1)], axis=1)
    e0 = cs[:, W]
    taus = np.arange(tau_max + 1)
    etau = cs[:, W + taus] - cs[:, taus]
    d = e0[:, None] + etau - 2.0 * r
    d[:, 0] = 0.0
    csum = np.cumsum(d[:, 1:], axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(csum, 1e-12)

    sub = cmnd[:, tau_min : tau_max]
    below = sub < thr
    any_below = below.any(axis=1)
    first = np.where(any_below, np.argmax(below, axis=1), np.argmin(sub, axis=1)) + tau_min
    rows = np.arange(nf)
    t = first.copy()
    for _ in range(80):  # walk down to the local minimum of the first dip
        nxt = np.minimum(t + 1, tau_max - 1)
        move = cmnd[rows, nxt] < cmnd[rows, t]
        if not move.any():
            break
        t = np.where(move, nxt, t)
    y0 = cmnd[rows, np.maximum(t - 1, 1)]
    y1 = cmnd[rows, t]
    y2 = cmnd[rows, np.minimum(t + 1, tau_max)]
    den = y0 - 2.0 * y1 + y2
    shift = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0.0)
    tau = t + np.clip(shift, -1.0, 1.0)
    f0 = sr / tau
    conf = np.clip(1.0 - y1, 0.0, 1.0)
    energetic = (e0 / W) > 1e-8
    voiced = any_below & energetic & (f0 >= fmin) & (f0 <= fmax)
    return PitchTrack(
        np.where(voiced, f0, 0.0).astype(np.float32),
        np.where(voiced, conf, 0.0).astype(np.float32),
        hop,
        offset,
        sr,
    )


# --------------------------------------------------------------------------- spectra


def spectral_centroid(x: np.ndarray, sr: int) -> float:
    if x.size < 64:
        return 0.0
    w = np.hanning(x.size)
    mag = np.abs(np.fft.rfft(x * w))
    f = np.fft.rfftfreq(x.size, 1.0 / sr)
    s = mag.sum()
    return float((f * mag).sum() / s) if s > EPS else 0.0


def spectral_flatness(x: np.ndarray, sr: int, lo: float = 300.0, hi: float = 3400.0, n_fft: int = 512) -> float:
    """Energy-weighted spectral flatness in the speech band. ~0 = tonal (voice), ~1 = noise (explosion, wind)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < n_fft:
        x = np.concatenate([x, np.zeros(n_fft - x.size)])
    frames = frame_signal(x, n_fft, n_fft // 2)
    if len(frames) == 0:
        return 1.0
    P = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = (f >= lo) & (f <= hi)
    Pb = P[:, band] + 1e-14
    flat = np.exp(np.mean(np.log(Pb), axis=1)) / np.mean(Pb, axis=1)
    wts = np.mean(Pb, axis=1)
    return float(np.sum(flat * wts) / np.sum(wts))


@lru_cache(maxsize=8)
def _mel_bank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        a, b, c = bins[m - 1], bins[m], bins[m + 1]
        if b > a:
            fb[m - 1, a:b] = (np.arange(a, b) - a) / (b - a)
        if c > b:
            fb[m - 1, b:c] = (c - np.arange(b, c)) / (c - b)
    return fb


@lru_cache(maxsize=4)
def _dct_matrix(n_mels: int, n_mfcc: int) -> np.ndarray:
    n = np.arange(n_mels)
    k = np.arange(n_mfcc)[:, None]
    m = np.cos(np.pi / n_mels * (n + 0.5) * k) * np.sqrt(2.0 / n_mels)
    m[0] *= np.sqrt(0.5)
    return m


def mfcc(x: np.ndarray, sr: int = SR, n_mfcc: int = 13, n_mels: int = 26) -> tuple[np.ndarray, np.ndarray]:
    """Return (coefficients[frames, n_mfcc], frame_rms[frames]); 25 ms frames, 10 ms hop."""
    x = np.asarray(x, dtype=np.float64)
    frame, hop, n_fft = int(0.025 * sr), int(0.010 * sr), 512
    if x.size < frame:
        x = np.concatenate([x, np.zeros(frame - x.size)])
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    frames = frame_signal(x, frame, hop)
    erms = np.sqrt(np.mean(np.square(frames), axis=1))
    P = np.abs(np.fft.rfft(frames * np.hamming(frame), n=n_fft, axis=1)) ** 2 / n_fft
    mel = np.log(P @ _mel_bank(sr, n_fft, n_mels, 80.0, min(7600.0, sr / 2 - 100.0)).T + 1e-10)
    return mel @ _dct_matrix(n_mels, n_mfcc).T, erms


# --------------------------------------------------------------------------- WSOLA pitch-preserving time stretch


def time_stretch_wsola(x: np.ndarray, sr: int, speed: float = 1.0) -> np.ndarray:
    """Pitch-preserving Waveform Similarity Overlap-Add (WSOLA) time-stretching for speech.

    * ``speed < 1.0`` slows down rushed word clips without lowering voice pitch (F0).
    * ``speed > 1.0`` speeds up word clips without raising voice pitch.
    * Preserves initial and final consonant bursts (~18 ms) at 1.0x so plosives never stutter.
    """
    x = np.asarray(x, dtype=np.float32)
    speed = float(np.clip(speed, 0.35, 2.20))
    if abs(speed - 1.0) < 0.03 or x.size < int(0.055 * sr):
        return x.copy()

    # Keep short consonant attack/release intact if present so plosives stay crisp
    guard = min(int(0.016 * sr), x.size // 6)
    head = x[:guard] if is_consonant_edge(x, sr, "left") else np.zeros(0, np.float32)
    tail = x[x.size - guard :] if is_consonant_edge(x, sr, "right") else np.zeros(0, np.float32)
    core = x[head.size : x.size - tail.size]

    win_n = max(64, (int(0.026 * sr) // 2) * 2)  # ~26 ms grain (even)
    hop_s = win_n // 2  # 50% overlap-add synthesis hop
    if core.size < win_n + hop_s:
        core = x
        head = np.zeros(0, np.float32)
        tail = np.zeros(0, np.float32)
        if core.size < win_n:
            return x.copy()

    target_core_len = max(win_n, int(round(core.size / speed)))
    win = np.hanning(win_n).astype(np.float32)
    search_rad = max(4, int(0.0065 * sr))  # +-6.5 ms (~1 glottal period)

    out = np.zeros(target_core_len + win_n, dtype=np.float32)
    norm = np.zeros(target_core_len + win_n, dtype=np.float32)

    in_pos = 0
    out_pos = 0
    out[:win_n] += core[:win_n] * win
    norm[:win_n] += win
    prev_in = 0

    n_frames = max(1, (target_core_len - win_n) // hop_s + 1)
    for k in range(1, n_frames + 1):
        out_pos = k * hop_s
        if out_pos + win_n > out.size:
            break
        nom_in = int(round(k * hop_s * speed))
        nom_in = min(max(0, nom_in), max(0, core.size - win_n))

        # Natural continuation from the previous chosen grain
        nat_pos = prev_in + hop_s
        best_in = nom_in
        if 0 <= nat_pos and nat_pos + hop_s <= core.size:
            ref = core[nat_pos : nat_pos + hop_s].astype(np.float64)
            ref_e = float(np.linalg.norm(ref))
            if ref_e > 1e-6:
                lo = max(0, nom_in - search_rad)
                hi = min(core.size - win_n, nom_in + search_rad)
                if hi > lo:
                    step = max(1, (hi - lo) // 28)
                    best_corr = -2.0
                    for cand in range(lo, hi + 1, step):
                        seg = core[cand : cand + hop_s].astype(np.float64)
                        c = float(np.dot(ref, seg)) / (ref_e * (float(np.linalg.norm(seg)) + 1e-12))
                        if c > best_corr:
                            best_corr = c
                            best_in = cand

        grain = core[best_in : best_in + win_n]
        if grain.size < win_n:
            grain = np.pad(grain, (0, win_n - grain.size))
        out[out_pos : out_pos + win_n] += grain * win
        norm[out_pos : out_pos + win_n] += win
        prev_in = best_in

    valid_len = min(target_core_len, out_pos + win_n)
    stretched = out[:valid_len] / np.maximum(norm[:valid_len], 1e-4)

    parts = [p for p in (head, stretched.astype(np.float32), tail) if p.size > 0]
    if len(parts) == 1:
        return parts[0]
    xf = min(int(0.003 * sr), guard // 2)
    acc = parts[0]
    for p in parts[1:]:
        acc = crossfade_concat(acc, p, xf) if xf > 4 else np.concatenate([acc, p])
    return acc.astype(np.float32)


# --------------------------------------------------------------------------- shaping & phoneme-aware joining


def raised_cosine(n: int) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, np.float32)
    return (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))).astype(np.float32)


def fade(x: np.ndarray, n_in: int, n_out: int) -> np.ndarray:
    y = x.copy()
    n_in = min(n_in, y.size // 2)
    n_out = min(n_out, y.size // 2)
    if n_in > 0:
        y[:n_in] *= raised_cosine(n_in)
    if n_out > 0:
        y[y.size - n_out :] *= raised_cosine(n_out)[::-1]
    return y


def is_consonant_edge(x: np.ndarray, sr: int, side: str = "left") -> bool:
    """Detect whether the first/last 22 ms of ``x`` is an unvoiced consonant (plosive/fricative/sibilant).

    Used by the synthesiser so short consonant bursts (t, k, p, s, sh, f) are never smeared by long crossfades.
    """
    n = min(x.size, max(32, int(0.022 * sr)))
    if n < 32:
        return False
    seg = x[:n] if side == "left" else x[x.size - n :]
    s = np.signbit(seg)
    zcr = float(np.mean(s[1:] != s[:-1]))
    # High zero-crossing rate (>0.20 at 48 kHz or >0.28 at 16 kHz) indicates fricative/plosive burst
    thr = 0.20 if sr >= 32000 else 0.28
    return zcr >= thr


def extract_subword_slice(x: np.ndarray, sr: int, sub_range: tuple[float, float]) -> np.ndarray:
    """Slice a subword span ``(start_frac, end_frac)`` out of ``x``, snapping internal cuts to energy dips."""
    a_f, b_f = sub_range
    if x.size < sr // 10:
        return x.copy()
    env = envelope(x, sr, 8.0, 4.0, 2)
    s0 = int(np.clip(a_f * x.size, 0, x.size - 1))
    s1 = int(np.clip(b_f * x.size, s0 + 1, x.size))
    rad_s = 0.025
    if a_f > 0.02 and env.rms.size > 4:
        t_a = s0 / sr
        i0, i1 = env.index(max(0.0, t_a - rad_s)), env.index(min(x.size / sr, t_a + rad_s))
        if i1 >= i0:
            m = i0 + int(np.argmin(env.rms[i0 : i1 + 1]))
            s0 = int(np.clip(env.time(m) * sr, 0, s1 - 16))
    if b_f < 0.98 and env.rms.size > 4:
        t_b = s1 / sr
        i0, i1 = env.index(max(0.0, t_b - rad_s)), env.index(min(x.size / sr, t_b + rad_s))
        if i1 >= i0:
            m = i0 + int(np.argmin(env.rms[i0 : i1 + 1]))
            s1 = int(np.clip(env.time(m) * sr, s0 + 16, x.size))
    s0 = nearest_zero_crossing(x, s0, int(0.003 * sr))
    s1 = nearest_zero_crossing(x, s1, int(0.003 * sr))
    return x[s0:s1].copy() if s1 > s0 else x.copy()


def smooth_word_edges(
    x: np.ndarray,
    sr: int,
    fade_in_ms: float = 4.0,
    release_ms: float = 14.0,
    left_clean: float = 1.0,
    right_clean: float = 1.0,
) -> np.ndarray:
    """Shape a word clip so its start and end never click or stop with an abrupt digital step."""
    if x.size < 16:
        return x.copy()
    y = x.astype(np.float32, copy=True)
    y = y - float(np.mean(y))
    left_cons = is_consonant_edge(y, sr, "left")
    right_cons = is_consonant_edge(y, sr, "right")
    in_ms = min(fade_in_ms, 2.5) if left_cons else (fade_in_ms * (1.3 if left_clean < 0.5 else 1.0))
    out_ms = min(release_ms, 6.0) if right_cons else (release_ms * (1.35 if right_clean < 0.5 else 1.0))
    n_in = min(int(sr * in_ms / 1000.0), y.size // 4)
    n_out = min(int(sr * out_ms / 1000.0), y.size // 3)
    if n_in > 0:
        y[:n_in] *= raised_cosine(n_in)
    if n_out > 0:
        t = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
        rc = 0.5 + 0.5 * np.cos(np.pi * t)
        exp_tail = np.exp(-2.0 * (t**1.6))
        curve = (0.70 * rc + 0.30 * exp_tail) * (raised_cosine(n_out)[::-1] ** 0.35)
        y[y.size - n_out :] *= curve.astype(np.float32)
    return y


def crossfade_concat(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Equal-power crossfade of length n (clamped); the result is shorter by n samples."""
    n = int(min(n, a.size // 2, b.size // 2))
    if n <= 0:
        return np.concatenate([a, b])
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    mid = a[a.size - n :] * np.cos(t) + b[:n] * np.sin(t)
    return np.concatenate([a[: a.size - n], mid, b[n:]])


def phase_aligned_crossfade(a: np.ndarray, b: np.ndarray, n: int, max_shift: int = 0) -> np.ndarray:
    """Phase-locked single equal-power crossfade between ``a`` and ``b``."""
    n = int(min(n, a.size // 3, b.size // 3))
    if n <= 0:
        return np.concatenate([a, b])
    best_shift = 0
    max_s = int(min(max_shift, a.size // 4, b.size // 4))
    if max_s > 4 and n >= 16:
        tail = a[a.size - n :].astype(np.float64)
        tnorm = float(np.linalg.norm(tail)) + 1e-12
        best_corr = -2.0
        step = max(1, max_s // 24)
        for s in range(0, max_s + 1, step):
            if s + n > b.size:
                break
            head = b[s : s + n].astype(np.float64)
            corr = float(np.dot(tail, head)) / (tnorm * (float(np.linalg.norm(head)) + 1e-12))
            if corr > best_corr:
                best_corr = corr
                best_shift = s
    b_shifted = b[best_shift:] if best_shift > 0 else b
    return crossfade_concat(a, b_shifted, n)


def polish_speech(x: np.ndarray, sr: int = 48000, presence: bool = True) -> np.ndarray:
    """Remove sub-75 Hz splice thumps/DC, add gentle consonant clarity without muffling, and soft-limit peaks."""
    if x.size < 64:
        return x.astype(np.float32)
    y = x.astype(np.float64)
    hp_win = max(3, int(sr / 75.0) | 1)
    if y.size > hp_win:
        cs = np.concatenate([[0.0], np.cumsum(y)])
        pad = hp_win // 2
        idx_hi = np.clip(np.arange(y.size) + pad + 1, 0, y.size)
        idx_lo = np.clip(np.arange(y.size) - pad, 0, y.size)
        low = (cs[idx_hi] - cs[idx_lo]) / np.maximum(1, idx_hi - idx_lo)
        y = y - low
    if presence and y.size >= 128:
        lp_win = max(3, int(sr / 2400.0) | 1)
        cs = np.concatenate([[0.0], np.cumsum(y)])
        pad = lp_win // 2
        idx_hi = np.clip(np.arange(y.size) + pad + 1, 0, y.size)
        idx_lo = np.clip(np.arange(y.size) - pad, 0, y.size)
        mid_low = (cs[idx_hi] - cs[idx_lo]) / np.maximum(1, idx_hi - idx_lo)
        high_detail = y - mid_low
        y = y + 0.12 * high_detail
    pk = float(np.max(np.abs(y)))
    if pk > 0.95:
        y = np.tanh(y / max(pk, 1e-6) * 1.12) * (0.95 / np.tanh(1.12))
    return y.astype(np.float32)


def clean_voice_clip(
    x: np.ndarray,
    sr: int = SR,
    floor_db: float = -65.0,
    target_dbfs: float = -19.0,
) -> np.ndarray:
    """Trim leading/trailing silence and compact long internal silent gaps while preserving consonant edges."""
    x = np.asarray(x, dtype=np.float32)
    if x.size < sr // 10:
        return x.copy()
    env = envelope(x, sr, win_ms=10.0, hop_ms=5.0, smooth=2)
    if env.rms.size == 0:
        return x.copy()
    est_floor = max(float(np.percentile(env.rms, 8)), 10.0 ** (floor_db / 20.0), 1e-6)
    peak_rms = float(np.percentile(env.rms, 92))
    if peak_rms <= est_floor * 1.3:
        return x.copy()
    thr = max(est_floor * 1.9, est_floor + 0.08 * (peak_rms - est_floor))
    active = env.rms >= thr
    if not np.any(active):
        return x.copy()

    pad_frames = max(1, int(45.0 / 5.0))
    kernel = np.ones(2 * pad_frames + 1, dtype=int)
    mask = np.convolve(active.astype(int), kernel, mode="same") > 0

    hop = env.hop
    spans: list[tuple[int, int]] = []
    i = 0
    n_f = mask.size
    while i < n_f:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n_f and mask[j]:
            j += 1
        s_samp = nearest_zero_crossing(x, max(0, i * hop), int(0.002 * sr))
        e_samp = nearest_zero_crossing(x, min(x.size, j * hop + env.win), int(0.002 * sr))
        if e_samp > s_samp:
            if spans and (s_samp - spans[-1][1]) < int(0.220 * sr):
                spans[-1] = (spans[-1][0], e_samp)
            else:
                spans.append((s_samp, e_samp))
        i = j

    if not spans:
        return x.copy()

    fade_n = int(0.005 * sr)
    breath = np.zeros(int(0.045 * sr), np.float32)
    chunks: list[np.ndarray] = []
    for idx, (s, e) in enumerate(spans):
        seg = fade(x[s:e], fade_n, fade_n)
        if idx > 0:
            chunks.append(breath)
        chunks.append(seg)
    out = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    return fade(out.astype(np.float32), int(0.004 * sr), int(0.010 * sr))


def nearest_zero_crossing(x: np.ndarray, i: int, radius: int) -> int:
    """Index within +-radius of i where the signal changes sign (or i itself)."""
    lo, hi = max(0, i - radius), min(x.size - 1, i + radius)
    if hi <= lo:
        return int(np.clip(i, 0, max(0, x.size - 1)))
    seg = x[lo : hi + 1]
    s = np.signbit(seg)
    cross = np.nonzero(s[1:] != s[:-1])[0] + lo
    if cross.size == 0:
        return int(np.clip(i, lo, hi))
    return int(cross[np.argmin(np.abs(cross - i))])
