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
    return PitchTrack(np.where(voiced, f0, 0.0).astype(np.float32), np.where(voiced, conf, 0.0).astype(np.float32),
                      hop, offset, sr)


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


# --------------------------------------------------------------------------- shaping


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


def crossfade_concat(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Equal-power crossfade of length n (clamped); the result is shorter by n samples."""
    n = int(min(n, a.size // 2, b.size // 2))
    if n <= 0:
        return np.concatenate([a, b])
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    mid = a[a.size - n :] * np.cos(t) + b[:n] * np.sin(t)
    return np.concatenate([a[: a.size - n], mid, b[n:]])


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
