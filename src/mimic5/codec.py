"""Audio sample formats and sample-rate conversion (numpy only).

* G.711 mu-law — the logarithmic 8-bit format used by telephones and 90s games.
  Voices stay recognisably *themselves*; the only audible cost is a faint
  retro crunch. Tables are exact G.711, so files interoperate with ffmpeg/sox.
* A polyphase windowed-sinc resampler for *any* rational ratio, in one-shot and
  streaming flavours (the streaming one is bit-exact with the one-shot one).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# --------------------------------------------------------------------------- mu-law


def _build_decode_table() -> np.ndarray:
    u = (~np.arange(256, dtype=np.int32)) & 0xFF
    t = ((u & 0x0F) << 3) + 0x84
    t = t << ((u & 0x70) >> 4)
    return np.where(u & 0x80, 0x84 - t, t - 0x84).astype(np.int16)


MULAW_DECODE: np.ndarray = _build_decode_table()  # code -> int16 (range +-32124)


def _build_encoder() -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(MULAW_DECODE, kind="stable")
    vals, first = np.unique(MULAW_DECODE[order], return_index=True)
    codes = order[first].astype(np.uint8)
    codes[vals == 0] = 0xFF  # canonical positive zero
    mid = (vals[:-1].astype(np.float64) + vals[1:].astype(np.float64)) / 2.0
    return mid, codes


_ENC_MID, _ENC_CODES = _build_encoder()


def f32_to_i16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(x, dtype=np.float32) * 32767.0), -32768, 32767).astype(np.int16)


def i16_to_f32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32) / 32768.0


def mulaw_encode(x: np.ndarray) -> np.ndarray:
    """float32 [-1, 1] or int16 -> uint8 mu-law codes (nearest level)."""
    xi = x if x.dtype == np.int16 else f32_to_i16(x)
    return _ENC_CODES[np.searchsorted(_ENC_MID, xi, side="left")]


def mulaw_decode(codes: np.ndarray | bytes | memoryview) -> np.ndarray:
    """uint8 mu-law codes -> float32 [-1, 1]."""
    arr = np.frombuffer(codes, dtype=np.uint8) if not isinstance(codes, np.ndarray) else codes
    return MULAW_DECODE[arr].astype(np.float32) / 32768.0


@dataclass(frozen=True)
class AudioFormat:
    name: str
    rate: int
    law: str  # "pcm16" | "mulaw"

    @property
    def bytes_per_sample(self) -> int:
        return 1 if self.law == "mulaw" else 2

    @property
    def bytes_per_second(self) -> int:
        return self.rate * self.bytes_per_sample

    @property
    def fmt_id(self) -> int:
        return FORMAT_IDS[self.name]

    def encode(self, x: np.ndarray) -> bytes:
        """float32 samples *already at self.rate* -> stored bytes."""
        if self.law == "mulaw":
            return mulaw_encode(x).tobytes()
        return f32_to_i16(x).astype("<i2").tobytes()

    def decode(self, b: bytes | memoryview) -> np.ndarray:
        if self.law == "mulaw":
            return mulaw_decode(b)
        return np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0


FORMATS: dict[str, AudioFormat] = {
    "pcm16k": AudioFormat("pcm16k", 16000, "pcm16"),
    "mulaw16k": AudioFormat("mulaw16k", 16000, "mulaw"),
    "mulaw12k": AudioFormat("mulaw12k", 12000, "mulaw"),
    "mulaw8k": AudioFormat("mulaw8k", 8000, "mulaw"),
}
FORMAT_IDS = {name: i for i, name in enumerate(FORMATS)}


def get_format(name: str) -> AudioFormat:
    try:
        return FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown storage format {name!r}; choose one of {', '.join(FORMATS)}") from None


# --------------------------------------------------------------------------- resampling


@lru_cache(maxsize=64)
def _bank(L: int, M: int, zeros: int = 12, beta: float = 9.0) -> tuple[int, np.ndarray, np.ndarray]:
    """Polyphase filter bank for ratio L/M (out/in).

    Output sample n sits at input time t = n*M/L. With base = floor(t) and
    phase p = (n*M) mod L, out[n] = sum_k x[base + k] * h[p, k].
    """
    cutoff = min(1.0, L / M)
    half = max(2, int(math.ceil(zeros / cutoff)))
    k = np.arange(-half + 1, half + 1, dtype=np.float64)
    frac = np.arange(L, dtype=np.float64) / L
    dt = frac[:, None] - k[None, :]
    arg = np.clip(1.0 - (dt / half) ** 2, 0.0, None)
    win = np.i0(beta * np.sqrt(arg)) / np.i0(beta)
    h = cutoff * np.sinc(cutoff * dt) * win
    h /= h.sum(axis=1, keepdims=True)
    return half, k.astype(np.int64), h.astype(np.float32)


def _ratio(sr_in: int, sr_out: int) -> tuple[int, int]:
    g = math.gcd(int(sr_in), int(sr_out))
    return int(sr_out) // g, int(sr_in) // g


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """High-quality one-shot resample of mono float audio."""
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out or x.size == 0:
        return x.copy() if x.size else x
    L, M = _ratio(sr_in, sr_out)
    half, k, h = _bank(L, M)
    n_out = (x.size * L) // M
    if n_out <= 0:
        return np.zeros(0, np.float32)
    xp = np.concatenate([np.zeros(half, np.float32), x, np.zeros(half, np.float32)])
    out = np.empty(n_out, np.float32)
    block = 8192
    for s in range(0, n_out, block):
        n = np.arange(s, min(n_out, s + block), dtype=np.int64)
        num = n * M
        base = num // L
        p = num - base * L
        idx = (base + half)[:, None] + k[None, :]
        out[s : s + n.size] = np.einsum("ij,ij->i", xp[idx], h[p])
    return out


class StreamResampler:
    """Chunk-by-chunk resampler. Concatenated output equals :func:`resample`."""

    def __init__(self, sr_in: int, sr_out: int):
        self.sr_in, self.sr_out = sr_in, sr_out
        self.L, self.M = _ratio(sr_in, sr_out)
        self.identity = self.L == self.M
        self.half, self.k, self.h = _bank(self.L, self.M)
        self._buf = np.zeros(self.half, np.float32)  # global input idx -half .. -1
        self._base_idx = -self.half
        self._n = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.identity:
            return x
        self._buf = np.concatenate([self._buf, x])
        last = self._base_idx + self._buf.size - 1
        n_max = ((last - self.half + 1) * self.L - 1) // self.M
        if n_max < self._n:
            return np.zeros(0, np.float32)
        n = np.arange(self._n, n_max + 1, dtype=np.int64)
        num = n * self.M
        base = num // self.L
        p = num - base * self.L
        idx = base[:, None] + self.k[None, :] - self._base_idx
        y = np.einsum("ij,ij->i", self._buf[idx], self.h[p]).astype(np.float32)
        self._n = int(n_max) + 1
        keep_from = (self._n * self.M) // self.L - self.half + 1
        drop = keep_from - self._base_idx
        if drop > 0:
            self._buf = self._buf[drop:]
            self._base_idx = keep_from
        return y

    def flush(self) -> np.ndarray:
        return self.process(np.zeros(self.half, np.float32))


def to_mono(x: np.ndarray) -> np.ndarray:
    """(frames, channels) or (frames,) -> (frames,) float32."""
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x.astype(np.float32, copy=False)
