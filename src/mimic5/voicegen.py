"""A tiny formant "speech" synthesiser used by the self-test, the test-suite and the demo.

It is **not** a TTS engine and nobody should ever listen to it for pleasure. Its
job is to produce signals with the *acoustic properties the slicer cares about*,
with perfect ground truth:

* voiced vowels / liquids / nasals that flow into each other (coarticulation, no
  energy dip between words);
* stop consonants with a closure (a deep, short dip) and a burst;
* fricatives (noise bands);
* optional pauses between words;
* several "speakers" (different pitch and formant scale) and a noisy room.

That lets us measure whether the bleed detector really separates "clean" seams
from "bleeding" ones without needing recordings of real people.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mimic5.asr import WordStamp
from mimic5.lexicon import canon

SR = 16000

_VOW = {"a": (800, 1250, 2550), "e": (560, 1850, 2500), "i": (320, 2250, 3000), "o": (500, 950, 2400),
        "u": (340, 850, 2300), "y": (330, 2200, 2900)}
_LIQ = {"l": (400, 1100, 2650, 0.7), "r": (450, 1250, 1650, 0.7), "w": (320, 750, 2200, 0.6),
        "m": (260, 1100, 2100, 0.5), "n": (260, 1500, 2400, 0.5)}
_STOPS = set("pbtdkgcq")
_VOICED_STOPS = set("bdg")
_FRIC = set("sfvzhjx")


@dataclass
class VoiceSpec:
    name: str = "voice"
    f0: float = 120.0
    formant_scale: float = 1.0
    rate: float = 1.0  # >1 = faster speech
    volume_db: float = -22.0  # RMS of the voiced portion
    room_noise_db: float = -58.0


VOICES = [
    VoiceSpec("alex", 108.0, 0.95, 1.0, -21.0),
    VoiceSpec("bella", 205.0, 1.15, 1.05, -23.0),
    VoiceSpec("chad", 132.0, 1.0, 0.95, -19.0),
    VoiceSpec("dana", 240.0, 1.2, 1.1, -25.0),
]


def _phonemes(word: str) -> list[tuple[str, str]]:
    w = canon(word)
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(w):
        d = w[i : i + 2]
        c = w[i]
        if d in ("sh", "ch", "th"):
            out.append(("F", "s" if d != "th" else "f"))
            i += 2
            continue
        if d == "ck":
            out.append(("S", "k"))
            i += 2
            continue
        if c == "e" and i == len(w) - 1 and len(w) > 3 and w[i - 1] not in _VOW:
            i += 1
            continue
        if out and out[-1][1] == c:
            i += 1
            continue
        if c in _VOW:
            out.append(("V", c))
        elif c in _LIQ:
            out.append(("L", c))
        elif c in _STOPS:
            out.append(("S", c))
        elif c in _FRIC:
            out.append(("F", c))
        else:
            out.append(("V", "a"))
        i += 1
    return out or [("V", "a")]


class _Track:
    """Per-sample control tracks, built segment by segment."""

    def __init__(self):
        self.f1: list[np.ndarray] = []
        self.f2: list[np.ndarray] = []
        self.f3: list[np.ndarray] = []
        self.av: list[np.ndarray] = []  # voiced amplitude
        self.an: list[np.ndarray] = []  # noise amplitude
        self.nb: list[np.ndarray] = []  # noise colour: 0 broad .. 1 high (sibilant)
        self.n = 0

    def add(self, ms: float, form: tuple[float, float, float], av: float, an: float = 0.0, nb: float = 0.0) -> tuple[int, int]:
        n = max(1, int(SR * ms / 1000))
        for lst, v in ((self.f1, form[0]), (self.f2, form[1]), (self.f3, form[2]), (self.av, av), (self.an, an), (self.nb, nb)):
            lst.append(np.full(n, v, np.float32))
        a = self.n
        self.n += n
        return a, self.n


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1 or x.size < 2:
        return x
    k = np.ones(n, np.float32) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def synth_utterance(
    words: list[str],
    voice: VoiceSpec,
    gaps_ms: list[float] | None = None,
    rng: np.random.Generator | None = None,
    lead_ms: float = 60.0,
    tail_ms: float = 90.0,
) -> tuple[np.ndarray, list[WordStamp]]:
    """Render ``words`` as one utterance. Returns (float32 audio at 16 kHz, truth word timings in seconds)."""
    rng = rng or np.random.default_rng(1)
    tr = _Track()
    spans: list[tuple[int, int]] = []
    rate = voice.rate
    fs = voice.formant_scale
    silence = (500.0, 1500.0, 2500.0)
    tr.add(lead_ms, silence, 0.0)
    for wi, word in enumerate(words):
        start = tr.n
        for kind, c in _phonemes(word):
            j = float(rng.uniform(0.88, 1.15))
            if kind == "V":
                tr.add(95 * j / rate, tuple(f * fs for f in _VOW[c]), 1.0)
            elif kind == "L":
                f1, f2, f3, a = _LIQ[c]
                tr.add(58 * j / rate, (f1 * fs, f2 * fs, f3 * fs), a)
            elif kind == "F":
                if c in "svzxj":
                    tr.add(75 * j / rate, silence, 0.25 if c in "zv" else 0.0, 0.55, 1.0)
                else:  # f, h: soft, broad
                    tr.add(60 * j / rate, silence, 0.0, 0.28, 0.35)
            else:  # stop: closure (a deep dip), burst, aspiration
                voiced = c in _VOICED_STOPS
                tr.add((38 if voiced else 48) * j / rate, silence, 0.07 if voiced else 0.0)
                tr.add(9, silence, 0.0, 0.7, 0.8)
                if not voiced:
                    tr.add(22 / rate, silence, 0.0, 0.25, 0.5)
        spans.append((start, tr.n))
        if wi < len(words) - 1:
            g = (gaps_ms[wi] if gaps_ms is not None else float(rng.choice([0, 0, 45, 90]))) / rate
            if g > 0:
                tr.add(g, silence, 0.0)
    tr.add(tail_ms, silence, 0.0)

    T = tr.n
    f1, f2, f3 = (_smooth(np.concatenate(x), int(0.022 * SR)) for x in (tr.f1, tr.f2, tr.f3))
    av = _smooth(np.concatenate(tr.av), int(0.012 * SR))
    an = _smooth(np.concatenate(tr.an), int(0.004 * SR))
    nb = _smooth(np.concatenate(tr.nb), int(0.006 * SR))

    # pitch contour: gentle declination, vibrato-ish wobble and jitter
    t = np.arange(T) / SR
    f0 = voice.f0 * (1.0 - 0.06 * t / max(t[-1], 1e-3)) * (1 + 0.025 * np.sin(2 * np.pi * 3.1 * t) + 0.008 * _smooth(rng.standard_normal(T).astype(np.float32), 400))
    phase = 2 * np.pi * np.cumsum(f0 / SR)
    voiced = np.zeros(T, np.float32)
    H = max(4, int(3800 / voice.f0))
    h = np.arange(1, H + 1, dtype=np.float32)[:, None]
    chunk = 8192
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        fh = h * f0[None, a:b]
        resp = np.zeros_like(fh)
        for F, g in ((f1, 1.0), (f2, 0.6), (f3, 0.3)):
            Fc = F[None, a:b]
            B = 70.0 + 0.1 * Fc
            resp += g / (1.0 + ((fh - Fc) / B) ** 2)
        voiced[a:b] = ((resp * np.sin(h * phase[None, a:b])) / np.sqrt(h)).sum(axis=0)
    voiced *= av
    vr = float(np.sqrt(np.mean(voiced[av > 0.5] ** 2))) if np.any(av > 0.5) else 1.0
    voiced *= (10 ** (voice.volume_db / 20)) / max(vr, 1e-9)

    noise = rng.standard_normal(T).astype(np.float32)
    X = np.fft.rfft(noise)
    fr = np.fft.rfftfreq(T, 1 / SR)
    hi = np.fft.irfft(X * (fr > 2800), n=T).astype(np.float32)
    mid = np.fft.irfft(X * ((fr > 700) & (fr < 4500)), n=T).astype(np.float32)
    colour = nb * hi * 1.6 + (1 - nb) * mid * 1.4
    colour *= 10 ** ((voice.volume_db - 8) / 20) / max(float(np.std(noise)), 1e-9)
    sig = voiced + an * colour

    room = np.cumsum(rng.standard_normal(T).astype(np.float32))
    room = room - _smooth(room, 160)  # brown-ish, DC-free
    room *= 10 ** (voice.room_noise_db / 20) / max(float(np.std(room)), 1e-9)
    sig = (sig + room).astype(np.float32)

    stamps = [WordStamp(canon(w), s / SR, e / SR, 1.0) for w, (s, e) in zip(words, spans, strict=True)]
    return sig, stamps


@dataclass
class Lobby:
    audio: np.ndarray
    truth: list[tuple[WordStamp, str]] = field(default_factory=list)  # (word timings, speaker name)
    utterances: list[tuple[float, float, str, str]] = field(default_factory=list)  # (t0, t1, text, speaker)

    @property
    def duration(self) -> float:
        return self.audio.size / SR


DEFAULT_SENTENCES = [
    "hello my name is mike", "where is the real thing", "are you human bro", "whatever it takes",
    "i do not know what you mean", "behind you drop the sword", "stop right there", "what is going on here",
    "yes i am really here", "no way that is a real person", "come over here quick", "look at that thing",
    "thank you so much friend", "i am just trying to speak", "wait what", "nice one man",
]


def make_lobby(
    sentences: list[str] | None = None,
    voices: list[VoiceSpec] | None = None,
    seed: int = 7,
    pause_s: tuple[float, float] = (0.7, 1.3),
) -> Lobby:
    """A stretch of 'voice chat': speakers take turns saying sentences, with room noise between them."""
    rng = np.random.default_rng(seed)
    voices = voices or VOICES[:3]
    sentences = sentences or DEFAULT_SENTENCES
    parts: list[np.ndarray] = []
    truth: list[tuple[WordStamp, str]] = []
    utts: list[tuple[float, float, str, str]] = []
    cur = 0
    def room(sec: float, v: VoiceSpec) -> np.ndarray:
        n = int(sec * SR)
        r = np.cumsum(rng.standard_normal(n).astype(np.float32))
        r = r - _smooth(r, 160)
        return (r * 10 ** (v.room_noise_db / 20) / max(float(np.std(r)), 1e-9)).astype(np.float32)

    parts.append(room(0.6, voices[0]))
    cur += parts[-1].size
    for i, s in enumerate(sentences):
        v = voices[i % len(voices)]
        words = s.split()
        x, st = synth_utterance(words, v, rng=rng)
        t0 = cur / SR
        for w in st:
            truth.append((WordStamp(w.word, w.start + t0, w.end + t0, 1.0), v.name))
        utts.append((t0, t0 + x.size / SR, s, v.name))
        parts.append(x)
        cur += x.size
        p = room(float(rng.uniform(*pause_s)), v)
        parts.append(p)
        cur += p.size
    return Lobby(np.concatenate(parts).astype(np.float32), truth, utts)


class OracleASR:
    """An 'ASR' that reads the answer from a :class:`Lobby`'s ground truth (optionally with Vosk-like timing error)."""

    def __init__(self, lobby: Lobby, jitter_ms: float = 0.0, seed: int = 3):
        self.lobby = lobby
        self.jitter = jitter_ms / 1000.0
        self.rng = np.random.default_rng(seed)

    def transcribe(self, samples: np.ndarray, t0: float = 0.0) -> list[WordStamp]:
        t1 = t0 + samples.size / SR
        out = []
        for w, _spk in self.lobby.truth:
            if w.start >= t0 - 0.02 and w.end <= t1 + 0.02:
                j0, j1 = (self.rng.uniform(-self.jitter, self.jitter, 2) if self.jitter else (0.0, 0.0))
                s = max(0.0, w.start - t0 + float(j0))
                e = min(samples.size / SR, max(s + 0.03, w.end - t0 + float(j1)))
                out.append(WordStamp(w.word, s, e, 1.0))
        return out
