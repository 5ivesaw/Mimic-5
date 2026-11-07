"""Word alignment without a speech recogniser.

When you already know *what* a recording says (the starter pack, a clip you want
to add by hand) a recogniser is overkill. Two strategies, best first:

1. **Pause-separated**: you said each word with a clear pause between them. We
   find the voiced islands; if there are exactly as many as words, that's the answer.
2. **Proportional**: otherwise spread the words over the speech span in proportion
   to their syllable counts, then snap every boundary to the nearest energy dip.
"""

from __future__ import annotations

import re

import numpy as np

from mimic5.asr import WordStamp
from mimic5.dsp import envelope
from mimic5.lexicon import canon

SR = 16000

# ~150 short, extremely common words: the "glue" of English sentences plus chat staples.
STARTER_WORDS = (
    "i you he she it we they me him her us them my your his its our their a an the and or but so if then because of to in on at "
    "for with from by about as into like than that this these those there here is am are was were be been do does did have has had "
    "will would can could should shall may might must not no yes yeah okay what who where when why how which all some any one two "
    "three more most very just really still now too also only well hello hi hey bye please thanks sorry stop wait look come go get "
    "give take see know think want need say tell help run behind front over under real human person guy man bro dude friend good "
    "bad right left up down out back here again never always maybe sure dont cant wont im ive ill youre whats thats lets"
).split()


def syllables(word: str) -> int:
    w = canon(word)
    if not w:
        return 1
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1
    elif w.endswith(("es", "ed")) and n > 1 and len(w) > 3 and w[-3] not in "aeiouytdsxzcg":
        n -= 1  # takes, walked: the 'e' is silent
    return max(1, n)


def _islands(env: np.ndarray, hop_s: float, min_gap_s: float) -> list[tuple[int, int]]:
    floor = float(np.percentile(env, 8))
    hi = float(np.percentile(env, 95))
    thr = floor + 0.10 * max(hi - floor, 1e-9)
    on = env > thr
    isl: list[tuple[int, int]] = []
    i, n = 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            isl.append((i, j))
            i = j + 1
        else:
            i += 1
    merged: list[tuple[int, int]] = []
    for a, b in isl:
        if merged and (a - merged[-1][1]) * hop_s < min_gap_s:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if (b - a + 1) * hop_s >= 0.04]


def align_words(x: np.ndarray, words: list[str], sr: int = SR) -> list[WordStamp]:
    """Best-effort word timings for ``words`` spoken in ``x``. Always returns one stamp per word."""
    ws = [canon(w) for w in words if canon(w)]
    if not ws:
        return []
    env_obj = envelope(x, sr, 10.0, 5.0, 3)
    env, hop_s = env_obj.rms, env_obj.hop / sr
    isl = _islands(env, hop_s, 0.055)
    if len(isl) == len(ws):
        return [WordStamp(w, float(env_obj.time(a)) - 0.005, float(env_obj.time(b)) + 0.005, 0.9) for w, (a, b) in zip(ws, isl, strict=True)]
    if not isl:
        return []
    a0, b1 = isl[0][0], isl[-1][1]
    syl = np.array([syllables(w) for w in ws], dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(syl)]) / syl.sum()
    bounds = [a0 + (b1 - a0) * c for c in cum]
    avg = (b1 - a0) / max(len(ws), 1)
    win = max(2, int(0.3 * avg))
    for k in range(1, len(ws)):
        lo = max(int(bounds[k]) - win, int(bounds[k - 1]) + 1)
        hi = min(int(bounds[k]) + win, b1 - 1)
        if hi > lo:
            bounds[k] = lo + int(np.argmin(env[lo : hi + 1]))
    stamps = []
    for k, w in enumerate(ws):
        s = float(env_obj.time(int(bounds[k])))
        e = float(env_obj.time(int(bounds[k + 1])))
        stamps.append(WordStamp(w, s, max(e, s + 0.04), 0.5))
    return stamps
