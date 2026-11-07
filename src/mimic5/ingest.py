"""Feed existing recordings into the clip bank (the GUI's "Import recording" and the starter pack)."""

from __future__ import annotations

from mimic5.align import STARTER_WORDS, align_words
from mimic5.engine import Engine
from mimic5.vad import VadSegmenter
from mimic5.wavio import read_audio


def ingest_audio(engine: Engine, path: str, *, starter: bool = False, transcript: str = "", speaker: str = "") -> int:
    """Learn from one audio file. Returns how many new clips were added.

    * ``starter=True``: the file is someone reading :data:`STARTER_WORDS` (with short pauses); the words
      are aligned by sound, no speech model needed, and the clips are marked as low-priority fallbacks.
    * ``transcript="..."``: you say what is in the file; aligned by sound as well.
    * otherwise the speech recogniser finds the words (needs the English model).
    """
    x = read_audio(path)
    if starter or transcript:
        text = transcript or " ".join(STARTER_WORDS)
        words = align_words(x, text.split())
        if not words:
            raise ValueError("no speech found in that file")
        return engine.learn(x, words=words, priority=0 if starter else 1, speaker_label=speaker).added
    if not engine.can_hear:
        raise RuntimeError(f"needs a speech model ({engine.asr_status}); download it in Setup, or give a transcript")
    vad = VadSegmenter(engine.cfg.vad)
    utts = []
    for a in range(0, x.size, 320):
        utts.extend(vad.push(x[a : a + 320]))
    utts.extend(vad.flush())
    return sum(engine.learn(u.samples, u.t0, speaker_label=speaker).added for u in utts)
