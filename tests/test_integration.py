"""Tests with the real speech recogniser (Vosk + the small English model) and real synthesised speech.

They need: ``pip install -e .[asr]``, the model (``mimic5 models fetch en``) and ``espeak-ng`` to make test speech.
Anything missing means the test is skipped, so a plain ``pytest`` on a laptop stays green; CI provides all three on Linux.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

pytest.importorskip("vosk")

from mimic5.asr import NullASR, load_asr, resolve_model_dir  # noqa: E402
from mimic5.audio import MemoryBackend  # noqa: E402
from mimic5.config import Config  # noqa: E402
from mimic5.engine import Engine  # noqa: E402
from mimic5.wavio import read_audio  # noqa: E402

SENTENCES = [
    ("hello there my friend how are you today", "en-us"),
    ("i think we should go to the other room now", "en-us+m3"),
    ("what is that thing over there", "en-us+f3"),
]


@pytest.fixture(scope="module")
def model_dir() -> Path:
    d = resolve_model_dir("default-en")
    if d is None:
        pytest.skip("English Vosk model not installed (mimic5 models fetch en)")
    return d


def speak(tmp_path: Path, text: str, voice: str) -> np.ndarray:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        pytest.skip("espeak-ng not installed")
    wav = tmp_path / f"{abs(hash((text, voice)))}.wav"
    subprocess.run([exe, "-v", voice, "-s", "140", "-w", str(wav), text], check=True, capture_output=True)
    return read_audio(wav)


def with_silence(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    return np.concatenate([np.zeros(sr // 2, np.float32), x, np.zeros(sr, np.float32)])


def test_real_model_loads(model_dir):
    cfg = Config()
    asr, status = load_asr(cfg.asr)
    assert not isinstance(asr, NullASR), status
    assert "Vosk" in status


def test_vosk_returns_sane_word_timestamps(tmp_path, model_dir):
    x = with_silence(speak(tmp_path, SENTENCES[0][0], SENTENCES[0][1]))
    asr, _ = load_asr(Config().asr)
    res = asr.transcribe_ex(x)
    words = res.words
    assert len(words) >= 3, f"recognised only {res.text!r}"
    dur = x.size / 16000
    last_end = -1.0
    for w in words:
        assert 0.0 <= w.start < w.end <= dur + 0.3
        assert w.start >= last_end - 0.05  # words do not travel back in time
        last_end = w.end
    expected = set(SENTENCES[0][0].split())
    assert len({w.word for w in words} & expected) >= 3


def test_listen_learn_speak_with_the_real_recogniser(tmp_path, model_dir):
    """The whole point of the project, with a real ASR in the loop: hear speech, cut it into clips, say something new."""
    cfg = Config()
    cfg.planner.seed = 1
    eng = Engine(cfg, backend=MemoryBackend(cfg.audio), asr=load_asr(cfg.asr)[0])
    try:
        for text, voice in SENTENCES:
            audio = with_silence(speak(tmp_path, text, voice))
            blk = 320
            for a in range(0, audio.size, blk):
                eng.feed(audio[a : a + blk])
            eng.flush_vad()
            eng.learn_pending()
        st = eng.stats()
        assert st["words"] >= 5, st
        assert st["clips"] >= 5, st
        # a sentence made only of words that were spoken, in a new order
        res = eng.say("what is the thing", play=False)
        assert res.rendered.audio.size > 0
        assert res.plan.coverage > 0.0
        assert res.summary()["duration"] > 0.3
    finally:
        eng.close()


def test_ingest_with_real_asr_then_render(tmp_path, model_dir):
    from mimic5.ingest import ingest_audio

    cfg = Config()
    eng = Engine(cfg, backend=MemoryBackend(cfg.audio), asr=load_asr(cfg.asr)[0])
    try:
        wav = tmp_path / "talk.wav"
        from mimic5.wavio import write_wav

        write_wav(wav, with_silence(speak(tmp_path, SENTENCES[1][0], SENTENCES[1][1])), 16000)
        assert ingest_audio(eng, str(wav), speaker="robot") >= 3
        assert any(s.label == "robot" for s in eng.store.speakers())
    finally:
        eng.close()


def test_speaker_model_gives_embeddings_when_installed(tmp_path, model_dir):
    if resolve_model_dir("speaker") is None:
        pytest.skip("speaker model not installed")
    asr, status = load_asr(Config().asr)
    assert "speaker ID" in status
    res = asr.transcribe_ex(with_silence(speak(tmp_path, SENTENCES[0][0], SENTENCES[0][1])))
    assert res.xvector is not None and res.xvector.size > 10
