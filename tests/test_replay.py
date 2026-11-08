"""The fast replay is independent of ASR and does not touch saved clips."""

import numpy as np

from mimic5.audio import CAPTURE_RATE, MemoryBackend
from mimic5.config import Config
from mimic5.engine import Engine
from mimic5.store import ClipStore
from mimic5.vad import Utterance
from mimic5.wavio import read_wav


def test_latest_trimmed_clip_can_be_saved_without_transcription(tmp_path):
    cfg = Config()
    store = ClipStore(tmp_path / "bank", cfg.storage, cfg.speakers)
    eng = Engine(cfg, backend=MemoryBackend(cfg.audio), store=store)
    sr = CAPTURE_RATE
    t = np.arange(int(0.4 * sr), dtype=np.float32) / sr
    voice = (0.22 * np.sin(2 * np.pi * 170 * t)).astype(np.float32)
    signal = np.concatenate([np.zeros(int(0.12 * sr), np.float32), voice, np.zeros(int(0.18 * sr), np.float32)])
    eng._on_utterance(Utterance(signal, 0.0, -8.0, -65.0))
    assert eng.last_clip_path.exists()
    assert eng.latest_clip_path.exists()
    data, rate = read_wav(eng.last_clip_path)
    assert rate == sr
    assert data.size <= signal.size
    assert np.abs(data).max() > 0.05
    assert store.stats()["clips"] == 0  # no ASR run, no phantom bank additions
    eng.close()
