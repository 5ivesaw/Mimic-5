from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mimic5.audio import MemoryBackend  # noqa: E402
from mimic5.config import Config  # noqa: E402
from mimic5.engine import Engine  # noqa: E402
from mimic5.slicer import ClipCandidate  # noqa: E402
from mimic5.store import ClipStore  # noqa: E402
from mimic5.voicegen import SR, OracleASR, make_lobby  # noqa: E402


@pytest.fixture(autouse=True)
def _hermetic_home(tmp_path, monkeypatch, request):
    """Every test gets its own config and data folders. Core tests also get an empty models folder; integration
    tests keep the CI-provided ``MIMIC5_MODELS_DIR`` because they need the real Vosk model."""
    monkeypatch.setenv("MIMIC5_HOME", str(tmp_path / "home"))
    if request.node.get_closest_marker("integration") is None:
        monkeypatch.delenv("MIMIC5_MODELS_DIR", raising=False)


@pytest.fixture(scope="session")
def lobby():
    return make_lobby(seed=11)


@pytest.fixture
def cfg():
    c = Config()
    # Existing synthetic shared-lobby fixtures require loose/mixed-voice planning.
    c.planner.mode = "natural"
    c.planner.mimic_strict = False
    c.planner.substitute = True
    c.planner.skip_missing = True
    c.planner.seed = 1
    return c


@pytest.fixture
def engine(lobby, cfg, tmp_path):
    """An engine whose bank has been filled from the synthetic lobby (through the real VAD + slicer)."""
    store = ClipStore(tmp_path / "bank", cfg.storage, cfg.speakers)
    eng = Engine(cfg, backend=MemoryBackend(cfg.audio), asr=OracleASR(lobby, jitter_ms=25), store=store)
    blk = SR // 50
    for a in range(0, lobby.audio.size, blk):
        if eng.feed(lobby.audio[a : a + blk]):
            eng.learn_pending()
    eng.flush_vad()
    eng.learn_pending()
    yield eng
    eng.close()


def tone(n: int, f: float = 220.0, amp: float = 0.3, sr: int = SR, seed: int = 0) -> np.ndarray:
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    x = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3, 4)) * amp * 0.5
    return (x + rng.standard_normal(n) * 0.002).astype(np.float32)


def make_cand(text: str, quality: float = 0.8, n: int = 3200, f: float = 220.0, forced: bool = False, w0: int = 0,
              amp: float = 0.3) -> ClipCandidate:
    x = tone(n, f, amp)
    k = len(text.split())
    return ClipCandidate(text, w0, w0 + k, x, f, 20.0 * np.log10(float(np.sqrt(np.mean(x**2)))), 900.0, 0.1, 0.9, 0.9, 0.9, 0.0,
                         quality, forced)
