# Contributing to Mimic-5

Thanks for wanting to help! Bug reports with a **recording or a `mimic5 inspect` output** are worth gold, since the hard part of this project is
how real voices behave.

## Setup

```bash
git clone https://github.com/5ivesaw/Mimic-5 && cd Mimic-5
python -m venv .venv && . .venv/bin/activate
pip install -e ".[all,dev]"
```

The core (`codec`, `dsp`, `vad`, `slicer`, `store`, `planner`, `synth`, `engine`, `control`, `cli`) depends on **numpy only**, on purpose. Heavy or
optional things (Vosk, Qt, soundcard, pynput, model2vec) are imported lazily and must degrade gracefully when absent.

## Before you open a PR

```bash
ruff check src tests scripts                  # lint
pytest -m "not integration and not gui"       # fast, numpy-only
python -m mimic5 selftest                     # the full pipeline on synthetic voices
pytest -m "integration or gui"                # needs the extras and the Vosk model (CI runs it too)
```

## Where things live

* **Signal processing changes** (`vad.py`, `slicer.py`, `synth.py`): add or adjust a test that uses the synthetic lobby (`voicegen.py`, ground-truth word timings),
  and if the change is audible, say how you listened to it.
* **GUI**: keep decisions in `gui/logic.py` (no Qt, unit-tested) and drawing in the widgets. Qt tests run off-screen in CI (`QT_QPA_PLATFORM=offscreen`).
* **Audio backends** (`audio.py`): everything platform specific is behind the `Backend` interface; `MemoryBackend` is what tests use.
* **Branding**: `python scripts/make_icons.py` regenerates every icon and banner from one piece of geometry.

## Style

* Python 3.11+, type hints on public functions, short docstrings that say *why*.
* Keep the real-time paths allocation-light and thread-safe; the capture thread must never block on the recogniser.
* No network calls at import time, nothing is ever uploaded, and models are downloaded only when the user asks (`mimic5 models fetch`).

## Releasing

Tag `vX.Y.Z` on a commit whose CI is green. `release.yml` builds Linux and Windows bundles, smoke-tests the frozen executables, and publishes them with checksums.
