"""Speech recognition with word timestamps.

Mimic-5 only needs *where each word starts and ends* in an utterance, so it uses
Vosk's Kaldi recogniser (streams on a dual-core laptop, returns per-word timings).
The interface is tiny, so other engines can be plugged in and other languages are
just another model folder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import threading
from typing import Protocol

import numpy as np

from mimic5.codec import f32_to_i16
from mimic5.config import AsrCfg, model_roots, models_root

SR = 16000


@dataclass
class WordStamp:
    word: str
    start: float  # seconds from the start of the audio handed to the recogniser
    end: float
    conf: float = 1.0


@dataclass
class AsrResult:
    words: list[WordStamp]
    text: str = ""
    xvector: np.ndarray | None = None  # speaker embedding, if the speaker model is loaded
    extra: dict = field(default_factory=dict)


class ASR(Protocol):
    def transcribe(self, samples: np.ndarray, t0: float = 0.0) -> list[WordStamp]: ...


# --------------------------------------------------------------------------- model discovery


def resolve_model_dir(name_or_path: str) -> Path | None:
    """A Vosk model folder from a name under the models directory, or an explicit path. Handles one level of nesting."""
    p = Path(name_or_path).expanduser()
    cands = [p] if p.is_absolute() else [root / name_or_path for root in model_roots()]
    # Reuse a pre-existing VoxSplice Vosk download instead of downloading it again.
    # Prioritize the user's downloaded L-Graph model first, then small-en.
    # Do not search the real home when tests/portable installs specify MIMIC5_HOME.
    if name_or_path in {"default-en", "auto"} and not os.environ.get("MIMIC5_HOME"):
        cands.extend([
            Path.home() / ".local/share/voxsplice/models/vosk-lgraph-en/vosk-model-en-us-0.22-lgraph",
            Path.home() / ".local/share/voxsplice/models/vosk-small-en/vosk-model-small-en-us-0.15",
        ])
    for c in cands:
        for d in (c, *([x for x in c.iterdir() if x.is_dir()] if c.is_dir() else [])):
            if (d / "am").is_dir() or (d / "final.ext.raw").exists() or ((d / "conf").is_dir() and (d / "graph").exists()):
                return d
    return None


def find_models() -> list[str]:
    names = {d.name for root in model_roots() if root.is_dir() for d in root.iterdir() if d.is_dir()}
    return sorted(names)


# --------------------------------------------------------------------------- Vosk


def _prepare_for_asr(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """Trim dead leading/trailing silence and normalize quiet speech so Vosk decodes faster and cleaner.

    Returns ``(trimmed_samples, lead_offset_seconds)`` so word timestamps map back to the original buffer.
    """
    x = np.asarray(samples, dtype=np.float32)
    if x.size < SR // 10:
        return x, 0.0
    hop = SR // 100
    n_f = x.size // hop
    if n_f < 4:
        return x, 0.0
    frames = x[: n_f * hop].reshape(n_f, hop)
    e = np.sqrt(np.mean(np.square(frames), axis=1))
    pk = float(e.max())
    if pk <= 1e-6:
        return x, 0.0
    floor = float(np.percentile(e, 10))
    thr = max(floor * 2.0, pk * 0.04)
    act = np.nonzero(e > thr)[0]
    if act.size == 0:
        return x, 0.0
    # Keep 50 ms pre-roll and 70 ms post-roll for Kaldi acoustic context
    f0 = max(0, int(act[0]) - 5)
    f1 = min(n_f, int(act[-1]) + 8)
    s0 = f0 * hop
    s1 = min(x.size, f1 * hop)
    trimmed = x[s0:s1].copy()
    abs_pk = float(np.max(np.abs(trimmed)))
    if 0.005 < abs_pk < 0.35:
        trimmed = trimmed * min(0.55 / abs_pk, 6.0)
    return trimmed, s0 / SR


class VoskASR:
    def __init__(self, model_dir: str | os.PathLike[str], speaker_dir: str | os.PathLike[str] | None = None,
                 min_conf: float = 0.0):
        import vosk  # optional dependency: pip install mimic5[asr]

        vosk.SetLogLevel(-1)
        self._vosk = vosk
        self.model = vosk.Model(str(model_dir))
        self.spk = vosk.SpkModel(str(speaker_dir)) if speaker_dir else None
        self.min_conf = min_conf
        self.model_dir = str(model_dir)
        self._rec_lock = threading.Lock()
        self._rec = None

    def _make_recognizer(self):
        rec = self._vosk.KaldiRecognizer(self.model, SR)
        rec.SetWords(True)
        if self.spk is not None:
            rec.SetSpkModel(self.spk)
        return rec

    def transcribe_ex(self, samples: np.ndarray) -> AsrResult:
        trimmed, lead_s = _prepare_for_asr(samples)
        tail = np.zeros(int(0.12 * SR), np.float32)
        pcm = f32_to_i16(np.concatenate([trimmed, tail]))
        raw = pcm.tobytes()
        with self._rec_lock:
            rec = self._rec
            if rec is None or not hasattr(rec, "Reset"):
                rec = self._make_recognizer()
                self._rec = rec
            else:
                try:
                    rec.Reset()
                except Exception:
                    rec = self._rec = self._make_recognizer()
            step = 32000
            for i in range(0, len(raw), step):
                rec.AcceptWaveform(raw[i : i + step])
            res = json.loads(rec.FinalResult())
        dur = samples.size / SR
        words = [
            WordStamp(
                str(w["word"]),
                min(dur, float(w["start"]) + lead_s),
                min(dur + 0.25, float(w["end"]) + lead_s),
                float(w.get("conf", 1.0)),
            )
            for w in res.get("result", ())
            if w.get("word")
        ]
        xv = np.asarray(res["spk"], np.float32) if res.get("spk") else None
        return AsrResult(words, res.get("text", ""), xv)

    def transcribe(self, samples: np.ndarray, t0: float = 0.0) -> list[WordStamp]:
        return self.transcribe_ex(samples).words


class NullASR:
    """No model installed: learning is disabled, everything else still works (ingest by alignment, say, render)."""

    available = False

    def transcribe(self, samples: np.ndarray, t0: float = 0.0) -> list[WordStamp]:
        return []


def load_asr(cfg: AsrCfg) -> tuple[ASR, str]:
    """Best available recogniser and a human-readable status line."""
    mdir = resolve_model_dir(cfg.model)
    if mdir is None:
        return NullASR(), f"no speech model '{cfg.model}' in {models_root()} - run `mimic5 models fetch en`"
    spk = resolve_model_dir("speaker")
    try:
        asr = VoskASR(mdir, spk, cfg.min_word_conf)
        return asr, f"Vosk model {mdir.name}" + (" + speaker ID" if spk else "")
    except ImportError:
        return NullASR(), "the 'vosk' package is not installed - pip install mimic5[asr]"
    except Exception as exc:  # corrupt model etc.
        return NullASR(), f"could not load speech model: {exc}"


# --------------------------------------------------------------------------- model downloads

MODEL_REGISTRY: dict[str, dict] = {
    "en": {
        "folder": "default-en",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        "what": "Vosk small English model (~40 MB)",
    },
    "spk": {
        "folder": "speaker",
        "url": "https://alphacephei.com/vosk/models/vosk-model-spk-0.4.zip",
        "what": "Vosk speaker model (~13 MB): sharper 'who is talking' detection",
    },
    "semantic": {
        "folder": "semantic",
        "files": [
            "https://huggingface.co/minishlab/potion-base-8M/resolve/main/config.json",
            "https://huggingface.co/minishlab/potion-base-8M/resolve/main/model.safetensors",
            "https://huggingface.co/minishlab/potion-base-8M/resolve/main/tokenizer.json",
        ],
        "what": "model2vec potion-base-8M static embeddings (~30 MB): smarter word substitution",
    },
}


def _download(url: str, dest: Path, progress: bool = True) -> None:
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "mimic5-model-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as out:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            buf = r.read(1 << 18)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if progress and total and sys.stderr.isatty():
                print(f"\r  {dest.name}: {done * 100 // total:3d}%  ({done >> 20} / {total >> 20} MB)", end="", file=sys.stderr)
        if progress and total and sys.stderr.isatty():
            print(file=sys.stderr)
    if dest.stat().st_size == 0:
        raise OSError(f"empty download from {url}")


def fetch_model(key: str, dest: Path | None = None, url: str | None = None, as_name: str | None = None) -> Path:
    """Download + unpack a model into ``dest`` (default: the models directory). Returns the model folder."""
    import shutil
    import tempfile
    import zipfile

    spec = MODEL_REGISTRY.get(key)
    if spec is None and not url:
        raise ValueError(f"unknown model '{key}' (known: {', '.join(MODEL_REGISTRY)}; or pass --url)")
    dest = Path(dest) if dest else models_root()
    dest.mkdir(parents=True, exist_ok=True)
    folder = as_name or (spec["folder"] if spec else key)
    target = dest / folder
    if target.exists() and any(target.iterdir()):
        return target
    tmp = Path(tempfile.mkdtemp(prefix="mimic5-model-"))
    try:
        if spec and "files" in spec and not url:
            target.mkdir(parents=True, exist_ok=True)
            for u in spec["files"]:
                _download(u, target / u.rsplit("/", 1)[-1])
            return target
        z = tmp / "model.zip"
        _download(url or spec["url"], z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(tmp / "x")
        root = tmp / "x"
        inner = [d for d in root.iterdir() if d.is_dir()]
        src = inner[0] if len(inner) == 1 and not (root / "am").exists() else root
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(src), str(target))
        return target
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
