"""Minimal WAV reading/writing on the standard library, with an optional ffmpeg fallback for other formats."""

from __future__ import annotations

import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

from mimic5.codec import f32_to_i16, resample, to_mono


def read_wav(path: str | os.PathLike[str]) -> tuple[np.ndarray, int]:
    """Any PCM WAV -> (mono float32, sample rate)."""
    with wave.open(str(path), "rb") as w:
        n_ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    if n_ch > 1:
        x = x.reshape(-1, n_ch)
    return to_mono(x), sr


def write_wav(path: str | os.PathLike[str], x: np.ndarray, sr: int) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(f32_to_i16(x).astype("<i2").tobytes())
    return p


def read_audio(path: str | os.PathLike[str], sr: int = 16000) -> np.ndarray:
    """Load WAV (or, if ffmpeg is installed, anything) as mono float32 at ``sr``."""
    p = Path(path)
    try:
        x, rate = read_wav(p)
        return resample(x, rate, sr) if rate != sr else x
    except (wave.Error, EOFError, ValueError):
        ff = shutil.which("ffmpeg")
        if not ff:
            raise ValueError(f"{p.name}: not a PCM WAV, and ffmpeg is not installed to convert it") from None
        out = subprocess.run([ff, "-v", "error", "-i", str(p), "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(out, "<i2").astype(np.float32) / 32768.0
