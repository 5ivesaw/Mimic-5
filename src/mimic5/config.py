"""Configuration: typed dataclasses, TOML load/save, per-OS directories.

Everything has a sensible default, so a missing config file is fine. The
``MIMIC5_HOME`` environment variable relocates *all* state (config, data,
runtime) under one folder, which gives a portable install and makes the test
suite hermetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
import json
import os
from pathlib import Path
import sys
import tomllib
from typing import Any

from mimic5 import APP_NAME, APP_SLUG

# --------------------------------------------------------------------------- paths


def _home_override() -> Path | None:
    v = os.environ.get("MIMIC5_HOME")
    return Path(v).expanduser() if v else None


def config_dir() -> Path:
    ho = _home_override()
    if ho:
        return ho / "config"
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / APP_SLUG


def data_dir() -> Path:
    ho = _home_override()
    if ho:
        return ho / "data"
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / APP_SLUG


def cache_dir() -> Path:
    ho = _home_override()
    if ho:
        d = ho / "cache"
    elif sys.platform == "win32":
        d = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP_NAME / "Cache"
    elif sys.platform == "darwin":
        d = Path.home() / "Library" / "Caches" / APP_NAME
    else:
        d = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / APP_SLUG
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_root() -> Path:
    """Where speech / embedding models live. ``MIMIC5_MODELS_DIR`` overrides (CI, portable installs)."""
    v = os.environ.get("MIMIC5_MODELS_DIR")
    d = Path(v).expanduser() if v else data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bundled_models_dir() -> Path | None:
    """The ``models/`` folder shipped next to a frozen (PyInstaller) build, if there is one."""
    if getattr(sys, "frozen", False):
        p = Path(sys.executable).resolve().parent / "models"
        if p.is_dir():
            return p
    return None


def model_roots() -> list[Path]:
    """Every folder searched for models: the user's own first (downloads land there), then the bundled one."""
    roots = [models_root()]
    b = bundled_models_dir()
    if b is not None and b not in roots:
        roots.append(b)
    return roots


def runtime_dir() -> Path:
    d = data_dir() / "run"
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_config_path() -> Path:
    return config_dir() / "config.toml"


# --------------------------------------------------------------------------- sections


@dataclass
class GeneralCfg:
    profile: str = "default"  # separate clip banks: one per lobby / friend group
    language: str = "en"  # selects tokenizer rules + thesaurus; ASR model is set in [asr]
    log_level: str = "INFO"


@dataclass
class AudioCfg:
    backend: str = "auto"  # auto | pulse | soundcard | files
    capture_source: str = "auto"  # what to listen to; "auto" = monitor of your default output
    mic_source: str = "auto"  # your real mic (voice-puppet mode only)
    output_sink: str = "auto"  # where Mimic talks; "auto" = the Mimic-5 virtual mic / VB-Cable
    output_rate: int = 48000
    block_ms: int = 20
    cooldown_ms: int = 320  # half-duplex guard after Mimic stops talking (covers loopback drain)
    create_virtual_devices: bool = True  # Linux: create the virtual mic on start
    keep_virtual_devices: bool = False  # Linux: leave it loaded when Mimic exits
    monitor_self: bool = True  # also hear generated speech locally; monitor only once to avoid echo


@dataclass
class StorageCfg:
    policy: str = "permanent"  # "permanent" (never auto-delete) | "managed" (enforce limits below)
    cap_mb: int = 0  # 0 = unlimited; no automatic clip deletion based on disk size
    format: str = "pcm16k"  # preserve quality; pcm16k | mulaw16k | mulaw12k | mulaw8k
    slots_per_text: int = 0  # 0 = keep every distinct capture; no variant replacement
    retention_days: int = 0  # 0 = no time-based deletion
    cache_mb: int = 32  # decoded-clip LRU cache
    backup_interval_minutes: int = 60  # periodic local snapshots (0 disables automatic backups)
    backup_keep: int = 3  # keep last 3 snapshots; 0 = keep every snapshot


@dataclass
class AsrCfg:
    backend: str = "vosk"
    model: str = "default-en"  # a name under <data>/models, or an absolute path
    min_word_conf: float = 0.45
    max_backlog_s: float = 45.0  # drop oldest utterances when the CPU cannot keep up


@dataclass
class VadCfg:
    margin_db: float = 11.0  # speech must exceed the tracked noise floor by this much
    abs_min_db: float = -55.0  # ...and this absolute level (speech-band dBFS)
    onset_ms: int = 55  # fast speech onset detection
    hang_ms: int = 280  # snappy end-of-utterance detection without chopping final syllables
    preroll_ms: int = 160
    min_speech_ms: int = 210
    max_utt_s: float = 8.0  # split long rants at quiet moments so words enter the bank faster
    min_voiced_ratio: float = 0.10  # reject utterances with no voiced frames (explosions, music hits)


@dataclass
class SlicerCfg:
    min_gap_ms: float = 25.0  # a pause at least this long is a clean boundary...
    gap_depth: float = 0.55  # ...as long as the energy there really dipped this low
    dip_ratio: float = 0.25  # an energy dip this deep is clean even with zero pause (stops, plosives)
    max_chain: int = 4  # longest locked phrase (words glued by coarticulation)
    min_clip_ms: float = 70.0
    max_clip_ms: float = 2200.0
    refine_ms: float = 40.0  # how far boundaries may be nudged to the true energy edge
    min_clip_db: float = -52.0
    max_flatness: float = 0.55  # reject noise-like clips (explosions, wind)
    forced_cuts: bool = True  # also keep single words cut out of a locked phrase (lower priority fallback)
    edge_pad_ms: float = 14.0  # room-tone kept on each side of a clean pause so cuts do not sound gated


@dataclass
class SynthCfg:
    target_dbfs: float = -20.0
    max_gain_db: float = 12.0  # never boost a quiet clip more than this (no noise blow-ups)
    min_gain_db: float = -14.0
    speed: float = 1.0  # playback speed multiplier (0.40..1.60; < 1.0 slows fast clips via pitch-preserving WSOLA)
    target_wpm: int = 135  # target speaking rate in WPM (0 = off; expands rushed clips to natural syllable pacing)
    min_word_ms: float = 210.0  # minimum duration floor per word so fast-talking clips never blur into an inaudible flash
    gap_ms: float = 65.0  # space in ms between stitched words (0..400 ms)
    crossfade_ms: float = 12.0  # phase-aligned equal-power crossfade when gap_ms == 0
    fade_ms: float = 5.0  # gentle onset fade (preserves initial consonants)
    release_ms: float = 16.0  # smooth syllable tail release so cut words never stop abruptly
    natural_gap_max_ms: float = 220.0
    lead_ms: float = 12.0
    tail_ms: float = 40.0
    polish: bool = True  # DC/rumble removal + subtle presence clarity + soft peak limiter

    @property
    def word_space_ms(self) -> float:
        return self.gap_ms

    @word_space_ms.setter
    def word_space_ms(self, val: float) -> None:
        self.gap_ms = float(val)


@dataclass
class PlannerCfg:
    mode: str = "mimic"  # keep selected speaker; natural | mimic | chaos | low | high | random
    speaker: str = ""  # target for `mimic` mode ("" = whoever spoke last)
    mimic_strict: bool = True  # never borrow a different speaker when mimicking a voice
    min_similarity: float = 0.62  # below this a substitute word is not used
    substitute: bool = False  # never replace words with semantic guesses unless explicitly enabled
    phonetic_fallback: bool = True  # approximate missing words using closest recorded speech sounds
    skip_missing: bool = False  # report missing vocabulary rather than silently skipping
    max_span: int = 5
    candidates_per_span: int = 20  # evaluate diverse variants per span for sentence-level acoustic matching
    recent_window_s: float = 20.0
    seed: int = 0  # 0 = nondeterministic
    low_hz: float = 135.0  # `low` mode prefers clips whose pitch is at/below this
    high_hz: float = 175.0  # `high` mode prefers clips whose pitch is at/above this


@dataclass
class PuppetCfg:
    enabled: bool = False  # open your real mic and speak through Mimic (push-to-talk)
    preroll_ms: int = 300
    max_s: float = 12.0


@dataclass
class ControlCfg:
    host: str = "127.0.0.1"
    port: int = 47770
    max_chars: int = 400
    rate_limit_per_s: float = 6.0
    token: str = ""  # if set, JSON commands must carry {"token": ...}


@dataclass
class SpeakerCfg:
    enabled: bool = True
    threshold: float = 1.0  # distance above which a voice is treated as a new person (heuristic: pitch + timbre)
    max_speakers: int = 24


@dataclass
class UiCfg:
    theme: str = "dark"
    pill_pinned: bool = False  # keep the quick-type pill on screen after sending
    pill_hotkey: str = "ctrl+alt+space"  # Windows / X11 only; on Wayland bind `mimic5 quick` in your compositor
    pill_x: int = -1  # -1 = bottom-centre of the primary screen
    pill_y: int = -1
    pill_opacity: float = 0.98
    start_minimized: bool = False
    tray: bool = True


@dataclass
class Config:
    general: GeneralCfg = field(default_factory=GeneralCfg)
    audio: AudioCfg = field(default_factory=AudioCfg)
    storage: StorageCfg = field(default_factory=StorageCfg)
    asr: AsrCfg = field(default_factory=AsrCfg)
    vad: VadCfg = field(default_factory=VadCfg)
    slicer: SlicerCfg = field(default_factory=SlicerCfg)
    synth: SynthCfg = field(default_factory=SynthCfg)
    planner: PlannerCfg = field(default_factory=PlannerCfg)
    puppet: PuppetCfg = field(default_factory=PuppetCfg)
    control: ControlCfg = field(default_factory=ControlCfg)
    speakers: SpeakerCfg = field(default_factory=SpeakerCfg)
    ui: UiCfg = field(default_factory=UiCfg)

    # ------------------------------------------------------------------ helpers
    def profile_dir(self) -> Path:
        name = "".join(c for c in self.general.profile if c.isalnum() or c in "-_") or "default"
        d = data_dir() / "profiles" / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def models_dir(self) -> Path:
        return models_root()

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {f.name: {g.name: getattr(getattr(self, f.name), g.name) for g in fields(getattr(self, f.name))}
                for f in fields(self)}

    def apply(self, data: dict[str, Any]) -> list[str]:
        """Merge a nested dict into this config. Returns a list of warnings."""
        warnings: list[str] = []
        for section, values in data.items():
            sec = getattr(self, section, None)
            if sec is None or not is_dataclass(sec) or not isinstance(values, dict):
                warnings.append(f"unknown config section [{section}]")
                continue
            names = {f.name: f for f in fields(sec)}
            for key, val in values.items():
                if section == "synth" and key in ("word_space_ms", "space_ms"):
                    key = "gap_ms"
                if key not in names:
                    warnings.append(f"unknown key {section}.{key}")
                    continue
                default = getattr(sec, key)
                try:
                    setattr(sec, key, _coerce(val, default))
                except (TypeError, ValueError):
                    warnings.append(f"bad value for {section}.{key}: {val!r}")
        return warnings

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None) -> Config:
        cfg = cls()
        p = Path(path) if path else default_config_path()
        if p.is_file():
            try:
                with p.open("rb") as fh:
                    cfg.apply(tomllib.load(fh))
            except (tomllib.TOMLDecodeError, OSError) as exc:  # a broken file must never brick the app
                print(f"[mimic5] ignoring unreadable config {p}: {exc}", file=sys.stderr)
        return cfg

    def save(self, path: str | os.PathLike[str] | None = None) -> Path:
        p = Path(path) if path else default_config_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(dump_toml(self), encoding="utf-8")
        return p


def _coerce(val: Any, default: Any) -> Any:
    if isinstance(default, bool):
        if isinstance(val, bool):
            return val
        if isinstance(val, str) and val.lower() in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            return val.lower() in {"true", "1", "yes", "on"}
        raise ValueError(val)
    if isinstance(default, int):
        if isinstance(val, bool):
            raise TypeError(val)
        return int(float(val)) if isinstance(val, str) and "." in val else int(val)
    if isinstance(default, float):
        if isinstance(val, bool):
            raise TypeError(val)
        return float(val)
    if isinstance(default, str):
        return str(val)
    return val


_HELP = {
    ("general", "profile"): "name of the clip bank in use; make one per lobby / friend group",
    ("audio", "capture_source"): '"auto" = what you hear (monitor of the default output)',
    ("audio", "output_sink"): '"auto" = the Mimic-5 virtual microphone',
    ("audio", "monitor_self"): "also play Mimic's voice in your own headphones (Linux)",
    ("audio", "cooldown_ms"): "half-duplex mute hold after speaking so loopback audio is never re-learned",
    ("storage", "policy"): '"permanent" (never auto-delete) | "managed" (use cap_mb / retention_days / slots_per_text)',
    ("storage", "cap_mb"): "0 = unlimited, never evict clips for space; positive limit permits automatic eviction",
    ("storage", "format"): "pcm16k | mulaw16k | mulaw12k | mulaw8k  (mu-law = slightly crunchy, 2-4x smaller)",
    ("storage", "slots_per_text"): "0 = retain every unique clip; positive limit permits replacement of older variants",
    ("storage", "backup_interval_minutes"): "automatic snapshots interval; 0 = disable (manual bank backup still works)",
    ("storage", "backup_keep"): "number of newest backup archives kept; 0 = never rotate backups",
    ("asr", "model"): "folder name under <data>/models, or an absolute path (see `mimic models`)",
    ("slicer", "min_gap_ms"): "pauses longer than this are clean cut points",
    ("slicer", "dip_ratio"): "energy dip (vs. neighbours) below which a zero-gap seam is still cleanly cuttable",
    ("slicer", "max_chain"): "most words that may be glued together by coarticulation",
    ("synth", "speed"): "playback speed multiplier (0.40..1.60; < 1.0 slows fast clips via pitch-preserving WSOLA)",
    ("synth", "target_wpm"): "target speaking rate in words per minute (0 = off; expands rushed clips to natural pacing)",
    ("synth", "min_word_ms"): "minimum duration floor in ms per single word so fast-talking clips never sound like a blur",
    ("synth", "gap_ms"): "space in milliseconds between stitched words (0..400 ms)",
    ("planner", "mode"): "natural | mimic | chaos | low | high | random",
    ("planner", "phonetic_fallback"): "true = approximate missing words from closest recorded speech sounds; false = exact only",
    ("planner", "candidates_per_span"): "variants evaluated per word span for pitch/timbre/loudness matching",
    ("control", "port"): "UDP port on 127.0.0.1 for `mimic say`, the pill, and game mods",
}


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    return json.dumps(str(v), ensure_ascii=False)


def dump_toml(cfg: Config) -> str:
    out = [f"# {APP_NAME} configuration — every key is optional; delete a line to restore its default.\n"]
    for section, values in cfg.to_dict().items():
        out.append(f"\n[{section}]")
        for key, val in values.items():
            hint = _HELP.get((section, key))
            if hint:
                out.append(f"# {hint}")
            out.append(f"{key} = {_toml_value(val)}")
    return "\n".join(out) + "\n"
