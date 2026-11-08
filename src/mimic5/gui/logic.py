"""GUI logic with no Qt in it, so it can be unit-tested anywhere.

Everything the windows *decide* (what a toast says, how loud the meter looks, which hotkey string
a library wants, how history scrolls) lives here; the widgets only draw it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# (key, label, one-line explanation) - the order is the order of the chips in the UI
MODE_INFO: list[tuple[str, str, str]] = [
    ("natural", "Natural", "Best stitch from everyone: jumps between voices only when it has to."),
    ("mimic", "Mimic", "Sticks to one person (the one who spoke last, or the voice you pick)."),
    ("chaos", "Chaos", "Hops to a different voice on almost every word."),
    ("low", "Low", "Prefers the deepest voices in the lobby."),
    ("high", "High", "Prefers the highest voices in the lobby."),
    ("random", "Random", "Adds dice to the choice: unpredictable but still understandable."),
]
MODE_LABEL = {k: label for k, label, _ in MODE_INFO}
MODE_HELP = {k: text for k, _, text in MODE_INFO}
MODE_KEYS = [k for k, _, _ in MODE_INFO]


def next_mode(current: str, step: int = 1) -> str:
    """Cycle through the modes (used by Tab in the pill)."""
    try:
        i = MODE_KEYS.index(current)
    except ValueError:
        i = 0
    return MODE_KEYS[(i + step) % len(MODE_KEYS)]


# ---------------------------------------------------------------------------- audio level


def db_to_frac(db: float, floor_db: float = -70.0, ceil_db: float = -6.0) -> float:
    """Map a dBFS level onto 0..1 for a meter."""
    if db != db:  # NaN
        return 0.0
    if db <= floor_db:
        return 0.0
    if db >= ceil_db:
        return 1.0
    return (db - floor_db) / (ceil_db - floor_db)


# ---------------------------------------------------------------------------- toasts


@dataclass
class Toast:
    kind: str  # ok | partial | empty | error | info
    title: str
    detail: str = ""

    @property
    def glyph(self) -> str:
        return {"ok": "✓", "partial": "◐", "empty": "∅", "error": "!", "info": "•"}.get(self.kind, "•")


def describe_said(d: dict) -> Toast:
    """Turn the engine's ``said`` summary into what the pill shows under the text box."""
    cov = float(d.get("coverage", 0.0))
    usable = float(d.get("usable", 0.0))
    missing = [str(m) for m in (d.get("missing") or [])]
    approximate = [x for x in (d.get("approximated") or []) if isinstance(x, dict)]
    ms = float(d.get("ms", 0.0))
    dur = float(d.get("duration", 0.0))
    if dur <= 0.0:
        if missing:
            return Toast("empty", "Nothing to say yet", "Not heard yet: " + ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else ""))
        return Toast("empty", "Nothing to say yet", "The clip bank is empty. Listen to a lobby first, or load the starter pack.")
    head = f"{int(round(cov * 100))}% exact · {dur:.1f} s · {ms:.0f} ms"
    if not d.get("played", True):
        head += " · not played"
    if missing:
        return Toast("partial", head, "skipped: " + ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else ""))
    if approximate:
        return Toast(
            "partial",
            head,
            "approximate: " + ", ".join(f"{x.get('requested')} ≈ {x.get('played')}" for x in approximate[:5]),
        )
    if usable < 0.999 and cov < 0.5:
        return Toast("partial", head, "mostly stand-ins for words it has not heard")
    return Toast("ok", head)


def describe_preview(n_words: int, missing: list[str], coverage: float = 1.0) -> Toast | None:
    """Live hint while typing: how much of the sentence the bank can say right now."""
    if n_words <= 0:
        return None
    if not missing and coverage < 0.999:
        return Toast(
            "partial",
            "Playable with approximations",
            f"{int(round(coverage * 100))}% exact — some recorded sounds differ from requested words",
        )
    if not missing:
        return Toast("ok", "Ready", f"all {n_words} word{'s' if n_words != 1 else ''} available \u00b7 {int(round(coverage * 100))}% exact")
    have = max(0, n_words - len(missing))
    return Toast(
        "partial",
        f"{have} of {n_words} words available",
        "will skip: " + ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else ""),
    )


def describe_learned(d: dict) -> str:
    who = d.get("speaker_label") or f"#{d.get('speaker', '?')}"
    return f"{who}: “{d.get('text', '')}”  +{d.get('added', 0)}"


# ---------------------------------------------------------------------------- history


@dataclass
class History:
    """Up / Down arrow history for the pill, like a shell. Keeps the unsent draft while you browse."""

    limit: int = 60
    items: list[str] = field(default_factory=list)
    _pos: int = -1  # -1 = not browsing
    _draft: str = ""

    def add(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if text in self.items:
            self.items.remove(text)
        self.items.append(text)
        del self.items[: -self.limit]
        self.reset()

    def reset(self) -> None:
        self._pos = -1
        self._draft = ""

    def older(self, current: str) -> str | None:
        if not self.items:
            return None
        if self._pos == -1:
            self._draft = current
            self._pos = len(self.items) - 1
        elif self._pos > 0:
            self._pos -= 1
        return self.items[self._pos]

    def newer(self, current: str) -> str | None:
        if self._pos == -1:
            return None
        if self._pos < len(self.items) - 1:
            self._pos += 1
            return self.items[self._pos]
        draft = self._draft
        self.reset()
        return draft


# ---------------------------------------------------------------------------- hotkeys


_MOD = {"ctrl": "<ctrl>", "control": "<ctrl>", "alt": "<alt>", "shift": "<shift>", "super": "<cmd>", "win": "<cmd>",
        "meta": "<cmd>", "cmd": "<cmd>"}
_KEY = {"space": "<space>", "enter": "<enter>", "return": "<enter>", "tab": "<tab>", "esc": "<esc>", "escape": "<esc>",
        "backspace": "<backspace>", "insert": "<insert>", "delete": "<delete>", "home": "<home>", "end": "<end>",
        "pageup": "<page_up>", "pagedown": "<page_down>", "up": "<up>", "down": "<down>", "left": "<left>", "right": "<right>",
        "`": "`", "grave": "`"}


def to_pynput_hotkey(spec: str) -> str:
    """``"ctrl+alt+space"`` -> ``"<ctrl>+<alt>+<space>"`` (the format pynput's GlobalHotKeys wants).

    Raises ``ValueError`` for an empty or nonsensical spec, so the UI can say so instead of silently doing nothing.
    """
    parts = [p.strip().lower() for p in spec.replace(" ", "").split("+") if p.strip()]
    if not parts:
        raise ValueError("empty hotkey")
    out: list[str] = []
    for i, p in enumerate(parts):
        last = i == len(parts) - 1
        if p in _MOD and not last:
            out.append(_MOD[p])
        elif last and p in _KEY:
            out.append(_KEY[p])
        elif last and len(p) == 1:
            out.append(p)
        elif last and p[0] == "f" and p[1:].isdigit() and 1 <= int(p[1:]) <= 24:
            out.append(f"<{p}>")
        else:
            raise ValueError(f"cannot understand '{p}' in hotkey '{spec}'")
    if len(out) < 2 and not (len(out) == 1 and out[0].startswith("<f")):
        raise ValueError("use at least one modifier, e.g. ctrl+alt+space")
    return "+".join(out)


def pretty_hotkey(spec: str) -> str:
    return "+".join(p.strip().capitalize() for p in spec.split("+") if p.strip())


# ---------------------------------------------------------------------------- status text


def status_line(stats: dict, asr_ok: bool = True) -> tuple[str, str]:
    """(state, human text) for the big status card. state: speaking | listening | paused | idle | deaf."""
    if stats.get("speaking"):
        return "speaking", "Speaking through the virtual microphone"
    if not stats.get("running"):
        return "idle", "Stopped"
    if not asr_ok:
        return "deaf", "Not listening: no speech model installed yet"
    if not stats.get("listening"):
        return "idle", "Starting to listen ..."
    if not stats.get("learning", True):
        return "paused", "Paused: not learning new clips (you can still speak)"
    q = int(stats.get("queued_utterances", 0) or 0)
    rec = bool(stats.get("recognizing", False))
    if rec or q > 0:
        active = q + (1 if rec else 0)
        return "listening", f"Listening and learning · indexing {active} utterance{'s' if active != 1 else ''}"
    return "listening", "Listening and learning"


def human_bytes_mb(mb: float) -> str:
    return f"{mb:.1f} MB" if mb < 100 else f"{mb:.0f} MB"


def bank_summary(stats: dict) -> str:
    base = (
        f"{stats.get('words', 0)} words · {stats.get('phrases', 0)} phrases · "
        f"{stats.get('speakers', 0)} voices · {human_bytes_mb(float(stats.get('disk_mb', 0.0)))}"
        + (f" of {stats.get('cap_mb')} MB" if stats.get("cap_mb", 0) else " · unlimited retention")
    )
    unavail = int(stats.get("unavailable", 0) or 0)
    if unavail > 0:
        base += f" · {unavail} missing-audio row(s) preserved"
    return base


def elide(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: max(1, n - 1)].rstrip() + "…"
