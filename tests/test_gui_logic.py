"""The GUI's decisions, tested without Qt (these run on every platform in the core CI job)."""

from __future__ import annotations

import pytest

from mimic5.gui import logic, theme


def test_modes_are_consistent_with_the_planner():
    from mimic5.planner import MODES

    assert set(logic.MODE_KEYS) == set(MODES)
    assert all(logic.MODE_LABEL[k] and logic.MODE_HELP[k] for k in logic.MODE_KEYS)


def test_next_mode_cycles_and_survives_junk():
    seen, m = [], "natural"
    for _ in range(len(logic.MODE_KEYS)):
        m = logic.next_mode(m)
        seen.append(m)
    assert set(seen) == set(logic.MODE_KEYS) and m == "natural"
    assert logic.next_mode("nonsense") == logic.MODE_KEYS[1]
    assert logic.next_mode("natural", -1) == logic.MODE_KEYS[-1]


def test_db_to_frac_is_monotonic_and_clamped():
    vals = [logic.db_to_frac(d) for d in (-120, -70, -50, -30, -6, 0)]
    assert vals[0] == 0.0 and vals[-1] == 1.0 and vals == sorted(vals)
    assert logic.db_to_frac(float("nan")) == 0.0


def test_describe_said_variants():
    ok = logic.describe_said(dict(coverage=1.0, usable=1.0, missing=[], ms=12, duration=1.8, played=True))
    assert ok.kind == "ok" and "100%" in ok.title and "1.8" in ok.title
    part = logic.describe_said(dict(coverage=0.6, usable=0.8, missing=["zebra"], ms=9, duration=1.0, played=True))
    assert part.kind == "partial" and "zebra" in part.detail
    approx = logic.describe_said(
        dict(coverage=0.5, usable=1.0, missing=[], approximated=[{"requested": "hella", "played": "hello"}], ms=8, duration=1.0)
    )
    assert approx.kind == "partial" and "hella ≈ hello" in approx.detail
    empty = logic.describe_said(dict(coverage=0.0, usable=0.0, missing=["a", "b"], ms=1, duration=0.0))
    assert empty.kind == "empty" and "a" in empty.detail
    bank_empty = logic.describe_said(dict(coverage=0, usable=0, missing=[], ms=1, duration=0))
    assert bank_empty.kind == "empty" and "bank" in bank_empty.detail.lower()
    assert "not played" in logic.describe_said(dict(coverage=1, usable=1, missing=[], ms=1, duration=1, played=False)).title
    long = logic.describe_said(dict(coverage=0.1, usable=0.5, missing=[f"w{i}" for i in range(20)], ms=1, duration=1))
    assert long.detail.endswith("...")


def test_describe_preview():
    assert logic.describe_preview(0, []) is None
    assert logic.describe_preview(4, []).kind == "ok"
    assert logic.describe_preview(4, [], coverage=0.5).kind == "partial"
    t = logic.describe_preview(4, ["x"])
    assert t.kind == "partial" and t.title.startswith("3 of 4")


def test_history_behaves_like_a_shell():
    h = logic.History(limit=3)
    assert h.older("draft") is None and h.newer("x") is None
    for t in ("one", "two", "three", "four"):
        h.add(t)
    assert h.items == ["two", "three", "four"]  # limit
    assert h.older("my draft") == "four"
    assert h.older("") == "three"
    assert h.older("") == "two"
    assert h.older("") == "two"  # stops at the oldest
    assert h.newer("") == "three"
    assert h.newer("") == "four"
    assert h.newer("") == "my draft"  # back to what you were typing
    assert h.newer("") is None
    h.add("three")  # re-adding moves it to the end instead of duplicating
    assert h.items == ["two", "four", "three"]
    h.add("   ")
    assert len(h.items) == 3


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("ctrl+alt+space", "<ctrl>+<alt>+<space>"),
        ("Ctrl + Shift + F9", "<ctrl>+<shift>+<f9>"),
        ("alt+q", "<alt>+q"),
        ("win+`", "<cmd>+`"),
        ("f8", "<f8>"),
        ("control+enter", "<ctrl>+<enter>"),
    ],
)
def test_hotkey_conversion(spec, expected):
    assert logic.to_pynput_hotkey(spec) == expected


@pytest.mark.parametrize("bad", ["", "   ", "banana", "ctrl+", "ctrl+alt+nonsense", "q", "ctrl+f99"])
def test_bad_hotkeys_are_rejected(bad):
    with pytest.raises(ValueError):
        logic.to_pynput_hotkey(bad)


def test_status_line_priorities():
    base = dict(running=True, listening=True, learning=True, speaking=False)
    assert logic.status_line(base)[0] == "listening"
    assert "indexing" in logic.status_line({**base, "recognizing": True})[1]
    assert logic.status_line({**base, "speaking": True})[0] == "speaking"
    assert logic.status_line({**base, "learning": False})[0] == "paused"
    assert logic.status_line(base, asr_ok=False)[0] == "deaf"
    assert logic.status_line({**base, "running": False})[0] == "idle"


def test_small_helpers():
    assert logic.elide("a  b   c", 10) == "a b c"
    assert logic.elide("x" * 50, 10).endswith("…") and len(logic.elide("x" * 50, 10)) == 10
    assert logic.pretty_hotkey("ctrl+alt+space") == "Ctrl+Alt+Space"
    assert "words" in logic.bank_summary(dict(words=3, phrases=1, speakers=2, disk_mb=1.234, cap_mb=200))
    assert "preserved" in logic.bank_summary(dict(words=3, phrases=1, speakers=2, disk_mb=1.2, cap_mb=0, unavailable=2))
    assert logic.human_bytes_mb(1.26) == "1.3 MB" and logic.human_bytes_mb(150.4) == "150 MB"


def _contrast(hex1: str, hex2: str) -> float:
    def lum(h: str) -> float:
        h = h.lstrip("#")
        rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    l1, l2 = lum(hex1), lum(hex2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_stylesheets_and_high_contrast_palettes():
    for name in ("dark", "light"):
        css = theme.stylesheet(name)
        assert "$" not in css and "QPushButton#primary" in css and "QFrame#pillBody" in css
        assert "QWidget#pageHolder" in css and "QPushButton#echo" in css
        pal = theme.palette(name)
        for bg_key in ("bg", "bg2", "surface", "surface2"):
            assert _contrast(pal["text"], pal[bg_key]) >= 7.0
            assert _contrast(pal["muted"], pal[bg_key]) >= 4.5
    assert theme.palette("nope") is theme.DARK
    assert len(theme.VOICE_COLOURS) == 4


def test_gui_package_imports_without_qt():
    import importlib
    import sys

    if any(k.startswith("PySide6") for k in sys.modules):
        pytest.skip("Qt already imported in this process")
    importlib.import_module("mimic5.gui")
    importlib.import_module("mimic5.gui.logic")
    importlib.import_module("mimic5.gui.theme")
    assert not any(k.startswith("PySide6") for k in sys.modules)
