"""The five pages of the main window: Home, Say, Bank, Setup, About."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import sys

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mimic5 import APP_NAME, REPO_URL, __version__
from mimic5.align import STARTER_WORDS
from mimic5.asr import MODEL_REGISTRY, fetch_model, find_models
from mimic5.codec import FORMATS
from mimic5.config import Config, model_roots
from mimic5.engine import Engine
from mimic5.gui.bridge import EngineBridge
from mimic5.gui.logic import (
    MODE_HELP,
    MODE_INFO,
    bank_summary,
    db_to_frac,
    describe_learned,
    describe_preview,
    describe_said,
    elide,
    pretty_hotkey,
    status_line,
    to_pynput_hotkey,
)
from mimic5.gui.widgets import Card, LevelMeter, Orb, StatTile, Switch
from mimic5.ingest import ingest_audio
from mimic5.wavio import write_wav

ASSETS = Path(__file__).resolve().parent.parent / "assets"


@dataclass
class Ctx:
    """What every page needs; passed around instead of globals."""

    engine: Engine
    bridge: EngineBridge
    cfg: Config
    theme: str
    goto: Callable[[str], None]
    toggle_pill: Callable[[], None]
    apply_settings: Callable[[], None]


def label(text: str = "", name: str = "", wrap: bool = False) -> QLabel:
    lb = QLabel(text)
    if name:
        lb.setObjectName(name)
    lb.setWordWrap(wrap)
    return lb


def row(*widgets: QWidget | int, spacing: int = 10) -> QHBoxLayout:
    h = QHBoxLayout()
    h.setSpacing(spacing)
    h.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        if isinstance(w, int):
            h.addStretch(w)
        else:
            h.addWidget(w)
    return h


def titled(title: str, sub: str = "") -> QVBoxLayout:
    lay = QVBoxLayout()
    lay.setSpacing(2)
    lay.addWidget(label(title, "h1"))
    if sub:
        lay.addWidget(label(sub, "muted", True))
    return lay


class Page(QWidget):
    """Base: a transparent page that can refresh itself and react to engine events."""

    def __init__(self, ctx: Ctx):
        super().__init__()
        self.ctx = ctx
        self.setObjectName("page")

    def refresh(self) -> None:  # called when the page is shown, and by timers
        pass

    def on_event(self, kind: str, d: dict) -> None:
        pass

    def apply_theme(self, theme: str) -> None:
        pass


# ======================================================================================= HOME


class HomePage(Page):
    def __init__(self, ctx: Ctx):
        super().__init__(ctx)
        eng = ctx.engine
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)

        head = QHBoxLayout()
        head.setSpacing(14)
        self.orb = Orb(84)
        head.addWidget(self.orb)
        col = QVBoxLayout()
        col.setSpacing(3)
        self.status = label("Starting …", "status")
        self.sub = label("", "muted")
        col.addStretch(1)
        col.addWidget(self.status)
        col.addWidget(self.sub)
        col.addStretch(1)
        head.addLayout(col, 1)

        self.btn_echo = QPushButton("  Echo last clip  ")
        self.btn_echo.setObjectName("echo")
        self.btn_echo.setToolTip("Immediately replay the most recently completed speech segment (latest_clip.wav) without waiting for transcription (Ctrl+E)")
        self.btn_echo.clicked.connect(lambda: ctx.bridge.echo_async())
        head.addWidget(self.btn_echo, 0, Qt.AlignmentFlag.AlignVCenter)

        self.btn_pill = QPushButton("  Quick type  ")
        self.btn_pill.setObjectName("primary")
        self.btn_pill.setToolTip("Show the round quick-type pill")
        self.btn_pill.clicked.connect(lambda: ctx.toggle_pill())
        head.addWidget(self.btn_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(head)

        self.banner = QFrame()
        self.banner.setObjectName("banner")
        bl = QHBoxLayout(self.banner)
        bl.setContentsMargins(16, 12, 16, 12)
        self.banner_text = label("", "", True)
        bl.addWidget(self.banner_text, 1)
        self.banner_btn = QPushButton("Set up")
        self._banner_target = "setup"
        self.banner_btn.clicked.connect(lambda: ctx.goto(self._banner_target))
        bl.addWidget(self.banner_btn)
        lay.addWidget(self.banner)

        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        self.tiles = {k: StatTile(t) for k, t in (("words", "Words"), ("phrases", "Phrases"), ("speakers", "Voices"), ("bank", "Bank MB"))}
        for t in self.tiles.values():
            tiles.addWidget(t, 1)
        lay.addLayout(tiles)

        lvl = Card("Room level", "What Mimic-5 hears coming out of your speakers or headphones. The small tick is the noise floor it tracks.")
        self.meter = LevelMeter(ctx.theme)
        lvl.body.addWidget(self.meter)
        lay.addWidget(lvl)

        modes = Card("Voice mode")
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        chips = QHBoxLayout()
        chips.setSpacing(8)
        self.chips: dict[str, QPushButton] = {}
        for key, name, _help in MODE_INFO:
            b = QPushButton(name)
            b.setObjectName("chip")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _c=False, k=key: self._set_mode(k))
            self.group.addButton(b)
            chips.addWidget(b)
            self.chips[key] = b
        chips.addStretch(1)
        modes.body.addLayout(chips)
        self.mode_help = label("", "hint", True)
        modes.body.addWidget(self.mode_help)
        lay.addWidget(modes)

        act = Card("Activity", "New speech segments are saved immediately to latest_clip.wav for instant Echo while Vosk indexes words into the bank.")
        self.feed = QListWidget()
        self.feed.setMinimumHeight(170)
        self.feed.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.feed.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        act.body.addWidget(self.feed)
        self.pipeline_hint = label("", "hint", True)
        act.body.addWidget(self.pipeline_hint)
        self.btn_learn = QPushButton("Pause learning")
        self.btn_learn.clicked.connect(self._toggle_learning)
        self.btn_stop = QPushButton("Stop talking")
        self.btn_stop.clicked.connect(lambda: eng.interrupt())
        self.btn_echo_act = QPushButton("Echo last clip now")
        self.btn_echo_act.setObjectName("echo")
        self.btn_echo_act.clicked.connect(lambda: ctx.bridge.echo_async())
        act.body.addLayout(row(self.btn_learn, self.btn_stop, self.btn_echo_act, 1))
        lay.addWidget(act)
        lay.addStretch(1)

        self._timer = QTimer(self)
        self._timer.setInterval(450)
        self._timer.timeout.connect(self.refresh)
        self._last_error = ""
        self.refresh()

    # -- life cycle ---------------------------------------------------------------------------
    def showEvent(self, event) -> None:  # noqa: N802
        self._timer.start()
        self.refresh()
        super().showEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def apply_theme(self, theme: str) -> None:
        self.meter.set_theme(theme)

    # -- actions ------------------------------------------------------------------------------
    def _set_mode(self, key: str) -> None:
        try:
            self.ctx.engine.set_mode(key)
        except Exception as exc:
            self._log(f"! {exc}")

    def _toggle_learning(self) -> None:
        eng = self.ctx.engine
        eng.learning = not eng.learning
        eng.emit("status", learning=eng.learning)
        self.refresh()

    def _log(self, text: str) -> None:
        self.feed.insertItem(0, QListWidgetItem(text))
        while self.feed.count() > 100:
            self.feed.takeItem(self.feed.count() - 1)

    # -- data ---------------------------------------------------------------------------------
    def refresh(self) -> None:
        eng = self.ctx.engine
        s = eng.stats()
        state, text = status_line(s, eng.can_hear or not eng.running)
        self.status.setText(text)
        self.orb.set_state(state)
        self.sub.setText(bank_summary(s))
        self.tiles["words"].set_value(str(s.get("words", 0)))
        self.tiles["phrases"].set_value(str(s.get("phrases", 0)))
        self.tiles["speakers"].set_value(str(s.get("speakers", 0)))
        self.tiles["bank"].set_value(f"{float(s.get('disk_mb', 0.0)):.1f}")
        self.btn_learn.setText("Pause learning" if eng.learning else "Resume learning")
        latest_s = float(s.get("latest_clip_s", 0.0))
        if latest_s > 0:
            self.btn_echo.setText(f"  Echo last clip ({latest_s:.1f}s)  ")
        lat = s.get("latency") or {}
        q = int(s.get("queued_utterances", 0) or 0)
        rec = bool(s.get("recognizing", False))
        self.pipeline_hint.setText(
            f"Pipeline timings — Echo ready: {lat.get('echo_ready_ms', 0):.1f} ms · "
            f"ASR: {lat.get('asr_ms', 0):.0f} ms · Slice: {lat.get('align_slice_ms', 0):.1f} ms · "
            f"DB: {lat.get('db_commit_ms', 0):.1f} ms · Pending queue: {q + (1 if rec else 0)}"
        )
        mode = str(s.get("mode", "natural"))
        if mode in self.chips and not self.chips[mode].isChecked():
            self.chips[mode].setChecked(True)
        self.mode_help.setText(MODE_HELP.get(mode, ""))
        deaf = eng.running and not eng.can_hear
        empty = s.get("clips", 0) == 0
        if deaf:
            self.banner.setVisible(True)
            self.banner_text.setText(f"<b>Mimic-5 can't hear yet.</b> {eng.asr_status}. Download the free English speech model and it starts learning right away.")
            self.banner_btn.setText("Get the model")
            self._banner_target = "setup"
        elif empty:
            self.banner.setVisible(True)
            self.banner_text.setText("<b>The clip bank is empty.</b> Join a voice chat (or play any video with people talking) and Mimic-5 will start collecting words. "
                                     "No lobby handy? Record the starter pack from the Bank page.")
            self.banner_btn.setText("Open Bank")
            self._banner_target = "bank"
        else:
            self.banner.setVisible(False)

    def on_event(self, kind: str, d: dict) -> None:
        if kind == "level":
            frac = db_to_frac(float(d.get("db", -100.0)))
            self.meter.set_db(float(d.get("db", -100.0)), float(d.get("floor", -100.0)), bool(d.get("speaking")), bool(d.get("muted")))
            self.orb.set_level(frac)
        elif kind == "latest_clip":
            secs = float(d.get("seconds", 0.0))
            if secs > 0:
                self.btn_echo.setText(f"  Echo last clip ({secs:.1f}s)  ")
                self._log(f"◎ ready to Echo: latest_clip.wav ({secs:.1f}s trimmed, transcribing words…)")
        elif kind == "recognizing":
            self._log(f"◌ Recognizing captured speech ({d.get('seconds', 0):.1f}s)…")
            self.refresh()
        elif kind == "recognition_done":
            self.refresh()
        elif kind == "echoed":
            self._log(f"↻ Replaying {d.get('seconds', d.get('duration', 0)):.1f}s recorded audio")
            self.refresh()
        elif kind == "learned":
            if d.get("added"):
                self._log("● " + describe_learned(d))
                self.orb.flash()
            self.refresh()
        elif kind == "said":
            t = describe_said(d)
            self._log(f"▶ you: “{elide(str(d.get('text', '')), 60)}”   {t.title}")
            self.refresh()
        elif kind == "error":
            msg = f"! {d.get('where', '')}: {d.get('message', '')}"
            if msg != self._last_error:
                self._last_error = msg
                self._log(msg)
        elif kind in ("mode", "status", "speaking"):
            self.refresh()


# ======================================================================================= SAY


class SayPage(Page):
    def __init__(self, ctx: Ctx):
        super().__init__(ctx)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)
        lay.addLayout(titled("Say", "Type anything to stitch it from the word bank, or click Echo last clip to immediately repeat what someone just said."))

        card = Card()
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("hello everyone, i am definitely a real person")
        self.text.setFixedHeight(104)
        self.text.textChanged.connect(self._on_text)
        card.body.addWidget(self.text)
        self.hint = label("", "hint", True)
        card.body.addWidget(self.hint)

        self.mode = QComboBox()
        for key, name, _help in MODE_INFO:
            self.mode.addItem(name, key)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.voice = QComboBox()
        self.voice.setMinimumWidth(170)
        self.voice.currentIndexChanged.connect(self._voice_changed)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.clicked.connect(lambda: ctx.engine.interrupt())
        self.btn_echo = QPushButton("Echo last clip")
        self.btn_echo.setObjectName("echo")
        self.btn_echo.setToolTip("Immediately replay latest_clip.wav (trimmed speech, no transcription wait)")
        self.btn_echo.clicked.connect(lambda: ctx.bridge.echo_async())
        self.btn_file = QPushButton("Save as WAV…")
        self.btn_file.clicked.connect(self.render_to_file)
        self.btn_speak = QPushButton("  Speak  ")
        self.btn_speak.setObjectName("primary")
        self.btn_speak.clicked.connect(self.speak)
        card.body.addLayout(row(label("Mode", "muted"), self.mode, label("Voice", "muted"), self.voice, 1, self.btn_stop, self.btn_echo, self.btn_file, self.btn_speak))

        # --- Speed / WPM and Word Spacing Sliders --------------------------------------------
        self.speed_lbl = label("", "muted")
        self.speed_lbl.setMinimumWidth(165)
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(45, 150)
        self.speed_slider.setToolTip("Pitch-preserving WSOLA speech speed & WPM (slows down fast-talking clips without changing voice pitch)")
        self.speed_slider.setValue(int(round(float(ctx.cfg.synth.speed) * 100)))
        self.speed_slider.valueChanged.connect(self._on_speed_slider)

        self.space_lbl = label("", "muted")
        self.space_lbl.setMinimumWidth(135)
        self.space_slider = QSlider(Qt.Orientation.Horizontal)
        self.space_slider.setRange(0, 350)
        self.space_slider.setSingleStep(5)
        self.space_slider.setToolTip("Extra space (pause in ms) added between every stitched word")
        self.space_slider.setValue(int(round(float(ctx.cfg.synth.gap_ms))))
        self.space_slider.valueChanged.connect(self._on_space_slider)
        card.body.addLayout(row(self.speed_lbl, self.speed_slider, self.space_lbl, self.space_slider))
        self._update_pacing_labels()

        self.sw_approx = Switch(ctx.cfg.planner.phonetic_fallback, ctx.theme)
        self.sw_approx.toggled.connect(self._approx_toggled)
        self.sw_strict = Switch(ctx.cfg.planner.mimic_strict, ctx.theme)
        self.sw_strict.toggled.connect(self._strict_toggled)
        card.body.addLayout(row(
            self.sw_approx, label("Approximate missing words (subword / syllable / closest sound)", "muted"),
            self.sw_strict, label("Strict single-speaker (Mimic mode)", "muted"),
            1,
        ))
        lay.addWidget(card)

        res = Card("Last result")
        self.res_head = label("Nothing said yet.", "h2")
        self.res_missing = label("", "warn", True)
        self.res_plan = QPlainTextEdit()
        self.res_plan.setReadOnly(True)
        self.res_plan.setFixedHeight(92)
        self.res_plan.setPlaceholderText("Here you will see which voice said which word.")
        res.body.addWidget(self.res_head)
        res.body.addWidget(self.res_missing)
        res.body.addWidget(self.res_plan)
        lay.addWidget(res)

        hist = Card("History", "Double-click a line to put it back in the box.")
        self.hist = QListWidget()
        self.hist.setMinimumHeight(130)
        self.hist.itemDoubleClicked.connect(lambda it: self.text.setPlainText(it.text()))
        hist.body.addWidget(self.hist)
        lay.addWidget(hist)
        lay.addStretch(1)

        sc = QShortcut(QKeySequence("Ctrl+Return"), self.text)
        sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc.activated.connect(self.speak)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self._preview)
        self._save_pacing_timer = QTimer(self)
        self._save_pacing_timer.setSingleShot(True)
        self._save_pacing_timer.setInterval(350)
        self._save_pacing_timer.timeout.connect(lambda: self.ctx.cfg.save())
        self.refresh()

    def apply_theme(self, theme: str) -> None:
        self.sw_approx.theme = theme
        self.sw_strict.theme = theme
        self.sw_approx.update()
        self.sw_strict.update()

    # -- helpers ------------------------------------------------------------------------------
    def _update_pacing_labels(self) -> None:
        spd = max(0.40, min(1.60, float(self.ctx.cfg.synth.speed)))
        wpm = int(round(135 * spd))
        gap = int(round(float(self.ctx.cfg.synth.gap_ms)))
        self.speed_lbl.setText(f"Speed: {int(round(spd * 100))}% (~{wpm} WPM)")
        self.space_lbl.setText(f"Word space: {gap} ms")

    def _on_speed_slider(self, val: int) -> None:
        spd = round(val / 100.0, 2)
        self.ctx.cfg.synth.speed = spd
        self.ctx.cfg.synth.target_wpm = int(round(135 * spd))
        self._update_pacing_labels()
        self._save_pacing_timer.start()
        self.ctx.engine.emit("pacing", speed=spd, target_wpm=self.ctx.cfg.synth.target_wpm, gap_ms=self.ctx.cfg.synth.gap_ms)

    def _on_space_slider(self, val: int) -> None:
        self.ctx.cfg.synth.gap_ms = float(val)
        self._update_pacing_labels()
        self._save_pacing_timer.start()
        self.ctx.engine.emit("pacing", speed=self.ctx.cfg.synth.speed, target_wpm=self.ctx.cfg.synth.target_wpm, gap_ms=self.ctx.cfg.synth.gap_ms)

    def _mode_key(self) -> str:
        return str(self.mode.currentData() or "natural")

    def _voice_key(self) -> str:
        return str(self.voice.currentData() or "")

    def _mode_changed(self, _i: int) -> None:
        try:
            self.ctx.engine.set_mode(self._mode_key())
        except Exception:
            pass
        self._preview_timer.start()

    def _voice_changed(self, _i: int) -> None:
        self.ctx.engine.set_speaker(self._voice_key())
        self._preview_timer.start()

    def _approx_toggled(self, on: bool) -> None:
        self.ctx.cfg.planner.phonetic_fallback = bool(on)
        self._preview_timer.start()

    def _strict_toggled(self, on: bool) -> None:
        self.ctx.cfg.planner.mimic_strict = bool(on)
        self._preview_timer.start()

    def refresh(self) -> None:
        eng = self.ctx.engine
        mode = eng.cfg.planner.mode
        self.mode.blockSignals(True)
        i = self.mode.findData(mode)
        if i >= 0:
            self.mode.setCurrentIndex(i)
        self.mode.blockSignals(False)
        self.speed_slider.blockSignals(True)
        self.space_slider.blockSignals(True)
        self.speed_slider.setValue(int(round(float(eng.cfg.synth.speed) * 100)))
        self.space_slider.setValue(int(round(float(eng.cfg.synth.gap_ms))))
        self.speed_slider.blockSignals(False)
        self.space_slider.blockSignals(False)
        self._update_pacing_labels()
        self.sw_approx.blockSignals(True)
        self.sw_approx.setChecked(bool(eng.cfg.planner.phonetic_fallback))
        self.sw_approx.blockSignals(False)
        self.sw_strict.blockSignals(True)
        self.sw_strict.setChecked(bool(eng.cfg.planner.mimic_strict))
        self.sw_strict.blockSignals(False)
        names = [s.label for s in eng.store.speakers()]
        current = self._voice_key() or eng.cfg.planner.speaker
        self.voice.blockSignals(True)
        self.voice.clear()
        self.voice.addItem("Auto (last speaker)", "")
        for n in names:
            self.voice.addItem(n, n)
        j = self.voice.findData(current)
        self.voice.setCurrentIndex(j if j >= 0 else 0)
        self.voice.blockSignals(False)
        if eng.latest_clip_duration > 0:
            self.btn_echo.setText(f"Echo last clip ({eng.latest_clip_duration:.1f}s)")

    def showEvent(self, event) -> None:  # noqa: N802
        self.refresh()
        super().showEvent(event)

    # -- preview ------------------------------------------------------------------------------
    def _on_text(self) -> None:
        self._preview_timer.start()

    def _preview(self) -> None:
        text = self.text.toPlainText().strip()
        if not text:
            self.hint.setText("")
            return
        eng = self.ctx.engine
        try:
            with eng._say_lock:
                plan = eng.planner.plan(text, self._mode_key(), self._voice_key() or None)
        except Exception:
            return
        t = describe_preview(len(plan.words), plan.missing, plan.coverage)
        self.hint.setText("" if t is None else (f"{t.glyph} {t.title}" + (f"  ·  {t.detail}" if t.detail else "")))

    # -- actions ------------------------------------------------------------------------------
    def speak(self) -> None:
        text = self.text.toPlainText().strip()
        if not text:
            return
        self.ctx.bridge.say_async(text, self._mode_key(), self._voice_key() or None)

    def render_to_file(self) -> None:
        text = self.text.toPlainText().strip()
        if not text:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save audio", "mimic5.wav", "WAV audio (*.wav)")
        if not path:
            return
        res = self.ctx.engine.say(text, self._mode_key(), self._voice_key() or None, play=False)
        if not res.rendered.audio.size:
            QMessageBox.information(self, APP_NAME, "Nothing could be stitched: the clip bank has none of those words yet.")
            return
        write_wav(path, res.rendered.audio, res.rendered.rate)
        self.res_head.setText(f"Saved {Path(path).name}")

    def on_event(self, kind: str, d: dict) -> None:
        if kind == "said":
            t = describe_said(d)
            self.res_head.setText(f"{t.glyph}  {t.title}")
            miss = d.get("missing") or []
            approx = d.get("approximated") or []
            notes: list[str] = []
            if approx:
                notes.append("Approximate sounds: " + ", ".join(f"{x.get('requested')} ≈ {x.get('played')}" for x in approx[:8] if isinstance(x, dict)))
            if miss:
                notes.append("Skipped (not heard yet): " + ", ".join(str(m) for m in miss))
            self.res_missing.setText(" | ".join(notes))
            self.res_plan.setPlainText(str(d.get("plan", "")))
            said_text = str(d.get("text", ""))
            if said_text and not said_text.startswith("[Echo"):
                it = QListWidgetItem(said_text)
                self.hist.insertItem(0, it)
                while self.hist.count() > 60:
                    self.hist.takeItem(self.hist.count() - 1)
        elif kind == "latest_clip":
            secs = float(d.get("seconds", 0.0))
            if secs > 0:
                self.btn_echo.setText(f"Echo last clip ({secs:.1f}s)")
        elif kind in ("mode", "pacing"):
            self.refresh()
        elif kind == "learned":
            self.refresh()
            self._preview_timer.start()


# ======================================================================================= BANK


def _num_item(value: float | int, text: str | None = None) -> QTableWidgetItem:
    it = QTableWidgetItem()
    it.setData(Qt.ItemDataRole.DisplayRole, value)
    if text is not None:
        it.setText(text)
    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return it


class BankPage(Page):
    def __init__(self, ctx: Ctx):
        super().__init__(ctx)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)
        lay.addLayout(titled("Clip bank", "All captured clips persist permanently by default and appear here live as soon as they are transcribed."))
        self.summary = label("", "muted")
        lay.addWidget(self.summary)

        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)

        # --- clips ---------------------------------------------------------------------------
        clips = QWidget()
        cl = QVBoxLayout(clips)
        cl.setContentsMargins(0, 8, 0, 0)
        cl.setSpacing(10)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search words and phrases…")
        self.search.textChanged.connect(lambda _t: self._search_timer.start())
        cl.addWidget(self.search)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Text", "Voice", "Words", "Quality", "Uses", "Sec", "Pinned"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(320)
        hh = self.table.horizontalHeader()
        hh.setSectionsClickable(True)
        hh.sectionClicked.connect(self._on_header)
        self._sort: tuple[int | None, bool] = (None, True)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, 7):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        cl.addWidget(self.table, 1)
        b_pin = QPushButton("Pin / unpin")
        b_pin.clicked.connect(self.toggle_pin)
        b_del = QPushButton("Delete")
        b_del.setObjectName("danger")
        b_del.clicked.connect(self.delete_selected)
        b_exp = QPushButton("Export WAV…")
        b_exp.clicked.connect(self.export_selected)
        b_import = QPushButton("Import recording\u2026")
        b_import.setToolTip("Learn from an audio file of people talking (needs the speech model)")
        b_import.clicked.connect(self.import_recording)
        b_starter = QPushButton("Starter pack\u2026")
        b_starter.setToolTip("Record about 160 basic words yourself so an empty lobby can still say something")
        b_starter.clicked.connect(self.starter_dialog)
        b_repair = QPushButton("Repair missing audio")
        b_repair.setToolTip("Relink or recover missing audio segment files from backups without deleting metadata")
        b_repair.clicked.connect(self.repair_audio)
        b_clear = QPushButton("Clear bank…")
        b_clear.setObjectName("danger")
        b_clear.clicked.connect(self.clear_bank)
        cl.addLayout(row(b_pin, b_exp, b_import, b_starter, b_repair, 1, b_del, b_clear))
        self.tabs.addTab(clips, "Clips")

        # --- voices --------------------------------------------------------------------------
        voices = QWidget()
        vl = QVBoxLayout(voices)
        vl.setContentsMargins(0, 8, 0, 0)
        vl.setSpacing(10)
        self.vtable = QTableWidget(0, 4)
        self.vtable.setHorizontalHeaderLabels(["Voice", "Clips", "Pitch (Hz)", "Pinned"])
        self.vtable.verticalHeader().setVisible(False)
        self.vtable.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.vtable.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.vtable.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.vtable.setAlternatingRowColors(True)
        self.vtable.setMinimumHeight(260)
        vh = self.vtable.horizontalHeader()
        vh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, 4):
            vh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        vl.addWidget(self.vtable, 1)
        v_ren = QPushButton("Rename…")
        v_ren.clicked.connect(self.rename_voice)
        v_pin = QPushButton("Pin / unpin voice")
        v_pin.clicked.connect(self.pin_voice)
        v_use = QPushButton("Mimic this voice")
        v_use.setToolTip("Switch to Mimic mode with this person as the target")
        v_use.clicked.connect(self.use_voice)
        v_forget = QPushButton("Forget voice…")
        v_forget.setObjectName("danger")
        v_forget.clicked.connect(self.forget_voice)
        vl.addLayout(row(v_ren, v_pin, v_use, 1, v_forget))
        self.tabs.addTab(voices, "Voices")

        # --- capture sessions ----------------------------------------------------------------
        sessions = QWidget()
        sl = QVBoxLayout(sessions)
        sl.setContentsMargins(0, 8, 0, 0)
        sl.setSpacing(10)
        self.stable = QTableWidget(0, 4)
        self.stable.setHorizontalHeaderLabels(["Session ID", "Voice", "Clips", "Utterance preview"])
        self.stable.verticalHeader().setVisible(False)
        self.stable.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.stable.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.stable.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stable.setAlternatingRowColors(True)
        self.stable.setMinimumHeight(260)
        sh = self.stable.horizontalHeader()
        for c in range(3):
            sh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        sh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        sl.addWidget(self.stable, 1)
        s_del = QPushButton("Delete capture session…")
        s_del.setObjectName("danger")
        s_del.clicked.connect(self.delete_session)
        sl.addLayout(row(1, s_del))
        self.tabs.addTab(sessions, "Capture Sessions")

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(120)
        self._search_timer.timeout.connect(self.refresh)

        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(60)
        self._live_timer.timeout.connect(self.refresh)

        ctx.bridge.task_done.connect(self._task_done)
        self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802
        self.refresh()
        super().showEvent(event)

    def _on_header(self, col: int) -> None:
        """Click a column header to sort by it; click again to reverse."""
        prev, asc = self._sort
        self._sort = (col, not asc) if prev == col else (col, col == 0 or col == 1)
        self.refresh()

    def _task_done(self, name: str, out: dict) -> None:
        if name != "import":
            return
        if out.get("ok"):
            self.refresh()
            self.summary.setText(f"Imported: +{out.get('result', 0)} clips.  " + self.summary.text())
        else:
            QMessageBox.warning(self, APP_NAME, f"Could not import that file:\n{out.get('error')}")

    # -- data ---------------------------------------------------------------------------------
    def refresh(self) -> None:
        eng = self.ctx.engine
        store = eng.store
        sel_clips = set(self._selected_clip_ids())
        sel_voice = self._selected_voice()
        vscroll = self.table.verticalScrollBar().value()

        self.summary.setText(bank_summary(eng.stats()))
        names = {s.id: s.label for s in store.speakers()}
        rows = list(store.search(self.search.text(), 500))
        col, asc = self._sort
        if col is not None:
            keys = {
                0: lambda r: r.text.lower(),
                1: lambda r: names.get(r.speaker, ""),
                2: lambda r: r.n_words,
                3: lambda r: float(r.quality),
                4: lambda r: int(r.uses),
                5: lambda r: float(r.seconds),
                6: lambda r: bool(r.pinned),
            }
            rows.sort(key=keys[col], reverse=not asc)
        t = self.table
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            first = QTableWidgetItem(r.text)
            first.setData(Qt.ItemDataRole.UserRole, r.id)
            t.setItem(i, 0, first)
            t.setItem(i, 1, QTableWidgetItem(names.get(r.speaker, f"#{r.speaker}" if r.speaker else "starter pack")))
            t.setItem(i, 2, _num_item(r.n_words))
            t.setItem(i, 3, _num_item(round(float(r.quality), 2)))
            t.setItem(i, 4, _num_item(int(r.uses)))
            t.setItem(i, 5, _num_item(round(float(r.seconds), 2)))
            t.setItem(i, 6, QTableWidgetItem("●" if r.pinned else ""))
            if r.id in sel_clips:
                t.selectRow(i)
        t.verticalScrollBar().setValue(vscroll)

        counts = store.clip_counts_by_speaker()
        speakers = store.speakers()
        v = self.vtable
        v.setRowCount(len(speakers))
        for i, s in enumerate(speakers):
            first = QTableWidgetItem(s.label)
            first.setData(Qt.ItemDataRole.UserRole, s.id)
            v.setItem(i, 0, first)
            v.setItem(i, 1, _num_item(counts.get(s.id, 0)))
            v.setItem(i, 2, _num_item(int(round(s.f0)) if s.f0 else 0))
            v.setItem(i, 3, QTableWidgetItem("●" if s.pinned else ""))
            if sel_voice is not None and s.id == sel_voice:
                v.selectRow(i)

        sess_list = store.sessions(120)
        st_tbl = self.stable
        st_tbl.setRowCount(len(sess_list))
        for i, sess in enumerate(sess_list):
            it_id = _num_item(int(sess["utt_id"]))
            it_id.setData(Qt.ItemDataRole.UserRole, int(sess["utt_id"]))
            st_tbl.setItem(i, 0, it_id)
            st_tbl.setItem(i, 1, QTableWidgetItem(str(sess["speaker_label"])))
            st_tbl.setItem(i, 2, _num_item(int(sess["clips"])))
            st_tbl.setItem(i, 3, QTableWidgetItem(str(sess["text"])))

    def on_event(self, kind: str, d: dict) -> None:
        if kind == "learned" and d.get("added"):
            self._live_timer.start()
        elif kind in ("speaker", "said"):
            self._live_timer.start()

    # -- clip actions -------------------------------------------------------------------------
    def _selected_clip_ids(self) -> list[int]:
        out: list[int] = []
        if self.table.selectionModel() is None:
            return out
        for idx in self.table.selectionModel().selectedRows():
            it = self.table.item(idx.row(), 0)
            if it is not None:
                out.append(int(it.data(Qt.ItemDataRole.UserRole)))
        return out

    def toggle_pin(self) -> None:
        store = self.ctx.engine.store
        for cid in self._selected_clip_ids():
            row_ = store.rows.get(cid)
            if row_ is not None:
                store.pin_clip(cid, not row_.pinned)
        self.refresh()

    def delete_selected(self) -> None:
        ids = self._selected_clip_ids()
        if not ids:
            return
        if QMessageBox.question(self, APP_NAME, f"Delete {len(ids)} clip(s)?") != QMessageBox.StandardButton.Yes:
            return
        self.ctx.engine.store.delete_clips(ids)
        self.refresh()

    def repair_audio(self) -> None:
        res = self.ctx.engine.store.repair_missing_audio()
        self.refresh()
        QMessageBox.information(
            self,
            APP_NAME,
            f"Recovered {res.get('recovered', 0)} clip(s); {res.get('unavailable', 0)} still missing audio segment(s).",
        )

    def delete_session(self) -> None:
        if self.stable.selectionModel() is None:
            return
        rows = self.stable.selectionModel().selectedRows()
        if not rows:
            return
        it = self.stable.item(rows[0].row(), 0)
        if it is None:
            return
        utt_id = int(it.data(Qt.ItemDataRole.UserRole))
        if QMessageBox.question(self, APP_NAME, f"Delete all unpinned clips from capture session #{utt_id}?") != QMessageBox.StandardButton.Yes:
            return
        self.ctx.engine.store.delete_session(utt_id, keep_pinned=True)
        self.refresh()

    def export_selected(self) -> None:
        ids = self._selected_clip_ids()
        if not ids:
            return
        store = self.ctx.engine.store
        if len(ids) == 1:
            r = store.rows.get(ids[0])
            if r is None:
                return
            path, _ = QFileDialog.getSaveFileName(self, "Export clip", f"{r.text.replace(' ', '_')[:40] or 'clip'}.wav", "WAV audio (*.wav)")
            if path:
                store.export_wav(r, path)
            return
        folder = QFileDialog.getExistingDirectory(self, "Export clips to folder")
        if not folder:
            return
        for cid in ids:
            r = store.rows.get(cid)
            if r is not None:
                store.export_wav(r, Path(folder) / f"{cid:06d}-{r.text.replace(' ', '_')[:32]}.wav")

    def import_recording(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import a recording", "", "Audio (*.wav *.mp3 *.ogg *.flac *.m4a *.opus);;All files (*)")
        if not path:
            return
        eng = self.ctx.engine
        self.ctx.bridge.run_task("import", lambda: ingest_audio(eng, path))

    def starter_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Starter pack")
        dlg.resize(560, 420)
        v = QVBoxLayout(dlg)
        v.setSpacing(10)
        v.addWidget(label("Starter pack for empty lobbies", "h2"))
        v.addWidget(label("Read the words below out loud, in your own voice, with a short pause between each word, and record it. "
                          "Mimic-5 finds each word by sound (no speech model needed) and keeps them as fallbacks: real lobby clips always win.", "", True))
        box = QPlainTextEdit(" ".join(STARTER_WORDS))
        box.setReadOnly(True)
        v.addWidget(box, 1)
        b = QPushButton("Choose my recording\u2026")
        b.setObjectName("primary")
        close = QPushButton("Close")
        close.clicked.connect(dlg.accept)

        def pick() -> None:
            path, _ = QFileDialog.getOpenFileName(dlg, "Your recording", "", "Audio (*.wav *.mp3 *.ogg *.flac *.m4a *.opus);;All files (*)")
            if path:
                eng = self.ctx.engine
                self.ctx.bridge.run_task("import", lambda: ingest_audio(eng, path, starter=True))
                dlg.accept()

        b.clicked.connect(pick)
        v.addLayout(row(1, close, b))
        dlg.exec()

    def clear_bank(self) -> None:
        if QMessageBox.question(self, APP_NAME, "Delete every clip that is not pinned?") != QMessageBox.StandardButton.Yes:
            return
        self.ctx.engine.store.clear(keep_pinned=True)
        self.refresh()

    # -- voice actions ------------------------------------------------------------------------
    def _selected_voice(self) -> int | None:
        if self.vtable.selectionModel() is None:
            return None
        rows = self.vtable.selectionModel().selectedRows()
        if not rows:
            return None
        it = self.vtable.item(rows[0].row(), 0)
        return int(it.data(Qt.ItemDataRole.UserRole)) if it is not None else None

    def rename_voice(self) -> None:
        sid = self._selected_voice()
        if sid is None:
            return
        book = self.ctx.engine.store.book.get(sid)
        text, ok = QInputDialog.getText(self, "Rename voice", "Name:", text=book.label if book else "")
        if ok and text.strip():
            self.ctx.engine.store.rename_speaker(sid, text.strip())
            self.refresh()

    def pin_voice(self) -> None:
        sid = self._selected_voice()
        book = self.ctx.engine.store.book.get(sid) if sid is not None else None
        if book is not None:
            self.ctx.engine.store.pin_speaker(book.id, not book.pinned)
            self.refresh()

    def use_voice(self) -> None:
        sid = self._selected_voice()
        book = self.ctx.engine.store.book.get(sid) if sid is not None else None
        if book is not None:
            self.ctx.engine.set_speaker(book.label)
            self.ctx.engine.set_mode("mimic")

    def forget_voice(self) -> None:
        sid = self._selected_voice()
        if sid is None:
            return
        if QMessageBox.question(self, APP_NAME, "Delete this voice and every clip of it?") != QMessageBox.StandardButton.Yes:
            return
        self.ctx.engine.store.forget_speaker(sid)
        self.refresh()


# ======================================================================================= SETUP


class SetupPage(Page):
    def __init__(self, ctx: Ctx):
        super().__init__(ctx)
        cfg = ctx.cfg
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)
        lay.addLayout(titled("Setup", "Audio routing, speech models, storage retention policy, and preferences."))

        # --- virtual microphone & routing ----------------------------------------------------
        mic = Card("Virtual microphone & routing", "Pick 'Mimic-5 Microphone' in Discord / your game. Control virtual mic creation and headphone monitoring separately.")
        self.mic_hint = label("", "", True)
        mic.body.addWidget(self.mic_hint)
        self.sw_virt = Switch(cfg.audio.create_virtual_devices, ctx.theme)
        self.sw_mon = Switch(cfg.audio.monitor_self, ctx.theme)
        mic.body.addLayout(row(
            self.sw_virt, label("Create virtual microphone (mimic5_source)"),
            self.sw_mon, label("Headphone self-monitoring (hear what you broadcast)"),
            1,
        ))
        self.checks = label("", "hint", True)
        self.checks.setTextFormat(Qt.TextFormat.RichText)
        mic.body.addWidget(self.checks)
        b = QPushButton("Run audio check")
        b.clicked.connect(self.run_checks)
        mic.body.addLayout(row(b, 1))
        lay.addWidget(mic)

        # --- models --------------------------------------------------------------------------
        mod = Card("Speech models", "Mimic-5 needs a speech recogniser to know which word is where. It runs on your CPU, offline.")
        self.model_rows: dict[str, tuple[QLabel, QPushButton]] = {}
        for key, spec in MODEL_REGISTRY.items():
            lab = label(spec["what"], "", True)
            btn = QPushButton("Download")
            btn.clicked.connect(lambda _c=False, k=key: self.download(k))
            self.model_rows[key] = (lab, btn)
            mod.body.addLayout(row(lab, 1, btn))
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        mod.body.addWidget(self.progress)
        self.model_msg = label("", "hint", True)
        mod.body.addWidget(self.model_msg)
        lay.addWidget(mod)

        # --- storage & retention -------------------------------------------------------------
        sto = Card("Storage & Retention Policy", "Permanent mode (default) never deletes recordings automatically. Managed mode is optional and previews any cleanup first.")
        self.policy = QComboBox()
        self.policy.addItem("Permanent (never auto-delete)", "permanent")
        self.policy.addItem("Managed storage (optional limits)", "managed")
        self.policy.setCurrentIndex(max(0, self.policy.findData(cfg.storage.policy)))
        self.cap = QSpinBox()
        self.cap.setRange(0, 500000)
        self.cap.setSpecialValueText("Unlimited")
        self.cap.setSingleStep(20)
        self.cap.setSuffix(" MB")
        self.cap.setValue(cfg.storage.cap_mb)
        self.slots = QSpinBox()
        self.slots.setRange(0, 500)
        self.slots.setSpecialValueText("Unlimited")
        self.slots.setSuffix(" variants/word")
        self.slots.setValue(cfg.storage.slots_per_text)
        self.fmt = QComboBox()
        for k in FORMATS:
            self.fmt.addItem(k, k)
        self.fmt.setCurrentIndex(max(0, self.fmt.findData(cfg.storage.format)))
        self.retention = QSpinBox()
        self.retention.setRange(0, 365)
        self.retention.setSuffix(" days (0 = keep)")
        self.retention.setValue(cfg.storage.retention_days)
        sto.body.addLayout(row(label("Policy", "muted"), self.policy, label("Disk cap", "muted"), self.cap, label("Variants", "muted"), self.slots, 1))
        sto.body.addLayout(row(label("Format", "muted"), self.fmt, label("Keep", "muted"), self.retention, 1))
        sto.body.addWidget(label(
            "Permanent mode keeps every recorded word variant indefinitely and pauses capture if free disk drops below 64 MB. "
            "Managed mode only prunes unpinned clips if you explicitly configure limits above.",
            "hint",
            True,
        ))
        b2 = QPushButton("Open data folder")
        b2.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(cfg.profile_dir()))))
        backup_btn = QPushButton("Back up saved voices now")
        backup_btn.clicked.connect(lambda: self.ctx.bridge.run_task(
            "bank_backup", lambda: str(self.ctx.engine.store.backup(keep=self.ctx.cfg.storage.backup_keep))))
        restore_btn = QPushButton("Restore from backup…")
        restore_btn.clicked.connect(self.restore_backup_dialog)
        preview_btn = QPushButton("Preview proposed deletions")
        preview_btn.clicked.connect(self.preview_deletions)
        sto.body.addLayout(row(b2, backup_btn, restore_btn, preview_btn, 1))
        self.backup_status = label("Automatic backup: hourly (3 snapshots kept outside active bank).", "hint", True)
        sto.body.addWidget(self.backup_status)
        lay.addWidget(sto)

        # --- missing words & voice pacing ----------------------------------------------------
        fallback = Card("Speech pacing, word spacing & missing words", "Control WPM / speed, spacing between stitched words, and closest-sound fallback.")
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(45, 150)
        self.speed_spin.setSuffix(" % speed")
        self.speed_spin.setValue(int(round(float(cfg.synth.speed) * 100)))
        self.wpm_spin = QSpinBox()
        self.wpm_spin.setRange(0, 240)
        self.wpm_spin.setSpecialValueText("Off")
        self.wpm_spin.setSuffix(" WPM")
        self.wpm_spin.setValue(int(cfg.synth.target_wpm))
        self.space_spin = QSpinBox()
        self.space_spin.setRange(0, 400)
        self.space_spin.setSingleStep(5)
        self.space_spin.setSuffix(" ms space")
        self.space_spin.setValue(int(round(float(cfg.synth.gap_ms))))
        fallback.body.addLayout(row(
            label("Playback speed", "muted"), self.speed_spin,
            label("Target WPM", "muted"), self.wpm_spin,
            label("Space between words", "muted"), self.space_spin,
            1,
        ))
        self.sw_phonetic = Switch(cfg.planner.phonetic_fallback, ctx.theme)
        fallback.body.addLayout(row(self.sw_phonetic, label("Approximate missing words (subword slice -> syllable -> phoneme -> closest recorded sound)", "", True), 1))
        fallback.body.addWidget(label(
            "Pitch-preserving WSOLA time-stretching slows down fast-talking clips without lowering voice pitch, "
            "and 'Space between words' inserts a clean pause between stitched words so they never blur together.",
            "hint",
            True,
        ))
        lay.addWidget(fallback)

        # --- pill & app ----------------------------------------------------------------------
        app = Card("Quick-type pill and app")
        self.hotkey = QLineEdit(cfg.ui.pill_hotkey)
        self.hotkey.setPlaceholderText("ctrl+alt+space")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(40, 100)
        self.opacity.setValue(int(round(cfg.ui.pill_opacity * 100)))
        self.theme = QComboBox()
        self.theme.addItem("Dark", "dark")
        self.theme.addItem("Light", "light")
        self.theme.setCurrentIndex(max(0, self.theme.findData(cfg.ui.theme)))
        app.body.addLayout(row(label("Hotkey", "muted"), self.hotkey, label("Theme", "muted"), self.theme))
        app.body.addLayout(row(label("Pill opacity", "muted"), self.opacity))
        self.sw_tray = Switch(cfg.ui.tray, ctx.theme)
        self.sw_min = Switch(cfg.ui.start_minimized, ctx.theme)
        app.body.addLayout(row(self.sw_tray, label("Show a tray icon (closing the window keeps Mimic-5 running)"), 1))
        app.body.addLayout(row(self.sw_min, label("Start hidden in the tray"), 1))
        app.body.addWidget(label("The global hotkey works on Windows and X11. On Wayland (GNOME, KDE, COSMIC) bind shortcuts to `mimic5 quick` (pill) and `mimic5 echo` (instant replay) in your system settings.", "hint", True))
        lay.addWidget(app)

        self.save_msg = label("", "ok")
        save = QPushButton("Save settings")
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        lay.addLayout(row(save, self.save_msg, 1))
        lay.addStretch(1)

        ctx.bridge.task_done.connect(self._task_done)
        self.refresh()

    def apply_theme(self, theme: str) -> None:
        for sw in (self.sw_virt, self.sw_mon, self.sw_phonetic, self.sw_tray, self.sw_min):
            sw.theme = theme
            sw.update()

    # -- refresh ------------------------------------------------------------------------------
    def showEvent(self, event) -> None:  # noqa: N802
        self.refresh()
        super().showEvent(event)

    def refresh(self) -> None:
        eng = self.ctx.engine
        hint = eng.backend.virtual_mic_hint() or "Audio backend: " + eng.backend.name
        notes = " ".join(eng.notes)
        self.mic_hint.setText(hint + (f"  {notes}" if notes else ""))
        self.speed_spin.setValue(int(round(float(self.ctx.cfg.synth.speed) * 100)))
        self.wpm_spin.setValue(int(self.ctx.cfg.synth.target_wpm))
        self.space_spin.setValue(int(round(float(self.ctx.cfg.synth.gap_ms))))
        have = {p.name for root in model_roots() for p in root.glob("*") if p.is_dir() and any(p.iterdir())}
        for key, (_lab, btn) in self.model_rows.items():
            installed = MODEL_REGISTRY[key]["folder"] in have
            btn.setText("Installed ✓" if installed else "Download")
            btn.setEnabled(not installed)
        names = ", ".join(find_models()) or "none yet"
        self.model_msg.setText(f"Installed speech models: {names}.  Active: {self.ctx.cfg.asr.model}" + (" (external model loaded)" if Path(str(self.ctx.cfg.asr.model)).is_absolute() else ""))

    # -- actions ------------------------------------------------------------------------------
    def run_checks(self) -> None:
        self.checks.setText("Checking …")
        self.ctx.bridge.run_task("checks", lambda: [(c.ok, c.name, c.detail) for c in self.ctx.engine.backend.checks()])

    def preview_deletions(self) -> None:
        prev = self.ctx.engine.store.preview_cleanup(
            cap_mb=int(self.cap.value()),
            retention_days=int(self.retention.value()),
            slots_per_text=int(self.slots.value()),
        )
        if prev["count"] == 0:
            self.backup_status.setText("Deletion preview: 0 clips would be deleted under these settings.")
        else:
            sample = ", ".join(f"'{it['text']}' ({it['reason']})" for it in prev["items"][:5])
            self.backup_status.setText(
                f"Deletion preview: {prev['count']} unpinned clip(s) ({prev['mb']} MB) would be deleted — e.g. {sample}"
            )

    def restore_backup_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Restore voice bank backup", "", "Mimic-5 backup (*.tar.gz)")
        if not path:
            return
        info = self.ctx.engine.store.verify_backup(path)
        if not info.get("ok"):
            QMessageBox.warning(self, APP_NAME, f"Backup verification failed:\n{info.get('error')}")
            return
        if QMessageBox.question(
            self,
            APP_NAME,
            f"Restore backup with {info.get('clips', 0)} clips and {info.get('speakers', 0)} speakers?\n"
            "(A safety snapshot of your current bank will be created first.)",
        ) != QMessageBox.StandardButton.Yes:
            return
        res = self.ctx.engine.store.restore_backup(path)
        self.backup_status.setText(f"Restored {res.get('restored_clips', 0)} clips from {Path(path).name}.")

    def download(self, key: str) -> None:
        self.progress.show()
        self.model_msg.setText(f"Downloading {MODEL_REGISTRY[key]['what']} … this can take a minute.")
        for _lab, btn in self.model_rows.values():
            btn.setEnabled(False)
        self.ctx.bridge.run_task(f"model:{key}", lambda: str(fetch_model(key)))

    def _task_done(self, name: str, out: dict) -> None:
        if name == "bank_backup":
            self.backup_status.setText(
                f"Voice bank backup saved: {out['result']}" if out.get("ok")
                else f"Backup failed: {out.get('error')}")
        elif name == "checks":
            if not out.get("ok"):
                self.checks.setText(f"Could not run the check: {out.get('error')}")
                return
            lines = []
            for ok, n, detail in out["result"]:
                mark = "✓" if ok else "✗"
                lines.append(f"{mark}&nbsp;<b>{n}</b>&nbsp;&nbsp;{detail}")
            self.checks.setText("<br>".join(lines) or "Nothing to check on this backend.")
        elif name.startswith("model:"):
            self.progress.hide()
            if out.get("ok"):
                if name == "model:en":
                    self.ctx.cfg.asr.model = "default-en"
                    try:
                        self.ctx.engine.reload_asr()
                    except Exception as exc:
                        self.model_msg.setText(f"Downloaded, but could not load: {exc}")
                self.refresh()
                self.ctx.engine.emit("status", models=True)
            else:
                self.refresh()
                self.model_msg.setText(f"Download failed: {out.get('error')}  (check your internet connection, or see `mimic5 models --help`)")

    def save(self) -> None:
        cfg = self.ctx.cfg
        msg = ""
        try:
            hk = self.hotkey.text().strip()
            if hk:
                to_pynput_hotkey(hk)
            cfg.ui.pill_hotkey = hk
        except ValueError as exc:
            self.save_msg.setObjectName("danger")
            self.save_msg.setText(str(exc))
            self.save_msg.style().unpolish(self.save_msg)
            self.save_msg.style().polish(self.save_msg)
            return

        new_policy = str(self.policy.currentData() or "permanent")
        if (
            new_policy == "managed"
            and cfg.storage.policy != "managed"
            and os.environ.get("QT_QPA_PLATFORM") != "offscreen"
        ):
            prev = self.ctx.engine.store.preview_cleanup(
                cap_mb=int(self.cap.value()),
                retention_days=int(self.retention.value()),
                slots_per_text=int(self.slots.value()),
            )
            ans = QMessageBox.question(
                self,
                APP_NAME,
                f"Enable Managed Storage Mode?\n\n"
                f"Proposed immediate cleanup: {prev['count']} unpinned clip(s) ({prev['mb']} MB).\n"
                f"Permanent mode is recommended to preserve all recordings.",
            )
            if ans != QMessageBox.StandardButton.Yes:
                self.policy.setCurrentIndex(max(0, self.policy.findData("permanent")))
                return

        cfg.audio.create_virtual_devices = self.sw_virt.isChecked()
        cfg.audio.monitor_self = self.sw_mon.isChecked()
        cfg.synth.speed = round(self.speed_spin.value() / 100.0, 2)
        cfg.synth.target_wpm = int(self.wpm_spin.value())
        cfg.synth.gap_ms = float(self.space_spin.value())
        cfg.planner.phonetic_fallback = self.sw_phonetic.isChecked()
        cfg.storage.policy = new_policy
        cfg.storage.cap_mb = int(self.cap.value())
        cfg.storage.slots_per_text = int(self.slots.value())
        cfg.storage.format = str(self.fmt.currentData())
        cfg.storage.retention_days = int(self.retention.value())
        cfg.ui.pill_opacity = self.opacity.value() / 100.0
        cfg.ui.theme = str(self.theme.currentData())
        cfg.ui.tray = self.sw_tray.isChecked()
        cfg.ui.start_minimized = self.sw_min.isChecked()
        try:
            path = cfg.save()
            msg = f"Saved ✓  ({path.name})"
        except OSError as exc:
            msg = f"Could not save: {exc}"
        self.save_msg.setObjectName("ok")
        self.save_msg.style().unpolish(self.save_msg)
        self.save_msg.style().polish(self.save_msg)
        self.save_msg.setText(msg)
        self.ctx.engine.emit("pacing", speed=cfg.synth.speed, target_wpm=cfg.synth.target_wpm, gap_ms=cfg.synth.gap_ms)
        self.ctx.apply_settings()


# ======================================================================================= ABOUT


class AboutPage(Page):
    def __init__(self, ctx: Ctx):
        super().__init__(ctx)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)
        head = QHBoxLayout()
        head.setSpacing(20)
        logo = QLabel()
        pm = QPixmap(str(ASSETS / "icon.png"))
        if not pm.isNull():
            logo.setPixmap(pm.scaled(QSize(112, 112), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        head.addWidget(logo)
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addStretch(1)
        col.addWidget(label(APP_NAME, "big"))
        col.addWidget(label(f"Version {__version__}  ·  {sys.platform}", "muted"))
        col.addWidget(label("Your sentences, rebuilt from everyone else's words.", "h2"))
        col.addStretch(1)
        head.addLayout(col, 1)
        lay.addLayout(head)

        how = Card("How it works")
        for line in (
            "<b>Listen & Instant Echo.</b> It hears what comes out of your speakers, immediately saves a trimmed <code>latest_clip.wav</code> (ready for instant <b>Echo last clip</b>), and indexes every word with a speech recogniser.",
            "<b>Chain-lock & Multi-Tier Fallback.</b> Words that bleed into each other stay glued together; missing words can be reconstructed from subword slices, syllables, or closest recorded sounds.",
            "<b>Smart Pacing & Word Spacing.</b> Pitch-preserving WSOLA time-stretching slows down fast-talking clips to your chosen Speed / WPM without changing voice pitch, while the Word Space slider adds clean breathing room between stitched words.",
            "<b>Speak Safely.</b> The result goes out of a virtual microphone while listening is muted for the full playback + loopback drain window so it never learns from itself.",
        ):
            lb = label(line, "", True)
            lb.setTextFormat(Qt.TextFormat.RichText)
            how.body.addWidget(lb)
        lay.addWidget(how)

        eth = Card("Please use it kindly")
        lb = label("Mimic-5 stores short clips of other people's voices on your disk. Only record people who know about it and are fine with it, "
                   "check the rules of the game or service you use it in, and never use it to deceive or harass anyone. "
                   "It is a toy for friends, streams and pranks everyone is in on.", "", True)
        eth.body.addWidget(lb)
        lay.addWidget(eth)

        b = QPushButton("Open project page")
        b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(REPO_URL)))
        b2 = QPushButton("Report an issue")
        b2.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(REPO_URL + "/issues")))
        lay.addLayout(row(b, b2, 1))
        hk = label(f"Quick-type hotkey: {pretty_hotkey(ctx.cfg.ui.pill_hotkey)}  ·  Echo shortcut: Ctrl+E  ·  Wayland: bind `mimic5 quick` & `mimic5 echo`", "hint")
        lay.addWidget(hk)
        lay.addStretch(1)


PAGES: list[tuple[str, str, type[Page]]] = [
    ("home", "Home", HomePage),
    ("say", "Say", SayPage),
    ("bank", "Bank", BankPage),
    ("setup", "Setup", SetupPage),
    ("about", "About", AboutPage),
]
