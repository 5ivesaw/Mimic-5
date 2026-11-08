"""The quick-type pill: a small, round, always-on-top text box that speaks what you type.

* Enter speaks, Ctrl+E (or the Echo button) immediately replays the last heard clip, Esc clears then hides,
  Up/Down browse what you said before, Tab cycles the voice mode.
* The pin keeps it on screen after you send, and clicking another app NEVER hides the pill.
* Includes live **Speed / WPM** and **Word Space (ms)** sliders directly on the pill so you can dial in
  speech speed and spacing between stitched words on the fly.
* Drag it anywhere; it remembers where you left it.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from mimic5.config import Config
from mimic5.gui.bridge import EngineBridge
from mimic5.gui.logic import (
    MODE_HELP,
    MODE_INFO,
    MODE_LABEL,
    History,
    Toast,
    db_to_frac,
    describe_preview,
    describe_said,
    elide,
    next_mode,
)
from mimic5.gui.theme import palette
from mimic5.gui.widgets import IconButton, Orb

PILL_W = 600
PILL_H = 56


class PillEdit(QLineEdit):
    """Line edit that reports the keys the pill cares about instead of using them itself."""

    up = Signal()
    down = Signal()
    tab = Signal()
    escape = Signal()

    def event(self, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.KeyPress and e.key() == Qt.Key.Key_Tab:  # Tab normally moves focus; we want it
            self.tab.emit()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:  # noqa: N802
        key = e.key()
        if key == Qt.Key.Key_Up:
            self.up.emit()
        elif key == Qt.Key.Key_Down:
            self.down.emit()
        elif key == Qt.Key.Key_Escape:
            self.escape.emit()
        else:
            super().keyPressEvent(e)


class Pill(QWidget):
    hidden = Signal()

    def __init__(self, bridge: EngineBridge, cfg: Config, theme: str = "dark", parent: QWidget | None = None):
        super().__init__(None)  # Independent top-level window so minimizing/unfocusing MainWindow never hides it
        self.bridge = bridge
        self.cfg = cfg
        self.theme = theme
        self.history = History()
        self._drag: QPoint | None = None
        self._awaiting = False
        self._moved = False
        self._speaking = False
        self._listening = False
        self._learning = True

        self.setWindowTitle("Mimic-5 quick type")
        self.setObjectName("pill")
        # IMPORTANT: Do NOT use Qt.WindowType.Tool — Linux/Wayland/X11 window managers auto-hide Qt.Tool
        # windows whenever focus switches to another application (Discord, browser, game)!
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 10, 18, 20)
        root.setSpacing(6)
        root.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)

        # --- the pill itself -------------------------------------------------------------
        self.body = QFrame()
        self.body.setObjectName("pillBody")
        self.body.setFixedSize(PILL_W, PILL_H)
        shadow = QGraphicsDropShadowEffect(self.body)
        shadow.setBlurRadius(34)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(0, 0, 0, 180))
        self.body.setGraphicsEffect(shadow)
        row = QHBoxLayout(self.body)
        row.setContentsMargins(8, 0, 10, 0)
        row.setSpacing(8)

        self.orb = Orb(40)
        row.addWidget(self.orb)

        self.edit = PillEdit()
        self.edit.setObjectName("pillEdit")
        self.edit.setPlaceholderText("type to speak… (or Ctrl+E to echo last clip)")
        self.edit.setMaxLength(max(1, cfg.control.max_chars))
        self.edit.setClearButtonEnabled(False)
        row.addWidget(self.edit, 1)

        self.mode_btn = QPushButton()
        self.mode_btn.setObjectName("pillMode")
        self.mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mode_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mode_btn.setToolTip("Voice mode (Tab cycles)")
        self.menu = QMenu(self)
        self._group = QActionGroup(self.menu)
        self._group.setExclusive(True)
        self._actions: dict[str, QAction] = {}
        for key, label, _help in MODE_INFO:
            act = QAction(f"{label}  —  {MODE_HELP[key]}", self.menu)
            act.setCheckable(True)
            act.triggered.connect(lambda _checked=False, k=key: self._pick_mode(k))
            self._group.addAction(act)
            self.menu.addAction(act)
            self._actions[key] = act
        self.mode_btn.setMenu(self.menu)
        row.addWidget(self.mode_btn)

        self.echo_btn = IconButton("echo", "Echo last heard voice clip immediately without waiting for transcription (Ctrl+E)", 34, theme)
        row.addWidget(self.echo_btn)

        self.pin_btn = IconButton("pin", "Pin: keep this open after sending and on top of other apps", 34, theme)
        self.pin_btn.setChecked(bool(cfg.ui.pill_pinned))
        row.addWidget(self.pin_btn)
        self.send_btn = IconButton("send", "Speak (Enter)", 38, theme)
        row.addWidget(self.send_btn)
        root.addWidget(self.body, 0, Qt.AlignmentFlag.AlignHCenter)

        # --- pacing bar (Speed / WPM + Word Space sliders) -------------------------------
        self.pacing_box = QFrame()
        self.pacing_box.setObjectName("toastBox")
        self.pacing_box.setFixedWidth(PILL_W - 24)
        pl = QHBoxLayout(self.pacing_box)
        pl.setContentsMargins(14, 6, 14, 6)
        pl.setSpacing(10)

        self.speed_lbl = QLabel()
        self.speed_lbl.setObjectName("toastSub")
        self.speed_lbl.setMinimumWidth(118)
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(45, 150)
        self.speed_slider.setToolTip("Speech speed & WPM (pitch-preserving WSOLA time-stretch: slows fast clips without dropping pitch)")
        self.speed_slider.setValue(int(round(float(cfg.synth.speed) * 100)))

        self.space_lbl = QLabel()
        self.space_lbl.setObjectName("toastSub")
        self.space_lbl.setMinimumWidth(92)
        self.space_slider = QSlider(Qt.Orientation.Horizontal)
        self.space_slider.setRange(0, 350)
        self.space_slider.setSingleStep(5)
        self.space_slider.setToolTip("Extra space (pause in ms) inserted between stitched words")
        self.space_slider.setValue(int(round(float(cfg.synth.gap_ms))))

        pl.addWidget(self.speed_lbl)
        pl.addWidget(self.speed_slider, 1)
        pl.addWidget(self.space_lbl)
        pl.addWidget(self.space_slider, 1)
        root.addWidget(self.pacing_box, 0, Qt.AlignmentFlag.AlignHCenter)
        self._update_pacing_labels()

        # --- toast under the pill --------------------------------------------------------
        self.toast_box = QFrame()
        self.toast_box.setObjectName("toastBox")
        tl = QVBoxLayout(self.toast_box)
        tl.setContentsMargins(16, 8, 16, 8)
        tl.setSpacing(1)
        self.toast_main = QLabel()
        self.toast_main.setObjectName("toast")
        self.toast_sub = QLabel()
        self.toast_sub.setObjectName("toastSub")
        tl.addWidget(self.toast_main)
        tl.addWidget(self.toast_sub)
        self.toast_box.setMaximumWidth(PILL_W - 24)
        self.toast_box.hide()
        root.addWidget(self.toast_box, 0, Qt.AlignmentFlag.AlignHCenter)

        # --- timers & wiring -------------------------------------------------------------
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._clear_toast)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._hide_after_send)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self._preview)
        self._save_pacing_timer = QTimer(self)
        self._save_pacing_timer.setSingleShot(True)
        self._save_pacing_timer.setInterval(350)
        self._save_pacing_timer.timeout.connect(self._save_cfg)
        self._keep_top_timer = QTimer(self)
        self._keep_top_timer.setInterval(1200)
        self._keep_top_timer.timeout.connect(self._keep_pinned_on_top)

        self.edit.returnPressed.connect(self.submit)
        self.edit.textEdited.connect(self._on_edited)
        self.edit.up.connect(self._history_older)
        self.edit.down.connect(self._history_newer)
        self.edit.tab.connect(self._cycle_mode)
        self.edit.escape.connect(self._escape)
        self.echo_btn.clicked.connect(self.echo_last)
        self.send_btn.clicked.connect(self.submit)
        self.pin_btn.toggled.connect(self._on_pin)
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        self.space_slider.valueChanged.connect(self._on_space_changed)
        QShortcut(QKeySequence("Ctrl+M"), self, activated=self._cycle_mode)
        QShortcut(QKeySequence("Ctrl+E"), self, activated=self.echo_last)

        self.bridge.event.connect(self.on_event)
        self.set_mode_label(cfg.planner.mode)
        self._sync_orb()
        self.apply_theme(theme)

    # ------------------------------------------------------------------ pacing controls
    def _update_pacing_labels(self) -> None:
        spd = max(0.40, min(1.60, float(self.cfg.synth.speed)))
        wpm = int(round(135 * spd))
        gap = int(round(float(self.cfg.synth.gap_ms)))
        self.speed_lbl.setText(f"Speed: {int(round(spd * 100))}% (~{wpm} WPM)")
        self.space_lbl.setText(f"Space: {gap} ms")

    def _on_speed_changed(self, val: int) -> None:
        spd = round(val / 100.0, 2)
        self.cfg.synth.speed = spd
        self.cfg.synth.target_wpm = int(round(135 * spd))
        self._update_pacing_labels()
        self._save_pacing_timer.start()
        self.bridge.engine.emit("pacing", speed=spd, target_wpm=self.cfg.synth.target_wpm, gap_ms=self.cfg.synth.gap_ms)

    def _on_space_changed(self, val: int) -> None:
        self.cfg.synth.gap_ms = float(val)
        self._update_pacing_labels()
        self._save_pacing_timer.start()
        self.bridge.engine.emit("pacing", speed=self.cfg.synth.speed, target_wpm=self.cfg.synth.target_wpm, gap_ms=self.cfg.synth.gap_ms)

    def sync_pacing_sliders(self) -> None:
        self.speed_slider.blockSignals(True)
        self.space_slider.blockSignals(True)
        self.speed_slider.setValue(int(round(float(self.cfg.synth.speed) * 100)))
        self.space_slider.setValue(int(round(float(self.cfg.synth.gap_ms))))
        self.speed_slider.blockSignals(False)
        self.space_slider.blockSignals(False)
        self._update_pacing_labels()

    # ------------------------------------------------------------------ theme
    def apply_theme(self, theme: str) -> None:
        self.theme = theme
        self.echo_btn.theme = theme
        self.pin_btn.theme = theme
        self.send_btn.theme = theme
        self.echo_btn.update()
        self.pin_btn.update()
        self.send_btn.update()
        try:
            self.setWindowOpacity(max(0.3, min(1.0, float(self.cfg.ui.pill_opacity))))
        except Exception:
            pass

    # ------------------------------------------------------------------ pinned
    @property
    def pinned(self) -> bool:
        return self.pin_btn.isChecked()

    def _on_pin(self, on: bool) -> None:
        self.cfg.ui.pill_pinned = bool(on)
        self._save_cfg()
        if on:
            self._hide_timer.stop()
            if self.isVisible():
                self._keep_top_timer.start()
                self.raise_()
        else:
            self._keep_top_timer.stop()
        self.edit.setFocus()

    def _keep_pinned_on_top(self) -> None:
        if self.isVisible() and self.pinned:
            self.raise_()

    def _save_cfg(self) -> None:
        try:
            self.cfg.save()
        except Exception:
            pass

    # ------------------------------------------------------------------ showing / hiding
    def _default_pos(self) -> QPoint:
        screen = self.screen() or QGuiApplication.primaryScreen()
        g = screen.availableGeometry()
        return QPoint(g.center().x() - self.width() // 2, g.bottom() - self.height() - 90)

    def _on_some_screen(self, x: int, y: int) -> bool:
        return any(s.availableGeometry().contains(QPoint(x + 40, y + 30)) for s in QGuiApplication.screens())

    def place(self) -> None:
        x, y = int(self.cfg.ui.pill_x), int(self.cfg.ui.pill_y)
        if x >= 0 and y >= 0 and self._on_some_screen(x, y):
            self.move(x, y)
        else:
            self.move(self._default_pos())

    def present(self) -> None:
        """Show the pill, focus the text box, ready to type."""
        self._hide_timer.stop()
        self.sync_pacing_sliders()
        self.adjustSize()
        if not self.isVisible():
            self.place()
        self.show()
        self.raise_()
        self.activateWindow()
        self.edit.setFocus()
        self.edit.selectAll()
        if self.pinned:
            self._keep_top_timer.start()
        self._preview()

    def toggle(self) -> None:
        if self.isVisible():
            self.hide()
        else:
            self.present()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._keep_top_timer.stop()
        if self._moved and not QGuiApplication.platformName().startswith("wayland"):
            self.cfg.ui.pill_x, self.cfg.ui.pill_y = self.x(), self.y()
            self._save_cfg()
            self._moved = False
        self.hidden.emit()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        event.ignore()  # the pill only ever hides; the app quits from the tray / main window
        self.hide()

    def changeEvent(self, event) -> None:  # noqa: N802
        # Never hide the pill when focus switches to another app (Discord, game, browser).
        # If pinned, gently re-assert top Z-order so it stays visible over other windows.
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow() and self.isVisible() and self.pinned:
            QTimer.singleShot(80, self._keep_pinned_on_top)
        super().changeEvent(event)

    def _escape(self) -> None:
        if self.edit.text():
            self.edit.clear()
            self.history.reset()
            self._clear_toast()
        else:
            self.hide()

    # ------------------------------------------------------------------ dragging (anywhere on the pill)
    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            handle = self.windowHandle()
            if handle is not None and handle.startSystemMove():  # compositor-driven move: the only way on Wayland
                self._moved = True
                e.accept()
                return
            self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        if self._drag is not None and (e.buttons() & Qt.MouseButton.LeftButton):
            self.move(e.globalPosition().toPoint() - self._drag)
            self._moved = True
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        self._drag = None
        super().mouseReleaseEvent(e)

    def moveEvent(self, e) -> None:  # noqa: N802
        if self.isVisible():
            self._moved = True
        super().moveEvent(e)

    # ------------------------------------------------------------------ typing, history, modes
    def _on_edited(self, _text: str) -> None:
        self.history.reset()
        self._hide_timer.stop()
        self._preview_timer.start()

    def _history_older(self) -> None:
        t = self.history.older(self.edit.text())
        if t is not None:
            self.edit.setText(t)

    def _history_newer(self) -> None:
        t = self.history.newer(self.edit.text())
        if t is not None:
            self.edit.setText(t)

    def set_mode_label(self, mode: str) -> None:
        self.mode_btn.setText(MODE_LABEL.get(mode, mode.title()))
        act = self._actions.get(mode)
        if act is not None:
            act.setChecked(True)

    def _pick_mode(self, key: str) -> None:
        try:
            self.bridge.engine.set_mode(key)
        except Exception as exc:
            self._toast(Toast("error", "Could not change mode", elide(str(exc), 70)))

    def _cycle_mode(self) -> None:
        self._pick_mode(next_mode(self.cfg.planner.mode))
        self._preview()

    # ------------------------------------------------------------------ speaking & echo
    def submit(self) -> None:
        text = self.edit.text().strip()
        if not text:
            return
        self.history.add(text)
        self._awaiting = True
        self._preview_timer.stop()
        self.bridge.say_async(text)
        self.edit.clear()

    def echo_last(self) -> None:
        """Immediately replay the last heard voice clip (`latest_clip.wav`)."""
        self._awaiting = True
        self._preview_timer.stop()
        self.bridge.echo_async()

    def _hide_after_send(self) -> None:
        if not self.pinned and not self.edit.text():
            self.hide()

    # ------------------------------------------------------------------ live preview + toast
    def _preview(self) -> None:
        text = self.edit.text().strip()
        if not text:
            self._clear_toast()
            return
        eng = self.bridge.engine
        try:
            with eng._say_lock:  # the planner's random generator is shared with the speaking thread
                plan = eng.planner.plan(text, self.cfg.planner.mode, None)
        except Exception:
            return
        t = describe_preview(len(plan.words), plan.missing, plan.coverage)
        if t is not None:
            self._toast(t, seconds=0)  # stays while you type

    def _toast(self, t: Toast, seconds: float = 3.2) -> None:
        pal = palette(self.theme)
        colour = {"ok": pal["ok"], "partial": pal["warn"], "empty": pal["warn"], "error": pal["danger"]}.get(t.kind, pal["muted"])
        self.toast_main.setText(f"{t.glyph}  {elide(t.title, 80)}")
        self.toast_main.setStyleSheet(f"color: {colour};")
        self.toast_sub.setText(elide(t.detail, 90))
        self.toast_sub.setVisible(bool(t.detail))
        self.toast_box.show()
        self.adjustSize()
        if seconds > 0:
            self._toast_timer.start(int(seconds * 1000))
        else:
            self._toast_timer.stop()

    def _clear_toast(self) -> None:
        if self.toast_box.isVisible():
            self.toast_box.hide()
            self.adjustSize()

    # ------------------------------------------------------------------ engine events
    def _sync_orb(self) -> None:
        if self._speaking:
            self.orb.set_state("speaking")
        elif self._listening and self._learning:
            self.orb.set_state("listening")
        elif self._listening:
            self.orb.set_state("paused")
        else:
            self.orb.set_state("idle")

    def on_event(self, kind: str, d: dict) -> None:
        if kind == "level":
            self.orb.set_level(db_to_frac(float(d.get("db", -100.0))))
        elif kind == "status":
            if "listening" in d:
                self._listening = bool(d["listening"])
            if d.get("running") is False:
                self._listening = False
            self._learning = bool(self.bridge.engine.learning)
            self._sync_orb()
        elif kind == "speaking":
            self._speaking = bool(d.get("on"))
            self._sync_orb()
        elif kind == "mode":
            self.set_mode_label(str(d.get("mode", "")))
            if self.isVisible():
                self._preview()
        elif kind == "pacing":
            self.sync_pacing_sliders()
        elif kind == "latest_clip":
            secs = float(d.get("seconds", 0.0))
            self.echo_btn.setToolTip(f"Echo last heard voice clip ({secs:.1f}s ready, Ctrl+E)")
        elif kind == "learned":
            self.orb.flash()
            if self.isVisible() and self.edit.text().strip():
                self._preview_timer.start()
        elif kind == "said":
            if self._awaiting or self.isVisible():
                t = describe_said(d)
                self._toast(t)
                if self._awaiting and not self.pinned:
                    self._hide_timer.start(450 if t.kind == "ok" else 2600)
            self._awaiting = False
        elif kind == "error" and self.isVisible():
            self._toast(Toast("error", str(d.get("where", "error")), elide(str(d.get("message", "")), 80)), seconds=5)
            self._awaiting = False
