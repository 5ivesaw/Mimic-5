"""The main window: a sidebar and five pages."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from mimic5 import APP_NAME, __version__
from mimic5.gui.logic import db_to_frac, pretty_hotkey
from mimic5.gui.pages import PAGES, Ctx, Page
from mimic5.gui.widgets import Orb


class MainWindow(QMainWindow):
    quit_requested = Signal()

    def __init__(self, ctx: Ctx, tray_enabled: bool = False):
        super().__init__()
        self.ctx = ctx
        self.tray_enabled = tray_enabled
        self.setWindowTitle(APP_NAME)
        self.resize(1100, 780)
        self.setMinimumSize(920, 640)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # --- sidebar -------------------------------------------------------------------------
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(232)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(16, 20, 16, 16)
        sl.setSpacing(6)
        brand = QHBoxLayout()
        brand.setSpacing(10)
        self.orb = Orb(38)
        brand.addWidget(self.orb)
        name = QLabel(APP_NAME)
        name.setObjectName("h2")
        brand.addWidget(name, 1)
        sl.addLayout(brand)
        sl.addSpacing(16)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav: dict[str, QPushButton] = {}
        self.stack = QStackedWidget()
        self.pages: dict[str, Page] = {}
        self.index: dict[str, int] = {}
        for key, title, cls in PAGES:
            btn = QPushButton(title)
            btn.setObjectName("nav")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self.goto(k))
            self.nav_group.addButton(btn)
            sl.addWidget(btn)
            self.nav[key] = btn

            page = cls(ctx)
            holder = QWidget()
            holder.setObjectName("pageHolder")
            holder.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            hl = QVBoxLayout(holder)
            hl.setContentsMargins(34, 30, 34, 30)
            hl.addWidget(page)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(holder)
            self.index[key] = self.stack.addWidget(scroll)
            self.pages[key] = page

        sl.addStretch(1)
        self.echo_btn = QPushButton("Echo last clip  (Ctrl+E)")
        self.echo_btn.setObjectName("echo")
        self.echo_btn.setToolTip("Immediately replay the most recently heard speech segment (latest_clip.wav) without waiting for transcription")
        self.echo_btn.clicked.connect(lambda: ctx.bridge.echo_async())
        sl.addWidget(self.echo_btn)

        self.pill_btn = QPushButton(f"Quick type   {pretty_hotkey(ctx.cfg.ui.pill_hotkey)}")
        self.pill_btn.setObjectName("primary")
        self.pill_btn.setToolTip("Show or hide the round quick-type pill")
        self.pill_btn.clicked.connect(lambda: ctx.toggle_pill())
        sl.addWidget(self.pill_btn)
        ver = QLabel(f"v{__version__}")
        ver.setObjectName("hint")
        ver.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sl.addWidget(ver)

        outer.addWidget(side)
        outer.addWidget(self.stack, 1)

        QShortcut(QKeySequence("Ctrl+Q"), self, activated=self.quit_requested.emit)
        QShortcut(QKeySequence("Ctrl+E"), self, activated=lambda: ctx.bridge.echo_async())
        for n, (key, _t, _c) in enumerate(PAGES, start=1):
            QShortcut(QKeySequence(f"Ctrl+{n}"), self, activated=lambda k=key: self.goto(k))
        self.goto("home")

    # ------------------------------------------------------------------ navigation
    def goto(self, key: str) -> None:
        if key not in self.index:
            return
        self.nav[key].setChecked(True)
        self.stack.setCurrentIndex(self.index[key])
        try:
            self.pages[key].refresh()
        except Exception:
            pass

    @property
    def current(self) -> str:
        i = self.stack.currentIndex()
        return next((k for k, v in self.index.items() if v == i), "home")

    # ------------------------------------------------------------------ events
    def on_event(self, kind: str, d: dict) -> None:
        if kind == "level":
            self.orb.set_level(db_to_frac(float(d.get("db", -100.0))))
        elif kind == "speaking":
            self.orb.set_state("speaking" if d.get("on") else "listening")
        elif kind == "learned":
            self.orb.flash()
        elif kind == "latest_clip":
            secs = float(d.get("seconds", 0.0))
            if secs > 0:
                self.echo_btn.setText(f"Echo last clip ({secs:.1f}s)")
        for page in self.pages.values():
            try:
                page.on_event(kind, d)
            except Exception:
                pass  # one page's hiccup must never stop the others from hearing the event

    def apply_theme(self, theme: str) -> None:
        for page in self.pages.values():
            page.apply_theme(theme)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.tray_enabled:
            event.ignore()
            self.hide()
        else:
            event.accept()
            self.quit_requested.emit()
