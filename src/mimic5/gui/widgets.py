"""Small custom-painted widgets: the logo orb, level meter, switch, icon buttons, cards."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QAbstractButton, QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget

from mimic5.gui.logic import db_to_frac
from mimic5.gui.theme import VOICE_COLOURS, palette


def qcolor(spec: str) -> QColor:
    """``#rrggbb`` or ``rgba(r,g,b,a)`` (a in 0..1) -> QColor."""
    spec = spec.strip()
    if spec.startswith("rgba"):
        r, g, b, a = [float(x) for x in spec[spec.index("(") + 1 : spec.index(")")].split(",")]
        return QColor(int(r), int(g), int(b), int(round(a * 255)))
    return QColor(spec)


# ------------------------------------------------------------------------------------ orb


class Orb(QWidget):
    """The logo as a living status light: a round badge with the stitched-waveform bars.

    Still while idle (no timer running, zero CPU), it dances while Mimic-5 is speaking and follows
    the room level while it is listening.
    """

    BARS = ((0.42, 0), (0.82, 1), (1.0, 2), (0.64, 3), (0.34, 3))

    def __init__(self, size: int = 40, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._state = "idle"
        self._level = 0.0
        self._energy = 0.0
        self._target = 0.0
        self._phase = 0.0
        self._flash = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)

    # -- state ------------------------------------------------------------------------------
    def set_state(self, state: str) -> None:
        if state == self._state:
            return
        self._state = state
        self._retarget()

    def set_level(self, frac: float) -> None:
        self._level = max(0.0, min(1.0, frac))
        if self._state == "listening":
            self._retarget()

    def flash(self) -> None:
        """A quick brightening when a new clip was learned."""
        self._flash = 1.0
        self._ensure_timer()

    def _retarget(self) -> None:
        if self._state == "speaking":
            self._target = 1.0
        elif self._state == "listening":
            self._target = self._level
        else:
            self._target = 0.0
        self._ensure_timer()

    def _ensure_timer(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def _tick(self) -> None:
        self._phase += 0.42
        self._energy += (self._target - self._energy) * 0.28
        self._flash *= 0.86
        self.update()
        if self._target <= 0.001 and self._energy < 0.02 and self._flash < 0.02:
            self._energy = 0.0
            self._flash = 0.0
            self._timer.stop()

    # -- painting ---------------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt naming)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, QColor(49, 46, 129))
        grad.setColorAt(1.0, QColor(15, 23, 42))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(rect)
        if self._state == "speaking":
            ring = QColor(56, 189, 248, int(130 + 110 * (0.5 + 0.5 * math.sin(self._phase))))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(ring, 2.2))
            p.drawEllipse(rect)
        elif self._flash > 0.03:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(52, 211, 153, int(230 * self._flash)), 2.2))
            p.drawEllipse(rect)
        else:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(148, 163, 184, 110), 1.2))
            p.drawEllipse(rect)

        n = len(self.BARS)
        total_w = rect.width() * 0.56
        bw = total_w / (n + (n - 1) * 0.55)
        gap = bw * 0.55
        x = rect.center().x() - total_w / 2
        cy = rect.center().y()
        max_h = rect.height() * 0.60
        p.setPen(Qt.PenStyle.NoPen)
        dim = 1.0 if self._state not in ("paused", "deaf") else 0.50
        for i, (frac, ci) in enumerate(self.BARS):
            wob = 1.0 + 0.45 * self._energy * math.sin(self._phase + i * 1.15)
            h = max(bw, min(rect.height() * 0.80, max_h * frac * wob))
            r, g, b = VOICE_COLOURS[ci]
            p.setBrush(QColor(r, g, b, int(255 * dim)))
            p.drawRoundedRect(QRectF(x, cy - h / 2, bw, h), bw / 2, bw / 2)
            x += bw + gap
        p.end()


# ------------------------------------------------------------------------------------ meter


class LevelMeter(QWidget):
    """Horizontal input meter with a tick for the tracked noise floor."""

    def __init__(self, theme: str = "dark", parent: QWidget | None = None):
        super().__init__(parent)
        self.theme = theme
        self.setMinimumHeight(20)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._v = 0.0
        self._peak = 0.0
        self._floor = 0.0
        self._speech = False
        self._muted = False

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self.update()

    def set_db(self, db: float, floor_db: float, speaking: bool = False, muted: bool = False) -> None:
        v = db_to_frac(db)
        # fast attack, slow release: looks alive without flickering
        self._v = v if v > self._v else self._v + (v - self._v) * 0.35
        self._peak = max(self._peak * 0.97, self._v)
        self._floor = db_to_frac(floor_db)
        self._speech = speaking
        self._muted = muted
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        pal = palette(self.theme)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(1.0, 3.5, -1.0, -3.5)
        p.setPen(QPen(qcolor(pal["border"]), 1.0))
        p.setBrush(qcolor(pal["bg2"]))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        if self._v > 0.003 and not self._muted:
            w = max(r.height(), r.width() * self._v)
            fill = QRectF(r.left(), r.top(), w, r.height())
            g = QLinearGradient(r.left(), 0, r.right(), 0)
            g.setColorAt(0.0, QColor(*VOICE_COLOURS[0]))
            g.setColorAt(0.62, QColor(*VOICE_COLOURS[1]))
            g.setColorAt(0.85, QColor(*VOICE_COLOURS[2]))
            g.setColorAt(1.0, QColor(*VOICE_COLOURS[3]))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(g))
            p.drawRoundedRect(fill, r.height() / 2, r.height() / 2)
        if self._floor > 0:
            x = r.left() + r.width() * self._floor
            p.setPen(QPen(qcolor(pal["text"]), 2.0))
            p.drawLine(QPointF(x, r.top() - 3), QPointF(x, r.bottom() + 3))
        p.end()


# ------------------------------------------------------------------------------------ switch


class Switch(QAbstractButton):
    """A modern on/off toggle (checkbox replacement)."""

    def __init__(self, checked: bool = False, theme: str = "dark", parent: QWidget | None = None):
        super().__init__(parent)
        self.theme = theme
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(44, 24)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(44, 24)

    def paintEvent(self, _event) -> None:  # noqa: N802
        pal = palette(self.theme)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QPen(qcolor(pal["border_strong"] if self.isChecked() else pal["border"]), 1.0))
        p.setBrush(qcolor(pal["accent"]) if self.isChecked() else qcolor(pal["surface2"]))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        d = r.height() - 6
        x = r.right() - d - 3 if self.isChecked() else r.left() + 3
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255))
        p.drawEllipse(QRectF(x, r.top() + 3, d, d))
        p.end()


# ------------------------------------------------------------------------------------ icon buttons


class IconButton(QAbstractButton):
    """Round, flat, vector-drawn icon button: ``pin``, ``send``, ``echo``, ``close``, ``gear``, ``stop``."""

    def __init__(self, kind: str, tip: str = "", size: int = 34, theme: str = "dark", parent: QWidget | None = None):
        super().__init__(parent)
        self.kind = kind
        self.theme = theme
        self.setToolTip(tip)
        self.setFixedSize(size, size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCheckable(kind == "pin")
        self._hover = False

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        pal = palette(self.theme)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        accent = self.kind == "send"
        is_echo = self.kind == "echo"
        on = self.isChecked()
        p.setPen(Qt.PenStyle.NoPen)
        if accent and self.isEnabled():
            g = QLinearGradient(r.topLeft(), r.bottomRight())
            g.setColorAt(0, qcolor(pal["accent"]))
            g.setColorAt(1, qcolor(pal["accent2"]))
            p.setBrush(QBrush(g))
            p.drawEllipse(r)
        elif on:
            c = qcolor(pal["accent"])
            c.setAlpha(95)
            p.setBrush(c)
            p.drawEllipse(r)
        elif self._hover and self.isEnabled():
            p.setBrush(qcolor(pal["surface3"]))
            p.drawEllipse(r)
        elif is_echo:
            p.setBrush(qcolor(pal["surface2"]))
            p.drawEllipse(r)
        col = (
            QColor(255, 255, 255)
            if accent
            else (qcolor(pal["ok"]) if is_echo else (qcolor(pal["accent2"]) if on else qcolor(pal["text"])))
        )
        if not self.isEnabled():
            col = qcolor(pal["faint"])
        pen = QPen(col, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        c = r.center()
        s = r.width() * 0.20
        if self.kind == "send":  # arrow pointing right
            path = QPainterPath()
            path.moveTo(c.x() - s * 1.0, c.y())
            path.lineTo(c.x() + s * 1.0, c.y())
            path.moveTo(c.x() + s * 0.1, c.y() - s * 0.95)
            path.lineTo(c.x() + s * 1.0, c.y())
            path.lineTo(c.x() + s * 0.1, c.y() + s * 0.95)
            p.drawPath(path)
        elif self.kind == "echo":  # replay / circular echo arrow
            arc_r = s * 1.05
            p.drawArc(QRectF(c.x() - arc_r, c.y() - arc_r, arc_r * 2, arc_r * 2), 35 * 16, 275 * 16)
            path = QPainterPath()
            tip_x, tip_y = c.x() + arc_r * 0.78, c.y() - arc_r * 0.55
            path.moveTo(tip_x - s * 0.65, tip_y - s * 0.10)
            path.lineTo(tip_x, tip_y)
            path.lineTo(tip_x + s * 0.10, tip_y - s * 0.65)
            p.drawPath(path)
        elif self.kind == "close":
            p.drawLine(QPointF(c.x() - s * 0.8, c.y() - s * 0.8), QPointF(c.x() + s * 0.8, c.y() + s * 0.8))
            p.drawLine(QPointF(c.x() - s * 0.8, c.y() + s * 0.8), QPointF(c.x() + s * 0.8, c.y() - s * 0.8))
        elif self.kind == "stop":
            p.setBrush(col)
            p.drawRoundedRect(QRectF(c.x() - s * 0.8, c.y() - s * 0.8, s * 1.6, s * 1.6), 2, 2)
        elif self.kind == "pin":
            p.save()
            p.translate(c)
            p.rotate(38 if not on else 0)
            head = QPainterPath()
            head.addRoundedRect(QRectF(-s * 0.62, -s * 1.15, s * 1.24, s * 1.15), 2, 2)
            if on:
                p.setBrush(col)
            p.drawPath(head)
            p.drawLine(QPointF(-s * 0.95, 0), QPointF(s * 0.95, 0))
            p.drawLine(QPointF(0, 0), QPointF(0, s * 1.35))
            p.restore()
        elif self.kind == "gear":
            p.drawEllipse(c, s * 0.55, s * 0.55)
            for k in range(8):
                a = k * math.pi / 4
                p.drawLine(QPointF(c.x() + math.cos(a) * s * 0.85, c.y() + math.sin(a) * s * 0.85),
                           QPointF(c.x() + math.cos(a) * s * 1.2, c.y() + math.sin(a) * s * 1.2))
        p.end()


# ------------------------------------------------------------------------------------ cards


class Card(QFrame):
    """A rounded surface with an optional title; put widgets into ``card.body`` (a QVBoxLayout)."""

    def __init__(self, title: str = "", subtitle: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(10)
        if title:
            t = QLabel(title)
            t.setObjectName("h2")
            outer.addWidget(t)
        if subtitle:
            s = QLabel(subtitle)
            s.setObjectName("hint")
            s.setWordWrap(True)
            outer.addWidget(s)
        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        outer.addLayout(self.body)


class StatTile(QFrame):
    """A big number with a small caption."""

    def __init__(self, label: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(2)
        self.value = QLabel("0")
        self.value.setObjectName("big")
        cap = QLabel(label.upper())
        cap.setObjectName("statLabel")
        lay.addWidget(self.value)
        lay.addWidget(cap)

    def set_value(self, text: str) -> None:
        self.value.setText(text)
