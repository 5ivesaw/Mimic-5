"""Colours and the application style sheet. No Qt imports: plain strings and tuples."""

from __future__ import annotations

from string import Template

# the four "voice" colours of the logo, shared by the orb, the meter and the stitched-bar decorations
VOICE_COLOURS = ((52, 211, 153), (56, 189, 248), (251, 191, 36), (251, 113, 133))

DARK = {
    "bg": "#0b1120",
    "bg2": "#111827",
    "surface": "#1e293b",
    "surface2": "#334155",
    "surface3": "#475569",
    "border": "#475569",
    "border_strong": "#94a3b8",
    "text": "#f8fafc",
    "muted": "#cbd5e1",
    "faint": "#94a3b8",
    "accent": "#4f46e5",
    "accent2": "#38bdf8",
    "accent_text": "#ffffff",
    "ok": "#34d399",
    "warn": "#fbbf24",
    "danger": "#fb7185",
    "pill_bg": "rgba(15,23,42,0.98)",
    "sel": "rgba(79,70,229,0.42)",
    "shadow": "#000000",
}

LIGHT = {
    "bg": "#f1f5f9",
    "bg2": "#ffffff",
    "surface": "#ffffff",
    "surface2": "#e2e8f0",
    "surface3": "#cbd5e1",
    "border": "#94a3b8",
    "border_strong": "#475569",
    "text": "#0f172a",
    "muted": "#334155",
    "faint": "#64748b",
    "accent": "#4f46e5",
    "accent2": "#0284c7",
    "accent_text": "#ffffff",
    "ok": "#059669",
    "warn": "#b45309",
    "danger": "#e11d48",
    "pill_bg": "rgba(255,255,255,0.98)",
    "sel": "rgba(79,70,229,0.22)",
    "shadow": "#0f172a",
}

PALETTES = {"dark": DARK, "light": LIGHT}


def palette(theme: str = "dark") -> dict[str, str]:
    return PALETTES.get(theme, DARK)


FONT_STACK = '"Inter", "Segoe UI Variable", "Segoe UI", "Ubuntu", "Cantarell", "Noto Sans", "DejaVu Sans", sans-serif'

_QSS = Template(r"""
* { font-family: $font; font-size: 13px; color: $text; outline: 0; }
QMainWindow, QWidget#root, QStackedWidget, QWidget#pageHolder { background: $bg; color: $text; }
QWidget#page { background: transparent; color: $text; }
QLabel { background: transparent; color: $text; }
QLabel#h1 { font-size: 24px; font-weight: 700; color: $text; }
QLabel#h2 { font-size: 15px; font-weight: 700; color: $text; }
QLabel#muted, QLabel#hint { color: $muted; }
QLabel#hint { font-size: 12px; }
QLabel#big { font-size: 28px; font-weight: 700; color: $text; }
QLabel#statLabel { color: $muted; font-size: 11px; font-weight: 700; }
QLabel#status { font-size: 17px; font-weight: 700; color: $text; }
QLabel#ok { color: $ok; font-weight: 600; }
QLabel#warn { color: $warn; font-weight: 600; }
QLabel#danger { color: $danger; font-weight: 600; }

QFrame#sidebar { background: $bg2; border: none; border-right: 1px solid $border; }
QPushButton#nav {
  text-align: left; padding: 10px 14px; border-radius: 11px; border: 1px solid transparent; background: transparent;
  color: $muted; font-weight: 600; }
QPushButton#nav:hover { background: $surface; color: $text; border-color: $border; }
QPushButton#nav:checked { background: $surface2; color: $text; border-color: $border_strong; font-weight: 700; }

QFrame#card { background: $surface; border: 1px solid $border; border-radius: 16px; }
QFrame#banner { background: rgba(251,191,36,0.16); border: 1px solid $warn; border-radius: 12px; }
QFrame#bannerBad { background: rgba(251,113,133,0.16); border: 1px solid $danger; border-radius: 12px; }

QPushButton {
  background: $surface2; color: $text; border: 1px solid $border; border-radius: 10px; padding: 8px 16px; font-weight: 600; }
QPushButton:hover { background: $surface3; border-color: $border_strong; color: $text; }
QPushButton:pressed { background: $surface; }
QPushButton:disabled { color: $faint; background: $bg2; border-color: $border; }
QPushButton#primary {
  color: $accent_text; border: 1px solid $accent2; padding: 10px 22px; font-weight: 700;
  background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 $accent, stop:1 $accent2); }
QPushButton#primary:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 $accent2, stop:1 $accent); }
QPushButton#primary:disabled { background: $surface2; color: $faint; border-color: $border; }
QPushButton#echo {
  background: $surface2; color: $ok; border: 1px solid $ok; border-radius: 10px; padding: 8px 16px; font-weight: 700; }
QPushButton#echo:hover { background: $surface3; color: $text; border-color: $ok; }
QPushButton#danger { color: $danger; border-color: $danger; }
QPushButton#chip { border-radius: 15px; padding: 6px 15px; background: $bg2; border: 1px solid $border; font-weight: 600; color: $muted; }
QPushButton#chip:hover { color: $text; background: $surface2; border-color: $border_strong; }
QPushButton#chip:checked { background: $accent; border-color: $accent2; color: $accent_text; font-weight: 700; }
QPushButton#link { background: transparent; border: none; color: $accent2; padding: 2px 4px; text-align: left; font-weight: 600; }
QPushButton#link:hover { text-decoration: underline; }

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
  background: $bg2; color: $text; border: 1px solid $border; border-radius: 10px; padding: 8px 10px;
  selection-background-color: $accent; selection-color: #ffffff; }
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QComboBox:focus { border: 2px solid $accent2; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView {
  background: $surface; color: $text; border: 1px solid $border_strong; selection-background-color: $sel;
  selection-color: $text; padding: 4px; }
QSpinBox::up-button, QSpinBox::down-button { width: 0; border: none; }

QLineEdit#pillEdit {
  background: transparent; color: $text; border: none; border-radius: 0; padding: 0 4px; font-size: 16px; font-weight: 600;
  selection-background-color: $accent; }
QFrame#pillBody { background: $pill_bg; border: 2px solid $border_strong; border-radius: 27px; }
QPushButton#pillMode {
  background: $surface2; border: 1px solid $border_strong; border-radius: 15px; padding: 5px 12px; font-size: 12px;
  font-weight: 700; color: $accent2; }
QPushButton#pillMode:hover { background: $surface3; color: $text; }
QPushButton#pillMode::menu-indicator { image: none; width: 0; }
QLabel#toast { color: $text; font-size: 12px; font-weight: 700; }
QLabel#toastSub { color: $muted; font-size: 11px; font-weight: 500; }
QFrame#toastBox { background: $pill_bg; border: 1px solid $border_strong; border-radius: 14px; }

QListWidget, QTableWidget, QTreeWidget {
  background: $bg2; color: $text; border: 1px solid $border; border-radius: 12px; padding: 4px;
  alternate-background-color: $surface; gridline-color: $border; }
QListWidget::item { padding: 7px 9px; border-radius: 8px; color: $text; }
QListWidget::item:selected, QTableWidget::item:selected { background: $sel; color: $text; font-weight: 600; }
QTableWidget::item { padding: 6px 8px; border: none; color: $text; }
QHeaderView::section {
  background: $surface2; color: $text; border: none; border-bottom: 2px solid $border_strong;
  padding: 8px 8px; font-weight: 700; }
QTableCornerButton::section { background: $surface2; border: none; }

QTabWidget::pane { border: none; top: 6px; }
QTabBar::tab {
  background: $bg2; color: $muted; border: 1px solid $border; padding: 8px 18px;
  border-radius: 10px; margin-right: 6px; font-weight: 600; }
QTabBar::tab:hover { color: $text; background: $surface; border-color: $border_strong; }
QTabBar::tab:selected { background: $surface2; color: $text; border-color: $accent2; font-weight: 700; }

QScrollArea, QScrollArea > QWidget, QScrollArea QWidget#pageHolder { background: $bg; border: none; }
QScrollBar:vertical { background: $bg2; width: 12px; margin: 2px; border-radius: 6px; }
QScrollBar::handle:vertical { background: $surface3; border-radius: 5px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: $border_strong; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background: none; border: none; height: 0; width: 0; }
QScrollBar:horizontal { background: $bg2; height: 12px; margin: 2px; border-radius: 6px; }
QScrollBar::handle:horizontal { background: $surface3; border-radius: 5px; min-width: 28px; }

QMenu { background: $surface; color: $text; border: 1px solid $border_strong; border-radius: 10px; padding: 6px; }
QMenu::item { padding: 7px 22px 7px 14px; border-radius: 7px; color: $text; }
QMenu::item:selected { background: $sel; color: $text; font-weight: 600; }
QMenu::separator { height: 1px; background: $border; margin: 5px 8px; }
QToolTip { background: $bg2; color: $text; border: 1px solid $border_strong; padding: 6px 10px; border-radius: 6px; }
QSlider::groove:horizontal { height: 6px; background: $surface2; border-radius: 3px; }
QSlider::handle:horizontal { background: $accent2; width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 3px; }
QProgressBar { background: $surface2; color: $text; border: 1px solid $border; border-radius: 6px; height: 12px; text-align: center; font-size: 10px; }
QProgressBar::chunk { background: $accent2; border-radius: 6px; }
""")


def stylesheet(theme: str = "dark") -> str:
    return _QSS.substitute(font=FONT_STACK, **palette(theme))
