"""Colours and the application style sheet. No Qt imports: plain strings and tuples."""

from __future__ import annotations

from string import Template

# the four "voice" colours of the logo, shared by the orb, the meter and the stitched-bar decorations
VOICE_COLOURS = ((94, 234, 212), (167, 139, 250), (251, 191, 36), (251, 113, 133))

DARK = {
    "bg": "#0c0922",
    "bg2": "#110d2e",
    "surface": "#171241",
    "surface2": "#1f1859",
    "surface3": "#2a2070",
    "border": "rgba(255,255,255,0.09)",
    "border_strong": "rgba(255,255,255,0.18)",
    "text": "#efecff",
    "muted": "#a39cd3",
    "faint": "#6f68a3",
    "accent": "#8b5cf6",
    "accent2": "#a78bfa",
    "accent_text": "#ffffff",
    "ok": "#5eead4",
    "warn": "#fbbf24",
    "danger": "#fb7185",
    "pill_bg": "rgba(20,15,56,0.97)",
    "sel": "rgba(139,92,246,0.30)",
    "shadow": "#000000",
}

LIGHT = {
    "bg": "#f6f4ff",
    "bg2": "#efecfd",
    "surface": "#ffffff",
    "surface2": "#ece8ff",
    "surface3": "#ddd6fe",
    "border": "rgba(30,20,90,0.12)",
    "border_strong": "rgba(30,20,90,0.25)",
    "text": "#1c1650",
    "muted": "#5b538f",
    "faint": "#8a83b8",
    "accent": "#7c3aed",
    "accent2": "#6d28d9",
    "accent_text": "#ffffff",
    "ok": "#0d9488",
    "warn": "#b45309",
    "danger": "#e11d48",
    "pill_bg": "rgba(255,255,255,0.97)",
    "sel": "rgba(124,58,237,0.20)",
    "shadow": "#1c1650",
}

PALETTES = {"dark": DARK, "light": LIGHT}


def palette(theme: str = "dark") -> dict[str, str]:
    return PALETTES.get(theme, DARK)


FONT_STACK = '"Inter", "Segoe UI Variable", "Segoe UI", "Ubuntu", "Cantarell", "Noto Sans", "DejaVu Sans", sans-serif'

_QSS = Template(r"""
* { font-family: $font; font-size: 13px; color: $text; outline: 0; }
QMainWindow, QWidget#root { background: $bg; }
QWidget#page { background: transparent; }
QLabel { background: transparent; }
QLabel#h1 { font-size: 24px; font-weight: 700; }
QLabel#h2 { font-size: 15px; font-weight: 600; }
QLabel#muted, QLabel#hint { color: $muted; }
QLabel#hint { font-size: 12px; }
QLabel#big { font-size: 28px; font-weight: 700; }
QLabel#statLabel { color: $muted; font-size: 11px; font-weight: 600; }
QLabel#status { font-size: 17px; font-weight: 600; }
QLabel#ok { color: $ok; } QLabel#warn { color: $warn; } QLabel#danger { color: $danger; }

QFrame#sidebar { background: $bg2; border: none; border-right: 1px solid $border; }
QPushButton#nav {
  text-align: left; padding: 10px 14px; border-radius: 11px; border: none; background: transparent;
  color: $muted; font-weight: 600; }
QPushButton#nav:hover { background: $surface; color: $text; }
QPushButton#nav:checked { background: $surface2; color: $text; }

QFrame#card { background: $surface; border: 1px solid $border; border-radius: 16px; }
QFrame#banner { background: rgba(251,191,36,0.10); border: 1px solid rgba(251,191,36,0.35); border-radius: 12px; }
QFrame#bannerBad { background: rgba(251,113,133,0.10); border: 1px solid rgba(251,113,133,0.40); border-radius: 12px; }

QPushButton {
  background: $surface2; border: 1px solid $border; border-radius: 10px; padding: 8px 16px; font-weight: 600; }
QPushButton:hover { background: $surface3; border-color: $border_strong; }
QPushButton:pressed { background: $surface; }
QPushButton:disabled { color: $faint; background: $surface; }
QPushButton#primary {
  color: $accent_text; border: none; padding: 10px 22px;
  background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 $accent, stop:1 $accent2); }
QPushButton#primary:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 $accent2, stop:1 $accent); }
QPushButton#primary:disabled { background: $surface2; color: $faint; }
QPushButton#danger { color: $danger; }
QPushButton#chip { border-radius: 15px; padding: 6px 15px; background: $surface; font-weight: 600; color: $muted; }
QPushButton#chip:hover { color: $text; background: $surface2; }
QPushButton#chip:checked { background: $accent; border-color: $accent; color: $accent_text; }
QPushButton#link { background: transparent; border: none; color: $accent2; padding: 2px 4px; text-align: left; }
QPushButton#link:hover { text-decoration: underline; }

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
  background: $bg2; border: 1px solid $border; border-radius: 10px; padding: 8px 10px;
  selection-background-color: $accent; selection-color: #ffffff; }
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QComboBox:focus { border-color: $accent; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView { background: $surface; border: 1px solid $border_strong; selection-background-color: $sel; padding: 4px; }
QSpinBox::up-button, QSpinBox::down-button { width: 0; border: none; }

QLineEdit#pillEdit {
  background: transparent; border: none; border-radius: 0; padding: 0 4px; font-size: 16px; font-weight: 500;
  selection-background-color: $accent; }
QFrame#pillBody { background: $pill_bg; border: 1px solid $border_strong; border-radius: 27px; }
QPushButton#pillMode {
  background: $surface2; border: 1px solid $border; border-radius: 15px; padding: 5px 12px; font-size: 12px;
  font-weight: 600; color: $accent2; }
QPushButton#pillMode:hover { background: $surface3; }
QPushButton#pillMode::menu-indicator { image: none; width: 0; }
QLabel#toast { color: $text; font-size: 12px; font-weight: 600; }
QLabel#toastSub { color: $muted; font-size: 11px; }
QFrame#toastBox { background: $pill_bg; border: 1px solid $border; border-radius: 14px; }

QListWidget, QTableWidget, QTreeWidget {
  background: $bg2; border: 1px solid $border; border-radius: 12px; padding: 4px; alternate-background-color: $surface;
  gridline-color: transparent; }
QListWidget::item { padding: 7px 9px; border-radius: 8px; }
QListWidget::item:selected, QTableWidget::item:selected { background: $sel; color: $text; }
QTableWidget::item { padding: 5px 8px; border: none; }
QHeaderView::section {
  background: transparent; color: $muted; border: none; border-bottom: 1px solid $border; padding: 7px 8px; font-weight: 600; }
QTableCornerButton::section { background: transparent; border: none; }

QTabWidget::pane { border: none; top: 6px; }
QTabBar::tab { background: transparent; color: $muted; padding: 8px 16px; border-radius: 10px; margin-right: 4px; font-weight: 600; }
QTabBar::tab:hover { color: $text; background: $surface; }
QTabBar::tab:selected { background: $surface2; color: $text; }

QScrollArea { background: transparent; border: none; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: $surface3; border-radius: 4px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: $faint; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background: none; border: none; height: 0; width: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: $surface3; border-radius: 4px; min-width: 28px; }

QMenu { background: $surface; border: 1px solid $border_strong; border-radius: 10px; padding: 6px; }
QMenu::item { padding: 7px 22px 7px 14px; border-radius: 7px; }
QMenu::item:selected { background: $sel; }
QMenu::separator { height: 1px; background: $border; margin: 5px 8px; }
QToolTip { background: $surface3; color: $text; border: 1px solid $border_strong; padding: 5px 8px; border-radius: 6px; }
QSlider::groove:horizontal { height: 6px; background: $surface2; border-radius: 3px; }
QSlider::handle:horizontal { background: $accent2; width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 3px; }
QProgressBar { background: $surface2; border: none; border-radius: 6px; height: 12px; text-align: center; font-size: 10px; }
QProgressBar::chunk { background: $accent; border-radius: 6px; }
""")


def stylesheet(theme: str = "dark") -> str:
    return _QSS.substitute(font=FONT_STACK, **palette(theme))
