#!/usr/bin/env bash
# Install Mimic-5 for the current user (no root needed).
#
#   ./install.sh                 install to ~/.local/share/mimic5-app and add a menu entry + `mimic5` command
#   ./install.sh --prefix DIR    install to DIR instead
#
# Run it from inside the unpacked release folder.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/mimic5-app"   # program files; your clip bank lives in ~/.local/share/mimic5
BIN_DIR="$HOME/.local/bin"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICON_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/512x512/apps"

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[ -x "$HERE/mimic5" ] || { echo "Run this script from the unpacked Mimic-5 folder (mimic5 binary not found next to it)." >&2; exit 1; }

say() { printf '\033[1;35m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!!\033[0m %s\n' "$*"; }

say "Installing Mimic-5 to $PREFIX"
mkdir -p "$PREFIX" "$BIN_DIR" "$APPS_DIR" "$ICON_DIR"
if [ "$(cd "$PREFIX" && pwd)" != "$HERE" ]; then
  # An upgrade replaces the old program folder so no stale libraries linger. We only ever delete a folder that is
  # empty or is itself an earlier Mimic-5 install, never anything else (and never your clip bank, which lives elsewhere).
  if [ -e "$PREFIX/mimic5-gui" ]; then
    rm -rf "$PREFIX"
  elif [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ]; then
    echo "Refusing to install into $PREFIX: it is not empty and not a previous Mimic-5 install." >&2
    exit 1
  fi
  mkdir -p "$PREFIX"
  cp -a "$HERE"/. "$PREFIX"/
fi
chmod +x "$PREFIX/mimic5" "$PREFIX/mimic5-gui"

ln -sf "$PREFIX/mimic5" "$BIN_DIR/mimic5"
ln -sf "$PREFIX/mimic5-gui" "$BIN_DIR/mimic5-gui"

ICON_SRC="$(find "$PREFIX" -path '*assets/icon.png' | head -n 1 || true)"
if [ -n "$ICON_SRC" ]; then
  cp "$ICON_SRC" "$ICON_DIR/mimic5.png"
fi
sed -e "s|@EXEC@|$PREFIX/mimic5-gui|g" -e "s|@ICON@|mimic5|g" "$HERE/mimic5.desktop" > "$APPS_DIR/mimic5.desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor" >/dev/null 2>&1 || true

# ---- what the app needs from the system -----------------------------------------------------
missing=()
for t in pactl parec pacat; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
if [ ${#missing[@]} -gt 0 ]; then
  warn "Missing audio tools: ${missing[*]}"
  echo "   Mimic-5 uses PulseAudio / PipeWire to create its virtual microphone. On Ubuntu / Pop!_OS:"
  echo "     sudo apt install pulseaudio-utils"
fi
if ! ldconfig -p 2>/dev/null | grep -q 'libxcb-cursor'; then
  warn "libxcb-cursor0 not found (Qt needs it on X11 sessions)."
  echo "     sudo apt install libxcb-cursor0"
fi
case ":$PATH:" in *":$BIN_DIR:"*) ;; *) warn "$BIN_DIR is not on your PATH; open a new terminal or add it to ~/.profile." ;; esac

if [ ! -d "$PREFIX/models" ] || [ -z "$(ls -A "$PREFIX/models" 2>/dev/null)" ]; then
  warn "No speech model bundled. Get the free English one (about 40 MB):  mimic5 models fetch en"
fi

say "Done. Start it from your app menu (Mimic-5) or run:  mimic5-gui"
echo "   In Discord / your game pick the microphone called 'Mimic-5 Microphone'."
echo "   Quick-type pill from a terminal or a keyboard shortcut:  mimic5 quick"
echo "   (On Wayland - GNOME, KDE, COSMIC - bind that command to a key in your system keyboard settings.)"
