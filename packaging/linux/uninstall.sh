#!/usr/bin/env bash
# Remove Mimic-5 (program files, menu entry, command links). Pass --purge to also delete your clip bank and settings.
set -euo pipefail
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
PREFIX="$DATA/mimic5-app"
BIN_DIR="$HOME/.local/bin"

if command -v mimic5 >/dev/null 2>&1; then mimic5 quit >/dev/null 2>&1 || true; fi
rm -f "$BIN_DIR/mimic5" "$BIN_DIR/mimic5-gui" "$DATA/applications/mimic5.desktop" "$DATA/icons/hicolor/512x512/apps/mimic5.png"
rm -rf "$PREFIX"
echo "Mimic-5 program files removed."

if [ "${1:-}" = "--purge" ]; then
  rm -rf "${XDG_CONFIG_HOME:-$HOME/.config}/mimic5" "$DATA/mimic5" "${XDG_CACHE_HOME:-$HOME/.cache}/mimic5"
  echo "Your settings and clip bank were deleted too."
else
  echo "Your clip bank and settings were kept. Run again with --purge to delete them as well."
fi
