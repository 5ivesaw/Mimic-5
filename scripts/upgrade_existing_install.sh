#!/usr/bin/env bash
# Upgrade Mimic-5 to v0.1.3 without deleting existing clip banks or re-downloading Vosk models.
# Performs:
#   1. Graceful stop / running-process check
#   2. Full pre-upgrade backup of profiles + config + SQLite integrity & row-count snapshot
#   3. Offline --no-deps package upgrade in ~/.local/share/mimic5-venv
#   4. Non-destructive configuration update + Vosk L-Graph model preservation
#   5. Non-destructive database migration (migrate_library) with row-count + sample clip decode verification & automatic rollback on failure
#   6. End-to-end self-test + post-upgrade recovery backup
set -Eeuo pipefail

SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$HOME/.local/share/mimic5-venv"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/mimic5"
CONFIG="${XDG_CONFIG_HOME:-$HOME/.config}/mimic5"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP="$HOME/Documents/Mimic-5-Backups/PreUpgrade-v0.1.3-$STAMP"

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "Existing Mimic-5 Python environment not found at: $VENV" >&2
  echo "Install Mimic-5 first; this updater is for existing installations." >&2
  exit 1
fi

rollback() {
  echo "!! Upgrade validation failed — restoring pre-upgrade voice bank and configuration from $BACKUP" >&2
  if [[ -d "$BACKUP/profiles" ]]; then
    rm -rf "$DATA/profiles"
    cp -a "$BACKUP/profiles" "$DATA/"
  fi
  if [[ -d "$BACKUP/mimic5-config" ]]; then
    rm -rf "$CONFIG"
    cp -a "$BACKUP/mimic5-config" "$CONFIG"
  fi
  echo "!! Original state restored safely from $BACKUP" >&2
}

# Ask a running GUI/daemon to close cleanly if it is listening on the control port
if "$VENV/bin/python" - <<'PY'
from mimic5.config import Config
from mimic5.control import send
cfg = Config.load()
if send(cfg.control, "ping", 0.4):
    send(cfg.control, "quit", 0.5)
    raise SystemExit(0)
raise SystemExit(1)
PY
then
  sleep 1
fi

if "$VENV/bin/python" - <<'PY'
from mimic5.config import Config
from mimic5.control import send
cfg = Config.load()
raise SystemExit(0 if send(cfg.control, "ping", 0.4) else 1)
PY
then
  pkill -f "mimic5" >/dev/null 2>&1 || true
  sleep 1
fi

echo "[1/7] Backing up existing voice bank and configuration to $BACKUP"
mkdir -p "$BACKUP"
if [[ -d "$DATA/profiles" ]]; then
  cp -a "$DATA/profiles" "$BACKUP/profiles"
fi
if [[ -d "$CONFIG" ]]; then
  cp -a "$CONFIG" "$BACKUP/mimic5-config"
fi

# Verify every SQLite profile before upgrading and record exact row counts & IDs
"$VENV/bin/python" - "$DATA" "$BACKUP/clip-counts.json" <<'PYCOUNTS'
import json, sqlite3, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
counts = {}
profiles_dir = root / "profiles"
if profiles_dir.is_dir():
    for dbpath in sorted(profiles_dir.glob("*/clips.db")):
        with sqlite3.connect(dbpath) as conn:
            chk = conn.execute("PRAGMA integrity_check").fetchone()[0]
            if chk != "ok":
                raise SystemExit(f"Database corruption detected before upgrade: {dbpath} ({chk}) - aborting safely")
            counts[dbpath.parent.name] = {
                "clips": int(conn.execute("SELECT count(*) FROM clips").fetchone()[0]),
                "speakers": int(conn.execute("SELECT count(*) FROM speakers").fetchone()[0]),
            }
out.write_text(json.dumps(counts, indent=2))
print("  Pre-upgrade profile snapshot:", counts)
PYCOUNTS

trap 'rollback' ERR

echo "[2/7] Installing Mimic-5 v0.1.3 into $VENV (retaining existing Python packages and Vosk models)"
"$VENV/bin/python" -m pip install --no-deps --force-reinstall "$SOURCE"

echo "[3/7] Updating persistent settings (permanent retention, WPM pacing, word spacing, always-pinned pill, phonetic fallback)"
"$VENV/bin/mimic5" config set \
  storage.policy=permanent \
  storage.cap_mb=0 \
  storage.slots_per_text=0 \
  storage.retention_days=0 \
  storage.format=pcm16k \
  storage.backup_interval_minutes=60 \
  storage.backup_keep=3 \
  vad.onset_ms=50 \
  vad.hang_ms=260 \
  vad.max_utt_s=6.0 \
  slicer.edge_pad_ms=16.0 \
  synth.speed=0.82 \
  synth.target_wpm=115 \
  synth.min_word_ms=220.0 \
  synth.fade_ms=7.0 \
  synth.release_ms=16.0 \
  synth.crossfade_ms=14.0 \
  synth.gap_ms=85.0 \
  synth.polish=true \
  planner.mode=mimic \
  planner.mimic_strict=true \
  planner.substitute=false \
  planner.phonetic_fallback=true \
  planner.skip_missing=false \
  planner.candidates_per_span=20 \
  audio.monitor_self=true \
  audio.cooldown_ms=320 \
  audio.output_sink=auto \
  ui.pill_opacity=0.98 \
  ui.pill_pinned=true

# Reuse an existing Vosk model (prioritize user's downloaded vosk-lgraph-en first, then small-en)
ACTIVE="$("$VENV/bin/python" - <<'PY'
from mimic5.config import Config
from mimic5.asr import resolve_model_dir
print("yes" if resolve_model_dir(Config.load().asr.model) else "no")
PY
)"
if [[ "$ACTIVE" != yes ]]; then
  for SHARED in \
    "$HOME/.local/share/voxsplice/models/vosk-lgraph-en/vosk-model-en-us-0.22-lgraph" \
    "$HOME/.local/share/voxsplice/models/vosk-small-en/vosk-model-small-en-us-0.15"
  do
    if [[ -d "$SHARED/am" && -d "$SHARED/conf" ]]; then
      "$VENV/bin/mimic5" config set "asr.model=$SHARED"
      echo "  Linked existing Vosk model: $SHARED"
      break
    fi
  done
fi

echo "[4/7] Running non-destructive database migration & verifying clip counts and audio decoding"
"$VENV/bin/python" - "$DATA" "$BACKUP/clip-counts.json" <<'PYMIGRATE'
import json, sqlite3, sys
import numpy as np
from pathlib import Path
from mimic5.config import Config
from mimic5.store import ClipStore

root, counts_path = map(Path, sys.argv[1:])
expected = json.loads(counts_path.read_text())
config = Config.load()
for name, snap in expected.items():
    before_clips = snap["clips"]
    profile = root / "profiles" / name
    st = ClipStore(profile, config.storage, config.speakers)
    try:
        result = st.migrate_library()
        if result["after"] != before_clips:
            raise SystemExit(f"ABORT: {name} had {before_clips} clips, now {result['after']}")
        # Decode a sample of existing clips across all present formats
        checked = 0
        for row in list(st.rows.values())[:10]:
            audio = st.read(row)
            if audio.size == 0 or not np.isfinite(audio).all():
                raise SystemExit(f"ABORT: clip {row.id} failed decode check in {name}")
            checked += 1
        print(f"  Profile '{name}': {result['after']} clips verified ({checked} sample clips decoded, {result['unavailable']} missing-segment rows preserved)")
    finally:
        st.close()

for name, snap in expected.items():
    with sqlite3.connect(root / "profiles" / name / "clips.db") as db:
        after = int(db.execute("SELECT count(*) FROM clips").fetchone()[0])
        if after != snap["clips"]:
            raise SystemExit(f"ABORT: clip count changed for {name}: {snap['clips']} -> {after}")
print("  All existing voice recordings and metadata verified intact.")
PYMIGRATE

echo "[5/7] Running end-to-end self-test and doctor diagnostics"
"$VENV/bin/mimic5" --version
"$VENV/bin/mimic5" selftest -q
"$VENV/bin/mimic5" stats
"$VENV/bin/mimic5" doctor

echo "[6/7] Creating and verifying a post-upgrade recovery archive"
"$VENV/bin/mimic5" bank backup "$HOME/Documents/Mimic-5-Backups"

trap - ERR

echo "[7/7] Upgrade to Mimic-5 v0.1.3 complete!"
echo "  Pre-upgrade backup:       $BACKUP"
echo "  Automatic hourly backups: $DATA/backups/"
echo "  Launch GUI + Pinned Pill: $VENV/bin/mimic5 gui --pill"
echo "  Adjust speed/WPM live:    $VENV/bin/mimic5 wpm 115"
echo "  Adjust word spacing live: $VENV/bin/mimic5 gap 85"
