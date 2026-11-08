# Migration, Verification, and Rollback Guide (Mimic-5 v0.1.3)

## 1. Where Your Voice Data Lives

Mimic-5 stores all recorded voices outside the application code directory:
- **Voice bank & SQLite index:** `~/.local/share/mimic5/profiles/<profile>/`
  - `clips.db` (SQLite WAL database with clip metadata, word timings, acoustic features, and speaker profiles)
  - `audio/seg-NNNNNN.bin` (append-only raw audio segments; legacy `mulaw12k` and new `pcm16k` segments coexist safely)
- **Automatic hourly backups:** `~/.local/share/mimic5/backups/<profile>/`
- **Pre-upgrade & manual backups:** `~/Documents/Mimic-5-Backups/`
- **User configuration:** `~/.config/mimic5/config.toml`
- **Existing Vosk L-Graph model (reused automatically):** `~/.local/share/voxsplice/models/vosk-lgraph-en/vosk-model-en-us-0.22-lgraph`

## 2. How the Safe Upgrade Works (`scripts/upgrade_existing_install.sh`)

When you run `bash scripts/upgrade_existing_install.sh`:
1. **Running-instance check:** If Mimic-5 is running, the script requests a clean shutdown via the control socket and verifies that the process has exited before touching any files.
2. **Full pre-upgrade snapshot:** Copies `~/.local/share/mimic5/profiles` and `~/.config/mimic5` into `~/Documents/Mimic-5-Backups/PreUpgrade-v0.1.3-<timestamp>/` and runs `PRAGMA integrity_check` on every profile's `clips.db`, recording exact pre-upgrade clip and speaker counts in `clip-counts.json`.
3. **Offline code upgrade:** Installs the updated `mimic5` package into `~/.local/share/mimic5-venv` with `--no-deps --force-reinstall` so your installed Python packages and Vosk models are untouched.
4. **Non-destructive schema & metadata migration (`store.migrate_library()`):**
   - Creates a WAL-consistent SQLite backup before modifying `clips.db`.
   - Adds the `clips_text_speaker_quality` composite index and backfills any missing `rms_db` / `centroid` values without altering any clip IDs, speaker IDs, or encoded audio bytes.
   - Retains database rows even if an audio segment file is temporarily missing (`unavailable_clips`).
   - Verifies that post-migration clip counts and IDs match pre-migration counts 100%, and decodes representative clips from every audio format.
5. **Automatic rollback on failure:** If any step fails, the `ERR` trap automatically restores your profiles and configuration from `PreUpgrade-v0.1.3-<timestamp>`.

## 3. Manual Backup, Verification, Repair, and Restore Commands

Close Mimic-5 before running offline database maintenance commands:

```bash
# Create a verified .tar.gz backup archive
~/.local/share/mimic5-venv/bin/mimic5 bank backup "$HOME/Documents/Mimic-5-Backups"

# Verify a backup archive's SQLite integrity and audio segment completeness
~/.local/share/mimic5-venv/bin/mimic5 bank verify-backup "$HOME/Documents/Mimic-5-Backups/<backup-file>.tar.gz"

# Restore a backup archive (automatically saves a pre-restore safety snapshot first)
~/.local/share/mimic5-venv/bin/mimic5 bank restore "$HOME/Documents/Mimic-5-Backups/<backup-file>.tar.gz"

# Relink or recover missing audio segments from backup archives without deleting metadata
~/.local/share/mimic5-venv/bin/mimic5 bank repair "$HOME/Documents/Mimic-5-Backups"
```

## 4. Manual Rollback Procedure

If you ever want to manually revert to a pre-upgrade snapshot:

```bash
# 1. Stop Mimic-5 if running
~/.local/share/mimic5-venv/bin/mimic5 quit || true

# 2. Find your latest pre-upgrade backup folder
ls -dt "$HOME/Documents/Mimic-5-Backups"/PreUpgrade-* | head -1

# 3. Restore profiles and config from that folder
BACKUP_DIR="$(ls -dt "$HOME/Documents/Mimic-5-Backups"/PreUpgrade-* | head -1)"
rm -rf "${XDG_DATA_HOME:-$HOME/.local/share}/mimic5/profiles"
cp -a "$BACKUP_DIR/profiles" "${XDG_DATA_HOME:-$HOME/.local/share}/mimic5/"
cp -a "$BACKUP_DIR/mimic5-config/." "${XDG_CONFIG_HOME:-$HOME/.config}/mimic5/"
```
