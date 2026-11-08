# Changelog

## v0.1.3 — Selective Engineering Merge (Data Integrity + Multi-Tier Fallback + Adaptive Splicing + Instant Echo)

Mimic-5 v0.1.3 merges and improves the strongest engineering from both independent v0.1.2 implementations (`Archive A: fast-replay-permanent-bank` and `Archive B: permanent-voices`).

### 1. Database Preservation, Migration & Optional Managed Storage (`store.py`, `config.py`, `upgrade_existing_install.sh`)
- **Permanent Mode by Default (`storage.policy = "permanent"`):** Never expires clips by age (`retention_days = 0`), never evicts oldest clips (`cap_mb = 0`), and never overwrites variants of the same word (`slots_per_text = 0`).
- **Missing-Audio Metadata Protection & Repair:** Preserves SQLite rows (`unavailable_clips` / `unavailable_rows`) even if an `audio/seg-NNNNNN.bin` file is temporarily missing, prevents `_compact()` from dropping segments referenced by unavailable rows, and adds `store.repair_missing_audio()` (`mimic5 bank repair`) to relink or recover missing segment files from backups.
- **Non-Destructive `migrate_library()` with Automatic Rollback:** Creates a WAL-consistent SQLite backup before touching the database, verifies `PRAGMA integrity_check`, repairs any non-finite `rms_db` or `centroid` metadata without re-encoding audio bytes, verifies post-migration row counts and clip IDs, decodes representative clips from every audio format (`mulaw12k`, `pcm16k`, etc.), and rolls back automatically if any check fails.
- **Optional Managed Storage Mode with Dry-Run Preview:** Adds `store.preview_cleanup()` (`mimic5 bank preview-cleanup` and **Setup → Preview proposed deletions**) so users can inspect exactly which unpinned clips would be removed before enabling Managed limits, with explicit confirmation in the GUI.
- **Manual Session & Voice Cleanup + Backup Verification/Restore:** Adds `store.sessions()` / `store.delete_session()` (`mimic5 bank sessions` / `delete-session` and **Bank → Capture Sessions** tab), `store.verify_backup()` (`mimic5 bank verify-backup`), and `store.restore_backup()` (`mimic5 bank restore`).

### 2. Multi-Tier Missing-Word Fallback & Adaptive Speech Splicing (`lexicon.py`, `planner.py`, `synth.py`, `dsp.py`)
- **6-Tier Missing-Word Reconstruction Hierarchy:**
  1. Exact word or locked multi-word phrase clip
  2. Contraction expansion/contraction and exact homophones (`exact_equivalents`)
  3. Recoverable subword slice from a longer recorded word (`subword_sources` + `extract_subword_slice` at zero crossings)
  4. Compound syllable decomposition into two known recorded words (`syllable_decomposition`)
  5. Phoneme-skeleton match (`phoneme_key`)
  6. Closest acoustically pronounceable recorded word (`closest_recorded_sound`)
- **Accurate vs Approximate Toggle:** Switch between strict exact-only output and phonetic/subword approximation (`planner.phonetic_fallback`) directly from the **Say** or **Setup** page. Approximations are explicitly reported in `Plan.approximated` (`wanted ≈ played`).
- **7-Dimensional Sentence-Level Variant Selection:** Combines acoustic-bucket candidate pruning (`_prune`, up to 20 diverse candidates per span) with a 7-dimensional `_join` cost (natural contiguous utterance bonus, same-utterance room bonus, speaker continuity, F0 pitch jump in semitones, spectral centroid & flatness timbre match, RMS loudness match, speaking-rate match, and boundary seam cleanliness).
- **Adaptive Phoneme-Aware Joining:** Detects high-ZCR/high-centroid consonant/plosive/fricative edges (`is_consonant_edge`) and preserves their crisp attacks without smearing them across long crossfades; applies single phase-locked equal-power crossfades (`phase_aligned_crossfade`) on ragged voiced joins without double-fading; smooths word edges (`smooth_word_edges`) and applies subtle high-pass + presence clarity (`polish_speech`).

### 3. Instant `latest_clip.wav` Echo, L-Graph Reuse & Stage Latency Diagnostics (`engine.py`, `asr.py`, `vad.py`)
- **True Instant Echo Before ASR:** Immediately trims leading/trailing silence (`trim_latest_speech`) and compacts long internal pauses (`clean_voice_clip`) into `latest_clip.wav` (written atomically to both cache and profile paths) as soon as VAD completes an utterance — before Vosk transcription starts. Supports both `eng.echo_last()` and `eng.echo_last_clip()`, `mimic5 echo`, `Ctrl+E`, and GUI Echo buttons.
- **Existing Vosk L-Graph Model Priority & Persistent Recognizer:** Prioritizes `~/.local/share/voxsplice/models/vosk-lgraph-en/vosk-model-en-us-0.22-lgraph` first in `resolve_model_dir()`, reuses a persistent thread-safe `KaldiRecognizer` with `Reset()`, and pre-trims dead edge silence before Kaldi decoding while mapping word timestamps back accurately.
- **Per-Stage Latency Diagnostics:** Measures and exposes `speech_end_ms`, `echo_ready_ms`, `asr_ms`, `align_slice_ms`, `db_commit_ms`, `ui_refresh_ms`, `queued_utterances`, and `recognizing` in `mimic5 stats` and the **Home** page.

### 4. PipeWire / PulseAudio Routing & Self-Broadcast Protection (`audio.py`, `engine.py`, `gui/pages.py`)
- Rejects `mimic5_source`, `mimic5_mic`, and `mimic5_mic.monitor` as capture inputs so Mimic-5 can never record its own virtual microphone.
- Prevents duplicate `module-loopback` instances and provides `verify_routing()` diagnostics.
- Holds half-duplex capture muting across the full physical playback duration plus `320 ms` cooldown and blocks delayed acoustic echoes via `_is_self_broadcast()`.

### 5. High-Contrast GUI (`gui/theme.py`, `gui/window.py`, `gui/pages.py`, `gui/logic.py`)
- High-contrast Dark and Light palettes (WCAG AA/AAA verified) with `#pageHolder` scroll-area background styling.
- Live selection-preserving `BankPage` updates within 60 ms of learning a clip, plus a dedicated **Capture Sessions** tab, **Storage & Retention Policy** dry-run deletion preview, and live pipeline timing display.
