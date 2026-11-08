"""The clip bank: a SQLite index plus an append-only, segmented audio log.

* ``clips.db``            - one row per clip (text, speaker, pitch, loudness, quality, adjacency ...)
* ``audio/seg-NNNNNN.bin`` - raw encoded samples (16 kHz PCM by default), 4 MiB per segment

Why not one WAV per clip? Thousands of tiny files hammer the filesystem while a
game is running. Why not BLOBs in SQLite? Eviction would fragment the database.
A log of segments gives O(1) appends, O(1) reads by (segment, offset), cheap
eviction (drop a segment) and cheap compaction (rewrite the survivors).

By default all distinct clips remain on disk until the user explicitly deletes them.
Optional Managed Storage policies restore automated pruning if explicitly configured.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
import inspect
import math
import os
from pathlib import Path
import shutil
import sqlite3
import tarfile
import tempfile
import threading
import time

import numpy as np

from mimic5.codec import FORMATS, AudioFormat, get_format, resample
from mimic5.config import Config, SpeakerCfg, StorageCfg, data_dir
from mimic5.slicer import ClipCandidate
from mimic5.speakers import Speaker, SpeakerBook

SEG_BYTES = 4 << 20
_FORMAT_BY_ID: dict[int, AudioFormat] = {f.fmt_id: f for f in FORMATS.values()}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS clips(
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, n_words INTEGER, utt_id INTEGER, w0 INTEGER, w1 INTEGER,
  seg INTEGER, off INTEGER, nbytes INTEGER, nsamp INTEGER, fmt INTEGER,
  speaker INTEGER, f0 REAL, rms_db REAL, centroid REAL, flat REAL,
  left_clean REAL, right_clean REAL, pre_gap_ms REAL, quality REAL, forced INTEGER DEFAULT 0,
  priority INTEGER DEFAULT 1, pinned INTEGER DEFAULT 0, created REAL, last_used REAL, uses INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS clips_text ON clips(text);
CREATE INDEX IF NOT EXISTS clips_speaker ON clips(speaker);
CREATE INDEX IF NOT EXISTS clips_text_speaker_quality ON clips(text, speaker, quality DESC);
CREATE TABLE IF NOT EXISTS speakers(
  id INTEGER PRIMARY KEY, label TEXT, feat BLOB, kind TEXT, n INTEGER, f0 REAL, pinned INTEGER, created REAL, last_seen REAL);
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
"""

_COLS = ("id,text,n_words,utt_id,w0,w1,seg,off,nbytes,nsamp,fmt,speaker,f0,rms_db,centroid,flat,left_clean,right_clean,"
         "pre_gap_ms,quality,forced,priority,pinned,created,last_used,uses")


def _safe_extractall(tf: tarfile.TarFile, dest: Path) -> None:
    for member in tf.getmembers():
        if member.name.startswith("/") or ".." in Path(member.name).parts:
            raise ValueError(f"Unsafe path in backup archive: {member.name}")
    if "filter" in inspect.signature(tf.extractall).parameters:
        tf.extractall(dest, filter="data")
    else:
        tf.extractall(dest)


@dataclass(slots=True)
class ClipRow:
    id: int
    text: str
    n_words: int
    utt_id: int
    w0: int
    w1: int
    seg: int
    off: int
    nbytes: int
    nsamp: int
    fmt: int
    speaker: int
    f0: float
    rms_db: float
    centroid: float
    flat: float
    left_clean: float
    right_clean: float
    pre_gap_ms: float
    quality: float
    forced: int
    priority: int
    pinned: int
    created: float
    last_used: float
    uses: int

    @property
    def rate(self) -> int:
        return _FORMAT_BY_ID[self.fmt].rate

    @property
    def seconds(self) -> float:
        return self.nsamp / self.rate


class ClipStore:
    def __init__(self, root: str | os.PathLike[str], cfg: StorageCfg | None = None, speaker_cfg: SpeakerCfg | None = None):
        self.root = Path(root)
        self.audio_dir = self.root / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or StorageCfg()
        sc = speaker_cfg or SpeakerCfg()
        self.book = SpeakerBook(sc.threshold, sc.max_speakers)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(self.root / "clips.db"), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(_SCHEMA)
        self.unavailable_clips: list[int] = []  # metadata retained for missing legacy audio segments
        self.unavailable_rows: dict[int, ClipRow] = {}
        self.rows: dict[int, ClipRow] = {}
        self.by_text: dict[str, list[int]] = {}
        self.version = 0  # bumps whenever the set of known texts changes
        self._touched: set[int] = set()
        self._dirty = 0
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        self._rf: dict[int, object] = {}
        self._wf = None
        self.seg_size: dict[int, int] = {}
        self.seg_live: dict[int, int] = {}
        self.active_seg = 0
        self.next_utt = 1
        self._last_speaker = 0
        self._last_speaker_t = 0.0
        self._load()

    @classmethod
    def for_config(cls, cfg: Config) -> ClipStore:
        return cls(cfg.profile_dir(), cfg.storage, cfg.speakers)

    # ------------------------------------------------------------------ loading & repair
    def _seg_path(self, seg: int) -> Path:
        return self.audio_dir / f"seg-{seg:06d}.bin"

    def _load(self) -> None:
        self.rows.clear()
        self.by_text.clear()
        self.unavailable_clips.clear()
        self.unavailable_rows.clear()
        self.seg_size.clear()
        for p in self.audio_dir.glob("seg-*.bin"):
            try:
                self.seg_size[int(p.stem.split("-")[1])] = p.stat().st_size
            except (ValueError, OSError):
                continue
        cur = self.db.execute(f"SELECT {_COLS} FROM clips")
        for t in cur.fetchall():
            r = ClipRow(*t)
            if (
                r.seg not in self.seg_size
                or r.off < 0
                or r.nbytes <= 0
                or r.off + r.nbytes > self.seg_size[r.seg]
                or r.fmt not in _FORMAT_BY_ID
            ):
                # Do not destroy database metadata when an audio segment goes
                # missing; restoring that segment from backup may recover it.
                self.unavailable_clips.append(r.id)
                self.unavailable_rows[r.id] = r
                continue
            self._index(r)
        for s in self.db.execute("SELECT id,label,feat,kind,n,f0,pinned,created,last_seen FROM speakers"):
            self.book.speakers[s[0]] = Speaker(
                s[0], s[1], np.frombuffer(s[2], np.float32).copy(), s[3], s[4], s[5], bool(s[6]), s[7], s[8]
            )
        self.book._next = max(self.book.speakers, default=0) + 1
        m = dict(self.db.execute("SELECT k,v FROM meta").fetchall())
        all_utts = [r.utt_id for r in self.rows.values()] + [r.utt_id for r in self.unavailable_rows.values()]
        self.next_utt = max(int(m.get("next_utt", 1)), max(all_utts, default=0) + 1)
        self.active_seg = max(self.seg_size, default=0)
        self.seg_live = {s: 0 for s in self.seg_size}
        for r in self.rows.values():
            self.seg_live[r.seg] = self.seg_live.get(r.seg, 0) + r.nbytes
        if self.rows:
            last = max(self.rows.values(), key=lambda r: r.created)
            self._last_speaker, self._last_speaker_t = last.speaker, last.created
        self.db.commit()

    def repair_missing_audio(self, search_paths: Iterable[str | os.PathLike[str]] | None = None) -> dict[str, int]:
        """Attempt to relink or restore missing audio segments without deleting any clip metadata."""
        with self._lock:
            needed_segs = {r.seg: max((u.off + u.nbytes for u in self.unavailable_rows.values() if u.seg == r.seg), default=0)
                           for r in self.unavailable_rows.values()}
            candidates: list[Path] = []
            if search_paths:
                for sp in search_paths:
                    p = Path(sp).expanduser()
                    if p.is_file() and p.name.endswith(".tar.gz"):
                        candidates.append(p)
                    elif p.is_dir():
                        candidates.extend(sorted(p.rglob("seg-*.bin")))
                        candidates.extend(sorted(p.rglob("*.tar.gz")))
            default_bkp = data_dir() / "backups" / self.root.name
            if default_bkp.is_dir():
                candidates.extend(sorted(default_bkp.glob("*.tar.gz"), reverse=True))

            for seg, min_bytes in needed_segs.items():
                dest = self._seg_path(seg)
                if dest.is_file() and dest.stat().st_size >= min_bytes:
                    continue
                seg_name = f"seg-{seg:06d}.bin"
                restored = False
                for cand in candidates:
                    if cand.name == seg_name and cand.is_file() and cand.stat().st_size >= min_bytes:
                        shutil.copy2(cand, dest)
                        restored = True
                        break
                    if cand.name.endswith(".tar.gz") and cand.is_file():
                        try:
                            with tarfile.open(cand, "r:gz") as tf:
                                member_name = f"audio/{seg_name}"
                                if member_name in tf.getnames():
                                    m = tf.getmember(member_name)
                                    if m.size >= min_bytes:
                                        fobj = tf.extractfile(m)
                                        if fobj is not None:
                                            dest.write_bytes(fobj.read())
                                            restored = True
                                            break
                        except Exception:
                            continue
                if restored:
                    self.seg_size[seg] = dest.stat().st_size

            # Re-evaluate unavailable rows
            recovered = 0
            for cid in list(self.unavailable_clips):
                r = self.unavailable_rows.get(cid)
                if r is None:
                    continue
                if (
                    r.seg in self.seg_size
                    and r.off >= 0
                    and r.nbytes > 0
                    and r.off + r.nbytes <= self.seg_size[r.seg]
                    and r.fmt in _FORMAT_BY_ID
                ):
                    self.unavailable_clips.remove(cid)
                    self.unavailable_rows.pop(cid, None)
                    self._index(r)
                    self.seg_live[r.seg] = self.seg_live.get(r.seg, 0) + r.nbytes
                    recovered += 1
            return {
                "recovered": recovered,
                "unavailable": len(self.unavailable_clips),
                "available": len(self.rows),
            }

    def migrate_library(self, backup_dir: str | os.PathLike[str] | None = None) -> dict[str, int]:
        """Non-destructive upgrade of existing SQLite bank and acoustic features with rollback safety.

        1. Creates a WAL-consistent SQLite backup before touching the database.
        2. Preserves clip IDs, speaker assignments, raw clip encoding (old mu-law + new PCM16),
           all recorded audio bytes, and every clip row (even if a segment is missing).
        3. Verifies row counts and representative audio decoding after migration; restores the
           snapshot automatically if any check fails.
        """
        from mimic5.dsp import db, rms, spectral_centroid

        with self._lock:
            self.flush()
            before = int(self.db.execute("SELECT count(*) FROM clips").fetchone()[0])
            before_ids = {int(r[0]) for r in self.db.execute("SELECT id FROM clips").fetchall()}
            safety_dir = Path(backup_dir).expanduser() if backup_dir else Path(tempfile.mkdtemp(prefix="mimic5-mig-"))
            safety_dir.mkdir(parents=True, exist_ok=True)
            safety_db = safety_dir / "clips.pre_migrate.db"
            with sqlite3.connect(safety_db) as bdb:
                self.db.backup(bdb)
                chk = bdb.execute("PRAGMA integrity_check").fetchone()[0]
                if chk != "ok":
                    raise RuntimeError(f"Pre-migration database integrity check failed: {chk}")

            try:
                self.db.execute(
                    "CREATE INDEX IF NOT EXISTS clips_text_speaker_quality ON clips(text, speaker, quality DESC)"
                )
                repaired = 0
                for row in self.rows.values():
                    bad_rms = not math.isfinite(row.rms_db) or row.rms_db < -130
                    bad_centre = not math.isfinite(row.centroid) or row.centroid <= 0
                    if not (bad_rms or bad_centre):
                        continue
                    audio = self.read(row)
                    if not audio.size:
                        continue
                    if bad_rms:
                        row.rms_db = db(rms(audio))
                    if bad_centre:
                        row.centroid = float(spectral_centroid(audio, row.rate))
                    self.db.execute(
                        "UPDATE clips SET rms_db=?, centroid=? WHERE id=?", (row.rms_db, row.centroid, row.id)
                    )
                    repaired += 1
                self.db.execute("PRAGMA user_version=3")
                self.flush()
                after = int(self.db.execute("SELECT count(*) FROM clips").fetchone()[0])
                after_ids = {int(r[0]) for r in self.db.execute("SELECT id FROM clips").fetchall()}
                if before != after or before_ids != after_ids:
                    raise RuntimeError(f"Migration changed clip rows ({before} -> {after})")
                # Verify representative clips from every present encoding format decode cleanly
                seen_fmts: set[int] = set()
                for row in self.rows.values():
                    if row.fmt not in seen_fmts:
                        samples = self.read(row)
                        if samples.size == 0 or not np.isfinite(samples).all():
                            raise RuntimeError(f"Post-migration decode verification failed for clip {row.id}")
                        seen_fmts.add(row.fmt)
            except BaseException:
                # Roll back to pre-migration snapshot
                with sqlite3.connect(safety_db) as bdb:
                    bdb.backup(self.db)
                self._load()
                raise
            finally:
                if backup_dir is None:
                    shutil.rmtree(safety_dir, ignore_errors=True)

            return {
                "before": before,
                "after": after,
                "repaired": repaired,
                "unavailable": len(self.unavailable_clips),
            }

    def _index(self, r: ClipRow) -> None:
        self.rows[r.id] = r
        lst = self.by_text.setdefault(r.text, [])
        if not lst:
            self.version += 1
        lst.append(r.id)

    def _unindex(self, r: ClipRow) -> None:
        self.rows.pop(r.id, None)
        lst = self.by_text.get(r.text, [])
        if r.id in lst:
            lst.remove(r.id)
        if not lst:
            self.by_text.pop(r.text, None)
            self.version += 1

    # ------------------------------------------------------------------ audio log
    def _open_active(self) -> None:
        if self._wf is not None and self.seg_size.get(self.active_seg, 0) < SEG_BYTES:
            return
        if self._wf is not None:
            self._wf.close()
            self._wf = None
        if self.active_seg == 0 or self.seg_size.get(self.active_seg, 0) >= SEG_BYTES:
            self.active_seg = max(self.seg_size, default=0) + 1
            self.seg_size[self.active_seg] = 0
            self.seg_live[self.active_seg] = 0
        self._wf = open(self._seg_path(self.active_seg), "ab")

    def _append(self, data: bytes) -> tuple[int, int]:
        self._open_active()
        if self.seg_size[self.active_seg] + len(data) > SEG_BYTES and self.seg_size[self.active_seg] > 0:
            self.seg_size[self.active_seg] = max(self.seg_size[self.active_seg], SEG_BYTES)  # seal
            self._open_active()
        off = self.seg_size[self.active_seg]
        self._wf.write(data)
        self._wf.flush()
        self.seg_size[self.active_seg] = off + len(data)
        return self.active_seg, off

    def _read_bytes(self, seg: int, off: int, n: int) -> bytes:
        f = self._rf.get(seg)
        if f is None:
            f = self._rf[seg] = open(self._seg_path(seg), "rb")
        f.seek(off)
        return f.read(n)

    def _drop_segment(self, seg: int) -> None:
        # Never drop a segment that is still referenced by an unindexed/unavailable row
        if any(r.seg == seg for r in self.unavailable_rows.values()):
            return
        f = self._rf.pop(seg, None)
        if f is not None:
            f.close()
        if seg == self.active_seg and self._wf is not None:
            self._wf.close()
            self._wf = None
        try:
            self._seg_path(seg).unlink()
        except OSError:
            pass
        self.seg_size.pop(seg, None)
        self.seg_live.pop(seg, None)

    # ------------------------------------------------------------------ speakers
    def assign_speaker(self, feat: np.ndarray, f0: float, kind: str = "mfcc") -> int:
        with self._lock:
            sid, created = self.book.assign(feat, f0, kind, time.time())
            if created or self.book.speakers[sid].n % 8 == 0:
                self._save_speakers()
            return sid

    def _save_speakers(self) -> None:
        for s in self.book.speakers.values():
            self.db.execute(
                "INSERT OR REPLACE INTO speakers VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    s.id,
                    s.label,
                    np.asarray(s.feat, np.float32).tobytes(),
                    s.kind,
                    s.n,
                    s.f0,
                    int(s.pinned),
                    s.created,
                    s.last_seen,
                ),
            )
        self._dirty += 1

    def speakers(self) -> list[Speaker]:
        with self._lock:
            return sorted(self.book.speakers.values(), key=lambda s: s.id)

    def clip_counts_by_speaker(self) -> dict[int, int]:
        with self._lock:
            out: dict[int, int] = {}
            for r in self.rows.values():
                out[r.speaker] = out.get(r.speaker, 0) + 1
            return out

    def last_speaker(self, within_s: float | None = None) -> int:
        with self._lock:
            if within_s is not None and time.time() - self._last_speaker_t > within_s:
                return 0
            return self._last_speaker

    def rename_speaker(self, sid: int, label: str) -> bool:
        with self._lock:
            s = self.book.get(sid)
            if not s:
                return False
            s.label = label.strip()[:40] or s.label
            self._save_speakers()
            return True

    def pin_speaker(self, sid: int, pinned: bool = True) -> int:
        """Lock (or unlock) every clip of a voice so it is never evicted. Returns how many clips were touched."""
        with self._lock:
            s = self.book.get(sid)
            if not s:
                return 0
            s.pinned = pinned
            n = 0
            for r in self.rows.values():
                if r.speaker == sid:
                    r.pinned = int(pinned)
                    self.db.execute("UPDATE clips SET pinned=? WHERE id=?", (int(pinned), r.id))
                    n += 1
            self._save_speakers()
            return n

    def forget_speaker(self, sid: int) -> int:
        with self._lock:
            ids = [r.id for r in self.rows.values() if r.speaker == sid]
            for i in ids:
                self._delete(self.rows[i])
            self.book.speakers.pop(sid, None)
            self.db.execute("DELETE FROM speakers WHERE id=?", (sid,))
            self._dirty += 1
            return len(ids)

    # ------------------------------------------------------------------ adding
    def new_utterance_id(self) -> int:
        with self._lock:
            u = self.next_utt
            self.next_utt += 1
            self.db.execute("INSERT OR REPLACE INTO meta VALUES('next_utt', ?)", (str(self.next_utt),))
            return u

    def _keep_score(self, quality: float, speaker: int, pinned: int, priority: int, others: set[int]) -> float:
        s = quality + (0.12 if speaker not in others else 0.0) + (0.3 if pinned else 0.0)
        if priority == 0:
            s -= 1.0  # starter-pack clips yield to anything real
        return s

    def add_clip(self, c: ClipCandidate, speaker: int, utt_id: int, priority: int = 1) -> int | None:
        """Store a clip unless Managed mode is configured with a positive slot limit and enough better variants exist."""
        with self._lock:
            slots = max(0, self.cfg.slots_per_text)
            existing = [self.rows[i] for i in self.by_text.get(c.text, ())]
            for e in existing:
                if e.utt_id == utt_id and e.w0 == c.w0 and e.w1 == c.w1:
                    return None
            victim: ClipRow | None = None
            if slots > 0 and len(existing) >= slots:
                others = {e.speaker for e in existing}
                scored = [
                    (self._keep_score(e.quality, e.speaker, e.pinned, e.priority, others - {e.speaker}), e)
                    for e in existing
                    if not e.pinned
                ]
                if not scored:
                    return None
                worst_score, worst = min(scored, key=lambda t: t[0])
                if self._keep_score(c.quality, speaker, 0, priority, others) <= worst_score:
                    return None
                victim = worst
            # Never sacrifice existing recordings when storage is almost full.
            # Refuse a new capture instead of filling the whole filesystem.
            if shutil.disk_usage(self.audio_dir).free < (64 << 20):
                raise OSError("Less than 64 MB disk space remains; recording stopped to protect saved voices")
            fmt = get_format(self.cfg.format)
            x = c.samples if fmt.rate == 16000 else resample(c.samples, 16000, fmt.rate)
            data = fmt.encode(x)
            seg, off = self._append(data)
            now = time.time()
            cur = self.db.execute(
                "INSERT INTO clips(text,n_words,utt_id,w0,w1,seg,off,nbytes,nsamp,fmt,speaker,f0,rms_db,centroid,flat,left_clean,"
                "right_clean,pre_gap_ms,quality,forced,priority,pinned,created,last_used,uses) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    c.text,
                    c.n_words,
                    utt_id,
                    c.w0,
                    c.w1,
                    seg,
                    off,
                    len(data),
                    x.size,
                    fmt.fmt_id,
                    speaker,
                    c.f0,
                    c.rms_db,
                    c.centroid,
                    c.flatness,
                    c.left_clean,
                    c.right_clean,
                    c.pre_gap_ms,
                    c.quality,
                    int(c.forced),
                    priority,
                    0,
                    now,
                    now,
                    0,
                ),
            )
            row = ClipRow(
                cur.lastrowid,
                c.text,
                c.n_words,
                utt_id,
                c.w0,
                c.w1,
                seg,
                off,
                len(data),
                x.size,
                fmt.fmt_id,
                speaker,
                c.f0,
                c.rms_db,
                c.centroid,
                c.flatness,
                c.left_clean,
                c.right_clean,
                c.pre_gap_ms,
                c.quality,
                int(c.forced),
                priority,
                0,
                now,
                now,
                0,
            )
            if victim is not None:
                self._delete(victim)
            self._index(row)
            self.seg_live[seg] = self.seg_live.get(seg, 0) + row.nbytes
            if priority:
                self._last_speaker, self._last_speaker_t = speaker, now
            self._dirty += 1
            if self._dirty >= 40:
                self.flush()
            if self.cap_bytes() > 0 and self.disk_bytes() > self.cap_bytes():
                self.enforce_cap()
            return row.id

    # ------------------------------------------------------------------ reading
    def lookup(self, text: str) -> list[ClipRow]:
        with self._lock:
            return [self.rows[i] for i in self.by_text.get(text, ())]

    def has(self, text: str) -> bool:
        return text in self.by_text

    def unigrams(self) -> set[str]:
        with self._lock:
            return {t for t in self.by_text if " " not in t}

    def texts(self) -> list[str]:
        with self._lock:
            return sorted(self.by_text)

    def read(self, row: ClipRow) -> np.ndarray:
        """Decoded float32 samples at the clip's storage rate."""
        with self._lock:
            hit = self._cache.get(row.id)
            if hit is not None:
                self._cache.move_to_end(row.id)
                return hit
            raw = self._read_bytes(row.seg, row.off, row.nbytes)
            x = _FORMAT_BY_ID[row.fmt].decode(raw)
            self._cache[row.id] = x
            self._cache_bytes += x.nbytes
            budget = self.cfg.cache_mb << 20
            while self._cache_bytes > budget and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.nbytes
            return x

    def touch(self, row: ClipRow) -> None:
        row.uses += 1
        row.last_used = time.time()
        self._touched.add(row.id)

    # ------------------------------------------------------------------ maintenance & cleanup
    def cap_bytes(self) -> int:
        return int(self.cfg.cap_mb) << 20

    def disk_bytes(self) -> int:
        return sum(self.seg_size.values())

    def live_bytes(self) -> int:
        return sum(r.nbytes for r in self.rows.values())

    def _delete(self, r: ClipRow) -> None:
        self._unindex(r)
        self.seg_live[r.seg] = max(0, self.seg_live.get(r.seg, 0) - r.nbytes)
        self.db.execute("DELETE FROM clips WHERE id=?", (r.id,))
        old = self._cache.pop(r.id, None)
        if old is not None:
            self._cache_bytes -= old.nbytes
        self._touched.discard(r.id)

    def delete_clip(self, clip_id: int) -> bool:
        with self._lock:
            r = self.rows.get(clip_id)
            if not r:
                return False
            self._delete(r)
            self._dirty += 1
            return True

    def delete_clips(self, clip_ids: Iterable[int]) -> int:
        with self._lock:
            n = 0
            for cid in list(clip_ids):
                r = self.rows.get(int(cid))
                if r is not None:
                    self._delete(r)
                    n += 1
            if n:
                self._dirty += 1
                self.flush()
            return n

    def sessions(self, limit: int = 100) -> list[dict]:
        """List capture sessions (grouped by utterance ID) for manual inspection or cleanup."""
        with self._lock:
            by_utt: dict[int, list[ClipRow]] = {}
            for r in self.rows.values():
                by_utt.setdefault(r.utt_id, []).append(r)
            out: list[dict] = []
            for utt_id, clips in sorted(by_utt.items(), key=lambda kv: -max(c.created for c in kv[1]))[:limit]:
                clips_sorted = sorted(clips, key=lambda c: (c.w0, c.n_words))
                single_words = [c.text for c in clips_sorted if c.n_words == 1 and not c.forced]
                preview = " ".join(single_words) if single_words else clips_sorted[0].text
                spk = clips_sorted[0].speaker
                lbl = self.book.get(spk).label if self.book.get(spk) else f"#{spk}"
                out.append({
                    "utt_id": utt_id,
                    "speaker": spk,
                    "speaker_label": lbl,
                    "clips": len(clips),
                    "text": preview,
                    "created": max(c.created for c in clips),
                    "pinned": any(c.pinned for c in clips),
                })
            return out

    def delete_session(self, utt_id: int, keep_pinned: bool = True) -> int:
        """Delete all clips captured from a specific utterance/session."""
        with self._lock:
            victims = [r for r in self.rows.values() if r.utt_id == utt_id and not (keep_pinned and r.pinned)]
            for r in victims:
                self._delete(r)
            if victims:
                self._dirty += 1
                self.flush()
            return len(victims)

    def pin_clip(self, clip_id: int, pinned: bool = True) -> bool:
        with self._lock:
            r = self.rows.get(clip_id)
            if not r:
                return False
            r.pinned = int(pinned)
            self.db.execute("UPDATE clips SET pinned=? WHERE id=?", (int(pinned), clip_id))
            self._dirty += 1
            return True

    def _value(self, r: ClipRow, now: float) -> float:
        age_h = max(0.0, now - max(r.last_used, r.created)) / 3600.0
        rarity = 1.0 / max(1, len(self.by_text.get(r.text, ())))
        return (0.5 + r.quality) * (1.0 + 0.3 * math.log1p(r.uses)) * (0.4 + rarity) * (0.5 + 1.0 / (1.0 + age_h / 6.0))

    def preview_cleanup(
        self,
        cap_mb: int | None = None,
        retention_days: int | None = None,
        slots_per_text: int | None = None,
    ) -> dict:
        """Dry-run preview of what Managed Storage mode would delete, without deleting anything."""
        with self._lock:
            cap = (self.cfg.cap_mb if cap_mb is None else int(cap_mb)) << 20
            days = self.cfg.retention_days if retention_days is None else int(retention_days)
            slots = self.cfg.slots_per_text if slots_per_text is None else int(slots_per_text)
            now = time.time()
            proposed: dict[int, tuple[ClipRow, str]] = {}

            if days > 0:
                cutoff = now - days * 86400
                for r in self.rows.values():
                    if not r.pinned and r.priority and max(r.created, r.last_used) < cutoff:
                        proposed[r.id] = (r, f"older than {days}d")

            if slots > 0:
                for _text, ids in self.by_text.items():
                    unpinned = [self.rows[i] for i in ids if i in self.rows and not self.rows[i].pinned and i not in proposed]
                    if len(unpinned) > slots:
                        others = {e.speaker for e in unpinned}
                        scored = sorted(
                            unpinned,
                            key=lambda e: self._keep_score(e.quality, e.speaker, e.pinned, e.priority, others - {e.speaker}),
                        )
                        for r in scored[: len(unpinned) - slots]:
                            proposed[r.id] = (r, f"exceeds {slots} variants/word")

            if cap > 0:
                remaining_bytes = sum(r.nbytes for r in self.rows.values() if r.id not in proposed)
                target = int(cap * 0.9)
                if remaining_bytes > cap:
                    cands = sorted(
                        (r for r in self.rows.values() if not r.pinned and r.priority and r.id not in proposed),
                        key=lambda r: self._value(r, now),
                    )
                    for r in cands:
                        if remaining_bytes <= target:
                            break
                        remaining_bytes -= r.nbytes
                        proposed[r.id] = (r, f"over {cap >> 20} MB cap")

            items = [
                {"id": r.id, "text": r.text, "speaker": r.speaker, "bytes": r.nbytes, "reason": why}
                for r, why in proposed.values()
            ]
            total_bytes = sum(x["bytes"] for x in items)
            return {
                "count": len(items),
                "bytes": total_bytes,
                "mb": round(total_bytes / 1048576, 2),
                "items": items[:50],
            }

    def expire(self) -> int:
        days = self.cfg.retention_days
        if days <= 0:
            return 0
        cutoff = time.time() - days * 86400
        with self._lock:
            old = [r for r in self.rows.values() if not r.pinned and r.priority and max(r.created, r.last_used) < cutoff]
            for r in old:
                self._delete(r)
            self._dirty += 1 if old else 0
            return len(old)

    def enforce_cap(self) -> None:
        """Evict lowest-value clips and compact segments until the bank fits (with 10% headroom)."""
        with self._lock:
            cap = self.cap_bytes()
            if cap <= 0:  # unlimited retention: never remove any clips for storage pressure
                return
            self._drop_empty_segments()
            if self.disk_bytes() <= cap:
                return
            now = time.time()
            target = int(cap * 0.9)
            victims = sorted(
                (r for r in self.rows.values() if not r.pinned and r.priority), key=lambda r: self._value(r, now)
            )
            live = self.live_bytes()
            for r in victims:
                if live <= target:
                    break
                live -= r.nbytes
                self._delete(r)
            self._drop_empty_segments()
            self._compact(limit=3)
            self._dirty += 1
            self.flush()

    def _drop_empty_segments(self) -> None:
        for seg in [s for s, live in self.seg_live.items() if live <= 0 and s != self.active_seg]:
            self._drop_segment(seg)

    def _compact(self, limit: int = 2) -> None:
        cap = self.cap_bytes()
        for _ in range(limit):
            cands = [
                (1.0 - self.seg_live.get(s, 0) / max(sz, 1), s)
                for s, sz in self.seg_size.items()
                if s != self.active_seg and sz > 0 and not any(u.seg == s for u in self.unavailable_rows.values())
            ]
            if not cands:
                return
            dead_ratio, seg = max(cands)
            if dead_ratio < 0.35 and (cap <= 0 or self.disk_bytes() <= cap):
                return
            for r in [r for r in self.rows.values() if r.seg == seg]:
                data = self._read_bytes(seg, r.off, r.nbytes)
                nseg, noff = self._append(data)
                self.seg_live[nseg] = self.seg_live.get(nseg, 0) + r.nbytes
                r.seg, r.off = nseg, noff
                self.db.execute("UPDATE clips SET seg=?, off=? WHERE id=?", (nseg, noff, r.id))
            self.seg_live[seg] = 0
            self._drop_segment(seg)

    def flush(self) -> None:
        with self._lock:
            if self._touched:
                self.db.executemany(
                    "UPDATE clips SET uses=?, last_used=? WHERE id=?",
                    [(self.rows[i].uses, self.rows[i].last_used, i) for i in self._touched if i in self.rows],
                )
                self._touched.clear()
            self.db.commit()
            self._dirty = 0

    def clear(self, keep_pinned: bool = True) -> int:
        with self._lock:
            victims = [r for r in self.rows.values() if not (keep_pinned and r.pinned)]
            for r in victims:
                self._delete(r)
            self._drop_empty_segments()
            self._compact(limit=50)
            self.flush()
            return len(victims)

    def close(self) -> None:
        with self._lock:
            self.flush()
            if self._wf is not None:
                self._wf.close()
                self._wf = None
            for f in self._rf.values():
                f.close()
            self._rf.clear()
            self.db.close()

    # ------------------------------------------------------------------ backups & restore
    def backup(self, destination: str | os.PathLike[str] | None = None, keep: int = 3) -> Path:
        """Create a consistent database + audio snapshot without changing the live clip bank.

        Writes to a temporary archive and atomically publishes it on success.
        A positive ``keep`` rotates old *backup archives*, never original clips.
        """
        with self._lock:
            self.flush()
            target = (
                Path(destination).expanduser()
                if destination is not None
                else data_dir() / "backups" / self.root.name
            )
            target.mkdir(parents=True, exist_ok=True)
            target = target.resolve()
            reserve = self.disk_bytes() + (self.root / "clips.db").stat().st_size + (64 << 20)
            if shutil.disk_usage(target).free < reserve:
                raise OSError("Not enough free space for a safe voice-bank backup; nothing was deleted")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            archive = target / f"mimic5-{self.root.name}-{stamp}.tar.gz"
            temporary = target / (archive.name + ".partial")
            try:
                with tempfile.TemporaryDirectory(prefix="mimic5-sqlite-") as tmp:
                    snapshot_db = Path(tmp) / "clips.db"
                    with sqlite3.connect(snapshot_db) as db:
                        self.db.backup(db)
                    with tarfile.open(temporary, "w:gz", compresslevel=1) as out:
                        out.add(snapshot_db, arcname="clips.db")
                        for segment in sorted(self.audio_dir.glob("seg-*.bin")):
                            out.add(segment, arcname=f"audio/{segment.name}")
                os.replace(temporary, archive)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
            if keep > 0:
                old = sorted(target.glob(f"mimic5-{self.root.name}-*.tar.gz"))
                for previous in old[:-keep]:
                    previous.unlink()
            return archive

    @staticmethod
    def verify_backup(archive_path: str | os.PathLike[str]) -> dict:
        """Verify that a backup `.tar.gz` archive contains a valid SQLite database and matching audio segments."""
        p = Path(archive_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Backup archive not found: {p}")
        with tempfile.TemporaryDirectory(prefix="mimic5-verify-") as tmp:
            tmp_dir = Path(tmp)
            with tarfile.open(p, "r:gz") as tf:
                names = tf.getnames()
                if "clips.db" not in names:
                    raise ValueError(f"{p.name}: missing clips.db")
                _safe_extractall(tf, tmp_dir)
            with sqlite3.connect(tmp_dir / "clips.db") as db:
                chk = db.execute("PRAGMA integrity_check").fetchone()[0]
                if chk != "ok":
                    raise ValueError(f"{p.name}: SQLite integrity check failed ({chk})")
                clips = int(db.execute("SELECT count(*) FROM clips").fetchone()[0])
                speakers = int(db.execute("SELECT count(*) FROM speakers").fetchone()[0])
            segs = list((tmp_dir / "audio").glob("seg-*.bin")) if (tmp_dir / "audio").is_dir() else []
            return {"ok": True, "archive": str(p), "clips": clips, "speakers": speakers, "segments": len(segs)}

    def restore_backup(self, archive_path: str | os.PathLike[str]) -> dict:
        """Validate a backup archive, take a safety snapshot, and restore clips.db + audio segments."""
        info = self.verify_backup(archive_path)
        with self._lock:
            self.flush()
            if self._wf is not None:
                self._wf.close()
                self._wf = None
            for f in self._rf.values():
                f.close()
            self._rf.clear()
            self._cache.clear()
            self._cache_bytes = 0
            with tempfile.TemporaryDirectory(prefix="mimic5-restore-") as tmp:
                tmp_dir = Path(tmp)
                with tarfile.open(Path(archive_path).expanduser(), "r:gz") as tf:
                    _safe_extractall(tf, tmp_dir)
                with sqlite3.connect(tmp_dir / "clips.db") as src_db:
                    src_db.backup(self.db)
                self.db.commit()
                if (tmp_dir / "audio").is_dir():
                    for seg_file in sorted((tmp_dir / "audio").glob("seg-*.bin")):
                        shutil.copy2(seg_file, self.audio_dir / seg_file.name)
            self._load()
            return {"restored_clips": len(self.rows), "speakers": len(self.book.speakers), **info}

    # ------------------------------------------------------------------ introspection
    def stats(self) -> dict:
        with self._lock:
            secs = sum(r.seconds for r in self.rows.values())
            return {
                "clips": len(self.rows),
                "unavailable_clips": len(self.unavailable_clips),
                "texts": len(self.by_text),
                "words": sum(1 for t in self.by_text if " " not in t),
                "phrases": sum(1 for t in self.by_text if " " in t),
                "speakers": len(self.book.speakers),
                "seconds": round(secs, 1),
                "live_mb": round(self.live_bytes() / 1048576, 2),
                "disk_mb": round(self.disk_bytes() / 1048576, 2),
                "cap_mb": self.cfg.cap_mb,
                "policy": self.cfg.policy,
                "pinned": sum(1 for r in self.rows.values() if r.pinned),
                "starter": sum(1 for r in self.rows.values() if r.priority == 0),
                "utterances": self.next_utt - 1,
                "format": self.cfg.format,
            }

    def search(self, query: str = "", limit: int = 200) -> list[ClipRow]:
        q = query.strip().lower()
        with self._lock:
            rows = [r for r in self.rows.values() if q in r.text] if q else list(self.rows.values())
            rows.sort(key=lambda r: (-r.created, r.text))
            return rows[:limit]

    def export_wav(self, row: ClipRow, path: str | os.PathLike[str], rate: int = 16000) -> Path:
        from mimic5.wavio import write_wav

        x = self.read(row)
        return write_wav(path, resample(x, row.rate, rate) if rate != row.rate else x, rate)
