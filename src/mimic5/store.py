"""The clip bank: a SQLite index plus an append-only, segmented audio log.

* ``clips.db``            - one row per clip (text, speaker, pitch, loudness, quality, adjacency ...)
* ``audio/seg-NNNNNN.bin`` - raw encoded samples (mu-law 12 kHz by default), 4 MiB per segment

Why not one WAV per clip? Thousands of tiny files hammer the filesystem while a
game is running. Why not BLOBs in SQLite? Eviction would fragment the database.
A log of segments gives O(1) appends, O(1) reads by (segment, offset), cheap
eviction (drop a segment) and cheap compaction (rewrite the survivors).

The bank never exceeds ``storage.cap_mb`` on disk: when it would, the
lowest-value unpinned clips are evicted and sparse segments are compacted.
"""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mimic5.codec import FORMATS, AudioFormat, get_format, resample
from mimic5.config import Config, SpeakerCfg, StorageCfg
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
CREATE TABLE IF NOT EXISTS speakers(
  id INTEGER PRIMARY KEY, label TEXT, feat BLOB, kind TEXT, n INTEGER, f0 REAL, pinned INTEGER, created REAL, last_seen REAL);
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
"""

_COLS = ("id,text,n_words,utt_id,w0,w1,seg,off,nbytes,nsamp,fmt,speaker,f0,rms_db,centroid,flat,left_clean,right_clean,"
         "pre_gap_ms,quality,forced,priority,pinned,created,last_used,uses")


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

    # ------------------------------------------------------------------ loading
    def _seg_path(self, seg: int) -> Path:
        return self.audio_dir / f"seg-{seg:06d}.bin"

    def _load(self) -> None:
        for p in self.audio_dir.glob("seg-*.bin"):
            try:
                self.seg_size[int(p.stem.split("-")[1])] = p.stat().st_size
            except (ValueError, OSError):
                continue
        cur = self.db.execute(f"SELECT {_COLS} FROM clips")
        bad: list[int] = []
        for t in cur.fetchall():
            r = ClipRow(*t)
            if r.seg not in self.seg_size or r.off + r.nbytes > self.seg_size[r.seg]:
                bad.append(r.id)  # crash left a row without its audio
                continue
            self._index(r)
        for i in bad:
            self.db.execute("DELETE FROM clips WHERE id=?", (i,))
        for s in self.db.execute("SELECT id,label,feat,kind,n,f0,pinned,created,last_seen FROM speakers"):
            self.book.speakers[s[0]] = Speaker(s[0], s[1], np.frombuffer(s[2], np.float32).copy(), s[3], s[4], s[5], bool(s[6]), s[7], s[8])
        self.book._next = max(self.book.speakers, default=0) + 1
        m = dict(self.db.execute("SELECT k,v FROM meta").fetchall())
        self.next_utt = max(int(m.get("next_utt", 1)), max((r.utt_id for r in self.rows.values()), default=0) + 1)
        self.active_seg = max(self.seg_size, default=0)
        self.seg_live = {s: 0 for s in self.seg_size}
        for r in self.rows.values():
            self.seg_live[r.seg] = self.seg_live.get(r.seg, 0) + r.nbytes
        if self.rows:
            last = max(self.rows.values(), key=lambda r: r.created)
            self._last_speaker, self._last_speaker_t = last.speaker, last.created
        self.db.commit()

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
            self.db.execute("INSERT OR REPLACE INTO speakers VALUES(?,?,?,?,?,?,?,?,?)",
                            (s.id, s.label, np.asarray(s.feat, np.float32).tobytes(), s.kind, s.n, s.f0, int(s.pinned), s.created, s.last_seen))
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
        """Store a clip unless the word already has enough *better* variants. Returns the new id, or None."""
        with self._lock:
            slots = max(1, self.cfg.slots_per_text)
            existing = [self.rows[i] for i in self.by_text.get(c.text, ())]
            for e in existing:
                if e.utt_id == utt_id and e.w0 == c.w0 and e.w1 == c.w1:
                    return None
            victim: ClipRow | None = None
            if len(existing) >= slots:
                others = {e.speaker for e in existing}
                scored = [(self._keep_score(e.quality, e.speaker, e.pinned, e.priority, others - {e.speaker}), e)
                          for e in existing if not e.pinned]
                if not scored:
                    return None
                worst_score, worst = min(scored, key=lambda t: t[0])
                if self._keep_score(c.quality, speaker, 0, priority, others) <= worst_score:
                    return None
                victim = worst
            fmt = get_format(self.cfg.format)
            x = c.samples if fmt.rate == 16000 else resample(c.samples, 16000, fmt.rate)
            data = fmt.encode(x)
            seg, off = self._append(data)
            now = time.time()
            cur = self.db.execute(
                "INSERT INTO clips(text,n_words,utt_id,w0,w1,seg,off,nbytes,nsamp,fmt,speaker,f0,rms_db,centroid,flat,left_clean,"
                "right_clean,pre_gap_ms,quality,forced,priority,pinned,created,last_used,uses) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (c.text, c.n_words, utt_id, c.w0, c.w1, seg, off, len(data), x.size, fmt.fmt_id, speaker, c.f0, c.rms_db,
                 c.centroid, c.flatness, c.left_clean, c.right_clean, c.pre_gap_ms, c.quality, int(c.forced), priority, 0, now, now, 0))
            row = ClipRow(cur.lastrowid, c.text, c.n_words, utt_id, c.w0, c.w1, seg, off, len(data), x.size, fmt.fmt_id, speaker, c.f0,
                          c.rms_db, c.centroid, c.flatness, c.left_clean, c.right_clean, c.pre_gap_ms, c.quality, int(c.forced),
                          priority, 0, now, now, 0)
            if victim is not None:
                self._delete(victim)
            self._index(row)
            self.seg_live[seg] = self.seg_live.get(seg, 0) + row.nbytes
            if priority:
                self._last_speaker, self._last_speaker_t = speaker, now
            self._dirty += 1
            if self._dirty >= 40:
                self.flush()
            if self.disk_bytes() > self.cap_bytes():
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

    # ------------------------------------------------------------------ maintenance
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
            self._drop_empty_segments()
            if self.disk_bytes() <= cap:
                return
            now = time.time()
            target = int(cap * 0.9)
            victims = sorted((r for r in self.rows.values() if not r.pinned and r.priority), key=lambda r: self._value(r, now))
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
            cands = [(1.0 - self.seg_live.get(s, 0) / max(sz, 1), s) for s, sz in self.seg_size.items() if s != self.active_seg and sz > 0]
            if not cands:
                return
            dead_ratio, seg = max(cands)
            if dead_ratio < 0.35 and self.disk_bytes() <= cap:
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
                self.db.executemany("UPDATE clips SET uses=?, last_used=? WHERE id=?",
                                    [(self.rows[i].uses, self.rows[i].last_used, i) for i in self._touched if i in self.rows])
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

    # ------------------------------------------------------------------ introspection
    def stats(self) -> dict:
        with self._lock:
            secs = sum(r.seconds for r in self.rows.values())
            return {
                "clips": len(self.rows),
                "texts": len(self.by_text),
                "words": sum(1 for t in self.by_text if " " not in t),
                "phrases": sum(1 for t in self.by_text if " " in t),
                "speakers": len(self.book.speakers),
                "seconds": round(secs, 1),
                "live_mb": round(self.live_bytes() / 1048576, 2),
                "disk_mb": round(self.disk_bytes() / 1048576, 2),
                "cap_mb": self.cfg.cap_mb,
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
