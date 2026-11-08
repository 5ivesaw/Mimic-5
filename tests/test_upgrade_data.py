"""The upgrade never erases old recordings or changes their encoded bytes."""

import sqlite3

from conftest import make_cand

from mimic5.config import StorageCfg
from mimic5.store import ClipStore


def test_mu_law_old_audio_and_new_pcm_survive(tmp_path):
    bank = tmp_path / "bank"
    old = ClipStore(bank, StorageCfg(format="mulaw12k"))
    assert old.add_clip(make_cand("hello"), 1, 1)
    clip_id = next(iter(old.rows))
    old_format = old.rows[clip_id].fmt
    old.close()
    old_audio = (bank / "audio" / "seg-000001.bin").read_bytes()
    updated = ClipStore(bank, StorageCfg(format="pcm16k", cap_mb=0, slots_per_text=0))
    result = updated.migrate_library()
    assert result["before"] == result["after"] == 1
    assert updated.rows[clip_id].fmt == old_format
    assert (bank / "audio" / "seg-000001.bin").read_bytes() == old_audio
    assert updated.read(updated.rows[clip_id]).size > 0
    assert updated.add_clip(make_cand("new"), 1, 2)
    assert updated.lookup("new")[0].fmt != old_format
    updated.close()
    again = ClipStore(bank, StorageCfg())
    assert set(again.texts()) == {"hello", "new"}
    again.close()


def test_missing_audio_segment_does_not_destroy_old_metadata_and_can_be_repaired(tmp_path):
    bank = tmp_path / "bank"
    old = ClipStore(bank, StorageCfg())
    old.add_clip(make_cand("restore later"), 1, 1)
    bkp = old.backup(tmp_path / "backups", keep=2)
    old.close()
    seg = bank / "audio" / "seg-000001.bin"
    seg.unlink()
    opened = ClipStore(bank, StorageCfg())
    assert opened.unavailable_clips
    result = opened.migrate_library()
    assert result["before"] == result["after"] == 1
    with sqlite3.connect(bank / "clips.db") as db:
        assert db.execute("SELECT count(*) FROM clips").fetchone()[0] == 1
    # Repair directly from the backup archive without deleting metadata
    rep = opened.repair_missing_audio([bkp])
    assert rep["recovered"] == 1 and rep["unavailable"] == 0
    assert len(opened.rows) == 1
    opened.close()
