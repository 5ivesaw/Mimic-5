"""Regression tests for v0.1.3 permanent clip retention, managed preview, backups, instant Echo, smart matching, adaptive joins, and routing guards."""

from __future__ import annotations

import inspect
import sqlite3
import tarfile

from conftest import make_cand, tone
import numpy as np
import pytest

from mimic5.audio import VIRTUAL_SINK, VIRTUAL_SOURCE, AudioError, MemoryBackend, PulseBackend
from mimic5.config import AudioCfg, Config, PlannerCfg, StorageCfg
from mimic5.control import ControlServer, send
from mimic5.dsp import (
    clean_voice_clip,
    is_consonant_edge,
    phase_aligned_crossfade,
    polish_speech,
    smooth_word_edges,
)
from mimic5.engine import Engine
from mimic5.planner import Planner
from mimic5.slicer import ClipCandidate
from mimic5.store import ClipStore
from mimic5.voicegen import SR, VOICES, synth_utterance


def test_permanent_defaults():
    cfg = Config()
    assert cfg.storage.policy == "permanent"
    assert cfg.storage.cap_mb == 0
    assert cfg.storage.slots_per_text == 0
    assert cfg.storage.retention_days == 0
    assert cfg.storage.format == "pcm16k"
    assert cfg.audio.monitor_self is True
    assert cfg.audio.cooldown_ms >= 250
    assert cfg.planner.mode == "mimic"
    assert cfg.planner.mimic_strict is True
    assert cfg.planner.substitute is False
    assert cfg.planner.phonetic_fallback is True
    assert cfg.planner.skip_missing is False
    assert cfg.planner.candidates_per_span >= 20


def test_unlimited_variants_survive_restarts_and_janitor(tmp_path):
    s = ClipStore(tmp_path / "library", StorageCfg())
    for i in range(50):
        assert s.add_clip(make_cand("hello", quality=0.55 + (i % 4) / 10), speaker=1, utt_id=i + 1)
    for i in range(80):
        assert s.add_clip(make_cand(f"distinct{i}", quality=0.6), speaker=1, utt_id=200 + i)
    assert s.cap_bytes() == 0
    assert s.expire() == 0
    s.enforce_cap()
    assert len(s.lookup("hello")) == 50
    assert s.stats()["clips"] == 130
    s.close()
    restored = ClipStore(tmp_path / "library", StorageCfg())
    assert len(restored.lookup("hello")) == 50
    assert restored.stats()["clips"] == 130
    restored.close()


def test_backup_verify_and_restore(tmp_path):
    s = ClipStore(tmp_path / "library", StorageCfg())
    s.add_clip(make_cand("hello", quality=0.9), speaker=1, utt_id=1)
    s.add_clip(make_cand("world", quality=0.95), speaker=1, utt_id=2)
    archive = s.backup(tmp_path / "backup", keep=3)
    assert archive.exists()
    ver = s.verify_backup(archive)
    assert ver["ok"] is True and ver["clips"] == 2
    with tarfile.open(archive, "r:gz") as t:
        assert "clips.db" in t.getnames()
        assert any(n.startswith("audio/seg-") for n in t.getnames())
        if "filter" in inspect.signature(t.extractall).parameters:
            t.extractall(tmp_path / "restored", filter="data")
        else:
            t.extractall(tmp_path / "restored")
    with sqlite3.connect(tmp_path / "restored" / "clips.db") as db:
        assert db.execute("select count(*) from clips").fetchone()[0] == 2
    # Delete a clip and restore from archive
    s.clear(keep_pinned=False)
    assert s.stats()["clips"] == 0
    res = s.restore_backup(archive)
    assert res["restored_clips"] == 2
    assert set(s.texts()) == {"hello", "world"}
    s.close()


def test_preview_cleanup_and_session_deletion(tmp_path):
    s = ClipStore(tmp_path / "library", StorageCfg())
    for i in range(5):
        s.add_clip(make_cand("hello", quality=0.5 + i * 0.05, w0=i), speaker=1, utt_id=10)
    s.add_clip(make_cand("other", quality=0.8), speaker=1, utt_id=20)
    prev = s.preview_cleanup(slots_per_text=2)
    assert prev["count"] == 3
    # Dry-run preview must not delete anything!
    assert len(s.lookup("hello")) == 5
    sess = s.sessions()
    assert len(sess) == 2
    deleted = s.delete_session(10)
    assert deleted == 5 and not s.has("hello") and s.has("other")
    s.close()


def test_existing_finite_caps_still_respected_if_explicitly_configured(tmp_path):
    s = ClipStore(tmp_path / "library", StorageCfg(slots_per_text=2, cap_mb=100))
    for i in range(5):
        s.add_clip(make_cand("hello", quality=0.5 + i * 0.05), speaker=1, utt_id=i + 1)
    assert len(s.lookup("hello")) == 2
    s.close()


def test_latest_clip_saved_immediately_without_transcriber_and_echo_works(tmp_path):
    """When VAD finishes an utterance, latest_clip.wav is trimmed and saved BEFORE ASR runs."""
    cfg = Config()
    store = ClipStore(tmp_path / "bank", cfg.storage, cfg.speakers)
    eng = Engine(cfg, backend=MemoryBackend(cfg.audio), asr=None, store=store)
    eng.start(listen=False)
    try:
        speech, _ = synth_utterance(["hello", "there", "friend"], VOICES[0], gaps_ms=[320, 40], rng=np.random.default_rng(7))
        padded = np.concatenate([np.zeros(SR // 2, np.float32), speech, np.zeros(SR, np.float32)])
        for a in range(0, padded.size, 320):
            eng.feed(padded[a : a + 320])
        eng.flush_vad()
        assert eng.latest_clip_path.is_file()
        assert eng.last_clip_path.is_file()
        assert 0.3 < eng.latest_clip_duration < (padded.size / SR) - 0.5
        rep = eng.echo_last_clip(play=True)
        assert rep["ok"] is True and rep["duration"] > 0.3
        assert eng.echo_last() is True
        assert store.stats()["clips"] == 0
    finally:
        eng.close()


def test_planner_picks_best_acoustically_matching_variant(tmp_path):
    """If there is 'hey' and two variants of 'there', Planner chooses the 'there' that matches 'hey'."""
    s = ClipStore(tmp_path / "match", StorageCfg())
    s.book.assign(np.zeros(9, np.float32), 130.0, "mfcc")
    hey_x = tone(3200, 130.0, 0.3)
    hey_cand = ClipCandidate("hey", 0, 1, hey_x, 130.0, -20.0, 1100.0, 0.12, 0.9, 0.95, 0.95, 0.0, 0.88, False)
    s.add_clip(hey_cand, speaker=1, utt_id=1)

    bad_there = ClipCandidate("there", 2, 3, tone(5600, 245.0, 0.08), 245.0, -36.0, 550.0, 0.38, 0.8, 0.25, 0.4, 0.0, 0.88, True)
    id_bad = s.add_clip(bad_there, speaker=1, utt_id=2)

    good_there = ClipCandidate("there", 1, 2, tone(3300, 134.0, 0.28), 134.0, -21.0, 1150.0, 0.13, 0.9, 0.92, 0.92, 0.0, 0.86, False)
    id_good = s.add_clip(good_there, speaker=1, utt_id=3)

    assert id_bad != id_good
    p = Planner(s, PlannerCfg(mode="mimic", mimic_strict=True, seed=1)).plan("hey there")
    assert len(p.clips) == 2
    assert p.clips[1].clip.id == id_good
    s.close()


def test_self_broadcast_is_ignored_by_learner(tmp_path):
    """Mimic-5 must never re-learn its own broadcast sentence if echoed back through loopback."""
    cfg = Config()
    store = ClipStore(tmp_path / "sb", cfg.storage, cfg.speakers)
    eng = Engine(cfg, backend=MemoryBackend(cfg.audio), store=store)
    eng._record_broadcast("hello there my friend", 1.8)
    x, words = synth_utterance(["hello", "there", "my", "friend"], VOICES[0])
    rep = eng.learn(x, words=words, check_broadcast=True)
    assert rep.added == 0 and rep.reason == "ignored own broadcast"
    eng.close()


def test_self_capture_source_is_rejected_and_loopback_not_duplicated(monkeypatch):
    for bad_src in (VIRTUAL_SOURCE, VIRTUAL_SINK, f"{VIRTUAL_SINK}.monitor"):
        be = PulseBackend(AudioCfg(capture_source=bad_src))
        with pytest.raises(AudioError):
            be._source_for("loopback")

    calls = []

    def fake_run(cmd, timeout=6.0):
        calls.append(cmd)
        if cmd[:3] == ["pactl", "list", "short"]:
            return (
                f"10\tmodule-null-sink\tsink_name={VIRTUAL_SINK}\n"
                f"11\tmodule-remap-source\tsource_name={VIRTUAL_SOURCE}\n"
                f"12\tmodule-loopback\tsource={VIRTUAL_SINK}.monitor sink=alsa_output.pci\n"
            )
        if cmd[:2] == ["pactl", "get-default-sink"]:
            return "alsa_output.pci"
        return "99"

    monkeypatch.setattr("mimic5.audio._run", fake_run)
    be = PulseBackend(AudioCfg(monitor_self=True, create_virtual_devices=True))
    notes = be.setup()
    assert notes == []  # none of the 3 modules should be loaded a second time
    ver = be.verify_routing()
    assert ver["ok"] is True and ver["loopback_count"] == 1 and ver["self_capture_blocked"] is True


def test_adaptive_consonant_join_and_dsp_smoothing(tmp_path, engine):
    a = smooth_word_edges(tone(2400, 140.0, 0.4), SR, 8.0, 18.0, 0.3, 0.3)
    b = smooth_word_edges(tone(2400, 145.0, 0.4), SR, 8.0, 18.0, 0.3, 0.9)
    assert abs(float(a[0])) < 1e-4 and abs(float(a[-1])) < 1e-2
    joined = phase_aligned_crossfade(a, b, 240, max_shift=96)
    polished = polish_speech(joined, SR, presence=True)
    assert polished.size > 0 and float(np.max(np.abs(polished))) <= 0.951
    cleaned = clean_voice_clip(np.concatenate([np.zeros(4000, np.float32), a, np.zeros(6000, np.float32)]), SR)
    assert 0 < cleaned.size < a.size + 2000

    # High-frequency fricative burst at edge is detected as consonant edge
    rng = np.random.default_rng(42)
    fric = np.diff(rng.standard_normal(2401).astype(np.float32)) * 0.25
    assert is_consonant_edge(fric, SR, "left") is True

    srv = ControlServer(engine)
    srv.cfg.port = 0
    srv.start()
    port = srv._sock.getsockname()[1]
    try:
        from mimic5.config import ControlCfg
        rep = send(ControlCfg(port=port), "echo")
        assert rep["ok"] is True and rep["mode"] == "echo"
    finally:
        srv.stop()


def test_wsola_time_stretch_and_word_spacing_and_control(tmp_path, engine):
    """Verify pitch-preserving WSOLA slowdown, anti-rush word floor, stitched word spacing, and live UDP commands."""
    from mimic5.config import ControlCfg, SynthCfg
    from mimic5.dsp import pitch_track, time_stretch_wsola
    from mimic5.synth import render

    # 1. Pitch-preserving WSOLA time-stretch slows down audio without changing pitch
    src = tone(3200, 145.0, 0.35)
    slowed = time_stretch_wsola(src, SR, 0.65)
    sped = time_stretch_wsola(src, SR, 1.35)
    assert slowed.size > int(src.size * 1.35)
    assert sped.size < int(src.size * 0.82)
    f0_orig = pitch_track(src, SR).median_f0(0.0, 10.0)
    f0_slow = pitch_track(slowed, SR).median_f0(0.0, 10.0)
    assert abs(f0_orig - f0_slow) < 8.0

    # 2. Word spacing (gap_ms) and speed scaling in render()
    plan = engine.planner.plan("hello my friend")
    fast_audio = render(plan, engine.store, SynthCfg(speed=1.25, min_word_ms=0.0, gap_ms=0.0), SR)
    paced_audio = render(plan, engine.store, SynthCfg(speed=0.75, min_word_ms=240.0, gap_ms=120.0), SR)
    assert paced_audio.audio.size > int(fast_audio.audio.size * 1.45)

    # 3. UDP control server supports speed, wpm, and gap/space commands
    srv = ControlServer(engine)
    srv.cfg.port = 0
    srv.start()
    port = srv._sock.getsockname()[1]
    try:
        r_spd = send(ControlCfg(port=port), "speed 0.80")
        assert r_spd["ok"] is True and abs(r_spd["speed"] - 0.80) < 0.02
        r_wpm = send(ControlCfg(port=port), "wpm 110")
        assert r_wpm["ok"] is True and r_wpm["target_wpm"] == 110
        r_gap = send(ControlCfg(port=port), "gap 95")
        assert r_gap["ok"] is True and abs(r_gap["gap_ms"] - 95.0) < 0.5
    finally:
        srv.stop()
