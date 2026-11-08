"""VAD, slicer, clip store, planner, synthesiser."""

from __future__ import annotations

from conftest import make_cand
import numpy as np
import pytest

from mimic5.config import Config, PlannerCfg, StorageCfg
from mimic5.dsp import db
from mimic5.lexicon import Lexicon
from mimic5.planner import Planner
from mimic5.slicer import slice_utterance
from mimic5.store import SEG_BYTES, ClipStore
from mimic5.synth import render
from mimic5.vad import VadSegmenter
from mimic5.voicegen import SR, VOICES, WordStamp, make_lobby, synth_utterance


# ====================================================================== VAD
def _vad_run(audio, block):
    v = VadSegmenter(Config().vad)
    out = []
    for a in range(0, audio.size, block):
        out.extend(v.push(audio[a : a + block]))
    out.extend(v.flush())
    return out


def test_vad_silence_and_room_noise_make_nothing():
    rng = np.random.default_rng(0)
    room = np.cumsum(rng.standard_normal(SR * 5)).astype(np.float32)
    room = (room - np.convolve(room, np.ones(160) / 160, mode="same")) * 1e-3
    assert _vad_run(np.zeros(SR * 3, np.float32), 320) == []
    assert _vad_run(room, 320) == []


def test_vad_finds_each_utterance(lobby):
    got = _vad_run(lobby.audio, 320)
    assert abs(len(got) - len(lobby.utterances)) <= 1
    for (t0, t1, _, _), u in zip(lobby.utterances, got, strict=False):
        assert abs(u.t0 - t0) < 0.5 and abs(u.t0 + u.duration - t1) < 0.5


def test_vad_is_independent_of_block_size(lobby):
    a = _vad_run(lobby.audio, 160)
    b = _vad_run(lobby.audio, 1000)
    c = _vad_run(lobby.audio, 4096)
    assert len(a) == len(b) == len(c)


def test_vad_force_splits_endless_speech_at_a_quiet_moment():
    x, _ = synth_utterance(["hello", "my", "name", "is", "mike"] * 8, VOICES[0], gaps_ms=[10] * 39, rng=np.random.default_rng(3))
    cfg = Config().vad
    cfg.max_utt_s = 6.0
    v = VadSegmenter(cfg)
    out = []
    for a in range(0, x.size, 320):
        out.extend(v.push(x[a : a + 320]))
    out.extend(v.flush())
    assert len(out) >= 2 and all(u.duration <= 8.5 for u in out)


# ====================================================================== slicer
def _seams(words, gap, voice=0, seed=5, **kw):
    x, truth = synth_utterance(words, VOICES[voice], gaps_ms=[gap] * (len(words) - 1), rng=np.random.default_rng(seed))
    return slice_utterance(x, truth, Config().slicer, **kw), truth


@pytest.mark.parametrize("gap", [45, 90, 160])
def test_pauses_are_clean_cuts(gap):
    res, _ = _seams(["hello", "my", "name"], gap)
    assert all(s.clean for s in res.seams)
    assert {c.text for c in res.clips if not c.forced} == {"hello", "my", "name"}


@pytest.mark.parametrize("pair", [["hello", "are"], ["real", "is"], ["where", "is"], ["you", "are"]])
def test_flowing_words_are_locked_together(pair):
    res, _ = _seams(pair, 0)
    assert not res.seams[0].clean
    locked = [c for c in res.clips if c.n_words > 1]
    assert len(locked) == 1 and locked[0].text == " ".join(pair) and not locked[0].forced


def test_stop_consonant_closure_is_a_clean_cut_with_no_pause():
    res, _ = _seams(["cat", "dog"], 0)
    assert res.seams[0].clean and res.seams[0].depth < 0.25


def test_long_bleed_chains_are_capped():
    words = ["where", "is", "the", "real", "you", "are", "now"]
    res, _ = _seams(words, 0)
    cap = Config().slicer.max_chain
    assert all(c.n_words <= cap for c in res.clips)
    assert sum(1 for c in res.clips if c.n_words > 1) >= 1


def test_forced_cuts_can_be_switched_off():
    cfg = Config().slicer
    cfg.forced_cuts = False
    x, truth = synth_utterance(["hello", "are"], VOICES[0], gaps_ms=[0], rng=np.random.default_rng(5))
    res = slice_utterance(x, truth, cfg)
    assert [c.text for c in res.clips] == ["hello are"]
    cfg.forced_cuts = True
    res = slice_utterance(x, truth, cfg)
    assert {c.text for c in res.clips} == {"hello are", "hello", "are"}
    assert all(c.forced for c in res.clips if c.n_words == 1)


def test_clips_cover_the_audio_that_was_spoken():
    res, truth = _seams(["stop", "right", "there"], 90)
    for c in (c for c in res.clips if not c.forced):
        w = next(t for t in truth if t.word == c.text)
        assert c.start <= w.start + 0.03 and c.end >= w.end - 0.05  # nothing important cut off
        assert db(float(np.sqrt(np.mean(c.samples**2)))) > -40


def test_slicer_survives_timestamp_jitter(lobby):
    rng = np.random.default_rng(9)
    tot = ok = 0
    for t0, t1, _text, _ in lobby.utterances:
        x = lobby.audio[int(t0 * SR) : int(t1 * SR)]
        words = [
            WordStamp(w.word, max(0, w.start - t0 + rng.uniform(-0.03, 0.03)), w.end - t0 + rng.uniform(-0.03, 0.03), 1.0)
            for w, _ in lobby.truth
            if t0 - 0.01 <= w.start < t1
        ]
        res = slice_utterance(x, words, Config().slicer)
        have = {w for c in res.clips for w in c.text.split()}
        tot += len(words)
        ok += sum(1 for w in words if w.word in have)
    assert ok / tot > 0.95


def test_unknown_words_are_never_used_and_noise_is_rejected():
    rng = np.random.default_rng(4)
    voice, truth = synth_utterance(["hello", "friend"], VOICES[0], gaps_ms=[120], rng=rng)
    st = [WordStamp("[unk]", truth[0].start, truth[0].end, 1.0), truth[1]]
    res = slice_utterance(voice, st, Config().slicer)
    assert [c.text for c in res.clips] == ["friend"]
    boom = (rng.standard_normal(SR) * 0.3).astype(np.float32)
    res = slice_utterance(boom, [WordStamp("boom", 0.2, 0.8, 1.0)], Config().slicer)
    assert res.clips == [] and "noise" in res.rejected[0][1]


def test_low_confidence_words_are_dropped():
    x, truth = synth_utterance(["hello", "friend"], VOICES[0], gaps_ms=[120], rng=np.random.default_rng(4))
    truth[0].conf = 0.1
    res = slice_utterance(x, truth, Config().slicer, min_conf=0.45)
    assert [c.text for c in res.clips] == ["friend"]


# ====================================================================== store
def _store(tmp_path, **kw):
    # Legacy policies are explicitly opted into for tests of finite cap/pruning.
    cfg = StorageCfg(format="mulaw12k", slots_per_text=5, cap_mb=200)
    for key, value in kw.items():
        setattr(cfg, key, value)
    return ClipStore(tmp_path / "s", cfg)


def test_store_roundtrip_and_metadata(tmp_path):
    s = _store(tmp_path)
    c = make_cand("hello", 0.9, 4000, 180)
    i = s.add_clip(c, 1, s.new_utterance_id())
    row = s.lookup("hello")[0]
    assert row.id == i and row.rate == 12000 and row.nsamp == 3000 and row.nbytes == 3000
    x = s.read(row)
    ref = np.interp(np.arange(3000) * (16000 / 12000), np.arange(4000), c.samples)
    assert np.sqrt(np.mean((x - ref) ** 2)) < 0.03
    s.close()


def test_store_persists_across_restart(tmp_path):
    s = _store(tmp_path)
    s.assign_speaker(np.arange(9, dtype=np.float32), 120.0)
    for w in ("one", "two", "three"):
        s.add_clip(make_cand(w), 1, 1)
    s.rename_speaker(1, "alice")
    s.close()
    s2 = _store(tmp_path)
    assert s2.stats()["clips"] == 3 and s2.book.get(1).label == "alice"
    assert s2.read(s2.lookup("two")[0]).size == 2400
    assert s2.new_utterance_id() > 1
    s2.close()


def test_slot_policy_keeps_the_best_variants_and_diverse_voices(tmp_path):
    s = _store(tmp_path, slots_per_text=3)
    u = 0
    for q, spk in ((0.5, 1), (0.6, 1), (0.7, 1)):
        u += 1
        s.add_clip(make_cand("bro", q), spk, u)
    assert len(s.lookup("bro")) == 3
    assert s.add_clip(make_cand("bro", 0.4), 1, 10) is None  # worse than all, same voice: refused
    assert s.add_clip(make_cand("bro", 0.95), 1, 11) is not None  # better: replaces the worst
    assert sorted(round(r.quality, 2) for r in s.lookup("bro")) == [0.6, 0.7, 0.95]
    assert s.add_clip(make_cand("bro", 0.62), 2, 12) is not None  # a *new voice* beats a slightly better duplicate voice
    assert {r.speaker for r in s.lookup("bro")} == {1, 2}
    assert s.add_clip(make_cand("bro", 0.62), 2, 12) is None  # same utterance + position: duplicate
    s.close()


def test_hard_cap_is_never_exceeded_and_pinned_survives(tmp_path):
    s = _store(tmp_path, cap_mb=1)
    s.book.assign(np.zeros(9, np.float32), 100.0, "mfcc")
    s.book.assign(np.ones(9, np.float32) * 9, 220.0, "mfcc")
    keep = s.add_clip(make_cand("precious", 0.3, 8000), 2, 1)
    s.pin_clip(keep)
    for i in range(1, 700):  # ~700 distinct words x 6000 samples-at-12k = ~4 MB offered to a 1 MB bank
        s.add_clip(make_cand(f"word{i}", 0.5 + (i % 7) / 20, 8000, 150 + i % 90), 1, i + 10)
        assert s.disk_bytes() <= s.cap_bytes() + SEG_BYTES  # never more than one open segment over
    s.enforce_cap()
    assert s.disk_bytes() <= s.cap_bytes()
    assert s.lookup("precious") and s.lookup("precious")[0].pinned
    assert s.stats()["clips"] < 700
    first = s.lookup("precious")[0]
    assert s.read(first).size == 6000  # still decodable after compaction moves
    s.close()


def test_pinning_a_voice_locks_all_its_clips(tmp_path):
    s = _store(tmp_path, cap_mb=1)
    a = s.assign_speaker(np.zeros(9, np.float32), 100.0)
    b = s.assign_speaker(np.ones(9, np.float32) * 9, 220.0)
    assert a != b
    for i in range(20):
        s.add_clip(make_cand(f"mine{i}", 0.4, 8000), a, i)
    assert s.pin_speaker(a) == 20
    for i in range(600):
        s.add_clip(make_cand(f"other{i}", 0.9, 8000), b, 100 + i)
    s.enforce_cap()
    assert sum(1 for r in s.rows.values() if r.speaker == a) == 20
    assert s.forget_speaker(a) == 20 and not s.lookup("mine3")
    s.close()


def test_crash_recovery_drops_rows_whose_audio_is_gone(tmp_path):
    s = _store(tmp_path)
    for w in ("alpha", "beta", "gamma"):
        s.add_clip(make_cand(w), 1, 1 + len(w))
    s.flush()
    seg = s._seg_path(s.active_seg)
    s.close()
    size = seg.stat().st_size
    with open(seg, "r+b") as fh:
        fh.truncate(size - 1000)  # lose the tail of the last clip
    s2 = _store(tmp_path)
    assert s2.has("alpha") and s2.has("beta") and not s2.has("gamma")
    s2.close()


def test_clear_export_and_search(tmp_path):
    s = _store(tmp_path)
    for w in ("red", "green", "blue"):
        s.add_clip(make_cand(w), 1, 1 + len(w))
    assert [r.text for r in s.search("re")] == ["red", "green"] or {r.text for r in s.search("re")} == {"red", "green"}
    out = s.export_wav(s.lookup("red")[0], tmp_path / "x" / "red.wav")
    assert out.exists() and out.stat().st_size > 1000
    s.pin_clip(s.lookup("blue")[0].id)
    assert s.clear() == 2 and s.has("blue")
    s.close()


def test_retention_expires_old_unpinned_clips(tmp_path):
    s = _store(tmp_path, retention_days=1)
    s.add_clip(make_cand("old"), 1, 1)
    s.add_clip(make_cand("fresh"), 1, 2)
    s.rows[s.lookup("old")[0].id].created = 0.0
    s.rows[s.lookup("old")[0].id].last_used = 0.0
    assert s.expire() == 1 and s.has("fresh") and not s.has("old")
    s.close()


# ====================================================================== planner
def _bank(tmp_path, spec):
    """spec: list of (text, speaker, utt, w0, f0, quality)"""
    s = ClipStore(tmp_path / "p", StorageCfg(slots_per_text=8))
    for sid in {x[1] for x in spec}:
        s.book.speakers[sid] = __import__("mimic5.speakers", fromlist=["Speaker"]).Speaker(sid, f"v{sid}", np.zeros(9, np.float32), "mfcc")
    for text, spk, utt, w0, f0, q in spec:
        s.add_clip(make_cand(text, q, 3200, f0, w0=w0), spk, utt)
    return s


def _plan(store, text, mode=None, **cfgkw):
    # Original planner tests exercise opt-in semantic substitution and loose speaker matching.
    cfg = PlannerCfg(seed=1, mode="natural", mimic_strict=False, substitute=True, skip_missing=True, phonetic_fallback=False)
    for key, value in cfgkw.items():
        setattr(cfg, key, value)
    return Planner(store, cfg, Lexicon()).plan(text, mode)


def test_planner_prefers_a_locked_phrase_over_separate_words(tmp_path):
    s = _bank(tmp_path, [("hello my", 1, 1, 0, 150, 0.9), ("hello", 2, 2, 0, 150, 0.9), ("my", 2, 3, 0, 150, 0.9)])
    p = _plan(s, "hello my")
    assert [it.used for it in p.items] == ["hello my"] and p.coverage == 1.0


def test_consecutive_words_from_one_utterance_join_for_free(tmp_path):
    s = _bank(tmp_path, [("hello", 1, 7, 0, 150, 0.8), ("my", 1, 7, 1, 150, 0.8), ("hello", 2, 8, 0, 150, 0.95), ("my", 2, 9, 3, 150, 0.95)])
    p = _plan(s, "hello my")
    assert [it.clip.utt_id for it in p.clips] == [7, 7]


def test_substitutions_in_order_of_trust(tmp_path):
    s = _bank(tmp_path, [("i am", 1, 1, 0, 150, 0.9), ("too", 1, 2, 0, 150, 0.9), ("person", 1, 3, 0, 150, 0.9), ("walk", 1, 4, 0, 150, 0.9)])
    assert [(i.used, i.kind) for i in _plan(s, "im").items] == [("i am", "expand")]
    assert [(i.used, i.kind) for i in _plan(s, "two").items] == [("too", "homophone")]
    p = _plan(s, "human")
    assert p.items[0].used == "person" and p.items[0].kind == "synonym" and p.coverage == 0.0 and p.usable == 1.0
    assert _plan(s, "walking").items[0].used == "walk"
    p = _plan(s, "xyzzy")
    assert p.items[0].clip is None and p.missing == ["xyzzy"]
    p = _plan(s, "human", substitute=False)
    assert p.missing == ["human"]


def test_similarity_threshold_blocks_weak_substitutes(tmp_path):
    s = _bank(tmp_path, [("lol", 1, 1, 0, 150, 0.9)])
    assert _plan(s, "hello", min_similarity=0.95).missing == ["hello"]


def test_mimic_mode_targets_one_voice_and_strict_skips(tmp_path):
    spec = [("hello", 1, 1, 0, 120, 0.9), ("hello", 2, 2, 0, 200, 0.95), ("there", 2, 3, 0, 200, 0.95)]
    s = _bank(tmp_path, spec)
    cfg = PlannerCfg(seed=1, speaker="v1", mimic_strict=False, phonetic_fallback=False)
    p = Planner(s, cfg, Lexicon()).plan("hello there", "mimic")
    assert p.clips[0].clip.speaker == 1 and p.target_speaker == 1
    assert p.clips[1].clip.speaker == 2  # borrowed: v1 never said it
    cfg.mimic_strict = True
    p = Planner(s, cfg, Lexicon()).plan("hello there", "mimic")
    assert p.missing == ["there"]


def test_chaos_mode_alternates_voices(tmp_path):
    spec = [(w, v, 10 * v + i, 0, 100 + 40 * v, 0.9) for i, w in enumerate("a b c d".split()) for v in (1, 2, 3)]
    s = _bank(tmp_path, spec)
    p = _plan(s, "a b c d", "chaos")
    spk = [it.clip.speaker for it in p.clips]
    assert all(x != y for x, y in zip(spk, spk[1:], strict=False)) and len(set(spk)) >= 2


def test_low_and_high_modes_follow_pitch(tmp_path):
    spec = [(w, v, 10 * v + i, 0, f0, 0.9) for i, w in enumerate("one two three".split()) for v, f0 in ((1, 100), (2, 210))]
    s = _bank(tmp_path, spec)
    low = _plan(s, "one two three", "low")
    high = _plan(s, "one two three", "high")
    assert all(it.clip.f0 < 150 for it in low.clips)
    assert all(it.clip.f0 > 150 for it in high.clips)


def test_unknown_mode_falls_back_and_empty_text_is_safe(tmp_path):
    s = _bank(tmp_path, [("hi", 1, 1, 0, 150, 0.9)])
    assert _plan(s, "hi", "bogus").mode == "natural"
    assert _plan(s, "").items == [] and _plan(s, "!!!").items == []
    long = _plan(s, "hi " * 500)
    assert len(long.words) == 60


# ====================================================================== synth
def test_synth_normalises_loudness_and_never_clips(tmp_path):
    s = ClipStore(tmp_path / "y", StorageCfg())
    s.add_clip(make_cand("quiet", 0.9, 4000, 150, amp=0.06), 1, 1)
    s.add_clip(make_cand("loud", 0.9, 4000, 160, amp=0.9), 1, 2)
    cfg = Config()
    p = Planner(s, cfg.planner).plan("quiet loud")
    r = render(p, s, cfg.synth, 48000)
    a = r.audio
    assert a.size > 0 and np.abs(a).max() <= 0.951 and np.isfinite(a).all()
    segs = r.segments
    lv = [db(float(np.sqrt(np.mean(a[int(x0 * 48000) : int(x1 * 48000)] ** 2)))) for x0, x1, _, _ in segs]
    assert abs(lv[0] - lv[1]) < 4.0  # a whisper and a shout come out at about the same level
    assert [t for _, _, t, _ in segs] == ["quiet", "loud"]
    s.close()


def test_synth_duration_matches_clips_and_empty_plan_is_silent(tmp_path):
    s = ClipStore(tmp_path / "y", StorageCfg())
    s.add_clip(make_cand("one", 0.9, 8000), 1, 1)
    cfg = Config()
    r = render(Planner(s, cfg.planner).plan("one"), s, cfg.synth, 16000)
    assert abs(r.duration - (0.5 + (cfg.synth.lead_ms + cfg.synth.tail_ms) / 1000)) < 0.03
    cfg.planner.phonetic_fallback = False  # old strict-empty behavior is still supported
    empty = render(Planner(s, cfg.planner).plan("nothing known"), s, cfg.synth, 16000)
    assert empty.audio.size == 0 and empty.duration == 0.0
    s.close()


def test_a_whole_lobby_sentence_sounds_plausible(engine):
    engine.cfg.planner.mode = "natural"  # this benchmark intentionally allows mixing voices
    engine.cfg.planner.mimic_strict = False
    r = engine.say("hello i am really human", play=False)
    assert r.plan.usable == 1.0
    a = r.rendered.audio
    assert 0.8 < r.duration < 4.0 and float(np.sqrt(np.mean(a**2))) > 0.01
    assert r.total_ms < 400


def test_lobby_generation_is_deterministic():
    a, b = make_lobby(seed=3), make_lobby(seed=3)
    assert np.array_equal(a.audio, b.audio) and a.utterances == b.utterances
