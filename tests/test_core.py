"""Codec, DSP, lexicon, config, wav I/O, aligner."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from conftest import tone

from mimic5 import codec, dsp
from mimic5.align import STARTER_WORDS, align_words, syllables
from mimic5.config import Config, default_config_path, dump_toml
from mimic5.lexicon import Lexicon, canon, number_to_words, sound_key, tokenize
from mimic5.voicegen import VOICES, synth_utterance
from mimic5.wavio import read_audio, read_wav, write_wav

SR = 16000


# ------------------------------------------------------------------ codec
def test_mulaw_table_is_g711():
    assert codec.MULAW_DECODE.max() == 32124 and codec.MULAW_DECODE.min() == -32124
    assert codec.MULAW_DECODE[0xFF] == 0 and codec.MULAW_DECODE[0x7F] == 0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_mulaw_decode_matches_ffmpeg():
    codes = bytes(range(256))
    out = subprocess.run(["ffmpeg", "-v", "error", "-f", "mulaw", "-ar", "8000", "-ac", "1", "-i", "-", "-f", "s16le", "-"],
                         input=codes, capture_output=True, check=True).stdout
    ref = np.frombuffer(out, "<i2").astype(np.int32)
    ours = codec.MULAW_DECODE.astype(np.int32)
    assert np.max(np.abs(ref - ours)) <= 4  # ffmpeg keeps 14-bit precision; ours is the exact table


def test_mulaw_roundtrip_snr():
    x = tone(16000, 180, 0.6)
    y = codec.mulaw_decode(codec.mulaw_encode(x))
    snr = 10 * np.log10(np.mean(x**2) / np.mean((x - y) ** 2))
    assert snr > 30


def test_mulaw_is_one_byte_per_sample():
    f = codec.get_format("mulaw12k")
    assert len(f.encode(np.zeros(12000, np.float32))) == 12000
    assert f.bytes_per_second == 12000
    with pytest.raises(ValueError):
        codec.get_format("nope")


@pytest.mark.parametrize("sr_in,sr_out", [(16000, 12000), (16000, 48000), (12000, 48000), (44100, 16000), (48000, 16000)])
def test_resample_preserves_tone_and_length(sr_in, sr_out):
    t = np.arange(sr_in) / sr_in
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y = codec.resample(x, sr_in, sr_out)
    assert abs(y.size - sr_out) <= 2
    spec = np.abs(np.fft.rfft(y * np.hanning(y.size)))
    peak_hz = np.argmax(spec) * sr_out / y.size
    assert abs(peak_hz - 440) < 3
    assert abs(np.sqrt(np.mean(y[500:-500] ** 2)) - 0.3535) < 0.02


def test_stream_resampler_matches_one_shot():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(12345).astype(np.float32) * 0.1
    ref = codec.resample(x, 48000, 16000)
    rs = codec.StreamResampler(48000, 16000)
    parts = [rs.process(x[i : i + 777]) for i in range(0, x.size, 777)] + [rs.flush()]
    got = np.concatenate(parts)
    n = min(ref.size, got.size) - 10
    assert np.max(np.abs(ref[:n] - got[:n])) < 1e-4


# ------------------------------------------------------------------ dsp
@pytest.mark.parametrize("f0", [95.0, 140.0, 220.0, 330.0])
def test_yin_tracks_pitch(f0):
    p = dsp.pitch_track(tone(SR, f0, 0.4))
    est = p.median_f0(0.1, 0.9)
    assert abs(est - f0) / f0 < 0.03
    assert p.voiced_ratio(0.1, 0.9) > 0.9


def test_yin_ignores_noise():
    rng = np.random.default_rng(1)
    p = dsp.pitch_track((rng.standard_normal(SR) * 0.1).astype(np.float32))
    assert p.voiced_ratio(0.0, 1.0) < 0.25


def test_flatness_separates_voice_from_noise():
    rng = np.random.default_rng(2)
    noise = (rng.standard_normal(SR) * 0.2).astype(np.float32)
    assert dsp.spectral_flatness(noise, SR) > 0.5
    assert dsp.spectral_flatness(tone(SR, 150, 0.3), SR) < 0.3


def test_envelope_follows_amplitude():
    x = np.concatenate([np.zeros(SR // 2), tone(SR // 2, 200, 0.5)]).astype(np.float32)
    e = dsp.envelope(x, SR)
    assert e.rms[: e.index(0.4)].max() < 0.01
    assert e.rms[e.index(0.75)] > 0.05


def test_crossfade_length_and_energy():
    a, b = tone(2000, 200), tone(2000, 300)
    y = dsp.crossfade_concat(a, b, 200)
    assert y.size == a.size + b.size - 200
    assert dsp.crossfade_concat(a, b, 0).size == a.size + b.size


# ------------------------------------------------------------------ lexicon
def test_tokenize_normalises():
    assert tokenize("I'm just a REAL human!") == ["im", "just", "a", "real", "human"]
    assert tokenize("don’t stop") == ["dont", "stop"]
    assert tokenize("R&B 42") == ["r", "and", "b", "forty", "two"]
    assert tokenize("") == [] and tokenize("!!!") == []
    assert canon("It's") == "its"


def test_number_words():
    assert number_to_words(0) == ["zero"]
    assert number_to_words(113) == ["one", "hundred", "thirteen"]
    assert number_to_words(2025) == ["two", "thousand", "twenty", "five"]
    assert tokenize("12345678901") == ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "zero", "one"]


def test_alternatives_cover_contractions_homophones_synonyms():
    lex = Lexicon()
    kinds = {k for _, _, k in lex.alternatives("im")}
    assert "expand" in kinds
    assert ("im", 0.93, "contract") in lex.alternatives("i am")
    assert any(t == "too" for t, _, _ in lex.alternatives("two"))
    assert any(t in ("person", "guy") for t, _, _ in lex.alternatives("human"))
    assert lex.alternatives("qwertyuiop") == []


def test_neighbors_use_only_words_in_the_bank():
    lex = Lexicon()
    vocab = {"walk", "person", "rack"}
    got = {w for w, _, _ in lex.neighbors("walking", vocab, version=1)}
    assert "walk" in got
    got = {w for w, _, _ in lex.neighbors("wreck", vocab, version=1)}
    assert "rack" in got and "person" not in got


def test_sound_key():
    assert sound_key("knight") == sound_key("night")
    assert sound_key("phone") == sound_key("fone")
    assert sound_key("cat") != sound_key("dog")


# ------------------------------------------------------------------ config
def test_config_roundtrip(tmp_path):
    c = Config()
    c.storage.cap_mb = 150
    c.planner.mode = "chaos"
    p = c.save(tmp_path / "c.toml")
    c2 = Config.load(p)
    assert c2.storage.cap_mb == 150 and c2.planner.mode == "chaos"
    assert dump_toml(c2) == dump_toml(c)


def test_config_bad_values_never_brick(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[storage]\ncap_mb = "lots"\nnonsense = 1\n[nope]\nx = 1\n')
    c = Config.load(p)
    assert c.storage.cap_mb == 200
    warns = Config().apply({"storage": {"cap_mb": "lots", "nonsense": 1}, "nope": {"x": 1}})
    assert len(warns) == 3
    p.write_text("this is [not toml")
    assert Config.load(p).storage.cap_mb == 200


def test_paths_follow_home_override(tmp_path):
    assert str(default_config_path()).startswith(str(tmp_path))
    d = Config().profile_dir()
    assert d.is_dir() and str(d).startswith(str(tmp_path))
    c = Config()
    c.general.profile = "../../evil name!"
    assert ".." not in c.profile_dir().name


# ------------------------------------------------------------------ wav + align
def test_wav_roundtrip(tmp_path):
    x = tone(8000, 300, 0.5)
    p = write_wav(tmp_path / "a" / "x.wav", x, SR)
    y, sr = read_wav(p)
    assert sr == SR and np.max(np.abs(x[: y.size] - y)) < 1e-3
    z = read_audio(p, 8000)
    assert abs(z.size - 4000) <= 2


def test_syllables():
    assert [syllables(w) for w in ("the", "hello", "human", "takes", "banana", "wanted")] == [1, 2, 2, 1, 3, 2]


def test_align_pause_separated_words_exactly():
    words = ["hello", "my", "name", "is", "mike"]
    x, truth = synth_utterance(words, VOICES[0], gaps_ms=[120] * 4, rng=np.random.default_rng(1))
    st = align_words(x, words)
    assert [s.word for s in st] == words
    for s, t in zip(st, truth, strict=True):
        assert abs(s.start - t.start) < 0.06 and abs(s.end - t.end) < 0.06


def test_align_fast_speech_is_monotonic_and_complete():
    words = ["where", "is", "the", "real", "thing"]
    x, _ = synth_utterance(words, VOICES[1], gaps_ms=[0] * 4, rng=np.random.default_rng(2))
    st = align_words(x, words)
    assert [s.word for s in st] == words
    assert all(a.start < a.end for a in st)
    assert all(a.end <= b.start + 1e-6 for a, b in zip(st, st[1:], strict=False))
    assert align_words(np.zeros(SR, np.float32), words) == []


def test_starter_words_are_sane():
    assert len(STARTER_WORDS) > 100 and "the" in STARTER_WORDS and len(set(STARTER_WORDS)) > 0.95 * len(STARTER_WORDS)
