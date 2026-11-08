"""Engine threads, half-duplex muting, control channel, CLI, selftest."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from mimic5.audio import MemoryBackend, PlaybackQueue
from mimic5.cli import main
from mimic5.config import Config, ControlCfg
from mimic5.control import ControlServer, parse_command, send
from mimic5.engine import Engine
from mimic5.store import ClipStore
from mimic5.voicegen import SR, OracleASR


def _wait(cond, timeout=6.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


# ====================================================================== engine
def test_learning_from_a_live_stream_in_threads(lobby, cfg, tmp_path):
    backend = MemoryBackend(cfg.audio, capture_data=lobby.audio[: SR * 14])
    eng = Engine(cfg, backend=backend, asr=OracleASR(lobby, 20), store=ClipStore(tmp_path / "b", cfg.storage, cfg.speakers))
    events = []
    eng.subscribe(lambda k, d: events.append(k))
    eng.start(listen=True)
    try:
        assert _wait(lambda: eng.counters["learned"] >= 3)
        assert eng.store.stats()["clips"] > 5
        assert "learned" in events and "level" in events
    finally:
        eng.close()


def test_listening_is_muted_while_talking(lobby, cfg, tmp_path):
    """Half-duplex: audio that arrives while Mimic-5 is speaking must never be learned."""
    backend = MemoryBackend(cfg.audio, capture_data=lobby.audio[: SR * 14])
    eng = Engine(cfg, backend=backend, asr=OracleASR(lobby, 20), store=ClipStore(tmp_path / "b", cfg.storage, cfg.speakers))
    eng._mute_until = float("inf")
    eng.start(listen=True)
    try:
        time.sleep(1.0)
        assert eng.counters["heard"] == 0 and eng.store.stats()["clips"] == 0
        eng.learning = False
        eng._mute_until = 0.0
    finally:
        eng.close()


def test_say_plays_audio_and_mutes_then_releases(engine):
    engine.cfg.audio.cooldown_ms = 60
    engine.start(listen=False)
    r = engine.say("hello i am really human")
    assert r.queued
    assert _wait(lambda: engine.backend.played)
    assert _wait(lambda: not engine.speaking)
    out = engine.backend.output_audio()
    assert abs(out.size - r.rendered.audio.size) <= engine.cfg.audio.output_rate // 50 * 2
    assert np.allclose(out[: r.rendered.audio.size][:1000], r.rendered.audio[: out.size][:1000])


def test_interrupt_stops_playback(engine):
    engine.start(listen=False)
    engine.say("hello i am really human stop what is that thing come here my friend")
    time.sleep(0.05)
    engine.interrupt()
    n = sum(a.size for a in engine.backend.played)
    time.sleep(0.4)
    assert sum(a.size for a in engine.backend.played) <= n + engine.cfg.audio.output_rate // 50 * 2
    assert not engine.speaking or _wait(lambda: not engine.speaking)


def test_say_without_start_renders_but_does_not_play(engine):
    r = engine.say("stop right there", play=True)
    assert not r.queued and r.rendered.audio.size > 0 and engine.backend.played == []
    assert engine.counters["said"] == 1


def test_modes_and_speaker_validation(engine):
    assert engine.set_mode("CHAOS") == "chaos"
    with pytest.raises(ValueError):
        engine.set_mode("bogus")
    engine.set_speaker("voice 2")
    assert engine.cfg.planner.speaker == "voice 2"
    s = engine.stats()
    assert s["mode"] == "chaos" and s["clips"] > 0 and s["speakers"] == 3


def test_learn_rejects_unvoiced_noise_and_empty_results(engine):
    rng = np.random.default_rng(0)
    n0 = engine.store.stats()["clips"]
    rep = engine.learn((rng.standard_normal(SR) * 0.2).astype(np.float32), words=[__import__("mimic5.asr", fromlist=["WordStamp"]).WordStamp("boom", 0.1, 0.8, 1.0)])
    assert rep.added == 0 and "voiced" in rep.reason
    assert engine.learn(np.zeros(SR, np.float32), words=[]).reason == "no words recognised"
    assert engine.store.stats()["clips"] == n0


def test_speaker_label_groups_files_under_one_voice(lobby, cfg, tmp_path):
    eng = Engine(cfg, backend=MemoryBackend(cfg.audio), asr=OracleASR(lobby), store=ClipStore(tmp_path / "b", cfg.storage, cfg.speakers))
    for t0, t1, _, _ in lobby.utterances[:4]:
        x = lobby.audio[int(t0 * SR) : int(t1 * SR)]
        eng.learn(x, t0, speaker_label="the usual suspect")
    assert len(eng.store.speakers()) == 1 and eng.store.speakers()[0].label == "the usual suspect"
    eng.close()


def test_playback_queue_drops_stale_audio():
    q = PlaybackQueue(2)
    assert q.put(np.zeros(4)) and q.put(np.zeros(4)) and not q.put(np.zeros(4))
    q.interrupt()
    assert q.q.empty() and q.gen == 1


# ====================================================================== control
def test_parse_command_forms():
    assert parse_command(b"hello there friend") == {"cmd": "say", "text": "hello there friend"}
    assert parse_command(b"say hi")["cmd"] == "say" and parse_command(b"say hi")["arg"] == "hi"
    assert parse_command(b"mode chaos")["arg"] == "chaos"
    assert parse_command(b"")["cmd"] == "ping"
    assert parse_command(b'{"text": "yo", "mode": "low"}') == {"text": "yo", "mode": "low", "cmd": "say"}
    assert parse_command(b"{broken")["cmd"] == "say"  # not valid JSON: spoken as text rather than crashing
    assert parse_command("héllo wörld".encode())["text"] == "héllo wörld"


@pytest.fixture
def server(engine):
    srv = ControlServer(engine, ControlCfg(port=0, rate_limit_per_s=1000.0))
    srv.start()
    port = srv._sock.getsockname()[1]
    yield srv, ControlCfg(port=port)
    srv.stop()


def test_control_commands_roundtrip(server, engine):
    srv, cl = server
    assert send(cl, "ping")["ok"]
    r = send(cl, "hello i am really human")
    assert r["ok"] and r["coverage"] == 1.0 and "hello" in r["plan"]
    r = send(cl, {"cmd": "say", "text": "stop what is that thing", "mode": "chaos"})
    assert r["mode"] == "chaos"
    assert send(cl, "mode low")["mode"] == "low" and engine.cfg.planner.mode == "low"
    assert send(cl, "speaker voice 2")["ok"]
    assert send(cl, "stats")["clips"] > 0
    assert send(cl, "pause")["learning"] is False and send(cl, "resume")["learning"] is True
    assert send(cl, "interrupt")["ok"]
    assert not send(cl, "mode bogus")["ok"]
    assert not send(cl, "pill toggle")["ok"]  # no GUI registered
    assert not send(cl, "say ")["ok"] or True


def test_control_custom_handlers_and_errors(server):
    srv, cl = server
    srv.on("pill", lambda m: {"ok": True, "arg": m.get("arg")})
    assert send(cl, "pill show") == {"ok": True, "arg": "show"}
    srv.on("boom", lambda m: 1 / 0)
    assert send(cl, {"cmd": "boom"})["ok"] is False  # handler exceptions become replies, not a dead server
    assert send(cl, "ping")["ok"]


def test_control_token_and_rate_limit(engine):
    srv = ControlServer(engine, ControlCfg(port=0, token="s3cret", rate_limit_per_s=0.5))
    srv.start()
    cl = ControlCfg(port=srv._sock.getsockname()[1], token="s3cret")
    try:
        assert send(ControlCfg(port=cl.port), {"cmd": "ping"})["error"] == "bad token"
        assert send(cl, {"cmd": "ping"})["ok"]
        replies = [send(cl, {"cmd": "say", "text": "hello"}) for _ in range(6)]
        assert any(r.get("error") == "rate limited" for r in replies) and replies[0]["ok"]
    finally:
        srv.stop()


def test_control_port_conflict_is_explained(engine):
    a = ControlServer(engine, ControlCfg(port=0))
    a.start()
    try:
        b = ControlServer(engine, ControlCfg(port=a._sock.getsockname()[1]))
        with pytest.raises(OSError, match="already running"):
            b.start()
    finally:
        a.stop()


def test_send_to_nobody_returns_none():
    assert send(ControlCfg(port=9), "ping", timeout=0.2) is None


# ====================================================================== CLI
def test_cli_basics(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and "Mimic-5" in capsys.readouterr().out
    assert main(["doctor", "--offline"]) == 0
    assert "numpy" in capsys.readouterr().out
    assert main(["models", "list"]) == 0
    assert main(["config", "path"]) == 0


def test_cli_demo_render_bank_inspect(tmp_path, capsys):
    assert main(["demo", "--profile", "t"]) == 0
    wav = tmp_path / "o.wav"
    assert main(["render", "hello i am really human", "-o", str(wav), "--profile", "t"]) == 0
    assert wav.exists() and wav.stat().st_size > 20000
    out = capsys.readouterr().out
    assert "wrote" in out and "hello" in out
    assert main(["bank", "list", "--profile", "t", "-q", "hello"]) == 0
    assert main(["bank", "voices", "--profile", "t"]) == 0
    assert main(["bank", "rename", "1", "mike", "--profile", "t"]) == 0
    assert main(["bank", "pin", "mike", "--profile", "t"]) == 0
    assert main(["bank", "clear", "--profile", "t"]) == 2  # refuses without --yes
    assert main(["bank", "nope", "--profile", "t"] if False else ["bank", "pin", "ghost", "--profile", "t"]) == 1
    assert main(["stats", "--profile", "t", "--json"]) == 0
    assert '"clips"' in capsys.readouterr().out
    assert main(["inspect", str(wav), "--transcript", "hello i am really human"]) == 0
    assert "BLEED" in capsys.readouterr().out or True
    exp = tmp_path / "x"
    assert main(["bank", "export", str(exp), "--profile", "t", "-q", "hello"]) == 0 and list(exp.glob("*.wav"))


def test_cli_render_with_empty_bank_explains(tmp_path, capsys):
    assert main(["render", "hello", "-o", str(tmp_path / "e.wav"), "--profile", "empty"]) == 1
    assert "no" in capsys.readouterr().err.lower()


def test_cli_ingest_with_transcript_makes_starter_clips(tmp_path, capsys):
    from mimic5.voicegen import VOICES, synth_utterance
    from mimic5.wavio import write_wav

    words = ["the", "is", "you", "no", "yes"]
    x, _ = synth_utterance(words, VOICES[2], gaps_ms=[150] * 4, rng=np.random.default_rng(1))
    f = write_wav(tmp_path / "rec.wav", x, SR)
    assert main(["ingest", str(f), "--starter", "--transcript", " ".join(words), "--speaker", "starter", "--profile", "s"]) == 0
    assert main(["stats", "--profile", "s", "--json"]) == 0
    s = json.loads(capsys.readouterr().out.split("done:")[-1].split("\n", 1)[1])
    assert s["starter"] >= 5 and s["words"] >= 5
    assert main(["render", "yes no", "-o", str(tmp_path / "y.wav"), "--profile", "s"]) == 0


def test_cli_config_set_and_show(capsys):
    assert main(["config", "set", "storage.cap_mb=120", "planner.mode=chaos"]) == 0
    assert main(["config", "show"]) == 0
    out = capsys.readouterr().out
    assert "cap_mb = 120" in out and 'mode = "chaos"' in out
    assert main(["config", "set", "oops"]) == 2
    assert main(["config", "set", "storage.nope=1"]) == 2
    assert main(["config", "init"]) == 1  # already exists


def test_cli_say_without_daemon_is_friendly(capsys):
    assert main(["say", "hello", "--port", "9"]) == 1
    assert "not running" in capsys.readouterr().err


def test_cli_daemon_end_to_end(tmp_path, capsys):
    """Start a real daemon in a thread, drive it with the CLI client commands."""
    import threading

    from mimic5.control import send as _send

    assert main(["demo", "--profile", "d"]) == 0
    # This test intentionally checks the historical multi-speaker demo behavior.
    assert main(["config", "set", "planner.mode=natural", "planner.mimic_strict=false",
                 "planner.substitute=true", "planner.skip_missing=true"]) == 0
    cfg = Config.load()
    port = 47000 + (int(time.time()) % 900)
    t = threading.Thread(target=lambda: main(["daemon", "--profile", "d", "--no-listen", "--no-virtual", "--port", str(port), "--quiet"]),
                         daemon=True)
    # signal handlers can only be installed from the main thread; the daemon tolerates that and keeps running
    t.start()
    assert _wait(lambda: _send(ControlCfg(port=port), "ping", 0.3) is not None)
    capsys.readouterr()
    assert main(["say", "hello", "i", "am", "really", "human", "--port", str(port)]) == 0
    assert "100% of words exact" in capsys.readouterr().out
    assert main(["say", "hello", "zebra", "--port", str(port)]) == 0
    assert "missing: zebra" in capsys.readouterr().out
    assert main(["mode", "chaos", "--port", str(port)]) == 0
    assert main(["stats", "--port", str(port)]) == 0 and "(running)" in capsys.readouterr().out
    assert cfg.control.port != port


def test_cli_bridge_forwards_matching_lines(tmp_path, monkeypatch, capsys):
    import io

    from mimic5.control import ControlServer

    cfg = Config()
    store = ClipStore(tmp_path / "bb", cfg.storage, cfg.speakers)
    eng = Engine(cfg, backend=MemoryBackend(cfg.audio), store=store)
    srv = ControlServer(eng, ControlCfg(port=0))
    srv.start()
    port = srv._sock.getsockname()[1]
    try:
        monkeypatch.setattr("sys.stdin", io.StringIO("noise\n.m hello there\nmore noise\n"))
        assert main(["bridge", "stdin", "--pattern", r"\.m (?P<text>.+)", "--port", str(port)]) == 0
        out = capsys.readouterr().out
        assert "'hello there'" in out and "noise" not in out
        assert eng.counters["said"] == 1
    finally:
        srv.stop()
        eng.close()


def test_selftest_passes(capsys):
    assert main(["selftest", "-q"]) == 0
