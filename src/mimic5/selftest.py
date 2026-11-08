"""`mimic5 selftest` - proves the whole pipeline works on this machine with no audio hardware and no models.

A synthetic "lobby" (several formant voices taking turns, in room noise, with
known word timings) is pushed through the real VAD -> slicer -> clip bank ->
planner -> synthesiser -> playback -> control-channel path. It checks results
(not just "no exception"): utterances found, seams classified, voices told apart,
coverage of requested sentences, loudness safety, latency, persistence, UDP control.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from mimic5.audio import MemoryBackend
from mimic5.codec import mulaw_decode, mulaw_encode, resample
from mimic5.config import Config, ControlCfg
from mimic5.control import ControlServer, send
from mimic5.engine import Engine
from mimic5.slicer import slice_utterance
from mimic5.store import ClipStore
from mimic5.voicegen import SR, VOICES, OracleASR, make_lobby, synth_utterance


class _Report:
    def __init__(self, verbose: bool):
        self.verbose = verbose
        self.failed = 0
        self.total = 0

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.total += 1
        if not ok:
            self.failed += 1
        if self.verbose:
            print(f"  [{' ok ' if ok else 'FAIL'}] {name}" + (f"  - {detail}" if detail else ""))
        return ok

    def section(self, title: str) -> None:
        if self.verbose:
            print(f"\n{title}")


def _seam(words: list[str], gap: float, cfg: Config, rng) -> str:
    x, truth = synth_utterance(words, VOICES[0], gaps_ms=[gap] * (len(words) - 1), rng=rng)
    res = slice_utterance(x, truth, cfg.slicer)
    return res.seams[0].reason if res.seams else "?"


def run_selftest(verbose: bool = True, seed: int = 11) -> int:
    R = _Report(verbose)
    t_start = time.perf_counter()
    cfg = Config()
    # This synthetic test exercises the historical multi-voice planner; the
    # shipped application uses strict single-speaker defaults for real voices.
    cfg.planner.mode = "natural"
    cfg.planner.mimic_strict = False
    cfg.planner.substitute = True
    cfg.planner.skip_missing = True
    cfg.planner.seed = 1
    rng = np.random.default_rng(5)
    if verbose:
        print("Mimic-5 self-test (synthetic voices, no hardware, no models)")

    # ---------------------------------------------------------------- codec
    R.section("codec")
    lobby = make_lobby(seed=seed)
    x = lobby.audio[: SR * 6]
    peak = float(np.abs(x).max())
    xs = x / peak * 0.5
    dec = mulaw_decode(mulaw_encode(xs))
    snr = 10 * np.log10(np.mean(xs**2) / np.mean((xs - dec) ** 2))
    R.check("mu-law round trip keeps speech clean", snr > 25, f"SNR {snr:.1f} dB")
    rt = resample(resample(xs, 16000, 12000), 12000, 16000)
    n = min(rt.size, xs.size) - 400
    err = float(np.sqrt(np.mean((rt[200 : 200 + n] - xs[200 : 200 + n]) ** 2)) / np.sqrt(np.mean(xs**2)))
    R.check("12 kHz resample round trip", err < 0.25, f"relative error {err:.3f}")

    # ---------------------------------------------------------------- bleed detector
    R.section("bleed detector")
    R.check("pause between words is a clean cut", _seam(["hello", "my"], 90, cfg, rng) in ("pause", "dip"))
    R.check("vowel-to-vowel flow is locked (bleeding)", _seam(["hello", "are"], 0, cfg, rng) == "bleed")
    R.check("stop-consonant closure is a clean cut", _seam(["cat", "dog"], 0, cfg, rng) in ("pause", "dip"))

    # ---------------------------------------------------------------- learn from a lobby
    R.section("listen + learn")
    tmp = Path(tempfile.mkdtemp(prefix="mimic5-selftest-"))
    store = ClipStore(tmp / "bank", cfg.storage, cfg.speakers)
    backend = MemoryBackend(cfg.audio)
    eng = Engine(cfg, backend=backend, asr=OracleASR(lobby, jitter_ms=25), store=store)
    t0 = time.perf_counter()
    block = SR // 50
    heard = []
    for a in range(0, lobby.audio.size, block):
        got = eng.feed(lobby.audio[a : a + block])
        if got:  # a real run learns in a background thread as audio arrives; do the same here
            heard.extend(got)
            eng.learn_pending()
    heard.extend(eng.flush_vad())
    eng.learn_pending()
    dt = time.perf_counter() - t0
    n_truth = len(lobby.utterances)
    R.check("voice-activity detector finds the utterances", n_truth - 2 <= len(heard) <= n_truth + 2,
            f"{len(heard)} found / {n_truth} spoken")
    st = store.stats()
    n_words = len(lobby.truth)
    R.check("most spoken words end up in the bank", st["words"] + st["phrases"] > 0.6 * len({w.word for w, _ in lobby.truth}),
            f"{st['clips']} clips, {st['words']} words, {st['phrases']} locked phrases from {n_words} spoken words")
    R.check("distinct voices are told apart", 2 <= st["speakers"] <= 5, f"{st['speakers']} voices (3 spoke)")
    R.check("bank is tiny", st["disk_mb"] < 2.0, f"{st['disk_mb']} MB on disk for {st['seconds']} s of clips")
    if verbose:
        per = 1000 * dt / max(len(heard), 1)
        print(f"        learning cost: {per:.0f} ms per utterance on this machine")

    # ---------------------------------------------------------------- say
    R.section("speak")
    lat = []
    for sentence in ("hello i am really human", "stop what is that thing", "come here my friend", "where is the real thing"):
        r = eng.say(sentence, play=False)
        lat.append(r.total_ms)
        a = r.rendered.audio
        ok = a.size > 0 and bool(np.isfinite(a).all()) and float(np.abs(a).max()) <= 1.0 and r.plan.usable >= 0.6
        R.check(f"'{sentence}'", ok, f"{r.plan.usable:.0%} of words covered, {r.duration:.2f} s, {r.total_ms:.0f} ms")
    R.check("typing -> voice latency", max(lat) < 250, f"worst {max(lat):.0f} ms (budget on a slow laptop: 250 ms)")
    phrases = sorted((t for t in store.by_text if " " in t), key=lambda t: -len(t.split()))
    if phrases:
        r = eng.say(phrases[0], play=False)
        R.check("a locked phrase is reused whole, not re-cut", len(r.plan.clips) == 1 and r.plan.clips[0].clip.text == phrases[0],
                f"'{phrases[0]}' -> {r.plan.describe(eng.speaker_names())}")
    else:
        R.check("a locked phrase is reused whole, not re-cut", False, "the lobby produced no locked phrases")
    names = eng.speaker_names()
    mm = eng.say("hello my name is the real human", mode="mimic", play=False)
    spk = {it.clip.speaker for it in mm.plan.items if it.clip}
    cc = eng.say("hello my name is the real human", mode="chaos", play=False)
    spk_c = {it.clip.speaker for it in cc.plan.items if it.clip}
    R.check("mimic mode sticks to one voice where it can", len(spk) <= 2, f"{len(spk)} voices: {', '.join(names.get(s, str(s)) for s in spk)}")
    R.check("chaos mode jumps between voices", len(spk_c) >= 2, f"{len(spk_c)} voices")

    # ---------------------------------------------------------------- playback + half-duplex
    R.section("playback")
    eng.start(listen=False)
    r = eng.say("hello i am really human")
    t_end = time.time() + 5
    while time.time() < t_end and not (backend.played and not eng.speaking):
        time.sleep(0.02)
    out = backend.output_audio()
    R.check("audio reaches the output device", out.size > SR, f"{out.size / cfg.audio.output_rate:.2f} s played")
    R.check("listening is muted while talking", r.queued)

    # ---------------------------------------------------------------- control channel
    R.section("control channel")
    ccfg = ControlCfg(port=0)
    srv = ControlServer(eng, ccfg)
    srv.start()
    port = srv._sock.getsockname()[1]
    cl = ControlCfg(port=port)
    pong = send(cl, "ping")
    R.check("ping", bool(pong and pong.get("ok")))
    rep = send(cl, "stop what is that thing")
    R.check("plain text is spoken", bool(rep and rep.get("ok") and rep.get("coverage", 0) > 0.5), str(rep and rep.get("plan", ""))[:70])
    rep = send(cl, {"cmd": "mode", "arg": "low"})
    R.check("mode switch", bool(rep and rep.get("mode") == "low"))
    rep = send(cl, "stats")
    R.check("stats", bool(rep and rep.get("clips", 0) > 0))
    eng.set_mode("natural")
    srv.stop()

    # ---------------------------------------------------------------- persistence
    R.section("persistence")
    n_before = store.stats()["clips"]
    eng.close()
    store2 = ClipStore(tmp / "bank", cfg.storage, cfg.speakers)
    R.check("the bank survives a restart", store2.stats()["clips"] == n_before and store2.stats()["speakers"] == st["speakers"],
            f"{store2.stats()['clips']} clips reloaded")
    store2.close()

    if verbose:
        print(f"\n{R.total - R.failed}/{R.total} checks passed in {time.perf_counter() - t_start:.1f} s")
    return 1 if R.failed else 0
