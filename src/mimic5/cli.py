"""Command line for Mimic-5.  `mimic5` with no command opens the GUI; everything else is scriptable.

    mimic5                       open the app (GUI + quick-type pill)
    mimic5 daemon                run headless: listen, learn, and wait for commands
    mimic5 say "hello human"     speak through the running daemon / GUI
    mimic5 echo                  immediately replay the last heard voice segment (latest_clip.wav)
    mimic5 speed 0.80            set playback speed multiplier (0.40..1.60, pitch-preserving WSOLA)
    mimic5 wpm 115               set target speaking rate in words per minute (50..240)
    mimic5 gap 85                set space between stitched words in milliseconds (0..400)
    mimic5 quick                 toggle the quick-type pill (bind this to a key on Wayland)
    mimic5 render "hi" -o a.wav  stitch offline from the clip bank into a WAV file
    mimic5 doctor                check that audio, models and the GUI toolkit are ready
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import sys
import threading
import time

from mimic5 import APP_NAME, REPO_URL, __version__
from mimic5.config import Config, config_dir, data_dir, default_config_path, models_root
from mimic5.planner import MODES

# --------------------------------------------------------------------------- helpers


def _utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            if s is not None and hasattr(s, "reconfigure"):
                s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _load_cfg(args: argparse.Namespace) -> Config:
    cfg = Config.load(getattr(args, "config", None))
    if getattr(args, "profile", None):
        cfg.general.profile = args.profile
    if getattr(args, "mode", None):
        cfg.planner.mode = args.mode
    if getattr(args, "port", None):
        cfg.control.port = args.port
    return cfg


def _table(rows: list[list[str]], head: list[str]) -> str:
    cols = [head, *rows]
    w = [max(len(str(r[i])) for r in cols) for i in range(len(head))]
    line = lambda r: "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)).rstrip()  # noqa: E731
    return "\n".join([line(head), "  ".join("-" * x for x in w), *(line(r) for r in rows)])


def _ask(cfg: Config, payload: dict | str, timeout: float = 1.5) -> dict | None:
    from mimic5.control import send

    return send(cfg.control, payload, timeout)


def _need_daemon(cfg: Config) -> None:
    print(f"Mimic-5 is not running (nothing answered on 127.0.0.1:{cfg.control.port}).\n"
          "Start it with `mimic5 daemon` (terminal) or `mimic5` (GUI).", file=sys.stderr)


def _engine(cfg: Config, **kw):
    from mimic5.engine import Engine

    return Engine(cfg, **kw)


# --------------------------------------------------------------------------- commands


def cmd_gui(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    try:
        from mimic5.gui.app import run
    except ImportError as exc:
        print(f"The GUI needs PySide6 ({exc}).\n  pip install \"mimic5[gui]\"\nOr use the terminal commands: `mimic5 daemon`, `mimic5 say ...`.",
              file=sys.stderr)
        return 2
    return int(run(cfg, show_pill=getattr(args, "pill", False), start_listening=not getattr(args, "no_listen", False)))


def cmd_daemon(args: argparse.Namespace) -> int:
    from mimic5.control import ControlServer

    cfg = _load_cfg(args)
    if args.no_virtual:
        cfg.audio.create_virtual_devices = False
    if args.puppet:
        cfg.puppet.enabled = True
    eng = _engine(cfg)
    srv = ControlServer(eng)
    try:
        srv.start()
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 1
    if not args.quiet:
        def show(kind: str, d: dict) -> None:
            if kind == "latest_clip":
                print(f"  heard    latest_clip.wav ready ({d.get('seconds', 0):.2f} s, {d.get('echo_ready_ms', 0):.1f} ms)")
            elif kind == "learned" and d.get("added"):
                print(f"  learned  {d['text']!r}  (+{d['added']} clips, {d['speaker_label']}, asr {d.get('asr_ms', 0):.0f} ms)")
            elif kind == "said":
                print(f"  said     {d['text']!r}  {d['ms']} ms, {int(d['coverage'] * 100)}% exact  <- {d['plan']}")
            elif kind == "error":
                print(f"  ! {d['where']}: {d['message']}", file=sys.stderr)
        eng.subscribe(show)
    eng.start(listen=not args.no_listen)
    print(f"{APP_NAME} {__version__} running   profile '{cfg.general.profile}'   mode {cfg.planner.mode}   "
          f"control udp://{cfg.control.host}:{cfg.control.port}")
    for n in eng.notes:
        print("  " + n)
    print(f"  listening: {eng.asr_status}  |  audio backend: {eng.backend.name}")
    hint = eng.backend.virtual_mic_hint()
    if hint:
        print("  " + hint)
    print("  try:  mimic5 say \"hello i am really human\"  or  mimic5 echo   (Ctrl+C to quit)")
    stop = threading.Event()
    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", signal.SIGINT)):
        try:
            signal.signal(sig, lambda *_: stop.set())
        except (ValueError, OSError):
            pass
    try:
        while not stop.wait(5.0):
            pass
    finally:
        print("\nstopping ...")
        srv.stop()
        eng.close()
    return 0


def cmd_say(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    text = " ".join(args.text).strip()
    if not text:
        print("nothing to say", file=sys.stderr)
        return 2
    payload: dict = {"cmd": "say", "text": text}
    if args.mode:
        payload["mode"] = args.mode
    if args.speaker:
        payload["speaker"] = args.speaker
    rep = _ask(cfg, payload)
    if rep is None:
        _need_daemon(cfg)
        return 1
    if not rep.get("ok"):
        print(f"error: {rep.get('error')}", file=sys.stderr)
        return 1
    print(f"{rep['ms']} ms, {rep['duration']} s of audio, {int(rep['coverage'] * 100)}% of words exact")
    print(rep["plan"])
    if rep.get("approximated"):
        approx = ", ".join(f"{a['requested']}->{a['played']}" for a in rep["approximated"] if isinstance(a, dict))
        if approx:
            print(f"approximated: {approx}")
    if rep.get("missing"):
        print("missing: " + ", ".join(rep["missing"]) + "   (the lobby has not said these yet)")
    return 0


def cmd_echo(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    rep = _ask(cfg, {"cmd": "echo"})
    if rep is None:
        _need_daemon(cfg)
        return 1
    if not rep.get("ok"):
        print(f"error: {rep.get('error')}", file=sys.stderr)
        return 1
    print(f"echoed {rep.get('duration', 0):.2f} s ({rep.get('ms', 0)} ms) <- {rep.get('path', 'latest_clip.wav')}")
    return 0


def cmd_pacing(cmd_name: str):
    def run(args: argparse.Namespace) -> int:
        cfg = _load_cfg(args)
        val_str = str(args.value)
        val = float(val_str)
        if cmd_name == "speed":
            if val > 3.0:
                val = val / 100.0
            val = max(0.40, min(1.60, val))
            cfg.synth.speed = round(val, 2)
            cfg.synth.target_wpm = int(round(135 * val))
        elif cmd_name == "wpm":
            wpm = max(50, min(240, int(val)))
            cfg.synth.target_wpm = wpm
            cfg.synth.speed = round(max(0.40, min(1.60, wpm / 135.0)), 2)
        elif cmd_name == "gap":
            cfg.synth.gap_ms = round(max(0.0, min(400.0, val)), 1)
        cfg.save()
        rep = _ask(cfg, {"cmd": cmd_name, "arg": val_str}, timeout=0.6)
        live = " (applied live to running app)" if (rep and rep.get("ok")) else " (saved to config.toml)"
        print(f"speed={cfg.synth.speed:.2f}x (~{cfg.synth.target_wpm} WPM), word_space={cfg.synth.gap_ms:.0f} ms{live}")
        return 0

    return run


def cmd_render(args: argparse.Namespace) -> int:
    from mimic5.wavio import write_wav

    cfg = _load_cfg(args)
    eng = _engine(cfg)
    try:
        res = eng.say(" ".join(args.text), args.mode, args.speaker, play=False)
        if not res.rendered.audio.size:
            print("nothing could be stitched - the clip bank has none of those words yet "
                  "(listen to a lobby first, or run `mimic5 demo`).", file=sys.stderr)
            return 1
        out = write_wav(args.output, res.rendered.audio, res.rendered.rate)
        print(f"wrote {out}  ({res.duration:.2f} s, {res.total_ms:.0f} ms)")
        print(res.plan.describe(eng.speaker_names()))
        if res.plan.approximated:
            print("approximated: " + ", ".join(f"{w}->{u}" for w, u in res.plan.approximated))
        if res.plan.missing:
            print("missing: " + ", ".join(res.plan.missing))
        return 0
    finally:
        eng.close()


def cmd_quick(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    rep = _ask(cfg, {"cmd": "pill", "arg": "toggle"})
    if rep is not None and rep.get("ok"):
        return 0
    if args.start or rep is None:
        exe = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "mimic5"]
        subprocess.Popen([*exe, "gui", "--pill"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        return 0
    print(rep.get("error", "no answer"), file=sys.stderr)
    return 1


def cmd_stats(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    rep = _ask(cfg, "stats", 1.0)
    live = rep is not None and rep.get("ok")
    if live:
        s = {k: v for k, v in rep.items() if k != "ok"}
    else:
        eng = _engine(cfg)
        s = eng.stats()
        eng.close()
    if args.json:
        print(json.dumps(s, indent=2))
        return 0
    print(f"{APP_NAME} {'(running)' if live else '(not running - bank on disk)'}")
    keys = [
        "profile", "mode", "policy", "clips", "unavailable", "words", "phrases", "speakers",
        "seconds", "live_mb", "disk_mb", "cap_mb", "pinned", "starter", "format", "asr",
        "backend", "heard", "learned", "said", "echoed", "queued_utterances", "recognizing",
        "last_recognition_ms", "latest_clip_s", "last_say_ms", "level_db", "last_error",
    ]
    for k in keys:
        if k in s:
            print(f"  {k:<20} {s[k]}")
    if isinstance(s.get("latency"), dict):
        lat = s["latency"]
        print(
            f"  {'latency (ms)':<20} echo={lat.get('echo_ready_ms', 0)}  "
            f"asr={lat.get('asr_ms', 0)}  slice={lat.get('align_slice_ms', 0)}  "
            f"db={lat.get('db_commit_ms', 0)}  ui={lat.get('ui_refresh_ms', 0)}"
        )
    return 0


def _simple(cmd: str):
    def run(args: argparse.Namespace) -> int:
        cfg = _load_cfg(args)
        arg = " ".join(getattr(args, "arg", []) or [])
        rep = _ask(cfg, {"cmd": cmd, "arg": arg})
        if rep is None:
            _need_daemon(cfg)
            return 1
        print(json.dumps({k: v for k, v in rep.items() if k != "ok"}) if rep.get("ok") else f"error: {rep.get('error')}")
        return 0 if rep.get("ok") else 1

    return run


def cmd_bank(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    eng = _engine(cfg)
    st = eng.store
    try:
        if args.action == "list":
            rows = st.search(args.query or "", args.limit)
            names = eng.speaker_names()
            print(_table([[r.id, r.text, names.get(r.speaker, r.speaker), f"{r.f0:.0f}" if r.f0 else "-", f"{r.quality:.2f}",
                           f"{r.seconds * 1000:.0f} ms", r.uses, "pin" if r.pinned else ("starter" if r.priority == 0 else ("cut" if r.forced else ""))]
                          for r in rows], ["id", "text", "voice", "Hz", "quality", "length", "uses", "flag"]))
            print(f"\n{len(rows)} shown of {st.stats()['clips']} clips (unavailable: {len(st.unavailable_clips)})")
        elif args.action == "voices":
            counts = st.clip_counts_by_speaker()
            print(_table([[s.id, s.label, f"{s.f0:.0f}" if s.f0 else "-", counts.get(s.id, 0), "pinned" if s.pinned else ""]
                          for s in st.speakers()], ["id", "name", "Hz", "clips", ""]))
        elif args.action == "sessions":
            sess = st.sessions(args.limit)
            print(_table([[s["utt_id"], s["speaker_label"], s["clips"], s["text"][:50], "pinned" if s["pinned"] else ""]
                          for s in sess], ["session", "voice", "clips", "utterance preview", "flag"]))
        elif args.action == "delete-session":
            if not args.target:
                print("usage: mimic5 bank delete-session <utt_id>", file=sys.stderr)
                return 2
            n = st.delete_session(int(args.target), keep_pinned=True)
            print(f"deleted {n} clips from session {args.target}")
        elif args.action in ("pin", "unpin", "forget", "rename"):
            sp = st.book.find(args.target)
            if not sp:
                print(f"no voice '{args.target}' (see `mimic5 bank voices`)", file=sys.stderr)
                return 1
            if args.action == "rename":
                if not args.value:
                    print("usage: mimic5 bank rename <voice> <new name>", file=sys.stderr)
                    return 2
                st.rename_speaker(sp.id, " ".join(args.value))
                print(f"renamed voice {sp.id} to '{' '.join(args.value)}'")
            elif args.action == "forget":
                print(f"forgot voice '{sp.label}': removed {st.forget_speaker(sp.id)} clips")
            else:
                n = st.pin_speaker(sp.id, args.action == "pin")
                print(f"{args.action}ned {n} clips of '{sp.label}'" if args.action == "pin" else f"unpinned {n} clips of '{sp.label}'")
        elif args.action == "clear":
            if not args.yes:
                print("this deletes every unpinned clip. Re-run with --yes to confirm.", file=sys.stderr)
                return 2
            print(f"deleted {st.clear(keep_pinned=True)} clips (pinned voices were kept)")
        elif args.action == "export":
            out = Path(args.target or "mimic5-clips")
            n = 0
            for r in st.search(args.query or "", 5000):
                st.export_wav(r, out / f"{r.id:06d}-{re.sub(r'[^a-z0-9]+', '_', r.text)[:40]}.wav")
                n += 1
            print(f"exported {n} clips to {out}/")
        elif args.action == "migrate":
            if _ask(cfg, "ping", timeout=0.4) is not None:
                print("Close the GUI and tray daemon before migrating.", file=sys.stderr)
                return 1
            print(json.dumps(st.migrate_library(), indent=2))
        elif args.action == "repair":
            extra = [args.target] if args.target else None
            print(json.dumps(st.repair_missing_audio(extra), indent=2))
        elif args.action == "preview-cleanup":
            print(json.dumps(st.preview_cleanup(), indent=2))
        elif args.action == "backup":
            if _ask(cfg, "ping", timeout=0.3) is not None:
                print("Please close the running Mimic-5 GUI/daemon before using the offline backup command.", file=sys.stderr)
                return 1
            archive = st.backup(args.target, keep=cfg.storage.backup_keep)
            print(f"backed up complete voice bank to: {archive}")
        elif args.action == "verify-backup":
            if not args.target:
                print("usage: mimic5 bank verify-backup <archive.tar.gz>", file=sys.stderr)
                return 2
            info = st.verify_backup(args.target)
            print(json.dumps(info, indent=2))
            return 0 if info.get("ok") else 1
        elif args.action == "restore":
            if not args.target:
                print("usage: mimic5 bank restore <archive.tar.gz>", file=sys.stderr)
                return 2
            if _ask(cfg, "ping", timeout=0.3) is not None:
                print("Please close the running Mimic-5 GUI/daemon before restoring a backup.", file=sys.stderr)
                return 1
            info = st.restore_backup(args.target)
            print(json.dumps(info, indent=2))
        elif args.action == "vacuum":
            st.enforce_cap()
            print(json.dumps(st.stats()))
        return 0
    finally:
        eng.close()


def cmd_ingest(args: argparse.Namespace) -> int:
    from mimic5.align import STARTER_WORDS, align_words
    from mimic5.wavio import read_audio

    cfg = _load_cfg(args)
    eng = _engine(cfg)
    total = 0
    try:
        for f in args.files:
            x = read_audio(f)
            if args.starter or args.transcript:
                text = args.transcript or (" ".join(STARTER_WORDS) if args.starter else "")
                words = align_words(x, text.split())
                if not words:
                    print(f"{f}: no speech found", file=sys.stderr)
                    continue
                rep = eng.learn(x, words=words, priority=0 if args.starter else 1, speaker_label=args.speaker or "")
                print(f"{f}: aligned {rep.words} words by sound -> +{rep.added} clips")
                total += rep.added
            else:
                from mimic5.asr import load_asr

                eng.asr, eng.asr_status = load_asr(cfg.asr)
                if not hasattr(eng.asr, "transcribe_ex"):
                    print(f"{f}: needs a speech model ({eng.asr_status}). Or pass --transcript \"what is said\".", file=sys.stderr)
                    return 1
                n = 0
                from mimic5.vad import VadSegmenter

                vad = VadSegmenter(cfg.vad)
                utts = []
                for a in range(0, x.size, 320):
                    utts.extend(vad.push(x[a : a + 320]))
                utts.extend(vad.flush())
                for u in utts:
                    n += eng.learn(u.samples, u.t0, speaker_label=args.speaker or "").added
                print(f"{f}: {len(utts)} utterances -> +{n} clips")
                total += n
        print(f"done: +{total} clips; bank now {eng.store.stats()['clips']} clips")
        return 0
    finally:
        eng.close()


def cmd_starter(args: argparse.Namespace) -> int:
    from mimic5.align import STARTER_WORDS

    if args.action == "words":
        print(" ".join(STARTER_WORDS))
        print(f"\n{len(STARTER_WORDS)} words. Record yourself (or a friend) saying them with a short pause between each, "
              "then:  mimic5 ingest --starter recording.wav", file=sys.stderr)
        return 0
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Show how the slicer sees a recording: every seam, clean or bleeding."""
    from mimic5.align import align_words
    from mimic5.slicer import slice_utterance
    from mimic5.wavio import read_audio

    cfg = _load_cfg(args)
    x = read_audio(args.file)
    if args.transcript:
        words = align_words(x, args.transcript.split())
    else:
        from mimic5.asr import load_asr

        asr, status = load_asr(cfg.asr)
        if not hasattr(asr, "transcribe_ex"):
            print(f"needs a speech model ({status}) or --transcript", file=sys.stderr)
            return 1
        words = asr.transcribe(x)
    res = slice_utterance(x, words, cfg.slicer)
    print(_table([[f"{w.word} -> {res.words[i + 1].word}" if i + 1 < len(res.words) else "", f"{s.t_cut * 1000:.0f}", f"{s.gap_ms:.0f}",
                   f"{s.pause_ms:.0f}", f"{s.depth:.2f}", s.reason.upper(), f"{s.score:.2f}"]
                  for i, (w, s) in enumerate(zip(res.words, res.seams, strict=False))],
                 ["seam", "cut ms", "asr gap", "pause ms", "depth", "verdict", "score"]))
    print()
    print(_table([[c.text, "locked" if c.n_words > 1 else ("cut" if c.forced else "single"), f"{c.duration_ms:.0f}", f"{c.f0:.0f}",
                   f"{c.rms_db:.0f}", f"{c.quality:.2f}"] for c in res.clips], ["clip", "kind", "ms", "Hz", "dB", "quality"]))
    for t, why in res.rejected:
        print(f"rejected '{t}': {why}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Fill a profile with synthetic voices so you can try everything without a lobby."""
    from mimic5.voicegen import SR, OracleASR, make_lobby

    cfg = _load_cfg(args)
    cfg.general.profile = args.profile or "demo"
    lobby = make_lobby(seed=args.seed)
    eng = _engine(cfg, asr=OracleASR(lobby, 25))
    try:
        for a in range(0, lobby.audio.size, SR // 50):
            if eng.feed(lobby.audio[a : a + SR // 50]):
                eng.learn_pending()
        eng.flush_vad()
        eng.learn_pending()
        s = eng.store.stats()
        print(f"profile '{cfg.general.profile}': {s['clips']} clips from {s['speakers']} synthetic voices ({s['words']} words, {s['phrases']} phrases).")
        print(f"try:  mimic5 render \"hello i am really human\" -o hello.wav --profile {cfg.general.profile}")
        return 0
    finally:
        eng.close()


def cmd_doctor(args: argparse.Namespace) -> int:
    from mimic5.asr import find_models, resolve_model_dir

    cfg = _load_cfg(args)
    bad = 0

    def line(ok: bool | None, name: str, detail: str = "", critical: bool = False) -> None:
        nonlocal bad
        mark = "ok" if ok else ("!!" if critical else "--")
        if not ok and critical:
            bad += 1
        print(f"  [{mark}] {name:<26} {detail}")

    print(f"{APP_NAME} {__version__}  |  Python {platform.python_version()}  |  {platform.system()} {platform.release()}")
    print("\nCore")
    try:
        import numpy

        line(True, "numpy", numpy.__version__)
    except ImportError:
        line(False, "numpy", "missing", True)
    for label, d in (("config folder", config_dir()), ("data folder", data_dir())):
        try:
            d.mkdir(parents=True, exist_ok=True)
            t = d / ".write-test"
            t.write_text("x")
            t.unlink()
            line(True, label, str(d))
        except OSError as exc:
            line(False, label, f"not writable: {exc}", True)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind((cfg.control.host, cfg.control.port))
        line(True, "control port", f"udp {cfg.control.port} is free")
    except OSError:
        rep = _ask(cfg, "ping", 0.5)
        line(bool(rep), "control port", f"udp {cfg.control.port} in use" + (" by a running Mimic-5" if rep else " by something else"))
    finally:
        s.close()

    print("\nListening (learn from voice chat)")
    try:
        import vosk  # noqa: F401

        line(True, "vosk", "installed")
    except Exception as exc:
        line(False, "vosk", f"not installed ({exc.__class__.__name__}) - pip install \"mimic5[asr]\"")
    m = resolve_model_dir(cfg.asr.model)
    line(m is not None, "speech model", str(m) if m else f"'{cfg.asr.model}' not found in {models_root()} - run `mimic5 models fetch en`")
    sm = resolve_model_dir("speaker")
    line(sm is not None, "speaker model (optional)", str(sm) if sm else "not installed: `mimic5 models fetch spk` for sharper voice detection")

    print("\nAudio")
    from mimic5.audio import make_backend

    be = make_backend(cfg.audio)
    line(be.name != "none", "backend", be.name if be.name != "none" else "none usable on this machine (need pactl/parec/pacat on Linux, `pip install soundcard` elsewhere)")
    try:
        for c in be.checks():
            line(c.ok, c.name, c.detail, c.critical)
    except Exception as exc:
        line(False, "audio checks", str(exc))

    print("\nOptional")
    for mod, why in (("PySide6", "GUI + quick-type pill"), ("pynput", "global hotkey (Windows / X11)"), ("model2vec", "smarter word substitution")):
        try:
            __import__(mod)
            line(True, mod, "installed")
        except Exception:
            line(False, mod, f"not installed - {why}")
    line(bool(find_models()), "models folder", ", ".join(find_models()) or "empty")
    print("\n" + ("Everything essential is in place." if not bad else f"{bad} essential problem(s) above (marked !!)."))
    return 1 if bad else 0


def cmd_models(args: argparse.Namespace) -> int:
    from mimic5.asr import MODEL_REGISTRY, fetch_model, find_models

    if args.action == "list":
        print(f"models folder: {models_root()}")
        have = set(find_models())
        for k, v in MODEL_REGISTRY.items():
            print(f"  {k:<9} {'installed' if v['folder'] in have else 'missing  '}  {v['what']}   (`mimic5 models fetch {k}`)")
        return 0
    if args.action == "path":
        print(models_root())
        return 0
    try:
        dest = Path(args.dest) if args.dest else None
        p = fetch_model(args.name, dest, args.url, args.name_as)
        print(f"ready: {p}")
        return 0
    except Exception as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1


def cmd_devices(args: argparse.Namespace) -> int:
    from mimic5.audio import make_backend

    be = make_backend(_load_cfg(args).audio)
    print(f"backend: {be.name}")
    try:
        d = be.devices()
    except Exception as exc:
        print(f"could not list devices: {exc}", file=sys.stderr)
        return 1
    for k in ("sources", "sinks"):
        print(f"\n{k}:")
        for n in d.get(k, []):
            print("  " + n)
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    path = Path(args.config) if args.config else default_config_path()
    if args.action == "path":
        print(path)
    elif args.action == "show":
        from mimic5.config import dump_toml

        print(dump_toml(cfg))
    elif args.action == "init":
        if path.exists() and not args.force:
            print(f"{path} already exists (use --force to overwrite)", file=sys.stderr)
            return 1
        print(f"wrote {cfg.save(path)}")
    elif args.action == "set":
        for kv in args.pairs:
            if "=" not in kv or "." not in kv.split("=", 1)[0]:
                print(f"use section.key=value, e.g. storage.cap_mb=150 (got '{kv}')", file=sys.stderr)
                return 2
            k, v = kv.split("=", 1)
            sec, key = k.split(".", 1)
            warn = cfg.apply({sec: {key: v}})
            if warn:
                print("; ".join(warn), file=sys.stderr)
                return 2
        print(f"saved {cfg.save(path)}")
    return 0


def cmd_bridge(args: argparse.Namespace) -> int:
    """Forward lines from a file / stdin to a running Mimic-5. For games and tools that can write text somewhere."""
    cfg = _load_cfg(args)
    rx = re.compile(args.pattern) if args.pattern else None

    def forward(line: str) -> None:
        line = line.rstrip("\r\n")
        if rx is not None:
            m = rx.search(line)
            if not m:
                return
            line = (m.groupdict().get("text") or (m.group(1) if m.groups() else m.group(0))).strip()
        if line:
            rep = _ask(cfg, {"cmd": "say", "text": line}, 1.0)
            print(f"-> {line!r}: {'ok' if rep and rep.get('ok') else (rep or {}).get('error', 'no answer')}")

    if args.source == "stdin":
        for ln in sys.stdin:
            forward(ln)
        return 0
    p = Path(args.source)
    pos = p.stat().st_size if p.exists() else 0
    print(f"watching {p} (pattern {args.pattern or 'whole line'}) - Ctrl+C to stop")
    try:
        while True:
            if p.exists():
                size = p.stat().st_size
                if size < pos:
                    pos = 0  # rotated
                if size > pos:
                    with p.open("r", encoding="utf-8", errors="replace") as fh:
                        fh.seek(pos)
                        for ln in fh:
                            forward(ln)
                        pos = fh.tell()
            time.sleep(0.15)
    except KeyboardInterrupt:
        return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    from mimic5.selftest import run_selftest

    return run_selftest(verbose=not args.quiet)


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="path to a config.toml (default: per-user)")
    common.add_argument("--profile", help="clip bank to use (one per lobby / friend group)")
    common.add_argument("--port", type=int, help="control port (default 47770)")

    p = argparse.ArgumentParser(prog="mimic5", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=f"docs & source: {REPO_URL}")
    p.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    def add(name: str, fn, help: str, **kw) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, parents=[common], help=help, description=help, **kw)
        sp.set_defaults(func=fn)
        return sp

    s = add("gui", cmd_gui, "open the app window (and the quick-type pill)")
    s.add_argument("--pill", action="store_true", help="open with the pill already showing")
    s.add_argument("--no-listen", action="store_true", help="do not start listening on launch")

    s = add("daemon", cmd_daemon, "run headless: listen, learn, and wait for `mimic5 say`")
    s.add_argument("--mode", choices=MODES)
    s.add_argument("--no-listen", action="store_true", help="only speak; never record anything")
    s.add_argument("--no-virtual", action="store_true", help="do not create the virtual microphone (Linux)")
    s.add_argument("--puppet", action="store_true", help="enable push-to-talk through your real mic")
    s.add_argument("--quiet", action="store_true")

    s = add("say", cmd_say, "speak a sentence through the running daemon / GUI")
    s.add_argument("text", nargs="+")
    s.add_argument("--mode", choices=MODES)
    s.add_argument("--speaker", help="voice name or id (for --mode mimic)")

    add("echo", cmd_echo, "immediately replay the last heard voice clip (latest_clip.wav, no ASR wait)")
    add("repeat", cmd_echo, "alias for `mimic5 echo`: replay the last heard voice clip immediately")

    s = add("speed", cmd_pacing("speed"), "set speech speed multiplier (0.40..1.60 or 45..150%, pitch-preserving WSOLA)")
    s.add_argument("value", type=float, help="speed multiplier (e.g. 0.80 or 80)")

    s = add("wpm", cmd_pacing("wpm"), "set target speaking rate in words per minute (50..240 WPM)")
    s.add_argument("value", type=float, help="target WPM (e.g. 115)")

    s = add("gap", cmd_pacing("gap"), "set space between stitched words in milliseconds (0..400 ms)")
    s.add_argument("value", type=float, help="word spacing in ms (e.g. 85)")

    s = add("render", cmd_render, "stitch a sentence offline into a WAV file (no daemon needed)")
    s.add_argument("text", nargs="+")
    s.add_argument("-o", "--output", default="mimic5.wav")
    s.add_argument("--mode", choices=MODES)
    s.add_argument("--speaker")

    s = add("quick", cmd_quick, "toggle the quick-type pill in the running GUI (bind this to a hotkey)")
    s.add_argument("--start", action="store_true", help="start the GUI if it is not running")

    s = add("stats", cmd_stats, "show clip bank and engine statistics")
    s.add_argument("--json", action="store_true")

    s = add("mode", _simple("mode"), "switch voice mode: " + ", ".join(MODES))
    s.add_argument("arg", nargs=1, choices=MODES)
    s = add("ptt", _simple("ptt"), "push-to-talk through your real mic: `ptt down` / `ptt up`")
    s.add_argument("arg", nargs=1, choices=["down", "up"])
    add("interrupt", _simple("interrupt"), "stop talking right now")
    add("pause", _simple("pause"), "stop learning (keeps speaking)")
    add("resume", _simple("resume"), "resume learning")
    add("quit", _simple("quit"), "close the running Mimic-5 app")

    s = add("bank", cmd_bank, "inspect and manage the clip bank")
    s.add_argument("action", choices=[
        "list", "voices", "sessions", "delete-session", "pin", "unpin", "rename", "forget",
        "clear", "export", "backup", "verify-backup", "restore", "migrate", "repair",
        "preview-cleanup", "vacuum",
    ])
    s.add_argument("target", nargs="?", help="voice name/id, session id, or folder/archive path")
    s.add_argument("value", nargs="*", help="new name for rename")
    s.add_argument("-q", "--query", help="filter clips by text")
    s.add_argument("--limit", type=int, default=40)
    s.add_argument("--yes", action="store_true")

    s = add("ingest", cmd_ingest, "add clips from audio files you already have")
    s.add_argument("files", nargs="+")
    s.add_argument("--transcript", help="what the recording says (skips the speech model; words are aligned by sound)")
    s.add_argument("--starter", action="store_true", help="mark as starter-pack clips (fallback voices for an empty lobby)")
    s.add_argument("--speaker", help="name for this voice")

    s = add("starter", cmd_starter, "the starter pack: fallback words for the first minute of a lobby")
    s.add_argument("action", choices=["words"], nargs="?", default="words")

    s = add("inspect", cmd_inspect, "show where the slicer would cut a recording (clean vs bleeding seams)")
    s.add_argument("file")
    s.add_argument("--transcript")

    s = add("demo", cmd_demo, "fill a 'demo' profile with synthetic voices to try things out")
    s.add_argument("--seed", type=int, default=7)

    s = add("doctor", cmd_doctor, "check audio, models and optional parts")
    s.add_argument("--offline", action="store_true", help="accepted for CI; doctor never uses the network")

    s = add("models", cmd_models, "list / download speech models")
    s.add_argument("action", choices=["list", "fetch", "path"])
    s.add_argument("name", nargs="?", default="en", help="en | spk | semantic (or any name with --url)")
    s.add_argument("--dest", help="download folder (default: the models folder)")
    s.add_argument("--url", help="a Vosk model .zip for another language")
    s.add_argument("--as", dest="name_as", help="folder name to install under, e.g. de")

    add("devices", cmd_devices, "list audio devices")

    s = add("config", cmd_config, "show / create / edit the config file")
    s.add_argument("action", choices=["path", "show", "init", "set"])
    s.add_argument("pairs", nargs="*", help="section.key=value (for `set`)")
    s.add_argument("--force", action="store_true")

    s = add("bridge", cmd_bridge, "forward text from a file or stdin to Mimic-5 (for games and tools)")
    s.add_argument("source", help="a file to follow, or 'stdin'")
    s.add_argument("--pattern", help="regex; the named group 'text' (or group 1) is spoken, other lines are ignored")

    s = add("selftest", cmd_selftest, "run the built-in end-to-end test (no audio hardware or models needed)")
    s.add_argument("-q", "--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    _utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        if len(sys.argv) <= 1 or argv == []:
            ns = argparse.Namespace(config=None, profile=None, port=None, pill=False, no_listen=False)
            try:
                import PySide6  # noqa: F401

                return cmd_gui(ns)
            except ImportError:
                pass
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return 0


def gui_main() -> int:
    """Entry point of the windowed launcher (`mimic5-gui`)."""
    _utf8()
    extra = [a for a in sys.argv[1:] if a in ("--pill", "--no-listen")]
    return main(["gui", *extra])


if __name__ == "__main__":
    sys.exit(main())
