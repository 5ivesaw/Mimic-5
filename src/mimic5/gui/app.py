"""Application glue: the QApplication, tray icon, global hotkey, control-socket hooks and shutdown.

``run()`` is what ``mimic5`` / ``mimic5 gui`` / the ``mimic5-gui`` launcher call.
``capture_screenshots()`` renders every page and the pill off-screen (used by CI to make README images).
"""

from __future__ import annotations

import os
import signal
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QAction, QGuiApplication, QIcon
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from mimic5 import APP_NAME, __version__
from mimic5.config import Config
from mimic5.control import ControlServer, send
from mimic5.engine import Engine
from mimic5.gui.bridge import EngineBridge
from mimic5.gui.logic import MODE_INFO, pretty_hotkey, to_pynput_hotkey
from mimic5.gui.pages import Ctx
from mimic5.gui.pill import Pill
from mimic5.gui.theme import stylesheet
from mimic5.gui.window import MainWindow

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def app_icon() -> QIcon:
    for name in ("icon.png", "icon.ico"):
        p = ASSETS / name
        if p.is_file():
            ic = QIcon(str(p))
            if not ic.isNull():
                return ic
    return QIcon()


def _theme_of(cfg: Config) -> str:
    return cfg.ui.theme if cfg.ui.theme in ("dark", "light") else "dark"


class AppController(QObject):
    """Owns the windows and wires the engine, tray, hotkey and control socket to them."""

    def __init__(self, app: QApplication, cfg: Config, engine: Engine, *, start_engine: bool = True,
                 start_listening: bool = True, serve_control: bool = True, use_tray: bool | None = None,
                 use_hotkey: bool = True):
        super().__init__()
        self.app = app
        self.cfg = cfg
        self.engine = engine
        self.start_listening = start_listening
        self.theme = _theme_of(cfg)
        self.hotkey_note = ""
        self._hotkey = None
        self._server: ControlServer | None = None
        self._tray: QSystemTrayIcon | None = None
        self._closed = False

        self.bridge = EngineBridge(engine, self)
        self.ctx = Ctx(engine, self.bridge, cfg, self.theme, goto=self.goto, toggle_pill=self.toggle_pill,
                       apply_settings=self.apply_settings)
        tray_wanted = cfg.ui.tray if use_tray is None else use_tray
        self.tray_available = bool(tray_wanted) and QSystemTrayIcon.isSystemTrayAvailable()
        self.window = MainWindow(self.ctx, tray_enabled=self.tray_available)
        self.pill = Pill(self.bridge, cfg, self.theme)
        icon = app_icon()
        self.window.setWindowIcon(icon)
        self.pill.setWindowIcon(icon)

        self.bridge.event.connect(self.window.on_event)
        self.bridge.ui_command.connect(self.on_ui_command)
        self.window.quit_requested.connect(self.quit)
        self.bridge.attach()

        if self.tray_available:
            self._make_tray(icon)
        if use_hotkey:
            self.start_hotkey()
        if serve_control:
            self._start_control()
        if start_engine:
            threading.Thread(target=self._start_engine, name="mimic5-start", daemon=True).start()

    # ------------------------------------------------------------------ engine / control
    def _start_engine(self) -> None:
        try:
            self.engine.start(listen=self.start_listening)
        except Exception as exc:
            self.bridge.event.emit("error", {"where": "start", "message": str(exc)})

    def _start_control(self) -> None:
        srv = ControlServer(self.engine, self.cfg.control)
        srv.on("pill", lambda m: self._ctl("pill", str(m.get("arg") or m.get("text") or "toggle")))
        srv.on("show", lambda m: self._ctl("show", ""))
        srv.on("quit", lambda m: self._ctl("quit", ""))
        try:
            srv.start()
            self._server = srv
        except OSError as exc:
            self.bridge.event.emit("error", {"where": "control", "message": str(exc)})

    def _ctl(self, cmd: str, arg: str) -> dict:
        self.bridge.command(cmd, arg)  # hop to the GUI thread
        return {"ok": True}

    # ------------------------------------------------------------------ UI commands
    def on_ui_command(self, cmd: str, arg: str) -> None:
        if cmd == "pill":
            arg = (arg or "toggle").lower()
            if arg == "show":
                self.pill.present()
            elif arg == "hide":
                self.pill.hide()
            else:
                self.pill.toggle()
        elif cmd == "echo":
            self.bridge.echo_async()
        elif cmd == "show":
            self.show_window()
        elif cmd == "goto":
            self.goto(arg)
            self.show_window()
        elif cmd == "quit":
            self.quit()

    def show_window(self) -> None:
        self.window.showNormal()
        self.window.raise_()
        self.window.activateWindow()

    def goto(self, key: str) -> None:
        self.window.goto(key)

    def toggle_pill(self) -> None:
        self.pill.toggle()

    # ------------------------------------------------------------------ settings applied live
    def apply_settings(self) -> None:
        self.theme = _theme_of(self.cfg)
        self.ctx.theme = self.theme
        self.app.setStyleSheet(stylesheet(self.theme))
        self.window.apply_theme(self.theme)
        self.pill.apply_theme(self.theme)
        self.window.pill_btn.setText(f"Quick type   {pretty_hotkey(self.cfg.ui.pill_hotkey)}")
        self.stop_hotkey()
        self.start_hotkey()
        if self._tray is not None:
            self._tray.setVisible(bool(self.cfg.ui.tray))
            self.window.tray_enabled = bool(self.cfg.ui.tray)

    # ------------------------------------------------------------------ tray
    def _make_tray(self, icon: QIcon) -> None:
        tray = QSystemTrayIcon(icon, self)
        tray.setToolTip(f"{APP_NAME} {__version__}")
        menu = QMenu()
        a_pill = QAction("Quick type…", menu)
        a_pill.triggered.connect(lambda: self.pill.present())
        a_echo = QAction("Echo last clip now", menu)
        a_echo.triggered.connect(lambda: self.bridge.echo_async())
        a_open = QAction(f"Open {APP_NAME}", menu)
        a_open.triggered.connect(self.show_window)
        menu.addAction(a_pill)
        menu.addAction(a_echo)
        menu.addAction(a_open)
        menu.addSeparator()
        modes = menu.addMenu("Voice mode")
        for key, label, _h in MODE_INFO:
            act = QAction(label, modes)
            act.triggered.connect(lambda _c=False, k=key: self.engine.set_mode(k))
            modes.addAction(act)
        a_learn = QAction("Pause / resume learning", menu)
        a_learn.triggered.connect(self._toggle_learning)
        a_stop = QAction("Stop talking", menu)
        a_stop.triggered.connect(lambda: self.engine.interrupt())
        menu.addAction(a_learn)
        menu.addAction(a_stop)
        menu.addSeparator()
        a_quit = QAction("Quit", menu)
        a_quit.triggered.connect(self.quit)
        menu.addAction(a_quit)
        tray.setContextMenu(menu)
        tray.activated.connect(self._tray_activated)
        tray.show()
        self._tray = tray
        self._tray_menu = menu  # keep a reference: Qt does not take ownership

    def _tray_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            if self.window.isVisible() and not self.window.isMinimized():
                self.window.hide()
            else:
                self.show_window()
        elif reason == QSystemTrayIcon.ActivationReason.MiddleClick:
            self.pill.toggle()

    def _toggle_learning(self) -> None:
        self.engine.learning = not self.engine.learning
        self.engine.emit("status", learning=self.engine.learning)

    # ------------------------------------------------------------------ global hotkey
    def start_hotkey(self) -> None:
        spec = self.cfg.ui.pill_hotkey.strip()
        self.hotkey_note = ""
        if not spec:
            return
        if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland" or QGuiApplication.platformName().startswith("wayland"):
            self.hotkey_note = "Wayland does not allow global hotkeys: bind a key to the command `mimic5 quick` in your system settings."
            return
        try:
            combo = to_pynput_hotkey(spec)
            from pynput import keyboard

            self._hotkey = keyboard.GlobalHotKeys({combo: lambda: self.bridge.command("pill", "toggle")})
            self._hotkey.daemon = True
            self._hotkey.start()
        except ImportError:
            self.hotkey_note = "Install pynput for the global hotkey:  pip install pynput"
        except Exception as exc:
            self.hotkey_note = f"Global hotkey unavailable: {exc}"

    def stop_hotkey(self) -> None:
        hk, self._hotkey = self._hotkey, None
        if hk is not None:
            try:
                hk.stop()
            except Exception:
                pass

    # ------------------------------------------------------------------ shutdown
    def quit(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.app.quit()

    def shutdown(self, close_engine: bool = True) -> None:
        self.stop_hotkey()
        if self._server is not None:
            self._server.stop()
            self._server = None
        self.bridge.detach()
        if self._tray is not None:
            self._tray.hide()
        if close_engine:
            try:
                self.engine.close()
            except Exception:
                pass


# ============================================================================== entry points


def _make_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["mimic5"])
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(__version__)
    try:
        QGuiApplication.setDesktopFileName("mimic5")  # lets Wayland / COSMIC / GNOME match the window to mimic5.desktop and its icon
    except Exception:
        pass
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(app_icon())
    if sys.platform == "win32":
        try:  # so the taskbar shows our icon and groups our windows instead of showing python.exe's
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("5ivesaw.Mimic5")
        except Exception:
            pass
    return app


def run(cfg: Config | None = None, *, engine: Engine | None = None, show_pill: bool = False, start_listening: bool = True) -> int:
    """Open the app. Returns the process exit code."""
    cfg = cfg or Config.load()
    if engine is None:  # one instance only: a second launch just raises the first
        rep = send(cfg.control, "ping", 0.4)
        if rep and rep.get("ok"):
            send(cfg.control, {"cmd": "pill", "arg": "show"} if show_pill else {"cmd": "show"}, 0.8)
            print(f"{APP_NAME} is already running; brought it to the front.")
            return 0
    app = _make_app()
    app.setStyleSheet(stylesheet(_theme_of(cfg)))
    eng = engine or Engine(cfg)
    ctl = AppController(app, cfg, eng, start_listening=start_listening)
    if not (cfg.ui.start_minimized and ctl.tray_available):
        ctl.show_window()
    if show_pill or cfg.ui.pill_pinned:
        QTimer.singleShot(250, ctl.pill.present)

    try:
        signal.signal(signal.SIGINT, lambda *_: ctl.quit())
    except (ValueError, OSError):
        pass
    keepalive = QTimer()  # lets Python see Ctrl+C while Qt's loop runs
    keepalive.start(300)
    keepalive.timeout.connect(lambda: None)
    try:
        rc = app.exec()
    finally:
        ctl.shutdown(close_engine=engine is None)
    return int(rc)


# ------------------------------------------------------------------------------ screenshots


def demo_engine(cfg: Config) -> Engine:
    """An engine on a silent in-memory audio backend whose bank was filled from synthetic voices."""
    from mimic5.audio import MemoryBackend
    from mimic5.voicegen import SR, OracleASR, make_lobby

    lobby = make_lobby(seed=7)
    eng = Engine(cfg, backend=MemoryBackend(cfg.audio), asr=OracleASR(lobby, 25))
    for a in range(0, lobby.audio.size, SR // 50):
        if eng.feed(lobby.audio[a : a + SR // 50]):
            eng.learn_pending()
    eng.flush_vad()
    eng.learn_pending()
    return eng


def capture_screenshots(out_dir: str | os.PathLike[str], cfg: Config | None = None, scale: float = 2.0) -> list[Path]:
    """Render each page and the pill to PNG files without a display (QT_QPA_PLATFORM=offscreen)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if scale and "QT_SCALE_FACTOR" not in os.environ:
        os.environ["QT_SCALE_FACTOR"] = str(scale)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = cfg or Config.load()
    cfg.general.profile = "screenshots"
    cfg.ui.tray = False
    app = _make_app()
    app.setStyleSheet(stylesheet(_theme_of(cfg)))
    eng = demo_engine(cfg)
    eng.start(listen=False)
    eng.listening = True
    ctl = AppController(app, cfg, eng, start_engine=False, serve_control=False, use_tray=False, use_hotkey=False)
    ctl.window.resize(1100, 780)
    ctl.show_window()

    def pump(ms: int = 60) -> None:
        end = QTimer()
        end.setSingleShot(True)
        end.start(ms)
        while end.isActive():
            app.processEvents()

    # a believable moment: something heard, something said, the meter moving
    eng.emit("status", listening=True)
    for db in (-48.0, -36.0, -27.0, -22.0, -30.0, -24.0):
        eng.emit("level", db=db, floor=-52.0, speaking=True, muted=False)
    eng.emit("learned", text="there is someone behind you", added=5, clips=5, speaker=2, speaker_label="voice 2")
    eng.emit("learned", text="i think we should go", added=4, clips=4, speaker=1, speaker_label="voice 1")
    eng.say("hello i am really human and i think there is someone behind you")
    pump(120)
    files: list[Path] = []
    for key in ("home", "say", "bank", "setup", "about"):
        ctl.goto(key)
        pump(120)
        p = out / f"{key}.png"
        ctl.window.grab().save(str(p))
        files.append(p)
    ctl.pill.edit.setText("we should go behind you")
    ctl.pill.present()
    eng.emit("speaking", on=True, seconds=1.5)
    pump(260)
    p = out / "pill.png"
    ctl.pill.grab().save(str(p))
    files.append(p)
    ctl.pill.hide()
    ctl.shutdown(close_engine=True)
    return files
