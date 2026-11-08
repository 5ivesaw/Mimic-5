"""Thread bridge between the engine (plain Python threads) and the Qt event loop.

The engine reports what happens through ``subscribe`` callbacks that run on its own threads. Touching
widgets from there would crash, so every event is re-emitted as a Qt signal; Qt queues it and delivers
it on the GUI thread. Commands that must not block the window (``say``, ``echo``, model downloads) run on a
short-lived worker thread and report back the same way.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Signal

from mimic5.engine import Engine


class EngineBridge(QObject):
    event = Signal(str, object)  # (kind, payload dict): status level heard latest_clip learned said echoed speaking mode speaker error puppet
    ui_command = Signal(str, str)  # (command, argument): pill show|hide|toggle, show, quit ... from the tray, hotkey, UDP
    task_done = Signal(str, object)  # (task name, result dict): finished background jobs (model download, doctor, ...)

    def __init__(self, engine: Engine, parent: QObject | None = None):
        super().__init__(parent)
        self.engine = engine
        self._attached = False

    # -- engine -> GUI -------------------------------------------------------------------------
    def attach(self) -> None:
        if not self._attached:
            self.engine.subscribe(self._on_engine)
            self._attached = True

    def detach(self) -> None:
        if self._attached:
            self.engine.unsubscribe(self._on_engine)
            self._attached = False

    def _on_engine(self, kind: str, data: dict) -> None:  # runs on an engine thread
        self.event.emit(kind, data)

    # -- GUI -> engine, off the GUI thread ---------------------------------------------------
    def say_async(self, text: str, mode: str | None = None, speaker: str | int | None = None) -> None:
        text = text.strip()
        if not text:
            return

        def work() -> None:
            try:
                self.engine.say(text, mode, speaker)
            except Exception as exc:  # a bad request must never take the window down
                self.event.emit("error", {"where": "say", "message": str(exc)})

        threading.Thread(target=work, name="mimic5-say", daemon=True).start()

    def echo_async(self) -> None:
        """Replay ``latest_clip.wav`` off the GUI thread."""

        def work() -> None:
            try:
                rep = self.engine.echo_last_clip()
                if not rep.get("ok"):
                    self.event.emit("error", {"where": "echo", "message": rep.get("error", "No clip yet")})
            except Exception as exc:
                self.event.emit("error", {"where": "echo", "message": str(exc)})

        threading.Thread(target=work, name="mimic5-echo", daemon=True).start()

    def run_task(self, name: str, fn: Callable[[], Any]) -> None:
        """Run ``fn`` on a worker thread; the result (or error) arrives as ``task_done(name, {...})``."""

        def work() -> None:
            try:
                out = {"ok": True, "result": fn()}
            except Exception as exc:
                out = {"ok": False, "error": str(exc)}
            self.task_done.emit(name, out)

        threading.Thread(target=work, name=f"mimic5-{name}", daemon=True).start()

    def command(self, cmd: str, arg: str = "") -> None:
        """Thread-safe: ask the GUI thread to do something (used by the control socket and the hotkey)."""
        self.ui_command.emit(cmd, arg)
