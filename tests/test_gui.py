"""Real Qt tests (PySide6, off-screen). Skipped when PySide6 is not installed; CI runs them in the integration job."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.gui


@pytest.fixture(scope="session")
def qapp():
    from mimic5.gui.app import _make_app

    return _make_app()


def pump(qapp, cond, timeout: float = 4.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return bool(cond())


@pytest.fixture
def ctl(qapp, cfg):
    from mimic5.gui.app import AppController, demo_engine

    eng = demo_engine(cfg)
    eng.start(listen=False)
    eng.listening = True
    c = AppController(qapp, cfg, eng, start_engine=False, serve_control=False, use_tray=False, use_hotkey=False)
    c.show_window()
    qapp.processEvents()
    yield c
    c.pill.hide()
    c.window.hide()
    c.shutdown(close_engine=True)


def test_every_page_opens(ctl, qapp):
    from mimic5.gui.pages import PAGES

    assert [k for k, *_ in PAGES] == ["home", "say", "bank", "setup", "about"]
    for key, *_ in PAGES:
        ctl.goto(key)
        qapp.processEvents()
        assert ctl.window.current == key
    assert ctl.window.grab().width() > 400


def test_home_shows_live_events(ctl, qapp):
    home = ctl.window.pages["home"]
    ctl.goto("home")
    ctl.engine.emit("learned", text="hello there", added=2, clips=2, speaker=1, speaker_label="voice 1")
    ctl.engine.emit("level", db=-25.0, floor=-55.0, speaking=True, muted=False)
    assert pump(qapp, lambda: any("hello there" in home.feed.item(i).text() for i in range(home.feed.count())))
    ctl.engine.set_mode("chaos")
    assert pump(qapp, lambda: home.chips["chaos"].isChecked())


def test_pill_speaks_what_you_type(ctl, qapp):
    pill, eng = ctl.pill, ctl.engine
    pill.present()
    qapp.processEvents()
    assert pill.isVisible()
    before = eng.counters["said"]
    pill.edit.setText("hello i am really human")
    pill.submit()
    assert pump(qapp, lambda: eng.counters["said"] > before), "the engine never spoke"
    assert pump(qapp, lambda: "%" in pill.toast_main.text()), pill.toast_main.text()
    assert pill.edit.text() == ""
    assert pill.history.items[-1] == "hello i am really human"


def test_pill_history_modes_and_pin(ctl, qapp, cfg):
    from mimic5.config import Config

    pill = ctl.pill
    pill.history.add("first")
    pill.history.add("second")
    pill._history_older()
    assert pill.edit.text() == "second"
    pill._history_older()
    assert pill.edit.text() == "first"
    pill._history_newer()
    pill._history_newer()
    assert pill.edit.text() == ""
    before = cfg.planner.mode
    pill._cycle_mode()
    assert pump(qapp, lambda: pill.mode_btn.text() != "") and cfg.planner.mode != before
    pill.pin_btn.setChecked(True)
    assert Config.load().ui.pill_pinned is True  # persisted
    pill.pin_btn.setChecked(False)
    assert Config.load().ui.pill_pinned is False


def test_pill_escape_clears_then_hides(ctl, qapp):
    pill = ctl.pill
    pill.present()
    pill.edit.setText("something")
    pill._escape()
    assert pill.edit.text() == "" and pill.isVisible()
    pill._escape()
    assert not pill.isVisible()


def test_pill_reports_unknown_words(ctl, qapp):
    pill, eng = ctl.pill, ctl.engine
    pill.present()
    pill.edit.setText("zzyzx quibblefrotz")
    pill._preview()
    assert "will skip" in pill.toast_sub.text() or "0 of" in pill.toast_main.text()
    before = eng.counters["said"]
    pill.submit()
    assert pump(qapp, lambda: eng.counters["said"] > before)


def test_say_page_round_trip(ctl, qapp):
    say = ctl.window.pages["say"]
    ctl.goto("say")
    say.text.setPlainText("there is someone behind you")
    say._preview()
    assert say.hint.text()
    before = ctl.engine.counters["said"]
    say.speak()
    assert pump(qapp, lambda: ctl.engine.counters["said"] > before)
    assert pump(qapp, lambda: "%" in say.res_head.text())
    assert say.hist.count() >= 1


def test_bank_page_lists_and_edits(ctl, qapp):
    bank = ctl.window.pages["bank"]
    ctl.goto("bank")
    assert bank.table.rowCount() > 10 and bank.vtable.rowCount() >= 2
    bank.search.setText("the")
    bank._search_timer.timeout.emit()
    assert 0 < bank.table.rowCount()
    bank.search.setText("")
    bank.refresh()
    bank.table.selectRow(0)
    cid = bank._selected_clip_ids()[0]
    was = ctl.engine.store.rows[cid].pinned
    bank.toggle_pin()
    assert ctl.engine.store.rows[cid].pinned != was


def test_setup_page_validates_and_saves(ctl, qapp, cfg):
    from mimic5.config import Config

    setup = ctl.window.pages["setup"]
    ctl.goto("setup")
    setup.hotkey.setText("banana")
    setup.save()
    assert cfg.ui.pill_hotkey != "banana"
    setup.hotkey.setText("ctrl+shift+f9")
    setup.cap.setValue(300)
    setup.save()
    assert Config.load().ui.pill_hotkey == "ctrl+shift+f9" and Config.load().storage.cap_mb == 300
    setup.theme.setCurrentIndex(setup.theme.findData("light"))
    setup.save()
    assert ctl.theme == "light"
    setup.theme.setCurrentIndex(setup.theme.findData("dark"))
    setup.save()


def test_ui_commands_from_the_control_socket(ctl, qapp):
    ctl.on_ui_command("pill", "show")
    assert ctl.pill.isVisible()
    ctl.on_ui_command("pill", "hide")
    assert not ctl.pill.isVisible()
    ctl.on_ui_command("goto", "bank")
    assert ctl.window.current == "bank"


def test_orb_and_meter_paint(qapp):
    from mimic5.gui.widgets import IconButton, LevelMeter, Orb, Switch

    orb = Orb(64)
    for st in ("idle", "listening", "speaking", "paused", "deaf"):
        orb.set_state(st)
        orb.set_level(0.8)
        orb._tick()
        assert not orb.grab().isNull()
    meter = LevelMeter()
    meter.resize(300, 18)
    meter.set_db(-20.0, -50.0)
    assert not meter.grab().isNull()
    for kind in ("pin", "send", "echo", "close", "gear", "stop"):
        assert not IconButton(kind).grab().isNull()
    assert not Switch(True).grab().isNull()


def test_screenshots_are_rendered(qapp, cfg, tmp_path):
    from mimic5.gui.app import capture_screenshots

    out = Path(os.environ.get("MIMIC5_SHOT_DIR") or tmp_path / "shots")
    files = capture_screenshots(out, cfg)
    assert {f.stem for f in files} == {"home", "say", "bank", "setup", "about", "pill"}
    for f in files:
        assert f.stat().st_size > 2000, f


def test_icon_assets_load(qapp):
    from PySide6.QtGui import QPixmap

    from mimic5.gui.app import ASSETS, app_icon

    assert not QPixmap(str(ASSETS / "icon.png")).isNull()
    assert not app_icon().isNull()
