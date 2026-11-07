# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for Mimic-5 (one-folder build).

    pyinstaller --noconfirm --clean packaging/mimic5.spec

Produces dist/mimic5/ with two launchers sharing one runtime:
    mimic5      console program (CLI, daemon, self-test)
    mimic5-gui  the desktop app, without a console window
Speech models are not baked in; the release workflow copies them into dist/mimic5/models/.
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).resolve().parent  # noqa: F821 (SPECPATH is injected by PyInstaller)
SRC = ROOT / "src"

datas = [(str(SRC / "mimic5" / "assets"), "mimic5/assets")]
binaries = []
hiddenimports = ["_cffi_backend"]
hiddenimports += collect_submodules("mimic5")


def optional(pkg, *, libs=False, data=True, submodules=False):
    """Collect a package only when it is installed (extras are optional)."""
    global datas, binaries, hiddenimports
    try:
        __import__(pkg)
    except Exception:
        print(f"[mimic5.spec] optional package '{pkg}' not installed, skipping")
        return
    if data:
        datas += collect_data_files(pkg)
    if libs:
        binaries += collect_dynamic_libs(pkg)
    if submodules:
        hiddenimports += collect_submodules(pkg)


optional("vosk", libs=True)            # libvosk.{so,dll} lives inside the package and is dlopen'ed from there
optional("soundcard", libs=True)       # cffi headers (*.py.h) are read at import time
optional("pynput", data=False, submodules=True)  # platform backends are imported dynamically
optional("model2vec", data=True, submodules=True)

excludes = [
    "tkinter", "matplotlib", "IPython", "pytest",
    # big Qt add-ons we never touch (the QtCore / QtGui / QtWidgets trio is all the app needs)
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets",
    "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.Qt3DCore",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtBluetooth",
    "PySide6.QtLocation", "PySide6.QtPositioning", "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtWebChannel",
    "PySide6.QtWebSockets", "PySide6.QtDesigner", "PySide6.QtHelp",
]

a = Analysis(
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

ICON = str(SRC / "mimic5" / "assets" / "icon.ico") if sys.platform == "win32" else None

exe_cli = EXE(  # noqa: F821
    pyz, a.scripts, [],
    exclude_binaries=True, name="mimic5", console=True, icon=ICON,
    debug=False, strip=False, upx=False,
)
exe_gui = EXE(  # noqa: F821
    pyz, a.scripts, [],
    exclude_binaries=True, name="mimic5-gui", console=False, icon=ICON,
    debug=False, strip=False, upx=False,
)
coll = COLLECT(  # noqa: F821
    exe_cli, exe_gui, a.binaries, a.datas,
    strip=False, upx=False, name="mimic5",
)
