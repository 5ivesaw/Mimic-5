"""Entry point of the frozen (PyInstaller) build.

One script, two executables: ``mimic5`` (console: CLI + daemon) and ``mimic5-gui`` (no console window).
Which one is running is decided by the executable's own name.
"""

import os
import sys
import traceback
from pathlib import Path


def _gui() -> bool:
    exe = Path(sys.executable if getattr(sys, "frozen", False) else sys.argv[0]).stem.lower()
    return exe.endswith("-gui")


def _fix_std_streams() -> None:
    """A windowed Windows build has no stdin/stdout/stderr; give libraries something harmless to write to."""
    for name, mode in (("stdin", "r"), ("stdout", "w"), ("stderr", "w")):
        if getattr(sys, name, None) is None:
            setattr(sys, name, open(os.devnull, mode, encoding="utf-8"))  # noqa: SIM115


def main() -> int:
    if _gui():
        _fix_std_streams()
        try:
            from mimic5.cli import gui_main

            return int(gui_main())
        except SystemExit as exc:
            return int(exc.code or 0) if isinstance(exc.code, int) or exc.code is None else 1
        except BaseException:  # nobody is watching a console: leave a note where the user can find it
            try:
                from mimic5.config import data_dir

                log = Path(data_dir()) / "crash.log"
                log.write_text(traceback.format_exc(), encoding="utf-8")
            except Exception:
                pass
            return 1
    from mimic5.cli import main as cli_main

    return int(cli_main())


if __name__ == "__main__":
    sys.exit(main())
