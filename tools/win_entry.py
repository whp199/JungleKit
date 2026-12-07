# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone Windows (.exe) PyInstaller entry point for JungleKit."""

from __future__ import annotations

import multiprocessing as mp
import sys
import traceback


def _run() -> None:
    mp.freeze_support()
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            reconf = getattr(stream, "reconfigure", None)
            if reconf is not None:
                try:
                    reconf(encoding="utf-8", errors="replace")
                except Exception:
                    pass
    from junglekit.__main__ import main

    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        # Keep the console open if double-clicked from Windows Explorer with no args.
        if getattr(sys, "frozen", False) and len(sys.argv) <= 1 and sys.stdin and sys.stdin.isatty():
            try:
                input("\nJungleKit hit an error. Press Enter to close...")
            except (EOFError, OSError):
                pass
        raise SystemExit(1)


if __name__ == "__main__":
    _run()
