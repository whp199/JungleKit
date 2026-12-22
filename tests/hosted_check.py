# SPDX-License-Identifier: AGPL-3.0-or-later
"""JungleKit inside an app that has buttons of its own (android/): the words that app sends, no drawing
while it is out of sight, the title that says what is playing, a button pressed during the start, and
companions that do not speak of keys.

Nothing is played and no terminal is touched.
Run with: python3 -I tests/hosted_check.py
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

_TMP = tempfile.TemporaryDirectory(prefix="junglekit_hosted_")
for _k in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME"):
    os.environ[_k] = _TMP.name
os.environ["JUNGLEKIT_HOSTED"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from junglekit.app import App                   # noqa: E402
from junglekit.companion import _KEY, Companion, load_all    # noqa: E402
from junglekit.config import DEFAULTS           # noqa: E402
from junglekit.telemetry import Telemetry       # noqa: E402
from junglekit.term import split_keys           # noqa: E402

HIDE, SHOW, HUSH, UNHUSH, PEEK = (f"\x1b[{n}~" for n in range(90, 95))


class Audio:
    enabled, proc, error, status, backend_name = True, 1, None, "playing", "none"

    def __init__(self):
        self.muted, self.events = [], []

    def poll_telemetry(self):
        return Telemetry.synthetic(time.time() % 60, genre="jungle", bpm=165, genre_variant=0)

    def set_muted(self, m): self.muted.append(m)
    def send_event(self, e, **kw): self.events.append(e)
    def start(self): pass
    def stop(self): pass


class Term:
    """Hands out `plan`, a list of (seconds, bytes from the app), and notes what comes back and when."""

    def __init__(self, plan):
        self.plan, self.t0, self.frames, self.titles = list(plan), time.perf_counter(), [], []

    def size(self): return 80, 40

    def write(self, data):
        t = time.perf_counter() - self.t0
        if data.startswith("\x1b]2;"):
            self.titles.append(data[4:-1])
        else:
            self.frames.append(t)

    def read_keys(self, timeout):
        end = time.perf_counter() + timeout
        while True:
            now = time.perf_counter()
            if self.plan and now - self.t0 >= self.plan[0][0]:
                return split_keys(self.plan.pop(0)[1])[0]
            if now >= end:
                return []
            time.sleep(min(0.005, end - now))


def play(plan, muted=False, boot=False):
    opts = argparse.Namespace(scene="ark", genre="jungle", genre_variant=0, bpm=None, mode="blocks", fps=30,
                              companion=None, show_companion=False, no_audio=True, mute=muted,
                              no_boot=not boot, screensaver=False)
    app = App(dict(DEFAULTS, audio=False, boot_sequence=boot), {}, opts)
    app.audio, app.audio_enabled = Audio(), True
    term = Term(plan)
    app.run(term)
    return app, term


def test_words():
    assert split_keys(HIDE + SHOW + HUSH + UNHUSH + PEEK + "n")[0] == \
        ["app-hide", "app-show", "app-hush", "app-unhush", "app-peek", "n"]


def test_hidden():
    _, term = play([(0.6, HIDE), (1.8, SHOW), (2.4, "q")])
    assert any(t < 0.6 for t in term.frames)
    assert not any(0.75 < t < 1.8 for t in term.frames), "drew while out of sight"
    back = min(t for t in term.frames if t >= 1.8) - 1.8
    assert back < 0.3, f"the first picture came {back:.2f} s after the app was back"
    assert term.titles and term.titles[0].endswith(" — Jungle · Focus"), term.titles
    assert len(term.titles) == len(set(term.titles)), "told the same title again"


def test_pause():
    app, _ = play([(0.2, HUSH), (0.3, UNHUSH), (0.5, "q")])
    assert app.audio.muted == [True, False] and not app.muted
    app, _ = play([(0.2, HUSH), (0.3, UNHUSH), (0.5, "q")], muted=True)
    assert app.audio.muted == [True, True] and app.muted, "a pause must not undo the listener's mute"


def test_button_during_start():
    app, _ = play([(0.3, "n"), (0.5, "q")], boot=True)
    assert app.audio.events == ["next"] and app.panel is None


def topics(node, path=""):
    for k, v in node.items():
        if isinstance(v, dict):
            yield from topics(v, f"{path}{k}.")
        else:
            yield path + k, v


def test_companions():
    for cid, data in load_all().items():
        full, app = (dict(topics(Companion(data, keys=k).lines)) for k in (True, False))
        assert full.keys() == app.keys(), f"{cid} has nothing left to say on {full.keys() - app.keys()}"
        assert any(_KEY.search(s) for v in full.values() for s in v), f"{cid}: a keyboard should still hear of keys"
        assert not any("[" in s or "]" in s for v in app.values() for s in v), cid
    app, _ = play([(0.2, "C"), (0.3, "C"), (0.4, "q")])
    assert not any(_KEY.search(s) for _, v in topics(app.companion.lines) for s in v)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"  {name}: ok")
    print("ALL hosted_check TESTS PASSED")
