# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audio engine checks: style registry, sound bank and its workers, planning, offline rendering,
controls, the master's levels, the live engine when things go wrong, live client.

Nothing is played: renders go to arrays and files, and the live client feeds a silent stand-in
player.  The sound cache is a temporary directory unless JUNGLEKIT_BANK_DIR names one to reuse
(faster repeat runs).
Run with: python3 -I tests/audio_check.py
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
import inspect
import math
import multiprocessing
import multiprocessing.connection
import os
import pkgutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import types
import wave
from pathlib import Path

# Isolate the cache BEFORE importing junglekit: the audio log always lands in a temp dir, and so
# do the rendered sounds unless JUNGLEKIT_BANK_DIR is set.
_TMP = tempfile.TemporaryDirectory(prefix="junglekit_audio_")
os.environ["XDG_CACHE_HOME"] = str(Path(_TMP.name) / "cache")
_FRESH_BANK = not os.environ.get("JUNGLEKIT_BANK_DIR")
if _FRESH_BANK:
    os.environ["JUNGLEKIT_BANK_DIR"] = str(Path(_TMP.name) / "bank")
# The listening switches of junglekit/audio/tracks.py are the caller's business, not a test's
for _switch in ("JUNGLEKIT_SAMPLES", "JUNGLEKIT_WRITTEN"):
    os.environ.pop(_switch, None)

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import junglekit.audio
from junglekit import telemetry
from junglekit.audio import bank as bank_mod
from junglekit.audio import breakbeat, styles
from junglekit.audio import composer as composer_mod
from junglekit.audio import engine as engine_mod
from junglekit.audio.bank import Bank, Spec, spec
from junglekit.audio.composer import Composer
from junglekit.audio.core import BLOCK, SR
from junglekit.audio.engine import AudioClient, JungleEngine, default_workers, render_audio_array, render_wav
from junglekit.audio.render import NSTEMS, STEMS, BarPlan, Desk, Ev, Renderer
from junglekit.audio.styles import MOODS, STYLE_ORDER, STYLES, get_style
from junglekit.telemetry import Telemetry

# The engine imports its instrument modules on demand; load them all here, so that every process
# forked below works from the same code.
for _module in pkgutil.iter_modules(junglekit.audio.__path__):
    importlib.import_module(f"junglekit.audio.{_module.name}")

HAVE_FORK = "fork" in multiprocessing.get_all_start_methods()
CPUS = os.cpu_count() or 2

SEED = 42
STEP = 2.0                              # largest tempo move per bar, BPM
TEMPO_LIMITS = (40.0, 400.0)
PEAK_LIMIT = 10.0 ** (-0.9 / 20.0)      # the limiter ceiling of -1 dBFS plus a small tolerance
CLIP_SECONDS = 6.0
REFERENCE = ("jungle", 1, "drop", SEED, 12.0)       # the clip that other renders are held against
NEXT_BARS = 32                          # "next track" and a style change show a new track within this
GENRE_BARS = 4                          # a style change shows in the telemetry within this
FADE_BLOCKS = 8                         # mute and master changes have settled after this
MIN_SPEED = 2.0                         # offline rendering, times real time

STYLE_TITLES = {"atmospheric": "Atmospheric", "liquid": "Liquid", "jungle": "Jungle",
                "breakcore": "Drumfunk", "phonk": "Halftime", "drill": "Techstep"}
HOME_TEMPOS = {"atmospheric": 166.0, "liquid": 172.0, "jungle": 164.0,
               "breakcore": 170.0, "phonk": 160.0, "drill": 172.0}

# Telemetry fields that are plain floats in 0..1.
UNIT_FIELDS = ("cycle_phase", "beat_phase", "phrase_phase", "kick_env", "snare_env", "hat_env", "break_env",
               "sub_env", "bass_env", "lead_env", "pad_env", "fx_env", "l_rms", "r_rms", "stereo_width",
               "energy", "flux", "chaos")
# Every Telemetry field by the exact type it travels as.
TELEMETRY_TYPES = {
    float: ("bpm", "cps", "cycle", "break_speed", "bass_pitch_hz", "lead_pitch_hz") + UNIT_FIELDS,
    int: ("beat_index", "bar_index", "kick_hits", "snare_hits", "break_slice_idx", "break_slice_count",
          "chord_root_midi", "genre_variant", "track_index", "section_bar", "section_bars"),
    bool: ("break_reversed", "is_drop", "is_breakdown", "mix_in"),
    str: ("chord_quality", "genre", "pattern_text", "track_title", "section", "key_name", "mix_title"),
    tuple: ("active_layers",),
    np.ndarray: ("fft_bands", "fft_peaks", "waveform"),
}

CLIENT_METHODS = ("start", "stop", "poll_telemetry", "set_genre", "set_bpm", "set_layer_volume", "set_master",
                  "set_muted", "trigger_fill", "send_event")
CLIENT_ABSENT = ("set_pattern", "reset_patterns", "pattern_error", "active_patterns", "osc_out", "osc_in")
CLIENT_DEFAULTS = {"genre": "jungle", "variant": 0, "bpm": None, "volumes": None, "master": 0.82,
                   "muted": False, "backend": "auto", "enabled": True, "seed": None}

# Control messages a synchronous engine has to survive.
MALFORMED = (None, 42, "quit", (), ("nonsense", 1), ("vol",), ("vol", "nonsense", 0.5), ("vol", "pad", "loud"),
             ("vol", "pad", float("nan")), ("master",), ("master", "x"), ("master", float("nan")), ("mute",),
             ("genre",), ("genre", None, "x"), ("fill",), ("fill", 7), ("event",), ("event", 5, {}),
             ("event", "next", "now"), ("bpm",), ("bpm", "fast"), ("bpm", float("nan")), ("bpm", float("inf")))

# The bank finds builders by importing "package.module"; the test registers its own under this name.
BUILDERS = "audio_check.builders"
_BUILDS: list[str] = []

# Silent stand-in for a PCM player: takes raw s16le stereo 48 kHz from stdin at real-time rate, plays
# nothing, and keeps a line about how it was started and the audio it was given.
PLAYER = '''#!{python} -I
import os, sys, time
with open({started!r}, "a") as f:
    f.write(" ".join([str(os.getpid())] + sys.argv[1:]) + "\\n")
pcm = open({pcm!r}, "ab", buffering=0)
rate = 48000 * 4
t0, got, fd = time.monotonic(), 0, sys.stdin.fileno()
while True:
    want = int((time.monotonic() - t0 + 0.07) * rate) - got      # a 70 ms device buffer
    if want < 4096:
        time.sleep(0.005)
        continue
    data = os.read(fd, min(want, 65536))
    if not data:
        break
    got += len(data)
    pcm.write(data)
'''

# A player that lets the engine down: it keeps the same line about its start, takes no audio and
# is gone after half a second.
QUITTER = '''#!{python} -I
import os, sys, time
with open({started!r}, "a") as f:
    f.write(" ".join([str(os.getpid())] + sys.argv[1:]) + "\\n")
time.sleep(0.5)
'''


def _ok(text: str) -> None:
    print(f"  [ok] {text}", flush=True)


def _db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), 1e-12))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


# ----------------------------------------------------------------------------- job runner

def _sweep(pgid: int) -> bool:
    """Kill what is left of a process group; True if anything was."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        return False
    return True


def _logged(fn, args, log):
    """``fn(*args)`` while what this process and the ones it starts write to stderr goes to ``log``."""
    sys.stderr.flush()
    keep = os.dup(2)
    os.dup2(log.fileno(), 2)
    try:
        return fn(*args)
    finally:
        sys.stderr.flush()
        os.dup2(keep, 2)
        os.close(keep)


def _reported(label: str, log) -> None:
    """Fail when a job left a traceback on stderr: the engine carries on without a sound that failed
    to build or a bar that failed to render, and says so there.  Anything else goes on to stderr."""
    log.seek(0)
    said = log.read()
    assert "Traceback" not in said, f"{label}: the engine reports\n{said[:3000]}"
    sys.stderr.write(said)


def _farm_child(conn, fn, args, log) -> None:
    os.setpgrp()                        # the bank workers of the job join its group
    try:
        result = (True, _logged(fn, args, log))
    except BaseException:
        result = (False, traceback.format_exc())
    conn.send(result)
    conn.close()


def _farm(jobs: list[tuple], limit: int, timeout: float) -> list:
    """Run ``fn(*args)`` for every ``(label, fn, args)`` in a forked process; results in job order.

    At most ``limit`` jobs run at once.  Each job has its own process group, so a job that fails,
    or is still running ``timeout`` seconds after the start, goes away together with its workers.
    A job also fails when the engine reports a traceback while it runs.
    """
    logs = [tempfile.TemporaryFile("w+", dir=_TMP.name, encoding="utf-8", errors="replace") for _ in jobs]
    results: list = [None] * len(jobs)
    running: dict = {}                  # result pipe -> (job index, process)
    try:
        if not HAVE_FORK:
            for i, (label, fn, args) in enumerate(jobs):
                results[i] = _logged(fn, args, logs[i])
                _reported(label, logs[i])
            return results
        ctx = multiprocessing.get_context("fork")
        waiting = list(enumerate(jobs))[::-1]
        deadline = time.monotonic() + timeout
        sys.stdout.flush()              # a forked job must not inherit buffered text
        while waiting or running:
            while waiting and len(running) < limit:
                i, (_, fn, args) = waiting.pop()
                parent, child = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_farm_child, args=(child, fn, args, logs[i]))
                proc.start()
                child.close()
                running[parent] = (i, proc)
            ready = multiprocessing.connection.wait(list(running), timeout=1.0)
            if not ready and time.monotonic() > deadline:
                names = ", ".join(jobs[i][0] for i, _ in running.values())
                raise AssertionError(f"still running after {timeout:.0f} s: {names}")
            for conn in ready:
                i, proc = running.pop(conn)
                try:
                    ok, value = conn.recv()
                except EOFError:
                    ok, value = False, "the process died without a result"
                conn.close()
                proc.join(10.0)
                leaked = _sweep(proc.pid)
                _reported(jobs[i][0], logs[i])
                assert ok, f"{jobs[i][0]} failed:\n{value}"
                assert not leaked, f"{jobs[i][0]}: the engine left processes behind"
                results[i] = value
    finally:
        for _, proc in running.values():
            if not _sweep(proc.pid):
                proc.kill()
            proc.join()
        for log in logs:
            log.close()
    return results


# ----------------------------------------------------------------------------- style registry

def test_style_registry() -> None:
    assert STYLE_ORDER == ("atmospheric", "liquid", "jungle", "breakcore", "phonk", "drill")
    assert set(STYLES) == set(STYLE_ORDER)
    assert styles.STEM_KEYS == STEMS == ("breaks", "kick", "bass", "lead", "pad", "fx", "grit")
    assert styles.DEFAULT_VOLUMES == dict.fromkeys(STEMS, 0.8)
    assert styles.TEMPO_HOLD == TEMPO_LIMITS
    for key in STYLE_ORDER:
        style = STYLES[key]
        assert style.key == key and style.title == STYLE_TITLES[key], (key, style.title)
        assert style.subtitle.strip() and style.subtitle != style.title
        low, high = style.bpm_range
        assert style.default_bpm == HOME_TEMPOS[key]
        assert TEMPO_LIMITS[0] <= low <= style.default_bpm <= high <= TEMPO_LIMITS[1], (key, style.bpm_range)
        assert set(style.volumes) == set(STEMS) and all(0.0 <= v <= 1.0 for v in style.volumes.values())
        assert style.variant_labels == ("Focus", "Cruise", "Rave")

    assert [m.index for m in MOODS] == [0, 1, 2]
    assert [m.key for m in MOODS] == ["focus", "cruise", "rave"]
    assert [m.label for m in MOODS] == ["Focus", "Cruise", "Rave"]
    assert all(m.blurb.strip() for m in MOODS)
    assert MOODS[0].bpm_offset < MOODS[1].bpm_offset == 0.0 < MOODS[2].bpm_offset

    for key in STYLE_ORDER:
        for variant in range(3):
            assert get_style(key, variant) == (STYLES[key], MOODS[variant])
    for name in ("polka", "", None, 7):
        assert get_style(name, 1) == (STYLES["atmospheric"], MOODS[1]), name
    for alias, key in styles.ALIASES.items():
        assert key in STYLES and styles.style_key(alias) == key and get_style(alias, 0)[0] is STYLES[key]
    for key, title in STYLE_TITLES.items():
        assert styles.style_key(title) == key, f"the title {title!r} does not lead to its style"
    for variant, index in ((3, 0), (4, 1), (5, 2), (-1, 2), (300, 0)):
        assert get_style("jungle", variant)[1] is MOODS[index], variant

    assert telemetry.GENRE_DEFAULT_BPMS == {key: STYLES[key].default_bpm for key in STYLE_ORDER}
    _ok("style registry: six styles, three moods, fallbacks, home tempos shared with the telemetry table")


# ----------------------------------------------------------------------------- sound bank

def _build_tone(hz: float, seconds: float) -> np.ndarray:
    _BUILDS.append("tone")
    t = np.arange(int(seconds * SR)) / SR
    return np.stack([np.sin(2.0 * np.pi * hz * t), np.cos(2.0 * np.pi * hz * t)])


def _build_sheet(steps: int) -> dict:
    _BUILDS.append("sheet")
    return {"audio": np.linspace(-1.0, 1.0, 200 * steps).reshape(2, -1), "starts": np.arange(steps + 1) * 100,
            "label": ["k", "h", "s", "h"] * (steps // 4), "bpm": 166.0}


def _build_broken(reason: str) -> np.ndarray:
    raise RuntimeError(reason)


def _build_slow(seconds: float, level: float) -> np.ndarray:
    """A sound that takes its time."""
    time.sleep(seconds)
    return np.full((2, 480), level, dtype=np.float32)


def _build_swell(seconds: float, wait: float) -> np.ndarray:
    """A sustained sound that takes its time: one channel that rises from 0 to 1 over its length."""
    time.sleep(wait)
    return np.linspace(0.0, 1.0, int(seconds * SR), dtype=np.float32)


def _build_deadly(level: float, spare: str, keep: int) -> np.ndarray:
    """Kills the worker that builds it.  With ``spare`` (a file name) only the first one: the file is
    left behind, and whoever finds it gets a sound.  The process ``keep`` is never killed."""
    if spare and os.path.exists(spare):
        return np.full((2, 480), level, dtype=np.float32)
    assert os.getpid() != keep, "this sound is for a worker to build"
    if spare:
        Path(spare).touch()
    os.kill(os.getpid(), signal.SIGKILL)


def _register_builders() -> None:
    """Put the builders above where the bank looks for them, under the name ``BUILDERS``."""
    module = types.ModuleType(BUILDERS)
    module.tone, module.sheet, module.broken = _build_tone, _build_sheet, _build_broken
    module.slow, module.deadly, module.swell = _build_slow, _build_deadly, _build_swell
    sys.modules[BUILDERS] = module


def _until(done, seconds: float, what: str, step=None) -> None:
    """Wait until ``done()`` is true, calling ``step`` in between; fail with ``what`` after ``seconds``."""
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, f"{what} ({seconds:g} s)"
        if step is not None:
            step()
        time.sleep(0.01)


def test_bank() -> None:
    _register_builders()
    directory = str(Path(_TMP.name) / "bank_check")
    assert bank_mod.cache_dir() == os.environ["JUNGLEKIT_BANK_DIR"]

    tone = spec(f"{BUILDERS}:tone", _persist=True, hz=220.0, seconds=0.25)
    assert isinstance(tone, Spec) and tone.kwargs() == {"hz": 220.0, "seconds": 0.25}
    assert tone == spec(f"{BUILDERS}:tone", _persist=True, seconds=0.25, hz=220.0)
    others = [spec(f"{BUILDERS}:tone", hz=221.0, seconds=0.25), spec(f"{BUILDERS}:tone", hz=220.0, seconds=0.5),
              spec(f"{BUILDERS}:sheet", steps=16), spec(f"{BUILDERS}:sheet", steps=32)]
    assert len({tone.key, *(s.key for s in others)}) == 5, "a spec's key does not follow its arguments"

    # a persistent sound is built once and then read from disk
    sheet = spec(f"{BUILDERS}:sheet", _persist=True, steps=16)
    first = Bank(directory=directory)
    a, d = first.get(tone), first.get(sheet)
    first.close()
    assert a.dtype == np.float32 and a.shape == (2, SR // 4) and _BUILDS == ["tone", "sheet"]
    assert {tone.key + ".npy", sheet.key + ".npz"} <= set(os.listdir(directory))
    second = Bank(directory=directory)
    b, e = second.get(tone), second.get(sheet)
    assert second.built == 0 and _BUILDS == ["tone", "sheet"], "a persistent sound was built again"
    assert np.array_equal(a, b) and b.dtype == np.float32
    assert set(d) == set(e) == {"audio", "starts", "label", "bpm"}
    assert np.array_equal(d["audio"], e["audio"]) and np.array_equal(d["starts"], e["starts"])
    assert e["starts"].dtype == d["starts"].dtype and e["label"] == d["label"] and e["bpm"] == d["bpm"] == 166.0

    # a builder that fails yields None, once, and the bank carries on
    log: list[str] = []
    quiet = Bank(directory=directory, log=log.append)
    broken = spec(f"{BUILDERS}:broken", reason="no such drum")
    silent = spec(f"{BUILDERS}:tone", hz=float("nan"), seconds=0.1)
    assert quiet.get(broken) is None and quiet.get(broken) is None and quiet.get(silent) is None
    assert broken.key in quiet.failed and silent.key in quiet.failed and len(quiet.errors) == 2
    assert len(log) == 2 and "no such drum" in log[0] and "non-finite" in log[1]
    assert quiet.have(broken) and np.array_equal(quiet.get(tone), a)
    assert quiet.get(others[0]).shape == (2, SR // 4)
    quiet.close()
    second.close()

    # the same through worker processes
    notes = [spec(f"{BUILDERS}:tone", hz=55.0 * k, seconds=0.1) for k in range(1, 9)]
    inline = Bank(directory=directory)
    pool = Bank(workers=2, directory=directory, log=log.append).start()
    try:
        pool.request([broken, tone, sheet] + notes)
        pool.wait_all()
        assert pool.pending() == 0 and pool.get(broken) is None and len(pool.errors) == 1
        assert np.array_equal(pool.get(tone), a) and pool.get(sheet)["label"] == d["label"]
        for note in notes:
            assert pool.have(note) and np.array_equal(pool.get(note), inline.get(note))
        late = spec(f"{BUILDERS}:tone", hz=999.0, seconds=0.1)
        assert pool.get(late).shape == (2, SR // 10)
    finally:
        pool.close()
        inline.close()
    assert len(log) == 3 and "no such drum" in log[2]

    # the keys hold the versions of NumPy and Python
    runtime, bank_mod._RUNTIME = bank_mod._RUNTIME, "numpy 0.0|python 0.0"
    try:
        assert spec(f"{BUILDERS}:tone", _persist=True, hz=220.0, seconds=0.25).key != tone.key, \
            "a sound's key does not follow the versions of NumPy and Python"
    finally:
        bank_mod._RUNTIME = runtime

    # a sound in memory that is asked for again is in use: the memory budget throws out others first
    shelf = Bank(directory=directory)
    tones = [spec(f"{BUILDERS}:tone", hz=110.0 * k, seconds=0.1) for k in (1, 2, 3)]
    for s in tones:
        shelf.get(s)
    shelf.request([tones[0]])
    shelf.limit_memory(2.5 * bank_mod.nbytes(shelf.mem[tones[0].key]) / 1e6)
    assert [s.key in shelf.mem for s in tones] == [True, False, True], "a sound asked for again went first"
    shelf.close()

    # a bank that starts prunes the disk cache to its size, but leaves alone what was written or read lately
    pruned = Path(_TMP.name) / "bank_pruned"
    pruned.mkdir()
    for name, age in (("old.npy", 7200.0), ("lately.npy", 60.0), ("left.tmp", 900.0), ("busy.tmp", 30.0)):
        (pruned / name).write_bytes(bytes(400_000))
        os.utime(pruned / name, (time.time() - age, time.time() - age))
    starting = Bank(directory=str(pruned), disk_limit_mb=0.5).start()
    assert sorted(os.listdir(pruned)) == ["busy.tmp", "lately.npy"], f"at the start: {sorted(os.listdir(pruned))}"
    starting.close()
    assert sorted(os.listdir(pruned)) == ["busy.tmp", "lately.npy"], f"pruned at the end: {sorted(os.listdir(pruned))}"
    _ok("bank: keys follow the arguments and the versions of NumPy and Python, persistent sounds come back from "
        "disk, failed builders yield None, a sound asked for again is kept, the disk cache is pruned at the start "
        "and the end but not of what was used lately")


def test_bank_workers() -> None:
    """What the live engine asks of the bank: a wait that ends at a deadline, requests that can be
    taken back, and workers that are replaced when they die."""
    if not HAVE_FORK:
        print("  [skip] bank workers: this platform cannot fork them", flush=True)
        return
    _register_builders()
    directory = str(Path(_TMP.name) / "bank_check")
    log: list[str] = []
    lead, pad = STEMS.index("lead"), STEMS.index("pad")
    tone = spec(f"{BUILDERS}:tone", hz=440.0, seconds=0.1)
    pool = Bank(workers=2, directory=directory, log=log.append).start()
    crew = pool.pids()
    seen = set(crew)

    def refilled(what: str) -> None:
        _until(lambda: len(pool.pids()) == 2, 10.0, what, pool.pump)
        assert all(map(_alive, pool.pids())), what
        seen.update(pool.pids())

    try:
        assert len(crew) == 2 and all(map(_alive, crew))
        assert pool.get(tone) is not None and pool.ready(tone) and pool.have(tone)

        # live, a wait ends at the deadline: the sound is missing then and arrives later
        slow = spec(f"{BUILDERS}:slow", seconds=0.6, level=0.25)
        t0 = time.monotonic()
        pool.deadline = t0 + 0.1
        assert pool.get(slow) is None, "get() waited beyond the deadline"
        t1 = time.monotonic()
        assert pool.get(slow) is None and not pool.ready(slow) and not pool.have(slow)
        t2 = time.monotonic()
        waited = t1 - t0
        assert 0.09 <= waited < 0.5 and t2 - t1 < 0.1, f"waited {waited:.3f} s, then {t2 - t1:.3f} s"
        pool.deadline = t2 + 30.0
        sound = pool.get(slow)
        assert sound is not None and float(sound[0, 0]) == 0.25, "a sound that was late once never arrives"
        assert time.monotonic() - t2 < 10.0, "get() waited for the deadline although the sound was there"

        # a bar is rendered without a sound that is not ready, in time, and a later bar has it
        late = spec(f"{BUILDERS}:slow", seconds=0.8, level=0.5)
        renderer = Renderer(pool)

        def bar(number: int) -> np.ndarray:
            return renderer.render(BarPlan(number, 160.0, [Ev("lead", 0.0, late), Ev("pad", 2.0, tone)])).stems

        t0 = time.monotonic()
        pool.deadline = t0 + 0.05
        first = bar(0)
        took = time.monotonic() - t0
        assert renderer.missing == 1 and took < 0.6, f"{renderer.missing} sounds missing, the bar took {took:.2f} s"
        assert first.shape == (NSTEMS, 2, 72000) and not first[lead].any() and first[pad].any()
        _until(lambda: pool.ready(late), 10.0, "a sound that missed its bar is not built for a later one")
        pool.deadline = time.monotonic()            # no time to wait at all
        second = bar(1)
        assert renderer.missing == 1 and second[lead].any() and second[pad].any()

        # a sustained sound that was not ready in its bar comes in at the next bar line, from the point
        # it would have reached by then (as the live engine does it); what is over by then stays out
        swell = spec(f"{BUILDERS}:swell", seconds=4.0, wait=0.4)
        renderer = Renderer(pool)
        waiting = engine_mod._Late(renderer, pool)
        composed = [BarPlan(0, 120.0, [Ev("pad", 1.0, swell, 0.5), Ev("pad", 0.0, swell, 0.5, dur=0.5),
                                       Ev("breaks", 0.0, swell), Ev("lead", 0.0, tone)]),
                    BarPlan(1, 120.0, [Ev("lead", 0.0, tone)])]
        pool.deadline = time.monotonic() + 0.05
        plan = waiting.bring_in(composed[0], 0)
        first = renderer.render(plan).stems
        waiting.note(plan, 0, 0)
        assert plan is composed[0] and renderer.missing == 3 and not first[pad].any() and first[lead].any()
        assert [(ev.stem, ev.beat, at) for ev, at, _bar in waiting.waiting] == [("pad", 1.0, SR // 2)], \
            "of the three sounds left out, the one that goes on beyond the bar (and no drum) is to come in late"
        _until(lambda: pool.ready(swell), 10.0, "a sustained sound that missed its bar is not built")
        pool.deadline = time.monotonic()
        plan = waiting.bring_in(composed[1], 1)
        second = renderer.render(plan).stems
        waiting.note(plan, 2 * SR, 1)
        assert len(composed[1].events) == 1 and len(plan.events) == 2, "the late sound belongs in a copy of the plan"
        assert renderer.missing == 3 and not waiting.waiting and waiting.entered == 1
        # the bar is 2 s long and the sound was due half a second into the one before: it is 1.5 s in
        rise = np.linspace(0.0, 1.0, 4 * SR, dtype=np.float32)[3 * SR // 2:7 * SR // 2]
        heard, fade = second[pad][0], int(engine_mod.LATE_FADE["pad"] * SR)
        level = float(heard[-1] / rise[-1])
        assert 0.2 < level < 0.6 and np.allclose(heard[fade:], level * rise[fade:], atol=1e-5), \
            "a late sound does not go on from where it would have been"
        assert abs(float(heard[0])) < 1e-4 and np.all(heard[:fade] <= level * rise[:fade] + 1e-5) \
            and heard[fade // 2] < 0.9 * level * rise[fade // 2] \
            and np.array_equal(second[pad][0], second[pad][1]), "a late sound does not fade in"

        # requests that no worker has started on can be taken back
        pool.deadline = None
        busy = [spec(f"{BUILDERS}:slow", seconds=0.6, level=0.01 * k) for k in (1, 2)]
        line = [spec(f"{BUILDERS}:slow", seconds=0.0, level=0.1 * k) for k in (1, 2, 3, 4)]
        pool.request(busy)
        pool.request(line)
        assert pool.pending() == 6
        pool.cancel(line[1:] + busy + [tone, spec(f"{BUILDERS}:tone", hz=1.0, seconds=1.0)])
        assert pool.pending() == 3, "cancel() does not take back exactly the sounds that wait in line"
        pool.wait_all()
        assert [pool.ready(s) for s in busy + line] == [True, True, True, False, False, False]
        assert pool.get(line[1]) is not None, "a sound whose request was taken back cannot be asked for again"

        # a worker that dies costs time only: another one builds its sound and a new worker takes its place
        fragile = spec(f"{BUILDERS}:deadly", level=0.75, spare=str(Path(_TMP.name) / "spare"), keep=os.getpid())
        pool.request([fragile])
        pool.wait_all()
        assert pool.lost == 1 and pool.ready(fragile) and float(pool.get(fragile)[0, 0]) == 0.75
        refilled("a worker that died was not replaced")
        assert len(set(pool.pids()) & set(crew)) == 1

        # a sound that has cost two workers is given up; like every failed sound it is never ready
        poison = spec(f"{BUILDERS}:deadly", level=0.5, spare="", keep=os.getpid())
        broken = spec(f"{BUILDERS}:broken", reason="no such drum")
        pool.request([poison, broken])
        pool.wait_all()
        assert pool.lost == 3 and pool.get(poison) is None and pool.get(broken) is None
        for failed in (poison, broken):
            assert pool.have(failed) and not pool.ready(failed), failed
        assert "second" in pool.failed[poison.key] and "no such drum" in pool.failed[broken.key]
        refilled("the workers that a deadly sound killed were not replaced")

        # workers killed from outside while one of them builds a sound: the sound still arrives
        last = spec(f"{BUILDERS}:slow", seconds=0.3, level=0.125)
        pool.request([last])
        doomed = pool.pids()
        for pid in doomed:
            os.kill(pid, signal.SIGKILL)
        pool.wait_all()
        _until(lambda: not set(pool.pids()) & set(doomed), 10.0, "a dead worker is still on the books", pool.pump)
        assert pool.lost == 5 and pool.ready(last) and float(pool.get(last)[0, 0]) == 0.125, \
            f"{pool.lost} workers lost, and the sound: {pool.failed.get(last.key, 'not there')}"
        refilled("workers that were killed were not replaced")
        assert not set(pool.pids()) & set(crew), "a dead worker is still on the books"
        assert pool.get(spec(f"{BUILDERS}:tone", hz=880.0, seconds=0.1)).shape == (2, SR // 10)

        # two deaths are the end of a sound only when the sound did the killing: here one worker is killed
        # while it builds a sound, and the next one after the bank has given it the sound and before it can
        # start on it. (That one is stopped for the purpose, and the notice of the stop is taken here, so
        # that the bank holds it for a worker like any other.)
        twice = spec(f"{BUILDERS}:slow", seconds=0.3, level=0.375)
        pool.request([twice])
        builder = next(w[0] for w in pool._workers if w[2] == twice.key)
        idle = next(pid for pid in pool.pids() if pid != builder)
        os.kill(idle, signal.SIGSTOP)
        os.waitpid(idle, os.WUNTRACED)
        os.kill(builder, signal.SIGKILL)
        _until(lambda: any(w[0] == idle and w[2] == twice.key for w in pool._workers), 10.0,
               "the sound of a dead worker does not go to the next one", pool.pump)
        os.kill(idle, signal.SIGKILL)
        pool.wait_all()
        assert pool.lost == 7 and pool.ready(twice) and float(pool.get(twice)[0, 0]) == 0.375, \
            f"{pool.lost} workers lost, and the sound: {pool.failed.get(twice.key, 'not there')}"
        refilled("workers that were killed were not replaced")

        # a worker that somebody has stopped is replaced as well, and that is not held against the sound it
        # was building: two deaths are the end of a sound, two stops are not
        frozen = spec(f"{BUILDERS}:slow", seconds=0.4, level=0.0625)
        patience, bank_mod.STOP_LIMIT_S = bank_mod.STOP_LIMIT_S, 0.3
        try:
            pool.request([frozen])
            for _ in range(2):
                _until(lambda: any(w[2] == frozen.key for w in pool._workers), 10.0, "no worker takes the sound", pool.pump)
                builder = next(w[0] for w in pool._workers if w[2] == frozen.key)
                seen.add(builder)
                os.kill(builder, signal.SIGSTOP)
                _until(lambda: builder not in pool.pids(), 15.0, "a worker that was stopped stays on the books", pool.pump)
            pool.wait_all()
        finally:
            bank_mod.STOP_LIMIT_S = patience
        assert pool.lost == 9 and pool.ready(frozen) and float(pool.get(frozen)[0, 0]) == 0.0625, \
            f"a sound whose builders were stopped has failed or was not built again: {pool.failed.get(frozen.key)}"
        refilled("workers that were stopped were not replaced")
    finally:
        pool.close()
    assert not any(map(_alive, seen)), "close() left workers behind"
    lines = [sum(any(word in line for word in words) for line in log)
             for words in (("died", "does not take a job"), ("was stopped",), ("replacement",))]
    assert lines == [7, 2, 9], f"the log tells of {lines} workers that died, were stopped and were replaced:\n" + "\n".join(log)
    assert any("before it started on" in line for line in log), "the log does not tell which worker had not begun its sound"
    _ok(f"bank workers: a live wait ends at its deadline ({waited:.2f} s) and the sound arrives later, a bar is "
        f"rendered in {took * 1e3:.0f} ms without a sound that is not ready, a sustained sound that was late comes in "
        f"at the next bar line from where it would have been, requests in line can be taken back, "
        f"{pool.lost} dead or stopped workers replaced and their sounds built by others, a sound that kills two "
        f"workers fails, one whose worker was killed before it began or whose builders were stopped does not")


def test_bank_pool_loss() -> None:
    """Every worker lost at once (the system ran out of memory, say) costs a new pool, not the workers
    for the rest of the session; a pool that keeps dying is given up in the end, and its dead are reaped."""
    if not HAVE_FORK:
        print("  [skip] bank pool loss: this platform cannot fork workers", flush=True)
        return
    _register_builders()
    log: list[str] = []
    size = 6
    pool = Bank(workers=size, directory=str(Path(_TMP.name) / "bank_check"), log=log.append).start()
    killed: set[int] = set()

    def kill_all() -> None:
        for pid in pool.pids():
            os.kill(pid, signal.SIGKILL)
            killed.add(pid)

    try:
        assert len(pool.pids()) == size
        t0 = time.monotonic()
        kill_all()
        _until(lambda: len(pool.pids()) == size and not set(pool.pids()) & killed, 10.0,
               f"a pool of {size} that was lost once is not replaced in full", pool.pump)
        back = time.monotonic() - t0
        assert pool.n_workers == size and not any("keep dying" in line for line in log), log
        sound = spec(f"{BUILDERS}:slow", seconds=0.0, level=0.5)
        pool.request([sound])
        pool.wait_all()
        assert pool.ready(sound) and pool.build_seconds == 0.0, "the new pool does not build"
        lost = pool.lost

        def again() -> None:
            kill_all()
            pool.pump(0.05)

        _until(lambda: not pool._staffed(), 20.0, "a pool that keeps dying is never given up", again)
        assert "built on demand" in log[-1], log[-3:]
        _until(lambda: not any(map(_alive, killed)), 5.0, "the workers that were given up are not reaped", pool.pump)
    finally:
        pool.close()
    _ok(f"bank pool loss: {size} workers killed at once were all replaced in {back:.2f} s and built the next "
        f"sound; a pool that kept dying was given up after {pool.lost - lost} more losses, its dead reaped")


def test_bank_retirement() -> None:
    """A worker that has built its share of sounds makes way for a fresh one, which keeps the memory a long
    set leaves in the workers bounded: quietly, with every sound built and nothing counted as lost."""
    if not HAVE_FORK:
        print("  [skip] bank retirement: this platform cannot fork workers", flush=True)
        return
    _register_builders()
    log: list[str] = []
    jobs, bank_mod.WORKER_JOBS = getattr(bank_mod, "WORKER_JOBS", None), 3
    try:
        pool = Bank(workers=2, directory=str(Path(_TMP.name) / "bank_check"), log=log.append).start()
        first = set(pool.pids())
        try:
            sounds = [spec(f"{BUILDERS}:slow", seconds=0.0, level=0.01 * k) for k in range(1, 15)]
            pool.request(sounds)
            pool.wait_all()
            assert all(pool.ready(s) and pool.get(s) is not None for s in sounds), "a sound was not built"
            _until(lambda: len(pool.pids()) == 2, 5.0, "the pool is not back at two workers", pool.pump)
            retired = getattr(pool, "retired", 0)
            assert retired >= 2 and set(pool.pids()) - first, f"{retired} workers made way for fresh ones"
            assert pool.lost == 0 and not log, f"retiring workers counted as lost ({pool.lost}): {log}"
        finally:
            pool.close()
    finally:
        bank_mod.WORKER_JOBS = jobs
    _ok(f"bank retirement: {retired} workers made way for fresh ones after their share of {len(sounds)} sounds, "
        f"none counted as lost, nothing logged")


def _build_noisy(level: float) -> np.ndarray:
    """A sound whose builder has something to say on stderr."""
    print("a word from a builder", file=sys.stderr)
    return np.full((2, 480), level, dtype=np.float32)


def _job_held_stderr() -> tuple:
    """A worker forked while another thread is held up in a write to stderr (and holds the stream's
    lock), then given a sound whose builder writes to stderr: is the sound built, and is it heard?"""
    sys.modules[BUILDERS].noisy = _build_noisy
    read, write = os.pipe()
    keep = os.dup(2)
    os.dup2(write, 2)
    os.close(write)
    heard: list[bytes] = []

    def drain() -> None:
        while chunk := os.read(read, 1 << 16):
            heard.append(chunk)

    try:
        writer = threading.Thread(target=lambda: sys.stderr.write("-" * 1_000_000), daemon=True)
        writer.start()
        time.sleep(0.3)                     # the pipe is full: the writer waits, the lock held
        assert writer.is_alive()
        pool = Bank(workers=1, directory=str(Path(_TMP.name) / "bank_check")).start()
        drainer = threading.Thread(target=drain, daemon=True)
        drainer.start()
        try:
            noisy = spec(f"{BUILDERS}:noisy", level=0.5)
            pool.request([noisy])
            _until(lambda: pool.ready(noisy), 10.0, "a worker forked while stderr was busy hangs on its first word",
                   pool.pump)
        finally:
            pool.close()
    finally:
        os.dup2(keep, 2)
        os.close(keep)
    drainer.join(5.0)                       # the pipe's last writer is gone: the drain reads to its end
    return True, b"a word from a builder" in b"".join(heard)


def test_bank_stdio() -> None:
    if not HAVE_FORK:
        print("  [skip] bank stdio: this platform cannot fork workers", flush=True)
        return
    _register_builders()
    built, heard = _farm([("worker forked while stderr was busy", _job_held_stderr, ())], 1, 60.0)[0]
    assert built and heard, "a builder's word on stderr is lost"
    _ok("bank stdio: a worker forked while another thread held stderr builds its sound, and its builder is heard")


def _job_key(root: str, directory: str, edit=None) -> tuple:
    """In a program that starts now and has not seen the package ``jk_sounds`` yet: the key of one of
    its sounds, the sound, and whether it had to be built. ``edit`` (file name, text) replaces a file of
    the package once the program runs, the way an install does: written beside it, given the time stamp
    of an hour before and moved over it."""
    sys.path.insert(0, root)
    bank_mod._LOADED_NS = time.time_ns()
    if edit is not None:
        time.sleep(0.05)                    # beyond the grain of the file system's clock
        target = Path(root) / "jk_sounds" / edit[0]
        beside = target.with_suffix(".new")
        beside.write_text(edit[1])
        older = target.stat().st_mtime_ns - 3600 * 10 ** 9
        os.utime(beside, ns=(older, older))
        os.replace(beside, target)
    s = spec("jk_sounds.voice:tone", _persist=True, hz=220.0)
    bank = Bank(directory=directory)
    try:
        sound = bank.get(s)
        assert sound is not None, bank.errors
        return s.key, float(sound[0]), bank.built
    finally:
        bank.close()


def test_code_keys() -> None:
    """A sound's key follows the code that builds it, and nothing else."""
    sounds = {"kit": ("kit:hit", {"kit": "a", "piece": "snare", "vel": 0.9}),
              "machine": ("machines:hit", {"machine": "808", "voice": "sd"}),
              "break": ("breakbeat:render", {"name": "a", "bpm": 166.0}),
              "treated break": ("post:stretch", {"src": "breakbeat:render", "args": {"name": "a"}, "factor": 2.0}),
              "keys": ("keys:phrase", {"patch": "rhodes", "notes": [[0.0, 0.5, 60, 0.7]], "dur": 1.0}),
              "sampled keys": ("sampkeys:phrase", {"patch": "wurli", "notes": [[0.0, 0.5, 60, 0.7]], "dur": 1.0,
                                                   "pack": "0" * 32}),
              "singer": ("cuts:phrase", {"notes": [[0., .5, 69, .8]], "takes": [["sung.oh", "0" * 32, 110]]}),
              "sampled hit": ("sampler:hit", {"id": "a.b.1.1", "sha": "0" * 32, "vel": 0.8})}
    memos = (bank_mod._SRC, bank_mod._CODE, bank_mod._NAMED)       # the bank reads each file once per process
    read = bank_mod._read

    def keys(edited: str = "") -> dict:
        """The keys of ``sounds`` as they are when the file ``edited`` of the package has other bytes."""
        def reread(path: str) -> tuple:
            src, stamp = read(path)
            return (src + b"\n# edited\n" if os.path.basename(path) == edited else src), stamp

        for memo in memos:
            memo.clear()
        bank_mod._read = reread
        try:
            return {name: spec(fn, **kw).key for name, (fn, kw) in sounds.items()}
        finally:
            bank_mod._read = read
            for memo in memos:
                memo.clear()

    now = keys()
    assert now == keys() and len(set(now.values())) == len(sounds)

    def changed(edited: str) -> set:
        after = keys(edited)
        return {name for name in sounds if after[name] != now[name]}

    assert changed("core.py") == set(sounds), "an edit to core.py leaves a sound's key as it was"
    assert changed("breakbeat.py") == {"break", "treated break"}, "the keys do not follow breakbeat.py"
    assert "kit" in changed("kit.py") and "machine" in changed("machines.py")
    # the recorded piano is a builder of its own beside the modelled keys, which do not know it: its file moves
    # its own sounds only, the modelled keys' file moves both (a sampled phrase without its pack is the modelled
    # one), and the loader's file moves every sound that can play a recording, the break with its recorded kit too
    assert changed("sampkeys.py") == {"sampled keys"}, f"sampkeys.py moves the keys of {changed('sampkeys.py')}"
    assert changed("keys.py") == {"keys", "sampled keys"}, f"keys.py moves the keys of {changed('keys.py')}"
    assert changed("cuts.py") == changed("leads.py") == {"singer"}
    assert changed("sampler.py") == {"sampled keys", "sampled hit", "singer", "break", "treated break"}, \
        f"sampler.py moves the keys of {changed('sampler.py')}"
    planners = ("composer.py", "parts.py", "tracks.py", "motif.py", "forms.py", "render.py", "engine.py", "bank.py",
                "stylebook.py")
    for name in planners:
        assert not changed(name), f"an edit to {name} gives sounds new keys: {changed(name)}"

    # A package of its own, edited between one process and the next: voice.py imports shape.py
    # inside a function, shape.py imports deep.py, and nothing imports notes.py.
    root = Path(_TMP.name) / "packages"
    package = root / "jk_sounds"
    package.mkdir(parents=True)
    directory = str(Path(_TMP.name) / "bank_keys")
    born = time.time() - 3600.0

    def write(name: str, text: str, age: float) -> None:
        """A source file that was last edited ``age`` seconds after the others were written."""
        (package / name).write_text(text)
        os.utime(package / name, (born + age, born + age))

    def sound(edit=None) -> tuple:
        return _farm([("sound of an edited package", _job_key, (str(root), directory, edit))], 1, 60.0)[0]

    write("__init__.py", "", 0.0)
    write("voice.py", "import numpy as np\n\n\ndef tone(hz):\n    from .shape import level\n"
                      "    return np.full(64, level(), dtype=np.float32)\n", 0.0)
    write("shape.py", "from . import deep\n\n\ndef level():\n    return deep.LEVEL\n", 0.0)
    write("deep.py", "LEVEL = 0.25\n", 0.0)
    write("notes.py", "TEXT = 'one'\n", 0.0)
    key, level, built = sound()
    assert (level, built) == (0.25, 1) and sound() == (key, 0.25, 0), "a persistent sound was built again"
    write("deep.py", "LEVEL = 0.5\n", 600.0)
    edited = sound()
    assert edited[0] != key and edited[1:] == (0.5, 1), "a sound came from the cache of older code"
    write("notes.py", "TEXT = 'two'\n", 1200.0)
    assert sound() == (edited[0], 0.5, 0), "an edit to a module that the builder does not use cost a build"
    # a file replaced while the program runs, with the time stamp of an older copy: the sound is built from
    # what is there and not kept; the next program keeps it
    fresh = sound(("deep.py", "LEVEL = 0.75\n"))
    assert fresh[0] not in (key, edited[0]) and fresh[1:] == (0.75, 1), fresh
    assert not [name for name in os.listdir(directory) if name.startswith(fresh[0])], \
        "a sound of code that was replaced under the running program went into the cache"
    assert sound() == fresh and sound() == (fresh[0], 0.75, 0), "the next program does not keep the sound"

    # a worker that sees other code than the key was made from (it read the files after a replace) builds
    # the sound but keeps it off the disk; with the key's code it keeps it
    _register_builders()
    pool = Bank(workers=1, directory=directory).start()
    try:
        right = spec(f"{BUILDERS}:tone", _persist=True, hz=330.0, seconds=0.1)
        other = dataclasses.replace(spec(f"{BUILDERS}:tone", _persist=True, hz=660.0, seconds=0.1), code="v-other")
        pool.request([right, other])
        pool.wait_all()
        assert pool.ready(other) and pool.ready(right) and pool.build_seconds == 0.0
        assert os.path.exists(os.path.join(directory, right.key + ".npy")), "a worker does not keep a sound"
        assert not os.path.exists(os.path.join(directory, other.key + ".npy")), \
            "a worker kept a sound of other code than its key's"
    finally:
        pool.close()

    # a wrong imports.json (the parse of each file's imports, kept between programs) does not change a key
    keys, kept, elsewhere = _farm([("keys under a wrong imports.json", _job_imports, (directory,))], 1, 60.0)[0]
    assert len(set(keys)) == 1, f"a wrong entry in imports.json changes the key of a break: {keys}"
    assert kept and not elsewhere, "imports.json is not kept beside the sounds of the bank in use"
    # a builder whose source cannot be read when it is fingerprinted: its sounds are built, but kept off the disk
    fp, built, saved, said = _farm([("an unreadable builder", _job_unreadable, (directory,))], 1, 60.0)[0]
    assert not fp.startswith("v") and built and not saved, \
        f"a builder whose source could not be read: fingerprint {fp!r}, built {built}, kept on disk {saved}"
    assert "fx.py" in said, f"the bank does not say that it could not read fx.py: {said!r}"

    # Only the bank itself stays out of the fingerprints: with nothing left out, no module that makes or
    # treats sounds reaches one that plans, mixes or schedules, but the bank (``post`` fetches through it).
    planning = {"bank", "render", "engine", "composer", "parts", "tracks", "motif", "forms", "harmony", "stylebook",
                "styles"}
    assert bank_mod._NOT_SOUND == {"bank"}, f"the fingerprints leave out {sorted(bank_mod._NOT_SOUND)}"
    left_out, bank_mod._NOT_SOUND = bank_mod._NOT_SOUND, frozenset()
    try:
        for memo in memos:
            memo.clear()
        for module in pkgutil.iter_modules(junglekit.audio.__path__):
            if module.name not in planning:
                reached = {Path(path).stem for path, _ in bank_mod._code(module.name)[1]} & planning
                assert reached <= {"bank"}, f"the sounds of {module.name} would follow {sorted(reached)}"
    finally:
        bank_mod._NOT_SOUND = left_out
        for memo in memos:
            memo.clear()
    _ok(f"code keys: a sound's key follows its builder's file and the files that one imports (also inside "
        f"functions and through other modules), not {', '.join(planners)}; sampkeys.py moves the sampled keys "
        f"alone, keys.py those and the modelled keys, sampler.py every sound that can play a recording (sampled "
        f"keys and hits, breaks); an edited instrument is built anew, "
        f"one replaced under a running program (older time stamp kept) or seen otherwise by a worker is not kept; "
        f"{len(keys) - 1} wrong imports.json leave the key as it is")


def _job_imports(directory: str) -> tuple:
    """In a program of its own, whose environment names another sound cache than its bank's: the key
    of a break while imports.json says nothing, then each of a few wrong things, about breakbeat.py;
    what the file holds for breakbeat.py at the end; and whether the other cache got the file."""
    import hashlib
    import json
    elsewhere = os.path.join(directory, "environment")
    os.environ["JUNGLEKIT_BANK_DIR"] = elsewhere
    Bank(directory=directory)
    path = Path(directory) / "imports.json"
    digest = hashlib.blake2b(Path(breakbeat.__file__).read_bytes(), digest_size=16).hexdigest()
    mine = f"{bank_mod._PARSER}:{digest}"
    wrong = [{digest: [["a", "b", "c"]]}, {digest: []}, {mine: [["a", "b", "c"]]}, {mine: [[0, "kit"]]},
             {mine: "kit"}, {mine: [[1, "kit", "cymbals"]]}, None]
    keys = []
    for entry in [{}] + wrong:
        for memo in (bank_mod._SRC, bank_mod._CODE, bank_mod._NAMED):
            memo.clear()
        bank_mod._SEEN = None
        path.write_bytes(b"\x00\xff not json" if entry is None else json.dumps(entry).encode())
        keys.append(spec("breakbeat:render", name="a", bpm=166.0).key)
    return keys, json.loads(path.read_text()).get(mine), os.path.exists(elsewhere)


def _job_unreadable(directory: str) -> tuple:
    """In a program of its own, where fx.py cannot be read when it is first fingerprinted: the fingerprint of
    fx, whether a persistent sound of it is built, whether that sound went to the disk, and what the bank said."""
    import contextlib
    import io
    Bank(directory=directory)
    for memo in (bank_mod._SRC, bank_mod._CODE, bank_mod._NAMED):
        memo.clear()
    read = bank_mod._read

    def failing(path):
        if os.path.basename(path) == "fx.py":
            raise PermissionError(13, "Permission denied", path)
        return read(path)

    bank_mod._read = failing
    said = io.StringIO()
    with contextlib.redirect_stderr(said):
        s = spec("fx:echo_ir", _persist=True, delay=0.3)
        sound = Bank(directory=directory).get(s)
    saved = any(n.startswith(s.key) for n in os.listdir(directory))
    return bank_mod._code("fx")[0], sound is not None, saved, said.getvalue()


# ----------------------------------------------------------------------------- client surface

def test_client_surface() -> None:
    for name in CLIENT_METHODS:
        assert callable(getattr(AudioClient, name, None)), f"AudioClient.{name} is missing"
    for name in ("backend_name", "error"):
        assert isinstance(getattr(AudioClient, name, None), property), f"AudioClient.{name} is not a property"
    parameters = inspect.signature(AudioClient).parameters
    for name, default in CLIENT_DEFAULTS.items():
        assert name in parameters and parameters[name].default == default, f"AudioClient({name}=...)"

    before = multiprocessing.active_children()
    client = AudioClient(genre="midnight", variant=5, volumes={"pad": 0.5}, seed=3, enabled=False)
    for name in CLIENT_ABSENT:
        assert not hasattr(client, name), f"AudioClient has a member {name!r}"
    client.start()
    client.set_genre("liquid", 2)
    client.set_bpm(170.0)
    client.set_bpm(None)
    client.set_layer_volume("bass", 0.5)
    client.set_master(0.5)
    client.set_muted(True)
    client.trigger_fill("drop")
    client.send_event("next")
    assert client.poll_telemetry() is None and client.backend_name is None and client.error is None
    client.stop()
    assert multiprocessing.active_children() == before, "a disabled client started a process"
    _ok("client surface: methods and defaults as documented, no pattern or OSC members, disabled client inert")


# ----------------------------------------------------------------------------- planning

class _StubBank:
    """Stands in for the sound bank while planning: real break sheets, a dummy for every other sound."""
    n_workers = 0

    def __init__(self, sheets: dict):
        self.sheets = sheets
        self.dummy = np.zeros((2, 64), dtype=np.float32)

    def get(self, s: Spec, wait: bool = True):
        if s.fn != "breakbeat:render":
            return self.dummy
        sheet = self.sheets.get(s.kwargs().get("name")) or next(iter(self.sheets.values()))
        return {**sheet, "audio": self.dummy}

    def have(self, s: Spec) -> bool:
        return True


def _job_break_sheets() -> dict:
    """One real render of every catalog break without its audio: what the composer reads to chop it."""
    specs = {name: spec("breakbeat:render", _persist=True, name=name, bpm=166.0, seed=0, take=0)
             for name in breakbeat.CATALOG}
    bank = Bank(workers=default_workers()).start()
    try:
        bank.request(specs.values())
        bank.wait_all()
        sheets = {}
        for name, s in specs.items():
            sound = bank.get(s)
            assert sound is not None, f"break {name!r} failed to build:\n" + "\n".join(bank.errors)
            sheets[name] = {k: v for k, v in sound.items() if k != "audio"}
    finally:
        bank.close()
    return sheets


def _check_plan(plan) -> None:
    """Every number of a bar plan is finite and inside the range the renderer expects."""
    assert TEMPO_LIMITS[0] <= plan.bpm <= TEMPO_LIMITS[1], f"tempo {plan.bpm}"
    for ev in plan.events:
        assert ev.stem in STEMS and ev.deck in (0, 1) and isinstance(ev.src, Spec), ev
        numbers = (ev.beat, ev.gain, ev.pan, ev.offset, ev.dur, ev.fade_in, ev.fade_out, ev.speed, ev.space,
                   ev.echo, ev.nudge)
        assert all(math.isfinite(x) for x in numbers), ev
        assert -0.01 <= ev.beat < 4.0 + 1e-6, ev
        assert ev.beat * 60.0 / plan.bpm + ev.nudge >= -1e-9, ev         # nothing starts before its bar
        assert 0.0 <= ev.gain <= 2.5 and abs(ev.pan) <= 1.0, ev
        assert ev.offset >= 0.0 and ev.dur >= 0.0 and ev.speed > 0.0, ev
        assert ev.fade_in >= 0.0 and ev.fade_out >= 0.0, ev
        assert 0.0 <= ev.space <= 1.5 and 0.0 <= ev.echo <= 1.5, ev
    assert set(plan.buses) == {(deck, stem) for deck in (0, 1) for stem in STEMS}, sorted(plan.buses)
    for key, bus in plan.buses.items():
        assert all(0.0 <= g <= 2.0 for g in bus.gain), (key, bus)
        for sweep in (bus.lp, bus.hp):
            assert sweep is None or all(8.0 <= hz <= 22000.0 for hz in sweep), (key, bus)
        assert all(ir is None or isinstance(ir, Spec) for ir in (bus.space, bus.echo)), (key, bus)
        assert all(0.0 <= a < b <= 4.0 for a, b in bus.mute), (key, bus)
        assert 0.0 <= bus.duck <= 1.0, (key, bus)
    assert all(0.0 <= beat < 4.0 and 0.0 < depth <= 1.0 for beat, depth in plan.duck), plan.duck
    m = plan.marks
    for onsets in (m.kicks, m.snares, m.hats):
        assert all(0.0 <= beat < 4.0 and 0.0 <= velocity <= 1.0 for beat, velocity in onsets), onsets
    assert m.genre in STYLE_ORDER and m.variant in (0, 1, 2), (m.genre, m.variant)
    assert m.title and m.key_name and m.section and m.text, m
    assert m.track_index >= 0 and m.section_bar >= 0, m
    assert m.section_bars == 0 or m.section_bar < m.section_bars, (m.section, m.section_bar, m.section_bars)
    assert m.slice_count in (8, 16) and 0.0 <= m.intensity <= 1.0 and 0.0 <= m.chaos <= 1.0, m
    assert not (m.is_drop and m.is_breakdown), m.section
    assert set(m.layers) <= set(STEMS), m.layers
    # what the master is told about the bar's level: the fullest sections are the ones it levels the
    # set by, and only a lighter section may be given some make-up
    assert isinstance(m.full, bool) and math.isfinite(m.lift) and math.isfinite(m.under), (m.full, m.lift, m.under)
    assert 0.0 <= m.under <= 7.0 and 0.0 <= m.lift <= min(2.0, 1.5 * m.under) + 1e-9, (m.section, m.lift, m.under)
    assert not (m.full and m.lift > 0.0), m.section
    assert not m.full or {"breaks", "bass"} <= set(m.layers), (m.section, m.layers)


def _check_tempo_step(prev, plan, limit=STEP) -> None:
    """Between two bars the tempo moves by STEP at most, unless two tracks are being cut together."""
    assert plan.marks.track_index >= prev.marks.track_index
    if abs(plan.bpm - prev.bpm) > limit + 1e-6:
        cut = plan.marks.track_index != prev.marks.track_index or plan.marks.mix_title or prev.marks.mix_title
        assert cut, f"bar {plan.bar}: tempo {prev.bpm:.2f} -> {plan.bpm:.2f} without a cut"


def _random_control(comp: Composer, rng) -> None:
    r = rng.random()
    if r < 0.02:
        comp.set_genre(STYLE_ORDER[int(rng.integers(len(STYLE_ORDER)))], int(rng.integers(3)))
    elif r < 0.05:
        comp.fill(("fill", "drop", "build")[int(rng.integers(3))])
    elif r < 0.06:
        comp.set_bpm(float(rng.uniform(100.0, 230.0)))
    elif r < 0.07:
        comp.set_bpm(None)
    elif r < 0.08:
        comp.event("next")
    elif r < 0.085:
        comp.event("nonsense")


def _plan_run(sheets: dict, genre: str, variant: int, seed: int, bars: int, start, controls: bool) -> dict:
    """Plan ``bars`` bars and check each of them; returns what the run contained."""
    rng = np.random.default_rng(seed)
    comp = Composer(seed=seed, genre=genre, variant=variant, start=start, bank=_StubBank(sheets))
    titles, tracks, tempo, heard = set(), set(), [], dict.fromkeys(STEMS, 0)
    drops = breakdowns = full = lifted = 0
    prev = None
    for bar in range(bars):
        if controls:
            _random_control(comp, rng)
        assert all(isinstance(s, Spec) for s in comp.upcoming())
        plan = comp.plan()
        assert plan.bar == bar, (plan.bar, bar)
        _check_plan(plan)
        if prev is not None:
            limit = max(STEP, comp._manual_step) if plan.bar - comp._bpm_at < 4 else STEP
            _check_tempo_step(prev, plan, limit)
        titles.add(plan.marks.title)
        tracks.add(plan.marks.track_index)
        tempo.append(plan.bpm)
        for stem in {ev.stem for ev in plan.events}:
            heard[stem] += 1
        drops += plan.marks.is_drop
        breakdowns += plan.marks.is_breakdown
        full += plan.marks.full
        lifted += plan.marks.lift > 0.0
        prev = plan
    return {"titles": titles, "tempo": (min(tempo), max(tempo)), "heard": heard, "drops": drops,
            "breakdowns": breakdowns, "tracks": len(tracks), "full": full, "lifted": lifted}


def _job_plan(sheets: dict, genre: str, variant: int, seed: int) -> tuple[dict, dict]:
    """A set left alone from the top, and another one under random performer controls."""
    return (_plan_run(sheets, genre, variant, seed, 320, None, False),
            _plan_run(sheets, genre, variant, seed + 100, 240, "drop", True))


def _job_plan_controls(sheets: dict) -> dict:
    """Performer controls on the composer alone: seeds, tempo holds, next track, style changes, fills."""
    def composer(genre="jungle", variant=1, seed=SEED, start="drop") -> Composer:
        return Composer(seed=seed, genre=genre, variant=variant, start=start, bank=_StubBank(sheets))

    def play(comp: Composer, bars: int) -> list:
        plans = [comp.plan() for _ in range(bars)]
        for plan in plans:
            _check_plan(plan)
        return plans

    def same(a, b) -> bool:
        return dataclasses.astuple(a) == dataclasses.astuple(b)

    # the same seed plans the same set, whether or not the engine looks ahead; other seeds differ
    a, b = composer(), composer()
    for _ in range(48):
        a.upcoming()
        assert same(a.plan(), b.plan()), "two composers with the same seed disagree"
    first_titles = {play(composer(seed=seed), 1)[0].marks.title for seed in range(8)}
    assert len(first_titles) >= 4, first_titles

    # a tempo held from the start is clamped from the first bar
    first = {bpm: Composer(seed=SEED, genre="jungle", variant=1, bpm=bpm, bank=_StubBank(sheets)).plan().bpm
             for bpm in (10.0, 60.0, 150.25, 260.0, 480.0)}
    assert first == {10.: 40., 60.: 60., 150.25: 150.25, 260.: 260., 480.: 400.}, first

    # A manual jump ramps over four bars, is clamped, and survives a track change.
    low, high = STYLES["jungle"].bpm_range
    comp = composer()
    last = play(comp, 4)[-1]
    comp.set_bpm(480.0)
    plans = play(comp, 4)
    steps = np.diff([last.bpm] + [p.bpm for p in plans])
    assert plans[-1].bpm == TEMPO_LIMITS[1] and np.allclose(steps, (400 - last.bpm) / 4), steps
    comp.event("next")
    held = play(comp, NEXT_BARS)
    assert all(p.bpm == TEMPO_LIMITS[1] for p in held), "a held tempo moved during a track change"
    assert held[-1].marks.track_index > plans[-1].marks.track_index
    comp.set_bpm(5.0)
    plans = play(comp, 4)
    steps = np.diff([TEMPO_LIMITS[1]] + [p.bpm for p in plans])
    assert plans[-1].bpm == TEMPO_LIMITS[0] and np.allclose(steps, -90.), steps
    comp.set_bpm(None)
    assert low <= play(comp, 5)[-1].bpm <= high
    # inside one track a hold lets go at once, for None and for 0
    for release in (None, 0):
        comp = composer()
        home = play(comp, 2)[-1].bpm
        comp.set_bpm(high + 4.0)
        assert play(comp, 8)[-1].bpm == high + 4.0
        comp.set_bpm(release)
        back = [p.bpm for p in play(comp, 8)]
        assert back[-1] == home and max(np.abs(np.diff([high + 4.0] + back))) <= STEP + 1e-9, (release, back)
    # after a hold that spanned a track change, the next track is back inside the style's range
    comp = composer()
    comp.set_bpm(180.0)
    comp.event("next")
    held = play(comp, NEXT_BARS + 8)
    assert held[-1].bpm == 180.0 and held[-1].marks.track_index > held[0].marks.track_index
    comp.set_bpm(None)
    comp.event("next")
    back = play(comp, 2 * NEXT_BARS)[-1].bpm
    assert low <= back <= high, f"{2 * NEXT_BARS} bars after the release the tempo is {back:g} BPM"

    # "next" brings the next track within a bounded number of bars
    waits = []
    for i, genre in enumerate(STYLE_ORDER):
        for seed in (1, 2):
            comp = composer(genre, i % 3, seed, None if seed == 1 else "drop")
            index = play(comp, 5)[-1].marks.track_index
            comp.event("next")
            after = [p.marks.track_index for p in play(comp, NEXT_BARS)]
            assert after[-1] > index, f"{genre} seed {seed}: no new track {NEXT_BARS} bars after 'next'"
            waits.append(1 + next(n for n, x in enumerate(after) if x > index))

    # a style change is echoed at once and brings a new track that moves towards the style's tempo
    for i, genre in enumerate(STYLE_ORDER):
        target = STYLE_ORDER[(i + 3) % len(STYLE_ORDER)]
        low, high = STYLES[target].bpm_range
        comp = composer(genre, 0, 3, None)
        before = play(comp, 4)[-1]
        comp.set_genre(target, 5)
        after = play(comp, 2 * NEXT_BARS)
        assert (after[0].marks.genre, after[0].marks.variant) == (target, 2)
        assert after[NEXT_BARS - 1].marks.track_index > before.marks.track_index, (genre, target)
        assert after[-1].marks.title != before.marks.title
        away = [max(low - plan.bpm, plan.bpm - high, 0.0) for plan in (before, after[-1])]
        assert away[1] <= max(0.0, away[0] - STEP), (genre, target, before.bpm, after[-1].bpm)
    comp = composer()
    for name, key in (("midnight", "drill"), ("polka", "atmospheric"), ("Liquid", "liquid")):
        comp.set_genre(name, 1)
        assert play(comp, 1)[0].marks.genre == key, name

    # each kind of fill changes the bars that follow, and events of the same name do the same
    for kind in ("fill", "drop", "build"):
        plain, by_fill, by_event = composer(), composer(), composer()
        for comp in (plain, by_fill, by_event):
            play(comp, 4)
        by_fill.fill(kind)
        by_event.event(kind)
        untouched, filled, evented = play(plain, 3), play(by_fill, 3), play(by_event, 3)
        assert any(not same(x, y) for x, y in zip(untouched, filled)), f"fill({kind!r}) changes nothing"
        assert all(same(x, y) for x, y in zip(filled, evented)), f"event({kind!r}) differs from fill({kind!r})"
    return {"waits": waits, "first_titles": len(first_titles)}


def test_planning() -> None:
    sheets = _farm([("break sheets", _job_break_sheets, ())], 1, 240.0)[0]
    assert set(sheets) == set(breakbeat.CATALOG)
    combos = [(genre, variant) for genre in STYLE_ORDER for variant in range(3)]
    # a seed of its own for every combination, so that the sets differ in more than their style
    jobs = [(f"plan {genre}/{variant}", _job_plan, (sheets, genre, variant, SEED + i))
            for i, (genre, variant) in enumerate(combos)]
    jobs.append(("plan controls", _job_plan_controls, (sheets,)))
    *runs, facts = _farm(jobs, max(2, CPUS - 2), 240.0)

    for (genre, variant), (calm, wild) in zip(combos, runs):
        where = f"{genre}/{variant}"
        low, high = STYLES[genre].bpm_range
        assert low - 1e-6 <= calm["tempo"][0] <= calm["tempo"][1] <= high + 1e-6, (where, calm["tempo"])
        assert len(calm["titles"]) >= 2 and calm["tracks"] >= 2, (where, calm["titles"])
        for stem in ("breaks", "bass", "pad"):
            assert calm["heard"][stem] > 0, f"{where}: no {stem} in 320 bars"
        assert calm["breakdowns"] > 0, f"{where}: no breakdown in 320 bars"
        assert calm["full"] >= 32, f"{where}: {calm['full']} bars for the master to level the set by in 320 bars"
        assert calm["lifted"] > 0, f"{where}: no lighter section with drums in 320 bars"
        if variant > 0:
            assert calm["drops"] > 0, f"{where}: no drop in 320 bars"
        assert len(wild["titles"]) >= 2, (where, wild["titles"])
    # the Focus mood can stay below a drop for a long time, so its drops are counted over all styles
    assert sum(calm["drops"] for (_, variant), (calm, _) in zip(combos, runs) if variant == 0) > 0
    _ok(f"planning: {len(combos)} style x mood sets of 320 bars and as many of 240 bars under random controls, "
        f"every bar valid, {min(calm['tracks'] for calm, _ in runs)}..{max(calm['tracks'] for calm, _ in runs)} "
        f"tracks per set")
    _ok(f"plan controls: same seed same plan, {facts['first_titles']} first titles from 8 seeds, tempo holds, "
        f"style changes, fills, next track within {max(facts['waits'])} bars")


# ----------------------------------------------------------------------------- what makes a style

_GROOVES = ("groove", "drop", "peak", "switch")


def _job_style_drums(sheets: dict, genre: str, variant: int, seed: int, bars: int) -> dict:
    """A set left alone from a drop, counted in the grooves and drops of the track in front: drum bars, those with
    the strong snares on beat 3 alone (half time) and those with the clean two-step (strong kicks on 1 and the '&' of
    3 only, strong snares on 2 and 4 only); bass bars and those on a reese; loud half-time drop bars with the snare
    on beat 3 and those with the snare layer on that beat."""
    comp = Composer(seed=seed, genre=genre, variant=variant, start="drop", bank=_StubBank(sheets))
    n = dict.fromkeys(("drum", "half", "two_step", "bass", "reese", "half_drop", "layered"), 0)
    for _ in range(bars):
        front = comp._front(comp.bar)
        sec = front.tr.sec_at(front.local(comp.bar))[0]
        deck = front.tr.index % 2
        plan = comp.plan()
        if sec.kind not in _GROOVES:
            continue
        kicks = {round(4.0 * b) for b, v in plan.marks.kicks if v >= 0.6}
        snares = {round(4.0 * b) for b, v in plan.marks.snares if v >= 0.6}
        mine = [ev for ev in plan.events if ev.deck == deck]
        if kicks or snares:
            half = 8 in snares and not snares & {4, 12}
            n["drum"] += 1
            n["half"] += half
            n["two_step"] += kicks == {0, 10} and snares == {4, 12}
            if half and sec.kind == "drop" and "half-time" in sec.chops and sec.e >= 0.5 and sec.on["breaks"] >= 1.0:
                n["half_drop"] += 1
                # the layer is the one drum machine hit on the break stem, or the sampled clap that a track with a
                # sample pack plays in the 808 clap's place
                n["layered"] += any(ev.stem == "breaks" and ev.src.fn in ("machines:hit", "sampler:hit")
                                    and abs(ev.beat - 2.0) < 0.01 for ev in mine)
        # the bass lines of the track, not the held drone under it
        lines = [ev.src.kwargs() for ev in mine if ev.stem == "bass" and ev.src.fn == "bass:line"]
        lines = [kw for kw in lines if (kw.get("macro") or {}).get("decay") != 1.0]
        if lines:
            n["bass"] += 1
            n["reese"] += any(kw.get("patch") == "reese" for kw in lines)
    return n


def test_style_drums() -> None:
    sheets = _farm([("break sheets", _job_break_sheets, ())], 1, 240.0)[0]
    sets = [("phonk", 1, SEED), ("phonk", 2, SEED + 1), ("drill", 1, SEED), ("drill", 2, SEED + 1),
            ("jungle", 1, SEED), ("jungle", 2, SEED + 1)]
    runs = _farm([(f"drums {g}/{v}", _job_style_drums, (sheets, g, v, seed, 480)) for g, v, seed in sets],
                 max(2, CPUS - 2), 240.0)
    got = {}
    for (genre, variant, _), n in zip(sets, runs):
        where = f"{genre}/{variant}"
        assert n["drum"] >= 100 and n["bass"] >= 100, f"{where}: {n['drum']} drum and {n['bass']} bass bars in grooves"
        half, two_step, reese = n["half"] / n["drum"], n["two_step"] / n["drum"], n["reese"] / n["bass"]
        got[where] = (half, two_step, reese)
        if genre == "phonk":
            # Halftime: the snare on beat 3 in most of its grooves (the rest double up for the lift), with the
            # snare layer on it when the drop is loud
            assert half >= 0.5, f"{where}: the snare on beat 3 alone in {half:.0%} of the drum bars"
            assert n["half_drop"] >= 16 and n["layered"] >= 0.9 * n["half_drop"], \
                f"{where}: the snare layer on beat 3 in {n['layered']} of {n['half_drop']} loud half-time drop bars"
        elif genre == "drill":
            # Techstep: the clean two-step and the reese carry its grooves and drops
            assert two_step >= 0.5, f"{where}: the clean two-step in {two_step:.0%} of the drum bars"
            assert reese >= 0.6, f"{where}: a reese in {reese:.0%} of the bass bars"
        else:
            # while Jungle keeps its broken breaks and its rounder bass
            assert two_step <= 0.3, f"{where}: the clean two-step in {two_step:.0%} of the drum bars"
            assert reese <= 0.4, f"{where}: a reese in {reese:.0%} of the bass bars"
    _ok("style drums, in the grooves and drops: the snare on beat 3 alone "
        + ", ".join(f"{w} {x[0]:.0%}" for w, x in got.items() if w.startswith("phonk"))
        + "; the clean two-step " + ", ".join(f"{w} {x[1]:.0%}" for w, x in got.items() if not w.startswith("phonk"))
        + "; a reese " + ", ".join(f"{w} {x[2]:.0%}" for w, x in got.items() if not w.startswith("phonk"))
        + " of the bass bars")


def _job_techstep_moods(sheets: dict) -> dict:
    """Techstep in Focus from its first bar: the bass lines of the track in front, by the kind of section they play
    in; and in Rave from a drop: the chops its switch sections play."""
    from junglekit.audio import parts as parts_mod
    comp = Composer(seed=SEED, genre="drill", variant=0, start=None, bank=_StubBank(sheets))
    lines = {"groove": [], "light": []}
    for _ in range(640):
        front = comp._front(comp.bar)
        sec = front.tr.sec_at(front.local(comp.bar))[0]
        deck = front.tr.index % 2
        plan = comp.plan()
        got = [ev.src.kwargs() for ev in plan.events if ev.deck == deck and ev.stem == "bass" and ev.src.fn == "bass:line"]
        got = [kw.get("patch") for kw in got if (kw.get("macro") or {}).get("decay") != 1.0]
        if not got:
            continue
        if sec.role in ("intro", "build", "build_b", "breakdown"):
            lines["light"].append("reese" in got)
        elif sec.kind in ("groove", "drop") and sec.on["bass"] >= 1.0:
            lines["groove"].append("reese" in got)
    real, switch = parts_mod.chop_bar, []

    def record(ctx):
        out = real(ctx)
        if out is not None and ctx.sec.kind == "switch":
            switch.append(out[0]["id"])
        return out

    parts_mod.chop_bar = record
    try:
        comp = Composer(seed=SEED + 1, genre="drill", variant=2, start="drop", bank=_StubBank(sheets))
        for _ in range(1200):
            comp.plan()
    finally:
        parts_mod.chop_bar = real
    return {"lines": lines, "switch": switch, "skeleton": sorted(parts_mod._SKELETON)}


def test_techstep_moods() -> None:
    sheets = _farm([("break sheets", _job_break_sheets, ())], 1, 240.0)[0]
    got = _farm([("techstep moods", _job_techstep_moods, (sheets,))], 1, 240.0)[0]
    groove, light = got["lines"]["groove"], got["lines"]["light"]
    # Techstep is its reese in every mood: Focus plays its light line on it in the grooves and drops, and keeps the
    # sub for its intros, builds and breakdowns
    assert len(groove) >= 40 and len(light) >= 8, f"{len(groove)} groove and {len(light)} intro or build bass bars"
    assert sum(groove) >= 0.8 * len(groove), f"focus: a reese in {sum(groove)} of {len(groove)} groove bass bars"
    assert not any(light), f"focus: a reese in {sum(light)} of {len(light)} intro, build or breakdown bass bars"
    # its switch sections switch: they play chops of their own rather than the two-step of the grooves
    switch = got["switch"]
    on_skeleton = sum(c in got["skeleton"] for c in switch)
    assert len(switch) >= 32 and on_skeleton <= 0.3 * len(switch) and len(set(switch)) >= 4, \
        f"rave: {on_skeleton} of {len(switch)} switch bars on the two-step, {len(set(switch))} chops"
    _ok(f"techstep moods: focus plays its reese in {sum(groove)} of {len(groove)} groove bass bars and a sub in all "
        f"{len(light)} of its intros, builds and breakdowns; rave switch bars play {len(set(switch))} chops, "
        f"{on_skeleton} of {len(switch)} on the two-step")


# ----------------------------------------------------------------------------- the DJ

def _job_mix_requests(sheets: dict) -> dict:
    """'next' and the style key at any moment of a set, once or again before the first has shown: each brings its
    new track within the promised bars, a second press never puts off what the first started, and a track whose
    hand-over has begun is never thrown away."""
    def follow(base: Composer, presses: dict, done) -> int | None:
        """Bars from the first press until ``done(comp, marks)``, planned on a copy of ``base``."""
        comp = copy.deepcopy(base, {id(base.bank): base.bank})
        for n in range(2 * NEXT_BARS + 8):
            if comp.bar in presses:
                presses[comp.bar](comp)
            last = comp.places[-1]
            plan = comp.plan()
            if not any(p is last for p in comp.places):
                start = last.tin.g0 if last.tin is not None else last.g0
                assert start > plan.bar, f"bar {plan.bar}: a track heard since bar {start} was thrown away"
            if done(comp, plan.marks):
                return n + 1
        return None

    waits, sooner = [], 0
    for i, genre in enumerate(STYLE_ORDER):
        base = Composer(seed=SEED + i, genre=genre, variant=i % 3, start=None, bank=_StubBank(sheets))
        points, swapped = [24, 104], False
        while base.bar < 400 and (points or not swapped):
            m = base.plan().marks
            # past the swap bar the new track is the one on screen, and "next" skips the track after it
            t = base._trans_at(base.bar)
            after_swap = t is not None and t.g0 + t.swap < base.bar < t.g0 + t.bars - 1
            if points and base.bar == points[0]:
                points.pop(0)
            elif swapped or not after_swap:
                continue
            swapped = swapped or after_swap
            g, index = base.bar, m.track_index
            where = f"{genre}/{base.variant} bar {g}" + (" after a swap" if after_swap else "")

            def newer(comp, marks):
                return marks.track_index > index

            once = follow(base, {g: lambda c: c.event("next")}, newer)
            assert once is not None and once <= NEXT_BARS, f"{where}: 'next' showed a new track after {once} bars"
            waits.append(once)
            for k in (1, 4):
                twice = follow(base, {g: lambda c: c.event("next"), g + k: lambda c: c.event("next")}, newer)
                assert twice is not None and twice <= once, f"{where}: 'next' twice, {k} bars apart: {twice} > {once}"
            targets = [STYLE_ORDER[(i + j) % len(STYLE_ORDER)] for j in (1, 2, 4)]

            def arrived(comp, marks):
                return comp._front(comp.bar - 1).tr.style.key == targets[-1]

            def to(key):
                return lambda c: c.set_genre(key, c.variant)

            three = follow(base, {g + j: to(key) for j, key in enumerate(targets)}, arrived)
            one = follow(base, {g + 2: to(targets[-1])}, arrived)
            assert one is not None and three is not None and three <= one, \
                f"{where}: the style key three times in three bars brings the style after {three} bars, once {one}"
            sooner += three < one
        assert swapped, f"{genre}: no hand-over in 400 bars"
    return {"waits": (min(waits), max(waits)), "points": len(waits), "sooner": sooner}


def _job_mix_draw(sheets: dict) -> dict:
    """How the DJ picks a mixing recipe and where it happens, and the look-ahead that sounds are prepared from."""
    rng = np.random.default_rng(SEED)
    many, one = {"id": "many"}, {"id": "one"}

    def share(options: list, want, n: int = 4000) -> float:
        return sum(want(composer_mod._pick(rng, options)) for _ in range(n)) / n

    # a recipe that fits many cues is picked no more often than one that fits a single cue at the same weight
    both = [(1.0, many, 8 * k, 0, 1.0, 1.0) for k in range(20)] + [(1.0, one, 64, 0, 1.0, 1.0)]
    got = share(both, lambda o: o[1] is many)
    assert abs(got - 0.5) < 0.05, f"a recipe offered 20 times is picked {got:.0%} of the time against one offered once"
    # each recipe weighs what its best option weighs, and its options are then drawn by their own weights
    got = share([(0.5, many, 8, 0, 1.0, 1.0), (0.2, many, 16, 0, 1.0, 1.0), (1.0, one, 8, 0, 1.0, 1.0)],
                lambda o: o[1] is many)
    assert abs(got - 1.0 / 3.0) < 0.04, f"best options of 0.5 and 1.0: the first recipe is picked {got:.0%}"
    got = share([(0.9, many, 8, 0, 1.0, 1.0), (0.1, many, 16, 0, 1.0, 1.0)], lambda o: o[2] == 8)
    assert abs(got - 0.9) < 0.03, f"options of 0.9 and 0.1 within a recipe: the first is picked {got:.0%}"
    # an option that leaves a hole in the set is taken only when nothing else is left
    assert share([(0.05, many, 8, 0, 1.0, 1.0), (5.0, one, 8, 0, 0.08, 1.0)], lambda o: o[1] is one, 400) == 0.0
    assert composer_mod._pick(rng, [(0.08, many, 8, 0, 0.08, 1.0), (0.02, one, 8, 0, 0.02, 1.0)])[4] < 1.0
    # within the recipe picked, an out bar past the mood's window is taken only when none inside it is offered
    got = share([(0.1, many, 96, 0, 1.0, 1.0), (0.3, many, 160, 0, 1.0, 0.3)], lambda o: o[2] == 160, 400)
    assert got == 0.0, f"an out bar past the window is picked {got:.0%} of the time against one inside it"
    assert composer_mod._pick(rng, [(0.3, many, 160, 0, 1.0, 0.3)])[2] == 160
    # only a hand-over that leaves nothing but the two tracks' music up counts as one without a beat
    beatless = {rec["id"] for rec in composer_mod.SB.DJ_TRANSITIONS if composer_mod._beatless(rec)}
    assert beatless == {"ambient_wash_16"}, beatless

    # every place a set picks from offers each recipe, out bar and cue once, and a clean option beats a hole
    picks = []
    real = composer_mod._pick

    late = []                       # per pick: inside the window, or nothing inside it offered for that recipe

    def record(gen, options):
        out = real(gen, options)
        picks.append(([(o[1]["id"], o[2], o[3], o[4]) for o in options], out[4]))
        late.append(out[5] >= 1.0 or all(o[5] < 1.0 for o in options if o[1] is out[1] and o[4] >= 1.0))
        return out

    composer_mod._pick = record
    try:
        for i, genre in enumerate(STYLE_ORDER):
            comp = Composer(seed=SEED + i, genre=genre, variant=i % 3, start=None, bank=_StubBank(sheets))
            for _ in range(480):
                comp.plan()
    finally:
        composer_mod._pick = real
    assert len(picks) >= 2 * len(STYLE_ORDER), len(picks)
    for options, hole in picks:
        assert len({o[:3] for o in options}) == len(options), f"an option offered twice: {options}"
        assert hole >= 1.0 or all(o[3] < 1.0 for o in options), f"a hole was picked over a clean option: {options}"
    assert all(late), f"{late.count(False)} of {len(late)} picks took an out bar past the window over one inside it"

    # the bars the engine is about to play, as the look-ahead has them; asking plans nothing
    comp = Composer(seed=SEED, genre="jungle", variant=1, start="drop", bank=_StubBank(sheets))
    assert comp.upcoming(bars=2) == [] and not comp._ahead, "upcoming(bars=2) planned bars of its own"
    for _ in range(12):
        ahead = {sp.key for sp in comp.upcoming()}
        near = [sp.key for sp in comp.upcoming(bars=2)]
        want = list(dict.fromkeys(sp.key for g in (comp.bar, comp.bar + 1) for sp in comp._ahead[g][1]
                                  if isinstance(sp, Spec)))
        assert near == want and set(near) <= ahead, (near, want)
        comp.plan()
    return {"picks": len(picks)}


def _job_mix_marks(sheets: dict) -> dict:
    """The pads of two tracks in keys a note apart in a hand-over without a beat, and the marks of the bars in
    which a hand-over holds the drums out."""
    washes = held_out = breakdowns = drummed = own = late = 0
    low = 0.0                       # the summed pad level of such a wash against the one its recipe has for the two
    least = 2.0                     # the least summed pad or lead bus of a late breakdown swap's two decks
    step = 0.0                      # the largest jump (dB) of their summed pads across a bar line up to the hand-over
    ended = None                    # their summed pads at the end of the bar before
    irs = {"wash": None, "freeze": None, "long": None}

    def pad_gain(comp, pl, g):
        """What the recipe makes of a deck's pad bus in bar g."""
        buses = {stem: composer_mod.Bus(gain=(1.0, 1.0)) for stem in STEMS}
        comp._overlay(pl, g, buses, None, irs)
        return buses["pad"].gain

    def drums_up(comp, plan, g, front):
        """Does the deck that is not in front play drums in bar g with its drum buses up?"""
        for pl in comp._active(g):
            on, d = pl.tr.sec_at(pl.local(g))[0].on, pl.tr.index % 2
            if d != front and (on["breaks"] > 0.0 or on["kick"] > 0.0) \
                    and max(plan.buses[(d, "breaks")].gain + plan.buses[(d, "kick")].gain) >= 0.25:
                return True
        return False

    # focus sets with washes a note apart; a rave and a cruise set whose hand-overs hold the front deck's drums
    # out while the new track's play (a quick blend's last bar before the swap, a breakdown swap's build); a focus
    # set whose breakdown swap builds the new track's drums under a breakdown of the old track's own; a cruise set
    # whose breakdown swap a note apart brings the new track in only at its ninth bar. The focus set of the
    # breakdown swap is 1037 while every track plays a written arrangement and 1052 where tracks walk a form of
    # their own ("form" in tracks.GENERATIVE): both are played, so the case is met either way
    sets = [(genre, 0, seed, 320) for genre in STYLE_ORDER for seed in (6, 26)] \
        + [("jungle", 2, 4, 121), ("atmospheric", 1, 3, 185), ("atmospheric", 0, 1037, 330),
           ("atmospheric", 0, 1052, 330), ("liquid", 1, 44, 105), ("liquid", 1, 560, 105)]
    for genre, variant, seed, bars in sets:
        comp = Composer(seed=seed, genre=genre, variant=variant, start=None, bank=_StubBank(sheets))
        done = False
        while comp.bar < bars and not done:
            plan = comp.plan()
            m, g = plan.marks, plan.bar
            front = m.track_index % 2
            if m.mix_title and drums_up(comp, plan, g, front):
                # the other track's drums play: the mix is a groove or a build, not a breakdown, even where the
                # front track is in a breakdown of its own
                fr = comp._front(g)
                sec = fr.tr.sec_at(fr.local(g))[0]
                own += sec.kind in ("ambient", "rollout") or sec.role == "breakdown"
                assert not m.is_breakdown, \
                    f"{genre}/{variant} seed {seed} bar {g}: BREAKDOWN while the other deck's drums play"
            if m.mix_title and max(plan.buses[(front, "breaks")].gain + plan.buses[(front, "kick")].gain) < 0.25:
                held_out += 1
                assert not m.is_drop, f"{genre} seed {seed} bar {g}: a drop while a mix holds out the drums"
                breakdowns += m.is_breakdown
                drummed += drums_up(comp, plan, g, front)
            t = comp._trans_at(g)
            if t is not None and t.rec["id"] == "breakdown_swap_16" and t.dist > 0:
                # the new track comes in after the bar over which the pads would change hands: the old pad and lead
                # hold on until the new ones are there, so that the two decks never leave a bar line without either
                new = next(p for p in comp.places if p.tin is t)
                old = next(p for p in comp.places if p.tout is t)
                i, where = g - t.g0, f"{genre}/{variant} seed {seed}, breakdown swap at bar {t.g0}"
                if new.g0 - t.g0 > composer_mod._pads_change(t.rec):
                    late += i == 0
                    ended = None if i == 0 else ended
                    plays = [p.g0 <= g and p.tr.sec_at(p.local(g))[0].on["pad"] > 0.0 for p in (old, new)]
                    for k in (0, 1):
                        if 0 < i + k < t.bars:
                            pads = math.hypot(*(plan.buses[(p.tr.index % 2, "pad")].gain[k] * on
                                                for p, on in zip((old, new), plays)))
                            leads = math.hypot(*(plan.buses[(p.tr.index % 2, "lead")].gain[k] for p in (old, new)))
                            least = min(least, leads, pads if any(plays) else 2.0)
                            assert pads >= 0.05 or not any(plays), f"{where}: no pad at bar line {i + k} ({pads:.2f})"
                            assert leads >= 0.05, f"{where}: both lead buses shut at bar line {i + k} ({leads:.2f})"
                            # up to the bar of the hand-over the pads glide on: a track that is not in yet counts
                            # with the section it comes in on, so its lift does not step the old pad up
                            if k == 0 and ended is not None and i <= new.g0 - t.g0 + 1 and min(pads, ended) > 0.05:
                                jump = 20.0 * math.log10(pads / ended)
                                step = max(step, abs(jump))
                                assert abs(jump) < 0.5, f"{where}: the pads jump {jump:+.2f} dB at bar line {i}"
                            if k == 1:
                                ended = pads
            if t is None or t.rec["id"] != "ambient_wash_16" or t.dist == 0 or variant:
                continue
            new = next(p for p in comp.places if p.tin is t)
            old = next(p for p in comp.places if p.tout is t)
            pad_in, pad_out = plan.buses[(new.tr.index % 2, "pad")].gain, plan.buses[(old.tr.index % 2, "pad")].gain
            i, where = g - t.g0, f"{genre} seed {seed}, wash bar {g - t.g0 + 1}"
            washes += i == 0
            done = i == t.bars - 1
            # the pads change hands over the bar before the swap, and the new one is up from the swap on
            assert i >= t.swap - 1 or max(pad_in) == 0.0, f"{where}: the new pad is in at {pad_in}"
            assert i < t.swap or max(pad_out) == 0.0, f"{where}: the old pad is still up at {pad_out}"
            assert i != t.swap or pad_in[0] >= 0.25, f"{where}: the new pad starts the swap bar at {pad_in}"
            # at every bar line the pad that plays holds the level the recipe gives the two pads together
            got_in, got_out = pad_gain(comp, new, g), pad_gain(comp, old, g)
            for k in (0, 1):
                both = [10.0 ** (row[min(i + k, len(row) - 1)] / 20.0) if row[min(i + k, len(row) - 1)] > -90.0
                        else 0.0 for row in (t.rec["A"]["music"], t.rec["B"]["music"])]
                if i + k >= t.bars:
                    both[1] = 1.0
                db = 20.0 * math.log10(max(1e-9, math.hypot(got_in[k], got_out[k])) / math.hypot(*both))
                low = min(low, db)
                assert db > -1.5, f"{where}: the pads are {db:.1f} dB under the level the wash has for the two"
    assert washes > 0 and held_out > 0 and breakdowns > 0 and drummed > 0 and own > 0 and late > 0, \
        (washes, held_out, breakdowns, drummed, own, late)
    return {"washes": washes, "held_out": held_out, "breakdowns": breakdowns, "drummed": drummed, "low": low,
            "own": own, "late": late, "least": least, "step": step}


def test_dj_model() -> None:
    sheets = _farm([("break sheets", _job_break_sheets, ())], 1, 240.0)[0]
    jobs = [("mix requests", _job_mix_requests, (sheets,)), ("mix draw", _job_mix_draw, (sheets,)),
            ("mix marks", _job_mix_marks, (sheets,))]
    requests, draw, marks = _farm(jobs, max(2, min(3, CPUS - 2)), 240.0)
    _ok(f"mix requests: 'next' at {requests['points']} points of 6 sets, after a swap too, shows a new track within "
        f"{requests['waits'][0]}..{requests['waits'][1]} bars; pressed twice never later; the style key three "
        f"times never later than once ({requests['sooner']} sooner)")
    _ok(f"mix draw: recipes by their best option, holes as a last resort, an out bar past the window only where the "
        f"recipe has none in it, each option once in {draw['picks']} picks, look-ahead of the next two bars")
    _ok(f"mix marks: {marks['washes']} washes a note apart hand their pads over in the bar before the swap, at "
        f"most {max(0.0, -marks['low']):.1f} dB under the two pads' level at a bar line; {marks['late']} breakdown "
        f"swap a note apart whose new track comes in late keeps a pad and a lead bus up at every bar line (least "
        f"{marks['least']:.2f}, its pads jump at most {marks['step']:.2f} dB at a bar line up to the hand-over); no "
        f"drop in {marks['held_out']} mixed bars without drums, {marks['breakdowns']} shown "
        f"as a breakdown, none of the {marks['drummed']} in which the other deck's drums play, nor any of "
        f"{marks['own']} mixed bars in which they play under a breakdown of the front track's own")


def _job_variety_plans(sheets: dict) -> dict:
    """Rave sets left alone: the recipes they hand over with, and the takes of their impacts and sub drops."""
    real = composer_mod._pick
    picks, takes = [], []

    def record(gen, options):
        out = real(gen, options)
        picks.append(out[1]["id"])
        return out

    composer_mod._pick = record
    try:
        for i, genre in enumerate(("jungle", "drill", "liquid")):
            comp = Composer(seed=SEED + i, genre=genre, variant=2, start=None, bank=_StubBank(sheets))
            got = {"impact": [], "subdrop": []}
            # Some arrangements only have two unoccupied sub-drop slots in
            # 2000 bars. Include the next drop so its take can be checked too.
            for bar in range(3200):
                if bar >= 2000 and len(got["subdrop"]) >= 3:
                    break
                for ev in comp.plan().events:
                    kw = ev.src.kwargs() if ev.src.fn == "sfx:shot" else {}
                    if kw.get("kind") in got:
                        got[kw["kind"]].append((kw["seed"], tuple(sorted((kw.get("macro") or {}).items()))))
            takes.append(got)
    finally:
        composer_mod._pick = real
    return {"picks": picks, "takes": takes}


def _job_variety_breaks() -> dict:
    """Two hours of tracks designed one after another in every style and mood: their main and top breaks; and
    whether a double drop may join two tracks a fifth apart."""
    from junglekit.audio import tracks as tracks_mod
    runs = []
    for i, key in enumerate(STYLE_ORDER):
        for variant, count in enumerate((35, 50, 56)):
            style, mood = get_style(key, variant)
            hist, prev, got = {}, None, []
            for index in range(count):
                prev = tracks_mod.design(index, SEED + i, style, mood, prev, hist)
                got.append((prev.brk["name"], prev.brk_top["name"]))
            runs.append(got)
    dd = composer_mod.SB.DJ["double_drop_32"]
    b = tracks_mod.design(1, SEED, *get_style("jungle", 2))
    cue = next(c for c, k in b.cue_in if k == "drop")
    fifth = [composer_mod.Composer._recipe_ok(dd, dist, 0.0, b, cue) for dist in (0, 1, 2)]
    return {"runs": runs, "names": sorted(breakbeat.CATALOG), "fifth": fifth}


def test_variety() -> None:
    sheets = _farm([("break sheets", _job_break_sheets, ())], 1, 240.0)[0]
    jobs = [("variety plans", _job_variety_plans, (sheets,)), ("variety breaks", _job_variety_breaks, ())]
    plans, breaks = _farm(jobs, 2, 240.0)
    # each recipe gets about the share of the hand-overs its weight in the mood gives it, the double drop too,
    # although only tracks at one tempo, in keys at most a fifth apart, can have it
    weights = {r["id"]: float(r["moods"].get("rave", 0.0)) for r in composer_mod.SB.DJ_TRANSITIONS}
    total = sum(weights.values())
    picks = plans["picks"]
    off = {k: picks.count(k) / len(picks) - w / total for k, w in weights.items()}
    worst = max(off, key=lambda k: abs(off[k]))
    assert abs(off[worst]) < 0.08, f"rave: {worst} picked {off[worst]:+.0%} off its share in {len(picks)} hand-overs"
    assert breaks["fifth"] == [True, True, False], f"double drop at distances 0, 1, 2: {breaks['fifth']}"
    # one impact or sub drop after another is never the same take, and a set has several of each
    least = {}
    for got in plans["takes"]:
        for kind, seq in got.items():
            same = [k for k in range(1, len(seq)) if seq[k] == seq[k - 1]]
            assert not same, f"{kind}: the same take twice in a row at shots {same} of {len(seq)}"
            least[kind] = min(least.get(kind, 99), len(set(seq)))
    assert least["impact"] >= 6 and least["subdrop"] >= 3, f"fewest distinct takes in a set: {least}"
    # a set plays all its main breaks within two hours, and a top break is not the main or top break of the
    # track before or the one before that
    full = sum(set(m for m, _top in run) == set(breaks["names"]) for run in breaks["runs"])
    assert full >= 14, f"all {len(breaks['names'])} main breaks in two hours in {full} of {len(breaks['runs'])} sets"
    again = [(r, k) for r, run in enumerate(breaks["runs"]) for k in range(len(run))
             if run[k][1] in {top for _m, top in run[max(0, k - 2):k]} | {m for m, _top in run[max(0, k - 2):k + 1]}]
    assert not again, f"top break of a track again among the last two tracks' breaks (set, track): {again[:6]}"
    _ok(f"variety: rave recipes within {abs(off[worst]):.0%} of their shares in {len(picks)} hand-overs, double drop "
        f"at most a fifth apart; impacts and sub drops never the same take twice in a row (at least "
        f"{least['impact']} and {least['subdrop']} takes a set); all main breaks in {full} of {len(breaks['runs'])} "
        f"two-hour sets; no top "
        f"break back within two tracks")


def _job_subdrop_takes(sheets: dict) -> dict:
    """Tracks of every style designed one after another, in Cruise and Rave: for each cue a track can come in on,
    the takes of the sub drops it plays from there on (one landing on that cue, then those of its sections), in
    the order they come."""
    from junglekit.audio import parts as parts_mod
    from junglekit.audio import tracks as tracks_mod
    bank, runs = _StubBank(sheets), []
    for i, key in enumerate(STYLE_ORDER):
        for variant in (1, 2):
            style, mood = get_style(key, variant)
            hist, tr = {}, None
            for index in range(30):
                tr = tracks_mod.design(index, SEED + i, style, mood, tr, hist)
                ends = [s.start for p, s in zip(tr.secs, tr.secs[1:]) if "sub_drop" in p.out]
                for cue, _kind in tr.cue_in:
                    got = []
                    for bar in sorted({cue} | {b for b in ends if b > cue}):
                        sec, sb = tr.sec_at(bar)
                        ctx = parts_mod.Ctx(tr, tr.index % 2, bar, sec, sb, tr.bpm, tr.mood.key, bank, wait=False,
                                            entry=bar == cue, land=frozenset({"sub_drop"}))
                        parts_mod.write_fx(ctx)
                        got += [(bar, tuple(sorted(ev.src.kwargs()["macro"].items()))) for ev in ctx.ev
                                if ev.src.fn == "sfx:shot" and ev.src.kwargs().get("kind") == "subdrop"]
                    runs.append(got)
    return {"runs": runs}


def _loudest(x: np.ndarray, meter) -> float:
    """K-weighted loudness of the loudest 400 ms of a sound (windows 100 ms apart), LUFS."""
    w, hop = int(0.4 * SR), int(0.1 * SR)
    return meter.lufs(max(meter.power(np.asarray(x[:, a:a + w], dtype=np.float64))
                          for a in range(0, max(1, x.shape[1] - w), hop)))


def test_shot_takes() -> None:
    from junglekit.audio import sfx
    from junglekit.audio.render import _Loudness
    sheets = _farm([("break sheets", _job_break_sheets, ())], 1, 240.0)[0]
    runs = _farm([("sub-drop takes", _job_subdrop_takes, (sheets,))], 1, 240.0)[0]["runs"]
    # whichever cue a track comes in on, it never drops the sub twice in a row on the same take (it counts the
    # places where its drops sound, not every cue it could have come in on)
    pairs = sum(max(0, len(got) - 1) for got in runs)
    again = [(a[0], b[0]) for got in runs for a, b in zip(got, got[1:]) if a[1] == b[1]]
    assert pairs >= 30 and not again, f"sub drops on the same take twice in a row (bars): {again[:6]} of {pairs}"
    # the takes of a riser, a reverse cymbal and an impact land at the same loudness: one set's four takes as
    # write_fx asks for them, within a dB of one another
    meter, bar = _Loudness(), 240.0 / 172.0
    spans = {}
    for kind, dur in (("riser", round(4 * bar, 3)), ("revcym", round(bar - bar / 16, 3)), ("impact", 2.0)):
        levels = [_loudest(sfx.shot(kind=kind, dur=dur, seed=take, tune=900.0), meter) for take in range(4)]
        spans[kind] = max(levels) - min(levels)
        assert spans[kind] <= 1.0, f"{kind}: takes {', '.join(f'{v:.1f}' for v in levels)} LUFS"
    _ok(f"shot takes: no sub drop on the same take twice in a row inside a track ({pairs} pairs, every cue in); "
        f"the takes of a set within " + ", ".join(f"{k} {v:.2f}" for k, v in spans.items()) + " dB of one another")


def _job_hand_over_plays(sheets: dict) -> dict:
    """A rave set left alone through a double drop, an echo onto the new track's first bar, a bass tease and a cut on
    the one: what the hand-overs play on their bars, and the recipe's own part of each deck's buses."""
    comp = Composer(seed=44, genre="drill", variant=2, start=None, bank=_StubBank(sheets))
    irs = {"wash": None, "freeze": None, "long": None}
    seen = {"cut": 0, "echo": 0, "double": 0}
    both_crash, missing, untitled, doubled = [], [], [], []

    def crash(ev):
        kw = ev.src.kwargs()
        return ev.stem == "grit" and ((ev.src.fn == "cymbals:hit" and kw.get("piece") == "crash")
                                      or (ev.src.fn == "machines:hit" and kw.get("voice") == "cr"))

    def plays(plan, deck, what):
        return any(ev.deck == deck and what(ev) for ev in plan.events)

    def impact(ev):
        return ev.src.fn == "sfx:shot" and ev.src.kwargs().get("kind") == "impact"

    def recipe(pl, g):
        buses = {stem: composer_mod.Bus(gain=(1.0, 1.0)) for stem in STEMS}
        comp._overlay(pl, g, buses, None, irs)
        return {stem: b.gain for stem, b in buses.items()}

    while comp.bar < 460:
        plan = comp.plan()
        g, m = plan.bar, plan.marks
        if plays(plan, 0, crash) and plays(plan, 1, crash):
            both_crash.append(g)
        for pl in list(comp.places):
            t, deck = pl.tin, pl.tr.index % 2
            if t is None or not t.g0 <= g <= t.g0 + t.bars:
                continue
            rid, i, on = t.rec["id"], g - t.g0, pl.tr.sec_at(pl.local(g))[0].on
            if rid == "cut_on_one_8" and i == t.bars:
                # the cut drops the new track in on the bar after its last one, with its crash and its impact
                seen["cut"] += 1
                if (on["breaks"] > 0.0 and not plays(plan, deck, crash)) \
                        or (on["bass"] > 0.0 and not plays(plan, deck, impact)):
                    missing.append(g)
            if rid == "echo_out_16" and i < t.swap and any(c == pl.cue and k == "start" for c, k in pl.tr.cue_in):
                # an echo into the new track's first bar shows where the mix goes from its first bar
                seen["echo"] += i == 0
                if m.mix_title != pl.tr.title:
                    untitled.append(g)
            if rid == "double_drop_32" and t.bstart <= i < t.bars:
                # one harmony at a time: from the drop on, the bass, kick, pads and lead are the new track's alone,
                # while both breaks play (the old one a little under the new) and the new bass hits on the drop's
                # first bar
                seen["double"] += i == t.bstart
                old = next(p for p in comp.places if p.tout is t)
                a, b = recipe(old, g), recipe(pl, g)
                if max(max(a[s]) for s in ("bass", "kick", "pad", "lead")) > 0.0 \
                        or min(b[s][0] for s in ("bass", "kick", "pad", "lead")) < 0.9 \
                        or a["breaks"][0] < 0.8 or b["breaks"][0] < 0.9 \
                        or (i == t.bstart and not plays(plan, deck, lambda ev: ev.stem == "bass")):
                    doubled.append(g)
    return {"seen": seen, "both_crash": both_crash, "missing": missing, "untitled": untitled, "doubled": doubled}


def _job_impact_takes(sheets: dict) -> dict:
    """Rave tracks of every style designed one after another: for each drop cue a track can come in on, the takes of
    the impacts it plays from there on (the hand-over's on that cue, or 16 bars after it as a bass tease lands it,
    then those of its sections), in the order they come."""
    from junglekit.audio import parts as parts_mod
    from junglekit.audio import tracks as tracks_mod
    bank, runs = _StubBank(sheets), []
    for i, key in enumerate(STYLE_ORDER):
        style, mood = get_style(key, 2)
        hist, tr = {}, None
        for index in range(30):
            tr = tracks_mod.design(index, SEED + i, style, mood, tr, hist)
            ends = [s.start for p, s in zip(tr.secs, tr.secs[1:]) if "impact" in p.out and s.on["bass"] > 0.0]
            for cue in [c for c, k in tr.cue_in if k == "drop"]:
                for land in (cue, cue + 16):
                    got = []
                    for bar in sorted({b for b in ends if b >= cue} | {land}):
                        sec, sb = tr.sec_at(bar)
                        ctx = parts_mod.Ctx(tr, tr.index % 2, bar, sec, sb, tr.bpm, tr.mood.key, bank, wait=False,
                                            land=frozenset({"impact"}))
                        parts_mod.write_fx(ctx)
                        got += [(bar, ev.src.kwargs()["seed"]) for ev in ctx.ev
                                if ev.src.fn == "sfx:shot" and ev.src.kwargs().get("kind") == "impact"]
                    runs.append(got)
    return {"runs": runs}


def test_hand_over_shots() -> None:
    from junglekit.audio import sfx
    from junglekit.audio.render import _Loudness
    sheets = _farm([("break sheets", _job_break_sheets, ())], 1, 240.0)[0]
    jobs = [("hand-over plays", _job_hand_over_plays, (sheets,)), ("impact takes", _job_impact_takes, (sheets,))]
    got, takes = _farm(jobs, 2, 240.0)
    seen = got["seen"]
    assert min(seen.values()) > 0, f"hand-overs met: {seen}"
    assert not got["missing"], f"a cut's new track lands without its crash or impact at bars {got['missing']}"
    assert not got["untitled"], f"an echo into the new track's first bar shows no mix title at bars {got['untitled']}"
    assert not got["doubled"], f"a double drop plays two harmonies or thins a break at bars {got['doubled']}"
    assert not got["both_crash"], f"both decks crash at bars {got['both_crash']}"
    # whichever drop cue a track comes in on, an impact never follows one on the same take, and a track that plays
    # fewer impacts than there are takes plays each on another take
    runs = takes["runs"]
    pairs = sum(max(0, len(r) - 1) for r in runs)
    again = [(a[0], b[0]) for r in runs for a, b in zip(r, r[1:]) if a[1] == b[1]]
    few = [r for r in runs if len(r) < 4 and len({x[1] for x in r}) < len(r)]
    assert pairs >= 30 and not again, f"impacts on the same take twice in a row (bars): {again[:6]} of {pairs}"
    assert not few, f"a track with fewer impacts than takes repeats one: {few[:4]}"
    # the tone riser takes the riser's place in every third build at the riser's loudness
    meter, bar = _Loudness(), 240.0 / 172.0
    level = {kind: sum(_loudest(sfx.shot(kind=kind, dur=round(4 * bar, 3), seed=take, tune=900.0), meter)
                       for take in range(4)) / 4.0 for kind in ("riser", "tone_riser")}
    gap = level["tone_riser"] - level["riser"]
    assert abs(gap) <= 1.0, f"tone riser {gap:+.1f} dB against the riser"
    _ok(f"hand-overs: {seen['cut']} cut lands its crash and impact on the bar after it, {seen['echo']} echo into a "
        f"first bar titled from its first bar, {seen['double']} double drop with one bass and one harmony over two "
        f"breaks, no bar where both decks crash; impacts never twice in a row on a take ({pairs} pairs, every "
        f"drop cue in); the tone riser {gap:+.1f} dB against the riser")


def _job_double_drop_balance(sheets: dict, seed: int) -> dict:
    """A rave set left alone through a double drop: the old track's part of the overlap (its break's level and
    high-pass as the recipe sets its bus), its drum hits on the drop's first bar, and whether the new track crashes on
    the bar after the overlap, where the old track is cut (this set's new track has no crash of its own there)."""
    comp = Composer(seed=seed, genre="drill", variant=2, start=None, bank=_StubBank(sheets))
    irs = {"wash": None, "freeze": None, "long": None}
    got = {"overlap": [], "first": None, "end": []}

    def crash(ev):
        kw = ev.src.kwargs()
        return ev.stem == "grit" and ((ev.src.fn == "cymbals:hit" and kw.get("piece") == "crash")
                                      or (ev.src.fn == "machines:hit" and kw.get("voice") == "cr"))

    while comp.bar < 200:
        plan = comp.plan()
        g = plan.bar
        for pl in list(comp.places):
            t = pl.tin
            if t is None or t.rec["id"] != "double_drop_32" or not t.g0 + t.bstart <= g <= t.g0 + t.bars:
                continue
            i, old = g - t.g0, next(p for p in comp.places if p.tout is t)
            if i < t.bars:
                buses = {stem: composer_mod.Bus(gain=(1.0, 1.0)) for stem in STEMS}
                comp._overlay(old, g, buses, None, irs)
                got["overlap"].append((buses["breaks"].gain[0], (buses["breaks"].hp or (0.0, 0.0))[0]))
            if i == t.bstart:
                got["first"] = sorted(ev.beat for ev in plan.events
                                      if ev.deck == old.tr.index % 2 and ev.stem in ("breaks", "grit"))
            if i == t.bars:
                got["end"].append(any(ev.deck == pl.tr.index % 2 and crash(ev) for ev in plan.events))
    return got


def _job_build_lines(sheets: dict) -> dict:
    """A cruise set left alone through a cut on the one into a track whose own build runs into the bar line the cut's
    build runs into: the decks that build into each bar line with a riser or a reverse cymbal, and the builds the
    hand-overs ask for (bar line, deck)."""
    comp = Composer(seed=11, genre="atmospheric", variant=1, start=None, bank=_StubBank(sheets))
    lines, due = {}, set()
    while comp.bar < 200:
        plan = comp.plan()
        g, bar_s = plan.bar, 240.0 / plan.bpm
        for ev in plan.events:
            kw = ev.src.kwargs() if ev.src.fn == "sfx:shot" else {}
            if kw.get("kind") in ("riser", "tone_riser", "revcym"):
                lines.setdefault(g + round(kw["dur"] / bar_s), set()).add(ev.deck)
        for pl in comp.places:
            for t, who in ((pl.tin, "B"), (pl.tout, "A")):
                for first, name, whom in composer_mod._DJ_FX.get(t.rec["id"], ()) if t is not None else ():
                    if who in whom and name in composer_mod._BUILD_SHOTS:
                        n = int(composer_mod.SB.TRANSITIONS[name]["len_bars"])
                        due.add((t.g0 + first - 1 + n, pl.tr.index % 2))
    return {"lines": {k: sorted(v) for k, v in lines.items()}, "due": sorted(x for x in due if x[0] < 200)}


def test_double_drop_and_builds() -> None:
    from junglekit.audio import tracks as tracks_mod
    sheets = _farm([("break sheets", _job_break_sheets, ())], 1, 240.0)[0]
    # The set with one whole double drop in its first 200 bars, into the middle of a section of the new track: 79
    # while every track plays a written arrangement, 66 where tracks walk a form of their own (set 79 then has its
    # double drop across bar 200)
    seed = 66 if "form" in getattr(tracks_mod, "GENERATIVE", ()) else 79
    jobs = [("double drop balance", _job_double_drop_balance, (sheets, seed)),
            ("build lines", _job_build_lines, (sheets,))]
    dd, builds = _farm(jobs, 2, 240.0)
    # Over the overlap the old track's break rides 1.5 dB under the new one, high-passed at 300 Hz: its snap and
    # ghosts over the new drop, not a second body under it, which stacked two snares into the limiter on every
    # backbeat and read to the master's ride as a drop 1 dB louder than the new track's own, so that this drop then
    # played under the set's level
    over = dd["overlap"]
    assert len(over) == 16, f"double drop overlap bars met: {len(over)}"
    bad = [(round(gn, 3), hp) for gn, hp in over if abs(_db(gn) + 1.5) > 0.05 or hp < 300.0]
    assert not bad, f"old track's break over the double drop (gain, high-pass Hz): {bad[:4]}"
    # the old track's drums rest on the first beat of the drop, so the new drop lands on the one alone; they are
    # back for the rest of the bar
    first = dd["first"]
    assert first and first[0] >= 1.0 and len(first) >= 4, f"old track's drum hits on the drop's first bar: {first}"
    # the cut of the old track's break at the end of the overlap is covered by the new track's crash
    assert dd["end"] and all(dd["end"]), f"new track's crash on the bar after a double drop: {dd['end']}"
    # one deck's builds per bar line: two risers in two keys never sweep into the same downbeat, and every build a
    # hand-over asks for still plays
    lines, due = builds["lines"], builds["due"]
    both = [k for k, decks in lines.items() if len(decks) > 1]
    assert not both, f"bar lines with builds from both decks: {both[:6]}"
    missing = [x for x in due if x[1] not in lines.get(x[0], ())]
    assert due and not missing, f"hand-over builds missing (bar line, deck): {missing[:6]} of {len(due)}"
    _ok(f"double drop: the old break {_db(over[0][0]):+.1f} dB and high-passed at {over[0][1]:.0f} Hz over the "
        f"16 bars, resting on the drop's first beat; the new track crashes where the old one is cut; builds from one "
        f"deck per bar line ({len(lines)} lines, {len(due)} hand-over builds all played)")


def _job_double_drop_beats(sheets: dict) -> dict:
    """Rave sets left alone: every double drop (set, bar of its drop), and the bars from its drop through the 16 bars
    after the hand-over on which the new track plays no drums."""
    got = {"drops": [], "beatless": []}
    for genre, seed in (("jungle", 349), ("drill", 44), ("breakcore", 327), ("liquid", 300)):
        comp = Composer(seed=seed, genre=genre, variant=2, start=None, bank=_StubBank(sheets))
        watch = {}                                     # bar of a double drop -> (new deck, first bar after the watch)
        while comp.bar < 400:
            plan = comp.plan()
            g = plan.bar
            for pl in comp.places:
                t = pl.tin
                if t is not None and t.rec["id"] == "double_drop_32" and g == t.g0 + t.bstart:
                    watch[g] = (pl.tr.index % 2, t.g0 + t.bars + 16)
                    got["drops"].append((genre, seed, g))
            for first, (deck, end) in watch.items():
                drums = any(ev.deck == deck and ev.stem in ("breaks", "kick") for ev in plan.events)
                if first <= g < end and not drums:
                    got["beatless"].append((genre, seed, first, g))
    return got


def _job_filter_out(sheets: dict) -> dict:
    """Cruise sets left alone through their high-pass filter-outs, most of them into a new track that opens with its
    intro: per hand-over (set, bar), the recipe's own part of the new track's drums and music on each recipe bar from
    the swap to the end (dB, the lower of the two)."""
    irs = {"wash": None, "freeze": None, "long": None}
    got = {}
    for genre, seed, start in (("phonk", 315, "drop"), ("liquid", 42, None), ("jungle", 42, None),
                               ("atmospheric", 311, None)):
        comp = Composer(seed=seed, genre=genre, variant=1, start=start, bank=_StubBank(sheets))
        while comp.bar < 300:
            g = comp.plan().bar
            for pl in list(comp.places):
                t = pl.tin
                if t is not None and t.rec["id"] == "hp_filter_out_16" and t.g0 + t.swap <= g < t.g0 + t.bars:
                    buses = {stem: composer_mod.Bus(gain=(1.0, 1.0)) for stem in STEMS}
                    comp._overlay(pl, g, buses, None, irs)
                    got.setdefault((genre, seed, t.g0), {})[g - t.g0 + 1] = \
                        _db(min(min(buses[s].gain) for s in ("breaks", "kick", "pad", "lead")))
    return got


def _job_set_marks(sheets: dict) -> dict:
    """Sets left alone: per bar, the marks the master is told (full, fresh, lift, under), whether the front track's
    section plays its breaks and its energy, whether a hand-over plays, the front track and where the hand-over that
    brought it in ends."""
    rows = []
    for genre, variant, seed in (("breakcore", 1, 144), ("jungle", 2, 309), ("atmospheric", 1, 311),
                                 ("breakcore", 2, 327)):
        comp = Composer(seed=seed, genre=genre, variant=variant, start=None, bank=_StubBank(sheets))
        while comp.bar < 600:
            plan = comp.plan()
            g, m = plan.bar, plan.marks
            front = comp._front(g)
            sec = front.tr.sec_at(front.local(g))[0]
            mixing = any(p.tin is not None and p.tin.g0 <= g < p.tin.g0 + p.tin.bars for p in comp.places)
            came = None if front.tin is None else front.tin.g0 + front.tin.bars
            rows.append(((genre, seed), g, m.full, m.fresh, m.lift, m.under, sec.on["breaks"] > 0.0, sec.e, mixing,
                         front.tr.index, came, None if front.tin is None else front.tin.rec["id"]))
    return {"rows": rows}


def _job_impact_room() -> float:
    """How far under the clipper's knee the loudest take of an impact peaks at its part's gain, after the master's
    input gain (dB, every take in four keys)."""
    from junglekit.audio import parts as parts_mod
    from junglekit.audio import sfx
    desk = Desk()
    knee = desk.CLIP_KNEE * desk.ceiling
    takes = range(parts_mod._SHOT_TAKES * parts_mod._SHOT_SETS)
    loudest = max(float(np.abs(sfx.shot(kind="impact", dur=2.0, seed=take, tune=tune)).max())
                  for take in takes for tune in (0.0, 300.0, 600.0, 900.0))
    return _db(knee / (loudest * parts_mod.G["impact"] * desk.in_gain))


def test_hand_over_levels() -> None:
    sheets = _farm([("break sheets", _job_break_sheets, ())], 1, 240.0)[0]
    jobs = [("double drop beats", _job_double_drop_beats, (sheets,)), ("filter-out", _job_filter_out, (sheets,)),
            ("set marks", _job_set_marks, (sheets,)), ("impact room", _job_impact_room, ())]
    dd, filt, sets, room = _farm(jobs, 4, 240.0)
    # a double drop cuts the old track while the new one plays on: only into a drop whose beat goes on through the
    # 16 bars after the cut. Into one that ends there, the set fell into the new track's ambient breakdown on the bar
    # the old break was cut, with no beat left at all
    assert len(dd["drops"]) >= 3, f"double drops met: {dd['drops']}"
    assert not dd["beatless"], f"double drops whose new track plays no drums (set, drop, bar): {dd['beatless'][:6]}"
    # the filter-out brings the new track up to within 2 dB of full from its swap: from there the set plays the new
    # track, whose opening, often its lightest bars, sank 4 dB under its place while the old one went
    low = {(at, bar): round(v, 1) for at, bars in filt.items() for bar, v in bars.items() if v < -2.0 - 1e-6}
    assert len(filt) >= 2 and all(len(bars) == 8 for bars in filt.values()), f"filter-outs met: {filt}"
    assert not low, f"filter-out: the new track's drums or music at ((set, bar), recipe bar): dB {low}"
    # A new track comes in under the ride's reading of the old one: its first fullest bars alone, a run of at most 8,
    # are marked for the ride to read afresh, after every hand-over and never while one plays nor on a set's first
    # track
    rows = sets["rows"]
    runs = {}
    for where, g, full, fresh, *_rest, mixing, index, came, rid in rows:
        if fresh:
            assert full and not mixing and came is not None and g >= came, (where, g, full, mixing, came)
            runs.setdefault((where, index), []).append(g)
    bad = [(k, v) for k, v in runs.items() if len(v) > 8 or v[-1] - v[0] != len(v) - 1]
    assert not bad, f"fresh bars not one run of at most 8 bars per track: {bad[:3]}"
    after = {rid for where, g, full, fresh, *_rest, rid in rows if fresh}
    longest = max((len(v) for v in runs.values()), default=0)
    assert len(runs) >= 6 and "double_drop_32" in after and longest == 8, (len(runs), after, longest)
    # a breakdown without a beat that is still meant to carry the track (energy 0.3 or more) gets up to 1 dB of
    # make-up toward its place, and gives it back on its last bar when a beat comes in after it, so that the drop
    # lands as it would without it; a quieter wash gets none, and a section with drums up to 2 dB as before
    beatless = given = 0
    for row, nxt in zip(rows, rows[1:] + [None]):
        where, g, full, fresh, lift, under, breaks, e, mixing, index = row[:10]
        if not breaks and e >= 0.3 and nxt is not None and nxt[0] == where and nxt[6] and nxt[9] == index:
            given += 1
            assert lift == 0.0, f"a breakdown keeps its make-up on its last bar before a beat: {where} bar {g}"
            continue
        if under <= 0.31:
            assert lift == 0.0, (where, g, lift, under)
            continue
        if breaks:
            assert abs(lift - min(2.0, 1.5 * under)) < 1e-9, (where, g, lift, under)
        elif e >= 0.3:
            beatless += 1
            assert abs(lift - min(1.0, 1.5 * under)) < 1e-9, (where, g, lift, under, e)
        else:
            assert lift == 0.0, (where, g, lift, under, e)
    assert beatless >= 8 and given >= 2, f"bars of beatless sections of energy 0.3 or more given make-up: " \
                                         f"{beatless}, last bars before a beat: {given}"
    # an impact lands with the kick and the break of a drop's downbeat: on its own it peaks at least 3 dB under the
    # clipper's knee, which at 3 dB hotter it all but reached, and the limiter took that beat down 1.3 to 2 dB
    assert room >= 3.0, f"an impact peaks {room:.2f} dB under the clipper's knee"
    least = min(min(bars.values()) for bars in filt.values())
    _ok(f"hand-over levels: {len(dd['drops'])} double drops, every one into a beat that plays on past the cut; "
        f"{len(filt)} filter-outs play the new track at {least:+.1f} dB or more from the swap; {len(runs)} new tracks "
        f"read afresh on their first {longest} full bars alone; {beatless} beatless bars of energy 0.3 or more given "
        f"make-up, none on the {given} last bars before a beat; impacts {room:.1f} dB under the clipper's knee")


def _job_break_centre(cases: tuple) -> dict:
    """Per break (label, render arguments): the left/right balance (dB) of its kick-only and of its snare-only
    hits, 100 Hz - 10 kHz, as the master desk passes them on (its EQ, and its filters on the side alone, which
    turn the side against the mid in the low mids)."""
    from junglekit.audio import filt
    specs = {label: spec("breakbeat:render", _persist=True, **kw) for label, kw in cases}
    bank = Bank(workers=default_workers()).start()
    try:
        bank.request(specs.values())
        bank.wait_all()
        leans = {}
        for name, s in specs.items():
            sound = bank.get(s)
            assert sound is not None, f"break {name!r} failed to build:\n" + "\n".join(bank.errors)
            n = int(round(960.0 / sound["bpm"] * SR))             # the four bars without the ring-out
            m = 1 << int(math.ceil(math.log2(n + 8192)))
            f = np.fft.rfftfreq(m, 1.0 / SR)
            band = np.clip((f - 88.0) / 24.0, 0.0, 1.0) * np.clip((11200.0 - f) / 2400.0, 0.0, 1.0)
            xs = np.fft.rfft(np.asarray(sound["audio"], dtype=np.float64)[:, :n], m) * band
            xs = xs * filt.response(f, [e for e in Desk.EQ if e[0] != "blp"])
            mid = 0.5 * (xs[0] + xs[1])
            side = 0.5 * (xs[0] - xs[1]) * filt.response(f, list(Desk.SIDE_EQ) + [("hp", Desk.SIDE_HP, 0.7071)])
            x = np.fft.irfft(np.stack([mid + side, mid - side]), m)[:, :n]
            kick, snare = np.asarray(sound["kick"]), np.asarray(sound["snare"])
            lean = {}
            for drum, mine, other, span in (("kick", kick, snare, 0.100), ("snare", snare, kick, 0.060)):
                w = int(span * SR)
                at = [int(sound["starts"][k]) + int(sound["pre"]) for k in range(len(mine))
                      if mine[k] >= 0.6 and other[k] < 0.3]
                e = np.array([np.sum(x[:, o:o + w] ** 2, axis=1) for o in at if o + w <= n])
                assert len(e) >= 4, (name, drum, len(e))
                lean[drum] = float(np.mean(10.0 * np.log10(e[:, 0] / e[:, 1])))
            leans[name] = lean
    finally:
        bank.close()
    return leans


def test_break_centre() -> None:
    # the room pair's left and right are independent noise, which can pull the body of every kick or snare of
    # a break to one side; a break is recorded with the version of its room (the side 0-6 ms behind the mid) that
    # is estimated to keep them nearest the middle after the master desk.  With the session's own room these
    # breaks leaned, after the desk: two by their snare (0.7 dB) and the break of a set (sunday_ride at 169 BPM in
    # a big room) by its kick and its snare (1.3 and 1.4 dB).  The estimate is not exact: this holds these
    # breaks, it does not promise the middle for every break.
    assert getattr(breakbeat, "_MASTER_EQ", None) == [e for e in Desk.EQ if e[0] != "blp"], \
        "breakbeat's copy of the master desk's EQ is not the desk's"
    assert getattr(breakbeat, "_MASTER_SIDE", None) == list(Desk.SIDE_EQ) + [("hp", Desk.SIDE_HP, 0.7071)], \
        "breakbeat's copy of the master desk's side filters is not the desk's"
    assert Desk.WIDTH == 1.0, "breakbeat chooses the room of a break with the desk's side at unity"
    cases = tuple((name, dict(name=name, bpm=166.0, seed=0, take=0))
                  for name in ("stairwell_stomp", "double_dutch", "drag_strip"))
    cases += (("sunday_ride 169", dict(name="sunday_ride", bpm=169.0, seed=0, take=0, color="mpc60", crush=0.6,
                                       room=0.9)),)
    bounds = {"sunday_ride 169": {"kick": 1.0, "snare": 1.0}}
    leans = _farm([("break centre", _job_break_centre, (cases,))], 1, 240.0)[0]
    for name, lean in leans.items():
        for drum, bound in bounds.get(name, {"kick": 0.5, "snare": 0.5}).items():
            assert abs(lean[drum]) < bound, f"the {drum} hits of {name} lean {lean[drum]:+.2f} dB to one side"
    _ok("break centre: kick / snare hits " + ", ".join(f"{name} {lean['kick']:+.2f} / {lean['snare']:+.2f} dB"
                                                       for name, lean in leans.items()))


class _RoomChosen(Exception):
    """Stops the build of a break once the version of its room is chosen."""


def _job_break_room(kind: str, kw: dict, tempos: tuple = ()) -> object:
    """One part of test_break_room.  It changes breakbeat's globals while it runs and puts them back, because
    without a fork it runs in the test's own process.  "choice": the version of its room the break takes at each
    of ``tempos`` (the build stops there); "own": whether the break with its own room forced is the break with no
    other version to choose from; "low": the version the break takes, and per third octave from 100 to 250 Hz how
    much more side (dB) it has after the desk than with its own room forced."""
    choose, draws = breakbeat._room_draw, breakbeat._DRAWS
    try:
        return _break_room(kind, kw, tempos, choose)
    finally:
        breakbeat._room_draw, breakbeat._DRAWS = choose, draws


def _break_room(kind: str, kw: dict, tempos: tuple, choose) -> object:
    from junglekit.audio import filt
    if kind == "choice":
        picks = []

        def chosen(*args, **kwargs):
            picks.append(choose(*args, **kwargs))
            raise _RoomChosen

        breakbeat._room_draw = chosen
        for bpm in tempos:
            try:
                breakbeat._render(**kw, bpm=bpm)
            except _RoomChosen:
                pass
        return picks
    breakbeat._room_draw = lambda *args, **kwargs: 0
    forced = breakbeat._render(**kw)[0]
    breakbeat._room_draw = choose
    if kind == "own":
        breakbeat._DRAWS = 1
        alone = breakbeat._render(**kw)[0]
        return forced["audio"].shape == alone["audio"].shape and bool(np.array_equal(forced["audio"], alone["audio"]))
    built, info = breakbeat._render(**kw)
    desk = [e for e in Desk.EQ if e[0] != "blp"] + list(Desk.SIDE_EQ) + [("hp", Desk.SIDE_HP, 0.7071)]
    sides = []
    for sound in (built, forced):
        n = int(round(960.0 / sound["bpm"] * SR))
        m = 1 << int(math.ceil(math.log2(n + 8192)))
        f = np.fft.rfftfreq(m, 1.0 / SR)
        xs = np.fft.rfft(np.asarray(sound["audio"], dtype=np.float64)[:, :n], m)
        side = np.abs(0.5 * (xs[0] - xs[1]) * filt.response(f, desk)) ** 2
        sides.append([10.0 * math.log10(float(np.sum(side[(f >= fc * 2.0 ** (-1 / 6)) & (f < fc * 2.0 ** (1 / 6))])))
                      for fc in 100.0 * 2.0 ** (np.arange(5) / 3.0)])
    return info["room_draw"], [a - b for a, b in zip(*sides)]


def test_break_room() -> None:
    # the versions of a break's room pair (its side 0-6 ms behind its mid) keep the room's mid and the spectrum of
    # its side, so that choosing one moves where a hit leans and not how wide or how bright the room is
    from junglekit.audio import fx
    ir = np.asarray(fx.reverb_ir(t60=0.4, predelay=0.006, bright=0.65, bass_mult=1.3, er_level_db=-3.0, er_span=0.03,
                                 er_count=10, build=0.012, lo_cut=90.0, hi_cut=11000.0, width=0.6, seed=3),
                    dtype=np.float64)
    versions = getattr(breakbeat, "_shifted", lambda x: [x])(ir)
    assert versions[0] is ir and len(versions) > 1, "a break's room pair has no versions to choose from"
    m = 1 << int(math.ceil(math.log2(ir.shape[1] + SR // 50)))
    f = np.fft.rfftfreq(m, 1.0 / SR)
    side = np.abs(np.fft.rfft(ir[0] - ir[1], m))
    heard = (f > 20.0) & (f < 20000.0) & (side > 1e-6 * np.max(side))
    for v in versions[1:]:
        assert np.max(np.abs((v[0] + v[1]) - (ir[0] + ir[1]))) < 1e-12, "a version of the room pair moves its mid"
        lag = np.abs(20.0 * np.log10(np.abs(np.fft.rfft(v[0] - v[1], m))[heard] / side[heard]))
        assert np.max(lag) < 0.01, f"a version of the room pair changes its side's spectrum by {np.max(lag):.3f} dB"
    # the version is chosen on the dry buses as they are laid out at one tempo, so that a near tie between two
    # versions cannot tip with the tempo the break is played at (double_dutch and crescent_street sit within
    # 0.01 dB of one); forcing the own version leaves the break as it is without the choice; and no version may
    # widen a break's low mids (the best-scoring version of pocket_change at 163 BPM puts 1.3-1.9 dB more side
    # at 125-160 Hz)
    cases = (("cold_shoulder", dict(seed=1, color="s950", crush=0.3, room=0.7), (150.0, 172.0)),
             ("double_dutch", dict(seed=1, color="s1000", crush=0.6, room=0.6), (150.0, 171.0, 180.0)),
             ("crescent_street", dict(seed=1, color="mpc60", crush=0.3, room=0.7), (150.0, 171.0, 180.0)))
    jobs = [(f"room of {name}", _job_break_room, ("choice", dict(name=name, take=0, **kw), tempos))
            for name, kw, tempos in cases]
    jobs.append(("own room forced", _job_break_room,
                 ("own", dict(name="stairwell_stomp", bpm=150.0, seed=1, take=0, color="s950", crush=0.5, room=0.5))))
    jobs.append(("low mids of a version", _job_break_room,
                 ("low", dict(name="pocket_change", bpm=163.0, seed=1, take=0, color="s950", crush=0.6, room=0.7))))
    *picks, same, (draw, low) = _farm(jobs, len(jobs), 240.0)
    for (name, _, tempos), got in zip(cases, picks):
        assert len(got) == len(tempos) and len(set(got)) == 1, \
            f"{name} takes versions {got} of its room at {', '.join(f'{t:.0f}' for t in tempos)} BPM"
    assert same, "a break with its own room forced is not the break without the other versions of its room"
    assert max(abs(x) for x in low) < 1.0, \
        f"pocket_change at 163 BPM takes version {draw} of its room, whose side at 100-250 Hz is " + \
        " / ".join(f"{x:+.2f}" for x in low) + " dB against its own room's"
    _ok("break room: the versions keep the room's mid and side spectrum; cold_shoulder, double_dutch and "
        f"crescent_street keep versions {', '.join(str(p[0]) for p in picks)} at 150-180 BPM; the own version "
        f"forced is the break without the choice; pocket_change 163 takes version {draw}, its side at 100-250 Hz "
        + " / ".join(f"{x:+.2f}" for x in low) + " dB against its own room")


def _job_room_top(kw: dict) -> list:
    """One part of test_top_end: for each version of a break's room pair as ``_room_draw`` is handed them, how far
    its side sits under its mid at 5-8 kHz against at 0.5-1.5 kHz (dB).  It changes breakbeat's globals while it
    runs and puts them back, because without a fork it runs in the test's own process."""
    choose = breakbeat._room_draw
    tops = []

    def chosen(bus, n_loop, used, st, irs, *args, **kwargs):
        for ir in irs:
            m = 1 << int(math.ceil(math.log2(ir.shape[1] + 64)))
            f = np.fft.rfftfreq(m, 1.0 / SR)
            sp = np.fft.rfft(np.asarray(ir, dtype=np.float64), m)
            mid, side = np.abs(0.5 * (sp[0] + sp[1])) ** 2, np.abs(0.5 * (sp[0] - sp[1])) ** 2
            bands = [(f >= lo) & (f < hi) for lo, hi in ((5000.0, 8000.0), (500.0, 1500.0))]
            smm = [10.0 * math.log10(float(np.sum(side[b])) / float(np.sum(mid[b]))) for b in bands]
            tops.append(smm[0] - smm[1])
        raise _RoomChosen

    breakbeat._room_draw = chosen
    try:
        breakbeat._render(**kw)
    except _RoomChosen:
        pass
    finally:
        breakbeat._room_draw = choose
    return tops


def _job_ride_cut() -> dict:
    """The ride strokes of three planned sets (a stand-in break): how long each one sounds (0 = all of it), in the
    bars of a track's fullest sections and in bars where its break plays without the bass; and in the fullest
    sections, for every stroke that the next one follows an eighth later, how long it sounds and the eighth (s)."""
    lab = ["K", "-", "H", "-", "S", "-", "H", "-"] * 8
    sheet = {"label": lab, "kick": [float(c == "K") for c in lab], "snare": [float(c == "S") for c in lab],
             "hat": [float(c == "H") for c in lab], "starts": [100 * i for i in range(65)], "bpm": 166.0}
    full, alone, eighths = [], [], []
    for genre, variant, seed in (("atmospheric", 1, 51), ("jungle", 2, 54), ("liquid", 1, 52)):
        comp = Composer(seed=seed, genre=genre, variant=variant, start=None, bank=_StubBank({"any": sheet}))
        for _ in range(360):
            plan = comp.plan()
            if plan.marks.mix_title:
                continue
            strokes = []
            for ev in plan.events:
                kw = ev.src.kwargs()
                if ev.stem == "grit" and ((ev.src.fn == "cymbals:hit" and kw.get("piece") == "ride")
                                          or (ev.src.fn == "machines:hit" and kw.get("voice") == "rd")):
                    strokes.append((ev.deck, ev.beat, ev.dur))
                    if plan.marks.full:
                        full.append(ev.dur)
                    elif "breaks" in plan.marks.layers and "bass" not in plan.marks.layers:
                        alone.append(ev.dur)
            if plan.marks.full:
                at = {(deck, beat) for deck, beat, _ in strokes}
                eighths += [(dur, 30.0 / plan.bpm) for deck, beat, dur in strokes if (deck, beat + 0.5) in at]
    return {"full": full, "alone": alone, "eighths": eighths}


def test_top_end() -> None:
    # the top of the image and the top end between the hits.  The master desk's side EQ takes the highs in by
    # 1.2-3 dB at 3-8 kHz (by 3.4 dB at 4 kHz it took the image of some sets too far in there), at 8 kHz by 2.5 dB
    # at least (the shelf that gives the air back rose through it, and the sizzle of the widest sets spread too wide
    # there), and leaves 10-12.5 kHz 0.2-1.25 dB in (by 2.5 dB there the air of the sets whose cymbals sit near the
    # middle closed in, and given all of it back the top of the widest sets spread too wide).
    # A break's room pair, whose left and right are independent noise and which makes nearly all of a break's side
    # up there, comes with its side shelved above 3 kHz (every version the break chooses from).  Under the bass a
    # ride stroke is let go after a quarter of a second, and before the next stroke of its figure: rung out,
    # eighths of it piled up into a wash that filled the top end between the hits of the break; where the break
    # plays without the bass it still rings on
    from junglekit.audio import filt
    f = np.array([1000.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0])
    side = 20.0 * np.log10(np.abs(filt.response(f, list(Desk.SIDE_EQ))))
    assert abs(side[0]) < 0.3 and min(side[1:6]) >= -3.0 and max(side[1:6]) <= -1.2 and side[5] <= -2.5 \
        and min(side[6:]) > -1.25 and max(side[6:]) < -0.2, \
        "the desk's side at 1 / 3.15 / 4 / 5 / 6.3 / 8 / 10 / 12.5 kHz (dB): " + " / ".join(f"{x:+.2f}" for x in side)
    kw = dict(name="sister_shake", bpm=166.0, seed=0, take=0, color="s950", crush=0.5, room=0.7)
    tops, rides = _farm([("room top", _job_room_top, (kw,)), ("ride cut", _job_ride_cut, ())], 2, 240.0)
    assert len(tops) > 1 and max(tops) <= -2.5, \
        "the side of a break's room pair at 5-8 kHz against at 0.5-1.5 kHz: " + " / ".join(f"{x:+.2f}" for x in tops)
    full, alone, eighths = rides["full"], rides["alone"], rides["eighths"]
    assert len(full) >= 200 and all(0.0 < d <= 0.3 for d in full), \
        f"ride strokes in the fullest sections sound for {min(full, default=0):.2f}-{max(full, default=0):.2f} s"
    assert any(d == 0.0 for d in alone), "no ride stroke rings on where a break plays without the bass"
    reach = max((d / e for d, e in eighths), default=0.0)
    assert len(eighths) >= 200 and reach <= 0.61, \
        f"ride strokes an eighth apart in the fullest sections ({len(eighths)}) sound for up to {reach:.2f} of it"
    _ok("top end: the desk's side at 3.15-8 kHz " + " / ".join(f"{x:+.1f}" for x in side[1:6]) + " dB, 10 / 12.5 "
        f"kHz {side[6]:+.1f} / {side[7]:+.1f}; a break's room pair {max(tops):+.1f} dB at 5-8 kHz in all {len(tops)} "
        f"versions; {len(full)} ride strokes of the fullest sections let go after {max(full):.2f} s at most, the "
        f"{len(eighths)} an eighth apart after {reach:.2f} of it; {sum(d == 0.0 for d in alone)} of {len(alone)} "
        f"ring on under a break alone")


def _job_halftime_air() -> dict:
    """A Halftime set's break (double_dutch on the S950 at its thrifty rate, played at 160 BPM) built as it is and with
    the gate of its hit air shut, and the same break on the S950 at its own rate at 166 BPM: the air each build was
    given, and per build, of the hits (the loudest fifth of 43 ms frames at 5-10 kHz in the build without the air)
    and of the quietest tenth, the third-octave levels at 1.25, 10 and 12.5 kHz (dB), and the 5-10 kHz gap (p5 of
    the frames re their mean, dB)."""
    kw = dict(name="double_dutch", bpm=160.0, seed=1, take=0, color="s950lo", crush=0.5, room=0.8)
    gate = getattr(breakbeat, "_hit_gate", None)
    on, info = breakbeat._render(**kw)
    off = on                                        # a chain with no gate gives the hits no air of their own
    if gate is not None:
        try:
            breakbeat._hit_gate = lambda x: np.zeros(x.shape[1])
            off, _ = breakbeat._render(**kw)
        finally:
            breakbeat._hit_gate = gate
    other = breakbeat._render(**dict(kw, bpm=166.0, color="s950"))[1]
    fr, hop = 2048, 512
    f = np.fft.rfftfreq(fr, 1.0 / SR)

    def frames(sound):
        x = np.asarray(sound["audio"], dtype=np.float64).mean(axis=0)
        idx = np.arange(1 + (len(x) - fr) // hop)[:, None] * hop + np.arange(fr)[None, :]
        return np.abs(np.fft.rfft(x[idx] * np.hanning(fr), axis=1)) ** 2

    p_on, p_off = frames(on), frames(off)
    hf = p_off[:, (f >= 5000.0) & (f < 10000.0)].sum(axis=1)
    sel = {"hits": hf >= np.percentile(hf, 80), "quiet": hf <= np.percentile(hf, 10)}
    out = {"air": info.get("air_db", 0.0), "other_air": other.get("air_db", 0.0)}
    for name, p in (("on", p_on), ("off", p_off)):
        for part, s in sel.items():
            out[f"{name}_{part}"] = [10.0 * math.log10(p[s][:, (f >= fc * 2.0 ** (-1 / 6)) & (f < fc * 2.0 ** (1 / 6))]
                                                       .sum()) for fc in (1250.0, 10000.0, 12500.0)]
        h = p[:, (f >= 5000.0) & (f < 10000.0)].sum(axis=1)
        out[f"{name}_gap"] = 10.0 * math.log10(np.percentile(h, 5) / h.mean())
    return out


def test_halftime_air() -> None:
    got = _farm([("halftime air", _job_halftime_air, ())], 1, 120.0)[0]
    # sampled at the thrifty rate and pitched up only a little, as the slower styles play it, a break loses most of
    # its top at 10-12.5 kHz to the sampler's filters, and the hits sounded as if under a blanket: the producer gives
    # 2-3 dB of it back on the hits and next to nothing between them (the hiss and the room stay where they were up
    # to 10 kHz, and the 5-10 kHz gap between the hits gets no shallower).  A break sampled at a good rate gets none
    lift = [(a[i] - a[0]) - (b[i] - b[0]) for a, b in ((got["on_hits"], got["off_hits"]),) for i in (1, 2)]
    quiet = [a - b for a, b in zip(got["on_quiet"], got["off_quiet"])]
    assert got["air"] >= 2.5 and got["other_air"] == 0.0, \
        f"air given: {got['air']:.2f} dB on the thrifty rate at 160 BPM, {got['other_air']:.2f} dB on the S950's own"
    assert min(lift) >= 2.0 and max(lift) <= 3.5, \
        f"the hits at 10 / 12.5 kHz re 1.25 kHz: {lift[0]:+.2f} / {lift[1]:+.2f} dB with the air"
    assert max(abs(q) for q in quiet[:2]) <= 0.5 and quiet[2] <= 1.2 and got["on_gap"] <= got["off_gap"] + 0.1, \
        f"between the hits 1.25 / 10 / 12.5 kHz {quiet[0]:+.2f} / {quiet[1]:+.2f} / {quiet[2]:+.2f} dB, 5-10 kHz gap " \
        f"{got['off_gap']:+.1f} -> {got['on_gap']:+.1f} dB"
    _ok(f"halftime air: {got['air']:.1f} dB given to a break on the thrifty rate at 160 BPM (none at the S950's own), "
        f"its hits {lift[0]:+.1f} / {lift[1]:+.1f} dB at 10 / 12.5 kHz, between the hits {quiet[1]:+.1f} / "
        f"{quiet[2]:+.1f} dB, the 5-10 kHz gap {got['off_gap']:+.1f} -> {got['on_gap']:+.1f} dB")


def _job_boxy_room() -> dict:
    """rim_city in a big room built as it is and with the producer's last touch alone: the room each build chose and
    their third-octave levels at 125-250 Hz and 1 kHz (dB)."""
    kw = dict(name="rim_city", bpm=170.0, seed=2, take=0, color="mpc60", crush=0.3, room=0.9)
    cut = getattr(breakbeat, "_boxy", None)
    on, info = breakbeat._render(**kw)
    off, info_off = on, info
    if cut is not None:
        try:
            breakbeat._boxy = lambda name, room: []
            off, info_off = breakbeat._render(**kw)
        finally:
            breakbeat._boxy = cut
    m = 1 << 16
    f = np.fft.rfftfreq(m, 1.0 / SR)

    def bands(sound):
        x = np.asarray(sound["audio"], dtype=np.float64).mean(axis=0)
        p = np.zeros(m // 2 + 1)
        for i in range(0, len(x) - m + 1, m // 2):
            p += np.abs(np.fft.rfft(x[i:i + m] * np.hanning(m))) ** 2
        return [10.0 * math.log10(p[(f >= fc * 2.0 ** (-1 / 6)) & (f < fc * 2.0 ** (1 / 6))].sum())
                for fc in (125.0, 160.0, 200.0, 250.0, 1000.0)]
    return {"on": bands(on), "off": bands(off), "draw": (info.get("room_draw"), info_off.get("room_draw"))}


def test_boxy_room() -> None:
    # a soul-jazz break whose cross-stick, shaker and soft kick leave its body to a big room turned boxy at 160-200 Hz
    # (the room's boom over everything that plays there): the producer takes 2 dB out there on his last touch, after
    # the room has been chosen, on that break in a room of 0.8 or more and on nothing else
    cut = getattr(breakbeat, "_boxy", None)
    assert cut is not None, "no break gets a cut for a boxy big room"
    others = [(name, room) for name in breakbeat.CATALOG for room in (0.5, 0.79, 0.8, 1.0)
              if cut(name, room) and (name, room >= 0.8) != ("rim_city", True)]
    assert not others and cut("rim_city", 0.8) and not cut("rim_city", 0.79), f"the boxy cut reaches {others}"
    got = _farm([("boxy room", _job_boxy_room, ())], 1, 120.0)[0]
    d = [(a - got["on"][4]) - (b - got["off"][4]) for a, b in zip(got["on"][:4], got["off"][:4])]
    assert got["draw"][0] == got["draw"][1], f"the cut changes the room chosen: {got['draw']}"
    assert -2.2 <= d[1] <= -1.4 and -2.2 <= d[2] <= -1.4 and min(d[0], d[3]) >= -1.9 and max(d) <= -0.5, \
        "rim_city in a big room, 125 / 160 / 200 / 250 Hz re 1 kHz: " + " / ".join(f"{x:+.2f}" for x in d) + " dB"
    _ok("boxy room: rim_city in a room of 0.9 gets " + " / ".join(f"{x:+.1f}" for x in d) + " dB at 125 / 160 / 200 / "
        f"250 Hz (re 1 kHz) and keeps its room ({got['draw'][0]}); no other break and no smaller room gets the cut")


# ----------------------------------------------------------------------------- offline engine

def _render(genre: str, variant: int, start, seed: int, seconds: float, workers=None) -> tuple:
    """A clip at unity master, so that its level can be held against the ceiling."""
    return render_audio_array(seconds, genre=genre, variant=variant, seed=seed, start=start, master=1.0,
                              workers=workers)


def _engine(genre: str, variant: int) -> JungleEngine:
    return JungleEngine(genre=genre, variant=variant, seed=SEED, start="drop", master=1.0,
                        workers=default_workers())


def _play(engine: JungleEngine, heard: list, done) -> np.ndarray:
    """Render blocks until ``done(telemetry)``: checks each block, keeps every Telemetry, returns the audio."""
    blocks = []
    while True:
        out, t = engine.render_block()
        assert out.shape == (2, BLOCK) and np.isfinite(out).all(), "the engine produced a bad block"
        assert np.abs(out).max() <= PEAK_LIMIT, "a block is above the ceiling"
        blocks.append(out)
        heard.append(t)
        if done(t):
            return np.concatenate(blocks, axis=1)


def _bar_tempos(heard: list) -> list[float]:
    """The tempo of each bar a stream of telemetry went through."""
    bars: dict[int, list[float]] = {}
    for t in heard:
        bars.setdefault(t.bar_index, []).append(t.bpm)
    return [max(set(v), key=v.count) for _, v in sorted(bars.items())]


def _check_stream(heard: list) -> None:
    """Consecutive telemetry: time moves forward at the reported tempo, counters never fall, and the
    tempo moves by at most STEP per bar unless two tracks are being cut together."""
    for a, b in zip(heard, heard[1:]):
        assert b.cycle > a.cycle and b.bar_index - a.bar_index in (0, 1), (a.cycle, b.cycle)
        if b.bar_index == a.bar_index:
            assert abs(b.cycle - a.cycle - BLOCK * b.bpm / (240.0 * SR)) < 3e-4, (a.cycle, b.cycle, b.bpm)
        assert b.kick_hits >= a.kick_hits and b.snare_hits >= a.snare_hits
        assert b.track_index >= a.track_index
    tempos = _bar_tempos(heard)
    track = {t.bar_index: t.track_index for t in heard}
    mixing = {t.bar_index for t in heard if t.mix_title}
    for bar, (x, y) in enumerate(zip(tempos, tempos[1:]), heard[0].bar_index + 1):
        if abs(y - x) > STEP + 1e-6:
            assert track[bar] != track[bar - 1] or {bar - 1, bar} & mixing, f"bar {bar}: tempo {x} -> {y}"


def _check_fade(out: np.ndarray, ref: np.ndarray, start: float, end: float) -> None:
    """``out`` is ``ref`` under a gain that is ``start`` in the first block, ``end`` in the last one
    and never jumps in between."""
    loud = np.abs(ref) > 0.02
    assert loud[:, :BLOCK].any() and loud[:, -BLOCK:].any(), "the reference is too quiet to follow a fade"
    gain = np.full(ref.shape, np.nan)
    gain[loud] = out[loud] / ref[loud]
    assert np.nanmax(np.abs(gain[:, :BLOCK] - start)) < 1e-3, "the fade starts early or from another level"
    assert np.nanmax(np.abs(gain[:, -BLOCK:] - end)) < 1e-3, "the fade has not arrived"
    assert min(start, end) - 1e-3 <= np.nanmin(gain) and np.nanmax(gain) <= max(start, end) + 1e-3
    assert np.nanmax(np.abs(np.diff(gain, axis=1))) <= 0.05, "the gain jumps: this fade clicks"


def _job_mixer() -> dict:
    """Mute, master and one fader on a synchronous engine, against an untouched render of the same set."""
    ref, _ = _render("jungle", 1, "drop", SEED, 232 * BLOCK / SR)
    engine = _engine("jungle", 1)
    played: list[np.ndarray] = []

    def run(blocks: int) -> list:
        heard: list = []
        played.append(_play(engine, heard, lambda t: len(heard) == blocks))
        return heard

    def last(blocks: int, back: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """``blocks`` blocks that end ``back`` blocks ago, and the same stretch of the untouched render."""
        out = np.concatenate(played, axis=1)
        end = out.shape[1] - back * BLOCK
        return out[:, end - blocks * BLOCK:end], ref[:, end - blocks * BLOCK:end]

    def untouched(blocks: int) -> bool:
        out, want = last(blocks)
        return np.array_equal(out.astype(np.float32), want)

    try:
        run(40)
        assert untouched(40), "an engine driven by hand and render_audio_array disagree"

        engine.apply(("mute", True))
        run(FADE_BLOCKS)
        _check_fade(*last(FADE_BLOCKS + 1), 1.0, 0.0)
        heard = run(20)
        assert not last(20)[0].any(), "a muted engine does not give digital silence"
        assert heard[-1].cycle > heard[0].cycle, "the music stops while muted"
        engine.apply(("mute", False))
        run(FADE_BLOCKS)
        _check_fade(*last(FADE_BLOCKS + 1), 0.0, 1.0)
        run(12)
        assert untouched(12), "unmuting does not bring the same mix back"

        engine.apply(("master", 0.5))
        run(FADE_BLOCKS + 12)
        out, want = last(12)
        gain = float(np.sum(out * want) / np.sum(np.square(want, dtype=np.float64)))
        assert 0.05 < gain < 0.95, gain
        assert np.abs(out - gain * want).max() < 1e-5, "the master volume is not a plain gain"
        _check_fade(*last(FADE_BLOCKS + 1, back=12), 1.0, gain)
        engine.apply(("master", 1.0))
        run(FADE_BLOCKS)
        _check_fade(*last(FADE_BLOCKS + 1), gain, 1.0)
        run(12)
        assert untouched(12), "the master volume at 1 does not bring the same mix back"

        engine.apply(("vol", "breaks", 0.0))
        heard = run(48)
        assert max(t.break_env for t in heard[-8:]) < 0.02, "breaks in the meters with their fader at 0"
        out, want = last(24)
        change = _db(_rms(out - want))
        assert change > -40.0, f"the breaks fader at 0 changes the mix by {change:.1f} dBFS only"
        engine.apply(("vol", "breaks", 0.8))
        heard = run(48)
        assert max(t.break_env for t in heard) > 0.05, "the breaks do not come back with their fader"
    finally:
        engine.close()
    return {"gain": gain, "change": change}


def _job_tempo() -> list[float]:
    """A tempo hold and its release on a synchronous engine; returns the tempo of every bar."""
    low, high = STYLES["liquid"].bpm_range
    engine = _engine("liquid", 1)
    heard: list = []
    try:
        _play(engine, heard, lambda t: t.bar_index >= 2)
        home = heard[0].bpm
        engine.apply(("bpm", home + 5.0))
        _play(engine, heard, lambda t: t.bar_index >= 8)
        engine.apply(("bpm", None))
        _play(engine, heard, lambda t: t.bar_index >= 13)
    finally:
        engine.close()
    _check_stream(heard)
    tempos = _bar_tempos(heard)
    assert tempos[0] == tempos[2] == home, tempos
    assert tempos[3] > home and tempos[7] == home + 5.0, f"a hold 5 BPM up is not reached in 5 bars: {tempos}"
    assert all(x <= y for x, y in zip(tempos[2:7], tempos[3:8])), tempos
    assert low <= tempos[12] <= high and abs(tempos[12] - home) < STEP, f"the tempo is not released: {tempos}"
    return tempos


def _job_next() -> dict:
    """The "next" event and a style change on a synchronous engine."""
    engine = _engine("jungle", 1)
    heard: list = []
    try:
        _play(engine, heard, lambda t: t.bar_index >= 3)
        first = heard[-1]
        engine.apply(("event", "next", {}))
        _play(engine, heard,
              lambda t: t.track_index > first.track_index or t.bar_index > first.bar_index + NEXT_BARS)
        second = heard[-1]
        assert second.track_index > first.track_index, f"no new track {NEXT_BARS} bars after 'next'"
        assert second.track_title != first.track_title
        engine.apply(("genre", "midnight", 2))
        _play(engine, heard, lambda t: t.genre == "drill" or t.bar_index > second.bar_index + GENRE_BARS)
        assert (heard[-1].genre, heard[-1].genre_variant) == ("drill", 2), "the telemetry does not follow the style"
    finally:
        engine.close()
    _check_stream(heard)
    return {"bars": second.bar_index - first.bar_index, "titles": (first.track_title, second.track_title)}


def _job_fills() -> int:
    """Fills and malformed control messages on a synchronous engine: the music goes on.  Returns
    the number of bars played."""
    engine = _engine("breakcore", 2)
    heard: list = []
    audio = []
    try:
        audio.append(_play(engine, heard, lambda t: t.bar_index >= 1))
        for kind in ("fill", "drop", "build"):
            engine.apply(("fill", kind))
            bar = heard[-1].bar_index
            audio.append(_play(engine, heard, lambda t: t.bar_index >= bar + 2))
        for message in MALFORMED:
            engine.apply(message)
            count = len(heard)
            audio.append(_play(engine, heard, lambda t: len(heard) >= count + 4))
        engine.apply(("bpm", None))
        bar = heard[-1].bar_index
        audio.append(_play(engine, heard, lambda t: t.bar_index >= bar + 2))
    finally:
        engine.close()
    _check_stream(heard)
    out = np.concatenate(audio, axis=1)
    quietest = min(_rms(out[:, i:i + SR]) for i in range(0, out.shape[1] - SR, SR // 2))
    assert _db(quietest) > -40.0, f"the music stops: one second at {_db(quietest):.1f} dBFS"
    assert heard[-1].kick_hits > heard[0].kick_hits and heard[-1].snare_hits > heard[0].snare_hits
    return heard[-1].bar_index + 1


def _job_wav(path: str, seconds: float) -> list[float]:
    """Export a WAV file; returns what the progress callback was given."""
    for bad in ({"seconds": 0}, {"seconds": -2.0}, {"minutes": 0}, {"minutes": -1.0}):
        try:
            render_wav(path + ".bad", **bad)
        except ValueError:
            continue
        raise AssertionError(f"render_wav with {bad} did not raise ValueError")
    assert not os.path.exists(path + ".bad"), "a refused export left a file"
    progress: list[float] = []
    out = render_wav(path, genre="liquid", variant=1, seconds=seconds, seed=SEED, start="drop",
                     progress_cb=progress.append)
    assert out == path
    return progress


def _job_speed() -> tuple:
    """Render the reference clip again, up to five times; the first result and the best time."""
    first, best = None, math.inf
    for _ in range(5):
        t0 = time.perf_counter()
        result = _render(*REFERENCE)
        best = min(best, time.perf_counter() - t0)
        if first is None:
            first = result
        if REFERENCE[4] / best >= MIN_SPEED:
            break
    return first, best


def _check_audio(audio: np.ndarray, seconds: float, drop: bool) -> tuple[float, float]:
    """Shape, headroom, level and stereo picture of a clip; returns its RMS and peak in dBFS."""
    assert audio.dtype == np.float32 and audio.shape == (2, round(seconds * SR)), (audio.dtype, audio.shape)
    assert np.isfinite(audio).all()
    x = audio.astype(np.float64)
    peak, level = float(np.abs(x).max()), _db(_rms(x))
    assert peak <= PEAK_LIMIT, f"peak {_db(peak):.2f} dBFS is above the ceiling"
    assert np.abs(x.mean(axis=1)).max() < 0.005, "DC offset"
    assert (-26.0 if drop else -45.0) <= level <= -9.0, f"RMS {level:.1f} dBFS"
    if drop:
        quietest = min(_rms(x[:, i:i + SR]) for i in range(0, x.shape[1] - SR + 1, SR // 2))
        assert _db(quietest) > -32.0, f"one second of a drop at {_db(quietest):.1f} dBFS"
    assert _rms(x[0] - x[1]) > 0.01 * _rms(x[0] + x[1]), "left and right are the same"
    correlation = float(np.corrcoef(x[0], x[1])[0, 1])
    assert correlation > (0.3 if drop else 0.0), f"left / right correlation {correlation:.2f}"
    return level, _db(peak)


def _check_telemetry(heard: list, seconds: float, genre: str, variant: int, drop: bool) -> None:
    """One Telemetry per block with every field of the documented type and inside its range."""
    assert len(heard) == math.ceil(seconds * SR / BLOCK), len(heard)
    low, high = STYLES[genre].bpm_range
    for t in heard:
        assert type(t) is Telemetry
        for kind, names in TELEMETRY_TYPES.items():
            for name in names:
                assert type(getattr(t, name)) is kind, f"Telemetry.{name} is a {type(getattr(t, name)).__name__}"
        for name in TELEMETRY_TYPES[float]:
            assert math.isfinite(getattr(t, name)), f"Telemetry.{name} = {getattr(t, name)}"
        for name in UNIT_FIELDS:
            assert 0.0 <= getattr(t, name) <= 1.0, f"Telemetry.{name} = {getattr(t, name)}"
        assert low - 1e-6 <= t.bpm <= high + 1e-6 and abs(t.cps - t.bpm / 240.0) < 1e-9, t.bpm
        assert t.bar_index == int(t.cycle) and abs(t.cycle - t.bar_index - t.cycle_phase) < 1e-9, t.cycle
        assert t.beat_index == int(t.cycle_phase * 4.0) and t.beat_phase < 1.0 and t.phrase_phase < 1.0
        for name, size in (("fft_bands", 16), ("fft_peaks", 16), ("waveform", 64)):
            values = getattr(t, name)
            assert values.shape == (size,) and values.dtype == np.float32 and np.isfinite(values).all(), name
        assert t.fft_bands.min() >= 0.0 and t.fft_peaks.max() <= 1.0 and (t.fft_peaks >= t.fft_bands).all()
        assert np.abs(t.waveform).max() <= 1.0
        assert t.kick_hits >= 0 and t.snare_hits >= 0 and t.track_index >= 0
        assert t.break_slice_count in (8, 16) and 0 <= t.break_slice_idx < t.break_slice_count
        assert t.break_speed != 0.0 and t.break_reversed == (t.break_speed < 0.0)
        assert 20.0 <= t.bass_pitch_hz <= 500.0 and 50.0 <= t.lead_pitch_hz <= 10000.0
        assert 12 <= t.chord_root_midi <= 96 and t.chord_quality
        assert not (t.is_drop and t.is_breakdown)
        assert (t.genre, t.genre_variant) == (genre, variant), (t.genre, t.genre_variant)
        assert t.track_title and t.section and t.key_name and t.pattern_text
        assert 0 <= t.section_bar and (t.section_bars == 0 or t.section_bar < t.section_bars)
        assert len(set(t.active_layers)) == len(t.active_layers) and set(t.active_layers) <= set(STEMS)
    _check_stream(heard)
    assert heard[-1].bar_index >= 3, heard[-1].bar_index
    assert max(float(t.fft_bands.max()) for t in heard) > 0.2 and max(t.l_rms + t.r_rms for t in heard) > 0.05
    if drop:
        assert {"breaks", "bass"} <= set(heard[0].active_layers), heard[0].active_layers
        assert heard[-1].kick_hits > heard[0].kick_hits and heard[-1].snare_hits > heard[0].snare_hits
        for name in ("kick_env", "snare_env", "break_env", "bass_env", "energy"):
            assert max(getattr(t, name) for t in heard) > 0.05, f"Telemetry.{name} stays flat in a drop"


def _same_telemetry(a: Telemetry, b: Telemetry) -> bool:
    return all(np.array_equal(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(Telemetry))


def test_offline_engine() -> tuple:
    """One batch of offline renders and engine sessions; returns the clip that other renders repeat."""
    fields = sorted(name for names in TELEMETRY_TYPES.values() for name in names)
    assert fields == sorted(f.name for f in dataclasses.fields(Telemetry)), "a Telemetry field is not covered"

    other_seed = ("jungle", 1, "drop", SEED + 1, CLIP_SECONDS)
    liquid = ("liquid", 1, "drop", SEED, CLIP_SECONDS)
    wanted = [(genre, 1, "drop", SEED, CLIP_SECONDS) for genre in STYLE_ORDER if genre != "jungle"]
    wanted += [REFERENCE, ("jungle", 0, "drop", SEED, CLIP_SECONDS), ("jungle", 2, "drop", SEED, CLIP_SECONDS),
               ("atmospheric", 1, None, SEED, CLIP_SECONDS), other_seed]
    wav_path = str(Path(_TMP.name) / "export.wav")
    wav_seconds = 3.0
    jobs = [("next track", _job_next, ()), ("tempo hold", _job_tempo, ()), ("mixer", _job_mixer, ()),
            ("fills", _job_fills, ()), ("render without workers", _render, (*REFERENCE[:4], 2.5, 0)),
            ("wav export", _job_wav, (wav_path, wav_seconds))]
    jobs += [("clip " + "/".join(map(str, clip)), _render, clip) for clip in wanted]
    after_next, tempos, mixer, fills, inline, progress, *rendered = _farm(jobs, max(2, CPUS // 3), 420.0)
    clips = dict(zip(wanted, rendered))

    levels, peaks = [], []
    for (genre, variant, start, _, seconds), (audio, heard) in clips.items():
        level, peak = _check_audio(audio, seconds, drop=start == "drop")
        if start == "drop":
            levels.append(level)
        peaks.append(peak)
        _check_telemetry(heard, seconds, genre, variant, drop=start == "drop")
    _ok(f"offline renders: {len(clips)} clips (six styles, three moods, top of a track, another seed), "
        f"drops at {min(levels):.1f}..{max(levels):.1f} dBFS RMS, peaks up to {max(peaks):.2f} dBFS, stereo")
    _ok(f"telemetry: one per block, {len(fields)} fields of the right type and range, time follows the tempo, "
        f"hits only count up")

    audio, heard = clips[REFERENCE]
    assert np.array_equal(inline[0], audio[:, :inline[0].shape[1]]), "rendering without workers changes the samples"
    assert all(_same_telemetry(a, b) for a, b in zip(inline[1], heard)), "... and the telemetry"
    other, other_heard = clips[other_seed]
    assert not np.array_equal(other, audio[:, :other.shape[1]]), "another seed gives the same samples"
    titles = (heard[0].track_title, other_heard[0].track_title)
    _ok(f"seeds: with and without workers the samples are identical; seed {SEED} plays {titles[0]!r}, "
        f"seed {SEED + 1} plays {titles[1]!r}")

    with wave.open(wav_path, "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (2, 2, SR)
        frames = wf.getnframes()
        pcm = np.frombuffer(wf.readframes(frames), dtype="<i2").reshape(-1, 2).T / 32767.0
    assert frames == round(wav_seconds * SR) and frames % BLOCK, f"{frames} frames for {wav_seconds:g} s"
    assert _db(_rms(pcm)) > -30.0, "the WAV file is silent"
    assert progress == sorted(progress) and progress[0] > 0.0 and progress[-1] == 1.0, progress
    # two milliseconds of fade-in, then the array render sample for sample until the end fades out
    a, b = SR // 500, frames - round(0.1 * wav_seconds * SR)
    same = clips[liquid][0][:, :frames]
    assert np.abs(pcm[:, a:b] - same[:, a:b]).max() <= 2.0 / 32767.0, "the WAV and the array differ"
    assert (np.abs(pcm[:, :a]) <= np.abs(same[:, :a]) + 2.0 / 32767.0).all(), "the WAV does not fade in"
    assert _rms(pcm[:, :3 * BLOCK]) >= 0.9 * _rms(same[:, :3 * BLOCK]), "the fade-in takes the first hit away"
    c = b + (frames - b) // 4
    assert (np.abs(pcm[:, b:]) <= np.abs(same[:, b:]) + 2.0 / 32767.0).all(), "the end of the WAV is not a fade"
    assert _rms(pcm[:, b:c]) >= 0.5 * _rms(same[:, b:c]), "the WAV ends abruptly"
    assert np.abs(pcm[:, -BLOCK // 8:]).max() < 0.02, "the WAV does not fade out to silence"
    _ok(f"render_wav: stereo 16-bit {SR} Hz, exactly {frames} frames for {wav_seconds:.0f} s, the array render "
        f"sample for sample between a 2 ms fade-in and the fade-out, progress reaches 1.0, ValueError for a "
        f"duration of zero or less")

    _ok(f"mixer: mute fades to digital silence and back without a click, master 0.5 is a plain gain of "
        f"{mixer['gain']:.2f}, breaks fader at 0 changes the mix by {mixer['change']:.1f} dBFS")
    _ok("tempo hold: " + " ".join(f"{x:g}" for x in tempos) + " BPM (5 up from bar 3, released from bar 9)")
    _ok(f"next track: {after_next['titles'][0]!r} -> {after_next['titles'][1]!r} {after_next['bars']} bars after "
        f"'next'; a style change shows in the telemetry within {GENRE_BARS} bars")
    _ok(f"fills and {len(MALFORMED)} malformed messages: {fills} bars without a gap or a bad sample")
    return clips[REFERENCE]


def test_speed(clip: tuple) -> None:
    (audio, heard), best = _farm([("repeat render", _job_speed, ())], 1, 240.0)[0]
    assert np.array_equal(audio, clip[0]), "the same seed gives different samples"
    assert all(_same_telemetry(a, b) for a, b in zip(heard, clip[1], strict=True)), "... different telemetry"
    speed = REFERENCE[4] / best
    assert speed >= MIN_SPEED, f"with its sounds cached a render runs at {speed:.1f} times real time"
    _ok(f"repeat render: sample-identical, {REFERENCE[4]:.0f} s in {best:.2f} s ({speed:.1f} times real time)")


def _job_drop_landing() -> list:
    """The performer's drop asked for so that it lands on the second bar of a two-bar bass phrase, and once on a
    first bar, against the same set untouched -> [(bar it lands on, bass untouched, bass with the drop)]."""
    bass = STEMS.index("bass")
    bank = Bank(workers=0).start()

    def run(bars: int, drop_at) -> list:
        comp, renderer = Composer(seed=SEED, genre="jungle", variant=1, start="drop", bank=bank), Renderer(bank)
        out = []
        for bar in range(bars):
            if bar == drop_at:
                comp.fill("drop")
            bank.request(comp.upcoming())
            plan = comp.plan()
            out.append((plan, renderer.render(plan).stems[bass]))
        return out

    try:
        plain = run(12, None)
        # a phrase is written in its first bar and goes on through the second
        starts = [bar for bar, (plan, _) in enumerate(plain) if any(ev.stem == "bass" for ev in plan.events)]
        first = next(bar for bar in starts if bar >= 3 and bar + 1 not in starts and bar + 2 in starts)
        levels = []
        for drop_at in (first, first + 1):
            got = run(drop_at + 2, drop_at)
            ends = [b1 for (_, stem), bus in got[drop_at][0].buses.items() if stem == "bass" for _, b1 in bus.mute]
            assert ends and max(ends) >= 4.0, "the drop no longer shuts the bass up to the bar line"
            levels.append((drop_at + 1, _db(_rms(plain[drop_at + 1][1])), _db(_rms(got[drop_at + 1][1]))))
    finally:
        bank.close()
    return levels


def _job_beds() -> dict:
    """The five takes of the vinyl surface; the bed pieces and the drone of the first track of a Focus set whose
    sub sits deep (planned with a stand-in break)."""
    from junglekit.audio import atmos
    crest = []
    for take in range(5):
        x = atmos.bed("vinyl", 16.0, seed=take).astype(np.float64)
        crest.append(_db(np.abs(x).max()) - _db(_rms(x)))
    lab = ["K", "-", "H", "-", "S", "-", "H", "-"] * 8
    sheet = {"label": lab, "kick": [float(c == "K") for c in lab], "snare": [float(c == "S") for c in lab],
             "hat": [float(c == "H") for c in lab], "starts": [100 * i for i in range(65)], "bpm": 166.0}
    comp = Composer(seed=101, genre="atmospheric", variant=0, bank=_StubBank({"any": sheet}))
    pieces, drones = [], []
    for _ in range(240):
        plan = comp.plan()
        if plan.marks.track_index or plan.marks.mix_title:
            break
        for ev in plan.events:
            kw = ev.src.kwargs()
            if ev.src.fn == "atmos:bed" and ev.dur > 12.0:
                pieces.append((kw["kind"], kw["seed"], round(ev.offset, 2)))
            elif ev.src.fn == "bass:line" and kw["patch"] == "sub" and kw["macro"].get("decay") == 1.0 \
                    and kw["notes"][0][2] <= 31:
                drones.append(kw["macro"].get("tone"))
    return {"crest": crest, "pieces": pieces, "drones": drones}


def test_part_writing() -> None:
    landing, beds = _farm([("drop landing", _job_drop_landing, ()), ("beds and drone", _job_beds, ())], 2, 240.0)
    for bar, want, have in landing:
        assert want > -40.0, f"bar {bar} of the untouched set has no bass line to hold the drop against"
        assert abs(have - want) < 1.0, f"a drop lands on bar {bar}: bass {have:.1f} dBFS, without it {want:.1f} dBFS"
    assert max(beds["crest"]) < 19.5, f"a vinyl take has a click {max(beds['crest']):.1f} dB over its RMS"
    pieces = beds["pieces"]
    assert len(pieces) >= 10 and len(set(pieces)) == len(pieces), f"a bed piece repeats take and point: {pieces}"
    assert len({take for _, take, _ in pieces}) == 5, f"the bed pieces do not go through the five takes: {pieces}"
    assert beds["drones"] and min(beds["drones"]) >= 0.75, f"the drone of a deep sub: tone {beds['drones']}"
    _ok(f"part writing: a drop that lands in a bass phrase keeps it (bars {', '.join(str(x[0]) for x in landing)}: "
        f"{', '.join(f'{x[2]:.1f}' for x in landing)} dBFS against {', '.join(f'{x[1]:.1f}' for x in landing)}), "
        f"vinyl clicks at most {max(beds['crest']):.1f} dB over the surface, {len(pieces)} bed pieces through five "
        f"takes without a repeat, the drone of a deep sub with its harmonics")


def _crest_scan(x: np.ndarray) -> np.ndarray:
    """5 ms windows of a stereo signal: the peak of the louder channel over the RMS of the 20 ms around it, dB."""
    n, h, w = x.shape[1], int(0.010 * SR), int(0.005 * SR)
    p2 = np.concatenate([[0.0], np.cumsum((x * x).mean(axis=0))])
    i = np.arange(n)
    lo, hi = np.clip(i - h, 0, n), np.clip(i + h, 0, n)
    loc = np.sqrt(np.maximum((p2[hi] - p2[lo]) / np.maximum(hi - lo, 1), 1e-30))
    r = np.abs(x).max(axis=0) / loc
    k = n // w
    return 20.0 * np.log10(np.maximum(r[:k * w].reshape(k, w).max(axis=1), 1e-12))


def _job_crackle_and_drone() -> dict:
    """The crest scan of the five vinyl takes, full band and over 3 kHz, and the 5 ms windows of their top end that
    stand 6 dB or more over the same take built without clicks; the drone that the first track of a Focus set whose
    sub sits deep holds under its beatless lead-in (planned with a stand-in break), rendered with the line it held
    before beside it -> harmonics re its root, RMS of both."""
    from junglekit.audio import atmos, bass
    from junglekit.audio import harmony as H

    def top_of(x):
        sp = np.fft.rfft(x, axis=-1)
        sp[:, np.fft.rfftfreq(x.shape[1], 1.0 / SR) < 3000.0] = 0.0
        return np.fft.irfft(sp, x.shape[1], axis=-1)

    def peaks(x):
        m, w = np.abs(x).max(axis=0), int(0.005 * SR)
        return m[:len(m) // w * w].reshape(-1, w).max(axis=1)

    takes, clicks = [], atmos._clicks
    for take in range(5):
        x = atmos.bed("vinyl", 16.0, seed=take).astype(np.float64)
        atmos._clicks = lambda *a, **k: None
        try:
            bare = atmos.bed("vinyl", 16.0, seed=take).astype(np.float64)
        finally:
            atmos._clicks = clicks
        top = top_of(x)
        full, scan = _crest_scan(x), _crest_scan(top)
        out6 = int((20.0 * np.log10(peaks(top) / np.maximum(peaks(top_of(bare)), 1e-12)) >= 6.0).sum())
        takes.append((float(full.max()), float(scan.max()), int((scan > 12.0).sum()), out6))
    lab = ["K", "-", "H", "-", "S", "-", "H", "-"] * 8
    sheet = {"label": lab, "kick": [float(c == "K") for c in lab], "snare": [float(c == "S") for c in lab],
             "hat": [float(c == "H") for c in lab], "starts": [100 * i for i in range(65)], "bpm": 166.0}
    comp = Composer(seed=101, genre="atmospheric", variant=0, bank=_StubBank({"any": sheet}))
    kw = None
    for _ in range(64):
        for ev in comp.plan().events:
            k = ev.src.kwargs()
            if ev.src.fn == "bass:line" and k["patch"] == "sub" and k["macro"].get("decay") == 1.0:
                kw = k
                break
        if kw is not None:
            break
    assert kw is not None and kw["notes"][0][2] <= 31, f"no drone on a deep root in the lead-in: {kw}"
    old = dict(kw, macro={"tone": 0.75, "decay": 1.0, "glide": 0.3})
    f0 = H.midi_hz(kw["notes"][0][2])
    a, b = int(0.5 * SR), int((kw["dur"] - 0.2) * SR)
    out = {"takes": takes, "midi": kw["notes"][0][2], "dur": kw["dur"]}
    for name, k in (("drone", kw), ("before", old)):
        y = np.asarray(bass.line(**k), dtype=np.float64)[a:b]
        win = np.hanning(len(y))
        spec_ = np.abs(np.fft.rfft(y * win, 16 * len(y)))
        f = np.fft.rfftfreq(16 * len(y), 1.0 / SR)
        line = [_db(spec_[(f > h * f0 * 0.97) & (f < h * f0 * 1.03)].max()) for h in (1, 2, 3)]
        out[name] = (line[1] - line[0], line[2] - line[0], _db(_rms(y)))
    return out


def test_crackle_and_drone() -> None:
    (res,) = _farm([("crackle and drone", _job_crackle_and_drone, ())], 1, 120.0)
    for take, (full, top, ticks, _) in enumerate(res["takes"]):
        # the surface noise alone reaches about 13-14 dB in this scan: no click may stand much over it
        assert full <= 14.5, f"vinyl take {take}: a click {full:.1f} dB over the 20 ms around it"
        assert top <= 19.5, f"vinyl take {take}: a click {top:.1f} dB over the 20 ms around it, over 3 kHz"
        assert ticks >= 200, f"vinyl take {take}: only {ticks} windows of ticks stand out of the top end"
    # ... but the crackle must still be heard: about 3 ticks a second stand 6 dB out of the surface's top end
    rate6 = sum(t[3] for t in res["takes"]) / 80.0
    assert 2.2 <= rate6 <= 4.5, f"vinyl: {rate6:.2f} ticks a second stand 6 dB or more out of the surface's top end"
    h2, h3, level = res["drone"]
    assert -20.0 <= h2 <= -15.0 and -20.0 <= h3 <= -15.0, \
        f"the drone on midi {res['midi']}: 2nd {h2:.1f} dB, 3rd {h3:.1f} dB re its root"
    assert abs(level - res["before"][2]) <= 0.5, f"the drone's level moved {level - res['before'][2]:+.2f} dB"
    _ok(f"vinyl crackle: the loudest clicks {min(t[0] for t in res['takes']):.1f}-{max(t[0] for t in res['takes']):.1f} "
        f"dB over the 20 ms around them ({max(t[1] for t in res['takes']):.1f} over 3 kHz), "
        f"{min(t[2] for t in res['takes'])}+ ticks standing out per take, {rate6:.1f} a second by 6 dB or more; the "
        f"drone on midi {res['midi']}: 2nd "
        f"{h2:.1f}, 3rd {h3:.1f} dB re its root (were {res['before'][0]:.1f}, {res['before'][1]:.1f}), level "
        f"{level - res['before'][2]:+.2f} dB")


def _job_drone_bus() -> list:
    """The drone under the lead-in of the first track of a Focus set whose sub sits deep (planned with a stand-in
    break), and the same bar with the sub's octave back at G1, which puts the drone on D2 -> [(the drone's note, the
    bass bus's low-pass in that bar)]."""
    lab = ["K", "-", "H", "-", "S", "-", "H", "-"] * 8
    sheet = {"label": lab, "kick": [float(c == "K") for c in lab], "snare": [float(c == "S") for c in lab],
             "hat": [float(c == "H") for c in lab], "starts": [100 * i for i in range(65)], "bpm": 166.0}
    out = []
    for low in (None, 31):
        comp = Composer(seed=101, genre="atmospheric", variant=0, bank=_StubBank({"any": sheet}))
        if low is not None:
            comp.places[0].tr.sub_low = low
        plan = comp.plan()
        ev = next(e for e in plan.events if e.src.fn == "bass:line" and e.src.kwargs()["macro"].get("decay") == 1.0)
        out.append((ev.src.kwargs()["notes"][0][2], plan.buses[(ev.deck, "bass")].lp))
    return out


def _job_kick_tails() -> dict:
    """The layer kicks the song book draws for 20 tracks of every style and mood (seed 102), each against glide_fast
    on A1 (55 Hz, sweep from its own start), the same yardstick for every sheet: where the tail lands; where the sweep
    starts (the mean frequency of the body's first half cycle, re the sheet's own start); how loud its tail (15-150 ms,
    under the break's own kick) is through the glue's side-chain filter; how much of it lies at 160 Hz-1 kHz, the punch
    that carries it on small speakers; and its crest factor re the same sheet on A1. The same for the kick of track 5
    of atmospheric / cruise."""
    from junglekit.audio import machines, tracks
    from junglekit.audio.filt import ir_from_spec
    hp = ir_from_spec([("hp", Desk.GLUE["sc_hp"])], 2048)

    def measure(kw):
        kw = {k: v for k, v in kw.items() if k != "sheet"}
        x = machines.kick(**kw, vel=1.0)
        body = machines.kick(**dict(kw, click=-40.0, warm=0.0), vel=1.0)
        i0 = int(0.0004 * SR)                    # past the attack, where the click (40 dB down) cannot flip a sign
        half = i0 + int(np.argmax(body[i0:] < 0.0))
        p = np.abs(np.fft.rfft(x, 1 << 16)) ** 2
        f = np.fft.rfftfreq(1 << 16, 1.0 / SR)
        return (_db(_rms(np.convolve(x, hp)[int(0.015 * SR):int(0.15 * SR)])),
                _db(np.abs(x).max()) - _db(_rms(x[:int(0.15 * SR)])),
                10.0 * math.log10(p[(f >= 160.0) & (f < 1000.0)].sum() / p.sum()), SR / (2.0 * half))

    drawn, arcade = {}, None
    for key in STYLE_ORDER:
        for v in range(3):
            style, mood = get_style(key, v)
            hist, prev = {}, None
            for i in range(20):
                prev = tracks.design(i, 102, style, mood, prev, hist)
                kw = prev.kick
                drawn[(kw["sheet"], round(kw["f1"] * 2.0 ** (kw.get("tune", 0.0) / 12.0), 2))] = kw
                if (key, v, i) == ("atmospheric", 1, 5):
                    arcade = kw
    ref = measure(dict(tracks.KICK_SHEETS["glide_fast"], f1=55.0))
    out = {}
    for name, kw in sorted(drawn.items()) + [(("arcade", 0.0), arcade)]:
        sheet = tracks.KICK_SHEETS[kw["sheet"]]
        own = measure(dict(sheet, f1=55.0))
        got = measure(kw)
        out[name] = (kw["sheet"], kw["f1"] * 2.0 ** (kw.get("tune", 0.0) / 12.0), got[0] - ref[0], got[1] - own[1],
                     got[2] - ref[2], got[3] / sheet["f0"])
    return out


def test_drone_bus_and_kick_tails() -> None:
    bus, tails = _farm([("drone bus", _job_drone_bus, ()), ("kick tails", _job_kick_tails, ())], 2, 120.0)
    (deep, deep_lp), (high, high_lp) = bus
    assert deep <= 31 and deep_lp is not None and min(deep_lp) >= 300.0, \
        f"the drone on midi {deep}: the bass bus's low-pass {deep_lp} holds back the harmonics that carry its root"
    assert high > 31 and high_lp is not None and max(high_lp) < 300.0, \
        f"the drone on midi {high}: the bass bus is open to {high_lp} Hz over a root that is heard itself"
    arcade = tails.pop(("arcade", 0.0))
    for sheet, hz, glue, crest, punch, start in [arcade, *tails.values()]:
        # a tail over about 63 Hz sits on the break kick's body, where the master's glue listens
        assert 43.5 <= hz <= 63.0, f"a {sheet} kick lands its tail on {hz:.1f} Hz"
        # only the tail moves to the key: a sweep moved down with it loses the punch
        assert 0.85 <= start <= 1.05, f"a {sheet} kick on {hz:.1f} Hz starts its sweep at {start:.2f} x the sheet's"
        assert punch >= -1.0, f"a {sheet} kick on {hz:.1f} Hz: 160 Hz-1 kHz {punch:+.1f} dB re glide_fast on A1"
        # glide_slow is the hottest sheet in the glue's side chain by nature (+5..6 dB); nothing may go past it
        assert glue <= 6.0, f"a {sheet} kick on {hz:.1f} Hz: its tail {glue:+.1f} dB through the glue's filter re " \
                            f"glide_fast on A1"
        assert abs(crest) <= 1.0, f"a {sheet} kick on {hz:.1f} Hz: crest factor {crest:+.1f} dB re the same on A1"
    hot = {}
    for sheet, hz, glue, crest, punch, start in tails.values():
        hot[sheet] = max(hot.get(sheet, -99.0), glue)
    _ok(f"drone bus: open to {min(deep_lp):.0f} Hz over the drone on midi {deep}, {max(high_lp):.0f} Hz over midi "
        f"{high}; layer kicks: {len(tails)} tails at {min(t[1] for t in tails.values()):.1f}-"
        f"{max(t[1] for t in tails.values()):.1f} Hz, sweeps starting at {min(t[5] for t in tails.values()):.2f}-"
        f"{max(t[5] for t in tails.values()):.2f} x the sheet's, 160 Hz-1 kHz "
        f"{min(t[4] for t in tails.values()):+.1f} dB at least, through the glue's filter at most " +
        ", ".join(f"{k} {v:+.1f}" for k, v in sorted(hot.items())) + f" dB re glide_fast on A1, crest within "
        f"{max(abs(t[3]) for t in tails.values()):.1f} dB of the same sheet on A1; the kick that pumped ({arcade[0]}) "
        f"on {arcade[1]:.1f} Hz, {arcade[2]:+.1f} dB")


def _job_sub_register() -> dict:
    """Where the sub puts every chord root (the default slot and the deep one); a bass line over the tonic in E; and
    every pad and keys voicing of every progression and colour level in the keys E, F and F# (whose roots the slot
    holds at the bottom) against the sub it sounds over -> {slots, deep, line, voicings, broken}."""
    from junglekit.audio import harmony as H
    broken, popped, n = [], [], 0
    for p in H.PROGRESSIONS:
        bass = list(p["bass"]) if "bass" in p else None
        for key in (4, 5, 6):
            for colour in range(5):
                played = [(r, H.colour_at(r, q, p["mode"], colour, tuple(p["dev"])), b) for r, q, b in p["prog"]]
                for kind in ("pad", "keys"):
                    try:
                        voicings = H.voice_lead(key, played, kind, loop=True, bass=bass)
                    except Exception:           # a chord without a voicing: the tracks keep the written one
                        continue
                    for k, v in enumerate(voicings):
                        pc = (key + (played[k][0] if bass is None or bass[k] is None else bass[k])) % 12
                        if not H.lil_ok(sorted(v)):
                            continue            # loose on its own already, whatever is under it
                        for low in (None, 26):
                            n += 1
                            if not H.lil_ok([H.sub_slot(pc, low)] + sorted(v)):
                                broken.append((p["id"], key, colour, kind, low, sorted(v)))
                        # under G1 the root's octave (the line pops up to it, and the sub sounds it along with the
                        # root) is where the lowest notes of the chord are
                        top = H.sub_slot(pc) + 12
                        if top < 43 and not H.lil_ok([top] + sorted(v)):
                            popped.append((p["id"], key, colour, kind, sorted(v)))
    line = [m for _, _, m, _, _ in H.bass_to_midi(H.BASS_PATTERNS[0], 4, 0, "m7", None, "aeolian")]
    return {"slots": [H.sub_slot(pc) for pc in range(12)], "deep": [H.sub_slot(pc, 26) for pc in range(12)],
            "line": line, "voicings": n, "broken": broken[:5], "nbroken": len(broken), "popped": popped[:5],
            "npopped": len(popped)}


def _job_bass_second_bar() -> list:
    """The bass tiles of the full sections of 12 tracks of every style and mood (seed 102) on two one-bar chords in a
    row (the first on an even bar), under a 2-bar pattern whose bars differ in rhythm -> [(title, section, bar,
    pattern, onsets of the second tile, onsets of the pattern's second bar)]."""
    from junglekit.audio import parts, tracks
    out = []
    for key in STYLE_ORDER:
        for v in range(3):
            style, mood = get_style(key, v)
            hist, prev = {}, None
            for i in range(12):
                prev = tracks.design(i, 102, style, mood, prev, hist)
                for sec in prev.secs:
                    if sec.on["bass"] < 1.0:
                        continue
                    harm = prev.harm(sec.role, None)
                    ctx = types.SimpleNamespace(tr=prev, sec=sec, cap=None)
                    for sb in range(0, sec.bars - 1, 2):
                        pat = parts.bass_pattern(prev, sec, sb)
                        if pat is None or parts.bass_pattern(prev, sec, sb + 1) is not pat:
                            continue
                        one = sorted({n[0] for n in pat["notes"] if n[0] < 16})
                        two = sorted({n[0] - 16 for n in pat["notes"] if n[0] >= 16})
                        if not two or one == two or harm.at(sb)[2] != 1 or harm.at(sb + 1)[2] != 1:
                            continue
                        tile = parts._bass_tile(ctx, harm, sb + 1)
                        out.append((prev.title, sec.role, sb + 1, pat["id"], sorted({n[0] for n in tile[0]}), two))
                        break
    return out


def test_sub_and_bass_bars() -> None:
    from junglekit.audio import harmony as H
    sub, bars = _farm([("sub register", _job_sub_register, ()), ("bass second bars", _job_bass_second_bar, ())],
                      2, 120.0)
    # every root has one slot from E1 to D#2: E, F and F# go under 47 Hz, the floor of a full mix, not to 82-92 Hz
    assert sorted(sub["slots"]) == list(range(28, 40)), f"the sub's slots: {sub['slots']}"
    assert all(H.midi_hz(sub["slots"][pc]) < 47.0 for pc in (4, 5, 6)), f"E, F, F# roots on {sub['slots'][4:7]}"
    assert sorted(sub["deep"]) == list(range(26, 38)), f"the deep sub's slots: {sub['deep']}"
    assert min(sub["line"]) == 28 and max(sub["line"]) <= 45, f"a bass line over E in E minor: {sub['line']}"
    assert sub["voicings"] > 10000 and sub["nbroken"] == 0, \
        f"{sub['nbroken']} of {sub['voicings']} voicings break the low-interval rules over the sub: {sub['broken']}"
    assert sub["npopped"] == 0, \
        f"{sub['npopped']} voicings break the low-interval rules over the octave of an E, F or F# root: {sub['popped']}"
    # under one chord per bar the 2-bar pattern runs on: the second chord gets the pattern's second bar
    assert len(bars) >= 5, f"only {len(bars)} pairs of one-bar chords under a 2-bar pattern found"
    wrong = [b for b in bars if b[4] != b[5]]
    assert not wrong, f"{len(wrong)} of {len(bars)} second bars play another bar of the pattern: {wrong[:3]}"
    _ok(f"sub: roots on midi {min(sub['slots'])}-{max(sub['slots'])} (E, F, F# on {sub['slots'][4:7]}), deep "
        f"{min(sub['deep'])}-{max(sub['deep'])}, a line over E on midi {min(sub['line'])}-{max(sub['line'])}; "
        f"{sub['voicings']} pad and keys voicings in E, F and F# clear the low-interval rules over it and over the "
        f"octave of an E, F or F# root; {len(bars)} "
        f"bass tiles on the second of two one-bar chords play the pattern's second bar")


def _job_low_octave() -> dict:
    """The sub, sub808, deep and fm patches note by note from E1 to D#2 (held 1 s, vel 0.8, with the macros a bass tile
    that reaches down to the note has) through a small speaker's 2nd-order 150 Hz high-pass, and the level of each
    note's fundamental; the lowest note of every sub, sub808, deep and fm tile in the sections with a bass line of
    12 tracks of every style and mood (seed 102), with the tile's "octave" macro
    -> {notes: {patch: {midi: (level, fundamental)}}, tiles}."""
    from junglekit.audio import bass, parts, tracks
    from junglekit.audio import harmony as H
    notes = {}
    for patch in ("sub", "sub808", "deep", "fm"):
        rows = {}
        for m in range(28, 40):
            mac = {"octave": 1.0} if m <= 32 else {}
            if patch in ("sub", "deep") and m <= 31:
                mac["tone"] = 0.75
            y = np.asarray(bass.line(patch, [[0.0, 1.0, m, 0.8]], 1.2, seed=1, macro=mac), dtype=np.float64)
            seg = y[int(0.2 * SR):int(0.9 * SR)]
            p = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
            f = np.fft.rfftfreq(len(seg), 1.0 / SR)
            f0 = H.midi_hz(m)
            rows[m] = (10.0 * math.log10((p * (f / 150.0) ** 4 / (1.0 + (f / 150.0) ** 4)).sum()),
                       10.0 * math.log10(p[(f > 0.9 * f0) & (f < 1.1 * f0)].sum()))
        notes[patch] = rows
    tiles = []
    for key in STYLE_ORDER:
        for v in range(3):
            style, mood = get_style(key, v)
            hist, prev = {}, None
            for i in range(12):
                prev = tracks.design(i, 102, style, mood, prev, hist)
                for sec in prev.secs:
                    if sec.on["bass"] <= 0.0:
                        continue
                    got = []
                    for sb in range(sec.bars):
                        ctx = types.SimpleNamespace(tr=prev, sec=sec, sb=sb, cap=None, entry=False, marks=None,
                                                    cut=False, step_s=0.09, bar_s=1.44,
                                                    add=lambda stem, beat, sp, lvl, **k: got.append(sp))
                        parts.write_bass(ctx)
                    for sp in got:
                        kw = sp.kwargs()
                        if kw["patch"] in ("sub", "sub808", "deep", "fm"):
                            tiles.append((min(n[2] for n in kw["notes"]), kw["macro"].get("octave", 0.0)))
    return {"notes": notes, "tiles": tiles}


def _job_pad_roots() -> list:
    """The pad chords of the sections without a bass line in 12 tracks of every style and mood (seed 102), at every
    chord -> [(the sub slot of the chord's bass root, the pad's lowest note)]."""
    from junglekit.audio import parts, tracks
    from junglekit.audio import harmony as H
    out = []
    for key in STYLE_ORDER:
        for v in range(3):
            style, mood = get_style(key, v)
            hist, prev = {}, None
            for i in range(12):
                prev = tracks.design(i, 102, style, mood, prev, hist)
                for sec in prev.secs:
                    if sec.on["bass"] > 0.0 or sec.on["pad"] <= 0.0:
                        continue
                    harm = prev.harm(sec.role, None)
                    for sb in range(sec.bars):
                        ci, bic, _cb = harm.at(sb)
                        if bic != 0:
                            continue
                        got = []
                        ctx = types.SimpleNamespace(tr=prev, sec=sec, sb=sb, cap=None, entry=False, marks=None,
                                                    bar_s=1.44, mood=mood.key,
                                                    add=lambda stem, beat, sp, lvl, **k: got.append(sp))
                        parts.write_pads(ctx)
                        midis = [m for sp in got for m in sp.kwargs()["midis"]]
                        if midis:
                            out.append((H.sub_slot(parts._bass_root(harm, ci)), min(midis)))
    return out


def test_low_octave_and_pad_roots() -> None:
    low, pads = _farm([("low octave", _job_low_octave, ()), ("pad roots", _job_pad_roots, ())], 2, 120.0)
    p10 = lambda xs: 10.0 * math.log10(np.mean([10.0 ** (x / 10.0) for x in xs]))
    for patch, rows in low["notes"].items():
        rest = p10([rows[m][0] for m in range(31, 40)])
        efg = p10([rows[m][0] for m in (28, 29, 30)])
        # through a small speaker, which drops their fundamental, E1 to F#1 roots carry like the roots above them
        # by their octave (alone they fall 4-5 dB short)
        assert efg >= rest - 1.5 and min(rows[m][0] for m in (28, 29, 30)) >= rest - 2.5, \
            f"{patch}: E1..F#1 {[round(rows[m][0] - rest, 1) for m in (28, 29, 30)]} dB re G1..D#2 through 150 Hz"
        # ... and give up some of their fundamental: the energy under 47 Hz that a mix has little of
        trim = [rows[m][1] - rows[33][1] for m in (28, 29, 30)]
        assert all(-2.5 <= t <= -1.5 for t in trim), f"{patch}: the fundamental of E1..F#1 {trim} dB re A1"
    under = [o for lo, o in low["tiles"] if lo <= 32]
    assert len(under) >= 20 and min(under) == 1.0, \
        f"{len(under) - under.count(1.0)} of {len(under)} tiles reaching under A1 without their octave"
    # where there is no bass line, the pad's own root over E, F or F# is E3..F#3, in the pads' register: E2..F#2
    # would double the harmonics that carry the deep drone and be the lowest note of the music under drums alone
    efg = [lo for s, lo in pads if s < 31]
    assert len(efg) >= 10 and min(efg) >= 43, \
        f"the pad's lowest note over E, F, F# without a bass line: {sorted(efg)[:8]}"
    rest = [lo for s, lo in pads if s >= 31]
    rel = {p: p10([r[m][0] for m in (28, 29, 30)]) - p10([r[m][0] for m in range(31, 40)])
           for p, r in low["notes"].items()}
    fund = [r[m][1] - r[33][1] for r in low["notes"].values() for m in (28, 29, 30)]
    _ok(f"low notes: E1..F#1 through a 150 Hz high-pass " + ", ".join(f"{p} {d:+.1f}" for p, d in rel.items()) +
        f" dB re G1..D#2, their fundamental {min(fund):+.1f}..{max(fund):+.1f} dB re A1, "
        f"{len(under)} tiles under A1 with their octave; without a bass line the pad's root over E, F, F# on midi "
        f"{min(efg)}+ ({len(efg)} chords), over the others {min(rest)}+")


def _job_bass_lines_and_kick() -> dict:
    """The first bar of every section with drums of 12 tracks of every style and mood (seed 102), as write_bass and
    track_buses write it: Techstep's light line where it plays on the reese (its body, its level against the sub's,
    the bass bus's low-pass over it); the line seed of every track; the same tile written by a track and by its twin
    one index on (the same notes on the same patch); the kick bus by sheet and energy."""
    from junglekit.audio import parts, tracks
    irs = dict.fromkeys(("room", "plate", "echo", "hall", "long", "throw"))
    light, kick, seeds, twin = [], [], {}, None
    for key in STYLE_ORDER:
        for v in range(3):
            style, mood = get_style(key, v)
            hist, prev = {}, None
            for i in range(12):
                prev = tracks.design(i, 102, style, mood, prev, hist)
                for sec in prev.secs:
                    if sec.on["breaks"] <= 0.0:
                        continue
                    ctx = parts.Ctx(prev, prev.index % 2, sec.start, sec, 0, prev.bpm, mood.key, None)
                    bus = parts.track_buses(ctx, irs)
                    if sec.on["kick"] >= 1.0:
                        kick.append((prev.kick["sheet"], sec.e, bus["kick"].gain))
                    if sec.on["bass"] < 1.0 or sec.role == "breakdown":
                        continue
                    parts.write_bass(ctx)
                    ev = next((e for e in ctx.ev if e.stem == "bass" and e.src.fn == "bass:line"), None)
                    if ev is None:
                        continue
                    kw = ev.src.kwargs()
                    seeds.setdefault((key, v), {})[i] = kw["seed"]
                    own = prev.bass_patch.get(parts.bass_pattern(prev, sec, 0)["id"], "sub")
                    if kw["patch"] == "reese" and own != "reese":
                        sub = parts.G["bass"] * parts._trim("bass", sec.e)
                        lp_sub = min(parts._ramp(sec.auto["bass_lp"], 0, min(sec.bars, 1 << 12))) \
                            if "bass_lp" in sec.auto else parts.SB.curve(parts.EM["bass"]["lp_hz"], sec.e)
                        light.append((prev.title, sec.name, kw["macro"].get("body", 1.0),
                                      20.0 * math.log10(ev.gain / sub), bus["bass"].lp,
                                      min(int(n[2]) for n in kw["notes"]), lp_sub, kw["macro"].get("octave", 0.0)))
                    if twin is None and key == "drill" and kw["patch"] == "reese":
                        other = dataclasses.replace(prev, index=prev.index + 1)     # shares the tile memo
                        ctx2 = parts.Ctx(other, other.index % 2, sec.start, sec, 0, other.bpm, mood.key, None)
                        parts.write_bass(ctx2)
                        ev2 = next(e for e in ctx2.ev if e.stem == "bass" and e.src.fn == "bass:line")
                        twin = (kw, ev2.src.kwargs(), ev.src.key, ev2.src.key)
    return {"light": light, "kick": kick, "seeds": seeds, "twin": twin}


def test_bass_lines_and_kick() -> None:
    got = _farm([("bass lines and kick", _job_bass_lines_and_kick, ())], 1, 120.0)[0]
    light = got["light"]
    # Focus Techstep plays its light line on the reese in grooves and drops: the bus opens its low-pass for the reese
    # (under the sub's, about 130 Hz, the reese is mostly filtered away), the line keeps the sub's level, and its saws
    # stand back, which at full body pile 125-400 Hz onto the breaks
    assert len(light) >= 5, f"only {len(light)} sections play the light line on the reese"
    shut = [x for x in light if x[4] is not None and min(x[4]) < 300.0]
    assert not shut, f"{len(shut)} of {len(light)} light reese sections under a bass low-pass of {shut[0][4]} Hz"
    full = [x for x in light if x[2] >= 1.0]
    assert not full, f"{len(full)} of {len(light)} light reese sections with the reese's full body: {full[:2]}"
    # ... on a deep root (G#1 and under) as well: there its sine gives way note by note, as the sub's fundamental does
    # (the octave macro), so that a pitch weighs the same in every tile, rather than the whole tile at the reese's trim
    from junglekit.audio import parts
    deep = [x for x in light if x[5] <= parts._DEEP_ROOT + 1]
    high = [x for x in light if x[5] > parts._DEEP_ROOT + 1]
    assert len(deep) >= 3 and len(high) >= 3, f"light reese sections on deep roots / above: {len(deep)} / {len(high)}"
    trimmed = [x for x in light if abs(x[3]) > 0.01 or x[2] != parts._LIGHT_REESE_BODY]
    assert not trimmed, f"light reese sections (lowest note, dB re the sub's level, body): " \
        f"{[(x[5], round(x[3], 2), x[2]) for x in trimmed[:4]]}"
    bare = [x for x in deep if x[7] != 1.0]
    assert not bare, f"light reese sections on deep roots without the octave macro: {[(x[5], x[7]) for x in bare[:4]]}"
    # its bus opens three times as far as the sub's, not four as for the reese's own lines, and not under 300 Hz
    wide = [x for x in light if x[4] is None or abs(min(x[4]) - max(3.0 * x[6], 300.0)) > 0.5]
    assert not wide, f"light reese sections whose low-pass is not three times the sub's (Hz, the sub's): " \
        f"{[(x[4], round(x[6])) for x in wide[:3]]}"
    # two tracks of a set that play the same notes on the same patch are two sounds, not one sound played again
    same = [k for k, s in got["seeds"].items() if len(set(s.values())) < len(s)]
    assert not same, f"tracks of one set share a bass-line seed in {same[:3]}"
    a, b, key_a, key_b = got["twin"]
    assert dict(a, seed=0) == dict(b, seed=0), f"the twin tiles differ in more than the seed: {a} / {b}"
    assert key_a != key_b, f"a track and its twin write the same bass-line sound (seed {a['seed']})"
    # the energy lift of the kick goes to kicks that sit far under the bass; a glide_fast kick (its tail at once and
    # held: 4.5 dB more at 30-90 Hz than the other sheets) stands within about 3 dB of it already and gets none
    fast = [x for x in got["kick"] if x[0] == "glide_fast" and 0.5 <= x[1] <= 0.7]
    lifted = [x for x in fast if max(x[2]) > 10 ** (-0.9 / 20)]
    assert len(fast) >= 5 and not lifted, f"{len(lifted)} of {len(fast)} glide_fast kick sections keep the lift"
    others = [x for x in got["kick"] if x[0] != "glide_fast" and x[2] != (1.0, 1.0)]
    assert not others, f"{len(others)} kick buses of other sheets off unity: {others[:3]}"
    assert all(max(g) <= 1.0 for _s, _e, g in got["kick"]), "a kick bus over unity"
    lp = sorted(min(x[4]) if x[4] is not None else 6000.0 for x in light)
    gf = [20.0 * math.log10(max(g)) for _s, _e, g in fast]
    _ok(f"bass lines: {len(high)} light reese sections at body {parts._LIGHT_REESE_BODY} and the sub's level, "
        f"{len(deep)} on a deep root at the same level with the octave macro, "
        f"under a low-pass of {lp[0]:.0f}-{lp[-1]:.0f} Hz (median {lp[len(lp) // 2]:.0f}); every track of a set its "
        f"own line seed, a twin tile another sound; {len(fast)} glide_fast kick sections at energy 0.5-0.7 "
        f"{min(gf):+.1f}..{max(gf):+.1f} dB on the bus, every other sheet at unity")


def _job_low_notes() -> dict:
    """Held notes (1 s, vel 0.8) from F1 to A1 on the reese and the sub, with a tile's macros without its octave, with
    it, and with it and the low weight at 1 -> the level of the fundamental and of the octave above it; and for 12
    tracks of every style and mood (seed 102) the share of the line's note time at F1 and under, the track's low
    weight, and the macros of its tiles that reach under A1 -> {notes: {(patch, case): {midi: (f0, f1)}}, tracks}."""
    from junglekit.audio import bass, parts, tracks
    from junglekit.audio import harmony as H
    notes = {}
    for patch in ("reese", "sub"):
        for case, mac in (("off", {}), ("on", {"octave": 1.0}), ("low", {"octave": 1.0, "low": 1.0})):
            rows = {}
            for m in (29, 30, 31, 33):
                y = np.asarray(bass.line(patch, [[0.0, 1.0, m, 0.8]], 1.2, seed=1, macro=mac), dtype=np.float64)
                y = y.mean(axis=0) if y.ndim == 2 else y
                seg = y[int(0.2 * SR):int(0.9 * SR)]
                p = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
                f = np.fft.rfftfreq(len(seg), 1.0 / SR)
                f0 = H.midi_hz(m)
                rows[m] = tuple(10.0 * math.log10(p[(f > 0.94 * k * f0) & (f < 1.06 * k * f0)].sum()) for k in (1, 2))
            notes[(patch, case)] = rows
    out = []
    for key in STYLE_ORDER:
        for v in range(3):
            style, mood = get_style(key, v)
            hist, prev = {}, None
            for i in range(12):
                prev = tracks.design(i, 102, style, mood, prev, hist)
                low = total = 0.0
                macs = []
                for sec in prev.secs:
                    if sec.on["bass"] <= 0.0:
                        continue
                    harm = prev.harm(sec.role, None)
                    for sb in range(sec.bars):
                        if harm.at(sb)[1] % 2:
                            continue
                        ctx = types.SimpleNamespace(tr=prev, sec=sec, sb=sb, cap=None, entry=False, marks=None,
                                                    cut=False, step_s=0.09, bar_s=1.44)
                        tile = parts._bass_tile(ctx, harm, sb)
                        for _s0, ln, m, _sl, _v in (tile[0] if tile else ()):
                            total += ln
                            low += ln if m <= 29 else 0.0
                        got = []
                        ctx.add = lambda stem, beat, sp, lvl, **k: got.append(sp)
                        parts.write_bass(ctx)
                        for sp in got:
                            kw = sp.kwargs()
                            if kw["patch"] != "upright" and min(n[2] for n in kw["notes"]) <= 32:
                                macs.append((kw["patch"], kw["macro"].get("octave", 0.0), kw["macro"].get("low", 0.0)))
                out.append((low / total if total else 0.0, parts._low_weight(prev), macs))
    return {"notes": notes, "tracks": out}


def test_low_notes_per_note_and_track() -> None:
    got = _farm([("low notes", _job_low_notes, ())], 1, 120.0)[0]
    nt = got["notes"]
    # the reese gives way under A1 note by note as the sub does: its sine -2 dB from F#1 down, a third of that on G1
    # and nothing on A1, whatever else the tile holds; its octave is the steady saw's and stays where it is
    for patch in ("reese", "sub"):
        off, on = nt[(patch, "off")], nt[(patch, "on")]
        f0 = {m: on[m][0] - off[m][0] for m in on}
        assert all(abs(f0[m] - want) <= 0.3 for m, want in ((29, -2.0), (30, -2.0), (31, -1.33), (33, 0.0))), \
            f"{patch}: the fundamental with the octave macro re without (dB): {[(m, round(d, 2)) for m, d in f0.items()]}"
    rs = {m: nt[("reese", "on")][m][1] - nt[("reese", "off")][m][1] for m in (29, 30, 31, 33)}
    assert all(abs(d) <= 0.2 for d in rs.values()), f"reese: its octave with the macro re without: {rs}"
    # a line that dwells at F1 and under gives way 3 dB further there, and its octave stays where it is
    for patch in ("reese", "sub"):
        on, low = nt[(patch, "on")], nt[(patch, "low")]
        d0 = {m: low[m][0] - on[m][0] for m in on}
        d1 = {m: low[m][1] - on[m][1] for m in on}
        assert all(abs(d0[m] - want) <= 0.3 for m, want in ((29, -3.0), (30, -3.0), (31, -2.0), (33, 0.0))) and \
            all(abs(d) <= 0.3 for d in d1.values()), \
            f"{patch}: low weight 1 re 0, fundamental {d0}, octave {d1} (dB)"
    # ... which a track has from the share of its line's note time at F1 and under: none up to the first share of
    # _LOW_SHARE (a line passing through there under higher roots), all of it from the second; every tile of the
    # track that reaches under A1 carries the octave macro and the same weight, so a pitch weighs the same in each
    from junglekit.audio import parts
    a, b = parts._LOW_SHARE
    trs = got["tracks"]
    thin = [(round(s, 2), w) for s, w, _m in trs if s <= a and w != 0.0]
    deep = [(round(s, 2), w) for s, w, _m in trs if s >= b and w != 1.0]
    mid = [(round(s, 2), w) for s, w, _m in trs if a < s < b and abs(w - (s - a) / (b - a)) > 0.011]
    assert not thin and not deep and not mid, f"low weight against the share at F1 and under: {thin + deep + mid}"
    uneven = [(round(s, 2), w, sorted(set(ms))) for s, w, ms in trs
              if any(o != 1.0 or lw != w for _p, o, lw in ms)]
    assert not uneven, f"tracks whose tiles under A1 differ from the track's octave and weight: {uneven[:3]}"
    n_low = sum(1 for _s, w, _m in trs if w > 0.0)
    assert 10 <= n_low <= len(trs) - 10, f"{n_low} of {len(trs)} tracks with a low weight"
    _ok(f"low notes: reese and sub give way under A1 note by note ({rs[30]:+.2f} dB on the reese's octave at F#1), "
        f"3 dB further at low weight 1; {n_low} of {len(trs)} tracks dwell at F1 and under (weight "
        f"{min(w for _s, w, _m in trs if w > 0):.2f}..1), every tile under A1 with its track's weight")


def test_lines_and_progressions_across_tracks() -> None:
    from junglekit.audio import harmony as H
    from junglekit.audio import tracks
    from junglekit.audio.core import rng_for
    # tracks designed one after another, as the composer does: the next track takes up the main bass line of the
    # one before only where no other line fits, never all three of its lines, and never its progression
    main, every, prog, pairs = [], [], [], 0
    for key in STYLE_ORDER:
        for v in range(3):
            style, mood = get_style(key, v)
            hist, prev = {}, None
            for i in range(100):
                tr = tracks.design(i, SEED + 7, style, mood, prev, hist)
                if prev is not None:
                    pairs += 1
                    lines = [(p or {}).get("id") for p in (tr.bass_light, tr.bass_main, tr.bass_alt)]
                    before = [(p or {}).get("id") for p in (prev.bass_light, prev.bass_main, prev.bass_alt)]
                    free = set(H.bass_candidates(3, tr.hmood) or H.bass_candidates(3, None)) - set(before)
                    if lines[1] is not None and lines[1] == before[1] and free:
                        main.append((key, v, i, lines[1]))
                    if lines == before:
                        every.append((key, v, i, lines))
                    if tr.prog["id"] == prev.prog["id"]:
                        prog.append((key, v, i, tr.prog["id"]))
                prev = tr
    assert not main, f"{len(main)} of {pairs} tracks take up the main bass line of the track before: {main[:4]}"
    assert not every, f"tracks that play all three bass lines of the track before: {every[:4]}"
    assert not prog, f"tracks on the progression of the track before: {prog[:4]}"
    # where a mood's mode has used up its progressions (Heroic's lydian has one, its mixolydian two), the ones used
    # longest ago come back, never the one just played; and while another mode has one the last four tracks left
    # unused, none of theirs comes back at all (Nocturnal's ionian has one: it came back two tracks on)
    lyd = [p for _w, p in H.progression_candidates("heroic-game", "lydian", "ps1_y2k")]
    mix = [p for _w, p in H.progression_candidates("heroic-game", "mixolydian", "ps1_y2k")]
    assert 1 <= len(lyd) and 1 <= len(mix) and len(lyd) + len(mix) <= 4, f"heroic lydian / mixolydian: {lyd} / {mix}"
    ion = [p for _w, p in H.progression_candidates("nocturnal", "ionian", "glr_atmospheric")]
    aeo = [p for _w, p in H.progression_candidates("nocturnal", "aeolian", "glr_atmospheric")]
    assert len(ion) == 1 and len(aeo) >= 4, f"nocturnal ionian / aeolian: {ion} / {aeo}"
    last, near, draws = [], [], 0
    for hmood, flavour, used in (("heroic-game", "ps1_y2k", [*mix, *lyd]), ("heroic-game", "ps1_y2k", [*lyd, *mix]),
                                 ("nocturnal", "glr_atmospheric", [*ion, aeo[0]])):
        for key in ("atmospheric", "liquid", "phonk"):
            style, _mood = get_style(key, 1)
            for s in range(300):
                draws += 1
                _t, _m, p, _d = tracks._pick_key(rng_for("progressions", s), style, hmood, flavour, None,
                                                  {"progs": list(used)})
                if p["id"] == used[-1]:
                    last.append((used, key, s))
                elif p["id"] in used:
                    near.append((used, key, s, p["id"]))
    assert not last, f"{len(last)} of {draws} draws return the progression just played: {last[:3]}"
    assert not near, f"{len(near)} of {draws} draws return one of the last few tracks' progressions while another " \
        f"mode has one left: {near[:3]}"
    _ok(f"across tracks: in {pairs} hand-overs no track takes up the main bass line of the one before where another "
        f"fits, none all three lines, none its progression; {draws} draws after a used-up mode never return the "
        f"progression just played, nor one of the last four tracks' while another mode has one left")


def _job_pads_beside_breaks() -> dict:
    """The sections with a pad and drums but no bass line in 6 tracks of every style and mood (seed 102), the first
    bar of each chord written three ways: beside the break with its top open, beside it at half and high-passed at
    300 Hz (a layer coming in), and with the break low-passed at 1 kHz -> per way, per bar: ((the pad chord's
    width, its send), the pad air's width or None, the largest send of the bar's lead or None)."""
    from junglekit.audio import parts, tracks
    ways = {"open": (1.0, 18000.0, 100.0), "half": (0.5, 18000.0, 300.0), "far": (1.0, 1000.0, 100.0)}
    out = {way: [] for way in ways}
    for key in STYLE_ORDER:
        for v in range(3):
            style, mood = get_style(key, v)
            hist, tr = {}, None
            for i in range(6):
                tr = tracks.design(i, 102, style, mood, tr, hist)
                for sec in tr.secs:
                    if sec.on["bass"] > 0.0 or sec.on["pad"] <= 0.0 or sec.on["breaks"] <= 0.0:
                        continue
                    harm = tr.harm(sec.role, None)
                    for sb in range(sec.bars):
                        if harm.at(sb)[1] != 0:
                            continue
                        for way, (on, lp, hp) in ways.items():
                            s = dataclasses.replace(sec, on=dict(sec.on, breaks=on),
                                                    auto=dict(sec.auto, break_lp=lp, break_hp=hp))
                            ctx = parts.Ctx(tr, 0, s.start + sb, s, sb, tr.bpm, mood.key, None, wait=False)
                            parts.write_pads(ctx)
                            parts.write_keys(ctx)
                            pad = [ev for ev in ctx.ev if ev.stem == "pad"]
                            lead = [ev.space for ev in ctx.ev if ev.stem == "lead"]
                            out[way].append(((pad[0].src.kwargs()["macro"].get("width"), pad[0].space) if pad else None,
                                             pad[1].src.kwargs()["macro"].get("width") if len(pad) > 1 else None,
                                             max(lead) if lead else None))
    return out


def test_pads_beside_breaks() -> None:
    got = _farm([("pads beside breaks", _job_pads_beside_breaks, ())], 1, 120.0)[0]
    rows = [r for r in zip(got["open"], got["half"], got["far"]) if all(x[0] is not None for x in r)]
    # with drums and no bass line the pad's width and its hall are most of what sits at the sides: the image of such
    # bars came out wider than drums without a sub are, so beside the drums the pad and its air come in further and
    # the pad and the lead are sent to their rooms more lightly, under a break at half and high-passed as under the
    # whole one (both are heard as drums).  A break filtered far down is a thump in the distance: the pad stays in
    # front as in a beatless section
    assert len(rows) >= 20, f"only {len(rows)} chords with drums and without a bass line"
    wide = [(o[0][0], h[0][0], f[0][0]) for o, h, f in rows if not max(o[0][0], h[0][0]) < f[0][0] - 0.05]
    assert not wide, f"pad width beside the open / the half break / a far one: {wide[:4]} of {len(rows)}"
    wet = [(o[0][1], h[0][1], f[0][1]) for o, h, f in rows if not max(o[0][1], h[0][1]) <= 0.65 * f[0][1]]
    assert not wet, f"pad send beside the open / the half break / a far one: {wet[:4]} of {len(rows)}"
    airs = [(o[1], h[1], f[1]) for o, h, f in rows if None not in (o[1], h[1], f[1])]
    assert all(max(a, b) < c for a, b, c in airs), f"pad air width: {[x for x in airs if not max(x[:2]) < x[2]][:4]}"
    leads = [(o[2], h[2], f[2]) for o, h, f in rows if None not in (o[2], h[2], f[2])]
    assert len(leads) >= 5 and all(max(a, b) <= 0.6 * c for a, b, c in leads), \
        f"lead send beside the open / the half break / a far one: {[x for x in leads if max(x[:2]) > 0.6 * x[2]][:4]}"
    _ok(f"pads beside breaks: {len(rows)} chords without a bass line, beside the drums width "
        f"{max(max(o[0][0], h[0][0]) for o, h, _f in rows):.2f} at most against "
        f"{min(f[0][0] for _o, _h, f in rows):.2f} by a far-off break, send "
        f"{max(max(o[0][1], h[0][1]) / f[0][1] for o, h, f in rows):.2f} of that one's at most, {len(airs)} pad airs "
        f"narrower, the lead's send in {len(leads)} bars {max(max(a, b) / c for a, b, c in leads):.2f} of it at most")


def test_ride_and_maracas() -> None:
    from junglekit.audio import tr808, tr909
    x = np.asarray(tr909.hit("rd", vel=1.0), dtype=np.float64)
    h = int(0.001 * SR)
    ms = [_db(_rms(x[i * h:(i + 1) * h])) for i in range(40)]
    # the stick: the ride's loudest millisecond is one of its first two, clear of the wash that follows
    assert max(ms[:2]) >= max(ms[3:]) + 1.5, \
        f"909 ride: first 2 ms {max(ms[:2]):.1f} dB, the loudest later millisecond {max(ms[3:]):.1f} dB"
    tops = []
    for seed in range(4):
        y = np.asarray(tr808.hit("ma", vel=1.0, seed=seed), dtype=np.float64)
        p = np.abs(np.fft.rfft(y)) ** 2
        f = np.fft.rfftfreq(len(y), 1.0 / SR)
        top, band = p[f >= 20000.0].sum(), p[(f >= 16000.0) & (f < 20000.0)].sum()
        tops.append((100.0 * top / p.sum(), 100.0 * band / p.sum()))
    # white noise over the high-pass reached the top: an eighth of the maracas lay over 20 kHz. Cut there, not lower
    assert max(t[0] for t in tops) <= 5.0, f"808 maracas: {max(t[0] for t in tops):.1f} % of the energy over 20 kHz"
    assert min(t[1] for t in tops) >= 10.0, f"808 maracas: only {min(t[1] for t in tops):.1f} % at 16-20 kHz"
    _ok(f"909 ride: first 2 ms {max(ms[:2]) - max(ms[3:]):+.1f} dB over any later millisecond; 808 maracas: "
        f"{max(t[0] for t in tops):.1f} % over 20 kHz at most, {min(t[1] for t in tops):.1f} % at 16-20 kHz at least")


# ----------------------------------------------------------------------------- the live engine in trouble

def _job_underruns() -> dict:
    """A live engine without a player, read faster than it renders and then held up: the feed runs
    dry, which is counted and logged; when it lasts the engine says that there is no sound, and it
    takes that back when the sound returns."""
    said: list[str] = []
    engine_mod._log = said.append               # what would go to audio.log
    engine_mod.DRY_SECS = 0.3
    engine = JungleEngine(genre="jungle", variant=1, seed=SEED, start="drop", master=1.0, workers=2)
    hold = threading.Event()
    render_next = engine.render_next
    bars: list = []

    def held():
        while bars and hold.is_set():           # the first bar passes, every other one waits for the test
            time.sleep(0.005)
        bars.append(render_next())
        return bars[-1]

    def first_sound(seconds: float) -> bytes:
        """Read blocks at leisure until one has sound in it."""
        end = time.monotonic() + seconds
        while True:
            pcm, t = engine.live_block()
            assert len(pcm) == BLOCK * 4
            if t is not None:
                return pcm
            assert not any(pcm), "a block without telemetry is not silent"
            assert time.monotonic() < end, f"no sound for {seconds:g} s"
            time.sleep(0.005)

    engine.render_next = held
    hold.set()
    try:
        engine.start_thread()
        first_sound(90.0)
        assert engine.underruns == 0 and engine.error is None, "silence before the first bar counts as an underrun"

        blocks = 1                              # read the one bar there is as fast as possible
        while True:
            pcm, t = engine.live_block()
            if t is None:
                break
            last = pcm
            blocks += 1
            assert blocks < 4000, "the engine renders although it is held up"
        assert engine.underruns == 1 and not any(pcm) and engine.error is None
        assert np.abs(np.frombuffer(last, dtype="<i2")[-2:]).max() <= 1, "the sound stops without a fade"
        _until(lambda: engine.error is not None, 5.0, "a dry feed is not reported", engine.live_block)
        report = engine.error
        assert engine.underruns == 1, "one gap is counted more than once"

        hold.clear()
        back = first_sound(30.0)
        assert engine.error is None, f"the sound is back and the engine still says: {engine.error}"
        assert np.abs(np.frombuffer(back, dtype="<i2")[:2]).max() <= 1, "the sound comes back without a fade"
        for _ in range(40):                     # ... and stays, read at the pace of a player
            engine.live_block()
            time.sleep(BLOCK / SR)
        underruns = engine.underruns
    finally:
        hold.clear()
        engine.close()
    return {"underruns": underruns, "report": report, "blocks": blocks, "said": said}


def _job_bad_samples() -> dict:
    """Samples that are not numbers, first in a rendered bar and then in the master chain: every
    block that leaves the engine is finite, and the music plays on."""
    said: list[str] = []
    engine_mod._log = said.append
    engine = _engine("jungle", 1)
    render = engine.renderer.render
    bass, pad = STEMS.index("bass"), STEMS.index("pad")

    def spoiled(plan):
        pack = render(plan)
        if plan.bar == 1:
            pack.stems[bass, 0, 100:200] = np.nan
            pack.stems[pad, 1, 300] = -np.inf
        return pack

    engine.renderer.render = spoiled
    heard: list = []
    try:
        audio = [_play(engine, heard, lambda t: t.bar_index >= 5)]      # _play checks every block
        assert len(said) == 2 and "bass" in said[0] and "pad" in said[1], said
        assert max(t.bass_env for t in heard if t.bar_index >= 2) > 0.05, "the bass does not come back"

        engine.desk.ride_db = float("nan")      # the master chain loses its footing
        out, _ = engine.render_block()
        assert not out.any() and engine.bad_blocks == 1 and len(said) == 3, (engine.bad_blocks, said)
        count = len(heard)
        audio.append(_play(engine, heard, lambda t: len(heard) >= count + 3 * SR // BLOCK))
        assert engine.bad_blocks == 1 and len(said) == 3, said
    finally:
        engine.close()
    quietest = min(_rms(x[:, i:i + SR]) for x in audio for i in range(0, x.shape[1] - SR, SR // 2))
    assert _db(quietest) > -40.0, f"the music stops: one second at {_db(quietest):.1f} dBFS"
    return {"bars": heard[-1].bar_index + 1, "said": said}


def test_engine_faults() -> None:
    # the desk by itself: a block with bad samples in it comes out as numbers, and so do the blocks after it
    desk = Desk()
    rng = np.random.default_rng(SEED)
    good = (0.05 * rng.standard_normal((NSTEMS, 2, BLOCK))).astype(np.float32)
    bad = good.copy()
    bad[2, 0, 10], bad[4, 1, 20], bad[5, :, 30:40] = np.nan, np.inf, -np.inf
    for stems in (good, bad, good, good):
        mix, out = desk.process(stems)
        assert np.isfinite(mix).all() and np.isfinite(out).all(), "the desk passes samples that are not numbers"
    assert _db(_rms(out)) > -40.0, "the desk is silent after a block with bad samples"
    desk.set_volume("pad", 0.3)
    desk.ride_db = float("nan")
    assert not np.isfinite(desk.process(good)[0]).all()
    desk.reset()
    mix, out = desk.process(good)
    assert np.isfinite(mix).all() and _db(_rms(out)) > -40.0, "a desk that was reset does not play"
    assert desk.target[STEMS.index("pad")] < desk.target[STEMS.index("bass")], "reset() moved the faders"

    if not HAVE_FORK:
        print("  [skip] live engine faults: this platform cannot fork", flush=True)
        return
    dry, spoiled = _farm([("underruns", _job_underruns, ()), ("bad samples", _job_bad_samples, ())], 2, 240.0)
    said = dry["said"]
    assert sum("underrun #" in line for line in said) == dry["underruns"] >= 1, said
    assert "keep up" in dry["report"] and any("no sound" in line for line in said), (dry["report"], said)
    assert any("sound is back" in line for line in said), said
    _ok(f"underruns: a feed that runs dry after {dry['blocks']} blocks is counted once and logged, the last block "
        f"fades out, the engine reports {dry['report']!r} and takes it back when the sound returns")
    _ok(f"bad samples: NaN and infinity in two stems of a bar and in the master chain, {spoiled['bars']} bars "
        f"without a bad or a silent second, the desk starts afresh once")


class _LateBreaks(_StubBank):
    """Stands in for the bank of the live engine while its one worker has not built the breaks yet: until
    ``late`` is cleared a break is neither ready nor waited for."""
    n_workers = 1

    def __init__(self, sheets: dict):
        super().__init__(sheets)
        self.late = True

    def get(self, s: Spec, wait: bool = True):
        if self.late and s.fn == "breakbeat:render":
            return None
        return super().get(s, wait)

    def have(self, s: Spec) -> bool:
        return not (self.late and s.fn == "breakbeat:render")


def _stand_in_sheet() -> dict:
    lab = ["K", "-", "H", "-", "S", "-", "H", "-"] * 8
    return {"label": lab, "kick": [float(c == "K") for c in lab], "snare": [float(c == "S") for c in lab],
            "hat": [float(c == "H") for c in lab], "starts": [100 * i for i in range(65)], "bpm": 166.0}


def _lookahead_engine(bank, start) -> JungleEngine:
    """An engine without workers whose composer plans live with a stand-in bank, and whose renderer hands
    back a silent bar at once: what the engine asks for, counts and logs, in milliseconds a bar."""
    engine = JungleEngine(genre="jungle", variant=1, seed=SEED, workers=0)
    engine.composer = Composer(seed=SEED, genre="jungle", variant=1, start=start, bank=bank)
    engine.composer.live = True
    engine.renderer.render = lambda plan: engine_mod.Pack(plan.bar, plan.bpm, BLOCK,
                                                          np.zeros((NSTEMS, 2, BLOCK), dtype=np.float32), plan.marks)
    return engine


def _job_opening() -> dict:
    """The first requests of a set that opens without drums: the bed it opens on and the first track's break
    before anything else, or with a single worker right after the first bar's own sounds."""
    orders = {}
    for workers in (6, 1):
        engine = _lookahead_engine(_LateBreaks({"any": _stand_in_sheet()}), None)
        engine.bank.n_workers = workers
        comp = engine.composer
        comp.upcoming()
        first = [sp.key for sp in comp.upcoming(bars=1)]                # the first bar's own sounds
        beds = [sp.key for sp in comp.upcoming(bars=2) if sp.fn == "atmos:bed"]
        brk = composer_mod.P.break_spec(comp.places[0].tr.brk).key
        asked: list = []
        two: list = []
        engine.bank.request = lambda specs, front=False, soon=False: asked.append(([sp.key for sp in specs], soon))
        next_two = engine._next_two

        def recorded(next_two=next_two, two=two):
            specs = next_two()
            two.append([sp.key for sp in specs])
            return specs

        engine._next_two = recorded
        try:
            engine.render_next()
            engine.render_next()
        finally:
            engine.close()
        assert beds and brk not in two[0], "the set does not open on a bed without drums"
        want = beds + [brk] + two[0] if workers > 1 else beds + first + [brk] + two[0]
        assert asked[0] == (want, True), \
            f"with {workers} workers the first bar does not ask for the bed it opens on and the first break first"
        assert asked[2] == (two[1], True), "the second bar asks for the opening again"
        orders[workers] = len(want) - len(two[0])
    return orders


def _job_unready() -> dict:
    """A set that starts on a drop while its breaks are not built: every bar is planned without them, which is
    counted bar by bar and logged once; once more when they have arrived and are late again; and not at all
    for a break that failed to build."""
    said: list[str] = []
    engine_mod._log = said.append               # what would go to audio.log
    bank = _LateBreaks({"any": _stand_in_sheet()})
    engine = _lookahead_engine(bank, "drop")
    comp = engine.composer
    missed: list = []

    def lines() -> list[str]:
        return [line for line in said if "not ready when planned" in line]

    try:
        for _ in range(6):
            engine.render_next()
            missed.append(list(comp.missed))
        keys = {sp.key for bar in missed for sp in bar}
        assert all(missed) and {sp.fn for bar in missed for sp in bar} == {"breakbeat:render"}, missed
        assert engine.not_ready == sum(map(len, missed)) > len(keys), \
            f"{engine.not_ready} sounds counted for bars planned without {[len(bar) for bar in missed]}"
        seen, fresh = set(), []
        for bar, specs in enumerate(missed):
            new = [sp for sp in specs if sp.key not in seen]
            seen.update(sp.key for sp in specs)
            if new:
                fresh.append(f"bar {bar}: {len(new)} sound{'s' if len(new) > 1 else ''} not ready when planned "
                             f"(breakbeat:render{f' x{len(new)}' if len(new) > 1 else ''})")
        first = lines()
        assert first == fresh, f"logged {first}, not each missing break once: {fresh}"

        bank.late = False                       # the breaks arrive
        for sp in {sp.key: sp for bar in missed for sp in bar}.values():
            engine.bank.put(sp, np.zeros(4, dtype=np.float32))
        count = engine.not_ready
        engine.render_next()
        assert not comp.missed and engine.not_ready == count and lines() == first

        bank.late = True                        # ... and are late again (thrown out of memory, say)
        engine.bank.mem.clear()
        engine.render_next()
        again = lines()[len(first):]
        assert len(again) == 1 and engine.not_ready == count + len(comp.missed), again

        for sp in comp.missed:                  # a break that failed to build is the bank's to report
            engine.bank.failed[sp.key] = "no such break"
        count = engine.not_ready
        engine.render_next()
        assert comp.missed and engine.not_ready == count and len(lines()) == len(first) + 1
    finally:
        engine.close()
    return {"bars": len(missed), "counted": sum(map(len, missed)), "said": first + again}


def _job_next_two() -> dict:
    """The sounds of the next two bars come from the composer's upcoming(bars=2), the same as its look-ahead
    table holds; a composer that cannot name them has its table read, which is logged once."""
    said: list[str] = []
    engine_mod._log = said.append
    engine = _lookahead_engine(_LateBreaks({"any": _stand_in_sheet()}), "drop")
    comp = engine.composer
    try:
        for _ in range(3):
            engine.render_next()
        comp.upcoming()
        table: list = []                        # what the engine read from the composer's table before
        for g in (comp.bar, comp.bar + 1):
            for sp in comp._ahead[g][1]:
                if isinstance(sp, Spec) and sp.key not in {x.key for x in table}:
                    table.append(sp)
        upcoming, calls = comp.upcoming, []
        comp.upcoming = lambda bars=None: calls.append(bars) or upcoming(bars)
        got = engine._next_two()
        assert table and calls == [2], f"the engine asked the composer for {calls}, not upcoming(bars=2)"
        assert [sp.key for sp in got] == [sp.key for sp in table], "upcoming(bars=2) names other sounds"

        comp.upcoming = lambda: upcoming()
        for _ in range(3):
            got = engine._next_two()
            assert list(dict.fromkeys(sp.key for sp in got)) == [sp.key for sp in table], \
                "without upcoming(bars=2) the engine does not read the look-ahead table"
        assert sum("look-ahead" in line for line in said) == 1, said
    finally:
        engine.close()
    return {"specs": len(table)}


def test_engine_lookahead() -> None:
    if not HAVE_FORK:
        print("  [skip] engine look-ahead: this platform cannot fork", flush=True)
        return
    orders, unready, two = _farm([("opening", _job_opening, ()), ("not ready when planned", _job_unready, ()),
                                  ("next two bars", _job_next_two, ())], 3, 120.0)
    _ok(f"engine look-ahead: a set asks first for the bed it opens on and its first break, with one worker after "
        f"the {orders[1] - orders[6]} sounds of the first bar; {unready['counted']} sounds counted over "
        f"{unready['bars']} bars planned without their breaks and logged once ({unready['said'][0]!r}), again when "
        f"late again, not when failed; the next two bars ({two['specs']} sounds) come from upcoming(bars=2), from "
        f"the composer's table with one line in the log when it cannot name them")


def test_lead_margin() -> None:
    """How much audio the render thread keeps queued before it renders the next bar. Until KNOWN_BARS bars have
    told how long a bar takes, and for every bar of a hand-over between two tracks (which the composer plans bars
    ahead), it is at least what a bar of FULL_BAR asks for, however cheap the bars before were; elsewhere it follows
    the bars rendered lately."""
    known, full = getattr(engine_mod, "KNOWN_BARS", 16), getattr(engine_mod, "FULL_BAR", 0.25)
    floor = 2.5 * full + 0.2
    comp = Composer(seed=SEED, genre="liquid", variant=2)
    comp._housekeeping(0)                       # schedules the set's first hand-over; nothing is built
    t = comp.places[-1].tin
    engine = JungleEngine.__new__(JungleEngine)     # the lead's rule alone: no workers, no thread
    engine.composer, engine._marks = comp, None

    def lead(times: list, bar: int) -> float:
        engine.render_times = list(times[-known:])
        comp.bar = bar
        return engine._target_lead() / SR

    cheap = [0.03, 0.05, 0.04, 0.06, 0.05, 0.04, 0.07, 0.05] * 2
    wrong = [f"{n} bar{'s' if n > 1 else ''} rendered at {min(cheap[:n]) * 1e3:.0f}-{max(cheap[:n]) * 1e3:.0f} ms "
             f"leave a lead of {lead(cheap[:n], n):.3f} s"
             for n in (1, 3, known - 1) if lead(cheap[:n], n) < floor - 1e-6]
    usual = lead(cheap, t.g0 - 4)
    if abs(usual - 0.45) > 1e-6:
        wrong.append(f"{known} bars rendered at most at {max(cheap) * 1e3:.0f} ms leave a lead of {usual:.3f} s, "
                     f"not the 0.45 s floor")
    wrong += [f"bar {g} of the hand-over over bars {t.g0}-{t.g0 + t.bars - 1} has a lead of {lead(cheap, g):.3f} s"
              for g in range(t.g0, t.g0 + t.bars) if lead(cheap, g) < floor - 1e-6]
    after = lead(cheap, t.g0 + t.bars)
    if abs(after - 0.45) > 1e-6:
        wrong.append(f"the bar after the hand-over has a lead of {after:.3f} s, not 0.45 s again")
    slow = lead([*cheap[:-1], 0.4], t.g0)
    if abs(slow - min(1.6, 2.5 * 0.4 + 0.2)) > 1e-6:
        wrong.append(f"a bar of 400 ms in a hand-over leaves a lead of {slow:.3f} s, not what it asks for itself")
    assert not wrong, (f"the lead should be at least {floor:.3f} s (what a bar of {full:g} s asks for): "
                       + "; ".join(wrong))
    _ok(f"lead margin: {floor:.3f} s queued until {known} bars are known and over all {t.bars} bars of a hand-over "
        f"planned for bars {t.g0}-{t.g0 + t.bars - 1}, however cheap the bars before; 0.45 s after cheap bars "
        f"elsewhere")


def test_heap_hand_back() -> None:
    """While its render thread waits for the next bar, the live engine hands the free memory of malloc's heap back to
    the system every TRIM_SECS, and not more often; where the C library has no malloc_trim, or it fails, nothing is
    called again."""
    every = getattr(engine_mod, "TRIM_SECS", 30.0)
    engine = JungleEngine.__new__(JungleEngine)     # the rule alone: no workers, no thread
    calls: list[float] = []
    now = 1000.0
    engine._trim, engine._trim_at = (lambda pad: calls.append(now) or 1), now + every
    for _ in range(int(5.5 * every / 0.02)):        # the render thread looks every 20 ms while it waits
        engine._hand_back(now)
        now += 0.02
    engine._trim, engine._trim_at = (lambda pad: 1 // 0), 0.0
    engine._hand_back(now)
    broken = engine._trim
    steps = [round(b - a, 2) for a, b in zip(calls, calls[1:])]
    assert len(calls) == 5 and all(abs(s - every) < 0.03 for s in steps), (
        f"over {5.5 * every:g} s of waiting the heap should be handed back 5 times, every {every:g} s: "
        f"{len(calls)} times, {steps} s apart")
    assert broken is None, "a malloc_trim that fails should not be called again"
    _ok(f"heap hand-back: every {every:g} s while the render thread waits ({len(calls)} times in {5 * every:g} s), "
        f"never again after a failure")


# ----------------------------------------------------------------------------- levels

def _steady(seconds: float, seed: int) -> np.ndarray:
    """Blocks of stems with a steady noise in the drums and the bass."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR / BLOCK)
    blocks = np.zeros((n, NSTEMS, 2, BLOCK), dtype=np.float32)
    blocks[:, STEMS.index("breaks")] = 0.05 * rng.standard_normal((n, 2, BLOCK))
    blocks[:, STEMS.index("bass")] = 0.5 * blocks[:, STEMS.index("breaks"), ::-1]
    return blocks


def _heard(desk: Desk, blocks, **marks) -> float:
    """Play blocks through a desk; the loudness of the last two seconds, LUFS."""
    power = [desk.loud.power(desk.process(stems, **marks)[0]) for stems in blocks]
    return desk.loud.lufs(float(np.mean(power[-int(2.0 * SR / BLOCK):])))


def _ridden(desk: Desk, blocks, **marks) -> tuple[float, np.ndarray]:
    """Play blocks through a desk: the loudness of the last two seconds (LUFS), and the ride and the make-up
    after every block (dB)."""
    power, seen = [], []
    for stems in blocks:
        power.append(desk.loud.power(desk.process(stems, **marks)[0]))
        seen.append((desk.ride_db, desk._lift))
    return desk.loud.lufs(float(np.mean(power[-int(2.0 * SR / BLOCK):]))), np.array(seen)


def _job_marks() -> dict:
    """What the desk is told about every block of a set from its first drop, next to the bar's marks."""
    # Set 53, not the suite's own: its first track goes into one of its fullest sections on its first drop whether
    # it plays its written arrangement or a form of its own. (The first track of set 42 walks a form that opens on
    # a lighter groove, where the ride does not listen; three cruise tracks in four open on a full section.)
    engine = JungleEngine(genre="jungle", variant=1, seed=53, start="drop", master=1.0, workers=default_workers())
    told, packs = [], []
    process, block = engine.desk.process, engine._block

    def listen(stems, **marks):
        told.append(marks)
        return process(stems, **marks)

    def watch(r):
        packs.append(r[2])
        return block(r)

    engine.desk.process, engine._block = listen, watch
    try:
        _play(engine, [], lambda t: t.bar_index >= 6)
    finally:
        engine.close()
    assert len(told) == len(packs) > 0
    for marks, pack in zip(told, packs):
        m = pack.marks
        assert marks == {"full": m.full, "lift": m.lift, "under": m.under, "fresh": m.fresh}, \
            (m.section, marks, m.full, m.lift, m.under, m.fresh)
    return {"blocks": len(told), "full": sum(marks["full"] for marks in told), "ride": float(engine.desk.ride_db)}


def test_levels() -> None:
    target, span = Desk.TARGET_LUFS, Desk.RIDE_SPAN_DB
    blocks = _steady(30.0, SEED)
    taste = int(8.0 * SR / BLOCK)
    natural = _heard(Desk(), blocks[:taste])

    def at(lufs: float) -> tuple[np.ndarray, float]:
        """The programme at about ``lufs``, and where it plays with the ride at rest."""
        louder = blocks * np.float32(10.0 ** ((lufs - natural) / 20.0))
        return louder, _heard(Desk(), louder[:taste])

    second = SR / BLOCK                     # blocks

    def speed(level: np.ndarray) -> np.ndarray:
        """How fast a level moved in each block, dB/s (it stood at 0 dB before the first)."""
        return np.abs(np.diff(level, prepend=0.0)) * second

    # the ride listens in the fullest sections only, moves toward the target and stays inside its span. It is a
    # slow hand: never faster than 0.3 dB/s, at most 0.1 dB/s for each dB the programme is off, and it hears a
    # few seconds of a full section before it moves by much
    rides = []
    for offset in (-2.0, 2.0, -9.0, 9.0):
        programme, read = at(target + offset)
        desk = Desk()
        _heard(desk, programme)
        assert desk.ride_db == 0.0, f"the ride moved by {desk.ride_db:+.2f} dB outside the fullest sections"
        got, seen = _ridden(desk, programme, full=True)
        assert abs(desk.ride_db) <= span + 1e-9 and (desk.ride_db > 0.0) == (read < target), (read, desk.ride_db)
        if abs(target - read) < span - 0.5:
            assert abs(got - target) < 0.5, f"a programme at {read:.1f} LUFS plays at {got:.1f} after 30 s"
        else:
            assert abs(abs(desk.ride_db) - span) < 1e-9, f"{read:.1f} LUFS: the ride stands at {desk.ride_db:+.2f} dB"
        fastest, off = speed(seen[:, 0]).max(), abs(target - read)
        assert fastest <= 0.3 + 1e-6, f"a programme {off:.1f} dB off: the ride moves at {fastest:.2f} dB/s"
        assert fastest <= 0.1 * off, f"a programme {off:.1f} dB off: the ride moves at {fastest:.2f} dB/s"
        if abs(offset) == 2.0:
            early = seen[int(2.0 * second), 0]
            assert abs(early) < 0.15, f"a programme {off:.1f} dB off: the ride moves {early:+.2f} dB in two seconds"
        rides.append(desk.ride_db)

    # a lighter section starts with half the make-up its marks allow; the desk then steers it to where
    # the section is meant to sit, between nothing and all of it, and takes it back when the section ends.
    # The make-up comes and goes over a beat (6 dB/s at most); once the section has been heard for a second
    # it moves at most 0.5 dB/s, and slowly when the section is near its place
    lift, under = 2.0, 1.0
    made = []
    for offset, want, most in ((-6.0, lift, 0.5), (6.0, 0.0, 0.5), (-under - 1.2, 1.2, 0.2)):
        programme, read = at(target + offset)
        desk = Desk()
        seen = _ridden(desk, programme, lift=lift, under=under)[1][:, 1]
        assert min(seen) >= 0.0 and max(seen) <= lift + 1e-9, (min(seen), max(seen))
        assert abs(max(seen[: int(0.5 * SR / BLOCK)]) - 0.5 * lift) < 1e-6, "a section does not start at half its make-up"
        moves = speed(seen)
        assert moves.max() <= 6.0 + 1e-6, f"the make-up moves at {moves.max():.1f} dB/s"
        heard = moves[int(1.0 * second):].max()
        assert heard <= most + 1e-6, f"a section at {read:.1f} LUFS heard for a second: the make-up moves at {heard:.2f} dB/s"
        assert abs(desk._lift - want) < 0.3, f"a section at {read:.1f} LUFS, meant at {target - under:.1f}: {desk._lift:.2f} dB"
        assert desk.ride_db == 0.0, "a lighter section moved the ride"
        made.append(desk._lift)
        for stems in programme[: int(1.0 * SR / BLOCK)]:
            desk.process(stems)
        assert desk._lift == 0.0, "the make-up outlives its section"
    # it hears a section over a few seconds: one that gets 8 dB louder keeps its make-up for a second and gives
    # it back over the next few
    programme = at(target - 6.0)[0].copy()
    jump = int(12.0 * second)
    programme[jump:] *= np.float32(10.0 ** (8.0 / 20.0))
    seen = _ridden(Desk(), programme, lift=lift, under=under)[1][:, 1]
    fell = seen[jump - 1] - seen[jump + int(1.0 * second)]
    assert fell < 0.2, f"a section 8 dB louder: the make-up falls {fell:.2f} dB in a second"
    assert seen[jump + int(8.0 * second)] < 0.5, "a section 8 dB louder keeps its make-up"

    # the ride and the make-up listen to the mix as it would sound with every fader at unity: a fader pulled a
    # little or all the way, or pushed up, moves what it moves and nothing else, and once every fader has been
    # back at unity for a while the desk masters the mix only once again
    programme, read = at(target - 2.0)
    # the pads play the breaks a block late at half their level, so that a fader other than the drums' and the
    # bass's has something to move
    programme = programme.copy()
    programme[:, STEMS.index("pad")] = 0.5 * np.roll(programme[:, STEMS.index("breaks")], 1, axis=0)
    half = len(programme) // 2

    def play(desk: Desk, moves: dict) -> tuple[np.ndarray, float, np.ndarray]:
        """A full half and a lighter half of the programme, faders moved at the given blocks: the ride and the
        make-up after every block, the loudness of it all and the last block."""
        seen, power = [], []
        for i, stems in enumerate(programme):
            for stem, v in moves.get(i, ()):
                desk.set_volume(stem, v)
            mix, _ = desk.process(stems, **({"full": True} if i < half else {"lift": lift, "under": under}))
            seen.append((desk.ride_db, desk._lift))
            power.append(desk.loud.power(mix))
        return np.array(seen), desk.loud.lufs(float(np.mean(power))), mix

    plain, loud, last = play(Desk(), {})
    back = int(20.0 * second)
    for name, moves, lower in (("the bass at 0.7", {0: [("bass", 0.7)]}, True),
                               ("the breaks at 0.6 for 17 s", {int(3.0 * second): [("breaks", 0.6)],
                                                               back: [("breaks", 0.8)]}, True),
                               ("the breaks at 0.2 and the bass shut", {int(3.0 * second): [("breaks", 0.2),
                                                                                            ("bass", 0.0)]}, True),
                               ("the bass pushed to 0.9", {0: [("bass", 0.9)]}, False),
                               ("the pads at 0.3", {0: [("pad", 0.3)]}, True)):
        desk = Desk()
        seen, heard, end = play(desk, moves)
        off = np.abs(seen - plain).max()
        assert off < 0.01, f"{name}: the ride or the make-up works against the fader ({off:.2f} dB)"
        assert (heard < loud - 0.1) if lower else (heard > loud + 0.1), f"{name}: {heard:.2f} LUFS, untouched {loud:.2f}"
        if back in moves:
            # ten seconds back at unity: the copy of the chain is gone and the desk plays what an untouched one plays
            assert desk._unity_chain is None, f"{name}: back at unity, the desk keeps mastering the mix twice"
            assert np.abs(end - last).max() < 1e-6, f"{name}: back at unity, the desk does not play as untouched"
    desk = Desk()
    for junk in (float("nan"), float("inf"), -1.0):
        mix, _ = desk.process(blocks[0], lift=junk, under=junk)
        assert desk._lift == 0.0 and np.isfinite(mix).all(), junk

    marks = _farm([("marks", _job_marks, ())], 1, 240.0)[0]
    assert marks["full"] > 0 and marks["ride"] != 0.0, f"the ride heard nothing of a first drop: {marks}"
    _ok("levels: the ride listens in the fullest sections only (" + " ".join(f"{x:+.1f}" for x in rides) + " dB for "
        "programmes 2 and 9 dB off) and never moves faster than 0.3 dB/s, a lighter section gets "
        + " ".join(f"{x:.1f}" for x in made) + f" dB of {lift:g} by how far it is from its place, at most 0.5 dB/s once "
        f"heard; both follow the mix at unity whatever the faders do; the engine passes the marks of "
        f"{marks['blocks']} blocks on to the desk")


def test_ride_gate_and_fresh() -> None:
    target = Desk.TARGET_LUFS
    second = SR / BLOCK                     # blocks
    blocks = _steady(24.0, SEED)
    natural = _heard(Desk(), blocks[: int(8.0 * second)])

    def at(lufs: float) -> np.ndarray:
        return blocks * np.float32(10.0 ** ((lufs - natural) / 20.0))

    # a groove 3 dB under its place whose hits, two a second, drive the limiter: neither the ride nor the make-up
    # pushes it further into the limiter, which only flattens those hits more; once the hits stop the ride goes on up
    hits = at(target - 3.0)[: int(16.0 * second)].copy()
    for i in range(0, len(hits), int(0.5 * second)):
        hits[i, STEMS.index("breaks"), :, 100:340] += np.float32(1.2)
    rose = {}
    for name, marks in (("ride", {"full": True}), ("make-up", {"lift": 2.0, "under": 1.0})):
        desk = Desk()
        seen, taken = [], []
        for stems in hits:
            desk.process(stems, **marks)
            seen.append(desk.ride_db + desk._goal)
            taken.append(desk.lim.last_gr_db)
        busy = float(np.mean(np.array(taken) > 0.5))
        assert busy > 0.2, f"the hits keep the limiter over 0.5 dB in {busy:.0%} of the blocks"
        rose[name] = max(seen) - seen[0]
        assert rose[name] < 1e-9, f"the {name} rises {rose[name]:.2f} dB while the limiter works"
    desk = Desk()
    for stems in hits:
        desk.process(stems, full=True)
    for stems in at(target - 3.0)[: int(6.0 * second)]:
        desk.process(stems, full=True)
    assert desk.ride_db > 1.0, f"6 s after the hits stop the ride stands at {desk.ride_db:+.2f} dB"
    after = desk.ride_db

    # A new track comes in 2 dB under the reading of the one before it. On the first full bars it plays alone the ride
    # reads it afresh: it holds still for the two seconds it listens, then brings the track to its place within 8 s,
    # never faster than 0.3 dB/s and without going more than a quarter of a dB past it. The same bars not marked
    # fresh leave it more than a dB under after those 8 s: the slow hand of steady play
    got = {}
    for fresh in (True, False):
        desk = Desk()
        for stems in at(target)[: int(10.0 * second)]:
            desk.process(stems, full=True)
        before, seen, power = desk.ride_db, [], []
        for stems in at(target - 2.0)[: int(14.0 * second)]:
            mix, _ = desk.process(stems, full=True, **({"fresh": True} if fresh else {}))
            seen.append(desk.ride_db)
            power.append(desk.loud.power(mix))
        seen = np.array(seen)

        def level(a: float, b: float) -> float:
            return desk.loud.lufs(float(np.mean(power[int(a * second):int(b * second)]))) - target

        got[fresh] = (level(8.0, 10.0), level(10.0, 14.0), np.abs(np.diff(seen, prepend=before)).max() * second,
                      np.abs(seen[: int(1.9 * second)] - before).max())
    (near, later, fastest, still), plain = got[True], got[False]
    assert still < 0.01, f"a new track's ride moves {still:.2f} dB before it has heard two seconds of it"
    assert fastest <= 0.3 + 1e-6, f"a new track's ride moves at {fastest:.2f} dB/s"
    assert abs(near) < 0.3 and abs(later) < 0.25, f"a new track 2 dB under, read afresh: {near:+.2f} dB at 8-10 s, " \
                                                  f"{later:+.2f} dB at 10-14 s"
    assert plain[0] < -1.0, f"the same bars not read afresh: {plain[0]:+.2f} dB at 8-10 s"
    _ok(f"ride gate and fresh reading: neither the ride nor the make-up rises while the limiter works (the ride "
        f"{after:+.1f} dB 6 s after it rests); a new track 2 dB under read afresh plays {near:+.2f} dB from its "
        f"place at 8-10 s and {later:+.2f} dB at 10-14 s (at most {fastest:.2f} dB/s), {plain[0]:+.2f} dB "
        f"when not")


# ----------------------------------------------------------------------------- bus edges and drum pulses

class _Arrays:
    """A bank for plans whose sounds are all arrays: nothing is ever asked of it."""

    def get(self, spec, wait=True):
        raise AssertionError(f"the renderer asked the bank for {spec}")


def _bus_bars(bars: list) -> list[np.ndarray]:
    """The pad stem of every bar of one bus, from (gain, events) per bar."""
    from junglekit.audio.render import Bus
    renderer = Renderer(_Arrays())
    pad = STEMS.index("pad")
    return [renderer.render(BarPlan(i, 160.0, events, buses={(0, "pad"): Bus(gain=gain)})).stems[pad].copy()
            for i, (gain, events) in enumerate(bars)]


def _steepest(x: np.ndarray) -> float:
    return float(np.abs(np.diff(x, axis=-1)).max())


def test_glue_downbeat() -> None:
    from junglekit.audio.fx import Compressor
    # a groove at 170 BPM as the master's glue hears it: a light break (a kick on every beat, a snare on 2 and 4,
    # eighth hats) over a held chord, and one bar in which the kick rests.  The glue lets go in that bar, and the
    # downbeat that comes back brings a crash and the break's big hit with it, as in a set.  With a quick attack the
    # glue took its whole reduction on that hit at once: the mix dipped behind it (by 3.4-4.7 dB, against about 1 dB
    # behind the kicks of the run), a pump on every bar after a rest.  So the downbeat may take about 1 dB more than
    # the run, not a dip of its own
    rng = np.random.default_rng(5)
    beat, n = 60.0 / 170.0, int(32 * 60.0 / 170.0 * SR) + SR
    t = np.arange(n) / SR
    mix = 0.02 * (np.sin(2 * np.pi * 220 * t) + 0.7 * np.sin(2 * np.pi * 330 * t) + 0.5 * np.sin(2 * np.pi * 440 * t))
    tk = np.arange(int(0.4 * SR)) / SR
    kick = 0.4 * np.sin(2 * np.pi * np.cumsum(55.0 + 120.0 * np.exp(-tk / 0.02)) / SR) * np.exp(-tk / 0.12)
    snare = 0.12 * rng.standard_normal(int(0.3 * SR)) * np.exp(-np.arange(int(0.3 * SR)) / SR / 0.09)
    hat = 0.08 * rng.standard_normal(int(0.06 * SR)) * np.exp(-np.arange(int(0.06 * SR)) / SR / 0.02)
    crash = 0.1 * rng.standard_normal(int(1.5 * SR)) * np.exp(-np.arange(int(1.5 * SR)) / SR / 0.4)
    hit = 0.8 * rng.standard_normal(int(0.25 * SR)) * np.exp(-np.arange(int(0.25 * SR)) / SR / 0.01)
    for b in range(32):
        for x, at in ((kick, b if not 16 <= b < 20 else None), (snare, b if b % 2 else None), (hat, b), (hat, b + 0.5),
                      (crash, 20 if b == 20 else None), (hit, 20 if b == 20 else None)):
            if at is not None:
                i = int(at * beat * SR)
                mix[i:i + len(x)] += x[:n - i]
    comp, hop = Compressor(channels=2, **Desk.GLUE), Compressor.HOP
    gr = []
    for i in range(0, n - hop + 1, hop):
        comp.process(np.stack([mix[i:i + hop], mix[i:i + hop]]))
        gr.append(comp.gr)
    gr = np.array(gr)

    def dip(b):
        h = int(b * beat * SR) // hop
        return float(gr[h:h + int(0.3 * SR) // hop].max() - gr[h - 1])

    run = float(np.median([dip(b) for b in range(8, 16)]))
    back = dip(20)
    assert back - run <= 1.1, \
        f"the downbeat after a bar without the kick dips the glue {back - run:.2f} dB more than the kicks of the run " \
        f"({back:.2f} against {run:.2f} dB, attack {Desk.GLUE['attack_ms']:.0f} ms)"
    assert back <= 1.5, \
        f"the downbeat after a bar without the kick pulls the glue down {back:.2f} dB (the run's kicks {run:.2f}, " \
        f"attack {Desk.GLUE['attack_ms']:.0f} ms)"
    _ok(f"glue downbeat: after a bar without the kick the downbeat with its crash and hit takes {back:.2f} dB of glue, "
        f"{back - run:.2f} dB more than the kicks of the run (attack {Desk.GLUE['attack_ms']:.0f} ms)")


def test_bus_edges() -> None:
    t = np.arange(6 * SR) / SR                              # rings on past the bars below
    tone = (0.3 * np.sin(2.0 * np.pi * 110.0 * t + 0.4)).astype(np.float32)
    n = int(0.12 * SR)
    noise = np.random.default_rng(SEED).standard_normal(n)
    hit = (0.5 * noise * np.exp(-np.arange(n) / (0.02 * SR))).astype(np.float32)
    held, edge = Ev("pad", 1.0, tone), int(0.003 * SR)
    smooth = 3.0 * _steepest(tone)                          # the tone's own steepest step, and room for a 3 ms edge
    on = ((1.0, 1.0), [])
    whole = _bus_bars([((1.0, 1.0), [held]), on, on])

    # a bus that opens on a bar line while its sound rings comes in over 3 ms, not in mid-wave
    shut, opened, after = _bus_bars([((0.0, 0.0), [held]), on, on])
    step = float(np.abs(opened[:, 0]).max())
    assert not shut.any() and step < 0.01 and _steepest(opened) < smooth, f"the bus opens with a step of {step:.3f}"
    assert np.array_equal(opened[:, edge:], whole[1][:, edge:]) and np.array_equal(after, whole[2]), "the edge lasts"
    # ... while a hit on that bar line keeps its attack from the first sample
    with_hit = _bus_bars([((0.0, 0.0), [held]), ((1.0, 1.0), [Ev("pad", 0.0, hit)])])[1]
    alone = _bus_bars([((0.0, 0.0), []), ((1.0, 1.0), [Ev("pad", 0.0, hit)])])[1]
    assert np.abs(alone).max() > 0.1 and np.abs(with_hit - opened - alone).max() < 1e-5, "a hit on the line is edged"
    # a choke voice that goes on into the opening bar comes in the same way
    voice = _bus_bars([((0.0, 0.0), [Ev("pad", 2.0, tone, choke=1)]), on])[1]
    assert np.abs(voice[:, 0]).max() < 0.01 and _steepest(voice) < smooth, "a held voice opens with a click"
    # a cut on the one fades out over 3 ms from where the bar before ended
    cut, gone = _bus_bars([((1.0, 1.0), [held]), ((0.0, 0.0), []), ((0.0, 0.0), [])])[1:]
    assert _steepest(np.concatenate([whole[0][:, -1:], cut], axis=1)) < smooth, "the cut is a step"
    assert not cut[:, edge:].any() and not gone.any(), "the cut bus is still heard after 3 ms"
    # bars that go on at the gain the bar before ended at are left alone
    ramp = _bus_bars([((0.5, 0.7), [held]), ((0.7, 0.9), []), ((0.9, 0.9), [])])
    assert _steepest(np.concatenate([ramp[0][:, -1:], ramp[1], ramp[2]], axis=1)) < smooth, "a ramp is edged"
    assert np.abs(ramp[2] - 0.9 * whole[2]).max() < 1e-6, "a ramp is edged"
    _ok(f"bus edges: an opening comes in from {step:.4f} over {edge} samples, a hit on its line is unchanged, "
        f"a held voice and a cut get the same edge, a continuing ramp none")


def test_lead_peaks() -> None:
    from junglekit.audio import parts
    from junglekit.audio.render import Bus
    # the patches are levelled by their loudness, so a stab or a bell over a comp hit 3-4 dB harder at its onsets
    # than a held line: -9 dBFS beside drums at -7.5, onsets that landed on the master's limiter and took the whole
    # mix down with them.  The lead bus holds its peaks under parts._LEAD_PEAK_DB, with no delay, in straight moves,
    # and leaves the body of the notes and every lead under it as they are
    ceiling = getattr(parts, "_LEAD_PEAK_DB", None)
    assert ceiling is not None and -14.0 <= ceiling <= -12.0, f"the lead bus holds its peaks under {ceiling} dBFS"
    rng = np.random.default_rng(SEED)
    t = np.arange(int(0.6 * SR)) / SR
    note = (np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 660 * t + 0.3)) * np.minimum(1.0, t / 0.002) \
        * np.exp(-t / 0.3)
    note /= np.abs(note).max()
    tk = np.arange(int(0.3 * SR)) / SR
    hit = np.sin(2 * np.pi * np.cumsum(60.0 + 140.0 * np.exp(-tk / 0.015)) / SR) * np.exp(-tk / 0.09) \
        + 0.5 * rng.standard_normal(tk.size) * np.exp(-tk / 0.03)
    hit /= np.abs(hit).max()

    def bars(lead_db, peak, drums_db=None, n=8):
        x = (note * 10.0 ** (lead_db / 20.0)).astype(np.float32)
        evs = [Ev("lead", b, np.stack([x, 0.9 * x])) for b in (0.0, 1.5, 2.0, 3.5)]      # the first on the line
        if drums_db is not None:
            h = (hit * 10.0 ** (drums_db / 20.0)).astype(np.float32)
            evs += [Ev("breaks", b, np.stack([h, h])) for b in (0.0, 1.5, 2.0, 3.5)]
        r = Renderer(_Arrays())
        return np.concatenate([r.render(BarPlan(i, 170.0, list(evs), buses={(0, "lead"): Bus(peak=peak)})).stems
                               for i in range(n)], axis=2)

    lead = STEMS.index("lead")
    free, held = bars(-9.0, None)[lead], bars(-9.0, ceiling)[lead]
    top = 20.0 * math.log10(float(np.abs(held).max()))
    assert top <= ceiling + 0.01, f"a lead peaking at {20 * math.log10(np.abs(free).max()):+.1f} dBFS comes out at " \
        f"{top:+.2f} dBFS, over {ceiling:+.1f}"
    on = np.abs(free[0]) > 1e-3
    gain = np.abs(held[0][on]) / np.abs(free[0][on])
    assert np.abs(np.diff(gain)).max() < 0.02, f"the lead's gain moves {np.abs(np.diff(gain)).max():.3f} in a sample"
    body = slice(int(0.15 * SR), int(0.35 * SR))           # 150-350 ms into the first note
    kept = 10.0 * math.log10(float(np.mean(held[:, body] ** 2) / np.mean(free[:, body] ** 2)))
    soft = bars(-16.0, None)[lead]
    assert np.array_equal(bars(-16.0, ceiling)[lead], soft), "a lead under the ceiling is changed"
    # beside drums that sit just under the master's limiter, the hot lead's onsets drove it; held, they do not
    def limiter(stems):
        desk = Desk(master=1.0)
        grs = []
        for i in range(0, stems.shape[2] - BLOCK + 1, BLOCK):
            desk.process(stems[:, :, i:i + BLOCK])
            grs.append(desk.lim.last_gr_db)
        return max(grs)
    alone, hot, kept_down = limiter(bars(-99.0, None, -5.0)), limiter(bars(-8.0, None, -5.0)), \
        limiter(bars(-8.0, ceiling, -5.0))
    assert alone < 0.1 and hot > 0.8 and kept_down < 0.3, \
        f"the master's limiter: drums alone {alone:.2f} dB, with the hot lead {hot:.2f}, with it held {kept_down:.2f}"
    assert abs(kept) <= 0.5, f"the body of the notes moves {kept:+.2f} dB"
    _ok(f"lead peaks: a lead at {20 * math.log10(np.abs(free).max()):+.1f} dBFS is held at {top:+.2f} (gain steps "
        f"{np.abs(np.diff(gain)).max():.4f}, body {kept:+.2f} dB), one under {ceiling:+.0f} passes as it is; beside "
        f"drums the master's limiter takes {hot:.2f} dB with the hot lead, {kept_down:.2f} with it held")


def test_lead_held_notes() -> None:
    from junglekit.audio import parts
    from junglekit.audio.render import Bus
    # a held low note or chord over the lead bus's ceiling crosses it on every period of its waveform: a guard whose
    # gain came back up between those peaks followed the waveform and put a grain on the note (a 55 Hz tone 5 dB over
    # came out with products 30 dB under it).  Held down between peaks that follow within a few tens of ms, the note
    # comes out clean; a plucked note keeps its attack at the ceiling and its body between the attacks
    ceiling = parts._LEAD_PEAK_DB
    lead = STEMS.index("lead")
    over = 10.0 ** ((ceiling + 5.0) / 20.0)

    def bars(evs, peak, n):
        r = Renderer(_Arrays())
        return np.concatenate([r.render(BarPlan(i, 170.0, list(evs.get(i, [])), buses={(0, "lead"): Bus(peak=peak)}))
                               .stems[lead] for i in range(n)], axis=1).astype(np.float64)

    t = np.arange(int(4.0 * SR)) / SR
    tones = {"55 Hz": np.sin(2 * np.pi * 55.0 * t),
             "70 Hz with its octave": np.sin(2 * np.pi * 70.0 * t) + 0.5 * np.sin(2 * np.pi * 140.0 * t - 0.5 * np.pi),
             "a third at 220 Hz": np.sin(2 * np.pi * 220.0 * t) + np.sin(2 * np.pi * 277.2 * t)}
    worst, rows = -200.0, []
    for name, x in tones.items():
        x = (x * over / np.abs(x).max()).astype(np.float32)
        evs = {0: [Ev("lead", 0.0, np.stack([x, x]))]}
        free, held = bars(evs, None, 4), bars(evs, ceiling, 4)
        top = 20.0 * math.log10(float(np.abs(held).max()))
        a, b = int(1.0 * SR), int(2.5 * SR)                # held, across a bar line
        f, h = free[0, a:b], held[0, a:b]
        g = float(np.dot(f, h) / np.dot(f, f))
        prod = 10.0 * math.log10(float(np.sum((h - g * f) ** 2)) / float(np.sum((g * f) ** 2)))
        limit = -40.0 if "third" in name else -60.0
        assert top <= ceiling + 0.01, f"{name} 5 dB over the ceiling comes out at {top:+.2f} dBFS"
        assert prod <= limit, f"{name} held 5 dB over the ceiling: what the guard's gain adds is {prod:+.1f} dB " \
            f"re the note (at most {limit:+.0f})"
        worst = max(worst, prod - limit)
        rows.append(f"{name} {prod:+.0f}")
    # plucks a 16th apart, each 5 dB over, across a bar line: the attack reaches the ceiling, the body comes back
    n16 = 0.25
    k = np.arange(int(0.5 * SR)) / SR
    pl = np.minimum(1.0, k / 0.002) * np.exp(-k / 0.08) * sum(0.6 ** (j - 1) * np.sin(2 * np.pi * 220.0 * j * k)
                                                               for j in range(1, 5))
    pl = (pl * over / np.abs(pl).max()).astype(np.float32)
    evs = {i: [Ev("lead", q * n16, np.stack([pl, pl])) for q in range(16)] for i in range(2)}
    free, held = bars(evs, None, 3), bars(evs, ceiling, 3)
    spb, line = 60.0 / 170.0, Renderer(_Arrays()).bar_len(170.0)
    on = [i * line + int(round(q * n16 * spb * SR)) for i in range(2) for q in range(16)] + [2 * line]
    cuts, tops = [], []
    for q in range(1, 31):
        a = on[q]
        tops.append(20.0 * math.log10(float(np.abs(held[:, a:a + int(0.005 * SR)]).max())))
        s0, s1 = a + int(0.03 * SR), on[q + 1]
        cuts.append(10.0 * math.log10(float(np.sum(held[:, s0:s1] ** 2)) / float(np.sum(free[:, s0:s1] ** 2))))
    body = float(np.median(cuts))
    assert ceiling - 0.3 <= min(tops) and max(tops) <= ceiling + 0.01, \
        f"plucks 5 dB over: their attacks come out at {min(tops):+.2f} .. {max(tops):+.2f} dBFS"
    assert body >= -1.45, f"plucks a 16th apart 5 dB over keep {body:+.2f} dB of their body between the attacks"
    _ok(f"lead held notes: held 5 dB over the ceiling, the guard adds " + ", ".join(rows) + " dB; plucks a 16th "
        f"apart reach {max(tops):+.2f} dBFS and keep their body at {body:+.2f} dB")


def test_rhodes_width() -> None:
    from types import SimpleNamespace
    from junglekit.audio import keys, parts
    # the writers give chords and arpeggios a wider image than melodies.  The tine piano has no width macro of its
    # own (its stereo is the suitcase vibrato): a width that did not reach it left the rhodes chords near mono while
    # every other keys patch spread, and the sets where they lead stood at the narrow edge of the stereo range
    tr = SimpleNamespace(style=SimpleNamespace(brightness=0.5), seed=7, keys_pack="")     # the modelled tine piano
    ctx = SimpleNamespace(tr=tr, step_s=60.0 / 170.0 / 4.0, bar_s=4.0 * 60.0 / 170.0)
    chords = [(0, 6, [57, 60, 64, 67], 0.8), (8, 6, [55, 59, 62, 65], 0.75)]

    def image(width):
        kw = parts._phrase_spec(ctx, ("keys", "rhodes"), chords, 1, 0.96, 0.006, 3, width=width).kwargs()
        a = keys.phrase(kw["patch"], kw["notes"], kw["dur"], 0.0, kw["seed"], kw["macro"]).astype(np.float64)
        m, s = 0.5 * (a[0] + a[1]), 0.5 * (a[0] - a[1])
        return (10.0 * math.log10(float(np.sum(s * s)) / float(np.sum(m * m))),
                float(np.sum(a[0] * a[1])) / math.sqrt(float(np.sum(a[0] ** 2)) * float(np.sum(a[1] ** 2))),
                10.0 * math.log10(float(np.mean(m * m))))

    own, melody, wide = image(0.5), image(0.65), image(0.8)
    assert wide[0] >= own[0] + 2.5 and own[0] < melody[0] < wide[0], \
        f"rhodes side minus mid at width 0.5 / 0.65 / 0.8: {own[0]:+.1f} / {melody[0]:+.1f} / {wide[0]:+.1f} dB"
    assert wide[1] >= 0.75, f"rhodes chords at width 0.8: left / right correlation {wide[1]:.2f}"
    assert abs(wide[2] - own[2]) <= 0.2, f"rhodes chords at width 0.8: mid {wide[2] - own[2]:+.2f} dB re width 0.5"
    dx = parts._phrase_spec(ctx, ("keys", "dx_ep"), chords, 1, width=0.8).kwargs()["macro"]
    assert dx.get("width") == 0.8 and "motion" not in dx, f"dx_ep chords at width 0.8 get {dx}"
    _ok(f"rhodes width: side minus mid {own[0]:+.1f} / {melody[0]:+.1f} / {wide[0]:+.1f} dB at width 0.5 / 0.65 / 0.8, "
        f"correlation {own[1]:.2f} -> {wide[1]:.2f}, mid {wide[2] - own[2]:+.2f} dB")


def _job_fader_flag() -> list:
    """The Meter's flags as the engine sets them from its own faders: before any fader moves, in the block the
    breaks fader goes down in and the block after it, and in the first block after it comes back."""
    engine = _engine("jungle", 1)
    heard: list = []
    try:
        _play(engine, heard, lambda t: len(heard) == 8)
        flags = [engine.meter.open.tolist()]
        engine.apply(("vol", "breaks", 0.0))
        for _ in range(2):
            engine.render_block()
            flags.append(engine.meter.open.tolist())
        engine.apply(("vol", "breaks", 0.8))
        engine.render_block()
        flags.append(engine.meter.open.tolist())
    finally:
        engine.close()
    return flags


def test_drum_pulses() -> None:
    from junglekit.audio.render import Meter
    quiet = np.zeros((2, BLOCK), dtype=np.float32)
    every = int(0.25 * SR / BLOCK)
    brk = STEMS.index("breaks")

    def play(meter: Meter, level: float, seconds: float) -> list:
        """A break at ``level`` (1: a drop) with an accented kick and snare every quarter second: the kick and
        snare flashes of every block."""
        levels = np.zeros((NSTEMS, 2), dtype=np.float32)
        levels[brk] = (0.1 * level, 0.4 * level)
        seen = []
        for i in range(int(seconds * SR / BLOCK)):
            hits = [(0, "k", 1.0, 0.0, 0), (0, "s", 1.0, 0.0, 0)] if i % every == every // 2 else []
            tel = meter.update(quiet, levels, hits, None, 0.0, 0)
            seen.append((tel.kick_env, tel.snare_env))
        return seen

    def flashes(level: float) -> tuple:
        """Kick and snare flashes (largest pulse of the last second) and hit counts of two seconds at ``level``."""
        meter = Meter()
        kick, snare = np.max(play(meter, level, 2.0)[-int(SR / BLOCK):], axis=0)
        return float(kick), float(snare), meter.kick_hits, meter.snare_hits

    def after_drop(shut: bool, snare: bool) -> tuple:
        """A second of a drop, then the breaks' flag down (or left up) and the break silent, as the desk leaves it
        once its fader is down; three blocks on, while the break's follower still reads about 0.4, a snare (or
        none). The snare flash, the break's follower and the snares counted in that block."""
        meter = Meter()
        play(meter, 1.0, 1.0)
        meter.open[brk] = not shut
        silent = np.zeros((NSTEMS, 2), dtype=np.float32)
        for _ in range(2):
            meter.update(quiet, silent, [], None, 0.0, 0)
        counted = meter.snare_hits
        tel = meter.update(quiet, silent, [(0, "s", 1.0, 0.0, 0)] if snare else [], None, 0.0, 0)
        return tel.snare_env, tel.break_env, meter.snare_hits - counted

    drop, low = flashes(1.0), flashes(0.25)
    assert drop[0] > 0.95 and drop[1] > 0.95 and drop[2] == drop[3] > 0, f"a drop does not flash whole: {drop}"
    assert 0.3 * drop[0] < low[0] < 0.7 * drop[0] and low[1] < 0.7 * drop[1], f"12 dB down: {low}, a drop {drop}"
    # right after a drop the break's follower is still up: only the fader's flag keeps a snare from showing
    up, shut, none = after_drop(False, True), after_drop(True, True), after_drop(True, False)
    assert up[0] > 0.95 and up[2] == 1, f"a snare right after a drop does not show with its fader up: {up}"
    assert shut[1] > 0.25 and shut == none, f"the breaks fader is shut and a snare shows: {shut}, without it {none}"
    # the engine sets the flags from its faders: down from the block after the breaks fader goes down in
    flags = _farm([("fader flag", _job_fader_flag, ())], 1, 240.0)[0]
    others = [i for i in range(NSTEMS) if i != brk]
    assert all(flags[0]), f"a stem is shut before any fader moved: {flags[0]}"
    assert not flags[2][brk] and all(flags[2][i] for i in others), f"the breaks fader is down: flags {flags[2]}"
    assert flags[3][brk], "the breaks fader is up again and its flag is still down"
    _ok(f"drum pulses: kick / snare flash {drop[0]:.2f} / {drop[1]:.2f} in a drop, {low[0]:.2f} / {low[1]:.2f} "
        f"with the break 12 dB down; with the breaks fader shut right after a drop (follower {shut[1]:.2f}) a snare "
        f"adds nothing (it flashes {up[0]:.2f} with the fader up), and the engine shuts the flag within a block")


def test_pulse_in_step() -> None:
    """The built-in pulse (junglekit.telemetry) stands in for the Meter without sound: it copies the Meter's drum
    gates and onset pulses and works out its energy and chaos the same way. Held to the Meter itself."""
    from junglekit.audio.render import Marks, Meter, Pack
    pulse = telemetry
    meter = Meter()
    gates = pulse._DRUM_NOW, pulse._DRUM_FULL, pulse._HIT_GATE
    assert gates == (Meter.DRUM_NOW, Meter.DRUM_FULL, Meter.HIT_GATE), f"the drum gates of the pulse: {gates}"
    # onset pulses after one hit, block by block
    for name, (hold, fall) in pulse._PULSES.items():
        own = getattr(meter, "p_" + name)
        assert (own.hold, own.decay) == (hold, fall), f"the {name} pulse: {own.hold, own.decay}, copied {hold, fall}"
        fresh = type(own)(own.hold, own.decay)
        fresh.hit(0.9)
        shape = [fresh.step() for _ in range(16)]
        copied = [pulse._onset((k + 0.5) * pulse._BLOCK_S, 0.9, hold, fall) for k in range(16)]
        assert np.allclose(shape, copied, atol=1e-3), f"the {name} pulse falls {shape}, the copy {copied}"

    # energy and chaos from one set of stem levels, every stem at a level of its own
    quiet = np.zeros((2, BLOCK), dtype=np.float32)
    levels = np.zeros((NSTEMS, 2), dtype=np.float32)
    for stem, rms_peak in (("breaks", (0.05, 0.1)), ("kick", (0.08, 0.2)), ("bass", (0.06, 0.1)),
                           ("lead", (0.04, 0.1)), ("pad", (0.02, 0.05))):
        levels[STEMS.index(stem)] = rms_peak

    def bar(intensity: float, chaos: float) -> Pack:
        return Pack(0, 170.0, BLOCK, np.zeros((NSTEMS, 2, 1), dtype=np.float32),
                    Marks(intensity=intensity, chaos=chaos))

    def copied_energy(intensity: float) -> float:
        """The pulse's energy for what the Meter's followers read (no hits: the kick shows as its follower)."""
        return pulse._energy(meter.f_break.value, meter.f_kick.value, meter.f_bass.value, meter.f_lead.value,
                             meter.f_pad.value, intensity)

    def settle(intensity: float, chaos: float, blocks: int = 200):
        for _ in range(blocks):
            tel = meter.update(quiet, levels, [], bar(intensity, chaos), 0.0, 0)
        return tel

    meter.spec.update = lambda mono: None          # the flux stays where it is put
    meter.spec.flux = 0.0
    tel = settle(0.3, 0.5)
    whole = copied_energy(0.3)
    assert 0.3 < whole < 0.9 and abs(tel.energy - whole) < 1e-9, f"the Meter's energy {tel.energy}, the copy's {whole}"
    assert abs(tel.chaos - 0.5) < 1e-9, f"the chaos of a bar marked 0.5 with a break playing: {tel.chaos}"
    for _ in range(4):                             # another section: both settle a block at a time
        was = tel
        tel = meter.update(quiet, levels, [], bar(0.9, 0.8), 0.0, 0)
        energy = pulse._ENERGY_SETTLE * was.energy + (1.0 - pulse._ENERGY_SETTLE) * copied_energy(0.9)
        chaos = pulse._CHAOS_SETTLE * was.chaos + (1.0 - pulse._CHAOS_SETTLE) * 0.8
        assert abs(tel.energy - energy) < 1e-9 and abs(tel.chaos - chaos) < 1e-9, (tel.energy, energy, tel.chaos, chaos)
    meter.spec.flux = 0.4
    tel = settle(0.9, 0.5)
    assert abs(tel.chaos - (0.5 + pulse._CHAOS_FLUX * 0.4)) < 1e-9, f"chaos with the flux at 0.4: {tel.chaos}"
    meter.spec.flux = 0.0
    levels[STEMS.index("breaks")] = 0.0
    tel = settle(0.9, 0.5)
    assert abs(tel.chaos - 0.5 * pulse._CHAOS_NO_BREAK) < 1e-9, f"a bar marked 0.5 without a break: chaos {tel.chaos}"
    _ok(f"pulse in step with the Meter: drum gates, {len(pulse._PULSES)} onset pulses, energy {whole:.2f} from one "
        f"set of stem levels, how energy and chaos settle and what goes into the chaos")


# ----------------------------------------------------------------------------- live client

def _descendants(root: int) -> list[int]:
    """Process ids below ``root``, read from /proc (none where there is no /proc)."""
    parents = {}
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            parents[int(entry.name)] = int((entry / "stat").read_text().rpartition(")")[2].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    found, level = [], [root]
    while level:
        level = [pid for pid, parent in parents.items() if parent in level]
        found += level
    return found


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_live_client() -> None:
    if not HAVE_FORK:
        print("  [skip] live client: this platform cannot fork an audio process", flush=True)
        return
    bindir = Path(_TMP.name) / "bin"
    started, pcm_path = Path(_TMP.name) / "player.started", Path(_TMP.name) / "player.pcm"
    bindir.mkdir()
    player = bindir / "paplay"
    player.write_text(PLAYER.format(python=sys.executable, started=str(started), pcm=str(pcm_path)))
    player.chmod(0o755)

    heard: list[tuple[float, Telemetry]] = []
    family: list[int] = []
    client = AudioClient(genre="jungle", variant=1, backend="paplay", seed=1)

    def listen(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            t = client.poll_telemetry()
            assert client.error is None, f"the audio process reports: {client.error}"
            if t is not None:
                heard.append((time.monotonic(), t))
            time.sleep(0.004)

    path = os.environ.get("PATH")
    os.environ["PATH"] = str(bindir)            # no real player can be found while the client runs
    try:
        begun = time.monotonic()
        client.start()
        while not heard:
            assert time.monotonic() - begun < 90.0, "no telemetry 90 s after start()"
            listen(0.05)
        waited = time.monotonic() - begun
        assert client.backend_name == "paplay", client.backend_name
        audio = [p for p in multiprocessing.active_children() if p.name == "junglekit-audio"]
        assert len(audio) == 1, audio

        first = len(heard)
        opened = time.monotonic()
        listen(0.5)
        tempo = heard[-1][1].bpm
        client.set_genre("liquid", 2)
        client.set_bpm(tempo + 4.0)
        listen(1.5)
        client.trigger_fill("fill")
        client.send_event("next")
        client.set_layer_volume("pad", 0.4)
        listen(3.0)
        client.set_muted(True)
        listen(1.0)
        closed = time.monotonic()

        family = [audio[0].pid] + _descendants(audio[0].pid)
        client.stop()
        stopped = time.monotonic()
    finally:
        client.stop()
        if path is None:
            del os.environ["PATH"]
        else:
            os.environ["PATH"] = path

    # the audio process, its bank workers and the player are gone
    assert stopped - closed < 3.0, f"stop() took {stopped - closed:.1f} s"
    assert client.poll_telemetry() is None
    assert not [p for p in multiprocessing.active_children() if p.name == "junglekit-audio"]
    starts = started.read_text().splitlines()
    family += [int(line.split()[0]) for line in starts]
    while any(map(_alive, family)) and time.monotonic() < stopped + 3.0:
        time.sleep(0.05)
    left = [pid for pid in family if _alive(pid)]
    for pid in left:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    assert not left, f"stop() left processes behind: {left}"

    # telemetry kept coming at the pace of the music and followed the controls
    span = closed - opened
    window = [t for _, t in heard[first:]]
    rate = len(window) / span
    assert rate >= 0.5 * SR / BLOCK, f"{rate:.1f} telemetry updates per second"
    assert np.diff([at for at, _ in heard[first:]]).max() < 2.0, "telemetry paused for two seconds"
    music = sum((b.cycle - a.cycle) * 240.0 / b.bpm for a, b in zip(window, window[1:]))
    assert 0.6 * span <= music <= span + 1.0, f"{music:.1f} s of music in {span:.1f} s"
    assert window[-1].bar_index >= window[0].bar_index + 2, (window[0].bar_index, window[-1].bar_index)
    assert ("liquid", 2) in {(t.genre, t.genre_variant) for t in window}, "set_genre did not reach the telemetry"
    assert max(t.bpm for t in window) >= tempo + 1.0, "set_bpm did not move the tempo"

    # the player was started once, asked for the right format and fed in real time; mute silenced it
    assert len(starts) == 1, starts
    assert {"--raw", "--format=s16le", f"--rate={SR}", "--channels=2"} <= set(starts[0].split()), starts[0]
    pcm = np.fromfile(pcm_path, dtype="<i2")
    pcm = pcm[:pcm.size // 2 * 2].reshape(-1, 2)
    assert 0.8 * (closed - begun - waited) * SR <= len(pcm) <= (stopped - begun + 0.5) * SR, len(pcm)
    loudest = max(_rms(pcm[i:i + SR] / 32768.0) for i in range(0, len(pcm) - SR, SR // 2))
    assert _db(loudest) > -40.0, f"the player was given silence ({_db(loudest):.1f} dBFS)"
    assert np.abs(pcm[-SR // 4:]).max() <= 1, "set_muted(True) left more than dither in the stream"

    log = (Path(os.environ["XDG_CACHE_HOME"]) / "junglekit" / "audio.log").read_text()
    assert "Traceback" not in log, f"audio.log has a traceback:\n{log[-3000:]}"
    _ok(f"live client (silent player): telemetry {waited:.1f} s after start() at {rate:.0f} per second, "
        f"{music:.1f} s of music in {span:.1f} s, controls followed, mute silent, stop() in "
        f"{stopped - closed:.2f} s with none of {len(set(family))} processes left, no traceback in audio.log "
        f"({log.count('underrun #')} underruns)")


def test_client_recovery() -> None:
    """A player that gives up and an audio process that dies: the client says what happened, the
    engine moves on to the next player, and ``start()`` brings the sound back."""
    if not HAVE_FORK:
        print("  [skip] client recovery: this platform cannot fork an audio process", flush=True)
        return
    bindir = Path(_TMP.name) / "bin_recovery"
    quitter_started, started = Path(_TMP.name) / "quitter.started", Path(_TMP.name) / "second.started"
    bindir.mkdir()
    for name, text in (("paplay", QUITTER.format(python=sys.executable, started=str(quitter_started))),
                       ("pw-cat", PLAYER.format(python=sys.executable, started=str(started),
                                                pcm=str(Path(_TMP.name) / "second.pcm")))):
        (bindir / name).write_text(text)
        (bindir / name).chmod(0o755)

    client = AudioClient(genre="jungle", variant=1, seed=1)     # any player, in the engine's own order
    family: list[int] = []
    said: list[str] = []

    def sounding(seconds: float, what: str) -> float:
        """Poll until telemetry arrives through the second player with no error standing."""
        begun = time.monotonic()
        while True:
            t = client.poll_telemetry()
            if client.error and client.error not in said:
                said.append(client.error)
            if t is not None and client.error is None and client.backend_name == "pw-cat":
                return time.monotonic() - begun
            assert time.monotonic() - begun < seconds, f"{what}: {client.status!r} through {client.backend_name!r}"
            time.sleep(0.004)

    path = os.environ.get("PATH")
    os.environ["PATH"] = str(bindir)
    try:
        client.start()
        first = sounding(90.0, "no sound through the second player")
        assert client.status == "on"
        audio = [p for p in multiprocessing.active_children() if p.name == "junglekit-audio"]
        assert len(audio) == 1, audio
        family += [audio[0].pid] + _descendants(audio[0].pid)

        os.kill(audio[0].pid, signal.SIGKILL)
        _until(lambda: client.error is not None, 5.0, "the client does not notice that its audio process died",
               client.poll_telemetry)
        lost = client.error
        # the client says how it ended, in a word that fits the boot screen's row, and writes it to audio.log
        assert "killed (signal 9" in lost and len(lost) <= 47 and client.status == "error: " + lost, (lost, client.status)
        log = (Path(os.environ["XDG_CACHE_HOME"]) / "junglekit" / "audio.log").read_text()
        assert "killed by signal 9 (SIGKILL" in log, f"audio.log does not name the signal:\n{log[-1500:]}"
        assert client.poll_telemetry() is None and client.error == lost
        assert not [p for p in multiprocessing.active_children() if p.name == "junglekit-audio"]

        client.start()
        # the word about the death stands until the new process has a word of its own
        assert client.error == lost and client.status == "error: " + lost, (client.error, client.status)
        again = sounding(90.0, "no sound after the audio process was started again")
        audio = [p for p in multiprocessing.active_children() if p.name == "junglekit-audio"]
        assert len(audio) == 1 and audio[0].pid not in family, audio
        family += [audio[0].pid] + _descendants(audio[0].pid)
        client.stop()
        stopped = time.monotonic()
    finally:
        client.stop()
        if path is None:
            del os.environ["PATH"]
        else:
            os.environ["PATH"] = path

    # each audio process tried the first player once and then played through the second
    for log in (quitter_started, started):
        starts = log.read_text().splitlines()
        assert len(starts) == 2, (log.name, starts)
        family += [int(line.split()[0]) for line in starts]
    while any(map(_alive, family)) and time.monotonic() < stopped + 3.0:
        time.sleep(0.05)
    left = [pid for pid in family if _alive(pid)]
    for pid in left:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    assert not left, f"processes left behind: {left}"
    assert all("paplay" in text for text in said if text != lost), said
    _ok(f"client recovery: a player that quits is followed by the next one ({first:.1f} s to sound), a killed "
        f"audio process shows as {lost!r}, start() brings sound back in {again:.1f} s, none of "
        f"{len(set(family))} processes left")


# Players that let the engine down in other ways, with the same line about their start. FICKLE exits at once
# with status 1 while the file ``away`` is there (its sound server is away); otherwise it takes audio like
# PLAYER, and once it has taken ``last`` bytes from the first that are not silent it exits with status 3.
# EXITER exits at once with status ``code``.
FICKLE = '''#!{python} -I
import os, sys, time
with open({started!r}, "a") as f:
    f.write(" ".join([str(os.getpid())] + sys.argv[1:]) + "\\n")
if os.path.exists({away!r}):
    sys.exit(1)
pcm = open({pcm!r}, "ab", buffering=0)
rate = 48000 * 4
t0, got, heard, fd = time.monotonic(), 0, 0, sys.stdin.fileno()
while heard < {last}:
    want = int((time.monotonic() - t0 + 0.07) * rate) - got
    if want < 4096:
        time.sleep(0.005)
        continue
    data = os.read(fd, min(want, 65536))
    if not data:
        sys.exit(0)
    got += len(data)
    if heard or data.strip(b"\\0"):
        heard += len(data)
    pcm.write(data)
sys.exit(3)
'''

EXITER = '''#!{python} -I
import os, sys
with open({started!r}, "a") as f:
    f.write(" ".join([str(os.getpid())] + sys.argv[1:]) + "\\n")
sys.exit({code})
'''


def _players(where: str, **players: tuple) -> tuple[Path, Path]:
    """A directory with the given stand-ins (name: (template, its other fields)) and the file their starts are
    written to."""
    bindir = Path(_TMP.name) / where
    bindir.mkdir()
    started = bindir / "started"
    started.touch()
    for name, (text, fields) in players.items():
        (bindir / name).write_text(text.format(python=sys.executable, started=str(started), **fields))
        (bindir / name).chmod(0o755)
    return bindir, started


class _QuietEngine:
    """Stands in for JungleEngine in an audio process under test: no bank and no workers, blocks of silence,
    the first of them that counts as sound ``first`` seconds after the start."""
    first = 0.0

    def __init__(self, **_kw):
        self.error, self._started, self._fade_in, self.begun = None, False, False, 0.0

    def start_thread(self):
        self.begun = time.monotonic()

    def apply(self, _msg):
        pass

    def live_block(self):
        self._started = self._started or time.monotonic() - self.begun >= self.first
        return bytes(BLOCK * 4), None

    def close(self):
        pass


def _audio_main_with(bindir: Path, engine, done, seconds: float, step=None, **patch) -> tuple[list, str, int | None]:
    """Run the audio process with ``engine`` for its engine, nothing but the players in ``bindir`` on PATH and
    the constants of engine.py in ``patch``, until ``done(said)`` or ``seconds``; ``step()`` is called in
    between. ``said`` is what it told the UI, as (seconds since its start, message). Returns that, audio.log
    and its exit code (None while it was still running, when it was told to quit)."""
    cache = Path(tempfile.mkdtemp(dir=_TMP.name))
    keep = {name: getattr(engine_mod, name, None) for name in ("JungleEngine", *patch)}
    env = {name: os.environ.get(name) for name in ("PATH", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR")}
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe()
    for name, value in {"JungleEngine": engine, **patch}.items():
        setattr(engine_mod, name, value)
    os.environ.update(PATH=str(bindir), XDG_CACHE_HOME=str(cache), XDG_RUNTIME_DIR=str(cache))
    try:
        proc = ctx.Process(target=engine_mod.audio_main, args=(child, {"seed": 1}, "auto", parent), daemon=True)
        proc.start()
    finally:
        for name, value in keep.items():
            setattr(engine_mod, name, value)
        for name, value in env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    child.close()
    begun, said, code = time.monotonic(), [], None
    try:
        while not done(said) and time.monotonic() - begun < seconds:
            try:
                while parent.poll(0.02):
                    said.append((time.monotonic() - begun, parent.recv()))
            except (EOFError, OSError):
                if not proc.is_alive():
                    break
            if step is not None:
                step()
        if not proc.is_alive():
            proc.join()
            code = proc.exitcode
        else:
            try:
                parent.send(("quit",))
            except OSError:
                pass
        proc.join(3.0)
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(1.0)
        parent.close()
    logp = cache / "junglekit" / "audio.log"
    return said, logp.read_text() if logp.exists() else "", code


def test_audio_words() -> None:
    """What the audio process says when nothing plays fits the boot screen's row (47 characters) and points to
    audio.log, where the players and what to install them with are named."""
    real = engine_mod._is_android
    try:
        for android in (False, True):
            engine_mod._is_android = lambda: android
            told = engine_mod._no_player()
            assert isinstance(told, tuple) and len(told) == 2, f"no word for the log: {told!r}"
            word, why = told
            assert len(word) <= 47 and word.endswith("(see audio.log)"), word
            assert all(cmd[0] in why for _, cmd in engine_mod.BACKENDS if cmd) and "install" in why, why
    finally:
        engine_mod._is_android = real
    assert len(engine_mod.WAITING) <= 47 and engine_mod.WAITING.endswith("(see audio.log)"), engine_mod.WAITING

    # an audio process that the system will not fork is a fault like any other: said, and started again later
    ctx = multiprocessing.get_context("fork")

    class Unforked(ctx.Process):
        def start(self):
            raise OSError(12, "Cannot allocate memory")

    client = AudioClient(genre="jungle", variant=1, seed=1)
    ctx.Process = Unforked
    try:
        client.start()
    finally:
        del ctx.Process
    word = client.error
    assert client.proc is None and word and len(word) <= 47 and client.status == "error: " + word, (word, client.status)
    log = (Path(os.environ["XDG_CACHE_HOME"]) / "junglekit" / "audio.log").read_text()
    assert "Cannot allocate memory" in log, f"audio.log does not say why:\n{log[-1500:]}"
    _ok(f"audio words: no player (also on Android), the wait for a sound server and an audio process that cannot "
        f"be forked ({word!r}) fit 47 characters and point to audio.log, which names the players and what to "
        f"install")


def test_audio_process_faults() -> None:
    """The audio process names every failure in audio.log and in a word that fits the boot screen's row; it
    waits for a sound server that went away, trying the players in rounds further and further apart, and
    gives up only after a while; it says that audio is on only once the first bar is on its way."""
    if not HAVE_FORK:
        print("  [skip] audio process faults: this platform cannot fork an audio process", flush=True)
        return

    def words(said: list, kind: str) -> list[str]:
        return [msg[1] for _, msg in said if msg[0] == kind]

    def fits(word: str) -> bool:
        return len(word) <= 47 and word.endswith("(see audio.log)")

    def told(kind):
        return lambda said: bool(words(said, kind))

    # no player at all: said at once, and the log names the players and what to install
    bindir, _ = _players("faults_none")
    said, log, _ = _audio_main_with(bindir, _QuietEngine, told("error"), 10.0)
    assert words(said, "error") and fits(words(said, "error")[0]), said
    assert "paplay" in log and "install" in log, f"audio.log: {log!r}"

    # an engine that cannot start: the word points to the log, which holds the reason
    class Failing(_QuietEngine):
        def __init__(self, **_kw):
            raise MemoryError("Unable to allocate 1.21 GiB for an array with shape (2, 81000000) and data type float64")

    pcm = str(Path(_TMP.name) / "faults.pcm")
    player = (FICKLE, {"away": "/nonexistent", "pcm": pcm, "last": 1 << 40})
    bindir, _ = _players("faults_init", paplay=player)
    said, log, _ = _audio_main_with(bindir, Failing, told("error"), 10.0)
    assert words(said, "error") and fits(words(said, "error")[0]), said
    assert "Unable to allocate" in log, f"audio.log: {log!r}"

    # a player that exits at once is named in the log with its exit status; the next one plays, and audio is
    # said to be on only when the first bar has begun
    class Slow(_QuietEngine):
        first = 1.0

    bindir, _ = _players("faults_exit", paplay=(EXITER, {"code": 2}), **{"pw-cat": player})
    said, log, _ = _audio_main_with(bindir, Slow, told("ready"), 10.0)
    ready = [(at, msg[1]) for at, msg in said if msg[0] == "ready"]
    assert ready and ready[0][1] == "pw-cat", said
    assert ready[0][0] >= Slow.first - 0.05, f"audio said to be on {ready[0][0]:.2f} s after the start, before the first bar"
    assert "paplay" in log and "code 2" in log, f"audio.log does not name the player that exited: {log!r}"

    # the sound server is away for more than two rounds of tries: the process waits, says so, and plays as soon
    # as the server is back
    away = Path(_TMP.name) / "faults_away"
    away.touch()
    flaky = (FICKLE, {"away": str(away), "pcm": pcm, "last": 1 << 40})
    bindir, started = _players("faults_outage", paplay=flaky)

    def server_back() -> None:
        if away.exists() and len(started.read_text().splitlines()) >= 4:
            away.unlink()
            gone.append(time.monotonic())

    gone: list[float] = []
    said, log, _ = _audio_main_with(bindir, _QuietEngine, told("ready"), 20.0, server_back,
                                    RETRY_SECS=(0.05, 0.1, 0.2), GIVE_UP_SECS=30.0)
    tries = len(started.read_text().splitlines())
    assert gone, f"the audio process stopped trying after {tries} starts of the player: {said}"
    assert words(said, "ready") == ["paplay"], said
    assert words(said, "error") and all(fits(w) for w in words(said, "error")), said
    assert "code 1" in log and log.count("\n") >= 3, f"audio.log does not name each round: {log!r}"

    # ... and gives up in the end, with a word that points to the log
    away.touch()
    bindir, started = _players("faults_gone", paplay=flaky)
    said, log, code = _audio_main_with(bindir, _QuietEngine, lambda said: False, 20.0,
                                       RETRY_SECS=(0.05, 0.1), GIVE_UP_SECS=0.8)
    assert code is not None and words(said, "error") and fits(words(said, "error")[-1]), (code, said)
    assert "giving up" in log, f"audio.log: {log!r}"
    _ok(f"audio process faults: no player, an engine that cannot start, a player that exits at once and one whose "
        f"sound server is away for {tries - 1} rounds are named in audio.log and in words of 47 characters or "
        f"fewer; audio is on {ready[0][0]:.2f} s after the start with the first bar, not before; the process gives "
        f"up on a server that stays away")


def test_player_replaced() -> None:
    """A player that dies in the middle of the music: the log names it with its exit status, the UI sees the
    note until the next player has taken some audio, and the new stream comes in rather than with a step."""
    if not HAVE_FORK:
        print("  [skip] player replaced: this platform cannot fork an audio process", flush=True)
        return
    pcm = Path(_TMP.name) / "replaced.pcm"
    music = 192_000 // 2                        # half a second of music, then the player dies
    bindir, _ = _players("bin_replaced", paplay=(EXITER, {"code": 2}),
                         **{"pw-cat": (FICKLE, {"away": "/nonexistent", "pcm": str(Path(_TMP.name) / "dying.pcm"),
                                                "last": music}),
                            "pacat": (PLAYER, {"pcm": str(pcm)})})
    client = AudioClient(genre="jungle", variant=1, seed=1)
    said: list[str] = []
    path = os.environ.get("PATH")
    os.environ["PATH"] = str(bindir)
    try:
        client.start()
        begun = time.monotonic()
        while not (client.backend_name == "pacat" and client.error is None):
            client.poll_telemetry()
            if client.error and client.error not in said:
                said.append(client.error)
            assert time.monotonic() - begun < 90.0, f"no sound through the third player: {client.status!r}"
            time.sleep(0.004)
        time.sleep(0.5)
    finally:
        client.stop()
        if path is None:
            del os.environ["PATH"]
        else:
            os.environ["PATH"] = path
    log = (Path(os.environ["XDG_CACHE_HOME"]) / "junglekit" / "audio.log").read_text()
    # a player that exits at once may be found gone before or after the first write: the same fault, a moment apart
    assert "paplay exited at once (code 2)" in log or "paplay write failed (code 2)" in log, f"audio.log:\n{log[-1500:]}"
    assert "pw-cat exited (code 3)" in log, f"audio.log:\n{log[-1500:]}"
    assert any("pw-cat" in text for text in said), f"the UI never saw what happened to pw-cat: {said}"
    x = np.fromfile(pcm, dtype="<i2")
    x = x[:x.size // 2 * 2].reshape(-1, 2) / 32768.0
    sound = np.flatnonzero(np.abs(x).max(axis=1) > 0)
    assert sound.size and len(x) - sound[0] > 8192, f"the third player was given {len(x)} frames"
    head, body = _rms(x[sound[0]:sound[0] + 64]), _rms(x[sound[0] + 4096:sound[0] + 8192])
    assert body > 0.005, f"the third player was given near silence ({body:.4f} rms)"
    assert head < 0.01, f"the new stream starts with a step: rms {head:.4f} in its first 64 frames (then {body:.4f})"
    _ok(f"player replaced: a player that exits at once and one that dies in the music are named in audio.log with "
        f"their exit status, the UI saw {said}, the new stream comes in at {head:.4f} rms in its first 64 frames "
        f"(then {body:.3f})")


def test_server_back_in_a_round() -> None:
    """A sound server that comes back while a round of tries is under way, after that round's players have failed,
    makes its socket anew; the next round follows at once rather than after the long pause."""
    if not HAVE_FORK:
        print("  [skip] server back in a round: this platform cannot fork an audio process", flush=True)
        return
    away, back = Path(_TMP.name) / "race_away", Path(_TMP.name) / "race_back"
    away.touch()
    flaky = (FICKLE, {"away": str(away), "pcm": str(Path(_TMP.name) / "race.pcm"), "last": 1 << 40})
    bindir, _ = _players("bin_race", paplay=flaky)
    real_open = engine_mod._open_backend

    def racing_open(preferred=None, every=False):
        # in the audio process: the first round of tries fails, and the server is back before the round is over
        sink, name = real_open(preferred, every)
        if every and sink is None and not back.exists():
            (Path(os.environ["XDG_RUNTIME_DIR"]) / "pipewire-0").touch()
            away.unlink()
            back.touch()
        return sink, name

    seen: dict[str, float] = {}

    def server_back() -> None:
        if "back" not in seen and back.exists():
            seen["back"] = time.monotonic()

    def ready(said: list) -> bool:
        if any(msg[0] == "ready" for _, msg in said):
            seen.setdefault("ready", time.monotonic())
        return "ready" in seen

    said, log, _ = _audio_main_with(bindir, _QuietEngine, ready, 15.0, server_back, _open_backend=racing_open,
                                    RETRY_SECS=(0.05, 6.0), GIVE_UP_SECS=30.0)
    assert "back" in seen and "ready" in seen, f"the server never came back or no sound followed: {said}\n{log}"
    late = seen["ready"] - seen["back"]
    assert late < 2.0, f"sound back {late:.2f} s after a server that came back during a round of tries:\n{log}"
    # nothing had played before: the log does not say that it plays again
    assert "paplay plays after" in log and "plays again" not in log, f"audio.log:\n{log}"
    _ok(f"server back in a round: a sound server that comes back while a round of tries fails is heard "
        f"{late:.2f} s later, not after the round's pause of 6 s")


def test_flapping_player() -> None:
    """A player that dies a moment after each start is tried again after longer and longer pauses; they start
    short again once a player has kept playing (``RESET_SECS``), not after every short spell of sound."""
    if not HAVE_FORK:
        print("  [skip] flapping player: this platform cannot fork an audio process", flush=True)
        return

    class Humming(_QuietEngine):
        """Blocks of a faint hum: the stand-in player counts only what is not silence."""

        def live_block(self):
            super().live_block()
            return b"\x00\x01" * (BLOCK * 2), None

    def pauses(log: str) -> list[float]:
        return [float(line.rsplit("trying again in ", 1)[1].split()[0])
                for line in log.splitlines() if "trying again in " in line]

    retry = (0.05, 0.1, 0.2, 0.4, 0.8)
    found = {}
    for reset in (10.0, 0.1):
        # each start takes a quarter of a second of sound and exits with status 3
        dying = (FICKLE, {"away": "/nonexistent", "pcm": str(Path(_TMP.name) / f"flap{reset:g}.pcm"),
                          "last": 192_000 // 4})
        bindir, started = _players(f"bin_flap{reset:g}", paplay=dying)
        _, log, _ = _audio_main_with(bindir, Humming, lambda said: len(started.read_text().splitlines()) >= 5,
                                     20.0, RETRY_SECS=retry, PLAYER_TRIES=1, SETTLED_SECS=0.1, RESET_SECS=reset)
        found[reset] = pauses(log)
        assert len(found[reset]) >= 4 and "exited (code 3)" in log, f"the player did not come and go:\n{log}"
    assert found[10.0][:4] == list(retry[:4]), f"pauses after a player that dies a moment after each start: {found}"
    assert found[0.1][:4] == [retry[0]] * 4, f"pauses after a player that kept playing: {found}"
    _ok(f"flapping player: a player that dies a moment after each start is tried again after "
        f"{', '.join(f'{p:g}' for p in found[10.0][:4])} s; after one that kept playing the pause is "
        f"{found[0.1][0]:g} s again")


def test_pauses_start_short() -> None:
    """A new outage soon after the sound came back starts with a short pause, not with the last outage's long one, and
    the UI hears at once that the process waits for the sound server; a server that makes its socket anew while it
    is still away brings the shortest pause back."""
    if not HAVE_FORK:
        print("  [skip] pauses start short: this platform cannot fork an audio process", flush=True)
        return

    class Humming(_QuietEngine):
        """Blocks of a faint hum: the stand-in player counts only what is not silence."""

        def live_block(self):
            super().live_block()
            return b"\x00\x01" * (BLOCK * 2), None

    def pauses(log: str) -> list[float]:
        return [float(line.rsplit("trying again in ", 1)[1].split()[0])
                for line in log.splitlines() if "trying again in " in line]

    retry = (0.05, 0.1, 0.2, 0.4, 0.8)
    # the server is away for five starts of the player, back for the sixth, which plays a quarter of a second, and
    # away again when it has played it
    away = Path(_TMP.name) / "short_away"
    away.touch()
    player = (FICKLE, {"away": str(away), "pcm": str(Path(_TMP.name) / "short.pcm"), "last": 192_000 // 4})
    bindir, started = _players("bin_short", paplay=player)
    back: list[int] = []

    def server() -> None:
        n = len(started.read_text().splitlines())
        if n >= 5 and not back:
            back.append(n)
            away.unlink()
        elif n >= 6 and not away.exists():
            away.touch()

    said, log, _ = _audio_main_with(bindir, Humming, lambda said: len(started.read_text().splitlines()) >= 8, 20.0,
                                    server, RETRY_SECS=retry, GIVE_UP_SECS=30.0, SETTLED_SECS=0.1)
    lines = log.splitlines()
    played = [i for i, line in enumerate(lines) if " plays after " in line]
    assert played, f"the player never played:\n{log}"
    second = pauses("\n".join(lines[played[0]:]))
    assert second and second[0] <= retry[1], f"pauses of an outage soon after the sound came back: {second}\n{log}"
    words = [msg[1] for _, msg in said if msg[0] in ("ready", "error")]
    after = words[words.index("paplay") + 1:] if "paplay" in words else []
    assert after and after[0] == engine_mod.WAITING, f"the UI heard {words} around the second outage"

    # the server makes its socket anew in the third round of tries and serves only later
    gone = Path(_TMP.name) / "short_gone"
    gone.touch()
    flaky = (FICKLE, {"away": str(gone), "pcm": str(Path(_TMP.name) / "short2.pcm"), "last": 1 << 40})
    bindir, started = _players("bin_short_socket", paplay=flaky)
    real_open = engine_mod._open_backend
    rounds: list[int] = []

    def binding_open(preferred=None, every=False):
        # in the audio process: the socket is made anew once this round's players have failed
        sink, name = real_open(preferred, every)
        if every and sink is None:
            rounds.append(1)
            if len(rounds) == 3:
                (Path(os.environ["XDG_RUNTIME_DIR"]) / "pipewire-0").touch()
        return sink, name

    _, log, _ = _audio_main_with(bindir, _QuietEngine, lambda said: len(started.read_text().splitlines()) >= 6, 20.0,
                                 _open_backend=binding_open, RETRY_SECS=retry, GIVE_UP_SECS=30.0)
    found = pauses(log)
    assert found[:5] == [*retry[:4], retry[0]], f"pauses around a socket made anew: {found}\n{log}"
    _ok(f"pauses start short: an outage right after {retry[-1]:g} s pauses and a quarter of a second of sound begins "
        f"with a pause of {second[0]:g} s and the UI hears {engine_mod.WAITING!r} at once; after a socket made anew "
        f"the pause is {found[4]:g} s again")


def test_player_pipe() -> None:
    """Half of a new player's pipe starts as silence: a player that takes a burst of audio at its start takes that
    silence first rather than as much of what the engine holds in hand, while one that starts reading late hears half
    a pipe of silence before the music rather than a whole one; and the telemetry waits for what the pipe holds as the
    system made it, also when the pipe could not grow to the size asked for (a user over the per-user pipe limit gets
    pipes of two pages)."""
    try:
        import fcntl
        import termios
        _ = (fcntl.F_SETPIPE_SZ, fcntl.F_GETPIPE_SZ, termios.FIONREAD)
    except (ImportError, AttributeError):
        print("  [skip] player pipe: this platform does not size pipes", flush=True)
        return
    real = fcntl.fcntl

    def small(fd, cmd, arg=0):
        # a user over the per-user pipe limit: a new pipe has two pages and may not grow
        if cmd == fcntl.F_SETPIPE_SZ:
            real(fd, cmd, 8192)
            if arg > 8192:
                raise PermissionError(1, "Operation not permitted")
            return 8192
        return real(fd, cmd, arg)

    bindir, _ = _players("bin_pipe", paplay=(QUITTER, {}))      # takes no audio while it lives
    path = os.environ.get("PATH")
    found: dict[str, tuple[int, int, int]] = {}
    os.environ["PATH"] = str(bindir)
    try:
        for case, call in (("asked", real), ("small", small)):
            fcntl.fcntl = call
            try:
                sink, name = engine_mod._open_backend("paplay")
            finally:
                fcntl.fcntl = real
            assert sink is not None and name == "paplay", f"the stand-in player did not start: {engine_mod._why}"
            try:
                size = real(sink.fd, fcntl.F_GETPIPE_SZ)
                held = int.from_bytes(fcntl.ioctl(sink.fd, termios.FIONREAD, bytes(4)), sys.byteorder)
                found[case] = (size, held, sink.delay)
            finally:
                sink.close()
    finally:
        fcntl.fcntl = real
        if path is None:
            del os.environ["PATH"]
        else:
            os.environ["PATH"] = path
    wrong = [f"a pipe of {size} bytes starts with {held} bytes of silence, not {size // 2} ({case})"
             for case, (size, held, _) in found.items() if held != size // 2]
    wrong += [f"telemetry waits {delay} blocks behind a pipe of {size // (BLOCK * 4)} blocks ({case})"
              for case, (size, _, delay) in found.items() if delay != size // (BLOCK * 4) + 2]
    assert not wrong, "; ".join(wrong)
    (size, _, delay), (low, _, low_delay) = found["asked"], found["small"]
    _ok(f"player pipe: a new player's pipe of {size // (BLOCK * 4)} blocks starts with {size // (BLOCK * 8)} blocks of "
        f"silence and the telemetry waits {delay} blocks; a pipe that could not grow ({low // (BLOCK * 4)} blocks) "
        f"starts with {low // (BLOCK * 8)} and waits {low_delay}")


def test_picture_after_new_player() -> None:
    """When a player is replaced by one whose pipe holds less, the telemetry held back beyond the new player's wait
    goes out at once: the picture stays with the sound rather than as late as behind the old pipe."""
    if not HAVE_FORK:
        print("  [skip] picture after a new player: this platform cannot fork an audio process", flush=True)
        return
    frames = 60

    class Counting(_QuietEngine):
        """Numbers its blocks' telemetry 1, 2, ... up to ``frames``; silence without telemetry after that."""

        def live_block(self):
            self._started = True
            self.k = getattr(self, "k", 0) + 1
            return bytes(BLOCK * 4), (self.k if self.k <= frames else None)

    class Sink:
        """A player whose pipe and buffer hold ``delay`` blocks; it is gone after taking ``blocks`` of them."""

        def __init__(self, delay: int, blocks: int):
            self.delay, self.left, self.proc = delay, blocks, None

        def write(self, data) -> int:
            if self.left <= 0:
                return -1
            self.left -= 1
            time.sleep(0.002)
            return len(data)

        def wait(self, conn, timeout: float = 0.08) -> None:
            time.sleep(0.002)

        def close(self) -> None:
            pass

    sinks = [Sink(10, 30), Sink(4, 1 << 30)]

    def player(preferred=None, every=False):
        # in the audio process: a player with a large pipe, then one with a small pipe
        return (sinks.pop(0), "paplay") if sinks else (None, None)

    def shown(said: list) -> int:
        return max([msg[1] for _, msg in said if msg[0] == "telemetry"], default=0)

    bindir, _ = _players("bin_picture", paplay=(EXITER, {"code": 0}))
    said, log, _ = _audio_main_with(bindir, Counting, lambda said: shown(said) >= frames - 4, 5.0,
                                    _open_backend=player)
    assert "exited" in log, f"the first player was not replaced:\n{log}"
    held = frames - shown(said)
    assert held == 4, (f"after a player with a pipe of 10 blocks, one with 4 shows the picture {held} blocks behind "
                       f"the last one played\n{log}")
    _ok(f"picture after a new player: once a player with a smaller pipe takes over, the telemetry is held back "
        f"{held} blocks, as that player's pipe needs, not 10")


def main() -> int:
    print("Running audio_check.py ...", flush=True)
    began = time.perf_counter()
    times: list[str] = []

    def timed(test, *args):
        t0 = time.perf_counter()
        try:
            return test(*args)
        finally:
            times.append(f"{test.__name__.removeprefix('test_')} {time.perf_counter() - t0:.1f} s")

    try:
        timed(test_style_registry)
        timed(test_bank)
        timed(test_bank_workers)
        timed(test_bank_pool_loss)
        timed(test_bank_retirement)
        timed(test_bank_stdio)
        timed(test_code_keys)
        timed(test_client_surface)
        timed(test_planning)
        timed(test_style_drums)
        timed(test_techstep_moods)
        timed(test_break_centre)
        timed(test_break_room)
        timed(test_top_end)
        timed(test_halftime_air)
        timed(test_boxy_room)
        timed(test_dj_model)
        timed(test_variety)
        timed(test_shot_takes)
        timed(test_hand_over_shots)
        timed(test_double_drop_and_builds)
        timed(test_hand_over_levels)
        clip = timed(test_offline_engine)
        timed(test_speed, clip)
        timed(test_part_writing)
        timed(test_crackle_and_drone)
        timed(test_drone_bus_and_kick_tails)
        timed(test_sub_and_bass_bars)
        timed(test_low_octave_and_pad_roots)
        timed(test_pads_beside_breaks)
        timed(test_bass_lines_and_kick)
        timed(test_low_notes_per_note_and_track)
        timed(test_lines_and_progressions_across_tracks)
        timed(test_ride_and_maracas)
        timed(test_levels)
        timed(test_ride_gate_and_fresh)
        timed(test_glue_downbeat)
        timed(test_bus_edges)
        timed(test_lead_peaks)
        timed(test_lead_held_notes)
        timed(test_rhodes_width)
        timed(test_drum_pulses)
        timed(test_pulse_in_step)
        timed(test_engine_faults)
        timed(test_engine_lookahead)
        timed(test_lead_margin)
        timed(test_heap_hand_back)
        timed(test_live_client)
        timed(test_client_recovery)
        timed(test_audio_words)
        timed(test_audio_process_faults)
        timed(test_player_replaced)
        timed(test_server_back_in_a_round)
        timed(test_flapping_player)
        timed(test_pauses_start_short)
        timed(test_player_pipe)
        timed(test_picture_after_new_player)
    finally:
        _TMP.cleanup()
        cache = "a fresh sound cache" if _FRESH_BANK else "the sound cache of JUNGLEKIT_BANK_DIR"
        print("  times: " + ", ".join(times))
        print(f"  total run time: {time.perf_counter() - began:.1f} s with {cache}", flush=True)
    print("ALL audio_check TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
