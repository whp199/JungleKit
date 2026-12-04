# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audio engine: the signal path as one object, the live audio process, and offline rendering.

    Composer  ->  Renderer  ->  Feed  ->  Desk  ->  PCM            (see composer.py, render.py)
       plans      bar packs     blocks    master     s16le 48 kHz stereo

``JungleEngine`` owns that path. Pulled synchronously (``render_block``) it is the offline
renderer behind ``render_wav`` / ``render_audio_array`` and the tests: same seed, same samples.

Live, the engine runs in a forked child process (``audio_main``) so that nothing the terminal UI
does can stall the sound:

* the main thread writes 1024-frame blocks to a system player (paplay, pw-cat, pacat, aplay, sox,
  ffplay, mpv; AAudio on Android) without ever blocking, applies fader / mute messages at once and
  sends one ``Telemetry`` per block back to the UI;
* a render thread composes and renders the next bar shortly before it is needed, so key presses
  that change the music (style, tempo, fills) are heard at the next bar line;
* bank worker processes render instrument phrases ahead of time.

The render thread never waits for a sound longer than the audio that is already rendered lasts: a
sound that is not ready by then is left out of the bar and joins a later one, a hit with its next
turn and a sustained sound in mid-course as soon as it is there (see ``Bank.deadline``, ``_Late``).
A break that is not ready when its bar is planned is left out of the bar with every note chopped from
it (``Composer.missed``); that is counted and logged as well.

If rendering ever falls behind, the output fades to silence and back instead of stuttering. Such a
gap is counted and logged, and when one lasts the UI is told that there is no sound, and told again
when the sound is back.
"""
from __future__ import annotations

import dataclasses
import math
import multiprocessing as mp
import os
import queue
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import wave
from collections import Counter, deque
from typing import Any, Callable, Mapping, Optional

import numpy as np

from ..telemetry import Telemetry
from .bank import Bank, Spec
from .core import BLOCK, SR
from .render import NSTEMS, STEMS, BarPlan, Desk, Dither, Feed, Marks, Meter, Pack, Renderer

BACKENDS = [
    ("aaudio", None),
    ("paplay", [
        "paplay", "--raw", "--format=s16le", f"--rate={SR}", "--channels=2",
        "--latency-msec=70", "--client-name=JungleKit", "--stream-name=JungleKit",
    ]),
    ("pw-cat", [
        "pw-cat", "--playback", "--raw", "--format", "s16", "--rate", str(SR),
        "--channels", "2", "--latency", "70ms", "-",
    ]),
    ("pacat", [
        "pacat", "--playback", "--raw", "--format=s16le", f"--rate={SR}",
        "--channels=2", "--latency-msec=70", "--client-name=JungleKit",
    ]),
    ("aplay", [
        "aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(SR),
        "-c", "2", "--buffer-time=120000",
    ]),
    ("sox", [
        "play", "-q", "-t", "raw", "-r", str(SR), "-e", "signed",
        "-b", "16", "-c", "2", "-",
    ]),
    ("ffplay", [
        "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-f", "s16le",
        "-ar", str(SR), "-ch_layout", "stereo", "-i", "-",
    ]),
    ("mpv", [
        "mpv", "--no-video", "--no-terminal", "--no-config", "--really-quiet",
        "--cache=no", "--audio-buffer=0.08", "--demuxer=rawaudio",
        f"--demuxer-rawaudio-rate={SR}", "--demuxer-rawaudio-channels=2",
        "--demuxer-rawaudio-format=s16le", "-",
    ]),
]

STALL_SECS = 5.0               # a player that takes no audio for this long is replaced
HEALTHY_SECS = 60.0            # a player that ran this long before it failed has not let us down
PLAYER_TRIES = 3               # early exits or stalls after which a player is not started again
FIRST_WAIT_SECS = 6.0          # the first bar may wait this long for its sounds: nothing plays yet
BREAK_FIRST_WORKERS = 3        # with this many workers, one builds the first break while the rest build the first bar
LATE_BARS = 16                 # a sustained sound that was not ready when it was due may come in this much later
LATE_MIN = 0.4                 # ... if at least this many seconds of it are left to play
LATE_FADE = {"pad": 0.6, "fx": 0.6, "lead": 0.25, "bass": 0.05}    # seconds over which it comes in then, by stem
DRY_SECS = 2.0                # silence in mid-set after which the UI is told that there is no sound
START_SECS = 20.0              # ... and silence from the start after which it is told the same
LIVE_CACHE_MB = 400.0          # sounds the live engine keeps in memory: this much or a tenth of the RAM
WAV_FADE_IN = 0.002            # seconds: takes the click off an export that starts in mid-note
WAV_MAX_BLOCKS = (0xFFFFFFFF - 36) // (BLOCK * 4)
WAV_MAX_SECONDS = WAV_MAX_BLOCKS * BLOCK / SR
TELEMETRY_DELAY = 4            # blocks a Telemetry waits so the picture lands with the sound
LAYER_KEYS = STEMS


def default_workers() -> int:
    """Bank worker processes for a live or offline engine on this machine: one for every processor
    that this process may use except one, which is the render thread's; six at most."""
    n = 0
    try:
        n = os.process_cpu_count() or 0
    except AttributeError:
        pass
    if n <= 0:
        try:
            n = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            n = 0
    if n <= 0:
        n = os.cpu_count() or 2
    return max(1, min(6, n - 1))


def _live_cache_mb() -> float:
    """Budget of the live engine's sound memory: a tenth of the machine's RAM, ``LIVE_CACHE_MB`` at most."""
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        ram = 0
    if ram <= 0:
        ram = 4 << 30
    return min(LIVE_CACHE_MB, 0.10 * ram / 1e6)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


class _Late:
    """Sustained sounds that were not ready when they were due (live only).

    A pad chord, a bass line or an atmosphere lasts for many bars and is placed once, in the bar
    where it starts. When the bank does not have it by that bar's deadline the renderer leaves it
    out, and it would stay out until its next start, long after the workers have delivered it.
    This list keeps such events and puts each into the first bar that finds its sound ready: from
    the point it would have reached by then, with a fade-in. The drum stems need none of this:
    their hits and the slices of a break are placed anew in every bar."""

    def __init__(self, renderer: Renderer, bank: Bank) -> None:
        self.renderer = renderer
        self.bank = bank
        self.waiting: list[tuple] = []      # (event, absolute sample of its onset, bar it was due in)
        self.entered = 0                    # events brought in late so far
        renderer.left_out = []              # from now on the renderer lists the events it leaves out

    def bring_in(self, plan: BarPlan, bar: int) -> BarPlan:
        """The plan of the bar that is rendered next, with the waiting events added whose sounds
        have arrived by now."""
        self.renderer.left_out.clear()
        if not self.waiting:
            return plan
        bank, pos = self.bank, self.renderer.pos
        bank.pump()
        extra, keep = [], []
        for item in self.waiting:
            ev, start, due = item
            key = ev.src.key
            gone = max(0.0, (pos - start) / SR)             # seconds since it was due
            if bar - due > LATE_BARS or key in bank.failed or (ev.dur > 0.0 and ev.dur - gone < LATE_MIN):
                continue
            if key not in bank.mem:
                keep.append(item)
                continue
            x = bank.get(ev.src, wait=False)
            if isinstance(x, dict):
                x = x.get(ev.part)
            if not isinstance(x, np.ndarray):
                continue
            speed = ev.speed if ev.speed > 0.0 else 1.0
            offset = ev.offset + gone * speed
            left = (x.shape[-1] / SR - offset) / speed      # seconds of it still to come
            if ev.dur > 0.0:
                left = min(left, ev.dur - gone)
            if left < LATE_MIN:
                continue
            fade = max(ev.fade_in - gone, min(0.25 * left, LATE_FADE[ev.stem]))
            extra.append(dataclasses.replace(ev, beat=0.0, nudge=0.0, offset=offset, fade_in=fade,
                                             dur=ev.dur - gone if ev.dur > 0.0 else 0.0))
        self.waiting = keep
        if not extra:
            return plan
        self.entered += len(extra)
        return dataclasses.replace(plan, events=[*plan.events, *extra])

    def note(self, plan: BarPlan, pos: int, bar: int) -> None:
        """Take over what the renderer has left out of the bar it has just rendered (the bar began
        at sample ``pos``): everything that goes on beyond the bar."""
        out = self.renderer.left_out
        if not out:
            return
        spb = 60.0 / float(plan.bpm)
        for ev in out:
            if (ev.stem not in LATE_FADE or not isinstance(ev.src, Spec) or ev.choke or ev.reverse
                    or ev.src.key in self.bank.failed):
                continue
            at = ev.beat * spb + ev.nudge
            if ev.dur > 0.0 and at + ev.dur < 4.0 * spb + LATE_MIN:
                continue                                    # over with this bar
            self.waiting.append((ev, pos + int(round(at * SR)), bar))
        out.clear()
        del self.waiting[:-256]


# ----------------------------------------------------------------------------- engine

class JungleEngine:
    """The whole signal path. Synchronous by default; ``start_thread()`` makes it live."""

    def __init__(self, genre: str = "jungle", variant: int = 0, bpm: Optional[float] = None,
                 volumes: Optional[Mapping[str, float]] = None, master: float = 0.82,
                 muted: bool = False, seed: int = 42, workers: int = 0, start: Any = None):
        from .composer import Composer
        self.bank = Bank(workers=workers, log=_log).start()
        self.composer = Composer(seed=seed, genre=genre, variant=variant, bpm=bpm, start=start, bank=self.bank)
        self.renderer = Renderer(self.bank)
        self.feed = Feed()
        self.desk = Desk(volumes, master, muted)
        self.meter = Meter()
        self.dither = Dither()
        self.bars = 0
        self.underruns = 0          # times the feed ran dry in mid-set
        self.not_ready = 0          # sounds a bar was planned without, bar by bar: they were not ready in time
        self.bad_blocks = 0         # blocks that did not come out of the desk as numbers
        self._unready: dict[str, int] = {}      # key -> bar of the sounds named in the log as not ready
        self._peeked = False                    # the next two bars were read from the composer's own table
        self.render_times: deque[float] = deque(maxlen=16)    # work per bar, s (without waiting for sounds)
        self._marks: Marks | None = None                      # of the bar rendered last
        self._bpm = 0.0                                       # its tempo
        self._trying = 0.0                                    # tempo of a bar that is planned but not rendered yet
        # live mode
        self._thread: threading.Thread | None = None
        self._stop = False
        self._packs: queue.SimpleQueue = queue.SimpleQueue()
        self._ctl: deque = deque()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._queued = 0            # frames rendered but not yet handed to the feed
        self._lead = 0              # frames buffered in the feed (published by the writer)
        self._started = False       # first pack has reached the writer
        self._fade_in = True
        self._dry = False           # the feed has nothing to play ...
        self._dry_at = 0.0          # ... since this moment
        self._live_at = 0.0         # when the render thread was started
        self._fails = 0
        self._failing: str | None = None    # rendering raises bar after bar
        self._behind: str | None = None     # the feed has been dry for too long
        self._late: _Late | None = None     # sustained sounds that were not ready in their bar

    @property
    def error(self) -> str | None:
        """What keeps the engine from sounding right now, in words for the UI (None: nothing)."""
        return self._failing or self._behind

    # -- control
    def apply(self, msg) -> None:
        """Apply one control message ``(kind, *args)``. Unknown or malformed messages are ignored."""
        try:
            kind = msg[0]
            if kind == "vol":
                if math.isfinite(float(msg[2])):
                    self.desk.set_volume(str(msg[1]), float(msg[2]))
            elif kind == "master":
                if math.isfinite(float(msg[1])):
                    self.desk.set_master(float(msg[1]))
            elif kind == "mute":
                self.desk.set_muted(bool(msg[1]))
            elif kind in ("genre", "bpm", "fill", "event"):
                if self._thread is not None:
                    self._ctl.append(msg)
                    self._wake.set()
                else:
                    self._compose_ctl(msg)
        except Exception:
            pass

    def _compose_ctl(self, msg) -> None:
        kind = msg[0]
        c = self.composer
        if kind == "genre":
            c.set_genre(str(msg[1]), int(msg[2]) if len(msg) > 2 else 0)
        elif kind == "bpm":
            v = msg[1]
            if v is None or not isinstance(v, float) or math.isfinite(v):
                c.set_bpm(v)
        elif kind == "fill":
            c.fill(str(msg[1]) if len(msg) > 1 else "fill")
        elif kind == "event":
            c.event(str(msg[1]), **(msg[2] if len(msg) > 2 and isinstance(msg[2], dict) else {}))

    def trigger_fill(self, kind: str = "fill") -> None:
        self.apply(("fill", kind))

    # -- rendering
    def render_next(self) -> Pack:
        """Compose and render the next bar."""
        t0 = time.perf_counter()
        waited = self.bank.waited
        c = self.composer
        specs = c.upcoming()
        soon = self._next_two()
        if self.bars == 0:
            try:
                soon = self._opening() + soon
            except Exception:
                pass                    # a composer that cannot say: the bars' own order
        self.bank.request(soon, soon=True)                  # what plays next goes before the warm-up for later
        self.bank.request(specs)
        plan = c.plan()
        self._planned_without(plan.bar, getattr(c, "missed", ()))
        self._trying = float(plan.bpm)
        late, pos = self._late, self.renderer.pos
        if late is not None:
            plan = late.bring_in(plan, self.bars)
        pack = self._sound(self.renderer.render(plan))
        if late is not None:
            late.note(plan, pos, self.bars)
        self.bars += 1
        self._marks, self._bpm, self._trying = pack.marks, pack.bpm, 0.0
        self.render_times.append(time.perf_counter() - t0 - (self.bank.waited - waited))
        return pack

    def _opening(self) -> list:
        """What the set's first bar asks for before anything else, nothing being built yet: the beds the
        set opens on, then the break its first drums are chopped from, which takes the longest to
        build. The first bar waits for its own sounds, though, and behind the break they would wait
        about as long as the break takes: with too few workers to spare one for it, they go before it."""
        c = self.composer
        *beds, brk = [sp for sp in c.opening() if isinstance(sp, Spec)]
        if self.bank.n_workers >= BREAK_FIRST_WORKERS:
            return [*beds, brk]
        return [*beds, *c.upcoming(bars=1), brk]

    def _next_two(self) -> list:
        """The sounds of the next two bars, nearest first, as the composer's look-ahead has them."""
        c = self.composer
        try:
            return [sp for sp in c.upcoming(bars=2) if isinstance(sp, Spec)]
        except Exception:
            pass
        # a composer that cannot name them by itself: its own look-ahead table is read instead
        if not self._peeked:
            self._peeked = True
            _log("the composer does not name the sounds of the next two bars: reading its look-ahead table")
        out: list = []
        try:
            for g in (c.bar, c.bar + 1):
                planned = c._ahead.get(g)
                if planned:
                    out.extend(sp for sp in planned[1] if isinstance(sp, Spec))
        except Exception:
            return []           # a composer that keeps no such list: everything is asked for in one order
        return out

    def _planned_without(self, bar: int, specs) -> None:
        """Count the sounds that bar ``bar`` was planned without because they were not ready yet, and
        name them in the log. Each is named once, in the first bar it is missing; while it stays
        missing it is only counted, and once it has arrived it is named again should it ever be late
        again. A sound that failed to build is the bank's to report, and is not counted here."""
        bank = self.bank
        for key in [k for k in self._unready if k in bank.mem]:
            del self._unready[key]
        fresh: list[str] = []
        for sp in specs:
            if not isinstance(sp, Spec) or sp.key in bank.failed:
                continue
            self.not_ready += 1
            if sp.key not in self._unready:
                self._unready[sp.key] = bar
                fresh.append(sp.fn)
        while len(self._unready) > 256:
            del self._unready[next(iter(self._unready))]
        if fresh:
            names = ", ".join(fn if k == 1 else f"{fn} x{k}" for fn, k in Counter(fresh).items())
            _log(f"bar {bar}: {len(fresh)} sound{'s' if len(fresh) > 1 else ''} not ready when planned ({names})")

    def _sound(self, pack: Pack) -> Pack:
        """See that a rendered bar holds numbers only. One sample that is not a number would stay in
        the filters behind its stem for good, so the buses of such a stem are thrown away (the
        renderer makes new ones for the next bar) and the bar is played without the bad samples."""
        if np.isfinite(pack.stems).all():
            return pack
        buses = self.renderer.buses
        for si in range(pack.stems.shape[0]):
            if not np.isfinite(pack.stems[si]).all():
                for key in [k for k in buses if k[1] == si]:
                    del buses[key]
                _log(f"bar {pack.bar}: the {STEMS[si]} stem did not come out as numbers; its buses start afresh")
        np.nan_to_num(pack.stems, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return pack

    def _silent_pack(self) -> Pack:
        """The bar to play when composing or rendering a bar has failed: nothing new in it, but what
        was sounding rings on and every clock moves on by one bar at the tempo of the bar before.

        An empty plan goes through the renderer like any other bar, at the tempo of the bar that
        failed if that had got as far as the renderer (so that it has the same length). Buses that
        the failed attempt has already moved past the bar line sit that out, and should the empty
        bar fail as well, a bar of zeros is returned. Either way every ring ends up at the new bar
        line."""
        r = self.renderer
        bpm, self._trying = self._trying or self._bpm, 0.0
        if not bpm > 0.0:
            try:
                bpm = float(self.composer.describe()["bpm"])
            except Exception:
                bpm = 0.0
        if not (math.isfinite(bpm) and 40.0 <= bpm <= 400.0):
            bpm = 170.0
        marks = Marks()
        if self._marks is not None:         # the visuals keep the track's name, with nothing playing
            marks = dataclasses.replace(self._marks, kicks=[], snares=[], hats=[], slices=[], bass=[],
                                        lead=[], fx=[], layers=(), full=False, lift=0.0, under=0.0)

        def moved(b) -> bool:
            return any(ring is not None and ring.pos > r.pos for ring in (b.dry, b.sp, b.ec))

        pack = None
        ahead = {k: b for k, b in r.buses.items() if moved(b)}
        for k in ahead:
            del r.buses[k]
        try:
            pack = self._sound(r.render(BarPlan(self.bars, bpm, [], marks, {}, [])))
        except Exception:
            _log("an empty bar failed as well:\n" + traceback.format_exc())
        finally:
            r.buses.update(ahead)
        if pack is None:
            n = r.bar_len(bpm)
            r.pos += n
            r._exact += 240.0 / bpm * SR
            pack = Pack(self.bars, bpm, n, np.zeros((NSTEMS, 2, n), dtype=np.float32), marks)
        for b in r.buses.values():
            for ring in (b.dry, b.sp, b.ec):
                if ring is not None and ring.pos < r.pos:
                    if ring.silent():
                        ring.skip(r.pos - ring.pos)
                    else:
                        ring.take(r.pos - ring.pos)
        return pack

    def _block(self, r) -> tuple[np.ndarray, Telemetry]:
        stems, hits, pack, phase = r
        marks = pack.marks if pack is not None else None
        desk = self.desk
        # a drum hit is not shown while the faders of the stems that carry it are shut (see Meter)
        self.meter.open = np.maximum(desk.gain, desk.target) > 1e-3
        mix, out = desk.process(stems, full=bool(marks is not None and marks.full),
                                lift=float(marks.lift) if marks is not None else 0.0,
                                under=float(marks.under) if marks is not None else 0.0)
        if not (np.isfinite(mix).all() and np.isfinite(out).all()):
            # the master chain has lost its footing: start it afresh and play one silent block
            self.bad_blocks += 1
            if self.bad_blocks <= 3 or self.bad_blocks % 100 == 0:
                _log(f"a block did not come out of the desk as numbers (#{self.bad_blocks}): the desk starts afresh")
            desk.reset()
            mix = np.zeros((2, stems.shape[2]))
            out = mix.copy()
            self._fade_in = True
        telem = self.meter.update(mix, desk.levels, hits, pack, phase, self.feed.bars_done)
        return out, telem

    def render_block(self) -> tuple[np.ndarray, Telemetry]:
        """Next block, rendering bars as needed (offline use): ((2, BLOCK) float64, Telemetry)."""
        while True:
            r = self.feed.read(BLOCK)
            if r is not None:
                return self._block(r)
            self.feed.push(self.render_next())

    # -- live
    def start_thread(self) -> None:
        if self._thread is None:
            self.composer.live = True       # sounds that are not built yet are left out, never waited for
            self._late = _Late(self.renderer, self.bank)
            self.bank.limit_memory(_live_cache_mb())
            self.bank.in_worker = self._let_go
            self._live_at = time.monotonic()
            self.bank.deadline = self._live_at + FIRST_WAIT_SECS
            self._thread = threading.Thread(target=self._render_loop, name="junglekit-render", daemon=True)
            self._thread.start()

    def _let_go(self) -> None:
        """Runs in a bank worker that was forked while the engine plays: drop the engine's audio
        buffers there, so that the worker does not keep a second copy of them in memory."""
        self.renderer.buses.clear()
        self.feed = None
        self._packs = None

    def _target_lead(self) -> int:
        """How much audio should still be queued when the next bar starts rendering."""
        worst = max(self.render_times) if self.render_times else 0.25
        return int(SR * min(1.6, max(0.45, 2.5 * worst + 0.2)))

    def _render_loop(self) -> None:
        while not self._stop:
            while self._ctl:
                try:
                    self._compose_ctl(self._ctl.popleft())
                except Exception:
                    _log("control message failed:\n" + traceback.format_exc())
            with self._lock:
                lead = self._lead + self._queued
            if lead > self._target_lead():
                self._wake.wait(0.02)
                self._wake.clear()
                try:
                    self.bank.pump()
                except Exception:
                    pass
                continue
            # The bank waits for a sound only as long as the audio that is already rendered lasts,
            # less the time this bar will take to render. With nothing rendered yet at the start
            # there is no feed to run dry, and the first bar gets a generous wait of its own.
            now = time.monotonic()
            if lead <= 0 and not self._started:
                self.bank.deadline = max(now, self._live_at + FIRST_WAIT_SECS)
            else:
                work = max(self.render_times, default=0.25)
                self.bank.deadline = now + max(0.0, lead / SR - 1.5 * work - 0.1)
            if self._stop:
                break
            try:
                pack = self.render_next()
                self._fails = 0
                self._failing = None
            except Exception:
                if self._stop:
                    break
                self._fails += 1
                _log("render failed:\n" + traceback.format_exc())
                if self._fails >= 8:
                    self._failing = "audio engine keeps failing (see audio.log)"
                    time.sleep(0.5)
                pack = self._silent_pack()
            with self._lock:
                self._queued += pack.n
            self._packs.put(pack)

    def live_block(self) -> tuple[bytes, Telemetry | None]:
        """Next block for the player; never blocks. Silence (and no telemetry) while nothing is ready."""
        while True:
            try:
                pack = self._packs.get_nowait()
            except queue.Empty:
                break
            self.feed.push(pack)
            with self._lock:                # one step for the render thread, which adds the two up
                self._queued -= pack.n
                self._lead += pack.n
        r = self.feed.read(BLOCK)
        now = time.monotonic()
        if r is None:
            if not self._dry:
                self._dry, self._dry_at = True, now
                if self._started:
                    self.underruns += 1
                    _log(f"underrun #{self.underruns} (render {max(self.render_times, default=0.0) * 1e3:.0f} ms worst)")
            elif self._behind is None:
                if self._started and now - self._dry_at > DRY_SECS:
                    self._behind = "rendering cannot keep up (see audio.log)"
                elif not self._started and self._live_at > 0.0 and now - self._live_at > START_SECS:
                    self._behind = "the first bar is not ready yet (see audio.log)"
                if self._behind is not None:
                    _log(f"no sound: {self._behind}")
            self._fade_in = True
            with self._lock:
                self._lead = self.feed.buffered()
            self._wake.set()
            return bytes(BLOCK * 4), None
        if self._dry:
            self._dry = False
            if self._started:
                _log(f"sound is back after {now - self._dry_at:.2f} s without")
        self._behind = None
        self._started = True
        out, telem = self._block(r)
        left = self.feed.buffered()
        with self._lock:
            self._lead = left
            dry_next = left < BLOCK and self._queued == 0
        if self._fade_in:
            out = out * np.linspace(0.0, 1.0, out.shape[1])
            self._fade_in = False
        if dry_next:                      # nothing behind this block: leave it gently
            out = out * np.linspace(1.0, 0.0, out.shape[1])
            self._fade_in = True
        self._wake.set()
        return self.dither.to_pcm(out), telem

    def close(self) -> None:
        self._stop = True
        t = self._thread
        if t is not None:
            self.bank.deadline = 0.0        # a bar that waits for a sound gives up at once
            self._wake.set()
            t.join(1.0)
            self._thread = None
        try:
            self.bank.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------- player sinks

def _close_player(proc, grace: float = 0.3) -> None:
    if proc is None:
        return
    for stop in (proc.terminate, proc.kill):
        try:
            stop()
            proc.wait(timeout=grace)
            break
        except Exception:
            pass
    try:
        proc.stdin.close()
    except Exception:
        pass


class _PipeSink:
    """Subprocess player reading raw s16le 48 kHz stereo PCM from stdin."""

    def __init__(self, proc):
        self.proc = proc
        self.fd = proc.stdin.fileno()

    def write(self, data) -> int:
        try:
            return os.write(self.fd, data)
        except BlockingIOError:
            return 0
        except OSError:
            return -1

    def wait(self, conn, timeout: float = 0.08) -> None:
        try:
            select.select([conn], [self.proc.stdin], [], timeout)
        except (OSError, ValueError):
            pass

    def close(self) -> None:
        _close_player(self.proc)
        self.proc = None


def _is_android() -> bool:
    from .aaudio import is_android
    return is_android()


def _open_aaudio():
    from .aaudio import open_stream
    return open_stream(sr=SR, channels=2, block=BLOCK)


_strikes: dict[str, int] = {}       # in the audio process: how often each player has let us down


def _open_backend(preferred: Optional[str] = None):
    """Start a player: ``(sink, name)``, or ``(None, None)`` when no player is left to try.

    The players are tried in their usual order, except that those which have exited early or
    stalled before (``_strikes``) come after the others, and not at all after ``PLAYER_TRIES``
    such failures. A player that exits right after its start has failed once more."""
    order = BACKENDS
    if preferred and preferred != "auto":
        order = [b for b in BACKENDS if b[0] == preferred] + [b for b in BACKENDS if b[0] != preferred]
    for name, cmd in sorted(order, key=lambda b: _strikes.get(b[0], 0)):
        if _strikes.get(name, 0) >= PLAYER_TRIES:
            continue
        if name == "aaudio":
            if preferred != "aaudio" and not _is_android():
                continue
            sink = _open_aaudio()
            if sink is not None:
                return sink, name
            continue
        if not shutil.which(cmd[0]):
            continue
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            continue
        fd = proc.stdin.fileno()
        try:
            import fcntl
            fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, BLOCK * 4 * 2)
        except (OSError, AttributeError, ImportError):
            pass
        os.set_blocking(fd, False)
        try:
            os.write(fd, bytes(BLOCK * 4 * 2))
        except BlockingIOError:
            pass
        except OSError:
            _close_player(proc)
            _strikes[name] = _strikes.get(name, 0) + 1
            continue
        time.sleep(0.22)
        if proc.poll() is None:
            return _PipeSink(proc), name
        _close_player(proc)
        _strikes[name] = _strikes.get(name, 0) + 1
    return None, None


def _no_player() -> str:
    """Why there is no player, for the UI."""
    if _strikes:
        return "no audio player keeps running (tried " + ", ".join(sorted(_strikes)) + ")"
    if _is_android():
        return "AAudio unavailable and no player found (try: pkg install pulseaudio or mpv)"
    return "no audio player found (install pulseaudio-utils/pipewire, alsa-utils, sox or mpv)"


def _log_path() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    d = os.path.join(base, "junglekit")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "audio.log")


def _tell(conn, msg: tuple, wait: float = 0.0) -> bool:
    """Send to the UI without holding up the audio: False if the pipe has no room within ``wait``
    seconds (the caller offers a word that matters again; telemetry is simply dropped)."""
    try:
        if select.select([], [conn], [], wait)[1]:
            conn.send(msg)
            return True
    except (OSError, ValueError):
        pass
    return False


def audio_main(conn, init: dict, backend: str = "auto", ui_conn=None) -> None:
    """Entry point of the forked audio child process."""
    if ui_conn is not None:
        ui_conn.close()
    ppid0 = init.get("ppid") or os.getppid()
    try:
        path = _log_path()
        try:
            if os.path.getsize(path) > 2_000_000:
                os.replace(path, path + ".1")
        except OSError:
            pass
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
    except OSError:
        pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))

    engine: Optional[JungleEngine] = None
    sink = None
    try:
        engine = JungleEngine(
            genre=init.get("genre", "jungle"),
            variant=init.get("variant", 0),
            bpm=init.get("bpm"),
            volumes=init.get("volumes"),
            master=init.get("master", 0.82),
            muted=bool(init.get("muted", False)),
            seed=init.get("seed", 42),
            workers=int(init.get("workers", default_workers())),
        )
    except Exception as exc:
        _log("engine init failed:\n" + traceback.format_exc())
        _tell(conn, ("error", f"audio engine init failed: {exc}"), 1.0)
        return

    try:
        engine.start_thread()               # start composing while the player opens
        _strikes.clear()
        sink, name = _open_backend(backend)
        if sink is None:
            _tell(conn, ("error", _no_player()), 1.0)
            return

        started = last_io = time.monotonic()
        pending: Any = b""
        held: deque = deque()
        told: tuple | None = None           # the last word the UI has taken about the sound
        note: str | None = None             # a player's failure that is being dealt with
        while True:
            while conn.poll():
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    return
                if not isinstance(msg, tuple) or not msg:
                    continue
                if msg[0] == "quit":
                    return
                engine.apply(msg)

            if os.getppid() != ppid0:
                return
            # Whether there is sound, and through which player, is offered to the UI again on every
            # round until the pipe has taken it; only telemetry may be dropped.
            fault = engine.error or note
            word = ("error", fault) if fault else ("ready", name)
            if word != told and _tell(conn, word):
                told = word

            if not pending:
                pcm, telem = engine.live_block()
                pending = memoryview(pcm)
                if telem is not None:
                    held.append(telem)
                    if len(held) > TELEMETRY_DELAY:
                        _tell(conn, ("telemetry", held.popleft()))

            n = sink.write(pending)
            now = time.monotonic()
            if n > 0:
                pending = pending[n:]
                last_io = now
                note = None
                continue
            if n == 0 and now - last_io < STALL_SECS:
                sink.wait(conn, 0.05)
                continue

            # The player died or stalled: replace it. One that had served well for a while is started
            # again; one that fails early is remembered, and the next on the list gets its turn.
            sink.close()
            sink = None
            pending = b""
            lived = last_io - started
            note = f"{name} stopped taking audio - restarting" if n == 0 else f"{name} exited - restarting"
            _log(f"player {name} {'stalled' if n == 0 else 'exited'} after {lived:.1f} s")
            if lived >= HEALTHY_SECS:
                _strikes.pop(name, None)
            else:
                _strikes[name] = _strikes.get(name, 0) + 1
            time.sleep(0.15)
            sink, name = _open_backend(backend)
            if sink is None:
                time.sleep(0.30)
                sink, name = _open_backend(backend)
            if sink is None:
                _log("no player left to try: " + ", ".join(f"{k} failed {v}x" for k, v in sorted(_strikes.items())))
                _tell(conn, ("error", _no_player()), 1.0)
                return
            started = last_io = time.monotonic()
    finally:
        if sink is not None:
            sink.close()
        if engine is not None:
            engine.close()


# ----------------------------------------------------------------------------- UI-side handle

class AudioClient:
    """Non-blocking UI-side handle to the audio process."""

    def __init__(self, genre: str = "jungle", variant: int = 0, bpm: Optional[float] = None,
                 volumes: Optional[Mapping[str, float]] = None, master: float = 0.82,
                 muted: bool = False, backend: str = "auto", enabled: bool = True,
                 seed: Optional[int] = None, **_ignored: Any):
        from .styles import get_style, hold_tempo
        style, var = get_style(genre, variant)
        self.enabled = bool(enabled)
        self.genre = style.key
        self.variant = var.index
        self.bpm: Optional[float] = hold_tempo(bpm)
        self.volumes: dict[str, float] = dict(style.volumes)
        if volumes:
            for k, v in volumes.items():
                if k in LAYER_KEYS and math.isfinite(float(v)):
                    self.volumes[k] = max(0.0, min(1.0, float(v)))
        self.master = max(0.0, min(1.0, float(master))) if math.isfinite(float(master)) else 0.82
        self.muted = bool(muted)
        self.backend = backend
        self.seed: Optional[int] = None if seed is None else int(seed)   # None: a new set on every start
        self._backend_name: Optional[str] = None
        self._error: Optional[str] = None
        self.status: str = "off" if not self.enabled else "starting"
        self.last_telemetry: Optional[Telemetry] = None
        self.conn = None
        self.proc = None
        self._unsent: dict[Any, tuple] = {}
        self._closing = False               # stop() is taking the audio process down

    @property
    def backend_name(self) -> Optional[str]:
        return self._backend_name

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def active(self) -> bool:
        return self.status == "on"

    # -- process lifecycle
    def start(self) -> None:
        """Start the audio process. Does nothing while one is running; after ``stop()``, or after
        the process has died, it starts a new one."""
        if not self.enabled:
            return
        if self.proc is not None:
            if self.proc.is_alive():
                return
            self._lost()                    # it died and nobody has looked since
        ctx = mp.get_context("fork")
        parent, child = ctx.Pipe()
        init = {
            "genre": self.genre, "variant": self.variant, "bpm": self.bpm,
            "volumes": dict(self.volumes), "master": self.master, "muted": self.muted,
            "seed": (int(time.time()) & 0xFFFFFF) if self.seed is None else self.seed, "ppid": os.getpid(),
        }
        self._error = None
        self._backend_name = None
        self.status = "starting"
        self._unsent.clear()
        self.proc = ctx.Process(target=audio_main, args=(child, init, self.backend, parent),
                                daemon=True, name="junglekit-audio")
        self.proc.start()
        child.close()
        self.conn = parent

    def stop(self) -> None:
        self._closing = True
        try:
            self._send("quit")
            if self.proc is not None:
                self._reap(1.5)
            if self.conn is not None:
                try:
                    self.conn.close()
                except Exception:
                    pass
                self.conn = None
            self._unsent.clear()
        finally:
            self._closing = False
        if self.status != "off":
            self.status = "stopped"

    def _reap(self, patience: float) -> None:
        """Wait for the audio process to end, help it along if it does not, and forget it."""
        proc, self.proc = self.proc, None
        try:
            proc.join(timeout=patience)
            for kill in (proc.terminate, proc.kill):
                if not proc.is_alive():
                    break
                kill()
                proc.join(timeout=1.0)
        except Exception:
            pass

    def poll_telemetry(self) -> Optional[Telemetry]:
        """Drain pipe messages and return the newest Telemetry of this drain (or None)."""
        if not self.conn:
            return None
        latest: Optional[Telemetry] = None
        try:
            while self.conn.poll():
                msg = self.conn.recv()
                kind = msg[0]
                if kind == "telemetry":
                    latest = msg[1]
                    self.last_telemetry = latest
                elif kind == "ready":
                    self.status = "on"
                    self._backend_name = msg[1]
                    self._error = None
                elif kind == "error":
                    self._error = str(msg[1])
                    self.status = "error: " + self._error
            if self.proc is not None and not self.proc.is_alive():
                self._lost()                # gone without the pipe saying so
        except (EOFError, OSError):
            self._lost()
        except AssertionError:
            pass                            # polled from another process than the one that started it
        if self._unsent:
            self._flush()
        return latest

    poll = poll_telemetry

    def _lost(self) -> None:
        """The pipe to the audio process is gone. Unless ``stop()`` is doing that, the process has
        died: say so (its own last word stands, if it had one) and clear the way for ``start()``."""
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
        self._unsent.clear()
        if self._closing:
            if not self.status.startswith("error"):
                self.status = "stopped"
            return
        if self.proc is not None:
            self._reap(1.0)
        if self._error is None:
            self._error = "the audio process stopped (see audio.log)"
        self.status = "error: " + self._error

    def _send(self, *msg: Any) -> None:
        if not self.conn:
            return
        if msg[0] in ("event", "fill"):
            self._flush(msg)
        else:
            key = msg[:2] if msg[0] == "vol" else msg[:1]
            self._unsent[key] = msg
            self._flush()

    def _flush(self, one_shot: Optional[tuple] = None) -> None:
        if not self.conn:
            return

        def room() -> bool:
            return bool(select.select([], [self.conn], [], 0)[1])

        try:
            while self._unsent and room():
                self.conn.send(self._unsent.pop(next(iter(self._unsent))))
            if one_shot is not None and not self._unsent and room():
                self.conn.send(one_shot)
        except (OSError, ValueError):
            self._lost()

    # -- musical controls
    def set_genre(self, genre: str, variant: int = 0) -> None:
        """Steer the set towards a style and mood: the next track is written in it and mixed in within
        about half a minute."""
        from .styles import get_style
        style, var = get_style(genre, variant)
        self.genre = style.key
        self.variant = var.index
        self._send("genre", self.genre, self.variant)

    def set_bpm(self, bpm: Optional[float]) -> None:
        """Hold the tempo at ``bpm``; ``None`` or 0 lets each track choose its own."""
        if bpm is None or not bpm:
            self.bpm = None
            self._send("bpm", 0.0)
        elif math.isfinite(bpm):
            from .styles import hold_tempo
            self.bpm = hold_tempo(bpm)
            self._send("bpm", self.bpm or 0.0)

    def set_layer_volume(self, layer: str, val: float) -> None:
        if layer in LAYER_KEYS and math.isfinite(val):
            v = round(max(0.0, min(1.0, float(val))), 3)
            self.volumes[layer] = v
            self._send("vol", layer, v)

    def set_master(self, val: float) -> None:
        if math.isfinite(val):
            self.master = round(max(0.0, min(1.0, float(val))), 3)
            self._send("master", self.master)

    def set_muted(self, muted: bool) -> None:
        self.muted = bool(muted)
        self._send("mute", self.muted)

    def trigger_fill(self, kind: str = "fill") -> None:
        self._send("fill", str(kind))

    def send_event(self, event: str, **kw: Any) -> None:
        self._send("event", str(event), kw)


# ----------------------------------------------------------------------------- offline rendering

def render_audio_array(seconds: float = 8.0, genre: str = "jungle", variant: int = 0,
                       bpm: Optional[float] = None, seed: int = 42,
                       volumes: Optional[Mapping[str, float]] = None, master: float = 1.0,
                       start: Any = None, workers: Optional[int] = None,
                       **_ignored: Any) -> tuple[np.ndarray, list]:
    """Deterministically render ``seconds`` of audio: ((2, N) float32, one Telemetry per block).

    ``start`` picks where in the set to begin: ``None`` = the top of the first track's intro,
    ``"drop"`` = its first drop, or a bar number.
    """
    sec = max(0.05, float(seconds))
    n_samples = int(round(sec * SR))
    n_blocks = int(math.ceil(n_samples / BLOCK))
    engine = JungleEngine(genre=genre, variant=variant, bpm=bpm, volumes=volumes, master=master,
                          muted=False, seed=seed, start=start,
                          workers=default_workers() if workers is None else workers)
    chunks: list[np.ndarray] = []
    telems: list = []
    try:
        for _ in range(n_blocks):
            blk, tel = engine.render_block()
            chunks.append(blk.astype(np.float32))
            telems.append(tel)
    finally:
        engine.close()
    return np.concatenate(chunks, axis=1)[:, :n_samples], telems


def render_wav(path: str, genre: str = "jungle", variant: int = 0, minutes: float = 1.0,
               bpm: Optional[float] = None, seed: int = 42,
               volumes: Optional[Mapping[str, float]] = None, master: float = 1.0,
               progress_cb: Optional[Callable[[float], None]] = None,
               seconds: Optional[float] = None, start: Any = None,
               workers: Optional[int] = None) -> str:
    """Render the stream to a 48 kHz 16-bit stereo WAV file (see ``render_audio_array``).

    The file holds exactly ``round(seconds * 48000)`` frames. Its first two milliseconds fade in
    (a start in mid-note does not click, and the first hit keeps its attack) and its end fades out
    over a tenth of the length, four seconds at most."""
    total_sec = float(seconds) if seconds is not None else float(minutes) * 60.0
    if not math.isfinite(total_sec) or total_sec <= 0.0:
        raise ValueError(f"Export duration must be positive, got {total_sec!r}")
    if total_sec * SR / BLOCK > WAV_MAX_BLOCKS + 1e-6:
        m = int(WAV_MAX_SECONDS // 60)
        raise ValueError(f"WAV files are limited to {m // 60} h {m % 60} min of 48 kHz stereo audio")
    total = max(1, min(int(round(total_sec * SR)), WAV_MAX_BLOCKS * BLOCK))      # frames in the file
    nblocks = int(math.ceil(total / BLOCK))
    engine = JungleEngine(genre=genre, variant=variant, bpm=bpm, volumes=volumes, master=master,
                          muted=False, seed=seed, start=start,
                          workers=default_workers() if workers is None else workers)
    fade_in = min(int(WAV_FADE_IN * SR), total // 10)
    fade_out = min(int(min(4.0, total_sec * 0.1) * SR), total // 5)
    dither = Dither(seed=7)
    try:
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            for i in range(nblocks):
                blk, _ = engine.render_block()
                at = i * BLOCK                               # frame number of the block's first sample
                if at + BLOCK > total:
                    blk = blk[:, :total - at]
                k = blk.shape[1]
                if at < fade_in:
                    m = min(k, fade_in - at)
                    blk = blk.copy()
                    blk[:, :m] *= (np.arange(at, at + m) + 1.0) / (fade_in + 1.0)
                if at + k > total - fade_out:
                    j = max(0, total - fade_out - at)
                    blk = blk.copy()
                    blk[:, j:] *= (total - 1.0 - np.arange(at + j, at + k)) / fade_out
                wf.writeframes(dither.to_pcm(blk))
                if progress_cb is not None and (i % 25 == 0 or i == nblocks - 1):
                    progress_cb((i + 1) / nblocks)
    finally:
        engine.close()
    return str(path)
