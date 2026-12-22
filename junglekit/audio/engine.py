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
from .bank import Bank, Spec, _trimmer
from .core import BLOCK, SR
from .render import NSTEMS, STEMS, BarPlan, Desk, Dither, Feed, Marks, Meter, Pack, Renderer

BACKENDS = [
    ("aaudio", None),
    ("winmm", None),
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

STALL_SECS = 3.0               # a player that takes no audio for this long is replaced
STALL_NOTE_SECS = 1.0          # ... and the UI hears of it after this long
SETTLED_SECS = 0.5             # audio a player has to take before a note about a failure goes away
RESET_SECS = 10.0              # ... and before the pauses between rounds of tries start short again
HEALTHY_SECS = 60.0            # a player that ran this long before it failed has not let us down
PLAYER_TRIES = 3               # early exits or stalls after which a player is tried only when no other plays
RETRY_SECS = (0.5, 1.0, 2.0, 5.0, 10.0)    # pauses between rounds of trying every player while none plays
GIVE_UP_SECS = 60.0            # ... and how long that goes on before the audio process gives up
WAITING = "waiting for the sound server (see audio.log)"
FIRST_WAIT_SECS = 6.0          # the first bar may wait this long for its sounds: nothing plays yet
KNOWN_BARS = 16                # bars rendered before their times are trusted to say how long the next one may take
FULL_BAR = 0.25                # s: what a full bar may take to render while the workers are busy (see _worst)
BREAK_FIRST_WORKERS = 3        # with this many workers, one builds the first break while the rest build the first bar
LATE_BARS = 16                 # a sustained sound that was not ready when it was due may come in this much later
LATE_MIN = 0.4                 # ... if at least this many seconds of it are left to play
LATE_FADE = {"pad": 0.6, "fx": 0.6, "lead": 0.25, "bass": 0.05}    # seconds over which it comes in then, by stem
DRY_SECS = 2.0                # silence in mid-set after which the UI is told that there is no sound
START_SECS = 20.0              # ... and silence from the start after which it is told the same
LIVE_CACHE_MB = 400.0          # sounds the live engine keeps in memory: this much or a tenth of the RAM
TRIM_SECS = 30.0               # how often the live engine hands its heap's free memory back (see _hand_back)
WAV_FADE_IN = 0.002            # seconds: takes the click off an export that starts in mid-note
WAV_MAX_BLOCKS = (0xFFFFFFFF - 36) // (BLOCK * 4)
WAV_MAX_SECONDS = WAV_MAX_BLOCKS * BLOCK / SR
TELEMETRY_DELAY = 4            # blocks a Telemetry waits so the picture lands with the sound (AAudio; see _PipeSink)
# Blocks a player's pipe is asked to hold (the system may make it larger or smaller: see _PipeSink). With the player's
# own 70 ms that is about a quarter of a second of sound in hand, which carries the music over a moment when a busy
# machine keeps the audio process from running; a fader move is heard that much later.
PIPE_BLOCKS = 8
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

    def note(self, plan: BarPlan, pos: int, bar: int) -> set:
        """Take over what the renderer has left out of the bar it has just rendered (the bar began
        at sample ``pos``): everything that goes on beyond the bar. Returns the keys of the sounds
        taken over."""
        out = self.renderer.left_out
        if not out:
            return set()
        spb = 60.0 / float(plan.bpm)
        taken = set()
        for ev in out:
            if (ev.stem not in LATE_FADE or not isinstance(ev.src, Spec) or ev.choke or ev.reverse
                    or ev.src.key in self.bank.failed):
                continue
            at = ev.beat * spb + ev.nudge
            if ev.dur > 0.0 and at + ev.dur < 4.0 * spb + LATE_MIN:
                continue                                    # over with this bar
            self.waiting.append((ev, pos + int(round(at * SR)), bar))
            taken.add(ev.src.key)
        out.clear()
        del self.waiting[:-256]
        return taken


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
        self.render_times: deque[float] = deque(maxlen=KNOWN_BARS)    # work per bar, s (without waiting for sounds)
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
        self._trim: Optional[Callable] = None     # the C library's malloc_trim (live, where there is one)
        self._trim_at = 0.0                 # ... and when it is called next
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
            # what the bar was rendered without is read before _Late takes over the sustained part of
            # it: the drum hits it drops would otherwise go unnamed
            out = list(self.renderer.left_out)
            taken = late.note(plan, pos, self.bars)
            if out:
                self._rendered_without(plan.bar, out, taken)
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

    def _rendered_without(self, bar: int, events: list, late: set) -> None:
        """Name in the log the sounds that bar ``bar`` was rendered without because they were not
        ready by its deadline, the way ``_planned_without`` names those of the plan: each once, in
        the first bar it is missing. Those in ``late`` go on beyond the bar and come in late if they
        arrive while enough of them is left to play. A sound that failed to build is the bank's to report."""
        bank = self.bank
        for key in [k for k in self._unready if k in bank.mem]:
            del self._unready[key]
        fresh: list[str] = []
        coming = 0
        for ev in events:
            sp = ev.src
            if not isinstance(sp, Spec) or sp.key in bank.failed or sp.key in self._unready:
                continue
            self._unready[sp.key] = bar
            fresh.append(sp.fn)
            coming += sp.key in late
        while len(self._unready) > 256:
            del self._unready[next(iter(self._unready))]
        if fresh:
            names = ", ".join(fn if k == 1 else f"{fn} x{k}" for fn, k in Counter(fresh).items())
            _log(f"bar {bar}: {len(fresh)} sound{'s' if len(fresh) > 1 else ''} not ready when rendered ({names})"
                 + (f"; {coming} may still come in late" if coming else ""))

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
                                        lead=[], fx=[], layers=(), full=False, lift=0.0, under=0.0, fresh=False)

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
                                under=float(marks.under) if marks is not None else 0.0,
                                fresh=bool(marks is not None and marks.fresh))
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
            self._trim, self._trim_at = _trimmer(), self._live_at + TRIM_SECS
            self._thread = threading.Thread(target=self._render_loop, name="junglekit-render", daemon=True)
            self._thread.start()

    def _let_go(self) -> None:
        """Runs in a bank worker that was forked while the engine plays: drop the engine's audio
        buffers there, so that the worker does not keep a second copy of them in memory."""
        self.renderer.buses.clear()
        self.feed = None
        self._packs = None

    def _handing_over(self) -> bool:
        """Is the bar that is rendered next part of a hand-over from one track to the next? The composer plans its
        hand-overs bars ahead, so this is known before the first of those bars is rendered; a composer that cannot
        say is answered by the bar rendered last."""
        c = self.composer
        try:
            return c._trans_at(c.bar) is not None
        except Exception:
            return self._marks is not None and bool(self._marks.mix_title)

    def _worst(self) -> float:
        """The longest a bar has taken to render lately, in seconds: what the lead and the bank's deadline plan for.

        It is never less than FULL_BAR where the bars behind it say too little about the bar ahead: until KNOWN_BARS
        bars have been rendered, for the first bars of a set are often its sparsest and a fuller one that follows can
        take several times as long while the workers are still building the set's sounds; and while two tracks are
        handed over, for those bars render both decks with their filter sweeps and cost two or three times a usual
        bar, which is when a burst of load elsewhere on the machine does the most harm."""
        worst = max(self.render_times, default=FULL_BAR)
        if len(self.render_times) < KNOWN_BARS or self._handing_over():
            worst = max(worst, FULL_BAR)
        return worst

    def _target_lead(self) -> int:
        """How much audio should still be queued when the next bar starts rendering."""
        return int(SR * min(1.6, max(0.45, 2.5 * self._worst() + 0.2)))

    def _hand_back(self, now: float) -> None:
        """Every ``TRIM_SECS``, while the render thread waits for the next bar, hand the free memory of malloc's heap
        back to the system (live, where the C library has malloc_trim).

        The live engine keeps its sounds in memory for minutes and lets them go in another order than they came in. In
        the heap the holes they leave are seldom the size of the next sound, and malloc keeps them for later rather than
        handing them back: over a long set the audio process grows by hundreds of MB while the sounds it holds stay
        within their budget. A trim takes a few milliseconds, which the render thread has while it waits; the bank's
        workers do the same after every build."""
        if self._trim is None or now < self._trim_at:
            return
        self._trim_at = now + TRIM_SECS
        try:
            self._trim(0)
        except Exception:
            self._trim = None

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
                self._hand_back(time.monotonic())
                continue
            # The bank waits for a sound only as long as the audio that is already rendered lasts,
            # less the time this bar will take to render. With nothing rendered yet at the start
            # there is no feed to run dry, and the first bar gets a generous wait of its own.
            now = time.monotonic()
            if lead <= 0 and not self._started:
                self.bank.deadline = max(now, self._live_at + FIRST_WAIT_SECS)
            else:
                self.bank.deadline = now + max(0.0, lead / SR - 1.5 * self._worst() - 0.1)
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

    def __init__(self, proc, blocks: int = 0):
        self.proc = proc
        self.fd = proc.stdin.fileno()
        # blocks a Telemetry waits: the pipe is kept nearly full, then the player's 70 ms. The pipe holds ``blocks``
        # (0: not known), as the system made it: it rounds a size up to a power of two pages, and gives a user who
        # holds many pipes small ones that may not grow
        self.delay = (blocks or PIPE_BLOCKS) + 2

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


def _is_windows() -> bool:
    from .winmm import is_windows
    return is_windows()


def _open_winmm():
    from .winmm import open_stream
    return open_stream(sr=SR, channels=2, block=BLOCK)


_strikes: dict[str, int] = {}       # in the audio process: how often each player has let us down
_why: dict[str, str] = {}           # ... and why each player that the last try passed over did not play
NOT_FOUND = "not on PATH"


def _ended(code: Optional[int]) -> str:
    """How a process ended, in words for the log: ``code 1``, ``signal 9`` (``returncode`` < 0)."""
    if code is None:
        return "no exit status"
    return f"signal {-code}" if code < 0 else f"code {code}"


def _open_backend(preferred: Optional[str] = None, every: bool = False):
    """Start a player: ``(sink, name)``, or ``(None, None)`` when no player is left to try.

    The players are tried in their usual order, except that those which have exited early or
    stalled before (``_strikes``) come after the others, and after ``PLAYER_TRIES`` such failures
    only in a round that tries ``every`` player. A player that exits right after its start has
    failed once more. Why each player tried before the one returned did not play is in ``_why``,
    with its exit status: that tells a missing sound server from a missing player."""
    _why.clear()
    order = BACKENDS
    if preferred and preferred != "auto":
        order = [b for b in BACKENDS if b[0] == preferred] + [b for b in BACKENDS if b[0] != preferred]
    for name, cmd in sorted(order, key=lambda b: _strikes.get(b[0], 0)):
        if _strikes.get(name, 0) >= PLAYER_TRIES and not every:
            _why[name] = f"left out after {_strikes[name]} failures"
            continue
        if name == "aaudio":
            if preferred != "aaudio" and not _is_android():
                continue
            sink = _open_aaudio()
            if sink is not None:
                return sink, name
            _why[name] = "could not be opened"
            continue
        if name == "winmm":
            if preferred != "winmm" and not _is_windows():
                continue
            sink = _open_winmm()
            if sink is not None:
                return sink, name
            _why[name] = "could not be opened"
            continue
        if not shutil.which(cmd[0]):
            _why[name] = NOT_FOUND
            continue
        try:
            popen_kw = {"start_new_session": True} if sys.platform != "win32" else {}
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, **popen_kw)
        except OSError as exc:
            _why[name] = f"could not be started ({exc.strerror or exc})"
            continue
        fd = proc.stdin.fileno()
        blocks = 0                          # blocks the pipe holds as the system made it (0: not known)
        try:
            import fcntl
            try:
                fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, BLOCK * 4 * PIPE_BLOCKS)
            finally:
                blocks = fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ) // (BLOCK * 4)
        except (OSError, AttributeError, ImportError):
            pass
        if hasattr(os, "set_blocking"):
            try:
                os.set_blocking(fd, False)
            except OSError:
                pass
        try:
            # half of the pipe starts as silence, which a player that takes a burst of audio at its start takes first
            # rather than as much of the audio the render thread holds in hand. The cost: a player that starts reading
            # only a while after its start (as one may whose sound server is coming back, or one that takes over from
            # a player that stalled) plays that silence before the music, 85 ms of it; a pipe full of silence spared
            # a burst 85 ms more of the audio in hand and cost 171 ms
            os.write(fd, bytes(BLOCK * 4 * ((blocks or PIPE_BLOCKS) // 2)))
        except BlockingIOError:
            pass
        except OSError:
            try:
                code = proc.wait(timeout=0.1)       # the pipe broke: the player is on its way out
            except Exception:
                code = proc.poll()
            _close_player(proc)
            _strikes[name] = _strikes.get(name, 0) + 1
            _why[name] = f"write failed ({_ended(code)})"
            continue
        time.sleep(0.22)
        code = proc.poll()
        if code is None:
            return _PipeSink(proc, blocks), name
        _close_player(proc)
        _strikes[name] = _strikes.get(name, 0) + 1
        _why[name] = f"exited at once ({_ended(code)})"
    return None, None


def _failures() -> str:
    """What the last try found about the players that are there and did not play, for the log ("" when
    it found none such: players that are not installed are no news)."""
    return ", ".join(f"{name} {why}" for name, why in _why.items() if why != NOT_FOUND)


def _refused() -> bool:
    """Did the last try start a player that would not play? When every player that is there does that
    at once, the sound server is away; one that is only left out for failing before is not news."""
    return any(why != NOT_FOUND and not why.startswith("left out") for why in _why.values())


def _installed(preferred: Optional[str] = None) -> bool:
    """Is there anything to play through: AAudio on Android, WinMM on Windows, or a player on PATH?"""
    if preferred == "aaudio" or _is_android():
        return True
    if preferred == "winmm" or _is_windows():
        return True
    return any(cmd is not None and shutil.which(cmd[0]) for _, cmd in BACKENDS)


def _no_player() -> tuple[str, str]:
    """Why there is nothing to play through: (for the UI, for the log). The boot screen's row holds 47
    characters, so the UI's word points to the log, which names the players and what to install."""
    names = ", ".join(cmd[0] for _, cmd in BACKENDS if cmd is not None)
    if _is_android():
        return ("no AAudio and no audio player (see audio.log)",
                f"no audio player: AAudio could not be opened and none of {names} is on PATH"
                " (try: pkg install pulseaudio or mpv)")
    if _is_windows():
        return ("no Windows audio device (see audio.log)",
                "no audio player: Windows waveOut (winmm) could not be opened — check your audio output device")
    return ("no audio player found (see audio.log)",
            f"no audio player: none of {names} is on PATH (install one: pulseaudio-utils or pipewire,"
            " alsa-utils, sox, ffmpeg or mpv)")


def _server_mark() -> tuple:
    """The sockets of the sound servers (PipeWire, PulseAudio) as they are now. A server that comes
    back makes its socket anew, so a change here is the moment to try the players again."""
    if sys.platform == "win32" or not hasattr(os, "getuid"):
        return ()
    run = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    mark = []
    for sock in ("pipewire-0", os.path.join("pulse", "native")):
        try:
            st = os.stat(os.path.join(run, sock))
            mark.append((st.st_ino, st.st_ctime_ns))
        except OSError:
            mark.append(None)
    return tuple(mark)


def _log_path() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    d = os.path.join(base, "junglekit")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "audio.log")


def _ui_log(msg: str) -> None:
    """A line in audio.log from the UI's side: what the audio process could not write itself."""
    try:
        with open(_log_path(), "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    except OSError:
        pass


def _tell(conn, msg: tuple, wait: float = 0.0) -> bool:
    """Send to the UI without holding up the audio: False if the pipe has no room within ``wait``
    seconds (the caller offers a word that matters again; telemetry is simply dropped)."""
    try:
        if sys.platform == "win32":
            conn.send(msg)
            return True
        if select.select([], [conn], [], wait)[1]:
            conn.send(msg)
            return True
    except (OSError, ValueError):
        pass
    return False


def audio_main(conn, init: dict, backend: str = "auto", ui_conn=None) -> None:
    """Entry point of the forked audio child process.

    A player that dies or stalls is replaced by the next one. When none will play (the sound server
    is away: it restarts, crashed, or the machine is waking up), all of them are tried again in rounds
    further and further apart while the engine and the set wait where they were, for ``GIVE_UP_SECS``
    before the process gives up. Every failure is named in audio.log with the players' exit status;
    the UI is told in words that fit the boot screen's row and point to the log."""
    if ui_conn is not None:
        ui_conn.close()
    ppid0 = init.get("ppid") or os.getppid()
    log_file = None
    try:
        path = _log_path()
        try:
            if os.path.getsize(path) > 2_000_000:
                os.replace(path, path + ".1")
        except OSError:
            pass
        if sys.platform == "win32":
            log_file = open(path, "a", encoding="utf-8", buffering=1)
            sys.stdout = log_file
            sys.stderr = log_file
        else:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            devnull = os.open(os.devnull, os.O_RDONLY)
            os.dup2(devnull, 0)
    except OSError:
        pass
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    except (ValueError, OSError):
        pass

    if not _installed(backend):
        # nothing to play through: said before an engine and its workers are started for nothing
        word, why = _no_player()
        _log(why)
        _tell(conn, ("error", word), 1.0)
        return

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
    except Exception:
        _log("engine init failed:\n" + traceback.format_exc())
        _tell(conn, ("error", "audio engine failed to start (see audio.log)"), 1.0)
        return

    try:
        engine.start_thread()               # start composing while the player opens
        _strikes.clear()
        # The sound servers' sockets are read before the players are tried, never after a try that failed: a
        # server that comes back while they are tried has made its socket anew since, and the next round is at once.
        mark = _server_mark()
        sink, name = _open_backend(backend)
        now = time.monotonic()
        started = last_io = seen_at = now   # seen_at: when this loop last came round to the player
        fed = 0                             # bytes the player has taken since the note went up, or since its start
        pending: Any = b""
        held: deque = deque()
        told: tuple = ("starting", None)    # the last word the UI has taken about the sound
        note: str | None = None             # a player's failure that is being dealt with
        down = 0.0                          # since when no player plays (0.0: one does)
        tries = 0                           # tries of the players since then
        # tries that found no player since one last played for RESET_SECS, or since a sound server came back: the
        # pause before the next round grows with them. A new outage counts again from the players that stopped soon
        # after their start, not from the last outage's tries: a short drop-out after a long one is short again.
        rounds = 0
        short = 0                           # players in a row that stopped within RESET_SECS of their start
        away = False                        # a round found the server away since a player played for RESET_SECS
        retry_at = 0.0
        if sink is None:
            down, tries, rounds, note, away = now, 1, 1, WAITING, True
            retry_at = now + RETRY_SECS[0]
            _log(f"no audio player plays: {_failures() or _no_player()[1]}; trying again in {RETRY_SECS[0]:g} s")
        elif _failures():
            _log(f"{_failures()}: playing through {name}")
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
            # round until the pipe has taken it; only telemetry may be dropped. A player is named only
            # once the first bar is on its way to it: until then the UI says that audio is starting.
            fault = engine.error or note
            word = ("error", fault) if fault else ("ready", name) if engine._started else ("starting", None)
            if word != told and _tell(conn, word):
                told = word

            if sink is None:
                # No player plays: all of them are tried again when the next round is due, or at once
                # when a sound server has come back. Nothing takes blocks from the engine meanwhile, so
                # its render thread idles at its lead and the set waits where it was.
                now = time.monotonic()
                seen = _server_mark()
                if now < retry_at and seen == mark:
                    try:
                        if sys.platform == "win32":
                            conn.poll(min(0.1, retry_at - now))
                        else:
                            select.select([conn], [], [], min(0.1, retry_at - now))
                    except (OSError, ValueError):
                        time.sleep(0.05)
                    continue
                if seen != mark:
                    rounds = 0                      # a server on its way back may need a moment: short pauses again
                mark = seen
                sink, name = _open_backend(backend, every=True)
                now = time.monotonic()
                if sink is None:
                    tries += 1
                    rounds += 1
                    if _refused():
                        note, away = WAITING, True
                    if now - down >= GIVE_UP_SECS:
                        _log(f"no audio player has played for {now - down:.0f} s ({tries} tries, the last: "
                             f"{_failures() or _no_player()[1]}): giving up")
                        _tell(conn, ("error", "no audio player keeps running (see audio.log)"), 1.0)
                        return
                    pause = RETRY_SECS[min(rounds, len(RETRY_SECS)) - 1]
                    retry_at = now + pause
                    _log(f"try {tries}: {_failures() or _no_player()[1]}; trying again in {pause:g} s")
                    continue
                # before the first bar has reached a player, nothing has played yet to play again
                _log(f"{name} plays{' again' if engine._started else ''} after {now - down:.1f} s without a player"
                     + (f" ({_failures()})" if _failures() else ""))
                down = 0.0
                started = last_io = now
                fed = 0
                engine._fade_in = True              # the set comes back in rather than with a step
                continue

            if not pending:
                pcm, telem = engine.live_block()
                pending = memoryview(pcm)
                if telem is not None:
                    held.append(telem)
                    # a new player's pipe may hold less than the last one's: what is held beyond its wait goes at once
                    delay = getattr(sink, "delay", TELEMETRY_DELAY)
                    while len(held) > delay:
                        _tell(conn, ("telemetry", held.popleft()))

            n = sink.write(pending)
            now = time.monotonic()
            if now - seen_at >= STALL_NOTE_SECS:
                last_io = now               # this process stood still itself (it was stopped): not the player's doing
            seen_at = now
            if n > 0:
                if now - last_io >= STALL_NOTE_SECS:
                    _log(f"player {name} took no audio for {now - last_io:.1f} s")
                pending = pending[n:]
                last_io = now
                fed += n
                # a note stays until the player has taken some audio: one that goes on failing at
                # once would otherwise never let the UI see it
                if note is not None and fed >= SETTLED_SECS * SR * 4:
                    note = None
                # the pauses between rounds start short again only once a player has kept playing: one that
                # dies a moment after each start would otherwise be tried again every second or so for good
                if (rounds or away) and fed >= RESET_SECS * SR * 4:
                    rounds, away = 0, False
                continue
            if n == 0 and now - last_io < STALL_SECS:
                if note is None and now - last_io >= STALL_NOTE_SECS:
                    note, fed = f"{name} is not taking audio", 0
                sink.wait(conn, 0.05)
                continue

            # The player died or stalled: replace it. One that had served well for a while is started
            # again; one that fails early is remembered, and the next on the list gets its turn.
            proc = getattr(sink, "proc", None)
            code = None
            if proc is not None:
                try:
                    # a pipe that broke was closed by a player on its way out: its exit status follows at once
                    code = proc.wait(timeout=0.1) if n < 0 else proc.poll()
                except Exception:
                    code = proc.poll()
            sink.close()
            sink = None
            pending = b""
            lived = last_io - started
            note, fed = (f"{name} stopped taking audio - restarting" if n == 0 else f"{name} exited - restarting"), 0
            _log(f"player {name} " + (f"stalled after {lived:.1f} s" if n == 0
                                      else f"exited ({_ended(code)}) after {lived:.1f} s"))
            if lived >= HEALTHY_SECS:
                _strikes.pop(name, None)
            else:
                _strikes[name] = _strikes.get(name, 0) + 1
            short = short + 1 if lived < RESET_SECS else 0
            time.sleep(0.15)
            mark = _server_mark()
            sink, name = _open_backend(backend)
            now = time.monotonic()
            if sink is None:
                # a new outage starts with short pauses, unless players keep stopping soon after their start
                down, tries, rounds = now, 1, min(rounds, short) + 1
                # every player may be left out for failing before: when a round found the server away a moment
                # ago, that is what the UI hears now rather than after the first pause
                if _refused() or away:
                    note = WAITING
                pause = RETRY_SECS[min(rounds, len(RETRY_SECS)) - 1]
                retry_at = now + pause
                _log(f"no audio player plays: {_failures() or _no_player()[1]}; trying again in {pause:g} s")
                continue
            if _failures():
                _log(f"{_failures()}: playing through {name}")
            started = last_io = now
            engine._fade_in = True                  # the new stream comes in rather than with a step
    finally:
        if sink is not None:
            sink.close()
        if engine is not None:
            engine.close()
        if log_file is not None:
            try:
                log_file.close()
            except OSError:
                pass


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
        self._drawn: Optional[int] = None   # the set number drawn for the last start, when none was given
        self._backend_name: Optional[str] = None
        self._error: Optional[str] = None
        self.status: str = "off" if not self.enabled else "starting"
        self.last_telemetry: Optional[Telemetry] = None
        self.conn = None
        self.proc = None
        self._unsent: dict[Any, tuple] = {}
        self._closing = False               # stop() is taking the audio process down
        self._died = False                  # the last audio process died (rather than being stopped)
        self._stale = False                 # the word shown is about the process before this one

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
        the process has died, it starts a new one.

        After a death the new process plays the same set again from its opening, and the word about
        the death stands until the new one has sound or a word of its own: a start that fails again
        does not flash 'starting' between two errors."""
        if not self.enabled:
            return
        if self.proc is not None:
            if self.proc.is_alive():
                return
            self._lost()                    # it died and nobody has looked since
        again = self._died
        if self.seed is None and not (again and self._drawn is not None):
            self._drawn = int(time.time()) & 0xFFFFFF
        if again:
            # a set that has been heard begins anew from its opening: there is no picking it up mid-way
            _ui_log("the audio process is started again" + (": the set begins anew from its opening"
                                                            if self.last_telemetry is not None else ""))
        use_spawn = sys.platform == "win32" or "fork" not in mp.get_all_start_methods()
        ctx = mp.get_context("spawn" if use_spawn else "fork")
        parent, child = ctx.Pipe()
        init = {
            "genre": self.genre, "variant": self.variant, "bpm": self.bpm,
            "volumes": dict(self.volumes), "master": self.master, "muted": self.muted,
            "seed": self._drawn if self.seed is None else self.seed, "ppid": os.getpid(),
        }
        if not again:
            self._error = None
        self._stale = self._error is not None
        self._died = False
        self._backend_name = None
        self.status = "error: " + self._error if self._stale else "starting"
        self._unsent.clear()
        proc = ctx.Process(target=audio_main, args=(child, init, self.backend, None if use_spawn else parent),
                           daemon=True, name="junglekit-audio")
        try:
            proc.start()
        except OSError as exc:
            # the system would not fork it (short of memory, say): this counts as a death, so the next
            # start is a start again
            for end in (parent, child):
                end.close()
            _ui_log(f"the audio process could not be started: {exc}")
            self._error = "audio process could not start (see audio.log)"
            self._died, self._stale = True, False
            self.status = "error: " + self._error
            return
        self.proc = proc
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
        self._died = self._stale = False
        if self.status != "off":
            self.status = "stopped"

    def _reap(self, patience: float) -> Optional[int]:
        """Wait for the audio process to end, help it along if it does not, and forget it. Returns
        its exit code (negative: the signal that ended it), or None when it had to be helped."""
        proc, self.proc = self.proc, None
        try:
            proc.join(timeout=patience)
            if not proc.is_alive():
                return proc.exitcode
            for kill in (proc.terminate, proc.kill):
                if not proc.is_alive():
                    break
                kill()
                proc.join(timeout=1.0)
        except Exception:
            pass
        return None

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
                    self._stale = False
                elif kind == "error":
                    self._error = str(msg[1])
                    self.status = "error: " + self._error
                    self._stale = False
                elif kind == "starting":            # a fault before the first bar is over; no sound yet
                    self.status = "starting"
                    self._backend_name = None
                    self._error = None
                    self._stale = False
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
        died: say so and clear the way for ``start()``. A process that was killed, or ended with an
        error, cannot write that to audio.log itself, so it is written from here; one that ended
        on its own after a last word (it gave up on the players) leaves that word standing."""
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
        code = self._reap(1.0) if self.proc is not None else None
        word = None
        if code is not None and code < 0:
            try:
                name = signal.Signals(-code).name
            except ValueError:
                name = "an unknown signal"
            sigkill = getattr(signal, "SIGKILL", None)
            oom = ", as the system does when it runs out of memory" if sigkill is not None and -code == sigkill else ""
            _ui_log(f"the audio process was killed by signal {-code} ({name}{oom})")
            word = f"audio process killed (signal {-code}, see audio.log)"
        elif code:
            _ui_log(f"the audio process ended with exit code {code}")
            word = f"audio process exited (code {code}, see audio.log)"
        elif self._error is None or self._stale:
            _ui_log("the audio process ended without saying why")
        if word is not None or self._error is None or self._stale:
            self._error = word or "the audio process stopped (see audio.log)"
        self._stale = False
        self._died = True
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
            if sys.platform == "win32":
                return True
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
