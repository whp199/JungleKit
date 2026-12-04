# SPDX-License-Identifier: AGPL-3.0-or-later
"""The desk: bar-ahead stem renderer, block mixer with master chain, and meters.

    composer -> BarPlan (sounds placed on stems, automation, facts for the visuals)
             -> Renderer.render() -> Pack (seven stereo stems for one bar, sends printed)
             -> Feed (cuts packs into 1024-frame blocks)
             -> Desk (stem faders, master EQ, glue compressor, clipper, loudness ride, volume)
             -> Meter (one Telemetry per block)

The renderer works a bar at a time so that it can afford studio-grade processing (FFT convolution
reverbs and echoes, exact filters); the desk works on small blocks so that faders, mute and the
meters respond at once. Everything here is deterministic: the same plans give the same samples.

Time. A plan carries its tempo; an event's onset is ``beat`` (quarter notes from the bar line)
plus ``nudge`` seconds. Bars are laid end to end on an absolute sample clock, so sounds may ring
across bar lines for as long as they like.

Buses. Sounds are grouped by (deck, stem). A deck is one track of the set: during a transition two
decks play at once and each can be faded and filtered on its own. A bus has a dry path and two
sends ("space" = reverb, "echo" = tempo delay), each an FFT convolution with an impulse response
from the bank; send amounts are per event. Bus automation (gain ramp, kick ducking, DJ filter
sweep, bus compressor) is set per bar by the plan.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .bank import Bank, Spec
from .core import BLOCK, SR, pan_gains, read_cubic
from .filt import StreamFIR, ir_from_spec, response, svf_tv
from .fx import Compressor, Limiter

STEMS = ("breaks", "kick", "bass", "lead", "pad", "fx", "grit")
STEM_INDEX = {k: i for i, k in enumerate(STEMS)}
NSTEMS = len(STEMS)
FADER_UNITY = 0.8          # fader position that plays a stem at the composer's level
_XF = 96                   # choke cross-fade, samples (2 ms)
_LONG_FADE = SR // 4       # fades from this length on keep the power level when two sounds cross
_EDGE = 144                # a bus gain that jumps at a bar line moves this many samples (3 ms) ...
_EDGE_STEP = 1e-3          # ... when it jumps by more than this
_EDGE_FALL = (0.5 + 0.5 * np.cos(np.pi * np.arange(_EDGE) / _EDGE)).astype(np.float32)


def _ramp(n: int) -> np.ndarray:
    """Fade-in gains 0 .. 1 over ``n`` samples: a straight line for the short declicking fades, a
    quarter sine for long ones (two unrelated sounds that cross then add up to a steady level; with
    straight lines the middle of the cross-fade would sag 3 dB)."""
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return np.sin((0.5 * np.pi) * t) if n >= _LONG_FADE else t


# ----------------------------------------------------------------------------- plan

@dataclass(slots=True)
class Ev:
    """One sound placed on a stem."""
    stem: str                      # one of STEMS
    beat: float                    # onset, quarter notes from the bar line
    src: Any                       # bank Spec (or a ready float32 array)
    gain: float = 1.0              # linear
    pan: float = 0.0               # -1 .. 1
    deck: int = 0
    offset: float = 0.0            # seconds into the source
    dur: float = 0.0               # seconds to play (0 = to the end of the source)
    fade_in: float = 0.0           # seconds
    fade_out: float = 0.004        # seconds (applied when ``dur`` cuts the source short)
    speed: float = 1.0             # playback rate (2 = an octave up, twice as fast)
    reverse: bool = False
    space: float = 0.0             # reverb send, linear
    echo: float = 0.0              # echo send, linear
    part: str = "audio"            # which array of a dict-valued sound
    nudge: float = 0.0             # seconds added to the onset (feel, flams)
    choke: int = 0                 # choke group on its bus: a new sound cuts the previous one


@dataclass(slots=True)
class Bus:
    """Per-bar settings of one (deck, stem) bus."""
    gain: tuple[float, float] = (1.0, 1.0)       # linear gain at the start / end of the bar
    lp: tuple[float, float] | None = None        # low-pass sweep, Hz at start / end
    hp: tuple[float, float] | None = None        # high-pass sweep
    q: float = 0.9
    duck: float = 0.0                            # depth of ducking by ``BarPlan.duck`` triggers, 0..1
    space: Spec | None = None                    # impulse response of the reverb send
    echo: Spec | None = None                     # impulse response of the echo send
    comp: tuple | None = None                    # (thresh_db, ratio, attack_ms, release_ms, makeup_db)
    mute: tuple = ()                             # ((beat0, beat1), ...) silent spans (drop-outs); tails ring on
    peak: float | None = None                    # dBFS the dry signal's peaks are held under (_PeakGuard), None: free


@dataclass(slots=True)
class Marks:
    """What the visuals need to know about one bar (onsets in beats from the bar line)."""
    kicks: list = field(default_factory=list)      # (beat, velocity)
    snares: list = field(default_factory=list)     # (beat, velocity)
    hats: list = field(default_factory=list)       # (beat, velocity)
    slices: list = field(default_factory=list)     # (beat, source slice, speed, reversed)
    bass: list = field(default_factory=list)       # (beat, hz, velocity)
    lead: list = field(default_factory=list)       # (beat, hz, velocity)
    fx: list = field(default_factory=list)         # (beat, strength 0..1)
    slice_count: int = 16
    chord_root: int = 57
    chord_quality: str = "m9"
    section: str = ""
    section_bar: int = 0
    section_bars: int = 0
    phrase_bar: int = 0            # bar inside the current 16-bar phrase
    is_drop: bool = False
    is_breakdown: bool = False
    intensity: float = 0.5         # the composer's own energy estimate, 0..1
    chaos: float = 0.2             # edit density, 0..1
    title: str = ""
    key_name: str = ""
    track_index: int = 0
    text: str = ""                 # ready-made now-playing line
    mix_title: str = ""            # the other track while two are in the mix
    mix_in: bool = False           # True: ``mix_title`` is coming in; False: it is on its way out
    genre: str = "atmospheric"
    variant: int = 0
    layers: tuple = ()             # stems that are playing
    full: bool = False             # the bar belongs to one of its track's fullest sections (the master's loudness ride listens to these)
    lift: float = 0.0              # dB of make-up, at most, that the master may give a lighter section with drums
    under: float = 0.0             # ... and how far under the track's fullest sections it is meant to sit (LU)
    fresh: bool = False            # a full bar among the first a new track plays alone (the ride reads it afresh)


@dataclass(slots=True)
class BarPlan:
    bar: int
    bpm: float
    events: list
    marks: Marks = field(default_factory=Marks)
    buses: dict = field(default_factory=dict)      # (deck, stem name) -> Bus
    duck: list = field(default_factory=list)       # (beat, depth 0..1) ducking triggers (kicks)


@dataclass(slots=True)
class Pack:
    """One rendered bar."""
    bar: int
    bpm: float
    n: int
    stems: np.ndarray              # (7, 2, n) float32
    marks: Marks


# ----------------------------------------------------------------------------- rings

class Ring:
    """Stereo overlap-add timeline on an absolute sample clock (grows on demand)."""

    __slots__ = ("buf", "cap", "pos", "end")

    def __init__(self, pos: int = 0, cap: int = 1 << 18):
        self.buf = np.zeros((2, cap), dtype=np.float32)
        self.cap = cap
        self.pos = pos          # absolute index of the next sample to be taken
        self.end = pos          # one past the last sample written

    def silent(self) -> bool:
        return self.end <= self.pos

    def _grow(self, need: int) -> None:
        cap = self.cap
        while cap < need:
            cap *= 2
        new = np.zeros((2, cap), dtype=np.float32)
        live = max(0, self.end - self.pos)
        if live:
            i = self.pos % self.cap
            first = min(live, self.cap - i)
            j = self.pos % cap
            # unwrap old contents, then lay them at the new wrap position
            tmp = np.concatenate([self.buf[:, i:i + first], self.buf[:, :live - first]], axis=1)
            f2 = min(live, cap - j)
            new[:, j:j + f2] = tmp[:, :f2]
            if f2 < live:
                new[:, :live - f2] = tmp[:, f2:]
        self.buf = new
        self.cap = cap

    def add(self, start: int, x: np.ndarray, gl: float, gr: float) -> None:
        """Mix mono (n,) or stereo (2, n) ``x`` at absolute sample ``start`` with channel gains."""
        n = x.shape[-1]
        if start < self.pos:
            cut = self.pos - start
            if cut >= n:
                return
            x = x[..., cut:]
            start = self.pos
            n -= cut
        if n <= 0:
            return
        if start + n - self.pos > self.cap:
            self._grow(start + n - self.pos)
        i = start % self.cap
        first = min(n, self.cap - i)
        b = self.buf
        if x.ndim == 1:
            b[0, i:i + first] += x[:first] * gl
            b[1, i:i + first] += x[:first] * gr
            if first < n:
                b[0, :n - first] += x[first:] * gl
                b[1, :n - first] += x[first:] * gr
        else:
            b[0, i:i + first] += x[0, :first] * gl
            b[1, i:i + first] += x[1, :first] * gr
            if first < n:
                b[0, :n - first] += x[0, first:] * gl
                b[1, :n - first] += x[1, first:] * gr
        if start + n > self.end:
            self.end = start + n

    def head(self, n: int) -> np.ndarray:
        """A copy of the next ``n`` samples as (2, n), left where they are."""
        i = self.pos % self.cap
        first = min(n, self.cap - i)
        if first == n:
            return self.buf[:, i:i + n].copy()
        return np.concatenate([self.buf[:, i:], self.buf[:, :n - first]], axis=1)

    def take(self, n: int) -> np.ndarray:
        """Remove and return the next ``n`` samples as (2, n)."""
        i = self.pos % self.cap
        first = min(n, self.cap - i)
        if first == n:
            out = self.buf[:, i:i + n].copy()
            self.buf[:, i:i + n] = 0.0
        else:
            out = np.concatenate([self.buf[:, i:], self.buf[:, :n - first]], axis=1)
            self.buf[:, i:] = 0.0
            self.buf[:, :n - first] = 0.0
        self.pos += n
        if self.end < self.pos:
            self.end = self.pos
        return out

    def skip(self, n: int) -> None:
        self.pos += n
        if self.end < self.pos:
            self.end = self.pos


class _Voice:
    """A sound that can still be cut short by the next one in its choke group."""
    __slots__ = ("x", "start", "gl", "gr", "space", "echo", "done")

    def __init__(self, x, start, gl, gr, space, echo):
        self.x, self.start, self.gl, self.gr, self.space, self.echo = x, start, gl, gr, space, echo
        self.done = 0           # samples of x already mixed


class _Edge:
    """The first 3 ms of what a bus already holds at a bar line where its gain jumps.

    A deck that comes in on the one has been playing unheard (its bus at gain 0), and one that is
    cut on the one still rings: at the new gain from the first sample, such sounds would start or
    stop in mid-wave. They cross the line on a raised-cosine edge from the gain the bar before
    ended on, while sounds that start in the new bar get its gain from their first sample: a hit
    on the bar line keeps its attack, and one on a bus that is cut stays out."""
    __slots__ = ("dry", "sp", "ec", "at", "gain", "voices")

    def __init__(self, at: int, gain: float, voices: tuple):
        self.dry, self.sp, self.ec = Ring(at, 256), Ring(at, 256), Ring(at, 256)
        self.at = at                    # the bar line
        self.gain = gain                # where the gain of the bar before ended
        self.voices = voices            # held choke voices that began before the line


def _sliding_min(x: np.ndarray, w: int) -> np.ndarray:
    """m[i] = min(x[i : i + w]); length len(x) - w + 1."""
    m, span = x, 1
    while span * 2 <= w:
        m = np.minimum(m[:-span], m[span:])
        span *= 2
    if span < w:
        m = np.minimum(m[:-(w - span)], m[w - span:])
    return m


class _PeakGuard:
    """A look-ahead peak limiter on a bus's dry signal that adds no delay.

    The bus holds what it will play a little ahead of the bar being rendered, so the limiter reads its next
    ``AHEAD`` samples there instead of holding the signal back: every peak over the ceiling is met by a gain that
    has fallen to it over the ``AHEAD`` samples before, and that comes back up with an exponential release. Below
    the ceiling the bus passes untouched, sample for sample. Only the dry path is held: the room and the echo of a
    hit are smooth already. A sound of the next bar that starts within ``AHEAD`` samples of its line is not in the
    bus yet when the bar before is rendered; the gain then falls over what is left before the peak, at the line,
    where such a sound begins from silence.

    A held low note or chord over the ceiling crosses it on every period (or half period) of its waveform: a gain
    that came back up between those peaks would follow the waveform and add a grain of distortion to the note. So
    where the next peak over the ceiling follows within ``BRIDGE`` samples, the gain stays down between the two, at
    the smaller of their reductions; after the last one it releases at once as before, and a plucked or struck note
    keeps its body. A peak of a sound that the next bar brings is not in the bus yet, and the gap before it is not
    bridged: the gain comes back up a little and falls again, as it would without the bridge."""

    AHEAD = 64                              # samples (1.3 ms)
    BRIDGE = 960                            # samples (20 ms): two peaks a period apart down to 50 Hz, half one to 25 Hz
    LOOK = AHEAD + BRIDGE - 1               # samples of the bus read past each one
    RELEASE_MS = 40.0                       # the body of a plucked or struck note is back within a few tens of ms
    __slots__ = ("db", "ceiling", "rate", "lu", "hist", "nh", "idle")

    def __init__(self, ceiling_db: float, release_ms: float = RELEASE_MS):
        self.db = float(ceiling_db)
        self.ceiling = float(10.0 ** (ceiling_db / 20.0))
        self.rate = 1.0 / (release_ms * 0.001 * SR)      # e-folds per sample
        self.lu = -np.inf                                # log of the reduction after the last sample played
        self.hist = np.ones(self.AHEAD - 1)              # gains before smoothing, of the last samples played
        self.nh = np.zeros(self.BRIDGE - 1)              # reductions needed by the last samples played
        self.idle = True

    def gains(self, ahead: np.ndarray, n: int) -> np.ndarray | None:
        """Gains for the next ``n`` samples of the bus, from what it holds from here on (``ahead``: (2, n + LOOK - 1)).
        None: unity throughout."""
        w, h = self.AHEAD, self.BRIDGE
        m = n + w - 1
        pk = np.abs(ahead).max(axis=0).astype(np.float64)
        if self.idle and float(pk[:m].max()) <= self.ceiling:
            return None
        need = 1.0 - np.minimum(1.0, self.ceiling / np.maximum(pk, 1e-12))
        # the bridge: the largest reduction of the BRIDGE samples up to each one, then the smallest of those over the
        # BRIDGE samples from each one (a gap between two peaks shorter than BRIDGE takes the smaller of the two)
        ext = np.concatenate([self.nh, need])
        self.nh = ext[n:n + h - 1].copy()
        need = _sliding_min(-_sliding_min(-ext, h), h)[:m]
        # instant reduction, exponential release: u[t] = max(need[t], u[t-1] exp(-rate)), in logs
        ramp = self.rate * np.arange(1.0, m + 1.0)
        with np.errstate(divide="ignore"):
            lg = np.log(need) + ramp
        lu = np.maximum.accumulate(np.concatenate([[self.lu], lg]))[1:] - ramp
        self.lu = float(lu[n - 1])                       # what lies past the bar may still change
        g = np.concatenate([self.hist, 1.0 - np.exp(lu)])
        self.hist = g[n:n + w - 1].copy()
        # the lowest gain of the AHEAD samples up to each one, averaged over the AHEAD samples from each one: the
        # gain reaches every peak's own value by the peak and moves in straight lines
        cs = np.concatenate([[0.0], np.cumsum(_sliding_min(g, w))])
        out = (cs[w:w + n] - cs[:n]) / w
        self.idle = bool(self.lu < -11.5 and float(self.hist.min()) > 0.99999 and float(self.nh.max()) < 1e-5)
        return out.astype(np.float32)


class _BusState:
    __slots__ = ("dry", "sp", "ec", "fir_sp", "fir_ec", "key_sp", "key_ec", "live_sp", "live_ec",
                 "voices", "cfg", "comp", "comp_cfg", "lp_state", "hp_state", "hp_last", "comp_live", "last", "edge",
                 "guard")

    def __init__(self, pos: int):
        self.dry = Ring(pos)
        self.sp: Ring | None = None
        self.ec: Ring | None = None
        self.fir_sp: StreamFIR | None = None
        self.fir_ec: StreamFIR | None = None
        self.key_sp = ""
        self.key_ec = ""
        self.live_sp = 0        # absolute sample until which the reverb tail is still sounding
        self.live_ec = 0
        self.voices: dict[int, _Voice] = {}
        self.cfg = Bus()
        self.comp: Compressor | None = None
        self.comp_cfg: tuple | None = None
        self.comp_live = 0
        self.lp_state: np.ndarray | None = None
        self.hp_state: np.ndarray | None = None
        self.hp_last = 10.0     # cutoff the high-pass ended the last bar on
        self.last: np.ndarray | None = None      # the bus signal's last sample of the bar before (None: silence)
        self.edge: _Edge | None = None           # set while a bar whose gain jumps at its line is rendered
        self.guard: _PeakGuard | None = None     # the peak limiter of a bus whose Bus.peak is set


def _duck_shape() -> np.ndarray:
    """Gain-dip shape after a trigger: 3 ms in, 25 ms hold, exponential recovery (120 ms)."""
    n = int(0.75 * SR)
    t = np.arange(n) / SR
    att = 0.003
    hold = 0.025
    s = np.where(t < att, 0.5 - 0.5 * np.cos(np.pi * t / att),
                 np.where(t < hold, 1.0, np.exp(-(t - hold) / 0.12)))
    s *= np.clip((0.75 - t) / 0.05, 0.0, 1.0)       # reach exactly zero at the end
    return s.astype(np.float32)


_DUCK = _duck_shape()


class Renderer:
    """Turns bar plans into stem packs. One instance per stream; single-threaded."""

    def __init__(self, bank: Bank):
        self.bank = bank
        self.pos = 0                    # absolute sample index of the next bar line
        self._exact = 0.0               # same, before rounding (keeps long-run tempo exact)
        self.buses: dict[tuple[int, int], _BusState] = {}
        self._duck_carry: list[tuple[int, float]] = []   # (absolute sample, depth) of recent triggers
        self.missing = 0                # events skipped: their sound failed to build or (live) was not ready in time
        self.left_out: list | None = None   # the live engine's list of those events (None: not kept)

    # -- events
    def _segment(self, ev: Ev) -> np.ndarray | None:
        a = ev.src if isinstance(ev.src, np.ndarray) else self.bank.get(ev.src)
        if isinstance(a, dict):
            a = a.get(ev.part)
        if a is None:
            # Its builder failed, or (live) the sound was not ready by the bank's deadline for this
            # bar: the event is left out. The bank goes on building the sound for a later bar, and
            # the live engine has given the renderer a list for what is left out, so that it can
            # bring a sustained sound in when it arrives.
            self.missing += 1
            if self.left_out is not None:
                self.left_out.append(ev)
            return None
        total = a.shape[-1]
        i0 = int(round(ev.offset * SR)) if ev.offset > 0.0 else 0
        if i0 >= total:
            return None
        speed = ev.speed if ev.speed > 0.0 else 1.0
        resamp = abs(speed - 1.0) > 1e-6
        cut = False
        if ev.dur > 0.0:
            m_out = max(1, int(round(ev.dur * SR)))
            need = int(math.ceil(m_out * speed)) + 3 if resamp else m_out
            i1 = i0 + need
            if i1 < total:
                cut = True
            else:
                i1 = total
        else:
            m_out = 0
            i1 = total
        seg = a[..., i0:i1]
        if ev.reverse:
            seg = seg[..., ::-1]
        if resamp:
            m = int(seg.shape[-1] / speed)
            if m_out:
                m = min(m, m_out)
            if m <= 0:
                return None
            seg = read_cubic(seg, np.arange(m, dtype=np.float64) * speed)
            if seg.dtype != np.float32:
                seg = seg.astype(np.float32)
        elif m_out and seg.shape[-1] > m_out:
            seg = seg[..., :m_out]
        n = seg.shape[-1]
        fi = int(ev.fade_in * SR) if ev.fade_in > 0.0 else (48 if (i0 > 0 or ev.reverse) else 0)
        fo = int(ev.fade_out * SR) if (cut or ev.reverse) else 0
        fi = min(fi, n)
        fo = min(fo, n)
        if fi > 1 or fo > 1:
            seg = np.array(seg, dtype=np.float32)       # private copy
            if fi > 1:
                seg[..., :fi] *= _ramp(fi)
            if fo > 1:
                seg[..., n - fo:] *= _ramp(fo)[::-1]
        return seg

    def _bus(self, deck: int, stem: int) -> _BusState:
        b = self.buses.get((deck, stem))
        if b is None:
            b = _BusState(self.pos)
            self.buses[(deck, stem)] = b
        return b

    def _mix(self, b: _BusState, start: int, x: np.ndarray, gl: float, gr: float,
             space: float, echo: float) -> None:
        b.dry.add(start, x, gl, gr)
        if space <= 0.0 and echo <= 0.0:
            return
        gm = 0.5 * (gl + gr)
        if space > 0.0:
            # the reverb hears a half-narrowed image, so a hard-panned sound still lights up both
            # sides of the room
            if b.sp is None:
                b.sp = Ring(self.pos)
            if x.ndim == 1:
                b.sp.add(start, x, (0.5 * gl + 0.5 * gm) * space, (0.5 * gr + 0.5 * gm) * space)
            else:
                b.sp.add(start, x, gl * space, gr * space)
        if echo > 0.0:
            # the echo is fed in mono: its impulse response decides where the repeats land, which
            # is what lets a sound panned to one side answer itself from the other
            if b.ec is None:
                b.ec = Ring(self.pos)
            if x.ndim == 1:
                b.ec.add(start, x, gm * echo, gm * echo)
            else:
                b.ec.add(start, (x[0] * gl + x[1] * gr) * 0.5, echo, echo)

    def _voice_out(self, b: _BusState, v: _Voice, until: int, cut: bool) -> bool:
        """Mix a held voice up to absolute sample ``until`` (fading out there if ``cut``).
        Returns True when the voice is finished."""
        n = v.x.shape[-1]
        stop = until - v.start
        if cut:
            stop += _XF
        stop = min(n, stop)
        if stop > v.done:
            seg = v.x[..., v.done:stop]
            if cut and stop < n:
                k = min(_XF, seg.shape[-1])
                seg = np.array(seg, dtype=np.float32)
                seg[..., seg.shape[-1] - k:] *= np.linspace(1.0, 0.0, k, dtype=np.float32)
            at = v.start + v.done
            self._mix(b, at, seg, v.gl, v.gr, v.space, v.echo)
            e = b.edge
            if e is not None and v in e.voices:
                # a voice from before a bar line where the gain jumps crosses it with the edge too
                lo, hi = max(at, e.at), min(at + seg.shape[-1], e.at + _EDGE)
                if hi > lo:
                    self._mix(e, lo, seg[..., lo - at:hi - at], v.gl, v.gr, v.space, v.echo)
            v.done = stop
        return cut or v.done >= n

    # -- bar
    def bar_len(self, bpm: float) -> int:
        return int(round(self._exact + 240.0 / bpm * SR)) - self.pos

    def render(self, plan: BarPlan) -> Pack:
        bpm = float(plan.bpm)
        n = self.bar_len(bpm)
        pos = self.pos
        spb = 60.0 / bpm
        for (deck, si), b in self.buses.items():
            # where the gain jumps at this bar line (a deck that comes in on the one, a bus cut on it),
            # what the bus holds from before crosses the line on an edge (see _Edge)
            b.edge = None
            a = b.cfg.gain[1]
            if abs(plan.buses.get((deck, STEMS[si]), b.cfg).gain[0] - a) > _EDGE_STEP:
                rings = [(r, i) for i, r in enumerate((b.dry, b.sp, b.ec)) if r is not None and not r.silent()]
                if rings or b.voices:
                    e = b.edge = _Edge(pos, a, tuple(b.voices.values()))
                    for r, i in rings:
                        (e.dry, e.sp, e.ec)[i].add(pos, r.head(_EDGE), 1.0, 1.0)
        evs = sorted(plan.events, key=lambda e: e.beat * spb + e.nudge)
        for ev in evs:
            si = STEM_INDEX.get(ev.stem)
            if si is None:
                continue
            seg = self._segment(ev)
            if seg is None:
                continue
            b = self._bus(ev.deck, si)
            start = pos + int(round((ev.beat * spb + ev.nudge) * SR))
            if seg.ndim == 1:
                gl, gr = pan_gains(ev.pan)
            else:
                gl, gr = min(1.0, 1.0 - ev.pan), min(1.0, 1.0 + ev.pan)
            gl *= ev.gain
            gr *= ev.gain
            if ev.choke:
                old = b.voices.get(ev.choke)
                if old is not None:
                    self._voice_out(b, old, max(start, pos), True)
                b.voices[ev.choke] = _Voice(seg, start, gl, gr, ev.space, ev.echo)
            else:
                self._mix(b, start, seg, gl, gr, ev.space, ev.echo)
        end = pos + n
        for b in self.buses.values():
            if b.voices:
                for g in [g for g, v in b.voices.items() if self._voice_out(b, v, end, False)]:
                    del b.voices[g]

        dip = self._duck_curve(plan, pos, n, spb)
        stems = np.zeros((NSTEMS, 2, n), dtype=np.float32)
        for (deck, si), b in self.buses.items():
            cfg = plan.buses.get((deck, STEMS[si]))
            if cfg is None:
                cfg = b.cfg
            else:
                b.cfg = cfg
            out = self._run_bus(b, cfg, pos, n, dip)
            if out is not None:
                stems[si] += out
        self.pos = end
        self._exact += 240.0 / bpm * SR
        return Pack(plan.bar, bpm, n, stems, plan.marks)

    def _duck_curve(self, plan: BarPlan, pos: int, n: int, spb: float) -> np.ndarray | None:
        trig = [(t, d) for t, d in self._duck_carry if t + len(_DUCK) > pos]
        for beat, depth in plan.duck:
            trig.append((pos + int(round(beat * spb * SR)), float(depth)))
        self._duck_carry = [(t, d) for t, d in trig if t + len(_DUCK) > pos + n]
        if not trig:
            return None
        dip = np.zeros(n, dtype=np.float32)
        for t, d in trig:
            a = t - pos
            lo, hi = max(0, a), min(n, a + len(_DUCK))
            if hi > lo:
                np.maximum(dip[lo:hi], _DUCK[lo - a:hi - a] * d, out=dip[lo:hi])
        return dip

    def _fir(self, b: _BusState, which: str, ir_spec: Spec | None) -> StreamFIR | None:
        fir = b.fir_sp if which == "sp" else b.fir_ec
        key = b.key_sp if which == "sp" else b.key_ec
        if ir_spec is not None and ir_spec.key != key:
            ir = self.bank.get(ir_spec)
            if isinstance(ir, np.ndarray):
                if fir is None:
                    fir = StreamFIR(ir, 2)
                else:
                    fir.set_ir(ir)
                if which == "sp":
                    b.fir_sp, b.key_sp = fir, ir_spec.key
                else:
                    b.fir_ec, b.key_ec = fir, ir_spec.key
        return fir

    @staticmethod
    def _gain(cfg: Bus, g0: float, g1: float, n: int, dip: np.ndarray | None) -> tuple[np.ndarray | None, bool]:
        """A bar's gain curve on a bus (None: unity throughout) from a gain ramp ``g0`` .. ``g1``, the
        bus's ducking and its mutes, and whether a mute reaches the bar line."""
        g = None
        if g0 != 1.0 or g1 != 1.0:
            g = np.linspace(g0, g1, n, dtype=np.float32) if g0 != g1 else np.full(n, g0, dtype=np.float32)
        if cfg.duck > 0.0 and dip is not None:
            d = 1.0 - cfg.duck * dip
            g = d if g is None else g * d
        cut_tails = False
        if cfg.mute:
            if g is None:
                g = np.ones(n, dtype=np.float32)
            k = min(144, n // 8)                                 # 3 ms edges
            edge = (0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)).astype(np.float32)
            for b0, b1 in cfg.mute:
                i0 = max(0, min(n, int(round(b0 * n / 4.0))))
                i1 = max(i0, min(n, int(round(b1 * n / 4.0))))
                if i1 - i0 <= k:
                    continue
                g[i0:i0 + k] *= edge
                g[i0 + k:i1] = 0.0
                if i1 + k <= n:
                    g[i1:i1 + k] *= edge[::-1]
                elif i1 >= n:
                    cut_tails = True                             # muted to the bar line
        return g, cut_tails

    def _run_bus(self, b: _BusState, cfg: Bus, pos: int, n: int, dip: np.ndarray | None):
        e, b.edge = b.edge, None
        end = pos + n
        has_dry = not b.dry.silent()
        has_sp = b.sp is not None and not b.sp.silent()
        has_ec = b.ec is not None and not b.ec.silent()
        if not (has_dry or has_sp or has_ec or b.live_sp > pos or b.live_ec > pos or b.comp_live > pos):
            b.dry.skip(n)
            if b.sp is not None:
                b.sp.skip(n)
            if b.ec is not None:
                b.ec.skip(n)
            b.last = None
            b.guard = None                      # a bar of silence: whatever it held has been let go of
            return None
        g, cut_tails = self._gain(cfg, *cfg.gain, n, dip)
        hold = None
        if cfg.peak is None:
            b.guard = None
        else:
            if b.guard is None or b.guard.db != cfg.peak:
                b.guard = _PeakGuard(cfg.peak)
            hold = b.guard.gains(b.dry.head(n + _PeakGuard.LOOK - 1), n)
        w = None
        if e is not None and e.at == pos:
            # what the bus held from before: from the gain the bar before ended on to this bar's, over
            # the edge, with the same ducking and mutes (w is what that adds to the bar's own gain)
            k = min(_EDGE, n)
            ga = self._gain(cfg, e.gain, e.gain, n, dip)[0]
            fall = _EDGE_FALL if k == _EDGE else (0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)).astype(np.float32)
            w = ((1.0 if ga is None else ga[:k]) - (1.0 if g is None else g[:k])) * fall
        if has_dry:
            out = b.dry.take(n)
            if hold is not None:
                out *= hold
            if g is not None:
                out *= g
        else:
            b.dry.skip(n)
            out = np.zeros((2, n), dtype=np.float32)
        if w is not None:
            out[:, :k] += e.dry.take(k) * (w if hold is None else w * hold[:k])
        for which, ring, has, ir_spec in (("sp", b.sp, has_sp, cfg.space), ("ec", b.ec, has_ec, cfg.echo)):
            live = b.live_sp if which == "sp" else b.live_ec
            if ring is None:
                continue
            if not has and live <= pos:
                ring.skip(n)
                continue
            fir = self._fir(b, which, ir_spec)
            if has:
                x = ring.take(n)
                if g is not None:
                    x *= g
            else:
                ring.skip(n)
                x = np.zeros((2, n), dtype=np.float32)
            if w is not None:
                x[:, :k] += (e.sp if which == "sp" else e.ec).take(k) * w
            if fir is None:
                continue
            out += fir.process(x)
            if has:
                if which == "sp":
                    b.live_sp = end + fir.L
                else:
                    b.live_ec = end + fir.L
        if cut_tails:
            # what the mute silenced ends with it: nothing of it comes back on the next downbeat
            b.voices.clear()
            for ring in (b.dry, b.sp, b.ec):
                if ring is not None:
                    ring.buf[:] = 0.0
                    ring.end = ring.pos
        last, b.last = b.last, (None if cut_tails else out[:, -1].astype(np.float64))
        if cfg.lp is not None and min(cfg.lp) < 18000.0:
            if b.lp_state is None:
                # a filter that comes on in the middle of a sound starts as if it had always been there
                # (its state for a steady input at the value the bar before ended on): no step at the bar
                # line for a sound that carries on, and a sound that starts on the line is filtered whole
                b.lp_state = np.zeros((2, 2))
                if last is not None:
                    b.lp_state[:, 1] = last
            fc = np.geomspace(max(20.0, cfg.lp[0]), max(20.0, cfg.lp[1]), n)
            out = svf_tv(out, fc, cfg.q, "lp", state=b.lp_state).astype(np.float32)
        else:
            b.lp_state = None
        if cfg.hp is not None and max(cfg.hp) > 22.0:
            if b.hp_state is None:
                b.hp_state = np.zeros((2, 2))
            fc = np.geomspace(max(10.0, cfg.hp[0]), max(10.0, cfg.hp[1]), n)
            out = svf_tv(out, fc, cfg.q, "hp", state=b.hp_state).astype(np.float32)
            b.hp_last = max(10.0, float(cfg.hp[1]))
        elif b.hp_state is not None:
            # let go of the lows over 3 ms, not in one sample (the kick and the bass still land on the one)
            k = min(n, 144)
            w = np.linspace(0.0, 1.0, k, dtype=np.float32)
            out[:, :k] = (1.0 - w) * svf_tv(out[:, :k], b.hp_last, cfg.q, "hp", state=b.hp_state) + w * out[:, :k]
            b.hp_state = None
        if cfg.comp is not None:
            if b.comp is None or b.comp_cfg != cfg.comp:
                th, ratio, att, rel, makeup = cfg.comp
                b.comp = Compressor(th, ratio, att, rel, knee_db=6.0, makeup_db=makeup, sc_hp=90.0)
                b.comp_cfg = cfg.comp
            out = b.comp.process(out).astype(np.float32)
            if has_dry or has_sp or has_ec:
                b.comp_live = end + SR // 2
        return out


# ----------------------------------------------------------------------------- feed

class Feed:
    """Cuts consecutive packs into fixed blocks and hands out the onsets that fall in each."""

    def __init__(self):
        self.packs: list[Pack] = []
        self.cur: Pack | None = None
        self.i = 0                      # read position inside ``cur``
        self.onsets: list = []          # (sample, kind, a, b, c) of ``cur``, sorted
        self.oi = 0
        self.bars_done = 0              # bars fully played
        self.frames = 0                 # frames handed out

    def push(self, pack: Pack) -> None:
        self.packs.append(pack)

    def buffered(self) -> int:
        """Frames available without a new pack."""
        n = sum(p.n for p in self.packs)
        if self.cur is not None:
            n += self.cur.n - self.i
        return n

    def _load(self) -> bool:
        if not self.packs:
            self.cur = None
            return False
        p = self.packs.pop(0)
        self.cur = p
        self.i = 0
        k = p.n / 4.0                   # samples per beat
        m = p.marks
        on: list = []
        for beat, vel in m.kicks:
            on.append((int(beat * k), "k", vel, 0.0, 0.0))
        for beat, vel in m.snares:
            on.append((int(beat * k), "s", vel, 0.0, 0.0))
        for beat, vel in m.hats:
            on.append((int(beat * k), "h", vel, 0.0, 0.0))
        for beat, idx, speed, rev in m.slices:
            on.append((int(beat * k), "x", idx, speed, rev))
        for beat, hz, vel in m.bass:
            on.append((int(beat * k), "b", hz, vel, 0.0))
        for beat, hz, vel in m.lead:
            on.append((int(beat * k), "l", hz, vel, 0.0))
        for beat, strength in m.fx:
            on.append((int(beat * k), "f", strength, 0.0, 0.0))
        on.sort(key=lambda o: o[0])
        self.onsets = on
        self.oi = 0
        return True

    def read(self, n: int = BLOCK):
        """Next ``n`` frames: (stems (7, 2, n) float32, onsets, pack, phase) or ``None`` when dry.

        ``pack`` / ``phase`` describe the position at the end of the block (phase = 0..1 in bar).
        """
        if self.cur is None and not self._load():
            return None
        if self.buffered() < n:
            return None
        out = None
        fill = 0
        hits: list = []
        while fill < n:
            p = self.cur
            take = min(n - fill, p.n - self.i)
            if take > 0:
                if out is None and take == n:
                    out = p.stems[:, :, self.i:self.i + n]
                else:
                    if out is None:
                        out = np.empty((NSTEMS, 2, n), dtype=np.float32)
                    out[:, :, fill:fill + take] = p.stems[:, :, self.i:self.i + take]
                lim = self.i + take
                while self.oi < len(self.onsets) and self.onsets[self.oi][0] < lim:
                    hits.append(self.onsets[self.oi])
                    self.oi += 1
                self.i += take
                fill += take
            if self.i >= p.n:
                if fill < n or self.packs:
                    self.bars_done += 1
                    if not self._load():
                        break
                else:
                    break
        self.frames += n
        p = self.cur if self.cur is not None else p
        if self.cur is not None and self.i >= self.cur.n and not self.packs:
            phase = 1.0 - 1e-9
        else:
            phase = self.i / max(1, p.n)
        return out, hits, p, phase


# ----------------------------------------------------------------------------- desk

def vol_curve(v: float) -> float:
    """Fader position 0..1 -> linear gain (square law, unity at FADER_UNITY)."""
    v = max(0.0, min(1.0, float(v)))
    return (v / FADER_UNITY) ** 2


class TruePeak:
    """Keeps the waveform between the samples under a ceiling.

    A clipper bounds the samples; between two of them a bright transient can still swing a dB higher.
    This stage reads the waveform at eight points per sample wherever the samples come near the
    ceiling and, where it would pass, dips the level by the fraction of a dB that is needed, for a
    millisecond around the peak. In a set that happens a few times an hour; everything else passes
    through untouched. Adds ``latency`` samples of delay.
    """

    K = 24                         # half-length of the interpolation filters
    W = 24                         # half-width of a dip, samples
    FLAT = 6                       # ... of which this much either side of the peak is level
    PHASES = 8
    WATCH_DB = 4.0                 # samples this close to the ceiling are looked at ...
    REACH = 4                      # ... and this many gaps either side of them

    def __init__(self, ceiling_db: float, channels: int = 2):
        self.limit = float(10.0 ** (ceiling_db / 20.0))
        self.watch = self.limit * float(10.0 ** (-self.WATCH_DB / 20.0))
        self.latency = self.K + self.W
        self.hist = np.zeros((channels, 2 * self.latency))
        self.k = np.arange(-self.K + 1, self.K + 1)
        rows = []
        for q in range(1, self.PHASES):
            t = self.k - q / self.PHASES
            h = np.sinc(t) * np.i0(8.0 * np.sqrt(np.maximum(0.0, 1.0 - (t / self.K) ** 2)))
            rows.append(h / h.sum())
        self.h = np.array(rows).T                                  # (2K, PHASES - 1)
        self.dips = 0                                              # blocks in which it has acted

    def process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[1]
        d = self.latency
        z = np.concatenate([self.hist, x], axis=1)
        self.hist = z[:, n:].copy()
        # the gaps between samples whose dip would reach this block: gap i lies between z[i] and z[i + 1]
        lo = d - self.W
        a = np.abs(z[:, lo:d + n + self.W + 1]).max(axis=0)
        near = np.maximum(a[:-1], a[1:]) > self.watch
        if not near.any():
            return z[:, d:d + n]
        # a few gaps to either side as well: next to a bright edge the waveform can swing out where
        # the two samples beside it are small
        near = np.convolve(near, np.ones(2 * self.REACH + 1), "same") > 0.5
        cand = np.flatnonzero(near) + lo
        win = cand[:, None] + self.k[None, :]
        gain = None
        for _ in range(3):                                         # a dip changes its neighbours a little: look again
            zz = z if gain is None else z * gain
            peak = np.abs(zz[:, win] @ self.h).max(axis=(0, 2))
            hot = np.flatnonzero(peak > self.limit)
            if hot.size == 0:
                break
            if gain is None:
                gain = np.ones(z.shape[1])
                j = np.arange(z.shape[1], dtype=np.float64)
                self.dips += 1
            dip = np.ones(z.shape[1])
            for i in hot:
                c = cand[i] + 0.5
                i0, i1 = max(0, int(c - self.W)), min(z.shape[1], int(c + self.W) + 2)
                w = np.clip((self.W - np.abs(j[i0:i1] - c)) / (self.W - self.FLAT), 0.0, 1.0)
                dip[i0:i1] = np.minimum(dip[i0:i1],
                                        1.0 - (1.0 - 0.99 * self.limit / peak[i]) * (0.5 - 0.5 * np.cos(np.pi * w)))
            gain *= dip
        if gain is None:
            return z[:, d:d + n]
        return z[:, d:d + n] * gain[d:d + n]


class _Loudness:
    """Loudness of one block in the ITU-R BS.1770 sense (K-weighting applied to the block's spectrum)."""

    K = [("hs", 1681.97, 3.99984, 0.7071752), ("hp", 38.135, 0.5003)]

    def __init__(self):
        self._w: dict[int, np.ndarray] = {}

    def power(self, x: np.ndarray) -> float:
        """K-weighted mean square of a (2, n) block, summed over the channels."""
        n = x.shape[1]
        w = self._w.get(n)
        if w is None:
            h = response(np.fft.rfftfreq(n, 1.0 / SR), self.K)
            w = (h.real ** 2 + h.imag ** 2) * (2.0 / (float(n) * n))
            w[0] *= 0.5
            self._w[n] = w
        sp = np.fft.rfft(x, axis=1)
        return float(np.sum((sp.real ** 2 + sp.imag ** 2) * w))

    @staticmethod
    def lufs(power: float) -> float:
        return -0.691 + 10.0 * math.log10(max(power, 1e-12))


class Desk:
    """Stem faders and the master chain, a block at a time.

    Chain: faders -> sum -> input gain and loudness ride -> mid/side EQ (rumble filter, mono bass,
    top-end roll-off) -> glue compressor -> look-ahead limiter -> soft clipper -> true-peak guard ->
    listener's volume.

    The limiter only bounds how far the clipper can be driven; the clipper sets the ceiling, so drum
    transients are shaved the way a mastering clipper shaves them and nothing pumps. The loudness
    ride is a slow hand on the master fader: while a track plays its fullest sections it nudges the
    level toward ``TARGET_LUFS`` (a few dB at most), so every track of the set drops at the same
    loudness, and it holds still everywhere else, so lighter grooves, bridges and breakdowns keep
    their distance. Only on the first full bars a new track plays alone does it read afresh and
    move quicker, as a DJ sets the gain of a track coming in. A lighter section with drums gets a
    make-up of its own, up to what its ``Marks`` allow: as arranged such sections come out further
    under the fullest ones than they are meant to, some by much more than others, so the desk
    listens to each and gives it what it needs to sit where it was meant to, and no more. Neither
    goes up while the limiter is at work. Both listen to the mix as it would come out with every fader
    at unity, so a fader the listener moves changes what it moves and nothing else: while one is
    off unity, a copy of the chain masters that mix for them to hear. Behind the clipper a true-peak
    guard looks after what lies between the samples.

    ``process`` returns the mastered mix before the listener's volume (what the meters see) and the
    same after it (what is played). Adds ``latency`` samples of delay (limiter look-ahead and guard).
    """

    INPUT_DB = 3.5                 # composer level -> mastering level: the ride of an average track rests near zero
    # the bell at 150 Hz gives the low mids a little body; it is kept small because the kick's attack lands there too.
    # The bell at 4.5 kHz gives the top of the mix back a little of the level that the side EQ below takes out of it
    EQ = (("hp4", 27.0), ("peak", 150.0, 0.75, 0.8), ("peak", 4500.0, 0.5, 0.8), ("hs", 11000.0, 3.5),
          ("blp", 18500.0, 3))
    # the top of the image closer in, by about 2 dB from 3.5 to 6 kHz and nearly 3 dB around 7.5 kHz: the snap of
    # the drums stays in the middle and the hiss and sizzle between the hits do not spread out to the sides.  Above
    # 9 kHz a shelf gives the air back most of its width: up there the cymbals of most breaks already sit near the
    # middle, and taken in further the very top of the mix closes in; given all of it back, the top of the widest
    # mixes spreads too wide.  The dip under the shelf's corner is narrow, so the shelf's own rise does not
    # widen the sizzle at 6-8 kHz with the air
    SIDE_EQ = (("hs", 3000.0, -2.25), ("peak", 3500.0, -0.5, 2.0), ("peak", 7500.0, -1.75, 3.0), ("hs", 9000.0, 2.5))
    # the side falls 12 dB/octave below this, so what rooms and reverbs leave down there gathers in the middle under
    # the kick and the bass; the sub itself is mono already, because its sources are
    SIDE_HP = 75.0
    WIDTH = 1.0
    # the glue's attack is slower than the kick's body: where the kick leaves a bar or half a bar out, the glue has let
    # go by the downbeat that follows, and a quicker attack would take its whole reduction on that one hit and pull the
    # mix down behind it, a pump on every such bar
    GLUE = dict(thresh_db=-16.0, ratio=2.0, attack_ms=60.0, release_ms=220.0, knee_db=8.0,
                makeup_db=0.5, sc_hp=100.0)
    CEILING_DB = -1.5              # sample peaks
    TRUE_PEAK_DB = -1.1            # ... and what lies between the samples
    CLIP_KNEE = 0.7                # the clipper is linear below this fraction of the ceiling
    CLIP_REACH_DB = 3.0            # the limiter holds the clipper's input within this much over the ceiling
    TARGET_LUFS = -13.5
    RIDE_SPAN_DB = 3.0
    RIDE_RATE_DB = 0.3             # per second, at most
    RIDE_GAIN = 0.1                # per second and dB of error
    RIDE_TAU = 6.0                 # seconds of full-section programme the loudness reading covers
    # A new track comes in under a reading of the old one, and a DJ sets its gain as it comes in: on the first full
    # bars it plays alone the reading starts afresh from them and covers FRESH_TAU seconds at most, and once it has
    # heard FRESH_WAIT seconds of them the ride follows it at FRESH_GAIN, still no faster than RIDE_RATE_DB. Behind
    # a reading as long as RIDE_TAU so quick a ride would overshoot by a third of the way
    FRESH_GAIN = 0.3               # per second and dB of error
    FRESH_TAU = 2.0
    FRESH_WAIT = 2.0
    LIFT_RATE_DB = 6.0             # per second: the make-up for a lighter section comes and goes over a beat
    LIFT_GAIN = 0.2                # per second and dB that the section is off where it is meant to sit
    LIFT_MOVE_DB = 0.5             # per second, at most, once the section has been heard for LIFT_WAIT seconds
    LIFT_WAIT = 1.0
    LIFT_TAU = 3.0                 # seconds of the section the reading covers
    SETTLE = 2.0                   # seconds of the same blocks after which the chain plays what its copy plays
    # while the limiter has taken more than this within the last LIM_HOLD_S seconds, neither the ride nor the make-up
    # goes up: pushed further, the peaks of such a mix only go into the limiter
    LIM_HOLD_DB = 0.5
    LIM_HOLD_S = 1.4

    def __init__(self, volumes: dict | None = None, master: float = 0.82, muted: bool = False):
        vols = dict.fromkeys(STEMS, FADER_UNITY)
        if volumes:
            for k, v in volumes.items():
                if k in vols:
                    vols[k] = max(0.0, min(1.0, float(v)))
        self.target = np.array([vol_curve(vols[k]) for k in STEMS], dtype=np.float32)
        self.gain = self.target.copy()
        self.master = max(0.0, min(1.0, float(master)))
        self.muted = bool(muted)
        self.out_gain = self._out_target()
        mid = ir_from_spec(list(self.EQ), 4096)
        side = ir_from_spec(list(self.EQ) + list(self.SIDE_EQ) + [("hp", self.SIDE_HP, 0.7071)], 4096) * self.WIDTH
        self.eq = StreamFIR(np.stack([mid, side]), 2)
        self.comp = Compressor(channels=2, **self.GLUE)
        self.ceiling = float(10.0 ** (self.CEILING_DB / 20.0))
        # a short release: what the limiter takes off a kick it catches falls by 1/e every 50 ms, to a sixth of it a
        # sixteenth later and a thirtieth an eighth later (at 170 BPM), so the dip is over before the next beat
        self.lim = Limiter(self.CEILING_DB + self.CLIP_REACH_DB, 3.0, 50.0, 2)
        self.tp = TruePeak(self.TRUE_PEAK_DB, 2)
        self.latency = self.lim.latency + self.tp.latency
        self.loud = _Loudness()
        self.in_gain = float(10.0 ** (self.INPUT_DB / 20.0))
        self.ride_db = 0.0
        self._lift = 0.0                      # make-up as applied
        self._goal = 0.0                      # ... and where it is heading
        self._sec = (0.0, 0.0)                # what the composer asked for in the section being played
        self._sec_t = 0.0                     # seconds of it heard
        self._sec_p = 0.0                     # its loudness reading (power)
        self._trim_prev = 0.0                 # ride and lift as last applied
        self._power = 10.0 ** ((self.TARGET_LUFS + 0.691) / 10.0)
        self.lufs = self.TARGET_LUFS          # loudness reading of recent full sections
        self._fresh_t = 0.0                   # seconds heard of a new track's first full bars
        self._unity_chain = None              # copy of the chain that masters the mix at unity while a fader is off it
        self._unity_t = 0.0                   # seconds every fader has been back at unity while the copy still runs
        self.levels = np.zeros((NSTEMS, 2), dtype=np.float32)    # per stem (rms, peak) after the fader
        self.gr_db = 0.0
        self._heard_gr = 0.0                  # the limiter's reduction in the block the ride and make-up heard
        self._hold_t = 1e9                    # seconds since it last took more than LIM_HOLD_DB

    def _out_target(self) -> float:
        return 0.0 if self.muted else self.master ** 2

    def set_volume(self, stem: str, v: float) -> None:
        i = STEM_INDEX.get(stem)
        if i is not None and math.isfinite(v):
            self.target[i] = vol_curve(v)

    def set_master(self, v: float) -> None:
        if math.isfinite(v):
            self.master = max(0.0, min(1.0, float(v)))

    def set_muted(self, m: bool) -> None:
        self.muted = bool(m)

    def reset(self) -> None:
        """Start the master chain afresh (filters, compressor, limiter, loudness ride). The faders,
        the listener's volume and the mute switch stay where they are. The engine calls this after
        a block that did not come out as numbers: such a block leaves the chain's memory unusable."""
        target, gain = self.target, self.gain
        self.__init__(None, self.master, self.muted)
        self.target, self.gain = target, gain

    def _clip(self, x: np.ndarray) -> np.ndarray:
        c = self.ceiling
        a = self.CLIP_KNEE * c
        ax = np.abs(x)
        over = ax > a
        if not over.any():
            return x
        r = c - a
        y = x.copy()
        y[over] = np.sign(x[over]) * (a + r * np.tanh((ax[over] - a) / r))
        return y

    def _master(self, mix: np.ndarray, chain: tuple) -> np.ndarray:
        """Mid/side EQ, glue, limiter, clipper and true-peak guard of ``chain`` on a trimmed sum."""
        eq, comp, lim, tp = chain
        ms = eq.process(np.stack([0.5 * (mix[0] + mix[1]), 0.5 * (mix[0] - mix[1])]))
        mix = np.stack([ms[0] + ms[1], ms[0] - ms[1]]).astype(np.float64)
        mix = comp.process(mix)
        out = tp.process(self._clip(lim.process(mix)))
        self._heard_gr = lim.last_gr_db
        return out

    def _ride(self, mix: np.ndarray, full: bool, fresh: bool = False) -> None:
        """Update the loudness reading and the ride from a mastered block (``fresh``: one of the first full
        bars a new track plays alone)."""
        if not full:
            return
        dt = mix.shape[1] / SR
        p = self.loud.power(mix)
        gain = self.RIDE_GAIN
        if fresh:
            first = self._fresh_t <= 0.0
            self._fresh_t += dt
            self._power = p if first else \
                self._power + (p - self._power) * (1.0 - math.exp(-dt / min(self._fresh_t, self.FRESH_TAU)))
            gain = self.FRESH_GAIN if self._fresh_t >= self.FRESH_WAIT else 0.0
        else:
            self._fresh_t = 0.0
            self._power += (p - self._power) * (1.0 - math.exp(-dt / self.RIDE_TAU))
        self.lufs = self.loud.lufs(self._power)
        step = gain * (self.TARGET_LUFS - self.lufs) * dt
        lim = self.RIDE_RATE_DB * dt
        up = lim if self._hold_t >= self.LIM_HOLD_S else 0.0
        self.ride_db = max(-self.RIDE_SPAN_DB, min(self.RIDE_SPAN_DB, self.ride_db + max(-lim, min(up, step))))

    def _make_up(self, mix: np.ndarray, lift: float, under: float) -> None:
        """Listen to a lighter section and steer its make-up, between nothing and ``lift`` dB, to where
        the section sits ``under`` LU below the level the fullest sections are held at."""
        if lift <= 0.0:
            return
        dt = mix.shape[1] / SR
        p = self.loud.power(mix)
        first = self._sec_t <= 0.0
        self._sec_t += dt
        self._sec_p = p if first else self._sec_p + (p - self._sec_p) * (1.0 - math.exp(-dt / min(self._sec_t, self.LIFT_TAU)))
        if self._sec_t >= self.LIFT_WAIT:
            err = self.TARGET_LUFS - under - self.loud.lufs(self._sec_p)
            lim = self.LIFT_MOVE_DB * dt
            up = lim if self._hold_t >= self.LIM_HOLD_S else 0.0
            self._goal = max(0.0, min(lift, self._goal + max(-lim, min(up, self.LIFT_GAIN * err * dt))))

    def process(self, stems: np.ndarray, full: bool = False, lift: float = 0.0,
                under: float = 0.0, fresh: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Master one block of stems ``(NSTEMS, 2, n)``. ``full`` marks a bar of one of its track's
        fullest sections (the ride listens), ``fresh`` one of the first such bars a new track plays
        alone (the ride reads it afresh). ``lift`` is the most make-up, in dB, that a lighter
        section may get, and ``under`` how far under the fullest sections it is meant to sit
        (``Marks.full``, ``Marks.fresh``, ``Marks.lift`` and ``Marks.under``)."""
        n = stems.shape[2]
        if not np.isfinite(stems).all():
            # one sample that is not a number would stay in the filters and the loudness ride for good
            stems = np.nan_to_num(stems, nan=0.0, posinf=0.0, neginf=0.0)
        unity = bool((self.gain == 1.0).all() and (self.target == 1.0).all())
        if not unity and self._unity_chain is None:
            # a fader leaves unity: until now the chain has heard the mix at unity, so a copy of it, made
            # before this block, goes on mastering that mix for the ride and the make-up to listen to
            self._unity_chain = copy.deepcopy((self.eq, self.comp, self.lim, self.tp))
            self._unity_t = 0.0
        if np.array_equal(self.gain, self.target):
            st = stems * self.gain[:, None, None]
        else:
            ramp = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32) + np.float32(1.0 / n)
            g = self.gain[:, None] + (self.target - self.gain)[:, None] * ramp[None, :]
            st = stems * g[:, None, :]
            self.gain = self.target.copy()
        sq = st * st
        self.levels[:, 0] = np.sqrt(sq.mean(axis=(1, 2)))
        self.levels[:, 1] = np.sqrt(sq.max(axis=(1, 2)))
        mix = st.sum(axis=0, dtype=np.float64)
        lift = float(lift) if math.isfinite(lift) and lift > 0.0 else 0.0
        under = float(under) if math.isfinite(under) and under > 0.0 else 0.0
        if (lift, under) != self._sec:
            # another section: half of what it may get, until it has been heard
            self._sec, self._sec_t, self._goal = (lift, under), 0.0, 0.5 * lift
        if self._goal != self._lift:
            # a little at a time: the line between two sections is no place for a step under a held chord
            step = self.LIFT_RATE_DB * n / SR
            self._lift += max(-step, min(step, self._goal - self._lift))
        trim = self.ride_db + self._lift
        if trim == self._trim_prev:
            trim_g = self.in_gain * 10.0 ** (trim / 20.0)
        else:
            trim_g = self.in_gain * 10.0 ** (np.linspace(self._trim_prev, trim, n, endpoint=False) / 20.0)
            self._trim_prev = trim
        mix *= trim_g
        heard = None
        if self._unity_chain is not None:
            heard = stems.sum(axis=0, dtype=np.float64)
            heard *= trim_g
        mix = self._master(mix, (self.eq, self.comp, self.lim, self.tp))
        self.gr_db = self.comp.last_gr + self.lim.last_gr_db
        if heard is None:
            heard = mix
        else:
            heard = self._master(heard, self._unity_chain)
            # back at unity, the chain forgets the faded blocks within a second or two and then plays what the
            # copy plays: from there on its own output is the mix at unity again
            self._unity_t = self._unity_t + n / SR if unity else 0.0
            if self._unity_t >= self.SETTLE:
                self._unity_chain = None
        self._hold_t = 0.0 if self._heard_gr > self.LIM_HOLD_DB else self._hold_t + n / SR
        self._ride(heard, full, bool(fresh))
        self._make_up(heard, lift, under)
        tgt = self._out_target()
        if tgt == self.out_gain:
            out = mix * tgt
        else:
            out = mix * np.linspace(self.out_gain, tgt, n, endpoint=False)
            self.out_gain = tgt
        return mix, out


class Dither:
    """float -> int16 little-endian bytes with TPDF dither (deterministic)."""

    def __init__(self, seed: int = 20260):
        self.rng = np.random.default_rng(seed)

    def to_pcm(self, x: np.ndarray) -> bytes:
        n = x.shape[1]
        d = (self.rng.random((n, 2), dtype=np.float32) - self.rng.random((n, 2), dtype=np.float32))
        y = np.clip(x.T * 32767.0 + d, -32768.0, 32767.0)
        return np.rint(y).astype("<i2").tobytes()


# ----------------------------------------------------------------------------- meters

class _Follower:
    """Fast-attack / smooth-release level follower on per-block (rms, peak), 0..1."""
    __slots__ = ("attack", "release", "gain", "value")

    def __init__(self, attack: float, release: float, gain: float):
        self.attack, self.release, self.gain, self.value = attack, release, gain, 0.0

    def update(self, rms: float, peak: float) -> float:
        level = min(1.0, (0.65 * rms + 0.35 * peak) * self.gain)
        self.value += (level - self.value) * (self.attack if level > self.value else self.release)
        if self.value < 1e-4:
            self.value = 0.0
        return self.value


class _Pulse:
    """Onset pulse for the visuals: full for ``hold`` blocks, then a per-block decay."""
    __slots__ = ("value", "hold", "left", "decay")

    def __init__(self, hold: int, decay: float):
        self.value, self.hold, self.left, self.decay = 0.0, hold, 0, decay

    def hit(self, level: float) -> None:
        if level >= self.value:
            self.value = min(1.0, level)
            self.left = self.hold

    def step(self) -> float:
        v = self.value
        if self.left > 0:
            self.left -= 1
        else:
            self.value *= self.decay
            if self.value < 1e-3:
                self.value = 0.0
        return v


class Spectrum:
    """16 log-spaced bands (30 Hz .. 16 kHz) with smooth decay and peak hold.

    Same mapping the scenes were tuned on: band RMS with a 0.18-per-band tilt, [-54, -4] dB -> 0..1.
    """

    def __init__(self, n_bands: int = 16, nfft: int = 2048, trim_db: float = 0.0):
        self.nfft = nfft
        self.ring = np.zeros(nfft)
        self.win = np.hanning(nfft)
        self.norm = float(np.sum(self.win)) * 0.5
        freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
        edges = np.geomspace(30.0, 16000.0, n_bands + 1)
        lo = np.searchsorted(freqs, edges[:-1])
        hi = np.maximum(np.searchsorted(freqs, edges[1:]), lo + 1)
        self.lo, self.hi = lo, hi
        self.cnt = (hi - lo).astype(np.float64)
        self.tilt = (1.0 + 0.18 * np.arange(n_bands)) * 10.0 ** (trim_db / 20.0)
        self.bands = np.zeros(n_bands, dtype=np.float32)
        self.peaks = np.zeros(n_bands, dtype=np.float32)
        self.prev = np.zeros(n_bands, dtype=np.float32)
        self.flux = 0.0

    def update(self, mono: np.ndarray) -> None:
        n = min(len(mono), self.nfft)
        self.ring = np.concatenate([self.ring[n:], mono[-n:]])
        p = np.abs(np.fft.rfft(self.ring * self.win)) / self.norm
        c = np.concatenate([[0.0], np.cumsum(p * p)])
        val = np.sqrt((c[self.hi] - c[self.lo]) / self.cnt)
        db = 20.0 * np.log10(val * self.tilt + 1e-6)
        raw = np.clip((db + 54.0) / 50.0, 0.0, 1.0).astype(np.float32)
        self.bands += (raw - self.bands) * np.where(raw > self.bands, 0.65, 0.22).astype(np.float32)
        self.peaks = np.maximum(self.bands, np.maximum(0.0, self.peaks - 0.018)).astype(np.float32)
        self.flux = self.flux * 0.65 + min(1.0, float(np.mean(np.maximum(0.0, raw - self.prev))) * 8.0) * 0.35
        self.prev = raw


def _wave64(mono: np.ndarray, points: int = 64) -> np.ndarray:
    n = len(mono)
    if n < points:
        out = np.zeros(points, dtype=np.float32)
        out[:n] = np.clip(mono, -1.0, 1.0)
        return out
    stride = n // points
    t = mono[:stride * points].reshape(points, stride)
    picked = t[np.arange(points), np.argmax(np.abs(t), axis=1)]
    return np.clip(picked, -1.0, 1.0).astype(np.float32)


class Meter:
    """Builds one ``Telemetry`` per block from the mastered mix, stem levels and the bar's marks."""

    ACCENT = 0.66           # onsets at or above this velocity count as hits ...
    DRUM_NOW = 0.05         # ... and a drum hit shows whole while the stem that carries it reads this much,
    DRUM_FULL = 0.5         # ... and its peak of the last second or so this much (a drop: 0.55 .. 1)
    DRUM_HOLD = 0.985       # (that peak falls by this per block: by half in about a second)
    HIT_GATE = 0.25         # a hit that shows at less than this is not counted

    def __init__(self, analysis_trim_db: float = 0.0):
        from ..telemetry import Telemetry
        self._T = Telemetry
        self.spec = Spectrum(trim_db=analysis_trim_db)
        self.trim = 10.0 ** (analysis_trim_db / 20.0)
        s = STEM_INDEX
        self.f_break = _Follower(0.76, 0.25, 4.8)
        self.f_kick = _Follower(0.85, 0.28, 3.4)
        self.f_bass = _Follower(0.75, 0.24, 5.4)
        self.f_lead = _Follower(0.78, 0.24, 5.0)
        self.f_pad = _Follower(0.55, 0.16, 7.4)
        self.f_fx = _Follower(0.72, 0.22, 5.0)
        self.f_grit = _Follower(0.6, 0.2, 8.0)
        self._s = s
        self.p_kick = _Pulse(2, 0.80)
        self.p_snare = _Pulse(2, 0.80)
        self.p_hat = _Pulse(1, 0.62)
        self.p_fx = _Pulse(2, 0.86)
        self.p_lead = _Pulse(1, 0.80)
        self.kick_hits = 0
        self.snare_hits = 0
        self.slice_idx = 0
        self.slice_speed = 1.0
        self.slice_rev = False
        self.rev_hold = 0
        self.bass_hz = 55.0
        self.lead_hz = 440.0
        self.l_rms = 0.0
        self.r_rms = 0.0
        self.width = 0.0
        self.energy = 0.0
        self.chaos = 0.0
        self.sub = 0.0
        self.span_hold = 0
        self.held = np.zeros(3)                     # peaks of the breaks, kick and tops followers (see DRUM_HOLD)
        self.open = np.ones(NSTEMS, dtype=bool)     # set by the engine: the stems whose fader is not shut

    def update(self, mix: np.ndarray, levels: np.ndarray, hits: list, pack: Pack | None,
               phase: float, bars_done: int) -> Any:
        """``mix`` (2, n) mastered pre-volume block; ``levels`` (7, 2) per-stem (rms, peak)."""
        T = self._T
        m = pack.marks if pack is not None else Marks()
        s = self._s
        lv = levels
        brk = self.f_break.update(float(lv[s["breaks"], 0]), float(lv[s["breaks"], 1]))
        kck = self.f_kick.update(float(lv[s["kick"], 0]), float(lv[s["kick"], 1]))
        bas = self.f_bass.update(float(lv[s["bass"], 0]), float(lv[s["bass"], 1]))
        led = self.f_lead.update(float(lv[s["lead"], 0]), float(lv[s["lead"], 1]))
        pad = self.f_pad.update(float(lv[s["pad"], 0]), float(lv[s["pad"], 1]))
        fxe = self.f_fx.update(float(lv[s["fx"], 0]), float(lv[s["fx"], 1]))
        grt = self.f_grit.update(float(lv[s["grit"], 0]), float(lv[s["grit"], 1]))
        # Drum hits follow the stems that carry them (the break the snares, the break or the tops the
        # hats, the kick layer or the break's own kick the kicks): none on a shut fader, none while that
        # stem is silent (a bar the plan drops out), and smaller while it has been playing quieter than
        # a drop does (a fader pulled down, a mix that fades the drums out); a drop flashes whole.
        hb, hk, hg = self.held = np.maximum((brk, kck, grt), self.held * self.DRUM_HOLD)
        op = self.open
        now, full = self.DRUM_NOW, self.DRUM_FULL
        on_k = min(1.0, max(kck, brk) / now) * min(1.0, max(hk, hb) / full) if op[s["breaks"]] or op[s["kick"]] else 0.0
        on_s = min(1.0, brk / now) * min(1.0, hb / full) if op[s["breaks"]] else 0.0
        on_h = min(1.0, max(brk, grt) / now) * min(1.0, max(hb, hg) / full) if op[s["breaks"]] or op[s["grit"]] else 0.0
        for _, kind, a, b, c in hits:
            if kind == "k":
                if a >= self.ACCENT:
                    if on_k >= self.HIT_GATE:
                        self.kick_hits += 1
                    self.p_kick.hit(min(1.0, 0.72 + 0.28 * a) * on_k)
                else:
                    self.p_kick.hit(0.6 * a * on_k)
            elif kind == "s":
                if a >= self.ACCENT:
                    if on_s >= self.HIT_GATE:
                        self.snare_hits += 1
                    self.p_snare.hit(min(1.0, 0.72 + 0.28 * a) * on_s)
                else:
                    self.p_snare.hit(0.62 * a * on_s)
            elif kind == "h":
                self.p_hat.hit(min(0.95, 0.35 + 0.6 * a) * on_h)
            elif kind == "x":
                self.slice_idx = int(a)
                self.slice_speed = float(b)
                if c:
                    self.rev_hold = 8
                self.slice_rev = bool(c)
            elif kind == "b":
                self.bass_hz = float(a)
            elif kind == "l":
                self.lead_hz = float(a)
                self.p_lead.hit(0.5 + 0.5 * b)
            elif kind == "f":
                self.p_fx.hit(float(a))
        mono = 0.5 * (mix[0] + mix[1]) * self.trim
        self.spec.update(mono)
        le = float(np.sqrt(np.mean(mix[0] * mix[0]))) * self.trim
        re = float(np.sqrt(np.mean(mix[1] * mix[1]))) * self.trim
        self.l_rms = 0.55 * self.l_rms + 0.45 * min(1.0, le * 2.2)
        self.r_rms = 0.55 * self.r_rms + 0.45 * min(1.0, re * 2.2)
        mid = mix[0] + mix[1]
        side = mix[0] - mix[1]
        me = float(np.mean(mid * mid)) + 1e-12
        se = float(np.mean(side * side))
        self.width = 0.65 * self.width + 0.35 * min(1.0, math.sqrt(se / me) * 1.35)

        pk, ps, ph = self.p_kick.step(), self.p_snare.step(), self.p_hat.step()
        pf, pl = self.p_fx.step(), self.p_lead.step()
        kick_env = max(kck, pk)
        snare_env = max(0.5 * brk, ps)
        hat_env = max(0.3 * brk, ph, 0.5 * grt)
        bands = self.spec.bands
        self.sub = 0.7 * self.sub + 0.3 * float(min(1.0, bands[0] * 0.55 + bands[1] * 0.55))
        sub_env = min(1.0, self.sub * (1.0 if bas > 0.02 or kck > 0.02 else 0.4))
        lead_env = max(led, pl * (1.0 if led > 0.02 else 0.0))
        fx_env = max(fxe, pf * (1.0 if fxe > 0.01 else 0.5))
        # the stems say how much is playing, the composer's intensity how hard the section is meant to go:
        # a drop's median reads 0.6-0.7 in focus and cruise (tracks differ by as much as these two moods
        # do) and about 0.75 in rave, swinging about 0.2 either way with the kicks; a breakdown about 0.3
        e = min(1.0, (0.32 * brk + 0.25 * kick_env + 0.22 * bas + 0.14 * led + 0.10 * pad) / 0.62
                * (0.88 + 0.22 * m.intensity))
        self.energy = 0.72 * self.energy + 0.28 * e
        ch = m.chaos * (1.0 if brk > 0.05 else 0.3) + 0.14 * self.spec.flux
        self.chaos = 0.80 * self.chaos + 0.20 * min(1.0, ch)
        if self.rev_hold > 0:
            self.rev_hold -= 1
        rev = self.slice_rev and brk > 0.05
        bpm = pack.bpm if pack is not None else 170.0
        cyc = bars_done + phase
        bph = phase * 4.0
        return T(
            bpm=float(bpm), cps=float(bpm / 240.0), cycle=float(cyc), cycle_phase=float(phase),
            beat_index=int(bph) % 4, beat_phase=float(bph - math.floor(bph)),
            bar_index=int(bars_done), phrase_phase=float(((m.phrase_bar % 16) + phase) / 16.0),
            kick_env=float(kick_env), kick_hits=int(self.kick_hits),
            snare_env=float(snare_env), snare_hits=int(self.snare_hits),
            hat_env=float(min(1.0, hat_env)), break_env=float(brk),
            break_slice_idx=int(self.slice_idx) % max(1, int(m.slice_count)),
            break_slice_count=int(m.slice_count),
            break_speed=float(-abs(self.slice_speed) if rev else abs(self.slice_speed)),
            break_reversed=bool(rev),
            sub_env=float(sub_env), bass_env=float(bas), bass_pitch_hz=float(self.bass_hz),
            lead_env=float(lead_env), lead_pitch_hz=float(self.lead_hz),
            pad_env=float(pad), chord_root_midi=int(m.chord_root), chord_quality=str(m.chord_quality),
            fx_env=float(min(1.0, fx_env)),
            fft_bands=self.spec.bands.copy(), fft_peaks=self.spec.peaks.copy(),
            waveform=_wave64(mono), l_rms=float(self.l_rms), r_rms=float(self.r_rms),
            stereo_width=float(self.width), energy=float(self.energy), flux=float(self.spec.flux),
            chaos=float(self.chaos), is_drop=bool(m.is_drop), is_breakdown=bool(m.is_breakdown),
            genre=str(m.genre), genre_variant=int(m.variant),
            pattern_text=str(m.text), active_layers=tuple(m.layers),
            track_title=str(m.title), track_index=int(m.track_index), section=str(m.section),
            section_bar=int(m.section_bar), section_bars=int(m.section_bars), key_name=str(m.key_name),
            mix_title=str(m.mix_title), mix_in=bool(m.mix_in),
        )
