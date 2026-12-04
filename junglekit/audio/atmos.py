# SPDX-License-Identifier: AGPL-3.0-or-later
"""Atmosphere beds: rain, surf, wind, night, forest, vinyl, hiss, space, underwater, city.

A bed is the environmental layer under the music. ``bed(kind, dur, seed, macro)`` returns a
stereo loop of exactly ``round(dur * SR)`` samples whose end joins its start, calibrated to
-26 dBFS RMS (both channels pooled), high-passed at 120-135 Hz, mono below 150 Hz and
decorrelated above 200 Hz, so that it never fights the sub and can run for minutes.
``python3 -m junglekit.audio.atmos OUTDIR`` writes a labelled sound sheet of WAV files.

How a loop is made seamless
---------------------------
Everything is generated *on a ring* of N samples, nothing is cross-faded afterwards (one
exception, see "space"):

* Noise is an N-sample white sequence, which is periodic by definition once it is tiled. Linear
  filters are applied to a periodic extension of the ring (0.3 s of context on either side) with a
  5-smooth FFT and the middle is cut out again: exactly the circular convolution, but without an
  N-point FFT (N is arbitrary - bars at any tempo - and awkward FFT sizes cost 10 to 20 times more).
* Time-varying filters (``filt.svf_tv``) run over the ring with a 0.4 s periodic warm-up, with
  control curves that are themselves periodic.
* Control curves (gusts, swells, wandering resonances) are sums of the loop's own harmonics
  k / dur with random complex-Gaussian amplitudes: band-limited Gaussian processes that are
  periodic by construction (``_wander``).
* Events (drops, chirps, waves, bubbles, clicks) are scheduled on the ring - Poisson processes
  whose rate may follow a periodic control curve - and written with wrap-around, so an event that
  crosses the end of the loop continues at its start. Reverberation is a circular convolution.

Shared conventions
------------------
* Dense textures use independent grains / noise left and right (decorrelated, wide); single
  audible events are placed coherently with a constant-power pan (broadband ticks also get up to
  0.3 ms of inter-channel delay, pure tones never do, so the mono sum stays clean).
* Where many small sources lie on a surface around the listener (rain on a pane, foam, leaves) the
  peak amplitude a of an event goes as 1 / distance, hence P(a > x) ~ x^-2: every octave of
  amplitude carries the same energy - a crowd of faint ticks, a few loud ones. The faint end of
  that law is Gaussian noise (the "wash"); only the top three octaves are rendered as grains.
* ``macro`` (all 0..1, default 0.5): ``tone`` dark .. bright, ``motion`` calm .. busy (gusts,
  density changes, swell depth, wear), ``air`` amount of the breathy / hissy top layer, ``width``
  mono .. extra wide (0.5 = natural), ``density`` events per second (x 1/4 .. x 4 around the
  defaults below, or the nearest equivalent: wave period, number of singers, cars per minute).
  Sparse events (close drops, clicks and pops, bubbles, cars, drop-outs) are thinned from one fixed
  set of candidates (``_thinned``), so raising ``density`` adds events to the ones already there.
* The finishing stage (``_finish``) is one FFT pass: Butterworth high-pass at 120-135 Hz (order 4
  or 6), spectral tilt (up to +-1.2 dB/oct over the ``tone`` range), air shelf at 6.5 kHz (up to
  +-4 dB), side signal removed below 150 Hz and fully present above 210 Hz (raised cosine in
  log f), side gain from ``width`` (0 = mono, 0.5 = 0.85-1.0, 1 = 1.06), long-term L/R level
  balance; then RMS calibration to -26 dBFS with a transparent safety knee at -1 dBFS that the
  default settings do not reach (peaks -2.5 .. -11.5 dBFS).

The models (defaults at macro = 0.5; times in seconds, levels relative inside the bed)
-----------------------------------------------------------------------------------
rain        A window at night. (1) Outside wash: Gaussian noise, 350 Hz high-pass, 6 dB/oct above
            1.25 kHz and 18 dB/oct above 4.1 kHz (rain heard through glass is dull); a third of
            the power. (2) Drops are noise-burst grains (``_bursts``): every impact is a decaying
            burst of band noise spread over two or three of five octave bands (0.5-8 kHz) around
            its own colour, the top dying first (e-fold 4.2 ms at 500 Hz .. 0.6 ms at 8 kHz) - a
            broadband splat, as a struck surface answers, not a tone. Levels are the RMS at the
            onset in units of 0.33 x the wash RMS, with P(a > x) ~ x^-2: 700/s around the window
            (sill, wall, ground: 1 .. 7 units, colour 1.3 kHz + 0.4 octave per octave of level,
            +-0.9), 3000/s of spray (0.45 .. 2.4 units, 6 kHz) and 70/s on the pane itself (2.5 .. 6
            units, 4 kHz, the same noise on both sides: a place in the image); the heaviest of
            those thump the glass (a second, duller burst and three modes at 0.3-2.8 kHz ringing
            for 3-9 ms). (3) 220 plinks/s: bubbles in the water film ringing at their Minnaert
            frequency (2.2-9 kHz, van den Doel damping d = 0.043 f + 0.0014 f^1.5, rising a
            little). (4) About 1.6 closer drops per second, peaking 13 +- 2.5 dB over the wash
            RMS: drips (a bubble at 1.1-3.6 kHz after the click of the impact, 40 % with a second
            one) and dull pats on the sill (190-420 Hz). Gusts: the log-rate follows a
            0.03-0.3 Hz random process (sigma 0.30) plus squalls that multiply the rate by 1.6 to
            2.5 for about a second.
surf        Seven octave bands of noise (160 Hz .. 10 kHz). Every wave (cycle 8-14 s by
            ``density``, nominally 10.5 s, rounded to whole waves per loop and jittered by +-20 %)
            has its own strength, length, tilt and travel direction: the low bands swell 2.6 s
            before the break, the crash peaks later the higher the band (0 .. 0.6 s) and decays
            with T60 6.3 s (160 Hz) .. 3.3 s (10 kHz); the backwash is a second hump 2.4-4 s
            after the break whose peak arrives later in higher bands (the hiss of retreating foam
            rises in pitch); 35 % of waves break a second time, small laps fill the lulls. The
            break travels along the beach (pan path of 3-4 s). Envelopes are made lumpy by
            log-normal 0.7-6 Hz turbulence shared between neighbouring bands; a distant roar
            stays 7 dB (160 Hz) .. 16 dB (10 kHz) under an average crash; foam fizz is a grain process
            (3.5-12 kHz, up to 1500/s in the backwash, P(a > x) ~ x^-2, loudest pops 8 dB over
            the bed RMS).
wind        Wind speed is log-normal: U = exp(0.18 * (slow 0.04-0.30 Hz + 0.3 * fast 0.35-2.6 Hz)),
            seen with a lag and local turbulence from the left and the right. Whoosh: noise
            (-4 dB/oct) through a low-pass at 480 Hz * U^1.1 with level ~ U^1.9. Four whistling
            resonances (330 / 640 / 1180 / 2050 Hz, +-12 %) whose frequency follows U^0.75 and
            whose Q (5 .. 24) and level rise once the local speed passes a threshold. Leaves:
            1.8-9 kHz noise ~ U^1.7 with a 6-30 Hz rustle, 16 dB down.
night       Crickets as pulse trains with species-like parameters: field cricket (4.3-5.1 kHz,
            3-4 pulses of 17-22 ms every 30-40 ms, 1.6-3.2 chirps/s), snowy tree cricket
            (2.55-3.15 kHz, 5-8 pulses at 45-55/s, 1.9-2.7 chirps/s, neighbours synchronised),
            tree-cricket trill (3.3-4.1 kHz, 36-50 pulses/s, continuous), ground cricket
            (6.4-7.6 kHz tinkle, 13-20 pulses/s). Each pulse rises for a third of its length,
            glides down 1.2-3.5 % and carries -26 / -34 dB of 2nd / 3rd harmonic; the tempo of
            every singer drifts by +-0.3 periods over 3-30 s. Nine individuals at different
            distances and pan positions, heard through a diffuse scatter field (grass), far
            ones through a 1.0 s outdoor tail; singers pause now and then. A distant owl (five
            soft hoots at 310-400 Hz, or a quavering 0.8 kHz call) or frog (croaks: 60-95 Hz pulse
            train through 0.6 / 1.25 / 2.3 kHz formants) about every 36 s - most 16 s loops have
            one or none; very quiet pink air underneath (21 dB down).
forest      Day. Six birds (3 .. 11) out of six voices - two-note tit, wren trill, warbler,
            chip calls, thin 7-8 kHz "tsee", mellow thrush phrase - plus a rare distant woodpecker
            roll (about every 40 s). Each bird is an individual with its own repertoire, pitch,
            distance (level, reverb share, loss of harmonics) and pan, singing phrases separated
            by log-normal pauses of 2-9 s. Syllables are FM chirps: log-frequency Bezier glides with
            raised-cosine envelopes, 2nd / 3rd harmonics and a little vibrato or tremolo (18-62 Hz)
            where the species has it; the stereotyped songs (tit, wren, tsee) repeat their notes
            closely but never exactly (+-0.4-0.6 % in pitch, +-3-5 % in length, +-0.5-1 dB, the
            tit's first motif softer). Scatter field of the trunks plus a 0.8 s tail for the far
            birds. Leaves: 2-9 kHz hiss plus a rustle grain process (700/s * breeze^2,
            P(a > x) ~ x^-2), 6.5 dB under the birds.
vinyl       White groove noise through the RIAA playback curve (3180 / 318 / 75 us) and a 14 kHz
            cartridge low-pass, tilted a further -1.5 dB/oct (surface noise is bass-heavy), L/R
            correlation 0.3, breathing once and twice per revolution. Crackle is groove defects
            through the same playback chain (``_clicks``): the stylus rides over a bump with
            exponential flanks, the cartridge reads its velocity and the RIAA curve integrates
            that again above 2.1 kHz, so a click is roughly the bump itself and its length sets
            its top end (flat to 8 kHz for 40 us, to 800 Hz for 400 us) - small defects tick, big
            ones pop. Levels are peaks over the RMS of the surface noise around them (they ride its
            breathing), none over 9.5 dB: the loudest then stand about as high over the 20 ms
            around them as the noise's own crests do (about 14 dB in 5 ms windows), so that the
            surface stays a texture under a quiet passage. Dust ticks 25/s: log-normal, 5 +- 1.5 dB,
            folded back at 9.5 dB, so most are 3-7 dB under the loudest; about 13 a second stand
            out of the top end of the surface, 3 of them by 6 dB or more; length 40 us x 2^(0.7 per
            1.8 dB of level, +-0.6), 12-320 us, so the louder ticks are the longer, duller ones;
            35 % of them in short "frying" clusters, 2 dB lower and finer. A pop about every 11 s
            (a 0.25-0.9 ms bump with an abrupt edge, 7-9.5 dB), one or two scratches locked to the
            rotation (period = dur / round(dur / 1.8 s): the same 45-130 us gouge with its raised
            rim every turn, 5.5 dB). Every click has its own direction of stylus motion: lateral
            (both channels alike), one groove wall, or vertical (out of phase). Faint 110-240 Hz
            rumble 12 dB under the surface noise, turning with the platter.
hiss        Tape hiss: white up to 2.27 kHz (70 us), +6 dB/oct up to 6.8 kHz, 2-pole low-pass at
            11.5 kHz; level wanders +-0.8 dB (0.08-1.5 Hz, mostly common to both tracks), the top
            end drifts +-2.5 dB (azimuth), a brief HF drop-out about every 14 s.
space       Pitch-neutral. Deep drone: -5 dB/oct noise through three slowly wandering resonances
            (140-320, 280-700, 600-1600 Hz, never below 150 Hz, Q 2.6-5.4: never narrow enough
            for a pitch). Shimmer, 15 dB down: an inharmonic cloud of 17 partials per octave
            between 2 and 11 kHz (above the range where pitch is strong), stratified at random
            in log-frequency (no scale grid), each 0.8-5 Hz wide so that it fades and beats at
            its own rate; three sub-clouds swell independently over 7-30 s. This cloud is the one
            layer made with a cross-fade (``core.crossfade_loop``, 2 s).
underwater  Muffled rumble: -6 dB/oct noise through a resonant low-pass that follows slow pressure
            waves (360 Hz * exp(0.5 P), P a 0.06-0.3 Hz random process, level +-2.4 dB), a
            wandering flow band around 620 Hz, and bubbles after van den Doel: f0 = 3 / r
            (r = 0.7-6 mm: 0.5-4.3 kHz), damping d = 0.043 f + 0.0014 f^1.5, frequency rising as
            f0 (1 + xi d t): single bubbles 1.3/s and streams of 6-25 bubbles about every 7 s,
            the biggest and nearest peaking about 17 dB over the rumble RMS; faint snapping crackle
            (35/s, 2.2-6 kHz) on top; everything through a 3.6 kHz low-pass.
city        A late-night window: distant traffic wash (-3 dB/oct to 400 Hz, -7 dB/oct above,
            closed-window low-pass at 2.5 kHz), room tone, a car passing every ~7 s as a
            Lorentzian swell (1 / (1 + (t / w)^2), w 0.7-1.9 s) in six octave bands (tyre hiss
            rolled off above 3.5 kHz and gone by 9 kHz) that brightens at the closest point and
            crosses the image, and very rarely (about every 90 s: one 16 s loop in six) a far-off
            train (rumble with soft rail clatter) or a distant siren wail, both smeared by street
            reverberation (1.7 s).
"""
from __future__ import annotations

import math

import numpy as np

from . import fx
from .core import LN1000, SR, TAU, crossfade_loop, db2lin, fast_len, peak, rms, rng_for, soft_limit, to_f32
from .filt import response, svf_tv

VERSION = 2

BEDS = ("rain", "surf", "wind", "night", "forest", "vinyl", "hiss", "space", "underwater", "city")
MACROS = ("tone", "motion", "air", "width", "density")
LEVEL_DB = -26.0                 # RMS of a bed, both channels pooled (contract calibration)

_CTL = 250.0                     # control rate of envelopes and modulation curves, Hz
_MIN_DUR, _MAX_DUR = 0.25, 120.0
_CTX_S = 0.3                     # periodic context for linear filters on the ring, seconds
_GRAIN_BUDGET = 1_500_000        # grain-matrix elements per batch
_SQRT2 = math.sqrt(2.0)
_RAIN_UNIT = 0.33               # RMS of the faintest rendered rain splat re wash RMS


# ----------------------------------------------------------------------------- small helpers

def _num(v, default: float) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _lin3(x: float, lo: float, mid: float, hi: float) -> float:
    """Piecewise-linear map of a 0..1 macro through (0, lo), (0.5, mid), (1, hi)."""
    return mid + (mid - lo) * (2.0 * x - 1.0) if x < 0.5 else mid + (hi - mid) * (2.0 * x - 1.0)


def _geo3(x: float, lo: float, mid: float, hi: float) -> float:
    """Piecewise-geometric map of a 0..1 macro through (0, lo), (0.5, mid), (1, hi)."""
    return math.exp(_lin3(x, math.log(lo), math.log(mid), math.log(hi)))


class _Ctx:
    """Everything a bed builder needs: ring size, macro values, named random streams."""

    __slots__ = ("kind", "n", "dur", "seed", "tone", "motion", "air", "width", "density", "info")

    def __init__(self, kind: str, n: int, seed: int, macro, info):
        self.kind = kind
        self.n = n
        self.dur = n / SR
        self.seed = seed
        m = macro if isinstance(macro, dict) else {}
        for key in MACROS:
            setattr(self, key, min(1.0, max(0.0, _num(m.get(key, 0.5), 0.5))))
        self.info = info

    def rng(self, *purpose) -> np.random.Generator:
        return rng_for("atmos", self.kind, self.seed, *purpose)

    def note(self, name: str, times) -> None:
        """Record event times (seconds) for the statistics in the report (debug only)."""
        if self.info is not None:
            self.info.setdefault("events", {})[name] = np.sort(np.asarray(times, dtype=np.float64) % self.dur)

    def layer(self, name: str, x: np.ndarray) -> np.ndarray:
        """Record a layer's level before the finishing stage (debug only); returns ``x``."""
        if self.info is not None:
            self.info.setdefault("layers", {})[name] = (rms(x), peak(x))
        return x


# ----------------------------------------------------------------------------- periodic control curves

def _ctl_len(dur: float) -> int:
    return max(32, int(math.ceil(dur * _CTL)))


def _wander(rng: np.random.Generator, dur: float, f_lo: float, f_hi: float, slope: float = -1.0,
            k: int = 1, m: int | None = None) -> np.ndarray:
    """``k`` periodic Gaussian control curves (zero mean, unit variance) of ``m`` points per loop.

    The curves are built from the loop's own harmonics j / dur between ``f_lo`` and ``f_hi`` Hz
    with power ~ f^slope, so they wrap around without a seam. If the loop is shorter than the
    slowest wanted period the nearest harmonic is used instead.
    """
    m = m or _ctl_len(dur)
    fk = np.arange(m // 2 + 1) / dur
    band = (fk >= f_lo) & (fk <= f_hi)
    band[0] = False
    if not band.any():
        j = int(np.clip(round(math.sqrt(f_lo * f_hi) * dur), 1, len(fk) - 1))
        band[j] = True
    mag = np.zeros(len(fk))
    mag[band] = fk[band] ** (0.5 * slope)
    z = (rng.standard_normal((k, len(fk))) + 1j * rng.standard_normal((k, len(fk)))) * mag
    c = np.fft.irfft(z, m, axis=1)
    c /= np.sqrt(np.mean(c * c, axis=1, keepdims=True)) + 1e-30
    return c[0] if k == 1 else c


def _up(c: np.ndarray, n: int) -> np.ndarray:
    """Periodic linear interpolation of control curves (..., m) to n audio samples."""
    c = np.asarray(c, dtype=np.float64)
    m = c.shape[-1]
    x = np.arange(n) * (m / n)
    xp = np.arange(m + 1)
    flat = c.reshape(-1, m)
    out = np.empty((flat.shape[0], n))
    for i, row in enumerate(flat):
        out[i] = np.interp(x, xp, np.append(row, row[0]))
    return out.reshape(c.shape[:-1] + (n,))


def _rel(tc: np.ndarray, t0: float, dur: float) -> np.ndarray:
    """Time of ring positions ``tc`` relative to an event at ``t0``, wrapped to [-dur/2, dur/2)."""
    return (tc - t0 + 0.5 * dur) % dur - 0.5 * dur


def _images(tc: np.ndarray, t0: float, dur: float, shape, reach: float) -> np.ndarray:
    """Sum ``shape(time since t0)`` over the periodic images of an event (for envelopes whose
    tails are longer than the loop). ``reach`` = how far (seconds) the shape extends either side."""
    k = int(math.ceil(reach / dur)) + 1
    out = np.zeros(len(tc))
    for j in range(-k, k + 1):
        out += shape(tc - t0 + j * dur)
    return out


def _poisson(rng: np.random.Generator, dur: float, rate) -> np.ndarray:
    """Sorted event times (seconds) of a Poisson process on the ring. ``rate`` (events per
    second) is a number or a periodic control curve."""
    if np.ndim(rate) == 0:
        k = int(rng.poisson(max(0.0, float(rate)) * dur))
        return np.sort(rng.random(k)) * dur
    rate = np.maximum(np.asarray(rate, dtype=np.float64), 0.0)
    m = len(rate)
    cum = np.concatenate([[0.0], np.cumsum(rate)]) * (dur / m)
    k = int(rng.poisson(cum[-1]))
    if k == 0 or cum[-1] <= 0.0:
        return np.zeros(0)
    u = np.sort(rng.random(k)) * cum[-1]
    return np.interp(u, cum, np.linspace(0.0, dur, m + 1))


def _thinned(rng: np.random.Generator, dur: float, top, share: float):
    """Sparse events whose number follows a macro: candidates at ``top`` per second (a number or a
    periodic curve: the most the macro can ask for) and a mask of the ones that exist when only
    ``share`` (0..1) of them are wanted. Callers draw the properties of every candidate, so that
    raising the macro adds events to the ones already there instead of dealing a new hand."""
    t = _poisson(rng, dur, top)
    return t, rng.random(len(t)) < share


def _stochastic_count(rng: np.random.Generator, lam: float) -> int:
    """floor(lam) plus one more with probability frac(lam): rare events at the right long-run rate."""
    base = int(math.floor(max(0.0, lam)))
    return base + (1 if rng.random() < lam - base else 0)


def _pan_gains(pan):
    """Constant-power pan (-1 .. 1) -> (gl, gr), unity at the centre (works on arrays)."""
    th = (np.clip(pan, -1.0, 1.0) + 1.0) * (math.pi / 4.0)
    return np.cos(th) * _SQRT2, np.sin(th) * _SQRT2


# ----------------------------------------------------------------------------- ring primitives

def _ext(x: np.ndarray, pre: int, post: int = 0) -> np.ndarray:
    """Periodic extension of ring ``x`` (last axis) by ``pre`` samples before and ``post`` after."""
    n = x.shape[-1]
    if pre == 0 and post == 0:
        return x
    if pre <= n and post <= n:
        return np.concatenate([x[..., n - pre:], x, x[..., :post]], axis=-1)
    return x[..., np.arange(-pre, n + post) % n]


def _ring_filter(x: np.ndarray, spec, pre: float = _CTX_S, post: float = _CTX_S):
    """Circular LTI filtering of a ring: ``spec`` is a ``filt`` EQ spec, a response callable
    ``h(f)``, or a list of those (then a list of outputs is returned, sharing one forward FFT)."""
    n = x.shape[-1]
    a, b = int(pre * SR), int(post * SR)
    xe = _ext(np.asarray(x, dtype=np.float64), a, b)
    nfft = fast_len(xe.shape[-1])
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    sp = np.fft.rfft(xe, nfft, axis=-1)

    def one(s):
        h = s(f) if callable(s) else response(f, s)
        return np.fft.irfft(sp * h, nfft, axis=-1)[..., a:a + n]

    if isinstance(spec, list) and spec and (callable(spec[0]) or isinstance(spec[0], list)):
        return [one(s) for s in spec]
    return one(spec)


def _band_weights(f: np.ndarray, centers) -> list[np.ndarray]:
    """Raised-cosine (in log f) partition of unity around ``centers`` (as ``gen.noise_bands``)."""
    lf = np.log2(np.maximum(f, 1e-3))
    lc = np.log2(np.asarray(centers, dtype=np.float64))
    out = []
    prev = np.zeros_like(lf)
    for b in range(len(lc)):
        if b + 1 < len(lc):
            u = np.clip((lf - lc[b]) / (lc[b + 1] - lc[b]), 0.0, 1.0)
            lo = 0.5 + 0.5 * np.cos(np.pi * u)
        else:
            lo = np.ones_like(lf)
        out.append(lo - prev)
        prev = lo
    return out


def _ring_bands(x: np.ndarray, centers, shape=None) -> np.ndarray:
    """Split ring ``x`` into adjacent bands around ``centers`` -> (B, *x.shape), each band scaled
    to unit RMS. ``shape`` is an optional EQ spec applied to all bands first."""
    n = x.shape[-1]
    a = int(_CTX_S * SR)
    xe = _ext(np.asarray(x, dtype=np.float64), a, a)
    nfft = fast_len(xe.shape[-1])
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    sp = np.fft.rfft(xe, nfft, axis=-1)
    if shape:
        sp = sp * response(f, shape)
    out = np.empty((len(centers),) + x.shape)
    for b, w in enumerate(_band_weights(f, centers)):
        y = np.fft.irfft(sp * w, nfft, axis=-1)[..., a:a + n]
        out[b] = y / (rms(y) + 1e-30)
    return out


def _ring_band_iter(x: np.ndarray, centers, shape=None):
    """As ``_ring_bands``, but one band at a time (lowest first), so that only one is in memory."""
    n = x.shape[-1]
    a = int(_CTX_S * SR)
    xe = _ext(np.asarray(x, dtype=np.float64), a, a)
    nfft = fast_len(xe.shape[-1])
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    sp = np.fft.rfft(xe, nfft, axis=-1)
    del xe
    if shape:
        sp = sp * response(f, shape)
    for w in _band_weights(f, centers):
        y = np.fft.irfft(sp * w, nfft, axis=-1)[..., a:a + n]
        yield y / (rms(y) + 1e-30)


def _ring_svf(x: np.ndarray, fc, q, mode: str = "lp", block: int = 64, warm: float = 0.4) -> np.ndarray:
    """``filt.svf_tv`` around the ring: periodic warm-up, periodic control curves (arrays of n)."""
    a = int(warm * SR)
    fce = fc if np.ndim(fc) == 0 else _ext(np.asarray(fc), a)
    qe = q if np.ndim(q) == 0 else _ext(np.asarray(q), a)
    return svf_tv(_ext(x, a), fce, qe, mode, block=block)[..., a:]


def _ring_conv(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Circular convolution of ring ``x`` (2, n) with an impulse response (2, L)."""
    n = x.shape[-1]
    ir = np.asarray(ir, dtype=np.float64)
    a = ir.shape[-1]
    xe = _ext(x, a)
    nfft = fast_len(xe.shape[-1] + 1)
    y = np.fft.irfft(np.fft.rfft(xe, nfft, axis=-1) * np.fft.rfft(ir, nfft, axis=-1), nfft, axis=-1)
    return y[..., a:a + n]


def _add(buf: np.ndarray, x: np.ndarray, start: int, gl: float = 1.0, gr: float | None = None) -> None:
    """Wrap-add one event (mono (L,) or stereo (2, L)) onto the stereo ring at sample ``start``."""
    n = buf.shape[1]
    gr = gl if gr is None else gr
    length = x.shape[-1]
    xl, xr = (x, x) if x.ndim == 1 else (x[0], x[1])
    start %= n
    if start + length <= n:
        buf[0, start:start + length] += xl * gl
        buf[1, start:start + length] += xr * gr
        return
    idx = (start + np.arange(length)) % n
    buf[0] += np.bincount(idx, xl * gl, n)
    buf[1] += np.bincount(idx, xr * gr, n)


def _scatter(buf: np.ndarray, i0: np.ndarray, g: np.ndarray, gl: np.ndarray, gr: np.ndarray,
             shift: np.ndarray | None = None) -> None:
    """Wrap-add K grains ``g`` (K, L) starting at samples ``i0`` with per-grain channel gains;
    ``shift`` delays the right channel by whole samples (inter-channel time difference)."""
    n = buf.shape[1]
    if g.shape[0] == 0:
        return
    idx = (i0[:, None] + np.arange(g.shape[1])[None, :]) % n
    buf[0] += np.bincount(idx.ravel(), (g * gl[:, None]).ravel(), n)
    if shift is not None:
        idx = (idx + shift[:, None]) % n
    buf[1] += np.bincount(idx.ravel(), (g * gr[:, None]).ravel(), n)


def _grains(buf: np.ndarray, t0, amp, freq, tau, phase, pan, itd=None, chirp=None, attack=None,
            cut: float = 7.0, max_s: float = 0.6) -> None:
    """Scatter exponentially decaying sinusoidal grains onto the stereo ring.

    Per grain: start time ``t0`` (s), peak amplitude, frequency (Hz), e-fold time ``tau`` (s),
    start phase (rad), pan (-1..1); optional ``itd`` (s, right later than left), ``chirp``
    (relative frequency rise per second: f(t) = f (1 + chirp t)) and ``attack`` (s, 1 - exp).
    This one shape covers rain ticks, glass and sill modes, Minnaert bubbles, foam fizz, leaf
    rustle, formant pulses and snapping crackle. Grains are batched by length.
    """
    k = len(t0)
    if k == 0:
        return
    t0 = np.asarray(t0, dtype=np.float64)
    bc = lambda v: np.broadcast_to(np.asarray(v, dtype=np.float64), (k,))
    amp, freq, tau, phase, pan = bc(amp), bc(freq), bc(tau), bc(phase), bc(pan)
    length = (np.minimum(np.ceil(cut * tau * SR), max_s * SR)).astype(np.int64) + 2
    i0 = np.floor(t0 * SR).astype(np.int64)
    gl, gr = _pan_gains(pan)
    shift = None if itd is None else np.round(bc(itd) * SR).astype(np.int64)
    chirp = None if chirp is None else bc(chirp)
    attack = None if attack is None else bc(attack)
    order = np.argsort(length, kind="stable")
    ls = length[order]
    a = 0
    while a < k:
        lc = max(32, 1 << int(ls[a] - 1).bit_length())
        b = int(np.searchsorted(ls, lc, side="right"))
        b = max(a + 1, min(b, a + max(1, _GRAIN_BUDGET // lc)))
        sel = order[a:b]
        lc = int(min(lc, ls[b - 1] + 1)) if b - a == 1 else lc
        t = np.arange(lc) / SR
        tt = t[None, :]
        if chirp is None:
            ph = (TAU * freq[sel, None]) * tt + phase[sel, None]
        else:
            ph = (TAU * freq[sel, None]) * (tt + (0.5 * chirp[sel, None]) * (tt * tt)) + phase[sel, None]
        g = np.sin(ph)
        g *= np.exp(-tt / tau[sel, None])
        if attack is not None:
            g *= 1.0 - np.exp(-tt / np.maximum(attack[sel, None], 1e-6))
        g *= amp[sel, None]
        m = max(2, lc // 8)
        g[:, -m:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(m) + 1.0) / m)
        _scatter(buf, i0[sel], g, gl[sel], gr[sel], None if shift is None else shift[sel])
        a = b


def _white(rng: np.random.Generator, n: int, channels: int = 2) -> np.ndarray:
    return rng.standard_normal((channels, n))


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (rms(x) + 1e-30)


def _bursts(bands, dur: float, sets, taus, gains=None, spread: float = 1.5, div: int = 4) -> np.ndarray:
    """Noise-burst grains on the ring -> (2, n): every event is a decaying burst of band noise.

    ``bands`` yields unit-RMS stereo noise bands (2, n) one octave apart, lowest first (see
    ``_ring_band_iter``), independent left and right. ``sets`` is a list of event sets
    (t0, amp, pan, centre, point): event k starts at ``t0[k]`` s with RMS amplitude ``amp[k]``
    and has its own colour, a bell around the fractional band index ``centre[k]`` whose power
    falls to 1/e ``spread`` / sqrt(2) bands away, so it excites two or three neighbouring bands at
    once - a broadband impact (a struck pane or sill answers with hundreds of modes), not a tone.
    Band b decays with the e-fold time ``taus[b]`` (the top of an impact dies first) and is scaled
    by ``gains[b]``. The variance of each band is a shot process at 1/``div`` of the sample rate:
    overlapping bursts add in power, exactly as independent grains would. The level follows the
    pan; the carrier noise differs left and right (a diffuse crowd), except in a set with ``point``
    true, whose events use one carrier for both sides - the left band half a loop later, which is
    independent of both - and so have a place in the image.
    """
    out = None
    for b, band in enumerate(bands):
        n = band.shape[-1]
        if out is None:
            out = np.zeros((2, n))
            m = int(math.ceil(n / div))
            rate = m / dur                                       # control samples per second
            pre = []
            for t0, amp, pan, centre, point in sets:
                gl, gr = _pan_gains(np.asarray(pan, dtype=np.float64))
                a2 = np.asarray(amp, dtype=np.float64) ** 2
                pre.append((np.floor(np.asarray(t0, dtype=np.float64) * rate).astype(np.int64) % m,
                            a2 * gl * gl, a2 * gr * gr, np.asarray(centre, dtype=np.float64), point))
        kd = max(0.5 * float(taus[b]) * rate, 0.05)             # e-fold time of the power, control samples
        kern = np.exp(-np.arange(int(math.ceil(18.0 * kd)) + 1) / kd)
        kern = np.stack([kern, kern])
        g = 1.0 if gains is None else float(gains[b])
        for j, pl, pr, centre, point in pre:
            if len(j) == 0:
                continue
            w = np.exp(-((b - centre) / spread) ** 2)
            p = _ring_conv(np.stack([np.bincount(j, pl * w, m), np.bincount(j, pr * w, m)]), kern)
            env = np.sqrt(np.maximum(_up(p, n), 0.0))
            if g != 1.0:
                env *= g
            out += env * (np.roll(band[0], n // 2) if point else band)
    return out


def _space_ir(seed: int, t60: float, bright: float, span: float, count: int, lo_cut: float = 350.0,
              hi_cut: float = 9000.0) -> np.ndarray:
    """Outdoor scattering tail (trees, streets) for the *distant* sources of a scene."""
    return fx.reverb_ir(t60=t60, predelay=0.012, bright=bright, bass_mult=0.8, er_level_db=-5.0,
                        er_span=span, er_count=count, build=0.03, lo_cut=lo_cut, hi_cut=hi_cut,
                        width=1.0, seed=1000 + seed % 9973)


def _scatter_field(dry: np.ndarray, seed: int, amount: float, span: float = 0.045) -> np.ndarray:
    """Add the diffuse near field of an outdoor scene: the mono sum of the direct sound through a
    short dense stereo scattering response (trunks, leaves, grass), which widens point sources
    without a room-like tail."""
    ir = fx.reverb_ir(t60=0.22, predelay=0.004, bright=0.6, bass_mult=0.8, er_level_db=0.0, er_span=span,
                      er_count=22, build=0.01, lo_cut=500.0, hi_cut=11000.0, width=1.0, seed=2000 + seed % 9973)
    m = 0.5 * (dry[0] + dry[1])
    return dry + amount * _ring_conv(np.stack([m, m]), ir)


# ----------------------------------------------------------------------------- finishing

def _side_weight(f: np.ndarray, lo: float = 150.0, hi: float = 210.0) -> np.ndarray:
    """0 below ``lo`` (mono), 1 above ``hi`` (wide), raised cosine in log-frequency between."""
    u = np.clip(np.log(np.maximum(f, 1e-3) / lo) / math.log(hi / lo), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def _finish(x: np.ndarray, c: _Ctx, hp: float = 120.0, order: int = 4, side: float = 0.85,
            tilt: float = 1.2, shelf: float = 4.0, lp: float | None = None, extra=()) -> np.ndarray:
    """High-pass, tone tilt, air shelf, mono lows, width, calibration -> float32 (2, n)."""
    n = x.shape[-1]
    a = int(_CTX_S * SR)
    # a loop that leans to one side for its whole length is a mix problem: level the two channels
    pl, pr = rms(x[0]), rms(x[1])
    if pl > 0.0 and pr > 0.0:
        g = min(1.26, max(0.794, math.sqrt(pr / pl)))
        x = x * np.array([[g], [1.0 / g]])
    xe = _ext(x, a, a)
    nfft = fast_len(xe.shape[-1])
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    spec = [("bhp", hp, order)]
    t = (2.0 * c.tone - 1.0) * tilt
    if abs(t) > 1e-9:
        spec.append(("tilt", t, 1000.0))
    s = (2.0 * c.air - 1.0) * shelf
    if abs(s) > 1e-9:
        spec.append(("hs", 6500.0, s))
    if lp:
        spec.append(("lp", lp, 0.7071))
    spec.extend(extra)
    h = response(f, spec)
    sp = np.fft.rfft(xe, nfft, axis=-1)
    gw = 2.0 * c.width * side if c.width <= 0.5 else side + (2.0 * c.width - 1.0) * (1.06 - side)
    mid = (0.5 * h) * (sp[0] + sp[1])
    sd = (0.5 * gw) * (h * _side_weight(f)) * (sp[0] - sp[1])
    y = np.fft.irfft(np.stack([mid + sd, mid - sd]), nfft, axis=-1)[:, a:a + n]
    return _calibrate(y)


def _calibrate(y: np.ndarray, level_db: float = LEVEL_DB, ceiling: float = 0.891) -> np.ndarray:
    """Scale to the contract RMS; peaks above -1 dBFS (rare: a pop, a close drop) meet a soft knee."""
    target = db2lin(level_db)
    limited = False
    for _ in range(4):
        r = rms(y)
        if r < 1e-12:
            return to_f32(y)
        y = y * (target / r)
        if peak(y) <= ceiling:
            break
        y = soft_limit(y, ceiling)
        limited = True
    if limited:                                   # the knee works per channel: fold the lows back to the middle
        sd = _ring_filter(0.5 * (y[0] - y[1]), _side_weight)
        mid = 0.5 * (y[0] + y[1])
        y = np.stack([mid + sd, mid - sd])
    pk = peak(y)
    if pk > 0.98:
        y = y * (0.98 / pk)
    return to_f32(y)


# ============================================================================= rain

_RAIN_FC = np.array([500.0, 1000.0, 2000.0, 4000.0, 8000.0])      # octave bands of the drop bursts, Hz
_RAIN_TAU = np.array([0.0042, 0.0027, 0.0017, 0.0010, 0.0006])     # e-fold time of a splat per band, s
# drop populations: name, drops per second, faintest and loudest onset RMS (in _RAIN_UNIT), colour centre
# (octaves above the lowest band) of the faintest, its rise per octave of amplitude, its scatter, pan range
_RAIN_DROPS = (("around", 700.0, 1.0, 7.0, 1.4, 0.40, 0.9, 0.95),    # sill, wall, ground, leaves
               ("spray", 3000.0, 0.45, 2.4, 3.6, 0.20, 0.6, 0.95),   # small drops and splash droplets
               ("pane", 70.0, 2.5, 6.0, 3.0, 0.15, 0.7, 0.80))       # on the glass itself: short bright ticks
_RAIN_TRIM = np.array([0.0, 0.0, 0.0, 0.5, 3.0])                    # dB per band


def _rain(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    tc = np.arange(m) * (dur / m)
    dens = _geo3(c.density, 0.25, 1.0, 4.0)
    fscale = 2.0 ** (0.9 * (c.tone - 0.5))
    r = c.rng("gusts")
    depth = _lin3(c.motion, 0.06, 0.30, 0.70)
    inten = np.exp(depth * _wander(r, dur, 0.03, 0.30, -1.0, m=m))
    squalls = _poisson(r, dur, _lin3(c.motion, 0.0, 0.07, 0.22))
    for t0 in squalls:                               # wind throws a sheet of rain at the glass
        tau = _rel(tc, t0, dur)
        w_r, w_f = r.uniform(0.15, 0.4), r.uniform(0.5, 1.3)
        bump = np.where(tau < 0.0, np.exp(-0.5 * (tau / w_r) ** 2), np.exp(-0.5 * (tau / w_f) ** 2))
        inten *= 1.0 + r.uniform(0.6, 1.5) * bump
    inten /= inten.mean()
    c.note("squalls", squalls)
    rate = dens ** 0.75 * inten                      # drops per second, relative

    # 1. the soft wash of the rain further out, heard through the glass: millions of drops, Gaussian
    r = c.rng("wash")
    fw = 1250.0 * fscale
    wash = _unit(_ring_filter(_white(r, n), [("hp", 350.0, 0.7), ("lp1", fw), ("lp", 3.3 * fw, 0.7)]))
    sway = inten[None, :] ** 0.5 * np.exp(0.07 * _wander(r, dur, 0.05, 0.5, -1.0, k=2, m=m))
    wash *= _up(sway, n) * dens ** 0.375

    # 2. drops as broadband splats (levels: RMS at the onset, in units of the wash RMS). Sources on a
    #    wetted surface around the listener give amplitudes ~ 1 / distance, so P(a > x) ~ x^-2: every
    #    octave of amplitude carries the same energy - many faint splats, few loud ones. The faint end
    #    of that law is the wash; the nearer a drop, the louder and the brighter it is.
    r = c.rng("drops")
    bands = _ring_band_iter(_white(r, n), _RAIN_FC * fscale, [("hp", 300.0, 0.7), ("lp1", 5000.0 * fscale),
                                                              ("lp", 15000.0, 0.7)])
    ev = []
    for name, per_s, a_lo, a_hi, c0, slope, sd, wide in _RAIN_DROPS:
        t = _poisson(r, dur, per_s * rate)
        k = len(t)
        a = a_lo / np.sqrt(1.0 - r.random(k) * (1.0 - (a_lo / a_hi) ** 2))
        ev.append((t, a, r.uniform(-wide, wide, k), c0 + slope * np.log2(a / a_lo) + sd * r.standard_normal(k)))
        c.note(name, t)
    far = [np.concatenate([e[i] for e in ev[:-1]]) for i in range(4)]
    # the last population is the pane itself: single ticks with a place in the image (one carrier for
    # both sides); a heavy drop also thumps the pane (a second, duller burst) ...
    t2, a2, p2, c2 = ev[-1]
    hv = a2 > 0.7 * _RAIN_DROPS[-1][3]
    kh = int(hv.sum())
    pane = [np.concatenate([t2, t2[hv]]), np.concatenate([a2, 0.5 * a2[hv]]), np.concatenate([p2, p2[hv]]),
            np.concatenate([c2, r.uniform(-0.3, 0.7, kh)])]
    unit = _RAIN_UNIT * dens ** 0.3                  # light rain has smaller, softer drops
    drops = unit * _bursts(bands, dur, [(far[0], far[1], far[2], np.clip(far[3], -0.4, 4.4), False),
                                        (pane[0], pane[1], pane[2], np.clip(pane[3], -0.4, 4.4), True)],
                           _RAIN_TAU, db2lin(_RAIN_TRIM))
    ring = np.zeros((2, n))                          # ... and a few of its modes ring for some milliseconds
    for lo, hi, g in ((300.0, 620.0, 0.26), (700.0, 1400.0, 0.20), (1500.0, 2800.0, 0.15)):
        _grains(ring, t2[hv], g * unit * a2[hv] * np.exp(0.35 * r.standard_normal(kh)), r.uniform(lo, hi, kh),
                r.uniform(0.003, 0.009, kh), 0.0, p2[hv], 0.0003 * p2[hv])

    # 3. plinks: bubbles caught in the water film ring at their Minnaert frequency (rising a little)
    r = c.rng("plinks")
    t3 = _poisson(r, dur, 220.0 * rate)
    k3 = len(t3)
    f0 = np.exp(r.uniform(math.log(2200.0), math.log(9000.0), k3)) * fscale
    dmp = 0.043 * f0 + 0.0014 * f0 ** 1.5
    a3 = 0.5 / np.sqrt(1.0 - r.random(k3) * (1.0 - (0.5 / 4.0) ** 2))
    plinks = np.zeros((2, n))
    _grains(plinks, t3, 0.75 * a3, np.minimum(f0, 15000.0), 1.0 / dmp, 0.0, r.uniform(-0.9, 0.9, k3), None,
            chirp=r.uniform(0.05, 0.2, k3) * dmp, attack=0.00012)

    # 4. occasional closer drops: drips and pats on the sill (peak levels re wash RMS)
    r = c.rng("close")
    tcl, on = _thinned(r, dur, 1.6 * 4.0 ** 0.75 * inten, (dens / 4.0) ** 0.75)
    k = len(tcl)
    c.note("close", tcl[on])
    close = np.zeros((2, n))
    if k:
        which = r.random(k)
        lvl = db2lin(13.0 + np.clip(r.normal(0.0, 2.5, k), -5.0, 4.0)) * on
        pan = r.uniform(-0.9, 0.9, k)
        itd = 0.0003 * pan
        s = which < 0.62                                              # (a) drip: a ringing bubble
        ks = int(s.sum())
        f0 = np.exp(r.uniform(math.log(1100.0), math.log(3600.0), ks)) * fscale
        dmp = 0.043 * f0 + 0.0014 * f0 ** 1.5
        xi = r.uniform(0.06, 0.20, ks)
        _grains(close, tcl[s], 0.8 * lvl[s], f0, 1.0 / dmp, 0.0, pan[s], None, chirp=xi * dmp, attack=0.0003)
        _grains(close, tcl[s] - r.uniform(0.02, 0.045, ks), 0.25 * lvl[s], r.uniform(4000.0, 8000.0, ks),
                0.00015, r.uniform(0, TAU, ks), pan[s], itd[s])
        two = r.random(ks) < 0.4
        f2 = f0[two] * r.uniform(1.25, 1.9, int(two.sum()))
        d2 = 0.043 * f2 + 0.0014 * f2 ** 1.5
        _grains(close, tcl[s][two] + r.uniform(0.02, 0.07, int(two.sum())), 0.4 * lvl[s][two], f2, 1.0 / d2,
                0.0, pan[s][two], None, chirp=0.12 * d2, attack=0.0003)
        s = ~s                                                        # (b) pat on the sill
        ks = int(s.sum())
        _grains(close, tcl[s], 0.9 * lvl[s], r.uniform(190.0, 420.0, ks), r.uniform(0.006, 0.014, ks), 0.0,
                pan[s], None)
        _grains(close, tcl[s], 0.45 * lvl[s], r.uniform(520.0, 950.0, ks), 0.004, 0.0, pan[s], None)
        _grains(close, tcl[s], 0.45 * lvl[s], r.uniform(2000.0, 4500.0, ks), 0.00025, r.uniform(0, TAU, ks),
                pan[s], itd[s])
    out = c.layer("wash", wash) + c.layer("drops", drops) + c.layer("ring", ring) + c.layer("plinks", plinks) \
        + c.layer("close", close)
    return _finish(out, c, hp=120.0, order=4, side=0.85)


# ============================================================================= surf

_SURF_FC = np.array([160.0, 320.0, 640.0, 1280.0, 2560.0, 5120.0, 10240.0])
_SURF_RISE = np.array([2.6, 2.0, 1.3, 0.8, 0.5, 0.4, 0.35])        # swell before the break, s
_SURF_LAG = np.array([0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.60])    # crash peak after the break, s
_SURF_T60 = np.array([6.3, 5.8, 5.3, 4.8, 4.3, 3.8, 3.3])
_SURF_CRASH = np.array([-2.0, 0.0, 0.0, -1.0, -2.5, -5.0, -10.5])  # dB per octave band
_SURF_FLOOR = np.array([-9.0, -10.0, -12.0, -15.0, -18.0, -21.5, -26.5])
_SURF_BACK = np.array([-60.0, -60.0, -30.0, -15.0, -9.0, -7.0, -10.5])
_SURF_BACK_T = np.array([2.4, 2.4, 2.4, 2.6, 3.0, 3.5, 4.0])       # backwash peak after the break, s


def _smooth01(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _surf(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    tc = np.arange(m) * (dur / m)
    r = c.rng("waves")
    period = _geo3(c.density, 14.0, 10.5, 8.0)
    nw = max(1, int(round(dur / period)))
    cyc = dur / nw
    tb = ((np.arange(nw) + r.uniform(-0.2, 0.2, nw)) * cyc + r.uniform(0.0, dur)) % dur
    contrast = _lin3(c.motion, 0.45, 1.0, 1.5)
    height = _lin3(c.motion, -6.0, 0.0, 3.0)      # dB: lapping water .. heavy surf
    zmax = min(1.0, cyc / 9.0) if nw > 1 or cyc < 9.0 else 1.0
    nb = len(_SURF_FC)
    pw = np.zeros((nb, 2, m))                     # wave power envelopes per band and side
    fizz = np.zeros(m)                            # foam activity (drives the fizz grains)
    pan_num = np.zeros(m)
    pan_den = np.full(m, 1e-9)
    waves = []
    for j in range(nw):
        waves.append((tb[j], height + contrast * float(np.clip(r.normal(0.0, 2.0), -4.0, 3.0)), r.uniform(0.8, 1.25) * zmax))
        if r.random() < _lin3(c.density, 0.12, 0.35, 0.7):   # the wave reforms and breaks again on the inner bar
            waves.append((tb[j] + r.uniform(1.2, 2.6) * zmax, -r.uniform(4.0, 8.0), r.uniform(0.55, 0.8) * zmax))
    for _ in range(int(r.poisson(_geo3(c.density, 0.08, 0.22, 0.6) * dur))):    # small laps in the lulls
        waves.append((r.uniform(0.0, dur), -r.uniform(9.0, 15.0), r.uniform(0.25, 0.45)))
    c.note("breaks", [w[0] for w in waves])
    for t_b, s_db, z in waves:
        tilt = r.normal(0.0, 0.9)                 # dB per band: every wave has its own colour
        hold = r.uniform(0.5, 1.5) * z
        p0 = r.uniform(-0.85, 0.85)
        p1 = float(np.clip(p0 + r.choice((-1.0, 1.0)) * r.uniform(0.5, 1.3), -0.9, 0.9))
        back = r.uniform(0.5, 1.4)
        small = z < 0.5
        tau0 = _rel(tc, t_b, dur)
        pan = p0 + (p1 - p0) * _smooth01((tau0 + 0.5) / (3.5 * z + 0.5))
        th = (pan + 1.0) * (math.pi / 4.0)
        gl2 = 0.35 + 1.3 * np.cos(th) ** 2
        gr2 = 0.35 + 1.3 * np.sin(th) ** 2
        for b in range(nb):
            if small and b < 2:
                continue
            a_db = s_db + _SURF_CRASH[b] + tilt * (b - 3)
            rise, lag, t60 = _SURF_RISE[b] * z, _SURF_LAG[b] * z, _SURF_T60[b] * max(z, 0.35)

            def crash(tau, rise=rise, lag=lag, t60=t60, hold=hold):
                att = _smooth01((tau + rise - lag) / rise) ** 1.6
                return att * np.exp((-LN1000 / t60) * np.maximum(tau - lag - hold, 0.0))

            e = db2lin(a_db) * _images(tc, t_b, dur, crash, rise + 2.0 * t60)
            if _SURF_BACK[b] > -40.0 and not small:
                t_bw = hold + _SURF_BACK_T[b] * z

                def wash(tau, t_bw=t_bw, z=z):
                    up = _smooth01((tau - t_bw + 1.3 * z) / (1.3 * z))
                    return up * np.exp((-LN1000 / (2.6 * z)) * np.maximum(tau - t_bw, 0.0))

                eb = db2lin(a_db + _SURF_BACK[b] - _SURF_CRASH[b]) * back * _images(tc, t_b, dur, wash, 8.0)
                if b >= 4:
                    fizz += eb * db2lin(-s_db * 0.5)
                e = np.sqrt(e * e + eb * eb)
            pw[b, 0] += e * e * gl2
            pw[b, 1] += e * e * gr2
            if b == 3:
                pan_num += pan * e * e
                pan_den += e * e
    # lumpy turbulence on the waves, a slowly breathing distant roar underneath
    r = c.rng("lumps")
    sig = np.linspace(0.18, 0.34, nb)[:, None, None] * _lin3(c.motion, 0.6, 1.0, 1.3)
    w = _wander(r, dur, 0.7, 6.0, -1.0, k=2 * nb + 4, m=m)
    wb = w[:2 * nb + 2].reshape(nb + 1, 2, m)             # neighbouring bands share their turbulence
    lumps = np.exp(sig * (0.57 * (wb[:-1] + wb[1:]) + 0.42 * (w[-2] + w[-1])[None, None, :]))
    floor = db2lin(_SURF_FLOOR)[:, None, None] \
        * np.exp(0.18 * _wander(r, dur, 0.05, 0.6, -1.0, k=nb * 2, m=m).reshape(nb, 2, m))
    env = np.sqrt(pw * lumps * lumps + floor * floor)
    r = c.rng("noise")
    bands = _ring_bands(_white(r, n), _SURF_FC, [("lp1", 9000.0), ("lp1", 9000.0)])
    out = np.zeros((2, n))
    for b in range(nb):
        out += bands[b] * _up(env[b], n)
    # foam fizz: bubbles bursting in the retreating sheet of water
    r = c.rng("fizz")
    rate = 1500.0 * _geo3(c.air, 0.4, 1.0, 2.2) * fizz / (fizz.max() + 1e-9) if fizz.max() > 0 else 0.0
    t = _poisson(r, dur, rate)
    k = len(t)
    if k:
        pc = np.interp(t, np.append(tc, dur), np.append(pan_num / pan_den, (pan_num / pan_den)[0]))
        pan = np.clip(pc + r.uniform(-0.7, 0.7, k), -1.0, 1.0)
        a = 0.5 / np.sqrt(1.0 - r.random(k) * (1.0 - (0.5 / 3.5) ** 2))    # P(a > x) ~ x^-2 (as the rain)
        fz = np.zeros((2, n))
        _grains(fz, t, a, np.exp(r.uniform(math.log(3500.0), math.log(12000.0), k)),
                r.uniform(0.00005, 0.0002, k), r.uniform(0, TAU, k), pan, 0.0002 * pan)
        out += fz * (db2lin(8.0 + 6.0 * (c.air - 0.5)) / 3.5 * rms(out))   # loudest pops ~ 8 dB over the bed RMS
    return _finish(out, c, hp=125.0, order=6, side=0.9)


# ============================================================================= wind

def _wind(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    rs = _geo3(c.density, 0.5, 1.0, 2.0)                     # how often gusts come
    a = _lin3(c.motion, 0.08, 0.18, 0.40)                    # sigma of log wind speed
    fscale = 2.0 ** (0.8 * (c.tone - 0.5))
    r = c.rng("gusts")
    slow = _wander(r, dur, 0.04 * rs, 0.30 * rs, -0.6, k=3, m=m)
    fast = _wander(r, dur, 0.35, 2.6, -1.6, k=3, m=m)
    g_lr = 0.88 * slow[0][None, :] + 0.47 * slow[1:]         # the same gust seen from two sides
    u_c = np.exp(a * (slow[0] + 0.30 * fast[0]))
    u_lr = np.exp(a * (g_lr + 0.30 * (0.6 * fast[0][None, :] + 0.8 * fast[1:])))

    # 1. the broad whoosh: darker and quieter in the lulls
    r = c.rng("whoosh")
    src = _ring_filter(_white(r, n), [("tilt", -4.0, 1000.0), ("hp", 100.0, 0.7)])
    whoosh = _unit(_ring_svf(src, _up(480.0 * fscale * u_c ** 1.1, n), 0.85, "lp") * _up(u_lr ** 1.9, n))

    # 2. whistling resonances: edges and gaps that sing once the gust is strong enough
    out = whoosh
    r = c.rng("whistles")
    base = np.array([330.0, 640.0, 1180.0, 2050.0]) * np.exp(0.12 * r.standard_normal(4)) * fscale
    local = _wander(r, dur, 0.5, 4.0, -1.3, k=4, m=m)
    wob = _wander(r, dur, 1.0, 6.0, -1.0, k=4, m=m)
    for i in range(4):
        lag = int(r.uniform(0.1, 1.2) * _CTL) % m
        u = np.roll(u_c, lag) * np.exp(0.4 * a * local[i])
        thr = r.uniform(0.85, 1.25)
        drive = np.clip((u - thr) / 0.45, 0.0, 1.0)
        fc = base[i] * u ** 0.75 * np.exp(0.035 * wob[i])
        q = 5.0 + 19.0 * drive
        y = _ring_svf(_white(r, n), _up(fc, n), _up(q, n), "bpn")
        y /= np.sqrt(np.pi * _up(fc / q, n) / SR)            # unit RMS whatever the bandwidth
        y = np.stack([0.75 * y[0] + 0.25 * y[1], 0.25 * y[0] + 0.75 * y[1]])
        gl, gr = _pan_gains(r.uniform(-0.7, 0.7))
        gain = drive ** 1.5 * u * db2lin(-9.0 - 1.5 * i + r.normal(0.0, 1.5))
        out = out + y * (_up(gain, n)[None, :] * np.array([[gl], [gr]]))

    # 3. leaves and air
    r = c.rng("leaves")
    lv = _unit(_ring_filter(_white(r, n), [("hp", 1800.0, 0.7), ("lp", 9000.0, 0.7), ("tilt", -3.0, 4000.0)]))
    rustle = np.exp(0.35 * _wander(r, dur, 6.0, 30.0, -1.0, k=2, m=m))
    out = out + lv * _up(u_lr ** 1.7 * rustle, n) * db2lin(-16.0 + 12.0 * (c.air - 0.5))
    return _finish(out, c, hp=135.0, order=6, side=0.85)


# ============================================================================= night

_CRICKETS = {
    # carrier Hz, pulses per chirp, pulse period s, duty, chirps per s, glide, level dB
    "field": dict(fc=(4300.0, 5100.0), npulse=(3, 4), pp=(0.030, 0.040), duty=0.56, rate=(1.6, 3.2),
                  glide=0.035, lvl=0.0),
    "snowy": dict(fc=(2550.0, 3150.0), npulse=(5, 8), pp=(0.018, 0.022), duty=0.60, rate=(1.9, 2.7),
                  glide=0.020, lvl=-3.0),
    "trill": dict(fc=(3300.0, 4100.0), npulse=(0, 0), pp=(0.020, 0.028), duty=0.62, rate=(0.0, 0.0),
                  glide=0.020, lvl=-9.0),
    "ground": dict(fc=(6400.0, 7600.0), npulse=(0, 0), pp=(0.050, 0.075), duty=0.45, rate=(0.0, 0.0),
                   glide=0.012, lvl=-8.0),
}
_CRICKET_ORDER = ("field", "snowy", "trill", "field", "ground", "snowy", "field", "trill", "ground",
                  "field", "snowy", "field", "ground", "trill", "field", "snowy", "field", "ground")


def _pulses(dry, wet, t_on, dur_p, amp, fc, glide, pan, send, h2=0.05, h3=0.02) -> None:
    """Stridulation pulses: per pulse onset (s), duration (s), amplitude and carrier (Hz); the
    carrier glides down by ``glide`` across the pulse; asymmetric rise (a third) and fall."""
    k = len(t_on)
    if k == 0:
        return
    gl, gr = _pan_gains(pan)
    i0 = np.floor(t_on * SR).astype(np.int64)
    lp = int(float(np.max(dur_p)) * SR) + 2
    step = max(1, _GRAIN_BUDGET // lp)
    t = np.arange(lp) / SR
    for a in range(0, k, step):
        sl = slice(a, a + step)
        u = np.minimum(t[None, :] / dur_p[sl, None], 1.0)
        env = np.sin(np.pi * u ** 0.8) ** 1.5
        ph = (TAU * fc[sl, None]) * (t[None, :] * (1.0 + 0.3 * glide)) * (1.0 - (0.5 * glide) * u)
        g = np.sin(ph)
        if h2:
            g += h2 * np.sin(2.0 * ph)
        if h3:
            g += h3 * np.sin(3.0 * ph)
        g *= env * amp[sl, None]
        kk = g.shape[0]
        _scatter(dry, i0[sl], g, np.full(kk, gl), np.full(kk, gr))
        if send > 0.0:
            _scatter(wet, i0[sl], g, np.full(kk, gl * send), np.full(kk, gr * send))


def _cricket(c: _Ctx, r: np.random.Generator, sp: str, dry, wet, level: float, pan: float, send: float,
             sync=None):
    """One singing insect on the ring. Returns (chirps per loop, phase, tempo drift) so that
    neighbours of the same species can lock on."""
    dur = c.dur
    p = _CRICKETS[sp]
    fc = r.uniform(*p["fc"])
    pp = r.uniform(*p["pp"])
    m = _ctl_len(dur)
    sway = np.exp(0.17 * _wander(r, dur, 0.05, 0.6, -1.0, m=m))         # +-1.5 dB slow level changes
    tcx = np.append(np.arange(m) * (dur / m), dur)
    swayx = np.append(sway, sway[0])
    # pauses: every singer falls silent now and then
    gaps = []
    for _ in range(int(r.poisson(dur / 14.0 * _lin3(c.motion, 0.3, 1.0, 2.2)))):
        gaps.append((r.uniform(0.0, dur), float(np.clip(r.lognormal(math.log(2.0), 0.5), 0.6, 0.45 * dur))))
    drift = _wander(r, dur, 0.03, 0.35, -1.0, m=m)                      # the tempo is never quite steady
    driftx = np.append(drift, drift[0])
    if p["npulse"][1] == 0:                                               # continuous trill
        npl = max(1, int(round(dur / pp)))
        t_on = (np.arange(npl) + r.normal(0.0, 0.015, npl)) * (dur / npl)
        t_on = t_on + 0.5 * (dur / npl) * np.interp(t_on % dur, tcx, driftx)
        amp = np.ones(npl)
        chirp_t = t_on
        out = None
    else:
        if sync is None:
            rate = r.uniform(*p["rate"]) * _geo3(c.density, 0.85, 1.0, 1.15)
            nc = max(1, int(round(dur * rate)))
            phase = r.uniform(0.0, 1.0)
        else:
            nc, phase, driftx = sync[0], sync[1] + r.normal(0.0, 0.03), sync[2]
        tcyc = dur / nc
        chirp_t = (np.arange(nc) + phase + np.clip(r.normal(0.0, 0.04 if sync is None else 0.015, nc), -0.2, 0.2)) * tcyc
        chirp_t = chirp_t + 0.3 * tcyc * np.interp(chirp_t % dur, tcx, driftx)
        npc = r.integers(p["npulse"][0], p["npulse"][1] + 1)
        cnt = np.full(nc, npc)
        cnt[r.random(nc) < 0.12] += r.choice((-1, 1))
        cnt = np.maximum(cnt, 1)
        j = np.arange(int(cnt.max()))
        t_on = chirp_t[:, None] + j[None, :] * pp * (1.0 + r.normal(0.0, 0.02, (nc, len(j))))
        ramp = np.minimum(1.0, 0.5 + 0.25 * j)[None, :] * np.ones((nc, 1))   # first pulses are weaker
        keep = j[None, :] < cnt[:, None]
        keep &= (r.random(nc) > 0.04)[:, None]                              # an occasional skipped chirp
        t_on, amp = t_on[keep], ramp[keep]
        out = (nc, phase, driftx)
    t_on = t_on % dur
    alive = np.ones(len(t_on), dtype=bool)
    for g0, glen in gaps:
        alive &= ((t_on - g0) % dur) > glen
    t_on, amp = t_on[alive], amp[alive]
    k = len(t_on)
    amp = amp * np.interp(t_on, tcx, swayx) * np.exp(0.08 * r.standard_normal(k)) * (level * db2lin(p["lvl"]))
    dur_p = pp * p["duty"] * np.exp(0.05 * r.standard_normal(k))
    fcs = fc * (1.0 + 0.004 * r.standard_normal(k))
    hf = fc < 7000.0
    _pulses(dry, wet, t_on, dur_p, amp, fcs, p["glide"], pan, send, 0.05, 0.02 if hf else 0.0)
    c.note("cricket_%s_%d" % (sp, int(fc)), chirp_t)
    return out


def _owl(r: np.random.Generator) -> np.ndarray:
    """A distant owl: five soft low hoots, or a long hoot followed by a quavering one."""
    def hoot(d, f0, drop, trem=0.0, rise=0.03):
        nn = int(d * SR)
        u = (np.arange(nn) + 0.5) / nn
        f = f0 * (1.0 + rise * np.sin(np.pi * u) - drop * u)
        if trem:
            f = f * (1.0 + 0.022 * np.sin(TAU * 9.5 * u * d))
        ph = np.cumsum(f) * (TAU / SR)
        e = _smooth01(u * d / 0.06) * _smooth01((1.0 - u) * d / 0.10)
        if trem:
            e = e * (1.0 - trem * (0.5 + 0.5 * np.sin(TAU * 9.5 * u * d + 1.0)) * _smooth01((u - 0.1) * 4.0))
        return e * (np.sin(ph) + 0.16 * np.sin(2.0 * ph + 0.5) + 0.05 * np.sin(3.0 * ph + 1.1))

    parts = []
    if r.random() < 0.55:
        f0 = r.uniform(310.0, 400.0)
        t = 0.0
        for d, gap, lv in ((0.32, 0.24, 0.8), (0.16, 0.07, 0.55), (0.36, 0.42, 1.0), (0.42, 0.40, 0.9), (0.50, 0.0, 0.85)):
            d *= r.uniform(0.9, 1.1)
            parts.append((t, lv * hoot(d, f0 * r.uniform(0.985, 1.015), 0.04)))
            t += d + gap * r.uniform(0.85, 1.2)
    else:
        f0 = r.uniform(760.0, 900.0)
        parts.append((0.0, hoot(r.uniform(0.7, 0.95), f0, 0.07)))
        t = r.uniform(1.6, 2.4)
        parts.append((t, 0.6 * hoot(0.17, f0 * 0.97, 0.03)))
        parts.append((t + 0.42, hoot(r.uniform(1.1, 1.5), f0 * 1.01, 0.13, trem=0.65)))
    total = max(t0 + len(x) / SR for t0, x in parts)
    out = np.zeros(int(total * SR) + 2)
    for t0, x in parts:
        i = int(t0 * SR)
        out[i:i + len(x)] += x
    return out


def _frog(r: np.random.Generator) -> np.ndarray:
    """A distant frog: two to four croaks, each a slowing 95 -> 60 Hz pulse train through formants."""
    ncr = int(r.integers(2, 5))
    scale = r.uniform(0.85, 1.2)
    forms = ((620.0 * scale, 0.0022, 1.0), (1250.0 * scale, 0.0016, 0.6), (2300.0 * scale, 0.0010, 0.25))
    starts, t = [], 0.0
    for _ in range(ncr):
        starts.append(t)
        t += r.uniform(0.28, 0.45) + r.uniform(0.25, 0.6)
    buf = np.zeros((2, int((t + 0.2) * SR)))
    for t0 in starts:
        d = r.uniform(0.25, 0.42)
        tp, x = [], 0.0
        while x < d:
            tp.append(x)
            x += (1.0 / (95.0 - 35.0 * x / d)) * (1.0 + r.normal(0.0, 0.07))
        tp = np.asarray(tp)
        e = np.sin(np.pi * np.clip((tp + 0.01) / (d + 0.02), 0.0, 1.0)) ** 0.7
        for f, tau, a in forms:
            _grains(buf, t0 + tp, a * e, f * (1.0 + 0.02 * r.standard_normal(len(tp))), tau, 0.0, 0.0)
    return buf[0]


def _night(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    count = max(2, int(round(9 * _geo3(c.density, 0.45, 1.0, 2.0))))
    dry = np.zeros((2, n))
    wet = np.zeros((2, n))
    sync = None
    lean = 2.0 * c.tone - 1.0                       # dark favours the low singers, bright the high ones
    for i in range(count):
        sp = _CRICKET_ORDER[i % len(_CRICKET_ORDER)]
        r = c.rng("cricket", i)
        dist = 0.12 if i == 0 else r.uniform(0.25, 1.0)
        level = db2lin(-22.0 * dist)
        level *= db2lin(lean * {"field": 0.0, "snowy": -3.0, "trill": -1.0, "ground": 4.0}[sp])
        pan = (1.0 if i % 2 else -1.0) * (r.uniform(0.45, 0.8) if i < 2 else r.uniform(0.3, 0.95))
        send = 0.12 + 1.1 * dist ** 1.5
        got = _cricket(c, r, sp, dry, wet, level, pan, send, sync if sp == "snowy" else None)
        if sp == "snowy" and sync is None:
            sync = got
    # a distant owl or frog at long random intervals
    r = c.rng("callers")
    k = _stochastic_count(r, dur / 36.0 * _geo3(c.density, 0.5, 1.0, 2.0))
    times = (r.uniform(0.0, dur) + np.arange(k) * (dur / max(k, 1)) + r.uniform(-0.15, 0.15, k) * dur) % dur
    for t0 in times:
        x = _owl(r) if r.random() < 0.5 else _frog(r)
        x = x * (db2lin(-17.0 + r.uniform(-3.0, 2.0)) / (peak(x) + 1e-30))
        gl, gr = _pan_gains(r.uniform(-0.8, 0.8))
        _add(dry, x, int(t0 * SR), 0.5 * gl, 0.5 * gr)
        _add(wet, x, int(t0 * SR), 1.2 * gl, 1.2 * gr)
    c.note("callers", times)
    out = _scatter_field(dry, c.seed, 0.6, 0.03) + _ring_conv(wet, _space_ir(c.seed, 1.0, 0.45, 0.12, 10))
    # very quiet air
    r = c.rng("air")
    air = _unit(_ring_filter(_white(r, n), [("tilt", -3.0, 1000.0), ("hp", 150.0, 0.7), ("lp", 3500.0, 0.6)]))
    air *= _up(np.exp(0.12 * _wander(r, dur, 0.04, 0.5, -1.0, k=2, m=m)), n)
    out = out + air * (rms(out) * db2lin(-21.0 + 16.0 * (c.air - 0.5)))
    return _finish(out, c, hp=130.0, order=4, side=0.95, tilt=0.6, shelf=3.0)


# ============================================================================= forest

def _syll(d: float, fa: float, fb: float, bend: float = 0.0, h2: float = 0.0, h3: float = 0.0,
          att: float = 0.2, rel: float = 0.4, vib=(0.0, 0.0), am=(0.0, 0.0)) -> np.ndarray:
    """One bird syllable: a log-frequency glide fa -> fb (Hz) over ``d`` s, bent by ``bend`` octaves
    at its middle, raised-cosine attack / release (fractions of d), optional vibrato (rate Hz,
    depth) and tremolo (rate Hz, depth), 2nd / 3rd harmonic amplitudes."""
    nn = max(24, int(d * SR))
    u = (np.arange(nn) + 0.5) / nn
    la, lb = math.log(fa), math.log(fb)
    lm = 0.5 * (la + lb) + 2.0 * bend * math.log(2.0)
    f = np.exp((1.0 - u) ** 2 * la + 2.0 * u * (1.0 - u) * lm + u * u * lb)
    if vib[1] > 0.0:
        f = f * (1.0 + vib[1] * np.sin(TAU * vib[0] * d * u))
    ph = np.cumsum(f) * (TAU / SR)
    e = _smooth01(u / max(att, 1e-3)) * _smooth01((1.0 - u) / max(rel, 1e-3))
    if am[1] > 0.0:
        e = e * (1.0 - am[1] * (0.5 - 0.5 * np.cos(TAU * am[0] * d * u)))
    y = np.sin(ph)
    fmax = float(f.max())
    if h2 and 2.0 * fmax < 0.45 * SR:
        y = y + h2 * np.sin(2.0 * ph + 0.7)
    if h3 and 3.0 * fmax < 0.45 * SR:
        y = y + h3 * np.sin(3.0 * ph + 1.9)
    return y * e


def _vary(q: np.random.Generator, k: int, pitch: float = 0.005, length: float = 0.04, level: float = 0.7):
    """Scatter of k repeated notes of a stereotyped song -> (pitch factors, length factors, level
    factors): +-``pitch`` and +-``length`` (fractions), +-``level`` dB. A bird repeats a motif
    closely, never exactly; identical copies are the mark of a sample loop."""
    v = q.uniform(-1.0, 1.0, (3, k))
    return 1.0 + pitch * v[0], 1.0 + length * v[1], db2lin(level * v[2])


def _bird_voice(kind: str, r: np.random.Generator):
    """An individual of a species: returns (phrase_fn, pause_range, timbre) where
    ``phrase_fn(rng)`` gives a list of syllables (t, d, fa, fb, bend, amp)."""
    if kind == "tit":                         # two-note see-saw
        fh = r.uniform(5200.0, 6400.0)
        fl = fh * r.uniform(0.68, 0.78)
        d1, d2, gap = r.uniform(0.08, 0.11), r.uniform(0.09, 0.13), r.uniform(0.03, 0.06)

        def phrase(q):
            out, t = [], 0.0
            k = int(q.integers(3, 7))
            jf, jd, ja = _vary(q, 2 * k)
            for i in range(k):
                a = min(1.0, 0.72 + 0.2 * i)                          # the first motif is softer
                ia, ib = 2 * i, 2 * i + 1
                out.append((t, d1 * jd[ia], fh * 1.02 * jf[ia], fh * 0.97 * jf[ia], 0.0, a * ja[ia]))
                t += d1 * jd[ia] + gap * q.uniform(0.9, 1.1)
                out.append((t, d2 * jd[ib], fl * 1.03 * jf[ib], fl * 0.95 * jf[ib], 0.0, 0.9 * a * ja[ib]))
                t += d2 * jd[ib] + gap * 1.6 * q.uniform(0.9, 1.1)
            return out
        return phrase, (2.5, 6.0), dict(h2=0.04, h3=0.0, att=0.2, rel=0.35, am=(r.uniform(32.0, 44.0), 0.15))
    if kind == "wren":                        # intro notes, then a fast descending trill
        f_hi, f_lo = r.uniform(6600.0, 7600.0), r.uniform(3800.0, 4600.0)
        rate = r.uniform(13.0, 19.0)
        fi = r.uniform(4500.0, 6000.0)

        def phrase(q):
            out, t = [], 0.0
            k = int(q.integers(2, 4))
            jf, jd, ja = _vary(q, k)
            for i in range(k):
                out.append((t, 0.075 * jd[i], fi * 0.96 * jf[i], fi * 1.05 * jf[i], 0.03, 0.7 * ja[i]))
                t += 0.13 * q.uniform(0.95, 1.05)
            k = int(q.integers(9, 22))
            jf, jd, ja = _vary(q, k, 0.004, 0.03, 0.5)
            for i in range(k):
                x = i / max(k - 1, 1)
                a = (0.55 + 0.45 * math.sin(math.pi * min(1.0, 0.15 + x))) * (1.0 - 0.3 * x)
                out.append((t, 0.68 / rate, f_hi * (1.0 - 0.10 * x) * jf[i], f_lo * (1.0 - 0.06 * x) * jf[i], -0.04,
                            a * ja[i]))
                t += (1.0 / rate) * (1.0 - 0.12 * x) * jd[i]
            return out
        return phrase, (4.0, 8.0), dict(h2=0.07, h3=0.02, att=0.12, rel=0.5)
    if kind == "warbler":                     # a repertoire of varied slurs
        lo, hi = r.uniform(2600.0, 3400.0), r.uniform(5600.0, 6800.0)
        vocab = []
        for _ in range(7):
            fa = math.exp(r.uniform(math.log(lo), math.log(hi)))
            fb = float(np.clip(fa * math.exp(r.normal(0.0, 0.28)), lo * 0.9, hi * 1.1))
            vocab.append((r.uniform(0.05, 0.16), fa, fb, r.normal(0.0, 0.08), r.uniform(0.6, 1.0)))

        def phrase(q):
            out, t = [], 0.0
            for _ in range(int(q.integers(6, 13))):
                d, fa, fb, bend, a = vocab[int(q.integers(0, len(vocab)))]
                reps = 2 if q.random() < 0.3 else 1
                for _ in range(reps):
                    out.append((t, d, fa * q.uniform(0.985, 1.015), fb * q.uniform(0.985, 1.015), bend, a))
                    t += d + q.uniform(0.02, 0.08)
            return out
        return phrase, (3.0, 7.0), dict(h2=0.05, h3=0.0, att=0.18, rel=0.4, vib=(r.uniform(26.0, 36.0), 0.012))
    if kind == "chip":                        # sharp call notes in loose bouts
        f_hi, f_lo = r.uniform(6000.0, 7200.0), r.uniform(2900.0, 3600.0)

        def phrase(q):
            out, t = [], 0.0
            for _ in range(int(q.integers(2, 7))):
                out.append((t, q.uniform(0.022, 0.032), f_hi * q.uniform(0.96, 1.04), f_lo * q.uniform(0.96, 1.04),
                            -0.08, q.uniform(0.7, 1.0)))
                t += q.uniform(0.22, 0.9)
            return out
        return phrase, (2.0, 6.0), dict(h2=0.22, h3=0.06, att=0.1, rel=0.6)
    if kind == "tsee":                        # thin high notes
        f0 = r.uniform(7200.0, 8300.0)
        rate = r.uniform(5.5, 8.0)

        def phrase(q):
            out, t = [], 0.0
            k = int(q.integers(4, 8))
            jf, jd, ja = _vary(q, k, 0.006, 0.05, 1.0)
            for i in range(k):
                out.append((t, 0.075 * jd[i], f0 * 0.985 * jf[i], f0 * 0.99 * jf[i], 0.012, (0.8 + 0.2 * (i % 2)) * ja[i]))
                t += q.uniform(0.94, 1.06) / rate
            return out
        return phrase, (3.0, 8.0), dict(h2=0.0, h3=0.0, att=0.3, rel=0.4, am=(r.uniform(48.0, 62.0), 0.35))
    if kind == "thrush":                      # mellow low phrase with a squeaky flourish
        base = r.uniform(1900.0, 2500.0)
        steps = [base * 2.0 ** (x / 12.0) for x in r.uniform(0.0, 8.5, 6)]

        def phrase(q):
            out, t = [], 0.0
            for _ in range(int(q.integers(3, 6))):
                fa = steps[int(q.integers(0, len(steps)))]
                fb = fa * 2.0 ** (q.normal(0.0, 2.2) / 12.0)
                d = q.uniform(0.11, 0.24)
                out.append((t, d, fa, fb, q.normal(0.0, 0.04), 1.0))
                t += d + q.uniform(0.03, 0.09)
            if q.random() < 0.7:
                for _ in range(int(q.integers(2, 5))):
                    fa = q.uniform(4800.0, 7000.0)
                    out.append((t, q.uniform(0.04, 0.08), fa, fa * q.uniform(0.8, 1.25), 0.0, 0.35))
                    t += q.uniform(0.07, 0.12)
            return out
        return phrase, (4.5, 9.0), dict(h2=0.10, h3=0.03, att=0.22, rel=0.35, vib=(r.uniform(18.0, 26.0), 0.018),
                                        am=(r.uniform(18.0, 26.0), 0.2))
    raise KeyError(kind)


_BIRD_ORDER = ("tit", "warbler", "chip", "wren", "tsee", "thrush", "warbler", "chip", "tit", "tsee", "wren")


def _woodpecker(r: np.random.Generator) -> np.ndarray:
    """A distant drum roll: 12-20 knocks on a resonant trunk, slowing from ~22 to ~16 per second."""
    k = int(r.integers(12, 21))
    f0 = r.uniform(1050.0, 1500.0)
    t, tp = 0.0, []
    for i in range(k):
        tp.append(t)
        t += (1.0 / (22.0 - 6.0 * i / k)) * (1.0 + r.normal(0.0, 0.03))
    tp = np.asarray(tp)
    x = np.arange(k) / (k - 1)
    a = np.sin(np.pi * np.clip(0.12 + 0.9 * x, 0.0, 1.0)) ** 0.8
    buf = np.zeros((2, int((t + 0.15) * SR)))
    _grains(buf, tp, a, f0 * (1.0 + 0.01 * r.standard_normal(k)), 0.006, 0.0, 0.0)
    _grains(buf, tp, 0.5 * a, 2.31 * f0, 0.003, 0.0, 0.0)
    _grains(buf, tp, 0.35 * a, r.uniform(3000.0, 4500.0, k), 0.0004, r.uniform(0, TAU, k), 0.0)
    return buf[0]


def _forest(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    count = max(1, int(round(6 * _geo3(c.density, 0.5, 1.0, 1.85))))
    busy = _geo3(c.density, 1.5, 1.0, 0.65)                 # pauses stretch when the wood is quiet
    pitch = 2.0 ** (0.35 * (c.tone - 0.5))
    dry = np.zeros((2, n))
    wet = np.zeros((2, n))
    onsets = []
    for i in range(count):
        kind = _BIRD_ORDER[i % len(_BIRD_ORDER)]
        r = c.rng("bird", i)
        phrase, pause, tim = _bird_voice(kind, r)
        dist = 0.1 if i == 0 else r.uniform(0.2, 1.0)
        level = db2lin(-20.0 * dist) * (0.6 if kind == "tsee" else 1.0)
        pan = (1.0 if i % 2 else -1.0) * (r.uniform(0.45, 0.8) if i < 2 else r.uniform(0.15, 0.95))
        gl, gr = _pan_gains(pan)
        send = 0.12 + 1.2 * dist ** 1.5
        dull = 1.0 - 0.5 * dist                                # far birds lose their harmonics
        # a circular programme of phrases and pauses
        prog, total = [], 0.0
        while True:
            ph = phrase(r)
            plen = max(s[0] + s[1] for s in ph)
            gap = float(np.clip(r.lognormal(math.log(math.sqrt(pause[0] * pause[1])), 0.4), pause[0], 1.6 * pause[1])) * busy
            if prog and total + plen + 0.5 * gap > dur:
                break
            prog.append((total, ph, plen))
            total += plen + gap
            if total >= dur:
                break
        stretch = dur / max(total, 1e-6) if total > dur * 0.5 else 1.0
        t_off = r.uniform(0.0, dur)
        for t_ph, ph, plen in prog:
            start = t_off + t_ph * (stretch if stretch > 1.0 else 1.0)
            if plen > dur:
                continue
            onsets.append(start)
            vol = level * db2lin(r.uniform(-2.5, 1.0))
            for (ts, d, fa, fb, bend, a) in ph:
                y = _syll(d, fa * pitch, fb * pitch, bend, tim["h2"] * dull, tim["h3"] * dull, tim["att"], tim["rel"],
                          tim.get("vib", (0.0, 0.0)), tim.get("am", (0.0, 0.0)))
                i0 = int((start + ts) * SR)
                _add(dry, y, i0, gl * a * vol, gr * a * vol)
                _add(wet, y, i0, gl * a * vol * send, gr * a * vol * send)
    c.note("phrases", onsets)
    # a rare distant woodpecker
    r = c.rng("woodpecker")
    k = _stochastic_count(r, dur / 40.0 * _geo3(c.density, 0.5, 1.0, 2.0))
    times = (r.uniform(0.0, dur) + np.arange(k) * (dur / max(k, 1))) % dur
    c.note("woodpecker", times)
    for t0 in times:
        x = _woodpecker(r)
        x = x * (db2lin(-15.0) / (peak(x) + 1e-30))
        gl, gr = _pan_gains(r.uniform(-0.8, 0.8))
        _add(dry, x, int(t0 * SR), 0.4 * gl, 0.4 * gr)
        _add(wet, x, int(t0 * SR), 1.2 * gl, 1.2 * gr)
    birds = _scatter_field(dry, c.seed, 0.7) + _ring_conv(wet, _space_ir(c.seed, 0.8, 0.55, 0.14, 12, lo_cut=400.0))
    # leaves in a light breeze
    r = c.rng("leaves")
    a = _lin3(c.motion, 0.15, 0.45, 0.8)
    breeze = np.exp(a * _wander(r, dur, 0.04, 0.4, -1.0, k=3, m=m))
    breeze /= np.sqrt(np.mean(breeze ** 2, axis=1, keepdims=True))
    hiss = _unit(_ring_filter(_white(r, n), [("hp", 2000.0, 0.7), ("lp", 9000.0, 0.7), ("tilt", -2.0, 4000.0)]))
    hiss *= _up(0.6 * breeze[0][None, :] + 0.4 * breeze[1:], n) ** 1.5
    t = _poisson(r, dur, 700.0 * _geo3(c.air, 0.5, 1.0, 2.0) * breeze[0] ** 2)
    k = len(t)
    rustle = np.zeros((2, n))
    pan = r.uniform(-1.0, 1.0, k)
    _grains(rustle, t, 0.5 / np.sqrt(1.0 - r.random(k) * (1.0 - (0.5 / 3.0) ** 2)),      # P(a > x) ~ x^-2
            np.exp(r.normal(math.log(3800.0), 0.35, k)) * pitch, r.uniform(0.0003, 0.0012, k),
            r.uniform(0, TAU, k), pan, 0.00025 * pan, attack=0.00025)
    air = _unit(_ring_filter(_white(r, n), [("tilt", -3.0, 1000.0), ("hp", 150.0, 0.7), ("lp", 2500.0, 0.6)]))
    bed = hiss + rustle * (db2lin(-5.0) / (rms(rustle) + 1e-30)) + air * db2lin(-4.0)
    bed *= db2lin(-6.5 + 12.0 * (c.air - 0.5)) * rms(birds) / (rms(bed) + 1e-30) if rms(birds) > 0 else 1.0
    return _finish(birds + bed, c, hp=130.0, order=4, side=0.95, tilt=0.6, shelf=3.0)


# ============================================================================= vinyl

def _riaa(f: np.ndarray) -> np.ndarray:
    """RIAA playback curve (3180 / 318 / 75 us), 0 dB at 1 kHz."""
    s = 2j * np.pi * np.asarray(f, dtype=np.float64)
    return (1.0 + s * 318e-6) / ((1.0 + s * 3180e-6) * (1.0 + s * 75e-6)) / 0.10097


_VINYL_HP = 135.0               # high-pass of the bed, Hz
_VINYL_TICK_DB = 5.0            # median of the drawn peak level of a dust tick over the surface-noise RMS around it,
                                # before the fold under _VINYL_TOP_DB, dB
_VINYL_TOP_DB = 9.5             # loudest click: it already stands 0.5-1.3 dB over the crests of the surface noise
                                # itself; any louder and it jumps out of a quiet passage instead of crackling
_VINYL_TICK_S = 40e-6           # median length of the bump a grain of dust makes (10-20 um at 0.35 m/s), s
_VINYL_SCAN_S = 8e-6            # scanning loss of the stylus tip (Gaussian sigma), s
_CLICK_N, _CLICK_LEAD = 2048, 256    # samples per click, samples before the top of its bump


def _folded(a_db) -> np.ndarray:
    """Click levels under the loudest one: a level over it is folded back below it, so that the loud ones do
    not pile up at the top."""
    return _VINYL_TOP_DB - np.abs(_VINYL_TOP_DB - np.asarray(a_db, dtype=np.float64))


def _clicks(buf: np.ndarray, play, post, t, a_db, tau, lean, lip, theta, sign) -> None:
    """Groove defects, wrap-added to the stereo ring ``buf``.

    The stylus rides over a bump of length ``tau`` (seconds) that rises as exp(t / (lean tau)) and
    falls as exp(-t / ((1 - lean) tau)): ``lean`` near 0 is an abrupt edge with a slow fall, 0.5 a
    symmetric grain, near 1 a slow rise that drops off. ``lip`` adds the opposite bump 2.5 tau later
    (a gouge with a raised rim). The cartridge reads velocity and the playback chain ``play(f)``
    (RIAA, cartridge) integrates it again above 2.1 kHz, so that a click is roughly the bump itself
    standing on a 12 dB lower pedestal below 500 Hz, and its length sets its top end: flat to about
    1 / (2 pi 0.5 tau) - 8 kHz for 40 us, 800 Hz for 400 us - and 6 to 12 dB/oct above. Small
    defects tick, big ones pop. ``a_db`` is the peak in the louder channel as it will be after the
    finishing filter ``post(f)`` (which is not applied here), ``theta`` the direction of the stylus
    motion (pi/4 lateral: both channels alike; 0 or pi/2 one groove wall; outside that range
    vertical: out of phase, which cancels in mono as on a real deck). Clicks start between samples.
    """
    k = len(t)
    if k == 0:
        return
    f = np.fft.rfftfreq(_CLICK_N, 1.0 / SR)
    w = TAU * f[None, :]
    hk = play(f) * np.exp(-0.5 * (TAU * f * _VINYL_SCAN_S) ** 2) \
        * (0.5 + 0.5 * np.cos(np.pi * np.clip((f - 19000.0) / 5000.0, 0.0, 1.0)))
    hp = post(f)
    bc = lambda v: np.broadcast_to(np.asarray(v, dtype=np.float64), (k,))
    a_db, tau, lean, lip, theta, sign = bc(a_db), bc(tau), bc(lean), bc(lip), bc(theta), bc(sign)
    pos = np.asarray(t, dtype=np.float64) * SR
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    gl, gr = np.cos(theta), np.sin(theta)
    amp = db2lin(a_db) * sign / np.maximum(np.abs(gl), np.abs(gr))
    for a in range(0, k, 256):
        s = slice(a, a + 256)
        tr, tf = (lean[s] * tau[s])[:, None], ((1.0 - lean[s]) * tau[s])[:, None]
        sp = tr / (1.0 - 1j * w * tr) + tf / (1.0 + 1j * w * tf)                  # the bump (displacement)
        sp *= 1.0 - lip[s, None] * np.exp(-2.5j * w * tau[s, None])
        sp *= (1j * w) * hk[None, :]                                              # velocity, playback
        sp *= np.exp((-1j / SR) * w * (_CLICK_LEAD + frac[s, None]))
        g = np.fft.irfft(sp, _CLICK_N, axis=1)
        pk = np.max(np.abs(np.fft.irfft(sp * hp[None, :], _CLICK_N, axis=1)), axis=1)
        g *= (amp[s] / (pk + 1e-30))[:, None]
        g[:, -128:] *= np.linspace(1.0, 0.0, 128)
        _scatter(buf, i0[s] - _CLICK_LEAD, g, gl[s], gr[s])


def _vinyl(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    tc = np.arange(m) * (dur / m)
    rev = dur / max(1, int(round(dur / 1.8)))                 # one revolution (33 1/3 rpm = 1.8 s)
    cart = _geo3(c.tone, 9000.0, 14000.0, 17000.0)
    play = lambda f: _riaa(f) * response(f, [("lp", cart, 0.8)])
    wear = _lin3(c.motion, 0.0, 0.5, 1.0)
    # 1. surface noise: groove roughness, partly common to both walls, breathing with the rotation
    r = c.rng("surface")
    w = _white(r, n, 3)
    src = np.stack([0.55 * w[0] + 0.835 * w[1], 0.55 * w[0] + 0.835 * w[2]])
    lows = [("bhp", _VINYL_HP, 6), ("ls", 300.0, -4.0), ("tilt", -1.5, 500.0)]    # bass-heavy within the bed's band
    surf, hiss = _ring_filter(src, [lambda f: play(f) * response(f, lows),
                                    lambda f: play(f) * response(f, [("hp", 3000.0, 0.7)])])
    ph = r.uniform(0, TAU, 2)
    breath = 1.0 + wear * (0.30 * np.sin(TAU * tc / rev + ph[0]) + 0.14 * np.sin(2.0 * TAU * tc / rev + ph[1]))
    surf = _unit(surf + hiss * (db2lin(8.0 * (c.air - 0.5)) - 1.0)) * _up(breath, n)

    # 2. crackle: groove defects through the same playback chain. Levels are peak dB re surface RMS.
    r = c.rng("crackle")
    crack = np.zeros((2, n))
    post = lambda f: response(f, [("bhp", _VINYL_HP, 6)])
    # the tone tilt and a narrow image change the level of the surface noise under the clicks: keep
    # their peaks where they are over it (and off the safety knee)
    trim = -1.3 * (2.0 * c.tone - 1.0) + 10.0 * math.log10(0.65 + 0.35 * min(1.0, 2.0 * c.width) ** 2)
    # the stylus rides the same warp for the clicks as for the noise: a click stands as high over the
    # surface around it in the soft part of a turn as in the loud one
    ride = lambda tt: 20.0 * np.log10(np.interp(tt, tc, breath, period=dur))
    share = _geo3(c.density, 0.1, 0.5, 1.0)                   # of 50 ticks per second: 5 .. 25 .. 50
    t1, on1 = _thinned(r, dur, 0.65 * 50.0, share)
    k1 = len(t1)
    parts, live = [t1], [on1]
    for t0, on0 in zip(*_thinned(r, dur, 0.35 * 50.0 / 9.0, share)):    # "frying": short clusters of fine ticks
        kk = int(r.integers(4, 15))
        parts.append((t0 + np.cumsum(r.exponential(r.uniform(0.004, 0.02), kk))) % dur)
        live.append(np.full(kk, on0))
    t, on = np.concatenate(parts), np.concatenate(live)
    k = len(t)
    # log-normal levels, sigma 1.5 dB, folded at the top 3 sigma over the median: many faint ticks, fewer
    # and fewer louder ones, about 13 a second that stand out of the top end of the surface
    a_db = r.normal(_VINYL_TICK_DB, 1.5, k)
    a_db[k1:] -= 2.0
    # a bigger grain of dust is a taller and a longer bump: +0.7 octave of length per 1.8 dB, +-0.6 octave
    size = 0.7 * (a_db - _VINYL_TICK_DB) / 1.8 + 0.6 * r.standard_normal(k)
    size[k1:] -= 0.5
    tau = np.clip(_VINYL_TICK_S * 2.0 ** size, 12e-6, 320e-6)
    a_db = _folded(a_db)
    lean, lip = r.uniform(0.04, 0.96, k), np.maximum(r.uniform(-0.8, 0.8, k), 0.0)
    theta, sign = r.normal(math.pi / 4.0, 0.9, k), r.choice((-1.0, 1.0), k)
    _clicks(crack, play, post, t[on], a_db[on] + trim + ride(t[on]), tau[on], lean[on], lip[on], theta[on],
            sign[on])
    c.note("ticks", t[on])
    # scratches locked to the rotation: the same gouge passes once per turn
    nrev = int(round(dur / rev))
    one = np.ones(nrev)
    for _ in range(int(r.integers(1, 3)) if wear > 0.05 else 0):
        ang = r.uniform(0.0, rev)
        tt = (ang + np.arange(nrev) * rev + r.normal(0.0, 0.0003, nrev)) % dur
        # 4 dB under the loudest click at a middling wear: it comes back on every turn, so it must not be
        # among the loudest
        lv = _VINYL_TOP_DB - 9.0 + 10.0 * wear + r.uniform(-2.0, 2.0) + r.normal(0.0, 1.5, nrev)
        _clicks(crack, play, post, tt, _folded(lv) + trim + ride(tt), one * r.uniform(45e-6, 130e-6),
                one * r.uniform(0.2, 0.8), one * r.uniform(0.3, 0.9), one * r.normal(math.pi / 4.0, 0.6),
                one * r.choice((-1.0, 1.0)))
        c.note("scratch_%d" % int(1000 * ang), tt)
    # pops: a big defect, 0.25-0.9 ms long - the tick of its edge and a dull thud
    tp, on = _thinned(r, dur, 0.2, _geo3(c.density, 0.2, 0.45, 1.0))      # every 25 .. 11 .. 5 s
    kp = len(tp)
    c.note("pops", tp[on])
    lv = r.uniform(_VINYL_TOP_DB - 2.5, _VINYL_TOP_DB, kp)
    tau = np.exp(r.uniform(math.log(250e-6), math.log(900e-6), kp))
    lean, lip = r.uniform(0.03, 0.4, kp), r.uniform(0.0, 0.5, kp)
    theta, sign = np.clip(r.normal(math.pi / 4.0, 0.45, kp), 0.0, math.pi / 2.0), r.choice((-1.0, 1.0), kp)
    _clicks(crack, play, post, tp[on], lv[on] + trim + ride(tp[on]), tau[on], lean[on], lip[on], theta[on], sign[on])
    # 3. the faint low-mid rumble that is left above the high-pass, turning with the platter
    r = c.rng("rumble")
    rum = _unit(_ring_filter(_white(r, n, 1), [("lp", 240.0, 0.7), ("hp", 110.0, 0.7)]))[0]
    rum = rum * _up(1.0 + wear * 0.4 * np.sin(TAU * tc / rev + r.uniform(0, TAU)), n) * db2lin(-12.0)
    out = c.layer("surface", surf) + c.layer("crackle", crack) + c.layer("rumble", rum[None, :] * np.ones((2, 1)))
    return _finish(out, c, hp=_VINYL_HP, order=6, side=1.0, tilt=0.6, shelf=0.0)


# ============================================================================= hiss

def _hiss(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    tc = np.arange(m) * (dur / m)
    f1 = _geo3(c.tone, 3400.0, 2274.0, 1326.0)               # playback corner (70 us -> 120 us)
    f2 = _geo3(c.tone, 5200.0, 6800.0, 8500.0)
    top = _geo3(c.air, 8000.0, 11500.0, 16000.0)

    def base(f):
        return (1.0 + 1j * f / f1) / (1.0 + 1j * f / f2) * response(f, [("lp", top, 0.6)])

    r = c.rng("noise")
    dull, bright = _ring_filter(_white(r, n), [lambda f: base(f) * response(f, [("hs", 7000.0, -2.5)]),
                                                lambda f: base(f) * response(f, [("hs", 7000.0, 2.5)])])
    scale = 1.0 / (rms(0.5 * (dull + bright)) + 1e-30)
    r = c.rng("mod")
    depth = _lin3(c.motion, 0.0, 0.09, 0.3)
    lv = _wander(r, dur, 0.08, 1.5, -1.0, k=3, m=m)
    level = np.exp(depth * (0.8 * lv[0][None, :] + 0.6 * lv[1:]))
    level *= 1.0 + 0.25 * depth * np.sin(TAU * round(6.3 * dur) / dur * tc + r.uniform(0, TAU))   # capstan flutter
    az = 0.5 + 0.5 * np.tanh(_lin3(c.motion, 0.0, 0.8, 1.6) * _wander(r, dur, 0.03, 0.4, -1.0, k=2, m=m))
    drop = np.ones((2, m))                                    # drop-outs: the tape lifts off the head
    td, on = _thinned(r, dur, 0.28, _geo3(c.density, 0.0625, 0.25, 1.0) * (1.0 if c.motion > 0.02 else 0.0))
    c.note("dropouts", td[on])
    for t0, live in zip(td, on):                              # one every 57 .. 14 .. 3.6 s
        d, deep, ch = r.uniform(0.03, 0.14), r.uniform(2.0, 7.0), int(r.integers(0, 3))
        if not live:
            continue
        g = 1.0 - (1.0 - db2lin(-deep)) * np.exp(-0.5 * (_rel(tc, t0, dur) / (0.4 * d)) ** 2)
        if ch != 1:
            drop[0] *= g
        if ch != 0:
            drop[1] *= g
    gb = _up(level * az * drop ** 1.6, n)
    gd = _up(level * (1.0 - az) * drop ** 0.5, n)
    out = (dull * gd + bright * gb) * scale
    return _finish(out, c, hp=120.0, order=4, side=0.9, tilt=0.0, shelf=0.0)


# ============================================================================= space

def _space(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    fscale = 2.0 ** (0.5 * (c.tone - 0.5))
    wand = _lin3(c.motion, 0.10, 0.34, 0.60)                  # octaves of resonance wander (sigma)
    swell_a = _lin3(c.motion, 0.10, 0.35, 0.55)               # log-amplitude swell of each resonance (sigma)
    spd = _geo3(c.motion, 0.6, 1.0, 1.8)
    # 1. deep drone: noise through three wandering resonances
    r = c.rng("drone")
    src = _ring_filter(_white(r, n), [("tilt", -5.0, 500.0), ("hp", 100.0, 0.7)])
    drone = 0.30 * _unit(src)
    lfo = _wander(r, dur, 0.012 * spd, 0.11 * spd, -1.0, k=9, m=m)
    for i, (lo, hi) in enumerate(((140.0, 320.0), (280.0, 700.0), (600.0, 1600.0))):
        fc = np.maximum(math.sqrt(lo * hi) * fscale * 2.0 ** np.clip(wand * lfo[i], -0.7, 0.7), 150.0)
        q = 4.0 + 1.4 * np.tanh(lfo[3 + i])
        y = _ring_svf(src, _up(fc, n), _up(q, n), "bpn")
        y = _unit(y) * _up(np.exp(swell_a * lfo[6 + i]), n)
        drone = drone + y * db2lin((0.0, -4.0, -10.0)[i])
    drone = _unit(drone)
    # 2. shimmer: inharmonic partial clouds, three sub-clouds that swell independently
    r = c.rng("shimmer")
    xf = int(min(n // 2, 2.0 * SR))
    big = fast_len(n + 2 * xf + 64)
    per_oct = 17.0 * _geo3(c.density, 0.45, 1.0, 2.0)
    f_lo, f_hi = 2000.0 * fscale, 11000.0 * fscale
    cells = max(3, int(round(per_oct * math.log2(f_hi / f_lo))))
    fk = f_lo * (f_hi / f_lo) ** ((np.arange(cells) + r.uniform(0.08, 0.92, cells)) / cells)
    bw = np.exp(r.uniform(math.log(0.8), math.log(5.0), cells))           # Hz (sigma)
    lv = (fk / 2000.0) ** -1.0 * np.exp(0.25 * r.standard_normal(cells))  # -6 dB/oct
    group = r.integers(0, 3, cells)
    bins = SR / big
    shimmer = np.zeros((2, n))
    swell = _wander(r, dur, 0.03 * spd, 0.14 * spd, -1.0, k=6, m=m)
    for gidx in range(3):
        prof = np.zeros(big // 2 + 1)
        for f0, s, a in zip(fk[group == gidx], bw[group == gidx], lv[group == gidx]):
            sb = max(0.6, s / bins)
            lo_i = max(1, int(f0 / bins - 5.0 * sb))
            hi_i = min(len(prof) - 1, int(f0 / bins + 5.0 * sb) + 1)
            x = (np.arange(lo_i, hi_i) - f0 / bins) / sb
            prof[lo_i:hi_i] += (a / math.sqrt(sb)) * np.exp(-0.5 * x * x)
        if not prof.any():
            continue
        sp = prof[None, :] * np.exp(1j * r.uniform(0, TAU, (2, len(prof))))
        y = crossfade_loop(np.fft.irfft(sp, big, axis=1)[:, :n + xf], xf)
        depth = _lin3(c.motion, 0.25, 0.55, 0.9)
        shimmer += y * _up(np.exp(depth * (0.8 * swell[gidx][None, :] + 0.5 * swell[3:5])), n)
    shimmer = _unit(shimmer) if rms(shimmer) > 0 else shimmer
    # 3. a thin veil of air between them
    r = c.rng("veil")
    veil = _unit(_ring_filter(_white(r, n), [("hp", 700.0, 0.7), ("lp", 5000.0, 0.6), ("tilt", -3.0, 2000.0)]))
    veil *= _up(np.exp(0.3 * _wander(r, dur, 0.02, 0.2, -1.0, k=2, m=m)), n)
    out = drone + shimmer * db2lin(-15.0 + 10.0 * (c.air - 0.5)) + veil * db2lin(-21.0 + 8.0 * (c.air - 0.5))
    return _finish(out, c, hp=135.0, order=6, side=0.95, tilt=1.0, shelf=3.0)


# ============================================================================= underwater

def _underwater(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    fscale = 2.0 ** (1.2 * (c.tone - 0.5))
    depth = _lin3(c.motion, 0.15, 0.50, 0.85)
    r = c.rng("pressure")
    spd = _geo3(c.motion, 0.7, 1.0, 1.5)
    p = _wander(r, dur, 0.06 * spd, 0.30 * spd, -1.0, k=3, m=m)
    pc = p[0]
    plr = 0.9 * pc[None, :] + 0.44 * p[1:]
    # 1. the muffled rumble, breathing with slow pressure waves
    r = c.rng("rumble")
    src = _ring_filter(_white(r, n), [("tilt", -6.0, 300.0), ("hp", 120.0, 0.7)])
    rumble = _ring_svf(src, _up(360.0 * fscale * np.exp(depth * pc), n), 1.5, "lp")
    rumble = _unit(rumble * _up(np.exp(0.55 * depth * plr), n))
    # 2. water moving past: a wandering band
    r = c.rng("flow")
    fl = _wander(r, dur, 0.15, 1.0, -1.0, k=3, m=m)
    flow = _ring_svf(_white(r, n), _up(620.0 * fscale * np.exp(0.45 * fl[0]), n), 2.2, "bpn")
    flow = _unit(flow * _up(np.exp(0.4 * fl[1:]), n))
    # 3. bubbles (van den Doel): single ones and streams
    r = c.rng("bubbles")
    dens = _geo3(c.density, 0.25, 1.0, 4.0)
    t1, on1 = _thinned(r, dur, 1.3 * 4.0, dens / 4.0)
    rad = [np.exp(r.uniform(math.log(0.0007), math.log(0.006), len(t1)))]
    pans = [r.uniform(-0.9, 0.9, len(t1))]
    near = [r.uniform(0.3, 1.0, len(t1))]                    # 1 / distance
    times, live = [t1], [on1]
    streams, ons = _thinned(r, dur, 4.0 / 7.0, dens / 4.0)
    for t0, on0 in zip(streams, ons):
        kk = int(r.integers(6, 26))
        times.append((t0 + np.cumsum(r.exponential(r.uniform(0.03, 0.08), kk))) % dur)
        r0 = math.exp(r.uniform(math.log(0.0012), math.log(0.004)))
        rad.append(r0 * np.exp(0.25 * r.standard_normal(kk)) * np.linspace(1.15, 0.8, kk))
        pans.append(np.clip(r.uniform(-0.8, 0.8) + 0.12 * r.standard_normal(kk), -1.0, 1.0))
        near.append(r.uniform(0.3, 0.75) * r.uniform(0.7, 1.0, kk))
        live.append(np.full(kk, on0))
    on = np.concatenate(live)
    xi = r.uniform(0.08, 0.30, len(on))[on]
    t, rad, pan, near = (np.concatenate(v)[on] for v in (times, rad, pans, near))
    c.note("bubbles", t)
    c.note("streams", streams[ons])
    k = len(t)
    f0 = 3.0 / rad
    dmp = 0.043 * f0 + 0.0014 * f0 ** 1.5
    amp = db2lin(16.0) * (rad / 0.006) ** 0.6 * near           # peak re rumble RMS: big and close = loud
    bub = np.zeros((2, n))
    _grains(bub, t, amp, f0, 1.0 / dmp, 0.0, pan, None, chirp=xi * dmp, attack=0.6 / f0)
    # 4. far crackle (snapping shrimp, grit) and a little water hiss
    r = c.rng("crackle")
    tk = _poisson(r, dur, 35.0 * _geo3(c.air, 0.3, 1.0, 3.0))
    kk = len(tk)
    cr = np.zeros((2, n))
    pan = r.uniform(-1.0, 1.0, kk)
    _grains(cr, tk, db2lin(9.0 + 10.0 * (c.air - 0.5)) * 0.25 / np.sqrt(1.0 - r.random(kk) * (1.0 - 0.25 ** 2)),
            np.exp(r.uniform(math.log(2200.0), math.log(6000.0), kk)), r.uniform(0.0001, 0.0003, kk),
            r.uniform(0, TAU, kk), pan, 0.0002 * pan)
    top = _ring_filter(c.layer("bubbles", bub) + c.layer("crackle", cr), [("lp", 3600.0 * fscale, 0.7)])
    out = c.layer("rumble", rumble) + c.layer("flow", flow * db2lin(-13.0)) + top
    return _finish(out, c, hp=135.0, order=6, side=0.95, tilt=0.8, shelf=3.0)


# ============================================================================= city

_CITY_FC = np.array([180.0, 360.0, 720.0, 1440.0, 2880.0, 5760.0])
_CITY_GAMMA = np.array([1.0, 1.2, 1.6, 2.2, 3.0, 3.8])           # higher bands only near the closest point
_CITY_LVL = np.array([0.0, -1.0, -4.0, -8.0, -13.0, -19.0])


def _train(r: np.random.Generator) -> np.ndarray:
    """Far-off train: 9-14 s of low rumble with a soft double rail clatter (stereo, slow drift)."""
    d = r.uniform(9.0, 14.0)
    nn = int(d * SR)
    t = np.arange(nn) / SR
    w = r.uniform(1.8, 2.8)
    env = (1.0 / (1.0 + ((t - 0.5 * d) / w) ** 2)) * np.sin(np.pi * t / d) ** 2
    nfft = fast_len(nn)
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    h = response(f, [("tilt", -6.0, 300.0), ("hp", 140.0, 0.7), ("lp", 750.0, 0.7)])
    x = np.fft.irfft(np.fft.rfft(r.standard_normal((2, nn)), nfft, axis=1) * h, nfft, axis=1)[:, :nn]
    x /= rms(x) + 1e-30
    # wheel sets over the rail joints: "da-dum ... da-dum"
    per = r.uniform(0.62, 0.9)
    tk = []
    x0 = r.uniform(0.0, per)
    while x0 < d - 0.3:
        tk.extend((x0, x0 + r.uniform(0.11, 0.15)))
        x0 += per * (1.0 + r.normal(0.0, 0.04))
    tk = np.asarray(tk)
    a = np.interp(tk, t[::480], env[::480]) * np.exp(0.2 * r.standard_normal(len(tk)))
    cl = np.zeros((2, nn + SR))
    _grains(cl, tk, a, r.uniform(170.0, 260.0, len(tk)), 0.016, 0.0, 0.0)
    _grains(cl, tk, 0.5 * a, r.uniform(420.0, 700.0, len(tk)), 0.006, 0.0, 0.0)
    p0 = r.uniform(-0.7, 0.7)
    pan = p0 + r.choice((-1.0, 1.0)) * 0.5 * (t / d - 0.5)
    gl, gr = _pan_gains(pan)
    out = (x * env[None, :] + 1.5 * cl[:, :nn]) * np.stack([gl, gr])
    return out


def _siren(r: np.random.Generator) -> np.ndarray:
    """A distant siren hint: a slow wail between ~650 and ~1350 Hz, fading in and out (mono)."""
    d = r.uniform(8.0, 12.0)
    nn = int(d * SR)
    t = np.arange(nn) / SR
    per = r.uniform(3.8, 5.2)
    lo, hi = r.uniform(600.0, 700.0), r.uniform(1250.0, 1450.0)
    x = 0.5 - 0.5 * np.cos(TAU * t / per + r.uniform(0, TAU))
    f = lo * (hi / lo) ** (x ** 0.8) * (1.0 - 0.03 * t / d)          # receding: a slight Doppler fall
    ph = np.cumsum(f) * (TAU / SR)
    env = _smooth01(t / 3.0) * _smooth01((d - t) / 5.0)
    return env * (np.sin(ph) + 0.2 * np.sin(2.0 * ph + 0.4) + 0.1 * np.sin(3.0 * ph + 1.3))


def _city(c: _Ctx) -> np.ndarray:
    n, dur = c.n, c.dur
    m = _ctl_len(dur)
    tc = np.arange(m) * (dur / m)
    fscale = 2.0 ** (1.0 * (c.tone - 0.5))
    # 1. distant traffic wash through the window, drifting slowly
    r = c.rng("wash")

    def wash_h(f):
        ff = np.maximum(f, 20.0)
        mag = (ff / 400.0) ** -0.5 / np.sqrt(1.0 + (ff / 400.0) ** (4.0 / 3.0))     # -3 -> -7 dB/oct
        return mag * response(f, [("hp", 130.0, 0.7), ("lp", 2500.0 * fscale, 0.6)])

    wash = _unit(_ring_filter(_white(r, n), wash_h))
    wash *= _up(np.exp(_lin3(c.motion, 0.08, 0.2, 0.35) * _wander(r, dur, 0.03, 0.2, -1.0, k=2, m=m)), n)
    # 2. room tone
    r = c.rng("room")
    room = _unit(_ring_filter(_white(r, n), [("tilt", -4.5, 500.0), ("hp", 110.0, 0.7), ("lp", 1200.0, 0.6)]))
    out = wash + room * db2lin(-11.0)
    # 3. cars passing on the road below
    r = c.rng("cars")
    tp, on = _thinned(r, dur, 1.0 / 2.8, _geo3(c.density, 0.14, 0.4, 1.0))     # a car every 20 .. 7 .. 2.8 s
    c.note("cars", tp[on])
    nb = len(_CITY_FC)
    if on.any():
        pw = np.zeros((nb, 2, m))
        wet_road = db2lin(14.0 * (c.air - 0.5))
        for t0, live in zip(tp, on):
            w = r.uniform(0.7, 1.9)
            lvl = db2lin(r.normal(3.0, 2.5) + _lin3(c.motion, -4.0, 0.0, 3.0))
            way = r.choice((-1.0, 1.0))
            tilt = r.normal(0.0, 1.0)
            if not live:
                continue
            reach = 14.0 * w
            for b in range(nb):
                g = _CITY_GAMMA[b]
                a = lvl * db2lin(_CITY_LVL[b] + tilt * (b - 2)) * (wet_road if b >= 4 else 1.0)

                def lor_l(tau, w=w, g=g, way=way):
                    th = (way * 0.85 * np.tanh(tau / (1.5 * w)) + 1.0) * (math.pi / 4.0)
                    return (1.0 + (tau / w) ** 2) ** (-g) * 2.0 * np.cos(th) ** 2

                def lor_r(tau, w=w, g=g, way=way):
                    th = (way * 0.85 * np.tanh(tau / (1.5 * w)) + 1.0) * (math.pi / 4.0)
                    return (1.0 + (tau / w) ** 2) ** (-g) * 2.0 * np.sin(th) ** 2

                pw[b, 0] += a * a * _images(tc, t0, dur, lor_l, min(reach, 3.0 * dur))
                pw[b, 1] += a * a * _images(tc, t0, dur, lor_r, min(reach, 3.0 * dur))
        pw -= pw.min(axis=2, keepdims=True) * 0.85               # the far tails belong to the wash
        bands = _ring_bands(_white(r, n), _CITY_FC * fscale, [("lp1", 3500.0 * fscale), ("lp", 9000.0, 0.6)])
        lump = np.exp(0.12 * _wander(r, dur, 0.5, 5.0, -1.0, k=nb * 2, m=m).reshape(nb, 2, m))
        for b in range(nb):
            out += bands[b] * _up(np.sqrt(pw[b]) * lump[b], n)
    # 4. very rarely: a far-off train or a siren, smeared by the streets
    r = c.rng("far")
    k = _stochastic_count(r, dur / 90.0 * _geo3(c.density, 0.5, 1.0, 4.0))
    times = (r.uniform(0.0, dur) + np.arange(k) * (dur / max(k, 1))) % dur
    c.note("far", times)
    if k:
        dry = np.zeros((2, n))
        wet = np.zeros((2, n))
        for t0 in times:
            if r.random() < 0.55:
                x = _train(r) * db2lin(-1.0)
                _add(dry, x, int(t0 * SR), 0.8, 0.8)
                _add(wet, x, int(t0 * SR), 0.9, 0.9)
            else:
                x = _siren(r) * db2lin(-17.0)
                gl, gr = _pan_gains(r.uniform(-0.6, 0.6))
                _add(dry, x, int(t0 * SR), 0.3 * gl, 0.3 * gr)
                _add(wet, x, int(t0 * SR), 2.0 * gl, 2.0 * gr)
        far = dry + _ring_conv(wet, _space_ir(c.seed, 1.7, 0.3, 0.3, 10, lo_cut=200.0, hi_cut=5000.0))
        out += _ring_filter(far, [("lp", 2200.0 * fscale, 0.7)])
    r = c.rng("air")
    air = _unit(_ring_filter(_white(r, n), [("hp", 2500.0, 0.7), ("lp", 9000.0, 0.6), ("tilt", -3.0, 4000.0)]))
    out += air * db2lin(-24.0 + 14.0 * (c.air - 0.5))
    return _finish(out, c, hp=135.0, order=6, side=0.9, tilt=1.0, shelf=2.0)


# ============================================================================= public API

_BUILDERS = {"rain": _rain, "surf": _surf, "wind": _wind, "night": _night, "forest": _forest,
             "vinyl": _vinyl, "hiss": _hiss, "space": _space, "underwater": _underwater, "city": _city}


def _render(kind="rain", dur=16.0, seed=0, macro=None, info: dict | None = None) -> np.ndarray:
    kind = kind if isinstance(kind, str) and kind in _BUILDERS else "rain"
    d = min(_MAX_DUR, max(_MIN_DUR, _num(dur, 16.0)))
    n = max(1, int(round(d * SR)))
    c = _Ctx(kind, n, int(_num(seed, 0)), macro, info)
    return _BUILDERS[kind](c)


def bed(kind: str = "rain", dur: float = 16.0, seed: int = 0, macro: dict | None = None) -> np.ndarray:
    """A seamless ambience loop -> float32 (2, round(dur * SR)) at -26 dBFS RMS.

    ``kind`` is one of ``BEDS`` (anything else gives rain); ``dur`` is clamped to 0.25 .. 120 s;
    ``seed`` selects another take of the same place; ``macro`` keys: tone, motion, air, width,
    density (0..1, see the module docstring). The end of the loop joins its start.
    """
    return _render(kind, dur, seed, macro)


# ----------------------------------------------------------------------------- sound sheet

def _write_wav(path: str, x: np.ndarray) -> None:
    import wave
    pcm = (np.clip(np.asarray(x, dtype=np.float64).T, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)


def _main(argv) -> int:
    import os
    import time
    out = argv[1] if len(argv) > 1 else "atmos_sheet"
    os.makedirs(out, exist_ok=True)
    variants = (("default", {}),
                ("dark_calm_sparse", {"tone": 0.15, "motion": 0.1, "air": 0.25, "density": 0.15}),
                ("bright_busy_dense", {"tone": 0.85, "motion": 0.9, "air": 0.8, "density": 0.9}))
    lines = [f"{'file':44s} {'rms dB':>7s} {'peak dB':>8s} {'corr':>6s} {'build s':>8s}  content"]
    print(lines[0])
    for i, kind in enumerate(BEDS):
        for name, macro in variants:
            t0 = time.perf_counter()
            x = bed(kind, 16.0, seed=1, macro=macro)
            dt = time.perf_counter() - t0
            fn = f"{i + 1:02d}_{kind}_{name}.wav"
            _write_wav(os.path.join(out, fn), x)
            xx = x.astype(np.float64)
            corr = float(np.sum(xx[0] * xx[1]) / math.sqrt(np.sum(xx[0] ** 2) * np.sum(xx[1] ** 2) + 1e-30))
            what = "16 s, seed 1, " + (", ".join(f"{k}={v}" for k, v in macro.items()) or "default macro")
            lines.append(f"{fn:44s} {20 * math.log10(rms(xx) + 1e-12):7.2f} {20 * math.log10(peak(xx) + 1e-12):8.2f} "
                         f"{corr:6.2f} {dt:8.2f}  {what}")
            print(lines[-1])
        x = bed(kind, 8.0, seed=2)
        fn = f"{i + 1:02d}_{kind}_loop_x3.wav"
        _write_wav(os.path.join(out, fn), np.concatenate([x, x, x], axis=1))
        lines.append(f"{fn:44s} {'':7s} {'':8s} {'':6s} {'':8s}  8 s loop (seed 2) played three times: "
                     "junctions at 8 s and 16 s")
        print(lines[-1])
    with open(os.path.join(out, "index.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv))
