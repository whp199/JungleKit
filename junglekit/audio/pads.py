# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pads: the sustained, slowly evolving chords that carry the "atmospheric" in atmospheric jungle.

    chord(patch, midis, dur, tune, seed, macro, attack, release, vel) -> float32 (2, n)

``n = round((dur + release) * SR)``: the chord is held for ``dur`` seconds and then released, so
that consecutive chords overlap-add into an unbroken bed.

What the reference pads measure like (research sheet 04, sections 2 and 8)
--------------------------------------------------------------------------
* Every partial is a *cluster* of lines: power-weighted width sigma 13-22 cents for the dreamy
  pads (5-13 cents for the cleaner ROMpler type), the same in cents at every frequency, and every
  partial fades (p95 / p5 of its envelope 15-25 dB) at 0.2-8 Hz with no single LFO rate. That is
  a large ensemble or a stack of detuned oscillators, not a two-oscillator chorus.
* Pads are dark and band-passed: little below 125 Hz, a steep low-pass at 1.0-1.2 kHz (dark) or
  2.5-3 kHz (bright layer), power centroid 300-700 Hz, 85 % of the energy below 0.5-1.5 kHz, and
  the brightness moves over 4-10 s.
* The dreamiest ones are two independent channels (L/R correlation about 0) from 125 Hz to 8 kHz.

The engine: the whole chord as one spectrum
-------------------------------------------
Everything that sustains is written into one spectrum that is as long as the chord (or longer)
and turned into sound by one inverse FFT per layer. The "table" is the chord: nothing loops,
however long ``dur`` is, a cold render costs the same as a warm one, and there is nothing to
cache but source tables. Levels are exact (Parseval): they are designed, not normalised. Two
kinds of sources live in that spectrum:

* *Clouds* for whatever is an ensemble of many players or noise (``strings``, the choir section,
  the pad of ``halo``; breath, air, bow noise, hiss). This is the idea of ``gen.padsynth`` one
  level up (private ``_deposit`` / ``_spectra``; the foundation function peak-normalises one
  looped note with one stereo width, which loses the level relations and the mono low end a
  calibrated chord needs): every partial gets a *line shape* in cents (a Gaussian, or a wide
  breath band), deterministic magnitudes and random phases. Each partial is then a narrow-band
  Gaussian process: its envelope is Rayleigh distributed (p95 / p5 = 17.7 dB) and fades about
  once per second per Hz of line width, with no periodicity.
* *Oscillator banks* for the synthesizers (``warm``, ``glass``, ``sweep``, ``tape``;
  ``_osc_bank``). An oscillator is one line per harmonic on exact multiples of its own bin, with
  the phases of a sawtooth (or of the patch's wave): a real band-limited oscillator that keeps
  its waveform for the whole chord. A note is a stack of 3 to 14 of them, detuned by the patch
  and placed left and right, so the beating is that of a unison stack: harmonic k beats k times
  faster, in one pattern that sweeps through the spectrum, and never dies away into noise. The
  analogue patches let every oscillator drift by a cent or two (constant amplitude, the
  spectrum of ``exp(j k theta(t))`` written around every harmonic), so that no beat keeps its
  rate. The spectrum of these patches is at least twice as long as the chord (what lies on
  even bins would repeat after half of it) and at least 8.3 s (0.12 Hz per bin).
* Stereo. Clouds are built as mid + side with a prescribed coherence per frequency: no side at
  all below 90 Hz (bit-identical channels), rising over 90-170 Hz to the patch width (L/R
  correlation 0.05-0.15): the warmth of a pad is wide, only the octave of the sub is not.
  Oscillators are panned with the same law: in the centre below 90 Hz, at their place
  (80-100 % left or right) from 170 Hz. Effects that re-introduce low side signal are
  followed by a zero-phase side high-pass (``_mono_low``, 87-175 Hz); behind
  a saturator the sum signal passes a coupling stage as well (14-28 Hz), which takes out the
  difference tones that a driven detuned chord has all the way down to 0 Hz.
* Movement (``_motion`` / ``_modulate``): the spectrum is split into bands of 1/6 octave around
  the patch's cutoff (raised-cosine slices of one spectrum, so they share their phases) and
  every band gets a slow gain curve: an exact zero-phase time-varying filter. The curves follow
  a "cutoff" (onset bloom of 0.3-1 octave, a random wander of +-0.3-0.5 octave with 4-8 s per
  swing, closing by 0.8-1 octave during the release) seen through the patch's low-pass slope
  (a 36 dB/oct corner is followed within 1 dB), plus a drift of the spectral balance of
  +-1-1.8 dB that is independent from octave to octave (1.2-4 s) and a +-0.5 dB common swell.
  A band is narrow, so its gain is applied at a few hundred samples per chord (shifted to
  0 Hz, inverse FFT of its own bins, multiply, FFT back into place): the cost hardly depends
  on the number of bands. ``sweep`` uses the same machine with 1/12-octave bands for a resonant
  24 dB/oct filter: no coefficient steps, hence no zipper noise.
* Voicing: every note is scaled to the same weighted power (half the B-weighting in dB, measured
  after the patch's low cut, which may take at most 3 dB), -1.5 dB/oct above C5 and -2.5 dB/oct
  below C3, +-0.4 dB of scatter; total power grows with the square root of the number of notes
  (1.5 dB per doubling). The low cut (115-170 Hz) thins the fundamentals of the low notes instead
  of removing the notes. The power is measured *behind the chorus* of the patch (``_comb``):
  for a steady partial below 1 kHz the delay lines are a comb filter, the same on every cycle
  of the LFO, and the ``width`` macro favours what sits in the mono band; unvoiced, the A3 of
  ``glass`` was 4.7 dB below its C4, and ``warm`` 1.5 dB weaker below F3 than above. Every
  stack of oscillators or singers is centred on its note (pitch within 1-3 cents in mono; a
  single channel of ``tape`` and ``choir``, whose three sources per note stand at different
  places, may sit up to 7 cents off).

Envelope and junctions
----------------------
Attack ``a(t) = sin(pi/2 * t/A)``. Release power ``r2(t) = min(max(e, 0.88 c), c + 0.2 *
10^(-3 max(t - A', 0) / R))`` with ``e = 10^(-6 t / R)`` (60 dB in ``release`` seconds),
``c = cos^2(pi/2 * min(t / A', 1))`` and ``A' = min(A, 0.8 R)``, faded to zero over the last
10 % of R. ``c`` is the power complement of the attack of a chord with the same attack time that
starts at ``dur``, so tail + next attack stay within about 1 dB of the sustain level whenever
the attack is not longer than 0.8 x the release (every patch default, and the slow 1.6 s
attacks with 2.6 s releases that the arranger asks for); fast attacks simply leave the
exponential, and the default attack of ``glass`` and ``halo`` leaves room for their onset
sounds. The envelope is applied to the finished signal at audio rate.

Patches (defaults at vel 0.8)
-----------------------------
``warm``     Juno / Jupiter pad. Twelve oscillators per note (six on each side) inside +-24 cents,
             each a sawtooth with its sub-octave square (-9 dB) locked to it, drifting by
             +-1.2 cents; per-voice 30 dB/oct low-pass at 1.1 kHz (key tracking 0.4, +-0.06 oct
             voice tolerance, 2.6 dB shoulder below the cutoff), low cut 120 Hz. Juno-60 chorus I
             (0.513 Hz triangle, 1.66-5.35 ms, wet 0.83, right LFO inverted) and the hiss of its
             bucket brigades at -46 dB; tanh drive. A 0.35 s, R 2.2 s.
``strings``  String ensemble. 8' saw (-5 dB/oct) + 4' rank at -8 dB, one Gaussian line of sigma
             10 cents per harmonic, body bumps (290 / 540 Hz, dip at 1.65 kHz, hill at 2.5 kHz),
             36 dB/oct low-pass at 2.8 kHz, low cut 150 Hz. Solina ensemble: three delay lines
             120 degrees apart (0.6 Hz +-1 ms and 6 Hz +-0.16 ms around 5 ms), left and right feed
             one line each and share the third. Bow noise: 60-cent bands on the harmonics from
             1 kHz up, 18 dB below the note. A 0.55 s, R 1.9 s.
``choir``    Wordless choir. Three *individual* singers per note (two above six notes): a
             band-limited sawtooth read at 24 kHz with its own pitch (scatter 8 cents around the
             note, which the three hit together; +-5 cents of drift, an onset scoop of 15-45 cents,
             vibrato of 5-6.3 Hz and 10-24 cents that sets in after 0.25-0.9 s), 40 % of the note,
             in front of a diffuse section (sigma 18 cents).
             Both go through the vocal-tract model of research 09 C.4 (cascade F1 * F2 + parallel
             F3-F5, tenor below and alto above middle C, formant bandwidths widened by 8 %, upper
             formants trimmed 24 / 14 dB, low-pass 5 kHz), so vibrato moves the harmonics under
             fixed formants. The vowel sits between "oh" and "aah", opens during the first 0.2 s
             and drifts along ooh-oh-aah; every note keeps its loudness whatever the vowel does to
             its harmonics. The band above 1.6 kHz follows the singers' effort (+-3 dB). Breath
             noise at -26 dB with a burst that leads the voices. A 0.28 s, R 1.5 s.
``glass``    D-50 / JD-800 digital pad. Hollow partial table (h1 0 dB, h2 -16, h3 -10, h5 -14,
             h7 -12, h9 -17, h11 -20, h14 -22, h16 -24, h21 -28 over a 0.03 / n floor) played by
             eight stable oscillators per note: on each side an outer pair at +-8 cents and an
             inner pair at +-3 cents (sigma 6-7: the clean type); low cut 170 Hz. A pitched breath
             layer (55-cent bands, -21 dB), stationary air to 12 kHz (-27 dB), and a
             sampled-sounding attack in front of the slow sustain: a breath chiff (noise through a
             band-pass at 7 x the chord's mean pitch, 1.8-4 kHz, Q 2, that peaks after 16 ms,
             10 dB below the chord, and is gone after 0.1 s) and a glass "tink" (4 f0 and
             9.28 f0, T60 0.7 / 0.4 s). Dimension chorus (two line pairs, 7 and 11 ms, 0.25 and
             0.5 Hz). A 0.22 s, R 2.4 s.
``sweep``    Supersaw: fourteen stable sawtooth oscillators per note (seven on each side, JP-8000
             spacing, outer pair +-27 cents, harmonics up to 12 kHz) through one resonant
             24 dB/oct low-pass for the whole chord (two 2-pole sections, peak +10 dB) that swings
             +-1.3 octaves around 950 Hz (the centre follows the mean pitch of the chord by half;
             the cutoff never falls below 1.25 x that mean pitch, so the chord is never filtered
             away) with a period of 7 s (10 s .. 4 s with ``motion``; the rate itself wobbles by
             12 %), starting closed. Two thirds (in dB) of what the sweep does to the level are
             taken out again. A 0.45 s, R 2.4 s.
``halo``     An FM chime on every note (hum at f0; prime at 2 f0 with a 7 f0 modulator, i.e.
             1 : 3.5; index 1.5 at C4 falling to 8 % within 1.1 s; T60 2.4 s), rolled upwards 5 ms per
             note, over a soft pad (-7.5 dB/oct, octave partials lifted, sigma 13 cents, 24 dB/oct
             at 1.7 kHz) that blooms in over 0.9 s while its filter opens by an octave. R 3.0 s.
``tape``     A "sampled chord": three analogue oscillators per note (below, on and above the
             note within +-9 cents, each drifting by +-2 cents; one left, one right, one in the
             middle; saw-like, even harmonics -3 dB) through 24 dB/oct at 2 kHz, then one tape and
             sampler chain for the whole chord: band limit 150 Hz-5.3 kHz, hiss at -44 dB, wow
             0.556 Hz +-5 cents with +-1.5 cents of drift and 7.5 Hz flutter, treble-emphasised
             tape saturation, and an 11.5-bit converter at 20.5 kHz with zero-order hold
             (``_converter``: the droop and the first image of the hold at their true levels,
             nothing folded back into the audio band; its grain fades with the chord, because the
             sampler's amplifier sits behind the converter). Narrower stereo (correlation 0.5).
             A 0.10 s, R 1.4 s.

Macros (0..1, see ``INFO``): ``tone`` cutoff +-1 octave (choir: vowel ooh .. aah; glass: also +-8 dB
on the upper partials; halo: also the slope of the pad, -9.6 .. -5.4 dB/oct), ``motion`` depth of
the slow movement (sweep: rate and depth; choir: vibrato and vowel drift; tape: wow and oscillator
drift), ``detune`` width of the stack or cluster, ``width`` stereo (0 = mono, 0.5 = patch default,
1 = fully apart), ``air`` breath / chiff / bow noise (halo: bell level), ``drive`` saturation
(sweep: resonance, +4.5 .. +14.5 dB), ``age`` (tape) wow depth, treble loss (cutoff +-0.4 octave,
band limit 9 .. 3.2 kHz), bit depth, sample rate and hiss.

Level: the sustain of ``[48, 55, 60, 64, 67]`` at vel 0.8 is -20 dBFS RMS for every patch (``_CAL``,
mean over 48 seeds; a single render lies within +-1 dB, standard deviation 0.2-0.4 dB, because
the partials beat and the level breathes). ``vel`` scales the level by ``(vel / 0.8)^1.4`` and the
cutoff by 1.2 octaves per unit, and makes soft chords speak up to 24 % slower (hard ones 6 %
faster). The result starts and ends at zero (2 ms guards) and has no DC (what is left of a mean
is taken out as a pedestal with the same ramps). Everything is a pure function of the arguments
(``core.rng_for``); the only cache is a bounded LRU of immutable band-limited source tables.
"""
from __future__ import annotations

import copy
import math
from collections import OrderedDict

import numpy as np

from . import fx, gen
from .core import SR, db2lin, fast_len, midi_to_hz, rng_for, soft_limit
from .filt import eq

VERSION = 3

PATCHES = ("warm", "strings", "choir", "glass", "sweep", "halo", "tape")

INFO: dict[str, dict] = {
    "warm": {"range": [36, 88], "poly": True, "sustained": True,
             "macros": {"tone": 0.5, "motion": 0.5, "drive": 0.25, "detune": 0.5, "width": 0.5},
             "desc": "dark Juno / Jupiter analogue pad (detuned saw + sub oscillators) with BBD chorus: "
                     "the default bed"},
    "strings": {"range": [40, 96], "poly": True, "sustained": True,
                "macros": {"tone": 0.5, "motion": 0.5, "air": 0.3, "detune": 0.5, "width": 0.5},
                "desc": "string ensemble (Solina triple chorus), brighter, slow attack; air = bow noise"},
    "choir": {"range": [41, 84], "poly": True, "sustained": True,
              "macros": {"tone": 0.5, "motion": 0.5, "air": 0.5, "detune": 0.5, "width": 0.5},
              "desc": "wordless sampled-style choir; tone = vowel ooh..aah, motion = vibrato and vowel drift, "
                      "air = breath"},
    "glass": {"range": [45, 96], "poly": True, "sustained": True,
              "macros": {"tone": 0.5, "motion": 0.5, "air": 0.5, "detune": 0.5, "width": 0.5},
              "desc": "airy digital pad (D-50 / JD-800): chiff and glass attack, hollow soft sustain; "
                      "air = chiff, breath and air"},
    "sweep": {"range": [36, 88], "poly": True, "sustained": True,
              "macros": {"tone": 0.5, "motion": 0.5, "drive": 0.5, "detune": 0.5, "width": 0.5},
              "desc": "supersaw stack through a slow resonant low-pass sweep (period 10 s .. 4 s with motion); "
                      "drive = resonance"},
    "halo": {"range": [45, 91], "poly": True, "sustained": True,
             "macros": {"tone": 0.5, "motion": 0.5, "air": 0.5, "detune": 0.5, "width": 0.5},
             "desc": "FM bell attack that blooms into a wide soft pad; air = bell level"},
    "tape": {"range": [40, 88], "poly": True, "sustained": True,
             "macros": {"tone": 0.5, "motion": 0.5, "drive": 0.4, "age": 0.5, "detune": 0.5, "width": 0.5},
             "desc": "mellow wow-and-flutter 'sampled chord' pad (three drifting oscillators per note), band-limited "
                     "and slightly gritty; age = wow, band limit, bits, hiss"},
}

_HOP = 128                              # control rate: 375 Hz
_KC = 1200.0 / math.log(2.0)            # cents per unit of relative frequency
_MAX_NOTES = 12
_REF_NOTES = 5.0                        # note count of the calibration chord

# the stereo image starts above the octave of the sub: no side signal up to _MONO_HZ, all of it from _WIDE_HZ
_MONO_HZ = 90.0
_WIDE_HZ = 170.0
_SIDE_FC = math.sqrt(_MONO_HZ * _WIDE_HZ)      # centre of the same crossover for effects (``_mono_low``)

# patch table: attack (s), release (s), L/R correlation of the cloud layers above 300 Hz at width 0.5
_DEF = {
    "warm": (0.35, 2.2, 0.12),
    "strings": (0.55, 1.9, 0.15),
    "choir": (0.28, 1.5, 0.10),
    "glass": (0.22, 2.4, 0.10),
    "sweep": (0.45, 2.4, 0.15),
    "halo": (0.90, 3.0, 0.05),
    "tape": (0.10, 1.4, 0.50),
}

# Patches built from phase-locked oscillators. Their spectrum is at least twice as long as the
# chord: every line sits on a bin, so whatever lies on even bins (all even harmonics, and every
# harmonic of half of the oscillators) repeats after half the length of the spectrum, and that
# must not happen while the chord sounds. It is never shorter than _OSC_NFFT samples either
# (0.12 Hz per bin): the oscillators of a note keep distinct frequencies and a single oscillator
# is at most 0.06 Hz off, however short the chord is.
_OSC = frozenset(("warm", "glass", "sweep", "tape"))
_OSC_NFFT = 400000

# L/R correlation of the finished patch over the whole band (measured on the calibration chord): what
# folding the side signal in for a width below 0.5 has to be compensated for
_CORR = {"warm": 0.10, "strings": 0.02, "choir": 0.17, "glass": 0.18, "sweep": 0.15, "halo": 0.06, "tape": 0.53}

# gain (dB) that puts the sustain of [48, 55, 60, 64, 67] at vel 0.8 on -20 dBFS RMS (measured)
_CAL = {"warm": -27.43, "strings": -27.44, "choir": -26.14, "glass": -27.46, "sweep": -26.58, "halo": -27.43,
        "tape": -27.70}


# ----------------------------------------------------------------------------- small helpers

def _clamp(v, lo: float, hi: float, default: float) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return lo if v < lo else hi if v > hi else v


def _fft_len(n: int) -> int:
    """5-smooth FFT size >= n that is divisible by 4 (the choir renders its singers at half rate)."""
    m = fast_len(max(64, int(n)))
    while m % 4:
        m = fast_len(m + 1)
    return m


def _note_weight(f: np.ndarray) -> np.ndarray:
    """Note-balancing weight: half of the B-weighting in dB (0 dB at 1 kHz, -2.1 dB at 125 Hz), a
    mild equal-loudness curve halfway between plain RMS and the 70-phon contour."""
    f2 = np.square(np.asarray(f, dtype=np.float64))
    r = (12194.0 ** 2 * f2 * np.sqrt(f2)) / ((f2 + 20.6 ** 2) * np.sqrt(f2 + 158.5 ** 2) * (f2 + 12194.0 ** 2))
    return r * 1.0197


def _lp2(f, fc: float, order: int):
    """|H|^2 of a Butterworth low-pass of the given order."""
    return 1.0 / (1.0 + (np.asarray(f, dtype=np.float64) / fc) ** (2 * order))


def _hp2(f, fc: float, order: int):
    """|H|^2 of a Butterworth high-pass of the given order."""
    x = (np.asarray(f, dtype=np.float64) / fc) ** (2 * order)
    return x / (1.0 + x)


def _lp_db(x, order: int):
    return -10.0 * np.log10(1.0 + np.asarray(x, dtype=np.float64) ** (2 * order))


def _bumps_db(f, bumps) -> np.ndarray:
    """Sum of Gaussian bumps on a log-frequency axis: (centre_hz, gain_db, width_octaves)."""
    lf = np.log2(np.asarray(f, dtype=np.float64))
    out = np.zeros_like(lf)
    for fc, g, w in bumps:
        out += g * np.exp(-0.5 * np.square((lf - math.log2(fc)) / w))
    return out


_RAMP = np.arange(_HOP, dtype=np.float64) / _HOP
_RAMP2 = np.arange(_HOP // 2, dtype=np.float64) / (_HOP // 2)


def _up(g: np.ndarray, n: int, ramp: np.ndarray = _RAMP) -> np.ndarray:
    """Control rate -> audio rate by linear interpolation (one control point per ``len(ramp)`` samples)."""
    return (g[:-1, None] + np.diff(g)[:, None] * ramp[None, :]).ravel()[:n]


def _wander(rng: np.random.Generator, nc: int, dt: float, period: float) -> np.ndarray:
    """Slow irregular control curve in [-1, 1]: alternating random extremes, about ``period``
    seconds per full swing, joined by smoothsteps (never periodic, never still)."""
    step = 0.5 * max(period, 4.0 * dt)
    k = int(nc * dt / (0.6 * step)) + 4
    gaps = step * rng.uniform(0.6, 1.4, k)
    kt = np.cumsum(gaps) - gaps[0] - step * rng.uniform(0.0, 1.0)
    kv = rng.uniform(0.3, 1.0, k) * np.where(np.arange(k) % 2 == 0, 1.0, -1.0) * rng.choice((-1.0, 1.0))
    t = np.arange(nc) * dt
    i = np.clip(np.searchsorted(kt, t, side="right") - 1, 0, k - 2)
    u = np.clip((t - kt[i]) / (kt[i + 1] - kt[i]), 0.0, 1.0)
    w = u * u * (3.0 - 2.0 * u)
    return kv[i] * (1.0 - w) + kv[i + 1] * w


_ROOTS: list = []


def _phasors(rng: np.random.Generator, nb: int) -> np.ndarray:
    """``nb`` random unit phasors (phase quantised to 1/4096 turn)."""
    if not _ROOTS:
        _ROOTS.append(np.exp((2j * math.pi / 4096.0) * np.arange(4096)))
    return _ROOTS[0][rng.integers(0, 4096, nb)]


_TABLES: OrderedDict = OrderedDict()      # bounded LRU of immutable source tables
_TABLES_MAX = 96


def _saw_table(harmonics: int) -> np.ndarray:
    """One cycle (4096 + 1 samples) of ``sum sin(2 pi k t) / k``, k = 1..harmonics."""
    key = ("saw", int(harmonics))
    tab = _TABLES.get(key)
    if tab is not None:
        _TABLES.move_to_end(key)
        return tab
    h = int(max(1, min(harmonics, 1024)))
    sp = np.zeros(2049, dtype=np.complex128)
    sp[1:h + 1] = (-0.5j * 4096.0) / np.arange(1, h + 1)
    cyc = np.fft.irfft(sp, 4096)
    tab = np.concatenate([cyc, cyc[:1]])
    tab.setflags(write=False)
    _TABLES[key] = tab
    while len(_TABLES) > _TABLES_MAX:
        _TABLES.popitem(last=False)
    return tab


# ----------------------------------------------------------------------------- the job (one chord)

class _Job:
    """Everything one ``chord`` call shares between its layers."""

    def __init__(self, name: str, mids: list, dur: float, vel: float, seed: int, mac: dict,
                 att: float, rel: float, n: int):
        self.name = name
        self.mids = mids
        self.f0 = [float(midi_to_hz(m)) for m in mids]
        self.dur = dur
        self.vel = vel
        self.seed = seed
        self.mac = mac
        self.att = att
        self.rel = rel
        self.n = n
        self.nfft = _fft_len(max(2 * self.n + 4800, _OSC_NFFT) if name in _OSC else self.n + 2400)
        self.nb = self.nfft // 2 + 1
        self.binhz = SR / self.nfft
        self.nc = self.n // _HOP + 2
        self.dt = _HOP / SR
        self.tc = np.arange(self.nc) * self.dt
        self.key = tuple(round(m, 4) for m in mids)
        w = mac["width"]
        rho = _DEF[name][2]
        self.rho = rho if w <= 0.5 else rho - (2.0 * w - 1.0) * (rho + 0.03)
        self.spread = max(0.0, 2.0 * w - 1.0)                      # 0 at the patch width .. 1 fully apart
        # per-note level: register law, a little scatter, chord-size law (total power ~ sqrt(count))
        r = self.rng("levels")
        cnt = -5.0 * math.log10(len(mids) / _REF_NOTES) if mids else 0.0
        self.note_db = []
        for m in mids:
            reg = -1.5 * (m - 72.0) / 12.0 if m > 72.0 else (-2.5 * (48.0 - m) / 12.0 if m < 48.0 else 0.0)
            self.note_db.append(reg + cnt + float(r.uniform(-0.4, 0.4)))
        self.gain = db2lin(_CAL[name]) * (vel / 0.8) ** 1.4
        self.bright = 2.0 * (mac["tone"] - 0.5) + 1.2 * (vel - 0.8)      # octaves of cutoff
        self._work = None
        self._ms: dict = {}
        # the same chord with a spectrum that is just as long as the chord: for the noise layers
        # (hiss, breath, air) of the oscillator patches, which need no more
        self.cl = self
        if name in _OSC:
            cl = self.cl = copy.copy(self)
            cl.nfft = _fft_len(self.n + 2400)
            cl.nb = cl.nfft // 2 + 1
            cl.binhz = SR / cl.nfft
            cl._ms = {}
            cl.cl = cl

    def rng(self, *keys) -> np.random.Generator:
        return rng_for("pads", self.name, self.seed, self.key, *keys)

    # -- spectral axes
    def bins(self, f_lo: float, f_hi: float) -> tuple[int, int]:
        a = max(1, int(math.ceil(f_lo / self.binhz)))
        b = min(self.nb - 1, int(f_hi / self.binhz) + 1)
        return a, max(a, b)

    def ms(self, rho_hi: float) -> tuple[np.ndarray, np.ndarray]:
        """Mid and side amplitude factors per bin: mono up to ``_MONO_HZ``, ``rho_hi`` from ``_WIDE_HZ``."""
        key = round(rho_hi, 4)
        got = self._ms.get(key)
        if got is None:
            rho_hi = max(-0.2, min(1.0, rho_hi))
            m = np.full(self.nb, math.sqrt(0.5 * (1.0 + rho_hi)))
            s = np.full(self.nb, math.sqrt(0.5 * (1.0 - rho_hi)))
            a, b = self.bins(_MONO_HZ, _WIDE_HZ)
            m[:a] = 1.0
            s[:a] = 0.0
            if b > a:
                x = np.clip(np.log2(np.arange(a, b) * self.binhz / _MONO_HZ) / math.log2(_WIDE_HZ / _MONO_HZ), 0.0, 1.0)
                rho = 1.0 - (1.0 - rho_hi) * (0.5 - 0.5 * np.cos(np.pi * x))
                m[a:b] = np.sqrt(0.5 * (1.0 + rho))
                s[a:b] = np.sqrt(0.5 * (1.0 - rho))
            got = self._ms[key] = (m, s)
        return got

    def pan(self, f: np.ndarray, pan) -> tuple[np.ndarray, np.ndarray]:
        """Left and right gains at the frequencies ``f`` of a source placed at ``pan`` (-1 .. 1):
        constant power, in the centre up to ``_MONO_HZ``, at its place from ``_WIDE_HZ`` (same law as ``ms``).
        The ``width`` macro above 0.5 moves every source towards its own side."""
        x = np.clip(np.log2(np.maximum(f, 1.0) / _MONO_HZ) / math.log2(_WIDE_HZ / _MONO_HZ), 0.0, 1.0)
        side = 1.0 if pan >= 0.0 else -1.0
        p = pan + (side - pan) * self.spread
        th = (0.25 * math.pi) * (1.0 + p * (0.5 - 0.5 * np.cos(np.pi * x)))
        return np.cos(th), np.sin(th)

    def lowcut(self, P: np.ndarray, fc: float, order: int = 4) -> None:
        """Multiply a power profile by a Butterworth high-pass (in place)."""
        b = min(self.nb, int(8.0 * fc / self.binhz) + 2)
        P[1:b] *= _hp2(np.arange(1, b) * self.binhz, fc, order)

    def shape_floor(self, f_min: float) -> float:
        """Smallest line width (cents) that the spectrum of this length can represent at ``f_min``."""
        return 0.75 * _KC * self.binhz / max(f_min, 20.0)

    # -- envelopes (control rate)
    def attack(self, a: float | None = None, delay: float = 0.0) -> np.ndarray:
        a = self.att if a is None else a
        return np.sin((0.5 * np.pi) * np.clip((self.tc - delay) / max(a, 1e-4), 0.0, 1.0))

    def release(self) -> np.ndarray:
        """Release gain: exponential (60 dB in ``rel`` s), bounded to complement the next attack."""
        out = np.ones(self.nc)
        tau = self.tc - self.dur
        k = tau > 0.0
        t = tau[k]
        r = self.rel
        e = 10.0 ** (-6.0 * t / r)
        ac = min(self.att, 0.8 * r)
        c = np.square(np.cos((0.5 * np.pi) * np.clip(t / ac, 0.0, 1.0)))
        p = np.minimum(np.maximum(e, 0.88 * c), c + 0.2 * 10.0 ** (-3.0 * np.maximum(t - ac, 0.0) / r))
        f = np.clip((r - t) / (0.1 * r), 0.0, 1.0)
        out[k] = np.sqrt(p) * (0.5 - 0.5 * np.cos(np.pi * f))
        return out


# ----------------------------------------------------------------------------- spectral engine

def _lineshape(lines, floor: float):
    """Tabulate a power line shape: ``lines`` = [(offset_cents, sigma_cents, weight), ...]."""
    off = np.array([ln[0] for ln in lines], dtype=np.float64)
    sig = np.hypot(np.array([ln[1] for ln in lines], dtype=np.float64), floor)
    w = np.array([ln[2] for ln in lines], dtype=np.float64)
    w = w / np.sum(w)
    ext = float(np.max(np.abs(off) + 4.0 * sig))
    m = int(min(6001, max(33, math.ceil(6.0 * ext / float(np.min(sig)))))) | 1
    grid = np.linspace(-ext, ext, m)
    z = (grid[None, :] - off[:, None]) / sig[:, None]
    tab = ((w / sig)[:, None] * np.exp(np.maximum(-0.5 * z * z, -690.0))).sum(axis=0)     # (no underflow)
    return grid, tab, ext


def _deposit(P: np.ndarray, binhz: float, freqs, powers, shape) -> None:
    """Add partials to the power profile ``P`` (one value per rfft bin).

    Partial j gets ``powers[j]`` (mean-square level of the finished signal) spread around
    ``freqs[j]`` with the line shape, whose width is constant in cents. Power is exact per partial.
    """
    grid, tab, ext = shape
    nb = len(P)
    up = 2.0 ** (ext / 1200.0)
    for fj, pj in zip(np.asarray(freqs, dtype=np.float64).tolist(), np.asarray(powers, dtype=np.float64).tolist()):
        if pj <= 0.0:
            continue
        c = fj / binhz
        b0 = max(1, int(math.ceil(c / up)))
        b1 = min(nb - 2, int(c * up))
        if b1 >= b0:
            b = np.arange(b0, b1 + 1, dtype=np.float64)
            v = np.interp(_KC * np.log(b / c), grid, tab) / b
            s = float(v.sum())
            if s > 0.0:
                P[b0:b1 + 1] += v * (pj / s)
                continue
        b = int(round(c))
        if 1 <= b <= nb - 2:
            P[b] += pj


def _spectra(job: _Job, P: np.ndarray, rho: float, tag, ph=None):
    """Power profile -> complex spectra (left, right) with random phases and the job's coherence."""
    a = np.sqrt(P)
    a *= job.nfft / math.sqrt(2.0)                # irfft scaling: bin power p <-> |X| = n sqrt(p / 2)
    m, s = job.ms(rho)
    if ph is None:
        ph = (_phasors(job.rng(tag, "mid"), job.nb), _phasors(job.rng(tag, "side"), job.nb))
    u = ph[0] * (a * m)
    v = ph[1] * (a * s)
    return u + v, u - v, ph


def _osc_bank(job: _Job, sp: np.ndarray, f0: float, mult: np.ndarray, pw: np.ndarray, cents, wts, pans,
              rng: np.random.Generator, taken: set, drift: float = 0.0) -> None:
    """Add phase-locked oscillators to the complex spectra ``sp`` (2, nb).

    Every oscillator is one line per partial: its base frequency ``f0 * 2^(cents / 1200)`` is
    moved to the nearest free bin ``b`` of the spectrum (at most half a bin, 0.06 Hz, off) and
    partial ``mult[j]`` sits exactly on bin ``mult[j] * b`` with phase ``mult[j] * psi - pi / 2``
    (``psi`` random per oscillator). The partials are therefore exact multiples with fixed phase
    relations: with amplitudes 1 / k the oscillator *is* a band-limited sawtooth, for as long as
    the chord lasts, and the beating between the oscillators of a note is the beating of a real
    unison stack (harmonic k beats k times faster, in the same pattern).

    ``drift`` > 0 makes it an analogue oscillator: its pitch wanders by +-``drift`` cents (3-8 s
    per swing) around the exact frequency, so no beat between two oscillators keeps its rate.
    The phase path ``theta(t)`` of the fundamental is sampled a few hundred times over the
    chord; partial k is the carrier on its bin times ``exp(j k theta)``, whose spectrum (a few
    dozen bins) is written around that bin. The amplitude stays constant, as it should.

    ``pw``: power of every partial of the whole note per channel (as in ``_deposit``); oscillator
    j gets the share ``wts[j]`` (the shares of a note sum to one) and the place ``pans[j]``.
    ``taken``: the bins that the oscillators of this note occupy already (updated).
    """
    nb, bh = job.nb, job.binhz
    keep = pw > 1e-8 * float(pw.max())                             # partials 80 dB down are left out
    mult = mult[keep]
    amp = np.sqrt(pw[keep]) * job.nfft                             # mean power p per channel <-> |X| = n sqrt(p)
    if drift > 0.0:
        # samples of the phase path: twice the largest deviation of the top partial, and some room
        period = job.nfft / SR
        top = float(mult[-1])
        m = fast_len(int(period * (2.4 * top * (5.8e-4 * drift * f0 + 0.5 * bh) + 4.0)) + 16)
        tm = np.arange(m) * (period / m)
        t_end = job.n / SR
        back = np.clip((tm - t_end) / max(period - t_end, 1e-9), 0.0, 1.0)
        back = 1.0 - back * back * (3.0 - 2.0 * back)              # behind the chord the phase returns to its start
        i_end = min(m - 1, int(t_end * m / period))
        off = np.fft.fftfreq(m, 1.0 / m).astype(np.int64)
    for c, w, pan in zip(cents, wts, pans):
        f = f0 * 2.0 ** (float(c) / 1200.0)
        b = max(1, int(round(f / bh)))
        if drift <= 0.0:
            while b in taken:                                      # two oscillators never share a frequency
                b += 1
            taken.add(b)
        idx = mult * b
        k = idx < nb - 1
        if drift > 0.0:
            q = min(m // 2 - 1, (b - 1) // 2)                      # half-width of a partial's cluster in bins
            k &= (idx + q < nb - 1) & (idx - q > 0)
        idx = idx[k]
        z = (amp[k] * math.sqrt(float(w))) * np.exp(1j * (mult[k] * float(rng.uniform(0.0, 2.0 * math.pi))
                                                          - 0.5 * math.pi))
        gl, gr = job.pan(idx * bh, float(pan))
        if drift <= 0.0:
            sp[0, idx] += z * gl
            sp[1, idx] += z * gr
            continue
        dev = drift * _wander(rng, m, period / m, float(rng.uniform(3.0, 8.0)))       # cents
        hz_off = (f - b * bh) + f * (math.log(2.0) / 1200.0) * dev                   # ... around the exact pitch
        theta = (2.0 * math.pi * period / m) * np.cumsum(hz_off)
        theta = np.where(tm <= t_end, theta, theta[i_end] * back)
        clu = np.fft.fft(np.exp(1j * np.outer(mult[k], theta)), axis=1) / m
        sel = np.abs(off) <= q
        cols = idx[:, None] + off[None, sel]
        clu = clu[:, sel] * z[:, None]
        sp[0][cols] += clu * gl[:, None]
        sp[1][cols] += clu * gr[:, None]


def _band_slices(job: _Job, edges, width: float = 1.0) -> list:
    """Split the spectrum into ``len(edges) + 1`` bands with raised-cosine (log f) crossovers
    ``width`` octaves wide. Returns (first_bin, last_bin + 1, weights) per band; the weights of
    all bands sum to one at every bin."""
    nb, bh = job.nb, job.binhz
    r = 2.0 ** (0.5 * width)
    los = []
    for e in edges:
        a = min(nb, max(1, int(e / r / bh) + 1))
        b = min(nb, int(e * r / bh) + 1)
        f = np.arange(a, b) * bh
        los.append((a, b, 0.5 + 0.5 * np.cos(np.pi * np.clip(np.log2(f / e) / width + 0.5, 0.0, 1.0))))
    out = []
    for i in range(len(edges) + 1):
        start = 1 if i == 0 else los[i - 1][0]
        stop = nb if i == len(edges) else los[i][1]
        if stop <= start:
            out.append((start, start, np.zeros(0)))
            continue
        w = np.ones(stop - start)
        if i < len(edges):
            a, b, lo = los[i]
            w[a - start:b - start] = lo
        if i > 0:
            a, b, lo = los[i - 1]
            k = min(b, stop) - start
            w[:k] -= lo[:k]
        out.append((start, stop, w))
    return out


def _band_centres(edges, width: float = 1.0) -> list:
    """Frequencies at which the gain of each band is evaluated."""
    if not len(edges):
        return [1000.0]
    c = [edges[0] / 2.0 ** (0.68 * width)]
    c += [math.sqrt(edges[i] * edges[i + 1]) for i in range(len(edges) - 1)]
    c.append(edges[-1] * 2.0 ** (0.68 * width))
    return c


_GAIN_HZ = 40.0                         # band gains may move at up to this rate


def _modulate(job: _Job, acc: np.ndarray, left: np.ndarray, right: np.ndarray, gains, edges, width: float,
              lo_bin: int, hi_bin: int) -> None:
    """``acc += sum over bands of gain_b(t) * band_b`` for complex spectra: an exact zero-phase
    time-varying filter, whose cost hardly depends on the number of bands.

    The bands share their phases (they are slices of one spectrum with raised-cosine weights
    that sum to one), so a set of gain curves is a filter whose response moves in time. A band
    is narrow: shifted down to 0 Hz it is described by a few hundred to a few thousand samples
    over the whole chord. So every band is turned into that slow complex signal (an inverse FFT
    of just its own bins plus a guard of ``_GAIN_HZ`` on both sides), multiplied by its gain
    curve there, and transformed back into its place in the spectrum. The product is exact as
    long as the gain curve has nothing above ``_GAIN_HZ``; the fast parts of the envelope
    (attack, release) are therefore applied to the finished signal, not here.
    """
    nb, nfft, nc = job.nb, job.nfft, job.nc
    guard = int(math.ceil(_GAIN_HZ / job.binhz)) + 2
    span = nfft / _HOP                                             # length of the spectrum's period in control steps
    for (b0, b1, w), g in zip(_band_slices(job, edges, width), gains):
        a, b = max(b0, lo_bin), min(b1, hi_bin)
        if b <= a:
            continue
        ww = w[a - b0:b - b0]
        wb = b - a
        m = fast_len(wb + 2 * guard)
        buf = np.zeros((2, m), dtype=np.complex128)
        buf[0, :wb] = left[a:b] * ww
        buf[1, :wb] = right[a:b] * ww
        z = np.fft.ifft(buf, axis=1)
        # the gain at the m sample times; behind the end of the chord it returns smoothly to its
        # first value, because the spectrum describes a periodic signal
        tm = np.arange(m) * (span / m)
        gm = np.interp(tm, np.arange(nc), g)
        k = tm > nc - 1
        if k.any():
            u = (tm[k] - (nc - 1)) / max(span - (nc - 1), 1e-9)
            gm[k] = g[-1] + (g[0] - g[-1]) * (0.5 - 0.5 * np.cos(np.pi * u))
        z *= gm
        y = np.fft.fft(z, axis=1)
        hi = min(m - guard, nb - a)                                # bins a .. a + hi - 1
        acc[:, a:a + hi] += y[:, :hi]
        lo = min(guard, a - 1)                                     # bins a - lo .. a - 1: what spread downwards
        if lo > 0:
            acc[:, a - lo:a] += y[:, m - lo:]


def _emit_spec(job: _Job, out: np.ndarray, left: np.ndarray, right: np.ndarray, env: np.ndarray, gains=None,
               edges=(), width: float = 1.0) -> None:
    """Turn the complex spectra ``left`` / ``right`` into sound and add it to ``out`` (2, n).

    ``env``: control-rate amplitude envelope, applied to the finished signal. ``gains``: one
    control-rate gain curve per band (``len(edges) + 1`` bands with crossovers ``width`` octaves
    wide) that moves slowly (see ``_modulate``), or None.
    """
    n, nb, nfft = job.n, job.nb, job.nfft
    nz = np.flatnonzero(left)
    nr = np.flatnonzero(right)
    if len(nz) == 0 and len(nr) == 0:
        return
    if gains is None:
        x = np.fft.irfft(np.stack([left, right]), nfft, axis=1)
    else:
        lo_bin = int(min(nz[0] if len(nz) else nb, nr[0] if len(nr) else nb))
        hi_bin = int(max(nz[-1] if len(nz) else 0, nr[-1] if len(nr) else 0)) + 1
        if job._work is None:
            job._work = np.zeros((2, nb), dtype=np.complex128)
        work = job._work
        _modulate(job, work, left, right, gains, edges, width, lo_bin, hi_bin)
        x = np.fft.irfft(work, nfft, axis=1)
        work[:] = 0.0
    ga = _up(env, n)
    out[0] += x[0, :n] * ga
    out[1] += x[1, :n] * ga


def _emit(job: _Job, out: np.ndarray, P: np.ndarray, env: np.ndarray, gains=None, edges=(), width: float = 1.0,
          rho: float | None = None, tag="main", ph=None):
    """Synthesise a power profile (random phases, the job's stereo coherence) and add it to
    ``out`` (2, n), see ``_emit_spec``. Returns the phasors used."""
    left, right, ph = _spectra(job, P, job.rho if rho is None else rho, tag, ph)
    _emit_spec(job, out, left, right, env, gains, edges, width)
    return ph


_DRIFT_F0 = 125.0                       # anchors of the band drift: one per octave from here


def _motion(job: _Job, fc: float, order: int, tag="main", att: float | None = None, bloom: tuple = (0.6, 1.2),
            depth: float = 0.4, close: float = 0.8, drift_db: float = 1.3, swell_db: float = 0.5,
            delay: float = 0.0, lo: float = 4.0, hi: float = 2.5, per_oct: int = 6) -> tuple:
    """The slow life of a patch -> (env, gains, edges, width) for ``_emit``.

    ``env``: attack and release with a common swell of ``swell_db``. ``gains``: the trajectory
    of the cutoff (onset bloom, random wander, closing during the release) seen through an
    ``order``-pole low-pass at ``fc``, relative to that filter at rest, on bands of ``1 /
    per_oct`` octave between ``fc / lo`` and ``fc * hi`` (a 36 dB/oct corner is followed within
    1 dB), plus a drift of the spectral balance that is independent from octave to octave.
    """
    rng = job.rng(tag, "motion")
    tc, nc, dt = job.tc, job.nc, job.dt
    mot = 2.0 * job.mac["motion"]                                   # 1 at the default
    t = np.maximum(tc - delay, 0.0)
    u = -bloom[0] * np.exp(-t / bloom[1])                           # opens after the onset
    u += depth * mot * _wander(rng, nc, dt, float(rng.uniform(8.0, 16.0)))
    u -= close * np.clip((tc - job.dur) / job.rel, 0.0, 1.0)        # closes during the release
    env = job.attack(att, delay) * job.release()
    env = env * 10.0 ** ((swell_db * math.sqrt(mot) / 20.0) * _wander(rng, nc, dt, float(rng.uniform(5.0, 9.0))))
    f_lo = max(200.0, fc / lo)
    f_hi = max(2.0 * f_lo, min(fc * hi, 16000.0))
    nbd = max(1, int(math.ceil(per_oct * math.log2(f_hi / f_lo))))
    edges = [f_lo * 2.0 ** (j / per_oct) for j in range(nbd + 1)]
    width = 1.0 / per_oct
    drift = [(drift_db * math.sqrt(mot)) * _wander(rng, nc, dt, float(rng.uniform(1.2, 4.0))) for _ in range(9)]
    scale = 2.0 ** u
    gains = []
    for c in _band_centres(edges, width):
        d = _lp_db(c / (fc * scale), order) - float(_lp_db(c / fc, order))
        d = np.clip(d, -40.0, 24.0)
        x = min(7.999, max(0.0, math.log2(c / _DRIFT_F0)))
        j = int(x)
        x -= j
        d += ((1.0 - x) * drift[j] + x * drift[j + 1]) / math.hypot(1.0 - x, x)
        gains.append(10.0 ** (d / 20.0))
    return env, gains, edges, width


def _bpow(freqs: np.ndarray, pw: np.ndarray, cut: tuple | None = None) -> float:
    """Weighted power of a set of partials; with ``cut`` = (fc, order) after the patch's low cut,
    but counting at most 3 dB of loss (so that only notes well below the cut fade away)."""
    b = pw * _note_weight(freqs)
    w = float(np.sum(b))
    if cut is not None:
        w = max(float(np.sum(b * _hp2(freqs, cut[0], cut[1]))), 0.5 * w)
    return max(w, 1e-30)


def _norm(freqs: np.ndarray, pw: np.ndarray, level_db: float, cut: tuple | None = None) -> np.ndarray:
    """Scale partial powers so that the note's weighted power (after the low cut) is ``level_db``."""
    return pw * (10.0 ** (level_db / 10.0) / _bpow(freqs, pw, cut))


def _harm(f0: float, top: float) -> np.ndarray:
    return np.arange(1, max(1, int(min(0.45 * SR, top) / f0)) + 1, dtype=np.float64)


def _geo_mean(v) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(v, dtype=np.float64)))))


def _noise_profile(job: _Job, fn, f_lo: float, f_hi: float, power: float) -> np.ndarray:
    """Power profile of stationary noise with amplitude density ``fn(f)`` between f_lo and f_hi."""
    P = np.zeros(job.nb)
    a, b = job.bins(f_lo, f_hi)
    if b > a:
        d = np.square(fn(np.arange(a, b) * job.binhz))
        P[a:b] = d * (power / max(float(d.sum()), 1e-30))
    return P


def _chorus(x: np.ndarray, voices: list, dry: float, mix: float) -> np.ndarray:
    """``fx.Chorus`` with custom voices, compensated to unit power gain for decorrelated taps."""
    per = {}
    for v in voices:
        per[v.get("pan", 0.0)] = per.get(v.get("pan", 0.0), 0.0) + (mix * v.get("gain", 1.0)) ** 2
    wet = sum(per.values()) * 0.5
    y = fx.Chorus(None, voices=voices, mix=mix, dry=dry, shape=voices[0].get("shape", "tri")).process(x)
    return y * (1.0 / math.sqrt(dry * dry + wet))


def _mono_low(x: np.ndarray, fc: float = _SIDE_FC, ac: float = 0.0) -> np.ndarray:
    """Remove the side signal below ``fc`` (zero-phase, raised-cosine crossover from fc / sqrt 2 to
    fc * sqrt 2, i.e. mono below 87 Hz and untouched above 175 Hz). Same crossover as
    ``fx.mono_below``, but zero-padded so that nothing wraps around the ends, and only the side
    signal is transformed.

    With ``ac`` > 0 the sum signal passes an output coupling stage as well (the same crossover at
    ``ac`` Hz): a saturator turns a detuned chord into difference tones down to 0 Hz (f1 + f2 - f3
    of three partials that nearly add up), which no AC-coupled machine lets through.
    """
    n = x.shape[1]
    pad = 4096
    m = fast_len(n + 2 * pad)
    f = np.arange(m // 2 + 1) * (SR / m)

    def cut(v, corner):
        buf = np.zeros(m)
        buf[pad:pad + n] = v
        sp = np.fft.rfft(buf)
        a = int(corner / math.sqrt(2.0) * m / SR)
        b = min(len(sp), int(corner * math.sqrt(2.0) * m / SR) + 2)
        sp[:a] = 0.0
        sp[a:b] *= 0.5 - 0.5 * np.cos(np.pi * np.clip(np.log2(np.maximum(f[a:b], 1e-9) / corner) + 0.5, 0.0, 1.0))
        return np.fft.irfft(sp, m)[pad:pad + n]

    side = cut(0.5 * (x[0] - x[1]), fc)
    mid = 0.5 * (x[0] + x[1])
    if ac > 0.0:
        mid = cut(mid, ac)
    return np.stack([mid + side, mid - side])


def _juno_voices(job: _Job, rate: float = 0.513) -> list:
    """Juno-60 chorus (mode I by default): one BBD per side, LFO inverted on the right; free-running,
    so every chord meets the LFO somewhere else."""
    p = float(job.rng("chorus").uniform(0.0, 1.0))
    return [dict(rate=rate, depth_ms=1.845, base_ms=3.505, phase=p, pan=-1.0, src="l", shape="tri"),
            dict(rate=rate, depth_ms=1.845, base_ms=3.505, phase=p + 0.5, pan=1.0, src="r", shape="tri")]


def _juno(job: _Job, x: np.ndarray, amount: float = 1.0) -> np.ndarray:
    return _chorus(x, _juno_voices(job), 1.0, 0.83 * amount)


def _comb(job: _Job, f: np.ndarray, voices: list, dry: float, mix: float, pan: float = 0.9) -> np.ndarray:
    """What a chorus does to the level of a steady partial in the long run: the mean power, over
    the LFO cycle, of a partial at ``f`` Hz from oscillators at +-``pan`` behind ``_chorus``,
    ``_mono_low`` and the ``width`` macro, relative to the patch as a whole (1: it comes through
    like the average of the patch). The modulation sweeps partials above about 1 kHz through
    several notches of the comb and the result is 1, but the 7 and 11 ms lines of the Dimension
    chorus cancel around 220 Hz (0.3) and add around 260 Hz (1.4), and a narrow ``width``
    favours whatever sits in the mono band. A patch that is mostly fundamental has to be voiced
    with it. Hard-panned voices only."""
    f = np.asarray(f, dtype=np.float64)
    t = (np.arange(128) + 0.5) / (128.0 * min(v["rate"] for v in voices))
    w = (2.0e-3 * math.pi) * f[:, None]
    tri = voices[0].get("shape", "tri") == "tri"
    a = min(1.0, 2.0 * job.mac["width"])
    keep = 0.5 - 0.5 * np.cos(np.pi * np.clip(np.log2(np.maximum(f, 1.0) / _SIDE_FC) + 0.5, 0.0, 1.0))  # _mono_low
    keep = np.square(a * keep)                                    # what is left of the side signal (power)
    tot = 0.0
    for place in (-pan, pan):
        gl, gr = job.pan(f, place)
        h = [dry * gl[:, None] + 0j, dry * gr[:, None] + 0j]
        for v in voices:
            ph = v["rate"] * t + v.get("phase", 0.0)
            lfo = 4.0 * np.abs((ph % 1.0) - 0.5) - 1.0 if tri else np.sin(2.0 * np.pi * ph)
            g = (mix * v.get("gain", 1.0)) * {"l": gl, "r": gr}.get(v.get("src", "m"), 0.5 * (gl + gr))
            d = v["base_ms"] + v["depth_ms"] * lfo
            if v.get("rate2"):
                d = d + v.get("depth2_ms", 0.0) * np.sin(2.0 * np.pi * (v["rate2"] * t + v.get("phase", 0.0)))
            c = 0 if v.get("pan", 0.0) < 0.0 else 1
            h[c] = h[c] + g[:, None] * np.exp(-1j * w * d)
        mid, side = 0.5 * (h[0] + h[1]), 0.5 * (h[0] - h[1])
        tot = tot + np.mean(np.square(np.abs(mid)) + keep[:, None] * np.square(np.abs(side)), axis=1)
    rho = _CORR[job.name]                                         # the same reference as _chorus and chord() use
    wet = 0.5 * sum((mix * v.get("gain", 1.0)) ** 2 for v in voices)
    return tot / ((dry * dry + wet) * (0.5 * (1.0 + rho) + 0.5 * a * a * (1.0 - rho)))


def _behind(job: _Job, fm: np.ndarray, voices: list, dry: float, mix: float, pan: float | None = None) -> np.ndarray:
    """``_comb`` for the partials ``fm`` of one note, limited to -6 .. +4 dB and left at 1 above
    1.5 kHz. A note is scaled so that its weighted power is right *behind* the chorus: ``pw =
    _norm(fm, pw * c, level, cut) / c``. ``pan`` None: a cloud with the job's coherence (two
    sources at +-pan are L/R-correlated by cos(pi/2 pan))."""
    if pan is None:
        pan = (2.0 / math.pi) * math.acos(min(1.0, max(-1.0, job.rho)))
    c = np.ones(len(fm))
    low = fm < 1500.0
    if low.any():
        c[low] = np.clip(_comb(job, fm[low], voices, dry, mix, pan), 0.25, 2.5)
    return c


def _converter(x: np.ndarray, rate: float, bits: float, fc_in: float, fc_out: float, order_in: int = 6,
               order_out: int = 3) -> np.ndarray:
    """The converter pair of an old sampler, computed without fold-back: anti-alias low-pass
    (Butterworth ``order_in`` at ``fc_in``) -> sampling at about ``rate`` Hz -> rounding to
    ``bits`` (full scale +-1, no dither) -> zero-order hold -> reconstruction low-pass
    (``order_out`` at ``fc_out``).

    The hold is applied in the frequency domain: the spectrum of the stored samples repeats
    every ``rate`` Hz and the hold weighs it with sinc(f / rate). So the output has the droop of
    the real hold (-3.9 dB at rate / 2) and the first image above rate / 2 at its true level,
    while the images that lie above 24 kHz are simply absent instead of folding back into the
    audio band (which is what holding on the 48 kHz grid does). Zero phase, same length.
    """
    n = x.shape[-1]
    big = fast_len(n + 2048)
    m = 2 * max(8, int(round(0.5 * big * rate / SR)))             # stored samples (even)
    h = m // 2
    f = np.arange(big // 2 + 1) * (SR / big)
    v = np.fft.rfft(x, big, axis=-1)[..., :h + 1] * np.sqrt(_lp2(f[:h + 1], fc_in, order_in))
    v[..., h] = 0.0
    v = np.fft.irfft(v, m, axis=-1) * (m / big)
    q = 2.0 ** (bits - 1.0)
    v = np.fft.rfft(np.round(v * q) / q, axis=-1)
    k = np.arange(big // 2 + 1)
    kk = k % m
    mir = kk > h
    y = v[..., np.where(mir, m - kk, kk)]
    y[..., mir] = np.conj(y[..., mir])
    y *= np.sinc(k / m) * (big / m) * np.sqrt(_lp2(f, fc_out, order_out))
    return np.fft.irfft(y, big, axis=-1)[..., :n]


def _sides(rng: np.random.Generator, cents_fn, weight_fn, pan_lo: float = 0.8):
    """Two oscillator stacks, one for each side of the stereo field: yields (cents, weights, pans)
    twice. Each stack is centred on the note (weighted mean offset zero) and holds half of the
    note's power; the oscillators sit at ``pan_lo`` .. 1 of their side."""
    for side in (-1.0, 1.0):
        c = np.asarray(cents_fn(), dtype=np.float64)
        w = np.asarray(weight_fn(), dtype=np.float64)
        w = w / (2.0 * float(w.sum()))
        c = c - 2.0 * float((w * c).sum())
        yield c, w, side * rng.uniform(pan_lo, 1.0, len(c))


# ----------------------------------------------------------------------------- patches

def _r_warm(job: _Job) -> np.ndarray:
    mac = job.mac
    out = np.zeros((2, job.n))
    sp = np.zeros((2, job.nb), dtype=np.complex128)
    spread = 8.0 + 32.0 * mac["detune"]
    chorus = _juno_voices(job)
    fcs = []
    for i, f0 in enumerate(job.f0):
        rng = job.rng("note", i)
        fc = 1100.0 * (f0 / 261.63) ** 0.4 * 2.0 ** (job.bright + float(rng.uniform(-0.06, 0.06)))   # voice tolerance
        fcs.append(fc)
        mult = np.arange(1, 2 * len(_harm(f0, 5.5 * fc)) + 1)      # multiples of f0 / 2: the sawtooth on the even
        fm = mult * (0.5 * f0)                                     # ones, its sub-octave square on the odd ones
        pw = np.where(mult % 2 == 0, 4.0, 0.126) / np.square(mult.astype(np.float64))       # (sub at -9 dB)
        pw *= _lp2(fm, fc, 5) * np.square(1.0 + 0.35 * np.exp(-0.5 * np.square((np.log2(fm / fc) + 0.2) / 0.22)))
        cmb = _behind(job, fm, chorus, 1.0, 0.83, 0.9)             # voiced behind the chorus
        pw = _norm(fm, pw * cmb, job.note_db[i], (120.0, 4)) / cmb * _hp2(fm, 120.0, 4)
        # six oscillators on each side, every one with its sub-oscillator locked to it; they drift a little
        for c, w, pans in _sides(rng, lambda: rng.uniform(-spread, spread, 6), lambda: rng.uniform(0.6, 1.4, 6)):
            _osc_bank(job, sp, 0.5 * f0, mult, pw, c, w, pans, rng, set(), drift=1.2)
    fce = _geo_mean(fcs)
    _emit_spec(job, out, sp[0], sp[1], *_motion(job, fce, 5, bloom=(0.7, 1.2), depth=0.4, close=0.9))
    out *= job.gain
    out = _juno(job, out)
    # the hiss of the two bucket-brigade lines (no compander in a Juno): 46 dB below the chord
    hiss = np.zeros((2, job.n))
    tot = sum(10.0 ** (d / 10.0) for d in job.note_db)
    Ph = _noise_profile(job.cl, lambda f: np.sqrt(_hp2(f, 1500.0, 1) * _lp2(f, 8500.0, 2)), 300.0, 16000.0,
                        tot * 10.0 ** (-4.6))
    gh = job.attack() * job.release()
    gh = gh * 10.0 ** ((1.5 / 20.0) * _wander(job.rng("hiss"), job.nc, job.dt, 3.0))
    _emit(job.cl, hiss, Ph, gh, rho=0.0, tag="hiss")
    out += hiss * job.gain
    if mac["drive"] > 0.02:                                       # with make-up for what the curve takes away
        out = fx.saturate(out, 14.0 * mac["drive"], "tanh", os=1) * db2lin(1.9 * mac["drive"] ** 1.5)
        return _mono_low(out, ac=20.0)
    return _mono_low(out)


def _r_strings(job: _Job) -> np.ndarray:
    mac = job.mac
    out = np.zeros((2, job.n))
    P = np.zeros(job.nb)
    Pn = np.zeros(job.nb)
    sig = 5.0 + 10.0 * mac["detune"]
    fcs = []
    body = ((290.0, 2.0, 0.45), (540.0, 2.5, 0.40), (1100.0, 1.0, 0.40), (1650.0, -3.0, 0.35), (2500.0, 3.5, 0.40))
    # the ensemble: three delay lines 120 degrees apart; left and right feed one each and share the third
    p = float(job.rng("chorus").uniform(0.0, 1.0))
    common = dict(rate=0.6, depth_ms=1.0, base_ms=5.0, rate2=6.0, depth2_ms=0.16, shape="sin")
    voices = [dict(common, phase=p, pan=-1.0, src="l"), dict(common, phase=p + 1.0 / 3.0, pan=1.0, src="r"),
              dict(common, phase=p + 2.0 / 3.0, pan=1.0, src="l", gain=0.7),
              dict(common, phase=p + 2.0 / 3.0, pan=-1.0, src="r", gain=0.7)]
    for i, f0 in enumerate(job.f0):
        fc = 2800.0 * (f0 / 261.63) ** 0.15 * 2.0 ** job.bright
        fcs.append(fc)
        k = _harm(f0, 3.6 * fc)
        pw = k ** -1.7                                                                # 8' rank, -5.1 dB/oct
        ev = (k % 2 == 0)
        pw[ev] += 0.16 * (k[ev] / 2.0) ** -1.7                                         # 4' rank at -8 dB
        fm = k * f0
        pw *= _lp2(fm, fc, 6) * 10.0 ** (_bumps_db(fm, body) / 10.0)
        cmb = _behind(job, fm, voices, 0.35, 0.62)                 # voiced behind the ensemble
        pw = _norm(fm, pw * cmb, job.note_db[i], (150.0, 4)) / cmb
        _deposit(P, job.binhz, fm, pw, _lineshape([(0.0, sig, 1.0)], job.shape_floor(f0)))
        if mac["air"] > 0.01:                                      # bow noise: 60-cent bands, 1 .. 11 kHz
            kn = _harm(f0, 11000.0)
            kn = kn[kn * f0 > 1000.0]
            if len(kn):
                fn = kn * f0
                pn = kn ** -1.7 * _lp2(fn, 4200.0, 3) * 10.0 ** (_bumps_db(fn, body) / 10.0)
                pn *= float(np.sum(pw)) * 10.0 ** (-1.8) * (mac["air"] / 0.3) ** 2 / float(np.sum(pn))
                _deposit(Pn, job.binhz, fn, pn, _lineshape([(0.0, 60.0, 1.0)], job.shape_floor(f0)))
    job.lowcut(P, 150.0)
    fce = _geo_mean(fcs)
    _emit(job, out, P, *_motion(job, fce, 6, bloom=(0.6, 0.9), depth=0.35, close=0.8, drift_db=1.8))
    if Pn.any():                                                  # the bows speak before the tone has built up
        gn = job.attack(0.2) * job.release() * 10.0 ** ((1.5 / 20.0) * _wander(job.rng("bow"), job.nc, job.dt, 2.0))
        _emit(job, out, Pn, gn, tag="bow")
    out *= job.gain
    out = _chorus(out, voices, 0.35, 0.62)
    return _mono_low(out)


# vowel axis of the choir: 0 = "ooh", 1 = "oh", 2 = "aah": (vowel, source tilt in 6 dB/oct, level dB)
_VOWELS = (("u", 1.5, -2.0), ("o", 1.2, -1.0), ("a", 1.0, 0.0))


def _vowel(f: np.ndarray, voice: str, vowel: str, tilt: float, f_ref: float, trim_db: float) -> np.ndarray:
    """Magnitude response that turns a sawtooth (harmonics 1/n) into a sung vowel.

    Cascade of F1 and F2 (two-pole resonators, unity at DC) for a full-bodied fundamental, plus F3-F5
    in parallel at their tabulated levels, high-passed at 1.5 kHz; bandwidths widened by an 8 %
    scatter of formant frequencies between singers (research sheet 09, C.4).
    """
    rows = gen.formant_table(vowel, voice)
    f = np.maximum(np.asarray(f, dtype=np.float64), 1.0)

    def bw(fk, bk):
        return math.hypot(bk, 0.08 * fk)

    def res(fk, bk):
        return (fk * fk) / np.sqrt(np.square(fk * fk - f * f) + np.square(bk * f))

    (f1, b1, _), (f2, b2, _) = rows[0], rows[1]
    b1, b2 = bw(f1, b1), bw(f2, b2)
    h = res(f1, b1) * res(f2, b2) * (f / f_ref) ** (1.0 - tilt)
    peak = (f1 / b1) * (f2 * f2) / math.sqrt((f2 * f2 - f1 * f1) ** 2 + (b2 * f1) ** 2)
    par = np.zeros_like(f)
    for fk, bk, gk in rows[2:]:
        par += 10.0 ** ((gk - trim_db) / 20.0) / np.sqrt(1.0 + np.square((f - fk) / (0.5 * bw(fk, bk))))
    x = np.square(f / 1500.0)
    h += (f / f1) * (f_ref / f1) ** (tilt - 1.0) * peak * par * (x / np.sqrt(1.0 + x * x))
    return h / np.sqrt(1.0 + (f / 5000.0) ** 4)


def _r_choir(job: _Job) -> np.ndarray:
    mac = job.mac
    n, nb, nfft = job.n, job.nb, job.nfft
    tc, nc, dt = job.tc, job.nc, job.dt
    mot = 2.0 * mac["motion"]
    out = np.zeros((2, n))
    soft = 0.35 * (0.8 - job.vel)                                 # softer singing: steeper source
    # vowel trajectory on the ooh-oh-aah axis: opens at the onset, then drifts
    rngv = job.rng("vowel")
    v0 = 1.35 + 1.8 * (mac["tone"] - 0.5) + 0.5 * (job.vel - 0.8)
    v = v0 - 0.45 * np.exp(-tc / 0.22) + 0.3 * mot * _wander(rngv, nc, dt, float(rngv.uniform(6.0, 12.0)))
    v = np.clip(v - 0.25 * np.clip((tc - job.dur) / job.rel, 0.0, 1.0), 0.0, 2.0)
    wv = [np.clip(1.0 - np.abs(v - j), 0.0, 1.0) for j in range(3)]
    use = [j for j in range(3) if float(wv[j].max()) > 1e-3]
    groups = (("tenor", 185.0, 24.0), ("alto", 330.0, 14.0))       # voice table, reference f0, F3-F5 trim (dB)
    cut = (115.0, 4)
    vgrid = np.linspace(0.0, 2.0, 9)
    wgrid = [np.clip(1.0 - np.abs(vgrid - j), 0.0, 1.0) for j in range(3)]
    lev = 10.0 ** (np.interp(vgrid, (0.0, 1.0, 2.0), [vw[2] for vw in _VOWELS]) / 10.0)

    def male(m):                                                  # share of men singing this note
        x = min(1.0, max(0.0, (66.0 - m) / 12.0))
        return x * x * (3.0 - 2.0 * x)

    # ---- diffuse section: one cloud per vowel, same phases (the vowel morph is a filter morph).
    # Every note keeps its loudness whatever the vowel does to its harmonics.
    Pv = [np.zeros(nb) for _ in range(3)]
    sig = 12.0 + 12.0 * mac["detune"]
    comp = []                                                     # per note and group: gain over the vowel axis
    for i, f0 in enumerate(job.f0):
        k = _harm(f0, 9000.0)
        fm = k * f0
        pm = male(job.mids[i])
        tgt = 10.0 ** (job.note_db[i] / 10.0)
        resp = [[_vowel(fm, voice, vw, tilt + soft, fref, trim) / k for vw, tilt, _ in _VOWELS]
                for voice, fref, trim in groups]
        shp = _lineshape([(0.0, sig, 1.0)], job.shape_floor(f0))
        for j in use:
            p = pm * np.square(resp[0][j]) + (1.0 - pm) * np.square(resp[1][j])
            p *= 0.6 * tgt * 10.0 ** (_VOWELS[j][2] / 10.0) / _bpow(fm, p, cut)
            _deposit(Pv[j], job.binhz, fm, p, shp)
        cur = []
        for g in range(2):
            pg = [_bpow(fm, np.square(sum(wgrid[j][q] * resp[g][j] for j in range(3))), cut) for q in range(len(vgrid))]
            cur.append(np.sqrt(tgt * lev / np.array(pg)))
        comp.append(cur)
    env = job.attack() * job.release()
    env = env * 10.0 ** ((0.5 * math.sqrt(mot) / 20.0) * _wander(rngv, nc, dt, float(rngv.uniform(5.0, 9.0))))
    ph = None
    spec_v = {}
    for j in use:
        job.lowcut(Pv[j], *cut)
        left, right, ph = _spectra(job, Pv[j], job.rho * 0.3, "bed", ph)
        spec_v[j] = [left, right]

    # ---- individual singers at half rate; their spectra join the section's before the inverse FFT
    n2 = nfft // 2
    m2 = (n + 1) // 2
    nb2 = n2 // 2 + 1
    per_note = 3 if len(job.f0) <= 6 else 2
    grp = np.zeros((2, 2, n2))                                    # (men / women, left / right, time)
    f2 = np.arange(nb2) * job.binhz
    rs = job.rng("singers")
    for i, f0 in enumerate(job.f0):
        pm = male(job.mids[i])
        tab = _saw_table(int(10500.0 / (f0 * 1.06)))
        # every singer misses the note by a few cents, but together they sing it in tune
        lv = rs.uniform(0.85, 1.15, per_note)
        off = rs.normal(0.0, 4.0 + 8.0 * mac["detune"], per_note)
        off = (off - float((lv * lv * off).sum() / (lv * lv).sum())) * math.sqrt(per_note / (per_note - 1.0))
        for s in range(per_note):
            g = 0 if rs.random() < pm else 1
            onset = float(rs.uniform(0.0, 0.05))
            t = np.maximum(tc - onset, 0.0)
            cents = float(off[s]) + 5.0 * _wander(rs, nc, dt, float(rs.uniform(1.0, 2.5)))
            cents = cents - float(rs.uniform(15.0, 45.0)) * np.exp(-t / float(rs.uniform(0.07, 0.13)))
            rate = float(rs.uniform(5.0, 6.3)) * (1.0 + 0.04 * _wander(rs, nc, dt, 3.0))
            depth = float(rs.uniform(10.0, 24.0)) * mot
            depth = depth * np.clip((t - float(rs.uniform(0.25, 0.9))) / float(rs.uniform(0.4, 0.8)), 0.0, 1.0)
            depth = depth * (1.0 + 0.25 * _wander(rs, nc, dt, float(rs.uniform(2.0, 4.0))))
            cents = cents + depth * np.sin(2.0 * np.pi * np.cumsum(rate) * dt + float(rs.uniform(0.0, 6.2832)))
            inc = _up((f0 / (0.5 * SR)) * 2.0 ** (cents / 1200.0), m2, _RAMP2)
            phs = np.cumsum(inc)
            phs += float(rs.random())
            phs -= np.floor(phs)
            phs *= 4096.0
            idx = phs.astype(np.int64)
            y = tab[idx]
            y += (tab[idx + 1] - y) * (phs - idx)
            a = np.clip((tc - onset) / 0.04, 0.0, 1.0) * (1.0 + 0.12 * _wander(rs, nc, dt, float(rs.uniform(1.5, 4.0))))
            amp = math.sqrt(0.4 * 2.0 / per_note) * float(lv[s])
            y *= _up(a * amp * np.interp(v, vgrid, comp[i][g]), m2, _RAMP2)
            pan = (-0.9, 0.9, 0.7)[s % 3] * float(rs.uniform(0.85, 1.1)) * (1.0 if (i + job.seed) % 2 == 0 else -1.0)
            pan = max(-1.0, min(1.0, pan))
            ang = (pan + 1.0) * (math.pi * 0.25)
            grp[g, 0, :m2] += y * (math.cos(ang) * math.sqrt(2.0))
            grp[g, 1, :m2] += y * (math.sin(ang) * math.sqrt(2.0))
    for g, (voice, fref, trim) in enumerate(groups):
        if not grp[g].any():
            continue
        sp = np.fft.rfft(grp[g], axis=1) * 2.0                    # x 2: read back at twice the length
        sp[:, -1] = 0.0
        hpf = np.sqrt(_hp2(np.maximum(f2, 1e-3), *cut))
        for j in use:
            h = _vowel(f2, voice, _VOWELS[j][0], _VOWELS[j][1] + soft, fref, trim) * hpf
            spec_v[j][0][:nb2] += sp[0] * h
            spec_v[j][1][:nb2] += sp[1] * h
    # two bands per vowel: the body, and the upper formants (above 1.6 kHz), which follow the singers'
    # effort: they arrive a little after the onset, breathe by +-3 dB and leave first
    eff = 3.0 * math.sqrt(mot) * _wander(rngv, nc, dt, float(rngv.uniform(3.0, 7.0)))
    eff = eff - 5.0 * np.exp(-tc / 0.35) - 6.0 * np.clip((tc - job.dur) / job.rel, 0.0, 1.0)
    bands = _band_slices(job, (1600.0,))
    if job._work is None:
        job._work = np.zeros((2, nb), dtype=np.complex128)
    work = job._work
    for j in use:
        for bi, (b0, b1, w) in enumerate(bands):
            work[0, b0:b1] = spec_v[j][0][b0:b1] * w
            work[1, b0:b1] = spec_v[j][1][b0:b1] * w
            x = np.fft.irfft(work, nfft, axis=1)
            work[:, b0:b1] = 0.0
            g = env * wv[j]
            g = _up(g * 10.0 ** (eff / 20.0) if bi else g, n)
            out[0] += x[0, :n] * g
            out[1] += x[1, :n] * g

    # ---- breath: aspiration noise through the upper formants, leading the voices by a few ms
    if mac["air"] > 0.01:
        tot = sum(10.0 ** (d / 10.0) for d in job.note_db)

        def breath(f):
            x = np.square(f / 900.0)
            h = 0.4 / (1.0 + np.square((f - 800.0) / 500.0)) + 0.5 / (1.0 + np.square((f - 1300.0) / 600.0))
            h += 1.0 / (1.0 + np.square((f - 2900.0) / 700.0)) + 0.8 / (1.0 + np.square((f - 4200.0) / 1100.0))
            return h * (x / np.sqrt(1.0 + x * x)) / np.sqrt(1.0 + (f / 5500.0) ** 4)

        lvl = tot * 10.0 ** ((-36.0 + 20.0 * mac["air"] - 6.0 * (job.vel - 0.8)) / 10.0)
        Pb = _noise_profile(job, breath, 400.0, 12000.0, lvl)
        gb = job.attack(0.05) * job.release() * (1.0 + 2.5 * np.exp(-tc / 0.14))
        gb = gb * 10.0 ** ((2.0 / 20.0) * _wander(rngv, nc, dt, 2.5))
        _emit(job, out, Pb, gb, rho=min(job.rho, 0.05), tag="breath")
    out *= job.gain
    return _mono_low(out)


_BELL = 1.15                             # bell amplitude relative to one pad note (halo)
_SWEEP_COMP = 0.67                       # share (in dB) of the sweep's level change that is taken out again

_GLASS = {1: 0.0, 2: -16.0, 3: -10.0, 5: -14.0, 7: -12.0, 9: -17.0, 11: -20.0, 14: -22.0, 16: -24.0, 21: -28.0}


def _r_glass(job: _Job) -> np.ndarray:
    mac = job.mac
    n, tc = job.n, job.tc
    air = mac["air"] / 0.5
    out = np.zeros((2, n))
    sp = np.zeros((2, job.nb), dtype=np.complex128)
    cl = job.cl
    Pb = np.zeros(cl.nb)
    det = 3.5 + 9.0 * mac["detune"]
    fc = 5000.0 * 2.0 ** job.bright
    tink_f, tink_a, tink_t = [], [], []
    # Dimension-style chorus (two slow line pairs, 0.25 and 0.5 Hz); free-running: every chord meets the LFOs elsewhere
    p, q = (float(v) for v in job.rng("chorus").uniform(0.0, 1.0, 2))
    voices = [dict(rate=0.25, depth_ms=0.9, base_ms=7.0, phase=p, pan=-1.0, src="l", shape="tri"),
              dict(rate=0.25, depth_ms=0.9, base_ms=7.0, phase=p + 0.5, pan=1.0, src="r", shape="tri"),
              dict(rate=0.5, depth_ms=0.5, base_ms=11.0, phase=q + 0.25, pan=1.0, src="l", gain=0.5),
              dict(rate=0.5, depth_ms=0.5, base_ms=11.0, phase=q + 0.75, pan=-1.0, src="r", gain=0.5)]
    for i, f0 in enumerate(job.f0):
        rng = job.rng("note", i)
        k = _harm(f0, 3.0 * fc)
        amp = 0.03 / k
        for h, d in _GLASS.items():
            if h <= len(k):
                amp[h - 1] = 10.0 ** (d / 20.0)
        amp[1:] *= 10.0 ** (8.0 * job.bright / 20.0)               # tone and velocity lift the upper partials
        fm = k * f0
        pw = np.square(amp) * _lp2(fm, fc, 2) * _lp2(fm, 9000.0, 2)
        # the note is voiced behind the chorus: this wave is mostly fundamental, and the comb of the
        # delay lines would leave the notes around 220 Hz 3-4 dB below those around 150 and 260 Hz
        cmb = _behind(job, fm, voices, 1.0, 0.45, 0.9)
        pw = _norm(fm, pw * cmb, job.note_db[i], (170.0, 3)) / cmb * _hp2(fm, 170.0, 3)
        # four partials of the same wave on each side: an outer and an inner detuned pair
        taken = set()
        for c, w, pans in _sides(rng, lambda: det * rng.uniform((-1.2, -0.55, 0.15, 0.8), (-0.8, -0.15, 0.55, 1.2)),
                                 lambda: rng.uniform((0.7, 0.4, 0.4, 0.7), (1.0, 0.8, 0.8, 1.0))):
            _osc_bank(job, sp, f0, k.astype(np.int64), pw, c, w, pans, rng, taken)
        if air > 0.02:                                             # pitched breath: 55-cent bands on h1..h8
            kb = k[:8]
            pb = _norm(kb * f0, kb ** -1.0 * _hp2(kb * f0, 500.0, 1), job.note_db[i] - 21.0) * air * air
            _deposit(Pb, cl.binhz, kb * f0, pb, _lineshape([(0.0, 55.0, 1.0)], cl.shape_floor(f0)))
        a0 = 10.0 ** (job.note_db[i] / 20.0)
        for ratio, lv, t60 in ((4.0, 0.8, 0.7), (9.28, 0.36, 0.4)):   # glass tink: two modes, two octaves up
            ft = f0 * ratio * 2.0 ** (float(rng.uniform(-4.0, 4.0)) / 1200.0)
            if ft < 9000.0:
                tink_f.append(ft)
                tink_a.append(a0 * lv * (1.0 / (1.0 + (ft / 3500.0) ** 2)) * float(rng.uniform(0.8, 1.2)))
                tink_t.append(t60 * (1000.0 / max(ft, 500.0)) ** 0.3)
    env, g, edges, wd = _motion(job, 0.6 * fc, 2, bloom=(0.4, 0.6), depth=0.5, close=1.0, drift_db=1.5,
                                lo=8.0, hi=3.0, per_oct=3)
    _emit_spec(job, out, sp[0], sp[1], env, g, edges, wd)
    rel = job.release()
    if Pb.any():
        _emit(cl, out, Pb, job.attack(0.05) * rel * (1.0 + 1.5 * np.exp(-tc / 0.25)), tag="breath")
    if air > 0.02:                                                 # stationary air: -7 dB/oct from 2.5 kHz to 12 kHz
        tot = sum(10.0 ** (d / 10.0) for d in job.note_db)
        Pa = _noise_profile(cl, lambda f: (f / 2500.0) ** -1.16 * np.sqrt(_hp2(f, 2500.0, 2) * _lp2(f, 12000.0, 4)),
                            1200.0, 16000.0, tot * 10.0 ** (-27.0 / 10.0) * air * air * (job.vel / 0.8))
        ga = job.attack(0.3) * rel * 10.0 ** ((1.5 / 20.0) * _wander(job.rng("air"), job.nc, job.dt, 3.0))
        _emit(cl, out, Pa, ga, rho=0.0, tag="air")
    # attack samples in front of the slow sustain: a breath chiff (band-passed noise, Q 2, that swells
    # in 12 ms and is gone after 0.1 s, 10 dB below the chord) and the glass tink
    m = min(n, int(1.2 * SR))
    rng = job.rng("attack")
    ta = np.arange(m) / SR
    amp_all = math.sqrt(sum(10.0 ** (d / 10.0) for d in job.note_db))
    if air > 0.02 and m > 256:
        chiff = eq(rng.standard_normal((2, m)), [("bp", min(4000.0, max(1800.0, 7.0 * _geo_mean(job.f0))), 2.0),
                                                 ("hp", 700.0, 0.7)], tail=0.0)
        chiff /= math.sqrt(float(np.mean(chiff * chiff))) + 1e-30
        e = np.square(1.0 - np.exp(-ta / 0.006)) * np.exp(-ta / 0.040)
        out[:, :m] += chiff * (e * amp_all * 0.50 * air * (job.vel / 0.8))
    if tink_f:
        tk = gen.modal(tink_f, tink_a, tink_t, m, phases=rng.uniform(0.0, 6.2832, len(tink_f)).tolist())
        tk *= (1.0 - np.exp(-ta / 0.003)) * (0.4 + 0.6 * air) * (job.vel / 0.8) ** 0.5
        tk *= np.clip((m - np.arange(m)) / (0.05 * SR), 0.0, 1.0)
        out[0, :m] += tk
        out[1, :m] += tk
    out *= job.gain
    return _mono_low(_chorus(out, voices, 1.0, 0.45))


_SAW7 = np.array([-1.0, -0.5716, -0.1775, 0.0, 0.1810, 0.5650, 0.9766])      # JP-8000 supersaw offsets (Szabo)
_SAW7_MIX = np.array([0.8, 0.9, 1.0, 1.25, 1.0, 0.9, 0.8])


def _res_lp(x, q2: float):
    """|H| at ``x = f / fc`` of a 4-pole low-pass built from two 2-pole sections with Q 0.5412 and
    ``q2`` (Butterworth for q2 = 1.3066; a larger q2 is a resonance peak of about 0.54 q2 at fc)."""
    x2 = np.square(x)
    d = np.square(1.0 - x2)
    return 1.0 / np.sqrt((d + x2 / 0.5412 ** 2) * (d + x2 / (q2 * q2)))


def _r_sweep(job: _Job) -> np.ndarray:
    mac = job.mac
    tc, nc, dt = job.tc, job.nc, job.dt
    out = np.zeros((2, job.n))
    sp = np.zeros((2, job.nb), dtype=np.complex128)
    outer = 10.0 + 34.0 * mac["detune"]                           # outer saw pair, +- cents
    part_f, part_p = [], []
    for i, f0 in enumerate(job.f0):
        rng = job.rng("note", i)
        k = _harm(f0 * 1.02, 12000.0)
        fm = k * f0
        pw = _norm(fm, (1.0 / (k * k)) * _lp2(fm, 8000.0, 3), job.note_db[i], (155.0, 4)) * _hp2(fm, 155.0, 4)
        part_f.append(fm)
        part_p.append(pw)
        # a seven-saw stack on each side
        taken = set()
        for c, w, pans in _sides(rng, lambda: _SAW7 * outer + rng.uniform(-1.0, 1.0, 7),
                                 lambda: _SAW7_MIX * rng.uniform(0.85, 1.15, 7)):
            _osc_bank(job, sp, f0, k.astype(np.int64), pw, c, w, pans, rng, taken)
    rng = job.rng("sweep")
    env = job.attack() * job.release() * 10.0 ** ((0.5 / 20.0) * _wander(rng, nc, dt, 6.0))
    # the sweep: cutoff in octaves around the centre, period 10 s .. 4 s, starting closed
    period = (10.0 - 6.0 * mac["motion"]) * float(rng.uniform(0.9, 1.1))
    depth = 0.8 + 1.0 * mac["motion"]
    rate = (1.0 / period) * (1.0 + 0.12 * _wander(rng, nc, dt, 2.5 * period))
    phase = 2.0 * np.pi * np.cumsum(rate) * dt + float(rng.uniform(-2.0, -1.2))
    octs = depth * np.sin(phase) + 0.15 * _wander(rng, nc, dt, 3.0)
    octs -= 0.8 * np.clip((tc - job.dur) / job.rel, 0.0, 1.0)
    gm = _geo_mean(job.f0)
    base = 950.0 * math.sqrt(gm / 244.0) * 2.0 ** job.bright      # the centre tracks the chord by half
    fc = base * 2.0 ** octs
    fc = np.sqrt(np.sqrt(fc ** 4 + (1.25 * gm) ** 4))             # ... and the filter never closes on the chord
    fc = np.clip(fc, 120.0, 12000.0)
    q2 = 1.3066 * (1.0 + 6.0 * (0.45 + 0.6 * mac["drive"]) ** 2)  # peak +4.5 .. +10 .. +14.5 dB
    # the filter as band gains: 1/12-octave bands from half the lowest to three times the highest cutoff
    f_lo = max(100.0, 0.5 * float(fc.min()))
    f_hi = max(2.0 * f_lo, min(3.0 * float(fc.max()), 15000.0))
    nbd = int(math.ceil(12.0 * math.log2(f_hi / f_lo)))
    edges = [f_lo * 2.0 ** (j / 12.0) for j in range(nbd + 1)]
    # the level of the chord behind the filter is known exactly for every cutoff: two thirds (in dB)
    # of what the sweep and its resonance do to the level are taken out again
    part_f = np.concatenate(part_f)
    part_p = np.concatenate(part_p)
    grid = np.geomspace(float(fc.min()), float(fc.max()) * 1.0001, 25)
    lev = np.array([float(np.sum(part_p * np.square(_res_lp(part_f / c, q2)))) for c in grid])
    ref = float(np.sum(part_p * np.square(_res_lp(part_f / base, q2))))
    flat = float(np.sum(part_p * np.square(_res_lp(part_f / base, 1.3066))))        # without resonance, at rest
    comp = math.sqrt(flat / ref) * np.interp(np.log(fc), np.log(grid), (ref / lev) ** (0.5 * _SWEEP_COMP))
    gains = [_res_lp(c / fc, q2) * comp for c in _band_centres(edges, 1.0 / 12.0)]
    _emit_spec(job, out, sp[0], sp[1], env, gains, edges, 1.0 / 12.0)
    out *= job.gain
    return out


def _r_halo(job: _Job) -> np.ndarray:
    mac = job.mac
    n = job.n
    out = np.zeros((2, n))
    P = np.zeros(job.nb)
    sig = 7.0 + 12.0 * mac["detune"]
    chorus = _juno_voices(job)
    fcs = []
    for i, f0 in enumerate(job.f0):
        fc = 1700.0 * (f0 / 261.63) ** 0.3 * 2.0 ** job.bright
        fcs.append(fc)
        k = _harm(f0, 6.0 * fc)
        fm = k * f0
        pw = k ** (-2.5 + 0.7 * job.bright)                        # -7.5 dB/oct (darker / brighter with tone)
        pw[1::2][:1] *= 2.0                                        # octave (h2) + 3 dB
        if len(k) >= 4:
            pw[3] *= 1.6                                           # h4 + 2 dB
        cmb = _behind(job, fm, chorus, 1.0, 0.83 * 0.8)            # voiced behind the chorus
        pw = _norm(fm, pw * _lp2(fm, fc, 4) * cmb, job.note_db[i], (125.0, 4)) / cmb
        _deposit(P, job.binhz, fm, pw, _lineshape([(0.0, sig, 1.0)], job.shape_floor(f0)))
    job.lowcut(P, 125.0)
    fce = _geo_mean(fcs)
    _emit(job, out, P, *_motion(job, fce, 4, bloom=(1.0, 1.5), depth=0.45, close=1.0))
    out *= job.gain
    out = _juno(job, out, 0.8)
    # bells: FM chime per note (hum at f0, prime an octave up with a 1 : 3.5 modulator), rolled upwards
    lvl = mac["air"] / 0.5
    if lvl > 0.02:
        rng = job.rng("bell")
        bl = min(n, int(3.6 * SR))
        bell = np.zeros((2, bl))
        for rank, i in enumerate(np.argsort(job.mids).tolist()):
            f0 = job.f0[i]
            ks = 261.63 / f0
            idx = (0.7 + 1.0 * job.vel) * 2.0 ** (0.5 * job.bright) * ks ** 0.4 * min(1.0, (6000.0 / (7.0 * f0)) ** 2)
            dcar = 1.6 * ks ** 0.3                                # -40 dB in 1.6 s at C4 (T60 2.4 s)
            ops = [gen.Op(7.0, idx, (0.001, 0.7 * dcar, 0.08, 0.2), detune=float(rng.uniform(4.0, 9.0))),
                   gen.Op(2.0, 1.0, (0.002, dcar, 0.0, 0.2), mods=(0,), carrier=True),
                   gen.Op(1.0, 0.3, (0.004, 1.3 * dcar, 0.0, 0.2), carrier=True, detune=float(rng.uniform(-3.0, 3.0)))]
            st = int((0.005 * rank + float(rng.uniform(0.0, 0.004))) * SR)
            if st >= bl - 64:
                continue
            y = gen.fm_note(ops, job.mids[i], 1.0, gate=(bl - st) / SR, tail=0.0)
            ln = min(len(y), bl - st)
            amp = 10.0 ** (job.note_db[i] / 20.0) * _BELL * lvl * float(rng.uniform(0.85, 1.15))
            pan = 0.5 * (1.0 if rank % 2 == 0 else -1.0) * float(rng.uniform(0.5, 1.0))
            ang = (pan + 1.0) * (math.pi * 0.25)
            bell[0, st:st + ln] += y[:ln] * (amp * math.cos(ang) * math.sqrt(2.0))
            bell[1, st:st + ln] += y[:ln] * (amp * math.sin(ang) * math.sqrt(2.0))
        bell *= _up(job.release(), n)[:bl] * job.gain
        k = min(bl, 4800)
        bell[:, bl - k:] *= np.linspace(1.0, 0.0, k)
        out[:, :bl] += eq(bell, [("hp", 180.0, 0.7)], tail=0.0)[:, :bl]
    return _mono_low(out)


def _r_tape(job: _Job) -> np.ndarray:
    mac = job.mac
    n = job.n
    age = mac["age"]
    out = np.zeros((2, n))
    sp = np.zeros((2, job.nb), dtype=np.complex128)
    spread = 3.0 + 12.0 * mac["detune"] + 24.0 * max(0.0, mac["detune"] - 0.5)     # +-3 .. 9 .. 27 cents
    band_hi = 9000.0 * 2.0 ** (-1.5 * age)                        # 9 kHz pristine .. 3.2 kHz old
    fcs = []
    for i, f0 in enumerate(job.f0):
        rng = job.rng("note", i)
        fc = 2000.0 * (f0 / 261.63) ** 0.3 * 2.0 ** (job.bright - 0.8 * (age - 0.5) + float(rng.uniform(-0.05, 0.05)))
        fcs.append(fc)                                             # (every generation of tape loses some treble)
        k = _harm(f0, min(5.0 * fc, 2.5 * band_hi))
        fm = k * f0
        pw = k ** -2.0
        pw[1::2] *= 0.5                                            # even harmonics -3 dB: a little hollow
        pw = _norm(fm, pw * _lp2(fm, fc, 4) * _lp2(fm, band_hi, 6), job.note_db[i], (150.0, 4)) * _hp2(fm, 150.0, 4)
        # three oscillators, tuned below, on and above the note; one is left, one right, one in the
        # middle (L/R correlation 0.5). They are analogue: each drifts by a few cents
        c = spread * rng.uniform((-1.1, -0.25, 0.6), (-0.6, 0.25, 1.1))
        w = rng.uniform(0.7, 1.3, 3)
        w /= float(w.sum())
        c -= float((w * c).sum())
        pans = rng.permutation(np.array([-0.84, 0.84, 0.0]) + rng.uniform(-0.08, 0.08, 3))
        _osc_bank(job, sp, f0, k.astype(np.int64), pw, c, w, pans, rng, set(), drift=2.0 * (0.5 + mac["motion"]))
    env, g, edges, wd = _motion(job, _geo_mean(fcs), 4, bloom=(0.3, 0.5), depth=0.3, close=0.8, drift_db=1.0)
    _emit_spec(job, out, sp[0], sp[1], env, g, edges, wd)
    if age > 0.02:                                                 # hiss that was sampled with the chord
        tot = sum(10.0 ** (d / 10.0) for d in job.note_db)
        Ph = _noise_profile(job.cl, lambda f: (f / 1000.0) ** 0.33 * np.sqrt(_hp2(f, 400.0, 2) * _lp2(f, band_hi, 4)),
                            200.0, 14000.0, tot * 10.0 ** ((-52.0 + 16.0 * age) / 10.0))
        _emit(job.cl, out, Ph, job.attack(0.03) * job.release(), rho=0.0, tag="hiss")
    out *= job.gain
    if age > 0.02:
        mot = 0.5 + mac["motion"]
        out = fx.wow_flutter(out, wow=(1.0 + 8.0 * age) * mot / 1731.0, wow_rate=0.556,
                             flutter=1.4 * age * mot / 1731.0, flutter_rate=7.5,
                             drift=3.0 * age * mot / 1731.0, seed=int(job.rng("wow").integers(0, 1 << 30)))
    if mac["drive"] > 0.02:
        out = fx.saturate(out, 16.0 * mac["drive"], "tape", os=1) * db2lin(2.6 * mac["drive"] ** 1.9)
    if age > 0.2:
        # the sampler: 12.4 .. 10 bit at 26 .. 14 kHz with a zero-order hold. Its amplifier envelope
        # sits behind the converter, so the grain of the converter fades with the chord
        ref = 0.35 * (job.vel / 0.8) ** 1.4 * np.maximum(_up(env, n), 1e-3)
        rate = 30000.0 * 2.0 ** (-1.1 * age)
        out = _converter(out / ref, rate, 13.0 - 3.0 * age, 0.45 * rate, min(0.45 * rate, 2.0 * band_hi)) * ref
    return _mono_low(out, ac=20.0 if mac["drive"] > 0.02 else 0.0)


_RENDER = {"warm": _r_warm, "strings": _r_strings, "choir": _r_choir, "glass": _r_glass, "sweep": _r_sweep,
           "halo": _r_halo, "tape": _r_tape}


# ----------------------------------------------------------------------------- public API

def chord(patch: str = "warm", midis: list = (), dur: float = 6.0, tune: float = 0.0, seed: int = 0,
          macro: dict | None = None, attack: float | None = None, release: float | None = None,
          vel: float = 0.8) -> np.ndarray:
    """Render one sustained chord -> float32 ``(2, n)``, ``n = round((dur + release) * SR)``.

    ``midis``: 3-9 MIDI notes (floats allowed; up to 12 are used), ``tune`` in cents, ``vel`` 0..1
    (level and brightness), ``macro`` see ``INFO``. ``attack`` / ``release`` (seconds) override the
    patch defaults; ``release`` is the time the tail takes to fall 60 dB and to end. Unknown
    patches fall back to ``warm``; numbers are clamped (dur 0..60 s, attack 0.005..20 s, release
    0..20 s, notes 24..108). An empty note list gives silence of the right length.
    """
    name = patch if isinstance(patch, str) and patch in _RENDER else "warm"
    d_att, d_rel, _ = _DEF[name]
    dur = _clamp(dur, 0.0, 60.0, 6.0)
    vel = _clamp(vel, 0.03, 1.0, 0.8)
    tune = _clamp(tune, -2400.0, 2400.0, 0.0)
    try:
        seed = int(seed)
    except (TypeError, ValueError, OverflowError):
        seed = 0
    rel = d_rel if release is None else _clamp(release, 0.0, 20.0, d_rel)
    n = int(round((dur + rel) * SR))
    r_env = max(rel, 0.03)                                        # a shorter release starts a little early
    hold = max(0.0, dur + rel - r_env)
    if attack is None:
        att = d_att * (1.25 - 0.3125 * vel)                       # softer chords speak a little slower
    else:
        att = _clamp(attack, 0.005, 20.0, d_att)
    mac = dict(INFO[name]["macros"])
    if isinstance(macro, dict):
        for k in mac:
            if k in macro:
                mac[k] = _clamp(macro[k], 0.0, 1.0, mac[k])
    mids = []
    try:
        seq = list(midis) if midis is not None else []
    except TypeError:
        seq = [midis]
    for m in seq:
        try:
            m = float(m)
        except (TypeError, ValueError):
            continue
        if math.isfinite(m):
            mids.append(min(108.0, max(24.0, m + tune / 100.0)))
    mids = mids[:_MAX_NOTES]
    if not mids or n < 256:                                       # nothing to play, or shorter than 5 ms
        return np.zeros((2, max(0, n)), dtype=np.float32)
    job = _Job(name, mids, hold, vel, seed, mac, att, r_env, n)
    y = _RENDER[name](job)[:, :n]
    if mac["width"] < 0.5:                                        # narrower than the patch: fold the side signal in
        a, rho = 2.0 * mac["width"], _CORR[name]
        mid = 0.5 * (y[0] + y[1])
        side = (0.5 * a) * (y[0] - y[1])
        y = np.stack([mid + side, mid - side]) / math.sqrt(0.5 * (1.0 + rho) + 0.5 * a * a * (1.0 - rho))
    k = min(n, 96)                                                # 2 ms guards: the zero-phase stages pre-ring
    g = np.ones(n)
    g[n - k:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(k) + 1) / k)
    g[:k] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    y[:, n - k:] *= g[n - k:]
    y[:, :k] *= g[:k]
    # no DC: the mean that is left (below 1e-4 of full scale, more only in chords of a few milliseconds,
    # which hold a few cycles) goes as a pedestal with the same 2 ms ramps
    y -= np.outer(y.sum(axis=1) / float(g.sum()), g)
    return np.ascontiguousarray(soft_limit(y, 0.98), dtype=np.float32)


# ----------------------------------------------------------------------------- sound sheet

def _write_wav(path: str, x: np.ndarray) -> None:
    import wave
    pcm = (np.clip(np.asarray(x, dtype=np.float64).T, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)


def main(argv=None) -> int:
    """``python3 -m junglekit.audio.pads OUTDIR``: render a labelled sound sheet (WAV files)."""
    import os
    import sys
    import time
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or args[0] in ("-h", "--help"):
        print("usage: python3 -m junglekit.audio.pads OUTDIR")
        return 2
    outdir = args[0]
    os.makedirs(outdir, exist_ok=True)
    cal = [48, 55, 60, 64, 67]
    prog = ([45, 52, 60, 64, 67, 71], [41, 53, 57, 60, 64, 67], [43, 55, 59, 62, 66, 69, 74], [45, 57, 60, 64, 67, 72])
    special = {"warm": ("drive_full", {"drive": 1.0}), "strings": ("bow_noise_full", {"air": 1.0}),
               "choir": ("ooh_no_vibrato", {"tone": 0.0, "motion": 0.0}), "glass": ("air_full", {"air": 1.0}),
               "sweep": ("fast_resonant", {"motion": 1.0, "drive": 1.0}), "halo": ("bells_up", {"air": 1.0}),
               "tape": ("worn_out", {"age": 1.0, "drive": 0.8})}
    idx = 0
    for name in PATCHES:
        rel = _DEF[name][1]
        items = [("chord_vel80", chord(name, cal, 6.0, seed=1)),
                 ("soft_vel40", chord(name, cal, 4.0, seed=2, vel=0.4)),
                 ("hard_vel100", chord(name, cal, 4.0, seed=3, vel=1.0)),
                 ("dark_still", chord(name, cal, 6.0, seed=4, macro={"tone": 0.15, "motion": 0.1})),
                 ("bright_moving", chord(name, cal, 8.0, seed=5, macro={"tone": 0.85, "motion": 1.0})),
                 (special[name][0], chord(name, cal, 6.0, seed=6, macro=special[name][1])),
                 ("low_voicing", chord(name, [40, 47, 52, 55, 59], 5.0, seed=8)),
                 ("high_voicing", chord(name, [67, 71, 74, 79, 83], 5.0, seed=9))]
        step = 4.0
        seq = np.zeros((2, int(round((step * len(prog) + rel) * SR)) + 8), dtype=np.float32)
        for j, notes in enumerate(prog):
            c = chord(name, notes, step, seed=10 + j)
            a = int(round(j * step * SR))
            seq[:, a:a + c.shape[1]] += c[:, :seq.shape[1] - a]
        items.append(("progression_4x4s", seq))
        items.append(("long_20s", chord(name, [48, 55, 59, 62, 64, 69], 20.0, seed=7)))
        for label, x in items:
            idx += 1
            path = os.path.join(outdir, f"{idx:02d}_{name}_{label}.wav")
            _write_wav(path, x)
            pk = float(np.max(np.abs(x))) if x.size else 0.0
            rms = math.sqrt(float(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
            print(f"{path}  {x.shape[1] / SR:6.2f} s  peak {20 * math.log10(max(pk, 1e-9)):6.1f} dBFS  "
                  f"rms {20 * math.log10(max(rms, 1e-9)):6.1f} dBFS")
    for name in PATCHES:                                              # best of three: a busy machine steals time
        best = [float("inf"), float("inf")]
        for rep in range(3):
            for i, d in enumerate((6.0, 12.0)):
                t0 = time.perf_counter()
                chord(name, cal, d, seed=99 + rep)
                best[i] = min(best[i], time.perf_counter() - t0)
        print(f"timing {name:8s} 6 s chord {1000 * best[0]:4.0f} ms   12 s chord {1000 * best[1]:4.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
