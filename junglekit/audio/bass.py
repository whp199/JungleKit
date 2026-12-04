# SPDX-License-Identifier: AGPL-3.0-or-later
"""JungleKit bass: six monophonic bass instruments (sub, sub808, reese, fm, deep, upright).

    line(patch, notes, dur, tune, seed, macro) -> mono (n,) float32, or (2, n) for "reese"

``notes`` is a list of ``[t, dur, midi, vel]`` or ``[t, dur, midi, vel, slide]`` (seconds, seconds,
MIDI, 0..1, 0/1). The result is ``round(dur * SR)`` samples plus a short tail. A note that lies
wholly before the phrase (``t + dur <= 0``) is context: it only tells a slide on the first note
where to glide from. Unknown patch names fall back to "sub", every argument is clamped, an empty
or unusable note list gives ``round(dur * SR)`` samples of silence.

One voice per line
------------------
A line is one voice, as on a sampler in mono mode: a new note cuts the old one.

* A *detached* note (no slide flag) starts a fresh voice from exact silence, with the oscillators
  at phase 0: every onset of a patch is the same transient, wherever the note stands. A voice
  that still sounds (held or in its release) is choked just before: a raised-cosine fade over the
  last 1.5 periods of its pitch (9 .. 32 ms, at most 45 % of the note), which ends on the sample
  before the new note. A fade of 1.5 periods has a spectral null at the pitch itself (the edge
  term is ``cos(pi f T) / (1 - 4 f^2 T^2)``), so cutting a 41 .. 110 Hz tone that way makes no
  thump whatever its phase.
* The bar line is treated like a new note: the voice is silent at ``round(dur * SR)``, so the next
  phrase can start on it and two phrases rendered separately and overlap-added give the same
  line as one phrase with the same notes: the same envelopes and onsets (sub, with age 0: the
  same samples before the bar line), only the per-note random variations and the phase of the
  wow / LFOs differ. A note that ends at the bar line is therefore cut by the choke instead of
  its release, also when the next phrase begins with a rest. The tail of such a phrase is the
  ringing of the output high-pass (and the body of the upright): 120-230 ms, -22 dB re the peak
  at most (18.5 Hz, time constant 21 ms). Exception: a last note *written across* the bar line (its end
  more than 3 ms beyond it) keeps sounding in the tail and ends with its normal release; so do
  slide notes that start beyond the bar line if they are tied to such a note (a tied group that
  begins in a phrase is played to its end, any other note beyond the bar line belongs to the
  next phrase and is ignored).
* A *slide* note is tied to the previous one (gaps up to 120 ms are held): no envelope restart, no
  onset transient, the pitch moves in a straight line in semitones over the glide time
  ``15 ms * 46.7 ** glide`` (macro ``glide``: 0 -> 15 ms, 0.5 -> 102 ms, 1 -> 700 ms), never
  longer than the note itself. A slide after a longer rest glides in from the old pitch with a soft
  attack. The level decay of the tied group simply continues (as when a sample is bent).
* Note end before a rest: exponential release, time constant 50-70 ms depending on the patch
  (never under 20 ms); a note shorter than its attack still completes the attack.
* Level: ``(vel / 0.8) ** 1.25``; no change of the fundamental with pitch up to A2 (110 Hz), then
  -3 dB per octave (soft knee one semitone wide: -0.17 dB at A2). No filter touches the
  fundamental: every tone shaping stage either leaves it alone by construction or is compensated
  at the fundamental (measured: within +-0.03 dB from E1 to A2 for the five synthetic patches).
* Sub-sonics: 4th-order Butterworth high-pass at 20 Hz (-0.013 dB at E1, -0.08 dB at C1), DC of
  the asymmetric stages removed at the source. It is minimum phase: the fundamental leads by
  56 degrees (A1) to 75 degrees (E1), glides arrive 2 ms late.
* Calibration: A1 (midi 33), vel 0.8, 1 s note, default macros: RMS of 0.2 .. 0.9 s = -14 dBFS
  (``_CAL``; peaks -4 .. -9 dBFS at vel 0.8).
* Phrases: the wow and the LFOs of the reese run on the absolute time ``seed * dur + t``, so
  phrases rendered with consecutive ``seed`` and the same ``dur`` continue each other's movement
  (with one seed for every phrase the movement simply restarts with each phrase). A slide across
  the bar line: write the whole tied group into the phrase where it starts (see above); a slide
  note at 0 after a context note can only glide in with a soft attack.

Patches
-------
``sub``     Sine with a fixed waveshape: h2 = -40 + 20 * tone + 10 * warmth dB (cosine phase,
            asymmetric) and h3 = -30 + 15 * tone dB (peak flattening), +-8 dB per unit of velocity
            around 0.8 (default: -30.0 / -22.5 dB). Attack: raised cosine over 1.5 periods of the note
            (15 .. 32 ms: 27 ms at A1, 18 ms at E2), which starts a sine at phase 0 without a
            thump for the same reason as the choke; sustain decays
            ``24 * (0.9 / 24) ** decay`` dB/s (4.65 dB/s at 0.5); release 50 ms. ``punch`` adds
            an 808-style pitch drop (7 st * punch, 7 ms) and 2 dB of overshoot; ``drive`` adds
            tanh (gain 0.3 + 1.7 * drive, bias 0.12).
``sub808``  The long TR-808 kick played as a note (an 808 held long:
            87 Hz settling to 62 Hz in 20-30 ms, 6.5 dB/s, release 87 ms). Pitch at note-on
            ``A * (D1 * exp(-t / tau1) + D2 * exp(-t / 30 ms))`` semitones, accent
            A = 0.6 + 0.5 * vel: punch 0 -> D1 = 1.2 st, 0.5 -> 10 st with tau1 = 8 ms, 1 -> 17 st
            with 18 ms (the "kick-bass"), D2 = 0.15 + 0.5 * punch (the slow sigh; under 3 cents
            after 100 ms). Read on the band 40-200 Hz with 10 ms smoothing, a note at
            punch 0.5 stands +5.9 .. +7.1 st high after 3 ms, +0.7 .. +1.6 st after 20 ms and
            +0.2 .. +0.6 st after 30 ms (an 808 held long: +5 .. +7 st, settled in 20-30 ms); at
            punch 1 +11 .. +13 st, +1 st after 60 ms (a kick-bass: +14 st, 143 Hz -> 64 Hz in
            60-70 ms). The method reads about +4 st at 3 ms on any abrupt onset, also without a
            drop (punch 0), so the true drop is known less well than its reading.
            Attack 5-11 ms from phase 0, overshoot 3 dB * punch (60 ms), sustain
            ``32 * (1.85 / 32) ** decay`` dB/s (7.7 dB/s at 0.5, which reads 6.5 dB/s behind
            the output stage), release 70 ms (-20 dB 167 ms after the note end).
            The trigger pulse is a 1.5 ms Hann pulse through a 2-pole low-pass at
            ``250 * 2 ** (3.6 * tone)`` Hz, 0.10 + 0.22 * punch of the note level. The output
            stage is ``tanh`` with peak drive ``0.3 * 10 ** drive`` (0.95 by default: h3 -23.5 dB
            at the start of a note, -30 dB later; drive 1 is the clipped sine) and a bias of
            0.03 (h2 about -37 dB).
``deep``    Triangle-family sub: odd harmonics 3 .. 15 at ``k ** -q(t)`` through a key-tracked
            12 dB/oct low-pass at ``r(t)`` times the fundamental, computed per harmonic (so the
            fundamental is exact). ``r = (2.2 + 7 * tone) * (1 + (1.5 + 3 * punch) * exp(-t / 30 ms))``
            and q starts at ``2 - 0.8 * punch`` and returns to 2 (45 ms): a soft "bwomp" from
            buzzy to round, with a pitch drop of 3 st * punch (6 ms). Soft click (1 ms Hann pulse,
            2-pole low-pass at 1.1 kHz, 0.05 + 0.16 * punch), then a single-ended stage
            ``y + b * (y ** 2 - mean)``, b = 0.04 + 0.30 * drive, which adds the even harmonics
            and leaves the odd ones alone (default: h2 -22.6, h3 -19.9, h5 -30.5 dB). Attack
            half a period (4-12 ms), sustain ``20 * (0.6 / 20) ** decay`` dB/s (2.4 dB/s at 0.6), release 65 ms.
``fm``      DX-style two-modulator stack: carrier ``sin(x + I1 * cos(x) + I2 * sin(4 x))``.
            ``I1 = ks * (Is + (1 + 3.6 * punch) * exp(-t / tau))`` with the sustain index
            ``Is = (0.35 + 0.9 * tone + 1.3 * tone ** 2) * (0.6 + 0.4 * exp(-t / 0.45 s))``, and
            the 4:1 "tock" ``I2 = ks * (1 + 3 * punch) * (0.6 + 0.8 * tone) * exp(-t / (0.8 * tau))``.
            The modulator envelope falls 20 dB in ``30 + 50 * punch`` ms (30 .. 80 ms, 55 ms by
            default); ``ks = clip((55 / f) ** 0.35, 0.5, 1.35) * (0.45 + 0.7 * vel)`` is the key
            and velocity scaling. With these modulator phases the fundamental of the carrier is
            a pure sine term A1(I1, I2) and its mean is DC(I1, I2) (two tables): the voice is
            ``(1 - a * A1) * sin(x) + a * (carrier - DC)``, a = 0.6 + 0.3 * tone, so the
            fundamental stays exactly 1 while the index moves. Default A1: the knock puts
            -24 dB (re the fundamental) into 0.5-1 kHz during the first 40 ms and is gone
            (-73 dB) after that; sustain h2 -11, h3 -26 dB. Attack half a period (4-10 ms), sustain
            ``24 * (1 / 24) ** decay`` dB/s (4.9 at 0.5), release 55 ms, tanh output stage
            (gain 0.25 + drive, bias 0.05).
``reese``   Three free-running saws (-d, +0.93 d and, at half gain, +0.06 d cents;
            ``d = 3 + 30 * detune ** 1.5``: 13.6 cents by default; each drifts +-0.8 cents)
            -> 24 dB/oct low-pass, resonance 0.22, at ``140 * 2 ** (4.2 * tone) * (f0 / 55) ** 0.4``
            Hz (520 Hz for A1), moved +-1.3 octaves * motion by two LFOs (0.131 / 0.317 Hz), by
            velocity (1.2 oct per unit) and by the attack bite (1.6 oct * punch, 120 ms)
            -> tanh drive (``0.45 * 10 ** (drive + 0.2 * age)``) -> notch (Q 2.5) wandering
            +-1.3 octaves around the filter (0.089 / 0.211 Hz), mixed in with motion. Everything
            of that stack below 150 Hz is removed (zero-phase crossover, 150-215 Hz) and replaced
            by a steady mono layer: a sine at the fundamental plus phase-locked, non-beating saw
            harmonics; the saw layer above stands 1.4 times higher, so that the long-term
            spectrum follows the 1 / k of a saw within 2-3 dB up to the filter (A1: h2 -6.4,
            h3 -11.7, h4 -14.4, h6 -16.1, h8 -19.9 dB). The side saws are panned +-0.85 * width;
            the side signal below the crossover is removed once more after the envelope (side /
            mid -84 dB below 150 Hz by default). Notes above 135 Hz would bring the beating
            fundamentals of the saws into the band that is kept: they are taken out of the saws
            (completely from 175 Hz), so the sine alone carries the fundamental at any pitch
            (steady within +-0.05 dB up to D3 and +-0.7 dB from E3 to C4; -2.4 .. +1.8 dB there
            with tone and drive at 1, where the drive regenerates a little). Above A2 a sine one octave down fades
            in underneath. Attack 8-22 ms, sustain ``20 * (0.4 / 20) ** decay`` dB/s (1.6 at
            0.65), release 60 ms. Always (2, n). While the highest cutoff that macros and notes
            allow stays under 3.5 kHz, the saws, the filter, the drive and the notch are computed
            at 24 kHz and brought back to 48 kHz by the crossover FFT (difference to the 48 kHz
            path: -50 dB, 15-30 % less CPU).
``upright`` Fingered double bass, modal: up to 64 string partials ``k * f0 * sqrt(1 + B k^2)``
            (below 5 kHz) with the bridge-force amplitudes of a string plucked at 19 % of the
            open length (``sin(k pi p) / k``, 24 .. 14 % with ``tone``), a soft-finger low-pass
            (800 Hz, moved by tone, velocity and punch), per-partial decay
            ``T60 = T0 / (1 + f / 200 + (f / 900) ** 2)``, ``T0 = 3.6 s * 2 ** (1.5 * (decay - 0.5))``,
            and a second, slower, slightly detuned polarisation (two-stage decay with slow
            beats). The harmonics pass a body of 16 fixed resonances with alternating signs
            (air mode 62 Hz, top 104 Hz, ... bridge hill 415-650 Hz, up to 3.7 kHz; band
            48 Hz .. 5 kHz); the fundamental bypasses the body so that its level is even. Finger
            noise (60 ms, 380-2400 Hz, macro ``air``), a pitch scoop from below (about -30 cents,
            22 ms) and a touch of tension sharpening on hard plucks, vibrato on notes longer
            than 0.45 s (0.08 st * motion, 5.2 Hz, from 0.25 s), slide noise, finger damping at
            the note end (40 ms) and the compression every recorded upright has (2.2 : 1 above
            0.15 of full level, 2 ms attack, computed per note from the envelope of the
            fundamental; the string level is ``(vel / 0.8) ** 2.3`` in front of it, which gives
            -6.2 dB at vel 0.4 and +2.0 dB at vel 1 behind it). Before the next pluck and at the
            bar line the finger stops the string (the choke of the other patches); the body
            rings on. Growl (``drive``): while the swing of the string exceeds a threshold
            (``0.7 * (1 - 0.8 * drive)`` of the level of a vel 0.8 pluck) the string grazes the
            fingerboard once per cycle: a narrow pulse locked to the phase of the fundamental
            (harmonics up to about 1.1 kHz, closing to 600 Hz as the contact ends), with chaotic
            level and timing from cycle to cycle, as strong as the excess over the threshold.
            By default notes above vel 0.61 growl (0.15 s at vel 0.7, 0.3 s at 0.8, 0.5 s at 1); at
            drive 1 every note above vel 0.34 does, for most of its length. Harder plucks are also brighter
            (finger low-pass 2.2 octaves per unit of velocity, 1.4 per unit of ``punch``, which
            also shortens the thump and the rise). Default A1: h2 -10, h3 -7, h4 -19 dB, sustain
            -7.5 dB/s at vel 0.8 (-18 dB/s below vel 0.45, where the compressor lets go),
            -20 dB 78 ms after the note end.

Macros (0..1; defaults in ``INFO``)
-----------------------------------
tone    dark .. bright: harmonic levels (sub, deep), click / filter / modulation index, pluck
        position and finger hardness (upright)
drive   clean .. saturated output stage (upright: growl of the string against the fingerboard)
punch   strength of the onset: pitch drop and overshoot (sub, sub808), knock (fm), "bwomp" (deep),
        filter bite (reese), pluck hardness (upright)
decay   how long a held note sustains (short .. long): sustain slope, string decay time
glide   portamento time of slide notes
motion  reese: filter / notch movement; upright: vibrato depth
detune  reese: spread of the saws
width   reese: stereo spread of the side saws (above 150 Hz only)
body    reese: level of the saws (the harmonics below the crossover and the stack above it) against the steady
        sine, 1 by default: under 1 the line keeps the weight of a sub and puts less into 125-500 Hz, where it
        would sit on the body of the breaks
air     upright: finger and slide noise
warmth  sub: the 2nd harmonic up to 10 dB over what ``tone`` gives it (0 by default), for a long low note
        whose pitch has to come through on small speakers, where the fundamental does not
octave  sub, sub808, deep, fm, reese: key tracking of the lowest notes (0 by default). Under A1 a sine one
        octave up, locked to the note's phase (cosine phase: the lowest peak, and on fm in phase with the
        carrier's own 2nd harmonic), comes in and the fundamental gives way to it, both in proportion to how
        far the note lies under A1, all of it from F#1 down: the octave 6 dB under the fundamental's level,
        the fundamental 2 dB down. A note at E1 to F#1 then reads about as loud through a small
        speaker's 150 Hz high-pass as the notes from G1 to D#2 (on average), where the fundamental alone
        falls 4-5 dB short, and carries less of the energy under 47 Hz that a mix has little of. The reese
        only lowers its sine the same way: its steady saw layer has the octave already
low     sub, sub808, deep, fm, reese, with ``octave``: the fundamental under A1 gives way further, up to 3 dB more
        from F#1 down at 1 (0 by default; the octave above it stays where it is). For a line that dwells on its
        lowest notes, whose weight would gather at 40 Hz, where a mix holds little (parts.py, write_bass)
age     pristine .. old sampler / tape: a little asymmetric input-stage saturation (peak drive
        0.15 + 0.45 * age, level-compensated), the Gaussian low-pass of an old interpolating
        converter (-3 dB at 16 kHz for age 0.1 down to 3.5 kHz for age 1), 16 - 4 * age bit
        quantisation (12 bit at 1) and wow (+-2 cents * age at 0.47 and 1.13 Hz). The reese
        drives its saws harder instead (its sub stays clean).
"""
from __future__ import annotations

import math

import numpy as np

from . import core
from .core import SR, TAU, LN1000, db2lin, rng_for
from .filt import apply_response, eq, h_bp2, h_butter_hp, h_hp2, h_lp2, svf_tv
from .fx import bitcrush
from .gen import wavetable

VERSION = 2

PATCHES = ("sub", "sub808", "reese", "fm", "deep", "upright")

INFO: dict[str, dict] = {
    "sub": {
        "range": [24, 50], "poly": False, "sustained": True,
        "macros": {"tone": 0.5, "drive": 0.0, "punch": 0.0, "decay": 0.5, "glide": 0.5, "age": 0.0,
                   "warmth": 0.0, "octave": 0.0, "low": 0.0},
        "desc": "pure sine sub with a touch of 2nd/3rd harmonic, soft attack",
    },
    "sub808": {
        "range": [24, 48], "poly": False, "sustained": True,
        "macros": {"tone": 0.3, "drive": 0.5, "punch": 0.5, "decay": 0.5, "glide": 0.6, "age": 0.2,
                   "octave": 0.0, "low": 0.0},
        "desc": "long 808 kick as a bass note: pitch punch, decaying sustain, slides",
    },
    "reese": {
        "range": [26, 52], "poly": False, "sustained": True,
        "macros": {"tone": 0.45, "drive": 0.4, "motion": 0.5, "detune": 0.5, "width": 0.6,
                   "punch": 0.3, "decay": 0.65, "glide": 0.5, "age": 0.2, "body": 1.0, "octave": 0.0,
                   "low": 0.0},
        "desc": "detuned saws through a wandering low-pass and notch over a steady mono sub (stereo)",
    },
    "fm": {
        "range": [26, 55], "poly": False, "sustained": True,
        "macros": {"tone": 0.5, "drive": 0.25, "punch": 0.5, "decay": 0.5, "glide": 0.45, "age": 0.3,
                   "octave": 0.0, "low": 0.0},
        "desc": "round DX-style FM bass with a short knock",
    },
    "deep": {
        "range": [24, 50], "poly": False, "sustained": True,
        "macros": {"tone": 0.5, "drive": 0.4, "punch": 0.4, "decay": 0.6, "glide": 0.5, "age": 0.15,
                   "octave": 0.0, "low": 0.0},
        "desc": "triangle-like sub with a soft click and gentle even-harmonic drive",
    },
    "upright": {
        "range": [28, 60], "poly": False, "sustained": False,
        "macros": {"tone": 0.5, "drive": 0.3, "motion": 0.3, "punch": 0.5, "decay": 0.5,
                   "glide": 0.4, "air": 0.5, "age": 0.25},
        "desc": "fingered acoustic double bass: pluck, body, finger noise, growl on hard notes, scoops and slides",
    },
}

# Output gain per patch (linear), set so that A1 / vel 0.8 / 1 s reads -14 dBFS RMS over 0.2 .. 0.9 s.
_CAL = {"sub": 0.3668, "sub808": 0.4340, "reese": 0.2503, "fm": 0.3632, "deep": 0.3247, "upright": 1.0508}

_MAX_NOTES = 512
_MIDI_LO, _MIDI_HI = 21.0, 84.0          # A0 .. C6: anything outside is clamped
_HP_HZ, _HP_ORDER = 20.0, 4              # sub-sonic / DC filter of every patch
_TIE_GAP = 0.12                          # s: a slide note this close to the previous note is tied
_RING = 0.25                             # s kept after a silent bar line: ringing of the 20 Hz high-pass
_EDGE = int(0.003 * SR)                  # a gate that ends this close to the bar line does not cross it


# ----------------------------------------------------------------------------- arguments

def _num(x, lo: float, hi: float, default: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return min(hi, max(lo, v))


def _macros(patch: str, macro) -> dict:
    m = dict(INFO[patch]["macros"])
    if isinstance(macro, dict):
        for k, v in macro.items():
            if k in m and not isinstance(v, (str, bytes)):
                m[k] = _num(v, 0.0, 1.0, m[k])
    return m


def _parse(notes, dur: float, n_phrase: int):
    """Sanitise the note list -> (events, context_pitch).

    events: ``[start_sample, gate_end_sample, midi, vel, slide]`` sorted by time, monophonic
    (a gate ends where the next note starts). ``context_pitch``: pitch of a note that lies wholly
    before the phrase (t + dur <= 0); a slide on the first note glides in from it. A note that
    starts at or after the bar line is kept only if it is a slide note tied to the note before it
    (so a tied group that begins in the phrase is played to its end, in the tail).
    """
    raw = []
    ctx = None
    try:
        items = list(notes) if notes is not None else []
    except TypeError:
        items = []
    for order, it in enumerate(items[:_MAX_NOTES]):
        try:
            t, d, m = float(it[0]), float(it[1]), float(it[2])
            v = float(it[3]) if len(it) > 3 and it[3] is not None else 0.8
            sl = bool(len(it) > 4 and it[4] is not None and float(it[4]) >= 0.5)
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not (math.isfinite(t) and math.isfinite(d) and math.isfinite(m) and math.isfinite(v)):
            continue
        m = min(_MIDI_HI, max(_MIDI_LO, m))
        v = min(1.0, v)
        if d <= 0.0 or v <= 0.0 or t >= dur + 8.0:
            continue
        if t < 0.0:
            if t + d <= 0.0:
                ctx = m
                continue
            d += t
            t = 0.0
        raw.append((t, order, min(d, dur + 8.0 - t), m, v, sl))
    raw.sort()
    ev = []
    tie = int(_TIE_GAP * SR)
    for i, (t, _o, d, m, v, sl) in enumerate(raw):
        if i + 1 < len(raw) and raw[i + 1][0] - t < 0.004:
            continue                                    # same instant: the later entry wins
        s = int(round(t * SR))
        e = int(round((t + d) * SR))
        if s >= n_phrase and not (sl and ev and s - ev[-1][1] <= tie):
            break                                       # beyond the bar line and not tied: next phrase
        ev.append([s, max(e, s + 192), m, v, sl])
    for i in range(len(ev) - 1):
        ev[i][1] = min(ev[i][1], ev[i + 1][0])
    return ev, ctx


def _groups(ev, ctx):
    """Split the notes into attack groups: a detached note plus the slide notes tied to it."""
    groups: list[dict] = []
    tie = int(_TIE_GAP * SR)
    last_pitch = ctx
    for s, e, m, v, sl in ev:
        if sl and groups and s - groups[-1]["e"] <= tie:
            g = groups[-1]
            g["notes"][-1][1] = s                       # hold the previous note up to this one
            g["notes"].append([s, e, m, v])
            g["e"] = e
        elif sl and last_pitch is not None:
            groups.append({"s": s, "e": e, "notes": [[s, e, m, v]], "soft": True, "src": last_pitch})
        else:
            groups.append({"s": s, "e": e, "notes": [[s, e, m, v]], "soft": False, "src": None})
        last_pitch = m
    return groups


def _glide_time(glide: float) -> float:
    return 0.015 * (0.7 / 0.015) ** glide


def _pitch_gain(p: np.ndarray) -> np.ndarray:
    """Level against pitch: flat up to A2 (midi 45), -3 dB per octave above. The corner is a soft
    knee one semitone wide (-0.17 dB at A2, under 0.01 dB from E2 down), because a hard corner
    crossed by a fast slide is a kink in the envelope (it measured -52 dB above 2 kHz)."""
    g = np.ones(len(p))
    hi = p > 33.0
    if np.any(hi):
        g[hi] = np.exp2(np.logaddexp(0.0, p[hi] - 45.0) * (-1.0 / 24.0))
    return g


# ----------------------------------------------------------------------------- voice plan (oscillator patches)

class _Plan:
    """Control curves of one line: level, pitch, time since the last attack, velocity."""
    __slots__ = ("n", "amp", "pitch", "tso", "vel", "starts", "soft", "v0", "rnd", "seglen")

    def rep(self, values) -> np.ndarray:
        """Per-group values -> per-sample array (held from each group's start to the next)."""
        return np.repeat(np.asarray(values, dtype=np.float64), self.seglen)


def _hz(p: float, tune: float) -> float:
    return 440.0 * 2.0 ** ((p + tune / 100.0 - 69.0) / 12.0)


def _choke(seg: np.ndarray, mm: int, f_hz: float) -> None:
    """Silence ``seg`` from index ``mm`` on (in place): raised-cosine fade over the last 1.5 periods
    of the sounding pitch before it, 9 .. 32 ms, at most 45 % of what is there. The spectrum of a
    raised-cosine edge of length T on a tone f is ``cos(pi f T) / (1 - 4 f^2 T^2)`` times that of
    a hard cut: zero at f T = 1.5, whatever the phase (no thump), and -30 dB for the 2nd harmonic."""
    gl = int(min(max(1.5 * SR / f_hz, 0.009 * SR), 0.032 * SR, 0.45 * mm))
    gl = max(1, min(gl, mm))
    seg[mm:] = 0.0
    seg[mm - gl:mm] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, gl + 1) / gl)


def _plan(groups, n_phrase: int, env: dict, glide: float, rng, tune: float) -> _Plan:
    """Build the control curves. ``env``: att (s at vel 1, s at vel 0.3; with ``per`` the attack
    lasts ``per`` periods of the note, clipped to that range), ov_db, ov_tau, slope (dB/s), rel (s),
    tail (s).

    Every attack group starts from exact silence (the oscillators restart at phase 0 there): a
    voice that still sounds is choked just before the next attack, and at the bar line unless the
    last note is written across it."""
    ng = len(groups)
    rnd = np.clip(rng.standard_normal((ng, 8)), -2.0, 2.0)
    cross = groups[-1]["e"] > n_phrase + _EDGE
    n = (groups[-1]["e"] + int(env["tail"] * SR)) if cross else (n_phrase + int(_RING * SR))
    amp = np.zeros(n)
    pit = np.empty(n)
    tso = np.full(n, 30.0)
    vel = np.empty(n)
    glide_n = max(1, int(glide * SR))
    t_fast, t_slow = env["att"]
    per = env["per"]
    slope = env["slope"] / 20.0
    lev = lambda v: (v / 0.8) ** 1.25
    first = groups[0]
    cur_p = first["src"] if first["src"] is not None else first["notes"][0][2]
    pos = 0
    for gi, g in enumerate(groups):
        s = g["s"]
        last = gi + 1 == ng
        s2 = n if last else groups[gi + 1]["s"]
        m = s2 - s
        notes = g["notes"]
        soft = g["soft"]
        v0 = notes[0][3]
        if pos < s:
            pit[pos:s] = cur_p
            vel[pos:s] = v0
        # ---- pitch and level targets, note by note
        plev = np.empty(m)
        vv = np.empty(m)
        for j, (sj, ej, mj, vj) in enumerate(notes):
            a = sj - s
            b = (notes[j + 1][0] - s) if j + 1 < len(notes) else m
            pit[sj:s + b] = mj
            plev[a:b] = lev(vj)
            vv[a:b] = vj
            if j > 0 or soft:
                p_from = cur_p if j == 0 else pit[sj - 1]
                k = max(1, min(glide_n, ej - sj, b - a))
                pit[sj:sj + k] = p_from + (mj - p_from) * (np.arange(1, k + 1) / k)
            if j > 0:
                kr = max(1, min(int(0.03 * SR), b - a))
                c = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, kr + 1) / kr)
                plev[a:a + kr] = plev[a - 1] + (lev(vj) - plev[a - 1]) * c
                vv[a:a + kr] = vv[a - 1] + (vj - vv[a - 1]) * c
        vel[s:s2] = vv
        cur_p = pit[s2 - 1]
        # ---- envelope: attack from silence, overshoot, sustain slope
        if per > 0.0:
            ta = min(t_slow, max(t_fast, per / _hz(notes[0][2], tune)))
        else:
            vq = min(1.0, max(0.0, (v0 - 0.3) / 0.7))
            ta = (t_slow + (t_fast - t_slow) * vq) * (1.0 + 0.08 * rnd[gi, 0])
        ov = 0.0 if soft else db2lin(env["ov_db"] * (0.55 + 0.55 * v0)) - 1.0
        if soft:
            ta *= 1.8
        na = max(8, int(ta * SR))
        i = np.arange(m)
        tb = np.maximum(i - na, 0) / SR
        seg = plev * np.power(10.0, -slope * tb)
        if ov > 0.0:
            seg *= 1.0 + ov * np.exp(-tb / env["ov_tau"])
        k = min(na, m)
        ppk = float(seg[na]) if na < m else float(plev[0] * (1.0 + ov))
        seg[:k] = ppk * (0.5 - 0.5 * np.cos(np.pi * i[:k] / na))
        # ---- note end (a note shorter than its attack still completes the attack)
        ne = min(g["e"], n) - s
        if ne < na:
            ne = min(na, m)
        if ne < m:
            seg[ne:] = float(seg[ne - 1]) * np.exp(np.arange(1, m - ne + 1) * (-1.0 / (env["rel"] * SR)))
        # ---- silence before the next attack / at the bar line
        lim = n_phrase if (last and not cross) else (None if last else s2)
        if lim is not None:
            _choke(seg, lim - s, _hz(float(pit[lim - 1]), tune))
        amp[s:s2] = seg
        if not soft:
            tso[s:s2] = i / SR
        pos = s2
    amp *= _pitch_gain(pit)
    pl = _Plan()
    pl.n, pl.amp, pl.pitch, pl.tso, pl.vel = n, amp, pit, tso, vel
    pl.starts = [g["s"] for g in groups]
    pl.soft = [g["soft"] for g in groups]
    pl.v0 = [g["notes"][0][3] for g in groups]
    pl.rnd = rnd
    seglen = np.diff(np.asarray(pl.starts + [n]))
    seglen[0] += pl.starts[0]
    pl.seglen = seglen
    return pl


def _wow(n: int, age: float, seed: int, dur: float):
    """Tape wow in semitones (None when off): +-2 cents * age at 0.47 and 1.13 Hz, running on the
    absolute time ``seed * dur + t`` so that phrases numbered by ``seed`` continue each other."""
    if age <= 0.02:
        return None
    hop = 256
    t = (seed % 4096) * dur + np.arange(0, n + hop, hop) / SR
    w = (0.02 * age) * (0.7 * np.sin(TAU * 0.47 * t + 0.6) + 0.3 * np.sin(TAU * 1.13 * t + 2.0))
    return np.interp(np.arange(n), np.arange(0, n + hop, hop), w)


def _phase(pl: _Plan, tune: float, drop=None, wow=None):
    """Running phase in cycles and frequency in Hz. The phase restarts at 0 (rising zero crossing)
    at every attack group: the level is exactly zero there, and every onset is the same."""
    p = pl.pitch + (tune / 100.0 - 69.0)
    if drop is not None:
        p = p + drop
    if wow is not None:
        p = p + wow
    f = 440.0 * np.exp2(p / 12.0)
    ph = np.empty(pl.n)
    ph[0] = 0.0
    np.cumsum(f[:-1] * (1.0 / SR), out=ph[1:])
    for k, s in enumerate(pl.starts):
        if s > 0:
            e = pl.starts[k + 1] if k + 1 < len(pl.starts) else pl.n
            ph[s:e] -= ph[s]
    return ph, f


def _sat(x: np.ndarray, g: float, bias: float = 0.0) -> np.ndarray:
    """tanh stage with unity small-signal gain: (tanh(g x + b) - tanh b) / (g (1 - tanh^2 b))."""
    if bias:
        tb = math.tanh(bias)
        return (np.tanh(g * x + bias) - tb) / (g * (1.0 - tb * tb))
    return np.tanh(g * x) / g


def _df(u: float, bias: float = 0.0) -> float:
    """Describing function of ``_sat``: gain of the fundamental for a sine of peak drive ``u``."""
    if u < 1e-4:
        return 1.0
    th = TAU * (np.arange(256) + 0.5) / 256.0
    s = np.sin(th)
    tb = math.tanh(bias)
    y = (np.tanh(u * s + bias) - tb) / (1.0 - tb * tb)
    return float(2.0 * np.mean(y * s) / u)


_PULSES: dict = {}


def _pulse(width_ms: float, fc: float) -> np.ndarray:
    """Hann pulse of ``width_ms`` through a 2-pole low-pass at ``fc`` (peak 1): a band-limited click."""
    key = (round(width_ms, 3), round(fc, 1))
    p = _PULSES.get(key)
    if p is None:
        n = 1536
        w = max(4, int(width_ms * 0.001 * SR))
        x = np.zeros(n)
        x[:w] = 0.5 - 0.5 * np.cos(TAU * np.arange(w) / w)
        p = eq(x, [("lp", fc, 0.6), ("hp1", 30.0)], tail=0.1)
        p /= np.max(np.abs(p)) + 1e-30
        p[-256:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(256) / 256)
        if len(_PULSES) > 64:
            _PULSES.clear()
        _PULSES[key] = p
    return p


def _clicks(pl: _Plan, shape: np.ndarray, gains) -> np.ndarray:
    out = np.zeros(pl.n)
    for s, soft, g in zip(pl.starts, pl.soft, gains):
        if not soft and g > 0.0:
            core.mix_into(out, shape, s, float(g))
    return out


def _env(att, ov_db, ov_tau, slope, rel, per: float = 0.0) -> dict:
    return {"att": att, "per": per, "ov_db": ov_db, "ov_tau": ov_tau, "slope": slope, "rel": rel,
            "tail": min(1.2, 9.5 * rel + 0.06)}


# ----------------------------------------------------------------------------- key tracking of the lowest notes

_OCT_TOP, _OCT_SPAN = 33.0, 3.0          # the octave comes in under A1 and is all there from F#1 down
_OCT_DB, _OCT_TRIM_DB = -6.0, -2.0       # ... this far under the note's level, and the fundamental this far down
_OCT_LOW_DB = -3.0                       # macro ``low`` at 1: the fundamental this much further down


def _octave(pl: _Plan, amount: float, low: float = 0.0):
    """Macros ``octave`` and ``low``: per sample, (gain of the fundamental, level of the octave above it), or None
    when no note of the line lies under A1."""
    if amount <= 0.0:
        return None
    d = np.clip((_OCT_TOP - pl.pitch) * (amount / _OCT_SPAN), 0.0, amount)
    if not np.any(d > 0.0):
        return None
    return np.power(10.0, ((_OCT_TRIM_DB + _OCT_LOW_DB * low) / 20.0) * d), db2lin(_OCT_DB) * d


# ----------------------------------------------------------------------------- sub

def _v_sub(groups, n_phrase, m, tune, rng, dur, seed):
    punch = m["punch"]
    env = _env((0.015, 0.032), 2.0 * punch, 0.08, 24.0 * (0.9 / 24.0) ** m["decay"], 0.050, per=1.5)
    pl = _plan(groups, n_phrase, env, _glide_time(m["glide"]), rng, tune)
    drop = None
    if punch > 0.0:
        d1 = pl.rep([7.0 * punch * (0.5 + 0.6 * v) * (1.0 + 0.06 * r) for v, r in zip(pl.v0, pl.rnd[:, 1])])
        drop = d1 * np.exp(-pl.tso / 0.007)
    ph, _f = _phase(pl, tune, drop, wow=_wow(pl.n, m["age"], seed, dur))
    th = TAU * ph
    # fixed waveshape: 2nd harmonic in cosine phase (asymmetry), 3rd flattening the peaks
    hv = np.power(10.0, 0.4 * (pl.vel - 0.8))                     # 8 dB per unit of velocity
    a2 = db2lin(-40.0 + 20.0 * m["tone"] + 10.0 * m["warmth"])
    a3 = db2lin(-30.0 + 15.0 * m["tone"])
    y = np.sin(th) + hv * (a3 * np.sin(3.0 * th) - a2 * np.cos(2.0 * th))
    ko = _octave(pl, m["octave"], m["low"])
    if ko is not None:
        y += (ko[0] - 1.0) * np.sin(th) + ko[1] * np.cos(2.0 * th)
    y *= pl.amp
    if m["drive"] > 0.0:
        g = 0.3 + 1.7 * m["drive"]
        y = _sat(y, g, 0.12) / _df(g * 0.75, 0.12)
    return y


# ----------------------------------------------------------------------------- sub808

def _v_sub808(groups, n_phrase, m, tune, rng, dur, seed):
    punch = m["punch"]
    env = _env((0.005, 0.011), 3.0 * punch, 0.06, 32.0 * (1.85 / 32.0) ** m["decay"], 0.070)
    pl = _plan(groups, n_phrase, env, _glide_time(m["glide"]), rng, tune)
    if punch <= 0.5:
        d1, tau1 = 1.2 + 17.6 * punch, 0.008
    else:
        d1, tau1 = 10.0 + 14.0 * (punch - 0.5), 0.008 + 0.020 * (punch - 0.5)
    d2 = 0.15 + 0.5 * punch
    acc = pl.rep([(0.6 + 0.5 * v) * (1.0 + 0.07 * r) for v, r in zip(pl.v0, pl.rnd[:, 1])])   # accent
    drop = acc * (d1 * np.exp(-pl.tso / tau1) + d2 * np.exp(-pl.tso / 0.030))
    ph, _f = _phase(pl, tune, drop, wow=_wow(pl.n, m["age"], seed, dur))
    th = TAU * ph
    y = np.sin(th)
    ko = _octave(pl, m["octave"], m["low"])
    if ko is not None:
        y = ko[0] * y + ko[1] * np.cos(2.0 * th)        # on the note's phase, so it follows the pitch drop
    x = pl.amp * y
    # trigger pulse through the tone control
    shape = _pulse(1.5, 250.0 * 2.0 ** (3.6 * m["tone"]))
    x += _clicks(pl, shape, [(0.10 + 0.22 * punch) * (v / 0.8) ** 1.5 * db2lin(1.5 * r)
                             for v, r in zip(pl.v0, pl.rnd[:, 2])])
    g = 0.3 * 10.0 ** m["drive"]
    return _sat(x, g, 0.03) / _df(g * 0.72, 0.03)


# ----------------------------------------------------------------------------- deep

def _v_deep(groups, n_phrase, m, tune, rng, dur, seed):
    punch = m["punch"]
    env = _env((0.004, 0.012), 2.5 * punch, 0.09, 20.0 * (0.6 / 20.0) ** m["decay"], 0.065, per=0.5)
    pl = _plan(groups, n_phrase, env, _glide_time(m["glide"]), rng, tune)
    vs = pl.rep([(0.4 + 0.75 * v) * (1.0 + 0.06 * r) for v, r in zip(pl.v0, pl.rnd[:, 1])])
    drop = (3.0 * punch) * vs * np.exp(-pl.tso / 0.006)
    ph, _f = _phase(pl, tune, drop, wow=_wow(pl.n, m["age"], seed, dur))
    th = TAU * ph
    # triangle family: odd harmonics k^-q through a key-tracked 12 dB/oct low-pass at r * f0
    bw = np.exp(-pl.tso / 0.030)
    r = (2.2 + 7.0 * m["tone"]) * (1.0 + (1.5 + 3.0 * punch) * vs * bw)
    q = 2.0 - 0.8 * punch * np.minimum(vs, 1.2) * np.exp(-pl.tso / 0.045)
    r4 = r ** -4
    lnk_q = -q
    y = np.sin(th)                                                  # fundamental: exactly 1
    g1 = np.sqrt(1.0 + r4)
    sign = -1.0
    for k in (3, 5, 7, 9, 11, 13, 15):
        gk = np.exp(lnk_q * math.log(k)) * g1 / np.sqrt(1.0 + (k ** 4) * r4)
        y += sign * gk * np.sin(k * th)
        sign = -sign
    ko = _octave(pl, m["octave"], m["low"])
    if ko is not None:
        y += (ko[0] - 1.0) * np.sin(th)
    x = pl.amp * y
    shape = _pulse(1.0, 1100.0 * 2.0 ** (1.2 * (m["tone"] - 0.5)))
    x += _clicks(pl, shape, [(0.05 + 0.16 * punch) * (v / 0.8) ** 1.6 * db2lin(1.5 * rr)
                             for v, rr in zip(pl.v0, pl.rnd[:, 2])])
    # single-ended stage: a pure square term adds 2nd harmonic in proportion to the level and leaves
    # the odd (triangle) harmonics alone; tanh would cancel the triangle's 3rd and make a sine of it
    # (its mean, beta * power of the wave, is taken out here instead of leaving a thump to the high-pass)
    pw = 0.5 * (1.0 + sum(k ** -4.0 / (1.0 + (k / 5.0) ** 4) for k in (3, 5, 7)))
    b = 0.04 + 0.30 * m["drive"]
    y = x + b * (np.square(x) - pw * np.square(pl.amp))
    if ko is not None:
        # the octave comes in behind the stage, which would mix it into the fundamental and the 3rd; the
        # fundamental given way has less power to take out
        y += pl.amp * ko[1] * np.cos(2.0 * th) + (0.5 * b) * (1.0 - np.square(ko[0])) * np.square(pl.amp)
    return y


# ----------------------------------------------------------------------------- fm

_FM_TAB: dict = {}
_FM_I1, _FM_I2 = (9.0, 181), (6.0, 61)


def _fm_fund(i1: np.ndarray, i2: np.ndarray):
    """Fundamental coefficient and mean (DC) of sin(x + i1 cos x + i2 sin 4x), bilinear table
    lookup. The wave is symmetric about x = pi / 2, so its fundamental is a pure sine term."""
    tabs = _FM_TAB.get("t")
    if tabs is None:
        th = TAU * np.arange(128) / 128.0
        g1 = np.linspace(0.0, _FM_I1[0], _FM_I1[1])
        g2 = np.linspace(0.0, _FM_I2[0], _FM_I2[1])
        c = np.sin(th[None, None, :] + g1[:, None, None] * np.cos(th)[None, None, :]
                   + g2[None, :, None] * np.sin(4.0 * th)[None, None, :])
        tabs = (2.0 * np.mean(c * np.sin(th)[None, None, :], axis=2), np.mean(c, axis=2))
        _FM_TAB["t"] = tabs
    x = np.clip(i1 * ((_FM_I1[1] - 1) / _FM_I1[0]), 0.0, _FM_I1[1] - 1.001)
    y = np.clip(i2 * ((_FM_I2[1] - 1) / _FM_I2[0]), 0.0, _FM_I2[1] - 1.001)
    xi = x.astype(np.int64)
    yi = y.astype(np.int64)
    xf = x - xi
    yf = y - yi
    return tuple((t[xi, yi] * (1.0 - xf) + t[xi + 1, yi] * xf) * (1.0 - yf)
                 + (t[xi, yi + 1] * (1.0 - xf) + t[xi + 1, yi + 1] * xf) * yf for t in tabs)


def _v_fm(groups, n_phrase, m, tune, rng, dur, seed):
    punch = m["punch"]
    env = _env((0.004, 0.010), 2.0 * punch, 0.07, 24.0 * (1.0 / 24.0) ** m["decay"], 0.055, per=0.5)
    pl = _plan(groups, n_phrase, env, _glide_time(m["glide"]), rng, tune)
    ph, f = _phase(pl, tune, wow=_wow(pl.n, m["age"], seed, dur))
    th = TAU * ph
    s1 = np.sin(th)
    # modulation indices: velocity and key scaling as on a DX (softer / higher = rounder)
    ks = np.clip((55.0 / f) ** 0.35, 0.5, 1.35) * (0.45 + 0.7 * pl.vel)
    kv = pl.rep([1.0 + 0.05 * r for r in pl.rnd[:, 1]])
    tau_k = (0.030 + 0.050 * punch) / 2.303
    tone = m["tone"]
    i_s = (0.35 + 0.9 * tone + 1.3 * tone * tone) * (0.6 + 0.4 * np.exp(-pl.tso / 0.45))
    i1 = np.minimum(ks * (i_s + kv * (1.0 + 3.6 * punch) * np.exp(-pl.tso / tau_k)), _FM_I1[0])
    i2 = np.minimum(ks * kv * (1.0 + 3.0 * punch) * (0.6 + 0.8 * tone) * np.exp(-pl.tso / (0.8 * tau_k)), _FM_I2[0])
    # modulators in cosine / sine phase: the fundamental of the modulated carrier stays a sine
    # (so one table compensates it) and the peaks stay 2-3 dB lower than with a sine modulator
    c = np.sin(th + i1 * np.cos(th) + i2 * np.sin(4.0 * th))
    a = 0.6 + 0.3 * tone
    hop = 16
    xg = np.arange(0, pl.n, hop)
    xi = np.arange(pl.n)
    a1, dc = _fm_fund(i1[::hop], i2[::hop])
    y = (1.0 - a * np.interp(xi, xg, a1)) * s1 + a * (c - np.interp(xi, xg, dc))   # fundamental: exactly 1, no DC
    ko = _octave(pl, m["octave"], m["low"])
    if ko is not None:
        # in cosine phase the octave adds to the carrier's own 2nd harmonic (+cos 2x under a cosine modulator),
        # and the note peaks lower than with it in sine phase
        y += (ko[0] - 1.0) * s1 + ko[1] * np.cos(2.0 * th)
    x = pl.amp * y
    g = 0.25 + 1.0 * m["drive"]
    return _sat(x, g, 0.05) / _df(g * 0.75, 0.05)


# ----------------------------------------------------------------------------- reese

def _wander(n: int, rng, period: float, depth: float) -> np.ndarray:
    """Slow random curve (cosine-interpolated random points every ``period`` s), about +-depth."""
    hop = 256
    xg = np.arange(0, n + hop, hop)
    k = int(n / (period * SR)) + 4
    pts = np.clip(rng.standard_normal(k), -2.0, 2.0) * (0.5 * depth)
    x = xg / (period * SR) + rng.random()
    i = x.astype(np.int64)
    u = 0.5 - 0.5 * np.cos(np.pi * (x - i))
    return np.interp(np.arange(n), xg, pts[i] * (1.0 - u) + pts[i + 1] * u)


def _xover_hi(x: np.ndarray, f_lo: float = 150.0, f_hi: float = 215.0, up: int = 1) -> np.ndarray:
    """Zero-phase high band: nothing below ``f_lo``, everything above ``f_hi`` (raised cosine in
    log-frequency between). ``x - _xover_hi(x)`` is the complementary low band. With ``up`` = 2
    the input is at SR / 2 and the result comes back at SR (the spectrum is zero-padded), twice
    as long."""
    n = x.shape[-1]
    sr = SR // up
    pad = int(0.08 * sr)
    nfft = core.fast_len(n + 2 * pad)
    xp = np.zeros(x.shape[:-1] + (nfft,))
    xp[..., pad:pad + n] = x
    k = min(n // 2, int(0.003 * sr))
    if k > 1:
        w = 0.5 - 0.5 * np.cos(np.pi * (np.arange(k) + 0.5) / k)
        xp[..., pad:pad + k] *= w
        xp[..., pad + n - k:pad + n] *= w[::-1]
    f = np.maximum(np.fft.rfftfreq(nfft, 1.0 / sr), 1e-3)
    u = np.clip(np.log(f / f_lo) / math.log(f_hi / f_lo), 0.0, 1.0)
    sp = np.fft.rfft(xp, axis=-1) * (0.5 - 0.5 * np.cos(np.pi * u))
    if up == 1:
        return np.fft.irfft(sp, nfft, axis=-1)[..., pad:pad + n]
    big = np.zeros(sp.shape[:-1] + (up * nfft // 2 + 1,), dtype=np.complex128)
    big[..., :sp.shape[-1]] = sp
    if nfft % 2 == 0:
        big[..., nfft // 2] *= 0.5
    return np.fft.irfft(big, up * nfft, axis=-1)[..., up * pad:up * (pad + n)] * float(up)


_STEADY: dict = {}


def _steady_saw(ph: np.ndarray) -> np.ndarray:
    """Harmonics 2..40 of a rising saw (2/pi * (-1)^(k+1) / k), phase-locked to sin(2 pi ph)."""
    tab = _STEADY.get("t")
    if tab is None:
        size = 4096
        x = TAU * np.arange(size + 1) / size
        tab = np.zeros(size + 1)
        for k in range(2, 41):
            tab += ((2.0 / np.pi) * (1.0 if k % 2 else -1.0) / k) * np.sin(k * x)
        _STEADY["t"] = tab
    x = (ph - np.floor(ph)) * (len(tab) - 1)
    i = x.astype(np.int64)
    fr = x - i
    return tab[i] * (1.0 - fr) + tab[i + 1] * fr


_REESE_HALF_MAX = 3500.0          # Hz: up to this highest possible cutoff the saw stack runs at SR / 2


def _v_reese(groups, n_phrase, m, tune, rng, dur, seed):
    punch = m["punch"]
    env = _env((0.008, 0.022), 0.0, 0.1, 20.0 * (0.4 / 20.0) ** m["decay"], 0.060)
    pl = _plan(groups, n_phrase, env, _glide_time(m["glide"]), rng, tune)
    n = pl.n
    ph, f = _phase(pl, tune, None, wow=_wow(n, m["age"], seed, dur))
    mo = m["motion"]
    # --- processing rate of the saw stack. Below a cutoff of 3.5 kHz nothing of the filtered stack
    # reaches 12 kHz, so saws, filter, drive and notch run at 24 kHz and the crossover FFT brings
    # the result back to 48 kHz: the same sound for two thirds of the work. The choice depends on
    # the highest cutoff the macros and notes allow (LFO at its top), not on where the LFO happens to be.
    fc_ref = 140.0 * 2.0 ** (4.2 * m["tone"])
    top = fc_ref * (float(f.max()) / 55.0) ** 0.4 * 2.0 ** (
        1.2 * (float(pl.vel.max()) - 0.8) + 1.3 * mo + 1.6 * punch * (0.5 + 0.9 * max(pl.v0)))
    ds = 2 if top <= _REESE_HALF_MAX else 1
    sr = SR // ds
    nr = (n + ds - 1) // ds
    blk = 64                                                         # filter block at the processing rate
    hop = blk * ds
    # --- three free-running saws: two detuned sides (panned), a weaker centre
    d = 3.0 + 30.0 * m["detune"] ** 1.5
    saw = wavetable("saw")
    fr = f if ds == 1 else f[::ds] * float(ds)                       # the oscillator steps ds samples at a time
    # Above 150 Hz a note's fundamental lies in the band the saws keep, where the three detuned
    # fundamentals would beat against the steady sine (and cancel it now and then): from 135 Hz
    # they are taken out of the saws (completely from 175 Hz), the sine alone carries the fundamental.
    wf = np.clip((f[::ds] - 135.0) / 40.0, 0.0, 1.0) if float(f.max()) > 135.0 else None
    voices = []
    for o in (-d, 0.93 * d, 0.06 * d):
        cents = o + _wander(n, rng, 0.9, 1.6)[::ds]
        fv = fr * np.exp2(cents / 1200.0)
        p0 = float(rng.random())
        v = saw.render(fv, nr, p0)
        if wf is not None:
            pv = np.empty(nr)
            pv[0] = 0.0
            np.cumsum(fv[:-1] * (1.0 / SR), out=pv[1:])
            v += (2.0 / np.pi) * wf * np.sin(TAU * (pv + p0))        # the saw's fundamental is -(2 / pi) sin
        voices.append(v)
    gl, gr = core.pan_gains(-0.85 * m["width"])
    cg = 0.5
    stack = np.stack([gl * voices[0] + gr * voices[1] + (cg * 0.7071) * voices[2],
                      gr * voices[0] + gl * voices[1] + (cg * 0.7071) * voices[2]])
    stack *= 1.4142                                                  # centre gain 1 per side voice
    # --- control curves once per filter block; the LFOs run on absolute time seed * dur + t
    ib = np.minimum(np.arange((n + hop - 1) // hop) * hop + hop // 2, n - 1)
    t = (seed % 4096) * dur + ib / SR
    l1 = 0.62 * np.sin(TAU * 0.131 * t) + 0.38 * np.sin(TAU * 0.317 * t + 1.3)
    l2 = 0.6 * np.sin(TAU * 0.089 * t + 2.1) + 0.4 * np.sin(TAU * 0.211 * t + 0.4)
    bite = pl.rep([punch * (0.5 + 0.9 * v) for v in pl.v0])[ib] * np.exp(-pl.tso[ib] / 0.12)
    fc0 = fc_ref * (f[ib] / 55.0) ** 0.4
    fc = fc0 * np.exp2(1.2 * (pl.vel[ib] - 0.8) + 1.3 * mo * l1 + 1.6 * bite)
    fc = np.repeat(np.clip(fc, 110.0, 9000.0), blk)[:nr]
    # --- 24 dB/oct low-pass (two 2-pole sections, resonance 0.22) -> drive -> moving notch (the
    # hole the drive cannot fill again)
    stack = svf_tv(stack, fc, 0.5412, "lp", block=blk, sr=sr)
    stack = svf_tv(stack, fc, 1.3066 * (1.0 + 6.0 * 0.22 ** 2), "lp", block=blk, sr=sr)
    g = 0.45 * 10.0 ** (m["drive"] + 0.2 * m["age"])               # "age" drives the saws, not the sub
    stack = _sat(stack * 0.55, g) * (1.0 / (0.55 * _df(g * 0.45)))
    if mo > 0.0:
        fn = np.repeat(np.clip(fc0 * np.exp2(-0.2 + 1.3 * l2), 170.0, 6000.0), blk)[:nr]
        a = min(1.0, 1.6 * mo)
        stack = (1.0 - a) * stack + a * svf_tv(stack, fn, 2.5, "notch", block=blk, sr=sr)
    hi = _xover_hi(stack, up=ds)[..., :n]
    # --- steady mono low layer: sine at the fundamental, non-beating saw harmonics below 150 Hz
    st = _steady_saw(ph) * math.sqrt(2.0 + cg * cg)
    low = st - _xover_hi(st)
    sub = np.sin(TAU * ph)
    up = np.clip(np.log2(f / 110.0), 0.0, 1.0)                       # sub-octave above A2
    if float(up.max()) > 0.0:
        sub = sub + 0.6 * up * np.sin(np.pi * ph)
    ko = _octave(pl, m["octave"], m["low"])
    if ko is not None:
        # the lowest notes: the sine gives way note by note as the other patches' fundamental does; the octave
        # above it is there already, the steady saw's 2nd harmonic below the crossover
        sub = ko[0] * sub
    body = m["body"]                     # the saws below and above the crossover against the sine (1: as they are)
    y = ((sub + body * low)[None, :] + (1.4 * body) * hi) * pl.amp[None, :]
    # the envelope spreads a little of the side signal below the crossover again: remove it
    side = 0.5 * (y[0] - y[1])
    side -= _xover_hi(side)
    k = min(n, int(0.003 * SR))               # the zero-phase filter rings ahead of a note at 0: start from zero
    side[:k] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    y[0] -= side
    y[1] += side
    return y


# ----------------------------------------------------------------------------- upright

_STRINGS = (28.0, 33.0, 38.0, 43.0)                                  # E1 A1 D2 G2
_STIFF = (1.2e-4, 0.9e-4, 0.7e-4, 0.55e-4)                           # inharmonicity B, open string
# body resonances: (Hz, Q, signed gain). Neighbours have opposite signs, so their skirts add up
# between the peaks (no anti-resonance notches): a ripple of a few dB around a plateau.
_BODY = ((62.0, 8.0, 0.50), (104.0, 13.0, -1.0), (132.0, 11.0, 0.50), (163.0, 11.0, -0.85),
         (212.0, 10.0, 0.70), (265.0, 9.0, -0.80), (335.0, 8.0, 0.62), (415.0, 7.0, -0.66),
         (520.0, 6.0, 0.60), (650.0, 6.0, -0.52), (830.0, 5.0, 0.42), (1080.0, 5.0, -0.34),
         (1450.0, 4.0, 0.26), (2000.0, 4.0, -0.20), (2750.0, 3.5, 0.15), (3700.0, 3.0, -0.10))


_BODY_H: dict = {}
_UP_THR, _UP_RATIO = 0.15, -0.55      # recording compressor: 2.2 : 1 above 0.15 of full level


def _body(f: np.ndarray) -> np.ndarray:
    """Bridge force -> radiated sound: parallel resonances (no direct path), 48 Hz .. 5 kHz.
    Evaluated up to 9 kHz only (nothing reaches it above) and cached per frequency grid."""
    f = np.atleast_1d(f)
    key = (len(f), float(f[-1]))
    h = _BODY_H.get(key)
    if h is None:
        k = int(np.searchsorted(f, 9000.0))
        fl = f[:k]
        hl = np.zeros(k, dtype=np.complex128)
        for fc, q, g in _BODY:
            hl += g * h_bp2(fl, fc, q)
        hl *= h_lp2(fl, 5000.0, 0.7) * h_hp2(fl, 48.0, 0.8)
        hl *= np.clip((9000.0 - fl) / 2000.0, 0.0, 1.0)
        h = np.zeros(len(f), dtype=np.complex128)
        h[:k] = hl
        if len(_BODY_H) >= 4:
            _BODY_H.clear()
        _BODY_H[key] = h
    return h


def _v_upright(groups, n_phrase, m, tune, rng, dur, seed):
    ng = len(groups)
    glide_n = max(1, int(_glide_time(m["glide"]) * SR))
    punch, tone, air, drive = m["punch"], m["tone"], m["air"], m["drive"]
    rel_n = int(0.40 * SR)
    cross = groups[-1]["e"] > n_phrase + _EDGE
    n = (groups[-1]["e"] + rel_n if cross else n_phrase) + int(0.3 * SR)
    wow = _wow(n, m["age"], seed, dur)
    xf = np.zeros(n)                      # fundamental (bypasses the body)
    xh = np.zeros(n)                      # harmonics, thump and growl (through the body)
    nz = np.zeros(n)                      # finger noise (band-limited, through the body)
    t0 = 3.6 * 2.0 ** (1.5 * (m["decay"] - 0.5))
    b_ref = 0.55
    last_p = groups[0]["src"] if groups[0]["src"] is not None else groups[0]["notes"][0][2]
    for gi, g in enumerate(groups):
        r = np.clip(rng.standard_normal(8), -2.0, 2.0)
        u = rng.random(4)
        s = g["s"]
        notes = g["notes"]
        m0, v0 = notes[0][2], notes[0][3]
        # the string is stopped before the next pluck and at the bar line (finger on the string)
        last = gi + 1 == ng
        lim = n_phrase if (last and not cross) else (None if last else groups[gi + 1]["s"])
        ne = (g["e"] if lim is None else min(g["e"], lim)) - s
        ml = min(n - s, ne + rel_n) if lim is None else min(lim - s, ne + rel_n)
        tt = np.arange(ml) / SR
        # ---- pitch: notes, slides, scoop from below, tension sharpening, delayed vibrato
        pc = np.empty(ml)
        cur = last_p
        for j, (sj, ej, mj, vj) in enumerate(notes):
            a = sj - s
            if a >= ml:
                break
            pc[a:] = mj
            if j > 0 or g["soft"]:
                k = max(1, min(glide_n, ej - sj, ml - a))
                p_from = cur if j == 0 else pc[a - 1]
                pc[a:a + k] = p_from + (mj - p_from) * (np.arange(1, k + 1) / k)
        last_p = notes[-1][2]
        if not g["soft"]:
            scoop = 0.30 * (0.6 + 0.8 * u[0]) * (0.6 + 0.8 * m["glide"])
            pc -= scoop * np.exp(-tt / 0.022)
            pc += (0.10 * v0 * v0) * np.exp(-tt / 0.055)
        if m["motion"] > 0.0 and ne > int(0.45 * SR):
            vib = 0.08 * m["motion"] * np.clip((tt - 0.25) / 0.30, 0.0, 1.0)
            pc += vib * np.sin(TAU * (5.2 + 0.4 * r[0]) * tt + TAU * u[1])
        if wow is not None:
            pc += wow[s:s + ml]
        f = 440.0 * np.exp2((pc + (tune / 100.0 - 69.0)) / 12.0)
        phi = np.empty(ml)
        phi[0] = 0.0
        np.cumsum(f[:-1] * (1.0 / SR), out=phi[1:])
        chk = np.ones(ml)
        if lim is not None and ml == lim - s:
            _choke(chk, ml, float(f[-1]))
        # ---- string: which one, how far up the neck, where it is plucked
        si = max([i for i, o in enumerate(_STRINGS) if o <= m0 + 0.01], default=0)
        open_m = min(_STRINGS[si], m0)
        rho = 2.0 ** (-(m0 - open_m) / 12.0)                          # vibrating / open length
        is_open = abs(m0 - open_m) < 0.01 and len(notes) == 1
        f0 = _hz(m0, tune)
        fmax = _hz(max(nn[2] for nn in notes), tune)
        kk = int(max(6, min(64, 5000.0 / fmax)))
        k = np.arange(1, kk + 1, dtype=np.float64)
        bst = _STIFF[si] / (rho * rho)
        mk = k * np.sqrt((1.0 + bst * k * k) / (1.0 + bst))            # partial / fundamental (stiff string)
        fk = mk * f0
        p = float(np.clip((0.24 - 0.10 * tone) * (1.0 + 0.05 * r[1]) / rho, 0.07, 0.42))
        fcf = 800.0 * 2.0 ** (1.4 * (tone - 0.5) + 2.2 * (v0 - 0.8) + 1.4 * (punch - 0.5)) \
            * (f0 / 55.0) ** 0.25 * (1.15 if is_open else 1.0)
        b = np.sin(k * np.pi * p) / k / (1.0 + (fk / fcf) ** 2)
        b *= np.power(10.0, np.clip(rng.standard_normal(kk), -2.0, 2.0) * (1.2 / 20.0))
        b /= b_ref
        t60 = t0 * rho ** 0.4 * (1.25 if is_open else 1.0) / (1.0 + fk / 200.0 + (fk / 900.0) ** 2)
        t60[0] = 0.85 * t0 * min(1.0, (110.0 / f0) ** 0.25)            # fundamental: the same for every note
        sig = LN1000 / t60
        dmp = (1.0 / 0.040) * (1.0 + fk / 300.0)                       # finger damping after the gate
        # second polarisation: slower decay, slow beat against the first (as amplitude: no pitch bias)
        eps = 0.14 + 0.2 * rng.random(kk)
        mu = np.full(kk, 0.6)
        eps[0], mu[0] = 0.12, 0.10
        dfk = (0.25 + 0.5 * rng.random(kk)) * (1.0 + 0.15 * k)
        psi = TAU * rng.random(kk)
        amp_v = (v0 / 0.8) ** 2.3
        # ---- partial envelopes and the compression of the recording chain on a 32-sample grid
        hop = 32
        ngr = ml // hop + 2
        tgr = np.arange(ngr) * (hop / SR)
        gate = np.maximum(tgr - ne / SR, 0.0)
        tcl = np.minimum(tgr, ne / SR)
        env = (1.0 - eps[:, None]) * np.exp(-sig[:, None] * tgr) + eps[:, None] * np.exp(-0.5 * sig[:, None] * tgr) \
            * (1.0 + mu[:, None] * np.cos(TAU * dfk[:, None] * tgr + psi[:, None]))
        env *= np.exp(-dmp[:, None] * gate)
        gc = np.power(np.maximum(amp_v * np.exp(-sig[0] * tcl) / _UP_THR, 1.0), _UP_RATIO)
        gc = 1.0 - (1.0 - gc) * (1.0 - np.exp(-tgr / 0.002))           # 2 ms attack lets the pluck through
        xg = np.arange(ngr) * float(hop)
        xi = np.arange(ml, dtype=np.float64)
        gc = np.interp(xi, xg, gc)
        e1 = np.interp(xi, xg, env[0])
        # ---- fundamental: exact (float64), sine phase, 2-6 ms rise
        yf = e1 * (1.0 - np.exp(-tt / (0.006 - 0.004 * punch))) * np.sin(TAU * phi)
        # ---- harmonics: float32 cosines of k * (wrapped phase) + (stretch) * phase, longest-lived first
        env32 = (env * b[:, None]).astype(np.float32)
        phw = (phi - np.floor(phi)).astype(np.float32)
        ph32 = phi.astype(np.float32)
        kt = (TAU * k).astype(np.float32)
        dt = (TAU * (mk - k)).astype(np.float32)
        frac = np.arange(hop, dtype=np.float32) / np.float32(hop)
        life = np.log(np.maximum(1e4 * np.abs(b) / (np.abs(b).max() + 1e-30), 1.0001)) / (0.5 * sig)
        yh = np.zeros(ml)
        for c0 in range(1, kk, 8):
            sl = slice(c0, min(kk, c0 + 8))
            nc = int(min(ml, max(float(hop), float(life[sl].max()) * SR + 1.0)))
            gcn = (nc + hop - 1) // hop
            e0 = env32[sl, :gcn, None]
            ev = (e0 + (env32[sl, 1:gcn + 1, None] - e0) * frac).reshape(e0.shape[0], gcn * hop)[:, :nc]
            arg = kt[sl, None] * phw[None, :nc] + dt[sl, None] * ph32[None, :nc]
            np.cos(arg, out=arg)
            arg *= ev
            yh[:nc] += arg.sum(axis=0)
        yh -= yh[0] * np.exp(-tt / (0.009 - 0.006 * punch))             # release of the static pull: thump
        # ---- growl ("mwah"): while the swing is large the string grazes the fingerboard once per
        # cycle. A narrow pulse locked to the phase of the fundamental (von Mises pulse: a Gaussian
        # line spectrum, -8.7 dB at 1.1 kHz at first and at 600 Hz when the contact ends, so nothing
        # can alias), chaotic from cycle to cycle (level and timing), as strong as the excess of the
        # swing over a threshold that ``drive`` lowers.
        if drive > 0.0:
            gb = amp_v * e1 - 0.7 * (1.0 - 0.8 * drive)
            nb = int(np.count_nonzero(gb > 0.0))
            if nb > 16 and gb[0] > 0.0:
                nb = int(np.argmax(gb <= 0.0)) if gb[-1] <= 0.0 else ml
                kap0 = float(np.clip(0.5 * (1100.0 / fmax) ** 2, 4.0, 400.0))
                kap = kap0 * (0.3 + 0.7 * np.minimum(gb[:nb] / gb[0], 1.0))        # the contact softens: "mwah"
                cyc = phi[:nb] - (0.22 + 0.04 * r[3])
                ci = np.floor(cyc + 0.5).astype(np.int64)
                ncy = int(ci[-1]) + 2
                ja = 1.0 + 0.45 * np.clip(rng.standard_normal(ncy), -2.0, 2.0)
                jt = 0.012 * np.clip(rng.standard_normal(ncy), -2.0, 2.0)
                cs = np.cos(TAU * (cyc - jt[ci]))
                mean = (1.0 + 0.125 / kap) / np.sqrt(TAU * kap)
                bz = np.exp(kap * (cs - 1.0)) - mean * (1.0 + (2.0 - 1.0 / kap) * cs)   # no DC, no fundamental
                lvl_b = 2.1 * (0.4 + 0.6 * drive) * (kap0 / 200.0) ** 0.25 / amp_v
                yh[:nb] -= lvl_b * ja[ci] * gb[:nb] * (1.0 - np.exp(-tt[:nb] / 0.008)) * bz
        pg = _pitch_gain(pc)
        gain = amp_v * gc * pg * chk
        xf[s:s + ml] += yf * gain
        xh[s:s + ml] += yh * gain
        # ---- finger noise: the pad slipping off the string, the string against the board, slides
        if not g["soft"]:
            nn_ = min(ml, int(0.06 * SR))
            w = rng.standard_normal(int(0.06 * SR))[:nn_]
            tn = np.arange(nn_) / SR
            lvl = db2lin(-25.0 + 14.0 * (air - 0.5) + 9.0 * (v0 - 0.8) + 10.0 * (punch - 0.5) + 1.5 * r[2])
            ne_ = (1.0 - np.exp(-tn / 0.0012)) * (np.exp(-tn / 0.009) + 0.25 * np.exp(-tn / 0.03))
            core.mix_into(nz, w * ne_ * chk[:nn_], s, lvl * amp_v)
        if len(notes) > 1 and air > 0.0:
            rate = np.abs(np.gradient(pc)) * SR                         # semitones per second
            sn = rng.standard_normal(ml) * np.minimum(rate / 40.0, 1.0) * np.exp(-sig[0] * tt) * chk
            core.mix_into(nz, sn, s, db2lin(-40.0 + 12.0 * (air - 0.5)) * amp_v)
    nz = eq(nz, [("hp", 380.0, 0.7), ("lp", 2400.0, 0.7)], tail=0.05)
    body = apply_response(xh * 0.9 + nz * 2.2, _body, tail=0.3)
    return xf + body


# ----------------------------------------------------------------------------- output chain

def _age(y: np.ndarray, a: float) -> np.ndarray:
    """Input stage of an old sampler / tape: a little asymmetric saturation (peak drive 0.15 .. 0.6:
    h3 0.2 .. 2.7 %), level-compensated at the fundamental."""
    g = 0.15 + 0.45 * a
    return _sat(y, g, 0.08) / _df(0.8 * g, 0.08)


def _hp_lofi(a: float):
    """Response of the output filters: 20 Hz high-pass and, with age, the Gaussian low-pass of an
    old converter / interpolator (-3 dB from 16 kHz at age 0.1 down to 3.5 kHz at age 1)."""
    if a <= 0.1:
        return lambda f: h_butter_hp(f, _HP_HZ, _HP_ORDER)
    fc = 19000.0 * (3500.0 / 19000.0) ** a
    return lambda f: h_butter_hp(f, _HP_HZ, _HP_ORDER) * np.exp(-0.34657 * np.square(f / fc))


_VOICES = {"sub": _v_sub, "sub808": _v_sub808, "reese": _v_reese, "fm": _v_fm, "deep": _v_deep,
           "upright": _v_upright}


def line(patch: str = "sub", notes: list = (), dur: float = 2.0, tune: float = 0.0, seed: int = 0,
         macro: dict | None = None) -> np.ndarray:
    """Render a monophonic bass phrase. See the module docstring for the patches and macros.

    Returns float32 ``(n,)`` (``(2, n)`` for "reese", identical below 150 Hz) with
    ``n >= round(dur * SR)``: the phrase plus a short tail. The voice is silent at the bar line
    (phrases join by overlap-add) unless the last note is written across it.
    """
    p = patch if isinstance(patch, str) and patch in PATCHES else "sub"
    m = _macros(p, macro)
    dur = _num(dur, 0.05, 60.0, 2.0)
    tune = _num(tune, -2400.0, 2400.0, 0.0)
    try:
        seed = int(seed)
    except (TypeError, ValueError, OverflowError):
        seed = 0
    n_phrase = max(1, int(round(dur * SR)))
    stereo = p == "reese"
    ev, ctx = _parse(notes, dur, n_phrase)
    if not ev:
        return np.zeros((2, n_phrase) if stereo else n_phrase, dtype=np.float32)
    rng = rng_for("bass", p, seed)
    y = _VOICES[p](_groups(ev, ctx), n_phrase, m, tune, rng, dur, seed)
    a = m["age"]
    if a > 0.02 and not stereo:                 # (the reese drives its saws instead: the sub stays clean)
        y = _age(y, a)
    y = apply_response(y, _hp_lofi(a), tail=0.3) * _CAL[p]
    y = core.soft_limit(y, 0.98)
    if a > 0.1:
        y = bitcrush(y, 16.0 - 4.0 * a)         # 16 .. 12 bit, no dither
    y = core.trim_tail(y, -72.0, 0.02)
    if y.shape[-1] < n_phrase:
        y = core.pad_to(y, n_phrase)
    return core.to_f32(y)


# ----------------------------------------------------------------------------- sound sheet

def _write_wav(path: str, x: np.ndarray) -> None:
    import wave
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x])
    pcm = (np.clip(x.T, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)


def _demo_line(bpm: float = 168.0):
    """A 4-bar line in A minor with pickups, rests, a long note and slides (beats -> seconds)."""
    b = 60.0 / bpm
    beats = [(0.0, 1.5, 33, 0.9, 0), (1.5, 0.5, 33, 0.6, 0), (2.5, 1.0, 36, 0.8, 0), (3.5, 0.5, 40, 0.7, 1),
             (4.0, 1.5, 38, 0.85, 0), (5.5, 0.5, 45, 0.7, 0), (6.0, 1.75, 33, 0.8, 1),
             (8.0, 1.5, 31, 0.9, 0), (9.5, 0.5, 31, 0.6, 0), (10.0, 0.5, 43, 0.75, 0), (10.5, 1.5, 31, 0.8, 1),
             (12.0, 2.0, 28, 0.9, 0), (14.0, 0.5, 40, 0.7, 0), (14.5, 1.5, 33, 0.8, 1)]
    return [[t * b, d * b, mm, v, s] for t, d, mm, v, s in beats], 16 * b


def _main(argv) -> int:
    import os
    import time
    if len(argv) < 2:
        print("usage: python3 -m junglekit.audio.bass OUTDIR")
        return 2
    out = argv[1]
    os.makedirs(out, exist_ok=True)
    notes, dur = _demo_line()
    for p in PATCHES:
        t = time.perf_counter()
        y = line(p, notes, dur, seed=1)
        ms = (time.perf_counter() - t) * 1000.0
        _write_wav(os.path.join(out, f"bass_{p}_line.wav"), y)
        # one note per string / register, then a velocity ladder on A1
        sc = [[i * 1.2, 1.0, mm, 0.8] for i, mm in enumerate((28, 31, 33, 36, 40, 45, 52))]
        _write_wav(os.path.join(out, f"bass_{p}_notes.wav"), line(p, sc, 1.2 * len(sc), seed=2))
        vl = [[i * 1.0, 0.8, 33, v] for i, v in enumerate((0.3, 0.5, 0.7, 0.85, 1.0))]
        _write_wav(os.path.join(out, f"bass_{p}_velocity.wav"), line(p, vl, 5.0, seed=3))
        # macro tour: each macro of the patch at 0 and 1 on a two-note figure
        parts = []
        for key in INFO[p]["macros"]:
            for val in (0.0, 1.0):
                fig = [[0.0, 0.7, 33, 0.85], [0.7, 0.6, 40, 0.8, 1], [1.4, 0.5, 36, 0.8]]
                yy = line(p, fig, 2.0, seed=4, macro={key: val})
                parts.append(core.pad_to(yy[..., : int(2.3 * SR)], int(2.3 * SR)))
        _write_wav(os.path.join(out, f"bass_{p}_macros.wav"), np.concatenate(parts, axis=-1))
        # phrase join: a 2-bar tile (note lengths as the composer writes them) rendered once and
        # overlap-added three times on the bar line
        st = 15.0 / 168.0
        tile = [[s0 * st, ln * st * 0.985, mm, v] for s0, ln, mm, v in
                ((0, 6, 33, 0.72), (6, 2, 33, 0.56), (8, 4, 36, 0.72), (12, 4, 31, 0.64),
                 (16, 6, 33, 0.72), (22, 2, 40, 0.56), (24, 8, 28, 0.8))]
        a = line(p, tile, 32 * st, seed=5).astype(np.float64)
        nt = int(round(32 * st * SR))
        jn = np.zeros(a.shape[:-1] + (2 * nt + a.shape[-1],))
        for i in range(3):
            jn[..., i * nt:i * nt + a.shape[-1]] += a
        _write_wav(os.path.join(out, f"bass_{p}_join.wav"), jn)
        pk = float(np.max(np.abs(y)))
        print(f"{p:8s} line {y.shape[-1] / SR:5.2f} s  peak {core.lin2db(pk):6.1f} dBFS  "
              f"rms {core.lin2db(core.rms(y)):6.1f} dBFS  {ms:6.1f} ms   macros: "
              + " ".join(f"{k}(0,1)" for k in INFO[p]["macros"]))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv))
