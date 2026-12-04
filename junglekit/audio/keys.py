# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keys: tine electric piano, DX electric piano, workstation piano, drawbar organ, sampled chord stab.

``phrase(patch, notes, dur, tune, seed, macro)`` renders a polyphonic phrase as (2, n) float32 at
48 kHz: ``round(dur * SR)`` samples plus the natural release tail. ``INFO`` lists range and macros.
``python3 -m junglekit.audio.keys OUTDIR`` writes a labelled sound sheet.

Shared machinery
----------------
* Every note is rendered once per (pitch, velocity step of 1/32) as a *held* note, then shaped
  per event by the damper release (``dx_ep``: once per pitch, velocity step and gate length,
  because its operators release at their own rates); repeated notes in a phrase reuse the render.
  Each hit gets a velocity jitter of 1.5 % and a level jitter of 0.1 dB rms from ``seed``
  (round-robin variation); the per-key constants (voicing, partial levels, mistuning) depend only
  on the key, never on the seed.
* Sums of decaying sinusoids (tine modes, piano strings, tonewheels) use block rotation: a mode
  is exp(s t) with s = -6.91 / (T60 SR) + j 2 pi f / SR; 256 samples of every mode are one matrix,
  the block-to-block rotation another. The bank is a series of matrix products of at most 2^18
  multiply-adds each, which BLAS runs on the calling thread (see ``_damped_sines``).
* Output stage: per-patch EQ and a 26 Hz high-pass (no DC); the side signal gets the same EQ
  and a zero-phase mask that is 0 below 120 Hz and 1 above 240 Hz (mono bass without shifting
  the side against the mid; it rings a few ms before an onset, 27 dB or more under the note);
  a gain-riding limiter that only wakes up above 0.8 and never lets a stack of notes pass 0.97
  (it turns the level down instead of clipping); ``core.trim_tail``. No reverb or echo anywhere.
* Level: one C4 at vel 0.8 peaks at -12 dBFS (``_CAL``); ``_KEYGAIN`` trims each key so that the
  K-weighted loudness of a note is flat up to C5 and falls 1.5 dB per octave above.
* Notes outside a patch's range are folded by octaves into it; unknown patches play ``rhodes``.

rhodes  (macros: tone, motion, drive, air)
------------------------------------------
Tine tip displacement x(t), in units of the pickup width: the fundamental with
T60 = 10 s * (261.6 / f0)^1.15, limited to 0.8..16 s (10 s at C4, 4.5 s at C5, 2 s at C6); a weak
tonebar partner mode 0.4..1.2 % away (-27 dB, T60 0.7 s) that makes every key swell a little
differently; the tine overtones at 7.11 f0 (displacement -28 dB at vel 0.8, T60 0.45 s at C3,
0.32 s at C4, 0.16 s at C6) and 20.25 f0 (-43 dB, T60 under 0.12 s; only below 11.5 kHz): the
bell on top of the attack (level from ``air``). Hammer contact: raised-cosine onset of 0.5 / f0
(0.4..4 ms) times 1.5 - 0.7 vel. Pickup: flux F(u) = (1 + u^2)^-1.5 with u = x0 + x, voicing offset
x0 = 0.30 (+-8 % per key), output = dF/dt / (2 pi f0 |F'(x0)|). Tine amplitude
A = Amax * (0.03 + 0.97 vel^1.6), Amax = 0.68 at C4 scaled by f0^-0.25 (0.33..0.95): soft notes
are almost sinusoidal (h2 -19 dB at vel 0.3), h2 reaches h1 at vel 1.0 (the bark; it passes it
in the bass), and the tone mellows by itself as the tine decays (h2 -1 dB after 50 ms, -15 dB
after 2 s). Mechanical thunk per hit: 92 Hz thud (T60 90 ms) and a 180 Hz..1.5 kHz knock (T60
35 ms) about 35 dB under the note, different on every hit. Damper release T60 = 0.11 s at C4
(0.05..0.3 s, longer in the bass). Preamp: asymmetric tanh, gain 0.15 + 1.2 drive^1.5 on a signal
where one forte note is about 0.6. Cabinet: 2-pole low-pass at 2.8 kHz * 3.2^tone (5 kHz at
0.5), +2 dB presence at 2.1 kHz. ``tone`` is the technician's voicing and the treble knob in
one: x0 = 0.30 - 0.16 (tone - 0.5) (tine nearer the pickup axis = more second harmonic: h2 at C4
vel 0.8 goes from -9.4 to -0.3 dB re h1), a shelf of 12 (tone - 0.5) dB above 1.4 kHz and the
cabinet corner; the level is trimmed so that the loudness stays put (+-0.7 dB up to C5).
Suitcase "vibrato": opposite-phase amplitude modulation of left and right, rounded-trapezoid LFO
at 4.2 + 1.6 * motion Hz (5 Hz), each channel swinging between 1 and 1 - 0.9 * motion of its
maximum (+-5.2 dB between the channels at 0.5), rate locked to a whole number of cycles per
phrase.

dx_ep  (macros: tone, motion, detune, air, width)
-------------------------------------------------
The DX7 factory patch "E.PIANO 1" (ROM1A-11, algorithm 5) rebuilt from its parameters with the
instrument's own unit laws (research sheet 09 A.1), not from an ADSR approximation: three
modulator -> carrier stacks, summed / 3. Operator levels: 0.75 dB per output-level step, a
full-level modulator = 13.12 rad of index. Envelopes (``_dx_eg``): attack "jump to -50 dB, then
towards full level" (0.6 to 1 ms), two decay segments and a release that are straight lines in
dB, rate n -> 0.2819 * 2^(q / 4) dB/s with q = 41 n / 64 + rate scaling 3 (the EG runs 1.19 times
faster at C2, 2.0 times at C4, 3.4 times at C6). At C4:
* tine stack: carrier 1.00 f0 (decays 9 dB/s, release 866 dB/s), modulator 14 f0 at level 58 =
  0.39 rad at velocity 100, falling 144 dB/s for 18 dB and then 27 dB/s: the "tink" at 13 and
  15 f0 (14 dB under its carrier at the onset, 18 dB lower 125 ms later);
* body stack 1: carrier and modulator at 1.00 f0, index 5.7 rad at velocity 100, modulator
  -3 dB in 0.22 s and then 4.5 dB/s, carrier 4.5 dB/s; release 144 dB/s (0.42 s to -60 dB);
* body stack 2: the same with index 2.4 rad, 4.6 dB per octave less above D3 (level scaling),
  and operator feedback 6: y[n] = a sin(phase + 3.28 (y[n-1] + y[n-2]) / 2), solved per block of
  8192 samples by a vectorised fixed-point iteration (the error shrinks by the loop gain per
  pass: 0.58 at velocity 100 below D3, 0.95 at the very most).
Velocity acts through the DX velocity table on every operator level with its own sensitivity
(carriers 2, 2 and 0; body modulators 6; tine modulator 7), so a soft note is three sines and a
hard one barks: phrase velocity v is DX velocity 127 v^1.25 (0.8 -> 96). Because the carriers
hardly follow velocity, the level gets (v / 0.8)^0.75 * 10^(0.4 (v - 0.8)) on top (measured
loudness at C4: -15.4 / -2.4 / +2.2 dB at vel 0.2 / 0.6 / 1.0 re vel 0.8). Detune in DX steps
(1.2 cents per step at C4, 2.0 at C2, 0.7 at C6): carriers +3 / 0 / -7, the modulator of body
stack 2 +7, times ``detune``: 1.0 is the factory patch (carriers beat against each other at 0.5
to 1.8 Hz at C4, the natural chorus of the patch, with level dips of 6 to 9 dB in the mono sum
0.3 s after a hard hit), the default 0.5 halves the steps (first dip after 0.4 to 0.6 s). All
operators start at phase 0 (key sync): the attack is the same on every hit. Pitch: a common
offset (+2.4 detune steps at velocity 100, about +5 for a soft note, where the carrier detuned by
-7 is the loudest) holds the power-weighted mean of the three carriers on the nominal pitch; the
factory patch sits 2.9 cents (C4) to 4.8 cents (C2) under it. Measured at the default macros over
the first 1.5 s, every key and velocity: power centroid of the fundamental band within +-2.5
cents, period of the whole waveform (autocorrelation) 0 to +2.2 cents. A spectral peak read
across a beat null lands on a side lobe (up to 20 cents off) and says nothing; with ``detune`` 0
every partial is within 0.1 cents. With ``tone`` and ``detune`` at 1 the mirrored side band of
body stack 2 (2 f_mod - f_carrier, 21 steps up) pulls the fundamental band of a hard low note 12
cents sharp (18 in the first half second): that is the patch. ``tone`` trims the index of both
body stacks by 12 (tone - 1) dB: 1.0 is the factory patch, the default 0.5 has half the index
(the soft electric piano of the reference mixes: h2 -11 dB re h1 at vel 0.6, -1 dB at vel 0.8, +3
dB at 1.0); ``air`` scales the tine modulator by 12 (air - 0.5) dB. With tone = detune = 1, air =
0.5, motion = 0, width = 0 and without the pitch offset a note is the factory patch (same
harmonic levels as the research reference renderer within 0.1 dB in every time window of sheet 09
A.4; sample-wise residual -53 to -68 dB wherever the tine stack is plain FM: every velocity up to
G4, velocity 100 up to C#5). Alias control: the index of the body stacks is capped at 20 kHz / f0
- 3 rad. The tine stack is plain FM as long as the first side-band order that passes 24 kHz is 74
dB under its carrier; otherwise (from D5 up at the default macros, from C#4 for the hardest hits
with ``air`` at 1) it is written out as carrier + side bands with Bessel-series weights and
everything above 22.5 kHz is left out. The difference from the ideal band-limited stack in the
first 40 ms of a note is below -70 dB re the note at every key, velocity and ``air``, except at
G6 and A6, where the missing onset skirt of a left-out side band at 23 kHz reads -67 dB (-57 dB
for the hardest hit with ``air`` at 1); steady inharmonic residue below -68 dB. Stereo: mid = the
mono DX output, side = +-0.9 * width^2 * (body stack 1 - body stack 2) / 3, i.e. the two detuned
stacks lean apart (4 dB at the default width) and their beating moves across the image; the
brighter stack 1 leans left on even keys and right on odd keys, so that a chord stays balanced in
every band (a single note: within 1.6 dB over all, up to 4.4 dB in one band). A two-tap chorus
(0.5 Hz, 6 +- 1.2 ms) is mixed in at 0.5 * motion; output low-pass 16 kHz.

piano  (macros: tone, drive, detune, air, age, width, motion)
--------------------------------------------------------------
Early-90s workstation piano: an additive string model stored as a multisample. Zones are
1 + 6 * age semitones wide (4 at age 0.5); a zone is computed at its root key and transposed
like a sample (frequencies * ratio, decay times / ratio). Partials f_n = n f1 sqrt((1 + B n^2) /
(1 + B)), B = exp(0.0926 m - 13.64) + exp(-0.0847 m - 5.82) (3.3e-4 at C4, 2.9e-3 at C6), up to
64 partials; f1 follows equal temperament within 2.3 cents (1.5 cents of octave stretch).
Amplitudes: struck at 1/8 of the string (1/14 at the top) -> comb sin(n pi a); n^-0.7 (bass) ..
n^-1.0 (treble); hammer low-pass (1 + (f / fh)^2)^-1.25, fh = 2.6 kHz at C4 and vel 0.8,
* 2^(0.45 octaves), * 2^(2.6 (vel - 0.8)), * 2^(1.2 (tone - 0.5)); +-1.5 dB per-partial scatter.
Decay: prompt sound T60 = 6.91 / (b1 + b3 f^2), b3 = 4.6e-7, b1 from T60(f1) = 4.6 s *
2^(-(m - 60) / 13); aftersound: one component per string (2 strings below midi 41, else 3) 14 dB
down, 3.2 times longer, mistuned by 1.2 cents rms (``detune``), random phase and stereo weight:
double decay with slow beats. Hammer knock: 36 fixed soundboard modes 75 Hz..6.5 kHz (T60
6..220 ms), -25 dB at C4 rising 11 dB per two octaves (``air``). Onset ramp 1 ms (4.5 ms for the
softest hits). "ROM compression": the note's own power envelope is flattened above -20 dB with
ratio 1 + 3 * drive (2.5:1). Sample loop (research sheet 09 E.4 / E.5): the ROM keeps only the
first 0.25 s * age^-1.5 * 2^(-(key - C4) / 24) of a zone (0.7 s at C4 and age 0.5, 1.4 s at C2,
0.25 s at age 1, no loop at age 0) and then repeats a loop of round(f1 * (4 + 40 (1 - age)) ms)
periods: every string component is frozen at the complex amplitude it has at the loop point and
moved to the nearest harmonic of the loop rate (10 ms crossfade); from there on no beating, no
change of timbre, one common decay of (3.5 + 8 age^2) * 2^((key - C4) / 18) dB/s (5.5 dB/s at
C4): the static, slightly metallic sustain of a workstation piano. The sample is band-limited at
20 kHz * 0.276^age (10.5 kHz at 0.5) and quantised to 16 - 8 * age bits (12) before the
amplifier envelope. Level follows vel^1.2. Damper T60 0.16 s at C4, none above midi 89. Keys
are spread +-0.4 * width across the stereo field (2.2 dB between the channels at either end of
the range at the default width). EQ: 95 Hz high-pass, -2.5 dB low shelf at 220 Hz, +3.5 dB at
2.8 kHz: bright and slightly thin. ``motion`` adds the workstation's chorus (off by default;
level-compensated).

organ  (macros: tone, motion, drive, air, width)
------------------------------------------------
Tonewheel organ: 9 drawbars at -12, +7, 0, +12, +19, +24, +28, +31, +36 semitones, wheels on the
Hammond gear ratios (within 0.6 cents of equal temperament), range midi 36..114 with foldback,
3 dB per drawbar step. Registration (``tone``): 80 6000 000 -> 63 8422 001 (default) ->
64 8756 345, each levelled to the power of the default one (the loudness of a note stays within
+-0.5 dB at C4, the peak grows 3 dB with all drawbars out). Wheels are free-running: the phase
of a wheel depends on absolute phrase time, so notes that share a wheel add coherently. Key
click: nine contacts close within 2.5 ms of each other (open within 3 ms), each with a ramp of
3 ms * 0.01^air (0.3 ms at 0.5: click 25 dB under the note, 15 dB at air 1, none at 0).
Velocity scales the level, the upper six drawbars slightly more (vel^1.35). Preamp: asymmetric
tanh, gain 0.3 + 1.5 drive^1.5. Rotary speaker: causal 4th-order crossover at 800 Hz; horn with
+-0.5 ms Doppler delay (+-4.6 cents at chorale speed) and 35 % amplitude modulation seen by two
microphones 25 + 70 * width degrees off axis, drum with 22 % amplitude modulation at 0.83 times
the horn speed; horn speed 0.3 * 22^(motion^1.5) Hz (0.9 Hz chorale at 0.5, 6.6 Hz at 1; depth
fades in up to motion 0.4), locked to whole turns per phrase. Cabinet 50 Hz..5.5 kHz, +1.5 dB at
1.3 kHz.

stab  (macros: tone, motion, drive, detune, age, width)
-------------------------------------------------------
One "sampled" chord per phrase: the chord memory (m7, m9, open m7, 7sus4, m11 or 9sus4, picked by
``seed``) is synthesised once at root G3 from three saws per chord tone (centre + two at
+-(4 + 8 detune) cents, started symmetrically so no chord tone cancels), run through a 4-pole
low-pass (resonance 0.3, input drive from ``drive``) that falls from 600 Hz * (1 + 20 motion)
= 6.6 kHz to 600 Hz * 2^(1.2 (tone - 0.5)) with a 55 ms time constant (the oscillators are
pre-bent to cancel the pitch drag of the closing filter), an amplifier with 1.2 ms attack and
two decays (half 30 ms, half 140 ms: -12 dB after 100 ms, -22 dB after 200 ms with the filter),
then the sampler: input stage (tube curve, 1 + 5 * drive dB), a 4th-order high-pass a fourth
under the lowest chord tone (147 Hz at the root: difference tones of the driven chord stay out
of the bass register), level set by loudness with peaks more than 13.5 dB above the RMS shaved
(all chords equally loud), 8th-order anti-alias filter at 0.45 * rate and a converter at rate =
44.1 kHz * 0.21^age (20 kHz) with 14 - 4 * age bits (12). Every note replays that stored sample
with the converter clocked at rate * 2^((midi - 55) / 12): pitch, brightness and length move
together, each stored sample is held for one clock period, and the images of that staircase
move with the key (5.6 to 10 kHz an octave below the root). The 6th-order output filter sits
at 0.42 * rate * sqrt(ratio) (8.4 kHz at the root, 5.9 kHz an octave below), which leaves the
images around -60 dB at the default age and lets them through as grit towards age 1 (rate
9.3 kHz). The replay is computed in the frequency domain, where the staircase is exact
(``_stab_play``). Softer hits are also low-passed (12 kHz * 2^(-4 (1 - vel))). With age 0 the
sampler is transparent. The left / right difference comes from the detuned saws (``width``).
"""
from __future__ import annotations

import math

import numpy as np

from . import core, filt, fx, gen
from .core import LN1000, SR, TAU

VERSION = 2

PATCHES = ("rhodes", "dx_ep", "piano", "organ", "stab")

INFO: dict[str, dict] = {
    "rhodes": {"range": [33, 96], "poly": True, "sustained": False,
               "macros": {"tone": 0.5, "motion": 0.5, "drive": 0.3, "air": 0.5},
               "desc": "tine electric piano: pickup bark when hit hard, bell on the attack, stereo suitcase tremolo"},
    "dx_ep": {"range": [36, 96], "poly": True, "sustained": False,
              "macros": {"tone": 0.5, "motion": 0.35, "detune": 0.5, "air": 0.5, "width": 0.5},
              "desc": "DX7 E.PIANO 1 rebuilt from the patch data: soft and glassy, barks when hit, beating carriers"},
    "piano": {"range": [33, 96], "poly": True, "sustained": False,
              "macros": {"tone": 0.5, "drive": 0.5, "detune": 0.5, "air": 0.5, "age": 0.5, "width": 0.5,
                         "motion": 0.0},
              "desc": "bright, thin, compressed workstation piano; 'age' = smaller ROM: earlier loop, 12-bit, duller"},
    "organ": {"range": [36, 96], "poly": True, "sustained": True,
              "macros": {"tone": 0.5, "motion": 0.5, "drive": 0.3, "air": 0.5, "width": 0.5},
              "desc": "soft drawbar organ with key click through a slow rotary speaker"},
    "stab": {"range": [43, 67], "poly": True, "sustained": False,
             "macros": {"tone": 0.5, "motion": 0.5, "drive": 0.3, "detune": 0.5, "age": 0.5, "width": 0.5},
             "desc": "sampled chord stab: one key plays a minor 7th / 9th / sus chord with a short filter envelope"},
}

_VSTEPS = 32            # velocity resolution of the per-note render cache
_MAX_NOTES = 512
_MAX_GATE = 30.0        # seconds
_MAX_OVERHANG = 8.0     # a note may ring at most this long past the end of the phrase (plus release)

# --- calibration begin (measured; regenerate when a patch changes) ---
# output gain per patch: one C4 at vel 0.8 peaks at -12 dBFS
_CAL = {"rhodes": 0.3075, "dx_ep": 0.2824, "piano": 0.2206, "organ": 0.9894, "stab": 0.2304}
# per-key level trim in dB: (lowest midi, step in semitones, values), linear interpolation;
# the organ has one value per key because its 16' foldback below C3 is a 2.6 dB step
_KEYGAIN: dict[str, tuple] = {
    "rhodes": (33, 3, (-0.3, -1.0, -2.5, -1.0, -1.8, -0.9, -1.5, -0.5, -0.8, 0.0, 0.3, 0.8, 0.9, 1.6, 1.7, 2.0, 1.9,
                       2.5, 1.9, 1.9, 1.8, 2.4)),
    "dx_ep": (36, 3, (0.5, 0.1, 0.0, -0.2, -0.5, -1.2, -1.1, -0.3, 0.0, -0.6, -0.3, 0.2, 0.2, -0.2, -0.5, -0.9, -1.8,
                      -2.3, -2.9, -3.5, -4.3)),
    "piano": (33, 3, (4.1, 3.5, 3.2, 2.3, 1.7, 1.3, 1.6, 1.1, 0.3, 0.0, -0.8, -0.7, -0.9, -1.3, -2.1, -2.0, -3.5,
                      -4.3, -3.5, -3.7, -4.2, -4.8)),
    "organ": (36, 1, (1.4, 0.9, 0.5, 0.1, -0.2, -0.5, -0.7, -1.0, -1.1, -1.3, -1.4, -1.6, 1.1, 1.0, 0.8, 0.7, 0.6,
                      0.5, 0.4, 0.3, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1,
                      -0.1, -0.1, 0.0, -0.1, -0.2, -0.2, -0.3, -0.5, -0.7, -1.2, -1.4, -1.8, -2.2, -2.5, -2.8, -3.2,
                      -3.5, -3.7, -4.0, -4.3, -4.6, -5.5, -5.8, -6.1, -6.3, -6.5, -6.9)),
    "stab": (43, 3, (-3.1, -2.6, -2.1, -1.6, -1.0, -0.4, 0.2, 0.8, 1.4)),
}
# --- calibration end ---


# ----------------------------------------------------------------------------- small helpers

def _num(x, default: float, lo: float, hi: float) -> float:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return min(hi, max(lo, f))


def _macros(name: str, macro) -> dict:
    out = dict(INFO[name]["macros"])
    if isinstance(macro, dict):
        for k, v in macro.items():
            if k in out:
                out[k] = _num(v, out[k], 0.0, 1.0)
    return out


def _parse(name: str, notes, dur_s: float) -> list:
    """Sanitise the note list -> [(start_sample, gate_samples, midi, vel)], sorted by start."""
    lo, hi = INFO[name]["range"]
    try:
        seq = list(notes) if notes is not None else []
    except TypeError:
        return []
    out = []
    for ev in seq:
        try:
            t, d, m, v = float(ev[0]), float(ev[1]), float(ev[2]), float(ev[3])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not (math.isfinite(t) and math.isfinite(d) and math.isfinite(m) and math.isfinite(v)):
            continue
        if t < 0.0:
            d += t
            t = 0.0
        if v <= 0.0 or d <= 0.0 or t >= dur_s:
            continue
        m = min(160.0, max(-40.0, m))
        while m > hi:
            m -= 12.0
        while m < lo:
            m += 12.0
        v = min(1.0, max(0.02, v))
        d = min(max(d, 0.01), _MAX_GATE, dur_s + _MAX_OVERHANG - t)
        out.append((int(round(t * SR)), max(48, int(round(d * SR))), m, v))
        if len(out) >= _MAX_NOTES:
            break
    out.sort(key=lambda e: e[0])
    return out


def _keygain(name: str, m: float) -> float:
    tab = _KEYGAIN.get(name)
    if not tab:
        return 1.0
    lo, step, vals = tab
    x = (m - lo) / step
    if x <= 0.0:
        return 10.0 ** (vals[0] / 20.0)
    if x >= len(vals) - 1:
        return 10.0 ** (vals[-1] / 20.0)
    i = int(x)
    fr = x - i
    return 10.0 ** ((vals[i] * (1.0 - fr) + vals[i + 1] * fr) / 20.0)


def _locked(rate: float, dur_s: float) -> float:
    """Nearest LFO rate with a whole number of cycles per phrase (so phrases join in phase)."""
    cyc = round(rate * dur_s)
    return cyc / dur_s if cyc >= 3 else rate


_MM_MAX = 1 << 18       # largest m * n * k of one matrix product (see ``_damped_sines``)


def _damped_sines(freqs, amps, t60s, n: int, phases=None, block: int = 256, dtype=np.float64) -> np.ndarray:
    """sum_k a_k exp(-6.91 t / T60_k) sin(2 pi f_k t + ph_k) by block rotation.

    ``amps`` (K,) gives a mono result (n,); (C, K) gives (C, n) with per-channel weights; complex
    amplitudes carry a per-channel phase. ``t60s`` may contain inf (no decay). Modes above 0.48 SR
    are dropped; a mode is only computed until it has fallen by 110 dB.

    Every matrix product is kept at m * n * k <= 2^18: OpenBLAS runs such a product on the calling
    thread through its small-matrix path (0.03 ns per multiply-add here). One big product per note
    is ten times slower per element even on one thread, gets spread over every core of the machine
    (the piano took 0.6 s per phrase that way) and its rounding then depends on the thread count.
    """
    a = np.asarray(amps)
    a = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64)
    mono = a.ndim == 1
    a2 = a[None, :] if mono else a
    n = max(int(n), 0)
    nch = a2.shape[0]
    f = np.asarray(freqs, dtype=np.float64).ravel()
    nb_tot = -(-n // block)
    out = np.zeros((nch, nb_tot, block), dtype=dtype)
    keep = (f > 0.0) & (f < 0.48 * SR) & (np.max(np.abs(a2), axis=0) > 0.0) if f.size else np.zeros(0, dtype=bool)
    if n > 0 and np.any(keep):
        t60 = np.broadcast_to(np.asarray(t60s, dtype=np.float64), f.shape)
        ph = np.zeros(f.size) if phases is None else np.broadcast_to(np.asarray(phases, dtype=np.float64), f.shape)
        f, t60, ph, a2 = f[keep], t60[keep], ph[keep], a2[:, keep]
        with np.errstate(divide="ignore"):
            sig = np.where(np.isfinite(t60), LN1000 / (np.maximum(t60, 1e-4) * SR), 0.0)   # nepers / sample
            life = np.where(sig > 0.0, 12.7 / np.maximum(sig, 1e-30), np.inf)             # samples to -110 dB
        s = -sig + 1j * (TAU / SR) * f
        z0 = a2 * np.exp(1j * ph)[None, :]
        nbk = np.minimum(nb_tot, np.ceil(life / block) + 1).astype(np.int64)
        # modes of similar lifetime share a group: long ones first, a group ends where the
        # lifetime has halved (never fewer than 8 modes, never more than fit one product)
        order = np.argsort(-nbk, kind="stable")
        kmax = max(1, _MM_MAX // (2 * block))
        ar_b = np.arange(block)
        tmp = np.empty((kmax, block), dtype=dtype)
        i = 0
        while i < order.size:
            j = i + 1
            top = nbk[order[i]]
            while j < order.size and j - i < kmax and (nbk[order[j]] * 2 > top or j - i < 8):
                j += 1
            g = order[i:j]
            nbg = int(nbk[g].max())
            inner = np.exp(np.outer(s[g], ar_b))                                         # (Kg, B)
            right = np.concatenate([inner.imag, inner.real], axis=0).astype(dtype)       # (2 Kg, B)
            rot = np.exp(np.outer(np.arange(nbg) * float(block), s[g]))                  # (nb, Kg)
            rows = max(1, _MM_MAX // (2 * g.size * block))
            for ch in range(nch):
                o = rot * z0[ch, g][None, :]
                left = np.concatenate([o.real, o.imag], axis=1).astype(dtype)            # (nb, 2 Kg)
                dst = out[ch]
                for r0 in range(0, nbg, rows):
                    r1 = min(nbg, r0 + rows)
                    if i == 0:
                        np.matmul(left[r0:r1], right, out=dst[r0:r1])
                    else:
                        t = tmp[: r1 - r0]
                        np.matmul(left[r0:r1], right, out=t)
                        dst[r0:r1] += t
            i = j
    res = out.reshape(nch, nb_tot * block)[:, :n]
    return res[0] if mono else res


def _preamp(x: np.ndarray, g: float, bias: float = 0.15) -> np.ndarray:
    """Single-ended gain stage: asymmetric tanh with unity small-signal gain, zero in -> zero out."""
    tb = math.tanh(bias)
    return (np.tanh(g * x + bias) - tb) / (g * (1.0 - tb * tb))


def _hits(name: str, evs: list, seed: int, rel_fn, vel_exp: float):
    """Humanise and bucket the events.

    Returns [(start, gate, key, gain, release_t60, release_samples)] and {key: samples needed},
    key = (midi * 100, velocity step).
    """
    z = np.clip(core.rng_for("keys.hits", name, seed).standard_normal((len(evs), 2)), -2.0, 2.0)
    hits, need = [], {}
    for (st, gt, m, v), (z0, z1) in zip(evs, z):
        v2 = min(1.0, max(0.02, v * (1.0 + 0.015 * z0)))
        vb = max(1, min(_VSTEPS, int(round(v2 * _VSTEPS))))
        key = (int(round(m * 100.0)), vb)
        g = (v2 * _VSTEPS / vb) ** vel_exp * 10.0 ** (0.01 * z1)
        r60 = rel_fn(key[0] / 100.0)
        nrel = int(r60 * 1.25 * SR) + 96
        hits.append((st, gt, key, g, r60, nrel))
        if gt + nrel > need.get(key, 0):
            need[key] = gt + nrel
    return hits, need


def _rel_env(nrel: int, r60: float, cache: dict) -> np.ndarray:
    k = (nrel, r60)
    e = cache.get(k)
    if e is None:
        e = np.exp((-LN1000 / (r60 * SR)) * np.arange(nrel))
        nf = max(8, nrel // 4)
        e[nrel - nf:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(nf) + 1) / nf)
        cache[k] = e
    return e


def _mix(hits: list, held: dict, n_dur: int, channels: int, pan_fn=None) -> np.ndarray:
    """Overlap-add the held notes, each gated by its damper release. Returns (channels, N).

    With ``pan_fn(midi) -> -1..1`` (stereo only) every note gets a constant-power balance.
    """
    n_tot = max([n_dur] + [st + gt + nrel for st, gt, _k, _g, _r, nrel in hits])
    buf = np.zeros((channels, n_tot))
    cache: dict = {}
    for st, gt, key, g, r60, nrel in hits:
        h = held[key]
        e = _rel_env(nrel, r60, cache)
        nh = h.shape[-1]
        g1 = min(gt, nh)
        n2 = max(0, min(nrel, nh - g1))
        a, b, c = st, st + g1, st + g1 + n2
        if channels == 1:
            buf[0, a:b] += g * h[:g1]
            if n2:
                buf[0, b:c] += (g * h[g1:g1 + n2]) * e[:n2]
            continue
        gl = gr = g
        if pan_fn is not None:
            pl, pr = core.pan_gains(pan_fn(key[0] / 100.0))
            gl, gr = g * pl * math.sqrt(2.0), g * pr * math.sqrt(2.0)
        hl, hr = (h, h) if h.ndim == 1 else (h[0], h[1])
        buf[0, a:b] += gl * hl[:g1]
        buf[1, a:b] += gr * hr[:g1]
        if n2:
            buf[0, b:c] += (gl * hl[g1:g1 + n2]) * e[:n2]
            buf[1, b:c] += (gr * hr[g1:g1 + n2]) * e[:n2]
    return buf


def _side_mask(f: np.ndarray) -> np.ndarray:
    """Zero-phase high-pass for the side signal: 0 below 120 Hz, 1 above 240 Hz (raised cosine in log f)."""
    u = np.clip(np.log2(np.maximum(f, 1e-3) / 120.0), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


_SIDE_PRE = 2400        # samples of room in front of the side signal for the mask's pre-ringing


def _limit(y: np.ndarray, thr: float = 0.8, ceil: float = 0.97, block: int = 32) -> np.ndarray:
    """Gain-riding safety limiter for stacked chords (stereo-linked, 2 ms look-ahead, 80 ms release).

    Untouched below ``thr``; above, the peak level follows thr + (ceil - thr)(1 - exp(-over / (ceil -
    thr))), so the output never exceeds ``ceil``. The gain moves slowly compared with the waveform:
    a chord that adds up to more than full scale is turned down, not clipped (no distortion, no DC).
    """
    a = np.maximum(np.abs(y[0]), np.abs(y[1]))
    n = a.size
    if n == 0 or float(a.max()) <= thr:
        return y
    nb = -(-n // block)
    pk = np.zeros(nb * block)
    pk[:n] = a
    pk = pk.reshape(nb, block).max(axis=1)
    e = np.pad(pk, (3, 2), mode="edge")            # a block also answers for the 3 blocks ahead and 2 behind
    pk = np.max(np.stack([e[i:i + nb] for i in range(6)]), axis=0)
    span = ceil - thr
    tgt = np.where(pk > thr, (thr + span * (1.0 - np.exp(-np.maximum(pk - thr, 0.0) / span))) / np.maximum(pk, 1e-9),
                   1.0)
    rel = 1.0 - math.exp(-block / (0.08 * SR))
    g = np.empty(nb)
    cur = 1.0
    for i, t in enumerate(tgt.tolist()):           # instant attack (made smooth by the look-ahead), slow release
        cur = t if t < cur else cur + (t - cur) * rel
        g[i] = cur
    return y * np.interp(np.arange(n), (np.arange(nb) + 0.5) * block, g)


def _finish(mid: np.ndarray, side, n_dur: int, spec: list, gain: float) -> np.ndarray:
    """Output stage: patch EQ, 26 Hz high-pass, mono bass, level, safety limit, tail trim.

    The side signal gets the same EQ as the mid plus a zero-phase high-pass mask: a causal
    high-pass on the side alone would shift it against the mid and turn part of a tremolo into
    phase modulation. The mask rings a few ms before an onset; leading zeros keep that ringing
    out of the FFT wrap-around, and what would ring before the start of the phrase is cut, so
    the side fades in over the first 2 ms.
    """
    full = list(spec) + [("hp", 26.0, 0.7071)]
    if side is None:
        m = filt.eq(mid, full, tail=0.1, keep_tail=True)
        y = np.stack([m, m])
    else:
        memo: list = []         # mid and side use the same frequency grid: the EQ curve is evaluated once

        def h(f: np.ndarray) -> np.ndarray:
            if not memo or memo[0].size != f.size:
                memo[:] = [filt.response(f, full)]
            return memo[0]

        pre = np.zeros(_SIDE_PRE)
        m = filt.apply_response(np.concatenate([pre, mid]), h, tail=0.1, keep_tail=True)[_SIDE_PRE:]
        sd = filt.apply_response(np.concatenate([pre, side]), lambda f: h(f) * _side_mask(f), tail=0.1,
                                 keep_tail=True)[_SIDE_PRE:]
        sd[:96] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(96) / 96.0)
        y = np.stack([m + sd, m - sd])
    y *= gain
    y = np.clip(_limit(y), -0.98, 0.98)
    y = core.trim_tail(y, -72.0, 0.02)
    if y.shape[1] < n_dur:
        y = core.pad_to(y, n_dur)
    return core.to_f32(y)


# ----------------------------------------------------------------------------- rhodes

def _rhodes_rel(m: float) -> float:
    return min(0.30, max(0.05, 0.11 * (261.63 / core.midi_to_hz(m)) ** 0.3))


def _rhodes_note(m: float, v: float, n: int, tr: float, air: float, tone: float) -> np.ndarray:
    """One undamped Rhodes note (mono): tine + tonebar + overtones through the pickup."""
    u = core.rng_for("keys.rhodes.key", int(round(m))).uniform(-1.0, 1.0, 10)
    fnom = core.midi_to_hz(m)
    f0 = fnom * tr
    reg = math.log2(fnom / 261.63)
    amax = min(0.95, max(0.33, 0.68 * 2.0 ** (-0.25 * reg)))
    amp = amax * (0.03 + 0.97 * v ** 1.6) * (1.0 + 0.05 * u[0])
    x0 = (0.30 - 0.16 * (tone - 0.5)) * (1.0 + 0.08 * u[1])
    t60 = min(16.0, max(0.8, 10.0 * 2.0 ** (-1.15 * reg))) * (1.0 + 0.12 * u[2])
    bell = (2.0 * air) ** 1.5
    r2 = 7.11 * (1.0 + 0.03 * u[6])
    r3 = 20.25 * (1.0 + 0.04 * u[7])
    g2 = 0.034 * (0.55 + 0.75 * v) * bell * 10.0 ** (0.15 * u[8])
    g3 = 0.0065 * (0.3 + v) * bell if r3 * f0 < 11500.0 else 0.0
    if r2 * f0 > 12000.0:
        g2 = 0.0
    t2 = min(0.60, max(0.10, 0.45 * (130.81 / fnom) ** 0.5))
    t3 = min(0.12, max(0.02, 0.07 * (130.81 / fnom) ** 0.5))
    tb_det = math.copysign(0.004 + 0.008 * abs(u[4]), u[4])
    freqs = [f0, f0 * (1.0 + tb_det), f0 * r2, f0 * r3]
    amps = [amp, amp * 0.045 * (1.0 + 0.4 * u[3]), amp * g2, amp * g3]
    t60s = [t60, 0.7 * (1.0 + 0.3 * u[5]), t2, t3]
    x = _damped_sines(freqs, amps, t60s, n + 1)
    nc = int(SR * min(0.004, max(0.0004, 0.5 / fnom)) * (1.5 - 0.7 * v))
    nc = max(8, min(nc, n))
    x[:nc] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(nc) / nc)
    # magnetic pickup: flux (1 + u^2)^-1.5 around the voicing offset, output = d(flux)/dt
    uu = x + x0
    w = uu * uu + 1.0
    flux = 1.0 / (w * np.sqrt(w))
    fp0 = 3.0 * x0 * (1.0 + x0 * x0) ** -2.5
    y = np.diff(flux) * (-SR / (TAU * f0 * fp0))
    d = tone - 0.5      # a tine nearer the pickup axis adds harmonics, i.e. loudness: levelled here
    return y * (_keygain("rhodes", m) * 10.0 ** (-(1.8 * d + 1.6 * d * d) * (v / 0.8) ** 2 / 20.0))


def _rhodes_thunks(x: np.ndarray, hits: list, seed: int, air: float) -> None:
    """Add the mechanical hammer thunk of every hit (output domain, varies from hit to hit)."""
    if air <= 0.0 or not hits:
        return
    rng = core.rng_for("keys.rhodes.thunk", seed)
    nt = int(0.10 * SR)
    t = np.arange(nt) / SR
    nz = filt.eq(rng.standard_normal((4, nt)), [("hp", 180.0, 0.7), ("lp", 1500.0, 0.7)], tail=0.0)
    nz *= (1.0 - np.exp(-t / 0.0008)) * np.exp(-LN1000 * t / 0.035)
    nz /= np.sqrt(np.mean(nz[:, : int(0.02 * SR)] ** 2, axis=1, keepdims=True))
    thud = np.sin(TAU * 92.0 * t) * np.exp(-LN1000 * t / 0.09)
    z = np.clip(rng.standard_normal((len(hits), 2)), -2.0, 2.0)
    lvl = (2.0 * air) ** 1.5
    for i, (st, _gt, key, g, _r, _n) in enumerate(hits):
        v = key[1] / _VSTEPS
        a = lvl * g * v ** 1.5
        core.mix_into(x, nz[i % 4], st, 0.010 * a * 10.0 ** (0.1 * z[i, 0]))
        core.mix_into(x, thud, st, 0.016 * a * 10.0 ** (0.1 * z[i, 1]))


def _render_rhodes(evs, n_dur, dur_s, tune_c, seed, mac):
    tr = core.cents(tune_c)
    air = mac["air"]
    hits, need = _hits("rhodes", evs, seed, _rhodes_rel, 1.5)
    tone = mac["tone"]
    held = {k: _rhodes_note(k[0] / 100.0, k[1] / _VSTEPS, need[k], tr, air, tone) for k in need}
    x = _mix(hits, held, n_dur, 1)[0]
    _rhodes_thunks(x, hits, seed, air)
    x = _preamp(x, 0.15 + 1.2 * mac["drive"] ** 1.5)
    spec = [("hp", 38.0, 0.7), ("peak", 2100.0, 2.0, 0.8), ("lp", 2800.0 * 3.2 ** tone, 0.75), ("lp1", 11000.0)]
    if abs(tone - 0.5) > 1e-6:      # the preamp's treble knob
        spec.append(("hs", 1400.0, 12.0 * (tone - 0.5)))
    d = 0.9 * mac["motion"]
    if d <= 1e-4:
        return _finish(x, None, n_dur, spec, _CAL["rhodes"])
    rate = _locked(4.2 + 1.6 * mac["motion"], dur_s)
    lfo = np.tanh(1.5 * np.sin((TAU * rate / SR) * np.arange(len(x)))) * (1.0 / math.tanh(1.5))
    side = x * lfo
    side *= -0.5 * d / (1.0 - 0.5 * d)
    return _finish(x, side, n_dur, spec, _CAL["rhodes"])


# ----------------------------------------------------------------------------- dx_ep

# DX7 unit laws (research sheet 09 A.1): 256 EG counts = one doubling, a full-level modulator
# gives 13.12 rad, velocity acts through this table on the operator level
_DX_VEL = (0, 70, 86, 97, 106, 114, 121, 126, 132, 138, 142, 148, 152, 156, 160, 163, 166, 170, 173, 174, 178, 181,
           184, 186, 189, 190, 194, 196, 198, 200, 202, 205, 206, 209, 211, 214, 216, 218, 220, 222, 224, 225, 227,
           229, 230, 232, 233, 235, 237, 238, 240, 241, 242, 243, 244, 246, 246, 248, 249, 250, 251, 252, 253, 254)
_DX_6DB = 20.0 * math.log10(2.0)
_DX_STEP = _DX_6DB / 256.0                    # dB per EG count
_DX_FLOOR = (16 - 3840) * _DX_STEP            # -89.9 dB re a full-level operator: the EG is off
_DX_IMAX = math.pi * 2.0 ** (33.0 / 16.0)
# E.PIANO 1 (ROM1A-11), algorithm 5: op2 -> op1, op4 -> op3, op6 -> op5; feedback 6 on op6; rate
# scaling 3 on every operator; level scaling on op6 only (break point D3, right depth 19, -LIN)
#          ratio det  R1  R2  R3  R4  L2  OL KVS      (L1 = 99, L3 = L4 = 0 on every operator)
_DX_EP = ((1.0, 3, 96, 25, 25, 67, 75, 99, 2),
          (14.0, 0, 95, 50, 35, 78, 75, 58, 7),
          (1.0, 0, 95, 20, 20, 50, 95, 99, 2),
          (1.0, 0, 95, 29, 20, 50, 95, 89, 6),
          (1.0, -7, 95, 20, 20, 50, 95, 99, 0),
          (1.0, 7, 95, 29, 20, 50, 95, 79, 6))


def _dx_rs(midi: float) -> int:
    """Rate-scaling offset of the EG rates (sensitivity 3) for a key."""
    return (3 * min(31, max(0, int(math.floor(midi + 0.5)) // 3 - 7))) >> 3


def _dx_slope(rate: int, rs: int) -> float:
    """EG rate 0..99 plus rate scaling -> dB per second of a decaying segment."""
    q = min(63, ((rate * 41) >> 6) + rs)
    return 0.2819 * 2.0 ** (q >> 2) * (1.0 + 0.25 * (q & 3))


def _dx_vel_db(vel127: float, kvs: int) -> float:
    """Key velocity sensitivity 0..7: level offset in dB (0 just below velocity 100)."""
    x = min(63.0, max(0.0, vel127 * 0.5))
    i = min(62, int(x))
    vd = _DX_VEL[i] + (_DX_VEL[i + 1] - _DX_VEL[i]) * (x - i)
    return kvs * (vd - 239.0) * 2.0 * _DX_STEP


def _dx_eg(n: int, gate: int, lvl: float, l2: float, s1: float, s2: float, s3: float, s4: float) -> np.ndarray:
    """DX7 operator envelope as linear amplitude (float32, n samples), key released at ``gate``.

    ``lvl``: first EG target in dB re a full-level operator; ``l2``: the second target relative to
    it (the third and fourth are silence); s1..s4: the four rates in dB/s. Attack: jump to -50 dB,
    then the level in doublings approaches 17 exponentially ("d level / dt = rate * (17 - level)");
    decays are straight lines in dB down to the EG floor at -90 dB, where the operator is off.
    """
    out = np.zeros(max(n, 0), dtype=np.float32)
    if n <= 0 or gate <= 0 or lvl <= _DX_FLOOR:
        return out
    k = math.log(10.0) / 20.0
    tau = _DX_6DB / s1
    d0 = 17.0 - 1716.0 / 256.0
    d1 = 2.0 - lvl / _DX_6DB
    ta = tau * math.log(d0 / d1) if d1 < d0 else 0.0
    end = min(n, gate)
    na = min(end, int(math.ceil(ta * SR)))
    if na > 0:
        out[:na] = np.exp2(2.0 - d0 * np.exp(np.arange(1, na + 1) * (-1.0 / (tau * SR))))
    lb = max(_DX_FLOOR, lvl + l2)
    t2 = ta + (lvl - lb) / s2
    t3 = t2 + (lb - _DX_FLOOR) / s3

    def seg(i0: int, i1: int, l0: float, s: float) -> None:
        ramp = np.arange(i1 - i0, dtype=np.float32) * np.float32(-k * s / SR)
        out[i0:i1] = np.exp(ramp) * np.float32(math.exp(k * l0))

    n2 = min(end, max(na, int(math.ceil(t2 * SR))))
    if n2 > na:
        seg(na, n2, lvl - s2 * (na / SR - ta), s2)
    n3 = min(end, max(n2, int(t3 * SR)))
    if n3 > n2:
        seg(n2, n3, lb - s3 * (n2 / SR - t2), s3)
    if n > gate:
        tg = gate / SR
        if tg < ta:
            lg = _DX_6DB * (2.0 - d0 * math.exp(-tg / tau))
        elif tg <= t2:
            lg = lvl - s2 * (tg - ta)
        elif tg < t3:
            lg = lb - s3 * (tg - t2)
        else:
            lg = _DX_FLOOR
        if lg > _DX_FLOOR:
            seg(gate, min(n, gate + int((lg - _DX_FLOOR) / s4 * SR) + 1), lg, s4)
    return out


def _ramp(w: float, n: int) -> np.ndarray:
    """Phase w * arange(n) as float32, re-based every block so that it keeps 1e-5 rad of precision."""
    b = int(min(max(n, 1), max(16.0, min(4096.0, 32.0 / max(abs(w), 1e-9)))))
    nb = -(-n // b)
    base = np.fmod(np.arange(nb, dtype=np.float64) * (b * w), TAU)
    return (base[:, None] + np.arange(b, dtype=np.float64) * w).astype(np.float32).reshape(-1)[:n]


def _bessel(k: int, h: np.ndarray, q: np.ndarray) -> np.ndarray:
    """J_k(2 h) by its power series (five terms: exact to 1e-6 up to an index of 1.4 rad); q = h * h."""
    s = 1.0 - q * (1.0 / (4.0 * (k + 4.0)))
    s = 1.0 - q * s * (1.0 / (3.0 * (k + 3.0)))
    s = 1.0 - q * s * (1.0 / (2.0 * (k + 2.0)))
    s = 1.0 - q * s * (1.0 / (k + 1.0))
    return s * h ** k * np.float32(1.0 / math.factorial(k)) if k else s


def _dx_voice(midi: float, vel127: float, n: int, gate: int, tr: float = 1.0, idx_db: float = 0.0,
              tine_db: float = 0.0, det: float = 1.0, centre: float | None = None):
    """One E.PIANO 1 note -> (tine stack, body stack 1, body stack 2), float32, at most n samples.

    ``idx_db`` trims the output level of the two body modulators, ``tine_db`` that of the tine
    modulator; ``det`` scales the patch's detune steps. ``centre`` (detune steps added to every
    operator) defaults to the value that puts the power-weighted mean of the three carriers on the
    nominal pitch: the factory patch sits 2.9 cents flat at C4 and more for soft notes, because the
    carrier without velocity sensitivity is the one detuned by -7.
    With idx_db = tine_db = centre = 0 and det = 1 this is the factory patch (checked against the
    research reference renderer: same harmonic levels within 0.1 dB, residual below -53 dB up to F5).
    """
    key = min(127, max(0, int(math.floor(midi + 0.5))))
    f0 = core.midi_to_hz(midi) * tr
    lf = math.log2(440.0) + (key - 69.0) / 12.0
    cps = 1200.0 * (0.0209 * math.exp(-0.396 * lf) / 7.0) * lf      # cents per detune step at this key
    rs = _dx_rs(key)
    if centre is None:      # the tine carrier counts 0.4: it fades twice as fast as the other two
        pw = [wt * 10.0 ** (_dx_vel_db(vel127, _DX_EP[i][8]) / 10.0) for i, wt in ((0, 0.4), (2, 1.0), (4, 1.0))]
        centre = -(pw[0] * _DX_EP[0][1] + pw[1] * _DX_EP[2][1] + pw[2] * _DX_EP[4][1]) / sum(pw)
    egs, ws = [], []
    for i, (ratio, dt, r1, r2, r3, r4, l2, ol, kvs) in enumerate(_DX_EP):
        lvl = -(99 - ol) * 32.0 * _DX_STEP + _dx_vel_db(vel127, kvs)
        if i == 5 and key >= 58:
            lvl -= ((((key - 57) // 3) * 19 * 329) >> 12) * 32.0 * _DX_STEP
        if i == 1:
            lvl += tine_db
        elif i in (3, 5):
            # the index is kept where its side bands stay under 20 kHz ((I + 3) f0)
            lvl = min(lvl + idx_db, 20.0 * math.log10(max(0.02, 20000.0 / f0 - 3.0) / _DX_IMAX))
        egs.append(_dx_eg(n, gate, min(lvl, 1.5), -0.25 * _DX_6DB * (63 - ((28 + l2) >> 1)), _dx_slope(r1, rs),
                          _dx_slope(r2, rs), _dx_slope(r3, rs), _dx_slope(r4, rs)))
        ws.append((TAU * f0 / SR) * ratio * 2.0 ** ((dt + centre) * det * cps / 1200.0))
    # the note ends when the last carrier has reached the EG floor
    alive = np.flatnonzero(np.maximum(np.maximum(egs[0], egs[2]), egs[4]))
    n = int(alive[-1]) + 1 if alive.size else 0
    egs = [e[:n] for e in egs]
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z
    imax = np.float32(_DX_IMAX)
    top = TAU * 22500.0 / SR
    # --- tine stack: op2 (ratio 14) -> op1
    p1 = _ramp(ws[0], n)
    hh = egs[1] * np.float32(0.5 * _DX_IMAX)                # half the index
    hmax = float(hh.max())
    ka = int((math.pi - ws[0]) // ws[1]) + 1                # the first side-band order that passes 24 kHz
    if hmax ** ka / math.factorial(ka) < 2e-4:              # ... is 74 dB under the carrier: plain FM
        m = np.sin(_ramp(ws[1], n))
        m *= hh
        m *= np.float32(2.0)
        m += p1
        y1 = np.sin(m, out=m)
    else:
        # otherwise the same spectrum is written out, sin(a + I sin b) = sum_k J_k(I) sin(a + k b),
        # without the components above 22.5 kHz, so that nothing folds back; every order only for
        # as long as it is above -120 dB
        q = hh * hh
        y1 = np.sin(p1)
        y1 *= _bessel(0, hh, q)
        k = 1
        while k * ws[1] - ws[0] < top and hmax ** k / math.factorial(k) > 1e-6:
            on = np.flatnonzero(hh > (1e-6 * math.factorial(k)) ** (1.0 / k))
            nk = int(on[-1]) + 1 if on.size else 0
            jk = _bessel(k, hh[:nk], q[:nk])
            y1[:nk] += (jk if k % 2 else -jk) * np.sin(_ramp(k * ws[1] - ws[0], nk))
            if k * ws[1] + ws[0] < top:
                y1[:nk] += jk * np.sin(_ramp(k * ws[1] + ws[0], nk))
            k += 1
    y1 *= egs[0]
    # --- body stack 1: op4 -> op3
    p3 = _ramp(ws[2], n)
    m = np.sin(p3 if ws[3] == ws[2] else _ramp(ws[3], n))
    m *= egs[3]
    m *= imax
    m += p3
    y3 = np.sin(m, out=m)
    y3 *= egs[2]
    # --- body stack 2: op6 with feedback 6 -> op5. y6[i] = e6[i] sin(p6[i] + c (y6[i-1] + y6[i-2])),
    # c = 2^(6 - 8) / 2 per radian of index, solved block by block with a fixed-point iteration
    # (every pass is one vectorised sine; the error shrinks by the loop gain 2 c e6 per pass, which
    # is 0.58 at velocity 100 and never more than 0.95: at most 130 passes on the first block)
    p6 = _ramp(ws[5], n)
    e6 = egs[5] * imax
    y6 = e6 * np.sin(p6)
    c = np.float32(0.125)
    blk = 8192
    q1 = q2 = np.float32(0.0)
    fb = np.empty(min(blk, n), dtype=np.float32)
    for b0 in range(0, n, blk):
        b1 = min(n, b0 + blk)
        yb, eb = y6[b0:b1], e6[b0:b1]
        g = 2.0 * float(c) * float(eb.max())
        if g * float(eb.max()) > 2e-4:      # below that the feedback moves the carrier by less than -80 dB
            f = fb[: b1 - b0]
            for _ in range(int(min(130, max(2, math.ceil(math.log(1e-3) / math.log(min(g, 0.97))))))):
                f[0] = q1 + q2
                if f.size > 1:
                    f[1] = yb[0] + q1
                    np.add(yb[1:-1], yb[:-2], out=f[2:])
                f *= c
                f += p6[b0:b1]
                np.sin(f, out=f)
                np.multiply(f, eb, out=yb)
        q2, q1 = (yb[-2] if yb.size > 1 else q1), yb[-1]
    y6 += _ramp(ws[4], n)
    y5 = np.sin(y6, out=y6)
    y5 *= egs[4]
    return y1, y3, y5


def _dx_rel(m: float) -> float:
    """Release time of the body carriers (rate 50) over 72 dB; ``_hits`` allows 1.25 times that."""
    return 72.0 / _dx_slope(50, _dx_rs(m))


def _render_dx(evs, n_dur, dur_s, tune_c, seed, mac):
    tr = core.cents(tune_c)
    hits, _need = _hits("dx_ep", evs, seed, _dx_rel, 1.0)
    n_tot = max([n_dur] + [st + gt + nrel for st, gt, _k, _g, _r, nrel in hits])
    mid = np.zeros(n_tot)
    side = np.zeros(n_tot)
    idx_db = 12.0 * (mac["tone"] - 1.0)
    tine_db = 12.0 * (mac["air"] - 0.5)
    det = mac["detune"]
    wd = 0.9 * mac["width"] ** 2
    notes: dict = {}
    for st, gt, key, g, _r60, nrel in hits:
        nt = notes.get((key, gt))
        if nt is None:      # the operators release at their own rates: a note is rendered per gate length
            m, v = key[0] / 100.0, key[1] / _VSTEPS
            y1, y3, y5 = _dx_voice(m, max(1.0, 127.0 * v ** 1.25), gt + nrel, gt, tr, idx_db, tine_db, det)
            # the carriers hardly react to velocity (sensitivity 2, 2 and 0) and a hard hit moves
            # energy out of the fundamental: this is the level a player expects on top of that
            lv = (v / 0.8) ** 0.75 * 10.0 ** (0.4 * (v - 0.8)) * _keygain("dx_ep", m) / 3.0
            sd = (y3 - y5) * np.float32(wd * lv)
            y1 += y3
            y1 += y5
            y1 *= np.float32(lv)
            nt = notes[(key, gt)] = (y1, sd)
        k = nt[0].size
        mid[st:st + k] += g * nt[0]
        # body stack 1 (the brighter one) leans left on even keys and right on odd keys
        side[st:st + k] += (g if int(math.floor(key[0] / 100.0 + 0.5)) % 2 == 0 else -g) * nt[1]
    y = np.stack([mid + side, mid - side])
    mix = 0.5 * mac["motion"]
    if mix > 1e-3:
        rate = 0.5
        cyc = round(rate * dur_s)
        if cyc >= 1:
            rate = cyc / dur_s
        voices = [dict(rate=rate, depth_ms=1.2, base_ms=6.0, phase=0.0, pan=-1.0, src="l"),
                  dict(rate=rate, depth_ms=1.2, base_ms=6.0, phase=0.5, pan=1.0, src="r")]
        y = fx.Chorus(preset=None, voices=voices, mix=mix, dry=1.0, shape="sin").process(y)
    return _finish(0.5 * (y[0] + y[1]), 0.5 * (y[0] - y[1]), n_dur, [("blp", 16000.0, 4)], _CAL["dx_ep"])


# ----------------------------------------------------------------------------- piano

_BOARD = None


def _board():
    """Soundboard / case modes excited by the hammer blow (fixed for the instrument)."""
    global _BOARD
    if _BOARD is None:
        r = core.rng_for("keys.piano.board")
        k = 36
        f = np.geomspace(75.0, 6500.0, k) * (1.0 + 0.08 * r.uniform(-1.0, 1.0, k))
        t60 = np.clip(0.22 * (110.0 / f) ** 0.55, 0.006, 0.22)
        amp = 10.0 ** ((-4.5 * np.abs(np.log2(f / 260.0)) + r.normal(0.0, 2.0, k)) / 20.0)
        amp /= np.sqrt(np.sum(amp * amp))
        _BOARD = (f, t60, amp, r.uniform(0.0, TAU, k), r.uniform(-1.0, 1.0, k))
    return _BOARD


def _piano_rel(m: float) -> float:
    if m >= 89.5:
        return 1.2
    return min(0.35, max(0.07, 0.16 * 2.0 ** (-(m - 60.0) / 30.0)))


def _piano_note(m: float, v: float, n: int, tr: float, mac: dict) -> np.ndarray:
    """One held workstation-piano note, stereo (2, n): string partials + knock, compressed, looped, 12-bit."""
    age = mac["age"]
    k = int(math.floor(m + 0.5))
    zw = 1 + int(round(6.0 * age))
    root = 21 + zw * ((k - 21) // zw) + (zw - 1) // 2
    ratio = 2.0 ** ((m - root) / 12.0) * tr
    kr = core.rng_for("keys.piano.zone", root, zw)
    f1 = core.midi_to_hz(root) * core.cents(1.5 * math.tanh((root - 62.0) / 20.0))
    binh = math.exp(0.0926 * root - 13.64) + math.exp(-0.0847 * root - 5.82)
    bw = 20000.0 * 0.276 ** age
    nn = np.arange(1.0, 65.0)
    fn = nn * f1 * np.sqrt((1.0 + binh * nn * nn) / (1.0 + binh))
    scat = kr.normal(0.0, 1.5, nn.size)
    keep = (fn * ratio < 0.46 * SR) & (fn < 1.4 * bw)
    nn, fn, scat = nn[keep], fn[keep], scat[keep]
    octs = (root - 60.0) / 12.0
    alpha = 0.125 - 0.055 * min(1.0, max(0.0, (root - 60.0) / 36.0))
    comb = np.sin(np.pi * nn * alpha)
    comb = np.where(comb < 0.0, -1.0, 1.0) * np.sqrt(comb * comb + 0.0225)
    slope = 0.7 + 0.3 * min(1.0, max(0.0, (root - 36.0) / 48.0))
    fh = 2600.0 * 2.0 ** (0.45 * octs + 2.6 * (v - 0.8) + 1.2 * (mac["tone"] - 0.5))
    a = comb * nn ** -slope * (1.0 + (fn / fh) ** 2) ** -1.25 / np.sqrt(1.0 + (fn / bw) ** 12)
    a *= 10.0 ** (scat / 20.0)
    b1 = LN1000 / (4.6 * 2.0 ** (-(root - 60.0) / 13.0))
    tp = LN1000 / (b1 + 4.6e-7 * fn * fn)
    # aftersound: one slow component per string on the lower partials
    strings = 2 if root < 41 else 3
    na = min(20, nn.size)
    eps = kr.normal(0.0, 2.4 * mac["detune"], strings) / 1200.0 * math.log(2.0)
    fa = (fn[:na, None] * (1.0 + eps[None, :])).ravel()
    aa = (a[:na, None] * (0.2 / math.sqrt(strings)) * kr.uniform(0.6, 1.4, (na, strings))).ravel()
    ta = np.repeat(3.2 * tp[:na], strings)
    pa = kr.uniform(0.0, TAU, na * strings)
    wa = 0.8 * min(1.0, 2.0 * mac["width"]) * kr.uniform(-1.0, 1.0, na * strings)
    # hammer knock through the soundboard
    bf, bt, ba, bp, bpan = _board()
    kg = 10.0 ** ((-25.0 + 11.0 * (root - 60.0) / 24.0) / 20.0) * (2.0 * mac["air"]) ** 1.5
    ba = ba * (kg * math.sqrt(float(np.sum(a * a)))) / np.sqrt(1.0 + (bf / bw) ** 12)
    wb = 0.5 * min(1.0, 2.0 * mac["width"]) * bpan
    ks = nn.size + fa.size                              # string components; the rest is the knock
    freqs = np.concatenate([fn, fa, bf]) * ratio
    t60s = np.concatenate([tp, ta, bt]) / ratio
    phs = np.concatenate([np.zeros(nn.size), pa, bp])
    am = np.concatenate([a, aa, ba])
    wgt = np.concatenate([np.zeros(nn.size), wa, wb])
    am2 = np.stack([am * (1.0 + wgt), am * (1.0 - wgt)])
    # the sample ROM keeps only the first part of the note and then repeats a short loop: after
    # ``nl`` samples the timbre is frozen (see the module docstring)
    nx = 480
    nl = n
    if age > 0.02:
        nl = int(SR * min(30.0, 0.25 * age ** -1.5 * 2.0 ** (-(root - 60.0) / 24.0)) / ratio)
    looped = nl + nx < n
    n1 = nl + nx // 2 if looped else n
    y = _damped_sines(freqs, am2, t60s, n1, phs, dtype=np.float32)
    non = max(16, min(n1, int(SR * (0.0010 + 0.0035 * (1.0 - v) ** 1.5) / ratio)))
    y[:, :non] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(non) / non)
    # "ROM compression": flatten the note's own (analytic) power envelope above -20 dB
    cr = 1.0 + 3.0 * mac["drive"]
    sig = LN1000 / (t60s * SR)
    gl = 1.0
    if cr > 1.01:
        blk = 256
        nb = -(-n1 // blk) + 1
        p = (0.5 * am * am)[None, :] * np.exp(np.outer(np.arange(nb) * float(blk), -2.0 * sig))
        lev = 10.0 * np.log10(np.maximum(p.sum(axis=1), 1e-30) / max(float(p[0].sum()), 1e-30))
        gdb = (1.0 - 1.0 / cr) * (lev[0] - np.maximum(lev, -20.0))
        y *= (10.0 ** (np.interp(np.arange(n1), np.arange(nb) * float(blk), gdb) / 20.0)).astype(np.float32)
        gl = 10.0 ** (float(np.interp(nl, np.arange(nb) * float(blk), gdb)) / 20.0)
    if looped:
        # complex amplitude of every string component at the loop point, collected on the
        # harmonics of the loop's repetition rate; from there on one common decay
        i0 = nl - nx // 2
        z = am2[:, :ks] * np.exp(1j * (phs[:ks] + (TAU / SR) * freqs[:ks] * nl) - sig[:ks] * nl)[None, :]
        fg = freqs[0] / max(1, int(round(freqs[0] * (0.004 + 0.040 * (1.0 - age)))))
        idx = np.maximum(1, np.rint(freqs[:ks] / fg)).astype(np.int64)
        uniq, inv = np.unique(idx, return_inverse=True)
        zl = np.zeros((2, uniq.size), dtype=np.complex128)
        np.add.at(zl[0], inv, z[0])
        np.add.at(zl[1], inv, z[1])
        fl = uniq * fg
        dl = 60.0 / ((3.5 + 8.0 * age * age) * 2.0 ** ((root - 60.0) / 18.0)) / ratio
        back = np.exp((LN1000 / (dl * SR) - 1j * (TAU / SR) * fl) * (nl - i0))
        y2 = _damped_sines(fl, zl * (gl * back)[None, :], dl, n - i0, dtype=np.float32)
        xf = ((np.arange(nx) + 0.5) / nx).astype(np.float32)
        y[:, i0:] *= 1.0 - xf
        y[:, i0:] += y2[:, :nx] * xf
        y = np.concatenate([y, y2[:, nx:]], axis=1)
    pk = float(np.max(np.abs(y)))
    if pk <= 0.0:
        return y
    bits = 16.0 - 8.0 * age
    if bits < 15.5:
        q = 2.0 ** (bits - 1.0) * 0.85 / pk
        y = np.round(y * q) / q
    return y * ((v / 0.8) ** 1.2 * _keygain("piano", m) / pk)


def _render_piano(evs, n_dur, dur_s, tune_c, seed, mac):
    tr = core.cents(tune_c)
    hits, need = _hits("piano", evs, seed, _piano_rel, 1.2)
    held = {k: _piano_note(k[0] / 100.0, k[1] / _VSTEPS, need[k], tr, mac) for k in need}
    wd = mac["width"]       # key position: bass a little left, treble a little right
    y = _mix(hits, held, n_dur, 2, (lambda mm: 0.4 * wd * (mm - 64.5) / 31.5) if wd > 1e-3 else None)
    if mac["motion"] > 1e-3:        # the chorus adds its wet signal to the dry one: +4.5 dB at full mix
        y = fx.chorus(y, "dimension", mix=0.9 * mac["motion"]) * 10.0 ** (-4.5 * mac["motion"] / 20.0)
    mid = 0.5 * (y[0] + y[1])
    side = 0.5 * (y[0] - y[1])
    bw = 20000.0 * 0.276 ** mac["age"]
    spec = [("hp", 95.0, 0.7), ("ls", 220.0, -2.5), ("peak", 2800.0, 3.5, 0.8), ("blp", min(21000.0, 1.12 * bw), 6)]
    return _finish(mid, side, n_dur, spec, _CAL["piano"])


# ----------------------------------------------------------------------------- organ

_GEARS = ((85, 104), (71, 82), (67, 73), (105, 108), (103, 100), (84, 77),
          (74, 64), (98, 80), (96, 74), (88, 64), (67, 46), (108, 70))
_DRAWBARS = (-12, 7, 0, 12, 19, 24, 28, 31, 36)
_REG_DARK = (8.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
_REG_MID = (6.0, 3.0, 8.0, 4.0, 2.0, 2.0, 0.0, 0.0, 1.0)
_REG_BRIGHT = (6.0, 4.0, 8.0, 7.0, 5.0, 6.0, 3.0, 4.0, 5.0)


def _wheel_hz(wm: int) -> float:
    """Frequency of the tonewheel that sounds MIDI note ``wm`` (24..114): 20 rev/s * gear * teeth."""
    if wm >= 108:
        a, b = _GEARS[wm - 108 + 5]
        return 20.0 * a / b * 192.0
    a, b = _GEARS[wm % 12]
    return 20.0 * a / b * float(2 << ((wm - 24) // 12))


def _rotary(x: np.ndarray, dur_s: float, motion: float, width: float):
    """Two-rotor speaker seen by two microphones -> (mid, side)."""
    depth = min(1.0, motion / 0.4)
    if depth <= 1e-3:
        return x, None
    n = len(x)
    # causal 4th-order Linkwitz-Riley crossover (a zero-phase split would ring before every key click)
    lo = filt.eq(x, [("lp", 800.0, 0.7071), ("lp", 800.0, 0.7071)], tail=0.05)
    hi = filt.eq(x, [("hp", 800.0, 0.7071), ("hp", 800.0, 0.7071)], tail=0.05)
    rate_h = 0.3 * 22.0 ** (motion ** 1.5)
    rate_d = 0.83 * rate_h
    ch, cd = round(rate_h * dur_s), round(rate_d * dur_s)
    if ch >= 1:
        rate_h = ch / dur_s
    if cd >= 1:
        rate_d = cd / dur_s
    t = np.arange(n, dtype=np.float64)
    th_h = (TAU * rate_h / SR) * t + 0.6
    th_d = -(TAU * rate_d / SR) * t + 2.1
    am = math.radians(25.0 + 70.0 * min(1.0, max(0.0, width)))
    out = []
    for sgn in (-1.0, 1.0):
        c = np.cos(th_h - sgn * am)
        horn = core.read_cubic(hi, t - (0.0005 * SR * depth) * (1.0 - c))
        horn *= 1.0 + (0.35 * depth) * c
        out.append(horn + lo * (1.0 + (0.22 * depth) * np.cos(th_d - sgn * am)))
    return 0.5 * (out[0] + out[1]), 0.5 * (out[0] - out[1])


def _render_organ(evs, n_dur, dur_s, tune_c, seed, mac):
    tr = core.cents(tune_c)
    tone = mac["tone"]
    if tone <= 0.5:
        reg = [a + (b - a) * (tone / 0.5) for a, b in zip(_REG_DARK, _REG_MID)]
    else:
        reg = [a + (b - a) * ((tone - 0.5) / 0.5) for a, b in zip(_REG_MID, _REG_BRIGHT)]
    bars = [np.array([10.0 ** (-3.0 * (8.0 - p) / 20.0) * min(1.0, p) for p in r]) for r in (reg, _REG_MID)]
    # pulling out drawbars adds power: every registration is levelled to the power of the default
    # one, so that ``tone`` changes the colour and not the volume
    damp = bars[0] * (0.12 * math.sqrt(float(bars[1] @ bars[1]) / float(bars[0] @ bars[0])))
    phi = core.rng_for("keys.organ.wheels").uniform(0.0, TAU, 128)
    ramp = 0.003 * 0.01 ** mac["air"]
    rel = 2.0 * ramp + 0.0004
    stag_on, stag_off = 0.0025, 0.003
    nh = int((stag_on + ramp) * SR) + 2
    nr = int((stag_off + rel) * SR) + 2
    rng = core.rng_for("keys.organ.hits", seed)
    n_tot = max([n_dur] + [st + gt + nr for st, gt, _m, _v in evs])
    x = np.zeros(n_tot)
    upper = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    for st, gt, m, v in evs:
        k = int(math.floor(m + 0.5))
        bend = 2.0 ** ((m - k) / 12.0) * tr
        wm = []
        for off in _DRAWBARS:
            w = k + off
            while w > 114:
                w -= 12
            while w < 36:
                w += 12
            wm.append(w)
        f = np.array([_wheel_hz(w) for w in wm]) * bend
        a = damp * ((v / 0.8) * (v / 0.8) ** (0.35 * upper)) * _keygain("organ", m)
        ph = phi[wm] + (TAU * st / SR) * f
        n = gt + nr
        y = _damped_sines(f, a, np.inf, n, ph)
        # staggered key contacts: the nine partials switch on / off at slightly different instants
        kc = core.rng_for("keys.organ.key", k)
        ton = stag_on * kc.uniform(0.0, 1.0, 9) + 0.0003 * rng.uniform(0.0, 1.0, 9)
        toff = stag_off * kc.uniform(0.0, 1.0, 9) + 0.0003 * rng.uniform(0.0, 1.0, 9)
        tt = np.arange(min(nh, n)) / SR
        g = np.clip((tt[None, :] - ton[:, None]) / ramp, 0.0, 1.0)
        g = g * g * (3.0 - 2.0 * g)
        y[: len(tt)] -= np.sum((1.0 - g) * a[:, None] * np.sin(TAU * f[:, None] * tt[None, :] + ph[:, None]), axis=0)
        i0 = max(0, n - nr)
        tt = np.arange(i0, n) / SR
        g = np.clip((tt[None, :] - (gt / SR + toff[:, None])) / rel, 0.0, 1.0)
        g = g * g * (3.0 - 2.0 * g)
        y[i0:] -= np.sum(g * a[:, None] * np.sin(TAU * f[:, None] * tt[None, :] + ph[:, None]), axis=0)
        x[st:st + n] += y
    x = _preamp(x, 0.3 + 1.5 * mac["drive"] ** 1.5, 0.1)
    mid, side = _rotary(x, dur_s, mac["motion"], mac["width"])
    spec = [("hp", 50.0, 0.7), ("peak", 1300.0, 1.5, 0.7), ("lp", 5500.0, 0.7)]
    return _finish(mid, side, n_dur, spec, _CAL["organ"])


# ----------------------------------------------------------------------------- stab

_STAB_ROOT = 55
_STAB_CREST = 4.73      # peak ceiling of the stored sample re its RMS (+13.5 dB)
_STAB_VOICINGS = (
    (0, 3, 7, 10),          # minor 7th
    (0, 3, 7, 10, 14),      # minor 9th
    (0, 7, 10, 15),         # open minor 7th
    (0, 5, 7, 10),          # 7sus4
    (0, 3, 7, 10, 17),      # minor 11th
    (0, 5, 10, 14),         # 9sus4 in fourths
)


def _stab_sample(seed: int, mac: dict) -> tuple:
    """The chord as the sampler stores it at root G3.

    Unison-saw chord -> filter envelope -> amplifier -> sampler input stage -> anti-alias filter ->
    converter at the stored rate. With ``age`` 0 the "sampler" is transparent (48 kHz, no converter).
    Returns (spectrum of the zero-padded sample (2, m / 2 + 1), m, sample length, rate, sampled).
    """
    voicing = _STAB_VOICINGS[seed % len(_STAB_VOICINGS)]
    rng = core.rng_for("keys.stab.sample", seed)
    n = int(0.95 * SR)
    t = np.arange(n) / SR
    tone, amt = mac["tone"], mac["motion"]
    res = 0.3
    f_lo = 600.0 * 2.0 ** (1.2 * (tone - 0.5))
    f_hi = f_lo * (1.0 + 20.0 * amt * 2.0 ** (1.6 * (tone - 0.5)))
    sweep = (f_hi - f_lo) * np.exp(-t / 0.055)
    fc = f_lo + sweep
    # a closing low-pass drags the phase of everything below it (lag = f / fc * sum(1 / Q)), which
    # reads as a flat pitch while it moves; the oscillators are pre-bent by the opposite amount
    kq = 1.0 / 0.5412 + 1.0 / (1.3066 * (1.0 + 6.0 * res * res))
    bend = 1.0 + (kq / TAU) * sweep / (0.055 * fc * fc)
    det = core.cents(4.0 + 8.0 * mac["detune"])
    mid = np.zeros(n)
    side = np.zeros(n)
    for iv in voicing:
        f = core.midi_to_hz(_STAB_ROOT + iv) * bend
        p0 = float(rng.random())
        # three saws per chord tone; the outer two start symmetrically around the centre one and
        # close together, so no chord tone is cancelled during the stab and the pitch stays centred
        dph = 0.5 * float(rng.uniform(0.03, 0.15)) * (1.0 if rng.random() < 0.5 else -1.0)
        up = gen.osc("saw", f * det, n, (p0 + dph) % 1.0)
        dn = gen.osc("saw", f / det, n, (p0 - dph) % 1.0)
        mid += 0.6 * gen.osc("saw", f, n, p0) + 0.8 * (up + dn)
        side += 0.55 * (up - dn)
    x = np.stack([mid + side, mid - side]) * (0.42 / math.sqrt(len(voicing)))
    x = filt.lp4_tv(x, fc, res=res, drive=0.6 * mac["drive"])
    x *= (1.0 - np.exp(-t / 0.0012)) * (0.5 * np.exp(-t / 0.03) + 0.5 * np.exp(-t / 0.14))
    x = core.fade(x, 0.0, 0.06)
    age = mac["age"]
    sampled = age > 0.02
    if sampled:         # the sampler's input stage
        x = fx.saturate(x, 1.0 + 5.0 * mac["drive"], "tube", bias=0.1, os=2)
    # the sample is high-passed a fourth under its lowest chord tone (4th order): the difference
    # tones of the driven chord would otherwise sit in the bass register; the corner moves with
    # the key like everything else in the sample
    fhp = 0.75 * core.midi_to_hz(_STAB_ROOT + min(voicing))
    x = filt.eq(x, [("hp", fhp, 0.5412), ("hp", fhp, 1.3066)], tail=0.0)
    # recorded hot and normalised in the sampler: the level is set by loudness (RMS of the first
    # 0.3 s) and whatever pokes out more than 13.5 dB above it is shaved, so every chord of the
    # chord memory comes out equally loud with the same peak
    ref = math.sqrt(float(np.mean(x[:, : int(0.3 * SR)] ** 2))) + 1e-12
    x = core.fade(core.soft_limit(x * (1.0 / (_STAB_CREST * ref)), 1.0), 0.0, 0.03)
    rate = float(SR)
    if sampled:
        rate = 44100.0 * 0.21 ** age
        x = filt.eq(x, [("blp", 0.45 * rate, 8)], tail=0.02)
        pos = np.arange(int(math.ceil(n * rate / SR)), dtype=np.float64) * (SR / rate)
        x = fx.bitcrush(core.read_cubic(x, pos), 14.0 - 4.0 * age)
    m = _even_len(x.shape[1] + int(0.01 * rate) + 16)
    return np.fft.rfft(x, m, axis=1), m, x.shape[1], rate, sampled


def _even_len(n: int) -> int:
    """Smallest even 5-smooth FFT length >= n."""
    m = core.fast_len(n)
    while m % 2:
        m = core.fast_len(m + 1)
    return m


def _stab_play(smp: tuple, ratio: float, n_max: int) -> np.ndarray:
    """Replay the stored chord ``ratio`` times faster, the way the sampler does it -> (2, <= n_max) at 48 kHz.

    The converter is clocked at rate * ratio and holds every stored sample for one clock period;
    the images of that staircase move with the key (down into the audible band on low keys: the
    grit of a 12-bit sampler) while the 6th-order output filter follows the keyboard only half
    way (0.42 * rate * sqrt(ratio): 8.4 kHz at the root, 5.9 kHz an octave below). Done in the
    frequency domain, where it is exact: output bin j is bin j of the stored sample's periodic
    spectrum times the hold's sinc(j / m), so nothing above 24 kHz folds back (a staircase that is
    simply read off at 48 kHz aliases at -32 dB). The FFT length is rounded up to a fast size and
    the remaining fraction of a percent is a cubic read.
    """
    spec, m, m_real, rate, sampled = smp
    want = m * SR / (rate * ratio)                  # output samples for the m stored ones
    nfft = _even_len(int(math.ceil(want)))
    speed = nfft / want
    j = np.arange(nfft // 2 + 1)
    if sampled:
        q = j % m
        up = q > m // 2
        y = spec[:, np.where(up, m - q, q)]
        y[:, up] = np.conj(y[:, up])
        f = j * (SR * speed / nfft)
        y *= (np.sinc(j / m) * np.exp((-1j * np.pi / m) * j)
              * filt.response(f, [("blp", 0.4167 * rate * math.sqrt(ratio), 6)]))
    else:           # transparent sampler: plain band-limited resampling
        y = np.zeros((2, j.size), dtype=np.complex128)
        k = min(j.size, m // 2)
        y[:, :k] = spec[:, :k]
    y = np.fft.irfft(y, nfft, axis=1) * (nfft / m)
    n_out = min(n_max, int(math.ceil(m_real * SR / (rate * ratio))))
    return core.read_cubic(y, np.arange(n_out, dtype=np.float64) * speed)


def _render_stab(evs, n_dur, dur_s, tune_c, seed, mac):
    tr = core.cents(tune_c)
    smp = _stab_sample(seed, mac)
    z = np.clip(core.rng_for("keys.hits", "stab", seed).standard_normal(len(evs)), -2.0, 2.0)
    r60 = 0.10
    nrel = int(1.25 * r60 * SR)
    need: dict = {}
    for _st, gt, m, _v in evs:          # a key is replayed once, as far as its longest note needs it
        key = int(round(m * 100.0))
        need[key] = max(need.get(key, 0), gt + nrel)
    played: dict = {}
    parts = []
    n_tot = n_dur
    for i, (st, gt, m, v) in enumerate(evs):
        key = int(round(m * 100.0))
        y = played.get(key)
        if y is None:
            y = played[key] = _stab_play(smp, 2.0 ** ((m - _STAB_ROOT) / 12.0) * tr, need[key])
        n = min(y.shape[1], gt + nrel)
        seg = np.array(y[:, :n], dtype=np.float64)
        if n > gt:
            e = np.exp((-LN1000 / (r60 * SR)) * np.arange(n - gt))
            nf = max(4, (n - gt) // 4)
            e[-nf:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(nf) + 1) / nf)
            seg[:, gt:] *= e
        fcv = 12000.0 * 2.0 ** (-4.0 * (1.0 - v))
        if fcv < 11000.0:
            seg = filt.eq(seg, [("lp", fcv, 0.7)], tail=0.0)
        g = (v / 0.8) ** 1.4 * 10.0 ** (0.01 * z[i]) * _keygain("stab", m)
        parts.append((st, seg, g))
        n_tot = max(n_tot, st + n)
    buf = np.zeros((2, n_tot))
    for st, seg, g in parts:
        buf[:, st:st + seg.shape[1]] += g * seg
    mid = 0.5 * (buf[0] + buf[1])
    side = (buf[0] - buf[1]) * mac["width"]
    return _finish(mid, side if mac["width"] > 1e-3 else None, n_dur, [], _CAL["stab"])


# ----------------------------------------------------------------------------- public API

_RENDER = {"rhodes": _render_rhodes, "dx_ep": _render_dx, "piano": _render_piano, "organ": _render_organ,
           "stab": _render_stab}


def phrase(patch: str = "rhodes", notes: list = (), dur: float = 2.0, tune: float = 0.0, seed: int = 0,
           macro: dict | None = None) -> np.ndarray:
    """Render a polyphonic keys phrase -> float32 (2, n), n >= round(dur * SR).

    ``notes``: [[t, dur, midi, vel], ...] in seconds / MIDI / 0..1; ``tune`` in cents; ``seed``
    gives round-robin variation (and picks the chord of ``stab``); ``macro``: see ``INFO``.
    """
    name = patch if isinstance(patch, str) and patch in _RENDER else PATCHES[0]
    dur_s = _num(dur, 2.0, 0.02, 120.0)
    n_dur = max(1, int(round(dur_s * SR)))
    tune_c = _num(tune, 0.0, -2400.0, 2400.0)
    try:
        seed_i = int(seed) & 0x7FFFFFFF
    except (TypeError, ValueError, OverflowError):
        seed_i = 0
    evs = _parse(name, notes, dur_s)
    if not evs:
        return np.zeros((2, n_dur), dtype=np.float32)
    return _RENDER[name](evs, n_dur, dur_s, tune_c, seed_i, _macros(name, macro))


if __name__ == "__main__":      # sound sheet: python3 -m junglekit.audio.keys OUTDIR
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from tools.audio_report import write_wav

    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    bar = 240.0 / 165.0
    prog = ((57, 60, 64, 67), (53, 57, 60, 64), (50, 53, 57, 60), (52, 55, 59, 62))

    def put(label: str, y: np.ndarray) -> None:
        write_wav(os.path.join(out, label + ".wav"), y)
        pk = 20.0 * math.log10(max(float(np.max(np.abs(y))), 1e-9))
        print(f"{label:28s} {y.shape[1] / SR:6.2f} s  peak {pk:6.1f} dBFS")

    def join(parts: list, hop: float) -> np.ndarray:
        """Overlap-add phrases ``hop`` seconds apart, the way the engine chains them."""
        buf = np.zeros((2, max(int(round(i * hop * SR)) + q.shape[1] for i, q in enumerate(parts))), dtype=np.float32)
        for i, q in enumerate(parts):
            a = int(round(i * hop * SR))
            buf[:, a:a + q.shape[1]] += q
        return buf

    def riff(name: str, bars: int) -> list:
        """A neutral demonstration phrase: one chord per bar, the top notes repeated on the off-beats."""
        ev = []
        for b in range(bars):
            ch = prog[b % 4]
            if name == "stab":
                for k, v in ((0, 0.9), (3, 0.6), (6, 0.8), (10, 0.7), (12, 0.9)):
                    ev.append([(b + k / 16.0) * bar, bar / 16.0 if k % 2 else bar / 8.0, ch[0] - 2, v])
                continue
            for i, m in enumerate(ch):
                ev.append([b * bar + 0.006 * i, 0.45 * bar, m, 0.55 + 0.05 * i])
            for k, v in ((8, 0.45), (11, 0.62), (14, 0.8)):
                ev.append([(b + k / 16.0) * bar, bar / 8.0, ch[3 - k % 3], v])
                ev.append([(b + k / 16.0) * bar, bar / 8.0, ch[1], 0.85 * v])
        return ev

    for name in PATCHES:
        lo, hi = INFO[name]["range"]
        two = (48, 60) if name == "stab" else (48, 72)
        gate, step = (0.25, 0.6) if name == "stab" else (1.0, 1.25)
        vels = (0.3, 0.55, 0.8, 1.0)
        ev = [[(4 * j + i) * step, gate, m, v] for j, m in enumerate(two) for i, v in enumerate(vels)]
        put(f"{name}_1_velocity", phrase(name, ev, 8 * step))
        ms = list(range(lo, hi + 1, 3 if name == "stab" else 6))
        put(f"{name}_2_range", phrase(name, [[0.6 * i, 0.45, m, 0.75] for i, m in enumerate(ms)], 0.6 * len(ms)))
        put(f"{name}_3_phrase", phrase(name, riff(name, 4), 4 * bar))
        ev = [[i * bar / 8.0, bar / 10.0, 60, (0.85, 0.5, 0.7, 0.5)[i % 4]] for i in range(16)]
        put(f"{name}_4_repeat", phrase(name, ev, 2 * bar))
        put(f"{name}_5_joined", join([phrase(name, riff(name, 2), 2 * bar, seed=i) for i in range(3)], 2 * bar))
        for key in INFO[name]["macros"]:
            put(f"{name}_macro_{key}_0_then_1",
                join([phrase(name, riff(name, 2), 2 * bar, macro={key: x}) for x in (0.0, 1.0)], 2.5 * bar))
    chords = [phrase("stab", [[0.0, 0.4, 55, 0.85]], 0.9, seed=i) for i in range(len(_STAB_VOICINGS))]
    put("stab_chord_memory", join(chords, 0.9))
