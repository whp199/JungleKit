# SPDX-License-Identifier: AGPL-3.0-or-later
"""Roland TR-808 Rhythm Composer: all sixteen voices, modelled from the circuit (no samples).

    hit(voice="bd", vel=1.0, tune=0.0, decay=0.5, tone=0.5, snappy=0.5, seed=0) -> mono float32

Every voice follows the signal path of the service-note schematic; component values give the numbers
below, Roland's own "typical values" table (decay = time to 1/10 of the peak-to-peak voltage = t20) is
the check.  Decay bookkeeping: t20 = 2.303 tau, T60 = 6.908 tau, Q = pi f0 tau.

Arguments
---------
``vel``     0..1.  The 808 only knows "accent or not": vel >= 0.6 is an accented step whose accent
            amount grows to full at 1.0 (trigger pulse 4 V -> 14 V, as with the ACCENT knob); below 0.6
            the step is unaccented and simply quieter (trigger 4 V * sqrt(vel / 0.6)).  The trigger
            voltage drives the circuit models, so timbre follows: more click and pitch sigh on the bass
            drum, more snare noise, deeper tom bend under relatively less tom noise, harder rim-shot
            clipping, a slightly longer cowbell, open hat and cymbal.
            Level: the sample peak is -3 dBFS at vel 1.0 for every voice; an unaccented step (0.6) is
            7.5 dB lower (cp 7, cy/oh/ch/ma 6.5; the real machine: BD +9.1, SD +10.5, toms +10.7,
            metal +6, MA +4.4 dB at full accent), and vel 0.5 is another 1.6 dB down.  Voices with
            noise or free-running oscillators in them (sd, toms, cp, ma, cb, cy, oh, ch) get their gain
            from the circuit quantities, not from the one sample that happens to be the largest: the
            drum under the noise, the energy of a hat, are the same on every hit and the peak moves
            with the seed, inside +-0.9 dB of the target (bursts with a freak peak are drawn again).
``tune``    semitones (+-24).  Moves the frequency-determining parts of the tone path (resonators,
            oscillators, band-pass / high-pass filters, the time constants inside the metal voices'
            VCAs); envelope times and the output amplifiers' low-passes stay as they are.  BASE_HZ gives
            each voice's pitch at tune 0.  The bass drum's body is tuned exactly (48.9994 Hz = G1 at 0,
            the stock circuit computes to 49.4 Hz) while its 130 Hz attack lobe and click stay fixed.
            Its pitch sigh follows the amplitude: a long boom (decay 1) is 92 / 41 / 5 cents sharp
            0.1 / 0.3 / 0.5 s into a full accent, 46 / 5 / 0 at vel 0.8, 13 / 0 / 0 unaccented - play
            bass notes at vel <= 0.8.
``decay``   real knob on bd (t20 50 / 300 / 800 ms at 0 / 0.5 / 1; T60 2.4 s at 1), oh (90 / 450 /
            600 ms) and cy (350 / 800 / 1200 ms).  Extension for the other voices: decay time times
            4 ** (decay - 0.5), i.e. stock at 0.5, half at 0, double at 1.
``tone``    real knob on bd (output low-pass 305 Hz .. 7.2 kHz), sd (low / high drum balance) and cy
            (level of the upper bands).  Extension elsewhere: a +-6 dB high shelf, flat at 0.5, placed
            inside the voice's own band (ch 9 kHz, oh 8 kHz, ma 12 kHz, cb 1.5 kHz, rs 1.2 kHz, the
            others 3 kHz; it follows tune).  Single-partial voices (cl, congas) hardly react.
``snappy``  real knob on sd (start level of the noise envelope, 0 = no snares).  Extension on the toms:
            level of their noise "breath" (0 = none, 0.5 = stock, 1 = +6 dB).
``seed``    analogue variation only: the noise sequence, +-1 % of trigger height, a few cents of drift
            of the resonators, and the moment at which the free-running metal oscillators are caught
            (cy, oh, ch gate another stretch of the same oscillator bank; cb draws phases and drift).
            The bass-drum pitch does not depend on it.

Models
------
*Bridged-T resonator* (bd, sd, toms, congas, rs, cl): op-amp with two capacitors C1, C2 in series
in the feedback, R2 across them and a shunt R1 from their junction (the "T node") to ground:
f0 = 1 / (2 pi sqrt(R1 R2 C1 C2)), tau = 2 R2 C1 C2 / (C1 + C2); positive feedback g through Rf into
the T node lengthens tau to 2 R2 C1 C2 / ((C1 + C2) - g C1 R2 / Rf).  A trigger pulse makes it ring.

bd  C41 = C42 = 15 nF, R167 = 1 M, shunt R166 6.8 k + R165 47 k (with R170 470 k and R161 1 M in
    parallel: 46.05 k) -> 49.4 Hz, natural tau 15 ms.  The trigger is a 1 ms pulse at the + input,
    v = Vt (0.045 + 0.955 exp(-t / 67 us)), whose falling edge is clamped at -0.7 V by D53; it reaches the
    output directly (the click) and excites the resonator.  For the first 5 ms Q43 shorts R165: the
    shunt is 6.66 k and the resonator sits at 130 Hz (Q 6.1) - the attack lobe.  When Q43 opens, the
    pulse shaper's falling edge reaches the T node through C39 / R161 (-11.7 uA, tau 33 ms): this
    "retrigger" adds about 2.5 V of oscillation whatever the accent (which is why accent is only +9 dB
    for a 3.5 x higher trigger) and a slow droop.  Then the body rings at f0 with
    tau = 30 ms / (2 - L), loop gain L(decay) = 0.618 + 1.481 d / (d + 0.143) fitted to Roland's
    50 / 300 / 800 ms (tau 21.7 / 130 / 347 ms; the pot law from the schematic alone, g = d / (0.094 + d),
    gives 15 ms at 0 and an unbounded decay at 1).  Pitch sigh: when the collector of Q43 (the node
    between R166 and R165) swings below -0.556 V its junction conducts (i = m / alpha
    ln(1 + exp(-alpha (V - V0))), m = 14.8 uS, alpha = 14.3 / V, Werner et al.), which stiffens the
    shunt for part of every cycle; the retrigger current biases that node negative for the first
    tens of milliseconds, so every hit starts sharp, loud or not.  A describing function of the
    branch (numerical, on a control grid along the note, including the DC balance) gives the mean
    frequency rise (+8 % at 15 ms, +140 cents, for a full accent, relaxing over 0.5 s at the longest
    decay; +7 % for an unaccented hit, gone after 0.1 s) and the once-per-cycle phase ripple (falling
    flank steeper: 2nd harmonic -25 dB at full accent, -44 dB unaccented, vanishing with the sigh).
    The 0..5 ms part is solved exactly (matrix exponential of the linear circuit), the body by the
    averaging method: A(t) cos(phi(t)) with d phi / dt = w0 (1 + S), amplitude following
    exp(-t / tau) sqrt(w / w(0)) (adiabatic invariant).  A brute-force RK4 simulation of the same
    circuit agrees within 0.1 Hz and 1 % of amplitude.  The op-amp limits softly above 11 V (13.5 V
    rail; only a full accent gets there).  The click is added in the frequency domain from its
    analytic transform (band-limited).  Output: tone low-pass (one pole, 305 Hz * 23.6 ** tone),
    16 kHz two-pole (op-amp), 6 Hz coupling high-pass.  Relative sigh and waveform are the same at
    every tune setting; decay times do not move with tune; the tail is in tune within 0.01 cent.
sd  Two resonators: 238 Hz (27 nF x2, 680 R, 820 k: computes to 250 Hz) and 476 Hz (6.8 nF x2,
    2.2 k, 1 M), ringing after the 1 ms trigger with 0.49 Vt and 1.11 Vt.  The low drum is excited
    through 100 k (a current pulse: sine start, 0.33 Vt) and through 6.8 nF in parallel (the two edges
    as spikes: cosine start, 0.36 Vt), so its first millisecond is a plateau between two steep edges
    and not a sine arc.  R C gives tau 22.1 and 6.8 ms; 26 and 8 ms are used so that the low drum alone
    meets Roland's 60 ms.  TONE (100 k pot, 47 k, 100 k load) mixes them (1 : 0 at 0, 0.50 : 0.26 at 0.5,
    0.24 : 0.52 at 1).  Noise: SNAPPY sets the envelope start Vc = Vt (1 + 10 s) / 11 - 0.5 V (diode);
    0.47 uF and 0.1 uF empty through 2 x 15 k into the swing-type VCA and nowhere else, so its swing is
    (0.75 Vc - 0.45 V) (1 - exp(-t / 1.5 ms)) exp(-t / 20 ms): accents make the noise louder (15.6 dB for
    10.9 dB of drum at snappy 0.5), not longer, and it fades without a cut-off (-20 dB after 51 ms, none
    at snappy 0).  Then Sallen-Key high-pass 2.75 kHz Q 0.73 and 590 Hz first order.  Summing stage 0.825
    (drums) and 3.06 (noise), 8.8 kHz low-pass.  The noise source level is not in the schematic values;
    at snappy 0.5 the noise envelope peaks 11.5 dB (unaccented) to 6.7 dB (full accent) below the drum
    envelope, at snappy 1 it is 3 .. 1 dB below and dominates the hit.
lt mt ht lc mc hc  Multi-feedback bridged-T, decay fixed per voice: tau 91.8 / 57.7 / 44.3 ms (toms),
    78 / 44.3 / 35 ms (congas); pitch at tune 0 = middle of the TUNING pot: 90 / 135 / 185 Hz and
    185 / 280 / 400 Hz.  The trigger arrives through 6.8 nF, i.e. as a spike: the drum starts on a steep
    edge (decaying cosine, the "tock"), rounded by the summing stage (1.93 kHz, 1 nF across 470 k || the
    level pot at maximum).  Antiparallel germanium diodes (Is 0.46 uA, n Vt 39 mV) across the 1 k part of
    the shunt conduct on large swings, so the pitch starts sharp and relaxes with the amplitude
    (describing function, numerical): about +10 % on an accented low tom, +1 % unaccented, less on
    the congas.  Toms add "pink" noise (white, first-order low-pass 400 / 480 / 720 Hz, high-pass
    154 Hz) through one transistor whose base current comes from 39 nF through 2.2 M (tau 86 / 73 /
    73 ms): gain 1 / (1 + k exp(t / tau)), k = 0.79 uA / base current = 1.74 V / (Vt - 1.2 V) - full gain
    while the transistor is saturated, then an exponential tail without cut-off.  The noise is therefore
    nearly the same whatever the accent: 20 dB below the drum on an unaccented hit, 27 dB below on a
    full accent, and it outlasts the drum.  Congas have none.
rs  Resonators 455 Hz (tau 4.7 ms) and 1667 Hz (tau 2.4 ms), mixed 1 : 10, drive the swing VCA as
    a switch (tanh(x / 40 mV), 8 x oversampled; envelope tau 4.7 ms = Roland's 10 ms), collector
    low-pass 3.4 kHz, resonant high-pass 590 Hz Q 2.9, gate after 47 ms.
cl  The 2500 Hz resonator alone, tau 11 ms (Roland: 25 ms), no VCA, same gate.
cp  White noise -> treble lift (zero 3.3 kHz, pole 12.1 kHz) -> band-pass 1.2 kHz Q 1.9.  Burst path:
    sawtooth envelope, teeth at 0 / 12 / 24 ms (tau 2.1 ms) and a last one at 30 ms (tau 2.5 ms; period
    and window move +-3 % with the seed), then high-pass 1.6 kHz.  "Reverb" path:
    (1 - exp(-t / 13 ms)) exp(-t / 65 ms), band 720 .. 884 Hz, its peak 12.5 dB below the burst peak:
    103 ms from the trigger to 1 / 10 of the peak (Roland: 100 ms).
ma  White noise through a soft envelope (rise tau 5 ms, decay tau 9.5 ms: peak at 5 ms, 1 / 10 of it
    31 ms after the trigger; Roland 25 .. 35 ms), high-pass 1.06 kHz and 10.6 kHz Q 2.3.
cb  Squares 540 and 800 Hz (two of the six metal oscillators) each switch a transistor that chops the
    envelope voltage; behind 10 k + 2.2 nF this is a one-sided wave - slow charge (tau 242 us through
    100 k) while the transistor is off, emptied in 22 us when it conducts - with even harmonics and a
    pedestal that pings the filter at the onset.  Multi-feedback filter with capacitive input: resonant
    high-pass 862 Hz Q 6.3 (2.2 k, 470 k, 10 nF, 3.3 nF), so 800 Hz is 16 dB above 540 Hz; high-pass
    329 Hz.  Envelope: 0.47 uF (charged through 1 k) shares its charge with 1 uF through 33 k and both
    feed the choppers through 100 k: 0.785 exp(-t / 8.7 ms) + 0.215 exp(-t / 140 ms), cut-off 0.5 V with
    a soft knee: 1 / 10 of the peak after 50 ms unaccented (Roland: 50 ms), 92 ms at full accent.
cy oh ch  Six Schmitt-trigger squares 205.3 / 304.4 / 369.6 / 522.7 / 540 / 800 Hz, duty 47.98 %
    (this unit's trimmers sit up to 4 cents off), +-20 mV each at the 1 k mixing resistor, then the two
    bridged-T band-passes (82 k, 560 R; 3.3 nF behind 22 k + 1 nF: 7.1 kHz, 65 mV rms; 6.8 nF behind
    33 k + 3.3 nF: 3.44 kHz, 84 mV rms; Q 6, 6 dB / oct below and 12 above).  Swing-type VCA: the band
    signal drives the base of a transistor (22 nF, 2 M bias) whose collector node (4 nF) hangs on the
    envelope through 33 k.  A tenth of a volt is five times the thermal voltage: the transistor is a
    switch, not an amplifier.  The coupling capacitor clamps the drive, so the transistor conducts
    exp(v / 26.5 mV) relative to its own running mean (tau 81 us); when that exceeds what the 33 k can
    deliver the node sits at the saturation voltage, otherwise it recharges towards the envelope with
    132 us.  The node is a train of rounded pulses, flanks on the positive peaks of the band signal,
    cycles skipped whenever a larger peak has just charged the clamp, and its height is the envelope
    minus the cut-off: dense, burst-like, with lines between all the oscillator harmonics (the old
    y = x + 0.15 x^2 - 0.1 x^3 left the band-pass signal nearly untouched).  The oscillators never stop
    and all of this is stationary, so each band is rendered once per tune value (on first use: 1.33 s of
    the 7.1 kHz band, 2.67 s of the cymbal's 3.44 kHz band at tune 0; a dozen tables stay cached) and
    each hit gates another stretch of it.  A table holds whole cycles of every oscillator: the band
    signal is synthesised in the frequency domain, the VCA runs at 6 x (3 x) SR with exact one-pole
    steps, everything above SR / 2 is then dropped (error against a 64 x render: -47 dB), and the table
    is exactly periodic, so it is read round its end.  The envelopes rise with tau 0.15 ms (assumed: the
    capacitor charging through the trigger transistor).  All three output amplifiers have 220 pF
    across 470 k || level pot: 8.8 kHz first-order low-pass with the level at maximum (20 kHz at three
    quarters).
    ch: 0.47 uF without a buffer: it empties through 33 k into the VCA itself (which draws current 64 %
    of the time at 12 V, 90 % at 0.2 V) and through 330 k into the choke transistor: an exponential-like
    decay of the swing with no cut-off, 1 / 10 after 45 ms with these parts (Roland: 50 ms), whatever
    the accent.  High-pass 11.75 kHz Q 2.5, output stage rising 6 dB / oct to 10.3 kHz (470 pF, 33 k).
    oh: 0.47 uF behind an emitter follower holds its level (droop tau 0.40 s) until a timer (2 M pot,
    10 uF: 33 + 780 decay ms, fitted to Roland's 90 / 450 / 600 ms inside the tolerance of a V_BE)
    discharges it with tau 43 ms; cut-off 1.2 V with a soft knee: a sustained hat with an abrupt end,
    92 / 445 / 657 ms to 1 / 10 at full accent, 80 / 430 / 505 unaccented.  High-pass 7.83 kHz Q 2.5, output
    stage 8.7 kHz (470 pF, 39 k).  cy: three VCAs with their own envelopes - sizzle (7.1 kHz band;
    1 uF + 2.2 uF emptying through the VCA alone: 0.80 exp(-t / 12 ms) + 0.20 exp(-t / 190 ms), no
    cut-off; high-pass 7.1 kHz and Sallen-Key 8.84 kHz with gain 2.77, i.e. Q 4.4: a resonance, not the
    Butterworth of version 1), upper band (7.1 kHz band, Sallen-Key 8.84 kHz Q 1; 4 ms attack, tau
    100..300 ms plus 0.23 of the main envelope) and body (3.44 kHz band, 2.5 kHz Q 0.97 .. 3.9 kHz;
    attack tau 73 ms, main tau 0.46 / 1.04 / 1.56 s; schematic values 0.47 .. 2.47 s) - 382 / 859 /
    1232 ms to 1 / 10 at full accent, 319 / 712 / 1017 unaccented (Roland: 350 / 800 / 1200 ms).  The mix of the
    three (1 : 0.7 : 0.23 in stationary RMS) and the envelopes of the upper band and body are version
    1's calibration, not derived from the resistor network.

No reverb, no room: the renderer adds space.  All sounds are deterministic functions of the arguments
(the oscillator-bank cache only saves time).  The closed hat does not choke the open hat here: that is
the pattern player's job (the machine does it; a 4 ms fade is enough).

``python3 -m junglekit.audio.tr808 OUTDIR`` renders a labelled sound sheet, ``--selftest`` checks every voice.
"""
from __future__ import annotations

import math
import sys

import numpy as np

from . import filt, gen
from .core import SR, db2lin, fade, fast_len, rng_for, trim_tail

VERSION = 2

VOICES = ("bd", "sd", "lt", "mt", "ht", "lc", "mc", "hc", "rs", "cl", "cp", "ma", "cb", "cy", "oh", "ch")

# Frequency (Hz) of each voice's main tonal element at tune = 0 (multiply by 2 ** (tune / 12)).
BASE_HZ = {"bd": 48.9994, "sd": 238.0, "lt": 90.0, "mt": 135.0, "ht": 185.0, "lc": 185.0, "mc": 280.0,
           "hc": 400.0, "rs": 1667.0, "cl": 2500.0, "cp": 1200.0, "ma": 10620.0, "cb": 800.0,
           "cy": 7100.0, "oh": 7100.0, "ch": 7100.0}

_ALIAS = {"kick": "bd", "bass": "bd", "bassdrum": "bd", "snare": "sd", "lowtom": "lt", "midtom": "mt",
          "hitom": "ht", "lowconga": "lc", "midconga": "mc", "hiconga": "hc", "rim": "rs", "rimshot": "rs",
          "clave": "cl", "claves": "cl", "clap": "cp", "handclap": "cp", "maracas": "ma", "cowbell": "cb",
          "cymbal": "cy", "crash": "cy", "openhat": "oh", "hat": "ch", "closedhat": "ch", "hh": "ch"}

# Corner (Hz) of the +-6 dB "tone" shelf of the voices without a TONE knob (3 kHz where not listed).
_TONE_HZ = {"ch": 9000.0, "oh": 8000.0, "ma": 12000.0, "cb": 1500.0, "rs": 1200.0}

# Accent depth (dB between an unaccented step and vel = 1.0).
_DEPTH = {"sd": 7.2, "cp": 7.0, "ma": 6.5, "cy": 6.5, "oh": 6.5, "ch": 6.5}

_TWO_PI = 2.0 * math.pi
_FMAX = 0.44 * SR          # filter corner frequencies are kept below this when tuned up


# ----------------------------------------------------------------------------- small helpers

def _num(x, default: float, lo: float, hi: float) -> float:
    """Clamp a number into [lo, hi]; anything unusable becomes ``default``."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return min(hi, max(lo, v))


def _fc(f: float) -> float:
    return min(max(float(f), 5.0), _FMAX)


def _down(y: np.ndarray, k: int) -> np.ndarray:
    """Band-limited FFT decimation by the integer factor k."""
    n = len(y) // k
    return np.fft.irfft(np.fft.rfft(y)[: n // 2 + 1], n) / k


def _phase(w: np.ndarray) -> np.ndarray:
    """Running phase (rad) of a per-sample angular frequency (rad / s), trapezoid rule, from 0."""
    ph = np.empty(len(w))
    ph[0] = 0.0
    np.cumsum((w[1:] + w[:-1]) * (0.5 / SR), out=ph[1:])
    return ph


def _ring(t: np.ndarray, f: float, tau: float, width: float) -> np.ndarray:
    """A resonator's answer to a rectangular trigger pulse of ``width`` seconds: the difference of
    two step responses exp(-t / tau) sin(2 pi f t) (unit step gain)."""
    w = _TWO_PI * f
    y = np.exp(-t / tau) * np.sin(w * t)
    k = int(np.searchsorted(t, width))
    t2 = t[k:] - width
    y[k:] -= np.exp(-t2 / tau) * np.sin(w * t2)
    return y


def _ring_d(t: np.ndarray, f: float, tau: float, width: float, rise: float = 40e-6) -> np.ndarray:
    """A resonator's answer to the *differentiated* edges of the trigger pulse (current spikes through
    a series capacitor into the T node, time constant ``rise``): a decaying cosine that starts with a
    jump, minus the same ``width`` seconds later.  Same ringing amplitude as ``_ring`` (2 sin(pi f
    width) per unit edge), but the first ``width`` seconds are a plateau between two steep edges."""
    w = _TWO_PI * f
    y = np.exp(-t / tau) * np.cos(w * t) * _rise(t, rise)
    k = int(np.searchsorted(t, width))
    t2 = t[k:] - width
    y[k:] -= np.exp(-t2 / tau) * np.cos(w * t2) * _rise(t2, rise)
    return y


def _rise(t: np.ndarray, tau: float) -> np.ndarray:
    """Charging curve 1 - exp(-t / tau) (the exponential is not run into underflow)."""
    return 1.0 - np.exp(-np.minimum(t / tau, 40.0))


def _knee(v: np.ndarray, thr: float, width: float) -> np.ndarray:
    """Gain of a swing-type VCA against its envelope voltage ``v``: nothing below the cut-off ``thr``,
    v - thr well above it, and in between the exponential turn-on of a junction (soft knee of
    ``width``) instead of a corner.  Exactly 0 at v = 0."""
    return width * (np.logaddexp(0.0, (v - thr) / width) - math.log1p(math.exp(-thr / width)))


def _gate(y: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """JFET gate: raised-cosine close between t0 and t1 seconds (and silence afterwards)."""
    a, b = int(t0 * SR), int(t1 * SR)
    if a >= len(y):
        return y
    y = y[: min(len(y), b)].copy()
    m = len(y) - a
    y[a:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(m) / max(b - a, 1))
    return y


def _rms(x: np.ndarray) -> float:
    return math.sqrt(float(np.mean(x * x))) + 1e-30


# ----------------------------------------------------------------------------- bass drum

_BD_R2 = 1.0e6                              # R167, across the two capacitors
_BD_C = 15.0e-9                             # C41 = C42
_BD_R166 = 6.8e3                            # shunt part that stays when Q43 is on
_BD_R165 = 47.0e3                           # shunt part shorted by Q43 during the attack
_BD_GPAR = 1.0 / 470e3 + 1.0 / 1.0e6        # R170 (feedback) and R161 (retrigger) seen from the T node
_BD_TE = 67.3e-6                            # time constant of the trigger spike at the + input
_BD_K0, _BD_K1 = 0.0449, 0.955              # pedestal and spike height (fractions of the trigger)
_BD_VD = 0.7                                # clamp level of the falling edge (D53)
_BD_T1 = 1.0e-3                             # trigger pulse width
_BD_TSW = 5.0e-3                            # Q43 stays on this long (1 ms pulse + 4 ms from R156 / C38)
_BD_IR, _BD_TR = -11.7e-6, 33.0e-3          # retrigger current into the T node and its time constant
_BD_LEAK = (1.4765e-5, 14.315, -0.556)      # m (S), alpha (1 / V), V0 (V) of the Q43 collector leak
_BD_WNOM = _TWO_PI * 49.44                  # stock resonance: the T-node swing is taken at this pitch


def _lin_states(a: np.ndarray, b0: np.ndarray, b1: np.ndarray, rate: float, x0, t: np.ndarray) -> np.ndarray:
    """Exact states (2, len(t)) of x' = A x + b0 + b1 exp(-rate t), x(0) = x0 (augmented eigen-solution)."""
    m = np.zeros((4, 4))
    m[:2, :2] = a
    m[:2, 2] = b0
    m[:2, 3] = b1
    m[3, 3] = -rate
    lam, v = np.linalg.eig(m)
    c = np.linalg.solve(v, np.array([x0[0], x0[1], 1.0, 1.0], dtype=np.complex128))
    return ((v[:2] * c) @ np.exp(lam[:, None] * t[None, :])).real


def _bd_df(a: np.ndarray, ir: np.ndarray):
    """Describing function of the shunt branch R166 + (R165 || leaking Q43 collector), stock values.

    ``a``: amplitude of the T-node swing (V); ``ir``: retrigger current into the T node (A), which
    biases the node negative, i.e. towards conduction.  Returns (s, beta, kappa): the mean relative
    rise of the resonance frequency over one cycle, the first-harmonic phase ripple inside the cycle,
    and the DC level of the node relative to its value without the leak."""
    m, alpha, v0 = _BD_LEAK
    g166, g165 = 1.0 / _BD_R166, 1.0 / _BD_R165
    gb0 = g166 * g165 / (g166 + g165)
    sin = np.sin((np.arange(64) + 0.5) * (_TWO_PI / 64))[None, :]
    a = np.append(np.maximum(a, 1e-4), 1e-4)[:, None]          # last row: small-signal reference
    ir = np.append(ir, 0.0)[:, None]
    b = ir / (gb0 + _BD_GPAR)                                   # DC level of the T node
    vc = (b - a * sin) * (g166 / (g166 + g165))                 # collector node (between R166 and R165)
    sg = 0.0
    for _ in range(14):                                         # Newton: collector current balance + DC balance
        vt = b - a * sin
        z = np.clip(-alpha * (vc - v0), -40.0, 40.0)
        sg = 1.0 / (1.0 + np.exp(-z))
        f = (vt - vc) * g166 + (m / alpha) * np.logaddexp(0.0, z) - vc * g165
        vc = vc + f / (g166 + g165 + m * sg)
        b = b + (ir - ((vt - vc) * g166).mean(axis=1, keepdims=True) - _BD_GPAR * b) / (gb0 + _BD_GPAR)
    ib = (b - a * sin - vc) * g166
    gb = -(ib * sin).sum(axis=1) * (2.0 / 64) / a[:, 0]                     # fundamental conductance
    ginc = g166 * (g165 + m * sg) / (g166 + g165 + m * sg)                  # incremental conductance
    s = np.sqrt(np.maximum(gb + _BD_GPAR, 1e-9) / (gb0 + _BD_GPAR)) - 1.0
    e = np.sqrt((ginc + _BD_GPAR) / (gb0 + _BD_GPAR)) - 1.0
    beta = (e * sin).sum(axis=1) * (2.0 / 64)
    kappa = b[:-1, 0] * (gb0 + _BD_GPAR) / np.minimum(ir[:-1, 0], -1e-12)
    return np.maximum(s[:-1] - s[-1], 0.0), np.maximum(beta[:-1] - beta[-1], 0.0), np.clip(kappa, 0.0, 1.0)


def _bd(vt: float, f0: float, decay: float, tone: float, info: dict | None = None) -> np.ndarray:
    """Bass drum: op-amp output in volts (see the module docstring)."""
    r2, c = _BD_R2, _BD_C
    rc = r2 * c
    loop = 0.618 + 1.2955 * decay * 1.1433 / (decay + 0.1433)
    sig = (2.0 - loop) / (2.0 * rc)
    tau = 1.0 / sig
    wd = _TWO_PI * f0
    g1 = 1.0 / _BD_R166 + _BD_GPAR
    g2 = (wd * wd + sig * sig) * rc * c

    def amat(g):
        return np.array([[-1.0 / rc, -1.0 / rc], [(g - (1.0 - loop) / r2) / c, -(1.0 - loop) / rc]])

    n = int((_BD_TSW + 9.7 * tau + 0.06) * SR)
    t = np.arange(n) / SR
    s = np.empty(n)

    # --- 0 .. 5 ms: Q43 on (130 Hz), driven by the trigger at the + input; exact linear solution
    a1 = amat(g1)
    bu = np.array([0.0, -(g1 + loop / r2) / c])
    tc = _BD_TE * math.log(max(_BD_K1 * vt / _BD_VD, 1.0001))       # how long D53 holds the clamp
    z = np.zeros(2)
    for ta, tb, k0, k1 in ((0.0, _BD_T1, vt * _BD_K0, vt * _BD_K1), (_BD_T1, _BD_T1 + tc, -_BD_VD, 0.0),
                           (_BD_T1 + tc, _BD_TSW, 0.0, -_BD_VD)):
        ia, ib = int(math.ceil(ta * SR - 1e-9)), int(math.ceil(tb * SR - 1e-9))
        st = _lin_states(a1, bu * k0, bu * k1, 1.0 / _BD_TE, z, np.append(t[ia:ib] - ta, tb - ta))
        s[ia:ib] = -(st[0, :-1] + st[1, :-1])
        z = st[:, -1]
    n0 = int(math.ceil(_BD_TSW * SR - 1e-9))

    # --- from 5 ms: Q43 off, retrigger current; linear decomposition into droop and oscillation
    m3 = np.zeros((3, 3))
    m3[:2, :2] = amat(g2)
    m3[1, 2] = _BD_IR / c
    m3[2, 2] = -1.0 / _BD_TR
    lam, v = np.linalg.eig(m3)
    cc = np.linalg.solve(v, np.array([z[0], z[1], 1.0], dtype=np.complex128))
    kr = int(np.argmin(np.abs(lam.imag) + np.abs(lam.real + 1.0 / _BD_TR)))
    qd0 = float((cc[kr] * v[0, kr]).real)                            # droop of the T node ...
    yd0 = float((-cc[kr] * (v[0, kr] + v[1, kr])).real)              # ... and of the output

    def start(w, k):                                                 # complex output amplitude at 5 ms
        q0, y0 = z[0] - k * qd0, -(z[0] + z[1]) - k * yd0            # oscillating part of the state
        return rc * (-sig + 1j * w) * (q0 - 1j * (y0 / rc + sig * q0) / w)

    tp = t[n0:] - _BD_TSW
    idx = np.unique(np.concatenate(([0], np.geomspace(1, len(tp) - 1, 220).astype(np.int64))))
    tg = tp[idx]                                                     # control grid for the sigh
    irg = _BD_IR * np.exp(-tg / _BD_TR)
    w0, sg, bg, kg, yc = wd, np.zeros(len(tg)), np.zeros(len(tg)), np.ones(len(tg)), 0j
    for _ in range(6):                                               # amplitude <-> frequency, self-consistent
        yc = start(w0, 1.0 - 0.65 * (1.0 - float(kg[0])))            # 0.65: fitted to a brute-force simulation
        wg = wd * (1.0 + sg)
        sg, bg, kg = _bd_df(abs(yc) * np.exp(-sig * tg) * np.sqrt(wg / w0) / (wg / wd * _BD_WNOM * rc), irg)
        w0 = wd * (1.0 + float(sg[0]))
    w = wd * (1.0 + np.interp(tp, tg, sg))
    beta = np.interp(tp, tg, bg)
    amp = abs(yc) * np.exp(-sig * tp) * np.sqrt(w / w0)              # adiabatic invariant: A ~ sqrt(w)
    ph0 = th0 = float(np.angle(yc))
    for _ in range(12):                                              # phase so that the wave is continuous
        ph0 = th0 + beta[0] * math.cos(ph0)
    phi = ph0 + w0 * tp[0] + _phase(w)
    s[n0:] = amp * np.cos(phi - beta * np.cos(phi)) + yd0 * np.exp(-tp / _BD_TR) * np.interp(tp, tg, kg)

    over = np.abs(s) - 11.0                                          # the op-amp's output stage near its
    hot = over > 0.0                                                 # +-13.5 V limit (full accent only)
    s[hot] = np.sign(s[hot]) * (11.0 + 2.5 * np.tanh(over[hot] / 2.5))

    # --- the trigger itself at the output (click): analytic spectrum, then the output filters
    nfft = fast_len(n + SR // 4)
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    sj = 2j * np.pi * f
    sj[0] = 1e-6j
    se = sj + 1.0 / _BD_TE
    edge = np.exp(-sj * _BD_T1)
    click = (vt * _BD_K0 * (1.0 - edge) / sj + vt * _BD_K1 * (1.0 - edge * math.exp(-_BD_T1 / _BD_TE)) / se
             - _BD_VD * edge * (1.0 - np.exp(-sj * tc)) / sj - _BD_VD * edge * np.exp(-sj * tc) / se)
    h = filt.response(f, [("lp1", 305.0 * (7200.0 / 305.0) ** tone), ("lp", 16000.0, 0.7071), ("hp1", 6.0)])
    y = np.fft.irfft((np.fft.rfft(s, nfft) + click * SR) * h, nfft)[:n]
    if info is not None:
        info.update(tau=tau, f0=f0, w=w / _TWO_PI, amp=amp, n0=n0, raw=s, beta=beta, droop=yd0)
    return y


# ----------------------------------------------------------------------------- snare drum

_SD_NOISE = 0.22          # noise level at the VCA (V rms): see the calibration in the module docstring
_SD_NRMS = 0.552          # RMS of the unit noise source behind the snare filters
_SD_K, _TOM_K = 2.0, 1.4  # expected peak of drum + noise = max(|drum| + K * noise RMS), fitted over seeds


def _sd(vt: float, ratio: float, dm: float, tone: float, snappy: float, rng):
    drift = 2.0 ** (rng.normal(0.0, 2.5, 2) / 1200.0)
    tl, th, tn = 0.026 * dm, 0.008 * dm, 0.020 * dm
    n = int((9.0 * tl + 0.04) * SR)
    t = np.arange(n) / SR
    width = 1.0e-3 / ratio                               # the excitation keeps its shape when tuned
    x = min(max(tone, 1e-3), 1.0)                        # TONE pot: wiper between the two drums
    ga, gb, gl = 1.0 / (x * 100e3), 1.0 / ((1.0 - x) * 100e3 + 47e3), 1.0 / 100e3
    fl = 238.0 * ratio * drift[0]
    # low drum: the trigger reaches the T node through 100 k (a current pulse: sine start) and through
    # 6.8 nF in parallel (two spikes: cosine start, a plateau between two steep edges)
    low = 0.2343 * _ring(t, fl, tl, width) + 0.2505 * _ring_d(t, fl, tl, width, 40e-6 / ratio)
    drums = (ga * low + gb * 0.5565 * _ring(t, 476.0 * ratio * drift[1], th, width)) * (0.825 * vt / (ga + gb + gl))
    vc = max(vt * (1.0 + 10.0 * snappy) / 11.0 - 0.5, 0.0)
    # C51 / C52 empty through 2 x 15 k into the VCA only: its swing starts at 0.75 Vc less the
    # saturation voltage and decays by itself, without a cut-off
    env = max(0.75 * vc - 0.45, 0.0) * _rise(t, 1.5e-3) * np.exp(-t / tn)
    ref = np.abs(drums)                                  # level reference: drums + typical noise peak
    out = drums
    if float(env.max()) > 0.0:
        src = np.tanh(3.0 * gen.white(n, rng)) * 1.11    # the noise generator runs close to clipping
        out = out + filt.eq(src * env * (3.06 * _SD_NOISE), [("hp", 2750.0, 0.73), ("hp1", 589.0)], tail=0.05)
        ref = ref + env * (_SD_K * 3.06 * _SD_NOISE * _SD_NRMS)
    tick = 0.65 * 4.6e-6 * SR * vt                       # trigger edges through the summing stage
    out[0] += tick
    out[min(n - 1, int(round(width * SR)))] -= tick
    return filt.eq(out, [("lp1", 8800.0)], tail=0.05), float(ref.max())


# ----------------------------------------------------------------------------- toms and congas

# voice: (Hz at tune 0, Hz at the top of the TUNING pot (shunt = 1.0 k), C1, tau, noise (tau, low-pass))
_TOMS = {
    "lt": (90.0, 97.0, 56e-9, 0.0918, (0.0858, 400.0)),
    "mt": (135.0, 150.1, 35.2e-9, 0.0577, (0.0726, 480.0)),
    "ht": (185.0, 203.7, 27e-9, 0.0443, (0.0726, 720.0)),
    "lc": (185.0, 214.5, 47.6e-9, 0.0780, None),
    "mc": (280.0, 309.0, 27e-9, 0.0443, None),
    "hc": (400.0, 452.3, 21.3e-9, 0.0350, None),
}
_TOM_R2 = 820e3
_TOM_IS, _TOM_NVT = 0.456e-6, 0.039        # 1S188FM germanium diode
_TOM_AMP = 0.5                             # resonator output amplitude per volt of trigger
_TOM_EDGE = 0.15e-3                        # time constant of the trigger spike that starts a tom (s)
_TOM_LP = ("lp1", 1930.0)                  # summing stage: 1 nF across 470 k || 100 k (level pot at maximum)


def _diode_bend(a_max: float, r_s: float, r_p: float):
    """Describing function of the tom shunt r_s + (r_p || antiparallel Ge diodes): relative frequency
    rise against the T-node swing amplitude a (V).  Returns (a, s)."""
    a = np.linspace(1e-3, max(a_max, 0.02), 64)[:, None]
    vt = a * np.sin((np.arange(32) + 0.5) * (math.pi / 32))[None, :]
    vd = vt * (r_p / (r_p + r_s))
    for _ in range(28):                                 # Newton from above (convex): voltage on the diodes
        u = np.minimum(vd / _TOM_NVT, 40.0)
        f = vd + r_s * (vd / r_p + 2.0 * _TOM_IS * np.sinh(u)) - vt
        vd = vd - f / (1.0 + r_s / r_p + r_s * (2.0 * _TOM_IS / _TOM_NVT) * np.cosh(u))
    i = vd / r_p + 2.0 * _TOM_IS * np.sinh(np.minimum(vd / _TOM_NVT, 40.0))
    g = (i * vt).sum(axis=1) / (vt * vt).sum(axis=1)
    return a[:, 0], np.maximum(np.sqrt(g / g[0]) - 1.0, 0.0)


def _tom(voice: str, vt: float, ratio: float, dm: float, breath: float, rng, info: dict | None = None):
    f_nom, f_top, c1, tau, noise = _TOMS[voice]
    f0 = f_nom * ratio * 2.0 ** (rng.normal(0.0, 2.0) / 1200.0)
    tau *= dm
    n = int((9.0 * tau + 0.05) * SR)
    t = np.arange(n) / SR
    amp = _TOM_AMP * vt * np.exp(-t / tau)                           # volts at the resonator output
    r_sh = 1000.0 * (f_top / f0) ** 2                                # shunt for this pitch
    r_p = min(1000.0, r_sh)                                          # the part bridged by the diodes
    k = _TWO_PI * f0 * c1 * _TOM_R2                                  # output swing / T-node swing
    tab_a, tab_s = _diode_bend(amp[0] / k, r_sh - r_p, r_p)
    bend = np.interp(amp / k, tab_a, tab_s)
    # The differentiated trigger edge is a current spike into the T node: the resonator answers with
    # a decaying cosine, i.e. the drum starts on a steep edge (the "tock"), not from a zero crossing.
    y = amp * np.sqrt(1.0 + bend) * np.cos(_phase(_TWO_PI * f0 * (1.0 + bend))) * _rise(t, _TOM_EDGE / ratio)
    y = filt.eq(y, [("hp1", 12.0), _TOM_LP], tail=0.1)               # output coupling, summing stage
    ref = None                                                       # congas: exact peak levelling
    if noise is not None and breath > 0.0:
        tn, lp = noise
        nz = filt.eq(gen.white(n, rng), [("lp1", lp), ("hp1", 154.0), _TOM_LP], tail=0.05)     # Roland's "pink"
        # Q52: 39 nF, charged by the trigger, feeds the base through 2.2 M; the stage is saturated (full
        # gain) while the base current exceeds 0.79 uA, then the gain falls with it: a plateau on accents,
        # an exponential tail, no cut-off - and nearly the same noise whatever the accent
        k = 1.738 / max(vt - 1.2, 1e-3)
        env = _rise(t, 0.2e-3) / (1.0 + k * np.exp(np.minimum(t / (tn * dm), 60.0)))
        gn = 0.324 * breath                                          # noise RMS (V) at full gain
        ref = float(np.max(np.abs(y) + env * (_TOM_K * gn)))         # drum + typical noise peak
        y = y + nz * env * (gn / _rms(nz))
    if info is not None:
        info.update(f0=f0, bend=bend, tau=tau)
    return y, ref


# ----------------------------------------------------------------------------- rim shot, claves

def _rs(vt: float, ratio: float, dm: float, rng) -> np.ndarray:
    k = 8
    n = int(0.085 * SR)
    n += n & 1
    t = np.arange(n * k) / (SR * k)
    drift = 2.0 ** (rng.normal(0.0, 3.0, 2) / 1200.0)
    width = 1.0e-3 / ratio
    x = 0.5 * vt * (0.0303 * _ring(t, 455.0 * ratio * drift[0], 0.0047 * dm, width)
                    - 0.303 * _ring(t, 1667.0 * ratio * drift[1], 0.0024 * dm, width))
    y = np.exp(-t / (0.0047 * dm)) * (np.tanh(x / 0.04 + 0.25) - math.tanh(0.25))    # swing VCA as a switch
    y = _down(y, k)
    y = filt.eq(y, [("lp1", 3390.0), ("hp", _fc(589.5 * ratio), 2.87)], tail=0.05)
    return _gate(y, 0.047, 0.062)


def _cl(vt: float, ratio: float, dm: float, rng) -> np.ndarray:
    tau = 0.011 * dm
    n = int((8.0 * tau + 0.03) * SR)
    t = np.arange(n) / SR
    f = min(2500.0 * ratio * 2.0 ** (rng.normal(0.0, 2.0) / 1200.0), 0.45 * SR)
    y = vt * _ring(t, f, tau, 1.0e-3 / ratio)
    return _gate(y, 0.047 + 3.0 * tau, 0.062 + 3.0 * tau)


# ----------------------------------------------------------------------------- hand clap, maracas

def _cp(ratio: float, dm: float, shelf, rng):
    tail_tau = 0.065 * dm
    n = int((7.5 * tail_tau + 0.06) * SR)
    t = np.arange(n) / SR
    period = 0.012 * (1.0 + 0.03 * float(rng.normal()))             # sawtooth period (component spread)
    last = 0.030 * (1.0 + 0.02 * float(rng.normal()))                # end of the 30 ms window
    fb = 1200.0 * ratio

    def band(f):                                                     # treble lift, then the band-pass
        return (1.0 + 1j * f / 3300.0) / (1.0 + 1j * f / 12100.0) * filt.h_bp2(f, _fc(fb), 1.9)

    src = filt.apply_response(gen.white(n, rng), band, tail=0.05)
    env = np.zeros(n)
    for i in range(3):                                               # three teeth, each cut by the next
        a, b = int(i * period * SR), int((last if i == 2 else (i + 1) * period) * SR)
        env[a:b] = np.exp(-(t[a:b] - i * period) / 0.0021)
    a = int(last * SR)
    env[a:] = np.exp(-(t[a:] - last) / 0.0025)
    burst = filt.eq(src * env, [("hp1", _fc(1600.0 * ratio))], tail=0.05)
    tenv = _rise(t, 0.013) * np.exp(-t / tail_tau)
    lo = filt.eq(src, [("lp1", _fc(884.0 * ratio)), ("hp1", _fc(720.0 * ratio))], tail=0.05)
    hi = filt.eq(src, [("hp1", _fc(1600.0 * ratio))], tail=0.05)
    y = burst + lo * tenv * (db2lin(-11.5) * _rms(hi) / (float(tenv.max()) * _rms(lo)))
    if shelf is not None:
        y, hi = filt.eq(y, [shelf], tail=0.02), filt.eq(hi, [shelf], tail=0.02)
    return y, _CREST["cp"] * _rms(hi)


def _ma(ratio: float, dm: float, shelf, rng):
    td = 0.0095 * dm
    n = int((9.0 * td + 0.05) * SR)
    t = np.arange(n) / SR
    env = _rise(t, 0.005) * np.exp(-t / td)
    spec = [("hp1", _fc(1061.0 * ratio)), ("hp", _fc(10620.0 * ratio), 2.27)] + ([shelf] if shelf else [])
    gain = math.sqrt(float(np.mean(np.abs(filt.response(np.linspace(0.0, SR / 2, 1025), spec)) ** 2)))
    # the high-pass leaves white noise flat up to the top, an eighth of it over 20 kHz; the output stage and any
    # recorder stop at 20 kHz. That cut is not part of the level (``gain``): what is heard stays as loud
    return filt.eq(gen.white(n, rng) * env, spec + [("blp", 20000.0, 8)], tail=0.05), \
        _CREST["ma"] * gain * float(env.max())


# ----------------------------------------------------------------------------- metal: cb, ch, oh, cy

# Typical peak of the noise-like voices relative to their stationary RMS (medians over 96 seeds): they
# are levelled by their energy, because the peak of one burst is a matter of luck, see ``hit``.
_CREST = {"cp": 2.52, "ma": 2.97, "oh": 2.50, "ch": 3.00, "cy": 3.02, "cb": 1.77}

_METAL_HZ = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)
_DUTY = 0.4798                             # Schmitt-trigger duty cycle
_SQ_V = 0.01975                            # each 5 V square behind 120 k into the 1 k mixing resistor (V)
_VT = 0.0265                               # thermal voltage of the VCA transistors (V)
_VCA_TC = 81e-6                            # base clamp: 22 nF * Vt / 7.2 uA of bias current (s)
_VCA_TN = 132e-6                           # collector node: 33 k * 4 nF (s)
_VCA_K = 1.0 + 1.42 / 3.0                  # saturated transistor: sink / demand at a swing of 3 V
_VSAT = 0.049                              # swing-VCA cut-off (0.62 V) re a full-accent envelope (12.7 V)
_VBUF = 0.094                              # the same behind an emitter follower (open hat): 1.2 V
_THR = 0.07                                # cut-off used for the cymbal's three VCAs
_SOFT = 0.0032                             # 40 mV: below this swing the transistor no longer saturates
_RISE = 0.15e-3                            # the envelope capacitors charge through the trigger transistor (s)
_CY_BODY = 0.23                            # cymbal body band re the sizzle band (stationary RMS)
_BANK_N = 8 * SR                           # samples of one oscillator-bank render (at 2 .. 16 x SR)
_BANK_OS = (2, 3, 4, 5, 6, 8, 10, 12, 15, 16)                    # oversampling factors that divide it
_BANK: dict = {}                           # (pitch ratio, band) -> rendered oscillator table
_OUT_LP = ("lp1", 8770.0)                  # output amplifiers of cy, oh, ch: 220 pF across 470 k || 100 k (level
                                           # pot at maximum, as for every voice here)


def _cy_specs(ratio: float):
    """Filters behind the three cymbal VCAs (sizzle, upper band, body), each with the output stage."""
    return ([("hp1", _fc(7090.0 * ratio)), ("hp", _fc(8840.0 * ratio), 4.4), _OUT_LP],     # 3.3 n / 6.8 k, IC5a
            [("hp", _fc(8840.0 * ratio), 1.0), _OUT_LP],                                   # IC5b
            [("hp", _fc(2498.0 * ratio), 0.965), ("lp1", _fc(3900.0 * ratio)), ("hp1", 1061.0), _OUT_LP])
                                                                      # Q25, 100 k / 3.3 nF, 10 nF into 15 k


def _keep(key, tab):
    """Put a table into the cache; the oldest entries go when it is full."""
    try:
        while len(_BANK) >= 12:
            _BANK.pop(next(iter(_BANK)))
    except (KeyError, RuntimeError, StopIteration):
        pass
    _BANK[key] = tab
    return tab


def _lp1(x: np.ndarray, tau: float, y0: float, floor: bool = False) -> np.ndarray:
    """One-pole low-pass y' = (x - y) / tau (tau in samples) of a piecewise-linear x, exact, without a
    Python loop over the samples: y[k] a**-k is a running sum.  With ``floor`` the state cannot fall
    below zero (a clamped node): the running sum is reflected at zero."""
    h = 1.0 / tau
    a = math.exp(-h)
    c = (1.0 - a) / h
    d = np.empty(len(x))
    d[0] = (1.0 - a) * x[0]
    d[1:] = (c - a) * x[:-1] + (1.0 - c) * x[1:]
    m = max(1, min(4096, int(500.0 * tau)))                          # block: a ** -m stays finite
    w = a ** -np.arange(1.0, m + 1.0)
    out = np.empty(len(x))
    y = float(y0)
    for i in range(0, len(x), m):
        k = min(m, len(x) - i)
        z = y + np.cumsum(d[i:i + k] * w[:k])
        if floor:
            z -= np.minimum.accumulate(np.minimum(z, 0.0))
        z /= w[:k]
        out[i:i + k] = z
        y = float(z[-1])
    return out


def _swing(v: np.ndarray, tau_c: float, tau_n: float) -> np.ndarray:
    """Collector node of a swing-type VCA, 0 (saturated) .. 1 (envelope voltage), for the periodic base
    signal ``v`` (volts); time constants in samples.  The base coupling capacitor and the bias resistor
    clamp the drive, so that the transistor conducts exp(v / Vt) relative to its own running mean
    (tau_c); whenever that exceeds what the 33 k from the envelope can deliver the node is pulled to the
    saturation voltage, and in between it recharges with tau_n: a train of rounded pulses whose flanks
    sit on the positive peaks of the band signal."""
    ex = np.exp(v * (1.0 / _VT))
    pre = min(len(ex), int(20.0 * max(tau_c, tau_n)))               # run-in on the end of the period
    ex = np.concatenate((ex[len(ex) - pre:], ex))
    g = 1.0 - _VCA_K * ex / _lp1(ex, tau_c, float(ex.mean()))
    return _lp1(g, tau_n, 0.0, True)[pre:]


def _h_bpf(f: np.ndarray, c: float, r_in: float, c_in: float) -> np.ndarray:
    """Bridged-T band-pass of the metal voices (82 k across two capacitors c, 560 R shunt), driven
    through r_in + c_in from the 1 k mixing node: -Zf / Zin.  6 dB / oct below, 12 dB / oct above."""
    s = 2j * np.pi * np.maximum(f, 1e-3)
    zf = 82e3 * (1.0 + 2.0 * s * 560.0 * c) / (1.0 + 2.0 * s * 560.0 * c + s * s * (560.0 * 82e3 * c * c))
    return -zf / (r_in + 950.0 + 1.0 / (s * c_in))


def _bank(ratio: float, body: bool) -> np.ndarray:
    """The six oscillators behind a band-pass filter and a swing-type VCA with a constant envelope: the
    7.1 kHz band or, with ``body``, the cymbal's 3.44 kHz band, as the VCA's node waveform per volt of
    swing (mean removed).  The oscillators never stop on the machine and everything up to here is
    stationary, so this is rendered once per pitch (lazily) and every hit gates another stretch of it.
    A table holds a whole number of cycles of every oscillator (frequencies rounded to 1 / length, at
    most 2 cents), so the band signal is synthesised exactly in the frequency domain and the table is
    exactly periodic: it is read round its end.  The VCA runs at 6 x SR (3.44 kHz band: 3 x; times the
    root of the pitch ratio, the table getting shorter: 1.33 s / 2.67 s at tune 0), then everything above
    SR / 2 is dropped; against a 64 x render the error is 47 dB below the signal."""
    key = (round(ratio, 5), bool(body))
    tab = _BANK.get(key)
    if tab is None:
        need = (3.0 if body else 6.0) * math.sqrt(ratio) - 1e-9
        k_os = next((k for k in _BANK_OS if k >= need), _BANK_OS[-1])
        big, n, fs = _BANK_N, _BANK_N // k_os, float(k_os * SR)
        rng = rng_for("tr808", "oscillator bank")                     # this unit's trimmers, once and for all
        ph = rng.random(len(_METAL_HZ))
        drift = 2.0 ** (rng.normal(0.0, 3.0, len(_METAL_HZ)) / 1200.0)
        sp = np.zeros(big // 2 + 1, dtype=np.complex128)
        for i, f in enumerate(_METAL_HZ):
            cyc = max(1, int(round(f * ratio * drift[i] * big / fs)))    # cycles in the table = bin of harmonic 1
            k = np.arange(1, int(0.45 * big) // cyc + 1)
            amp = (4.0 / math.pi) / k * np.sin(math.pi * _DUTY * k)   # pulse of duty _DUTY, centred on phase 0
            sp[k * cyc] += (0.5 * big * _SQ_V) * amp * np.exp(2j * math.pi * ph[i] * k)
        used = np.flatnonzero(sp)
        parts = (6.8e-9, 33e3, 3.3e-9) if body else (3.3e-9, 22e3, 1.0e-9)
        sp[used] *= _h_bpf(used * (fs / big / ratio), *parts)
        w = _swing(np.fft.irfft(sp, big), _VCA_TC * fs / ratio, _VCA_TN * fs / ratio)
        spw = np.fft.rfft(w)[: n // 2 + 1]
        spw[0] = 0.0
        tab = _keep(key, (np.fft.irfft(spw, n) * (1.0 / k_os)).astype(np.float32))
    return tab


def _stretch(tab: np.ndarray, at: int, n: int) -> np.ndarray:
    """n samples of a periodic table from ``at`` on."""
    return np.take(tab, np.arange(at, at + n), mode="wrap").astype(np.float64)


def _cy_bank(ratio: float):
    """Both bands for the cymbal and the stationary RMS behind each of its three path filters."""
    key = (round(ratio, 5), "cy")
    tab = _BANK.get(key)
    if tab is None:
        b7, b3 = _bank(ratio, False), _bank(ratio, True)
        rms = tuple(_rms(filt.eq(x[:2 * SR].astype(np.float64), spec, tail=0.02)[480:])
                    for x, spec in zip((b7, b7, b3), _cy_specs(ratio)))
        tab = _keep(key, (b7, b3, rms))
    return tab


def _swing_level(s: np.ndarray) -> np.ndarray:
    """Output of a swing VCA against its swing s (envelope minus cut-off, full accent = 1): proportional
    to s, fading to a square law where the transistor stops saturating."""
    return s * s / (s + _SOFT)


def _chop(k: np.ndarray, x_off: float, x_on: float) -> np.ndarray:
    """Fourier coefficients c[k] of the cowbell's chopper wave: the 2.2 nF capacitor behind a switching
    transistor charges towards the envelope (1) while the transistor is off (the first 1 - duty of the
    period, time constant = period / x_off) and is emptied when it conducts (period / x_on)."""
    d = 1.0 - _DUTY
    top = 1.0 - math.exp(-d * x_off)                                  # reached at the end of the off phase
    low = top * math.exp(-_DUTY * x_on)                               # left at the end of the on phase
    top = 1.0 - (1.0 - low) * math.exp(-d * x_off)
    jw = 2j * math.pi * k
    edge = np.exp(-jw * d)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(k == 0, d + 0j, (1.0 - edge) / jw)
    c = c - (1.0 - low) * (1.0 - edge * math.exp(-d * x_off)) / (x_off + jw)
    return c + top * edge * (1.0 - math.exp(-_DUTY * x_on)) / (x_on + jw)


def _cb(lvl: float, ratio: float, dm: float, shelf, rng):
    t2 = 0.1395 * dm
    n = int((t2 * math.log(max(0.215 * lvl / 0.02, 1.5)) + 0.03) * SR)
    t = np.arange(n) / SR
    # C9 (0.47 uF, charged through 1 k) shares its charge with C34 (1 uF) through 33 k, and both feed
    # the two choppers through 100 k each
    e = lvl * (0.785 * np.exp(-t / 0.0087) + 0.215 * np.exp(-t / t2))
    env = _knee(e, 0.045, 0.004) * _rise(t, 0.47e-3)
    ph = rng.random(2)
    drift = 2.0 ** (rng.normal(0.0, 3.0, 2) / 1200.0)
    x = np.zeros(n, dtype=np.complex128)
    for i, f0 in enumerate((540.0, 800.0)):
        f = min(f0 * ratio * drift[i], 0.45 * SR)
        k = np.arange(0, max(1, int(0.45 * SR / f)) + 1)
        c = _chop(k.astype(np.float64), 1.0 / (f0 * 242e-6), 1.0 / (f0 * 22e-6))
        c[1:] *= 2.0
        z = np.exp(1j * (_TWO_PI * f * t + _TWO_PI * float(ph[i])))
        zk = np.ones(n, dtype=np.complex128)
        x += c[0]
        for ck in c[1:]:                                              # additive, band-limited
            zk *= z
            x += ck * zk
    spec = [("hp", _fc(861.6 * ratio), 6.31), ("hp1", _fc(329.0 * ratio))]
    ref = _CREST["cb"] * float(_knee(np.array([lvl]), 0.045, 0.004)[0])
    if shelf is not None:                                 # a rising shelf lifts the peak by 0.08 dB per dB
        spec, ref = spec + [shelf], ref * db2lin(0.08 * max(shelf[2], 0.0))
    return filt.eq(x.real * env, spec, tail=0.05), ref


def _ch_swing(lvl: float):
    """Closed hat: swing (V) of the VCA node on a 0.25 ms grid.  C63 (0.47 uF) has no buffer: it empties
    through 33 k into the VCA itself, which draws current for the fraction ``lam`` of the time (falling
    from 0.9 for a small swing to 0.64 at 12 V), and through 330 k into the base of the transistor that
    chokes the open hat.  No cut-off: the swing itself decays, ever more exponentially."""
    s = max(12.7 * lvl - 0.62, 1e-3)
    out = [s]
    stop = 1.5e-4 * s
    while s > stop and len(out) < 6000:
        lam = min(max(0.805 - 0.066 * math.log(s), 0.3), 0.95)
        s *= math.exp(-0.25e-3 * (lam / 0.0155 + 1.0 / 0.155))
        out.append(s)
    return np.array(out) * (1.0 / 12.7)


def _hat(is_open: bool, lvl: float, ratio: float, decay: float, shelf, at: int):
    if is_open:
        # C62 holds the level (droop tau 0.40 s) until the timer (VR3 2 M, C60) lets Q22 / Q23 discharge it
        hold = 0.033 + 0.78 * decay
        left = lvl * math.exp(-hold / 0.40)
        floor = _VBUF - 6.0 * 0.004
        n = int((hold + 0.043 * math.log(left / floor) if left > floor else 0.40 * math.log(lvl / floor)) * SR)
        n += int(0.01 * SR)
        t = np.arange(n) / SR
        e = lvl * np.exp(-t / 0.40 - np.maximum(t - hold, 0.0) / 0.043)
        env = _swing_level(_knee(e, _VBUF, 0.004))
        top = lvl - _VBUF
        hp, hp1 = 7830.0, 8680.0
    else:
        grid = _ch_swing(lvl)
        dt = 0.25e-3 * 4.0 ** (decay - 0.5)
        n = int((len(grid) * dt + 0.005) * SR)
        t = np.arange(n) / SR
        env = _swing_level(np.interp(t, np.arange(len(grid)) * dt, grid, right=0.0))
        top = float(grid[0])
        hp, hp1 = 11750.0, 10260.0
    env *= _rise(t, _RISE)
    x = _stretch(_bank(ratio, False), at, n)
    spec = [("hp", _fc(hp * ratio), 2.5), ("hp1", _fc(hp1 * ratio)), _OUT_LP] + ([shelf] if shelf else [])
    nfft = fast_len(n)
    sp = np.fft.rfft(x, nfft) * filt.response(np.fft.rfftfreq(nfft, 1.0 / SR), spec)
    level = math.sqrt(2.0 * float(np.sum(sp.real ** 2 + sp.imag ** 2)) / (nfft * n))    # stationary RMS
    return filt.eq(x * env, spec, tail=0.02), _CREST["oh" if is_open else "ch"] * level * top


def _cy(lvl: float, ratio: float, decay: float, tone: float, at: int, onset: bool = False):
    tau_m = 0.46 + 1.22 * decay - 0.12 * decay * decay               # main envelope (decay pot)
    tau_2 = 0.10 * 3.0 ** decay
    kw = 0.004
    full = int((min(tau_m * math.log(lvl / (_THR - 6.0 * kw)), 5.0) + 0.06) * SR)
    n = min(full, 4096) if onset else full                           # the first 85 ms hold the peak
    t = np.arange(n) / SR
    b7, b3, rms = _cy_bank(ratio)
    main = lvl * np.exp(-t / tau_m)
    # sizzle: C38 (1 uF) shares its charge with C37 (2.2 uF) through 22 k and both empty through 39 k into
    # the VCA alone, which conducts 80 % of the time: no cut-off, the swing itself decays
    e3 = max(lvl - _VSAT, 0.0) * (0.797 * np.exp(-t / 0.0123) + 0.203 * np.exp(-t / 0.192)) * _rise(t, _RISE)
    e2 = _knee(_rise(t, 0.004) * (0.77 * lvl * np.exp(-t / tau_2) + 0.23 * main), _THR, kw)
    e1 = _knee(_rise(t, 0.073) * main, _THR, kw)
    hi = db2lin(12.0 * (tone - 0.5))                                  # TONE: level of the upper bands
    gains = (hi, 0.7 * hi, _CY_BODY / math.sqrt(hi))
    out = np.zeros(n + int(0.02 * SR))
    for band, env, spec, gain, r in zip((b7, b7, b3), (e3, e2, e1), _cy_specs(ratio), gains, rms):
        env = _swing_level(env)
        nz = np.flatnonzero(env > 3e-6)
        if len(nz):                                                   # each VCA only while it is open
            m = int(nz[-1]) + 1
            y = filt.eq(_stretch(band, at, m) * env[:m], spec, tail=0.02, keep_tail=True)
            out[:len(y)] += y * (gain / r)
    out = out[:n]
    if full >= int(5.0 * SR) and not onset:
        out = fade(out, 0.0, 0.25)
    return out, _CREST["cy"] * hi * (lvl - _THR)


# ----------------------------------------------------------------------------- public builder

_TRIES = 12                                # draws of a hit with noise / free oscillators in it ...
_ACCEPT = 0.058                            # ... until its peak is within 0.5 dB of the typical one


def _level(vel: float, depth: float) -> float:
    """Target sample peak: -3 dBFS at vel 1; unaccented steps ``depth`` dB lower, then linear in vel."""
    if vel >= 0.6:
        return db2lin(-3.0 - depth * (1.0 - vel) / 0.4)
    return db2lin(-3.0 - depth) * vel / 0.6


def hit(voice: str = "bd", vel: float = 1.0, tune: float = 0.0, decay: float = 0.5, tone: float = 0.5,
        snappy: float = 0.5, seed: int = 0) -> np.ndarray:
    """One TR-808 hit: mono float32, dry, onset at sample 0, natural decay (see the module docstring)."""
    name = str(voice).strip().lower()
    v = name if name in VOICES else _ALIAS.get(name, "bd")
    vel = _num(vel, 1.0, 0.0, 1.0)
    tune = _num(tune, 0.0, -24.0, 24.0)
    decay = _num(decay, 0.5, 0.0, 1.0)
    tone = _num(tone, 0.5, 0.0, 1.0)
    snappy = _num(snappy, 0.5, 0.0, 1.0)
    try:
        seed = int(seed)
    except (TypeError, ValueError, OverflowError):
        seed = 0
    if vel < 1e-3:
        return np.zeros(int(0.05 * SR), dtype=np.float32)
    rng = rng_for("tr808", v, seed)
    acc = max(0.0, (vel - 0.6) / 0.4)                                  # accent amount 0..1
    vt = (4.0 * 3.5 ** acc if vel >= 0.6 else 4.0 * math.sqrt(vel / 0.6)) * (1.0 + 0.01 * float(rng.normal()))
    lvl = 0.5 ** (1.0 - acc)                                           # envelope start of the metal voices
    ratio = 2.0 ** (tune / 12.0)
    dm = 4.0 ** (decay - 0.5)
    shelf = None
    if abs(tone - 0.5) > 1e-3:                                         # the tone extension
        shelf = ("hs", _fc(_TONE_HZ.get(v, 3000.0) * ratio), 12.0 * (tone - 0.5))
    ref = None                                                         # expected peak, where one is known
    if v == "bd":
        y, shelf = _bd(vt, BASE_HZ["bd"] * ratio, decay, tone), None
    elif v == "rs":
        y = _rs(vt, ratio, dm, rng)
    elif v == "cl":
        y = _cl(vt, ratio, dm, rng)
    else:
        def build(r):
            if v == "sd":
                return _sd(vt, ratio, dm, tone, snappy, r), 0
            if v in _TOMS:
                return _tom(v, vt, ratio, dm, 2.0 * snappy, r), 0
            if v == "cp":
                return _cp(ratio, dm, shelf, r), 0
            if v == "ma":
                return _ma(ratio, dm, shelf, r), 0
            if v == "cb":
                return _cb(lvl, ratio, dm, shelf, r), 0
            if v == "cy":
                at = int(r.integers(0, int(0.9 * SR)))                 # which stretch of the bank
                return _cy(lvl, ratio, decay, tone, at, True), at
            at = int(r.integers(0, SR))
            return _hat(v == "oh", lvl, ratio, decay, shelf, at), at

        # Voices with noise or free-running oscillators: the largest sample of one hit is a matter of
        # luck (up to 4 dB above the typical peak of a closed hat).  The gain comes from the circuit
        # quantities (``ref``); a hit whose peak is not within 0.5 dB of the typical one is drawn again
        # (another stretch of noise, another moment of the oscillators), so level and peak both hold.
        best = None
        for k in range(_TRIES):
            (y, ref), at = build(rng if k == 0 else rng_for("tr808", v, seed, k))
            p = max(float(np.max(np.abs(y[3:]))), 0.75 * abs(float(y[2])), 0.25 * abs(float(y[1])))    # as faded in
            dev = abs(math.log(p / ref)) if ref and p > 0.0 else 0.0
            if best is None or dev < best[0]:
                best = (dev, y, ref, at)
            if dev <= _ACCEPT:
                break
        _, y, ref, at = best
        if v == "cy":
            y, ref = _cy(lvl, ratio, decay, tone, at)
        if v not in _TOMS:
            shelf = None                                               # own tone control, or shelf built in
    if shelf is not None:
        y = filt.eq(y, [shelf], tail=0.02)
    y = fade(trim_tail(y, -72.0, 0.02), 3.0 / SR, 0.0)
    p = float(np.max(np.abs(y)))
    if not math.isfinite(p) or p <= 0.0:
        return np.zeros(int(0.05 * SR), dtype=np.float32)
    target = _level(vel, _DEPTH.get(v, 7.5))
    g = target / ref if ref and math.isfinite(ref) and ref > 0.0 else target / p
    g = min(max(g, target / (1.109 * p)), 1.109 * target / p)         # the sample peak stays within +-0.9 dB
    return np.ascontiguousarray(y * g, dtype=np.float32)


# ----------------------------------------------------------------------------- sound sheet

def _write_wav(path: str, x: np.ndarray) -> None:
    import wave
    q = np.clip(np.round(np.asarray(x, dtype=np.float64) * 8388607.0), -8388608, 8388607).astype("<i4")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(q.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())


def _sheet(outdir: str) -> None:
    """Render the labelled sound sheet: one WAV per voice / setting, a pattern, and an index."""
    import os
    os.makedirs(outdir, exist_ok=True)
    items = []
    for v in VOICES:
        items.append((f"{v}_accent", dict(voice=v, vel=1.0)))
        items.append((f"{v}_normal", dict(voice=v, vel=0.5)))
    for d in (0.0, 0.25, 0.75, 1.0):
        items.append((f"bd_decay{int(d * 100):03d}", dict(voice="bd", decay=d)))
    for k in (0.0, 1.0):
        items.append((f"bd_tone{int(k * 100):03d}", dict(voice="bd", tone=k)))
        items.append((f"sd_tone{int(k * 100):03d}", dict(voice="sd", tone=k)))
        items.append((f"sd_snappy{int(k * 100):03d}", dict(voice="sd", snappy=k)))
        items.append((f"cy_tone{int(k * 100):03d}", dict(voice="cy", tone=k)))
        items.append((f"cy_decay{int(k * 100):03d}", dict(voice="cy", decay=k)))
        items.append((f"oh_decay{int(k * 100):03d}", dict(voice="oh", decay=k)))
        items.append((f"ch_tone{int(k * 100):03d}", dict(voice="ch", tone=k)))
    for st in (-5, -2, 3, 7):
        items.append((f"bd_boom_tune{st:+d}", dict(voice="bd", decay=1.0, tone=0.0, tune=st, vel=0.8)))
    for v in ("lt", "ht", "lc", "hc", "cb", "sd"):
        items.append((f"{v}_tune+4", dict(voice=v, tune=4.0)))
    lines = []
    seq = []
    for name, kw in items:
        y = hit(**kw)
        _write_wav(os.path.join(outdir, f"808_{name}.wav"), y)
        peak = 20.0 * math.log10(float(np.max(np.abs(y))))
        lines.append(f"808_{name}.wav  {len(y) / SR:6.3f} s  peak {peak:6.2f} dBFS  {kw}")
        if name.endswith("_accent"):
            seq.append(y)
    step = int(0.75 * SR)                                # every voice in VOICES order, one every 0.75 s
    allv = np.zeros(step * len(seq) + int(5.2 * SR), dtype=np.float32)
    for i, y in enumerate(seq):
        allv[i * step: i * step + len(y)] += y
    _write_wav(os.path.join(outdir, "808_all_voices.wav"), allv * 0.7)
    lines.append("808_all_voices.wav  the sixteen accented voices, one every 0.75 s: " + " ".join(VOICES))
    hats = np.zeros(2 * SR + SR // 2, dtype=np.float32)
    for i in range(8):                                   # the same hat eight times: what the seed does
        y = hit("ch", vel=0.8, seed=i)
        hats[i * (SR // 4): i * (SR // 4) + len(y)] += y
    _write_wav(os.path.join(outdir, "808_ch_eight_seeds.wav"), hats)
    lines.append("808_ch_eight_seeds.wav  closed hat, vel 0.8, seeds 0..7, one every 0.25 s")
    # Two bars of sixteenths at 160 BPM, played twice, to hear the kit in context: X = accent, x = normal,
    # o = ghost; every hit has its own seed; a hat chokes the open hat that is still ringing.
    pattern = {
        "bd": (1.00, "X.........x.....X......x..x.....", dict(decay=0.7, tone=0.3)),
        "sd": (0.85, "....X.......X.......X.......X..o", {}),
        "ch": (0.35, "x.x.x.xxx.x.x...x.x.x.xxx.x.x...", {}),
        "oh": (0.35, "..............X...............X.", {}),
        "ma": (0.25, ".x.x.x.x.x.x.x.x.x.x.x.x.x.x.x.x", {}),
        "cp": (0.60, "............................X...", {}),
        "cb": (0.35, "...................x..x.........", {}),
        "rs": (0.40, ".......x........................", {}),
        "cl": (0.30, ".........x.......x..............", {}),
        "ht": (0.60, ".............................x..", {}),
        "mt": (0.60, "..............................x.", {}),
        "lt": (0.60, "...............................X", {}),
        "cy": (0.45, "X...............................", {}),
    }
    st = 60.0 / 160.0 / 4.0
    mix = np.zeros(int((64 * st + 4.0) * SR))
    ohs = np.zeros(len(mix))
    choke = int(0.004 * SR)
    count = 0
    for i in range(64):
        a = int(round(i * st * SR))
        for v, (gain, steps, kw) in pattern.items():
            c = steps[i % 32]
            if c == "." or (v == "cy" and i >= 32):
                continue
            count += 1
            y = hit(v, vel={"X": 1.0, "x": 0.6, "o": 0.35}[c], seed=count, **kw) * gain
            if v in ("ch", "oh"):                         # choke: 4 ms fade of the ringing open hat
                ohs[a:a + choke] *= np.linspace(1.0, 0.0, choke, endpoint=False)
                ohs[a + choke:] = 0.0
            (ohs if v == "oh" else mix)[a:a + len(y)] += y
    mix += ohs
    mix = trim_tail(mix * (db2lin(-1.0) / float(np.max(np.abs(mix)))), -72.0, 0.05)
    _write_wav(os.path.join(outdir, "808_pattern_160bpm.wav"), mix)
    lines.append(f"808_pattern_160bpm.wav  {len(mix) / SR:6.3f} s  two bars of sixteenths played twice, "
                 f"{count} hits, one seed each, closed hat chokes open hat, no effects")
    with open(os.path.join(outdir, "index.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} WAV files and index.txt to {outdir}")


def _selftest() -> bool:
    """Every voice once plus hostile arguments: shape, dtype, finiteness, level calibration, DC,
    clean start / end, bit-identical determinism, seed variation, bass-drum tuning, CPU budgets."""
    import os
    import time
    bad = []

    def check(cond, msg):
        if not cond:
            bad.append(msg)

    def db(y):
        return 20.0 * math.log10(float(np.max(np.abs(y))) + 1e-30)

    def timed(**kw):                                      # CPU time of this process, best of five: the
        best, y = 1e9, None                               # budgets are about cost, not about a busy machine
        for _ in range(5):
            t0 = time.process_time()
            y = hit(**kw)
            best = min(best, time.process_time() - t0)
        return y, best * 1e3

    def budget(ms, limit, what):
        """CPU budget.  With more runnable jobs than 0.8 x the CPUs even CPU time is inflated severalfold
        (shared cores and caches), so then the limit is 4 x and the overrun is only reported."""
        try:
            load, cpus = os.getloadavg()[0], os.cpu_count() or 1
        except (AttributeError, OSError):
            load, cpus = 0.0, 1
        busy = load > 0.8 * cpus
        check(ms < limit * (4.0 if busy else 1.0), f"{what}: {ms:.0f} ms (budget {limit:.0f} ms)")
        if busy and ms >= limit:
            print(f"note: {what}: {ms:.0f} ms over the {limit:.0f} ms budget, machine overloaded "
                  f"(load {load:.0f} on {cpus} CPUs)")

    hit("cy")                                             # build the wavetable and the oscillator bank
    print("voice  len s   peak dB (8 seeds: min .. max)  vel.6  vel.5   DC/peak   cpu ms")
    for v in VOICES:
        y, ms = timed(voice=v)
        p = float(np.max(np.abs(y)))
        hs = [hit(v, seed=k).astype(np.float64) for k in range(8)]
        pk = [db(h) for h in hs]
        en = [10.0 * math.log10(float(np.sum(h * h))) for h in hs]
        d6 = float(np.median([pk[k] - db(hit(v, vel=0.6, seed=k)) for k in range(8)]))
        d5 = float(np.median([pk[k] - db(hit(v, vel=0.5, seed=k)) for k in range(8)]))
        dc = abs(float(np.mean(y, dtype=np.float64))) / p
        print(f"{v:5s} {len(y) / SR:6.3f}  {db(y):7.2f}  ({min(pk):6.2f} .. {max(pk):6.2f})    {d6:5.2f}  "
              f"{d5:5.2f}   {dc:.1e}  {ms:5.1f}")
        check(y.ndim == 1 and y.dtype == np.float32 and len(y) > 200, f"{v}: shape / dtype")
        check(bool(np.all(np.isfinite(y))), f"{v}: not finite")
        check(p <= 1.0 and min(pk) >= -3.95 and max(pk) <= -2.05, f"{v}: peak {min(pk):.2f} .. {max(pk):.2f} dBFS")
        check(abs(float(np.median(pk)) + 3.0) <= 0.6, f"{v}: median peak {float(np.median(pk)):.2f} dBFS")
        check(max(en) - min(en) < 2.0, f"{v}: energy moves {max(en) - min(en):.1f} dB with the seed")
        check(6.0 <= d6 <= 8.0, f"{v}: unaccented step {d6:.2f} dB below vel 1.0")
        check(7.9 <= d5 <= 10.1, f"{v}: vel 0.5 is {d5:.2f} dB below vel 1.0")
        check(dc < 1e-3, f"{v}: DC {dc:.1e} of the peak")
        check(abs(float(y[0])) < 1e-3 and abs(float(y[-1])) < 1e-4, f"{v}: start / end not at zero")
        check(np.array_equal(y, hit(v)), f"{v}: not deterministic")
        check(not np.array_equal(y, hit(v, seed=1)), f"{v}: seed has no effect")
        budget(ms, 150.0, v)
    for kw in (dict(voice="bd", decay=1.0), dict(voice="cy", decay=1.0), dict(voice="oh", decay=1.0)):
        y, ms = timed(**kw)
        print(f"{kw['voice']} decay 1.0: {len(y) / SR:.2f} s, {ms:.1f} ms")
        budget(ms, 300.0, f"{kw['voice']} decay 1.0")
    for v in ("ch", "cy"):                                # first hit at a pitch renders the oscillator bank
        best = 1e9
        for _ in range(5):
            _BANK.clear()
            t0 = time.process_time()
            cold = hit(v, decay=1.0)
            best = min(best, time.process_time() - t0)
        print(f"{v} decay 1.0, first hit at a new tune value: {best * 1e3:.1f} ms")
        budget(best * 1e3, 300.0 if v == "cy" else 150.0, f"{v} decay 1.0, cold tables")
        check(np.array_equal(cold, hit(v, decay=1.0)), f"{v}: cache changes the result")
    check(np.array_equal(hit("no such voice"), hit("bd")) and np.array_equal(hit(None), hit("bd")), "unknown voice")
    check(np.array_equal(hit("SNARE "), hit("sd")), "alias")
    hostile = (-1.0, 0.0, 1e-4, 0.37, 2.0, 1e9, float("nan"), float("inf"), -float("inf"), "x", None, [1])
    for v in VOICES:
        for h in hostile:
            for kw in (dict(vel=h), dict(tune=h), dict(decay=h), dict(tone=h), dict(snappy=h), dict(seed=h)):
                y = hit(v, **kw)
                check(y.ndim == 1 and y.dtype == np.float32 and bool(np.all(np.isfinite(y)))
                      and float(np.max(np.abs(y))) <= 1.0, f"{v} {kw}")
        for kw in (dict(tune=24, decay=1, tone=1, snappy=1), dict(tune=-24, decay=0, tone=0, snappy=0),
                   dict(tune=-24, decay=1, vel=0.01), dict(tune=24, decay=0, vel=0.59)):
            y = hit(v, **kw)
            check(bool(np.all(np.isfinite(y))) and float(np.max(np.abs(y))) <= 1.0, f"{v} {kw}")
    for tune in (-5.0, 0.0, 3.0):                         # the long boom as a bass note
        y = hit("bd", decay=1.0, tone=0.0, tune=tune, vel=0.8).astype(np.float64)
        n = len(y)
        sp = np.fft.fft(y)
        sp[n // 2:] = 0.0
        sp[: int(15.0 * n / SR)] = 0.0
        a, b = int(1.0 * SR), int(2.0 * SR)
        ph = np.unwrap(np.angle(np.fft.ifft(sp)[a:b]))
        f = float(np.polyfit(np.arange(b - a) / SR, ph, 1)[0]) / _TWO_PI
        cents = 1200.0 * math.log2(f / (BASE_HZ["bd"] * 2.0 ** (tune / 12.0)))
        last = int(np.nonzero(np.abs(y) >= 1e-3 * np.max(np.abs(y)))[0][-1]) / SR
        print(f"bd boom tune {tune:+.0f}: tail {f:.4f} Hz ({cents:+.3f} cents), -60 dB at {last:.2f} s")
        check(abs(cents) < 0.5, f"bd tune {tune}: {cents:.2f} cents off")
        check(last > 1.5, f"bd boom T60 {last:.2f} s")
    for m in bad:
        print("FAIL:", m)
    print("self-test:", "FAILED" if bad else "passed")
    return not bad


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python3 -m junglekit.audio.tr808 OUTDIR | --selftest")
        raise SystemExit(2)
    if sys.argv[1] == "--selftest":
        raise SystemExit(0 if _selftest() else 1)
    _sheet(sys.argv[1])
