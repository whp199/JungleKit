# SPDX-License-Identifier: AGPL-3.0-or-later
"""Roland TR-909 (1983): all eleven voices, rebuilt from the service-notes circuits.

    hit(voice, vel, tune, decay, tone, snappy, seed) -> mono float32, 48 kHz, peak -3 dBFS at vel 1

Nothing here is a ringing filter (that is the 808). The 909's drums are triangle-core VCOs that the
trigger pulse holds in reset and releases at a fixed phase, a diode network that rounds the triangle
into a near-sine, "swing" transistor VCAs whose gain is (envelope voltage - 0.6 V) (so every tail
ends at a threshold instead of fading forever, and a small accent is also a shorter sound), and a
6-bit sample player for the metal. All times below are R x C from the schematic.

Common parts
  trigger     a fixed 15 V, 2 ms pulse; t = 0 is its rising edge. Oscillators are released at 2 ms.
  velocity    the accent: a separate voltage that transistor switches put on the envelope capacitors
              while the trigger lasts, 5.5 V + 7 V x vel^1.25 (12.5 V at vel 1). It sets tail lengths
              through the 0.6 V threshold, the depth of the tom pitch sweep and the snare's snappy
              envelope; it does not touch the bass drum's pitch sweep (charged by the trigger itself).
              The output is then normalised: peak = -3 dBFS x vel^1.4 (-8.4 dB at vel 0.5).
  shaper      triangle -> 10 k -> antiparallel diodes loaded with 2.2 k: node voltage v from
              v + 9.25 uV x sinh(v / 45 mV) = drive x tri. Bass drum: +-4.3 V triangle, drive 0.79 V,
              peak 0.50 V, 3rd harmonic -31 dB (a raw triangle has -19 dB); snare and toms: +-6.75 V,
              drive 1.24 V (0.90 V into 1.5 k for the lower snare VCO), peak 0.54 V.
  swing VCA   a saturated transistor with the signal on its collector, the envelope current in its
              base and its emitter on the mixer's virtual ground: y = g (exp(k s) - 1) / k with k =
              signal peak / 25.85 mV = 0.40 (bd), 0.43 (toms), 0.62 and 0.43 (snare). Positive half
              waves are expanded (2nd harmonic about -20 dB); the envelope itself does not leak.
  seed        analogue drift only: pitch +-0.08 %, time constants +-1 %, and the noise itself. The
              snare and the clap keep the gain that calibrates seed 0 for every seed (peak within
              0.9 dB of the target; single noise spikes above it are rounded off), so their loudness
              does not jump from hit to hit.

bd  VCO 56 Hz (CV 1.5 V, 47 k, 33 nF). The trigger charges the pitch capacitor (0.33 uF) through
    2.2 k: f = 56 Hz x (1 + 3.85 exp(-t / tau)), 272 -> 56 Hz at any accent. TUNE is tau = 0.33 uF x
    ((22 k + 100 k A) || 330 k) = 6.8 .. 29 ms (11 ms at noon): `tune` moves the knob (0.5 + tune/24)
    and, as an extension, the base pitch in semitones. A one-shot (33 nF, 470 k) holds the amplitude
    envelope at 0.82 x accent for 50 ms after the trigger, then DECAY empties it: 0.33 uF x ((47 k +
    1 M A) || 470 k) = 14 .. 107 ms down to the 0.6 V threshold: 140 / 224 / 490 ms long at decay 0 /
    0.5 / 1. `tone` is the ATTACK knob: the 2.6 V trigger pulse through 3.3 nF and a 5.3 kHz Q 3.4
    low-pass (two ticks, one per edge, 2 ms apart) plus 26 - 525 Hz noise, both through a VCA that
    opens with 0.6 ms and closes with 3.8 ms. ATTACK is a 500 ohm rheostat with only 7 dB of range;
    the click above 1 kHz sits 14 .. 19 dB under the body. `snappy` (extension) shifts the click
    from pulse (0) to noise (1); 0.5 is the stock mix.
sd  two VCOs, 148 Hz at TUNE noon (1.875 V, 47 k, 10 nF) and x1.47 (6.8 nF). A 10 nF capacitor
    charged by the trigger and emptied with 5.8 ms bends both x2.18 -> x1 (322 -> 148 Hz). Transistors
    keep their VCAs shut during the trigger; then 24 ms (0.1 uF x 242 k) and 21 ms (the upper one
    8 dB down, 1.1 ms attack). Noise through a low-pass 8.5 kHz Q 1.9, then (a) the snares: high-pass
    1.5 kHz and a VCA on 0.47 uF, which a current-limited transistor charges in a few ms (slower
    for small accents) and TONE (100 k + 500 k) empties towards a negative voltage: 190 .. 280 ms
    in all; (b) the crack: high-pass 4.05 kHz Q 1.3 and a VCA that only gets the charge of 470 pF
    through 220 k, a 0.1 ms slice of noise at the instant the oscillators start. `snappy` = gain
    of both noise paths, `tone` = TONE, `decay` (extension) scales the two tone envelopes x0.5 .. x2.
lt mt ht  three VCOs per tom on one control voltage: 61 / 75 / 92 Hz (TUNE 2.56 V, 47 k, 33 / 27 /
    22 nF), x1.5 (1.47 on the hi tom) and x2.75 / 2.7 / 2.68. Their CMOS switches run from +TUNE
    and -(TUNE + E), E = accent x (0.213 exp(-t / 22 ms) + 0.045 exp(-t / 220 ms)): only the rising
    ramps speed up, f = f0 x 2 (1 + e) / (2 + e) with e = E / TUNE, x1.39 at a full accent (x1.22
    soft), x1.12 after 50 ms, and the triangle is skewed while it bends. The lowest VCO's VCA is fed
    from a second capacitor charged through 100 k (peak after 33 .. 57 ms on the low tom, 23 .. 39 ms
    on the others; DECAY = 56 k .. 556 k across the first one: 280 .. 590 ms and 195 .. 410 ms in
    all); the x1.5 VCO gets that same envelope plus its own fast one (103 / 70 ms) and is the loudest
    partial for the first 200 ms: the body of a 909 tom is a fifth, 92 over 61 Hz on the low tom
    (at the shortest DECAY settings it also outlasts the lowest VCO by 30 .. 60 ms).
    The x2.75 VCO (26 / 22 ms) and the tom noise (722 Hz - 1.5 kHz) are the attack: a bleed
    24 dB down and, at 2 ms, a click from an overdriven VCA with a 0.47 ms envelope: one or two ms of
    rectangular pulses clipped at 2.5 times the oscillator level. For the first 25 ms a transistor
    drives the x1.5 VCO harder into its shaper on positive half waves (the knock). These VCAs are
    open during the trigger, so the reset level of the oscillators is a small 2 ms step in front.
    `tone` = level of the two upper VCOs, `snappy` = click level (both extensions, 0.5 = stock).
rs  the trigger rings three bridged-T filters, 219 / 495 / 1053 Hz with tau 8.9 / 4.7 / 2.2 ms,
    15 .. 30 V peak to peak; they are summed 1 : 1 : 3.6 into a pair of diodes (28 dB of
    overdrive: a square-ish clack that turns into a 219 Hz ring as the filters die), a hot swing
    VCA (47 ms, 2nd harmonic -11 dB) and a 229 Hz Q 1.6 high-pass. `tone` = drive, `snappy` = weight
    of the 1053 Hz filter (0 = early units), `decay` scales the ring times.
cp  noise -> band-pass 963 Hz Q 2.1 -> two paths. Bursts: an OTA whose control current is the
    accent current, steered by a transistor pair from a 0.47 uF capacitor that is emptied at the
    trigger and three more times 11 ms apart (1 M x 27 nF x ln 1.5) and refills through 82 k: four
    bursts that open within 0.5 ms and fall like exp(-17.1 (1 - exp(-t / 38.5 ms))), 2.25 ms at
    first; 30 mV on the OTA input (tanh), 1.9 kHz high-pass behind it. "Reverb": low-pass 440 Hz and
    a swing VCA on a two-capacitor envelope (2 x 0.1 uF, 2 x 470 k: peak at 40 ms, tau 123 ms).
    `tone` moves the band-pass half an octave, `decay` scales the tail x0.5 .. x2, `snappy` the balance.
ch oh cr rd  6-bit PCM. The original is a recording of real cymbals, so the source here is a
    plate model: 800 .. 1200 modes with Wigner-distributed spacings at the thin-plate density
    (0.042 modes/Hz per 14" hat, 0.064 crash, 0.06 ride), log-normal amplitudes, half-octave decay
    groups in two speeds, the rattle of the hat pair (one pair of cymbals for both hat samples), a
    stick tick, and for the ride a 0.2 s ping over tone partials and a wash that swells for 60 ms.
    It is "recorded" at the playback clock, divided by its own 10 ms RMS envelope (so that six bits
    are always used: the decay comes back in analogue; the ride's 2 ms stick hit is over before that
    envelope rises and keeps its own level) and stored as 64 levels at an RMS of 0.3 of full scale:
    8192 samples closed hat (0.20 s), 24576 open hat (0.61 s), 32768 crash and ride
    (0.82 s). Clock: a two-gate CMOS oscillator, 1 / (2.2 x 12 k x 470 pF) = 80.6 kHz, halved by a
    flip-flop: 40 kHz x 2^(tune/12); the machine has TUNE on crash and ride only (6.8 k + 10 k pot:
    29 .. 71 kHz), and a 30 kHz clock is `tune` = -5. Playback is exact: a zero-order hold
    at the clock rate computed in the frequency domain, so the images above 20 kHz and the sinc droop
    are there, then the 4-pole 26 / 27.7 kHz reconstruction filter; only the hats have a 723 Hz
    high-pass (10 nF, 22 k). The DAC (5 k .. 160 k into 22 ohm: +-21.5 mV) sits on the collector
    of a swing VCA, exp(0.83 s) - 1: the 64 steps are unequal and the cymbal intermodulates with
    itself (about -15 dB, most of the grit; six bits alone give -30 dB). Hats: the VCA's base
    current is (5 V - v) / 220 k with v on 1 uF, emptied by the trigger and refilled through that
    220 k, through OH DECAY (100 k + 1 M A) and, for the closed hat, through CH DECAY (10 k + 100 k)
    as well: a plain exponential, no threshold, tau 69 .. 183 ms open (117 ms at noon; the audio
    taper makes it nearly linear in the knob, and the longest setting is 30 dB down when the ROM
    ends) and 9 .. 57 ms closed (40 ms at noon, with OH DECAY at noon). Crash / ride: the six
    top address bits drive a second resistor DAC and a current mirror, 64 equal steps from full to
    nothing over the sample (-6 dB at half time, -12 dB at three quarters), so the envelope stretches
    with `tune`; `decay` (extension) bends that ramp (power 2 .. 0.5). `tone` tilts the top +-6 dB;
    velocity is gain only (plus 3 dB of top at most).

The ROMs and the shaper table are built on first use and cached (they do not depend on `seed`).
"""
from __future__ import annotations

import math

import numpy as np

from .core import LN1000, SR, fast_len, rng_for, smooth, trim_tail
from .filt import eq, response

VERSION = 2

VOICES = ("bd", "sd", "lt", "mt", "ht", "rs", "cp", "ch", "oh", "cr", "rd")

_ALIASES = {
    "kick": "bd", "bass": "bd", "bassdrum": "bd", "snare": "sd", "lowtom": "lt", "midtom": "mt",
    "hitom": "ht", "tom": "mt", "rim": "rs", "rimshot": "rs", "clap": "cp", "handclap": "cp",
    "hh": "ch", "chh": "ch", "hat": "ch", "closedhat": "ch", "ohh": "oh", "openhat": "oh",
    "crash": "cr", "cy": "cr", "cymbal": "cr", "ride": "rd",
}

_TRIG = 0.002                 # trigger pulse length (s)
_PRE = 8                      # samples kept in front of the trigger (band-limited edges ring there)
_VBE = 0.6                    # base-emitter drop: the VCAs close below this envelope voltage
_VMAX = 12.5                  # envelope capacitor voltage at a full accent
_K_SWING = 0.40               # bass drum: 10.4 mV on the VCA transistor / 25.85 mV
_PEAK = 10.0 ** (-3.0 / 20.0)
_DIODE_A = 1835.0 * 2.0 * 2.52e-9      # Thevenin resistance x 2 Is (V)
_DIODE_B = 0.045                       # n kT/q (V)
_FCK = 40000.0                # sample clock of the PCM voices: half of 1 / (2.2 x 12 k x 470 pF) = 80.6 kHz
_K_PCM = 0.83                 # full-scale DAC swing on the PCM VCA transistors: 21.5 mV / 25.85 mV
_CACHE: dict = {}
_REF: dict = {}               # seed-0 peaks of the noise voices, per parameter set
_MEASURE = -1.0


# ----------------------------------------------------------------------------- small helpers

def _num(x, default: float, lo: float, hi: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v:
        return default
    return min(max(v, lo), hi)


def _par(a: float, b: float) -> float:
    return a * b / (a + b)


def _ataper(x: float) -> float:
    """Audio-taper pot: 15 % of the track at half rotation."""
    return (32.0 ** x - 1.0) / 31.0


def _volts(vel: float) -> float:
    """Envelope capacitor voltage for a velocity: 5.5 V (softest step) .. 12.5 V (full accent)."""
    return 5.5 + (_VMAX - 5.5) * vel ** 1.25


def _time(dur: float):
    n = int(math.ceil(dur * SR)) + _PRE
    return n, (np.arange(n) - _PRE) / SR


def _diode(e: np.ndarray, a: float = _DIODE_A) -> np.ndarray:
    """Node voltage of a resistor-fed antiparallel diode pair: solves v + a sinh(v / b) = e."""
    if a == _DIODE_A:
        tab = _CACHE.get("diode")
        if tab is None:
            v = np.linspace(-0.74, 0.74, 8193)
            tab = _CACHE["diode"] = (v + a * np.sinh(v / _DIODE_B), v)
    else:
        v = np.linspace(-0.74, 0.74, 4097)
        tab = (v + a * np.sinh(v / _DIODE_B), v)
    return np.interp(e, tab[0], tab[1])


_DPK = 0.497475  # _diode(0.79): peak of the shaped triangle (V)


def _tri(cycles: np.ndarray) -> np.ndarray:
    """Triangle in [-1, 1] that starts at 0 and rises (phase in cycles)."""
    return 1.0 - 4.0 * np.abs(((cycles + 0.25) % 1.0) - 0.5)


def _shaped(cycles: np.ndarray) -> np.ndarray:
    return _diode(0.79 * _tri(cycles)) * (1.0 / _DPK)


def _shaper(cycles: np.ndarray, drive: float, a: float) -> np.ndarray:
    """Like ``_shaped`` for another triangle level / load (the snare VCOs): unit peak."""
    return _diode(drive * _tri(cycles), a) * (1.0 / float(_diode(np.array([drive]), a)[0]))


def _swing(s: np.ndarray, g, k: float = _K_SWING) -> np.ndarray:
    """Swing VCA: a saturated transistor with the signal on its collector (k = peak / 25.85 mV),
    the envelope current in its base and the emitter on a virtual ground: I_e = beta_r I_b
    (exp(k s) - 1), so the gain is the base current and positive half waves are expanded."""
    return g * (np.expm1(k * s) * (1.0 / k))


def _nrms(spec) -> float:
    """RMS of unit white noise after an EQ spec (mean of |H|^2 up to Nyquist)."""
    f = np.linspace(0.0, 0.5 * SR, 2401)
    return math.sqrt(float(np.mean(np.abs(response(f, spec)) ** 2)))


def _fnoise(w: np.ndarray, n: int, spec) -> np.ndarray:
    """Filter running noise ``w`` (len n + pre-roll) and return its last n samples at unit RMS."""
    y = eq(w, spec, tail=0.02)
    return y[len(w) - n:] * (1.0 / _nrms(spec))


def _two_cap(t: np.ndarray, v0: float, a: float, b: float, c: float) -> np.ndarray:
    """Voltage on the second capacitor of the two-capacitor envelopes (tom ENV2, clap reverb).

    C1 is charged to v0 by the trigger and bleeds through the DECAY resistance (rate b); it feeds C2
    through a resistor (rate a); C2 drains into transistor bases at 0.6 V (rate c):
    V1' = -(a + b) V1 + a V2,  V2' = a V1 - (a + c) V2 + 0.6 c.
    """
    tr = 2.0 * a + b + c
    det = (a + b) * (a + c) - a * a
    disc = math.sqrt(max(tr * tr - 4.0 * det, 0.0))
    l1, l2 = 0.5 * (tr - disc), 0.5 * (tr + disc)
    v2s = c * _VBE * (a + b) / det
    v1s = a * v2s / (a + b)
    k1, k2 = ((a + b) - l1) / a, ((a + b) - l2) / a
    d1, d2 = v0 - v1s, -v2s
    q = (d2 - k1 * d1) / (k2 - k1)
    p = d1 - q
    return v2s + k1 * p * np.exp(-l1 * t) + k2 * q * np.exp(-l2 * t)


def _finish(x: np.ndarray, vel: float, hp: float = 18.0, thresh: float = -70.0, pad: float = 0.010, ref=None):
    """Output coupling capacitor (no DC), trim, fades, peak calibration.

    ``ref`` (noise voices) is the peak the same hit has with seed 0: the gain is then the one that
    calibrates seed 0, as on the machine, where the gain is fixed and the noise decides the peak.
    To keep every peak within 0.9 dB of the target, a hit whose noise happens to stay low is turned
    up, and single noise spikes more than 0.3 dB over the target are rounded off. ``ref`` = _MEASURE
    returns the peak instead of the sound."""
    x = eq(x, [("hp1", hp)], tail=0.06, keep_tail=True)
    if ref == _MEASURE:
        return float(np.max(np.abs(x))) if len(x) else 0.0
    x = trim_tail(x, thresh, pad=pad)
    k = min(len(x), 6)
    x[:k] *= np.arange(k) / k
    pk = float(np.max(np.abs(x))) if len(x) else 0.0
    if pk > 1e-12:
        tgt = _PEAK * vel ** 1.4
        if ref is not None and ref > 1e-12:
            g = max(tgt / ref, 0.9016 * tgt / pk)
            x = x * g
            knee, top = 1.0351 * tgt, 1.1092 * tgt
            if pk * g > knee:
                a = np.abs(x)
                hot = a > knee
                x[hot] = np.sign(x[hot]) * (knee + (top - knee) * np.tanh((a[hot] - knee) / (top - knee)))
        else:
            x = x * (tgt / pk)
    return x.astype(np.float32)


def _steady(fn):
    """Noise voices: every seed gets the gain of seed 0 (see ``_finish``); one extra render per
    parameter set, remembered."""
    def build(vel, tune, decay, tone, snappy, seed):
        if seed == 0:
            return fn(vel, tune, decay, tone, snappy, 0)
        key = (fn.__name__, vel, tune, decay, tone, snappy)
        ref = _REF.get(key)
        if ref is None:
            if len(_REF) >= 1024:
                _REF.clear()
            ref = _REF[key] = fn(vel, tune, decay, tone, snappy, 0, _MEASURE)
        return fn(vel, tune, decay, tone, snappy, seed, ref)
    return build


# ----------------------------------------------------------------------------- bass drum

_BD_HOLD = 0.050          # one-shot Q3 / Q4: 33 nF x 470 k x ln((14.25 - 0.6) / 0.6) after the trigger


def _bd_click() -> np.ndarray:
    """The 2 ms pulse of Q8 after C2 (3.3 nF), R7 / R15 (100 k each) and the Sallen-Key low-pass
    around Q9 (39 k, 4.7 nF, 100 pF: 5.26 kHz, Q 3.4): volts at Q9 per volt of pulse."""
    p = _CACHE.get("bd_click")
    if p is None:
        nfft = 2048
        f = np.fft.rfftfreq(nfft, 1.0 / SR)
        s = 2j * math.pi * f
        x = np.full(len(f), _TRIG, dtype=np.complex128)
        x[1:] = (1.0 - np.exp(-s[1:] * _TRIG)) / s[1:]
        y1 = s * 3.3e-9 / (1.0 + s * 3.3e-4)                       # C2 in series with R7
        h = y1 / ((1.0 + s * 3.9e-6) * (y1 + 1e-5) + s * 1e-10 + s * s * 1.833e-14)
        h *= np.exp(-s * (_PRE / SR))
        h *= 0.5 + 0.5 * np.cos(math.pi * np.clip((f - 20000.0) / 4000.0, 0.0, 1.0))
        p = _CACHE["bd_click"] = np.fft.irfft(x * h, nfft)[:1024] * SR
    return p


def _bd(vel, tune, decay, tone, snappy, seed):
    rng = rng_for("tr909", "bd", seed)
    dr = rng.standard_normal(4)
    acc = _volts(vel) + 0.8                       # ACCENT: output of the accent amplifier, 6.3 .. 13.3 V
    e1h = 0.82 * acc                              # ENV1 while Q4 holds it (D8 and 47 k / 10 k take 18 %)
    tune = min(max(tune, -24.0), 24.0)
    fb = 56.0 * 2.0 ** (tune / 12.0) * (1.0 + 0.0008 * dr[0])
    knob = min(max(0.5 + tune / 24.0, 0.0), 1.0)
    r_t = _par(22e3 + 100e3 * _ataper(knob), 330e3)
    tau_p = 0.33e-6 * r_t * (1.0 + 0.01 * dr[1])
    tau_c = 0.33e-6 * _par(2.2e3, r_t)            # ENV3 charges from the 15 V trigger through D7 and 2.2 k
    v3 = 14.3 * r_t / (r_t + 2.2e3)
    depth = 0.4545 * v3 * (1.0 - math.exp(-_TRIG / tau_c)) / 1.5
    rp = _par(47e3 + 1e6 * _ataper(decay), 470e3)
    tau_a = 0.33e-6 * rp * (1.0 + 0.01 * dr[2])
    vss = _VBE * rp / 470e3
    t_h = _TRIG + _BD_HOLD * (1.0 + 0.01 * dr[3])
    n, t = _time(t_h + tau_a * math.log((e1h - vss) / (_VBE - vss)) + 0.012)
    tp = np.maximum(t, 0.0)
    tq = np.maximum(t - _TRIG, 0.0)
    # While the trigger lasts the integrator is shorted by 2.2 k and sits at CV x 2.2 k / 47 k (a
    # pedestal that follows ENV3); at 2 ms it runs on from there: 56 Hz x (1 + 3.85 exp(-t / tau)).
    ped = (2.2 / 47.0 / 4.32 / 4.0) * (1.5 + 0.4545 * v3 * (1.0 - np.exp(-tp / tau_c)))
    cyc = np.where(t < _TRIG, ped, (2.2 / 47.0 / 4.32 / 4.0) * 1.5 * (1.0 + depth)
                   + fb * (tq + depth * tau_p * (1.0 - np.exp(-tq / tau_p))))
    e1 = np.where(t < t_h, e1h * (1.0 - np.exp(-tp / 0.00049)),
                  vss + (e1h - vss) * np.exp(-np.maximum(t - t_h, 0.0) / tau_a))
    x = _swing(_shaped(cyc), np.maximum(e1 - _VBE, 0.0) * (1.0 / (e1h - _VBE)))
    # click: ENV2 (33 nF) follows ACCENT through 22 k while the trigger lasts and then empties into
    # 470 k || 150 k: the first edge of the pulse meets a VCA that is still opening, the second one
    # (at 2 ms, when the VCO starts) gets through whole.
    m = min(n, _PRE + int(0.020 * SR))
    tc = t[:m]
    e2p = 0.838 * acc * (1.0 - math.exp(-_TRIG / 0.000608))
    e2 = np.where(tc < _TRIG, 0.838 * acc * (1.0 - np.exp(-tp[:m] / 0.000608)),
                  0.145 + (e2p - 0.145) * np.exp(-np.maximum(tc - _TRIG, 0.0) / 0.003752))
    gc = np.maximum(e2 - _VBE, 0.0) * (1.0 / (e1h - _VBE))
    zt = 330.0 * 47.0 / (377.0 + 500.0 * (1.0 - tone)) / 22e3 / 0.0104     # ATTACK: 500 ohm rheostat
    nz = _fnoise(rng.standard_normal(m + 1440), m, [("lp1", 525.0), ("hp1", 26.0)])
    x[:m] += gc * zt * (2.64 * 2.0 ** (1.0 - 2.0 * snappy) * _bd_click()[:m]
                        + 0.39 * 4.0 ** (2.0 * snappy - 1.0) * nz)
    return _finish(x, vel, hp=16.0)


# ----------------------------------------------------------------------------- snare drum

_SD_F1 = 147.8            # VCO1 at TUNE noon: 1.875 V / (4 x 6.75 V x 47 k x 10 nF)
_SD_BETA = 250.0          # current gain of Q42, which charges ENV4 from a 1 M base resistor
_SD_NA = 0.45             # noise (a) re the VCO1 peak, snappy at noon (small-signal RMS)
_SD_NB = 1.15             # crack: the dividers and filters give b / a = 2.55 (27 mV against 10.6 mV rms)


def _sd(vel, tune, decay, tone, snappy, seed, ref=None):
    va = _volts(vel)
    acc_v = va + 0.8                                 # ACC: output of the accent amplifier
    acc = (va - _VBE) / (_VMAX - _VBE)
    rng = rng_for("tr909", "sd", seed + 59)          # + 59: seed 0, the gain reference, has a crack of median height
    dr = rng.standard_normal(4)
    tune = min(max(tune, -24.0), 24.0)
    vt = 1.875 * 2.0 ** (tune / 12.0)                # TUNE voltage: 1.25 .. 2.5 V on the panel
    f1 = _SD_F1 * 2.0 ** (tune / 12.0) * (1.0 + 0.0008 * dr[0])
    f2 = f1 * (0.01 / 0.0068) * (1.0 + 0.0005 * dr[1])
    dm = 4.0 ** (decay - 0.5)
    tau1, tau2 = 0.0242 * dm, 0.0207 * dm
    # ENV4 (the snares): 0.47 uF charged by Q42, whose base current is (ACC - 5.75 V) / 1 M while
    # the trigger lasts and then dies with 6.8 ms (C68): a ramp of a few ms, a hold, then the decay
    # through TONE (100 k + 500 k) towards -0.1 ACC and through 220 k into the VCA.
    r_t = 100e3 + 500e3 * tone
    req = _par(r_t, 220e3)
    tau4 = 0.47e-6 * req * (1.0 + 0.01 * dr[2])
    vinf = (_VBE / 220e3 - 0.1 * acc_v / r_t) * req
    ib = max(acc_v - 5.75, 0.0) * 1e-6 * _SD_BETA
    h = 4.0 / SR
    k1 = int((_TRIG + 6.0 * 0.0068) / h) + 1
    v = max(-0.1 * acc_v, -0.55)
    ve = [v]
    for i in range(k1):
        ic = ib if i * h < _TRIG else ib * math.exp(-(i * h - _TRIG) / 0.0068)
        v += h * (ic - (v + 0.1 * acc_v) / r_t - max(v - _VBE, 0.0) / 220e3) / 0.47e-6
        v = min(max(v, -0.55), va)
        ve.append(v)
    t1 = k1 * h
    t_cut = t1 + (tau4 * math.log((v - vinf) / (_VBE - vinf)) if v > _VBE + 1e-3 else 0.0)
    n, t = _time(max(t_cut, _TRIG + 7.6 * tau1) + 0.01)
    tq = np.maximum(t - _TRIG, 0.0)
    on = (t >= _TRIG).astype(np.float64)
    # pitch: CV = TUNE + 0.194 (ENV1 - TUNE); ENV1 (10 nF) is charged to 13.3 V by the trigger and
    # empties with 5.8 ms. In reset the integrators sit at CV x 10 k / 47 k and run on from there
    # at 2 ms; transistors keep the VCAs shut until then (attack 0.09 ms and 1.1 ms).
    r0 = 0.194 * ((14.3 * 583.1 + vt * 47.0) / 630.1 - vt) / vt * (1.0 - math.exp(-_TRIG / 0.000435))
    ph0 = 10.0 / 47.0 / 6.75 / 4.0 * vt * (1.0 + r0)
    bend = tq + r0 * 0.00583 * (1.0 - np.exp(-tq / 0.00583))
    s1 = _shaper(ph0 + f1 * bend, 0.9043, 1339.7 * 2.0 * 2.52e-9)
    s2 = _shaper(ph0 + f2 * bend, 1.2385, _DIODE_A)
    g1 = acc * (1.0 - np.exp(-tq / 9.4e-5)) * np.exp(-tq / tau1) * on
    g2 = 0.55 * acc * (1.0 - np.exp(-tq / 0.0011)) * np.exp(-tq / tau2) * on
    x = _swing(s1, g1, 0.615) + 0.706 * _swing(s2, g2, 0.434)
    # noise: (a) the snares, 1.5 - 8.5 kHz through ENV4; (b) the crack above 4 kHz: its VCA is held
    # shut during the trigger and then gets the charge of 470 pF through 220 k, a 0.1 ms slice of
    # noise at the instant the oscillators start. 10.6 and 27 mV rms on the VCA transistors
    # (2SD1469, symmetrical in saturation: tanh).
    w = rng.standard_normal(n + 960)
    na = np.tanh(0.205 * _fnoise(w, n, [("lp", 8490.0, 1.94), ("hp1", 1500.0)])) * (1.0 / 0.205)
    nb = np.tanh(0.52 * _fnoise(w, n, [("lp", 8490.0, 1.94), ("hp", 4050.0, 1.31)])) * (1.0 / 0.52)
    v4 = np.where(t < t1, np.interp(t, np.arange(k1 + 1) * h, ve),
                  vinf + (v - vinf) * np.exp(-np.maximum(t - t1, 0.0) / tau4))
    ga = np.maximum(v4 - _VBE, 0.0) * (1.0 / (_VMAX - _VBE))
    gb = acc * np.exp(-tq / 1.03e-4) * on
    x += (2.0 * snappy) * (_SD_NA * ga * na + _SD_NB * gb * nb)
    return _finish(x, vel, hp=20.0, ref=ref)


# ----------------------------------------------------------------------------- toms

_TOM = {                  # f0 of the lowest VCO = 2.557 V / (4 x 6.75 V x 47 k x C), C = 33 / 27 / 22 nF
    "lt": dict(f0=61.06, r1=0.033 / 0.022, r3=0.033 / 0.012, c=0.68e-6, tau1=0.22e-6 * 470e3,
               tau3=0.056e-6 * 470e3, tauk=0.010),
    "mt": dict(f0=61.06 * 0.033 / 0.027, r1=0.027 / 0.018, r3=0.027 / 0.010, c=0.47e-6,
               tau1=0.15e-6 * 470e3, tau3=0.056e-6 * 470e3, tauk=0.0068),
    "ht": dict(f0=61.06 * 0.033 / 0.022, r1=0.022 / 0.015, r3=0.022 / 0.0082, c=0.47e-6,
               tau1=0.15e-6 * 470e3, tau3=0.047e-6 * 470e3, tauk=0.0056),
}
_TOM_DRIVE = 1.2385       # 6.75 V triangle behind 10 k, loaded with 2.2 k + 47 ohm (V)
_TOM_K = 0.434            # 11.2 mV on the VCA transistors / 25.85 mV
_TOM_TF = 0.0221          # pitch envelope, fast capacitor: 0.047 uF x 470 k
_TOM_TS = 0.22            # pitch envelope, slow capacitor: 0.1 uF x 2.2 M
_TOM_BLEED = 0.063        # tom noise that always leaks into the x2.75 VCA (rms re the oscillator peak)
_TOM_BETA = 300.0         # current gain of the knock transistor
_TOM_EPS = 1.0 / 120.0    # click VCA: reverse / forward current gain (2.5 / 300), the ceiling of its expansion
_TOM_RB = 1.0 / (1.0 / 10e3 + 1.0 / 1e3 + 1.0 / 2247.0)      # shaper source resistance while it conducts


def _tom_events(h: float, x0: float, t_end: float, ka: float, kb: float) -> np.ndarray:
    """Switching instants of a tom VCO after its release. Only the negative supply of the CMOS switch
    follows the pitch envelope, so falling ramps always last h while rising ramps last h on the clock
    u(t) = t + ka (1 - exp(-t / 22 ms)) + kb (1 - exp(-t / 220 ms)). The first ramp falls from x0."""
    ev = [0.0, 0.5 * (1.0 + x0) * h]
    t = ev[1]
    while t < t_end:
        ea, eb = math.exp(-t / _TOM_TF), math.exp(-t / _TOM_TS)
        goal = t + ka * (1.0 - ea) + kb * (1.0 - eb) + h
        tn = t + h / (1.0 + ka / _TOM_TF * ea + kb / _TOM_TS * eb)
        for _ in range(3):
            ea, eb = math.exp(-tn / _TOM_TF), math.exp(-tn / _TOM_TS)
            tn -= (tn + ka * (1.0 - ea) + kb * (1.0 - eb) - goal) / (1.0 + ka / _TOM_TF * ea + kb / _TOM_TS * eb)
        t = tn + h
        ev += [tn, t]
    return np.array(ev)


def _tom_tri(tq: np.ndarray, u: np.ndarray, ev: np.ndarray, h: float, x0: float, ka: float, kb: float) -> np.ndarray:
    """Triangle (+-1) of a tom VCO at the times tq after the release; u is the rising-ramp clock at tq."""
    uev = ev + ka * (1.0 - np.exp(-ev / _TOM_TF)) + kb * (1.0 - np.exp(-ev / _TOM_TS))
    seg = np.searchsorted(ev, tq, side="right") - 1
    x = np.where(seg & 1, (u - uev[seg]) * (2.0 / h) - 1.0, 1.0 - (tq - ev[seg]) * (2.0 / h))
    first = seg == 0
    x[first] = x0 - tq[first] * (2.0 / h)
    return x


def _tom(voice, vel, tune, decay, tone, snappy, seed):
    p = _TOM[voice]
    va = _volts(vel)
    rng = rng_for("tr909", voice, seed)
    dr = rng.standard_normal(6)
    tune = min(max(tune, -24.0), 24.0)
    vt = 2.557 * 2.0 ** (tune / 12.0)                # TUNE voltage: 1.7 .. 3.4 V on the panel
    f0 = p["f0"] * 2.0 ** (tune / 12.0) * (1.0 + 0.0008 * dr[0])
    cc = p["c"]
    a = 1.0 / (100e3 * cc)
    b = 1.0 / ((56e3 + 500e3 * decay) * cc)
    c = 2.0 / (220e3 * cc)
    tau1 = p["tau1"] * (1.0 + 0.01 * dr[1])
    tau3 = p["tau3"] * (1.0 + 0.01 * dr[2])
    # Length: until the last VCA has shut. At short DECAY settings that is the x1.5 one, whose own
    # envelope (470 k) outlasts the current that ENV2 (220 k) then takes away from its base.
    tg = np.linspace(0.0, 2.0, 2001)
    tgq = np.maximum(tg - _TRIG, 0.0)
    v2g = _two_cap(tg, va, a, b, c)
    i1g = (va * np.exp(-tgq / tau1) - _VBE) / 470e3 + (v2g - _VBE) / 220e3
    live = np.nonzero((v2g > _VBE + 0.002) | (i1g > 0.002 / 220e3) | (va * np.exp(-tgq / tau3) > _VBE + 0.002))[0]
    t_cut = float(tg[live[-1]]) if len(live) else 0.05
    n, t = _time(max(t_cut, 0.05) + 0.012)
    tp = np.maximum(t, 0.0)
    tq = np.maximum(t - _TRIG, 0.0)
    on = (t >= _TRIG).astype(np.float64)
    # Oscillators. The positive rail of the CMOS switches is TUNE, the negative one -(TUNE + E) with
    # E = accent x (0.213 exp(-t / 22 ms) + 0.045 exp(-t / 220 ms)): rising ramps speed up, falling
    # ones do not, f = f0 x 2 (1 + e) / (2 + e) with e = E / TUNE. In reset the three integrators sit
    # at -(10 k / 47 k) TUNE and fall from there when the trigger ends.
    ka, kb = (va / vt) * 0.2128 * _TOM_TF, (va / vt) * 0.04545 * _TOM_TS
    u = tq + ka * (1.0 - np.exp(-tq / _TOM_TF)) + kb * (1.0 - np.exp(-tq / _TOM_TS))
    x0 = -(10.0 / 47.0) * vt / 6.75
    h2 = 0.5 / f0
    h1 = h2 / (p["r1"] * (1.0 + 0.0006 * dr[3]))
    h3 = h2 / (p["r3"] * (1.0 + 0.0006 * dr[4]))
    t_end = float(tq[-1]) + 1e-4
    ipk = 1.0 / float(_diode(np.array([_TOM_DRIVE]))[0])
    ev1 = _tom_events(h1, x0, t_end, ka, kb)
    s1 = _diode(_TOM_DRIVE * _tom_tri(tq, u, ev1, h1, x0, ka, kb)) * ipk
    s2 = _diode(_TOM_DRIVE * _tom_tri(tq, u, _tom_events(h2, x0, t_end, ka, kb), h2, x0, ka, kb)) * ipk
    m3 = min(n, _PRE + int((_TRIG + 1.03 * p["tau3"] * math.log(va / _VBE) + 0.003) * SR))
    s3 = np.zeros(n)
    s3[:m3] = _diode(_TOM_DRIVE * _tom_tri(tq[:m3], u[:m3], _tom_events(h3, x0, float(tq[m3 - 1]) + 1e-4, ka, kb),
                                           h3, x0, ka, kb)) * ipk
    # Envelopes: the accent charges them at t = 0 and no transistor mutes these VCAs, so the reset
    # level of the x1.5 and x2.75 oscillators is heard as a 2 ms step in front of the first wave.
    sc = 220e3 / (_VMAX - _VBE)
    v2 = _two_cap(tp, va, a, b, c)
    rise = 1.0 - np.exp(-tp / 0.0003)
    e1 = va * rise * np.exp(-tq / tau1)
    e3 = va * rise * np.exp(-tq / tau3)
    g2 = np.maximum(v2 - _VBE, 0.0) * (sc / 220e3)
    g1 = np.maximum((e1 - _VBE) / 470e3 + (v2 - _VBE) / 220e3, 0.0) * sc
    g3 = np.maximum(e3 - _VBE, 0.0) * (sc / 470e3)
    # Knock: for the first 25 ms a transistor (base: 1 M from a 10 / 6.8 / 5.6 nF capacitor that the 15 V
    # trigger charges) bypasses the 10 k shaper resistor of the x1.5 VCO with 1 k on positive half waves:
    # flat-topped and bright until the capacitor is empty. Rendered at 4x the rate, then decimated.
    nk = min(n, fast_len(_PRE + int(0.050 * SR)))
    os_ = 4
    t4 = (np.arange(nk * os_) - _PRE * os_) / (SR * os_)
    tq4 = np.maximum(t4 - _TRIG, 0.0)
    u4 = tq4 + ka * (1.0 - np.exp(-tq4 / _TOM_TF)) + kb * (1.0 - np.exp(-tq4 / _TOM_TS))
    vtri = 6.75 * _tom_tri(tq4, u4, ev1, h1, x0, ka, kb)
    ilim = _TOM_BETA * np.maximum(14.3 * np.exp(-tq4 / p["tauk"]) - 2.0 * _VBE, 0.0) / 1e6
    v_a = _diode(0.18347 * vtri)                                            # 10 k path alone
    v_b = _diode(_TOM_RB * (vtri / 10e3 + (vtri - 0.1) / 1e3), _TOM_RB * 2.0 * 2.52e-9)   # saturated
    v_c = _diode(0.18347 * vtri + 1835.0 * ilim)                            # current-limited
    v4 = np.maximum(v_a, np.minimum(v_b, v_c)) * ipk
    nf = int(0.005 * SR) * os_
    v4[-nf:] *= 0.5 + 0.5 * np.cos(math.pi * (np.arange(nf) + 1) / nf)
    sp = np.fft.rfft(v4)[: nk // 2 + 1]
    sp[-max(1, nk // 16):] *= np.linspace(1.0, 0.0, max(1, nk // 16))
    na = nk - nf // os_ - int(0.002 * SR)
    s1[:na] = (np.fft.irfft(sp, nk) * (1.0 / os_))[:na]
    # Tom noise (1.54 kHz low-pass, 722 Hz Q 2.35 high-pass) into the x2.75 VCA: a constant bleed, and
    # a click from a VCA that is shut during the trigger and then gets the charge of 4.7 nF through
    # 100 k (0.47 ms). 70 mV rms on that transistor: it expands the noise into pulses, the op-amp
    # behind it clips them at 2.5 times the oscillator level. Its emitter current is beta_r I_b (exp(u) - 1)
    # only until the transistor leaves saturation at beta_f I_b: without that ceiling single noise
    # peaks would still get through 4 ms later, when the base current is 70 dB down.
    m = min(n, _PRE + int(0.100 * SR))
    cn = np.zeros(n)
    nz = _fnoise(rng.standard_normal(m + 960), m, [("hp", 722.0, 2.35), ("lp1", 1539.0)])
    uc = 2.7 * nz
    cn[:m] = _TOM_BLEED * nz - (4.0 ** (snappy - 0.5)) * on[:m] * np.clip(
        1.12 * np.exp(-tq[:m] / 0.00047) * np.expm1(uc) / (1.0 + _TOM_EPS * np.exp(uc)), -2.52, 2.52)
    up = 4.0 ** (tone - 0.5)
    x = _swing(s2, g2, _TOM_K) + up * (_swing(s1, g1, _TOM_K) + _swing(s3 + cn, g3, _TOM_K))
    return _finish(x, vel, hp=20.0)


# ----------------------------------------------------------------------------- rim shot

_RS_F = ((495.0, 0.01e-6 * 470e3, 2.0 * 2.2e3 * 0.01e-6),         # F1: f0, R2 C, 2 R1 C
         (218.8, 0.027e-6 * 330e3, 2.0 * 2.2e3 * 0.027e-6),       # F2
         (1053.0, 0.0047e-6 * 470e3, 2.0 * 2.2e3 * 0.0047e-6))    # F3
_RS_PULSE = 0.84          # effective height of the differentiated trigger at the filter inputs (V)


def _rs(vel, tune, decay, tone, snappy, seed):
    va = _volts(vel)
    rng = rng_for("tr909", "rs", seed)
    dr = rng.standard_normal(5)
    tune = min(max(tune, -24.0), 24.0)
    kf = 2.0 ** (tune / 12.0)
    dm = 4.0 ** (decay - 0.5)
    tau_v = 0.047 * dm * (1.0 + 0.01 * dr[3])
    dur = min(0.4, tau_v * math.log(va / _VBE) + 0.004)
    os_ = 4
    n = fast_len(int((dur + 0.03) * SR) + _PRE)
    n4 = n * os_
    sr4 = SR * os_
    f = np.fft.rfftfreq(n4, 1.0 / sr4)
    w = 2.0 * math.pi * f
    xs = (_RS_PULSE / dm) / (1.0 / 0.79e-3 + 1j * w) * np.exp(-1j * w * (_PRE / SR)) / (1.0 + 1j * f / 28000.0)
    xs *= 0.5 + 0.5 * np.cos(math.pi * np.clip((f - 60000.0) / 30000.0, 0.0, 1.0))
    r3 = 12e3 * (3.3 / 12.0) ** (2.0 * snappy)
    cond = (1.0 / 12e3, 1.0 / 12e3, 1.0 / r3)
    e = np.zeros(n4)
    for i, (f0, r2c, r1c) in enumerate(_RS_F):
        w0 = 2.0 * math.pi * f0 * kf * (1.0 + 0.001 * dr[i])
        hb = 1.0 + (1j * w * (r2c * dm / kf)) / (1.0 - (w / w0) ** 2 + 1j * w * (r1c / (kf * dm)))
        v = np.fft.irfft(xs * hb, n4) * sr4
        e += cond[i] * np.clip(v, -13.5, 13.5)
    rth = 1.0 / sum(cond)
    load = 12.68e3
    e *= rth * (load / (load + rth)) * 4.0 ** (tone - 0.5)
    v = _diode(e, _par(rth, load) * 2.0 * 2.52e-9)
    t4 = (np.arange(n4) - _PRE * os_) / sr4
    tp = np.maximum(t4, 0.0)
    g = np.maximum(va * np.exp(-tp / tau_v) * (1.0 - np.exp(-tp / 1.27e-4)) - _VBE, 0.0)
    kv = (680.0 / 12680.0) / 0.02585
    y4 = g * np.expm1(kv * v) * (1.0 / kv)
    sp = np.fft.rfft(y4)[: n // 2 + 1]
    fo = np.fft.rfftfreq(n, 1.0 / SR)
    sp = sp * (0.5 + 0.5 * np.cos(math.pi * np.clip((fo - 21000.0) / 3000.0, 0.0, 1.0)))
    y = np.fft.irfft(sp, n) * (1.0 / os_)
    # The decimator is circular: the pre-ring of the attack wraps to the end of the buffer, where the VCA
    # has been shut for 30 ms. Left in, it is a -67 dB tick that keeps 100 ms of silence from being trimmed.
    nf = int(0.004 * SR)
    y[n - nf:] *= 0.5 + 0.5 * np.cos(math.pi * (np.arange(nf) + 1) / nf)
    y = eq(y, [("hp", 229.0, 1.58)], tail=0.03, keep_tail=True)
    return _finish(y, vel, hp=20.0)


# ----------------------------------------------------------------------------- hand clap

_CP_PERIOD = 0.01095      # 1 M x 27 nF x ln(1.5)
_CP_TAIL = 0.18           # reverb path level re the bursts, snappy at noon
_CP_RESET = 0.0008        # length of the pulse that empties ENV1 (assumed: five time constants)


def _cp(vel, tune, decay, tone, snappy, seed, ref=None):
    va = _volts(vel)
    rng = rng_for("tr909", "cp", seed + 58)          # + 58: seed 0, the gain reference, has bursts of median height
    dr = rng.standard_normal(6)
    tune = min(max(tune, -24.0), 24.0)
    fc = 963.0 * 2.0 ** (tune / 12.0 + (tone - 0.5))
    dm = 4.0 ** (decay - 0.5)
    a = 1.0 / (470e3 * 0.1e-6 * dm)
    n, t = _time(0.05 + 0.75 * dm)                  # the tail is a plain exponential, tau 123 ms
    tp = np.maximum(t, 0.0)
    w = rng.standard_normal(n + 960)
    nb = np.tanh(0.58 * _fnoise(w, n, [("bp", fc, 2.13), ("hp1", 181.0)])) * (1.0 / 0.58)   # 30 mV rms on the OTA
    nt = _fnoise(w, n, [("bp", fc, 2.13), ("lp1", 440.0)])
    # Bursts: a transistor empties ENV1 (0.47 uF) to -15 V through 330 ohm (0.155 ms) at the trigger
    # and at each of the three restarts of the 27 nF sawtooth; it climbs back through 82 k (38.5 ms).
    # 15 k / 485 k of it sits on one base of a transistor pair that steers the accent current into the
    # BA662: one e-fold per 0.836 V. So a burst opens as an S-curve within 0.5 ms and falls like
    # exp(-17.1 (1 - exp(-t / 38.5 ms))): 2.25 ms at first, slower later.
    env = np.zeros(n)
    t0 = 0.0
    ln_prev = -17.8
    for i in range(4):
        per = _CP_PERIOD * (1.0 + 0.015 * dr[i])
        seg = (t >= t0) & (t < t0 + per) if i < 3 else t >= t0
        tt = t[seg] - t0
        tau = 0.0385 * (math.sqrt(dm) if i == 3 else 1.0)
        env[seg] = np.exp(ln_prev * np.exp(-tt / 0.000155)
                          - 17.1 * (1.0 - np.exp(-np.maximum(tt - _CP_RESET, 0.0) / tau)))
        ln_prev = -17.1 * (1.0 - math.exp(-(per - _CP_RESET) / tau))
        t0 += per
    burst = eq(nb * env, [("hp1", 1941.0)], tail=0.02) * ((va + 0.8) / (_VMAX + 0.8))
    gt = np.maximum(_two_cap(tp, va, a, 0.0, a) - _VBE, 0.0) * (1.0 / (0.2746 * _VMAX - _VBE)) * (t >= 0.0)
    nf = int(0.06 * SR)                             # this exponential never reaches the threshold: at the end of
    gt[n - nf:] *= 0.5 + 0.5 * np.cos(math.pi * (np.arange(nf) + 1) / nf)      # the render it is 55 dB down
    x = burst + (_CP_TAIL * 4.0 ** (snappy - 0.5)) * gt * nt
    return _finish(x, vel, hp=20.0, ref=ref)


# ----------------------------------------------------------------------------- PCM: the cymbal ROMs

_HAT_PSD = ((300.0, -26.0), (700.0, -19.0), (1500.0, -12.0), (3000.0, -6.0), (5000.0, -2.0),
            (7500.0, 0.0), (11000.0, 0.0), (14000.0, -2.5), (16500.0, -6.0), (18500.0, -12.0))
_CH_T60 = ((300.0, 0.15), (1000.0, 0.19), (2500.0, 0.23), (6000.0, 0.26), (12000.0, 0.24),
           (18000.0, 0.20))
_CR_PSD = ((200.0, -14.0), (400.0, -5.0), (800.0, -1.0), (2000.0, 0.0), (6000.0, 0.0), (9000.0, -1.5),
           (12000.0, -4.0), (15000.0, -7.0), (18500.0, -13.0))
_RD_PING = ((1000.0, -18.0), (2000.0, -6.0), (3500.0, 0.0), (5500.0, 0.0), (7500.0, -4.0),
            (10000.0, -9.0), (14000.0, -15.0), (18500.0, -22.0))
_RD_WASH = ((1500.0, -14.0), (3000.0, -3.0), (6000.0, 0.0), (9000.0, -1.0), (12000.0, -4.0),
            (15000.0, -8.0), (18500.0, -14.0))
_RD_TONE = ((450.0, -20.0), (1000.0, -12.0), (3000.0, 0.0), (6000.0, 0.0), (9000.0, -4.0))
_F_TOP = 18500.0          # the recorder's anti-alias filter (Nyquist is 20 kHz)


def _tab(f, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    return np.interp(np.log2(np.maximum(f, 1.0)), np.log2(pts[:, 0]), pts[:, 1])


def _plate_modes(rng, density: float, f_lo: float, f_hi: float, twins: float = 0.6) -> np.ndarray:
    """Mode frequencies of a thin plate: constant density, Wigner (level-repulsion) spacings; a share
    ``twins`` of the modes are doublets split by 0.08 .. 0.6 % (slow beating of each partial)."""
    base = density / (1.0 + twins)
    n = int(base * (f_hi - f_lo) * 1.4) + 32
    s = np.sqrt(-(4.0 / math.pi) * np.log1p(-rng.random(n))) / base
    f = f_lo + np.cumsum(s)
    f = f[f < f_hi]
    pick = rng.random(len(f)) < twins
    split = f[pick] * (0.0008 + 0.0052 * rng.random(int(pick.sum()))) + 2.0
    f = np.concatenate([f, f[pick] + split])
    return f[f < f_hi]


def _layer(rng, k, m, f, lev_db, t60, sigma=4.5, p_fast=0.4, fast_mult=0.4, slow_mult=1.2,
           build=None, split=2000.0):
    """Sum of decaying partials -> (part below ``split`` Hz, part above); unit RMS at t = 0.

    Partials are grouped per half octave and per decay speed; each group is one inverse FFT of
    its line spectrum (lines on a clock / m grid) times one envelope."""
    nl = len(f)
    amp = 10.0 ** ((np.asarray(lev_db) + sigma * rng.standard_normal(nl)) / 20.0)
    amp *= 1.0 / math.sqrt(0.5 * float(np.sum(amp * amp)))
    z = amp * np.exp(2j * math.pi * rng.random(nl))
    fast = rng.random(nl) < p_fast
    bins = np.rint(f * (m / _FCK)).astype(np.int64)
    band = np.floor(2.0 * np.log2(f / 160.0)).astype(np.int64)
    t = np.arange(k) / _FCK
    lo, hi = np.zeros(k), np.zeros(k)
    for b in np.unique(band):
        fc = 160.0 * 2.0 ** ((b + 0.5) / 2.0)
        for is_fast in (True, False):
            sel = (band == b) & (fast == is_fast)
            if not sel.any():
                continue
            sp = np.zeros(m // 2 + 1, dtype=np.complex128)
            np.add.at(sp, bins[sel], z[sel])
            g = np.fft.irfft(sp, m)[:k] * (0.5 * m)
            env = np.exp(-t * (LN1000 / (t60(fc) * (fast_mult if is_fast else slow_mult))))
            if build is not None:
                env *= build(fc, t)
            if fc >= split:
                hi += g * env
            else:
                lo += g * env
    return lo, hi


def _noise_rom(rng, k, spec) -> np.ndarray:
    """Unit-RMS filtered noise at the ROM rate."""
    w = rng.standard_normal(k + 780)
    y = eq(w, spec, tail=0.02, sr=int(_FCK))[780:]
    return y * (1.0 / (math.sqrt(float(np.mean(y * y))) + 1e-30))


def _hat_pair():
    """Modes of the two 14" cymbals of the hi-hat (the closed and the open sample are the same pair) and
    how well each one radiates (dB)."""
    hp = _CACHE.get("hat_pair")
    if hp is None:
        rng = rng_for("tr909.rom", "hat")
        f = np.concatenate([_plate_modes(rng, 0.042, 180.0, _F_TOP), _plate_modes(rng, 0.045, 195.0, _F_TOP)])
        hp = _CACHE["hat_pair"] = (f, 3.2 * rng.standard_normal(len(f)))
    return hp


def _to_rom(x: np.ndarray, tick: np.ndarray | None = None) -> np.ndarray:
    """The level compressor, the 6-bit converter and the playback VCA's transfer curve.

    The recording is divided by its own 10 ms RMS envelope (the decay comes back in analogue), set to
    an RMS of 0.3 of full scale and stored as 64 codes. On playback the weighted resistors (5 k ..
    160 k) feed 22 ohm, so a code is (code - 31.5) x 0.68 mV on the collector of the swing VCA, whose
    emitter current is base current x (exp(v / 25.85 mV) - 1): the staircase keeps its 64 steps but
    they are no longer equal. Returns that curve at unit gain (+1.56 .. -0.68).

    ``tick`` (a stick hit of a millisecond or two, at the start) joins behind the compressor: it is over
    before a 10 ms detector has risen, so it reaches the converter at its own level, and the top codes
    clip what is left over."""
    e = np.sqrt(smooth(x * x, 0.010 * _FCK / SR))
    y = x / np.maximum(e, 1e-4 * float(np.max(e)))
    y *= 0.30 / math.sqrt(float(np.mean(y * y)))
    if tick is not None:
        y[:len(tick)] += tick
    s = (np.clip(np.rint(y * 31.5 + 31.5), 0.0, 63.0) - 31.5) * (1.0 / 31.5)
    return np.expm1(_K_PCM * s) * (1.0 / _K_PCM)


def _rom(kind: str) -> np.ndarray:
    rom = _CACHE.get(("rom", kind))
    if rom is not None:
        return rom
    rng = rng_for("tr909.rom", kind)
    tick = None
    if kind in ("ch", "oh"):
        closed = kind == "ch"
        k, m = (8192, 16384) if closed else (24576, 32768)
        t = np.arange(k) / _FCK
        f, radiate = _hat_pair()
        if closed:      # pedal down, not tight: the contact damps every band alike, about a quarter second
            t60 = lambda fc: float(_tab(fc, _CH_T60))
        else:
            t60 = lambda fc: 1.45 * (max(fc, 800.0) / 1000.0) ** -0.12
        lo, hi = _layer(rng, k, m, f, _tab(f, _HAT_PSD) + radiate, t60, sigma=3.2, p_fast=0.45,
                        fast_mult=0.45 if closed else 0.3, slow_mult=1.25)
        rattle = np.clip(_noise_rom(rng, k, [("bp", 140.0, 0.7)]), -1.6, 2.5)
        x = lo + hi * (1.0 + (0.25 if closed else 0.5) * rattle)
        nt = 320
        x[:nt] += ((1.5 if closed else 1.0) * np.exp(-t[:nt] / 0.0006)
                   * _noise_rom(rng, nt, [("bhp", 3000.0, 2), ("blp", 11000.0, 2)]))
    elif kind == "cr":
        k = m = 32768
        t = np.arange(k) / _FCK
        f = _plate_modes(rng, 0.064, 150.0, _F_TOP)
        build = lambda fc, tt: 1.0 - (0.8 if fc >= 2000.0 else 0.35) * np.exp(-tt / 0.009)
        lo, hi = _layer(rng, k, m, f, _tab(f, _CR_PSD), lambda fc: min(4.5, 4.5 * (fc / 1000.0) ** -0.41),
                        p_fast=0.35, fast_mult=0.3, slow_mult=1.0, build=build)
        x = lo + hi
        nt = 400
        x[:nt] += 0.7 * np.exp(-t[:nt] / 0.001) * _noise_rom(rng, nt, [("bhp", 800.0, 2), ("blp", 9000.0, 2)])
    else:  # ride
        k = m = 32768
        t = np.arange(k) / _FCK
        fp = _plate_modes(rng, 0.06, 1200.0, _F_TOP)
        plo, phi = _layer(rng, k, m, fp, _tab(fp, _RD_PING), lambda fc: 0.22, p_fast=0.5,
                          fast_mult=0.5, slow_mult=1.3)
        fw = _plate_modes(rng, 0.06, 900.0, _F_TOP)
        build = lambda fc, tt: 1.0 - 0.7 * np.exp(-tt / 0.06)
        wlo, whi = _layer(rng, k, m, fw, _tab(fw, _RD_WASH), lambda fc: 4.0 * (fc / 1000.0) ** -0.4,
                          p_fast=0.3, fast_mult=0.4, slow_mult=1.0, build=build)
        ft = 450.0 * (9000.0 / 450.0) ** ((np.arange(34) + rng.random(34)) / 34.0)
        ft = np.concatenate([ft, ft * (1.0 + 0.0008 + 0.004 * rng.random(34)) + 2.0])
        tlo, thi = _layer(rng, k, m, ft, _tab(ft, _RD_TONE),
                          lambda fc: 2.8 * (fc / 1000.0) ** -0.3, sigma=3.5, p_fast=0.3, fast_mult=0.5,
                          slow_mult=1.1)
        x = (plo + phi) + 0.28 * (wlo + whi) + 0.42 * (tlo + thi)
        nt = 120                                 # the stick on the bow: about 2 ms, under the compressor (_to_rom)
        tick = np.exp(-t[:nt] / 0.001) * _noise_rom(rng, nt, [("bhp", 2500.0, 2), ("blp", 11000.0, 2)])
    x += 10.0 ** (-64.0 / 20.0) * _noise_rom(rng, k, [("blp", 17000.0, 6)])      # microphone and tape noise
    rom = _CACHE[("rom", kind)] = _to_rom(x, tick)
    return rom


# ----------------------------------------------------------------------------- PCM: the player

def _pcm_play(d: np.ndarray, fck: float, spec) -> np.ndarray:
    """6-bit latch + resistor DAC at clock ``fck`` -> analogue filters -> 48 kHz, without aliasing.

    The held staircase has the spectrum T sinc(fT) exp(-j pi f T) D(f) with D periodic in fck. With
    L output samples and M = L fck / SR ROM periods the output FFT bin j needs D at bin j mod M, so
    the images above fck / 2 come out exactly; the top 2.5 kHz is tapered instead of folding."""
    k = len(d)
    pre = 40                                   # ROM periods of silence: the band-limited edge rings there
    need = k + pre + 80
    length = fast_len(int(math.ceil(need * SR / fck)) + 8)
    m = max(int(round(length * fck / SR)), k + pre)
    buf = np.zeros(m)
    buf[pre:pre + k] = d
    spec_d = np.fft.rfft(buf)
    j = np.arange(length // 2 + 1)
    jm = j % m
    mir = jm > m // 2
    dj = spec_d[np.where(mir, m - jm, jm)]
    dj = np.where(mir, np.conj(dj), dj)
    f = j * (SR / length)
    u = j / float(m)
    h = (length / float(m)) * np.sinc(u) * np.exp(-1j * math.pi * u) * response(f, spec)
    h *= 0.5 + 0.5 * np.cos(math.pi * np.clip((f - 21500.0) / 2500.0, 0.0, 1.0))
    y = np.fft.irfft(dj * h, length)
    return y[max(0, int(pre * length / float(m)) - _PRE):]


def _pcm(voice, vel, tune, decay, tone, snappy, seed):
    rom = _rom(voice)
    k = len(rom)
    rng = rng_for("tr909", voice, seed)
    dr = rng.standard_normal(3)
    tune = min(max(tune, -12.0), 12.0)
    fck = _FCK * 2.0 ** (tune / 12.0) * (1.0 + 0.0004 * dr[0])
    idx = np.arange(k)
    spec = [("lp", 25950.0, 0.548), ("lp", 27700.0, 1.316)]
    if voice in ("ch", "oh"):
        # 1 uF, emptied by the trigger, refills to +5 V through OH DECAY (100 k + 1 M A), through the 220 k
        # that feeds the VCA's current mirror from it (base current = (5 V - v) / 220 k: a plain
        # exponential) and, for the closed hat, through CH DECAY (10 k + 100 k B) as well.
        if voice == "ch":
            tau = 1e-6 * _par(10e3 + 100e3 * decay, _par(250e3, 220e3))      # OH DECAY at noon
        else:
            tau = 1e-6 * _par(100e3 + 1e6 * _ataper(decay), 220e3)
        env = np.exp(-(idx / fck) / (tau * (1.0 + 0.01 * dr[1])))
        spec.append(("hp1", 723.0))
    else:
        # the six top address bits through 5 k .. 160 k and 270 k (470 k): 64 equal steps down to nothing
        env = (1.0 - (idx // (k // 64)) * (1.0 / 63.0)) ** (4.0 ** (0.5 - decay))
    live = np.nonzero(env > 2e-4)[0]
    kk = int(live[-1]) + 1 if len(live) else 64
    d = rom[:kk] * env[:kk]
    nf = min(kk, 256)
    d[kk - nf:] *= 0.5 + 0.5 * np.cos(math.pi * (np.arange(nf) + 1) / nf)
    spec.append(("hs", 6000.0, 12.0 * (tone - 0.5) - 3.0 * (1.0 - vel)))
    return _finish(_pcm_play(d, fck, spec), vel, hp=20.0, thresh=-66.0, pad=0.006)


# ----------------------------------------------------------------------------- front door

_BUILD = {
    "bd": _bd, "sd": _steady(_sd), "rs": _rs, "cp": _steady(_cp),
    "lt": lambda *a: _tom("lt", *a), "mt": lambda *a: _tom("mt", *a), "ht": lambda *a: _tom("ht", *a),
    "ch": lambda *a: _pcm("ch", *a), "oh": lambda *a: _pcm("oh", *a),
    "cr": lambda *a: _pcm("cr", *a), "rd": lambda *a: _pcm("rd", *a),
}


def hit(voice: str = "bd", vel: float = 1.0, tune: float = 0.0, decay: float = 0.5, tone: float = 0.5,
        snappy: float = 0.5, seed: int = 0) -> np.ndarray:
    """One TR-909 hit -> mono float32 (peak -3 dBFS at vel 1.0, 8.4 dB less at vel 0.5).

    ``voice``: bd sd lt mt ht rs cp ch oh cr rd (unknown names give the bass drum). ``vel`` 0..1
    (>= 0.6 is an accented step). ``tune`` in semitones. ``decay`` / ``tone`` / ``snappy`` are the
    panel knobs 0..1 where the voice has them and documented extensions (0.5 = stock) where it
    does not; see the module docstring. ``seed`` gives analogue hit-to-hit variation only."""
    v = voice.strip().lower().replace("-", "").replace("_", "").replace(" ", "") if isinstance(voice, str) else "bd"
    v = _ALIASES.get(v, v)
    if v not in _BUILD:
        v = "bd"
    try:
        sd = int(seed)
    except (TypeError, ValueError, OverflowError):
        sd = 0
    return _BUILD[v](_num(vel, 1.0, 0.02, 1.0), _num(tune, 0.0, -48.0, 48.0), _num(decay, 0.5, 0.0, 1.0),
                     _num(tone, 0.5, 0.0, 1.0), _num(snappy, 0.5, 0.0, 1.0), sd)


# ----------------------------------------------------------------------------- sound sheet

def _write_wav(path: str, x: np.ndarray) -> None:
    import wave

    pcm = (np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(path, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes(pcm.tobytes())


_SHEET = (
    ("bd", {}), ("bd_soft", dict(voice="bd", vel=0.5)), ("bd_long_tune+", dict(voice="bd", decay=0.9, tune=4.0)),
    ("bd_tight_click", dict(voice="bd", decay=0.2, tone=1.0)),
    ("sd", dict(voice="sd")), ("sd_soft", dict(voice="sd", vel=0.5)),
    ("sd_snappy_long", dict(voice="sd", snappy=0.9, tone=1.0)),
    ("sd_dry_high", dict(voice="sd", snappy=0.15, tune=4.0)),
    ("lt", dict(voice="lt")), ("mt", dict(voice="mt")), ("ht", dict(voice="ht")),
    ("lt_long", dict(voice="lt", decay=1.0)), ("ht_short_soft", dict(voice="ht", decay=0.0, vel=0.5)),
    ("rs", dict(voice="rs")), ("rs_soft", dict(voice="rs", vel=0.5)),
    ("cp", dict(voice="cp")), ("cp_soft", dict(voice="cp", vel=0.5)),
    ("ch", dict(voice="ch")), ("ch_tight", dict(voice="ch", decay=0.1)), ("ch_soft", dict(voice="ch", vel=0.5)),
    ("oh", dict(voice="oh")), ("oh_long", dict(voice="oh", decay=1.0)), ("oh_tune-3", dict(voice="oh", tune=-3.0)),
    ("cr", dict(voice="cr")), ("cr_tune-4", dict(voice="cr", tune=-4.0)),
    ("rd", dict(voice="rd")), ("rd_tune+3", dict(voice="rd", tune=3.0)),
)


def _main(argv) -> int:
    import os

    out = argv[1] if len(argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    gap = np.zeros(int(0.25 * SR), dtype=np.float32)
    parts, index, pos = [], [], 0
    for name, kw in _SHEET:
        x = hit(**kw)
        _write_wav(os.path.join(out, f"tr909_{name}.wav"), x)
        index.append(f"{pos / SR:8.3f} s  {len(x) / SR:6.3f} s  tr909_{name}  {kw}")
        parts += [x, gap]
        pos += len(x) + len(gap)
    _write_wav(os.path.join(out, "tr909_sheet.wav"), np.concatenate(parts))
    with open(os.path.join(out, "tr909_sheet.txt"), "w", encoding="utf-8") as fh:
        fh.write("start      length    file  arguments\n" + "\n".join(index) + "\n")
    print(f"tr909: wrote {len(_SHEET)} hits, tr909_sheet.wav and tr909_sheet.txt to {out}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv))
