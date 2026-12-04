# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mallets, bells and plucks: the tuned percussion that makes atmospheric jungle sparkle.

    phrase(patch, notes, dur, tune, seed, macro) -> float32 (2, n)

Seven polyphonic, percussive patches: ``vibes`` ``marimba`` ``kalimba`` ``musicbox`` (struck and
plucked bars, modelled mode by mode), ``bell`` ``crystal`` (the D-50 / DX bell and the pure triangle
arpeggio tone of the reference mix) and ``pluck`` (a soft subtractive synth pluck).

How a note is made
------------------
Everything is a sum of sinusoids, so nothing can alias and every partial sits exactly where the
instrument has it. A struck object is a set of modes ``a_m exp(-sig_m t) cos(w_m t)``; ``_ring``
renders such a set without a single ``sin`` call: one block of ``B`` samples of every mode (a small
matrix) times the complex state of every mode at the start of each block (another small matrix) is
one matrix product. That is some hundred times faster than evaluating the modes, so a note can
afford thirty modes and a second copy of each for its attack. ``_ring_env`` is the same with a
break-point amplitude envelope per mode (linear inside each block): it carries the filter sweep of
the pluck and the motor tremolo and damper of the vibraphone.

The excitation of a bar is a force pulse, not an envelope. ``_strike`` convolves the modal impulse
response with ``F(t) ~ (t/tau)^1.3 exp(-t/tau)`` (fast rise, slow fall, like yarn or flesh; no
spectral nulls), ``|F(f)| = (1 + (f/fh)^2)^-1.15`` with ``fh = 1 / (2 pi tau)``. A soft, slow stroke
has a long contact time: low ``fh``, the upper modes hardly start, the onset takes a millisecond
longer. That one number is "velocity changes timbre" for every struck patch. After the contact the
modes ring freely (exact closed form); during it the response is computed by direct convolution.
Modes start in the phase of a velocity response (``_free``), which has no DC at all and puts the
"tock" of the contact where a microphone hears it.

Notes are damped the way the instrument is damped. While a key is held a note decays at its natural
rate; at note-off the bell and synth patches switch every mode to a faster decay (same amplitude
and phase, so no click), the vibraphone lowers its damper, and marimba, kalimba and music box have
no damper at all and ignore the note length.

Patches (numbers at the default macros, velocity 0.8)
-----------------------------------------------------
vibes     Aluminium bars over resonator tubes. Modes 1 : 4 : 10 : 18.2 : 27.5 (the third falls to
          9.5 in the top octave, every bar is off by a fraction of a percent in its own way). T60
          9.5 s at C4 (x 2^-0.6 per octave: 12 s at F3, 3.5 s at F6), 2.0 s for the double octave,
          0.6 s for mode 3: a long pure fundamental under a metallic onset that is gone in half a
          second. The tube doubles the fundamental and takes Q / (pi f) to fill, so mode 1 blooms
          (7 ms at C4). Cord mallet fh = 900 Hz at C4 (x 2^0.65 per octave, x vel^0.45). The strike
          position changes from hit to hit: mode 2 has a node in the middle of the bar, so the 4 f
          partial moves by 7 dB between hits. Motor: ``motion`` sets the fan speed 4 .. 7 Hz and
          the depth (2.5 dB at 0.25, 4.4 dB at 0.5, 5.8 dB at 1); it modulates only what the tube
          radiates (mode 1), so the tone colour breathes too, a tenth of a turn apart between left
          and right. ``decay`` is the pedal: 0 = damper on at note-off (T60 0.12 s), 0.5 = half
          pedal (1.1 s at C4), 1 = rings out.
marimba   Rosewood: 1 : 4 : 9.9 (9.2 from F5 up, untuned in the top octave), T60 0.83 s at C4
          (x 2^-0.85 per octave: 1.5 s at C3, 0.26 s at C6), upper modes 0.32 and 0.12 of that.
          Tube bloom 9 ms at C4. Yarn mallet fh = 1 kHz at C4. The knock is a cluster of seven
          short modes (five of mallet and frame between 350 Hz and 2.8 kHz, two torsional modes
          of the bar, T60 14 .. 60 ms, -18 dB each) that belongs to the bar, plus 5 ms of noise.
kalimba   Steel tines on a wooden box: 1 : 5.85 : 17 (5.4 .. 6.3 from tine to tine), T60 0.9 s
          at C5, the overtone only 0.11 s. Plucked, so the modes start at their maximum and the
          release of the nail (fh 4 kHz x vel^0.7) is the click. The bridge is not linear: octave
          and twelfth of the fundamental at -19 / -30 dB die twice and three times as fast. Five
          box modes (212, 392, 605, 880, 1270 Hz, Q 9 .. 22) take the thump of every pluck and
          lift the tines that sit on them. ``air`` adds a tick and the rattle: noise gated by
          each cycle of the tine while it swings wider than a threshold, so only loud notes buzz
          and the buzz stops before the note does.
musicbox  Comb teeth, clamped-free: 1 : 6.27 : 17.55, T60 2.3 s at C6, overtone 0.3 s. Every
          tooth is a little out of tune (within 2.6 cents) and every pitch has two teeth that take
          turns, so a repeated note beats slowly against its predecessor. The comb passes the
          vibration on: the teeth an octave, a twelfth and two octaves higher answer at -33 .. -40
          dB with a 25 ms rise. Pin release fh 6.5 kHz, a mechanical tick 20 dB down (0.7 ms of
          5 .. 13 kHz noise and a 2 ms clack), three bedplate modes.
bell      Fantasia / crystal / tubular family. A hum of slightly stretched harmonics 1 .. 8 at
          0 -12 -19 -21.5 -23 -24 -25 -26 dB (the long bells of the reference), the first three as
          detuned pairs that beat at 0.9, 1.4 and 1.7 Hz (C5); the quiet twin of each pair sits on
          the other side, so the beat is deeper on one channel than on the other and the shimmer
          wanders (``motion`` = its depth, 2 .. 8 dB in mono). Every note turns that picture the
          other way round: a single note leans 1 dB to one side, a phrase stays in the middle.
          T60 3.4 s at C5 (``decay`` 2.2 .. 5.4 s) for the fundamental, down to 0.13 of that for
          partial 8; 13 ms rise (``attack`` 6 .. 36 ms). On top a strike of free-bar partials 2.76
          5.40 8.93 13.3 18.6 at -5 -4 -8 -13 -19 dB that start in 2.6 ms and last 0.8 .. 0.15 s:
          bright for 200 ms, then mellow, and 15 dB down after 0.4 .. 0.5 s like the reference
          bell. ``attack`` is the beater as well: 0 strikes in 1 ms, 1 in 35 ms and 9 dB softer.
          Releasing the key shortens every partial to 0.7 of its ring.
crystal   The arpeggio tone. A triangle (harmonics 1 3 5 7 9 at 1/k^1.8, no even harmonics) with
          two quiet copies one hertz either side for a slow shimmer (measured h3 -18 .. -25 dB
          from note to note, h5 -30 dB), an octave partial at -42 dB and a twelfth at -30 dB that
          outlast the rest. The envelope is that of a digital synth: 40 % of the level is there
          within 0.3 ms (the tick with which every note of the reference arpeggio speaks, there
          the whole level arrives in under 0.6 ms), the rest follows with a 3.3 ms time constant:
          5 ms from 10 to 90 % at velocity 0.8 (4 ms at 1.0, 8 ms at 0.3). While the key is held
          the level only sags (2 .. 3 dB over a 0.14 s gate: T60 4.7 s and the slow beat), then
          T60 0.58 s (``decay`` 0.40 .. 0.85 s). ``attack`` 0 = all tick, 1 = a soft 36 ms bell.
          Voiced for 84 .. 116: -1.5 dB per octave above C5, a gentle tilt above 9 kHz, nothing
          at all above 20 kHz.
pluck     Saw + 42 % pulse at half its level (second harmonic 6 .. 14 dB under the fundamental at
          the onset, 8 to 9 on average; the reference pluck has it at -7), 2.2 cents apart
          (``detune`` 0 .. 8; each note starts anywhere in the cycle and the two oscillators
          within 40 degrees of each other, so no two notes have quite the same colour), through a
          four-pole ladder low-pass with a little resonance whose cutoff falls from 12 f to 1.4 f
          with a 30 ms time constant.
          Amplifier: 15 ms rise (14 .. 20 ms with velocity), then 15 dB down within 40 ms to a
          tail 25 dB below the peak that rings out with T60 0.86 s: peak to -60 dB in 0.52 s for
          a 16th note. ``decay`` moves all of it: 0 = 15 dB down in 28 ms, tail at -31 dB, gone
          in 0.28 s; 1 = 15 dB down in 0.1 s, tail at -19 dB with T60 1.6 s. Rendered as
          per-harmonic envelopes (the filter's magnitude response sampled every 0.7 ms), so it
          cannot alias.

Macros (all 0 .. 1, default 0.5): ``tone`` mallet hardness / brightness, ``decay`` ring time (the
pedal for vibes), ``width`` stereo spread (0 = both channels identical, 0.5 = narrow, 1 = four
times as far apart), ``age`` 0 = full band, 0.5 = a 16 kHz converter, 1 = 4 kHz, 8 bit (the grit
stays inside the converter's band) on a tape with wow (up to 12 cents: one slow drift for all
notes of the phrase, repeating with the phrase length, so that equal phrases in a row drift as
one tape), ``air`` contact noise / rattle / tick, ``detune`` beating and tuning spread, ``motion``
motor (vibes) or shimmer depth (bell), ``attack`` (bell, crystal). ``INFO`` lists what each patch
reacts to.

Level: a note at velocity 0.8 peaks at -12 dBFS up to C5 and 1.5 dB less per octave above, for
any macro setting (each pitch is measured once per call on a neutral 0.2 s render). The marimba
keeps -12 dBFS to the top: its highest bars last 0.15 s and still sound 2 dB softer per octave.
Loudness follows ``vel^1.5`` (-9 dB at 0.4, -18 dB at 0.2) with the timbre change on top.

Stereo is narrow: instruments are laid out by pitch (20 % left to 20 % right at the default width,
80 % at ``width`` 1), marimba and music box alternate a little around that place like the alternate
pan of a sample player, bell and pluck change sides from note to note, and a note below 160 Hz is
identical left and right.

``python3 -m junglekit.audio.mallets OUTDIR`` writes a sound sheet, ``--selftest`` checks the module.
"""
from __future__ import annotations

import math

import numpy as np

from .core import LN1000, SR, TAU, db2lin, fast_len, midi_to_hz, pad_to, read_cubic, rng_for, soft_limit, trim_tail
from .filt import response

VERSION = 3

PATCHES = ("vibes", "bell", "crystal", "kalimba", "marimba", "musicbox", "pluck")

INFO: dict[str, dict] = {
    "vibes": {
        "range": [48, 93], "poly": True, "sustained": False,
        "macros": {"tone": 0.5, "decay": 0.5, "motion": 0.5, "width": 0.5, "air": 0.5, "age": 0.5},
        "desc": "vibraphone, soft mallets, motor tremolo (motion = fan speed); note length is the damper pedal",
    },
    "bell": {
        "range": [60, 100], "poly": True, "sustained": False,
        "macros": {"tone": 0.5, "decay": 0.5, "attack": 0.5, "detune": 0.5, "motion": 0.5, "width": 0.5,
                   "air": 0.5, "age": 0.5},
        "desc": "glassy D-50 / DX bell: bright strike, long beating tail (decay 2.2 .. 5.4 s)",
    },
    "crystal": {
        "range": [72, 116], "poly": True, "sustained": False,
        "macros": {"tone": 0.5, "decay": 0.5, "attack": 0.5, "detune": 0.5, "width": 0.5, "age": 0.5},
        "desc": "pure triangle bell for high arpeggios: gate 0.1 .. 0.2 s, then T60 0.4 .. 0.85 s (decay)",
    },
    "kalimba": {
        "range": [55, 91], "poly": True, "sustained": False,
        "macros": {"tone": 0.5, "decay": 0.5, "width": 0.5, "air": 0.5, "age": 0.5},
        "desc": "thumb piano on a wooden box: short, woody, a click on top; air = buzzing rattle",
    },
    "marimba": {
        "range": [40, 96], "poly": True, "sustained": False,
        "macros": {"tone": 0.5, "decay": 0.5, "width": 0.5, "air": 0.5, "age": 0.5},
        "desc": "rosewood marimba with resonators: warm thump, short decay; note length is ignored",
    },
    "musicbox": {
        "range": [65, 108], "poly": True, "sustained": False,
        "macros": {"tone": 0.5, "decay": 0.5, "detune": 0.5, "width": 0.5, "air": 0.5, "age": 0.5},
        "desc": "comb music box: high, pure, slightly out of tune, with a mechanical tick",
    },
    "pluck": {
        "range": [48, 88], "poly": True, "sustained": False,
        "macros": {"tone": 0.5, "decay": 0.5, "detune": 0.5, "width": 0.5, "age": 0.5},
        "desc": "soft synth pluck: saw + pulse through a fast-closing 24 dB low-pass; decay = tight .. long tail",
    },
}

_DEFAULT = "bell"
_MAX_NOTES = 1024
_MAX_NOTE_S = 24.0          # hard limit for one note's ring, seconds
_NOM_S = 0.2                # window of the level measurement, seconds
_CAL_VEL = 0.8
_MAXMAC = 600_000           # largest matrix product: stays below the BLAS threading threshold


# ----------------------------------------------------------------------------- modal engines

def _mm(x: np.ndarray, y: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """x (K, R) @ y (R, B), in slices of K small enough to stay on one core; into ``out`` if given."""
    k, r = x.shape
    if out is None:
        out = np.empty((k, y.shape[1]))
    step = max(1, _MAXMAC // (r * y.shape[1]))
    for a in range(0, k, step):
        np.matmul(x[a:a + step], y, out=out[a:a + step])
    return out


def _groups(count: np.ndarray):
    """Yield index arrays of modes with similar lengths (``count`` blocks or samples, 0 = skip),
    longest first."""
    order = np.argsort(-count, kind="stable")
    i, m = 0, len(order)
    while i < m and count[order[i]] > 0:
        top = count[order[i]]
        j = i + 1
        while j < m and count[order[j]] > 0 and count[order[j]] * 2 >= top:
            j += 1
        yield order[i:j], int(top)
        i = j


def _ring(f, sig, amp, n: int, w=None, floor: float = 1e-6, pre: int = 0) -> np.ndarray:
    """Sum of decaying sinusoids ``Im(amp_m exp((-sig_m + 2j pi f_m) t))``.

    ``f`` Hz, ``sig`` nepers / s, ``amp`` complex (a real amplitude starts in sine phase, an
    imaginary one in cosine phase). ``w`` (2, M) are channel gains: with it the result is (2, n).
    Each mode is rendered until it has fallen below ``floor``. ``pre`` empty samples are left in
    front of the result (room for what the caller puts before the ring).
    """
    n = max(int(n), 0)
    out = None
    if n > 0 and len(f) > 0:
        mag = np.abs(amp)
        if w is not None:
            mag = mag * np.max(np.abs(w), axis=0)
        live = mag > floor
        cnt = np.zeros(len(f), dtype=np.int64)
        cnt[live] = np.minimum(n, np.log(mag[live] / floor) / np.maximum(sig[live], 1e-9) * SR + 1.0).astype(np.int64)
        s = (-sig + 1j * TAU * f) / SR
        for idx, ng in _groups(cnt):
            b = min(2048, max(16, math.isqrt(ng)))
            k = -(-ng // b)
            sg = s[idx]
            p = np.exp(np.outer(sg, np.arange(b)))
            c = amp[idx, None] * np.exp(np.outer(sg * b, np.arange(k)))
            y = np.concatenate([p.imag, p.real])
            first = out is None
            if first:                                       # the longest group is written in place
                size = pre + max(n, k * b)
                out = np.zeros(size) if w is None else np.zeros((2, size))
            for ch in ((0,) if w is None else (0, 1)):
                cw = c if w is None else c * w[ch, idx, None]
                x = np.concatenate([cw.real, cw.imag]).T
                row = out if w is None else out[ch]
                if first:
                    _mm(x, y, row[pre:pre + k * b].reshape(k, b))
                else:
                    row[pre:pre + ng] += _mm(x, y).reshape(-1)[:ng]
    if out is None:
        return np.zeros(pre + n) if w is None else np.zeros((2, pre + n))
    return out[..., :pre + n]


def _ring_env(f, sig, amp, env, blk: int, n: int, w=None, floor: float = 3e-5, pre: int = 0) -> np.ndarray:
    """``_ring`` with an amplitude envelope per mode: ``env`` (M, K + 1) holds break-points every
    ``blk`` samples (K >= n / blk), linear in between. Modes with no gain on a channel cost
    nothing there."""
    n = max(int(n), 0)
    kt = min(env.shape[1] - 1, -(-n // blk))
    size = pre + max(n, kt * blk)
    out = np.zeros(size) if w is None else np.zeros((2, size))
    if n == 0 or len(f) == 0 or kt <= 0:
        return out[..., :pre + n]
    mag = np.abs(amp)
    if w is not None:
        mag = mag * np.max(np.abs(w), axis=0)
    lev = env[:, :kt + 1] * mag[:, None]
    if np.any(sig > 0.0):
        lev = lev * np.exp(-np.outer(sig * (blk / SR), np.arange(kt + 1)))
    alive = lev > floor
    last = kt - np.argmax(alive[:, ::-1], axis=1)           # last break-point above the floor
    cnt = np.where(alive.any(axis=1), np.minimum(kt, last + 1), 0)
    s = (-sig + 1j * TAU * f) / SR
    ramp = np.arange(blk) / blk
    fresh = [True, True]
    for idx, kg in _groups(cnt):
        sg = s[idx]
        p = np.exp(np.outer(sg, np.arange(blk)))
        c = amp[idx, None] * np.exp(np.outer(sg * blk, np.arange(kg)))
        e0 = env[idx, :kg]
        c0 = c * e0
        c1 = c * (env[idx, 1:kg + 1] - e0)
        pr = p * ramp
        for ch in ((0,) if w is None else (0, 1)):
            if w is None:
                x = np.concatenate([c0.real, c0.imag, c1.real, c1.imag])
                y = np.concatenate([p.imag, p.real, pr.imag, pr.real])
                row = out
            else:
                g = w[ch, idx]
                use = np.flatnonzero(g)
                if len(use) == 0:
                    continue
                g = g[use, None]
                x = np.concatenate([c0.real[use] * g, c0.imag[use] * g, c1.real[use] * g, c1.imag[use] * g])
                y = np.concatenate([p.imag[use], p.real[use], pr.imag[use], pr.real[use]])
                row = out[ch]
            dst = row[pre:pre + kg * blk].reshape(kg, blk)
            if fresh[ch]:                                   # the longest group is written in place
                _mm(x.T, y, dst)
                fresh[ch] = False
            else:
                dst += _mm(x.T, y)
    return out[..., :pre + n]


def _free(f, sig, a):
    """Complex amplitudes for ``_ring``: each mode becomes ``a exp(-sig t) cos(w t + sig / w)``, the
    velocity of a resonator after a blow (or after its release), which has exactly zero mean."""
    s = -sig + 1j * TAU * f
    return a * s / np.abs(s)


def _strike(f, sig, amp, fh: float, shape: float = 1.3, split: int = 0):
    """Excite a modal set with the force pulse ``(t/tau)^shape exp(-t/tau)``, ``tau = 1/(2 pi fh)``.

    Returns ``(head, amp_after, ln)``: the first ``ln`` samples (direct convolution of the pulse
    with the impulse response; two rows, modes ``[:split]`` and ``[split:]``, if ``split`` is set)
    and the complex amplitudes with which the modes ring on from sample ``ln`` (the pulse's
    transform at each mode's complex frequency)."""
    tau = SR / (TAU * min(9000.0, max(fh, 110.0)))          # samples
    ln = int(tau * (shape + 9.0)) + 4
    k = np.arange(ln)
    u = np.minimum(1.0, (ln - k) / (0.3 * ln))
    pulse = (k / tau) ** shape * np.exp(-k / tau) * (u * u * (3.0 - 2.0 * u))
    pulse /= pulse.sum()
    s = (-sig + 1j * TAU * f) / SR
    e = np.exp(np.outer(s, k))                              # (M, ln)
    hm = (amp[:, None] * e).imag
    if split:
        head = np.stack([np.convolve(pulse, hm[:split].sum(axis=0))[:ln],
                         np.convolve(pulse, hm[split:].sum(axis=0))[:ln]])
    else:
        head = np.convolve(pulse, hm.sum(axis=0))[:ln]
    after = amp * (np.exp(np.outer(-s, k)) @ pulse) * np.exp(s * ln)
    return head, after, ln


_TGRID = np.geomspace(0.003, _MAX_NOTE_S, 90)


def _ring_time(mag, sig, thr: float) -> float:
    """Seconds until ``sum(mag * exp(-sig t))`` has fallen below ``thr``."""
    lev = (mag[:, None] * np.exp(-np.outer(sig, _TGRID))).sum(axis=0)
    below = lev < thr
    return float(_TGRID[int(np.argmax(below))]) if below.any() else _MAX_NOTE_S


def _gated(f, sig, amp, w, gate: float, rel, n: int) -> np.ndarray:
    """Modal note with a key: natural decay ``sig`` while held, ``sig + rel`` after ``gate`` s."""
    n1 = min(n, max(1, int(round(gate * SR))))
    if n1 >= n:
        return _ring(f, sig, amp, n, w)
    out = _ring(f, sig + rel, amp * np.exp((-sig + 1j * TAU * f) * (n1 / SR)), n - n1, w, pre=n1)
    out[:, :n1] = _ring(f, sig, amp, n1, w)
    return out


# ----------------------------------------------------------------------------- shared helpers

def _num(v, lo: float, hi: float, default: float) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return lo if v < lo else hi if v > hi else v


def _hf(f, fa: float):
    """Converter voicing: amplitude of a partial at ``f`` Hz. 18 dB / octave above ``fa`` and a
    taper that leaves nothing above 20 kHz, so no partial ever comes near Nyquist."""
    f = np.asarray(f, dtype=np.float64)
    u = np.clip((20000.0 - f) / 3000.0, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u) / np.sqrt(1.0 + (f / fa) ** 6)


def _bal(pan: float) -> tuple[float, float]:
    """Balance law: the near channel stays at unity, the far one follows the constant-power ratio."""
    pan = min(1.0, max(-1.0, pan))
    gl, gr = math.cos((1.0 + pan) * (math.pi * 0.25)), math.cos((1.0 - pan) * (math.pi * 0.25))
    top = max(gl, gr)
    return gl / top, gr / top


def _wpan(pans) -> np.ndarray:
    """Channel gains (2, M) for per-mode pans."""
    pans = np.clip(np.asarray(pans, dtype=np.float64), -1.0, 1.0)
    return np.stack([np.cos((1.0 + pans) * (math.pi * 0.25)),
                     np.cos((1.0 - pans) * (math.pi * 0.25))]) * math.sqrt(2.0)


def _stereo(x: np.ndarray, pan: float) -> np.ndarray:
    gl, gr = _bal(pan)
    if x.ndim == 1:
        return np.stack([x * gl, x * gr])
    if gl != 1.0:
        x[0] *= gl
    if gr != 1.0:
        x[1] *= gr
    return x


_BANDS = {"thump": (500.0, 2500.0), "mid": (700.0, 3500.0), "tick": (3000.0, 9000.0),
          "hiss": (5000.0, 13000.0), "buzz": (1800.0, 7000.0), "chiff": (1500.0, 6500.0)}
_POOL_N = 1 << 15


class _Cx:
    """What one phrase shares between its notes."""

    __slots__ = ("patch", "m", "tune", "seed", "width", "fa", "bits", "smooth", "wow", "wow_ph", "lfo_ph",
                 "bars", "pools", "cal", "count")

    def __init__(self, patch: str, macro, tune: float, seed: int):
        m = dict(INFO[patch]["macros"])
        if isinstance(macro, dict):
            for key, val in macro.items():
                if key in m:
                    m[key] = _num(val, 0.0, 1.0, m[key])
        self.patch, self.m, self.tune, self.seed = patch, m, tune, seed
        wd = m.get("width", 0.5)
        self.width = 2.0 * wd * wd                          # 0 = mono, 0.5 = narrow (0.5), 1 = wide (2.0)
        age = m.get("age", 0.5)
        self.fa = 16000.0 * 2.0 ** (-4.0 * (age - 0.5)) if age >= 0.5 else 16000.0 * 2.0 ** (0.8 * (0.5 - age))
        self.bits = 16.0 - 16.0 * (age - 0.5) if age > 0.5 else 0.0
        # the old sampler's output filter comes after its converter: three running means, -3 dB near fa
        box = np.full(int(round(1.0 + 8000.0 / self.fa)), 1.0)
        self.smooth = np.convolve(np.convolve(box, box), box) / float(len(box)) ** 3
        self.wow = 24.0 * max(0.0, age - 0.5)               # cents, peak (see _wow)
        ph = rng_for("mallets.phase", patch, seed).uniform(0.0, TAU, 3)
        self.wow_ph, self.lfo_ph = (float(ph[0]), float(ph[1])), float(ph[2])
        self.bars: dict = {}
        self.pools: dict = {}
        self.cal: dict = {}
        self.count: dict = {}

    def bar(self, midi: float):
        """The fixed character of one bar / tine / tooth: (normal deviates, uniform deviates)."""
        key = int(round(midi))
        b = self.bars.get(key)
        if b is None:
            r = rng_for("mallets.bar", self.patch, key)
            b = (np.clip(r.standard_normal(12), -2.0, 2.0), r.random(24))
            self.bars[key] = b
        return b

    def noise(self, band: str, pos: float, n: int) -> np.ndarray:
        """``n`` samples of unit-RMS band noise from the phrase's pool (``pos`` 0..1 picks where)."""
        p = self.pools.get(band)
        if p is None:
            sp = self.pools.get("")
            if sp is None:
                sp = np.fft.rfft(rng_for("mallets.noise", self.patch, self.seed).standard_normal(_POOL_N))
                self.pools[""] = sp
            fr = np.fft.rfftfreq(_POOL_N, 1.0 / SR)
            lo, hi = _BANDS[band]
            shape = np.abs(response(fr, [("bhp", lo, 2), ("blp", hi, 2)])) * _hf(fr, self.fa)
            p = np.fft.irfft(sp * shape, _POOL_N)
            p /= math.sqrt(float(np.mean(p * p))) + 1e-30
            self.pools[band] = p
        a = int(pos * (_POOL_N - 1))
        if a + n <= _POOL_N:
            return p[a:a + n]
        return p.take(np.arange(a, a + n), mode="wrap")     # the pool is periodic

    def spread(self, f0: float) -> float:
        """Stereo width for a note at ``f0``: 0.5 at the default ``width``, 2 at ``width`` 1, fading
        to mono between 320 and 160 Hz (a note with a fundamental below 160 Hz is identical left
        and right)."""
        return self.width * min(1.0, max(0.0, math.log2(max(f0, 1.0) / 160.0)))

    def turn(self, nom: bool) -> float:
        """+1 or -1 in turn from note to note (the seed decides which comes first); +1 for the
        level measurement, which does not count."""
        if nom:
            return 1.0
        k = self.count.get("turn", self.seed & 1)
        self.count["turn"] = k + 1
        return 1.0 if k % 2 == 0 else -1.0

    def altpan(self, f0: float, nom: bool) -> float:
        """The alternate pan of a sample player: successive notes a little left and right of their
        place (5 % at the default width, 20 % at ``width`` 1)."""
        return 0.1 * min(2.0, self.spread(f0)) * self.turn(nom)

    def keypan(self, midi: float, f0: float, centre: float, span: float = 24.0) -> float:
        """Pan by position on the instrument; lows stay in the middle."""
        return min(0.85, self.spread(f0) * 0.4) * max(-1.0, min(1.0, (midi - centre) / span))


def _burst(n: int, noise: np.ndarray, level: float, tau: float, rise: float = 0.0003) -> np.ndarray:
    """A noise burst: ``level * (1 - exp(-t/rise)) * exp(-t/tau)`` times the noise."""
    m = min(n, len(noise), int(tau * SR * 9.0) + 8)
    t = np.arange(m) / SR
    return noise[:m] * (level * (1.0 - np.exp(-t / rise)) * np.exp(-t / tau))


def _add(dst: np.ndarray, src: np.ndarray, at: int = 0) -> None:
    m = min(src.shape[-1], dst.shape[-1] - at)
    if m > 0:
        dst[..., at:at + m] += src[..., :m]


# ----------------------------------------------------------------------------- struck and plucked bars

_VIBES_DB = db2lin(np.array([0.0, -3.0, -7.0, -13.0, -18.0]))
_MARIMBA_DB = db2lin(np.array([0.0, 0.0, -4.0, -10.0]))


def _strike_pos(u: float) -> np.ndarray:
    """Relative excitation of bar modes 1..5 for a stroke ``u`` of the half length off centre."""
    return np.array([1.0 - 0.3 * u * u, 1.15 * math.sin(math.pi * u), math.cos(1.25 * math.pi * u),
                     math.sin(1.9 * math.pi * u), math.cos(2.4 * math.pi * u)])


def _v_vibes(cx: _Cx, f0, midi, vel, gate, t0, r, nom, nmax):
    m = cx.m
    bn, _ = cx.bar(midi)
    lo = math.log2(f0 / 262.0)
    rat = np.array([1.0, 4.0 * (1.0 + 0.0025 * bn[0]),
                    (10.0 - 0.25 * min(2.0, max(0.0, lo))) * (1.0 + 0.012 * bn[1]),
                    18.2 * (1.0 + 0.02 * bn[2]), 27.5 * (1.0 + 0.03 * bn[3])])
    lt = max(lo, -1.05)                                     # no bar rings longer than the lowest one (C3)
    t60 = np.array([9.5 * 2.0 ** (-0.6 * lt), 2.0 * 2.0 ** (-0.9 * lt), 0.6 * 2.0 ** -lt,
                    0.22 * 2.0 ** -lt, 0.12 * 2.0 ** -lt])
    f = rat * f0
    a = _VIBES_DB * _strike_pos(0.12 + 0.2 * r[0]) * _hf(f, cx.fa)
    sig = LN1000 / t60
    # mode 1 as the tube radiates it: the tube fills in Q / (pi f) seconds (bloom)
    taub = 6.0 / (math.pi * f0)
    f = np.concatenate([[f0], f])
    sig = np.concatenate([[sig[0] + 1.0 / taub], sig])
    amp = _free(f, sig, np.concatenate([[-0.5 * a[0]], a]))
    fh = 900.0 * 2.0 ** (0.65 * lo) * (vel / 0.8) ** 0.45 * 2.0 ** (2.2 * (m["tone"] - 0.5)) * (0.94 + 0.12 * r[1])
    head, amp, ln = _strike(f, sig, amp, fh, split=2)
    # damper
    dec = m["decay"]
    rel = LN1000 / (0.12 * 100.0 ** dec) if dec < 0.95 else 0.0
    mag = np.abs(amp)
    tg = max(gate, ln / SR)
    if rel > 0.0:
        end = tg + _ring_time(mag * np.exp(-sig * (tg - ln / SR)), sig + rel, 1e-4)
    else:
        end = ln / SR + _ring_time(mag, sig, 1e-4)
    n = int(min(nmax, end * SR))
    nb = n - ln
    if nb <= 0:
        return _stereo(head.sum(axis=0)[:n], 0.0)
    blk = 128
    kt = -(-nb // blk)
    tk = (ln + blk * np.arange(kt + 1)) / SR
    env_rel = np.exp(-rel * np.maximum(0.0, tk - tg)) if rel > 0.0 else np.ones(kt + 1)
    # motor: the fans open and close the tubes; the channels hear them up to a fifth of a turn apart
    mot = 0.0 if nom else m["motion"]
    depth = 0.5 * (1.0 - math.exp(-mot / 0.4)) / (1.0 - math.exp(-1.0 / 0.4))
    if depth > 0.0:
        ph = TAU * (4.0 + 3.0 * mot) * (t0 + tk) + cx.lfo_ph
        dph = 0.1 * TAU * min(1.25, cx.spread(f0))          # at most a quarter turn between the channels
        trem = [(1.0 - depth * (0.5 - 0.5 * np.cos(ph + d)) ** 1.2) / (1.0 - 0.23 * depth) for d in (dph, -dph)]
    else:
        trem = [np.ones(kt + 1)] * 2
    # modes 0 and 1 (what the tube radiates) once per channel, the rest in the middle
    nm = len(f)
    ix = np.concatenate([[0, 1, 0, 1], np.arange(2, nm)])
    w = np.ones((2, len(ix)))
    w[0, 2:4] = 0.0
    w[1, 0:2] = 0.0
    env = np.empty((len(ix), kt + 1))
    env[0:2] = trem[0] * env_rel
    env[2:4] = trem[1] * env_rel
    env[4:] = env_rel
    out = _ring_env(f[ix], sig[ix], amp[ix], env, blk, nb, w, pre=ln)
    out[0, :ln] = head[0] * trem[0][0] + head[1]
    out[1, :ln] = head[0] * trem[1][0] + head[1]
    if not nom and m["air"] > 0.0:
        _add(out, _burst(n, cx.noise("mid", r[2], 2048), 0.032 * m["air"] * vel, 0.003))
    return _stereo(out, cx.keypan(midi, f0, 71.0, 22.0))


def _bar_note(f, sig, a, fh, nmax):
    """Common tail of the damper-less patches: modes with real amplitudes ``a`` are struck (or
    released) with a pulse of bandwidth ``fh`` and ring out. Returns mono (n,)."""
    head, amp, ln = _strike(f, sig, _free(f, sig, a), fh)
    n = int(min(nmax, ln + _ring_time(np.abs(amp), sig, 1e-4) * SR))
    if n <= ln:
        return head[:n]
    out = _ring(f, sig, amp, n - ln, pre=ln)
    out[:ln] = head
    return out


def _v_marimba(cx: _Cx, f0, midi, vel, gate, t0, r, nom, nmax):
    m = cx.m
    bn, bu = cx.bar(midi)
    lo = math.log2(f0 / 262.0)
    hi = min(1.0, max(0.0, math.log2(f0 / 700.0) / 1.6))
    rat = np.array([1.0, (4.0 - 0.7 * hi) * (1.0 + 0.004 * bn[0]),
                    min(10.0, (9.9 - 0.7 * min(1.0, max(0.0, lo / 1.4)) - 1.2 * hi) * (1.0 + 0.015 * bn[1])),
                    17.5 * (1.0 + 0.03 * bn[2])])
    t1 = 0.83 * 2.0 ** (-0.85 * max(lo, -1.7)) * 2.0 ** (1.4 * (m["decay"] - 0.5))
    t60 = t1 * np.array([1.0, 0.32, 0.12, 0.06])
    f = rat * f0
    a = _MARIMBA_DB * _strike_pos(0.12 + 0.2 * r[0])[:4] * _hf(f, cx.fa)
    taub = 7.5 / (math.pi * f0)
    # knock: five modes of mallet and frame, two torsional modes of the bar; each bar has its own
    fk = np.concatenate([350.0 * 8.0 ** bu[0:5], [(1.85 + 0.6 * bu[5]) * f0, (5.2 + 2.0 * bu[6]) * f0]])
    tk = np.concatenate([0.035 * (350.0 / fk[:5]) ** 0.45, np.array([0.06, 0.035]) * 2.0 ** (-0.5 * lo)])
    lev = db2lin(np.array([-18.0, -18.0, -18.0, -18.0, -18.0, -16.0, -20.0]) + 6.0 * (r[3:10] - 0.5))
    ak = lev * _hf(fk, cx.fa) * np.where(bu[7:14] < 0.5, -1.0, 1.0)
    f = np.concatenate([[f0], f, fk])
    sig = np.concatenate([[LN1000 / t60[0] + 1.0 / taub], LN1000 / t60, LN1000 / tk])
    a = np.concatenate([[-0.65 * a[0]], a, ak])
    fh = 1000.0 * 2.0 ** (0.6 * lo) * (vel / 0.8) ** 0.5 * 2.0 ** (2.2 * (m["tone"] - 0.5)) * (0.94 + 0.12 * r[1])
    out = _bar_note(f, sig, a, fh, nmax)
    if not nom and m["air"] > 0.0:
        _add(out, _burst(len(out), cx.noise("thump", r[2], 2048), 0.06 * m["air"] * vel, 0.005))
    return _stereo(out, cx.keypan(midi, f0, 67.0, 28.0) + cx.altpan(f0, nom))


_KALIMBA_BOX = np.array([[212.0, 9.0, -15.0], [392.0, 13.0, -17.0], [605.0, 16.0, -19.0],
                         [880.0, 20.0, -23.0], [1270.0, 22.0, -26.0]])


def _v_kalimba(cx: _Cx, f0, midi, vel, gate, t0, r, nom, nmax):
    m = cx.m
    bn, bu = cx.bar(midi)
    lo = math.log2(f0 / 523.0)
    ds = 2.0 ** (1.7 * (m["decay"] - 0.5))
    r2 = min(6.3, max(5.4, 5.85 * (1.0 + 0.05 * bn[0])))
    r3 = min(17.8, max(16.0, 17.0 * (1.0 + 0.03 * bn[1])))
    t1 = 0.9 * 2.0 ** (-0.55 * max(lo, -1.5)) * ds
    f = f0 * np.array([1.0, 2.0, 3.0, r2, r3])
    t60 = np.array([t1, t1 / 2.0, t1 / 3.0, 0.11 * 2.0 ** (-0.3 * lo) * math.sqrt(ds), 0.035])
    nl = vel / 0.8                                          # bridge non-linearity grows with amplitude
    # tone: the pad of the thumb (overtones 5 .. 7 dB down) .. the nail close to the tip (as much up)
    a = db2lin(np.array([0.0, -19.0, -30.0, -11.0, -21.0]) + np.array([0.0, 3.0, 5.0, 10.0, 14.0]) * (m["tone"] - 0.5))
    a = a * np.array([1.0, nl, nl * nl, 1.0, 1.0])
    if not nom:                                             # no two plucks leave the nail the same way
        a = a * db2lin(np.array([0.0, 4.0, 6.0, 7.0, 9.0]) * (r[10:15] - 0.5))
    # the box: its resonances lift the partials that sit on them ...
    bf, bq, bl = _KALIMBA_BOX[:, 0], _KALIMBA_BOX[:, 1], db2lin(_KALIMBA_BOX[:, 2])
    lift = 1.0 + 0.6 * np.sum(1.0 / (1.0 + ((f[:, None] - bf[None, :]) * (2.0 * bq / bf)[None, :]) ** 2), axis=1)
    a = a * lift * _hf(f, cx.fa)
    # ... and take the static deflection of the pluck (opposite sign, so the release starts near zero)
    ab = -bl * 2.0 ** (-0.3 * lo) * db2lin(3.0 * (r[3:8] - 0.5))
    fh = 4000.0 * (vel / 0.8) ** 0.7 * 2.0 ** (1.6 * (m["tone"] - 0.5)) * (0.8 + 0.4 * r[1])
    out = _bar_note(np.concatenate([f, bf]), np.concatenate([LN1000 / t60, math.pi * bf / bq]),
                    np.concatenate([a, ab]), fh, nmax)
    air = 0.0 if nom else m["air"]
    if air > 0.0:
        n = len(out)
        _add(out, _burst(n, cx.noise("tick", r[2], 1024), 0.05 * air * vel, 0.0008, 0.0001))
        # rattle: noise let through once per cycle while the tine swings wider than a threshold
        s1 = LN1000 / t1
        thr = 0.42 / (0.6 + 0.8 * air)
        nb = min(n, int(max(0.0, math.log(max(nl / thr, 1.0)) / s1) * SR))
        if nb > 64:
            t = np.arange(nb) / SR
            gatefn = np.maximum(0.0, np.sin(TAU * f0 * t + TAU * r[8])) ** 3 * (1.0 - np.exp(-t / 0.003))
            _add(out, cx.noise("buzz", r[9], nb) * gatefn * (0.11 * air * air * (nl * np.exp(-s1 * t) - thr)))
    # tines alternate left and right of the lowest one in the middle
    deg = int(round((midi - 55.0) * 7.0 / 12.0))
    pan = (1.0 if deg % 2 else -1.0) * cx.spread(f0) * 0.4 * min(1.0, max(0.1, (midi - 55.0) / 30.0))
    return _stereo(out, pan)


_MUSICBOX_BOX = np.array([[540.0, 12.0, -22.0], [1180.0, 16.0, -24.0], [2350.0, 18.0, -27.0]])


def _v_musicbox(cx: _Cx, f0, midi, vel, gate, t0, r, nom, nmax):
    m = cx.m
    bn, bu = cx.bar(midi)
    key = int(round(midi))
    tooth = 0
    if not nom:                                             # two teeth per pitch take turns
        tooth = cx.count.get(key, 0) % 2
        cx.count[key] = cx.count.get(key, 0) + 1
    det = m["detune"] / 0.5
    f1 = f0 * 2.0 ** (min(2.6, max(-2.6, 1.5 * bn[2 + tooth] * det)) / 1200.0)
    lo = math.log2(f0 / 1047.0)
    ds = 2.0 ** (2.0 * (m["decay"] - 0.5))
    t1 = 2.3 * 2.0 ** (-0.6 * max(lo, -1.6)) * ds
    f = f1 * np.array([1.0, 6.27 * (1.0 + 0.02 * bn[0]), 17.55 * (1.0 + 0.02 * bn[1])])
    t60 = np.array([t1, 0.30 * 2.0 ** (-0.4 * lo) * math.sqrt(ds), 0.08])
    # tone: where the pin lets go of the tooth (overtones 5 .. 7 dB down or up) and how sharply (fh)
    a = db2lin(np.array([0.0, -17.0, -28.0]) + np.array([0.0, 10.0, 14.0]) * (m["tone"] - 0.5)
               + (0.0 if nom else 1.0) * np.array([0.0, 4.0, 6.0]) * (r[10:13] - 0.5))
    a = a * _hf(f, cx.fa)
    bf, bq = _MUSICBOX_BOX[:, 0], _MUSICBOX_BOX[:, 1]
    ab = -db2lin(_MUSICBOX_BOX[:, 2] + 3.0 * (r[3:6] - 0.5))
    fh = 6500.0 * (vel / 0.8) ** 0.45 * 2.0 ** (1.4 * (m["tone"] - 0.5)) * (0.92 + 0.16 * r[1])
    out = _bar_note(np.concatenate([f, bf]), np.concatenate([LN1000 / t60, math.pi * bf / bq]),
                    np.concatenate([a, ab]), fh, nmax)
    # sympathetic teeth: octave, twelfth, double octave, each with its own tuning error and a slow rise
    fs = f0 * np.array([2.0, 3.0, 4.0]) * 2.0 ** (2.0 * det * bn[4:7] / 1200.0)
    ok = fs < 4700.0
    if ok.any():
        fs = fs[ok]
        as_ = db2lin(np.array([-33.0, -38.0, -40.0]))[ok] * _hf(fs, cx.fa)
        ss = LN1000 / (2.3 * (1047.0 / fs) ** 0.6 * ds)
        ph = np.exp(1j * TAU * bu[0:3][ok])
        _add(out, _ring(np.tile(fs, 2), np.concatenate([ss, ss + 1.0 / 0.025]),
                        np.concatenate([as_ * ph, -as_ * ph]), len(out)))
    air = 0.0 if nom else m["air"]
    if air > 0.0:
        n = len(out)
        _add(out, _burst(n, cx.noise("hiss", r[2], 512), 0.24 * air * (0.5 + 0.5 * vel), 0.0007, 0.00008))
        _add(out, _burst(n, cx.noise("mid", r[6], 1024), 0.12 * air * (0.5 + 0.5 * vel), 0.002, 0.0002))
    return _stereo(out, cx.keypan(midi, f0, 84.0, 28.0) * 0.8 + cx.altpan(f0, nom))


# ----------------------------------------------------------------------------- bell and crystal

def _attack(f, sig, amp, w, tau: float, tick: float = 0.0):
    """Give every mode the attack ``1 - (1 - tick) exp(-t / tau) - tick exp(-t / 0.1 ms)``: negative
    copies of the set that die fast. ``tick`` is the part of the level that is there at once (the
    click of a digital envelope). The start phase is turned by the small angle that makes a mode
    with a real amplitude free of DC. Returns the new set and the number of copies."""
    tick = min(1.0, max(0.0, tick))
    s = -sig + 1j * TAU * f
    q = -1.0 / s + (1.0 - tick) / (s - 1.0 / tau) + tick / (s - 1.0e4)
    rot = np.conj(q) / np.maximum(np.abs(q), 1e-300)
    amp = amp * np.where(rot.real < 0.0, -rot, rot)
    fs, ss, aa, ww = [f], [sig], [amp], [w]
    if tick < 1.0:
        fs.append(f), ss.append(sig + 1.0 / tau), aa.append(amp * (tick - 1.0)), ww.append(w)
    if tick > 0.0:
        fs.append(f), ss.append(sig + 1.0e4), aa.append(amp * -tick), ww.append(w)
    return np.concatenate(fs), np.concatenate(ss), np.concatenate(aa), np.concatenate(ww, axis=1), len(fs)


# hum partials: harmonic number, cents sharp, dB, T60 relative to the fundamental
_BELL_HUM = np.array([[1.0, 0.0, 0.0, 1.0], [2.0, 1.5, -12.0, 0.72], [3.0, 3.5, -19.0, 0.50],
                      [4.0, 6.0, -21.5, 0.36], [5.0, 9.0, -23.0, 0.27], [6.0, 13.0, -24.0, 0.20],
                      [7.0, 17.0, -25.0, 0.16], [8.0, 22.0, -26.0, 0.13]])
# strike partials (free bar): ratio, dB, T60 in seconds at C5
_BELL_STRIKE = np.array([[2.756, -5.0, 0.80], [5.404, -4.0, 0.55], [8.933, -8.0, 0.36],
                         [13.34, -13.0, 0.24], [18.64, -19.0, 0.15]])


def _v_bell(cx: _Cx, f0, midi, vel, gate, t0, r, nom, nmax):
    m = cx.m
    tone = m["tone"]
    lo = math.log2(f0 / 523.0)
    d1 = 2.2 * (5.4 / 2.2) ** m["decay"] * 2.0 ** (-0.3 * max(lo, -1.05))
    k = _BELL_HUM[:, 0]
    fh_ = f0 * k * 2.0 ** (_BELL_HUM[:, 1] / 1200.0)
    lev = _BELL_HUM[:, 2] + (6.0 * (tone - 0.5) + 3.0 * math.log2(vel / 0.8)) * np.log2(k)
    ah = db2lin(lev) * _hf(fh_, cx.fa)
    sh = LN1000 / (d1 * _BELL_HUM[:, 3])
    # the first three partials are pairs a fraction of a hertz apart: slow beating, left and right
    g = 0.12 + 0.28 * m["motion"]
    beat = 0.9 * 2.0 ** (0.3 * lo) * k[:3] ** 0.6 * (m["detune"] / 0.5) * (0.85 + 0.3 * r[0:3])
    fa_ = fh_[:3] - beat * g * g / (1.0 + g * g)
    fb_ = fh_[:3] + beat / (1.0 + g * g)
    ph = np.exp(1j * (0.0 if nom else 1.3) * (2.0 * r[3:6] - 1.0))
    # each partial sits a little to one side and its quiet twin on the other; every note turns the
    # picture round, so single notes wander and a phrase stays in the middle
    sp = min(0.7, 0.5 * cx.spread(f0)) * cx.turn(nom)
    f = np.concatenate([fa_, fb_, fh_[3:]])
    sig = np.concatenate([sh[:3], sh[:3], sh[3:]])
    amp = np.concatenate([ah[:3] / (1.0 + 0.5 * g), ah[:3] * ph * (g / (1.0 + 0.5 * g)), ah[3:]])
    pans = np.concatenate([[-0.5 * sp, sp, -sp], [sp, -sp, sp], np.zeros(len(k) - 3)])
    att = m["attack"]
    q = 2.0 * att - 1.0
    rise = 0.0165 * (2.66 if att <= 0.5 else 3.6) ** q * (0.8 / vel) ** 0.4
    f, sig, amp, w, _ = _attack(f, sig, amp, _wpan(pans), rise / 2.197)
    # strike: free-bar partials, immediate, gone in a fraction of a second. ``attack`` is the beater
    # too: a hard one (0) strikes in 1 ms, a soft one (1) takes 35 ms and leaves the strike 9 dB lower
    fs = f0 * _BELL_STRIKE[:, 0]
    ts = _BELL_STRIKE[:, 2] * 2.0 ** (-0.3 * lo) * 2.0 ** (tone - 0.5)
    as_ = db2lin(_BELL_STRIKE[:, 1] + 16.0 * (tone - 0.5) + 10.0 * math.log2(vel / 0.8) - 9.0 * max(0.0, q))
    as_ = as_ * _hf(fs, cx.fa) * np.exp(1j * (0.0 if nom else 0.6) * (2.0 * r[6:11] - 1.0))
    f2, sig2, amp2, w2, _ = _attack(fs, LN1000 / ts, as_, _wpan(sp * np.array([0.6, -0.6, 0.4, -0.4, 0.0])),
                                    0.0012 * (2.66 if q < 0.0 else 14.0) ** q)
    f, sig, amp, w = (np.concatenate([f, f2]), np.concatenate([sig, sig2]), np.concatenate([amp, amp2]),
                      np.concatenate([w, w2], axis=1))
    rel = sig * (1.0 / 0.7 - 1.0)
    mag = np.abs(amp)
    end = gate + _ring_time(mag * np.exp(-sig * gate), sig + rel, 1e-4)
    n = int(min(nmax, end * SR))
    out = _gated(f, sig, amp, w, gate, rel, n)
    if not nom and m["air"] > 0.0:
        _add(out, _burst(n, cx.noise("chiff", r[11], 4096), 0.045 * m["air"] * vel, 0.009, 0.0008))
    return out


def _v_crystal(cx: _Cx, f0, midi, vel, gate, t0, r, nom, nmax):
    m = cx.m
    tone = m["tone"]
    lo = math.log2(f0 / 1047.0)
    # triangle: odd harmonics, alternating sign, 1 / k^p (p = 2 is the exact triangle)
    p = (3.1 - 2.6 * tone if tone <= 0.5 else 1.8 - 0.8 * (tone - 0.5)) + 0.45 * (0.8 - vel)
    kk = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    tri = np.array([1.0, -1.0, 1.0, -1.0, 1.0]) / kk ** p
    # two quiet copies (fundamental and third harmonic) a hertz either side: a slow shimmer
    d = 1.15 * 2.0 ** (0.2 * lo) * (m["detune"] / 0.5) * (0.9 + 0.2 * r[0]) / f0  # relative
    cl, cr = 1.0 + d, 1.0 - 0.72 * d
    side = 0.2 if d > 0.0 else 0.0
    phl = np.exp(1j * (0.0 if nom else 0.9) * (2.0 * r[1] - 1.0) * kk[:2])
    phr = np.exp(1j * (0.0 if nom else 0.9) * (2.0 * r[2] - 1.0) * kk[:2])
    # shimmer: an octave partial a shade sharp, a twelfth that beats slowly against the triangle's third
    f = np.concatenate([f0 * kk, f0 * cl * kk[:2], f0 * cr * kk[:2],
                        [2.0 * f0 * 2.0 ** (1.5 / 1200.0), 3.0 * f0 + 3.1 * 2.0 ** (0.3 * (lo - 1.0))]])
    amp = np.concatenate([tri, side * tri[:2] * phl, side * tri[:2] * phr,
                          [db2lin(-42.0 + 12.0 * (tone - 0.5)), db2lin(-30.0 + 8.0 * (tone - 0.5))]])
    amp = amp * _hf(f, cx.fa) * (1.0 + (f / 9000.0) ** 2) ** -0.3
    kq = np.concatenate([kk, kk[:2], kk[:2], [2.0, 3.0]])
    t_rel = 0.435 * 1.86 ** m["decay"] * kq ** -0.25
    t_rel[-2:] *= 1.6                                       # the shimmer partials linger
    sig = LN1000 / (8.0 * t_rel)
    rel = LN1000 / t_rel - sig
    sp = 0.7 * cx.spread(f0)
    pans = np.concatenate([np.zeros(5), [-sp, -sp, sp, sp], [0.3 * sp, -0.3 * sp]])
    # envelope of a digital synth: part of the level is there at once (the tick that makes every
    # note of the arpeggio speak), the rest follows with a time constant of 3.3 ms
    att = m["attack"]
    if att <= 0.5:
        tick, tau = 1.0 - 1.2 * att, 0.0004 * 8.25 ** (2.0 * att)
    else:
        tick, tau = 0.4 * max(0.0, 3.0 - 4.0 * att), 0.0033 * 8.0 ** (2.0 * att - 1.0)
    f, sig, amp, w, reps = _attack(f, sig, amp.astype(np.complex128), _wpan(pans), tau * (0.8 / vel) ** 0.25,
                                   tick * (vel / 0.8) ** 0.7)
    rel = np.tile(rel, reps)
    end = gate + _ring_time(np.abs(amp) * np.exp(-sig * gate), sig + rel, 1e-4)
    return _gated(f, sig, amp, w, gate, rel, int(min(nmax, end * SR)))


# ----------------------------------------------------------------------------- synth pluck

def _ladder(x, k: float):
    """Magnitude of a four-pole ladder low-pass with feedback ``k`` (0 .. 4) at f / fc = ``x``,
    unity at DC."""
    x2 = x * x                                              # (1 + jx)^4 = 1 - 6 x^2 + x^4 + j (4 x - 4 x^3)
    re = 1.0 + k + x2 * (x2 - 6.0)
    im = 4.0 * x * (1.0 - x2)
    return (1.0 + k) / np.sqrt(re * re + im * im)


def _v_pluck(cx: _Cx, f0, midi, vel, gate, t0, r, nom, nmax):
    m = cx.m
    tone = m["tone"]
    lo = math.log2(f0 / 440.0)
    # decay: the whole envelope, not only its tail. Body and filter sweep 0.71 .. 1 .. 2.2 times as
    # long, the tail at -31 .. -25 .. -19 dB with T60 0.46 .. 0.86 .. 1.6 s
    dec = m["decay"]
    ds = 2.0 ** ((1.0 if dec < 0.5 else 2.3) * (dec - 0.5))
    # filter: opens at once to fp, closes to fb with time constant tauf, a little resonance
    fb = f0 * 1.4 * 2.0 ** (tone - 0.5) * (vel / 0.8) ** 0.2
    fp = max(fb, min(13000.0, f0 * 12.0 * 2.0 ** (-0.35 * lo)) * (vel / 0.8) ** 0.9 * 2.0 ** (1.6 * (tone - 0.5)))
    tauf = 0.030 * 2.0 ** (-0.2 * lo) * ds
    # amplifier: attack, a fast fall to a tail 25 dB down, the tail rings out
    ta = (12.0 + 6.0 * min(1.0, max(0.0, (1.0 - vel) / 0.7))) * 0.001 / 0.61
    tau1 = 0.020 * 2.0 ** (-0.15 * lo) * ds
    tail = 0.055 * 4.0 ** (dec - 0.5)
    t2 = 0.86 * 2.0 ** (1.8 * (dec - 0.5))                  # T60 of the tail after note-off
    tg = max(gate, ta)
    tr = t2 * (80.0 + 20.0 * math.log10(tail)) / 60.0       # the tail takes this long to 80 dB below the peak
    n = int(min(nmax, min(tg + tr, ta + 1.6 * tr) * SR))    # ... released, or held
    blk = 32
    kt = -(-n // blk)
    t = blk * np.arange(kt + 1) / SR
    td = np.maximum(0.0, t - ta)
    aenv = (1.0 - tail) * np.exp(-td / tau1) + tail * np.exp(
        -LN1000 * (np.minimum(t, tg) - ta).clip(0.0) / (1.6 * t2) - LN1000 * np.maximum(0.0, t - tg) / t2)
    aenv = np.where(t < ta, (1.0 - np.exp(-3.0 * t / ta)) / (1.0 - math.exp(-3.0)), aenv)
    fc = fb + (fp - fb) * np.exp(-t / tauf)
    kmax = int(max(1.0, min(18000.0 / f0, 4.0 * fp / f0 + 2.0)))
    k = np.arange(1, kmax + 1, dtype=np.float64)
    # saw and 42 % pulse 2.2 cents apart (``detune`` 0 .. 8 cents; less above A4, so that the beat does
    # not race): at the default the two fundamentals stay together for the whole tail (their first
    # null comes after 0.9 s at A4), only the upper harmonics drift. The cycle starts anywhere and the
    # two oscillators within 40 degrees of each other: no two notes have quite the same colour
    d = m["detune"]
    cents = (1.0 + 7.0 * d) * d * min(1.0, 2.0 ** (-0.3 * lo))
    c1, c2 = 2.0 ** (-0.58 * cents / 1200.0), 2.0 ** (0.42 * cents / 1200.0)
    ph1 = 0.0 if nom else TAU * r[0]
    ph2 = ph1 - 0.5 * math.pi + (0.0 if nom else 0.7 * (2.0 * r[1] - 1.0))
    saw = 0.72 * (2.0 / math.pi) / k                        # the saw leads: second harmonic 7 .. 8 dB down
    pul = 0.36 * (4.0 / math.pi) / k * np.sin(math.pi * k * 0.42)
    f = np.concatenate([k * f0 * c1, k * f0 * c2])
    amp = np.concatenate([saw * np.exp(1j * k * ph1), 1j * pul * np.exp(1j * k * ph2)]) * _hf(f, cx.fa)
    k1 = min(kt + 1, int(10.0 * tauf * SR / blk) + 2)       # after ten time constants the filter rests at fb
    env = np.empty((2 * kmax, kt + 1))
    env[:, :k1] = _ladder(f[:, None] / fc[None, :k1], 2.0)
    env[:, k1:] = _ladder(f / fb, 2.0)[:, None]
    env *= aenv[None, :]
    # each oscillator once, then a little apart in the stereo image (the other way round on every note)
    zero = np.zeros(kmax)
    osc1 = _ring_env(f[:kmax], zero, amp[:kmax], env[:kmax], blk, n)
    osc2 = _ring_env(f[kmax:], zero, amp[kmax:], env[kmax:], blk, n)
    w = _wpan(np.array([-0.3, 0.3]) * (cx.spread(f0) * cx.turn(nom)))
    out = np.stack([w[0, 0] * osc1 + w[0, 1] * osc2, w[1, 0] * osc1 + w[1, 1] * osc2])
    # a slow attack leaves low notes a little DC: take it out with a pulse shaped like the envelope
    g = np.interp(np.arange(n), blk * np.arange(kt + 1), aenv)
    out -= (out.sum(axis=1) / g.sum())[:, None] * g
    # free-running oscillators: the peak depends on where the cycle meets the envelope; even it out
    return out / max(float(np.max(np.abs(out))), 1e-9)


_VOICES = {"vibes": _v_vibes, "marimba": _v_marimba, "kalimba": _v_kalimba, "musicbox": _v_musicbox,
           "bell": _v_bell, "crystal": _v_crystal, "pluck": _v_pluck}
# played notes peak a little below the neutral render that sets their level (their partials do not
# start in phase) or, with a tick on top, above it: measured mean difference, dB
_TRIM = {"bell": 0.4, "crystal": 0.15, "musicbox": -0.3}
# dB per octave by which the peak falls above C5 (1.5 unless listed): the loudness rule of the contract
_SLOPE = {"marimba": 0.0}
# amplitude ~ vel^1.5 unless listed. The bell's strike grows so much with velocity that the patch
# needs less: its loudness then follows the same law as the others (-18 dB at 0.2, -9 dB at 0.4)
_VELEXP = {"bell": 1.15}
_NEUTRAL = np.full(16, 0.5)


# ----------------------------------------------------------------------------- phrase

def _target(midi: float, patch: str = "") -> float:
    """Peak of a velocity-0.8 note: -12 dBFS, 1.5 dB less per octave above C5 (``_SLOPE``: the top
    bars of the marimba are so short that they keep their peak and still sound softer)."""
    return db2lin(-12.0 - _SLOPE.get(patch, 1.5) * max(0.0, (midi - 72.0) / 12.0))


def _parse(notes, dur: float) -> list:
    out = []
    try:
        seq = list(notes)[:_MAX_NOTES]
    except TypeError:
        return out
    for it in seq:
        try:
            t, d, mi = float(it[0]), float(it[1]), float(it[2])
            v = float(it[3]) if len(it) > 3 else 0.8
        except (TypeError, ValueError, IndexError, KeyError, OverflowError):
            continue
        if not (math.isfinite(t) and math.isfinite(d) and math.isfinite(mi) and math.isfinite(v)):
            continue
        if v <= 0.0 or t >= dur:
            continue
        out.append((max(0.0, t), min(30.0, max(0.005, d)), min(127.0, max(12.0, mi)), min(1.0, max(0.02, v))))
    out.sort(key=lambda e: e[0])
    return out


_WOW = ((0.7, 0.43), (0.3, 1.13))                           # share of the depth, Hz


def _wow(x: np.ndarray, cents: float, phase, dur: float) -> np.ndarray:
    """Tape wow: play ``x`` (2, n) at a slowly wandering speed, never more than ``cents`` off.

    Sample ``k`` of the result is the input at ``k + dev(k)``, ``dev`` two slow sines that start at
    zero. Each takes a whole number of cycles per phrase where the phrase is long enough for one:
    phrases of equal length that follow each other, and the tails that ring from one into the
    next, then drift together like one tape. The read is band-limited (twice oversampled in the
    frequency domain, then cubic); the result is a little longer than the input."""
    lfo = []
    top = 0.0
    for (share, rate), ph in zip(_WOW, phase):
        cyc = round(rate * dur)
        if cyc >= 1:
            rate = cyc / dur
        a = cents * share * (math.log(2.0) / 1200.0) * SR / (TAU * rate)    # samples
        lfo.append((a, TAU * rate / SR, ph))
        top += 2.0 * a
    pad = int(top) + 8
    n = x.shape[1] + pad
    k = np.arange(n, dtype=np.float64)
    pos = k.copy()
    for a, w, ph in lfo:
        pos += a * (np.sin(w * k + ph) - math.sin(ph))
    nf = 2 * fast_len((n + pad + 64) // 2 + 1)
    up = np.zeros((2, nf + 1), dtype=np.complex128)
    up[:, :nf // 2 + 1] = np.fft.rfft(x, nf, axis=1)
    up[:, nf // 2] *= 0.5
    return read_cubic(np.fft.irfft(up, 2 * nf, axis=1), 2.0 * pos) * 2.0


def phrase(patch: str = "bell", notes: list = (), dur: float = 2.0, tune: float = 0.0, seed: int = 0,
           macro: dict | None = None) -> np.ndarray:
    """Render ``notes`` = ``[[t, dur, midi, vel], ...]`` (seconds, seconds, MIDI, 0..1) -> float32
    (2, n): ``round(dur * SR)`` samples plus the ring of the last notes. ``tune`` in cents.

    Unknown patches play ``bell``; numbers are clamped; notes that start at or after ``dur`` belong
    to the next phrase and are dropped.
    """
    name = patch if isinstance(patch, str) and patch in _VOICES else _DEFAULT
    dur = _num(dur, 0.02, 120.0, 2.0)
    tune = _num(tune, -2400.0, 2400.0, 0.0)
    try:
        seed = int(seed)
    except (TypeError, ValueError, OverflowError):
        seed = 0
    n_dur = int(round(dur * SR))
    evs = _parse(notes, dur)
    if not evs:
        return np.zeros((2, n_dur), dtype=np.float32)
    cx = _Cx(name, macro, tune, seed)
    voice = _VOICES[name]
    rnd = rng_for("mallets", name, seed).random((len(evs), 16))
    trim = 10.0 ** (_TRIM.get(name, 0.0) / 20.0)
    vexp = _VELEXP.get(name, 1.5)
    parts = []
    total = n_dur
    for i, (t, d, mi, v) in enumerate(evs):
        f0 = min(13000.0, max(27.5, midi_to_hz(mi) * 2.0 ** (tune / 1200.0)))
        key = round(mi, 2)
        cal = cx.cal.get(key)
        if cal is None:
            ref = voice(cx, f0, mi, _CAL_VEL, _NOM_S, 0.0, _NEUTRAL, True, int(_NOM_S * SR))
            pk = float(np.max(np.abs(ref))) if ref.size else 0.0
            cal = (_target(mi, name) * trim / pk if pk > 1e-9 else 0.0, pk)
            cx.cal[key] = cal
        y = voice(cx, f0, mi, v, d, t, rnd[i], False, int(_MAX_NOTE_S * SR))
        if cx.bits > 0.0 and cal[1] > 0.0 and y.shape[1] > 64:  # the old sampler stores the note in few bits;
            q = cal[1] / 2.0 ** (cx.bits - 1.0)             # its filter keeps the grit inside its band
            end = y.shape[1]                                # what has sunk below half a step is gone
            while end > 4096 and float(np.max(np.abs(y[:, end - 4096:end]))) < 0.5 * q:
                end -= 4096
            y = y[:, :end]
            err = np.round(y / q) * q - y
            err = np.stack([np.convolve(err[0], cx.smooth, "same"), np.convolve(err[1], cx.smooth, "same")])
            err[:, :16] *= np.arange(16) / 16.0             # a note still starts at zero
            y += err
        nf = min(y.shape[1], 256)                           # the ring ends below -80 dB: close it
        y[:, y.shape[1] - nf:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(nf) + 1.0) / nf)
        y *= cal[0] * (v / _CAL_VEL) ** vexp * 10.0 ** (0.7 * (rnd[i, 15] - 0.5) / 20.0)
        a = int(round(t * SR))
        parts.append((a, y))
        total = max(total, a + y.shape[1])
    out = np.zeros((2, total))
    for a, y in parts:
        out[:, a:a + y.shape[1]] += y
    if cx.wow > 0.0:                                        # the old tape: one slow drift for everything on it
        out = _wow(out, cx.wow, cx.wow_ph, dur)
    out = trim_tail(out, -72.0, 0.02)
    if out.shape[1] < n_dur:
        out = pad_to(out, n_dur)
    pk = float(np.max(np.abs(out)))
    if pk > 1.1:                                            # a cluster no player has hands for: turn it down
        out *= 1.1 / pk
    return np.ascontiguousarray(soft_limit(out, 0.98), dtype=np.float32)


# ----------------------------------------------------------------------------- sound sheet, self-test

_BEAT = 60.0 / 165.0
# (root midi, [(start in 16ths, length in 16ths, semitones above the root, velocity), ...]) : two bars
_FIGURES = {
    "vibes": (62, [(0, 6, 0, 0.7), (0, 6, 3, 0.6), (0, 6, 7, 0.6), (0, 6, 10, 0.65), (0, 6, 14, 0.7), (8, 2, 17, 0.8),
                   (11, 2, 15, 0.6), (14, 4, 12, 0.7), (18, 6, -2, 0.7), (18, 6, 2, 0.6), (18, 6, 5, 0.6),
                   (18, 6, 9, 0.65), (26, 2, 12, 0.75), (29, 3, 14, 0.6)]),
    "bell": (74, [(0, 8, 0, 0.8), (6, 8, 7, 0.6), (12, 8, 3, 0.7), (16, 10, 10, 0.85), (22, 10, 5, 0.6),
                  (28, 4, 12, 0.5)]),
    "crystal": (100, [(2 * i, 3, s, v) for i, (s, v) in enumerate(
        [(0, 0.9), (7, 0.6), (12, 0.75), (3, 0.55), (10, 0.8), (15, 0.6), (7, 0.7), (12, 0.5),
         (-2, 0.9), (5, 0.6), (10, 0.75), (2, 0.55), (8, 0.8), (14, 0.6), (5, 0.7), (10, 0.5)])]),
    "kalimba": (67, [(0, 2, 0, 0.8), (2, 2, 7, 0.6), (3, 2, 4, 0.7), (6, 2, 9, 0.85), (8, 2, 12, 0.6), (10, 2, 7, 0.7),
                     (11, 2, 4, 0.5), (14, 2, 2, 0.8), (16, 2, 0, 0.8), (18, 2, 9, 0.6), (19, 2, 7, 0.7),
                     (22, 2, 12, 0.9), (24, 2, 16, 0.6), (26, 2, 14, 0.7), (27, 2, 12, 0.5), (30, 2, 7, 0.8)]),
    "marimba": (57, [(i, 1, s, v) for i, s, v in
                     [(0, 0, 0.9), (2, 7, 0.5), (3, 12, 0.7), (5, 7, 0.5), (6, 15, 0.8), (8, 0, 0.8), (10, 7, 0.5),
                      (11, 14, 0.7), (13, 12, 0.5), (14, 7, 0.6), (16, -2, 0.9), (18, 5, 0.5), (19, 10, 0.7),
                      (21, 5, 0.5), (22, 14, 0.8), (24, -2, 0.8), (26, 5, 0.5), (27, 12, 0.7), (29, 10, 0.5),
                      (30, 5, 0.6)]]),
    "musicbox": (84, [(2 * i, 2, s, v) for i, (s, v) in enumerate(
        [(0, 0.8), (4, 0.6), (7, 0.7), (12, 0.8), (7, 0.6), (4, 0.6), (9, 0.75), (5, 0.6),
         (2, 0.8), (5, 0.6), (9, 0.7), (14, 0.8), (11, 0.6), (7, 0.6), (4, 0.7), (0, 0.8)])]),
    "pluck": (69, [(0, 1, 0, 0.9), (3, 1, 0, 0.6), (4, 1, 7, 0.8), (6, 1, 3, 0.7), (8, 1, 10, 0.9), (11, 1, 7, 0.6),
                   (12, 1, 5, 0.8), (14, 1, 3, 0.6), (16, 1, -2, 0.9), (19, 1, -2, 0.6), (20, 1, 5, 0.8),
                   (22, 1, 2, 0.7), (24, 1, 8, 0.9), (27, 1, 5, 0.6), (28, 1, 3, 0.8), (30, 1, 2, 0.6)]),
}


def _figure(patch: str, bars: int = 2) -> tuple[list, float]:
    root, fig = _FIGURES[patch]
    s16 = _BEAT / 4.0
    return [[a * s16, ln * s16 * 0.9, root + st, v] for a, ln, st, v in fig if a < 16 * bars], 4.0 * _BEAT * bars


def _write_wav(path: str, x: np.ndarray) -> None:
    import wave

    pcm = (np.clip(x.T, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(path, "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes(pcm.tobytes())


def _sheet(outdir: str) -> list[str]:
    """Write the sound sheet: per patch a walk over the range, a velocity ladder, eight repeats of
    one note, a two-bar phrase and one file per macro (0, 0.5, 1). Returns the index lines."""
    import os

    os.makedirs(outdir, exist_ok=True)
    index = []

    def put(name: str, x: np.ndarray, text: str) -> None:
        _write_wav(os.path.join(outdir, name), x)
        pk = float(np.max(np.abs(x)))
        index.append(f"{name}: {text} ({x.shape[1] / SR:.1f} s, peak {20.0 * math.log10(max(pk, 1e-9)):.1f} dBFS)")

    for patch in PATCHES:
        lo, hi = INFO[patch]["range"]
        mid = (lo + hi) // 2
        gap = {"vibes": 1.2, "bell": 1.5, "musicbox": 0.9}.get(patch, 0.6)
        walk = list(range(lo, hi + 1, 5))
        put(f"{patch}_1_range.wav",
            phrase(patch, [[i * gap, 0.6 * gap, n, 0.8] for i, n in enumerate(walk)], len(walk) * gap, seed=1),
            f"midi {walk[0]} .. {walk[-1]} in steps of 5, vel 0.8, one note every {gap} s")
        vels = [0.15, 0.3, 0.45, 0.6, 0.8, 1.0]
        put(f"{patch}_2_velocity.wav",
            phrase(patch, [[i * gap, 0.6 * gap, mid, v] for i, v in enumerate(vels)], len(vels) * gap, seed=2),
            f"midi {mid} at vel {vels}, one note every {gap} s")
        put(f"{patch}_3_repeat.wav", phrase(patch, [[i * 0.4, 0.2, mid, 0.8] for i in range(8)], 3.2, seed=3),
            f"midi {mid} eight times at vel 0.8, every 0.4 s (variation between hits)")
        notes, dur = _figure(patch)
        put(f"{patch}_4_phrase.wav", phrase(patch, notes, dur, seed=4), "two bars at 165 BPM, default macros")
        short, sdur = _figure(patch, 1)
        for name in INFO[patch]["macros"]:
            parts = [pad_to(phrase(patch, short, sdur, seed=5, macro={name: v}), int(round(2.0 * sdur * SR)))
                     for v in (0.0, 0.5, 1.0)]
            put(f"{patch}_5_macro_{name}.wav", np.concatenate(parts, axis=1),
                f"one bar with {name} = 0, 0.5, 1 (a new setting every {2.0 * sdur:.2f} s)")
    with open(os.path.join(outdir, "index.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(index) + "\n")
    return index


def _selftest() -> list[str]:
    """Call ``phrase`` with every patch, wrong names, empty and hostile arguments; check shape, dtype,
    finiteness, peak, DC, determinism, the level calibration and the CPU budget. Raises on failure."""
    import time

    out = []

    def check(ok: bool, what: str) -> None:
        if not ok:
            raise AssertionError(what)

    def sane(y: np.ndarray, n_min: int, what: str) -> None:
        check(isinstance(y, np.ndarray) and y.dtype == np.float32 and y.ndim == 2 and y.shape[0] == 2,
              what + ": shape / dtype")
        check(y.shape[1] >= n_min and y.flags.c_contiguous, what + ": length")
        check(bool(np.isfinite(y).all()), what + ": finite")
        check(float(np.max(np.abs(y), initial=0.0)) <= 1.0, what + ": peak")
        check(abs(float(y.mean())) < 1e-3 if y.size else True, what + ": DC")
        check(y.shape[1] == 0 or (float(np.max(np.abs(y[:, 0]))) < 1e-6 and float(np.max(np.abs(y[:, -1]))) < 1e-6),
              what + ": edges")

    for patch in PATCHES + ("no_such_patch", "", None, 3.5, ["bell"], {"patch": "vibes"}, np.zeros(2)):
        known = isinstance(patch, str) and patch in PATCHES
        key = patch if known else _DEFAULT
        notes, dur = _figure(key)
        y = phrase(patch, notes, dur, 0.0, 7)
        sane(y, int(round(dur * SR)), f"{patch}")
        check(np.array_equal(y, phrase(patch, notes, dur, 0.0, 7)), f"{patch}: not deterministic")
        check(not np.array_equal(y, phrase(key, notes, dur, 0.0, 8)), f"{patch}: seed has no effect")
        if not known:
            check(np.array_equal(y, phrase(_DEFAULT, notes, dur, 0.0, 7)), f"{patch!r}: fallback is not {_DEFAULT}")
            continue
        check(np.array_equal(*phrase(patch, notes, dur, 0.0, 7, {"width": 0.0})), f"{patch}: width 0 is not mono")
        # stereo discipline: a note below 150 Hz is the same on both channels however wide the patch is set,
        # and a wide phrase stays mono-compatible and balanced
        check(np.array_equal(*phrase(patch, [[0.0, 0.3, 45, 0.9]], 0.6, 0.0, 3, {"width": 1.0})),
              f"{patch}: a 110 Hz note is not mono at width 1")
        wide = phrase(patch, notes, dur, 0.0, 7, {"width": 1.0}).astype(np.float64)
        check(not np.array_equal(wide[0], wide[1]), f"{patch}: width 1 is mono")
        el, er = float(np.sum(wide[0] ** 2)), float(np.sum(wide[1] ** 2))
        check(abs(10.0 * math.log10(el / er)) < 3.0, f"{patch}: width 1 leans {10.0 * math.log10(el / er):+.1f} dB")
        check(float(np.sum(wide[0] * wide[1])) > 0.5 * math.sqrt(el * er), f"{patch}: width 1 is not mono-compatible")
        for macro in ({k: 0.0 for k in INFO[patch]["macros"]}, {k: 1.0 for k in INFO[patch]["macros"]},
                      {"tone": float("nan"), "bogus": 3, "decay": -7.0, "air": "x"}):
            sane(phrase(patch, notes, dur, 0.0, 7, macro), int(round(dur * SR)),
                 f"{patch} macros {sorted(macro.items())[:1]}")
        # hostile arguments
        for args in (([], 1.0, 0.0, 0), (None, 0.5, 0.0, 0), ([[5.0, 0.2, 80, 1.0]], 1.0, 0.0, 1),
                     ("junk", 1.0, 0.0, 1), ([[0, 0.1, 60, 0.8]], -1.0, float("inf"), "x"),
                     ([[0, 0.1, 60, 0.8]], float("nan"), 1e9, None),
                     ([[0, 0.1, 60, 0.8]], [1.0], "x", float("inf")),
                     ([[0, 1e9, 500, 9.0], [0.1, -1, -50, 0.5], [0.2, 0.1, float("nan"), 0.5], "junk", [1],
                       [0.3, 0.1, 100], [0.3, 0.1, 64, 0.0], [0.31, 0.1, 64, -1.0], {"t": 0.0}, None,
                       [0.4, 0.1, 10 ** 400, 0.8], [[0.5], 0.1, 64, 0.8]], 1.0, -9999.0, 2 ** 40),
                     ([[0.0, 0.3, 0, 1.0], [0.0, 0.3, 127, 1.0]], 0.4, 0.0, -3),
                     ([[i * 0.004, 0.05, 40 + i % 50, 1.0] for i in range(200)], 1.0, 0.0, 1)):
            y = phrase(patch, *args)
            sane(y, 960, f"{patch} args {str(args)[:40]}")
            if args[0] in ([], None, "junk") or args[0] == [[5.0, 0.2, 80, 1.0]]:
                check(not y.any(), f"{patch}: silence expected")
        # calibration: one note at vel 0.8, eight seeds
        row = []
        for midi, tol in ((60, 1.5), (84, 2.0), (96, 2.2)):
            pk = [20.0 * math.log10(float(np.max(np.abs(phrase(patch, [[0.0, 0.3, midi, 0.8]], 0.5, 0.0, sd)))))
                  for sd in range(8)]
            want = 20.0 * math.log10(_target(midi, patch))
            mean = sum(pk) / len(pk)
            check(abs(mean - want) < 1.0 and all(abs(v - want) < tol for v in pk),
                  f"{patch}: level at midi {midi}: {mean:.2f} dBFS")
            row.append(f"midi {midi} {mean:6.2f} ({min(pk):6.2f} .. {max(pk):6.2f})")
        # velocity: louder
        pv = [float(np.max(np.abs(phrase(patch, [[0.0, 0.3, 72, v]], 0.5, 0.0, 1))))
              for v in (0.2, 0.5, 0.8, 1.0)]
        check(all(a < b for a, b in zip(pv, pv[1:])), f"{patch}: velocity does not raise the level")
        # CPU: a 32-note arpeggio over four bars
        lo, hi = INFO[patch]["range"]
        arp = [[i * _BEAT / 2.0, 0.14, (lo + hi) // 2 - 6 + (0, 7, 12, 4, 9, 16, 7, 12)[i % 8], 0.5 + 0.1 * (i * 7 % 5)]
               for i in range(32)]
        best = 9.0
        for rep in range(12):                               # the best run counts (wall or CPU time):
            t0, c0 = time.perf_counter(), time.process_time()   # other jobs may be running on the machine
            phrase(patch, arp, 16.0 * _BEAT, 0.0, rep % 3)
            best = min(best, time.perf_counter() - t0, time.process_time() - c0)
            if rep >= 2 and best < 0.12:
                break
        check(best < 0.35, f"{patch}: 32-note phrase took {best * 1000.0:.0f} ms")
        out.append(f"{patch:9s} ok   peak dBFS at vel 0.8: " + ", ".join(row)
                   + f"   32-note phrase {best * 1000.0:5.1f} ms")
    # tape wow (age > 0.5): the pitch of a steady tone wanders, by no more than asked for, and the
    # drift repeats with the phrase length (here 2 s), so that phrases in a row drift together
    nd = 2 * SR
    k = np.arange(3 * nd)
    tone = np.sin(TAU * 1000.0 * k / SR) * np.minimum(1.0, k / 480.0)
    wv = _wow(np.stack([tone, tone]), 12.0, (0.3, 1.1), 2.0)
    check(wv.shape == (2, wv.shape[1]) and wv.shape[1] >= 3 * nd and abs(float(wv[0, 0])) < 1e-9, "wow: shape / start")
    check(float(np.max(np.abs(wv[:, nd:2 * nd - 480] - wv[:, 2 * nd:3 * nd - 480]))) < 2e-3,
          "wow does not repeat with the phrase")
    z = (wv[0, :3 * nd - 480] * np.exp(-1j * TAU * 1000.0 * k[:3 * nd - 480] / SR))
    z = z[:len(z) // 4800 * 4800].reshape(-1, 4800).mean(axis=1)
    off = np.abs(np.diff(np.unwrap(np.angle(z)))) / (TAU * 0.1) / 1000.0 * 1200.0 / math.log(2.0)
    check(4.0 < float(off[1:].max()) <= 12.3, f"wow depth {float(off[1:].max()):.1f} cents, 12 asked for")
    out.append(f"wow       ok   a 1 kHz tone drifts by up to {float(off[1:].max()):.1f} cents (12 allowed), "
               "the same in every phrase")
    out.append("self-test passed")
    return out


def _main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[1] == "--selftest":
        print("\n".join(_selftest()))
        return 0
    if len(argv) != 2 or argv[1].startswith("-"):
        print("usage: python3 -m junglekit.audio.mallets OUTDIR | --selftest")
        return 2
    print("\n".join(_sheet(argv[1])))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv))
