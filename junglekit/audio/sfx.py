# SPDX-License-Identifier: AGPL-3.0-or-later
"""Structure markers and space decorations: risers, sweeps, impacts, weather, wildlife.

    shot(kind="riser", dur=2.0, seed=0, macro=None, tune=0.0) -> float32 (2, n)

Every shot is synthesised from scratch (NumPy only), is deterministic in its arguments, has its
sample peak at -6 dBFS, is mono below 150 Hz (the side signal is high-passed in zero phase between
150 and 300 Hz) and never raises: unknown kinds fall back to "riser", non-finite or out-of-range
numbers are clamped, unknown macro keys are ignored. Risers, tone risers, reverse cymbals and impacts
are the exception to the peak: a set plays them in takes (seeds), and the takes of each of these kinds
are matched in loudness instead (``LEVEL_LUFS``), which leaves their peaks within about 3 dB of -6 dBFS.

``tune`` is the key of the track in CENTS above C (the convention of every builder in the kit):
0 = C, 200 = D, 900 = A; only the pitch class counts, so 1200 is C again. Each shot puts its pitched
part on the tonic or, where the tonic does not fit the register the sound needs, on its fifth;
``INFO[kind]["tune"]`` says where. The pitch names below are for tune = 0. ``macro`` keys are the
shared ones (0..1): ``tone`` dark..bright, ``motion`` static..animated, ``air`` noise share,
``drive``, ``detune``, ``width`` (0 mono, 0.5 = side 2.5 dB under mid, 1 = independent channels),
``age`` (0 = pristine, the default; up to 1 = 12-bit sampler at 15 kHz with wow). ``INFO[kind]``
lists the keys each shot reacts to.

Timed shots (the climax is on sample round(dur * SR), 25 ms of fade follows, n = that + 1201)
----------------------------------------------------------------------------------------------
The loudest sample of the last 20 ms is moved onto the climax sample, everything else is held at
least 0.1 dB under it, so argmax |x| == round(dur * SR) exactly. Place the shot `dur` before the bar
line. `dur` is honoured from 0.05 to 32 s (whoosh: 8 s); the other shots clamp it to the range in
``INFO[kind]["dur"]``.

riser       White noise through a 2-pole band-pass whose centre runs 2 -> 12 kHz (2.6 octaves,
            along u^2.6: most of it in the last 40 %; Q 0.9 -> 1.4). The fader is then solved so
            that the band above 11 kHz follows a fixed build-up curve: 33 dB
            in all, 14 dB of it in the last min(0.9 s, 0.3 dur) and 19 dB before (9 dB/s for a
            2.9 s riser, 7 dB/s for 3.6 s), soft knee; the whole signal gains 17 dB. Build-ups
            longer than 3.6 s start 8 dB lower per doubling (at 164 BPM the fader travels 22 dB over
            4 bars and 30 dB over 8), so a long one creeps in. Under the noise a faint low tone climbs
            onto the tonic (A3..G#4: C4 = 262 Hz) from the dominant a fourth below, or through a
            whole octave when dur >= 4.5 s, linear in Hz, gaining 8 dB and ending 16 dB under the
            noise; it is one voice in the centre with two quieter ones 4 cents either side, so
            its mono sum never cancels. `tone` 0 .. 1 goes from a dull hiss without that tone (top of the band
            7.5 kHz) to a bright riser with a clear one (15.5 kHz, tone 9 dB up); `air` 1 also
            removes the tone, 0 makes it 12 dB louder. `motion` adds a tremolo that accelerates
            from 4 to 26 strokes/s, up to 9 dB deep, its last crest on the climax, the two
            channels out of step until then.
tone_riser  A modest pitched rise: a near-sine from the tonic (A4..G#5:
            C5 = 523 Hz) up 5 .. 9 semitones (`motion`; 7 = the fifth at 0.5), linear in Hz, with
            +-3 cents of drift, a late 5.2 Hz vibrato, two quiet unison voices +-4 cents
            (`detune`) at the sides, a trace of breath noise riding on the pitch (`air`) and a
            10 dB crescendo (deeper by 8 dB per doubling of dur beyond 3.6 s). `tone` adds
            harmonics 2-5. All partials crest on the climax sample.
sweep       A resonant band-pass (Q 4.5, 6 dB/oct above and 18 dB/oct below the ridge) swept
            exponentially in frequency over 5.3 octaves, 0.4 -> 16 kHz (`motion`: 3 .. 6.5 octaves,
            `tone`: top 9 .. 19 kHz) across a harmonic-rich drone: the tonic (A2..G#3: C3) with
            fifth and octave, 200 harmonics each at 1/sqrt(k), slightly smeared (`detune`), so the
            ridge lights the harmonics up one after the other; `air` mixes in pink noise, `drive`
            overdrives the filter. A second, weaker ridge runs an octave above. 8 dB crescendo.
revcym      A crash cymbal played backwards. The crash is built privately from its modes: about
            1300 sinusoids from 120 Hz to 20.5 kHz (0.065 modes/Hz, the density of a 16-18" bronze
            plate), Rayleigh amplitudes under a spectrum that peaks at 4-8 kHz, in 13 decay bands,
            each with a 1-9 ms bloom, a two-stage decay (the splash, 40 % of the amplitude at the
            bottom and 58 % at the top, goes five times faster than the ring) and a slow random
            shimmer (`motion`), every mode with its own pan and inter-channel phase (`width`).
            Ring times: 3.9 s at 1 kHz, 3.15 s at 8-10 kHz, 1.9 s at 16 kHz; measured by the
            level lost in the first 2 s, the 8 kHz octave has a T60 of 2.8 s and
            the top above 14 kHz 2.1 s, so the reversed sound brightens as it swells. The size of
            the cymbal follows the gap so that the swell is what an arrangement wants: 28 dB over
            one bar at 164 BPM, 7 dB more per doubling (35 dB over two bars, 14 dB over one beat;
            decay times x0.7 .. x1.7 .. x3.2). The stick tick of the forward crash is the climax
            sample.
whoosh      A short pass (0.3-1 s): noise through a band-pass (Q 1.6 -> 2.8) that rises 4 octaves
            (`motion`: 3 .. 5) to 5 kHz (`tone`: 2.5 .. 9 kHz) with a second band 2.6x above it,
            a 38 dB swell, moving from one side to just past the centre (side by seed).

Shots that start at t = 0 (natural tails, trimmed 72 dB under the peak)
------------------------------------------------------------------------
downer      The riser mirrored in time: starts at full level on the bar line, the band falls from
            12 kHz, the tone falls from the tonic (A3..G#4) by 7 .. 17 semitones (`motion`; an
            octave at 0.5), the tremolo slows from 26 to 4 strokes/s, dissolving over the last
            30 % of dur.
impact      Four layers through one saturator (`drive`). Sub thud: a sine landing on the tonic if
            that lies in E1..A#1 (41-58 Hz), else on its fifth (G1 = 49 Hz in C), with a 2.7x
            pitch punch over 16 ms and a T60 of 0.4 s + dur / 2. Boom: a slack 70 Hz membrane
            (7 Bessel modes) and a 60-420 Hz noise thump. Transient: a 1.8-9 kHz noise crack
            (T60 90 ms, top by `tone`), a 1.2 kHz slap and a 0.4 ms click. Tail: diffuse noise in
            7 octave bands whose T60 falls from 1.7 dur at 90 Hz to 0.3 dur at 5.8 kHz, the only
            wide part (`width`). The shot is about 1.5 dur long.
subdrop     A sine that falls 21.5 semitones (`motion`: 12 .. 31) along (1 - u)^1.25 in pitch and
            lands at `dur` on the tonic if that lies in C1..F#1 (32.7-46.2 Hz), else on its fifth
            (113 -> 32.7 Hz in C); 40 ms soft start, 2 dB down after a quarter of dur, 6 dB
            half-way, 18 dB at dur, 160 ms release; a little tanh (`drive`: third harmonic near
            -32 dB at 0.5). L == R, starts and ends at zero.
thunder     A score played by N waves. The score: two to four claps in quick succession (the
            stretches of the lightning channel nearest to the listener; rise 2-70 ms, gone in
            0.5-3 s), then one peal per 0.4-1.1 s for the rest of `dur` (farther stretches,
            2-9 dB softer and fading by another 9 dB), over a roll that falls from 12 to 28 dB
            under the claps. Every part is a stream of arrivals (1100-2600 per second) from its
            own direction, bunched by a random gain cascade on five time scales from 0.8 s to
            17 ms (the channel is crooked on every scale: bursts within bursts). Each arrival is
            an N wave (Few 1969), 3-14 ms long and longer with distance, in four lengths so that
            no spectral zero is shared. `tone` is closeness: 0 = 8 km (swells in over 0.5 s, the
            first clap after 0.25-0.6 s, peak near 63 Hz, little above 400 Hz), 0.5 = 2.3 km
            (clap within 0.15 s, peak 63-100 Hz), 1 = 240 m (the crack of the nearest shock in
            the first 10 ms, energy to 10 kHz). Air absorption is a low-pass that closes with the
            distance of what is arriving (2 kHz at 1 km, falling as r^-0.85 and through the
            roll); terrain scattering is a diffuse rumble tail with a T60 of 1.3-4 s; the claps
            run 7-11 dB into a tanh, as on any recording of thunder. The roll is 20-30 dB down
            at `dur` and ends 0.7 s later; the shot is 1.5-2.7 s longer than `dur`.
chimes      Bar chimes: 25 aluminium rods, 20 -> 10 cm (f1 = 43 / L^2: 1.08 .. 4.3 kHz, moved with
            the key by up to a tritone), free-free bar partials 1 : 2.756 : 5.404 : 8.933 : 13.345,
            each partial a beating pair 0.05-0.3 % apart that is spread across the image. T60 of
            the longest rod is 1.1 dur + 0.4 s, shorter rods and higher partials die sooner.
            `motion` 0.5 .. 1 is a finger drawn along the row (slow .. quick, up or down by seed),
            0 is wind knocking bars in no order; neighbours then collide again, ever softer.
            `tone` is the hardness of the contact. Bars are panned by their place in the row.
sonar       The submarine ping: a sine on the tonic (G#5..G6: C6 = 1046.5 Hz), rising in 2.5 ms
            and decaying with T60 = dur / 2 (0.25 .. 1.6 s), two short inharmonic shell partials
            in the first 40 ms, four returns at 0.19 / 0.33 / 0.52 / 0.74 dur, 10 / 15 / 20 / 26 dB
            down, softer-edged, Doppler-shifted by up to 0.35 % and off-centre, over narrow-band
            reverberation (`motion`). Every tone is one voice in the centre plus, 9 dB under it,
            one 3 cents sharp on the left and one 3 cents flat on the right (`detune`: 1 .. 5):
            the channels differ, the mono sum only breathes by 3 dB.
birds       One small songbird, 2.5-7.4 kHz (register: `tone` +-4 semitones, and the key within a
            tritone). The seed draws its song type from a vocabulary of syllables (down-slur,
            accelerating up-slur, chevron, held whistle with a hook, warble with 22-38 Hz
            vibrato, buzz chopped 90-190 times a second, steep chips): two to four introductory
            notes, one or two figures (a trill of 9-21 chips a second that speeds up or drifts in
            pitch, a couplet, a buzz, a warble) and a flourish. The bird sings it, pauses
            0.7-1.6 s (`motion`: shorter), and sings it again with a note more or less; no two
            renditions of a syllable are alike (length +-5 %, pitch +-1 %, jitter). The voice is
            nearly a sine (2nd / 3rd harmonic -30 / -38 dB) whose loudness follows its pitch.
            Perched off-centre in a wood that answers with a diffuse haze 19 dB down.
drops       Water drops in a cave: two drip points (0.75-1.25 kHz and a fourth to an octave
            higher; `tone` and the key move both) every 0.55-1.6 s; each drop is an impact tick,
            then the bubble it traps (van den Doel 2005: damping 0.043 f + 0.0014 f^1.5 per
            second, pitch rising as 1 + xi d t), sometimes a second smaller one, in a private
            chamber with six wall reflections and a 1.4 s dark tail (`air`).
noisefill   A snare-roll-like run of noise strokes for fills of 1/4 to 1 beat: the stroke count
            closest to 32nd notes at jungle tempo (2 strokes for 88 ms, 4 for 176, 8 for 353),
            evenly spaced from t = 0 (`motion` above 0.5 tightens the roll towards the end), hand
            to hand, each a 3.6 kHz noise band (`tone`) over a shell on the fifth (G3 = 196 Hz,
            moving with the key within a tritone), with a crescendo of 4 + 14 motion dB. The last
            stroke is the loudest and rings 0.1 s past dur.

What the shots aim at (bars at 164 BPM): a riser gains 34 dB above 11 kHz, 7-8 dB/s at first and 14 dB
in its last 0.9 s, its fader 22 and 30 dB over 4 and 8 bars; a tone riser runs 650 -> 910 Hz in 2.4 s,
linear in Hz; a sweep runs 0.4 -> 16 kHz in 2.2-2.4 s; a crash rings with a T60 of 2.7-2.9 s, and a
reverse cymbal of one or two bars swells 28 and 35 dB; a sub drop falls 110 -> 36 Hz, fading 18 dB over
one bar; an impact is a low boom and a bright burst; a roll is 32nd notes, 46 ms apart.
"""
from __future__ import annotations

import math

import numpy as np

from . import filt, fx, gen
from .core import LN1000, SR, TAU, db2lin, midi_to_hz, rng_for, smooth, trim_tail

VERSION = 2

SHOTS = ("riser", "tone_riser", "sweep", "downer", "revcym", "impact", "subdrop", "thunder", "chimes",
         "sonar", "whoosh", "birds", "drops", "noisefill")

PEAK_DB = -6.0                    # calibration: sample peak of every shot
_FADE_N = int(0.025 * SR)         # timed shots: raised-cosine fade after the climax (25 ms <= 30 ms)
_LAND_N = int(0.020 * SR)         # timed shots: the loudest sample of the last 20 ms is moved onto `dur`
_LAND_AFTER = int(0.002 * SR)     # ... or of the 2 ms after it (the `age` chain is 0.2-0.6 ms late)


# ----------------------------------------------------------------------------- argument hygiene

def _num(v, default: float, lo: float, hi: float) -> float:
    """Clamp a user number; anything that is not a finite number becomes ``default``."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return min(hi, max(lo, f))


def _macros(macro, defaults: dict) -> dict:
    """Macro dict with the shot's defaults; unknown keys dropped, values clamped to 0..1."""
    out = dict(defaults)
    if isinstance(macro, dict):
        for k, d in defaults.items():
            if k in macro:
                out[k] = _num(macro[k], d, 0.0, 1.0)
    return out


def _key_hz(st: float, lo_midi: float) -> float:
    """The pitch class ``st`` semitones above C, in the octave that starts at MIDI note ``lo_midi``."""
    return midi_to_hz(lo_midi + (st - lo_midi) % 12.0)


def _fold(st: float, lo: float = -6.0) -> float:
    """Semitone offset folded by octaves into [lo, lo + 12)."""
    return lo + (st - lo) % 12.0


def _lerp(a: float, b: float, x: float) -> float:
    return a + (b - a) * x


def _xlerp(a: float, b: float, x: float) -> float:
    """Exponential interpolation (for frequencies and times)."""
    return a * (b / a) ** x


def _tri(lo: float, mid: float, hi: float, x: float) -> float:
    """Macro map: 0 -> lo, 0.5 -> mid, 1 -> hi, exponential on each side."""
    return _xlerp(lo, mid, 2.0 * x) if x < 0.5 else _xlerp(mid, hi, 2.0 * x - 1.0)


def _width_gain(width: float) -> float:
    """Macro ``width`` -> side gain: 0 mono, 0.5 -> 0.75 (side 2.5 dB under mid), 1 -> 1 (independent)."""
    return 1.5 * width if width <= 0.5 else 0.75 + 0.5 * (width - 0.5)


def _rcos(n: int, rise: bool = True) -> np.ndarray:
    """Raised-cosine ramp of n samples: 0 -> 1 (rise) or 1 -> 0."""
    if n <= 0:
        return np.zeros(0)
    r = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 0.5) / n)
    return r if rise else r[::-1]


def _fade_in(n: int, seconds: float) -> np.ndarray:
    """Envelope of ``n`` ones with a raised-cosine rise over the first ``seconds``."""
    e = np.ones(n)
    k = min(n, max(1, int(seconds * SR)))
    e[:k] = _rcos(k)
    return e


def _smooth_rand(n: int, rng: np.random.Generator, rate_hz: float) -> np.ndarray:
    """Slow random curve in about [-1, 1]: cubic-ish interpolation of uniform control points."""
    k = max(4, int(n / SR * rate_hz) + 4)
    pts = rng.uniform(-1.0, 1.0, k)
    x = np.linspace(0.0, k - 1.0, n)
    i = np.minimum(x.astype(np.int64), k - 2)
    t = x - i
    t = t * t * (3.0 - 2.0 * t)
    return pts[i] * (1.0 - t) + pts[i + 1] * t


# ----------------------------------------------------------------------------- stereo and finishing

def _mono_low(x: np.ndarray, f_mono: float = 150.0) -> np.ndarray:
    """Make everything below ``f_mono`` identical in L and R (zero-phase, side channel only).

    The side signal is high-passed with a raised cosine in log-frequency from ``f_mono`` (gone) to
    2 * ``f_mono`` (untouched), so the image is mono below 150 Hz and at full width above 300 Hz.
    """
    n = x.shape[1]
    nfft = filt.fast_len(n + 4096)
    side = 0.5 * (x[0] - x[1])
    f = np.maximum(np.fft.rfftfreq(nfft, 1.0 / SR), 1e-3)
    u = np.clip(np.log2(f / f_mono), 0.0, 1.0)
    side = np.fft.irfft(np.fft.rfft(side, nfft) * (0.5 - 0.5 * np.cos(np.pi * u)), nfft)[:n]
    mid = 0.5 * (x[0] + x[1])
    return np.stack([mid + side, mid - side])


def _ms_noise(n: int, rng: np.random.Generator, width: float) -> np.ndarray:
    """Stereo white noise (2, n), unit RMS per channel, with the side level set by ``width``."""
    z = rng.standard_normal((2, n))
    w = _width_gain(width)
    k = 1.0 / math.sqrt(1.0 + w * w)
    return np.stack([(z[0] + w * z[1]) * k, (z[0] - w * z[1]) * k])


def _hold_under(out: np.ndarray, n_d: int) -> float:
    """Hold every sample except ``n_d`` at least 0.1 dB under |out[:, n_d]| (stereo-linked, in
    place); returns that climax level."""
    a = np.max(np.abs(out), axis=0)
    pk = float(a[n_d])
    if pk > 1e-12:
        ceil = pk * db2lin(-0.1)
        over = a > ceil
        over[n_d] = False
        if np.any(over):
            out[:, over] *= ceil / a[over]
    return pk


def _finish_timed(y: np.ndarray, n_d: int, land: bool = True) -> np.ndarray:
    """Land a build-up exactly on its climax.

    ``y`` is (2, >= n_d + 1 + _FADE_N) with its envelope peaking at sample ``n_d``. The loudest
    sample between 20 ms before and 2 ms after the climax is shifted onto ``n_d``, a 25 ms
    raised-cosine fade follows, any other sample that would be louder is held 0.1 dB under the
    climax (stereo-linked; a handful of samples by a fraction of a dB), the lows are made mono
    and the climax is scaled to ``PEAK_DB``. ``land=False`` trusts the caller to have put its
    loudest sample on ``n_d`` already.
    Output: float32 (2, n_d + 1 + _FADE_N); argmax |x| == n_d.
    """
    n_out = n_d + 1 + _FADE_N
    if y.shape[1] < n_out:
        y = np.concatenate([y, np.zeros((2, n_out - y.shape[1]))], axis=1)
    a = np.max(np.abs(y), axis=0)
    lo, hi = (max(0, n_d - _LAND_N), n_d + _LAND_AFTER) if land else (n_d, n_d)
    p = lo + int(np.argmax(a[lo:hi + 1]))
    s = n_d - p                                # > 0: delay the start, < 0: drop the first samples
    out = np.zeros((2, n_out))
    if s >= 0:
        out[:, s:] = y[:, :n_out - s]
    else:
        out[:, :n_out + s] = y[:, -s:n_out]
    k = min(24, n_d)
    edge_in, edge_out = _rcos(k), _rcos(_FADE_N, rise=False)
    out[:, :k] *= edge_in
    out[:, n_d + 1:] *= edge_out
    if _hold_under(out, n_d) <= 1e-12:         # silent input: nothing to land
        return np.zeros((2, n_out), dtype=np.float32)
    out = _mono_low(out)
    out[:, :k] *= edge_in                      # the side filter rings a little past both ends
    out[:, n_out - 24:] *= _rcos(24, rise=False)
    pk = _hold_under(out, n_d)
    out *= db2lin(PEAK_DB) / pk
    return out.astype(np.float32)


def _finish_free(y: np.ndarray, thresh_db: float = -72.0, pad: float = 0.02) -> np.ndarray:
    """Finish a shot that starts at t = 0: trim the tail (``core.trim_tail``: cut 20 ms after the
    last sample within ``thresh_db`` of the peak, faded), 0.5 ms declick, peak to ``PEAK_DB``."""
    y = np.asarray(y, dtype=np.float64)
    if y.shape[1] == 0 or float(np.max(np.abs(y))) <= 1e-12:
        return np.zeros((2, max(1, int(0.01 * SR))), dtype=np.float32)
    y = trim_tail(y, thresh_db, pad)
    k = min(24, y.shape[1])
    y[:, :k] *= _rcos(k)
    y *= db2lin(PEAK_DB) / float(np.max(np.abs(y)))
    return y.astype(np.float32)


def _age_rate(amount: float) -> float:
    """Sample rate of the old sampler behind the ``age`` macro: 40 kHz (barely aged) .. 15 kHz."""
    return _xlerp(40000.0, 15000.0, amount)


def _age_top(f: float, amount: float) -> float:
    """Keep the top of a sweep inside what the aged sampler still plays at full level (a third
    of its rate), so a build-up that is sampled low still ends on its climax."""
    return f if amount < 0.02 else min(f, 0.33 * _age_rate(amount))


def _age(y: np.ndarray, amount: float, seed: int) -> np.ndarray:
    """Macro ``age``: the sound as sampled into a 12-bit sampler at a thrifty rate, on worn tape.
    The input stage of the sampler is asymmetric; its DC is removed again (16 Hz high-pass)."""
    if amount < 0.02:
        return y
    pk = float(np.max(np.abs(y)))
    if pk <= 1e-12:
        return y
    z = fx.wow_flutter(y * (0.5 / pk), wow=0.0012 * amount, flutter=0.0005 * amount, drift=0.0, seed=seed)
    z = fx.sampler_color(z, "s950", rate=_age_rate(amount))
    z = filt.eq(z, [("hp", 16.0, 0.707)], tail=0.0)
    return z * (pk / 0.5)


# ----------------------------------------------------------------------------- build-up curves

def _long_db(dur: float) -> float:
    """Extra depth (dB) of a build-up that is longer than 3.6 s, the riser the curve is drawn for:
    8 dB per doubling (5.6 dB for 4 bars, 13.6 dB for 8 bars at 164 BPM), at most 20 dB."""
    return 8.0 * min(2.5, max(0.0, math.log2(dur / 3.6)))


def _build_db(tau: np.ndarray, dur: float) -> np.ndarray:
    """Gain of the band above 11 kHz, in dB re the climax, ``tau`` seconds before it.

    The aim for a riser of 3.6 s: 34 dB in all, 7-8 dB/s at first and 14 dB in the last 0.9 s.
    Here: 14 dB over the last ``min(0.9 s, 0.3 dur)`` and 19 dB over everything before,
    joined by a soft knee. Build-ups longer than 3.6 s start lower, by 8 dB per doubling
    of ``dur`` (at 164 BPM and tone 0.5, 4 bars: 22 dB of fader in all, 8 bars: 30 dB; up to 2.5 dB
    more at other tones, whose band does less of the climb), so that a long one creeps in.
    """
    t_f = min(0.9, 0.3 * dur)
    early = 19.0 + _long_db(dur)
    a = (14.0 / t_f) * tau
    b = 14.0 + (early / max(dur - t_f, 1e-3)) * (tau - t_f)
    k = 0.8                                # dB of rounding at the knee (soft minimum of the two lines)
    return -(np.minimum(a, b) - k * np.log1p(np.exp(-np.abs(a - b) / k)))


def _bp_band_db(fc: np.ndarray, q: np.ndarray, lo: float = 11000.0, hi: float = 20000.0) -> np.ndarray:
    """Power (dB) that white noise keeps between ``lo`` and ``hi`` Hz after the unity-peak TPT
    band-pass at ``fc`` / ``q`` (arrays): the analog prototype on the bilinear-warped axis."""
    f = np.linspace(lo, hi, 40)
    wf = np.tan(np.pi * f / SR)[None, :]
    wc = np.tan(np.pi * np.minimum(fc, 0.47 * SR) / SR)[:, None]
    s = 1j * wf / wc
    qq = q[:, None]
    h = (s / qq) / (s * s + s / qq + 1.0)
    return 10.0 * np.log10(np.mean(np.abs(h) ** 2, axis=1) + 1e-20)


def _accel_tremolo(n: int, n_anchor: int, n_span: int, r0: float, r1: float, depth_db: float,
                   lag: float = 0.0) -> np.ndarray:
    """Tremolo gain whose rate runs exponentially from ``r0`` (sample 0) to ``r1`` Hz (sample
    ``n_span``) and which is at its maximum exactly at ``n_anchor``. Power-neutral (mean square 1).
    ``lag`` (radians) offsets the pattern away from the anchor and melts to zero at it."""
    if depth_db <= 0.01:
        return np.ones(n)
    u = np.minimum(np.arange(n) / max(n_span, 1), 1.0)
    rate = r0 * (r1 / r0) ** u
    ph = np.cumsum(rate) * (TAU / SR)
    k = min(max(n_anchor, 0), n - 1)
    ph -= ph[k]
    far = np.abs(np.arange(n) - k) / max(n_span, 1)
    d = 1.0 - db2lin(-depth_db)
    g = 1.0 - d * (0.5 - 0.5 * np.cos(ph - lag * np.minimum(far, 1.0)))
    return g / math.sqrt((1.0 - 0.5 * d) ** 2 + d * d / 8.0)


def _noise_build(n: int, n_d: int, dur: float, rng: np.random.Generator, tone: float, width: float,
                 falling: bool = False, age: float = 0.0):
    """The filtered-noise layer shared by ``riser`` and ``downer``.

    White noise through a unity-peak 2-pole band-pass whose centre runs f0 -> f1 = 6 f0
    (2.6 octaves, tone 0.5: 2 -> 12 kHz) along u^2.6, so most of the sweep happens in the last
    40 %; Q 0.9 -> 1.4. The amplitude is then solved so that the band above 11 kHz follows
    ``_build_db`` exactly (the filter skirt contributes about 16 dB of the 33, the fader the rest).
    ``falling`` mirrors every curve in time (climax at t = 0). Returns (stereo noise, u).
    """
    f1 = _age_top(_tri(7500.0, 12000.0, 15500.0, tone), age)
    f0 = f1 / 6.0
    t = np.arange(n) / SR
    if falling:
        tau = t
    else:
        tau = np.maximum(n_d / SR - t, 0.0)
    u = np.clip(1.0 - tau / dur, 0.0, 1.0)
    g = u ** 2.6
    fc = f0 * (f1 / f0) ** g
    q = 0.9 + 0.5 * u
    # amplitude from the target curve (_build_db) minus what the moving skirt already does (control rate)
    kk = np.linspace(0.0, 1.0, 257)
    s_db = _bp_band_db(f0 * (f1 / f0) ** (kk ** 2.6), 0.9 + 0.5 * kk)
    a_db = _build_db((1.0 - kk) * dur, dur) - (s_db - s_db[-1])
    a_db = np.maximum.accumulate(np.maximum(a_db, -54.0))
    amp = db2lin(np.interp(u, kk, a_db))
    src = _ms_noise(n, rng, width)
    sway = 0.05 * np.sin(TAU * 0.31 * t + rng.uniform(0.0, TAU)) * min(1.0, 2.0 * width)
    y = np.stack([filt.svf_tv(src[0], fc * (1.0 + sway), q, "bpn"),
                  filt.svf_tv(src[1], fc * (1.0 - sway), q, "bpn")])
    y = filt.eq(y, [("hp", 500.0, 0.707)], tail=0.0)
    return y * amp, u


# ----------------------------------------------------------------------------- riser / downer

def _voice(freq: np.ndarray, n: int, n_peak: int, amps=(1.0, 0.1, 0.05)) -> np.ndarray:
    """Additive tone (harmonic k has amplitude amps[k-1]); every partial crests at sample
    ``n_peak``, so the waveform maximum sits exactly there. Normalised to a crest of 1."""
    ph = gen.phase_of(freq, n)
    ph = ph - ph[min(max(n_peak, 0), n - 1)]
    out = np.zeros(n)
    fmax = float(np.max(freq))
    tot = 0.0
    for k, a in enumerate(amps, start=1):
        if a <= 0.0 or k * fmax > 0.45 * SR:
            continue
        out += a * np.cos(k * ph)
        tot += a
    return out / max(tot, 1e-9)


def _pair(f: np.ndarray, n: int, n_peak: int, width: float, cents: float = 4.0) -> np.ndarray:
    """A tone for both channels that survives the mono sum: one voice in the centre plus, 10 dB
    under it, a voice ``cents`` sharp on the left and one as flat on the right (the image drifts
    slowly, the sum never cancels). All three crest at ``n_peak``; crest 1."""
    c = _voice(f, n, n_peak)
    g = 0.32 * min(1.0, 2.0 * width)
    if g <= 0.0:
        return np.stack([c, c])
    d = 2.0 ** (cents / 1200.0)
    return np.stack([c + g * _voice(f * d, n, n_peak), c + g * _voice(f / d, n, n_peak)]) / (1.0 + g)


def _riser(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Noise build-up whose climax is on ``dur``; calibrated high-band curve, faint rising tone, tremolo."""
    n_d = int(round(dur * SR))
    n = n_d + 1 + _FADE_N
    rng = rng_for("sfx.riser", seed)
    y, u = _noise_build(n, n_d, dur, rng, mc["tone"], mc["width"], age=mc["age"])
    noise_rms = math.sqrt(float(np.mean(y[:, max(0, n_d - 2400):n_d + 1] ** 2))) + 1e-12
    k_tone = 0.16 * (2.0 * (1.0 - mc["air"])) ** 2 * (2.0 * mc["tone"]) ** 1.5
    if k_tone > 1e-4:
        # faint low tone that lands on the tonic (A3 .. G#4, in or next to the 250 Hz octave),
        # linear in Hz: from the dominant a fourth below, or through a whole octave when the
        # build-up is long. It gains 8 dB (a long build-up: as much more as the noise does) and
        # ends 16 dB under the noise (at the default macros)
        f_b = _key_hz(st, 57.0)
        f_a = f_b * 2.0 ** (-(5.0 if dur < 4.5 else 12.0) / 12.0)
        f = f_a + (f_b - f_a) * np.minimum(np.arange(n) / n_d, 1.0)
        lvl = k_tone * noise_rms * math.sqrt(2.0)
        env = db2lin(-(8.0 + _long_db(dur)) * (1.0 - u)) * lvl
        y = y + _pair(f, n, n_d, mc["width"]) * env
    depth = 9.0 * mc["motion"] ** 1.5
    lag = 1.2 * min(1.0, 2.0 * mc["width"])
    y[0] *= _accel_tremolo(n, n_d, n_d, 4.0, 26.0, depth, 0.0)
    y[1] *= _accel_tremolo(n, n_d, n_d, 4.0, 26.0, depth, lag)
    y *= _fade_in(n, max(0.03, 0.1 * dur))
    y = _age(y, mc["age"], seed)
    return _finish_timed(y, n_d)


def _downer(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """The riser mirrored in time: starts at full level at t = 0 and dissolves by ``dur``."""
    n_d = int(round(dur * SR))
    n = n_d + int(0.03 * SR)
    rng = rng_for("sfx.downer", seed)
    y, u = _noise_build(n, n_d, dur, rng, mc["tone"], mc["width"], falling=True, age=mc["age"])
    k = min(n, 2400)
    noise_rms = math.sqrt(float(np.mean(y[:, :k] ** 2))) + 1e-12
    k_tone = 0.16 * (2.0 * (1.0 - mc["air"])) ** 2 * (2.0 * mc["tone"]) ** 1.5
    if k_tone > 1e-4:
        # falling tone: from the tonic (A3 .. G#4) down 7 .. 17 semitones (an octave at motion
        # 0.5), linear in pitch
        fall = 7.0 + 10.0 * mc["motion"]
        f = _key_hz(st, 57.0) * 2.0 ** (-(fall / 12.0) * (1.0 - u))
        lvl = k_tone * noise_rms * math.sqrt(2.0)
        env = db2lin(-8.0 * (1.0 - u)) * lvl
        y = y + _pair(f, n, 0, mc["width"]) * env
    depth = 9.0 * mc["motion"] ** 1.5
    lag = 1.2 * min(1.0, 2.0 * mc["width"])
    y[0] *= _accel_tremolo(n, 0, n_d, 26.0, 4.0, depth, 0.0)
    y[1] *= _accel_tremolo(n, 0, n_d, 26.0, 4.0, depth, -lag)
    # starts on the downbeat (3 ms), dissolves over the last 30 % of dur
    y *= _fade_in(n, 0.003)
    k = max(1, int(0.3 * n_d))
    tail = np.ones(n)
    tail[n_d - k:n_d] = _rcos(k, rise=False)
    tail[n_d:] = 0.0
    y = _age(y * tail, mc["age"], seed)
    return _finish_free(_mono_low(y))


# ----------------------------------------------------------------------------- tone riser

def _tone_riser(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Pitched rise, linear in Hz, from the tonic to its fifth; all partials crest on the climax sample."""
    n_d = int(round(dur * SR))
    n = n_d + 1 + _FADE_N
    rng = rng_for("sfx.tone_riser", seed)
    t = np.arange(n) / SR
    u = np.minimum(t / dur, 1.0)
    f0 = _key_hz(st, 69.0)                                     # the tonic in A4 .. G#5 (C5 = 523 Hz in C)
    f1 = f0 * 2.0 ** ((5.0 + 4.0 * mc["motion"]) / 12.0)       # + 5 .. 9 semitones (7 at 0.5: the fifth)
    f = f0 + (f1 - f0) * (t / dur)                             # linear in Hz
    drift = 3.0 * _smooth_rand(n, rng, 0.7)                    # cents: oscillator drift
    vib = (14.0 * mc["motion"]) * u * u * np.sin(TAU * 5.2 * t + rng.uniform(0.0, TAU))
    f = f * 2.0 ** ((drift + vib) / 1200.0)
    tone = mc["tone"]
    amps = (1.0, 0.02 + 0.22 * tone * tone, 0.03 + 0.14 * tone * tone, 0.10 * tone ** 3, 0.06 * tone ** 3)
    d = 1.0 + 6.0 * mc["detune"]                               # cents each side
    gs = 0.27 * _width_gain(mc["width"])
    c = _voice(f, n, n_d, amps)
    y = np.stack([c + gs * _voice(f * 2.0 ** (d / 1200.0), n, n_d, amps),
                  c + gs * _voice(f * 2.0 ** (-d / 1200.0), n, n_d, amps)])
    air = mc["air"]
    if air > 0.005:
        # breath: noise through a band-pass riding on the pitch, 30 dB down at air 0.5
        nz = _ms_noise(n, rng, mc["width"])
        nz = filt.svf_tv(nz, f, 6.0, "bpn")
        y = y + nz * (0.11 * (2.0 * air) ** 2)
    env = db2lin(-(10.0 + _long_db(dur)) * (1.0 - u)) * _fade_in(n, max(0.04, 0.15 * dur))
    y = _age(y * env, mc["age"], seed)
    return _finish_timed(y, n_d)


# ----------------------------------------------------------------------------- resonant sweep

def _drone(n: int, rng: np.random.Generator, root: float, detune: float, width: float) -> np.ndarray:
    """Harmonic-rich stereo drone: root, fifth and octave as PADsynth stacks with a bright
    1/sqrt(k) spectrum. The partials are ensembles of 15-45 cents at the bottom whose width grows
    only with sqrt(k), so the harmonics stay separate lines up to the top (a resonant filter that
    passes over them lights them up one by one). Loop length 2.7 s, tiled if needed. Unit RMS."""
    size = 1 << 17
    k = np.arange(1, 201, dtype=np.float64)
    out = np.zeros((2, size))
    for st, g in ((0.0, 1.0), (7.0, 0.7), (12.0, 0.8)):
        out += g * gen.padsynth(midi_to_hz(root + st), 1.0 / np.sqrt(k), 15.0 + 30.0 * detune, bw_scale=0.5,
                                n=size, rng=rng, width=1.0)
    # padsynth(width=1) gives independent channels; set the image by scaling the side signal
    w = _width_gain(width)
    mid, side = 0.5 * (out[0] + out[1]), 0.5 * (out[0] - out[1]) * w
    out = np.stack([mid + side, mid - side])
    reps = -(-n // size)
    if reps > 1:
        out = np.tile(out, (1, reps))
    out = out[:, :n]
    return out / (math.sqrt(float(np.mean(out * out))) + 1e-12)


def _sweep(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Resonant band-pass swept exponentially in frequency over a drone and noise; climax on ``dur``."""
    n_d = int(round(dur * SR))
    n = n_d + 1 + _FADE_N
    rng = rng_for("sfx.sweep", seed)
    t = np.arange(n) / SR
    u = np.minimum(t / dur, 1.0)
    f_hi = _age_top(_tri(9000.0, 16000.0, 19000.0, mc["tone"]), mc["age"])
    mo = mc["motion"]
    octs = _lerp(3.0, 5.32, 2.0 * mo) if mo < 0.5 else _lerp(5.32, 6.5, 2.0 * mo - 1.0)
    f_lo = f_hi / 2.0 ** octs
    fc = f_lo * (f_hi / f_lo) ** u                              # exponential in frequency
    src = _drone(n, rng, _fold(st, 45.0), mc["detune"], mc["width"])        # root: the tonic in A2 .. G#3
    nz = filt.eq(_ms_noise(n, rng, mc["width"]), [("tilt", -3.0)], tail=0.0)
    nz /= math.sqrt(float(np.mean(nz * nz))) + 1e-12
    src = (src + nz * (0.32 * (2.0 * mc["air"]) ** 1.5)) * 0.2
    # resonant band-pass (Q 4.5) followed by a high-pass that rides half an octave below it:
    # 6 dB/oct above the ridge, 18 dB/oct below, so the band leaves the low harmonics behind
    y = filt.svf_tv(src, fc, 4.5, "bpn", drive=2.5 * mc["drive"])
    # a weaker, narrower ridge one octave up, leaning to one side, until it runs out of band
    g2 = 0.35 * np.clip((19000.0 - 2.0 * fc) / 6000.0, 0.0, 1.0)
    r2 = filt.svf_tv(src, np.minimum(2.0 * fc, 21000.0), 6.0, "bpn") * g2
    lean = 0.25 * _width_gain(mc["width"]) * (1.0 if rng.random() < 0.5 else -1.0)
    y[0] += r2[0] * (1.0 + lean)
    y[1] += r2[1] * (1.0 - lean)
    y = filt.svf_tv(y, 0.7 * fc, 0.8, "hp")
    y = filt.eq(y, [("hp", 0.6 * f_lo, 0.707)], tail=0.0)
    # ride the fader: slow level control so the band keeps a steady 8 dB crescendo while it
    # climbs through a source that gets thinner with frequency
    lvl = np.sqrt(smooth(0.5 * (y[0] ** 2 + y[1] ** 2), 0.15)) + 1e-9
    y *= db2lin(-8.0 * (1.0 - u)) / lvl
    y *= _fade_in(n, max(0.03, 0.06 * dur))
    y = _age(y, mc["age"], seed)
    return _finish_timed(y, n_d)


# ----------------------------------------------------------------------------- whoosh

def _whoosh(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Short band-swept noise pass with a pan move; climax on ``dur``."""
    n_d = int(round(dur * SR))
    n = n_d + 1 + _FADE_N
    rng = rng_for("sfx.whoosh", seed)
    t = np.arange(n) / SR
    u = np.minimum(t / dur, 1.0)
    f1 = _age_top(_tri(2500.0, 5000.0, 9000.0, mc["tone"]), mc["age"])
    f0 = f1 / 2.0 ** (3.0 + 2.0 * mc["motion"])
    fc = f0 * (f1 / f0) ** (u ** 1.6)
    q = 1.6 + 1.2 * u
    src = filt.eq(_ms_noise(n, rng, mc["width"]), [("tilt", -1.5), ("hp", 0.7 * f0, 0.707)], tail=0.0)
    y = filt.svf_tv(src, fc, q, "bpn") + 0.35 * filt.svf_tv(src, np.minimum(2.6 * fc, 20000.0), q * 1.2, "bpn")
    y *= db2lin(-38.0 * (1.0 - u) ** 1.4)
    # the pass: from one side through the centre
    side = 1.0 if rng.random() < 0.5 else -1.0
    pos = side * (-0.75 + 1.0 * u) * min(1.0, 2.0 * mc["width"])
    ang = (pos + 1.0) * (math.pi * 0.25)
    y[0] *= np.cos(ang) * math.sqrt(2.0)
    y[1] *= np.sin(ang) * math.sqrt(2.0)
    y *= _fade_in(n, max(0.01, 0.08 * dur))
    y = _age(y, mc["age"], seed)
    return _finish_timed(y, n_d)


# ----------------------------------------------------------------------------- crash wash / reversed cymbal

# power per mode (dB) of a thin 16-18" crash about 50 ms after the stroke, the late decay time, and
# the share of each band's amplitude that is gone five times sooner (the bright splash of the stroke)
_CY_F = np.array([120.0, 220.0, 300.0, 600.0, 1000.0, 2000.0, 4000.0, 6000.0, 8000.0, 10000.0, 12000.0, 14000.0,
                  16000.0, 20500.0])
_CY_DB = np.array([-30.0, -18.0, -9.0, -4.0, -1.0, 0.0, 1.0, 2.0, 1.0, -1.0, -3.0, -6.0, -9.0, -20.0])
_CY_T60 = np.array([2.0, 2.6, 3.2, 3.7, 3.9, 3.7, 3.4, 3.25, 3.15, 3.15, 3.0, 2.4, 1.9, 1.2])
_CY_FAST = np.array([0.4, 0.4, 0.4, 0.4, 0.42, 0.46, 0.52, 0.56, 0.58, 0.58, 0.58, 0.58, 0.58, 0.58])
_CY_DENSITY = 0.065            # modes per Hz of a 0.17 m2 bronze plate 1.2 mm thick: sqrt(3) S / (c_L h)
_CY_T60_ALL = 3.45             # broadband level of that crash: falls _CY_DROP dB with the splash, then
_CY_DROP = 5.0                 # 60 dB per _CY_T60_ALL seconds (measured on the synthesis, 1-3 s)
_BAR = 240.0 / 164.0           # one bar at 164 BPM, seconds


def _crash(n: int, rng: np.random.Generator, decay: float = 1.0, tone: float = 0.5, shimmer: float = 0.5,
           width: float = 0.5) -> np.ndarray:
    """A crash cymbal as its modes: ~1300 sinusoids between 120 Hz and 20.5 kHz (constant modal
    density, jittered so that neighbours repel, Rayleigh amplitudes under the long-term spectrum
    ``_CY_DB``), each with its own place in the stereo picture, synthesised by inverse FFT in 13
    decay groups. Every group has a bloom (1 ms at the bottom, 9 ms at the top:
    the stroke puts its energy into the low modes and the plate non-linearity carries it upwards),
    a two-stage decay (40 % of the amplitude at the bottom, 58 % above 8 kHz goes at 5x the rate:
    the splash; the rest rings with ``_CY_T60``, so the sound darkens as it dies: after 2 s the
    8 kHz octave is 42 dB down, 1 kHz 35 dB, the top above 14 kHz 56 dB) and a slow random gain wobble (modes
    trading energy: the shimmer). A stick tick opens the sound. Returns (2, n), wash peak about
    1; the tick is the loudest sample."""
    nfft = filt.fast_len(n + 64)
    m = int((20500.0 - 120.0) * _CY_DENSITY)
    f = 120.0 + (np.arange(m) + rng.uniform(0.12, 0.88, m)) / _CY_DENSITY
    lf = np.log2(f)
    tilt = (tone - 0.5) * 6.0 * (lf - math.log2(3000.0))            # +-3 dB/oct around 3 kHz
    amp = db2lin(np.interp(lf, np.log2(_CY_F), _CY_DB) + tilt) * rng.rayleigh(1.0, m)
    lows = np.nonzero((f > 350.0) & (f < 1400.0))[0]
    amp[rng.choice(lows, 8, replace=False)] *= rng.uniform(1.5, 2.2, 8)   # the few partials one can pick out
    ph = rng.uniform(0.0, TAU, m)
    w = _width_gain(width)
    ang = (np.clip(rng.normal(0.0, 0.5, m) * w, -0.9, 0.9) + 1.0) * (math.pi * 0.25)
    dph = rng.uniform(-math.pi, math.pi, m) * np.clip(f / 1500.0, 0.0, 1.0) * w   # spaced-pair phase
    zl = amp * np.cos(ang) * np.exp(1j * ph)
    zr = amp * np.sin(ang) * np.exp(1j * (ph + dph))
    kbin = np.round(f * (nfft / SR)).astype(np.int64)
    # decay groups: nine from 200 Hz to 9 kHz, then four narrow ones where the damping changes fast
    bc = np.concatenate([np.geomspace(200.0, 9000.0, 9), [11500.0, 14000.0, 17000.0, 20500.0]])
    nb = len(bc)
    pos = np.interp(lf, np.log2(bc), np.arange(nb, dtype=np.float64))
    b0 = np.minimum(pos.astype(np.int64), nb - 2)
    fr = pos - b0
    t = np.arange(n) / SR
    t60 = np.interp(np.log2(bc), np.log2(_CY_F), _CY_T60) * decay
    fast = np.interp(np.log2(bc), np.log2(_CY_F), _CY_FAST)
    out = np.zeros((2, n))
    sp = np.zeros((2, nfft // 2 + 1), dtype=np.complex128)
    for b in range(nb):
        wgt = np.where(b0 == b, 1.0 - fr, 0.0) + np.where(b0 + 1 == b, fr, 0.0)
        sel = wgt > 0.0
        sp[:] = 0.0
        sp[0, kbin[sel]] = zl[sel] * wgt[sel]
        sp[1, kbin[sel]] = zr[sel] * wgt[sel]
        sig = np.fft.irfft(sp, nfft, axis=1)[:, :n] * (0.5 * nfft)
        tau2 = t60[b] / LN1000
        tau_a = 0.001 + 0.008 * (b / (nb - 1.0)) ** 1.5
        env = (1.0 - np.exp(-t / tau_a)) * (fast[b] * np.exp(-t * (5.0 / tau2)) + (1.0 - fast[b]) * np.exp(-t / tau2))
        if shimmer > 0.0:
            env = env * db2lin(2.5 * shimmer * _smooth_rand(n, rng, 5.0))
        out += sig * env
    out /= float(np.max(np.abs(out))) + 1e-12
    # stick tick: 0.25 ms pulse through the plate's first reaction (high-passed), just above the wash
    k = int(0.004 * SR)
    tick = filt.eq(gen.click(k, 0.25), [("hp", 900.0, 0.8), ("lp", 9000.0, 0.7)], tail=0.0)
    tick *= 1.2 / (float(np.max(np.abs(tick))) + 1e-12)
    out[:, :min(k, n)] += tick[:min(k, n)]
    return out


def _revcym_decay(dur: float) -> float:
    """Size of the cymbal (factor on its decay times) whose reversed tail fills ``dur`` with the
    swell an arrangement wants: 28 dB over one bar at 164 BPM, 7 dB more per doubling (35 dB over
    two bars, 14 dB over one beat). The crash falls ``_CY_DROP`` dB at once (the splash) and then
    60 dB per ``_CY_T60_ALL`` seconds, times the factor."""
    swell = min(52.0, max(10.0, 28.0 + 7.0 * math.log2(dur / _BAR)))
    return min(3.2, max(0.4, 60.0 * dur / (_CY_T60_ALL * (swell - _CY_DROP))))


def _revcym(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """The private crash played backwards so that its stroke lands on ``dur``."""
    n_d = int(round(dur * SR))
    rng = rng_for("sfx.revcym", seed)
    look = int(0.012 * SR)
    c = _crash(n_d + look + 1, rng, _revcym_decay(dur), mc["tone"], mc["motion"], mc["width"])
    p = int(np.argmax(np.max(np.abs(c[:, :look]), axis=0)))        # the stroke
    y = np.zeros((2, n_d + 1 + _FADE_N))
    y[:, :n_d + 1 + p] = c[:, :n_d + 1 + p][:, ::-1]
    y *= _fade_in(y.shape[1], max(0.02, 0.12 * dur))
    y = _age(y, mc["age"], seed)
    return _finish_timed(y, n_d, land=mc["age"] >= 0.02)


# ----------------------------------------------------------------------------- impact

def _fold_fifth(st: float, lo: float, hi: float) -> float:
    """Semitone offset folded by octaves into [lo, hi); pitch classes that do not fit an interval
    narrower than an octave are replaced by their fifth (always consonant with the root)."""
    x = lo + (st - lo) % 12.0
    if x >= hi:
        x = lo + (st + 7.0 - lo) % 12.0
    return x


def _impact(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Sub thud + boom + bright transient + long dark tail; ``dur`` scales the decay times."""
    rng = rng_for("sfx.impact", seed)
    tone, drive = mc["tone"], mc["drive"]
    t60_tail = 1.7 * dur
    n = int((1.15 * t60_tail + 0.3) * SR)
    t = np.arange(n) / SR
    # (a) sub thud on the tonic if that lies in E1..A#1 (41-58 Hz), else on its fifth (G1 = 49 Hz
    # in C), with an 808-style pitch punch; it rings for 0.4 s + dur / 2 and leaves the long end
    # of the sound to the noise tail, so that a bass line under it stays readable
    f_end = midi_to_hz(24.0 + _fold_fifth(st, 4.0, 11.0))
    f = f_end * (1.0 + 1.5 * np.exp(-t / 0.016) + 0.22 * np.exp(-t / 0.11))
    env = (0.4 * np.exp(-t / 0.07) + 0.6 * np.exp(-t * (LN1000 / (0.4 + 0.5 * dur)))) * _fade_in(n, 0.002)
    thud = np.sin(gen.phase_of(f, n)) * env
    # (b) boom: a big slack membrane (70 Hz, Bessel ratios) and a low-passed noise thump
    ratios = np.array([1.0, 1.594, 2.136, 2.296, 2.653, 2.918, 3.156])
    fb = 70.0 * ratios * rng.uniform(0.97, 1.03, len(ratios))
    boom = gen.modal(fb, np.array([1.0, 0.8, 0.55, 0.5, 0.4, 0.3, 0.25]) * rng.uniform(0.7, 1.0, len(ratios)),
                     0.55 * np.minimum(1.0, dur / 2.0) / ratios ** 0.5 + 0.12, n,
                     phases=np.full(len(ratios), 0.0))
    boom /= float(np.max(np.abs(boom))) + 1e-12
    thump = gen.colored(n, rng, -3.0) * np.exp(-t / 0.085) * _fade_in(n, 0.003)
    thump = filt.eq(thump, [("hp", 60.0, 0.7), ("lp", 420.0, 0.7)], tail=0.0)
    thump /= float(np.max(np.abs(thump))) + 1e-12
    # (c) bright transient: crack (1.8-9 kHz noise, T60 90 ms) + slap (1.2 kHz, T60 180 ms) + click
    k = int(0.4 * SR)
    tk = t[:k]
    cr = rng.standard_normal((2, k))
    cr = _side_gain(cr, 0.933 * _width_gain(mc["width"]))            # partly decorrelated (side gain 0.7 at 0.5)
    f_top = _tri(5000.0, 9000.0, 14000.0, tone)
    crack = filt.eq(cr, [("hp", 1800.0, 0.7), ("lp", f_top, 0.7)], tail=0.0)
    crack *= np.exp(-tk * (LN1000 / 0.09)) * _fade_in(k, 0.0005)
    slap = filt.eq(rng.standard_normal(k), [("bp", 1200.0, 1.2)], tail=0.0) * np.exp(-tk * (LN1000 / 0.18))
    # a wider band is a louder crack (its level per Hz stays, not its peak)
    crack *= math.sqrt((f_top - 1800.0) / 7200.0) / (float(np.max(np.abs(crack))) + 1e-12)
    slap /= float(np.max(np.abs(slap))) + 1e-12
    click = gen.click(k, 0.4)
    # (d) long dark tail: diffuse noise whose bands die the faster the higher they are
    cen = np.array([90.0, 180.0, 360.0, 720.0, 1440.0, 2880.0, 5760.0])
    lv = np.array([-3.0, 0.0, 0.0, -3.0, -8.0, -14.0, -20.0]) + (tone - 0.5) * np.array([0, 0, 1, 3, 5, 7, 9.0])
    tt = t60_tail * np.array([1.0, 0.95, 0.8, 0.62, 0.42, 0.28, 0.18])
    tail = gen.shaped_noise(n, cen, lv, tt, rng, attack=0.012, channels=2)
    tail *= db2lin(1.2 * _smooth_rand(n, rng, 1.3))                  # slow breathing of the rumble
    tail /= float(np.max(np.abs(tail))) + 1e-12
    y = np.zeros((2, n))
    y += 1.0 * thud + 0.7 * boom + 0.6 * thump
    y[:, :k] += 1.1 * crack + 0.7 * slap + 0.5 * click
    y += 0.6 * _width_mix(tail, mc["width"])
    # glue: everything through one saturating stage, as a sampled hit would be
    y = fx.saturate(y * (0.7 / (float(np.max(np.abs(y))) + 1e-12)), 2.0 + 10.0 * drive, "tanh", os=2)
    y = filt.eq(y, [("hp", 24.0, 0.7)], tail=0.0)
    y = _age(y, mc["age"], seed)
    return _finish_free(_mono_low(y))


def _side_gain(x: np.ndarray, g: float) -> np.ndarray:
    """Scale the side signal of a stereo pair by ``g`` (0 = mono)."""
    mid, side = 0.5 * (x[0] + x[1]), 0.5 * (x[0] - x[1]) * g
    return np.stack([mid + side, mid - side])


def _width_mix(x: np.ndarray, width: float) -> np.ndarray:
    """Scale the side signal of independent stereo material by the ``width`` macro."""
    return _side_gain(x, _width_gain(width))


# ----------------------------------------------------------------------------- sub drop

def _subdrop(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Falling sine (mono) that reaches its bottom note at ``dur``."""
    n_d = int(round(dur * SR))
    rel = int(0.16 * SR)
    n = n_d + rel
    u = np.minimum(np.arange(n) / n_d, 1.0)
    # lands on the tonic if that lies in C1..F#1 (32.7-46.2 Hz), else on its fifth; falls 12 .. 31
    # semitones (21.5 at motion 0.5: from 113 Hz to C1 in C)
    f_end = midi_to_hz(24.0 + _fold_fifth(st, 0.0, 7.0))
    fall = 12.0 + 19.0 * mc["motion"]
    f = f_end * 2.0 ** ((fall / 12.0) * (1.0 - u) ** 1.25)
    y = np.sin(gen.phase_of(f, n))
    a = 0.2 + 0.7 * mc["drive"]                                    # drive 0.5: 3rd harmonic near -32 dB
    y = np.tanh(a * y) / math.tanh(a)
    # soft start, then fading as the note falls: 2.3 dB down after a quarter, 6.4 dB half-way,
    # 18 dB at `dur` (a sub drop in an arrangement fades from -6 to -24 dB over its bar)
    env = _fade_in(n, min(0.04, 0.15 * dur)) * db2lin(-18.0 * u ** 1.5)
    env[n_d:] *= _rcos(rel, rise=False)
    y = y * env
    y = _age(np.stack([y, y]), mc["age"], seed)
    y = 0.5 * (y[0] + y[1])
    return _finish_free(np.stack([y, y]), thresh_db=-90.0)


# ----------------------------------------------------------------------------- thunder

def _thunder(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Thunder: a score of claps, peals and roll played by N waves; ``tone`` = closeness."""
    rng = rng_for("sfx.thunder", seed)
    tone = mc["tone"]
    dist = 8000.0 * 0.03 ** (tone ** 1.5)           # m: tone 0 = 8 km away, 0.5 = 2.3 km, 1 = 240 m
    near = max(0.0, 1.0 - dist / 1500.0)            # 0 beyond 1.5 km .. 0.84 at 240 m
    far = min(1.0, dist / 8000.0) ** 0.7
    w = _width_gain(mc["width"])
    short = min(1.0, dur / 2.5)
    t_rumble = min(4.0, max(1.0, 0.5 * dur + 0.8))
    n_dir = int((dur + 0.75) * SR)
    # The score: which stretch of the channel is heard when, how loud and from where. A stretch
    # that lies square to the line of sight is heard all at once (a clap), the others roll.
    # Each entry: (start s, level dB, rise s, e-folding time s, pan, spread of the pan).
    lobes = []
    t0 = 0.004 + (1.0 - tone) ** 2 * rng.uniform(0.25, 0.6)          # far thunder swells in first
    # claps: the nearest stretches, two to four bursts in quick succession
    main = 0 if tone > 0.6 or rng.random() < 0.5 else 1               # which of them is the loudest
    tc = t0
    for j in range(int(rng.integers(2, 5))):
        lev = 0.0 if j == main else -rng.uniform(2.0, 8.0) - 1.5 * abs(j - main)
        rise = (0.0015 if j == 0 else rng.uniform(0.004, 0.02)) + 0.05 * far
        lobes.append((tc, lev, rise, rng.uniform(0.07, 0.2) * (1.0 + far) * short, rng.uniform(-0.6, 0.6), 0.25))
        tc += rng.uniform(0.11, 0.42) * (1.0 + 0.6 * far) * short
        if tc > 0.5 * dur:
            break
    # peals: later, more distant stretches, softer as the roll goes on
    tp = tc + rng.uniform(0.1, 0.4)
    for _ in range(max(1, int(round(dur / 0.9)))):
        if tp > 0.92 * dur:
            break
        lev = -rng.uniform(2.0, 9.0) - 9.0 * (tp / dur) ** 1.5
        lobes.append((tp, lev, rng.uniform(0.03, 0.12), rng.uniform(0.15, 0.5) * short, rng.uniform(-0.85, 0.85),
                      0.35))
        tp += rng.uniform(0.35, 1.1) * max(0.6, min(1.5, dur / 4.0))
    # every stretch sends its N waves: `rate` arrivals per second (fewer and harder when near)
    rate = 2600.0 - 1800.0 * near
    ev_t, ev_a, ev_p = [], [], []
    for ts, lev, rise, fold, pan, spread in lobes:
        ln = rise + 7.0 * fold
        m = max(8, int(rate * ln))
        tt = rng.uniform(0.0, ln, m)
        ev_t.append(ts + tt)
        ev_a.append(np.where(tt < rise, tt / rise, np.exp(-np.maximum(tt - rise, 0.0) / fold)) * db2lin(lev))
        ev_p.append(np.clip(pan + rng.normal(0.0, spread, m), -1.0, 1.0))
    # the roll: everything else along the channel, 12 dB under the claps at first, 28 dB at `dur`,
    # gone 0.7 s later
    m = int(rate * (dur + 0.7))
    tt = rng.uniform(0.0, dur + 0.7, m)
    ev_t.append(tt)
    ev_a.append(db2lin(-12.0 - 16.0 * (tt / dur) - 55.0 * np.maximum(tt - dur, 0.0)))
    ev_p.append(rng.uniform(-0.9, 0.9, m))
    ev_t, ev_a, ev_p = np.concatenate(ev_t), np.concatenate(ev_a) / math.sqrt(rate), np.concatenate(ev_p)
    # the channel is crooked on every scale from metres to kilometres, which bunches the arrivals:
    # bursts within bursts (a random gain cascade from 1.3 to 60 Hz), and no two elements are
    # equally strong
    n_c = int((dur + 1.0) * 400.0)                                    # control rate 400 Hz
    casc = np.zeros(n_c)
    for r_hz, d_db in ((1.3, 2.5), (3.5, 3.0), (9.0, 3.5), (24.0, 3.5), (60.0, 3.0)):
        casc += d_db * _smooth_rand(n_c, rng, r_hz * (SR / 400.0))
    ev_a = ev_a * db2lin(casc[np.minimum((ev_t * 400.0).astype(np.int64), n_c - 1)])
    ev_a = ev_a * rng.gamma(1.5, 1.0 / 1.5, len(ev_a))
    # N waves come in four lengths (3-14 ms, longer with distance), so that no spectral zero is
    # shared by the whole roll
    cls = rng.integers(0, 4, len(ev_t))
    if near > 0.0:
        # the crack of a close strike: the shock from the nearest point of the channel arrives
        # alone, ahead of the tearing sound of its neighbours
        k_cr = 4
        ev_t = np.concatenate([ev_t, t0 + np.concatenate([[0.0], np.sort(rng.uniform(0.003, 0.05, k_cr - 1))])])
        ev_a = np.concatenate([ev_a, 0.45 * near * db2lin(-3.0 * np.arange(k_cr)) * rng.uniform(0.8, 1.0, k_cr)])
        ev_p = np.concatenate([ev_p, rng.uniform(-0.3, 0.3, k_cr)])
        cls = np.concatenate([cls, np.zeros(k_cr, dtype=np.int64)])
    k_n = 0.006 * (dist / 1000.0) ** 0.25 * SR
    ang = (0.85 * w * ev_p + 1.0) * (math.pi * 0.25)
    y = np.zeros((2, n_dir))
    for c_i, stretch in enumerate((0.72, 0.9, 1.12, 1.4)):
        sel = cls == c_i
        e = np.zeros((2, n_dir))
        for ch, g, sgn in ((0, np.cos(ang), 1.0), (1, np.sin(ang), -1.0)):
            pos = (ev_t[sel] + 0.0004 + sgn * 0.0004 * w * ev_p[sel]) * SR   # the far microphone: up to 0.8 ms later
            keep = pos < n_dir - 2
            i0 = pos[keep].astype(np.int64)
            fr = pos[keep] - i0
            ag = (ev_a[sel] * g[sel])[keep]
            e[ch] = np.bincount(i0, ag * (1.0 - fr), n_dir) + np.bincount(i0 + 1, ag * fr, n_dir)
        k = max(8, int(k_n * stretch))
        y += fx.convolve(e, 1.0 - 2.0 * np.arange(k + 1) / k)[:, :n_dir]
    # the shelf restores the part of the shock fronts that makes a strike crack
    y = filt.eq(y, [("hs", 320.0, 9.0), ("hp", 28.0, 0.707)], tail=0.0)
    k = int(0.3 * SR)
    y[:, n_dir - k:] *= _rcos(k, rise=False)         # the roll has faded by now; no edge is left behind
    n = n_dir + int(1.15 * t_rumble * SR)
    y = np.concatenate([y, np.zeros((2, n - n_dir))], axis=1)
    # air: absorption grows with f^2 and with the distance of whatever is arriving right now;
    # late arrivals have also been scattered more, so the top keeps closing through the roll
    t = np.arange(n) / SR
    r_now = (dist + 343.0 * t) / 1000.0
    fc = 2000.0 * r_now ** -0.85 * 2.0 ** (-np.minimum(t / dur, 1.5))
    y = filt.svf_tv(y, np.clip(fc, 260.0, 12000.0), 0.5, "lp")
    y *= _fade_in(n, 0.002 + 0.45 * (1.0 - tone) ** 2)
    # terrain and turbulence scatter every clap into a diffuse, dark roll
    n_ir = int(1.2 * t_rumble * SR)
    cen = np.array([45.0, 90.0, 180.0, 360.0, 720.0, 1440.0])
    lv = np.array([-2.0, 0.0, 0.0, -2.0, -6.0, -12.0])
    ir = gen.shaped_noise(n_ir, cen, lv, t_rumble * np.array([1.0, 1.0, 0.9, 0.7, 0.5, 0.35]), rng,
                          attack=0.09, channels=2)
    ir /= math.sqrt(float(np.mean(np.sum(ir * ir, axis=1)))) + 1e-12
    wet = _side_gain(fx.convolve(y, ir)[:, :n], min(1.0, 2.0 * mc["width"]))
    dry_rms = math.sqrt(float(np.mean(y * y))) + 1e-12
    wet_rms = math.sqrt(float(np.mean(wet * wet))) + 1e-12
    y = y + wet * (dry_rms / wet_rms) * db2lin(-5.0 - 4.0 * tone)
    # the recording chain gives way on the claps (microphone preamplifier, tape): 7 dB into tanh,
    # up to 11 dB for a close strike
    y = fx.saturate(y * (1.0 / (float(np.max(np.abs(y))) + 1e-12)), 7.0 + 5.0 * near, "tanh", os=2)
    y = filt.eq(y, [("hp", 24.0, 0.707)], tail=0.0)
    y = _age(y, mc["age"], seed)
    return _finish_free(_mono_low(y))


# ----------------------------------------------------------------------------- chimes

_BAR_RATIOS = np.array([1.0, 2.756, 5.404, 8.933, 13.345])      # free-free bar, bending modes


def _ring(freqs, amps, t60s, phases, n: int, step: int = 1) -> np.ndarray:
    """Sum of decaying sines at the rate SR / step; each one is computed only until it is 75 dB
    down (the last eighth of that stretch is faded), which is what makes many short modes cheap."""
    out = np.zeros(n)
    for f, a, td, ph in zip(freqs, amps, t60s, phases):
        m = min(n, int(td * 1.25 * SR / step) + 2)
        tt = np.arange(m) * (step / SR)
        seg = np.exp(tt * (-LN1000 / td)) * np.sin(TAU * f * tt + ph)
        kf = max(1, m // 8)
        seg[m - kf:] *= _rcos(kf, rise=False)
        out[:m] += a * seg
    return out


def _chimes(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Bar chimes: a run (or wind-blown scatter) over 25 inharmonic rods; ``dur`` scales the ring time."""
    rng = rng_for("sfx.chimes", seed)
    tone, motion = mc["tone"], mc["motion"]
    w = _width_gain(mc["width"])
    nbars = 25
    # 3/8" aluminium rods from 20 cm down to 10 cm: f1 = 43 / L^2 -> 1.08 .. 4.3 kHz; the key moves
    # the whole row by up to a tritone either way
    tr = _fold(st)
    length = np.linspace(0.20, 0.10, nbars)
    f1 = (43.0 / length ** 2) * 2.0 ** (tr / 12.0) * rng.uniform(0.992, 1.008, nbars)
    t_low = min(5.5, max(1.0, 1.1 * dur + 0.4))            # T60 of the longest bar's fundamental
    t60_1 = t_low * (f1 / f1[0]) ** -0.5
    n = int((t_low * 1.15 + 0.5 * dur + 0.4) * SR)
    # the fundamentals carry two thirds of the work and sit below 5.4 kHz: they are rendered at a
    # quarter (or half) of the sample rate on their own bus and interpolated once at the end
    top = float(f1.max()) * 1.004
    step = 4 if top < 5300.0 else 2 if top < 10600.0 else 1
    n_lo = filt.fast_len(n // step + 64)
    lo = np.zeros((2, n_lo))
    hi = np.zeros((2, n))
    # the run: a finger drawn along the row (motion 0.5 .. 1: slow .. quick), or the wind knocking
    # bars about in no order (motion 0); afterwards neighbours keep colliding, ever softer
    order_w = min(1.0, 2.0 * motion)
    run_g = min(2.0, max(0.25, _lerp(0.9, 0.3, max(motion, 0.5)) * dur ** 0.6))
    run = _lerp(0.8 * dur, run_g, order_w)
    down = rng.random() < 0.6
    seq = np.arange(nbars)[::-1] if down else np.arange(nbars)
    x = order_w * (np.arange(nbars) + rng.uniform(-0.35, 0.35, nbars)) / nbars \
        + (1.0 - order_w) * rng.uniform(0.0, 1.0, nbars)
    x = np.clip(x, 0.0, 1.0) ** 0.9
    x -= x.min()
    events = []                                           # (time, bar, gain)
    p_skip = _lerp(0.4, 0.07, order_w)
    for j, b in enumerate(seq):
        if j > 0 and rng.random() < p_skip:
            continue
        g = rng.uniform(0.55, 1.0)
        tt = float(x[j] * run)
        events.append((tt, int(b), g))
        for _ in range(int(rng.integers(0, 3))):          # swinging bars collide again, softer
            tt += float(rng.exponential(0.14 + 0.25 * (1.0 - motion)))
            g *= rng.uniform(0.35, 0.75)
            events.append((tt, int(np.clip(b + rng.integers(-1, 2), 0, nbars - 1)), g))
    t_first = min(e[0] for e in events)
    hard = db2lin((tone - 0.5) * 12.0)                    # brighter = harder contact
    bars: dict[int, tuple] = {}
    for te, b, g in sorted(events):
        i0 = int((te - t_first) * SR)
        if i0 >= n - 64:
            continue
        if b not in bars:
            fr = f1[b] * _BAR_RATIOS
            fr = fr[fr < 20000.0]
            m = len(fr)
            # the two polarisations of a round rod are never quite degenerate: every partial is a
            # slowly beating pair 0.05-0.3 % apart; the pair is spread a little across the stereo
            # image, so the beating also moves
            split = 1.0 + rng.uniform(0.0005, 0.003, m)
            a = np.array([1.0, 0.85, 0.6, 0.4, 0.25])[:m] * rng.uniform(0.6, 1.1, m) * hard ** np.arange(m)
            a /= math.sqrt(float(np.sum(a * a)))
            mix = rng.uniform(0.3, 0.7, m)
            td = t60_1[b] * (fr / fr[0]) ** -0.8
            td2 = td * rng.uniform(0.8, 1.0, m)
            pa, pb = rng.uniform(0.0, TAU, m), rng.uniform(0.0, TAU, m)
            pan = float(np.clip((b / (nbars - 1.0) - 0.5) * 1.5 + rng.uniform(-0.25, 0.25), -1.0, 1.0)) * w
            aa = (min(1.0, max(-1.0, pan + 0.45 * w)) + 1.0) * (math.pi * 0.25)
            ab = (min(1.0, max(-1.0, pan - 0.45 * w)) + 1.0) * (math.pi * 0.25)
            pair = []
            for sl, nn, st in ((slice(0, 1), n_lo, step), (slice(1, m), n, 1)):
                ra = _ring(fr[sl], (a * mix)[sl], td[sl], pa[sl], nn, st)
                rb = _ring((fr * split)[sl], (a * (1.0 - mix))[sl], td2[sl], pb[sl], nn, st)
                ln = int(min(nn, float(np.max(td[sl], initial=0.001)) * 1.25 * SR / st + 2))
                sig = np.stack([math.cos(aa) * ra[:ln] + math.cos(ab) * rb[:ln],
                                math.sin(aa) * ra[:ln] + math.sin(ab) * rb[:ln]])
                k = min(ln, max(2, 24 // st))
                sig[:, :k] *= _rcos(k)
                pair.append(sig)
            bars[b] = (pair[0], pair[1], (pan + 1.0) * (math.pi * 0.25))
        t_lo, t_hi, ang = bars[b]
        j0 = i0 // step
        seg = t_lo[:, :n_lo - j0]
        lo[:, j0:j0 + seg.shape[1]] += g * seg
        seg = t_hi[:, :n - i0]
        hi[:, i0:i0 + seg.shape[1]] += g * seg
        # contact tick: half a millisecond of bright noise
        kt = 40
        tick = rng.standard_normal(kt) * np.exp(-np.arange(kt) / 8.0) * (0.12 * g)
        hi[0, i0:i0 + kt] += tick * math.cos(ang)
        hi[1, i0:i0 + kt] += tick * math.sin(ang)
    if step > 1:                                          # band-limited interpolation of the low bus
        spec = np.fft.rfft(lo, n_lo, axis=1)
        full = np.zeros((2, n_lo * step // 2 + 1), dtype=np.complex128)
        full[:, :spec.shape[1]] = spec
        full[:, spec.shape[1] - 1] *= 0.5
        out = hi + np.fft.irfft(full, n_lo * step, axis=1)[:, :n] * step
    else:
        out = hi + lo[:, :n]
    out = filt.eq(out, [("hp", 500.0, 0.707)], tail=0.0)
    out = _age(out, mc["age"], seed)
    return _finish_free(_mono_low(out))


# ----------------------------------------------------------------------------- sonar

def _sonar(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Submarine ping with four returns; T60 = dur / 2."""
    rng = rng_for("sfx.sonar", seed)
    f0 = _key_hz(st, 80.0)                                        # the tonic in G#5 .. G6 (C6 = 1046.5 Hz in C)
    t60 = min(1.6, max(0.25, 0.5 * dur))
    t_rev = 0.9 * dur + 0.3
    n = int((dur + 1.1 * t_rev) * SR)
    t = np.arange(n) / SR
    w = _width_gain(mc["width"])
    d = (1.0 + 4.0 * mc["detune"]) / 1200.0                       # cents each side: 3 at detune 0.5
    gs = 0.35 * min(1.0, 2.0 * w)                                 # level of the detuned pair, 9 dB under the tone
    y = np.zeros((2, n))

    def ping(t0: float, f: float, gain: float, attack: float, decay: float, pan: float, det: float):
        """A decaying tone: in the centre of its own image the tone itself, and under it one voice
        ``det`` octaves sharp on the left and one as flat on the right. The channels differ, yet
        the mono sum only breathes by +-3 dB and never cancels."""
        i0 = int(t0 * SR)
        if i0 >= n - 8:
            return
        tt = t[:n - i0]
        env = np.exp(-tt * (LN1000 / decay))
        ka = max(2, int(attack * SR))
        env[:ka] *= _rcos(ka)[:len(env[:ka])]
        ang = (pan * w + 1.0) * (math.pi * 0.25)
        env *= gain * math.sqrt(2.0) / (1.0 + gs)
        c = np.sin(TAU * f * tt)
        y[0, i0:] += math.cos(ang) * env * (c + gs * np.sin(TAU * f * 2.0 ** det * tt))
        y[1, i0:] += math.sin(ang) * env * (c + gs * np.sin(TAU * f * 2.0 ** -det * tt))

    # the ping: transducer rings up in 2.5 ms, then decays; two inharmonic shell partials colour
    # the first 40 ms
    ping(0.0, f0, 1.0, 0.0025, t60, 0.0, d)
    ping(0.0, f0 * 2.756, 0.07 * (0.5 + mc["tone"]), 0.001, 0.05, 0.0, d)
    ping(0.0, f0 * 5.404, 0.03 * (0.5 + mc["tone"]), 0.001, 0.03, 0.0, d)
    # returns: a few discrete echoes, later ones weaker, softer-edged, Doppler-shifted, off-centre
    side = 1.0 if rng.random() < 0.5 else -1.0
    for j, (frac, gdb) in enumerate(((0.19, -10.0), (0.33, -15.0), (0.52, -20.0), (0.74, -26.0))):
        t0 = frac * dur * rng.uniform(0.93, 1.07)
        dop = rng.uniform(-0.0035, 0.0035)
        ping(t0, f0 * (1.0 + dop), db2lin(gdb + rng.uniform(-2.0, 2.0)), 0.006 + 0.006 * j, t60 * (1.0 + 0.15 * j),
             side * (0.75 if j % 2 == 0 else -0.6), d)
    # volume reverberation: the sea answers at the ping's own frequency, a narrow band of noise
    nz = filt.svf_tv(_ms_noise(n, rng, 1.0), f0, 30.0, "bpn")
    nz *= (1.0 - np.exp(-t / 0.05)) * np.exp(-t * (LN1000 / t_rev))
    nz /= float(np.max(np.abs(nz))) + 1e-12
    y = y + _width_mix(nz, mc["width"]) * (0.11 * (0.5 + mc["motion"]))
    y = _age(y, mc["age"], seed)
    return _finish_free(_mono_low(y))


# ----------------------------------------------------------------------------- birds

def _glide(n: int, f0: float, f1: float, bend: float = 1.0) -> np.ndarray:
    """Pitch glide f0 -> f1 over n samples, straight in log frequency for ``bend`` 1; below 1 it
    moves fast at first and levels out, above 1 it starts slowly and accelerates."""
    u = (np.arange(n) + 0.5) / max(n, 1)
    return f0 * (f1 / f0) ** (u ** bend)


def _syllable(f: np.ndarray, rng: np.random.Generator, f_res: float, h2: float = 0.03, h3: float = 0.012,
              attack: float = 0.004, release: float = 0.012, am: np.ndarray | None = None) -> np.ndarray:
    """One syllable from the syrinx: a tone whose pitch follows ``f`` (Hz per sample).

    A songbird's vocal tract tracks the fundamental and filters the overtones away, so the voice
    is nearly sinusoidal: 2nd and 3rd harmonic at ``h2`` / ``h3`` (-30 / -38 dB), faded out where
    they would pass 20 kHz. Pitch jitter 0.2 % rms; the loudness follows the pitch (4.5 dB per
    octave away from the tract resonance ``f_res``) and flutters by a few per cent; 3-8 ms onset,
    slower offset; ``am`` is an optional extra amplitude curve.
    """
    n = len(f)
    f = f * (1.0 + 0.0035 * _smooth_rand(n, rng, 90.0))
    ph = gen.phase_of(f, n, rng.uniform(0.0, TAU))
    y = np.sin(ph)
    y += (h2 * np.clip((20000.0 - 2.0 * f) / 2000.0, 0.0, 1.0)) * np.sin(2.0 * ph)
    y += (h3 * np.clip((20000.0 - 3.0 * f) / 2000.0, 0.0, 1.0)) * np.sin(3.0 * ph)
    env = db2lin(-4.5 * np.abs(np.log2(f / f_res))) * (1.0 + 0.07 * _smooth_rand(n, rng, 45.0))
    ka = min(n // 2, max(8, int(attack * SR)))
    kr = min(n - ka, max(8, int(release * SR)))
    env[:ka] *= _rcos(ka)
    env[n - kr:] *= _rcos(kr, rise=False)
    if am is not None:
        env = env * am
    return y * env


_BIRD_SLURS = ("tew", "wheet", "arch")


def _bird_shape(kind: str, rng: np.random.Generator) -> dict:
    """Draw one syllable type of this bird's repertoire (frequencies in Hz at register 1)."""
    u = rng.uniform
    if kind == "tew":            # down-slur: a quick fall that levels out
        return dict(kind=kind, dur=u(0.06, 0.14), f=(u(4600.0, 6000.0), u(2800.0, 3700.0)), bend=u(0.45, 0.8),
                    h2=u(0.015, 0.05))
    if kind == "wheet":          # up-slur that accelerates
        return dict(kind=kind, dur=u(0.05, 0.12), f=(u(2500.0, 3300.0), u(4500.0, 6400.0)), bend=u(1.3, 2.2),
                    h2=u(0.015, 0.05))
    if kind == "arch":           # chevron: up, over the top, down
        return dict(kind=kind, dur=u(0.045, 0.09), f=(u(3000.0, 3600.0), u(4800.0, 6200.0), u(2900.0, 3800.0)),
                    split=u(0.3, 0.5), h2=u(0.02, 0.06))
    if kind == "whistle":        # held clear note that sags, often with a hook into it
        return dict(kind=kind, dur=u(0.12, 0.3), f=(u(3000.0, 4600.0),), sag=u(0.01, 0.04),
                    hook=u(0.08, 0.22) * float(rng.choice((-1.0, 1.0))) * float(rng.random() < 0.6),
                    trem=u(0.0, 0.25), trem_hz=u(9.0, 16.0), h2=u(0.008, 0.03))
    if kind == "warble":         # whistle with a fast, deep vibrato (the syrinx muscles manage 20-40 Hz)
        return dict(kind=kind, dur=u(0.12, 0.26), f=(u(3400.0, 5000.0),), rate=u(22.0, 38.0), dep=u(0.06, 0.13),
                    h2=u(0.02, 0.05))
    if kind == "buzz":           # the tone chopped and bent 90-190 times a second: dense sidebands
        return dict(kind=kind, dur=u(0.09, 0.22), f=(u(3800.0, 5600.0),), rate=u(90.0, 190.0), dep=u(0.03, 0.07),
                    slide=u(-0.08, 0.05), sharp=u(0.7, 1.6), h2=u(0.04, 0.1))
    # chip: a short steep note for trills, in four contours (down, up, peak, dip)
    return dict(kind="chip", dur=u(0.018, 0.05), f=(u(5200.0, 7400.0), u(2900.0, 4300.0)), bend=u(0.5, 1.6),
                split=u(0.3, 0.6), contour=int(rng.integers(0, 4)), h2=u(0.02, 0.07))


def _bird_note(sh: dict, reg: float, rng: np.random.Generator, scale: float = 1.0,
               stretch: float = 1.0) -> np.ndarray:
    """One rendition of a syllable type; no two are quite alike (length +-5 %, pitches +-1 %)."""
    n = max(96, int(sh["dur"] * stretch * rng.uniform(0.95, 1.05) * SR))
    j = rng.uniform(0.99, 1.01, 3)
    f, kind = sh["f"], sh["kind"]
    t = np.arange(n) / SR
    u = (np.arange(n) + 0.5) / n
    am = None
    attack, release, h3 = 0.004, 0.012, 0.012
    if kind in ("tew", "wheet"):
        fr = _glide(n, f[0] * j[0], f[1] * j[1], sh["bend"])
    elif kind == "arch":
        k = max(1, int(n * sh["split"]))
        fr = np.concatenate([_glide(k, f[0] * j[0], f[1] * j[1], 0.6), _glide(n - k, f[1] * j[1], f[2] * j[2], 1.6)])
    elif kind == "whistle":
        fr = f[0] * j[0] * (1.0 - sh["sag"] * u) * (1.0 + sh["hook"] * np.exp(-t / 0.012))
        am = (1.0 - sh["trem"] * (0.5 - 0.5 * np.cos(TAU * sh["trem_hz"] * t))) * (1.0 - 0.45 * u * u)
        attack, release, h3 = 0.008, 0.03, 0.006
    elif kind == "warble":
        rate = sh["rate"] * (1.0 + rng.uniform(-0.15, 0.15) * (u - 0.5))
        vib = np.sin(np.cumsum(rate) * (TAU / SR) + rng.uniform(0.0, TAU))
        fr = f[0] * j[0] * (1.0 + sh["dep"] * (0.55 + 0.45 * u) * vib) * (1.0 - 0.05 * u)
        am = 1.0 - 0.35 * (0.5 - 0.5 * vib)                       # the low half of each cycle is softer
    elif kind == "buzz":
        rate = sh["rate"] * (1.0 + rng.uniform(-0.15, 0.15) * u)
        ph = np.cumsum(rate) * (TAU / SR)
        fr = f[0] * j[0] * (1.0 + sh["dep"] * np.sin(ph)) * (1.0 + sh["slide"] * u)
        am = 0.25 + 0.75 * (0.5 + 0.5 * np.cos(ph + 1.0)) ** sh["sharp"]
        h3 = 0.03
    else:
        hi, lo = f[0] * j[0], f[1] * j[1]
        k = max(1, int(n * sh["split"]))
        c = sh["contour"]
        if c == 0:
            fr = _glide(n, hi, lo, sh["bend"])
        elif c == 1:
            fr = _glide(n, lo, hi, sh["bend"])
        elif c == 2:
            fr = np.concatenate([_glide(k, lo, hi, 0.7), _glide(n - k, hi, lo * 1.1, 1.4)])
        else:
            fr = np.concatenate([_glide(k, hi, lo, 0.7), _glide(n - k, lo, hi * 0.85, 1.4)])
        attack, release = 0.003, 0.007
    return _syllable(fr * (reg * scale), rng, 4200.0 * reg, sh["h2"], h3, attack, release, am)


def _birds(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """One songbird singing its song for about ``dur`` seconds (the song type is the seed's)."""
    rng = rng_for("sfx.birds", seed)
    tone, motion = mc["tone"], mc["motion"]
    reg = 2.0 ** ((_fold(st) + (tone - 0.5) * 8.0) / 12.0)

    def figure(shapes, count=1, gap=0.0, period=0.0, accel=0.0, drift=0.0, swell=0.0, level=1.0):
        return dict(sh=shapes, count=count, gap=gap, period=period, accel=accel, drift=drift, swell=swell,
                    level=level, after=rng.uniform(0.04, 0.11))

    # the song type: a few introductory notes, one or two figures, an ending
    song = [figure([_bird_shape(str(rng.choice(("whistle", "tew", "wheet"))), rng)], int(rng.integers(2, 5)),
                   gap=rng.uniform(0.07, 0.13), drift=rng.uniform(-0.008, 0.008), swell=3.0, level=0.85)]
    middle = [str(k) for k in rng.choice(("trill", "couplet", "buzz", "warble", "trill"), int(rng.integers(1, 3)),
                                         replace=False)]
    for kind in middle + ["flourish" if rng.random() < 0.75 else "trill"]:
        if kind == "trill":            # one chip repeated 9-21 times a second, speeding up or drifting
            song.append(figure([_bird_shape("chip", rng)], max(3, int(rng.integers(4, 10) * (0.6 + 0.8 * motion))),
                               period=1.0 / rng.uniform(9.0, 21.0), accel=rng.uniform(-0.02, 0.06),
                               drift=rng.uniform(-0.012, 0.006), swell=5.0))
        elif kind == "couplet":        # two notes in alternation ("tee-yer, tee-yer")
            song.append(figure([_bird_shape("tew", rng), _bird_shape(str(rng.choice(("wheet", "arch"))), rng)],
                               2 * int(rng.integers(2, 4)), gap=rng.uniform(0.02, 0.05), swell=2.0, level=0.95))
        elif kind == "flourish":       # two or three different slurs run together
            shapes = [_bird_shape(str(k), rng) for k in rng.permutation(_BIRD_SLURS)[:int(rng.integers(2, 4))]]
            song.append(figure(shapes, len(shapes), gap=rng.uniform(0.015, 0.05), level=0.95))
        else:                          # a single buzz or warble
            song.append(figure([_bird_shape(kind, rng)], level=0.88))
    # the performance: the bird sings the song, listens, and sings it again a little differently
    notes: list[tuple[float, np.ndarray]] = []
    t = 0.0
    again = False
    while True:
        tempo = rng.uniform(0.96, 1.04)
        for fg in song:
            count, period, sc = fg["count"], fg["period"], 1.0
            if again and count > 2 and len(fg["sh"]) == 1:
                count += int(rng.integers(-1, 2))               # a note more or less this time
            for j in range(count):
                sh = fg["sh"][j % len(fg["sh"])]
                g = fg["level"] * db2lin(-fg["swell"] * max(0.0, 1.0 - j / max(1.0, 0.5 * count))) \
                    * rng.uniform(0.88, 1.0)
                if period > 0.0:
                    sig = _bird_note(sh, reg, rng, sc, min(1.0, period / (sh["dur"] * 1.25)))
                    step = max(len(sig) / SR + 0.004, period * tempo * rng.uniform(0.96, 1.04))
                    period /= 1.0 + fg["accel"]
                else:
                    sig = _bird_note(sh, reg, rng, sc)
                    step = len(sig) / SR + fg["gap"] * tempo * rng.uniform(0.85, 1.15)
                notes.append((t, sig * g))
                t += step
                sc *= 1.0 + fg["drift"]
                if t > dur + 0.05:
                    break
            t += fg["after"] * rng.uniform(0.8, 1.25)
            if t > dur:
                break
        again = True
        t += rng.uniform(0.7, 1.6) * (1.3 - 0.6 * motion)
        if t > dur - 0.35:
            break
    n = int((max(tt + len(sg) / SR for tt, sg in notes) + 0.9) * SR)
    m = np.zeros(n)
    for tt, sg in notes:
        i0 = int(tt * SR)
        m[i0:i0 + len(sg)] += sg
    # beak, and a few metres of air and leaves
    m = filt.eq(m, [("hp", 1200.0, 0.7), ("lp", 12000.0, 0.7), ("hs", 7000.0, -3.0)], tail=0.0)
    # perched off-centre
    w = _width_gain(mc["width"])
    pan = rng.uniform(0.25, 0.6) * (1.0 if rng.random() < 0.5 else -1.0) * w
    ang = (pan + 1.0) * (math.pi * 0.25)
    y = np.stack([m * math.cos(ang), m * math.sin(ang)]) * math.sqrt(2.0)
    # the wood answers: trunks and leaves scatter every note into a short diffuse haze, 19 dB down
    ir = gen.shaped_noise(int(0.75 * SR), np.array([1500.0, 3000.0, 6000.0]), np.array([-3.0, 0.0, -5.0]),
                          np.array([0.6, 0.5, 0.3]), rng, attack=0.02, channels=2)
    ir[:, :int(0.012 * SR)] = 0.0
    ir /= math.sqrt(float(np.mean(np.sum(ir * ir, axis=1)))) + 1e-12
    haze = _side_gain(fx.convolve(np.stack([m, m]), ir)[:, :n], min(1.0, 2.0 * mc["width"]))
    y = y + haze * db2lin(-19.0)
    y = _age(y, mc["age"], seed)
    return _finish_free(_mono_low(y), thresh_db=-60.0)


# ----------------------------------------------------------------------------- water drops

def _bubble(f0: float, n: int, xi: float) -> np.ndarray:
    """An air bubble ringing in water (van den Doel 2005): frequency f0 (Minnaert: 3.26 / radius),
    damping d = 0.043 f0 + 0.0014 f0^1.5 per second, pitch rising as f0 (1 + xi d t)."""
    t = np.arange(n) / SR
    d = 0.043 * f0 + 0.0014 * f0 ** 1.5
    y = np.sin(TAU * f0 * (t + 0.5 * xi * d * t * t)) * np.exp(-d * t)
    k = min(n, 14)
    y[:k] *= _rcos(k)
    return y


def _drops(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Water drops in a cave; drops start during the first ``dur`` seconds."""
    rng = rng_for("sfx.drops", seed)
    tone = mc["tone"]
    reg = 2.0 ** ((_fold(st) + (tone - 0.5) * 10.0) / 12.0)
    # two drip points with their own drop size and period; the first drop falls at t = 0
    srcs = []
    for j in range(2):
        srcs.append(dict(f=rng.uniform(750.0, 1250.0) * (1.0 if j == 0 else rng.uniform(1.35, 1.9)) * reg,
                         period=rng.uniform(0.55, 0.95) * (1.0 if j == 0 else rng.uniform(1.2, 1.7)),
                         t0=0.0 if j == 0 else rng.uniform(0.2, 0.5), pan=rng.uniform(0.2, 0.8) * (-1.0) ** j))
    t_rev = 1.4
    n = int((dur + 1.1 * t_rev + 0.3) * SR)
    dry = np.zeros((2, n))
    w = _width_gain(mc["width"])
    for sdef in srcs:
        tt = sdef["t0"]
        while tt < dur:
            i0 = int(tt * SR)
            g = rng.uniform(0.5, 1.0)
            f0 = sdef["f"] * rng.uniform(0.94, 1.06)
            ev = np.zeros(int(0.5 * SR))
            # impact tick, then the entrained bubble 8-25 ms later, sometimes a smaller second one
            kt = 30
            ev[:kt] += rng.standard_normal(kt) * np.exp(-np.arange(kt) / 6.0) * 0.06
            b0 = int(rng.uniform(0.008, 0.025) * SR)
            nb = int(min(len(ev) - b0, 9.0 / (0.043 * f0 + 0.0014 * f0 ** 1.5) * SR))
            ev[b0:b0 + nb] += _bubble(f0, nb, rng.uniform(0.06, 0.2))
            if rng.random() < 0.55:
                b1 = b0 + int(rng.uniform(0.02, 0.07) * SR)
                f1 = f0 * rng.uniform(1.4, 2.3)
                nb1 = int(min(len(ev) - b1, 9.0 / (0.043 * f1 + 0.0014 * f1 ** 1.5) * SR))
                ev[b1:b1 + nb1] += _bubble(f1, nb1, rng.uniform(0.06, 0.2)) * rng.uniform(0.25, 0.5)
            ang = (sdef["pan"] * w + 1.0) * (math.pi * 0.25)
            seg = ev[:n - i0] * g
            dry[0, i0:i0 + len(seg)] += seg * math.cos(ang) * math.sqrt(2.0)
            dry[1, i0:i0 + len(seg)] += seg * math.sin(ang) * math.sqrt(2.0)
            tt += sdef["period"] * rng.uniform(0.9, 1.1)
    # the cave: a handful of wall reflections and a dark diffuse tail (it belongs to the sound:
    # a drop without its chamber is just a blip)
    n_ir = int(1.15 * t_rev * SR)
    ir = gen.shaped_noise(n_ir, np.array([350.0, 700.0, 1400.0, 2800.0, 5600.0]),
                          np.array([-2.0, 0.0, 0.0, -3.0, -9.0]), t_rev * np.array([1.0, 1.0, 0.85, 0.6, 0.35]),
                          rng, attack=0.03, channels=2)
    ir /= math.sqrt(float(np.mean(np.sum(ir * ir, axis=1)))) + 1e-12
    ir *= db2lin(-9.0)
    for _ in range(6):
        k = int(rng.uniform(0.017, 0.13) * SR)
        gl, gr = rng.uniform(0.0, 1.0, 2)
        ir[0, k] += 0.45 * gl * rng.choice((-1.0, 1.0))
        ir[1, k] += 0.45 * gr * rng.choice((-1.0, 1.0))
    wet = _side_gain(fx.convolve(dry, ir)[:, :n], min(1.0, 2.0 * mc["width"]))
    wet = filt.eq(wet, [("lp", 6500.0, 0.7), ("hp", 250.0, 0.7)], tail=0.0)
    y = dry + wet * (0.55 * (0.4 + 1.2 * mc["air"]))
    y = _age(y, mc["age"], seed)
    return _finish_free(_mono_low(y), thresh_db=-60.0)


# ----------------------------------------------------------------------------- noise fill

def _noisefill(dur: float, seed: int, mc: dict, st: float) -> np.ndarray:
    """Snare-roll-like run of noise strokes filling ``dur`` (the last stroke rings past it)."""
    rng = rng_for("sfx.noisefill", seed)
    tone, motion = mc["tone"], mc["motion"]
    # strokes: the count that comes closest to 32nd notes at jungle tempo (44 ms apart)
    cands = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48])
    cnt = int(cands[np.argmin(np.abs(np.log(cands * 0.044 / dur)))])
    xk = np.arange(cnt) / cnt
    accel = max(0.0, 2.0 * motion - 1.0)                    # above 0.5 the roll tightens towards the bar line
    tk = dur * xk ** (1.0 / (1.0 + 0.9 * accel))
    gaps = np.diff(np.concatenate([tk, [dur]]))
    depth = 4.0 + 14.0 * motion                             # crescendo in dB over the fill
    n = int((dur + 0.14) * SR)
    y = np.zeros((2, n))
    tr = _fold(st)                                          # the shell follows the key, within a tritone
    fc = _tri(2200.0, 3600.0, 5500.0, tone) * 2.0 ** (tr / 24.0)
    w = _width_gain(mc["width"])
    for j in range(cnt):
        i0 = int(round(tk[j] * SR))
        ln = int(min(n - i0, 0.16 * SR))
        tt = np.arange(ln) / SR
        t60 = min(0.095, max(0.03, 2.4 * gaps[j]))
        right = j % 2 == 0                                   # hand to hand: the left is softer and duller
        g = db2lin(-depth * (1.0 - xk[j]) ** 1.2) * (1.0 if right else 0.84) * rng.uniform(0.92, 1.0)
        nz = rng.standard_normal((2, ln))
        cs = 0.27 * w                                        # narrow: drums sit in the middle
        nz = np.stack([nz[0] + cs * nz[1], nz[0] - cs * nz[1]])
        up = 1.0 + 0.25 * xk[j]                              # the pitch creeps up with the crescendo
        nz = filt.eq(nz, [("bp", fc * up * (1.0 if right else 0.93), 0.9), ("hp", 700.0, 0.7),
                          ("hs", 7000.0, 3.0)], tail=0.0)
        nz *= np.exp(-tt * (LN1000 / t60))
        ka = min(30, ln)
        nz[:, :ka] *= _rcos(ka)
        nz /= float(np.max(np.abs(nz))) + 1e-12
        body = np.sin(TAU * 196.0 * 2.0 ** (tr / 12.0) * up * tt * (1.0 + 0.3 * np.exp(-tt / 0.006))) \
            * np.exp(-tt * (LN1000 / 0.07))
        ang = ((0.16 if right else -0.16) * w + 1.0) * (math.pi * 0.25)
        pan = np.array([[math.cos(ang)], [math.sin(ang)]]) * math.sqrt(2.0)
        y[:, i0:i0 + ln] += (nz + 0.3 * body) * pan * g
    y = fx.saturate(y * (0.6 / (float(np.max(np.abs(y))) + 1e-12)), 5.0, "tanh", os=2)
    y = filt.eq(y, [("hp", 150.0, 0.6), ("hp", 150.0, 0.9)], tail=0.0)
    y = _age(y, mc["age"], seed)
    return _finish_free(_mono_low(y), thresh_db=-60.0)


# ----------------------------------------------------------------------------- dispatcher

_DEFAULTS = {
    "riser": dict(tone=0.5, motion=0.5, air=0.5, width=0.5, age=0.0),
    "tone_riser": dict(tone=0.5, motion=0.5, air=0.5, detune=0.5, width=0.5, age=0.0),
    "sweep": dict(tone=0.5, motion=0.5, air=0.5, drive=0.5, detune=0.5, width=0.5, age=0.0),
    "downer": dict(tone=0.5, motion=0.5, air=0.5, width=0.5, age=0.0),
    "whoosh": dict(tone=0.5, motion=0.5, width=0.5, age=0.0),
    "revcym": dict(tone=0.5, motion=0.5, width=0.5, age=0.0),
    "impact": dict(tone=0.5, drive=0.5, width=0.5, age=0.0),
    "subdrop": dict(motion=0.5, drive=0.5, age=0.0),
    "thunder": dict(tone=0.5, width=0.5, age=0.0),
    "chimes": dict(tone=0.5, motion=0.5, width=0.5, age=0.0),
    "sonar": dict(tone=0.5, motion=0.5, detune=0.5, width=0.5, age=0.0),
    "birds": dict(tone=0.5, motion=0.5, width=0.5, age=0.0),
    "drops": dict(tone=0.5, air=0.5, width=0.5, age=0.0),
    "noisefill": dict(tone=0.5, motion=0.5, width=0.5, age=0.0),
}

_DUR = {            # kind: (min, max) seconds; timed shots get a wide range so that `dur` is honoured
    "riser": (0.05, 32.0),
    "tone_riser": (0.05, 32.0),
    "sweep": (0.05, 32.0),
    "downer": (0.25, 16.0),
    "whoosh": (0.05, 8.0),
    "revcym": (0.05, 32.0),
    "impact": (0.3, 8.0),
    "subdrop": (0.2, 8.0),
    "thunder": (1.0, 12.0),
    "chimes": (0.5, 6.0),
    "sonar": (0.3, 6.0),
    "birds": (0.3, 8.0),
    "drops": (0.3, 12.0),
    "noisefill": (0.04, 2.0),
}

_BUILDERS = {
    "riser": _riser,
    "tone_riser": _tone_riser,
    "sweep": _sweep,
    "downer": _downer,
    "whoosh": _whoosh,
    "revcym": _revcym,
    "impact": _impact,
    "subdrop": _subdrop,
    "thunder": _thunder,
    "chimes": _chimes,
    "sonar": _sonar,
    "birds": _birds,
    "drops": _drops,
    "noisefill": _noisefill,
}


TIMED = ("riser", "tone_riser", "sweep", "revcym", "whoosh")      # climax on round(dur * SR)

# Loudness of the shots that a set plays in takes, as a loudness meter hears their loudest 400 ms
# (K-weighted, ITU-R BS.1770), in LUFS of the shot as it comes out. Scaled to the same peak, two takes of a
# riser differ by up to 4 dB there and two impacts by 2 (their noise peaks and their tremolo strokes fall
# differently), so a drop would land on a weaker riser than the one before for no reason. The levels are
# what the takes gave on average at -6 dBFS peak, so the kinds keep their place in the mix. The tone riser
# takes the riser's place in every third build: at the same peak it came out 3 dB over it, so it lands at
# the riser's level. Sub drops (whose takes differ by design) and the sounds of nature keep the peak.
LEVEL_LUFS = {"riser": -13.0, "tone_riser": -13.0, "revcym": -17.7, "impact": -19.8}
_K_WEIGHTING = (("hs", 1681.97, 3.99984, 0.7071752), ("hp", 38.135, 0.5003))


def _loudest_400ms(y: np.ndarray) -> float:
    """K-weighted loudness of the loudest 400 ms of a (2, n) shot, LUFS (-inf for silence)."""
    n = y.shape[1]
    m = n + int(0.25 * SR)                       # room for the filters' ring, so that nothing wraps around
    h = filt.response(np.fft.rfftfreq(m, 1.0 / SR), _K_WEIGHTING)
    k = np.fft.irfft(np.fft.rfft(np.asarray(y, dtype=np.float64), m, axis=1) * h, m, axis=1)
    c = np.concatenate([[0.0], np.cumsum(np.sum(k * k, axis=0))])
    w = int(0.4 * SR)
    p = float(np.max(c[w:] - c[:-w])) / w if m > w else float(c[-1]) / w
    return -0.691 + 10.0 * math.log10(p) if p > 1e-20 else -math.inf


_NOTES = {   # kind: (what `tune` does; the pitch names are for tune = 0, the key of C), one-line description)
    "riser": ("the faint tone lands on the tonic, folded into A3..G#4 (C4)",
              "noise build-up whose top end gains 33 dB, ends on the bar line; tone 0 = dull, no pitched tone"),
    "tone_riser": ("starts on the tonic, folded into A4..G#5 (C5), rises 5-9 semitones (to the fifth at motion 0.5)",
                   "modest pitched rise, linear in Hz"),
    "sweep": ("drone root = the tonic, folded into A2..G#3 (C3)",
              "resonant filter sweep 0.4 -> 16 kHz over a harmonic drone"),
    "downer": ("the tone falls from the tonic, folded into A3..G#4 (C4)",
               "the riser mirrored: falling noise and tone after a drop"),
    "revcym": ("ignored", "reversed crash cymbal swelling into the bar line"),
    "impact": ("sub thud on the tonic if it lies in E1..A#1 (41-58 Hz), else on its fifth (in C: G1)",
               "sub thud, boom, bright crack and a long dark tail"),
    "subdrop": ("lands on the tonic if it lies in C1..F#1 (33-46 Hz), else on its fifth (in C: C1)",
                "sine falling about 21 semitones to its bottom note over dur, mono"),
    "thunder": ("ignored", "thunder: claps, peals and roll; tone = closeness (far rumble .. close crack)"),
    "chimes": ("moves the row of bars with the key, within a tritone either way",
               "bar chimes / wind chimes, 25 aluminium rods"),
    "sonar": ("the tonic, folded into G#5..G6 (C6; 0.83-1.57 kHz)", "submarine ping with four returns"),
    "whoosh": ("ignored", "short band-swept noise pass ending on the bar line"),
    "birds": ("moves the register with the key, within a tritone either way",
              "one songbird singing its song: whistles, slurs, trills, buzzes"),
    "drops": ("moves the register with the key, within a tritone either way", "sparse water drops in a cave"),
    "noisefill": ("shell on the fifth (G3 = 196 Hz), moving with the key within a tritone",
                  "snare-roll-like run of noise strokes for fills"),
}


def shot(kind: str = "riser", dur: float = 2.0, seed: int = 0, macro: dict | None = None,
         tune: float = 0.0) -> np.ndarray:
    """One effect shot, float32 (2, n), sample peak -6 dBFS (the kinds in ``LEVEL_LUFS``: that loudness).

    ``kind`` is one of ``SHOTS`` (anything else gives a riser). For the kinds in ``TIMED`` the
    climax is exactly on sample ``round(dur * SR)`` and 25 ms of fade follow; the others start at
    t = 0 and ring out naturally (see the module docstring for what ``dur`` means to each).
    ``tune`` is the key in cents above C (100 per semitone; any value, only the pitch class
    counts); ``macro`` is a dict of 0..1 values (``INFO[kind]["macros"]``).
    """
    if not isinstance(kind, str) or kind not in _BUILDERS:
        kind = "riser"
    lo, hi = _DUR[kind]
    d = _num(dur, 2.0, lo, hi)
    try:
        sd = int(seed)
    except (TypeError, ValueError, OverflowError):
        sd = 0
    st = _num(tune, 0.0, -120000.0, 120000.0) / 100.0       # the builders take the key in semitones above C
    y = _BUILDERS[kind](d, sd, _macros(macro, _DEFAULTS[kind]), st)
    if kind in LEVEL_LUFS:
        lv = _loudest_400ms(y)
        if math.isfinite(lv):
            y = (y * db2lin(LEVEL_LUFS[kind] - lv)).astype(np.float32)
    return y


INFO: dict[str, dict] = {
    k: {"timed": k in TIMED, "dur": list(_DUR[k]), "tune": _NOTES[k][0], "macros": dict(_DEFAULTS[k]),
        "desc": _NOTES[k][1]}
    for k in SHOTS
}


# ----------------------------------------------------------------------------- sound sheet

_SHEET = (      # (kind, label, dur, macro, tune in cents, seed)
    ("riser", "2bars_default", 2 * _BAR, {}, 0.0, 1),
    ("riser", "4bars_dark_no_tremolo", 4 * _BAR, {"tone": 0.2, "motion": 0.0}, 0.0, 2),
    ("riser", "8bars_in_A", 8 * _BAR, {}, 900.0, 4),
    ("riser", "1bar_bright_tremolo_no_tone", _BAR, {"tone": 0.9, "motion": 1.0, "air": 1.0}, 0.0, 3),
    ("tone_riser", "2p6s_default", 2.6, {}, 0.0, 1),
    ("tone_riser", "2bars_in_A_rich_wide", 2 * _BAR, {"tone": 0.9, "detune": 1.0, "width": 1.0}, 900.0, 2),
    ("tone_riser", "4bars_in_F", 4 * _BAR, {}, 500.0, 3),
    ("sweep", "2p3s_default", 2.3, {}, 0.0, 1),
    ("sweep", "1bar_noisy_driven", _BAR, {"air": 1.0, "drive": 1.0}, 0.0, 2),
    ("sweep", "2bars_narrow_range_in_F", 2 * _BAR, {"motion": 0.0, "air": 0.0}, 500.0, 3),
    ("downer", "2bars_default", 2 * _BAR, {}, 0.0, 1),
    ("downer", "1bar_deep_fall", _BAR, {"motion": 1.0, "air": 0.2}, 0.0, 2),
    ("revcym", "2bars_less_a_16th", 2 * _BAR * 31 / 32, {}, 0.0, 1),
    ("revcym", "1bar_less_a_16th_bright", _BAR * 15 / 16, {"tone": 0.8}, 0.0, 2),
    ("revcym", "1beat_dark", _BAR / 4, {"tone": 0.2}, 0.0, 3),
    ("impact", "2s_default", 2.0, {}, 0.0, 1),
    ("impact", "4s_dark_clean", 4.0, {"tone": 0.15, "drive": 0.0}, 0.0, 2),
    ("impact", "1s_bright_driven_in_D", 1.0, {"tone": 0.9, "drive": 1.0}, 200.0, 3),
    ("subdrop", "1bar_default", _BAR, {}, 0.0, 1),
    ("subdrop", "2bars_deep_in_Eb", 2 * _BAR, {"motion": 1.0}, 300.0, 1),
    ("thunder", "5s_default", 5.0, {}, 0.0, 1),
    ("thunder", "5s_far", 5.0, {"tone": 0.0}, 0.0, 2),
    ("thunder", "3s_close_strike", 3.0, {"tone": 1.0}, 0.0, 3),
    ("chimes", "2s_default", 2.0, {}, 0.0, 1),
    ("chimes", "4s_wind", 4.0, {"motion": 0.0}, 0.0, 2),
    ("chimes", "2s_quick_bright_in_F", 2.0, {"motion": 1.0, "tone": 0.9}, 500.0, 3),
    ("sonar", "2s_default", 2.0, {}, 0.0, 1),
    ("sonar", "1bar_in_G_wide", _BAR, {"detune": 1.0, "width": 1.0, "motion": 1.0}, 700.0, 2),
    ("whoosh", "0p6s_default", 0.6, {}, 0.0, 1),
    ("whoosh", "0p3s_bright", 0.3, {"tone": 0.9}, 0.0, 2),
    ("whoosh", "1s_dark_long_sweep", 1.0, {"tone": 0.1, "motion": 1.0}, 0.0, 3),
    ("birds", "3p5s_seed1", 3.5, {}, 0.0, 1),
    ("birds", "3p5s_seed2", 3.5, {}, 0.0, 2),
    ("birds", "3s_low_trilly", 3.0, {"tone": 0.1, "motion": 1.0}, 0.0, 3),
    ("drops", "3s_default", 3.0, {}, 0.0, 1),
    ("drops", "3s_small_wet", 3.0, {"tone": 0.9, "air": 1.0}, 0.0, 2),
    ("noisefill", "1beat_default", _BAR / 4, {}, 0.0, 1),
    ("noisefill", "half_beat", _BAR / 8, {}, 0.0, 2),
    ("noisefill", "quarter_beat", _BAR / 16, {}, 0.0, 3),
    ("noisefill", "1beat_tightening_bright", _BAR / 4, {"motion": 1.0, "tone": 0.85}, 0.0, 4),
)


def _write_wav(path: str, x: np.ndarray) -> None:
    import wave
    pcm = np.round(np.clip(np.asarray(x, dtype=np.float64).T, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)


def _main(argv) -> int:
    import os
    import time
    out = argv[1] if len(argv) > 1 else "sfx_sheet"
    os.makedirs(out, exist_ok=True)
    lines = [f"{'file':48s} {'dur arg':>8s} {'length':>7s} {'peak dB':>8s} {'peak at':>8s} {'corr':>6s} "
             f"{'build ms':>9s}"]
    order = {k: i + 1 for i, k in enumerate(SHOTS)}
    for kind, label, dur, macro, tune, seed in _SHEET:
        t0 = time.perf_counter()
        x = shot(kind, dur, seed=seed, macro=macro, tune=tune)
        dt = time.perf_counter() - t0
        fn = f"{order[kind]:02d}_{kind}_{label}.wav"
        _write_wav(os.path.join(out, fn), x)
        xx = x.astype(np.float64)
        a = np.max(np.abs(xx), axis=0)
        corr = float(np.sum(xx[0] * xx[1]) / math.sqrt(float(np.sum(xx[0] ** 2) * np.sum(xx[1] ** 2)) + 1e-30))
        lines.append(f"{fn:48s} {dur:8.3f} {x.shape[1] / SR:7.3f} {20.0 * math.log10(float(a.max()) + 1e-12):8.2f} "
                     f"{int(np.argmax(a)) / SR:8.4f} {corr:6.2f} {dt * 1000.0:9.0f}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out, "index.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv))
