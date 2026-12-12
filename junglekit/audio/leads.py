# SPDX-License-Identifier: AGPL-3.0-or-later
"""Leads: the sparse melody voices of atmospheric jungle - a breathy flute, pan pipes, an ocarina,
a wordless voice, a soft portamento synth, a harp and a koto. Everything is computed from models of
the instruments; nothing is sampled.

    phrase(patch="flute", notes=(), dur=2.0, tune=0.0, seed=0, macro=None, vowels=()) -> float32 (2, n)

``notes`` is ``[[t, dur, midi, vel], ...]`` or ``[[t, dur, midi, vel, slide], ...]`` (seconds from the phrase
start, vel 0..1). The result is ``round(dur * SR)`` samples plus the natural release tail (cut 72 dB under
the peak), so consecutive phrases overlap-add; a note that crosses the end of the phrase is played out.
``tune`` is in cents. ``INFO[patch]`` gives range, polyphony, macros and a description. Unknown patches
fall back to "flute"; malformed notes are skipped, everything else is clamped. Same arguments, same samples.

The player (flute, pan, ocarina, vox, glide: one continuous voice per phrase)
    Notes are turned into the gestures of one musician before any sound is made (control rate 1500 Hz for
    the winds, 750 Hz for vox and glide). A note ends where the next begins. ``slide = 1`` on a note that
    touches its predecessor (gap <= 35..40 ms) ties it: no new attack, the pitch glides in an S-curve
    (flute 40 ms, pan 85 ms, ocarina 60 ms, vox 100 ms + 12 ms per semitone with a 5 % overshoot, glide
    150 ms starting at the new key), the wind patches give a 1..3 dB dip and a quarter-strength chiff as the
    fingers move. A note that starts more than 12 ms before its predecessor ends (keyboard legato) is tied
    the same way. Touching notes without ``slide`` are re-tongued: the old note stops 22..30 ms early and the
    new attack cross-fades its remainder. A ``slide`` note after a rest gets a soft attack (x 1.6) and glides in
    from the previous pitch. Attack (10-90 % of the fundamental at A4, vel 0.8): flute 46 ms, pan 33 ms,
    ocarina 32 ms, vox 123 ms (the voice as a whole 96 ms: the fundamental waits for the mouth to open),
    glide 114 ms; time ~ (0.8 / vel)^0.4..0.6 (glide 98 ms at vel 1, 180 ms at 0.4)
    and 13..19 % shorter per octave up on the winds. Release (1 + x) e^-x, -60 dB after 0.15 s (flute),
    0.19 s (ocarina), 0.23 s (pan), 0.41 s (vox, the breath lingers), 0.47 s (glide).
    Pitch: every attack starts flat and settles (flute 14 cents / 55 ms, ocarina 30 / 50, pan 58 / 90, vox
    120 cents / 110 ms with overshoot; x 0.65..1.3 per note, half after a re-tongue) and sags at the release
    (14 / 40 / 32 / 25 cents). Vibrato waits (flute 0.24 s, pan 0.22, ocarina 0.20, vox 0.26, glide 0.30;
    x 0.8..1.25 per note, x 0.4 on tied notes), ramps in over 0.3..0.45 s and deepens by 35 % over the next
    1.5 s: flute 5.2 Hz +-8 cents, pan 4.9 Hz +-14, ocarina 5.6 Hz +-12, vox 5.6 Hz +-38, glide 5.4 Hz +-8
    (x 2 * motion), rate wandering 4 %, depth 12 %, an 8 % second harmonic in its shape. On the winds the
    vibrato is mostly a +-5..14 % swing of the blowing pressure. Random pitch jitter 0.4..2.4 cents rms
    (2.5-14 Hz) and drift 0.8..1.3 cents (0.6-2.5 Hz); each note is intoned within +-1.2 cents, so sustained
    notes average within +-1.5 cents of equal temperament. Long notes swell by 2 * motion * 5 %.
    Level law 28 dB per decade of velocity; velocity also sets the blowing pressure / vocal effort
    p = 0.3 + 0.7 vel, the attack time, the accent (flute about +1 dB overshoot at vel 0.8) and the noise.

flute, pan, ocarina (harmonic bank + breath)
    Up to 24 harmonics from a bank of recurrence oscillators. Their levels at "loud" (p = 1) come from
    register tables interpolated in dB (after Fletcher 1975 / 2005): flute C4 h1..h6 = -9, 0, -5, -6, -14,
    -20 (weak fundamental), C5 0, -8, -9, -16, -24, C6 0, -14, -20, -31, C7 0, -20, -30; pan (stopped pipe)
    F4 0, -32, -14, -46, -28 (even harmonics 25 dB under their neighbours), F5 0, -16, -14, -28, -28, F6 0,
    -12, -18; ocarina (no overtone resonances) A4 0, -24, -26, -40, A6 0, -30, -36. Each harmonic follows the
    pressure as x^gl / (1 + x^3)^((gl - gh) / 3), x = p / pk: the flute fundamental saturates (exponent 1.6
    falling to 0.6 above p = 0.45) while h2, h3, h4.. grow with exponents 2.5, 4, 5.. (saturating to 1.2, 2,
    2.5..), so soft notes are nearly sine, the upper partials arrive last in an attack, leave first in a
    release and carry the vibrato (modulation depths about 8 / 20 / 35 / 45 % for h1..h4, Fletcher measured
    10 / 20 / 40 / 70 %). Right after a tongued attack h2 (pan: h3) is up to 6 dB over its steady level
    (decaying with a 30 ms time constant).
    Breath = noise bands riding on the partials (two Gaussian quadrature modulators per harmonic, Lorentzian
    half-width (7 + 2.5 k) / 2 Hz at C4 for the flute, (12 + 5 k) / 2 Hz pan, odd partials only on the pan)
    plus unpitched jet hiss (flute 0.6-6.5 kHz with a +5 dB bump at 3.2 kHz, pan 0.38-5.2 kHz, ocarina
    1.2-8 kHz) pulsing at twice the pitch. Noise-to-harmonic ratio at air 0 / 0.5 / 1: flute -44 / -27 / -13
    dB, pan -34 / -17 / -7 dB, ocarina -52 / -37 / -22 dB; it starts 4..16 ms before the tone.
    Chiff per tongued note: a 4 ms rise / 16 ms (pan 28 ms) decay burst of noise band-passed at 2.5 x f0
    (pan 3 x, Q 2 / 1.4) with some air above 2.5 kHz, at -12 dB (flute), -4 dB (pan), -22 dB (ocarina) re
    the tone (+-7 dB with air), plus the upper pipe modes ringing slightly sharp of the harmonics they
    become (flute 2.012, 3.02, 4.03 x f0 at -15, -19, -25 dB, T60 110..60 ms; pan 3.04, 5.1, 7.2 x f0).

vox (wordless alto / soprano)
    Up to 56 harmonics (to 7.8 kHz) of a glottal source through a vocal tract, both evaluated per
    harmonic at the control rate. Source, as radiated: -6 dB / octave from the second harmonic up, the
    first harmonic set by the open quotient (H1 - H2 = -6 + 0.27 exp(5.5 Oq) dB), one more pole at the
    tilt corner and a third-order roll-off at 5 kHz. Effort is the velocity: Oq 0.77 (vel 0) .. 0.56
    (vel 1), so H1 - H2 of the source falls from +13 to 0 dB; tilt corner 1.3 .. 5.6 kHz; presence (a
    shelf above 1.7 kHz) 11 dB up from vel 0 to vel 1: a soft note is breathy and dark, a loud one rings
    at 3 kHz.
    Tract: the all-pole cascade of the five formants of ``gen.formant_table`` (bandwidths widened to
    7..11 % of the formant frequency: a section of a choir, not one throat, and no harmonic whistles
    when it crosses a formant) times the higher-pole correction of a 17.5 cm tube (every resonance
    above the fifth; a cascade cut off after five is 12 dB short at 4 kHz and gone above 5 kHz). The
    levels of the upper formants and of the valleys between them then follow from the formant
    frequencies as in a real tract ("aah": F3 -12, F4 -15, F5 -26 dB under F1 before the source slope).
    alto below C4 blending to soprano at A4; macro ``vowel`` 0 = "ooh", 0.5 = "oh", 1 = "aah" (default 1;
    up to 1.15 opens the mouth further). Once the note climbs past them, F1 stays 4 % above the
    fundamental and F2 330 Hz above F1 (soprano formant tuning). F1 opens from 74 % with the attack and
    closes with the release; the formants drift by +-2.5 %; harmonics above 600 Hz come in later and
    leave earlier than the fundamental. The level is fixed at the written pitch, so the vibrato, sweeping
    the harmonics across the formants, moves loudness (+-6..15 %) and brightness as it does in a voice.
    "aah" at vel 0.8: A3 h1..h6 = -12, -8, 0, -1, -1, -12 dB; A4 -11, 0, -13, -29, -33, -28; C6 0, -23,
    -18, -23, -27.
    Aspiration noise through the same tract, pulsed once per glottal cycle, -46 / -26 / -11 dB at air 0 /
    0.5 / 1 (more in a soft voice); it leads the attack by 30 ms and lingers after the note.
    ``age`` is the sampler the voice was lifted from: above 0.3 the formants start to follow the key within
    6-semitone zones as a transposed sample does (+-4 % at the default 0.45, +-16 % at 0.8); above 0.5 the
    phrase is performed 1.0..2.2 x too fast and stretched back with the Akai cyclic time-stretch
    (``fx.timestretch_cyclic``, 30 ms grains: the 44 Hz buzz of the time-stretched diva). Pitch is exact
    only below that.

glide (soft portamento synth lead)
    Sine + 0.12 triangle + saw, every partial in sine phase, through a 2-pole low-pass (Q 0.9) that
    tracks the key, then a tanh stage. Velocity does what fingers do on an analogue lead: saw level
    0.22 (p / 0.86)^2.5 (x 0.5..2 with tone), cutoff (1.6 + 5.8 tone) f0 p / 0.86, that is 2.7 f0 at
    vel 0.3, 4.5 f0 at vel 0.8, 5.2 f0 at vel 1. Filter envelope: the cutoff opens from half with the
    attack, overshoots by 25 % (the saw by 60 %) and settles with a time constant of 0.35 s; a tied
    note does not restart it. Cutoff and saw drift by +-5 / 10 % (0.1-0.8 Hz, x 2 motion). Output stage:
    the fundamental of an A4 at vel 0.8 reaches the tanh with the amplitude 0.3, ``drive`` multiplies
    that by up to 14 dB; the make-up gain is the one that restores this reference note, so louder
    notes are squashed a little and softer ones stay clean. At the default drive 0.3, h2..h6 = -25, -24,
    -31, -33, -38 dB at vel 0.8; -36, -35, -48, -50, -59 at vel 0.3; -23, -21, -27, -29, -33 at vel 1
    (drive 1: h3 -16 dB at vel 0.8). Every non-tied note glides 55 ms from the previous key. Two copies
    of the first six partials detuned by +-(3 + 9 detune) cents at -17 dB sit left and right (their
    difference is high-passed at 150 Hz when the phrase goes below 320 Hz).

harp and koto (plucked strings, polyphonic)
    Each note is a string of up to 64 (koto 80) partials. Partial k of a string plucked at the fraction
    beta of its length starts with sin(k pi beta) / k^g behind the low-pass of what plucked it, sits at
    k f0 sqrt(1 + B k^2), and decays with 1 / T60 = 1 / T1 + a df + b df^2 (df = kHz above the fundamental).
    harp: beta 0.34..0.48, g 1.1 (soft) .. 0.5 (hard), finger low-pass 0.8..2.5 kHz (vel) at 12 dB / octave,
    T1 = 8 s (65.4 / f0)^0.54 (8 s at C2, 2.6 s at C5), a 0.12, b 0.054 (0.6 s at 4 kHz), B = 2e-5 at C4.
    koto: beta 0.07..0.11 (near the bridge), g 0.9..0.45, plectrum low-pass 3..8 kHz, T1 = 3 s (146.8 /
    f0)^0.66 (3 s at D3, 1.2 s at D5), a 0.3, b 0.11 (0.35 s at 4 kHz), B = 6e-5 at C4.
    The string hands the bridge a pulse train (every partial in step); a soundboard does not radiate
    one, its overlapping modes turn each partial by a different angle. Here partial k arrives
    frac(q k^2) of a cycle late (koto q = 0.309; harp q = 0.44, rounded down to quarter cycles; the
    same pattern on every string, so no note sticks out): the wave fills its period, the crest factor
    of the first 30 ms is 5..9 dB (harp, median 6.7) and 7..10 dB (koto) instead of 5..12 (median 8.2)
    and 11..17 dB with the partials in step, and at the same peak the harp is 1.5 dB and the koto
    4.5 dB louder. (The harp could be 3 dB louder still; its pattern is the one that keeps chords and
    arpeggios of ringing strings from adding up higher than strings in step do: the demo arpeggio
    peaks at 0.71, six-note chords at 0.9.)
    Every partial is two polarisations: 70..75 % prompt sound and an aftersound decaying 1.8 x slower and
    detuned by 0.04..0.18 sqrt(k) Hz, so the decay bends and slowly beats (amount = motion). A hard pluck
    stretches the string: +3 cents (harp), +13 cents (koto) at vel 1, settling in 70..80 ms. After the note
    length the string is damped, the fundamental with T60 2 s (harp: it rings on) or 0.45 s (koto), higher
    partials faster; the same string plucked again is stopped in 50 ms. Onset 1.5 ms (finger) or 0.3 ms
    (plectrum); finger noise -30 dB below 3 kHz, plectrum click -17 dB above 2.2 kHz, and a 0.1..0.2 s
    knock of five body modes (harp 112..530 Hz, koto 128..640 Hz) at -25 / -26 dB (+-6 / +-4 dB with air).
    The sum is high-passed at 50 Hz (harp) / 85 Hz (koto): a body radiates nothing below its first mode.
    koto ornaments (motion): about 30 % of the notes longer than 0.2 s are plucked 100 or 200 cents low
    and pushed up to pitch, flicked up a semitone and back, rocked upwards 14..26 cents at 5..6 Hz, or
    eased 25..45 cents flat and back; ``slide`` to a note within 3 semitones bends the ringing string
    instead of plucking. On the harp ``slide`` is ignored. Each string is tuned within +-1.5 cents (fixed
    per pitch, the same in every phrase), so octaves and fifths beat slowly as on a real instrument.
    Level of a note: three quarters by the peak of the string, one quarter by the energy of its first
    120 ms; the peak of the complete note (string, noise and knock behind the body's high-pass) is then
    pulled three quarters of the way back to that value, so A4 at vel 0.8 peaks at -10.0 dBFS +-0.2
    (harp) / +-0.3 (koto) (standard deviation over seeds; extremes of 48: -10.5 / -9.1), and the RMS of
    the first 0.2 s of a harp note follows the level law within +-0.7 dB from C2 to C7.
    A partial is dropped (12 ms fade) once it is 63 dB under the loudest one. For speed a string is
    computed at 12 kHz from 0.149 s after the pluck (0.349 s if a partial above 4.6 kHz is then still
    within 50 dB of the loudest; at that point those partials are let go: what is lost is 56..59 dB
    under the phrase); the 12 kHz parts of all strings are interpolated together (difference to a
    full-rate rendering of the same partials below -89 dB).

Macros (0..1, defaults in INFO; all default to 0.5 unless noted)
    tone    brightness: +-3 dB per octave of harmonic number on the winds (ocarina +-7), source tilt and
            upper formants of the voice, filter and saw of glide, pluck low-pass x 0.5..2 on the strings.
    motion  vibrato depth, swell and vowel drift (0 = dead straight); aftersound and koto ornaments.
    air     breath and chiff level (winds, vox); finger / plectrum noise and body knock (strings).
    age     0 = pristine. From 0.15 the sound passes a sampler modelled in the frequency domain (band-
            limited 8-pole input filter, ideal resampling, quantising, zero-order-hold sinc, 6-pole
            reconstruction filter: no aliases folded back at 24 kHz): 36 kHz / 16 bit at the default 0.3,
            29 kHz / 12 bit at 0.5, 16 kHz / 12 bit at 1 with up to 3.6 dB of input drive and +-5 cents of
            wow above 0.6. vox default 0.45, see above. (16-bit rounding, at -98 dB, is not computed; a
            harp / koto phrase is one mono sample panned afterwards: only its mid is quantised.)
    width   0 = mono. 0.5 (default) = narrow: a few degrees of smooth all-pass phase difference above
            300 Hz between the channels plus a little uncorrelated breath (L / R correlation 0.93..0.99);
            1 = wide. (Phase turning smears onsets backwards; it is switched in only while the voice is
            within 50 dB of its peak, the silence before a note stays silent.) harp / koto: strings are
            laid out by pitch, +-0.3 / +-0.25 of the panorama at width 0.5, everything under 150 Hz in
            the middle.
    drive, detune (glide), vowel (vox): see above.

Levels: sustained patches -18 dBFS RMS for A4 at vel 0.8 (per channel, measured over the note; the
sustain itself reads -17.7); plucked patches -10 dBFS peak. Above C5 the level falls by 1.5 dB per
octave. A phrase that adds up to more than 0.75 (dense harp writing: a glissando, 16th notes in the
bass) is caught by a soft limiter at 0.98.
Cost (one core of a 2023 desktop): a 4-bar phrase at 165 bpm takes 75..130 ms for the wind, voice and
synth patches, about 100 ms for 22 koto notes and about 185 ms for a 33-note harp arpeggio (up to twice
that when every core is busy with other work); nothing is computed at import time.
"""
from __future__ import annotations

import math

import numpy as np

from . import filt, fx, gen
from .core import (SR, TAU, db2lin, fast_len, midi_to_hz, mix_into, pad_to, pan_gains, rng_for,
                   soft_limit, trim_tail)

VERSION = 4

PATCHES = ("flute", "pan", "ocarina", "vox", "harp", "koto", "glide")

INFO: dict[str, dict] = {
    "flute": {"range": [60, 93], "poly": False, "sustained": True,
              "macros": {"tone": 0.5, "motion": 0.5, "air": 0.5, "age": 0.3, "width": 0.5},
              "desc": "concert flute: breathy tone, chiff, brightness vibrato; slide = slurred legato"},
    "pan": {"range": [57, 89], "poly": False, "sustained": True,
            "macros": {"tone": 0.5, "motion": 0.5, "air": 0.5, "age": 0.3, "width": 0.5},
            "desc": "pan flute / shakuhachi: hollow stopped pipe, lots of breath, strong chiff, pitch scoop"},
    "ocarina": {"range": [67, 96], "poly": False, "sustained": True,
                "macros": {"tone": 0.5, "motion": 0.5, "air": 0.5, "age": 0.3, "width": 0.5},
                "desc": "ocarina: nearly pure whistle with a faint breath, sweet game-soundtrack lead"},
    "vox": {"range": [53, 84], "poly": False, "sustained": True,
            "macros": {"tone": 0.5, "motion": 0.5, "air": 0.5, "age": 0.45, "width": 0.5, "vowel": 1.0},
            "desc": "wordless alto / soprano: vowel 0 = ooh .. 1 = aah; age > 0.5 = time-stretched diva sample"},
    "harp": {"range": [36, 96], "poly": True, "sustained": False,
             "macros": {"tone": 0.5, "motion": 0.5, "air": 0.5, "age": 0.3, "width": 0.5},
             "desc": "concert harp: soft finger plucks on gut / nylon, long ring, soundboard knock"},
    "koto": {"range": [43, 88], "poly": True, "sustained": False,
             "macros": {"tone": 0.5, "motion": 0.5, "air": 0.5, "age": 0.3, "width": 0.5},
             "desc": "koto: bright plectrum pluck near the bridge, quick decay, pitch-bend ornaments"},
    "glide": {"range": [55, 96], "poly": False, "sustained": True,
              "macros": {"tone": 0.5, "motion": 0.5, "drive": 0.3, "detune": 0.35, "age": 0.3, "width": 0.5},
              "desc": "soft portamento synth lead: sine with a little triangle and saw, velocity opens the filter"},
}

_HOP = 32                      # control hop of the wind voices (1500 Hz control rate)
_HOP_SLOW = 64                 # control hop of vox / glide / plucked strings (750 Hz)
_MAX_NOTES = 256
_MAX_TAIL = 12.0               # seconds a phrase may ring past its nominal length
_RMS_DB = -17.6                # sustain RMS of a sustained patch at A4, vel 0.8 (window RMS then reads -18)
_PEAK_DB = -10.0               # sample peak of a plucked patch at A4, vel 0.8
_VEL_DB = 28.0                 # level law: dB = 28 * log10(vel / 0.8)
_P_REF = 0.86                  # blowing pressure at vel 0.8


# ----------------------------------------------------------------------------- small helpers

def _sstep(u):
    """Smoothstep 0..1 (zero slope at both ends)."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


_OV_Z = 0.7
_OV_WD = math.pi
_OV_W = _OV_WD / math.sqrt(1.0 - _OV_Z * _OV_Z)


def _over(u):
    """Step response of a slightly under-damped second-order system (zeta 0.7): first reaches the
    target with a 4.6 % overshoot at u = 1 and is settled by u = 2. The shape of a sung pitch change."""
    u = np.maximum(u, 0.0)
    return 1.0 - np.exp(-_OV_Z * _OV_W * u) * (np.cos(_OV_WD * u) + (_OV_Z * _OV_W / _OV_WD) * np.sin(_OV_WD * u))


def _step(curve, t, t0, dur, delta, shape="s"):
    """Add a smooth step of height ``delta`` starting at ``t0`` and lasting ``dur`` seconds to a
    control curve sampled at times ``t`` ('s' smoothstep, 'o' with overshoot)."""
    if delta == 0.0:
        return
    m0 = int(np.searchsorted(t, t0))
    if dur <= 1.5 * (t[1] - t[0]):
        curve[m0:] += delta
        return
    span = dur * (2.4 if shape == "o" else 1.0)
    m1 = int(np.searchsorted(t, t0 + span))
    u = (t[m0:m1] - t0) / dur
    curve[m0:m1] += delta * (_over(u) if shape == "o" else _sstep(u))
    curve[m1:] += delta


def _up(c, n, hop):
    """Control curve (hop spacing) -> audio rate, linear interpolation."""
    nh = -(-n // hop)
    c = np.asarray(c, dtype=np.float64)
    if c.shape[0] < nh + 1:
        c = np.concatenate([c, np.full(nh + 1 - c.shape[0], c[-1])])
    r = np.arange(hop) / hop
    return (c[:nh, None] + (c[1:nh + 1] - c[:nh])[:, None] * r[None, :]).reshape(-1)[:n]


def _band_noise(m, rate, f_lo, f_hi, rng, rows=None):
    """Gaussian control noise band-limited to f_lo..f_hi Hz (unit RMS), shape (m,) or (rows, m)."""
    nf = fast_len(max(16, m))
    f = np.fft.rfftfreq(nf, 1.0 / rate)
    w = ((f >= f_lo) & (f <= f_hi)).astype(np.float64)
    if not np.any(w):
        w[min(1, len(w) - 1)] = 1.0
    shape = (rows or 1, f.size)
    sp = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * w
    x = np.fft.irfft(sp, nf, axis=1)[:, :m]
    x /= np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + 1e-30
    return x if rows else x[0]


def _line_noise(k, m, half_bw, rate, rng):
    """(2, k, m) unit-RMS Gaussian noises with a Lorentzian low-pass of half-width ``half_bw[k]`` Hz:
    multiplied onto sin / cos of a partial they give a resonance-shaped noise band around it."""
    nf = fast_len(max(16, m))
    f = np.fft.rfftfreq(nf, 1.0 / rate)
    u = (f[None, :] / np.asarray(half_bw, dtype=np.float64)[:, None]) ** 2
    h = 1.0 / np.sqrt((1.0 + u) * (1.0 + u / 36.0))              # Lorentzian line, steeper beyond 6 half-widths
    sp = (rng.standard_normal((2, k, f.size)) + 1j * rng.standard_normal((2, k, f.size))) * h[None]
    sp[..., 0] = 0.0
    x = np.fft.irfft(sp, nf, axis=-1)[..., :m]
    x /= np.sqrt(np.mean(x * x, axis=-1, keepdims=True)) + 1e-30
    return x


_GRID = np.geomspace(20.0, 24000.0, 768)


def _shaped(n, spec, rng, channels=1):
    """Gaussian noise (channels, n), unit RMS, whose spectrum follows the magnitude of a ``filt``
    EQ spec (random-phase synthesis: one inverse FFT, no forward one)."""
    nf = fast_len(n)
    f = np.fft.rfftfreq(nf, 1.0 / SR)
    mag = np.interp(f, _GRID, np.abs(filt.response(_GRID, spec)))
    mag[0] = 0.0
    sp = (rng.standard_normal((channels, f.size)) + 1j * rng.standard_normal((channels, f.size))) * mag
    x = np.fft.irfft(sp, nf, axis=1)[:, :n]
    x /= np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + 1e-30
    return x


def _lerp3(v, x):
    """Three-point macro curve: v = (at 0, at 0.5, at 1)."""
    if x <= 0.5:
        return v[0] + (v[1] - v[0]) * (x / 0.5)
    return v[1] + (v[2] - v[1]) * ((x - 0.5) / 0.5)


def _target(midi, ref_db):
    """Level target (linear) against pitch: flat up to C5, then -1.5 dB per octave (equal loudness)."""
    return db2lin(ref_db - 1.5 * np.maximum(0.0, (np.asarray(midi, dtype=np.float64) - 72.0) / 12.0))


def _vel_gain(vel):
    return (np.maximum(np.asarray(vel, dtype=np.float64), 0.02) / 0.8) ** (_VEL_DB / 20.0)


def _pressure(vel):
    """Key velocity -> relative blowing pressure / vocal effort (1 = loud)."""
    return 0.3 + 0.7 * np.asarray(vel, dtype=np.float64)


# ----------------------------------------------------------------------------- oscillator bank

def _bank(phi, s, c=None, hop=_HOP, thr=1e-7):
    """Harmonic oscillator bank: sum_k s[k-1](t) sin(k phi(t)) + c[k-1](t) cos(k phi(t)).

    ``phi`` is the audio-rate phase of the fundamental (radians); ``s`` / ``c`` are control-rate
    amplitude matrices (K, M) with M >= ceil(n / hop) + 1, interpolated linearly. sin(k phi) comes
    from the Chebyshev recurrence sin((k+1)x) = 2 cos(x) sin(kx) - sin((k-1)x), so a partial costs
    a handful of vector operations; partials that are silent in a 4096-sample chunk are skipped.
    """
    n = phi.shape[0]
    nh = -(-n // hop)
    kc = 0 if c is None else c.shape[0]
    out = np.zeros(n)
    r = (np.arange(hop) / hop)[None, :]
    ch = max(8, 4096 // hop)
    for j0 in range(0, nh, ch):
        j1 = min(nh, j0 + ch)
        a = j0 * hop
        b = min(n, j1 * hop)
        m = b - a
        sa = s[:, j0:j1 + 1]
        act = np.max(np.abs(sa), axis=1) > thr
        nz = np.nonzero(act)[0]
        kt = int(nz[-1]) + 1 if nz.size else 0
        kct = 0
        if kc:
            ca = c[:, j0:j1 + 1]
            actc = np.max(np.abs(ca), axis=1) > thr
            nz = np.nonzero(actc)[0]
            kct = int(nz[-1]) + 1 if nz.size else 0
        ktop = max(kt, kct)
        if ktop == 0:
            continue
        ph = phi[a:b]
        c1 = np.cos(ph)
        tc = c1 + c1
        sk = np.sin(ph)
        skm = np.zeros(m)
        if kct:
            ck = c1.copy()
            ckm = np.ones(m)
        acc = np.zeros(m)
        tmp = np.empty(m)
        for k in range(ktop):
            if k < kt and act[k]:
                row = sa[k]
                amp = (row[:-1, None] + (row[1:] - row[:-1])[:, None] * r).reshape(-1)
                np.multiply(amp[:m], sk, out=tmp)
                acc += tmp
            if k < kct and actc[k]:
                row = ca[k]
                amp = (row[:-1, None] + (row[1:] - row[:-1])[:, None] * r).reshape(-1)
                np.multiply(amp[:m], ck, out=tmp)
                acc += tmp
            if k + 1 < kt:
                np.multiply(tc, sk, out=tmp)
                np.subtract(tmp, skm, out=skm)
                sk, skm = skm, sk
            if k + 1 < kct:
                np.multiply(tc, ck, out=tmp)
                np.subtract(tmp, ckm, out=ckm)
                ck, ckm = ckm, ck
        out[a:b] = acc
    return out


# ----------------------------------------------------------------------------- sampler colour (macro 'age')

def _resp(f, spec, pts=2049):
    """Complex response of a ``filt`` EQ spec at the frequencies ``f`` (ascending), evaluated on a
    coarse grid and interpolated: the exact call is slow on 10^5 FFT bins. The grid is 11.7 Hz wide
    plus 400 points spaced by 2 % below 400 Hz, where the high-passes bend (interpolating those on the
    wide grid alone leaves an echo of the filter 85 ms before every onset, at -70 dB)."""
    g = np.unique(np.concatenate([np.geomspace(0.25, 400.0, 400), np.linspace(0.0, 0.5 * SR, pts)]))
    h = filt.response(g, spec)
    return np.interp(f, g, h.real) + 1j * np.interp(f, g, h.imag)


def _even_fast(n):
    n = fast_len(max(2, int(n)))
    while n % 2:
        n = fast_len(n + 1)
    return n


def _sampler(x, rate, bits, fc, order=6):
    """ADC -> memory -> DAC path of an old sampler, exact in the frequency domain.

    AC-coupled input, anti-alias filter (8-pole Butterworth at 0.45 x rate), ideal sampling at ``rate`` Hz, ``bits``
    quantisation (a stereo input is one mono sample panned afterwards: only its mid is quantised, the
    side takes the same filters), then the DAC staircase (periodic spectrum times the sinc of a zero-order hold) and
    the ``order``-pole reconstruction filter at ``fc``. The images of the staircase are kept where a
    real output filter would leave them (above rate / 2) and are *not* folded back at 24 kHz, which
    a hold emulated at 48 kHz would do (inharmonic aliases at -20 dB on pure tones).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    nf = _even_fast(n + 2048)
    m = _even_fast(nf * rate / SR)
    if m >= nf or m < 64:
        return x
    r_eff = SR * m / nf
    f = np.fft.rfftfreq(nf, 1.0 / SR)
    stereo = x.ndim == 2 and x.shape[0] == 2
    if stereo:                                     # one mono sample, panned afterwards: mid and side
        x = np.stack([0.5 * (x[0] + x[1]), 0.5 * (x[0] - x[1])])
    sp = np.fft.rfft(x, nf, axis=-1)[..., : m // 2 + 1] * _resp(f[: m // 2 + 1], [("blp", 0.45 * r_eff, 8), ("hp", 20.0, 0.7)])
    sp[..., -1] = 0.0
    lo = sp * (m / nf)
    if bits < 15.5:                                # (16-bit rounding sits at -98 dB: not computed)
        q = 2.0 ** (bits - 1.0)
        row = lo[0] if stereo else lo
        v = np.fft.irfft(row, m, axis=-1)
        row[...] = np.fft.rfft(np.round(v * q) / q, m, axis=-1)
    k = np.arange(nf // 2 + 1)
    j = k % m
    cj = j > m // 2
    img = lo[..., np.where(cj, m - j, j)]
    img = np.where(cj, np.conj(img), img)
    dac = np.sinc(k / m) * np.exp(-1j * np.pi * k / m) * _resp(f, [("blp", fc * r_eff / rate, order)])
    y = np.fft.irfft(img * dac * (nf / m), nf, axis=-1)[..., :n]
    return np.stack([y[0] + y[1], y[0] - y[1]]) if stereo else y


def _age(x, age, seed):
    """Macro 'age' for a finished mono or stereo sound: 0 = pristine, 0.3 = a clean 16-bit sampler
    (36 kHz, band 15 kHz), 0.5 = S950 territory (29 kHz, 12 bit, 6-pole filter at 12 kHz),
    1 = a thrifty 16 kHz / 12-bit sample (band 6.7 kHz) with a slightly overdriven input."""
    if age < 0.15:
        return x
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk < 1e-9:
        return x
    rate = 44100.0 * (16000.0 / 44100.0) ** (age ** 1.3)
    bits = 16.0 if age < 0.4 else 12.0
    g = 0.6 / pk                                   # a sampler is fed a normalised signal
    y = x * g
    if age > 0.6:
        y = fx.saturate(y, 9.0 * (age - 0.6), "tanh", os=2)
    y = _sampler(y, rate, bits, 0.42 * rate)
    r0, r1 = float(np.sqrt(np.mean(x * x))), float(np.sqrt(np.mean(y * y)))
    return y * (r0 / r1) if r1 > 1e-12 else y / g                  # same loudness at every age


# ----------------------------------------------------------------------------- arguments

def _macros(patch, macro):
    out = dict(INFO[patch]["macros"])
    if isinstance(macro, dict):
        for key, val in macro.items():
            if key in out:
                try:
                    v = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(v):
                    out[key] = min(1.0, max(0.0, v))
    return out


def _num(v, default, lo, hi):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return min(hi, max(lo, v))


def _notes(notes, dur, lo, hi):
    """Sanitise a note list -> sorted [(t, dur, midi, vel, slide)] inside the phrase."""
    out = []
    try:
        seq = list(notes) if notes is not None else []
    except TypeError:
        seq = []
    for e in seq[:4096]:
        try:
            t = float(e[0])
            d = float(e[1])
            m = float(e[2])
            v = float(e[3]) if len(e) > 3 else 0.8
            s = bool(float(e[4]) >= 0.5) if len(e) > 4 else False
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not (math.isfinite(t) and math.isfinite(d) and math.isfinite(m) and math.isfinite(v)):
            continue
        if t < 0.0:
            d += t
            t = 0.0
        if t >= dur or d <= 0.0:
            continue
        out.append((t, min(max(d, 0.02), 30.0), min(max(m, lo), hi), min(max(v, 0.02), 1.0), s))
    out.sort(key=lambda e: (e[0], e[2]))
    return out[:_MAX_NOTES]


def _mono_notes(nl):
    """A monophonic voice plays one note at a time: of notes starting together the highest wins."""
    out = []
    for e in nl:
        if out and e[0] - out[-1][0] < 0.012:
            out[-1] = e
        else:
            out.append(e)
    return out


# ----------------------------------------------------------------------------- the performer (mono voices)

class _Perf:
    """Control curves of one monophonic performance (all sampled every ``hop`` samples)."""
    __slots__ = ("hop", "m", "t", "midi", "note", "pn", "lvl", "env", "benv", "vib", "onsets", "n")


def _perform(p, notes, n, hop, tune, seed, motion, wow=0.0):
    """Turn a note list into the gestures of one player: pitch (glides, scoops, release fall,
    delayed vibrato, jitter), blowing pressure (attacks, accents, swells, releases), breath.

    Mono rules: a note ends where the next one starts; ``slide`` notes that touch the previous note,
    and notes that start more than 12 ms before the previous one ends (keyboard legato), continue its
    breath (no attack, the pitch glides); other touching notes are re-tongued (the previous note stops
    ``gap`` seconds early and the new attack cross-fades the old tail).
    """
    rate = SR / hop
    m = -(-n // hop) + 2
    t = np.arange(m) / rate
    nn = len(notes)
    rng = rng_for("leads.perf", p["name"], int(seed), nn)
    on = np.array([e[0] for e in notes], dtype=np.float64)
    off = on + np.array([e[1] for e in notes], dtype=np.float64)
    mi = np.array([e[2] for e in notes], dtype=np.float64) + tune / 100.0
    ve = np.array([e[3] for e in notes], dtype=np.float64)
    sl = np.array([e[4] for e in notes], dtype=bool)
    legato = np.zeros(nn, dtype=bool)
    conn = np.zeros(nn, dtype=bool)
    for i in range(1, nn):
        if on[i] - off[i - 1] <= p["join"]:
            conn[i] = True
            if sl[i] or on[i] < off[i - 1] - 0.012:                 # flagged, or played over the previous note
                legato[i] = True
                off[i - 1] = on[i]
            else:
                span = on[i] - on[i - 1]
                off[i - 1] = min(off[i - 1], max(on[i - 1] + min(0.03, 0.5 * span), on[i] - p["gap"]))
    r_att = rng.uniform(0.87, 1.15, nn)
    r_sc = rng.uniform(0.65, 1.3, nn)
    r_vd = rng.uniform(0.8, 1.25, nn)
    r_vdep = rng.uniform(0.82, 1.18, nn)
    r_vr = rng.uniform(0.97, 1.03, nn)
    mi = mi + rng.uniform(-1.0, 1.0, nn) * (p["intone"] / 100.0)
    lv = _vel_gain(ve) * db2lin(rng.uniform(-0.3, 0.3, nn))
    pv = _pressure(ve)

    # ---- pitch
    pit = np.full(m, mi[0])
    note = np.full(m, mi[0])
    pn = np.full(m, pv[0])
    lvl = np.full(m, lv[0])
    for i in range(1, nn):
        d = mi[i] - mi[i - 1]
        gl = p["glide"] + p["glide_st"] * min(abs(d), 12.0)
        if legato[i]:
            ts, td, sh = on[i] - p["glide_lead"] * gl, gl, p["gshape"]
            _step(pn, t, on[i] - 0.03, 0.07, pv[i] - pv[i - 1])
            _step(lvl, t, on[i] - 0.03, 0.07, lv[i] - lv[i - 1])
        else:
            if sl[i]:
                ts, td, sh = on[i], gl, p["gshape"]                   # nothing to tie to: glide into the note
            elif p["porta"] > 0.0:
                ts, td, sh = on[i], p["porta"], "s"
            else:
                ts, td, sh = on[i] - p["jump"], p["jump"], "s"        # the fingers move inside the tonguing gap
            _step(pn, t, on[i] - 0.008, 0.008, pv[i] - pv[i - 1])
            _step(lvl, t, on[i] - 0.008, 0.008, lv[i] - lv[i - 1])
        _step(pit, t, ts, td, d, sh)
        _step(note, t, ts, td, d)
    for i in range(nn):
        if legato[i]:
            continue
        if p["scoop"] > 0.0 and not (sl[i] and i > 0):
            sc = p["scoop"] * r_sc[i] * (0.5 if conn[i] else 1.0) * (0.55 + 0.55 * ve[i]) / 100.0
            pit[int(np.searchsorted(t, on[i])):] -= sc
            _step(pit, t, on[i], p["scoop_t"] * (0.8 + 0.4 * r_sc[i]), sc, p["sshape"])
    for i in range(nn):
        last = i == nn - 1 or not legato[i + 1]
        if last and p["fall"] > 0.0:
            t2 = on[i + 1] - 0.003 if i + 1 < nn else t[-1] + 1.0
            a, b = int(np.searchsorted(t, off[i])), int(np.searchsorted(t, t2))
            if b > a:
                pit[a:b] -= (p["fall"] / 100.0) * (1.0 - np.exp(-(t[a:b] - off[i]) / (1.3 * p["rel"])))

    # ---- vibrato: delayed, deepening, slightly irregular in rate and depth
    w1 = _band_noise(m, rate, 0.25, 2.0, rng)
    w2 = _band_noise(m, rate, 0.3, 3.0, rng)
    cyc = np.cumsum(p["vib_rate"] * (1.0 + 0.04 * w1)) / rate
    vib = np.zeros(m)
    vdep = 2.0 * motion
    if vdep > 0.0:
        for i in range(nn):
            tied = i + 1 < nn and legato[i + 1]
            end = on[i + 1] if tied else min(off[i] + 8.0 * p["rel"], on[i + 1] if i + 1 < nn else 1e9)
            cut = i + 1 < nn and end >= on[i + 1]                    # the next note arrives while this one sounds
            dly = p["vib_delay"] * r_vd[i] * (0.4 if legato[i] else 1.0)
            ramp = p["vib_ramp"] * (0.6 if legato[i] else 1.0)
            if off[i] - on[i] < dly + 0.07:
                continue
            a, b = int(np.searchsorted(t, on[i] + dly)), int(np.searchsorted(t, end))
            if b <= a:
                continue
            tt = t[a:b] - (on[i] + dly)
            dep = _sstep(tt / ramp) * (1.0 + 0.35 * np.clip((tt - ramp) / 1.5, 0.0, 1.0)) * (r_vdep[i] * vdep)
            if cut:
                dep = dep * _sstep((end - t[a:b]) / 0.06)
            th = TAU * (cyc[a:b] - cyc[a]) * r_vr[i]
            vib[a:b] += dep * (np.sin(th) + 0.08 * np.sin(2.0 * th + 0.7)) * (1.0 + 0.12 * w2[a:b])
    pit += (p["vib_cents"] / 100.0) * vib
    pit += (p["jitter"] / 100.0) * _band_noise(m, rate, 2.5, 14.0, rng)
    pit += (p["drift"] / 100.0) * _band_noise(m, rate, 0.6, 2.5, rng)
    if wow > 0.0:
        ph = rng.uniform(0.0, TAU, 2)
        pit += (wow / 100.0) * (np.sin(TAU * 0.6 * t + ph[0]) + 0.35 * np.sin(TAU * 6.3 * t + ph[1]))

    # ---- pressure and breath envelopes, chain by chain
    env = np.zeros(m)
    benv = np.zeros(m)
    onsets = []
    i0 = 0
    while i0 < nn:
        i1 = i0
        while i1 + 1 < nn and legato[i1 + 1]:
            i1 += 1
        t0, t1 = on[i0], off[i1]
        soft = bool(sl[i0]) and i0 > 0
        att = (p["att"] * (0.8 / max(ve[i0], 0.05)) ** p["att_vel"] * 2.0 ** (p["att_oct"] * (mi[i0] - 69.0) / 12.0)
               * r_att[i0] * (1.6 if soft else 1.0) * (0.85 if conn[i0] else 1.0))
        ta = att / 0.608                                         # smoothstep: 10-90 % takes 0.608 of its length
        tb0 = max(0.0, t0 - p["blead"])
        a = int(np.searchsorted(t, tb0))
        b = min(m, int(np.searchsorted(t, t1 + 14.0 * max(p["rel"], p["rel"] * p["brel"]))) + 2)
        tt = t[a:b]
        prog = _sstep((tt - t0) / ta)
        acc = p["accent"] * min(1.0, max(0.0, (ve[i0] - 0.45) / 0.55)) * (0.0 if soft else 1.0)
        e = prog * (1.0 + acc * np.exp(-np.maximum(tt - t0 - ta, 0.0) / p["acc_tau"]))
        for i in range(i0, i1 + 1):
            if i > i0 and p["dip"] > 0.0:
                e *= 1.0 - p["dip"] * np.exp(-((tt - on[i] - 0.004) / 0.011) ** 2)
            ln = (off[i] if i == i1 else on[i + 1]) - on[i]
            if ln > 0.45 and p["swell"] > 0.0 and vdep > 0.0:
                e *= 1.0 + (p["swell"] * vdep) * np.sin(np.pi * np.clip((tt - on[i] - 0.12) / (ln - 0.12), 0.0, 1.0)) ** 2
        xr = np.maximum(tt - t1, 0.0) / (0.75 * p["rel"])          # (1 + x) e^-x: no corner at the note-off,
        rel = (1.0 + xr) * np.exp(-xr)                               # -60 dB after 6.9 x rel as a plain exponential
        env[a:b] = env[a:b] * (1.0 - prog) + e * rel
        # breath: starts with the air (before the tone locks in), follows the pressure, lingers
        bprog = _sstep((tt - tb0) / max(0.006, p["batt"] * ta))
        xr = xr / p["brel"]
        brel = (1.0 + xr) * np.exp(-xr)
        benv[a:b] = benv[a:b] * (1.0 - bprog) + bprog * brel
        onsets.append((float(t0), float(mi[i0]), float(ve[i0]), 0.0 if soft else (0.7 if conn[i0] else 1.0), ta))
        for i in range(i0 + 1, i1 + 1):
            onsets.append((float(on[i]), float(mi[i]), float(ve[i]), -1.0, ta))     # legato change
        i0 = i1 + 1

    pf = _Perf()
    pf.hop, pf.m, pf.t, pf.n = hop, m, t, n
    pf.midi, pf.note, pf.pn, pf.lvl, pf.env, pf.benv, pf.vib, pf.onsets = pit, note, pn, lvl, env, benv, vib, onsets
    return pf


def _chain_curve(pf, values, width=0.03):
    """Control curve holding one value per breath (legato chain), cross-faded over ``width`` seconds
    around each new attack. ``values`` maps the first note of a chain (midi) to the value."""
    starts = [(t0, mn) for (t0, mn, _v, strength, _ta) in pf.onsets if strength >= 0.0]
    cur = values(starts[0][1])
    out = np.full(pf.m, cur)
    for (t0, mn) in starts[1:]:
        nxt = values(mn)
        _step(out, pf.t, t0 - 0.5 * width, width, nxt - cur)
        cur = nxt
    return out


def _phase(pf, n):
    """Audio-rate phase of the fundamental for a performance."""
    return np.cumsum(_up(midi_to_hz(pf.midi), n, pf.hop)) * (TAU / SR)


# ----------------------------------------------------------------------------- wind instruments

def _dyn(p, gl, gh, pk, q=3.0):
    """Blowing pressure -> harmonic amplitude, 1 at p = 1: x^gl / (1 + x^q)^((gl - gh) / q), x = p / pk.
    Small-signal exponent ``gl`` (the k-th harmonic grows k dB per dB), saturating to ``gh``."""
    lx = np.log(np.maximum(p, 1e-9))[None, :] - np.log(pk)[:, None]
    val = np.exp(gl[:, None] * lx - ((gl - gh) / q)[:, None] * np.log1p(np.exp(q * lx)))
    l1 = -np.log(pk)
    ref = np.exp(gl * l1 - ((gl - gh) / q) * np.log1p(np.exp(q * l1)))
    return val / ref[:, None]


def _reg_table(anchors, midi, kmax):
    """Harmonic levels (kmax, M) at loud playing, interpolated in dB between register anchors
    [(midi, [dB of h1, h2, ...]), ...]; harmonics past the listed ones continue at -3.5 dB each."""
    xs = np.array([a[0] for a in anchors], dtype=np.float64)
    tab = np.empty((len(anchors), kmax))
    for i, (_, lv) in enumerate(anchors):
        row = list(lv[:kmax])
        while len(row) < kmax:
            row.append(row[-1] - 3.5)
        tab[i] = row
    out = np.empty((kmax, midi.shape[0]))
    for k in range(kmax):
        out[k] = np.interp(midi, xs, tab[:, k])
    return np.power(10.0, out / 20.0)


_WIND = {
    "flute": dict(
        name="flute", lo=55.0, hi=103.0, kmax=24, kn=14,
        # 10-90 % attack 50 ms at A4 / vel 0.8, slower when soft and low; release tau 30 ms
        att=0.052, att_vel=0.5, att_oct=-0.3, rel=0.030, gap=0.024, join=0.035, accent=0.10, acc_tau=0.07,
        blead=0.006, batt=0.3, brel=0.9,
        scoop=14.0, scoop_t=0.055, sshape="s", fall=14.0,
        glide=0.040, glide_st=0.002, glide_lead=0.4, gshape="s", jump=0.012, porta=0.0,
        vib_rate=5.2, vib_delay=0.24, vib_ramp=0.32, vib_cents=8.0, vib_am=0.11,
        jitter=1.5, drift=0.9, intone=1.0, swell=0.05, dip=0.28, shimmer=0.012,
        # loud spectra per register (Fletcher 1975): weak fundamental and strong 2nd / 3rd in the low
        # octave, fundamental-dominant middle, nearly pure top
        anchors=[(60, [-9, 0, -5, -6, -14, -20, -25, -29, -32, -35, -38, -40, -42, -44, -46, -48]),
                 (72, [0, -8, -9, -16, -24, -30, -35, -40, -44, -48, -52, -55]),
                 (84, [0, -14, -20, -31, -40, -48, -55, -62]),
                 (96, [0, -20, -30, -42, -52, -60])],
        gl=(1.6, 2.5, 4.0, 5.0, 5.5, 6.0), gh=(0.6, 1.2, 2.0, 2.5, 2.8, 3.0), pk=(0.45, 0.95, 1.0, 1.0, 1.0, 1.0),
        tone_db=3.0, ripple=2.0, trim=-0.8, boost=(0.0, 1.0, 0.6, 0.35), odd=False, slur=0.22,
        nhr=(-44.0, -27.0, -13.0), rho=0.5, n_exp=1.5, bw=(7.0, 2.5), nw_exp=0.5, nw_fc=2600.0,
        nspec=[("hp", 600.0, 0.7), ("peak", 3200.0, 5.0, 0.6), ("lp1", 6500.0), ("blp", 12500.0, 4)],
        nmod=0.45, nmod_h=2.0, side=0.5,
        chiff_db=-12.0, chiff_tau=0.016, chiff_fc=2.5, chiff_q=2.0, chiff_hp=2500.0, chiff_air=0.35,
        ping=[(2.012, -15.0, 0.11), (3.02, -19.0, 0.08), (4.03, -25.0, 0.06)],
    ),
    "pan": dict(
        name="pan", lo=50.0, hi=98.0, kmax=18, kn=13,
        att=0.048, att_vel=0.45, att_oct=-0.25, rel=0.042, gap=0.03, join=0.04, accent=0.12, acc_tau=0.08,
        blead=0.016, batt=0.25, brel=1.25,
        scoop=58.0, scoop_t=0.09, sshape="s", fall=32.0,
        glide=0.085, glide_st=0.003, glide_lead=0.35, gshape="s", jump=0.02, porta=0.0,
        vib_rate=4.9, vib_delay=0.22, vib_ramp=0.35, vib_cents=14.0, vib_am=0.14,
        jitter=2.2, drift=1.1, intone=1.2, swell=0.05, dip=0.2, shimmer=0.02,
        # stopped pipe (Fletcher 2005): odd harmonics; the even ones are 25 dB under their neighbours in
        # the low pipes and catch up towards the top
        anchors=[(65, [0, -32, -14, -46, -28, -56, -38, -64, -46, -70, -54]),
                 (77, [0, -16, -14, -28, -28, -40, -38, -50, -46]),
                 (89, [0, -12, -18, -28, -34, -44])],
        gl=(1.5, 3.2, 3.0, 5.0, 4.5, 6.0), gh=(0.8, 1.6, 1.6, 2.6, 2.5, 3.0), pk=(0.5, 1.0, 0.95, 1.0, 1.0, 1.0),
        tone_db=3.0, ripple=1.5, trim=-0.5, boost=(0.0, 0.3, 0.9, 0.2, 0.5), odd=True, slur=0.25,
        nhr=(-34.0, -17.0, -7.0), rho=0.62, n_exp=1.3, bw=(12.0, 5.0), nw_exp=0.35, nw_fc=3000.0,
        nspec=[("hp", 380.0, 0.7), ("peak", 2200.0, 4.0, 0.5), ("lp1", 5200.0), ("blp", 11500.0, 4)],
        nmod=0.35, nmod_h=2.0, side=0.55,
        chiff_db=-4.0, chiff_tau=0.028, chiff_fc=3.0, chiff_q=1.4, chiff_hp=1800.0, chiff_air=0.5,
        ping=[(3.04, -10.0, 0.13), (5.1, -15.0, 0.09), (7.2, -21.0, 0.06)],
    ),
    "ocarina": dict(
        name="ocarina", lo=60.0, hi=103.0, kmax=8, kn=4,
        att=0.036, att_vel=0.4, att_oct=-0.2, rel=0.034, gap=0.022, join=0.035, accent=0.06, acc_tau=0.06,
        blead=0.004, batt=0.35, brel=1.0,
        scoop=30.0, scoop_t=0.05, sshape="s", fall=40.0,
        glide=0.06, glide_st=0.003, glide_lead=0.4, gshape="s", jump=0.012, porta=0.0,
        vib_rate=5.6, vib_delay=0.2, vib_ramp=0.3, vib_cents=12.0, vib_am=0.05,
        jitter=1.2, drift=0.8, intone=0.8, swell=0.04, dip=0.12, shimmer=0.008,
        # vessel flute: a Helmholtz resonator has no overtone resonances, the tone is almost a sine
        anchors=[(69, [0, -24, -26, -40, -42, -52, -56, -62]),
                 (81, [0, -26, -30, -44, -48, -58]),
                 (93, [0, -30, -36, -50, -56])],
        gl=(1.4, 2.4, 3.2, 4.5, 5.0, 5.5), gh=(0.8, 1.6, 2.0, 2.5, 2.8, 3.0), pk=(0.6, 1.0, 1.0, 1.0, 1.0, 1.0),
        tone_db=7.0, ripple=1.0, trim=-0.4, boost=(0.0, 0.6, 0.4), odd=False, slur=0.15,
        nhr=(-52.0, -37.0, -22.0), rho=0.3, n_exp=1.6, bw=(18.0, 10.0), nw_exp=1.5, nw_fc=2500.0,
        nspec=[("hp", 1200.0, 0.7), ("peak", 4200.0, 4.0, 0.7), ("lp1", 8000.0), ("blp", 12500.0, 4)],
        nmod=0.3, nmod_h=1.0, side=0.5,
        chiff_db=-22.0, chiff_tau=0.014, chiff_fc=3.0, chiff_q=1.5, chiff_hp=3000.0, chiff_air=0.5,
        ping=[(2.9, -30.0, 0.05)],
    ),
}


def _wind(p, pf, n, seed, mac):
    """Flute family: harmonics whose levels follow the blowing pressure, resonance-shaped breath
    noise around the partials, unpitched jet hiss, and a chiff per tongued note."""
    hop, m = pf.hop, pf.m
    rate = SR / hop
    air, tone = mac["air"], mac["tone"]
    rng = rng_for("leads.wind", p["name"], int(seed), n)
    f0 = midi_to_hz(pf.midi)
    kmax = p["kmax"]
    kk = np.arange(1, kmax + 1, dtype=np.float64)
    press = pf.pn * pf.env * (1.0 + p["vib_am"] * pf.vib + p["shimmer"] * _band_noise(m, rate, 4.0, 45.0, rng))
    tab = _reg_table(p["anchors"], pf.midi, kmax)
    rip = rng_for("leads.ripple", p["name"]).uniform(-p["ripple"], p["ripple"], kmax)
    rip[0] = 0.0
    tab *= np.power(10.0, (rip + (tone - 0.5) * 2.0 * p["tone_db"] * np.log2(kk)) / 20.0)[:, None]
    tab *= np.clip((0.45 * SR - kk[:, None] * f0[None, :]) / 1500.0, 0.0, 1.0)

    def six(v):
        a = np.empty(kmax)
        a[:6] = v
        a[6:] = v[5]
        return a

    gl, gh, pk = six(p["gl"]), six(p["gh"]), six(p["pk"])
    ref = tab * _dyn(pf.pn, gl, gh, pk)
    rms = np.sqrt(0.5 * np.sum(ref * ref, axis=0)) + 1e-12
    base = _target(pf.note, _RMS_DB + p["trim"]) * pf.lvl
    s = tab * _dyn(press, gl, gh, pk) * (base / rms)[None, :]
    # while the jet is still finding the mode the upper partials are over-represented (the "h2 +6 dB"
    # of a tongued flute attack): a boost that dies away 30 ms after each tongued onset
    ob = np.zeros(m)
    for (t0, _mn, _vel, strength, _ta) in pf.onsets:
        if strength > 0.0:
            i0 = int(np.searchsorted(pf.t, t0))
            ob[i0:] += strength * np.exp(-(pf.t[i0:] - t0) / 0.03)
    for k, bo in enumerate(p["boost"]):
        if bo > 0.0 and k < kmax:
            s[k] *= 1.0 + bo * ob

    # breath: resonance-shaped noise bands on the partials + unpitched hiss, both follow the air flow
    nhr = db2lin(_lerp3(p["nhr"], air))
    nenv = base * nhr * (pf.pn / _P_REF) ** (p["n_exp"] - 1.0) * pf.benv
    nenv = nenv * (0.35 + 0.65 * np.minimum(1.0, pf.env)) * (1.0 + 1.5 * p["vib_am"] * pf.vib)
    kn = min(kmax, p["kn"])
    live = pf.env > 0.05
    fmed = float(np.median(f0[live])) if np.any(live) else float(np.median(f0))
    half = 0.5 * (p["bw"][0] + p["bw"][1] * kk[:kn]) * math.sqrt(fmed / 262.0)
    iq = _line_noise(kn, m, half, rate, rng)
    wk = kk[:kn] ** -p["nw_exp"] / np.sqrt(1.0 + (kk[:kn] * fmed / p["nw_fc"]) ** 4)
    if p["odd"]:
        wk[1::2] *= 0.25                                         # a stopped pipe resonates on the odd partials
    wk /= math.sqrt(float(np.sum(wk * wk)))
    lim = np.clip((0.45 * SR - kk[:kn, None] * f0[None, :]) / 1500.0, 0.0, 1.0)
    pit = (p["rho"] * nenv)[None, :] * wk[:, None] * lim
    s[:kn] += pit * iq[0]
    c = pit * iq[1]
    phi = _phase(pf, n)
    mid = _bank(phi, s, c, hop)

    nz = _shaped(n, p["nspec"] + [("tilt", (tone - 0.5) * 3.0, 3000.0)], rng, 2)
    na = _up(math.sqrt(1.0 - p["rho"] ** 2) * nenv, n, hop)
    mod = (1.0 + p["nmod"] * np.cos(p["nmod_h"] * phi + 1.0)) / math.sqrt(1.0 + 0.5 * p["nmod"] ** 2)
    # (the pulsing shifts some hiss down by nmod_h x f0: clean up below the lowest fundamental)
    fcut = max(200.0, 0.6 * (float(np.min(f0[live])) if np.any(live) else fmed))
    mid += filt.eq(nz[0] * na * mod, [("hp", fcut, 0.7)], tail=0.0)[:n]
    side = nz[1] * na * p["side"]

    # chiff: the jet hisses and rings the upper pipe modes before the tone locks in
    cg = db2lin(p["chiff_db"] + 14.0 * (air - 0.5))
    nb = int(0.14 * SR)
    tb = np.arange(nb) / SR
    fb = np.fft.rfftfreq(nb, 1.0 / SR)
    hair = p["chiff_air"] * np.abs(filt.response(fb, [("hp", p["chiff_hp"], 0.7), ("lp", 9500.0, 0.7)]))
    for (t0, mn, vel, strength, ta) in pf.onsets:
        amt = strength if strength >= 0.0 else p["slur"]
        if amt <= 0.0:
            continue
        fn = float(midi_to_hz(mn))
        lev = float(_target(mn, _RMS_DB + p["trim"])) * float(_vel_gain(vel)) * cg * amt * (vel / 0.8) ** 0.8
        fc = min(6500.0, max(900.0, p["chiff_fc"] * fn))
        h = (np.abs(filt.h_bp2(fb, fc, p["chiff_q"])) + hair) * np.abs(filt.h_hp2(fb, max(300.0, 0.8 * fn), 0.7))
        sp = (rng.standard_normal(fb.size) + 1j * rng.standard_normal(fb.size)) * h
        sp[0] = 0.0
        b = np.fft.irfft(sp, nb)
        tau = p["chiff_tau"] * (1.0 if strength >= 0.0 else 0.5) * (0.85 + 0.3 * rng.random())
        e = _sstep(tb / 0.004) * np.exp(-np.maximum(tb - 0.004, 0.0) / tau)
        b *= e / (math.sqrt(float(np.mean(b * b))) + 1e-30)
        if strength >= 0.0:
            fr = np.array([r for r, _, _ in p["ping"]]) * fn * (1.0 + 0.004 * rng.standard_normal(len(p["ping"])))
            am = np.array([db2lin(g) for _, g, _ in p["ping"]]) * math.sqrt(2.0)
            td = np.array([d for _, _, d in p["ping"]])
            ok = fr < 0.42 * SR
            if np.any(ok):
                b += gen.modal(fr[ok], am[ok], td[ok], nb, phases=rng.uniform(0.0, TAU, int(ok.sum()))) * _sstep(tb / 0.003)
        mix_into(mid, b * lev, max(0, int(round((t0 - p["blead"]) * SR))))
    return mid, side


# ----------------------------------------------------------------------------- vox

_VOX = dict(
    name="vox", lo=45.0, hi=91.0,
    att=0.085, att_vel=0.45, att_oct=-0.1, rel=0.055, gap=0.03, join=0.04, accent=0.05, acc_tau=0.09,
    blead=0.03, batt=0.3, brel=1.9,
    scoop=120.0, scoop_t=0.11, sshape="o", fall=25.0,
    glide=0.10, glide_st=0.012, glide_lead=0.45, gshape="o", jump=0.035, porta=0.0,
    vib_rate=5.6, vib_delay=0.26, vib_ramp=0.45, vib_cents=38.0, vib_am=0.03,
    jitter=2.4, drift=1.1, intone=1.0, swell=0.05, dip=0.06,
    nhr=(-46.0, -26.0, -11.0), trim=-0.4,
)

_VOW = None


def _vowels():
    """(voice [alto, soprano], vowel [u, o, a], formant 1..5, [ln Hz, ln bandwidth, gain dB])."""
    global _VOW
    if _VOW is None:
        tab = np.empty((2, 3, 5, 3))
        for vi, voice in enumerate(("alto", "soprano")):
            for wi, vowel in enumerate(("u", "o", "a")):
                for fi, (fc, bw, g) in enumerate(gen.formant_table(vowel, voice)):
                    tab[vi, wi, fi] = (math.log(fc), math.log(bw), g)
        _VOW = tab
    return _VOW


def _formants(x, w):
    """Formant frequencies, bandwidths (Hz) and gains (dB), each (5, M), for vowel position ``x``
    (0 = u, 0.5 = o, 1 = a) and voice ``w`` (0 = alto, 1 = soprano), both (M,)."""
    tab = _vowels()
    xi = np.clip(x, 0.0, 1.15) * 2.0                                # past 1: the mouth opens beyond the table's "a"
    i0 = np.minimum(xi.astype(np.int64), 1)
    fr = (xi - i0)[None, :, None, None]
    tv = tab[:, i0] * (1.0 - fr) + tab[:, i0 + 1] * fr              # (2, M, 5, 3)
    ww = np.clip(w, 0.0, 1.0)[:, None, None]
    tm = tv[0] * (1.0 - ww) + tv[1] * ww                             # (M, 5, 3)
    return np.exp(tm[:, :, 0]).T, np.exp(tm[:, :, 1]).T, tm[:, :, 2].T.copy()


def _softplus(x, k):
    return k * np.log1p(np.exp(np.clip(x / k, -30.0, 30.0)))


_HPC = None


def _higher_poles():
    """Higher-pole correction of the vocal tract, (Hz grid, gain): the product of every resonance above
    the fifth formant of a tube whose neutral formants are (2n - 1) x 550 Hz (the table puts F5 at
    4950 Hz), the 6th..12th with losses, the rest of the infinite product lossless. A cascade cut off
    after five formants falls 60 dB per octave above them and is 12 dB short already at 4 kHz."""
    global _HPC
    if _HPC is None:
        f = np.linspace(0.0, 12000.0, 601)
        g = np.ones(f.size)
        for n in range(6, 13):
            fn = (2 * n - 1) * 550.0
            g *= fn * fn / np.sqrt((fn * fn - f * f) ** 2 + (0.085 * fn * f) ** 2)
        x2 = (f / 550.0) ** 2
        lg = x2 / (2.0 * (2 * 399.5 - 1.0))                             # n >= 400, first order
        for n in range(13, 400):
            lg = lg - np.log1p(-x2 / (2 * n - 1) ** 2)
        _HPC = (f, g * np.exp(lg))
    return _HPC


def _vox_spectrum(kk, f0, fq, bw, oq, fa, pres):
    """Complex harmonic amplitudes (K, M) of a sung vowel.

    Source (radiated flow derivative): -6 dB / octave from the second harmonic up, the first harmonic
    set by the open quotient (H1 - H2 = -6 + 0.27 exp(5.5 Oq) dB, Fant 1995), one more pole at the
    tilt corner ``fa`` and a third-order roll-off at 5 kHz. Tract: the all-pole cascade of the five
    formants ``fq`` / ``bw`` (5, M) times the higher-pole correction, so the levels of the upper
    formants and of the valleys between them follow from the formant frequencies as they do in a
    real tract. ``pres`` (dB) is a shelf above 1.7 kHz (twang, microphone, the sample's EQ)."""
    fk = kk * f0[None, :]
    f2 = fk * fk
    src = 2.0 / kk * np.ones_like(fk)
    src[0] = np.power(10.0, (-6.0 + 0.27 * np.exp(5.5 * oq)) / 20.0)
    hf, hg = _higher_poles()
    u = f2 / (1700.0 * 1700.0)
    gain = src * np.interp(fk, hf, hg) * np.power(10.0, (pres / 20.0)[None, :] * (u / (1.0 + u)))
    gain /= np.sqrt((1.0 + f2 / (fa * fa)[None, :]) * (1.0 + (f2 / (5000.0 * 5000.0)) ** 3))
    gain *= np.clip((9300.0 - fk) / 1500.0, 0.0, 1.0)
    xx = gain.astype(np.complex128)
    for i in range(5):
        q2 = (fq[i] * fq[i])[None, :]
        xx *= q2 / (q2 - f2 + 1j * bw[i][None, :] * fk)
    return xx


def _sung_vowels(t, notes, vowels, default):
    """Move the mouth through each attack and round off sustained notes before a breath."""
    if not isinstance(vowels, (list, tuple)) or not vowels:
        return default
    current = _num(vowels[0], default, 0.0, 1.0)
    curve = np.full_like(t, current)
    for i, (start, length, *_rest) in enumerate(notes):
        target = _num(vowels[i], default, 0.0, 1.0) if i < len(vowels) else default
        next_on = notes[i + 1][0] if i + 1 < len(notes) else math.inf
        span = min(length, next_on - start)
        _step(curve, t, start, min(0.12, 0.5 * span), target - current)
        current = target
        if span >= 0.45 and next_on - start - span > 0.04:
            close = 0.55 * (0.1 - target)
            glide = min(0.4, 0.45 * span)
            _step(curve, t, start + span - glide, glide, close)
            current += close
    return curve


def _vox(pf, n, seed, mac, stretch, notes, vowels):
    """Sung vowel: glottal harmonics through the five-formant cascade of ``gen.formant_table``,
    aspiration noise pulsed by the glottis. The formants move: the mouth opens with the attack,
    drifts, and follows high notes; effort (velocity) closes the glottis and flattens the source."""
    hop, m = pf.hop, pf.m
    rate = SR / hop
    air, tone, age, vowel = mac["air"], mac["tone"], mac["age"], mac["vowel"]
    rng = rng_for("leads.vox", int(seed), n)
    f0 = midi_to_hz(pf.midi)
    f0n = midi_to_hz(pf.note)                                       # the notes without scoop, vibrato and jitter
    eff = pf.pn                                                     # vocal effort 0.3 .. 1
    # vowel position: the note's vowel plus slow drift; register chooses alto or soprano tract
    x = _sung_vowels(pf.t, notes, vowels, vowel)
    x = x + 0.05 * (2.0 * mac["motion"]) * _band_noise(m, rate, 0.15, 1.2, rng)
    w = np.clip((pf.note - 60.0) / 9.0, 0.0, 1.0)
    fq, bw, gdb = _formants(x, w)
    # a transposed sample carries its formants along: zones 6 semitones wide around A4 (macro age)
    kap = 0.85 * min(1.0, max(0.0, (age - 0.3) / 0.5))
    if kap > 0.0:
        # the zone is chosen at the attack; a slurred phrase stays on that sample and is pitch-bent
        root = _chain_curve(pf, lambda mn: 69.0 + 6.0 * math.floor((mn - 69.0) / 6.0 + 0.5))
        z = np.exp2(kap * (pf.note - root) / 12.0)
        fq = fq * z[None, :]
        bw = bw * z[None, :]
    opening = _sstep(pf.env)
    d = _band_noise(m, rate, 0.3, 1.6, rng, rows=3)
    fq[0] *= (0.74 + 0.26 * opening) * (1.0 + 0.025 * d[0])
    fq[1] *= (0.93 + 0.07 * opening) * (1.0 + 0.02 * d[1])
    fq[2:] *= 1.0 + 0.012 * d[2][None, :]
    # glottis: open quotient and tilt corner from effort and breathiness
    oq = np.clip(0.86 - 0.30 * eff + 0.16 * (air - 0.5), 0.4, 0.85)
    fa = 700.0 * np.exp2(3.0 * eff + 2.0 * (tone - 0.5) - (air - 0.5))
    pres = (1.5 + 0.35 * (gdb[2] + 32.0) + 12.0 * (tone - 0.5) + 16.0 * (eff - _P_REF)
            - 4.0 * np.maximum(0.0, (pf.note - 72.0) / 12.0))
    # bandwidths: the tabulated ones widened by losses that grow with frequency; an open glottis damps F1
    wide = np.array([0.11, 0.08, 0.07, 0.075, 0.08])[:, None]
    bw = np.sqrt(bw * bw + (wide * fq) ** 2)
    bw[0] *= 1.0 + 1.5 * np.maximum(0.0, oq - 0.45)

    def tuned(fund):
        """Sopranos keep F1 above the fundamental (and F2 above F1) once the note passes the vowel's F1."""
        f1 = fq[0] + _softplus(1.04 * fund - fq[0], 40.0)
        f2 = fq[1] + _softplus(f1 + 330.0 - fq[1], 40.0)
        return np.concatenate([f1[None, :], f2[None, :], fq[2:]])

    kmax = int(min(56, max(6, math.ceil(7800.0 / max(60.0, float(np.min(f0)))))))
    kk = np.arange(1, kmax + 1, dtype=np.float64)[:, None]
    fqt = tuned(f0)
    xx = _vox_spectrum(kk, f0, fqt, bw, oq, fa, pres)
    # level: set at the written pitch (every 4th control step), so that the vibrato moving the harmonics
    # over the formants also moves the loudness, as it does in a voice
    sub = slice(0, m, 4)
    ref = np.abs(_vox_spectrum(kk, f0n[sub], tuned(f0n)[:, sub], bw[:, sub], oq[sub], fa[sub], pres[sub]))
    rms = np.interp(np.arange(m), np.arange(m)[sub], np.sqrt(0.5 * np.sum(ref * ref, axis=0))) + 1e-12
    base = _target(pf.note, _RMS_DB + _VOX["trim"]) * pf.lvl
    # voicing: upper harmonics come in a little later than the fundamental and leave earlier
    le = np.log(np.maximum(pf.env * (1.0 + _VOX["vib_am"] * pf.vib + 0.015 * _band_noise(m, rate, 4.0, 40.0, rng)), 1e-9))
    fk = kk * f0[None, :]
    gexp = 1.0 + 0.9 * np.clip(np.log2(np.maximum(fk, 1.0) / 600.0) / 2.5, 0.0, 1.0)
    xx = xx * (np.exp(gexp * le[None, :]) * (base / rms)[None, :])
    # aspiration: more of it in a soft voice
    nrm = base * db2lin(_lerp3(_VOX["nhr"], air)) * (0.55 + 0.45 * pf.benv) * pf.benv * (eff / _P_REF) ** -0.8

    # render (compressed in time when the result is going to be stretched like a sampled diva)
    nc, mc = n, m
    fsyn = f0
    if stretch > 1.0:
        mc = int(m / stretch) + 2
        nc = int(math.ceil(n / stretch))
        pos = np.arange(mc) * stretch
        src_i = np.arange(m)
        fsyn = np.interp(pos, src_i, f0)
        xs = np.empty((kmax, mc), dtype=np.complex128)
        for k in range(kmax):
            xs[k] = np.interp(pos, src_i, xx[k].real) + 1j * np.interp(pos, src_i, xx[k].imag)
        xx = xs
        nrm = np.interp(pos, src_i, nrm)
    phi = np.cumsum(_up(fsyn, nc, hop)) * (TAU / SR)
    mid = _bank(phi, np.ascontiguousarray(xx.real), np.ascontiguousarray(xx.imag), hop)
    # aspiration: flat-ish noise through the upper tract, pulsed once per glottal cycle
    fm, bm = np.median(fqt, axis=1), np.median(bw, axis=1)
    nspec = [("formants", [(fm[0], bm[0] * 2.0, -14.0), (fm[1], bm[1] * 2.0, -8.0), (fm[2], bm[2] * 1.2, -3.0),
                           (fm[3], bm[3] * 1.2, -4.0), (fm[4], bm[4] * 1.2, -10.0), (7000.0, 3000.0, -16.0)]),
             ("hp", 700.0, 0.7), ("blp", 10500.0, 4), ("tilt", (tone - 0.5) * 3.0, 3000.0)]
    nz = _shaped(nc, nspec, rng, 2)
    na = _up(nrm, nc, hop)
    asp = nz[0] * na * (1.0 + 0.75 * np.cos(phi - 1.2)) / math.sqrt(1.0 + 0.5 * 0.75 ** 2)
    mid += filt.eq(asp, [("hp", 300.0, 0.7)], tail=0.0)[:nc]
    side = nz[1] * na * 0.45
    if stretch > 1.0:
        r0 = float(np.sqrt(np.mean(mid * mid)))
        both = pad_to(fx.timestretch_cyclic(np.stack([mid, side]), stretch, cycle=0.030, xfade=0.25), n)
        both = filt.eq(both, [("hp", 25.0, 0.7)], tail=0.0)[:, :n]       # repeated grains can leave an offset
        mid, side = both[0], both[1]
        r1 = float(np.sqrt(np.mean(mid * mid)))
        if r1 > 1e-12:                                           # the cross-fades of the loop cost a little level
            mid, side = mid * (r0 / r1), side * (r0 / r1)
    return mid, side


# ----------------------------------------------------------------------------- glide lead

_GLIDE = dict(
    name="glide", lo=43.0, hi=103.0,
    att=0.142, att_vel=0.62, att_oct=-0.1, rel=0.065, gap=0.03, join=0.04, accent=0.0, acc_tau=0.1,
    blead=0.0, batt=1.0, brel=1.0,
    scoop=0.0, scoop_t=0.05, sshape="s", fall=0.0,
    glide=0.15, glide_st=0.004, glide_lead=0.0, gshape="s", jump=0.05, porta=0.055,
    vib_rate=5.4, vib_delay=0.3, vib_ramp=0.4, vib_cents=8.0, vib_am=0.0,
    jitter=0.4, drift=1.3, intone=0.0, swell=0.0, dip=0.0, trim=-0.3,
    tri=0.12, saw=0.22, vel_saw=2.5, vel_f=1.0, bloom_saw=0.6, bloom_f=0.25, bloom_tau=0.35, sat_ref=0.3,
)


def _glide(pf, n, seed, mac):
    """Sine + a little triangle + saw through a 2-pole low-pass that tracks the key, then a tanh stage;
    two quiet detuned copies left and right. Velocity is what a player's fingers do to an analogue
    lead: it opens the filter, brings in the saw and pushes the output stage, so a soft note is nearly
    a sine and a hard one has an edge. Every attack opens the filter a little further than the note
    holds it (settling in about half a second) and the cutoff drifts slowly."""
    hop, m = pf.hop, pf.m
    rate = SR / hop
    g = _GLIDE
    tone, det, drv = mac["tone"], mac["detune"], mac["drive"]
    rng = rng_for("leads.glide", int(seed), n)
    f0 = midi_to_hz(pf.midi)
    kmax = 16
    kk = np.arange(1, kmax + 1, dtype=np.float64)
    # all partials in sine phase with the same sign: the saturator then adds to them instead of
    # cancelling the third harmonic at one particular level
    tri = np.where(kk % 2 == 1, (8.0 / np.pi ** 2) / kk ** 2, 0.0)
    saw = (2.0 / np.pi) / kk
    sine = np.where(kk == 1, 1.0, 0.0)
    fk = kk[:, None] * f0[None, :]
    lim = np.clip((0.45 * SR - fk) / 1500.0, 0.0, 1.0)
    v = pf.pn / _P_REF                                         # 0.59 (vel 0.3) .. 1 (vel 0.8) .. 1.16 (vel 1)
    # filter envelope: single trigger (a tied note does not restart it), peak at the end of the attack
    bloom = np.zeros(m)
    for (t0, _mn, _v, strength, ta) in pf.onsets:
        if strength < 0.0:
            continue
        a = int(np.searchsorted(pf.t, t0))
        tt = pf.t[a:] - t0
        prog = _sstep(tt / ta)
        bloom[a:] = bloom[a:] * (1.0 - prog) + prog * np.exp(-np.maximum(tt - ta, 0.0) / g["bloom_tau"])
    drift = np.exp(0.05 * (2.0 * mac["motion"]) * _band_noise(m, rate, 0.1, 0.8, rng, rows=2))

    def spectrum(e, bl):
        fc = f0 * (1.6 + 5.8 * tone) * v ** g["vel_f"] * (0.5 + 0.5 * e ** 0.7) * (1.0 + g["bloom_f"] * bl) * drift[0]
        u = fk / fc[None, :]
        h = 1.0 / np.sqrt((1.0 - u * u) ** 2 + (u / 0.9) ** 2)
        sw = g["saw"] * 4.0 ** (tone - 0.5) * v ** g["vel_saw"] * (1.0 + g["bloom_saw"] * bl) * drift[1] ** 2
        mix = sine[:, None] + g["tri"] * tri[:, None] + saw[:, None] * sw[None, :]
        return mix * h * lim

    a1 = spectrum(np.ones(m), np.zeros(m))
    rms = np.sqrt(0.5 * np.sum(a1 * a1, axis=0)) + 1e-12
    base = _target(pf.note, _RMS_DB + g["trim"]) * pf.lvl
    s = spectrum(np.minimum(1.0, pf.env), bloom) * (pf.env * base / rms)[None, :]
    phi = np.cumsum(_up(f0, n, hop)) * (TAU / SR)
    mid = _bank(phi, s, None, hop)
    side = None
    if det > 0.0:
        dc = 3.0 + 9.0 * det                                    # +-3 .. +-12 cents
        ss = s[:6] * db2lin(-17.0)
        le = _bank(phi * 2.0 ** (dc / 1200.0) + 1.3, ss, None, hop)
        ri = _bank(phi * 2.0 ** (-dc / 1200.0) + 2.9, ss, None, hop)
        mid = mid + 0.5 * (le + ri)
        side = 0.5 * (le - ri)
        if float(np.min(f0)) < 320.0:                           # nothing under 150 Hz leaves the middle
            side = filt.eq(side, [("bhp", 150.0, 4)], tail=0.0)[:n]
    if drv > 0.02:
        # output stage: the fundamental of an A4 at vel 0.8 arrives with the amplitude sat_ref, the drive
        # multiplies it (up to 14 dB); the make-up gain restores the level of that reference note only,
        # so louder notes are squashed a little and softer ones stay clean
        gd = 14.0 * drv
        ref = g["sat_ref"] / (math.sqrt(2.0) * db2lin(_RMS_DB + g["trim"]))
        mid = fx.saturate(mid * ref, gd, "tanh", os=2) / ref
        mid = filt.eq(mid, [("hp", 20.0, 0.7)], tail=0.0)[:n]               # beating copies leave a slow offset
        th = (np.arange(64) + 0.5) * (TAU / 64.0)
        ain = g["sat_ref"] * db2lin(gd)
        mid *= ain / (2.0 * float(np.mean(np.tanh(ain * np.sin(th)) * np.sin(th))))
    return mid, side


# ----------------------------------------------------------------------------- plucked strings

_PLUCK = {
    "harp": dict(
        name="harp", lo=24.0, hi=103.0, kmax=64,
        beta=(0.34, 0.48), gamma=(1.1, 0.5), fp=(800.0, 2500.0), lp_order=2.0,
        t1=(8.0, 65.4, 0.54, 0.6, 9.0), alpha=0.12, beta2=0.054, rel=2.0, b0=2.0e-5, b_exp=1.2,
        rho=0.3, det=0.12, onset=0.0015, tens=3.0, tens_tau=0.08, crest=2.42, phase_q=0.44, phase_n=4,
        body=[("peak", 230.0, 2.5, 1.0), ("peak", 900.0, -2.0, 1.2), ("peak", 2600.0, 2.0, 1.5), ("hs", 6000.0, -3.0)],
        knock=[(112.0, 1.0, 0.16), (186.0, 0.8, 0.14), (262.0, 0.6, 0.11), (395.0, 0.4, 0.09), (530.0, 0.25, 0.07)],
        knock_db=-25.0, click_db=-30.0, click_ms=4.0, click_spec=[("hp", 300.0, 0.7), ("lp", 3000.0, 0.7)],
        pan=0.3, body_hp=50.0,
    ),
    "koto": dict(
        name="koto", lo=31.0, hi=98.0, kmax=80,
        beta=(0.07, 0.11), gamma=(0.9, 0.45), fp=(3000.0, 8000.0), lp_order=1.5,
        t1=(3.0, 146.8, 0.66, 0.5, 4.0), alpha=0.3, beta2=0.11, rel=0.45, b0=6.0e-5, b_exp=1.0,
        rho=0.25, det=0.18, onset=0.0003, tens=13.0, tens_tau=0.07, crest=3.48, phase_q=0.30901699, phase_n=0,
        body=[("peak", 180.0, 3.0, 1.2), ("peak", 420.0, 2.0, 1.5), ("peak", 1700.0, 3.5, 1.2), ("peak", 3200.0, 2.0, 2.0),
              ("hs", 7500.0, -2.0)],
        knock=[(128.0, 1.0, 0.12), (212.0, 0.9, 0.10), (318.0, 0.5, 0.08), (480.0, 0.35, 0.06), (640.0, 0.25, 0.05)],
        knock_db=-26.0, click_db=-17.0, click_ms=1.4, click_spec=[("hp", 2200.0, 0.7), ("lp", 9000.0, 0.7)],
        pan=0.25, body_hp=85.0,
    ),
}

_SEGJ = (0, 45, 112, 262, 675, 1650)        # a string is rendered in pieces (edges in control hops: 0.06, 0.149,
#                                             0.349, 0.9, 2.2 s): the partial set shrinks as the string decays
_DEC = 4                                    # the late part of a string is computed at SR / 4 ...
_XF = 4600.0                                # ... which is safe once nothing above this frequency sounds
_XJ = 16                                    # cross-fade between the two renderings: 16 control hops (21 ms)
_PKW = 0.75                                 # share of the peak in the level of a string (the rest: its energy)


def _string(p, f0, vel, gate, rng, mac, cents=None, choke=None):
    """One plucked string -> (head at 48 kHz, tail at 12 kHz, sample offset of the tail); the peak is
    about 1 (exactly 1 for a string of typical crest factor).

    Partial k of a string plucked at the fraction ``beta`` of its length starts with the level
    sin(k pi beta) / k^gamma behind the low-pass of the finger or plectrum, sits at
    k f0 sqrt(1 + B k^2), and decays with 1 / T60 = 1 / T1 + alpha df + beta2 df^2 (df in kHz above
    the fundamental). Each partial is a pair of polarisations (prompt sound + a slower, slightly
    detuned aftersound), so the decay is not a straight line and slowly beats.
    ``cents``: optional pitch-bend curve at the control rate; ``choke``: time of a fast damp.
    """
    hop = _HOP_SLOW
    tone = mac["tone"]
    tref, fref, ex, tlo, thi = p["t1"]
    t1 = min(thi, max(tlo, tref * (fref / f0) ** ex))
    binh = p["b0"] * (f0 / 261.6) ** p["b_exp"]
    kk = np.arange(1, p["kmax"] + 1, dtype=np.float64)
    ratio = kk * np.sqrt(1.0 + binh * kk * kk)
    fk = ratio * f0
    keep = fk < 0.42 * SR
    kk, ratio, fk = kk[keep], ratio[keep], fk[keep]
    ratio = np.where(ratio > 1.0029 * kk, ratio, kk)                    # stiffness matters once it is worth 5 cents
    beta = rng.uniform(*p["beta"])
    fp = (p["fp"][0] + (p["fp"][1] - p["fp"][0]) * vel ** 1.3) * 2.0 ** (2.0 * (tone - 0.5))
    gamma = p["gamma"][0] + (p["gamma"][1] - p["gamma"][0]) * vel       # a soft pluck is rounder
    amp = np.sin(np.pi * kk * beta) / kk ** gamma / (1.0 + (fk / fp) ** 2) ** (0.5 * p["lp_order"])
    amp *= np.abs(filt.response(fk, p["body"])) * db2lin(rng.uniform(-1.2, 1.2, kk.size))
    dfk = (fk - fk[0]) / 1000.0
    t60 = 1.0 / (1.0 / t1 + p["alpha"] * dfk + p["beta2"] * (dfk * dfk + 2.0 * dfk * fk[0] / 1000.0))
    tau = t60 / 6.908
    trel = p["rel"] / 6.908 / (1.0 + 0.5 * np.log2(kk))                # letting go damps the high partials first
    if choke is not None and choke < gate + 0.5 * p["rel"]:
        gate = min(gate, choke)                                          # the same string is plucked again
        trel = np.full(kk.size, 0.05 / 6.908)
    a0 = float(np.max(np.abs(amp)))
    drop = math.log(1400.0)                                              # a partial is dropped 63 dB under the loudest
    life = np.minimum(tau * np.log(np.maximum(np.abs(amp) / (a0 / 1400.0), 1.0)), gate + trel * drop)
    # Two sample rates: 0.149 s after the pluck (0.349 s if a partial above 4.6 kHz is then still within
    # 50 dB of the loudest) the partials above 4.6 kHz are let go and the rest of the note is computed at
    # 12 kHz; it joins a bus that the caller interpolates once per phrase. The two renderings cross-fade
    # over 21 ms.
    hs = hop / SR
    top = fk > _XF
    j_x = _SEGJ[3] if np.any(top & (np.abs(amp) * np.exp(-_SEGJ[2] * hs / tau) > a0 / 316.0)) else _SEGJ[2]
    t_x = j_x * hs
    life = np.where(top, np.minimum(life, t_x - 0.012), life)           # (their 12 ms fade ends where the tail begins)
    dur = float(min(np.max(life) + 0.02, 14.0))
    n = int(dur * SR)
    m = -(-n // hop) + 2
    tc = np.arange(m) * (hop / SR)
    cz = p["tens"] * vel * vel * np.exp(-tc / p["tens_tau"])           # a hard pluck stretches the string: sharp, settling
    if cents is not None:
        cz = cz + np.interp(tc, np.arange(len(cents)) * (hop / SR), cents)
    phi = np.cumsum(_up(f0 * np.exp2(cz / 1200.0), n, hop)) * (TAU / SR)
    phc = np.concatenate([[0.0], phi[hop - 1::hop]])
    if phc.shape[0] < m:
        phc = np.concatenate([phc, np.full(m - phc.shape[0], phc[-1])])
    # the two polarisations leave the pluck in phase and drift apart, the upper partials first
    dph = rng.uniform(-0.4, 0.4, kk.size)
    dfr = rng.uniform(0.3, 1.0, kk.size) * p["det"] * np.sqrt(kk) * rng.choice((-1.0, 1.0), kk.size)
    rho = p["rho"] * (0.5 + mac["motion"])
    # The string drives the bridge with a pulse train (every partial in step); what the soundboard
    # radiates is not a pulse train, its overlapping modes turn each partial by a different angle.
    # Here partial k arrives frac(q k^2) of a cycle late - the same pattern on every string, so the
    # waveform is spread over the whole period and no note is louder than its neighbours. On the harp
    # the delays are whole quarter cycles: a partial is then a sine or a cosine, not both, and the bank
    # has one amplitude row per partial to interpolate instead of two (a fifth of the cost of a phrase).
    # q is chosen by measurement: koto for the lowest crest factor (it stays the quietest patch), harp
    # for a middling one that is even over the range and lets chords and arpeggios add up no higher
    # than strings in step would (the pattern with the lowest crest makes the harp 3 dB louder at the
    # same peak, and an arpeggio of ringing strings then runs into the safety limiter).
    bph = (p["phase_q"] * kk * kk) % 1.0
    if p["phase_n"]:
        bph = np.floor(bph * p["phase_n"] + 1e-9) / p["phase_n"]         # (1e-9: a product that should be whole)
    bph = TAU * bph
    out = np.zeros(min(n, (j_x + _XJ + 1) * hop))
    tail = np.zeros(max(0, -(-(n - j_x * hop) // _DEC)))
    edges = list(_SEGJ) + [m - 1]
    for j0, j1 in zip(edges[:-1], edges[1:]):
        if j0 >= m - 1:
            break
        alive = np.nonzero((life > 0.0) & (life + 0.012 > j0 * hs))[0]   # (a partial fades for 12 ms after its life)
        if alive.size == 0:
            break
        low = j0 >= j_x
        if j1 == j_x:
            j1 += _XJ                                                    # the full-rate part overlaps the 12 kHz part
        j1 = min(m - 1, j1)
        if j1 <= j0:
            continue
        ks = int(alive[-1]) + 1
        tt = tc[j0:j1 + 1][None, :]
        e = (1.0 - rho) * np.exp(-tt / tau[:ks, None]) + rho * np.exp(-tt / (1.8 * tau[:ks, None])) * np.cos(
            TAU * dfr[:ks, None] * tt + dph[:ks, None])
        e *= np.exp(-np.maximum(tt - gate, 0.0) / trel[:ks, None]) * amp[:ks, None]
        e *= np.clip((life[:ks, None] + 0.012 - tt) / 0.012, 0.0, 1.0)   # faded out, then skipped by the bank
        xf = _sstep((tt - t_x) / (_XJ * hs))
        e *= xf if low else 1.0 - xf
        th = (ratio[:ks, None] - kk[:ks, None]) * phc[j0:j1 + 1][None, :] + bph[:ks, None]
        a_s, b_s = j0 * hop, min(n, j1 * hop)
        if low:
            seg = _bank(phi[a_s:b_s:_DEC], e * np.cos(th), e * np.sin(th), hop // _DEC)
            i_s = (a_s - j_x * hop) // _DEC
            tail[i_s:i_s + seg.shape[0]] += seg[: tail.shape[0] - i_s]
        else:
            b_s = min(b_s, out.shape[0])
            out[a_s:b_s] += _bank(phi[a_s:b_s], e * np.cos(th), e * np.sin(th), hop)
    k_on = max(2, int(p["onset"] * SR))
    out[:k_on] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k_on) / k_on)
    # level: three quarters by the peak, one quarter by the energy of the first 120 ms (peak alone makes
    # a pluck whose partials happen to pile up quiet, energy alone lets the peak wander by 2 dB)
    k_e = min(out.shape[0], int(0.12 * SR))
    r = math.sqrt(float(np.mean(out[:k_e] ** 2)))
    pk = float(np.max(np.abs(out)))
    g = 1.0 / (pk ** _PKW * (r * p["crest"]) ** (1.0 - _PKW)) if r > 1e-12 else 1.0
    return out * g, tail * g, j_x * hop


def _koto_bend(vel, gate, rng, amount):
    """Left-hand ornament of a koto note as a pitch curve in cents at the slow control rate, or None.
    Pressing the string behind the bridge can only raise the pitch, so a note is plucked low and
    pushed up to pitch (ato-oshi), flicked up and back (tsuki-iro), rocked upwards (yuri) or let go
    a little flat and brought back (hiki-iro). About 30 % of the notes longer than 0.2 s at motion 0.5."""
    if amount <= 0.0 or gate < 0.2 or rng.random() > 0.6 * amount:
        return None
    hop = _HOP_SLOW
    m = int((gate + 0.6) * SR) // hop + 4
    t = np.arange(m) * (hop / SR)
    kind = rng.random()
    c = np.zeros(m)
    if kind < 0.4:                                        # pluck a semitone or a tone low, push up
        dep = -100.0 if rng.random() < 0.6 else -200.0
        hold = rng.uniform(0.03, 0.07)
        c += dep * (1.0 - _sstep((t - hold) / rng.uniform(0.07, 0.13)))
    elif kind < 0.65:                                     # quick push and release
        dep = 100.0 if rng.random() < 0.7 else 200.0
        t0 = rng.uniform(0.07, 0.12)
        up = rng.uniform(0.035, 0.06)
        c += dep * (_sstep((t - t0) / up) - _sstep((t - t0 - up - 0.02) / (up * 1.4)))
    elif kind < 0.9 and gate > 0.45:                      # yuri: the pressing hand rocks, the pitch pulses upwards
        dly = rng.uniform(0.14, 0.22)
        c += rng.uniform(14.0, 26.0) * _sstep((t - dly) / 0.2) * 0.5 * (1.0 - np.cos(TAU * rng.uniform(5.0, 6.2) * (t - dly)))
    else:                                                 # ease the string a little flat and back
        t0 = rng.uniform(0.06, 0.1)
        c -= rng.uniform(25.0, 45.0) * (_sstep((t - t0) / 0.07) - _sstep((t - t0 - 0.1) / 0.12))
    return c


def _plucked(p, notes, n_dur, tune, seed, mac):
    """Polyphonic plucked instrument -> (2, n): one ``_string`` per note plus the finger / plectrum
    noise and the knock of the body, placed by pitch across a narrow stereo image."""
    name = p["name"]
    air, width = mac["air"], mac["width"]
    last = max(e[0] + e[1] for e in notes)
    n = int((min(max(n_dur / SR, last), n_dur / SR + _MAX_TAIL) + p["rel"] * 1.2 + 0.5) * SR)
    # the body answers every pluck with a short thump of its lowest modes; three variants per phrase
    nk = int(0.3 * SR)
    rng0 = rng_for("leads.body", name, int(seed))
    tk = np.arange(nk) / SR
    kshape = _sstep(tk / 0.003) * _sstep((0.3 - tk) / 0.05)
    knocks = []
    for _ in range(3):
        kf = np.array([f for f, _, _ in p["knock"]]) * (1.0 + 0.01 * rng0.standard_normal(len(p["knock"])))
        ka = np.array([a for _, a, _ in p["knock"]]) * db2lin(rng0.uniform(-3.0, 3.0, len(p["knock"])))
        kx = gen.modal(kf, ka, np.array([d for _, _, d in p["knock"]]), nk, phases=rng0.uniform(-0.6, 0.6, len(p["knock"])))
        kx = filt.eq(kx * kshape, [("hp", 90.0, 0.7)], tail=0.0)[:nk] * kshape
        knocks.append(kx / (float(np.max(np.abs(kx))) + 1e-30))
    nc = int(0.03 * SR)
    tcl = np.arange(nc) / SR
    cenv = _sstep(tcl / 0.0004) * np.exp(-tcl / (p["click_ms"] * 0.001 / 2.3))
    if name == "koto":                                    # slide = bend the ringing string to the new pitch
        events = []
        for e in notes:
            pr = events[-1] if events else None
            if e[4] and pr and abs(e[2] - pr[2]) <= 3.01 and pr[0] + 0.03 < e[0] < pr[0] + pr[1] + 0.3:
                pr[5].append((e[0] - pr[0], 100.0 * (e[2] - pr[2])))
                pr[1] = max(pr[1], e[0] + e[1] - pr[0])
            else:
                events.append([e[0], e[1], e[2], e[3], e[4], []])
    else:
        events = [[e[0], e[1], e[2], e[3], e[4], []] for e in notes]
    hp_c = filt.response(np.fft.rfftfreq(8192, 1.0 / SR), [("hp", p["body_hp"], 0.7)])
    n4 = _even_fast(n // _DEC + 256)
    out = np.zeros((2, n4 * _DEC))
    bus = np.zeros((2, n4))                                 # the late parts of all strings, at SR / 4
    used = 0
    for idx, (t0, d, mn, vel, _s, bends) in enumerate(events):
        rng = rng_for("leads.pluck", name, int(seed), idx, round(mn, 3))
        # no instrument is tuned exactly: every string sits within 1.5 cents, the same in every phrase
        mist = 0.015 * float(rng_for("leads.tuning", name, int(round(mn))).uniform(-1.0, 1.0))
        f0 = float(midi_to_hz(mn + mist + tune / 100.0))
        choke = None
        for other in events[idx + 1:]:
            if abs(other[2] - mn) < 0.5:
                choke = other[0] - t0 - 0.006
                break
        cents = None
        if name == "koto":
            if bends:
                hop = _HOP_SLOW
                mm = int((d + 1.0) * SR) // hop + 4
                tt = np.arange(mm) * (hop / SR)
                cents = np.zeros(mm)
                prev = 0.0
                for (tb, cv) in bends:
                    _step(cents, tt, tb - 0.02, 0.09, cv - prev)
                    prev = cv
            else:
                cents = _koto_bend(vel, d, rng, mac["motion"])
        x, tail, off = _string(p, f0, vel, d, rng, mac, cents, choke)
        lev = float(_target(mn, _PEAK_DB)) * float(_vel_gain(vel)) * db2lin(rng.uniform(-0.3, 0.3))
        i0 = int(round(t0 * SR / 4.0)) * 4                   # on the grid of the 12 kHz bus
        # the pluck itself: finger / plectrum noise at the string's place, the knock of the body in the middle
        cl = _shaped(nc, p["click_spec"], rng)[0] * cenv
        y = np.zeros(max(x.shape[0], nc))
        y[: x.shape[0]] = x * lev
        y[:nc] += cl * (lev * db2lin(p["click_db"] + 12.0 * (air - 0.5)) * (0.5 + 0.9 * vel))
        kg = lev * db2lin(p["knock_db"] + 8.0 * (air - 0.5)) * (0.6 + 0.6 * vel) * min(1.6, max(0.5, (f0 / 300.0) ** 0.3))
        kn = knocks[int(rng.integers(0, 3))] * (kg * rng.choice((-1.0, 1.0)))
        # noise, knock and the high-pass of the body (applied to the sum below) move the peak of the note
        # by up to 1 dB either way: measure it on the first 85 ms and take three quarters of that out again
        k_c = min(4096, y.shape[0])
        comp = np.zeros(8192)
        comp[:k_c] = y[:k_c] + kn[:k_c]
        pk_c = float(np.max(np.abs(np.fft.irfft(np.fft.rfft(comp) * hp_c, 8192)[:k_c])))
        if pk_c > 1e-12:
            corr = (lev * float(np.max(np.abs(x))) / pk_c) ** _PKW
            y *= corr
            kn = kn * corr
            lev *= corr
        pan = 0.0
        if width > 0.0 and f0 > 160.0:
            pan = (width / 0.5) * p["pan"] * float(np.clip((mn - 69.0) / 24.0, -1.0, 1.0)) + 0.04 * rng.uniform(-1.0, 1.0)
            pan *= min(1.0, (f0 - 160.0) / 160.0)
        gl, gr = pan_gains(pan)
        gl, gr = gl * math.sqrt(2.0), gr * math.sqrt(2.0)
        seg = y[: max(0, n - i0)]
        out[0, i0:i0 + seg.shape[0]] += seg * gl
        out[1, i0:i0 + seg.shape[0]] += seg * gr
        kseg = kn[: max(0, n - i0)]
        out[:, i0:i0 + kseg.shape[0]] += kseg
        i4 = (i0 + off) // _DEC
        tseg = tail[: max(0, n // _DEC - i4)]
        bus[0, i4:i4 + tseg.shape[0]] += tseg * (lev * gl)
        bus[1, i4:i4 + tseg.shape[0]] += tseg * (lev * gr)
        used = max(used, i0 + max(seg.shape[0], kseg.shape[0]), (i4 + tseg.shape[0]) * _DEC)
    # interpolate the 12 kHz bus (exact: it holds nothing above 5.2 kHz) by padding its spectrum, add it
    nf = n4 * _DEC
    sp = np.fft.rfft(out, axis=1)
    lo = np.fft.rfft(bus, axis=1)
    lo[:, n4 // 2] *= 0.5
    sp[:, : n4 // 2 + 1] += lo * _DEC
    # Every partial of a plucked string starts on the same slope, which adds up to a thump reaching down
    # to DC. A body radiates nothing below its lowest resonance: high-pass the sum there, and keep
    # everything under 150 Hz in the middle.
    f = np.fft.rfftfreq(nf, 1.0 / SR)
    mid = 0.5 * (sp[0] + sp[1]) * _resp(f, [("hp", p["body_hp"], 0.7)])
    side = 0.5 * (sp[0] - sp[1]) * _resp(f, [("bhp", 150.0, 4)])
    return np.fft.irfft(np.stack([mid + side, mid - side]), nf, axis=1)[:, : max(used, n_dur)]


# ----------------------------------------------------------------------------- finishing

def _stereo(mid, side, width, seed_key):
    """Mono voice -> narrow stereo. The tone gets a touch of smooth all-pass decorrelation above
    300 Hz (L / R phase differences of a few degrees), the breath and the detuned copies sit a
    little wider; width 0 returns identical channels."""
    if width <= 0.0:
        return np.stack([mid, mid])
    n = mid.shape[0]
    amt = 0.06 * (width / 0.5) if width <= 0.5 else 0.06 + 0.24 * ((width - 0.5) / 0.5) ** 1.4
    pad = 4096                                               # room for the two-sided all-pass response
    buf = np.zeros(n + 2 * pad)
    buf[pad:pad + n] = mid
    st = fx.decorrelate(buf, amt, seed=seed_key, f_lo=300.0)[:, pad:pad + n]
    # Turning phases is not causal: a little of every onset (-50 dB, falling off as 1 / t) is smeared
    # into the silence before it. Use the turned signal only while the voice sounds (within 50 dB of
    # its peak; the gate moves in 2 ms steps) and the untouched one, which is silent there, elsewhere.
    blk = 96
    nb = -(-n // blk)
    e = np.abs(pad_to(mid, nb * blk)).reshape(nb, blk).max(axis=1)
    e = np.maximum(e, np.concatenate([[0.0], e[:-1]]))
    pk = float(np.max(e))
    if pk > 0.0:
        gate = np.interp(np.arange(n), (np.arange(nb) + 0.5) * blk, _sstep(e / (0.003 * pk)))
        st = mid[None, :] + gate[None, :] * (st - mid[None, :])
    if side is not None:
        sd = side * min(1.6, width / 0.5)
        st[0] += sd
        st[1] -= sd
    return st


def _deliver(y, n_dur):
    """Safety limit, trim the release tail (never shorter than the phrase), float32."""
    y = np.array(y, dtype=np.float64)
    if y.shape[-1] < n_dur:
        y = pad_to(y, n_dur)
    k = min(48, y.shape[-1])
    y[:, :k] *= np.arange(k) / k                             # a note at t = 0 still starts from zero
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    if pk > 0.75:
        y = soft_limit(y, 0.98)
        if pk > 0.9:                                         # a limiter working hard leaves an offset: block it
            y = np.clip(filt.eq(y, [("hp", 20.0, 0.7)], tail=0.0)[:, : y.shape[-1]], -1.0, 1.0)
    if pk <= 1e-9:
        return np.zeros((2, n_dur), dtype=np.float32)
    tail = trim_tail(y, -72.0, pad=0.02)
    if tail.shape[-1] < n_dur:
        tail = pad_to(tail, n_dur)
    return np.ascontiguousarray(tail, dtype=np.float32)


# ----------------------------------------------------------------------------- public API

def phrase(patch: str = "flute", notes: list = (), dur: float = 2.0, tune: float = 0.0, seed: int = 0,
           macro: dict | None = None, vowels: tuple | list = ()) -> np.ndarray:
    """Render a lead phrase -> float32 (2, n), n >= round(dur * SR) (the release tail is appended).

    ``notes``: [[t, dur, midi, vel], ...] or [[t, dur, midi, vel, slide], ...] in seconds from the
    phrase start. Mono patches (flute, pan, ocarina, vox, glide) play one line: ``slide`` = 1 ties
    the note to the previous one (no new attack, the pitch glides), and so does a note that overlaps
    the previous one by more than 12 ms. harp and koto are polyphonic; on the koto ``slide`` bends
    the ringing string to the new pitch. For vox, optional ``vowels`` gives a target (0 = ooh,
    0.5 = oh, 1 = ah) per sounding note in time order. Omit it for one vowel throughout.
    """
    patch = patch if isinstance(patch, str) and patch in INFO else "flute"
    dur = _num(dur, 2.0, 1.0 / SR, 120.0)
    tune = _num(tune, 0.0, -2400.0, 2400.0)
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = 0
    mac = _macros(patch, macro)
    n_dur = max(1, int(round(dur * SR)))
    if patch in _PLUCK:
        p = _PLUCK[patch]
        nl = _notes(notes, dur, p["lo"], p["hi"])
        if not nl:
            return np.zeros((2, n_dur), dtype=np.float32)
        y = _plucked(p, nl, n_dur, tune, seed, mac)
        y = _age(y, mac["age"], seed)
        return _deliver(y, n_dur)
    p = _WIND.get(patch) or (_VOX if patch == "vox" else _GLIDE)
    nl = _mono_notes(_notes(notes, dur, p["lo"], p["hi"]))
    if not nl:
        return np.zeros((2, n_dur), dtype=np.float32)
    age = mac["age"]
    stretch = 1.0
    if patch == "vox" and age > 0.5:
        stretch = 1.0 + 1.2 * ((age - 0.5) / 0.5) ** 1.2
    last = max(e[0] + e[1] for e in nl)
    tail = 14.0 * p["rel"] * max(1.0, p["brel"]) + 0.08
    n = int(min(max(dur, last) + tail, dur + _MAX_TAIL) * SR) + 8
    hop = _HOP if patch in _WIND else _HOP_SLOW
    wow = 14.0 * max(0.0, age - 0.6)
    pf = _perform(p, nl, n, hop, tune, seed, mac["motion"], wow)
    if patch in _WIND:
        mid, side = _wind(p, pf, n, seed, mac)
    elif patch == "vox":
        mid, side = _vox(pf, n, seed, mac, stretch, nl, vowels)
    else:
        mid, side = _glide(pf, n, seed, mac)
    mid = _age(mid, age, seed)
    if side is not None and age >= 0.15:
        rate = 44100.0 * (16000.0 / 44100.0) ** (age ** 1.3)
        side = filt.eq(side, [("blp", 0.42 * rate, 6)], tail=0.0)
    y = _stereo(mid, side, mac["width"], PATCHES.index(patch) + 11)
    return _deliver(y, n_dur)


# ----------------------------------------------------------------------------- sound sheet and self-test

_BEAT = 60.0 / 165.0

# original demonstration lines: (beat, length in beats, midi, velocity[, slide])
_DEMO_LINE = [(0, 1.5, 69, 0.8), (1.5, 0.5, 72, 0.7, 1), (2, 2.2, 74, 0.85, 1),
              (4.5, 0.5, 77, 0.7), (5, 1, 76, 0.75, 1), (6, 0.5, 74, 0.65), (6.5, 0.5, 72, 0.6, 1), (7, 1.6, 69, 0.75),
              (9, 0.5, 67, 0.6), (9.5, 0.5, 69, 0.65, 1), (10, 1, 72, 0.8), (11, 0.5, 74, 0.7), (11.5, 0.5, 77, 0.75, 1),
              (12, 2, 79, 0.9, 1), (14, 0.5, 77, 0.7, 1), (14.5, 1.5, 74, 0.8, 1)]
_DEMO_HARP = ([(i * 0.5, 2.5, m, 0.55 + 0.3 * ((i * 5) % 4) / 3) for i, m in enumerate(
    [50, 57, 62, 65, 69, 76, 74, 69, 46, 53, 58, 62, 65, 69, 74, 77, 43, 50, 55, 58, 62, 65, 70, 74, 45, 52, 57, 62, 64, 69])]
    + [(15.0, 3.0, 74, 0.8), (15.08, 3.0, 76, 0.75), (15.16, 3.0, 81, 0.85)])
_DEMO_KOTO = [(0, 1, 62, 0.8), (1, 0.5, 67, 0.7), (1.5, 0.5, 69, 0.75), (2, 1, 70, 0.85), (3, 1, 69, 0.7),
              (4, 0.25, 74, 0.8), (4.25, 0.25, 74, 0.6), (4.5, 0.5, 74, 0.75), (5, 0.5, 70, 0.7), (5.5, 0.5, 69, 0.65), (6, 2, 67, 0.85),
              (8, 0.5, 62, 0.7), (8.5, 0.5, 63, 0.6), (9, 1, 67, 0.8), (10, 1, 69, 0.8), (11, 1, 70, 0.75, 1),
              (12, 0.5, 74, 0.9), (12.5, 0.5, 70, 0.7), (13, 0.5, 69, 0.7), (13.5, 0.5, 67, 0.65), (14, 2, 62, 0.85), (14.02, 2, 50, 0.7)]


def _demo_notes(patch, bars=4):
    line = _DEMO_HARP if patch == "harp" else _DEMO_KOTO if patch == "koto" else _DEMO_LINE
    shift = {"ocarina": 5, "glide": 12, "pan": -2}.get(patch, 0)
    return [[e[0] * _BEAT, e[1] * _BEAT, e[2] + shift, e[3]] + ([e[4]] if len(e) > 4 else [])
            for e in line if e[0] < 4 * bars]


def _write_wav(path, x):
    import wave
    pcm = (np.clip(np.asarray(x, dtype=np.float64).T, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def _sheet(outdir):
    """Labelled sound sheet: per patch a phrase, a walk over the range, a velocity ladder and macro extremes."""
    import os
    os.makedirs(outdir, exist_ok=True)
    gap = np.zeros((2, int(0.25 * SR)), dtype=np.float32)
    for patch in PATCHES:
        lo, hi = INFO[patch]["range"]
        ring = 3.0 if not INFO[patch]["sustained"] else 0.9
        _write_wav(os.path.join(outdir, f"leads_{patch}_phrase.wav"), phrase(patch, _demo_notes(patch), 16 * _BEAT, seed=1))
        walk = [[i * 0.5, 0.5 * ring, m, 0.8] for i, m in enumerate(range(int(lo), int(hi) + 1, 3))]
        _write_wav(os.path.join(outdir, f"leads_{patch}_notes.wav"), phrase(patch, walk, 0.5 * len(walk) + 0.2, seed=2))
        vels = [[i * 1.0, 0.8, 69, v] for i, v in enumerate((0.2, 0.4, 0.6, 0.8, 1.0))]
        _write_wav(os.path.join(outdir, f"leads_{patch}_velocity.wav"), phrase(patch, vels, 5.0, seed=3))
        parts = []
        short = _demo_notes(patch, 2)
        for key in INFO[patch]["macros"]:
            for val in (0.0, 1.0):
                parts += [phrase(patch, short, 8 * _BEAT, seed=4, macro={key: val}), gap]
        _write_wav(os.path.join(outdir, f"leads_{patch}_macros.wav"), np.concatenate(parts, axis=-1))
        print(f"leads_{patch}_*.wav  phrase / notes {lo}..{hi} step 3 / velocity 0.2..1.0 at A4 / macros "
              + " ".join(f"{k}=0,1" for k in INFO[patch]["macros"]))
    return 0


def _selftest():
    """Every patch, unknown names, extreme arguments and empty note lists: shape, dtype, finiteness,
    peak, DC, determinism; the level calibration table; the CPU budget. Returns the number of failures."""
    import time
    fails = []

    def check(label, y, n_min):
        ok = (isinstance(y, np.ndarray) and y.ndim == 2 and y.shape[0] == 2 and y.shape[1] >= n_min
              and y.dtype == np.float32 and y.flags["C_CONTIGUOUS"] and bool(np.all(np.isfinite(y))))
        if ok and y.size:
            ok = float(np.max(np.abs(y))) <= 1.0 and abs(float(np.mean(y))) < 1e-3
        if not ok:
            fails.append(label)
        return ok

    nan = float("nan")
    extreme = [
        dict(notes=[], dur=1.0), dict(notes=None, dur=0.5), dict(notes=[[5.0, 1.0, 69, 0.8]], dur=1.0),
        dict(notes=[[0, 0.5, 69, 0.8]], dur=0.0), dict(notes=[[0, 0.5, 69, 0.8]], dur=-3.0), dict(notes=[[0, 0.5, 69, 0.8]], dur=nan),
        dict(notes=[[-1.0, 2.0, 200, 5.0], [0.1, 1e9, -40, -1.0, 1], [nan, 1, 60, 1], ["x"], [0.2], None, [0.5, 0.2, 64, nan]], dur=1.0),
        dict(notes=[[0.0, 0.001, 69, 1.0]], dur=0.02),
        dict(notes=[[i * 0.004, 0.02, 48 + (i * 7) % 40, 1.0, i % 2] for i in range(400)], dur=1.0),
        dict(notes=[[0, 1, 69, 1.0], [0, 1, 76, 1.0], [0, 1, 81, 1.0], [0, 1, 45, 1.0], [0.5, 2, 93, 1.0, 1]], dur=1.0, tune=2400.0,
             macro={"tone": 1.0, "motion": 1.0, "air": 1.0, "age": 1.0, "width": 1.0, "drive": 1.0, "detune": 1.0, "vowel": 0.0}),
        dict(notes=((0, 1.0, 69.5, 0.5), (0.3, 0.4, 71, 0.02, 1)), dur=1.0, tune=-1e9, seed=-7,
             macro={"tone": -5, "motion": 0.0, "air": 0.0, "age": 0.0, "width": 0.0, "drive": "abc", "zzz": 3, "detune": None}),
        dict(notes=[[0.0, 0.5, 60, 0.9], [0.5, 0.5, 72, 0.9, 1]], dur=1.0, seed=2 ** 40, macro={"age": 0.75}),
        dict(notes=[[0.0, 0.5, 57, 1.0], [0.5, 0.4, 84, 1.0]], dur=1.0, macro={"age": 0.0, "drive": 1.0, "air": 1.0, "tone": 1.0}),
    ]
    print("leads self-test")
    for patch in PATCHES + ("no-such-patch", None, 42):
        for i, kw in enumerate(extreme):
            n_min = max(1, int(round(_num(kw.get("dur", 2.0), 2.0, 1.0 / SR, 120.0) * SR)))
            try:
                y = phrase(patch, **kw)
                ok = check(f"{patch}/extreme{i}", y, n_min)
                if ok and i in (6, 9) and not np.array_equal(y, phrase(patch, **kw)):
                    fails.append(f"{patch}/extreme{i}/determinism")
            except Exception as exc:                        # noqa: BLE001 - a builder must never raise
                fails.append(f"{patch}/extreme{i}: {type(exc).__name__}: {exc}")
    if not np.array_equal(phrase("no-such-patch", _demo_notes("flute"), 2.0, seed=3), phrase("flute", _demo_notes("flute"), 2.0, seed=3)):
        fails.append("unknown patch does not fall back to flute")
    print(f"  robustness: {len(PATCHES) + 3} names x {len(extreme)} argument sets, {len(fails)} failures")
    print("  patch     calibration (A4, vel 0.8)        4 bars @165   tail   determinism")
    for patch in PATCHES:
        cal = phrase(patch, [[0.0, 1.0, 69, 0.8]], 1.0, 0.0, 0).astype(np.float64)
        if INFO[patch]["sustained"]:
            val = 20.0 * math.log10(float(np.sqrt(np.mean(cal[:, :SR] ** 2))) + 1e-12)
            sus = 20.0 * math.log10(float(np.sqrt(np.mean(cal[:, int(0.35 * SR):int(0.95 * SR)] ** 2))) + 1e-12)
            good = abs(val + 18.0) <= 1.5 and abs(sus + 18.0) <= 1.5
            txt = f"RMS {val:6.2f} dB (sustain {sus:6.2f})"
        else:                                                # the peak of a pluck depends a little on the pluck
            pks = [20.0 * math.log10(float(np.max(np.abs(phrase(patch, [[0.0, 1.0, 69, 0.8]], 1.0, 0.0, sd)))) + 1e-12)
                   for sd in range(6)]
            val = pks[0]
            good = all(abs(v + 10.0) <= 1.5 for v in pks)
            txt = f"peak {val:6.2f} dB ({min(pks):6.2f}..{max(pks):6.2f})"
        if not good:
            fails.append(f"{patch}/calibration {val:.2f}")
        notes, dur = _demo_notes(patch), 16 * _BEAT
        best = 9.9
        for rep in range(9):                                 # best of 3; up to 9 on a machine busy with other jobs
            t0 = time.perf_counter()
            y = phrase(patch, notes, dur, 0.0, 1)
            best = min(best, time.perf_counter() - t0)
            if rep >= 2 and best <= 0.35:
                break
        check(f"{patch}/demo", y, int(round(dur * SR)))
        same = np.array_equal(y, phrase(patch, notes, dur, 0.0, 1)) and not np.array_equal(y, phrase(patch, notes, dur, 0.0, 2))
        if not same:
            fails.append(f"{patch}/determinism")
        if best > 0.35:
            fails.append(f"{patch}/cpu {1000 * best:.0f} ms")
        print(f"  {patch:8s}  {txt}  {'ok ' if good else 'BAD'}  {1000 * best:5.0f} ms   {y.shape[1] / SR - dur:5.2f} s   {'ok' if same else 'BAD'}")
    for f in fails:
        print("  FAIL", f)
    print("  result:", "all passed" if not fails else f"{len(fails)} failed")
    return len(fails)


def _main(argv):
    if len(argv) > 1 and argv[1] == "--selftest":
        return 1 if _selftest() else 0
    if len(argv) > 1 and argv[1] not in ("-h", "--help"):
        return _sheet(argv[1])
    print("usage: python3 -m junglekit.audio.leads OUTDIR      write the labelled sound sheet\n"
          "       python3 -m junglekit.audio.leads --selftest  robustness, calibration and CPU checks")
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv))
