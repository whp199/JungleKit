# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recorded vowels, sliced vocal lines and one-bar DJ cuts.

The bank receives the id and file hash of each recording it needs. Vowel requests
also include the period in samples of the prepared take. No file or bank state is
needed to decide which notes to sing. If a take has gone away, render the original
phrase or reverse cymbal with the same timing.
"""
from __future__ import annotations

import math

import numpy as np

from . import leads, sampler, sfx
from .core import SR, db2lin, midi_to_hz, rng_for

VERSION = 1


def _grain(x, period, hz, held=None):
    """Scan a sung vowel once in the allotted time, at the pitch of the melody.

    The source has evenly spaced glottal pulses. At each pulse of the new note,
    centre a grain on a nearby pulse of the source. Crossfade into the next
    grain over one pitch period. Holding a note slows down the change of colour
    inside the vowel without slowing down the pitch or looping the attack.
    """
    p = period
    if not 48 <= p <= 512 or x.ndim != 1 or len(x) < 8 * p + 1600:
        raise ValueError("bad vowel recording")
    # Keep clear of the file fades on both sides.
    last = (len(x) - 1600) // p - 2
    phase = np.cumsum(hz / SR)
    whole = phase.astype(np.int32)
    frac = phase - whole
    # Follow the natural duration where possible. The start of a short note
    # still has a little motion through the source.
    count = int(whole[-1]) + 2
    if held is None:
        marks = p * np.rint(np.linspace(2, min(last, 2 + max(6, len(hz) / p)), count))
    else:
        # A line includes consonants. Let the attack pass at its original speed,
        # stretch the body to the sung duration, then hold for the envelope tail.
        # For a very short note play just the front of a long syllable.
        frames = np.interp(np.arange(count), phase, np.arange(len(hz)))
        attack = min(.035 * SR, held / 3, (last - 2) * p / 3)
        stop = min(last, 2 + 1.8 * held / p)
        marks = p * np.rint(np.interp(frames, [0, attack, held], [2, 2 + attack / p, stop]))
    # Let the mouth move a little with the pitch, as on a sampler, but limit
    # the shift of the formants at the top of the singer's register.
    width = np.clip(SR / hz, .74 * p, 1.20 * p)
    grid = np.arange(len(x))
    a = np.interp(marks[whole] + frac * width, grid, x)
    b = np.interp(marks[whole + 1] - (1.0 - frac) * width, grid, x)
    return a + leads._sstep(frac) * (b - a)


def phrase(patch="vox", notes=(), dur=2.0, tune=0.0, seed=0, macro=None, vowels=(), takes=()):
    """Same notes and breath envelopes as leads.phrase. A tie continues one take."""
    def model():
        return leads.phrase(patch, notes, dur, tune, seed, macro, vowels)

    if patch != "vox" or not takes:
        return model()
    p = leads._VOX
    if isinstance(takes[0], (tuple, list)) and len(takes[0]) == 5:
        p = dict(p, att=.028, scoop=32., scoop_t=.045)
    nl = leads._mono_notes(leads._notes(notes, dur, p["lo"], p["hi"]))
    if not nl or len(nl) != len(takes):
        return model()
    n = round((max(dur, max(t + d for t, d, *_ in nl)) + 0.55) * SR)
    mac = leads._macros(patch, macro)
    perf = leads._perform(p, nl, n, leads._HOP_SLOW, tune, seed, mac["motion"])
    freq = leads._up(midi_to_hz(perf.midi), n, perf.hop)
    mid = np.zeros(n)
    cache = {}
    starts = [i for i, onset in enumerate(perf.onsets) if onset[3] >= 0]
    blend = round(0.035 * SR)
    for k, i in enumerate(starts):
        j = starts[k + 1] if k + 1 < len(starts) else len(nl)
        left = round(nl[i][0] * SR)
        right = round(nl[j][0] * SR) if j < len(nl) else n
        # A rest lets the old note decay. Overlap the recordings only through the new attack.
        end = min(right + blend, n, round((nl[j - 1][0] + nl[j - 1][1] + .55) * SR))
        try:
            name, sha, period, *bounds = takes[i]
            key = (name, sha)
            if key not in cache:
                cache[key] = sampler.audio(name, sha)
            x = cache[key]
            held = None
            if bounds:
                a, b = bounds
                if not 0 <= a < b <= len(x):
                    raise ValueError("bad vocal cut")
                x = x[a:b]
                held = max(1, min(right, round((nl[j - 1][0] + nl[j - 1][1]) * SR)) - left)
            y = _grain(x, period, freq[left:end], held)
        except (ValueError, TypeError, IndexError):
            return model()
        rms = float(np.sqrt(np.mean(y * y)))
        if rms < 1e-5:
            return model()
        y /= rms
        if i:
            length = min(len(y), blend)
            y[:length] *= leads._sstep(np.arange(length) / blend)
        if end > right:
            y[right - left:] *= 1.0 - leads._sstep(np.arange(end - right) / blend)
        mid[left:end] += y
    # The recorded syllables measured 1 dB louder than the model at equal RMS.
    envelope = leads._target(perf.note, leads._RMS_DB + p["trim"] - 1.0) * perf.lvl * perf.env
    mid *= leads._up(envelope, n, perf.hop)
    return leads._deliver(leads._stereo(mid, None, mac["width"], seed), round(dur * SR))


def pickup(dur, seed, clip, steps, pattern):
    """Cue a call or a turntable gesture into the space of a reverse cymbal.

    The last cut is clear and complete. Behind it in time, optional quieter
    fragments answer the rhythm of the last beat. All cuts end before the drop.
    """
    try:
        x = sampler.audio(*clip)
        if x.ndim != 1 or len(x) < 960:
            raise ValueError("bad pickup")
    except (ValueError, TypeError):
        return sfx.shot("revcym", dur=dur, seed=seed)
    n = round(dur * SR)
    step = n / steps
    rng = rng_for("turntable", pattern, clip[0])
    speed = float(rng.uniform(.93, 1.08))
    length = min(n, round(len(x) / speed))
    y = np.zeros(n)

    def paste(end, size, speed, gain):
        size = min(size, end, int(len(x) / abs(speed)))
        if size < 100:
            return
        part = np.interp(np.arange(size) * abs(speed), np.arange(len(x)), x)
        fade = min(size // 2, 500)
        ramp = leads._sstep(np.arange(fade) / fade)
        part[:fade] *= ramp
        part[-fade:] *= ramp[::-1]
        y[end - size:end] += gain * (part if speed > 0 else part[::-1])

    # Quantise the entry to a sixteenth, leaving at most one step of air.
    space = min(steps, math.ceil(length / step))
    start = round((steps - space) * step)
    paste(start + length, length, speed, 1.0)
    for back, size, rate, gain in (
        (), ((2, 2, 1., .52),), ((3, 1, 1.1, .36), (1, 1, 1., .58)),
        ((0, 3, -.92, .47),), ((4, 2, 1., .33), (1, 2, .96, .59)),
    )[pattern]:
        paste(start - round(back * step), round(size * step), speed * rate, gain)
    stereo = np.stack([y, y])
    # Quieter than the cymbal. Short speech stands out in the midrange.
    gain = min(db2lin(-20.0 - sfx._loudest_400ms(stereo)), .58 / max(1e-6, abs(y).max()))
    return (stereo * gain).astype(np.float32)
