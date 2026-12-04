# SPDX-License-Identifier: AGPL-3.0-or-later
"""Drum machines as the composer sees them: one door for the TR-808 and TR-909, and the layer kick.

``hit`` forwards to ``tr808.hit`` / ``tr909.hit`` and can run the result through a vintage sampler
(``color`` = a ``fx.SAMPLER_MODELS`` name), which is how most jungle records met these machines.

``kick`` is the kick that sits *under* a breakbeat. A sped-up funk break has a short, high kick
with no sub (body 95-135 Hz, gone after 60 ms); the weight on the records comes from a second,
synthetic layer. Two families of that layer are covered by one model with five numbers:

    gliding sine kick   pitch 250-420 Hz -> a tail of 44-62 Hz, time constant 5-13 ms (fast) or
                        27-32 ms (slow); level -20 dB after 100-240 ms; click 1-11 dB under the body
                        with a centroid of 2.3-7.5 kHz lasting 1-4 ms; clean (2nd harmonic <= -20 dB)
    soft two-step kick  pitch 110-280 Hz -> a tail of 44-62 Hz, time constant 10-14 ms; -20 dB after
                        125-165 ms; soft click 13-16 dB under the body; warm (2nd harmonic -6 dB,
                        3rd -14 dB)

The body is a sine whose frequency follows ``f1 + (f0 - f1) * exp(-t / tc)`` (plus an optional slow
sag), with explicit 2nd and 3rd harmonics for warmth, so the spectrum is exactly what was asked
for and nothing aliases. The composer lands the tail ``f1`` on the key note (F1..B1, under the body
of the break's own kick) and leaves the sweep's start where the sheet has it; ``tune`` (semitones)
moves the whole kick, sweep and tail together.
"""
from __future__ import annotations

import math

import numpy as np

from .core import SR, db2lin, rng_for, trim_tail

VERSION = 1

MACHINES = ("808", "909")


def _level(x: np.ndarray, vel: float) -> np.ndarray:
    """Peak -3 dBFS at vel 1.0, about 8.5 dB less at vel 0.5."""
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk <= 1e-9:
        return x
    v = float(np.clip(vel, 0.02, 1.0))
    return x * (db2lin(-3.0 + 28.0 * math.log10(v)) / pk)


def hit(machine: str = "808", voice: str = "bd", vel: float = 1.0, tune: float = 0.0, decay: float = 0.5,
        tone: float = 0.5, snappy: float = 0.5, seed: int = 0, color: str = "") -> np.ndarray:
    """One drum-machine hit -> mono float array (see ``tr808`` / ``tr909`` for the voices)."""
    if str(machine).strip() in ("909", "tr909", "TR-909"):
        from . import tr909 as mod
    else:
        from . import tr808 as mod
    x = np.asarray(mod.hit(voice=str(voice), vel=float(vel), tune=float(tune), decay=float(decay),
                           tone=float(tone), snappy=float(snappy), seed=int(seed)), dtype=np.float64)
    if color:
        from . import fx
        if color in fx.SAMPLER_MODELS and x.size:
            pk = float(np.max(np.abs(x)))
            y = np.asarray(fx.sampler_color(x, color), dtype=np.float64)
            pk2 = float(np.max(np.abs(y)))
            if pk2 > 1e-9:
                x = y * (pk / pk2)
    return x


def kick(f0: float = 300.0, f1: float = 65.0, tc: float = 0.012, t20: float = 0.16, click: float = -6.0,
         click_hz: float = 3000.0, warm: float = 0.0, sag: float = 0.0, gate: float = 0.0,
         vel: float = 1.0, tune: float = 0.0, seed: int = 0) -> np.ndarray:
    """The layer kick -> mono. ``f0`` -> ``f1`` Hz with time constant ``tc`` s; the level is 20 dB
    down after ``t20`` s (``gate`` > 0 cuts it there with a 12 ms fade instead); ``click`` is the
    click level in dB relative to the body peak at ``click_hz``; ``warm`` 0..1 adds 2nd / 3rd
    harmonic (1 = about -7 / -15 dB over the first 100 ms); ``sag`` 0..0.3 lets the tail sink further over 80 ms."""
    k = 2.0 ** (float(tune) / 12.0)
    f0 = float(np.clip(f0 * k, 60.0, 900.0))
    f1 = float(np.clip(f1 * k, 28.0, 200.0))
    f0 = max(f0, f1)
    tc = float(np.clip(tc, 0.002, 0.08))
    t20 = float(np.clip(t20, 0.03, 1.5))
    warm = float(np.clip(warm, 0.0, 1.0))
    sag = float(np.clip(sag, 0.0, 0.3))
    tau = t20 / math.log(10.0)
    dur = min(3.0, tau * math.log(10.0 ** (78.0 / 20.0)) + 0.02)
    if gate > 0.0:
        dur = min(dur, float(gate) + 0.02)
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f1 * (1.0 - sag * (1.0 - np.exp(-t / 0.08))) + (f0 - f1) * np.exp(-t / tc)
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    env = np.exp(-t / tau)
    att = int(0.0006 * SR)
    env[:att] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(att) / att)
    body = np.sin(ph)
    if warm > 0.0:
        h2 = db2lin(-40.0 + 37.0 * warm)
        h3 = db2lin(-46.0 + 35.0 * warm)
        e2 = np.exp(-t / (tau * 3.0))            # harmonics die a little faster than the fundamental
        body = body + h2 * e2 * np.sin(2.0 * ph + 0.6) + h3 * e2 * np.sin(3.0 * ph + 0.3)
    body = body * env
    # click: a few milliseconds of band-passed noise plus the edge of the trigger pulse
    rng = rng_for("machines.kick", int(seed), round(click_hz))
    nc = int(0.012 * SR)
    tcl = np.arange(nc) / SR
    w = rng.standard_normal(nc)
    fc = float(np.clip(click_hz, 800.0, 9000.0))
    spec = np.fft.rfft(w)
    ff = np.fft.rfftfreq(nc, 1.0 / SR)
    spec *= np.exp(-0.5 * (np.log2(np.maximum(ff, 1.0) / fc) / 0.7) ** 2)
    w = np.fft.irfft(spec, nc)
    w *= np.exp(-tcl / 0.0016) * (1.0 - np.exp(-tcl / 0.00012))
    pulse = np.exp(-tcl / 0.0004) * np.sin(2.0 * np.pi * fc * 0.6 * tcl)
    c = w / (np.max(np.abs(w)) + 1e-12) + 0.5 * pulse
    c *= db2lin(float(np.clip(click, -40.0, 0.0))) / (np.max(np.abs(c)) + 1e-12)
    x = body.copy()
    x[:nc] += c[:min(nc, n)] * float(np.max(np.abs(body)))
    if gate > 0.0:
        g = int(float(gate) * SR)
        k2 = int(0.012 * SR)
        if g + k2 < n:
            x[g:g + k2] *= np.linspace(1.0, 0.0, k2)
            x = x[:g + k2]
    fo = min(len(x), int(0.006 * SR))
    x[-fo:] *= np.linspace(1.0, 0.0, fo)
    return trim_tail(_level(x, vel), -78.0)


if __name__ == "__main__":      # sound sheet: python3 -m junglekit.audio.machines OUTDIR
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
    from tools.audio_report import write_wav

    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    sheets = {
        "kick_glide_fast": dict(f0=315.0, f1=70.0, tc=0.006, t20=0.16, click=-6.0),
        "kick_glide_slow": dict(f0=256.0, f1=57.0, tc=0.027, t20=0.11, click=-7.0, gate=0.13),
        "kick_twostep": dict(f0=190.0, f1=62.0, tc=0.010, t20=0.125, click=-13.0, click_hz=4000.0, warm=1.0),
    }
    for name, kw in sheets.items():
        write_wav(os.path.join(out, f"{name}.wav"), kick(**kw))
        print(name)
