# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sound generators: noise, band-limited oscillators, supersaw, FM, PADsynth, modal, plucked string.

Everything here is bank-time (rendered once, cached) and fully vectorised; all functions return
float64 arrays - mono ``(N,)`` unless stated - at ``core.SR``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .core import NYQ, SR, TAU, LN1000, env_adsr, fast_len, midi_to_hz, pan_gains

# ----------------------------------------------------------------------------- noise

def white(n: int, rng: np.random.Generator, channels: int = 1) -> np.ndarray:
    x = rng.standard_normal((channels, n))
    return x[0] if channels == 1 else x


def colored(n: int, rng: np.random.Generator, slope_db_oct: float = -3.0, channels: int = 1,
            f_lo: float = 20.0) -> np.ndarray:
    """Gaussian noise with a spectral slope: -3 = pink, -6 = brown, +3 = blue. Unit RMS."""
    nfft = fast_len(n)
    f = np.maximum(np.fft.rfftfreq(nfft, 1.0 / SR), f_lo)
    sp = np.fft.rfft(rng.standard_normal((channels, nfft)), axis=1) * (f / 1000.0) ** (slope_db_oct / 6.0206)
    x = np.fft.irfft(sp, nfft, axis=1)[:, :n]
    x /= np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + 1e-30
    return x[0] if channels == 1 else x


def noise_bands(n: int, centers: Sequence[float], rng: np.random.Generator, channels: int = 1) -> np.ndarray:
    """White noise split into adjacent bands -> array (B, n) or (B, channels, n).

    Bands are raised-cosine in log-frequency around geometrically spaced ``centers`` and sum back
    to the full-band noise (partition of unity); the first/last band extend to DC / Nyquist.
    Each band keeps its natural share of power (so summing with equal weights gives white noise).
    """
    centers = np.asarray(centers, dtype=np.float64)
    nb = len(centers)
    nfft = fast_len(n)
    f = np.maximum(np.fft.rfftfreq(nfft, 1.0 / SR), 1e-3)
    lf = np.log2(f)
    lc = np.log2(centers)
    sp = np.fft.rfft(rng.standard_normal((channels, nfft)), axis=1)
    out = np.empty((nb, channels, n))
    # crossover weights between neighbouring centres (cosine in log f)
    prev_lo = np.zeros_like(f)
    for b in range(nb):
        if b + 1 < nb:
            u = np.clip((lf - lc[b]) / (lc[b + 1] - lc[b]), 0.0, 1.0)
            lo = 0.5 + 0.5 * np.cos(np.pi * u)       # 1 at/below centre b, 0 at/above centre b+1
        else:
            lo = np.ones_like(f)
        w = lo - prev_lo
        out[b] = np.fft.irfft(sp * w[None, :], nfft, axis=1)[:, :n]
        prev_lo = lo
    return out[:, 0, :] if channels == 1 else out


def shaped_noise(n: int, centers: Sequence[float], levels_db: Sequence[float], t60s: Sequence[float],
                 rng: np.random.Generator, attack: float = 0.0, channels: int = 1,
                 env: np.ndarray | None = None) -> np.ndarray:
    """Noise whose every band has its own level and exponential decay time (seconds to -60 dB).

    The work-horse for snare wires, cymbal wash, breath, rain and reverb tails. ``attack`` is a
    common raised-cosine fade-in (s); ``env`` an optional extra common envelope (n,).
    Use ``t60 = inf`` (or <= 0) for a sustained band.
    """
    bands = noise_bands(n, centers, rng, channels)
    t = np.arange(n) / SR
    out = np.zeros((channels, n)) if channels > 1 else np.zeros(n)
    for b in range(len(centers)):
        g = 10.0 ** (levels_db[b] / 20.0)
        if g <= 1e-7:
            continue
        t60 = float(t60s[b])
        e = g if (not math.isfinite(t60) or t60 <= 0.0) else g * np.exp(-LN1000 * t / t60)
        out = out + bands[b] * e
    if attack > 0.0:
        na = min(n, max(1, int(attack * SR)))
        a = np.ones(n)
        a[:na] = 0.5 - 0.5 * np.cos(np.pi * np.arange(na) / na)
        out = out * a
    if env is not None:
        out = out * env
    return out


def velvet(n: int, density_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Velvet noise: sparse +-1 impulses, about ``density_hz`` per second."""
    out = np.zeros(n)
    cnt = max(1, int(n * density_hz / SR))
    idx = np.unique(rng.integers(0, n, cnt))
    out[idx] = rng.choice((-1.0, 1.0), len(idx))
    return out


# ----------------------------------------------------------------------------- sines & additive

def phase_of(freq, n: int, phase: float = 0.0) -> np.ndarray:
    """Running phase in radians for a scalar or per-sample frequency (Hz); starts at ``phase``."""
    if np.ndim(freq) == 0:
        return phase + (TAU * float(freq) / SR) * np.arange(n)
    f = np.asarray(freq, dtype=np.float64)[:n]
    ph = np.empty(n)
    ph[0] = phase
    np.cumsum(f[:-1] * (TAU / SR), out=ph[1:])
    ph[1:] += phase
    return ph


def sine(freq, n: int, phase: float = 0.0) -> np.ndarray:
    return np.sin(phase_of(freq, n, phase))


def glide(f_start: float, f_end: float, n: int, tau: float) -> np.ndarray:
    """Exponential frequency glide curve from f_start to f_end with time constant ``tau`` (s)."""
    return f_end + (f_start - f_end) * np.exp(-np.arange(n) / (max(tau, 1e-5) * SR))


def harmonics(freq, amps: Sequence[float], n: int, phases: Sequence[float] | None = None,
              stretch: float = 0.0, t60s: Sequence[float] | None = None) -> np.ndarray:
    """Additive tone: partial k has frequency k*f*sqrt(1 + stretch*k^2) and amplitude amps[k-1].

    ``freq`` may be a per-sample array (vibrato / glides). Partials above 0.45*SR are skipped.
    ``t60s`` gives an optional exponential decay per partial.
    """
    base = phase_of(freq, n)
    fmax = float(np.max(freq))
    t = np.arange(n) / SR
    out = np.zeros(n)
    for k, a in enumerate(amps, start=1):
        if a == 0.0:
            continue
        mult = k * math.sqrt(1.0 + stretch * k * k)
        if fmax * mult > 0.45 * SR:
            break
        ph0 = phases[k - 1] if phases is not None else 0.0
        part = a * np.sin(base * mult + ph0)
        if t60s is not None:
            part *= np.exp(-LN1000 * t / max(float(t60s[k - 1]), 1e-4))
        out += part
    return out


def modal(freqs: Sequence[float], amps: Sequence[float], t60s: Sequence[float], n: int,
          phases: Sequence[float] | None = None, chunk: int = 48) -> np.ndarray:
    """Sum of exponentially decaying sinusoids (struck-object / drum-head modal synthesis)."""
    fr = np.asarray(freqs, dtype=np.float64)
    am = np.asarray(amps, dtype=np.float64)
    td = np.maximum(np.asarray(t60s, dtype=np.float64), 1e-4)
    keep = (fr > 0) & (fr < 0.47 * SR) & (np.abs(am) > 0)
    fr, am, td = fr[keep], am[keep], td[keep]
    ph = np.zeros(len(fr)) if phases is None else np.asarray(phases, dtype=np.float64)[keep]
    t = np.arange(n) / SR
    out = np.zeros(n)
    for a in range(0, len(fr), chunk):
        sl = slice(a, a + chunk)
        # each mode only needs to be computed until it has decayed by 100 dB
        nmax = int(min(n, np.max(td[sl]) * (100.0 / 60.0) * SR + 1))
        tt = t[:nmax]
        arg = np.outer(fr[sl] * TAU, tt) + ph[sl, None]
        env = np.exp(np.outer(-LN1000 / td[sl], tt))
        out[:nmax] += (am[sl, None] * env * np.sin(arg)).sum(axis=0)
    return out


# ----------------------------------------------------------------------------- band-limited wavetable oscillator

class Wavetable:
    """Mip-mapped single-cycle wavetable: alias-free playback of any harmonic spectrum.

    ``amps[k-1]`` / ``phases[k-1]`` describe harmonic k (sine phase). Up to 1024 harmonics.
    Quarter-octave mip levels keep the top harmonic within ~3 semitones of 22 kHz at any pitch.
    """

    MAXH = 1024
    STEPS = 4            # mip levels per octave
    TOP = 0.47 * SR      # highest partial ever generated

    def __init__(self, amps: Sequence[float], phases: Sequence[float] | None = None):
        a = np.zeros(self.MAXH)
        m = min(len(amps), self.MAXH)
        a[:m] = np.asarray(amps, dtype=np.float64)[:m]
        p = np.zeros(self.MAXH)
        if phases is not None:
            p[:m] = np.asarray(phases, dtype=np.float64)[:m]
        self.tables: list[np.ndarray] = []
        self.nharm: list[int] = []
        level = 0
        while True:
            h = int(self.MAXH / 2.0 ** (level / self.STEPS) + 1e-9)
            if h < 1:
                break
            size = max(2048, 2 * ((16 * h + 1) // 2))
            spec = np.zeros(size // 2 + 1, dtype=np.complex128)
            # x(t) = sum a_k sin(2 pi k t + p_k)  ->  rfft bin k = -j/2 * a_k * exp(j p_k) * size
            spec[1:h + 1] = (-0.5j * size) * a[:h] * np.exp(1j * p[:h])
            tab = np.fft.irfft(spec, size)
            self.tables.append(np.concatenate([tab, tab[:1]]))
            self.nharm.append(h)
            level += 1
        self.levels = len(self.tables)

    def render(self, freq, n: int, phase: float = 0.0) -> np.ndarray:
        """Render ``n`` samples at ``freq`` Hz (scalar or per-sample array); ``phase`` in cycles."""
        if np.ndim(freq) == 0:
            f = max(float(freq), 1e-3)
            ph = (phase + (f / SR) * np.arange(n)) % 1.0
            return self._lookup(self._level(f), ph)
        fa = np.maximum(np.asarray(freq, dtype=np.float64)[:n], 1e-3)
        ph = np.empty(n)
        ph[0] = phase
        np.cumsum(fa[:-1] / SR, out=ph[1:])
        ph[1:] += phase
        ph %= 1.0
        lv = np.clip(np.ceil(self.STEPS * np.log2(fa * (self.MAXH / self.TOP))), 0,
                     self.levels - 1).astype(np.int64)
        lo, hi = int(lv.min()), int(lv.max())
        if lo == hi:
            return self._lookup(lo, ph)
        out = np.empty(n)
        for l in range(lo, hi + 1):
            m = lv == l
            if np.any(m):
                out[m] = self._lookup(l, ph[m])
        return out

    def _level(self, f: float) -> int:
        return int(min(self.levels - 1, max(0, math.ceil(self.STEPS * math.log2(f * self.MAXH / self.TOP)))))

    def _lookup(self, level: int, ph: np.ndarray) -> np.ndarray:
        tab = self.tables[level]
        size = len(tab) - 1
        x = ph * size
        i = x.astype(np.int64)
        fr = x - i
        return tab[i] * (1.0 - fr) + tab[i + 1] * fr


_WT: dict[str, Wavetable] = {}


def wavetable(shape: str) -> Wavetable:
    """Cached classic shapes: saw, square, tri, pulse25, pulse10, organ (drawbar-ish), softsaw."""
    wt = _WT.get(shape)
    if wt is not None:
        return wt
    k = np.arange(1, Wavetable.MAXH + 1, dtype=np.float64)
    if shape == "saw":
        a = (2.0 / np.pi) / k
        a[1::2] *= -1.0                       # rising saw
        wt = Wavetable(-a)
    elif shape == "softsaw":                  # saw with -9 dB/oct roll-off: mellow analog
        a = (2.0 / np.pi) / k ** 1.5
        a[1::2] *= -1.0
        wt = Wavetable(-a)
    elif shape == "square":
        a = np.where(k % 2 == 1, (4.0 / np.pi) / k, 0.0)
        wt = Wavetable(a)
    elif shape == "tri":
        a = np.where(k % 2 == 1, (8.0 / np.pi ** 2) / k ** 2, 0.0)
        a[2::4] *= -1.0
        wt = Wavetable(a)
    elif shape.startswith("pulse"):
        duty = float(shape[5:]) / 100.0
        a = (4.0 / np.pi) / k * np.sin(np.pi * k * duty)
        wt = Wavetable(a, np.full(len(k), np.pi / 2))
    elif shape == "organ":
        a = np.zeros(len(k))
        for h, lvl in ((1, 1.0), (2, 0.8), (3, 0.55), (4, 0.4), (6, 0.25), (8, 0.18)):
            a[h - 1] = lvl
        wt = Wavetable(a)
    else:
        raise ValueError(f"unknown wavetable shape {shape!r}")
    _WT[shape] = wt
    return wt


def osc(shape: str, freq, n: int, phase: float = 0.0) -> np.ndarray:
    """Alias-free oscillator: shape in saw | softsaw | square | tri | pulseNN | organ | sine."""
    if shape == "sine":
        return sine(freq, n, TAU * phase)
    return wavetable(shape).render(freq, n, phase)


def supersaw(freq, n: int, rng: np.random.Generator, detune: float = 0.35, mix: float = 0.75,
             voices: int = 7, stereo: bool = True, shape: str = "saw") -> np.ndarray:
    """JP-8000-style detuned saw stack. ``detune`` 0..1 maps to up to ~+-1.1 semitone spread at 1;
    ``mix`` 0..1 balances the six side oscillators against the centre. Returns (2, n) if stereo.
    """
    # relative detune offsets of the seven oscillators (Szabo's JP-8000 measurements)
    offs = np.array([-0.11002313, -0.06288439, -0.01952356, 0.0, 0.01991221, 0.06216538, 0.10745242])
    if voices != 7:
        offs = np.linspace(-0.11, 0.1075, voices) * np.abs(np.linspace(-1, 1, voices)) ** 0.5
    d = float(np.clip(detune, 0.0, 1.0))
    # smooth approximation of the JP's non-linear detune knob curve
    amt = 0.01 * d + 0.3 * d ** 3 + 0.69 * d ** 6
    wt = wavetable(shape)
    centre_gain = 1.0 - 0.55 * mix
    side_gain = 0.74 * mix - 0.35 * mix * mix
    out = np.zeros((2, n)) if stereo else np.zeros(n)
    centre = voices // 2
    for i, o in enumerate(offs):
        f = np.asarray(freq) * (1.0 + o * amt) if np.ndim(freq) else float(freq) * (1.0 + o * amt)
        v = wt.render(f, n, float(rng.random()))
        g = centre_gain if i == centre else side_gain
        if stereo:
            pan = 0.0 if i == centre else (0.85 if (i % 2) else -0.85) * (0.4 + 0.6 * abs(o) / 0.11)
            gl, gr = pan_gains(pan)
            out[0] += v * (g * gl)
            out[1] += v * (g * gr)
        else:
            out += v * g
    return out


# ----------------------------------------------------------------------------- FM (DX-style operator graphs)

@dataclass
class Op:
    """One FM operator.

    ``level`` is the linear output amplitude for carriers and the modulation index in radians
    (peak phase deviation) for modulators. ``env`` = (attack, decay, sustain 0..1, release) in
    seconds. ``vel`` 0..1: how much key velocity scales the level. ``kscale``: level change in dB
    per octave above middle C (negative = darker / quieter up high). ``rate_scale``: envelope
    speed-up per octave above middle C (0.3 -> 23 % faster per octave). ``mods``: indices of the
    operators that phase-modulate this one. ``fb``: self-feedback amount in radians.
    """
    ratio: float = 1.0
    level: float = 1.0
    env: tuple = (0.002, 0.5, 0.0, 0.3)
    mods: tuple = ()
    carrier: bool = False
    detune: float = 0.0          # cents
    fixed: float | None = None   # fixed frequency in Hz (ignores ratio)
    vel: float = 0.0
    kscale: float = 0.0
    rate_scale: float = 0.0
    fb: float = 0.0
    pan: float = 0.0


def fm_note(ops: Sequence[Op], midi: float, vel: float = 0.8, gate: float = 0.5, tail: float | None = None,
            pitch_curve: np.ndarray | None = None, stereo: bool = False) -> np.ndarray:
    """Render one FM note. Length = gate + longest carrier release (or ``tail`` seconds).

    ``pitch_curve``: optional per-sample frequency multiplier (vibrato, pitch envelope); its length
    sets an upper bound for the note. With ``stereo`` each carrier is placed by its ``pan``.
    """
    f0 = midi_to_hz(midi)
    octs = (midi - 60.0) / 12.0
    rel = max((o.env[3] for o in ops if o.carrier), default=0.3)
    dur = gate + (rel if tail is None else tail)
    n = int(dur * SR)
    if pitch_curve is not None:
        n = min(n, len(pitch_curve))
        base = phase_of(f0 * np.asarray(pitch_curve[:n], dtype=np.float64), n)
    else:
        base = phase_of(f0, n)
    t = np.arange(n) / SR
    outs: dict[int, np.ndarray] = {}

    def render(i: int, stack: tuple = ()) -> np.ndarray:
        if i in outs:
            return outs[i]
        if i in stack:
            raise ValueError("FM graph has a cycle; use Op.fb for feedback")
        o = ops[i]
        ts = 2.0 ** (-o.rate_scale * octs)
        a, d, s, r = o.env
        env = env_adsr(n, a * ts, d * ts, s, r * ts, gate)
        lvl = o.level * (1.0 - o.vel * (1.0 - vel) ** 1.0) * 10.0 ** (o.kscale * octs / 20.0)
        if o.fixed is not None:
            ph = TAU * o.fixed * t
        else:
            ph = base * (o.ratio * 2.0 ** (o.detune / 1200.0))
        mod = 0.0
        for j in o.mods:
            mod = mod + render(j, stack + (i,))
        e = env * lvl
        if o.fb > 0.0:
            # y[n] = e[n] sin(ph[n] + mod[n] + fb * avg(u[n-1], u[n-2])), u = y / peak level
            # (feedback is taken from the two-sample average like the DX7, which tames hunting)
            pk = max(1e-9, float(np.max(np.abs(e))))
            arg = ph + mod
            if o.fb <= 0.85:
                # contraction: vectorised fixed-point iteration converges geometrically
                y = e * np.sin(arg)
                scale = o.fb / pk
                for _ in range(24):
                    p1 = np.concatenate([[0.0], y[:-1]])
                    p2 = np.concatenate([[0.0, 0.0], y[:-2]])
                    y = e * np.sin(arg + (0.5 * scale) * (p1 + p2))
            else:
                # strong feedback (saw / noise territory): exact per-sample recursion
                el, al = (e / pk).tolist(), arg.tolist()
                out_l = [0.0] * n
                y1 = y2 = 0.0
                fbk = 0.5 * o.fb
                sin = math.sin
                for k in range(n):
                    v = el[k] * sin(al[k] + fbk * (y1 + y2))
                    out_l[k] = v
                    y2 = y1
                    y1 = v
                y = np.asarray(out_l) * pk
        else:
            y = e * np.sin(ph + mod)
        outs[i] = y
        return y

    if stereo:
        out = np.zeros((2, n))
        for i, o in enumerate(ops):
            if o.carrier:
                gl, gr = pan_gains(o.pan)
                y = render(i)
                out[0] += y * (gl * math.sqrt(2.0))
                out[1] += y * (gr * math.sqrt(2.0))
        return out
    out = np.zeros(n)
    for i, o in enumerate(ops):
        if o.carrier:
            out += render(i)
    return out


# ----------------------------------------------------------------------------- PADsynth

def padsynth(freq: float, harm_amps: Sequence[float], bw_cents: float = 40.0, bw_scale: float = 1.0,
             n: int = 1 << 18, rng: np.random.Generator | None = None, stereo: bool = True,
             stretch: float = 0.0, formants: Sequence[tuple[float, float, float]] | None = None,
             width: float = 1.0) -> np.ndarray:
    """Nasca's PADsynth: a perfectly loopable, ensemble-rich sustained tone.

    Every harmonic k is smeared into a Gaussian band whose width in Hz is
    ``(2^(bw_cents/1200) - 1) * freq * k^bw_scale``; phases are random, so the result sounds like
    many detuned players. ``harm_amps[k-1]`` are harmonic amplitudes. ``formants`` =
    [(centre_hz, bandwidth_hz, gain_db), ...] multiplies a vocal-tract style envelope on top.
    Returns float32 (2, n) (or (n,) if not stereo), peak-normalised to 0.5, loop length n.
    ``width`` 0..1 controls L/R phase independence (1 = fully decorrelated, lush and wide).
    """
    rng = rng or np.random.default_rng(0)
    nb = n // 2 + 1
    prof = np.zeros(nb)
    bw_ratio = 2.0 ** (bw_cents / 1200.0) - 1.0
    bin_hz = SR / n
    for k, a in enumerate(harm_amps, start=1):
        if a <= 0.0:
            continue
        fk = freq * k * math.sqrt(1.0 + stretch * k * k)
        if fk > 0.46 * SR:
            break
        sigma = max(0.6, 0.5 * bw_ratio * freq * (k ** bw_scale) / bin_hz)   # in bins
        c = fk / bin_hz
        lo = max(1, int(c - 5.0 * sigma))
        hi = min(nb - 1, int(c + 5.0 * sigma) + 1)
        if hi <= lo:
            continue
        x = (np.arange(lo, hi) - c) / sigma
        # 1/sqrt(sigma): a harmonic keeps the same total power however wide it is smeared,
        # so harm_amps are true partial levels (classic PADsynth uses 1/sigma = extra HF tilt)
        prof[lo:hi] += (a / math.sqrt(sigma)) * np.exp(-0.5 * x * x)
    if formants:
        f = np.arange(nb) * bin_hz
        env = np.zeros(nb)
        for fc, bw, g in formants:
            env += 10.0 ** (g / 20.0) / (1.0 + ((f - fc) / (0.5 * bw)) ** 2)
        prof *= env
    ph_l = rng.uniform(0.0, TAU, nb)
    if stereo:
        ph_r = ph_l + width * rng.uniform(0.0, TAU, nb)
        sp = np.stack([prof * np.exp(1j * ph_l), prof * np.exp(1j * ph_r)])
        out = np.fft.irfft(sp, n, axis=1)
    else:
        out = np.fft.irfft(prof * np.exp(1j * ph_l), n)
    out *= 0.5 / (np.max(np.abs(out)) + 1e-30)
    return out.astype(np.float32)


# ----------------------------------------------------------------------------- plucked string (Karplus-Strong)

def pluck(freq: float, dur: float, rng: np.random.Generator, t60: float = 2.5, bright: float = 0.5,
          pick: float = 0.18, body: float = 0.0, excite: np.ndarray | None = None) -> np.ndarray:
    """Extended Karplus-Strong string, vectorised one period at a time.

    ``t60``: decay time of the fundamental (s). ``bright`` 0..1: loop-filter brightness (how fast
    highs die). ``pick`` 0..0.5: pluck position (comb-filters the excitation). ``excite`` lets you
    supply your own excitation burst (one period long or longer).
    """
    n = int(dur * SR)
    period = SR / max(20.0, float(freq))
    # one-zero loop filter y = (1-b)*x[n] + b*x[n-1]; b from brightness (0.5 = darkest, classic KS)
    b = 0.5 * (1.0 - 0.9 * float(np.clip(bright, 0.0, 1.0)))
    lint = int(math.floor(period - b))             # loop filter delays ~b samples at low frequency
    frac = period - b - lint                        # remaining fractional delay in [0, 1)
    loss = 10.0 ** (-3.0 * period / (SR * max(t60, 0.01)))   # per-period amplitude loss for the t60
    if excite is None:
        ex = rng.uniform(-1.0, 1.0, lint + 2)
        # gentle low-pass on the burst: softer attack for mellow strings
        ex = 0.5 * (ex + np.roll(ex, 1))
        ex -= ex.mean()
    else:
        ex = np.asarray(excite, dtype=np.float64)
    pk = int(round(pick * period))
    if pk > 0:
        exc = np.zeros(len(ex) + pk)
        exc[: len(ex)] += ex
        exc[pk:] -= ex
        ex = exc
    hist = lint + 3
    buf = np.zeros(hist + n + len(ex))
    buf[hist: hist + len(ex)] += ex
    step = max(1, lint - 1)
    pos = hist
    end = hist + n
    while pos < end:
        m = min(step, end - pos)
        d0 = buf[pos - lint: pos - lint + m]
        d1 = buf[pos - lint - 1: pos - lint - 1 + m]
        d2 = buf[pos - lint - 2: pos - lint - 2 + m]
        # fractional delay (linear) then one-zero loop filter
        a0 = d0 * (1.0 - frac) + d1 * frac
        a1 = d1 * (1.0 - frac) + d2 * frac
        buf[pos: pos + m] += loss * ((1.0 - b) * a0 + b * a1)
        pos += m
    y = buf[hist: hist + n]
    if body > 0.0:
        # crude body: add a little 2-pole resonance around 200 / 400 Hz via feed-forward combs
        y = y + body * 0.5 * (np.concatenate([np.zeros(240), y[:-240]]) - np.concatenate([np.zeros(119), y[:-119]]))
    return y


# ----------------------------------------------------------------------------- misc

def click(n: int, width_ms: float = 0.3) -> np.ndarray:
    """A band-limited unipolar click (raised-cosine pulse) of ``width_ms``."""
    w = max(2, int(width_ms * 0.001 * SR))
    out = np.zeros(n)
    m = min(n, w)
    out[:m] = (0.5 - 0.5 * np.cos(TAU * np.arange(m) / w))
    return out


def formant_table(vowel: str = "a", voice: str = "soprano") -> list[tuple[float, float, float]]:
    """Classic sung-vowel formants as (centre_hz, bandwidth_hz, gain_db) x 5 (Csound tables)."""
    tabs = {
        ("soprano", "a"): [(800, 80, 0), (1150, 90, -6), (2900, 120, -32), (3900, 130, -20), (4950, 140, -50)],
        ("soprano", "e"): [(350, 60, 0), (2000, 100, -20), (2800, 120, -15), (3600, 150, -40), (4950, 200, -56)],
        ("soprano", "i"): [(270, 60, 0), (2140, 90, -12), (2950, 100, -26), (3900, 120, -26), (4950, 120, -44)],
        ("soprano", "o"): [(450, 70, 0), (800, 80, -11), (2830, 100, -22), (3800, 130, -22), (4950, 135, -50)],
        ("soprano", "u"): [(325, 50, 0), (700, 60, -16), (2700, 170, -35), (3800, 180, -40), (4950, 200, -60)],
        ("alto", "a"): [(800, 80, 0), (1150, 90, -4), (2800, 120, -20), (3500, 130, -36), (4950, 140, -60)],
        ("alto", "o"): [(450, 70, 0), (800, 80, -9), (2830, 100, -16), (3500, 130, -28), (4950, 135, -55)],
        ("alto", "u"): [(325, 50, 0), (700, 60, -12), (2530, 170, -30), (3500, 180, -40), (4950, 200, -64)],
        ("tenor", "a"): [(650, 80, 0), (1080, 90, -6), (2650, 120, -7), (2900, 130, -8), (3250, 140, -22)],
        ("tenor", "o"): [(400, 40, 0), (800, 80, -10), (2600, 100, -12), (2800, 120, -12), (3000, 120, -26)],
        ("tenor", "u"): [(350, 40, 0), (600, 60, -20), (2700, 100, -17), (2900, 120, -14), (3300, 120, -26)],
        ("bass", "a"): [(600, 60, 0), (1040, 70, -7), (2250, 110, -9), (2450, 120, -9), (2750, 130, -20)],
        ("bass", "o"): [(400, 40, 0), (750, 80, -11), (2400, 100, -21), (2600, 120, -20), (2900, 120, -40)],
    }
    return tabs.get((voice, vowel)) or tabs[("soprano", "a")]
