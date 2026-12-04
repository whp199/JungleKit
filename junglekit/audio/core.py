# SPDX-License-Identifier: AGPL-3.0-or-later
"""JungleKit studio core: constants, units, deterministic RNG, buffers, envelopes, resampling.

Conventions used by the whole audio package
-------------------------------------------
* Sample rate is fixed at ``SR`` = 48 kHz.
* Mono audio is a 1-D array ``(N,)``; stereo is ``(2, N)`` (channel first).
* "Bank-time" code (instrument rendering, cached to disk) favours quality and may be slow;
  "stream-time" code (per-bar rendering) must be vectorised and cheap.
* Every random decision is derived from ``rng_for(*keys)`` so renders are reproducible.
"""
from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

import numpy as np

SR: int = 48000
BLOCK: int = 1024                 # frames per output block (21.3 ms): the unit of metering and control
NYQ: float = SR * 0.5
TAU: float = 2.0 * math.pi
LN1000: float = math.log(1000.0)  # 60 dB in nepers: exp(-LN1000 * t / t60)


# ----------------------------------------------------------------------------- units

def db2lin(db):
    """Decibels -> linear amplitude (scalar or array)."""
    if isinstance(db, np.ndarray):
        return np.power(10.0, db / 20.0)
    return 10.0 ** (float(db) / 20.0)


def lin2db(x, floor: float = 1e-12):
    """Linear amplitude -> decibels (scalar or array)."""
    if isinstance(x, np.ndarray):
        return 20.0 * np.log10(np.maximum(np.abs(x), floor))
    return 20.0 * math.log10(max(abs(float(x)), floor))


def midi_to_hz(m):
    if isinstance(m, np.ndarray):
        return 440.0 * np.power(2.0, (m - 69.0) / 12.0)
    return 440.0 * 2.0 ** ((float(m) - 69.0) / 12.0)


def hz_to_midi(f):
    if isinstance(f, np.ndarray):
        return 69.0 + 12.0 * np.log2(np.maximum(f, 1e-6) / 440.0)
    return 69.0 + 12.0 * math.log2(max(float(f), 1e-6) / 440.0)


def semitones(st):
    """Semitone offset -> frequency / speed ratio."""
    if isinstance(st, np.ndarray):
        return np.power(2.0, st / 12.0)
    return 2.0 ** (float(st) / 12.0)


def cents(c):
    if isinstance(c, np.ndarray):
        return np.power(2.0, c / 1200.0)
    return 2.0 ** (float(c) / 1200.0)


def secs(seconds: float) -> int:
    """Seconds -> whole samples (>= 0)."""
    return max(0, int(round(float(seconds) * SR)))


def fast_len(n: int) -> int:
    """Smallest 5-smooth integer >= n (fast FFT size)."""
    n = int(n)
    if n <= 6:
        return max(1, n)
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            q = -(-n // p35)  # ceil
            p2 = 1 << max(0, (q - 1).bit_length())
            cand = p2 * p35
            if n <= cand < best:
                best = cand
            p35 *= 3
        p5 *= 5
    return best


# ----------------------------------------------------------------------------- deterministic randomness

def stable_seed(*keys) -> int:
    """Process-independent 64-bit seed from arbitrary (repr-able) keys."""
    h = hashlib.blake2b(repr(keys).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little")


def rng_for(*keys) -> np.random.Generator:
    """Deterministic generator for a named purpose: ``rng_for('snare', kit_id, vel, 3)``."""
    return np.random.Generator(np.random.PCG64(stable_seed(*keys)))


# ----------------------------------------------------------------------------- buffers

def as_stereo(x: np.ndarray) -> np.ndarray:
    """Return a (2, N) array (mono is duplicated; stereo is returned as-is)."""
    x = np.asarray(x)
    if x.ndim == 1:
        return np.stack([x, x])
    return x


def as_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        return x
    return 0.5 * (x[0] + x[1])


def pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power pan, -1 (left) .. +1 (right) -> (gain_l, gain_r); centre = 0.7071 each."""
    a = (max(-1.0, min(1.0, float(pan))) + 1.0) * (math.pi * 0.25)
    return math.cos(a), math.sin(a)


def pan_stereo(x: np.ndarray, pan: float = 0.0, center_db: float = 0.0) -> np.ndarray:
    """Place mono ``x`` in the stereo field (constant power, unity gain at centre)."""
    gl, gr = pan_gains(pan)
    k = math.sqrt(2.0) * db2lin(center_db)
    x = np.asarray(x)
    if x.ndim == 1:
        return np.stack([x * (gl * k), x * (gr * k)])
    return np.stack([x[0] * (gl * k), x[1] * (gr * k)])


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if np.size(x) else 0.0


def rms(x: np.ndarray) -> float:
    return math.sqrt(float(np.mean(np.square(x, dtype=np.float64)))) if np.size(x) else 0.0


def normalize(x: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    """Scale so the absolute peak equals ``peak_db`` dBFS (silence is returned unchanged)."""
    p = peak(x)
    if p < 1e-9:
        return x
    return x * (db2lin(peak_db) / p)


def normalize_rms(x: np.ndarray, rms_db: float = -18.0, max_peak_db: float = -0.5) -> np.ndarray:
    r = rms(x)
    if r < 1e-9:
        return x
    y = x * (db2lin(rms_db) / r)
    p = peak(y)
    lim = db2lin(max_peak_db)
    return y * (lim / p) if p > lim else y


def fade(x: np.ndarray, fade_in: float = 0.0, fade_out: float = 0.0) -> np.ndarray:
    """Raised-cosine fades (seconds). Returns a new array."""
    y = np.array(x, dtype=x.dtype if np.issubdtype(np.asarray(x).dtype, np.floating) else np.float64, copy=True)
    n = y.shape[-1]
    ni = min(n, secs(fade_in))
    no = min(n, secs(fade_out))
    if ni > 1:
        y[..., :ni] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(ni) / ni)
    if no > 1:
        y[..., n - no:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(no) + 1) / no)
    return y


def declick(x: np.ndarray, n_in: int = 24, n_out: int = 96) -> np.ndarray:
    """Tiny sample-count fades that remove start/end discontinuities."""
    return fade(x, n_in / SR, n_out / SR)


def trim_tail(x: np.ndarray, thresh_db: float = -72.0, pad: float = 0.02, min_len: float = 0.01) -> np.ndarray:
    """Cut trailing near-silence (relative to the peak), keep ``pad`` seconds and fade the cut."""
    a = np.max(np.abs(as_stereo(x)), axis=0)
    p = float(a.max()) if a.size else 0.0
    if p <= 0.0:
        return x[..., : max(1, secs(min_len))]
    idx = np.nonzero(a > p * db2lin(thresh_db))[0]
    end = min(a.size, max(secs(min_len), int(idx[-1]) + 1 + secs(pad)))
    return fade(x[..., :end], 0.0, min(pad, end / SR * 0.5))


def mix_into(dst: np.ndarray, src: np.ndarray, start: int, gain: float = 1.0) -> None:
    """dst[..., start:start+len(src)] += gain * src, clipped to dst bounds.

    ``dst`` is (2, N) or (N,); mono ``src`` added to a stereo ``dst`` goes to both channels.
    """
    n_dst = dst.shape[-1]
    n_src = src.shape[-1]
    a = max(0, start)
    b = min(n_dst, start + n_src)
    if b <= a:
        return
    seg = src[..., a - start: b - start]
    if dst.ndim == 2 and seg.ndim == 1:
        if gain != 1.0:
            seg = seg * gain
        dst[0, a:b] += seg
        dst[1, a:b] += seg
    elif dst.ndim == 1 and seg.ndim == 2:
        dst[a:b] += (0.5 * gain) * (seg[0] + seg[1])
    elif gain != 1.0:
        dst[..., a:b] += seg * gain
    else:
        dst[..., a:b] += seg


def pad_to(x: np.ndarray, n: int) -> np.ndarray:
    """Zero-pad (or truncate) the last axis to exactly ``n`` samples."""
    m = x.shape[-1]
    if m == n:
        return x
    if m > n:
        return x[..., :n]
    shape = x.shape[:-1] + (n - m,)
    return np.concatenate([x, np.zeros(shape, dtype=x.dtype)], axis=-1)


def crossfade_loop(x: np.ndarray, xfade: int) -> np.ndarray:
    """Make ``x`` loop seamlessly: fold the last ``xfade`` samples into the start (equal power).

    Returns an array ``xfade`` samples shorter whose end connects smoothly to its start.
    """
    n = x.shape[-1]
    xfade = int(max(0, min(xfade, n // 2)))
    if xfade == 0:
        return x
    t = (np.arange(xfade) + 0.5) / xfade
    gin, gout = np.sin(0.5 * np.pi * t), np.cos(0.5 * np.pi * t)
    y = np.array(x[..., : n - xfade], dtype=np.float64, copy=True)
    y[..., :xfade] = x[..., :xfade] * gin + x[..., n - xfade:] * gout
    return y.astype(x.dtype, copy=False)


# ----------------------------------------------------------------------------- envelopes & control curves

def env_exp(n: int, t60: float, sr: int = SR) -> np.ndarray:
    """Exponential decay reaching -60 dB after ``t60`` seconds."""
    return np.exp((-LN1000 / (max(t60, 1e-5) * sr)) * np.arange(n))


def env_attack(n: int, attack: float, curve: float = 0.0) -> np.ndarray:
    """0 -> 1 rise over ``attack`` seconds then hold. curve 0 = raised cosine, >0 = exponential-ish."""
    na = min(n, max(1, secs(attack)))
    e = np.ones(n)
    t = np.arange(na) / na
    if curve > 0.0:
        e[:na] = (1.0 - np.exp(-curve * t)) / (1.0 - math.exp(-curve))
    else:
        e[:na] = 0.5 - 0.5 * np.cos(np.pi * t)
    return e


def env_adsr(n: int, a: float, d: float, s: float, r: float, gate: float,
             a_curve: float = 3.0) -> np.ndarray:
    """Analog-style ADSR of ``n`` samples; times in seconds, ``gate`` = key-down time.

    Attack is a truncated exponential towards an overshoot target, decay settles to ``s`` with
    time constant d/4.6 (within 1 % after ``d``), release falls 60 dB in ``r`` seconds.
    """
    t = np.arange(n) / SR
    a = max(a, 1.0 / SR)
    d = max(d, 1.0 / SR)
    r = max(r, 4.0 / SR)
    att = (1.0 - np.exp(-a_curve * np.minimum(t, a) / a)) / (1.0 - math.exp(-a_curve))
    dec = s + (1.0 - s) * np.exp(-4.6 * np.maximum(t - a, 0.0) / d)
    e = np.where(t < a, att, dec)
    if gate < n / SR:
        g = max(gate, 0.0)
        if g < a:
            lvl = (1.0 - math.exp(-a_curve * g / a)) / (1.0 - math.exp(-a_curve))
        else:
            lvl = s + (1.0 - s) * math.exp(-4.6 * (g - a) / d)
        rel = lvl * np.exp(-LN1000 * np.maximum(t - g, 0.0) / r)
        e = np.where(t < g, e, rel)
    return e


def env_points(n: int, points: Sequence[tuple[float, float]], curve: str = "lin") -> np.ndarray:
    """Piecewise envelope through (time_s, value) points; curve = 'lin' | 'cos' | 'exp'.

    'exp' interpolates in the log domain (all values must be > 0); values hold flat outside.
    """
    ts = np.array([p[0] for p in points], dtype=np.float64) * SR
    vs = np.array([p[1] for p in points], dtype=np.float64)
    x = np.arange(n, dtype=np.float64)
    if curve == "exp":
        return np.exp(np.interp(x, ts, np.log(np.maximum(vs, 1e-9))))
    if curve == "cos":
        idx = np.clip(np.searchsorted(ts, x, side="right") - 1, 0, len(ts) - 2)
        t0, t1 = ts[idx], ts[idx + 1]
        u = np.clip((x - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
        u = 0.5 - 0.5 * np.cos(np.pi * u)
        return vs[idx] * (1.0 - u) + vs[idx + 1] * u
    return np.interp(x, ts, vs)


def lfo_sine(n: int, rate_hz: float, phase: float = 0.0, t0: int = 0) -> np.ndarray:
    """Sine LFO in [-1, 1]; ``t0`` is the absolute sample offset (stream continuity)."""
    return np.sin(TAU * rate_hz * (np.arange(n) + t0) / SR + phase)


def lfo_tri(n: int, rate_hz: float, phase: float = 0.0, t0: int = 0) -> np.ndarray:
    """Triangle LFO in [-1, 1]; phase in cycles."""
    p = (rate_hz * (np.arange(n) + t0) / SR + phase) % 1.0
    return 4.0 * np.abs(p - 0.5) - 1.0


def smooth(x: np.ndarray, seconds: float) -> np.ndarray:
    """Zero-phase moving-average smoothing of a control curve (edges held)."""
    w = max(1, secs(seconds))
    if w <= 1:
        return np.asarray(x, dtype=np.float64)
    xp = np.pad(np.asarray(x, dtype=np.float64), (w // 2, w - 1 - w // 2), mode="edge")
    c = np.cumsum(np.concatenate([[0.0], xp]))
    return (c[w:] - c[:-w]) / w


def slew(x: np.ndarray, up: float, down: float) -> np.ndarray:
    """Control-rate attack/release follower (seconds per e-fold), exact one-pole per direction.

    Runs a Python loop at 1/32 of the sample rate and interpolates: use for control curves only.
    """
    hop = 32
    xs = np.asarray(x, dtype=np.float64)
    n = len(xs)
    m = (n + hop - 1) // hop
    blk = np.pad(xs, (0, m * hop - n), mode="edge").reshape(m, hop).mean(axis=1)
    cu = 1.0 - math.exp(-hop / (max(up, 1e-5) * SR))
    cd = 1.0 - math.exp(-hop / (max(down, 1e-5) * SR))
    out = np.empty(m)
    y = float(blk[0])
    for i, v in enumerate(blk.tolist()):
        y += (v - y) * (cu if v > y else cd)
        out[i] = y
    return np.interp(np.arange(n), (np.arange(m) + 0.5) * hop, out)


# ----------------------------------------------------------------------------- resampling

_KAISER: dict[int, np.ndarray] = {}
_KAISER_RES = 4096


def _kaiser_half(beta: float = 9.5) -> np.ndarray:
    """Right half of a Kaiser window sampled on [0, 1] (index _KAISER_RES = window edge)."""
    key = int(round(beta * 10))
    tab = _KAISER.get(key)
    if tab is None:
        r = np.linspace(0.0, 1.0, _KAISER_RES + 1)
        tab = np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - r * r))) / np.i0(beta)
        _KAISER[key] = tab
    return tab


def resample(x: np.ndarray, speed: float, half: int = 16) -> np.ndarray:
    """High-quality band-limited resampling by a constant ratio (bank-time).

    ``speed`` > 1 reads the input faster (shorter output, pitch up) and low-passes just below the
    new Nyquist; ``speed`` < 1 stretches. Works on (N,) or (C, N). Output length = ceil(N / speed).
    Kaiser-windowed sinc, ``half`` zero-crossings each side (16 -> flat to ~0.8 Nyquist, >90 dB).
    """
    x = np.asarray(x)
    if abs(speed - 1.0) < 1e-9:
        return x.copy()
    mono = x.ndim == 1
    xs = (x[None, :] if mono else x).astype(np.float64, copy=False)
    n = xs.shape[1]
    n_out = int(math.ceil(n / speed))
    stretch = max(1.0, speed)            # widen the kernel when decimating
    cut = 0.94 / stretch if speed > 1.0 else 1.0
    span = int(math.ceil(half * stretch))
    kt = _kaiser_half()
    xp = np.pad(xs, ((0, 0), (span + 1, span + 2)))
    k = np.arange(-span + 1, span + 1)
    out = np.empty((xs.shape[0], n_out))
    blk = max(512, int(1_500_000 // (2 * span)))
    for a in range(0, n_out, blk):
        b = min(n_out, a + blk)
        pos = np.arange(a, b, dtype=np.float64) * speed
        i0 = np.floor(pos).astype(np.int64)
        fr = pos - i0
        u = k[None, :] - fr[:, None]                      # tap offsets, |u| <= span
        r = np.minimum(np.abs(u) * (_KAISER_RES / span), _KAISER_RES)
        ri = r.astype(np.int64)
        rf = r - ri
        win = kt[ri] * (1.0 - rf) + kt[np.minimum(ri + 1, _KAISER_RES)] * rf
        w = np.sinc(u * cut) * win
        w /= np.sum(w, axis=1, keepdims=True)
        idx = i0[:, None] + k[None, :] + (span + 1)
        for c in range(xs.shape[0]):
            out[c, a:b] = np.sum(xp[c][idx] * w, axis=1)
    return out[0] if mono else out


def read_cubic(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Catmull-Rom read of (N,) or (C, N) at fractional sample positions (0 outside the buffer)."""
    x = np.asarray(x)
    mono = x.ndim == 1
    xs = x[None, :] if mono else x
    n = xs.shape[1]
    xp = np.pad(xs, ((0, 0), (2, 3)))
    p = np.clip(pos, -1.0, float(n))
    i = np.floor(p).astype(np.int64)
    t = (p - i).astype(xs.dtype if xs.dtype == np.float32 else np.float64)
    i += 2
    y0, y1, y2, y3 = xp[:, i - 1], xp[:, i], xp[:, i + 1], xp[:, i + 2]
    c1 = 0.5 * (y2 - y0)
    c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
    c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
    out = ((c3 * t + c2) * t + c1) * t + y1
    return out[0] if mono else out


def read_linear(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Linear-interpolated read at fractional positions (0 outside the buffer)."""
    x = np.asarray(x)
    mono = x.ndim == 1
    xs = x[None, :] if mono else x
    n = xs.shape[1]
    xp = np.pad(xs, ((0, 0), (1, 2)))
    p = np.clip(pos, -1.0, float(n))
    i = np.floor(p).astype(np.int64)
    t = (p - i).astype(xs.dtype if xs.dtype == np.float32 else np.float64)
    i += 1
    out = xp[:, i] * (1 - t) + xp[:, i + 1] * t
    return out[0] if mono else out


def repitch(x: np.ndarray, speed: float) -> np.ndarray:
    """Fast sampler-style repitch (cubic, no anti-alias filter): stream-time slice playback."""
    if abs(speed - 1.0) < 1e-9:
        return np.asarray(x)
    n_out = int(math.ceil(x.shape[-1] / speed))
    return read_cubic(x, np.arange(n_out, dtype=np.float64) * speed)


def varispeed(x: np.ndarray, speed_curve: np.ndarray) -> np.ndarray:
    """Play ``x`` with a per-output-sample speed curve (tape stops, pitch envelopes, wow)."""
    pos = np.concatenate([[0.0], np.cumsum(speed_curve[:-1])])
    return read_cubic(x, pos)


def hann(n: int) -> np.ndarray:
    """Periodic Hann window."""
    return 0.5 - 0.5 * np.cos(TAU * np.arange(n) / n)


def to_f32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


def soft_limit(x: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    """Transparent safety limiter for bank sounds: linear below 80 % of ceiling, tanh knee above."""
    knee = 0.8 * ceiling
    ax = np.abs(x)
    over = ax > knee
    if not np.any(over):
        return x
    y = np.array(x, copy=True)
    span = ceiling - knee
    y[over] = np.sign(x[over]) * (knee + span * np.tanh((ax[over] - knee) / span))
    return y


def seq(*parts: Iterable[np.ndarray]) -> np.ndarray:
    """Concatenate mono/stereo parts along time."""
    return np.concatenate([np.asarray(p) for p in parts], axis=-1)
