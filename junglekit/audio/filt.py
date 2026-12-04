# SPDX-License-Identifier: AGPL-3.0-or-later
"""Filters and EQ.

Three families:

* Bank-time, static: analog-prototype responses evaluated on the FFT grid (``eq``) - exact analog
  magnitude *and* phase without bilinear warping, causal, any order, zero per-sample Python.
* Bank-time, time-varying: block-exact TPT state-variable filter (``svf_tv``) for envelopes/sweeps.
* Stream-time: overlap-add FFT convolution (``StreamFIR``) for any LTI effect across chunks
  (EQ, reverb, echo) with exact continuity, plus ``ir_from_spec`` to turn an EQ spec into an IR.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from .core import SR, fast_len

# ----------------------------------------------------------------------------- analog prototype responses

def _s(f: np.ndarray, fc: float) -> np.ndarray:
    return 1j * (np.asarray(f, dtype=np.float64) / max(float(fc), 1e-6))


def h_lp1(f, fc):
    return 1.0 / (1.0 + _s(f, fc))


def h_hp1(f, fc):
    s = _s(f, fc)
    return s / (1.0 + s)


def h_lp2(f, fc, q=0.70710678):
    s = _s(f, fc)
    return 1.0 / (s * s + s / q + 1.0)


def h_hp2(f, fc, q=0.70710678):
    s = _s(f, fc)
    return (s * s) / (s * s + s / q + 1.0)


def h_bp2(f, fc, q=1.0):
    """Band-pass with unity gain at fc (constant skirt = peak gain 1)."""
    s = _s(f, fc)
    return (s / q) / (s * s + s / q + 1.0)


def h_notch(f, fc, q=4.0):
    s = _s(f, fc)
    return (s * s + 1.0) / (s * s + s / q + 1.0)


def h_peak(f, fc, gain_db, q=1.0):
    a = 10.0 ** (gain_db / 40.0)
    s = _s(f, fc)
    return (s * s + s * (a / q) + 1.0) / (s * s + s / (a * q) + 1.0)


def h_lowshelf(f, fc, gain_db, q=0.70710678):
    a = 10.0 ** (gain_db / 40.0)
    s = _s(f, fc)
    ra = math.sqrt(a)
    return a * (s * s + (ra / q) * s + a) / (a * s * s + (ra / q) * s + 1.0)


def h_highshelf(f, fc, gain_db, q=0.70710678):
    a = 10.0 ** (gain_db / 40.0)
    s = _s(f, fc)
    ra = math.sqrt(a)
    return a * (a * s * s + (ra / q) * s + 1.0) / (s * s + (ra / q) * s + a)


def _butter_qs(order: int) -> list[float]:
    """Q of each second-order section of a Butterworth filter (odd orders add one real pole)."""
    if order % 2:
        return [1.0 / (2.0 * math.cos(math.pi * k / order)) for k in range(1, order // 2 + 1)]
    return [1.0 / (2.0 * math.cos(math.pi * (2 * k + 1) / (2 * order))) for k in range(order // 2)]


def h_butter_lp(f, fc, order=4):
    h = np.ones(len(np.atleast_1d(f)), dtype=np.complex128)
    for q in _butter_qs(order):
        h = h * h_lp2(f, fc, q)
    if order % 2:
        h = h * h_lp1(f, fc)
    return h


def h_butter_hp(f, fc, order=4):
    h = np.ones(len(np.atleast_1d(f)), dtype=np.complex128)
    for q in _butter_qs(order):
        h = h * h_hp2(f, fc, q)
    if order % 2:
        h = h * h_hp1(f, fc)
    return h


def h_tilt(f, db_per_oct, pivot=1000.0):
    """Zero-phase spectral tilt (positive = brighter) around ``pivot`` Hz, held flat below 20 Hz."""
    ff = np.maximum(np.asarray(f, dtype=np.float64), 20.0)
    return (10.0 ** ((db_per_oct * np.log2(ff / pivot)) / 20.0)).astype(np.complex128)


def h_formants(f, formants: Sequence[tuple[float, float, float]]):
    """Parallel resonator bank: sequence of (centre_hz, bandwidth_hz, gain_db)."""
    h = np.zeros(len(np.atleast_1d(f)), dtype=np.complex128)
    for fc, bw, g in formants:
        h = h + (10.0 ** (g / 20.0)) * h_bp2(f, fc, max(0.3, fc / max(bw, 1.0)))
    return h


_KINDS: dict[str, Callable] = {
    "lp1": h_lp1, "hp1": h_hp1, "lp": h_lp2, "lp2": h_lp2, "hp": h_hp2, "hp2": h_hp2,
    "bp": h_bp2, "notch": h_notch, "peak": h_peak, "ls": h_lowshelf, "hs": h_highshelf,
    "blp": h_butter_lp, "bhp": h_butter_hp, "tilt": h_tilt, "formants": h_formants,
}


def response(f: np.ndarray, spec) -> np.ndarray:
    """Complex response of an EQ ``spec`` at frequencies ``f`` (Hz).

    ``spec`` is a list of tuples ``(kind, *params)`` multiplied together, e.g.::

        [("hp", 35, 0.7), ("peak", 220, +3.0, 1.2), ("hs", 9000, -2.0), ("blp", 14000, 6)]

    kinds: lp1 hp1 lp/lp2 hp/hp2 (fc[, q])  bp notch (fc, q)  peak (fc, gain_db[, q])
    ls hs (fc, gain_db[, q])  blp bhp (fc, order)  tilt (db_per_oct[, pivot])
    formants ([(fc, bw, gain_db), ...])  gain (db)  lp4/hp4 = 4th-order Butterworth.
    """
    f = np.asarray(f, dtype=np.float64)
    h = np.ones(f.shape, dtype=np.complex128)
    for item in spec:
        kind, args = item[0], item[1:]
        if kind == "gain":
            h = h * (10.0 ** (args[0] / 20.0))
        elif kind == "lp4":
            h = h * h_butter_lp(f, args[0], 4)
        elif kind == "hp4":
            h = h * h_butter_hp(f, args[0], 4)
        else:
            h = h * _KINDS[kind](f, *args)
    return h


def _taper_phase(h: np.ndarray) -> np.ndarray:
    """Fade the phase to zero over the top 15 % of the band so the periodic spectrum is
    continuous at Nyquist (keeps the impulse response causal; inaudible region)."""
    n = len(h)
    k0 = int(n * 0.85)
    if n - k0 < 4:
        return h
    ph = np.unwrap(np.angle(h[k0 - 1:]))[1:]
    w = 0.5 + 0.5 * np.cos(np.pi * (np.arange(n - k0) + 1) / (n - k0))
    out = h.copy()
    out[k0:] = np.abs(h[k0:]) * np.exp(1j * ph * w)
    return out


def apply_response(x: np.ndarray, h_of_f: Callable[[np.ndarray], np.ndarray], tail: float = 0.25,
                   keep_tail: bool = False, sr: int = SR) -> np.ndarray:
    """Filter ``x`` ((N,) or (C, N)) with a frequency response callable (causal, zero-padded)."""
    x = np.asarray(x)
    n = x.shape[-1]
    pad = int(tail * sr)
    nfft = fast_len(n + pad)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    h = _taper_phase(np.asarray(h_of_f(f), dtype=np.complex128))
    y = np.fft.irfft(np.fft.rfft(x.astype(np.float64, copy=False), nfft, axis=-1) * h, nfft, axis=-1)
    return y[..., : n + pad] if keep_tail else y[..., :n]


def eq(x: np.ndarray, spec, tail: float = 0.25, keep_tail: bool = False, sr: int = SR) -> np.ndarray:
    """Apply an EQ spec (see ``response``) to a whole sound. Bank-time, exact analog curves."""
    return apply_response(x, lambda f: response(f, spec), tail=tail, keep_tail=keep_tail, sr=sr)


def lowpass(x, fc, order=2, q=0.70710678):
    return eq(x, [("lp", fc, q)] if order == 2 else [("blp", fc, order)])


def highpass(x, fc, order=2, q=0.70710678):
    return eq(x, [("hp", fc, q)] if order == 2 else [("bhp", fc, order)])


def bandpass(x, fc, q=1.0):
    return eq(x, [("bp", fc, q)])


def dc_block(x: np.ndarray, fc: float = 12.0) -> np.ndarray:
    return eq(x, [("hp1", fc)])


def band_split(x: np.ndarray, edges: Sequence[float], sr: int = SR) -> np.ndarray:
    """Zero-phase split into len(edges)+1 bands that sum back to ``x`` exactly.

    Crossovers are raised-cosine in log-frequency, one octave wide (half an octave each side).
    Returns an array shaped (bands, *x.shape).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    nfft = fast_len(n)
    f = np.maximum(np.fft.rfftfreq(nfft, 1.0 / sr), 1e-3)
    spec = np.fft.rfft(x, nfft, axis=-1)
    lf = np.log2(f)
    lows = []
    for e in edges:
        u = np.clip((lf - math.log2(e)) + 0.5, 0.0, 1.0)
        lows.append(0.5 + 0.5 * np.cos(np.pi * u))  # 1 below, 0 above
    out = []
    prev = np.zeros_like(f)
    for lo in lows:
        out.append(np.fft.irfft(spec * (lo - prev), nfft, axis=-1)[..., :n])
        prev = lo
    out.append(np.fft.irfft(spec * (1.0 - prev), nfft, axis=-1)[..., :n])
    return np.stack(out)


# ----------------------------------------------------------------------------- time-varying SVF (block-exact)

def _svf_tables(g: np.ndarray, k: np.ndarray, mode: str, block: int):
    """Per-coefficient-set block matrices for the TPT state-variable filter (vectorised over U sets).

    Returns Z (U, B, 2), L (U, B, B), A (U, 2, 2), Ub (U, 2, B).
    """
    u = len(g)
    a1 = 1.0 / (1.0 + g * (g + k))
    a2 = g * a1
    a3 = g * a2
    m = np.empty((u, 2, 2))
    m[:, 0, 0] = 2.0 * a1 - 1.0
    m[:, 0, 1] = -2.0 * a2
    m[:, 1, 0] = 2.0 * a2
    m[:, 1, 1] = 1.0 - 2.0 * a3
    b = np.stack([2.0 * a2, 2.0 * a3], axis=1)                     # (U, 2)
    if mode == "lp":
        c = np.stack([a2, 1.0 - a3], axis=1); d = a3
    elif mode == "bp":
        c = np.stack([a1, -a2], axis=1); d = a2
    elif mode == "hp":
        c = np.stack([-k * a1 - a2, k * a2 - (1.0 - a3)], axis=1); d = 1.0 - k * a2 - a3
    elif mode == "notch":
        c = np.stack([-k * a1, k * a2], axis=1); d = 1.0 - k * a2
    elif mode == "bpn":   # band-pass normalised to unity peak gain
        c = np.stack([k * a1, -k * a2], axis=1); d = k * a2
    else:
        raise ValueError(f"unknown SVF mode {mode!r}")
    z = np.empty((u, block, 2))
    h = np.empty((u, block))
    mb = np.empty((u, block, 2))
    p = np.broadcast_to(np.eye(2), (u, 2, 2)).copy()               # M^t
    h[:, 0] = d
    for t in range(block):
        z[:, t, :] = np.einsum("ui,uij->uj", c, p)
        pb = np.einsum("uij,uj->ui", p, b)                          # M^t b
        mb[:, t, :] = pb
        if t + 1 < block:
            h[:, t + 1] = np.einsum("ui,ui->u", c, pb)
        p = np.einsum("uij,ujk->uik", m, p)
    idx = np.arange(block)[:, None] - np.arange(block)[None, :]
    lmat = np.where(idx[None, :, :] >= 0, h[:, np.maximum(idx, 0)], 0.0)
    ub = np.transpose(mb[:, ::-1, :], (0, 2, 1)).copy()             # (U, 2, B): column j = M^(B-1-j) b
    return z, lmat, p, ub


def svf_tv(x: np.ndarray, fc, q=0.70710678, mode: str = "lp", block: int = 32,
           drive: float = 0.0, sr: int = SR, state: np.ndarray | None = None) -> np.ndarray:
    """Time-varying 2-pole state-variable filter with exact state handling.

    ``fc`` and ``q`` may be scalars or per-sample arrays; coefficients update every ``block``
    samples (0.67 ms at 32) - smooth for envelopes, LFOs and DJ-style sweeps, with true resonant
    behaviour. ``mode``: lp | hp | bp (constant-skirt) | bpn (unity peak) | notch.
    ``drive`` > 0 adds input soft-saturation (tanh) for analog-style weight.
    ``state`` (channels, 2), updated in place, carries the filter across calls for streaming.
    """
    x = np.asarray(x, dtype=np.float64)
    mono = x.ndim == 1
    xs = x[None, :] if mono else x
    c, n = xs.shape
    if drive > 0.0:
        gdr = 1.0 + drive
        xs = np.tanh(xs * gdr) / gdr
    nb = (n + block - 1) // block
    xp = np.pad(xs, ((0, 0), (0, nb * block - n)))

    def per_block(v, lo, hi):
        if np.ndim(v) == 0:
            return np.full(nb, float(np.clip(v, lo, hi)))
        vv = np.clip(np.asarray(v, dtype=np.float64)[:n], lo, hi)
        vv = np.pad(vv, (0, nb * block - len(vv)), mode="edge")
        return np.exp(np.log(vv).reshape(nb, block).mean(axis=1))

    fb = per_block(fc, 12.0, sr * 0.47)
    qb = per_block(q, 0.3, 40.0)
    # quantise to a fine grid so tables are shared: 1/64 octave in fc, 2 % in q
    fq = np.round(np.log2(fb) * 64.0).astype(np.int64)
    qq = np.round(np.log(qb) * 50.0).astype(np.int64)
    keys = fq * 100003 + qq
    uniq, inv = np.unique(keys, return_inverse=True)
    first = np.zeros(len(uniq), dtype=np.int64)
    first[inv[::-1]] = np.arange(nb)[::-1]
    g = np.tan(np.pi * np.exp2(fq[first] / 64.0) / sr)
    kk = 1.0 / np.exp(qq[first] / 50.0)
    z, lmat, a, ub = _svf_tables(g, kk, mode, block)
    zt = np.transpose(z, (0, 2, 1)).copy()
    lt = np.transpose(lmat, (0, 2, 1)).copy()
    at = np.transpose(a, (0, 2, 1)).copy()
    ut = np.transpose(ub, (0, 2, 1)).copy()
    y = np.empty_like(xp)
    s = np.zeros((c, 2)) if state is None else np.array(state, dtype=np.float64).reshape(c, 2)
    full = n // block
    for i, ui in enumerate(inv.tolist()):
        xb = xp[:, i * block:(i + 1) * block]
        y[:, i * block:(i + 1) * block] = s @ zt[ui] + xb @ lt[ui]
        if i < full:
            s = s @ at[ui] + xb @ ut[ui]
        elif state is not None:
            # partial last block: advance the state over the real samples only
            a1 = 1.0 / (1.0 + g[ui] * (g[ui] + kk[ui]))
            a2 = g[ui] * a1
            a3 = g[ui] * a2
            mt = np.array([[2.0 * a1 - 1.0, 2.0 * a2], [-2.0 * a2, 1.0 - 2.0 * a3]])   # M transposed
            bv = np.array([2.0 * a2, 2.0 * a3])
            for j in range(n - full * block):
                s = s @ mt + xb[:, j:j + 1] * bv
    if state is not None:
        state[...] = s.reshape(state.shape)
    y = y[:, :n]
    return y[0] if mono else y


def lp4_tv(x: np.ndarray, fc, res: float = 0.0, block: int = 32, drive: float = 0.0) -> np.ndarray:
    """4-pole (24 dB/oct) time-varying low-pass: two cascaded SVFs, ``res`` 0..1 adds a peak."""
    q2 = 1.3066 * (1.0 + 6.0 * max(0.0, min(1.0, res)) ** 2)
    y = svf_tv(x, fc, 0.5412, "lp", block=block, drive=drive)
    return svf_tv(y, fc, q2, "lp", block=block)


# ----------------------------------------------------------------------------- stream convolution

class StreamFIR:
    """Overlap-add FFT convolution for chunked streams: exact LTI filtering across chunk borders.

    ``ir`` is (L,) (same filter on every channel) or (C, L) (one filter per channel).
    ``process`` accepts chunks of any length and returns the same number of samples; the
    convolution tail is carried into the next call. Zero latency (the IR itself defines delay).
    """

    def __init__(self, ir: np.ndarray, channels: int = 2):
        ir = np.asarray(ir, dtype=np.float32)
        if ir.ndim == 1:
            ir = np.broadcast_to(ir, (channels, ir.shape[0]))
        self.ir = np.ascontiguousarray(ir)
        self.channels = self.ir.shape[0]
        self.L = self.ir.shape[1]
        self.tail = np.zeros((self.channels, max(0, self.L - 1)), dtype=np.float32)
        self._spec: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self.tail[:] = 0.0

    def set_ir(self, ir: np.ndarray) -> None:
        """Swap the impulse response (tail of the old one keeps ringing out naturally)."""
        ir = np.asarray(ir, dtype=np.float32)
        if ir.ndim == 1:
            ir = np.broadcast_to(ir, (self.channels, ir.shape[0]))
        old_tail = self.tail
        self.ir = np.ascontiguousarray(ir)
        self.L = self.ir.shape[1]
        self._spec.clear()
        self.tail = np.zeros((self.channels, max(0, self.L - 1)), dtype=np.float32)
        m = min(old_tail.shape[1], self.tail.shape[1])
        self.tail[:, :m] = old_tail[:, :m]

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        n = x.shape[1]
        if n == 0:
            return x
        total = n + self.L - 1
        nfft = fast_len(total)
        h = self._spec.get(nfft)
        if h is None:
            if len(self._spec) > 6:
                self._spec.clear()
            h = np.fft.rfft(self.ir, nfft, axis=1)
            self._spec[nfft] = h
        y = np.fft.irfft(np.fft.rfft(x, nfft, axis=1) * h, nfft, axis=1)[:, :total].astype(np.float32, copy=False)
        lt = self.L - 1
        if lt > 0:
            y[:, :lt] += self.tail
            self.tail = y[:, n:].copy()
        return y[:, :n]


def ir_from_spec(spec, length: int = 4096, sr: int = SR) -> np.ndarray:
    """Causal impulse response (float32, ``length`` taps) of an EQ spec, for ``StreamFIR``.

    The response has the spec's magnitude and the minimum phase that goes with it (which is the
    phase of the analog filters themselves), so nothing of it lies before time zero, whatever the
    spec does near the Nyquist frequency.
    """
    nfft = fast_len(max(length * 8, 1 << 15))
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    logm = np.log(np.maximum(np.abs(response(f, spec)), 1e-7))
    cep = np.fft.irfft(logm, nfft)
    fold = np.zeros(nfft)
    fold[0] = 1.0
    fold[1:nfft // 2] = 2.0
    fold[nfft // 2] = 1.0
    ir = np.fft.irfft(np.exp(np.fft.rfft(cep * fold, nfft)), nfft)[:length]
    k = length // 4
    ir[-k:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(k) + 1) / k)
    return ir.astype(np.float32)


def fir_lowpass(fc: float, taps: int = 127, sr: int = SR, beta: float = 8.0) -> np.ndarray:
    """Linear-phase windowed-sinc low-pass (odd ``taps``); delay = (taps - 1) / 2 samples."""
    m = np.arange(taps) - (taps - 1) / 2.0
    h = np.sinc(2.0 * fc / sr * m) * (2.0 * fc / sr) * np.kaiser(taps, beta)
    return h / np.sum(h)


def measure_response(fn: Callable[[np.ndarray], np.ndarray], n: int = 1 << 15, sr: int = SR):
    """Magnitude response (freqs, dB) of an LTI processing function via an impulse (for tests)."""
    imp = np.zeros(n)
    imp[0] = 1.0
    y = fn(imp)
    sp = np.abs(np.fft.rfft(y, n))
    return np.fft.rfftfreq(n, 1.0 / sr), 20.0 * np.log10(np.maximum(sp, 1e-12))
