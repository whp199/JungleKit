# SPDX-License-Identifier: AGPL-3.0-or-later
"""Effects: saturation, dynamics, modulation, space (reverb / echo impulse responses),
vintage-sampler colour, and "nostalgia" artefacts (vinyl, tape).

Bank-time helpers are plain functions on whole sounds. Stream-time processors are small classes
(``StreamSat``, ``Compressor``, ``Limiter``, ``Chorus``, plus ``filt.StreamFIR`` for anything
linear) that keep their state between chunks so the stream never clicks at chunk borders.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence

import numpy as np

from .core import (LN1000, SR, TAU, as_stereo, db2lin, fast_len, pad_to, pan_gains, read_cubic,
                   read_linear, rng_for, smooth)
from .filt import StreamFIR, band_split, eq, fir_lowpass, ir_from_spec, response
from .gen import colored, shaped_noise

# ----------------------------------------------------------------------------- saturation

def _up(x: np.ndarray, k: int) -> np.ndarray:
    """Band-limited FFT interpolation by integer factor k (last axis)."""
    n = x.shape[-1]
    sp = np.fft.rfft(x, axis=-1)
    big = np.zeros(x.shape[:-1] + (k * n // 2 + 1,), dtype=np.complex128)
    big[..., : sp.shape[-1]] = sp
    if n % 2 == 0:
        big[..., n // 2] *= 0.5
    return np.fft.irfft(big, k * n, axis=-1) * k


def _down(y: np.ndarray, k: int) -> np.ndarray:
    """Band-limited FFT decimation by integer factor k (last axis)."""
    m = y.shape[-1]
    n = m // k
    sp = np.fft.rfft(y, axis=-1)[..., : n // 2 + 1].copy()
    return np.fft.irfft(sp, n, axis=-1) / k


def waveshape(u: np.ndarray, kind: str = "tanh", bias: float = 0.0) -> np.ndarray:
    """Static non-linearity (input already includes drive). Small-signal gain is 1 for all kinds."""
    if kind == "tanh":
        return np.tanh(u + bias) - math.tanh(bias) if bias else np.tanh(u)
    if kind == "tube":            # asymmetric: even harmonics, soft on one side
        b = bias or 0.25
        return (np.tanh(u + b) - math.tanh(b)) / (1.0 - math.tanh(b) ** 2)
    if kind == "soft":            # cubic soft clip, reaches +-1 at |u| = 1.5
        v = np.clip(u, -1.5, 1.5)
        return v - (4.0 / 27.0) * v ** 3
    if kind == "clip":
        return np.clip(u, -1.0, 1.0)
    if kind == "diode":           # exponential knee, a little asymmetric
        pos = 1.0 - np.exp(-np.maximum(u, 0.0))
        neg = -(1.0 - np.exp(np.minimum(u, 0.0) * 0.8)) / 0.8
        return pos + neg
    if kind == "fold":            # gentle sine fold for digital "glass"
        return np.sin(u)
    if kind == "atan":
        return (2.0 / math.pi) * np.arctan(u * (math.pi / 2.0))
    raise ValueError(f"unknown waveshape {kind!r}")


def saturate(x: np.ndarray, drive_db: float = 6.0, kind: str = "tanh", bias: float = 0.0, os: int = 2,
             mix: float = 1.0, comp: bool = True) -> np.ndarray:
    """Oversampled saturation for bank sounds. With ``comp`` the small-signal level is unchanged
    (peaks get squashed); without it the output is hot (use to add level + harmonics).

    kinds: tanh | tube | soft | clip | diode | atan | fold | tape (tanh with HF pre-emphasis so
    highs compress first, like tape).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    g = db2lin(drive_db)
    if kind == "tape":
        xin = eq(x, [("hs", 3500.0, 5.0)])
        y = saturate(xin, drive_db, "tanh", bias or 0.04, os, 1.0, comp)
        y = eq(y, [("hs", 3500.0, -5.0), ("hp1", 8.0)])
        return x * (1.0 - mix) + y * mix if mix < 1.0 else y
    xp = pad_to(x, fast_len(n + 64))
    u = (_up(xp, os) if os > 1 else xp) * g
    y = waveshape(u, kind, bias)
    if os > 1:
        y = _down(y, os)
    y = y[..., :n]
    if comp:
        y = y / g
    if bias or kind in ("tube", "diode"):
        y = y - np.mean(y, axis=-1, keepdims=True)
    return x * (1.0 - mix) + y * mix if mix < 1.0 else y


def _logcosh(v: np.ndarray) -> np.ndarray:
    a = np.abs(v)
    return a + np.log1p(np.exp(-2.0 * a)) - math.log(2.0)


class StreamSat:
    """Stream-safe tanh saturator with first-order antiderivative anti-aliasing (no oversampling).

    Unity small-signal gain; ``drive_db`` pushes the signal into the curve. Half-sample delay.
    """

    def __init__(self, drive_db: float = 3.0, channels: int = 2):
        self.g = db2lin(drive_db)
        self.prev = np.zeros(channels)

    def reset(self) -> None:
        self.prev[:] = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        u = np.asarray(x, dtype=np.float64) * self.g
        up = np.concatenate([self.prev[:, None], u[:, :-1]], axis=1)
        d = u - up
        small = np.abs(d) < 1e-6
        dd = np.where(small, 1.0, d)
        y = np.where(small, np.tanh(0.5 * (u + up)), (_logcosh(u) - _logcosh(up)) / dd)
        self.prev = u[:, -1].copy()
        return y / self.g


# ----------------------------------------------------------------------------- dynamics

class Compressor:
    """Feed-forward compressor with soft knee, RMS/peak detector, optional side-chain high-pass,
    parallel ``mix`` and control-rate ballistics (32-sample hops, linearly interpolated gain).

    Stateful and chunk-invariant: processing a stream in pieces of any size gives the same samples
    as processing it whole. Stereo-linked. ``thresh_db`` is in dBFS of the detector signal; the
    RMS detector averages over ``rms_ms`` first, so a steady sine reads its true RMS level.
    """

    HOP = 32

    def __init__(self, thresh_db: float = -18.0, ratio: float = 4.0, attack_ms: float = 10.0,
                 release_ms: float = 120.0, knee_db: float = 6.0, makeup_db: float = 0.0,
                 detector: str = "rms", mix: float = 1.0, sc_hp: float = 0.0, channels: int = 2,
                 rms_ms: float = 8.0):
        self.thresh = float(thresh_db)
        self.ratio = max(1.0, float(ratio))
        self.knee = max(0.01, float(knee_db))
        self.makeup = float(makeup_db)
        self.detector = detector
        self.mix = float(mix)
        hop = self.HOP
        self.ca = 1.0 - math.exp(-hop / (max(attack_ms, 0.05) * 0.001 * SR))
        self.cr = 1.0 - math.exp(-hop / (max(release_ms, 1.0) * 0.001 * SR))
        self.cm = 1.0 - math.exp(-hop / (max(rms_ms, 0.7) * 0.001 * SR))
        self.sc = StreamFIR(ir_from_spec([("hp", sc_hp)], 2048), channels) if sc_hp > 0.0 else None
        self.reset()

    def reset(self) -> None:
        self.gr = 0.0                 # gain reduction (dB >= 0) after the last completed hop
        self.gr_prev = 0.0            # ... and after the one before it
        self.ms = 0.0                 # smoothed mean square (rms detector)
        self.pend = np.zeros(0)       # detector samples of the hop in progress
        self.last_gr = 0.0            # mean gain reduction of the last processed chunk (meters)
        if self.sc is not None:
            self.sc.reset()

    def process(self, x: np.ndarray, sidechain: np.ndarray | None = None) -> np.ndarray:
        x = np.asarray(x)
        mono = x.ndim == 1
        xs = x[None, :] if mono else x
        n = xs.shape[1]
        if n == 0:
            return x
        det = xs if sidechain is None else (sidechain[None, :] if sidechain.ndim == 1 else sidechain)
        if self.sc is not None:
            if det.shape[0] != self.sc.channels:
                det = np.broadcast_to(det.mean(axis=0, keepdims=True), (self.sc.channels, n))
            det = self.sc.process(det)
        hop = self.HOP
        pos = len(self.pend)
        buf = np.concatenate([self.pend, np.max(np.square(det, dtype=np.float64), axis=0)])
        m = len(buf) // hop
        self.pend = buf[m * hop:].copy()
        blocks = buf[:m * hop].reshape(m, hop)
        lev2 = (blocks.max(axis=1) if self.detector == "peak" else blocks.mean(axis=1)).tolist()
        slope = 1.0 - 1.0 / self.ratio
        k = self.knee
        hk = 0.5 * k
        th = self.thresh
        ca, cr, cm = self.ca, self.cr, self.cm
        rms = self.detector != "peak"
        gr = self.gr
        ms = self.ms
        log10 = math.log10
        traj = [self.gr_prev, gr]
        for v in lev2:
            if rms:
                ms += (v - ms) * cm
                v = ms
            over = (10.0 * log10(v) if v > 1e-18 else -180.0) - th
            if over <= -hk:
                tgt = 0.0
            elif over >= hk:
                tgt = slope * over
            else:
                tgt = slope * (over + hk) ** 2 / (2.0 * k)
            gr += (tgt - gr) * (ca if tgt > gr else cr)
            traj.append(gr)
        self.gr_prev, self.gr, self.ms = traj[-2], gr, ms
        # sample t of hop h plays the ramp from the hop-before-last value to the last completed one
        p = pos + np.arange(n)
        h = p // hop
        fr = ((p - h * hop) + 1.0) / hop
        tr = np.asarray(traj)
        grs = tr[h] + (tr[h + 1] - tr[h]) * fr
        self.last_gr = float(grs.mean())
        gain = np.power(10.0, (self.makeup - grs) / 20.0)
        y = xs * gain
        if self.mix < 1.0:
            y = xs * (1.0 - self.mix) + y * self.mix
        return y[0] if mono else y


def compress(x: np.ndarray, **kw) -> np.ndarray:
    """One-shot compression of a whole sound (see ``Compressor`` for parameters)."""
    ch = 1 if np.ndim(x) == 1 else np.shape(x)[0]
    return Compressor(channels=ch, **kw).process(x)


def _sliding_min(x: np.ndarray, w: int) -> np.ndarray:
    """m[i] = min(x[i : i + w]); output length len(x) - w + 1. O(n log w)."""
    if w <= 1:
        return x
    m = x
    span = 1
    while span * 2 <= w:
        m = np.minimum(m[:-span], m[span:])
        span *= 2
    if span < w:
        d = w - span
        m = np.minimum(m[:-d], m[d:])
    return m


class Limiter:
    """Look-ahead brick-wall limiter (stream-safe, chunk-invariant, stereo-linked).

    The required gain gets an instant attack / exponential release (exact, per sample), then a
    running minimum and a moving average over the look-ahead window: peaks never exceed the
    ceiling and every gain move is a smooth ramp. Adds ``latency`` samples of delay.
    """

    def __init__(self, ceiling_db: float = -1.0, lookahead_ms: float = 4.0, release_ms: float = 150.0,
                 channels: int = 2):
        self.ceiling = db2lin(ceiling_db)
        self.w = max(8, int(lookahead_ms * 0.001 * SR))
        self.latency = self.w - 1
        self.rate = 1.0 / (max(release_ms, 1.0) * 0.001 * SR)     # e-folds per sample
        self.channels = channels
        self.reset()

    def reset(self) -> None:
        self.hx = np.zeros((self.channels, self.w - 1))
        self.hr = np.ones(self.w - 1)
        self.hm = np.ones(self.w - 1)
        self.lu = -np.inf             # log of the current reduction (1 - gain)
        self.idle = True
        self.last_gr_db = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        n = x.shape[1]
        if n == 0:
            return x
        w = self.w
        xx = np.concatenate([self.hx, x], axis=1)
        self.hx = xx[:, -(w - 1):].copy()
        xd = xx[:, :n]
        pk = np.max(np.abs(x), axis=0)
        if self.idle and float(pk.max()) <= self.ceiling:
            self.last_gr_db = 0.0
            return xd
        need = 1.0 - np.minimum(1.0, self.ceiling / np.maximum(pk, 1e-12))
        # u[t] = max(need[t], u[t-1] * exp(-rate))  ==  exp(cummax(log need[k] + rate k) - rate t)
        ramp = self.rate * np.arange(1.0, n + 1.0)
        with np.errstate(divide="ignore"):
            lg = np.log(need) + ramp
        lu = np.maximum.accumulate(np.concatenate([[self.lu], lg]))[1:] - ramp
        self.lu = float(lu[-1])
        rr = np.concatenate([self.hr, 1.0 - np.exp(lu)])
        self.hr = rr[-(w - 1):].copy()
        mn = _sliding_min(rr, w)
        mm = np.concatenate([self.hm, mn])
        self.hm = mm[-(w - 1):].copy()
        cs = np.cumsum(np.concatenate([[0.0], mm]))
        s = (cs[w:] - cs[:-w]) / w
        self.idle = bool(self.lu < -11.5 and float(self.hr.min()) > 0.99999 and float(self.hm.min()) > 0.99999)
        self.last_gr_db = float(-20.0 * math.log10(max(1e-6, float(s.min()))))
        return np.clip(xd * s, -self.ceiling, self.ceiling)


def limit(x: np.ndarray, ceiling_db: float = -1.0, lookahead_ms: float = 4.0, release_ms: float = 150.0) -> np.ndarray:
    """Limit a whole sound (latency compensated; output has the input's length)."""
    xs = as_stereo(np.asarray(x, dtype=np.float64))
    lim = Limiter(ceiling_db, lookahead_ms, release_ms, channels=2)
    y = lim.process(np.concatenate([xs, np.zeros((2, lim.latency))], axis=1))[:, lim.latency:]
    return y[0] if np.ndim(x) == 1 else y


def transient_shape(x: np.ndarray, attack_db: float = 3.0, sustain_db: float = 0.0,
                    fast: float = 0.0015, slow: float = 0.045) -> np.ndarray:
    """Envelope-difference transient designer (bank-time): boost/cut attacks and sustain."""
    a = np.max(np.abs(as_stereo(x)), axis=0)
    ef = smooth(a, fast)
    es = smooth(a, slow)
    t = (ef - es) / (ef + es + 1e-9)
    gdb = attack_db * np.maximum(t, 0.0) + sustain_db * np.maximum(-t, 0.0)
    return x * np.power(10.0, smooth(gdb, 0.001) / 20.0)


# ----------------------------------------------------------------------------- modulation (chorus family)

class Chorus:
    """Multi-voice modulated-delay chorus (Juno, string-ensemble, dimension presets).

    Each voice is a dict: rate (Hz), depth_ms, base_ms, phase (cycles), pan (-1..1),
    src ('l' | 'r' | 'm'), gain, optional rate2 / depth2_ms (second, faster LFO as in ensembles).
    Stateful: call ``process`` chunk after chunk, or once for a whole sound. Output is stereo.
    """

    PRESETS = {
        # Roland Juno-60 style: one BBD pair, right channel modulated in anti-phase
        "juno1": dict(mix=0.9, dry=0.9, shape="tri", voices=[
            dict(rate=0.513, depth_ms=1.85, base_ms=3.5, phase=0.0, pan=-1.0, src="l"),
            dict(rate=0.513, depth_ms=1.85, base_ms=3.5, phase=0.5, pan=1.0, src="r")]),
        "juno2": dict(mix=0.9, dry=0.9, shape="tri", voices=[
            dict(rate=0.863, depth_ms=1.85, base_ms=3.5, phase=0.0, pan=-1.0, src="l"),
            dict(rate=0.863, depth_ms=1.85, base_ms=3.5, phase=0.5, pan=1.0, src="r")]),
        "juno12": dict(mix=0.8, dry=0.9, shape="sin", voices=[
            dict(rate=9.75, depth_ms=0.2, base_ms=3.5, phase=0.0, pan=-1.0, src="l"),
            dict(rate=9.75, depth_ms=0.2, base_ms=3.5, phase=0.5, pan=1.0, src="r")]),
        # Solina / string-machine triple chorus: three lines 120 degrees apart, slow + fast LFO
        "ensemble": dict(mix=1.0, dry=0.25, shape="sin", voices=[
            dict(rate=0.6, depth_ms=1.1, base_ms=5.5, phase=0.0, pan=-0.9, src="m", rate2=6.0, depth2_ms=0.16),
            dict(rate=0.6, depth_ms=1.1, base_ms=5.5, phase=1 / 3, pan=0.0, src="m", rate2=6.0, depth2_ms=0.16),
            dict(rate=0.6, depth_ms=1.1, base_ms=5.5, phase=2 / 3, pan=0.9, src="m", rate2=6.0, depth2_ms=0.16)]),
        # subtle widening without obvious wobble
        "dimension": dict(mix=0.55, dry=1.0, shape="tri", voices=[
            dict(rate=0.25, depth_ms=0.9, base_ms=7.0, phase=0.0, pan=-1.0, src="l"),
            dict(rate=0.25, depth_ms=0.9, base_ms=7.0, phase=0.5, pan=1.0, src="r"),
            dict(rate=0.5, depth_ms=0.5, base_ms=11.0, phase=0.25, pan=1.0, src="l", gain=0.5),
            dict(rate=0.5, depth_ms=0.5, base_ms=11.0, phase=0.75, pan=-1.0, src="r", gain=0.5)]),
    }

    def __init__(self, preset: str | None = "juno1", voices: Sequence[dict] | None = None,
                 mix: float | None = None, dry: float | None = None, shape: str | None = None):
        cfg = dict(self.PRESETS[preset]) if preset else dict(mix=0.5, dry=1.0, shape="tri", voices=[])
        self.voices = list(voices) if voices is not None else list(cfg["voices"])
        self.mix = cfg["mix"] if mix is None else mix
        self.dry = cfg["dry"] if dry is None else dry
        self.shape = cfg["shape"] if shape is None else shape
        dmax = max((v["base_ms"] + v["depth_ms"] + v.get("depth2_ms", 0.0) for v in self.voices), default=1.0)
        self.h = int(dmax * 0.001 * SR) + 4
        self.hist = np.zeros((2, self.h))
        self.t = 0

    def reset(self) -> None:
        self.hist[:] = 0.0
        self.t = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        xs = np.asarray(as_stereo(x), dtype=np.float64)
        n = xs.shape[1]
        buf = np.concatenate([self.hist, xs], axis=1)
        self.hist = buf[:, -self.h:].copy()
        out = xs * self.dry
        tt = (self.t + np.arange(n)) / SR
        base_pos = self.h + np.arange(n, dtype=np.float64)
        mid = None
        for v in self.voices:
            ph = v["rate"] * tt + v.get("phase", 0.0)
            if self.shape == "tri":
                lfo = 4.0 * np.abs((ph % 1.0) - 0.5) - 1.0
            else:
                lfo = np.sin(TAU * ph)
            d = v["base_ms"] + v["depth_ms"] * lfo
            if v.get("rate2"):
                d = d + v.get("depth2_ms", 0.0) * np.sin(TAU * (v["rate2"] * tt + v.get("phase", 0.0)))
            src = v.get("src", "m")
            if src == "l":
                s = buf[0]
            elif src == "r":
                s = buf[1]
            else:
                if mid is None:
                    mid = 0.5 * (buf[0] + buf[1])
                s = mid
            wet = read_linear(s, base_pos - d * (0.001 * SR))
            gl, gr = pan_gains(v.get("pan", 0.0))
            g = self.mix * v.get("gain", 1.0)
            out[0] += wet * (g * gl)
            out[1] += wet * (g * gr)
        self.t += n
        return out


def chorus(x: np.ndarray, preset: str = "juno1", **kw) -> np.ndarray:
    """One-shot chorus of a whole sound (returns stereo)."""
    return Chorus(preset, **kw).process(x)


def tremolo(x: np.ndarray, rate: float = 5.0, depth: float = 0.3, t0: int = 0, phase: float = 0.0) -> np.ndarray:
    n = np.shape(x)[-1]
    return x * (1.0 - depth * (0.5 + 0.5 * np.sin(TAU * rate * (np.arange(n) + t0) / SR + phase)))


def autopan(x: np.ndarray, rate: float = 1.0, depth: float = 0.6, t0: int = 0, phase: float = 0.0) -> np.ndarray:
    """Stereo auto-pan (suitcase-Rhodes tremolo): constant-power, returns (2, n)."""
    xs = as_stereo(x)
    n = xs.shape[1]
    p = depth * np.sin(TAU * rate * (np.arange(n) + t0) / SR + phase)
    a = (p + 1.0) * (math.pi * 0.25)
    return np.stack([xs[0] * np.cos(a), xs[1] * np.sin(a)]) * math.sqrt(2.0)


# ----------------------------------------------------------------------------- space: impulse responses

def reverb_ir(t60: float = 2.8, predelay: float = 0.02, bright: float = 0.5, bass_mult: float = 1.1,
              er_level_db: float = -5.0, er_span: float = 0.07, er_count: int = 16, build: float = 0.03,
              lo_cut: float = 160.0, hi_cut: float = 11000.0, width: float = 1.0, seed: int = 1) -> np.ndarray:
    """Synthesize a stereo reverb impulse response -> float32 (2, L), unit energy per channel.

    Late field: Gaussian noise in 15 half-octave bands, each with its own exponential decay
    (``t60`` at mid frequencies, ``bass_mult`` x below ~250 Hz, highs damped according to
    ``bright`` 0..1), fading in over ``build`` seconds (diffusion build-up). Early reflections:
    ``er_count`` diffuse taps spread over ``er_span`` seconds, panned at random. Left and right
    use independent noise (wide, smooth, colourless). Typical uses:

      plate   reverb_ir(1.8, 0.0, bright=0.8, er_count=0, build=0.004)
      room    reverb_ir(0.5, 0.004, bright=0.6, er_span=0.03, er_level_db=0, build=0.01)
      hall    reverb_ir(3.2, 0.025, bright=0.4)
      ocean   reverb_ir(6.0, 0.04, bright=0.25, bass_mult=1.0, lo_cut=250)
    """
    rng = rng_for("reverb_ir", round(t60, 4), round(predelay, 5), bright, bass_mult, er_level_db,
                  er_span, er_count, build, seed)
    centers = np.geomspace(80.0, 12800.0, 15)
    f_damp = 1800.0 * 4.0 ** float(np.clip(bright, 0.0, 1.0))
    t60f = t60 / np.sqrt(1.0 + (centers / f_damp) ** 2)
    t60f *= 1.0 + (bass_mult - 1.0) / (1.0 + (centers / 250.0) ** 2)
    levels = -1.2 * (1.0 - bright) * np.maximum(0.0, np.log2(centers / 2500.0))
    n_late = int(min(12.0, float(t60f.max()) * 1.2 + 0.05) * SR)
    late = shaped_noise(n_late, centers, levels, t60f, rng, channels=2)
    t = np.arange(n_late) / SR
    late *= 1.0 - np.exp(-t / max(build, 1e-4))
    late /= math.sqrt(float(np.mean(np.sum(late * late, axis=1)))) + 1e-30
    pre = int(predelay * SR)
    n = pre + n_late
    ir = np.zeros((2, n))
    ir[:, pre:] += late
    if er_count > 0:
        er = np.zeros((2, n))
        burst_n = int(0.004 * SR)
        tb = np.arange(burst_n) / SR
        e_tot = 0.0
        for k in range(er_count):
            tk = er_span * ((k + 0.35 + 0.5 * rng.random()) / er_count) ** 1.5
            gk = (1.0 - 0.65 * tk / er_span) * rng.choice((-1.0, 1.0))
            gl, gr = pan_gains(rng.uniform(-0.85, 0.85))
            i0 = pre + int(tk * SR)
            if i0 + burst_n >= n:
                continue
            for c, gc in ((0, gl), (1, gr)):
                b = rng.standard_normal(burst_n) * np.exp(-tb / 0.0009)
                b /= math.sqrt(float(np.sum(b * b))) + 1e-30
                er[c, i0:i0 + burst_n] += b * (gk * gc)
            e_tot += gk * gk
        if e_tot > 0.0:
            er *= math.sqrt(db2lin(er_level_db) ** 2 / (0.5 * e_tot))
            ir += er
    spec = []
    if lo_cut > 0:
        spec.append(("hp", lo_cut, 0.707))
    if hi_cut and hi_cut < 20000:
        spec.append(("lp", hi_cut, 0.707))
    if spec:
        ir = eq(ir, spec, tail=0.05)
    if width < 1.0:
        m = 0.5 * (ir[0] + ir[1])
        s = 0.5 * (ir[0] - ir[1]) * width
        ir = np.stack([m + s, m - s])
    k = int(0.1 * SR)
    if n > 2 * k:
        ir[:, -k:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(k) + 1) / k)
    ir /= math.sqrt(float(np.mean(np.sum(ir * ir, axis=1)))) + 1e-30
    return ir.astype(np.float32)


def echo_ir(delay: float, feedback: float = 0.45, lo: float = 350.0, hi: float = 3800.0,
            ping_pong: float = 1.0, max_repeats: int = 14, floor_db: float = -54.0,
            offset_r: float = 0.0) -> np.ndarray:
    """Impulse response of a band-limited feedback echo -> float32 (2, L) for ``StreamFIR``.

    Repeat k (k = 1, 2, ...) arrives after k * ``delay`` seconds at level feedback^(k-1) and has
    passed the feedback-path band-pass (``lo``..``hi`` Hz) k times, so repeats get darker and
    thinner like a tape / BBD echo. ``ping_pong`` 0..1 alternates repeats between left and right.
    ``offset_r`` skews the right-channel delay by a fraction (e.g. 0.01 for a wide echo).
    """
    fb = float(np.clip(feedback, 0.0, 0.95))
    reps = max_repeats if fb <= 0.0 else int(min(max_repeats, max(1, math.ceil(floor_db / (20.0 * math.log10(max(fb, 1e-3)))) + 1)))
    if fb <= 0.0:
        reps = 1
    d = max(1, int(round(delay * SR)))
    nb = 2048
    f = np.fft.rfftfreq(nb, 1.0 / SR)
    h1 = response(f, [("hp1", lo), ("lp", hi, 0.6)])
    n = d * reps + nb + int(abs(offset_r) * d * reps) + 8
    ir = np.zeros((2, n))
    hk = np.ones(len(f), dtype=np.complex128)
    for k in range(1, reps + 1):
        hk = hk * h1
        tap = np.fft.irfft(hk, nb) * fb ** (k - 1)
        tap[-nb // 8:] *= np.linspace(1.0, 0.0, nb // 8)
        side = 1.0 if (k % 2) else -1.0            # odd repeats left, even right
        pan = -side * ping_pong
        gl, gr = pan_gains(pan)
        il = d * k
        ir_r = int(round(d * k * (1.0 + offset_r)))
        ir[0, il:il + nb] += tap * (gl * math.sqrt(2.0))
        ir[1, ir_r:ir_r + nb] += tap * (gr * math.sqrt(2.0))
    return ir.astype(np.float32)


def convolve(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Full FFT convolution of a whole sound with an IR. Mono/stereo in any combination; the
    result is stereo if either input is. Output length = len(x) + len(ir) - 1."""
    x = np.asarray(x, dtype=np.float64)
    ir = np.asarray(ir, dtype=np.float64)
    n = x.shape[-1] + ir.shape[-1] - 1
    nfft = fast_len(n)
    if x.ndim == 1 and ir.ndim == 1:
        return np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(ir, nfft), nfft)[:n]
    xs = as_stereo(x)
    irs = as_stereo(ir)
    return np.fft.irfft(np.fft.rfft(xs, nfft, axis=1) * np.fft.rfft(irs, nfft, axis=1), nfft, axis=1)[:, :n]


def add_space(x: np.ndarray, ir: np.ndarray, wet_db: float = -12.0, dry_db: float = 0.0,
              tail: float | None = None) -> np.ndarray:
    """Bank-time convenience: dry + convolved wet, stereo. ``tail`` limits the added length (s)."""
    xs = as_stereo(np.asarray(x, dtype=np.float64))
    wet = convolve(xs, ir)
    if tail is not None:
        keep = min(wet.shape[1], xs.shape[1] + int(tail * SR))
        wet = wet[:, :keep]
        k = min(keep, int(0.05 * SR))
        wet[:, -k:] *= np.linspace(1.0, 0.0, k)
    out = wet * db2lin(wet_db)
    out[:, : xs.shape[1]] += xs * db2lin(dry_db)
    return out


# ----------------------------------------------------------------------------- vintage sampler colour

def bitcrush(x: np.ndarray, bits: float = 12.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Quantise to ``bits`` (full scale +-1). With ``rng`` adds TPDF dither (less gritty)."""
    q = 2.0 ** (bits - 1.0)
    if rng is not None:
        d = (rng.random(np.shape(x)) - rng.random(np.shape(x))) / q
        return np.round((x + d) * q) / q
    return np.round(np.asarray(x) * q) / q


def _converter_period(n: int, rate: float) -> tuple[int, int]:
    """Lengths of one common stretch of time at ``rate`` Hz and at 48 kHz (room for ``n`` samples and
    the filters' ringing), so that both conversions are exact in the frequency domain."""
    fr = Fraction(rate / SR).limit_denominator(2000)
    k = fast_len(int(math.ceil((n + 8192) / fr.denominator)))
    return k * fr.numerator, k * fr.denominator


def _sample(x: np.ndarray, m: int, nn: int) -> np.ndarray:
    """``m`` samples of the 48 kHz signal ``x`` (taken as ``nn`` samples long) at a rate of m / nn times
    48 kHz. Ideal sampling: whatever the input filter left above half the new rate aliases, as it does
    in the machine, and nothing else is added (an interpolating read adds images of its own)."""
    spec = np.fft.fft(x, nn, axis=-1)
    idx = np.fft.fftfreq(nn, 1.0 / nn).astype(np.int64) % m
    flat = spec.reshape(-1, nn)
    out = np.empty((flat.shape[0], m), dtype=np.complex128)
    for i, row in enumerate(flat):
        out[i] = np.bincount(idx, weights=row.real, minlength=m) + 1j * np.bincount(idx, weights=row.imag, minlength=m)
    return np.fft.ifft(out, axis=-1).real.reshape(x.shape[:-1] + (m,)) * (m / nn)


def _hold(v: np.ndarray, nn: int, stairs: bool = True) -> np.ndarray:
    """The output of a converter, ``nn`` samples at 48 kHz for the samples ``v``. With ``stairs`` it is
    the stair-step of a zero-order hold: the spectrum of the samples repeats around every multiple of
    their rate, each image weighted by the hold's sinc; the images below 24 kHz are kept (they are the
    machine's grit), the ones above are left out. Reading the staircase at the 48 kHz sample instants
    instead would fold those back as inharmonic tones. Without ``stairs``: the base band alone."""
    m = v.shape[-1]
    b = np.arange(nn // 2 + 1)
    if stairs:
        x = b / m
        w = np.sinc(x) * np.exp(-1j * np.pi * x) * (nn / m)
    else:
        w = np.where(2 * b < m, nn / m, 0.0)
    return np.fft.irfft(np.fft.fft(v, axis=-1)[..., b % m] * w, nn, axis=-1)


def rate_reduce(x: np.ndarray, rate: float, aa_order: int = 8, aa_ratio: float = 0.45, hold: bool = True,
                recon_fc: float | None = None, recon_order: int = 4, bits: float | None = None) -> np.ndarray:
    """Model an old converter pair: (anti-alias filter) -> sample at ``rate`` Hz -> (quantise) ->
    zero-order hold back to 48 kHz -> reconstruction low-pass.

    ``aa_order`` 0 skips the input filter (aliasing, crunchy); ``hold`` False rebuilds the base band
    alone instead of the stair-step (cleaner, no images); ``recon_fc`` defaults to aa_ratio * rate.
    Output has the input's length.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    if aa_order > 0:
        x = eq(x, [("blp", aa_ratio * rate, aa_order)], tail=0.02)
    m, nn = _converter_period(n, rate)
    v = _sample(x, m, nn)
    if bits is not None:
        v = bitcrush(v, bits)
    y = _hold(v, nn, hold)[..., :n]
    if recon_order > 0:
        y = eq(y, [("blp", recon_fc or aa_ratio * rate, recon_order)], tail=0.02)
    return y


SAMPLER_MODELS = {
    # name: (rate Hz, bits, aa_order, hold, recon_fc, recon_order, drive_db)
    "s950": (30000.0, 12.0, 8, True, 12500.0, 6, 2.0),      # Akai S950: 12-bit, steep 6-pole output filter
    "s950lo": (20000.0, 12.0, 8, True, 8500.0, 6, 3.0),     # same, sampled at a thrifty rate
    "sp1200": (26040.0, 12.0, 5, True, 14000.0, 2, 3.0),    # E-mu SP-1200: gritty images left in
    "mpc60": (40000.0, 12.0, 8, True, 17000.0, 4, 1.5),     # Akai MPC60: clean-ish, punchy
    "s1000": (44100.0, 16.0, 8, False, 19000.0, 4, 0.5),    # 16-bit era: nearly transparent
    "ps1": (22050.0, 12.0, 6, False, 5800.0, 2, 0.0),       # PlayStation SPU-like softness
}


def sampler_color(x: np.ndarray, model: str = "s950", rate: float | None = None, bits: float | None = None,
                  drive_db: float | None = None) -> np.ndarray:
    """Run a sound through a vintage-sampler signal path (input stage -> ADC -> DAC -> filter)."""
    r, b, aa, hold, rfc, rord, drv = SAMPLER_MODELS[model]
    scale = (rate / r) if rate else 1.0
    r = rate or r
    b = bits or b
    drv = drv if drive_db is None else drive_db
    y = np.asarray(x, dtype=np.float64)
    if drv > 0.0:
        y = saturate(y, drv, "tube", bias=0.1, os=2)
    y = rate_reduce(y, r, aa_order=aa, hold=hold, recon_fc=rfc * scale, recon_order=rord, bits=b)
    return y


def timestretch_cyclic(x: np.ndarray, factor: float, cycle: float = 0.022, xfade: float = 0.25) -> np.ndarray:
    """Akai-style cyclic time-stretch: fixed-length grains are repeated / skipped and crossfaded.

    ``factor`` > 1 lengthens. The fixed ``cycle`` (grain) length gives the famous metallic buzz at
    1/cycle Hz when stretching by large amounts. Pitch is unchanged.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    g = max(64, int(cycle * SR))
    xf = max(8, int(g * xfade))
    hop_out = g - xf
    hop_in = hop_out / factor
    n_out = int(n * factor)
    win = np.ones(g)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(xf) + 0.5) / xf)
    win[:xf] = ramp
    win[-xf:] = ramp[::-1]
    first = win.copy()
    first[:xf] = 1.0                                       # the sound's own attack is not faded in
    out = np.zeros(x.shape[:-1] + (n_out + g,))
    xp = pad_to(x, n + g)
    j = 0
    while j * hop_out < n_out:
        a = int(j * hop_in)
        if a >= n:
            break
        out[..., j * hop_out: j * hop_out + g] += xp[..., a:a + g] * (win if j else first)
        j += 1
    return out[..., :n_out]


# ----------------------------------------------------------------------------- nostalgia: tape & vinyl

def wow_flutter(x: np.ndarray, wow: float = 0.0015, wow_rate: float = 0.7, flutter: float = 0.0004,
                flutter_rate: float = 7.5, drift: float = 0.0005, seed: int = 0) -> np.ndarray:
    """Tape/vinyl speed instability: depths are fractional speed deviations (0.0015 = 0.15 %)."""
    n = np.shape(x)[-1]
    rng = rng_for("wow", seed, n)
    t = np.arange(n) / SR
    sp = (1.0 + wow * np.sin(TAU * wow_rate * t + rng.uniform(0, TAU))
          + flutter * np.sin(TAU * flutter_rate * t + rng.uniform(0, TAU)))
    if drift > 0.0:
        k = max(2, int(n / (SR * 1.5)) + 2)
        sp = sp + drift * np.interp(t, np.linspace(0, t[-1] if n > 1 else 1.0, k), rng.standard_normal(k))
    pos = np.concatenate([[0.0], np.cumsum(sp[:-1])])
    pos *= (n - 1) / max(pos[-1], 1.0)            # keep overall length / sync
    return read_cubic(x, pos)


def vinyl_noise(n: int, seed: int = 0, crackle_per_s: float = 5.0, crackle_db: float = -30.0,
                dust_db: float = -56.0, rumble_db: float = -60.0) -> np.ndarray:
    """Stereo vinyl surface noise: sparse clicks/pops, fine dust hiss breathing at 33 rpm, rumble.

    Levels are approximate dBFS peak (clicks) / RMS (dust, rumble). Returns float64 (2, n).
    """
    rng = rng_for("vinyl", seed, n, crackle_per_s)
    out = np.zeros((2, n))
    cnt = rng.poisson(max(0.0, crackle_per_s) * n / SR)
    amp = db2lin(crackle_db)
    for _ in range(int(cnt)):
        i0 = int(rng.integers(0, max(1, n - 200)))
        ln = int(rng.integers(12, 90))
        fr = rng.uniform(1500.0, 7000.0)
        a = amp * min(4.0, float(rng.lognormal(-1.0, 0.9)))
        k = np.arange(ln)
        c = a * np.exp(-k / (ln * 0.22)) * np.sin(TAU * fr * k / SR + rng.uniform(0, TAU)) * rng.choice((-1.0, 1.0))
        gl, gr = pan_gains(rng.uniform(-0.7, 0.7))
        out[0, i0:i0 + ln] += c * gl * 1.414
        out[1, i0:i0 + ln] += c * gr * 1.414
    if dust_db > -100.0:
        dust = colored(n, rng, -1.5, channels=2)
        dust = eq(dust, [("hp", 700.0), ("lp", 9000.0)], tail=0.0)
        t = np.arange(n) / SR
        breath = 1.0 + 0.35 * np.sin(TAU * (33.333 / 60.0) * t + rng.uniform(0, TAU))
        out += dust * breath * db2lin(dust_db)
    if rumble_db > -100.0:
        rum = colored(n, rng, -6.0, channels=1)
        rum = eq(rum, [("hp", 18.0), ("lp", 70.0)], tail=0.0)
        rum /= np.sqrt(np.mean(rum * rum)) + 1e-30
        out += rum[None, :] * db2lin(rumble_db)
    return out


def tape_hiss(n: int, seed: int = 0, level_db: float = -62.0) -> np.ndarray:
    """Stereo tape hiss (noise rising towards ~6 kHz) at ``level_db`` dBFS RMS."""
    rng = rng_for("hiss", seed, n)
    h = colored(n, rng, 2.0, channels=2)
    h = eq(h, [("hp", 400.0), ("lp", 11000.0, 0.6)], tail=0.0)
    h /= np.sqrt(np.mean(h * h)) + 1e-30
    return h * db2lin(level_db)


# ----------------------------------------------------------------------------- stereo tools

def width(x: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Scale the side signal (0 = mono, 1 = unchanged, >1 = wider)."""
    xs = as_stereo(x)
    m = 0.5 * (xs[0] + xs[1])
    s = 0.5 * (xs[0] - xs[1]) * amount
    return np.stack([m + s, m - s])


def mono_below(x: np.ndarray, fc: float = 120.0) -> np.ndarray:
    """Collapse everything below ``fc`` to mono (zero-phase crossover). Bank-time."""
    xs = as_stereo(np.asarray(x, dtype=np.float64))
    lo, hi = band_split(xs, [fc])
    lm = 0.5 * (lo[0] + lo[1])
    return np.stack([hi[0] + lm, hi[1] + lm])


def haas(x: np.ndarray, ms: float = 12.0, side_db: float = -3.0, lp: float = 6000.0) -> np.ndarray:
    """Mono -> stereo by a short darkened delay on one side (keeps mono compatibility decent)."""
    m = np.asarray(x, dtype=np.float64)
    if m.ndim == 2:
        m = 0.5 * (m[0] + m[1])
    d = int(ms * 0.001 * SR)
    late = np.concatenate([np.zeros(d), m])[: len(m)]
    late = eq(late, [("lp", lp, 0.7)], tail=0.0) * db2lin(side_db)
    return np.stack([m, 0.6 * m + late]) * 0.85


def decorrelate(x: np.ndarray, amount: float = 0.6, seed: int = 0, f_lo: float = 250.0) -> np.ndarray:
    """Mono -> wide stereo via smooth random all-pass phase (above ``f_lo``); sums back to mono
    with only gentle comb colouring. ``amount`` 0..1 scales the phase spread. Bank-time."""
    m = np.asarray(x, dtype=np.float64)
    if m.ndim == 2:
        m = 0.5 * (m[0] + m[1])
    n = len(m)
    nfft = fast_len(n + 2048)
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    rng = rng_for("decor", seed)
    # smooth random phase curve on a log-frequency grid (about 6 control points per octave)
    grid = np.geomspace(30.0, 22000.0, 60)
    ph = np.interp(np.log(np.maximum(f, 30.0)), np.log(grid), rng.uniform(-np.pi, np.pi, 60)) * amount
    ph *= np.clip((np.log2(np.maximum(f, 1.0) / f_lo) + 0.5), 0.0, 1.0)
    sp = np.fft.rfft(m, nfft)
    l = np.fft.irfft(sp * np.exp(1j * ph), nfft)[:n]
    r = np.fft.irfft(sp * np.exp(-1j * ph), nfft)[:n]
    return np.stack([l, r])


def air_sat(x: np.ndarray, fc: float = 4000.0, thresh: float = 1.3, os: int = 2) -> np.ndarray:
    """What tape and twelve-bit samplers do to the top of a drum recording: the band above ``fc`` is
    soft-clipped at ``thresh`` times its own RMS and brought back to the level it had. The stick
    transients lose a few dB and the wash between them gains as much (at 1.3: about 4 and 7 dB on a
    break), so the top end reads as body, not ticks. The band below ``fc`` passes unchanged, and so
    does the spectrum's long-term balance. For whole sounds (the threshold follows the whole signal).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    if n < 512:
        return x.copy()
    h = fir_lowpass(fc, 255)
    flat = x.reshape(-1, n)
    lo = np.stack([np.convolve(c, h, mode="same") for c in flat]).reshape(x.shape)
    hi = x - lo
    r = math.sqrt(float(np.mean(hi * hi)))
    if r < 1e-9:
        return x.copy()
    t = max(0.05, float(thresh)) * r
    u = pad_to(hi, fast_len(n + 64)) / t
    y = np.tanh(_up(u, os)) if os > 1 else np.tanh(u)
    if os > 1:
        y = _down(y, os)
    y = y[..., :n]
    y *= r / (math.sqrt(float(np.mean(y * y))) + 1e-30)
    return lo + y


def exciter(x: np.ndarray, fc: float = 3500.0, amount_db: float = -14.0, drive_db: float = 12.0) -> np.ndarray:
    """Add synthesized upper harmonics: high-pass -> saturate -> high-pass -> mix in."""
    h = eq(x, [("hp", fc, 0.7)], tail=0.0)
    h = saturate(h, drive_db, "tube", os=2, comp=False)
    h = eq(h, [("hp", fc * 1.2, 0.7)], tail=0.0)
    return np.asarray(x, dtype=np.float64) + h * db2lin(amount_db)
