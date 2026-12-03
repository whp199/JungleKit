# SPDX-License-Identifier: AGPL-3.0-or-later
"""Vectorized pure-NumPy DSP primitives for JungleKit.

All real-time audio runs in fixed blocks of BLOCK samples (1024 = 21.33 ms)
at SR = 48000 Hz. Stereo buffers have shape (2, BLOCK) in float64 (or float32
for telemetry outputs). No scipy or C extensions are required.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

SR: int = 48000
BLOCK: int = 1024
NYQ: float = SR * 0.5
TAU: float = 2.0 * math.pi
_BLOCK_RAMP = np.arange(BLOCK, dtype=np.float64) / BLOCK


def midi_to_hz(midi: float | np.ndarray) -> float | np.ndarray:
    """Convert MIDI note number (69 = A4 = 440 Hz) to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def hz_to_midi(hz: float | np.ndarray) -> float | np.ndarray:
    """Convert frequency in Hz to MIDI note number."""
    if isinstance(hz, np.ndarray):
        return 69.0 + 12.0 * np.log2(np.maximum(hz, 1.0) / 440.0)
    return 69.0 + 12.0 * math.log2(max(float(hz), 1.0) / 440.0)


def pan_gains(pan: float | np.ndarray) -> Tuple[float | np.ndarray, float | np.ndarray]:
    """Constant-power stereo pan, pan in [-1, 1] -> (gain_l, gain_r)."""
    a = (np.clip(pan, -1.0, 1.0) + 1.0) * (math.pi * 0.25)
    return np.cos(a), np.sin(a)


def soft_clip(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    """Smooth symmetric soft clipper using tanh."""
    if drive == 1.0:
        return np.tanh(x)
    d = max(1e-6, float(drive))
    return np.tanh(x * d) / math.tanh(d) if d < 3.0 else np.tanh(x * d)


def asym_clip(x: np.ndarray, drive: float = 1.5, bias: float = 0.14) -> np.ndarray:
    """Asymmetric tape/tube saturation producing warm even harmonics (DC-trimmed, bounded <= 1)."""
    d = max(0.05, float(drive))
    b = max(-0.45, min(0.45, float(bias)))
    dc = math.tanh(b)
    y = np.tanh(d * x + b) - dc
    norm = 1.0 + abs(dc)
    return y / norm


def polyblep(t: np.ndarray, dt: np.ndarray | float) -> np.ndarray:
    """2nd-order PolyBLEP residual for band-limited saw/square oscillators.

    t: phase in [0, 1), dt: normalized frequency (freq / SR) in (0, 0.5).
    """
    out = np.zeros_like(t, dtype=np.float64)
    dt_safe = np.maximum(dt, 1e-7)
    m1 = t < dt_safe
    if np.any(m1):
        u = t[m1] / (dt_safe[m1] if isinstance(dt_safe, np.ndarray) else dt_safe)
        out[m1] = u + u - u * u - 1.0
    m2 = t > (1.0 - dt_safe)
    if np.any(m2):
        u = (t[m2] - 1.0) / (dt_safe[m2] if isinstance(dt_safe, np.ndarray) else dt_safe)
        out[m2] = u * u + u + u + 1.0
    return out


class Param:
    """Exponentially smoothed scalar parameter with per-block linear ramps."""

    def __init__(self, value: float = 0.0, tau: float = 0.08):
        self.v = float(value)
        self.target = float(value)
        self.tau = float(tau)

    def set(self, target: float, tau: float | None = None) -> None:
        self.target = float(target)
        if tau is not None:
            self.tau = float(tau)

    def jump(self, value: float) -> None:
        self.v = self.target = float(value)

    @property
    def settled(self) -> bool:
        return abs(self.v - self.target) < 1e-5

    def ramp(self, n: int = BLOCK) -> float | np.ndarray:
        old = self.v
        if self.v != self.target:
            a = 1.0 - math.exp(-n / SR / max(1e-4, self.tau))
            self.v += (self.target - self.v) * a
            if abs(self.v - self.target) < 1e-5:
                self.v = self.target
        if old == self.v:
            return old
        if n == BLOCK:
            return old + (self.v - old) * _BLOCK_RAMP
        return old + (self.v - old) * (np.arange(n, dtype=np.float64) / n)


# ---------------------------------------------------------------------------
# Fast exact vectorized IIR filters (zero per-sample Python loops)
# ---------------------------------------------------------------------------

def _onepole_block_exact(x: np.ndarray, a: float, s0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact vectorized 1-pole lowpass: y[n] = (1-a)*x[n] + a*y[n-1].

    x: shape (C, N) float64, a in [0, 1), s0: shape (C,) float64.
    Uses exact chunked Toeplitz projection (chunk=64) so it never overflows
    float64 for any pole a in [0, 1) and runs in pure BLAS/NumPy.
    """
    c, n = x.shape
    if a <= 1e-12:
        return x.copy(), x[:, -1].copy()
    b = 1.0 - a
    if n <= 64:
        idx = np.arange(n)
        # L[i, j] = b * a^(i-j) for i >= j else 0
        diff = idx[:, None] - idx[None, :]
        L = np.where(diff >= 0, b * (a ** np.maximum(diff, 0)), 0.0)
        pows = a ** (idx + 1)
        y = x @ L.T + s0[:, None] * pows[None, :]
        return y, y[:, -1].copy()

    # Chunk size 64: safe for all a in (0, 1), tiny (64x64) matrix
    chunk = 64
    pad = (-n) % chunk
    xp = np.pad(x, ((0, 0), (0, pad))) if pad else x
    k = xp.shape[1] // chunk
    xc = xp.reshape(c, k, chunk)

    idx = np.arange(chunk)
    diff = idx[:, None] - idx[None, :]
    L = np.where(diff >= 0, b * (a ** np.maximum(diff, 0)), 0.0)
    # Zero-state response for all k chunks in one matmul
    yc = np.matmul(xc, L.T)  # (C, k, chunk)

    # Propagate chunk boundary states via exact recurrence
    ac = a ** chunk
    ends = yc[:, :, -1]  # (C, k)
    if k == 1:
        s_in = s0[:, None]
    elif k <= 32:
        kidx = np.arange(k)
        kdiff = kidx[:, None] - kidx[None, :]
        Kmat = np.where(kdiff > 0, ac ** np.maximum(kdiff - 1, 0), 0.0)
        s_in = s0[:, None] * (ac ** kidx)[None, :] + ends @ Kmat.T
    else:
        s_in = np.empty((c, k), dtype=np.float64)
        s_in[:, 0] = s0
        for j in range(1, k):
            s_in[:, j] = ac * s_in[:, j - 1] + ends[:, j - 1]

    pows = a ** (idx + 1)  # (chunk,)
    yc += s_in[:, :, None] * pows[None, None, :]
    y = yc.reshape(c, k * chunk)[:, :n]
    return y, y[:, -1].copy()


class OnePoleLP:
    """Multi-channel exact vectorized 1-pole lowpass filter."""

    def __init__(self, fc: float = 4000.0, channels: int = 2):
        self.channels = channels
        self.fc = float(fc)
        self.state = np.zeros(channels, dtype=np.float64)

    def reset(self) -> None:
        self.state.fill(0.0)

    def process(self, x: np.ndarray, fc: float | None = None) -> np.ndarray:
        if fc is not None:
            self.fc = float(fc)
        fc_c = max(5.0, min(NYQ * 0.96, self.fc))
        a = math.exp(-TAU * fc_c / SR)
        mono = x.ndim == 1
        x2 = x[None, :] if mono else np.asarray(x, dtype=np.float64)
        y, self.state = _onepole_block_exact(x2, a, self.state)
        return y[0] if mono else y


class OnePoleHP:
    """Multi-channel exact vectorized 1-pole highpass / DC blocker."""

    def __init__(self, fc: float = 28.0, channels: int = 2):
        self._lp = OnePoleLP(fc=fc, channels=channels)

    def reset(self) -> None:
        self._lp.reset()

    def process(self, x: np.ndarray, fc: float | None = None) -> np.ndarray:
        return x - self._lp.process(x, fc=fc)


def _zdf_svf_chunk_exact(
    x: np.ndarray,
    fc: float,
    q: float,
    mode: str,
    ic1: np.ndarray,
    ic2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized Andy Simper / Zavalishin TPT ZDF State Variable Filter.

    Bit-exact (to ~1e-13) with sample-by-sample ZDF SVF recurrence via exact
    2x2 Cayley-Hamilton matrix powers + FFT linear convolution. Zero per-sample
    Python loops and zero boundary clicks between blocks.

    x: shape (C, N) float64
    ic1, ic2: shape (C,) float64
    mode: 'lp' | 'bp' | 'hp' | 'notch' | 'peak'
    """
    c, n = x.shape
    fc_c = max(18.0, min(SR * 0.45, float(fc)))
    q_c = max(0.35, min(24.0, float(q)))
    k = 1.0 / q_c
    g = math.tan(math.pi * fc_c / SR)

    denom = 1.0 + g * (g + k)
    a1 = 1.0 / denom
    a2 = g * a1
    a3 = g * a2

    # State transition s_{t+1} = M s_t + b x_t where s = [ic1, ic2]^T
    m00 = 2.0 * a1 - 1.0
    m01 = -2.0 * a2
    m10 = 2.0 * a2
    m11 = 1.0 - 2.0 * a3
    b0 = 2.0 * a2
    b1 = 2.0 * a3

    # Output y_t = c0*ic1_t + c1*ic2_t + d*x_t
    # Recall: v1 = a1*ic1 - a2*ic2 + a2*x
    #         v2 = a2*ic1 + (1-a3)*ic2 + a3*x
    #         hp = x - k*v1 - v2
    if mode == "lp":
        c0, c1, d = a2, 1.0 - a3, a3
    elif mode == "bp":
        c0, c1, d = a1, -a2, a2
    elif mode == "hp":
        c0 = -k * a1 - a2
        c1 = k * a2 - (1.0 - a3)
        d = 1.0 - k * a2 - a3
    elif mode == "notch":
        # hp + lp = x - k*v1
        c0, c1, d = -k * a1, k * a2, 1.0 - k * a2
    elif mode == "peak":
        # lp - hp = 2*v2 + k*v1 - x
        c0 = 2.0 * a2 + k * a1
        c1 = 2.0 * (1.0 - a3) - k * a2
        d = 2.0 * a3 + k * a2 - 1.0
    else:
        c0, c1, d = a2, 1.0 - a3, a3

    # Exact Cayley-Hamilton sequence p[t] for t = 0..n
    # M^t = p[t] * M - det * p[t-1] * I  (for t >= 1), M^0 = I
    tr = m00 + m11
    det = m00 * m11 - m01 * m10
    disc = tr * tr - 4.0 * det
    idx = np.arange(n + 1, dtype=np.float64)

    if disc < -1e-14:
        r = math.sqrt(max(det, 1e-18))
        cos_th = max(-1.0, min(1.0, (0.5 * tr) / r))
        th = math.acos(cos_th)
        sin_th = math.sin(th)
        if abs(sin_th) < 1e-12:
            p = idx * (r ** np.maximum(idx - 1.0, 0.0))
        else:
            # p[0] = 0, p[t] = r^(t-1) * sin(t*th) / sin(th)
            rn = r ** np.maximum(idx - 1.0, 0.0)
            p = rn * (np.sin(idx * th) / sin_th)
        p[0] = 0.0
    elif disc > 1e-14:
        sd = math.sqrt(disc)
        l1 = 0.5 * (tr + sd)
        l2 = 0.5 * (tr - sd)
        p = ((l1 ** idx) - (l2 ** idx)) / (l1 - l2)
        p[0] = 0.0
    else:
        lam = 0.5 * tr
        p = idx * (lam ** np.maximum(idx - 1.0, 0.0))
        p[0] = 0.0

    # Powers M^t for t = 0..n:
    # q[t] = -det * p[t-1] for t >= 1, q[0] = 1
    q_coef = np.empty(n + 1, dtype=np.float64)
    q_coef[0] = 1.0
    q_coef[1:] = -det * p[:-1]

    # Columns of M^t:
    # M^t_{00} = p[t]*m00 + q[t], M^t_{01} = p[t]*m01
    # M^t_{10} = p[t]*m10,        M^t_{11} = p[t]*m11 + q[t]
    p_n = p[:n]
    q_n = q_coef[:n]

    # 1. Zero-input response: y_zir[t] = (c^T M^t) s0 for t = 0..n-1
    ct_m0 = c0 * m00 + c1 * m10
    ct_m1 = c0 * m01 + c1 * m11
    w0 = p_n * ct_m0 + q_n * c0  # (n,)
    w1 = p_n * ct_m1 + q_n * c1  # (n,)
    y_zir = ic1[:, None] * w0[None, :] + ic2[:, None] * w1[None, :]

    # 2. Exact impulse response h[0..n-1]: h[0] = d, h[t] = c^T M^{t-1} b (t >= 1)
    mb0 = m00 * b0 + m01 * b1
    mb1 = m10 * b0 + m11 * b1
    ct_b = c0 * b0 + c1 * b1
    ct_mb = c0 * mb0 + c1 * mb1
    h = np.empty(n, dtype=np.float64)
    h[0] = d
    if n > 1:
        h[1:] = p[:n - 1] * ct_mb + q_coef[:n - 1] * ct_b

    # 3. Exact zero-state linear convolution h * x
    nfft = 1
    while nfft < 2 * n:
        nfft <<= 1
    H = np.fft.rfft(h, n=nfft)
    X = np.fft.rfft(x, n=nfft, axis=-1)
    y_zs = np.fft.irfft(X * H[None, :], n=nfft, axis=-1)[:, :n]
    y = y_zir + y_zs

    # 4. Exact next state s_n = M^n s_0 + sum_{j=0}^{n-1} M^{n-1-j} b x[j]
    pn = p[n]
    qn = q_coef[n]
    s1_zi = (pn * m00 + qn) * ic1 + (pn * m01) * ic2
    s2_zi = (pn * m10) * ic1 + (pn * m11 + qn) * ic2

    # u_k = M^k b for k = 0..n-1, reversed for dot product with x[0..n-1]
    u0 = p_n * mb0 + q_n * b0
    u1 = p_n * mb1 + q_n * b1
    s1_next = s1_zi + x @ u0[::-1]
    s2_next = s2_zi + x @ u1[::-1]

    return y, s1_next, s2_next


class ZDFSVF:
    """Fast vectorized Zero-Delay-Feedback State Variable Filter (LP/BP/HP/Notch/Peak).

    Supports fixed per-block or smoothly modulated sub-block cutoff & resonance
    with optional internal soft saturation for warm analog character.
    """

    def __init__(
        self,
        fc: float = 1200.0,
        q: float = 0.8,
        mode: str = "lp",
        channels: int = 2,
        drive: float = 0.0,
    ):
        self.fc = float(fc)
        self.q = float(q)
        self.mode = mode
        self.channels = channels
        self.drive = float(drive)
        self.ic1 = np.zeros(channels, dtype=np.float64)
        self.ic2 = np.zeros(channels, dtype=np.float64)

    def reset(self) -> None:
        self.ic1.fill(0.0)
        self.ic2.fill(0.0)

    def process(
        self,
        x: np.ndarray,
        fc: float | np.ndarray | None = None,
        q: float | None = None,
        mode: str | None = None,
        drive: float | None = None,
        sub_blocks: int = 1,
    ) -> np.ndarray:
        """Filter mono (N,) or stereo (C, N) array.

        If `fc` is a 1D array of length N (e.g. an envelope or LFO) or
        `sub_blocks > 1`, divides the block into `sub_blocks` exact segments
        (default 8 when `fc` is an array -> 2.67 ms smooth modulation!).
        """
        m = mode or self.mode
        qv = self.q if q is None else float(q)
        drv = self.drive if drive is None else float(drive)
        mono = x.ndim == 1
        x2 = x[None, :] if mono else np.asarray(x, dtype=np.float64)
        if drv > 0.0:
            x2 = np.tanh(x2 * (1.0 + drv)) / math.tanh(1.0 + drv)

        n = x2.shape[1]
        if isinstance(fc, np.ndarray):
            segs = max(sub_blocks, 8 if n >= 512 else 4)
            step = max(1, n // segs)
            out = np.empty_like(x2)
            pos = 0
            while pos < n:
                end = min(n, pos + step)
                fc_seg = float(fc[min(pos + (end - pos) // 2, len(fc) - 1)])
                seg_y, self.ic1, self.ic2 = _zdf_svf_chunk_exact(
                    x2[:, pos:end], fc_seg, qv, m, self.ic1, self.ic2
                )
                out[:, pos:end] = seg_y
                pos = end
            self.fc = float(fc[-1])
        else:
            fcv = self.fc if fc is None else float(fc)
            if sub_blocks > 1 and abs(fcv - self.fc) > 5.0:
                step = max(1, n // sub_blocks)
                out = np.empty_like(x2)
                f0 = self.fc
                pos = 0
                idx_s = 0
                while pos < n:
                    end = min(n, pos + step)
                    frac = (idx_s + 0.5) / sub_blocks
                    fc_seg = f0 * ((fcv / max(f0, 1.0)) ** frac)
                    seg_y, self.ic1, self.ic2 = _zdf_svf_chunk_exact(
                        x2[:, pos:end], fc_seg, qv, m, self.ic1, self.ic2
                    )
                    out[:, pos:end] = seg_y
                    pos = end
                    idx_s += 1
            else:
                out, self.ic1, self.ic2 = _zdf_svf_chunk_exact(
                    x2, fcv, qv, m, self.ic1, self.ic2
                )
            self.fc = fcv

        self.q = qv
        return out[0] if mono else out


# ---------------------------------------------------------------------------
# Bitcrusher / Sample-Rate Decimator (Akai S950 / Breakcore glitch)
# ---------------------------------------------------------------------------

def apply_bitcrush(
    x: np.ndarray,
    crush: float = 0.0,
    coarse: int = 1,
) -> np.ndarray:
    """Stateless bit-depth reduction and sample-rate decimation.

    crush: bit depth (0 or >=16 = bypassed; e.g. 12 for Akai S950, 4..8 for glitch)
    coarse: integer ZOH decimation factor (1 = bypassed; 2 = 24kHz, 4 = 12kHz)
    """
    y = x
    c = int(round(coarse))
    if c > 1:
        n = y.shape[-1]
        idx = (np.arange(n) // c) * c
        y = y[..., idx]
    if 0.5 <= crush < 15.5:
        levels = 2.0 ** max(1.0, float(crush) - 1.0)
        y = np.round(y * levels) / levels
    return y


class BitCrusher:
    """Stateful stereo bitcrusher & zero-order-hold sample-rate decimator."""

    def __init__(self, channels: int = 2):
        self.channels = channels
        self._hold = np.zeros(channels, dtype=np.float64)
        self._phase = 0.0

    def reset(self) -> None:
        self._hold.fill(0.0)
        self._phase = 0.0

    def process(self, x: np.ndarray, crush: float = 0.0, coarse: float = 1.0) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64)
        mono = y.ndim == 1
        if mono:
            y = y[None, :]
        n = y.shape[1]
        cf = max(1.0, float(coarse))
        if cf > 1.01:
            # Sample-accurate ZOH indices with carry across blocks
            pos = self._phase + np.arange(n, dtype=np.float64)
            step_idx = np.floor(pos / cf).astype(np.int64)
            sample_at = np.clip((step_idx * cf - self._phase).astype(np.int64), -1, n - 1)
            out = np.empty_like(y)
            carry = sample_at < 0
            if np.any(carry):
                out[:, carry] = self._hold[:, None]
            fresh = ~carry
            if np.any(fresh):
                out[:, fresh] = y[:, sample_at[fresh]]
            self._hold = out[:, -1].copy()
            self._phase = float((self._phase + n) % cf)
            y = out
        if 0.5 <= crush < 15.5:
            levels = 2.0 ** max(1.0, float(crush) - 1.0)
            y = np.round(y * levels) / levels
        return y[0] if mono else y


# ---------------------------------------------------------------------------
# Bass Mono Crossover (< 120 Hz mono tightening)
# ---------------------------------------------------------------------------

class BassMonoCrossover:
    """Splits stereo signal at crossover_hz (~120 Hz): mono below, stereo above."""

    def __init__(self, crossover_hz: float = 120.0):
        self.crossover_hz = float(crossover_hz)
        self._lp1 = ZDFSVF(fc=crossover_hz, q=0.7071, mode="lp", channels=2)
        self._lp2 = ZDFSVF(fc=crossover_hz, q=0.7071, mode="lp", channels=2)

    def reset(self) -> None:
        self._lp1.reset()
        self._lp2.reset()

    def process(self, x: np.ndarray) -> np.ndarray:
        # 2-stage lowpass for clean low-band isolation, complementary high band
        low = self._lp2.process(self._lp1.process(x, self.crossover_hz), self.crossover_hz)
        high = x - low
        low_mono = 0.5 * (low[0] + low[1])
        out = high.copy()
        out[0] += low_mono
        out[1] += low_mono
        return out


# ---------------------------------------------------------------------------
# Kick-Triggered Sidechain Ducking Envelope
# ---------------------------------------------------------------------------

class SidechainEnvelope:
    """Fast-attack, smooth exponential-release ducking gain curve (0..1)."""

    def __init__(self, attack_ms: float = 4.0, release_ms: float = 140.0):
        self.attack_ms = float(attack_ms)
        self.release_ms = float(release_ms)
        self._env = 0.0
        self._pending: list[Tuple[int, float]] = []

    def reset(self) -> None:
        self._env = 0.0
        self._pending.clear()

    def trigger(self, strength: float = 1.0, offset: int = 0) -> None:
        s = max(0.0, min(1.0, float(strength)))
        off = max(0, min(BLOCK - 1, int(offset)))
        self._pending.append((off, s))

    def render(self, depth: float = 0.55, n: int = BLOCK) -> np.ndarray:
        """Return per-sample multiplier in [1-depth, 1.0] for the current block."""
        d = max(0.0, min(0.95, float(depth)))
        rel_tau = max(0.015, self.release_ms * 0.001)
        atk_samp = max(1, int(self.attack_ms * 0.001 * SR))
        t = np.arange(n, dtype=np.float64)
        env = self._env * np.exp(-t / (rel_tau * SR))

        if self._pending:
            for off, strength in self._pending:
                if off >= n:
                    continue
                dt = t - off
                # Smooth short attack ramp + exponential decay
                trig = np.where(
                    dt < 0.0,
                    0.0,
                    np.where(
                        dt < atk_samp,
                        strength * (dt / atk_samp),
                        strength * np.exp(-(dt - atk_samp) / (rel_tau * SR)),
                    ),
                )
                env = np.maximum(env, trig)
            self._pending.clear()

        self._env = float(env[-1]) * math.exp(-1.0 / (rel_tau * SR))
        return 1.0 - d * np.clip(env, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Stereo Dub Tape Delay (Bandpassed feedback + Wow/Flutter + Tape Saturation)
# ---------------------------------------------------------------------------

class DubTapeDelay:
    """Stereo dub/jungle tape echo with wow/flutter LFO and bandpassed saturation."""

    def __init__(self, max_seconds: float = 2.0):
        self.size = int(max_seconds * SR) + BLOCK * 2
        self.buf = np.zeros((2, self.size), dtype=np.float64)
        self.pos = 0
        self.lfo_phase = 0.0
        self.flutter_phase = 1.3
        self._bp = ZDFSVF(fc=1250.0, q=0.75, mode="bp", channels=2)
        self._lp = OnePoleLP(fc=3400.0, channels=2)
        self._hp = OnePoleHP(fc=220.0, channels=2)
        self._delay_s = Param(0.26, tau=0.06)

    def reset(self) -> None:
        self.buf.fill(0.0)
        self.pos = 0
        self._bp.reset()
        self._lp.reset()
        self._hp.reset()

    def process(
        self,
        x: np.ndarray,
        delay_sec: float = 0.26,
        feedback: float = 0.48,
        ping_pong: float = 0.65,
        wow: float = 0.0018,
        drive: float = 1.35,
    ) -> np.ndarray:
        """Process stereo send (2, BLOCK) and return wet stereo echo (2, BLOCK)."""
        n = x.shape[1]
        min_d = (BLOCK + 64) / SR
        max_d = (self.size - BLOCK - 64) / SR
        self._delay_s.set(max(min_d, min(max_d, float(delay_sec))))
        d_sec = self._delay_s.ramp(n)

        # Dual-LFO tape wow (0.42 Hz) & flutter (5.7 Hz)
        t_idx = np.arange(n, dtype=np.float64)
        wow_mod = np.sin(self.lfo_phase + TAU * 0.42 * t_idx / SR) * wow
        flut_mod = np.sin(self.flutter_phase + TAU * 5.7 * t_idx / SR) * (wow * 0.22)
        self.lfo_phase = (self.lfo_phase + TAU * 0.42 * n / SR) % TAU
        self.flutter_phase = (self.flutter_phase + TAU * 5.7 * n / SR) % TAU

        # Slight L/R offset for wide stereo dub spread (0.97x / 1.03x)
        d_l = np.clip((d_sec * 0.97 + wow_mod + flut_mod) * SR, BLOCK + 4.0, self.size - 4.0)
        d_r = np.clip((d_sec * 1.03 - wow_mod + flut_mod) * SR, BLOCK + 4.0, self.size - 4.0)

        w_idx = (self.pos + np.arange(n)) % self.size
        wet = np.empty((2, n), dtype=np.float64)
        for ch, d_ch in ((0, d_l), (1, d_r)):
            r_pos = (self.pos + t_idx - d_ch) % self.size
            i0 = np.floor(r_pos).astype(np.int64)
            frac = r_pos - i0
            i1 = (i0 + 1) % self.size
            wet[ch] = self.buf[ch, i0] * (1.0 - frac) + self.buf[ch, i1] * frac

        # Bandpass + warm tape saturation in feedback loop
        fb = max(0.0, min(0.90, float(feedback)))
        pp = max(0.0, min(1.0, float(ping_pong)))
        filt = self._hp.process(self._lp.process(wet, 3600.0), 210.0)
        sat = asym_clip(filt, drive=drive, bias=0.10)

        fb_l = (1.0 - pp) * sat[0] + pp * sat[1]
        fb_r = (1.0 - pp) * sat[1] + pp * sat[0]

        write_l = np.clip(x[0] + fb * fb_l, -2.0, 2.0)
        write_r = np.clip(x[1] + fb * fb_r, -2.0, 2.0)
        self.buf[0, w_idx] = write_l
        self.buf[1, w_idx] = write_r
        self.pos = (self.pos + n) % self.size
        return wet


# ---------------------------------------------------------------------------
# 8-Channel Modulated Hadamard FDN Reverb (100% vectorized per block)
# ---------------------------------------------------------------------------

def _hadamard_matrix(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


_H8 = _hadamard_matrix(8)
# Mutually prime delay lengths > BLOCK (1024): 27 ms .. 86 ms
_FDN_DELAYS = np.array([1307, 1613, 1997, 2381, 2791, 3187, 3613, 4057], dtype=np.int64)
_FDN_LFO_RATES = np.array([0.31, 0.43, 0.57, 0.71, 0.37, 0.53, 0.67, 0.83], dtype=np.float64)
_FDN_OUT_L = np.array([1, -1, 1, -1, 1, 1, -1, -1], dtype=np.float64) / math.sqrt(8.0)
_FDN_OUT_R = np.array([1, 1, -1, -1, -1, 1, -1, 1], dtype=np.float64) / math.sqrt(8.0)
_FDN_IN_L = np.array([0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
_FDN_IN_R = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)


class HadamardFDNReverb:
    """Lush 8-channel modulated Hadamard FDN stereo reverb.

    Because every delay line exceeds BLOCK (1024), all 8 channels advance in
    parallel via vectorized ring-buffer reads and an 8x8 Hadamard mix.
    """

    def __init__(self, rt60: float = 2.4, damping_hz: float = 4800.0):
        self.rt60 = float(rt60)
        self.damping_hz = float(damping_hz)
        self.max_len = int(_FDN_DELAYS.max()) + BLOCK + 64
        self.buf = np.zeros((8, self.max_len), dtype=np.float64)
        self.pos = 0
        self.lfo_phase = np.linspace(0.0, TAU, 8, endpoint=False)
        self._damp = OnePoleLP(fc=damping_hz, channels=8)
        self._dc = OnePoleHP(fc=60.0, channels=2)
        self._row_idx = np.arange(8)[:, None]

    def reset(self) -> None:
        self.buf.fill(0.0)
        self.pos = 0
        self._damp.reset()
        self._dc.reset()

    def process(
        self,
        x: np.ndarray,
        rt60: float | None = None,
        damping_hz: float | None = None,
    ) -> np.ndarray:
        """Process stereo (2, BLOCK) send -> stereo (2, BLOCK) wet reverb."""
        n = x.shape[1]
        if rt60 is not None:
            self.rt60 = max(0.25, min(10.0, float(rt60)))
        if damping_hz is not None:
            self.damping_hz = max(800.0, min(14000.0, float(damping_hz)))

        t_idx = np.arange(n, dtype=np.float64)
        # Gentle sinusoidal delay modulation (±7 samples) eliminates metallic ringing
        mod = 7.0 * np.sin(
            self.lfo_phase[:, None] + (TAU * _FDN_LFO_RATES / SR)[:, None] * t_idx[None, :]
        )
        self.lfo_phase = (self.lfo_phase + TAU * _FDN_LFO_RATES * n / SR) % TAU

        r_pos = (self.pos + t_idx[None, :] - _FDN_DELAYS[:, None] - mod) % self.max_len
        i0 = np.floor(r_pos).astype(np.int64)
        frac = r_pos - i0
        i1 = (i0 + 1) % self.max_len
        delayed = self.buf[self._row_idx, i0] * (1.0 - frac) + self.buf[self._row_idx, i1] * frac

        # Per-line RT60 decay gains & HF damping
        gains = 10.0 ** (-3.0 * _FDN_DELAYS / (self.rt60 * SR))
        damped = self._damp.process(delayed, fc=self.damping_hz) * gains[:, None]

        # Orthogonal 8x8 Hadamard diffusion
        fb = _H8 @ damped

        # Inject stereo input across diffused channels
        inp = _FDN_IN_L[:, None] * x[0:1, :] + _FDN_IN_R[:, None] * x[1:2, :]
        w_idx = (self.pos + np.arange(n)) % self.max_len
        self.buf[:, w_idx] = np.clip(fb + inp, -3.0, 3.0)
        self.pos = (self.pos + n) % self.max_len

        out = np.vstack([_FDN_OUT_L @ delayed, _FDN_OUT_R @ delayed])
        return self._dc.process(out, fc=55.0)


# ---------------------------------------------------------------------------
# Master Bus Limiter & Soft Clipper
# ---------------------------------------------------------------------------

class MasterLimiter:
    """Clean DC-blocked master bus compressor/soft-limiter with smooth headroom."""

    def __init__(self, ceiling: float = 0.94):
        self.ceiling = float(ceiling)
        self._dc = OnePoleHP(fc=24.0, channels=2)
        self._gain = 1.0

    def reset(self) -> None:
        self._dc.reset()
        self._gain = 1.0

    def process(self, x: np.ndarray, drive: float = 1.15) -> np.ndarray:
        y = self._dc.process(x, fc=24.0) * float(drive)
        # Smooth block-level RMS/peak envelope guard so dynamics stay punchy
        peak = float(np.max(np.abs(y)))
        target_g = min(1.0, 0.92 / max(peak, 1e-6)) if peak > 0.92 else 1.0
        # Fast attack, smooth release
        alpha = 0.45 if target_g < self._gain else 0.08
        prev_g = self._gain
        self._gain += (target_g - self._gain) * alpha
        n = y.shape[1]
        g_ramp = prev_g + (self._gain - prev_g) * (_BLOCK_RAMP if n == BLOCK else np.arange(n) / n)
        y = y * g_ramp[None, :]
        # Final transparent soft clip ceiling
        return self.ceiling * np.tanh(y / self.ceiling)


# ---------------------------------------------------------------------------
# Telemetry Analysis: 16-Band Log FFT, Waveform Decimator, Envelope Followers
# ---------------------------------------------------------------------------

class SpectrumAnalyzer:
    """16-band log-spaced (30 Hz..16 kHz) FFT spectrum with smooth decay & peak hold."""

    def __init__(self, n_bands: int = 16, nfft: int = 2048):
        self.n_bands = n_bands
        self.nfft = nfft
        self._ring = np.zeros(nfft, dtype=np.float64)
        self._win = np.hanning(nfft)
        self._win_norm = float(np.sum(self._win)) * 0.5
        freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
        edges = np.geomspace(30.0, 16000.0, n_bands + 1)
        self._bins: list[Tuple[int, int]] = []
        for i in range(n_bands):
            lo = int(np.searchsorted(freqs, edges[i]))
            hi = int(np.searchsorted(freqs, edges[i + 1]))
            if hi <= lo:
                hi = min(len(freqs), lo + 1)
            self._bins.append((lo, hi))
        self.bands = np.zeros(n_bands, dtype=np.float32)
        self.peaks = np.zeros(n_bands, dtype=np.float32)
        self._prev_mag = np.zeros(n_bands, dtype=np.float32)
        self.flux = 0.0

    def reset(self) -> None:
        self._ring.fill(0.0)
        self.bands.fill(0.0)
        self.peaks.fill(0.0)
        self._prev_mag.fill(0.0)
        self.flux = 0.0

    def analyze(self, stereo: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        mono = 0.5 * (stereo[0] + stereo[1])
        n = min(len(mono), self.nfft)
        self._ring = np.roll(self._ring, -n)
        self._ring[-n:] = mono[-n:]

        spec = np.abs(np.fft.rfft(self._ring * self._win)) / max(self._win_norm, 1e-6)
        raw = np.empty(self.n_bands, dtype=np.float32)
        for i, (lo, hi) in enumerate(self._bins):
            seg = spec[lo:hi]
            # Perceptual tilt: slight HF lift so upper bands animate vividly
            val = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
            tilt = 1.0 + 0.18 * i
            db = 20.0 * math.log10(val * tilt + 1e-6)
            # Map [-54 dB .. -4 dB] -> [0 .. 1]
            raw[i] = float(max(0.0, min(1.0, (db + 54.0) / 50.0)))

        # Fast attack, smooth decay
        atk = 0.65
        dec = 0.22
        alpha = np.where(raw > self.bands, atk, dec).astype(np.float32)
        self.bands = self.bands + (raw - self.bands) * alpha

        # Peak hold with gentle falloff
        self.peaks = np.maximum(self.bands, np.maximum(0.0, self.peaks - 0.018)).astype(np.float32)

        # Positive spectral flux (onset/transient activity)
        diff = np.maximum(0.0, raw - self._prev_mag)
        raw_flux = float(np.mean(diff)) * 3.2
        self.flux = float(self.flux * 0.65 + min(1.0, raw_flux) * 0.35)
        self._prev_mag = raw
        return self.bands.copy(), self.peaks.copy(), self.flux


def decimate_waveform(stereo: np.ndarray, points: int = 64) -> np.ndarray:
    """Decimate stereo block to 64-sample mono float32 waveform in [-1, 1]."""
    mono = 0.5 * (stereo[0] + stereo[1])
    n = len(mono)
    if n < points:
        out = np.zeros(points, dtype=np.float32)
        out[:n] = np.clip(mono, -1.0, 1.0)
        return out
    # Peak-preserving signed bin decimation so transients stay sharp on scope
    stride = n // points
    trimmed = mono[: stride * points].reshape(points, stride)
    idx = np.argmax(np.abs(trimmed), axis=1)
    picked = trimmed[np.arange(points), idx]
    return np.clip(picked, -1.0, 1.0).astype(np.float32)


class EnvelopeFollower:
    """Fast-attack / smooth-release stem envelope follower returning [0..1]."""

    def __init__(self, attack: float = 0.72, release: float = 0.24, gain: float = 2.4):
        self.attack = float(attack)
        self.release = float(release)
        self.gain = float(gain)
        self.value = 0.0

    def reset(self) -> None:
        self.value = 0.0

    def update(self, sig: np.ndarray) -> float:
        if sig.size == 0:
            self.value *= (1.0 - self.release)
            return self.value
        rms = math.sqrt(float(np.mean(sig * sig)) + 1e-12)
        peak = float(np.max(np.abs(sig)))
        level = min(1.0, (0.65 * rms + 0.35 * peak) * self.gain)
        alpha = self.attack if level > self.value else self.release
        self.value += (level - self.value) * alpha
        if self.value < 1e-4:
            self.value = 0.0
        return self.value
