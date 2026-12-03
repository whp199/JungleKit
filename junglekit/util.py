# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small shared helpers: colours, easing, smooth randomness, noise fields, text wrap."""

import colorsys
import math

import numpy as np


def hexrgb(s):
    s = s.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def rgb(c):
    """Accept '#rrggbb', (r, g, b) floats, or (r, g, b) 0-255 ints."""
    if isinstance(c, str):
        return hexrgb(c)
    c = tuple(c)
    if any(v > 1.0 for v in c):
        return tuple(v / 255.0 for v in c)
    return c


def hsv(h, s, v):
    return colorsys.hsv_to_rgb(h % 1.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v)))


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def lerp(a, b, t):
    return a + (b - a) * t


def scale(c, k):
    return tuple(min(1.0, max(0.0, v * k)) for v in c)


def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def smoothstep(e0, e1, x):
    span = e1 - e0
    if isinstance(span, (int, float)) and abs(span) < 1e-12:
        return np.where(np.asarray(x) >= e1, 1.0, 0.0) if isinstance(x, np.ndarray) else (1.0 if x >= e1 else 0.0)
    t = np.clip((x - e0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_in_out(t):
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def cosine_palette(t, a, b, c, d):
    """Inigo Quilez cosine palette; t is a scalar or array, returns (..., 3) float32."""
    t = np.asarray(t, np.float32)[..., None]
    out = np.asarray(a, np.float32) + np.asarray(b, np.float32) * np.cos(
        6.2831853 * (np.asarray(c, np.float32) * t + np.asarray(d, np.float32)))
    return np.clip(out, 0.0, 1.0)


def hash01(*vals):
    """Deterministic pseudo-random float in [0, 1) from integers."""
    h = 2166136261
    for v in vals:
        h ^= (int(v) * 0x9E3779B1) & 0xFFFFFFFF
        h = (h * 16777619) & 0xFFFFFFFF
        h ^= h >> 15
        h = (h * 0x2C1B3C6D) & 0xFFFFFFFF
        h ^= h >> 12
    return (h & 0xFFFFFF) / float(0x1000000)


class Drift:
    """Smooth 1D random signal in [-1, 1] (Catmull-Rom cubic-interpolated random knots)."""

    def __init__(self, period=8.0, seed=None):
        self.period = max(1e-4, float(period))
        self.rng = np.random.default_rng(seed)
        self.knots = list(self.rng.uniform(-1.0, 1.0, 4))
        self.pos = 0.0

    def step(self, dt):
        self.pos += dt / self.period
        while self.pos >= 1.0:
            self.pos -= 1.0
            self.knots.pop(0)
            self.knots.append(float(self.rng.uniform(-1.0, 1.0)))
        return self.value()

    def value(self):
        p0, p1, p2, p3 = self.knots
        t = self.pos
        return 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
                      + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t)


def periodic_noise(h, w, beta=2.0, seed=None, aspect=1.0):
    """Seamless (tileable) fractal noise via FFT spectral shaping, scaled 0..1."""
    h, w = max(2, int(h)), max(2, int(w))
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None] * aspect
    fx = np.fft.rfftfreq(w)[None, :]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    spec = (rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)) / (f ** (beta / 2.0))
    spec[0, 0] = 0.0
    n = np.fft.irfft2(spec, s=(h, w))
    n -= n.min()
    n /= max(1e-9, float(n.max()))
    return n.astype(np.float32)


def box_blur(img, passes=1):
    """Fast separable 3x3 box blur for bloom/glow on (H, W, ...) float32 arrays."""
    out = np.asarray(img, np.float32)
    if out.shape[0] < 3 or out.shape[1] < 3:
        return out.copy()
    for _ in range(max(1, int(passes))):
        p = np.pad(out, ((1, 1), (0, 0)) + ((0, 0),) * (out.ndim - 2), mode="edge")
        out = (p[:-2] + p[1:-1] + p[2:]) * (1.0 / 3.0)
        p = np.pad(out, ((0, 0), (1, 1)) + ((0, 0),) * (out.ndim - 2), mode="edge")
        out = (p[:, :-2] + p[:, 1:-1] + p[:, 2:]) * (1.0 / 3.0)
    return out


def bloom(img, threshold=0.65, strength=0.35, passes=2):
    """Additive bright-pass bloom for neon glow in pixel scenes."""
    hi = np.maximum(img - threshold, 0.0)
    if not np.any(hi):
        return img
    return np.clip(img + box_blur(hi, passes=passes) * strength, 0.0, 1.0)


def fmt_duration(seconds):
    seconds = max(0, int(seconds + 0.5))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def wrap_text(text, width):
    """Word-wrap preserving explicit newlines."""
    width = max(1, int(width))
    out = []
    for para in str(text).split("\n"):
        words = para.split(" ")
        line = ""
        for wd in words:
            if not line:
                line = wd
            elif len(line) + 1 + len(wd) <= width:
                line += " " + wd
            else:
                out.append(line)
                line = wd
            while len(line) > width:
                out.append(line[:width])
                line = line[width:]
        out.append(line)
    return out


def lerp_angle(a, b, t):
    d = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + d * t
