# SPDX-License-Identifier: AGPL-3.0-or-later
"""Studio tricks that work on a finished sound: tape-stop, rhythmic gate, sampler time-stretch.

Each builder takes the recipe of another sound (``src`` = "module:function", ``args`` = its keyword
arguments), builds it and treats the result, so the composer can ask the bank for "this break,
tape-stopped" like any other sound. Typical numbers: a one-bar tape-stop holds for about half a
second and then falls 10-12 semitones in just under a second while a low-pass closes from 5 kHz
to 1.5 kHz; gated pads chop on sixteenths; the Akai time-stretch repeats fixed grains of
11-45 ms, which gives its metallic buzz at 22-88 Hz.
"""
from __future__ import annotations

import numpy as np

from .core import SR, as_stereo, read_cubic
from .filt import svf_tv

VERSION = 2


def _source(src: str, args: dict, part: str = "audio", persist: bool = False) -> np.ndarray:
    from .bank import fetch, spec
    v = fetch(spec(str(src), _persist=bool(persist), **dict(args or {})))
    if isinstance(v, dict):
        v = v.get(part)
    if v is None:
        return np.zeros((2, 64))
    return np.asarray(v, dtype=np.float64)


def tapestop(src: str = "", args: dict | None = None, hold: float = 0.55, fall: float = 0.95,
             semis: float = -11.0, lp_end: float = 1500.0, offset: float = 0.0, part: str = "audio",
             persist: bool = False) -> np.ndarray:
    """The sound from ``offset`` s on, played normally for ``hold`` s, then slowed to a stop over
    ``fall`` s (pitch reaches ``semis`` semitones, accelerating) under a closing low-pass."""
    x = as_stereo(_source(src, args, part, persist))
    i0 = int(max(0.0, offset) * SR)
    x = x[:, i0:]
    nh = int(max(0.0, hold) * SR)
    nf = max(64, int(max(0.05, fall) * SR))
    u = np.arange(nf) / nf
    speed = np.concatenate([np.ones(nh), 2.0 ** (float(semis) * u ** 1.6 / 12.0)])
    pos = np.concatenate([[0.0], np.cumsum(speed[:-1])])
    keep = pos < x.shape[1] - 2
    pos = pos[keep]
    if pos.size < 64:
        return np.zeros((2, 64))
    y = read_cubic(x, pos)
    n = y.shape[1]
    fc = np.full(n, 16000.0)
    m = max(0, n - nh)
    if m > 0:
        fc[nh:] = np.geomspace(5000.0, max(200.0, float(lp_end)), m)
        k = min(m, int(0.03 * SR))
        fc[nh:nh + k] = np.geomspace(16000.0, fc[nh + k - 1], k)
    y = svf_tv(y, fc, 0.7, "lp")
    fo = min(n, int(0.05 * SR))
    y[:, -fo:] *= np.linspace(1.0, 0.0, fo) ** 2
    return y


def gate(src: str = "", args: dict | None = None, bpm: float = 164.0, pattern: list | tuple = (1, 0, 1, 1),
         div: int = 4, depth: float = 1.0, attack: float = 0.004, release: float = 0.025,
         part: str = "audio", persist: bool = False) -> np.ndarray:
    """Rhythmic gate ("trance gate"): ``pattern`` is a list of step levels 0..1, ``div`` steps per
    beat, repeated over the whole sound; ``depth`` 1 closes completely."""
    x = as_stereo(_source(src, args, part, persist))
    n = x.shape[1]
    pat = [float(np.clip(p, 0.0, 1.0)) for p in (pattern or (1,))] or [1.0]
    step = 60.0 / max(40.0, float(bpm)) / max(1, int(div)) * SR
    idx = (np.arange(n) / step).astype(np.int64) % len(pat)
    g = np.asarray(pat)[idx]
    g = 1.0 - float(np.clip(depth, 0.0, 1.0)) * (1.0 - g)
    # one-pole attack / release smoothing at control rate (every 16 samples)
    hop = 16
    gc = g[::hop]
    ka = 1.0 - np.exp(-hop / (max(1e-4, attack) * SR))
    kr = 1.0 - np.exp(-hop / (max(1e-4, release) * SR))
    out = np.empty_like(gc)
    s = gc[0]
    for i, v in enumerate(gc):
        s += (v - s) * (ka if v > s else kr)
        out[i] = s
    env = np.interp(np.arange(n), np.arange(len(out)) * hop, out)
    return x * env


def stretch(src: str = "", args: dict | None = None, factor: float = 2.0, cycle: float = 0.0227,
            offset: float = 0.0, dur: float = 0.0, part: str = "audio", persist: bool = False) -> np.ndarray:
    """Akai-style cyclic time-stretch of ``dur`` s of the sound from ``offset`` s (0 = to the end)."""
    from .fx import timestretch_cyclic
    x = as_stereo(_source(src, args, part, persist))
    i0 = int(max(0.0, offset) * SR)
    i1 = x.shape[1] if dur <= 0.0 else min(x.shape[1], i0 + int(dur * SR))
    x = x[:, i0:i1]
    if x.shape[1] < 256:
        return np.zeros((2, 64))
    y = timestretch_cyclic(x, float(np.clip(factor, 0.25, 8.0)), cycle=float(np.clip(cycle, 0.005, 0.06)))
    fi, fo = min(y.shape[1], 48), min(y.shape[1], int(0.004 * SR))
    y[:, :fi] *= np.linspace(0.0, 1.0, fi)                 # 1 ms, as for any slice: the hit keeps its attack
    y[:, -fo:] *= np.linspace(1.0, 0.0, fo)
    return y
