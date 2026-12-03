# SPDX-License-Identifier: AGPL-3.0-or-later
"""Procedural 'Virtual Break' Buffer Synthesizer and sample-accurate BreakSlicer.

Pre-renders cohesive 1-bar stereo acoustic/vintage drum breaks into RAM buffers
(<15 ms each, zero external WAV files) with baked room reflections, bus
compression pump, asymmetric tape saturation, and optional Akai S950 12-bit/26kHz
crunch. Tidal's slice/splice/chop/striate/hurry/rev/stut then scrub, repitch,
and reverse these buffers with Hermite or ZOH resampling and anti-click ramps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .dsp import (
    BLOCK,
    SR,
    TAU,
    ZDFSVF,
    apply_bitcrush,
    asym_clip,
    pan_gains,
)


def _fft_filter(x: np.ndarray, fc: float, q: float = 0.8, mode: str = "lp", circular: bool = False) -> np.ndarray:
    """Fast frequency-domain 2nd-order SVF transfer function for offline buffer synthesis."""
    n = x.shape[-1]
    # Always use power-of-2 FFT length to avoid slow Bluestein FFT on prime lengths
    if circular:
        pad = min(n, 2048)
        xp = np.concatenate([x[..., -pad:], x, x[..., :pad]], axis=-1)
        m = xp.shape[-1]
        nfft = 1 << (m - 1).bit_length()
        f = np.fft.rfftfreq(nfft, 1.0 / SR)
    else:
        xp = x
        pad = 0
        nfft = 1 << (n - 1).bit_length()
        if nfft < n + 512:
            nfft <<= 1
        f = np.fft.rfftfreq(nfft, 1.0 / SR)
    w = np.maximum(f, 1e-6) / max(fc, 1.0)
    jw = 1j * w
    denom = 1.0 + jw / max(q, 0.25) - w * w
    if mode == "lp":
        H = 1.0 / denom
    elif mode == "bp":
        H = (jw / max(q, 0.25)) / denom
    elif mode == "hp":
        H = (-w * w) / denom
    else:
        H = 1.0 / denom
    H[0] = 1.0 if mode == "lp" else 0.0
    X = np.fft.rfft(xp, n=nfft, axis=-1)
    y = np.fft.irfft(X * H, n=nfft, axis=-1)
    return y[..., pad : pad + n]


# ---------------------------------------------------------------------------
# Acoustic & Vintage Drum Element Synthesizers (offline buffer builders)
# ---------------------------------------------------------------------------

def _place(buf: np.ndarray, hit: np.ndarray, pos: int, gain: float = 1.0, pan: float = 0.0) -> None:
    """Mix a mono (L,) or stereo (2, L) hit into stereo ring buffer (2, N) with wrap."""
    n = buf.shape[1]
    if hit.ndim == 1:
        gl, gr = pan_gains(pan)
        sig_l = hit * (gain * gl)
        sig_r = hit * (gain * gr)
        m = len(hit)
    else:
        sig_l = hit[0] * gain
        sig_r = hit[1] * gain
        m = hit.shape[1]
    m = min(m, n)
    idx = (pos + np.arange(m)) % n
    buf[0, idx] += sig_l[:m]
    buf[1, idx] += sig_r[:m]


def _make_acoustic_kick(
    rng: np.random.Generator,
    f_start: float = 165.0,
    f_end: float = 52.0,
    decay: float = 0.145,
    wood_hz: float = 112.0,
    click: float = 0.55,
    drive: float = 1.35,
) -> np.ndarray:
    """Multi-layer acoustic funk/jungle kick (pitch drop + wood + beater click)."""
    L = int(max(0.22, decay * 2.2) * SR)
    t = np.arange(L, dtype=np.float64) / SR
    # Exponential frequency drop integrated analytically for exact phase
    tau_f = 0.024
    f_inst = f_end + (f_start - f_end) * np.exp(-t / tau_f)
    phase = TAU * np.cumsum(f_inst) / SR
    body = np.sin(phase) * np.exp(-t / decay) * (1.0 - np.exp(-t / 0.0012))

    # Woody shell thump resonance
    wood = np.sin(TAU * wood_hz * t + 0.3) * np.exp(-t / 0.038) * 0.32

    # Beater transient click (2.5-3.8 kHz bandpassed noise burst)
    n_burst = rng.standard_normal(L) * np.exp(-t / 0.0032)
    beater = _fft_filter(n_burst, 2900.0, 1.4, "bp") * click * 2.2

    sig = body + wood + beater
    sig = asym_clip(sig, drive=drive, bias=0.12)
    return sig * 0.92


def _make_acoustic_snare(
    rng: np.random.Generator,
    shell_hz: float = 196.0,
    wire_decay: float = 0.135,
    shell_decay: float = 0.075,
    crack: float = 0.72,
    wire_mix: float = 0.68,
    ghost: bool = False,
) -> np.ndarray:
    """Stereo modal-shell acoustic snare + delayed decorrelated snare wires."""
    L = int(max(0.22, wire_decay * 2.8) * SR)
    t = np.arange(L, dtype=np.float64) / SR
    if ghost:
        wire_decay *= 0.62
        shell_decay *= 0.68
        crack *= 0.45

    # 3 modal drumhead resonances with crisp initial pitch drop
    f_env = shell_hz * (1.0 + 0.24 * np.exp(-t / 0.008))
    p1 = TAU * np.cumsum(f_env) / SR
    p2 = TAU * np.cumsum(f_env * 1.67) / SR
    p3 = TAU * np.cumsum(f_env * 2.54) / SR
    shell = (
        np.sin(p1) * np.exp(-t / shell_decay)
        + 0.42 * np.sin(p2 + 0.4) * np.exp(-t / (shell_decay * 0.72))
        + 0.22 * np.sin(p3 + 1.1) * np.exp(-t / (shell_decay * 0.48))
    ) * (1.0 - np.exp(-t / 0.0007))

    # Stereo decorrelated snare wire rattle (delayed 1.5 ms behind stick hit)
    delay_s = int(0.0015 * SR)
    noise = rng.standard_normal((2, L))
    # Dual-band wire resonance: 1.9 kHz body + 5.6 kHz crisp top sizzle
    bp_mid = _fft_filter(noise, 1950.0, 1.1, "bp")
    bp_hi = _fft_filter(noise, 5600.0, 0.95, "bp")
    wire_env = np.exp(-np.maximum(0.0, t - 0.0015) / wire_decay) * (t >= 0.001)
    wires = (bp_mid * 1.35 + bp_hi * 1.15) * wire_env[None, :]
    if delay_s > 0:
        wires = np.roll(wires, delay_s, axis=1)
        wires[:, :delay_s] = 0.0

    # Rim / stick snap transient
    snap_n = rng.standard_normal(L) * np.exp(-t / 0.0022)
    snap = _fft_filter(snap_n, 3900.0, 1.6, "bp") * crack * 2.6

    out = np.empty((2, L), dtype=np.float64)
    out[0] = shell * 0.72 + wires[0] * wire_mix + snap * 0.92
    out[1] = shell * 0.70 + wires[1] * wire_mix + snap * 0.88
    return asym_clip(out, drive=1.45 if not ghost else 1.1, bias=0.10) * 0.85


def _make_metallic_cymbal(
    rng: np.random.Generator,
    base_hz: float = 345.0,
    decay: float = 0.09,
    bell_hz: float = 3200.0,
    bell_mix: float = 0.25,
    hp_hz: float = 5200.0,
) -> np.ndarray:
    """6-oscillator inharmonic metallic ride/hi-hat + shimmering stereo air."""
    L = int(max(0.09, decay * 3.8) * SR)
    t = np.arange(L, dtype=np.float64) / SR
    ratios = (1.0, 1.342, 1.618, 2.093, 2.548, 3.197)
    metal = np.zeros(L, dtype=np.float64)
    for r in ratios:
        ph = TAU * (base_hz * r) * t + rng.uniform(0.0, TAU)
        metal += np.tanh(2.4 * np.sin(ph))
    metal /= len(ratios)

    # Filter metallic cluster + blend with stereo HF shimmer noise
    metal_hp = _fft_filter(metal, hp_hz, 0.85, "hp")
    air = rng.standard_normal((2, L))
    air_hp = _fft_filter(air, hp_hz * 1.25, 0.75, "hp")

    # Optional ride ping bell
    bell = np.sin(TAU * bell_hz * t) * np.exp(-t / (decay * 0.45)) * bell_mix
    bell += 0.45 * np.sin(TAU * (bell_hz * 1.49) * t) * np.exp(-t / (decay * 0.30)) * bell_mix

    atk = 1.0 - np.exp(-t / 0.0008)
    env = np.exp(-t / decay) * atk
    out = np.empty((2, L), dtype=np.float64)
    out[0] = (metal_hp * 0.72 + air_hp[0] * 0.55 + bell) * env
    out[1] = (metal_hp * 0.68 + air_hp[1] * 0.58 + bell * 0.94) * env
    return out * 0.65


def _make_bongo(rng: np.random.Generator, pitch_hz: float = 310.0, decay: float = 0.095) -> np.ndarray:
    """Tuned wooden conga/bongo membrane hit (Apache break signature)."""
    L = int(max(0.14, decay * 3.2) * SR)
    t = np.arange(L, dtype=np.float64) / SR
    f = pitch_hz * (1.0 + 0.32 * np.exp(-t / 0.011))
    ph = TAU * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / decay)
    over = 0.28 * np.sin(ph * 1.58 + 0.5) * np.exp(-t / (decay * 0.45))
    slap_n = rng.standard_normal(L) * np.exp(-t / 0.003)
    slap = _fft_filter(slap_n, 2200.0, 1.5, "bp") * 0.6
    return asym_clip((body + over + slap) * (1.0 - np.exp(-t / 0.001)), drive=1.2) * 0.75


def _make_tambourine(rng: np.random.Generator, decay: float = 0.065) -> np.ndarray:
    """Crisp jingling tambourine double-hit (Think break signature)."""
    L = int(max(0.12, decay * 3.5) * SR)
    t = np.arange(L, dtype=np.float64) / SR
    noise = rng.standard_normal((2, L))
    bp1 = _fft_filter(noise, 7800.0, 2.2, "bp")
    bp2 = _fft_filter(noise, 11200.0, 2.0, "bp")
    env = np.exp(-t / decay) + 0.45 * np.exp(-np.maximum(0.0, t - 0.012) / (decay * 0.7)) * (t >= 0.012)
    return (bp1 * 0.75 + bp2 * 0.65) * env[None, :] * 0.72


def _make_think_woo(rng: np.random.Generator) -> np.ndarray:
    """Subtle pitched vocal-formant percussion accent (classic Think vibe)."""
    L = int(0.16 * SR)
    t = np.arange(L, dtype=np.float64) / SR
    f = 430.0 + 150.0 * (1.0 - np.exp(-t / 0.05))
    ph = TAU * np.cumsum(f) / SR
    src = np.tanh(1.8 * np.sin(ph)) + 0.35 * np.sin(2.0 * ph) + 0.15 * rng.standard_normal(L)
    f1 = _fft_filter(src, 720.0, 4.0, "bp")
    f2 = _fft_filter(src, 1450.0, 4.5, "bp")
    env = (1.0 - np.exp(-t / 0.008)) * np.exp(-t / 0.065)
    return (f1 * 0.7 + f2 * 0.45) * env * 0.42


# ---------------------------------------------------------------------------
# Break Glue Pipeline: Early Room Reflections + Bus Pump + Tape + S950 Crunch
# ---------------------------------------------------------------------------

def _bake_break_glue(
    buf: np.ndarray,
    rng: np.random.Generator,
    room_wet: float = 0.24,
    pump: float = 0.55,
    tape_drive: float = 1.45,
    s950: bool = False,
) -> np.ndarray:
    """Bake room ambience, bus compression pump, tape saturation, and S950 crunch."""
    n = buf.shape[1]

    # 1. Short stereo drum-room early reflections (4..42 ms) wrapped seamlessly
    if room_wet > 0.01:
        room = np.zeros_like(buf)
        taps = [
            (0.0052, 0.34, -0.7), (0.0089, -0.29, 0.65),
            (0.0137, 0.25, -0.45), (0.0191, -0.22, 0.55),
            (0.0248, 0.18, -0.8), (0.0315, -0.15, 0.75),
            (0.0389, 0.13, -0.35), (0.0472, -0.11, 0.40),
        ]
        mono = 0.5 * (buf[0] + buf[1])
        for d_sec, amp, p in taps:
            d = int(d_sec * SR) % n
            shifted = np.roll(mono, d)
            gl, gr = pan_gains(p)
            room[0] += shifted * (amp * gl)
            room[1] += shifted * (amp * gr)
        room = _fft_filter(room, 5200.0, 0.7, "lp", circular=True)
        buf = buf + room * room_wet

    # 2. Vectorized bus compression / pumping (power-of-2 circular FFT smoothing)
    if pump > 0.01:
        energy = np.maximum(np.abs(buf[0]), np.abs(buf[1]))
        k_len = min(n, int(0.16 * SR))
        t_k = np.arange(k_len, dtype=np.float64) / SR
        kern = np.exp(-t_k / 0.048)
        kern /= np.sum(kern)
        ep = np.concatenate([energy[-k_len:], energy])
        nfft = 1 << (len(ep) - 1).bit_length()
        env = np.maximum(0.0, np.fft.irfft(np.fft.rfft(ep, n=nfft) * np.fft.rfft(kern, n=nfft), n=nfft)[k_len : k_len + n])
        # Soft-knee 4:1 compression above threshold 0.28 -> makes ride & room pump!
        thresh = 0.28
        over = np.maximum(0.0, env - thresh)
        gr = 1.0 / (1.0 + over * (3.2 * pump))
        makeup = 1.0 + 0.55 * pump
        buf = buf * (gr * makeup)[None, :]

    # 3. Asymmetric tape saturation + sub-rumble cleanup
    buf = asym_clip(buf, drive=tape_drive, bias=0.11)
    buf = _fft_filter(buf, 36.0, 0.707, "hp", circular=True)

    # 4. Optional Akai S950 / SP-1200 12-bit / ~24 kHz vintage sampler grit
    if s950:
        buf = apply_bitcrush(buf, crush=11.5, coarse=2)
        # Subtle resonant anti-aliasing shelf flavor (~9.5 kHz)
        buf = _fft_filter(buf, 10800.0, 0.85, "lp", circular=True)

    # Peak normalize to crisp -1.5 dBFS headroom so all breaks sit evenly in mix
    pk = float(np.max(np.abs(buf)))
    if pk > 1e-6:
        buf *= 0.86 / pk
    return buf.astype(np.float64)


# ---------------------------------------------------------------------------
# Break Pattern Builders (Amen, Think, Apache, TwoStep, Phonk)
# ---------------------------------------------------------------------------

@dataclass
class BreakBuffer:
    """Pre-rendered 1-bar stereo virtual drum break with slice-hit metadata."""
    name: str
    variant: int
    native_bpm: float
    audio: np.ndarray              # shape (2, N) float64
    slice_types: Tuple[str, ...]   # 8 eighth-note slice hit hints ('kick'|'snare'|'hat')

    @property
    def n_samples(self) -> int:
        return self.audio.shape[1]

    @property
    def duration(self) -> float:
        return self.audio.shape[1] / SR


def _build_amen(rng: np.random.Generator, variant: int = 0) -> BreakBuffer:
    """Classic 1969 Amen break (0=core bar, 1=turnaround+crash, 2=S950 12-bit)."""
    bpm = 138.0
    bar_s = 240.0 / bpm
    n = int(round(bar_s * SR))
    step = n / 16.0
    buf = np.zeros((2, n), dtype=np.float64)

    kick = _make_acoustic_kick(rng, f_start=172.0, f_end=56.0, decay=0.13, wood_hz=118.0, click=0.62, drive=1.45)
    snare = _make_acoustic_snare(rng, shell_hz=208.0, wire_decay=0.14, shell_decay=0.072, crack=0.82, wire_mix=0.74)
    ghost = _make_acoustic_snare(rng, shell_hz=214.0, wire_decay=0.085, shell_decay=0.05, crack=0.38, wire_mix=0.58, ghost=True)
    ride = _make_metallic_cymbal(rng, base_hz=352.0, decay=0.125, bell_hz=3350.0, bell_mix=0.34, hp_hz=4800.0)
    ride_open = _make_metallic_cymbal(rng, base_hz=348.0, decay=0.22, bell_hz=3280.0, bell_mix=0.28, hp_hz=4400.0)
    crash = _make_metallic_cymbal(rng, base_hz=310.0, decay=0.42, bell_hz=2950.0, bell_mix=0.20, hp_hz=3600.0)

    # Human micro-swing on odd 16ths (+6% swing)
    def pos(s: float) -> int:
        swing = 0.06 if (int(s) % 2 == 1) else 0.0
        return int(round((s + swing) * step)) % n

    # Ride on every 8th note with classic push-pull accents
    for i in range(0, 16, 2):
        r_hit = ride_open if i in (6, 14) else ride
        vel = 0.62 if i % 4 == 0 else 0.48
        _place(buf, r_hit, pos(i), gain=vel, pan=0.22)

    if variant == 1:
        # Famous Amen bar-2 turnaround: syncopated snare on step 14 + crash on step 10!
        for s_i, g in ((0, 1.0), (2, 0.92), (10, 0.98)):
            _place(buf, kick, pos(s_i), gain=g, pan=-0.04)
        _place(buf, crash, pos(10), gain=0.75, pan=0.18)
        for s_i, g in ((4, 1.0), (14, 0.98)):
            _place(buf, snare, pos(s_i), gain=g, pan=-0.08)
        for s_i, g in ((7, 0.36), (9, 0.32), (11, 0.42), (15, 0.35)):
            _place(buf, ghost, pos(s_i), gain=g, pan=-0.05)
        slice_types = ("kick", "kick", "snare", "hat", "hat", "kick", "hat", "snare")
    else:
        # Classic Amen bar 1: K . K . S . . g | . g K K S . . g
        for s_i, g in ((0, 1.0), (2, 0.90), (10, 0.94), (11, 0.82)):
            _place(buf, kick, pos(s_i), gain=g, pan=-0.04)
        for s_i, g in ((4, 1.0), (12, 0.98)):
            _place(buf, snare, pos(s_i), gain=g, pan=-0.06)
        for s_i, g in ((7, 0.38), (9, 0.34), (15, 0.36)):
            _place(buf, ghost, pos(s_i), gain=g, pan=-0.04)
        slice_types = ("kick", "kick", "snare", "hat", "hat", "kick", "snare", "hat")

    buf = _bake_break_glue(
        buf, rng,
        room_wet=0.28,
        pump=0.68,
        tape_drive=1.65 if variant == 2 else 1.48,
        s950=(variant == 2),
    )
    return BreakBuffer("amen", variant, bpm, buf, slice_types)


def _build_think(rng: np.random.Generator, variant: int = 0) -> BreakBuffer:
    """Lyn Collins 'Think' style break: dry snappy snare + 16th tambourine + 'woo'."""
    bpm = 135.0
    n = int(round((240.0 / bpm) * SR))
    step = n / 16.0
    buf = np.zeros((2, n), dtype=np.float64)

    kick = _make_acoustic_kick(rng, f_start=158.0, f_end=58.0, decay=0.115, wood_hz=124.0, click=0.58, drive=1.40)
    snare = _make_acoustic_snare(rng, shell_hz=228.0, wire_decay=0.11, shell_decay=0.062, crack=0.90, wire_mix=0.66)
    ghost = _make_acoustic_snare(rng, shell_hz=232.0, wire_decay=0.07, shell_decay=0.045, crack=0.35, wire_mix=0.52, ghost=True)
    hat = _make_metallic_cymbal(rng, base_hz=410.0, decay=0.045, bell_hz=5800.0, bell_mix=0.12, hp_hz=6400.0)
    tamb = _make_tambourine(rng, decay=0.06)
    woo = _make_think_woo(rng)

    def pos(s: float) -> int:
        swing = 0.08 if (int(s) % 2 == 1) else 0.0
        return int(round((s + swing) * step)) % n

    # Rolling 16th hi-hat + bright upbeat tambourine
    for i in range(16):
        _place(buf, hat, pos(i), gain=0.44 if i % 2 == 0 else 0.28, pan=-0.18)
        if i % 2 == 0:
            _place(buf, tamb, pos(i), gain=0.55 if i % 4 == 2 else 0.35, pan=0.25)

    # Kicks: 0, 7, 10 (funky upbeat kick!)
    for s_i, g in ((0, 1.0), (7, 0.84), (10, 0.96)):
        _place(buf, kick, pos(s_i), gain=g, pan=0.0)
    # Tight crisp snares on 4, 12 + ghost chatter
    for s_i, g in ((4, 1.0), (12, 0.98)):
        _place(buf, snare, pos(s_i), gain=g, pan=0.04)
    for s_i, g in ((2, 0.28), (9, 0.35), (14, 0.32), (15, 0.38)):
        _place(buf, ghost, pos(s_i), gain=g, pan=0.05)

    # Classic Think formant percussion accent on beat 2 & beat 4 offbeat
    _place(buf, woo, pos(6), gain=0.52, pan=-0.12)
    _place(buf, woo, pos(14), gain=0.44, pan=0.14)

    buf = _bake_break_glue(
        buf, rng,
        room_wet=0.20,
        pump=0.62,
        tape_drive=1.55,
        s950=(variant == 1),
    )
    return BreakBuffer("think", variant, bpm, buf, ("kick", "hat", "snare", "kick", "hat", "kick", "snare", "hat"))


def _build_apache(rng: np.random.Generator, variant: int = 0) -> BreakBuffer:
    """Incredible Bongo Band 'Apache' style break: tribal congas + crisp breakbeat."""
    bpm = 128.0
    n = int(round((240.0 / bpm) * SR))
    step = n / 16.0
    buf = np.zeros((2, n), dtype=np.float64)

    kick = _make_acoustic_kick(rng, f_start=150.0, f_end=50.0, decay=0.14, wood_hz=104.0, click=0.48, drive=1.30)
    snare = _make_acoustic_snare(rng, shell_hz=186.0, wire_decay=0.13, shell_decay=0.075, crack=0.76, wire_mix=0.62)
    bongo_lo = _make_bongo(rng, pitch_hz=235.0, decay=0.105)
    bongo_mid = _make_bongo(rng, pitch_hz=330.0, decay=0.088)
    bongo_hi = _make_bongo(rng, pitch_hz=455.0, decay=0.072)
    shaker = _make_tambourine(rng, decay=0.042)

    def pos(s: float) -> int:
        swing = 0.05 if (int(s) % 2 == 1) else 0.0
        return int(round((s + swing) * step)) % n

    # Syncopated tribal conga/bongo roll across the bar
    bongo_seq = [
        (0, bongo_lo, 0.72, -0.35), (2, bongo_mid, 0.65, 0.25), (3, bongo_hi, 0.58, 0.42),
        (5, bongo_mid, 0.52, -0.20), (6, bongo_lo, 0.70, -0.38), (8, bongo_hi, 0.74, 0.40),
        (9, bongo_mid, 0.55, 0.15), (11, bongo_lo, 0.68, -0.30), (13, bongo_hi, 0.66, 0.38),
        (14, bongo_mid, 0.72, -0.18), (15, bongo_hi, 0.60, 0.35),
    ]
    for s_i, hit, g, p in bongo_seq:
        _place(buf, hit, pos(s_i), gain=g, pan=p)

    for i in range(16):
        _place(buf, shaker, pos(i), gain=0.34 if i % 2 == 0 else 0.22, pan=0.18 if i % 4 < 2 else -0.18)

    for s_i, g in ((0, 1.0), (10, 0.92)):
        _place(buf, kick, pos(s_i), gain=g, pan=0.0)
    for s_i, g in ((4, 0.95), (12, 0.96)):
        _place(buf, snare, pos(s_i), gain=g, pan=0.04)

    buf = _bake_break_glue(
        buf, rng,
        room_wet=0.26,
        pump=0.52,
        tape_drive=1.42,
        s950=(variant == 1),
    )
    return BreakBuffer("apache", variant, bpm, buf, ("kick", "hat", "snare", "hat", "hat", "kick", "snare", "hat"))


def _build_twostep(rng: np.random.Generator, variant: int = 0) -> BreakBuffer:
    """Silky rolling Liquid D&B / Atmospheric two-step break."""
    bpm = 172.0
    n = int(round((240.0 / bpm) * SR))
    step = n / 16.0
    buf = np.zeros((2, n), dtype=np.float64)

    crisp = (variant == 1)
    kick = _make_acoustic_kick(
        rng,
        f_start=155.0 if not crisp else 185.0,
        f_end=48.0,
        decay=0.125,
        wood_hz=106.0,
        click=0.52 if not crisp else 0.74,
        drive=1.22 if not crisp else 1.48,
    )
    snare = _make_acoustic_snare(
        rng,
        shell_hz=192.0 if not crisp else 220.0,
        wire_decay=0.135 if not crisp else 0.105,
        shell_decay=0.068,
        crack=0.72 if not crisp else 0.92,
        wire_mix=0.78,
    )
    ghost = _make_acoustic_snare(rng, shell_hz=204.0, wire_decay=0.078, shell_decay=0.045, crack=0.30, wire_mix=0.60, ghost=True)
    hat_c = _make_metallic_cymbal(rng, base_hz=430.0, decay=0.042, bell_hz=6400.0, bell_mix=0.10, hp_hz=6600.0)
    hat_o = _make_metallic_cymbal(rng, base_hz=420.0, decay=0.125, bell_hz=6100.0, bell_mix=0.14, hp_hz=5800.0)
    ride = _make_metallic_cymbal(rng, base_hz=368.0, decay=0.14, bell_hz=3850.0, bell_mix=0.22, hp_hz=5400.0)

    def pos(s: float) -> int:
        swing = 0.04 if (int(s) % 2 == 1) else 0.0
        return int(round((s + swing) * step)) % n

    # Silky rolling 16th hats + airy 8th ride
    for i in range(16):
        h = hat_o if i in (6, 14) else hat_c
        g = 0.42 if i % 2 == 0 else 0.25
        _place(buf, h, pos(i), gain=g, pan=0.16 if i % 2 == 0 else -0.14)
        if i % 2 == 0 and not crisp:
            _place(buf, ride, pos(i), gain=0.28, pan=-0.22)

    # Classic D&B two-step: K . . . S . . g | . g K . S . . g
    for s_i, g in ((0, 1.0), (10, 0.94)):
        _place(buf, kick, pos(s_i), gain=g, pan=0.0)
    for s_i, g in ((4, 0.98), (12, 0.96)):
        _place(buf, snare, pos(s_i), gain=g, pan=0.02)
    for s_i, g in ((7, 0.34), (9, 0.36), (15, 0.32)):
        _place(buf, ghost, pos(s_i), gain=g, pan=-0.04)

    buf = _bake_break_glue(
        buf, rng,
        room_wet=0.18 if not crisp else 0.14,
        pump=0.45,
        tape_drive=1.22 if not crisp else 1.42,
        s950=False,
    )
    return BreakBuffer("twostep", variant, bpm, buf, ("kick", "hat", "snare", "hat", "hat", "kick", "snare", "hat"))


def _build_phonk(rng: np.random.Generator, variant: int = 0) -> BreakBuffer:
    """Memphis / Drift Phonk break: hard clipped trap kick, half-time snare/clap, rolling hats."""
    bpm = 134.0
    n = int(round((240.0 / bpm) * SR))
    step = n / 16.0
    buf = np.zeros((2, n), dtype=np.float64)

    kick = _make_acoustic_kick(rng, f_start=190.0, f_end=46.0, decay=0.155, wood_hz=92.0, click=0.78, drive=2.2)
    snare = _make_acoustic_snare(rng, shell_hz=210.0, wire_decay=0.145, shell_decay=0.068, crack=0.92, wire_mix=0.82)
    hat = _make_metallic_cymbal(rng, base_hz=470.0, decay=0.036, bell_hz=7400.0, bell_mix=0.08, hp_hz=7200.0)
    hat_open = _make_metallic_cymbal(rng, base_hz=450.0, decay=0.135, bell_hz=6800.0, bell_mix=0.10, hp_hz=6200.0)

    def pos(s: float) -> int:
        return int(round(s * step)) % n

    # Trap hi-hat pattern with signature 32nd/triplet rolls on beat 2 & beat 4
    for i in range(16):
        h = hat_open if i in (6, 14) else hat
        _place(buf, h, pos(i), gain=0.46 if i % 2 == 0 else 0.30, pan=0.15 if i % 2 == 0 else -0.15)
    # Triplet/rapid trap rolls
    for sub in (5.33, 5.66, 13.25, 13.5, 13.75):
        _place(buf, hat, pos(sub), gain=0.34, pan=0.22 * math.sin(sub * 3.0))

    if variant == 1:
        # 4-on-the-floor Drift Phonk driving kick
        for s_i in (0, 4, 8, 12):
            _place(buf, kick, pos(s_i), gain=1.0, pan=0.0)
        for s_i in (4, 12):
            _place(buf, snare, pos(s_i), gain=0.95, pan=0.0)
        slice_types = ("kick", "hat", "snare", "hat", "kick", "hat", "snare", "hat")
    else:
        # Half-time Memphis Phonk: heavy kick 0, 3, 10 + massive snare/clap on beat 3 (step 8)
        for s_i, g in ((0, 1.0), (3, 0.85), (10, 0.94), (11, 0.62)):
            _place(buf, kick, pos(s_i), gain=g, pan=0.0)
        # Double-layered crisp snare+clap on step 8
        _place(buf, snare, pos(8), gain=1.05, pan=-0.04)
        _place(buf, snare, (pos(8) + int(0.008 * SR)) % n, gain=0.42, pan=0.18)
        slice_types = ("kick", "kick", "hat", "hat", "snare", "kick", "hat", "hat")

    buf = _bake_break_glue(
        buf, rng,
        room_wet=0.16,
        pump=0.65,
        tape_drive=2.05,
        s950=False,
    )
    # Memphis lo-fi warm HF tilt (>11 kHz roll-off)
    buf = _fft_filter(buf, 10500.0, 0.707, "lp", circular=True)
    return BreakBuffer("phonk", variant, bpm, buf, slice_types)


# ---------------------------------------------------------------------------
# Break Bank Cache
# ---------------------------------------------------------------------------

class BreakBank:
    """Lazy-cached library of pre-rendered procedural stereo virtual breaks."""

    _BUILDERS = {
        "amen": (_build_amen, 3),
        "think": (_build_think, 2),
        "apache": (_build_apache, 2),
        "twostep": (_build_twostep, 2),
        "phonk": (_build_phonk, 2),
    }

    def __init__(self, seed: int = 1337):
        self._seed = int(seed)
        self._cache: Dict[Tuple[str, int], BreakBuffer] = {}

    def warm_all(self) -> None:
        """Pre-render all standard breaks (<100 ms total)."""
        for name, (_, n_var) in self._BUILDERS.items():
            for v in range(n_var):
                self.get(name, v)

    def get(self, name: str, variant: int = 0) -> BreakBuffer:
        key_name = name if name in self._BUILDERS else "amen"
        builder, n_var = self._BUILDERS[key_name]
        v = int(variant) % n_var
        cache_key = (key_name, v)
        if cache_key not in self._cache:
            # Deterministic per-break seed so breaks always sound rich & consistent
            h = (self._seed * 1315423911 + hash(cache_key)) & 0xFFFFFFFF
            self._cache[cache_key] = builder(np.random.default_rng(h), v)
        return self._cache[cache_key]

    @classmethod
    def has(cls, name: str) -> bool:
        return name in cls._BUILDERS


# ---------------------------------------------------------------------------
# Sample-Accurate BreakSlicer Voice & Polyphonic BreakPlayer
# ---------------------------------------------------------------------------

class BreakSlicerVoice:
    """One active sliced/repitched/reversed virtual-break playback voice."""

    def __init__(
        self,
        brk: BreakBuffer,
        begin: float = 0.0,
        end: float = 1.0,
        speed: float = 1.0,
        gain: float = 1.0,
        pan: float = 0.0,
        cutoff: float = 0.0,
        resonance: float = 0.9,
        crush: float = 0.0,
        coarse: int = 1,
        offset: int = 0,
        max_samples: Optional[int] = None,
        orbit: int = 0,
    ):
        self.brk = brk
        self.orbit = int(orbit)
        n = brk.n_samples
        b = max(0.0, min(0.999, float(begin)))
        e = max(b + 0.001, min(1.0, float(end)))
        self.start_samp = b * n
        self.end_samp = e * n
        self.speed = float(speed) if abs(float(speed)) > 1e-3 else 1.0
        self.reversed = self.speed < 0.0
        self.pos = self.end_samp - 1.0 if self.reversed else self.start_samp
        self.gain = float(gain)
        self.pan = float(pan)
        self.cutoff = float(cutoff)
        self.resonance = float(resonance)
        self.crush = float(crush)
        self.coarse = max(1, int(round(coarse)))
        self.offset = max(0, int(offset))

        span = self.end_samp - self.start_samp
        natural_len = max(1, int(math.ceil(span / abs(self.speed))))
        self.total_samples = min(natural_len, max_samples) if max_samples is not None else natural_len
        self.rendered = 0
        self.alive = True
        self.choking = False
        self.choke_rem = 0
        self.choke_total = int(0.0025 * SR)  # 2.5 ms anti-click choke fade
        self._fade_len = min(int(0.0025 * SR), max(16, self.total_samples // 4))
        self._svf: Optional[ZDFSVF] = (
            ZDFSVF(fc=self.cutoff, q=max(0.5, self.resonance), mode="lp", channels=2)
            if 25.0 < self.cutoff < 19500.0
            else None
        )

    def choke(self) -> None:
        if not self.choking:
            self.choking = True
            self.choke_rem = self.choke_total

    def render(self, n_block: int = BLOCK) -> np.ndarray:
        out = np.zeros((2, n_block), dtype=np.float64)
        if not self.alive:
            return out

        start_in_blk = self.offset
        self.offset = 0
        if start_in_blk >= n_block:
            self.offset = start_in_blk - n_block
            return out

        rem = self.total_samples - self.rendered
        if self.choking:
            rem = min(rem, self.choke_rem)
        avail = min(n_block - start_in_blk, rem)
        if avail <= 0:
            self.alive = False
            return out

        audio = self.brk.audio
        buf_n = audio.shape[1]
        t = np.arange(avail, dtype=np.float64)
        p = self.pos + t * self.speed
        self.pos += avail * self.speed

        # 4-point Catmull-Rom Hermite resampling (or crisp ZOH when coarse > 1)
        if self.coarse > 1:
            i0 = np.floor(p).astype(np.int64) % buf_n
            seg = audio[:, i0]
        else:
            i0 = np.floor(p).astype(np.int64)
            f = p - i0
            im1 = (i0 - 1) % buf_n
            i0m = i0 % buf_n
            i1 = (i0 + 1) % buf_n
            i2 = (i0 + 2) % buf_n
            y0 = audio[:, im1]
            y1 = audio[:, i0m]
            y2 = audio[:, i1]
            y3 = audio[:, i2]
            c0 = y1
            c1 = 0.5 * (y2 - y0)
            c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
            c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
            f2 = f * f
            f3 = f2 * f
            seg = c0 + c1 * f[None, :] + c2 * f2[None, :] + c3 * f3[None, :]

        # Anti-click fade-in and fade-out ramps (2.5 ms)
        idx_abs = self.rendered + t
        env = np.ones(avail, dtype=np.float64)
        fl = self._fade_len
        if fl > 1:
            in_m = idx_abs < fl
            if np.any(in_m):
                env[in_m] *= idx_abs[in_m] / fl
            out_dist = (self.total_samples - 1.0) - idx_abs
            out_m = out_dist < fl
            if np.any(out_m):
                env[out_m] *= np.maximum(0.0, out_dist[out_m] / fl)
        if self.choking:
            c_env = np.maximum(0.0, (self.choke_rem - t) / max(1, self.choke_total))
            env *= c_env
            self.choke_rem -= avail
            if self.choke_rem <= 0:
                self.alive = False

        seg = seg * (env * self.gain)[None, :]

        # Optional per-voice cutoff filter & bitcrush
        if self._svf is not None:
            seg = self._svf.process(seg, fc=self.cutoff, q=self.resonance)
        if self.crush > 0.5 or self.coarse > 1:
            seg = apply_bitcrush(seg, crush=self.crush, coarse=self.coarse)

        # Stereo pan preserving original stereo image while shifting balance
        if abs(self.pan) > 1e-3:
            gl, gr = pan_gains(self.pan)
            seg[0] *= gl * 1.4142
            seg[1] *= gr * 1.4142

        out[:, start_in_blk : start_in_blk + avail] = seg
        self.rendered += avail
        if self.rendered >= self.total_samples:
            self.alive = False
        return out


class BreakPlayer:
    """Polyphonic break slicer manager with per-orbit choking and slice telemetry."""

    def __init__(self, bank: BreakBank, max_voices: int = 8):
        self.bank = bank
        self.max_voices = max_voices
        self.voices: List[BreakSlicerVoice] = []
        # Telemetry snapshot updated on every triggered slice
        self.last_slice_idx: int = 0
        self.last_slice_count: int = 8
        self.last_speed: float = 1.0
        self.last_reversed: bool = False
        self.last_hit_type: str = "hat"

    def reset(self) -> None:
        self.voices.clear()

    def trigger(
        self,
        name: str,
        variant: int = 0,
        *,
        begin: float = 0.0,
        end: float = 1.0,
        speed: float = 1.0,
        gain: float = 1.0,
        pan: float = 0.0,
        cutoff: float = 0.0,
        resonance: float = 0.9,
        crush: float = 0.0,
        coarse: int = 1,
        offset: int = 0,
        slot_sec: Optional[float] = None,
        unit: str = "r",
        bpm: float = 170.0,
        orbit: int = 0,
        choke: bool = True,
    ) -> str:
        """Trigger a break slice; returns inferred hit type ('kick'|'snare'|'hat')."""
        brk = self.bank.get(name, variant)
        b = max(0.0, min(0.999, float(begin)))
        e = max(b + 0.001, min(1.0, float(end)))
        span = e - b

        # Scale break native BPM to track BPM; Tidal's splice/loop_at/hurry
        # already bake relative slot-fit scaling into `speed`.
        tempo_ratio = float(bpm) / max(60.0, brk.native_bpm)
        eff_speed = float(speed) * tempo_ratio

        # Choke previous voice on same orbit (when pan is similar, so jux L/R don't kill each other!)
        if choke:
            for v in self.voices:
                if v.alive and v.orbit == orbit and abs(v.pan - pan) < 0.45:
                    v.choke()

        max_samp = int(slot_sec * 1.35 * SR) if (slot_sec and slot_sec > 0.01) else None
        voice = BreakSlicerVoice(
            brk,
            begin=b,
            end=e,
            speed=eff_speed,
            gain=gain,
            pan=pan,
            cutoff=cutoff,
            resonance=resonance,
            crush=crush,
            coarse=coarse,
            offset=offset,
            max_samples=max_samp,
            orbit=orbit,
        )
        self.voices.append(voice)
        if len(self.voices) > self.max_voices:
            self.voices = self.voices[-self.max_voices :]

        # Update telemetry metadata
        slice_cnt = max(1, min(32, int(round(1.0 / max(span, 1.0 / 32.0)))))
        slice_idx = int(b * slice_cnt) % slice_cnt
        hit_type = brk.slice_types[int(b * len(brk.slice_types)) % len(brk.slice_types)]
        self.last_slice_idx = slice_idx
        self.last_slice_count = slice_cnt
        self.last_speed = float(speed)
        self.last_reversed = speed < 0.0
        self.last_hit_type = hit_type
        return hit_type

    def render(self, n_block: int = BLOCK) -> np.ndarray:
        out = np.zeros((2, n_block), dtype=np.float64)
        if not self.voices:
            return out
        alive: List[BreakSlicerVoice] = []
        for v in self.voices:
            out += v.render(n_block)
            if v.alive:
                alive.append(v)
        self.voices = alive
        return out
