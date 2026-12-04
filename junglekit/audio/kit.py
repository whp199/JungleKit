# SPDX-License-Identifier: AGPL-3.0-or-later
"""Acoustic drum kit: struck membranes as physical models (kick, snare, rimshot, cross-stick,
toms, congas) for four kits, plus the dispatcher that forwards metal / shaken pieces to ``cymbals``.

``hit()`` returns the drum itself, dry, at about 30 cm (no room, no tape): ``breakbeat`` records it.
Every number below is a physical property of the drum or of the stroke and lives in ``KITS``.

The head (all membranes)
    Modes (m,n) of a circular membrane, f_mn = f0 * r11 * (x_mn / x_11) * sqrt((1 + b/x_11) / (1 + b/x_mn)),
    x_mn = zeros of J_m, b = air loading (snare b = 4.25, r11 = 1.53: (2,1) = 2.20 f0, (0,2) = 2.40 f0,
    (3,1) = 2.83 f0, as measured on snare drums; a bare membrane would be 2.14 / 2.30 / 2.65 on (1,1) = 1.59).
    The (0,1) mode exists twice because the two heads (or head and air column) couple: f0 and ``pair`` * f0.
    Every m >= 1 mode is a cos / sin twin about a random axis, 0.5-1.5 % apart: the ring beats.
    Mode weights for a stroke at radius rho, azimuth th: J_m(x_mn rho) cos m(th - axis) / modal mass,
    averaged over the contact patch; the sound of a mode is omega * its Rayleigh integral towards a
    microphone 30 cm away at 40-75 degrees elevation (retardation included: the pickup has a phase).
    Force pulse: sin^2 of Tc plus a "first touch" 0.27 Tc long carrying 8-30 % of the impulse;
    Tc = tc * vel^-0.33 (snare 1.5 ms at ff, 2.6 ms at vel 0.2; kick beater 5-6 ms; hand 3.4 ms).
    Tension modulation: all modes sharp by sqrt(1 + g A^2 E(t)), E = remaining modal energy, A = vel^1.5,
    g = 0.05-0.55 (snare and toms +1 to +1.5 semitones at ff, kick up to +2.5, gone with the energy).
    Decay: open T60 = ring * (f / f11)^-p (snare 0.40 s at (1,1), p = 0.9), (0,n >= 2) half of that,
    plus the damper: loss = dmax * damp^2 * (share of the mode's energy under the damper), an edge ring
    (O-ring) or a patch (wallet, blanket, pillow, felt strip: soft absorbers that ride along with the
    slow modes, their loss grows ~ f) at its real position; ``damp`` of hit() overrides the kit's
    value. Modes above ``fmax`` (hundreds) are a noise field with the pulse's spectrum and 6-60 ms
    T60, the first touch of stick or felt a 0.3-0.6 ms tick of 2-10 kHz noise.
    A weak quadratic / cubic term adds the head's own distortion at ff. Below 0.3 f0 the drum is a
    dipole (6 dB/oct); the head part is summed at 16 kHz and interpolated, everything else at 48 kHz.
Snare
    14 in, 5-6.5 in deep; f0 168-248 Hz with the partner at 1.75-1.82 f0 (T60 0.22-0.26 / 0.17-0.20 s).
    Wires: 18-23 segments of strand along the wire strip, each a preloaded spring (a string fixed at
    both end plates: 45-69 Hz in the middle, stiffer and held harder towards the ends; preloads
    log-spread over 1.8 decades) resting on the snare head. That head starts from rest (the two
    (0,1) modes arrive in antiphase), swings out within a millisecond and (1) slams into the coil
    turns that hover just above it: the crack, at the microphone 2-3.5 ms after the stick; (2) throws
    the segments off when it pulls back faster than their preload allows: they fly and slap back
    with restitution ~0.5; (3) shakes the ones still pressed on. Every event radiates energy ~ v^2
    as noise (0.4-12 kHz, maximum 3-6 kHz): the slam as a click plus 4 ms of bouncing, the later
    slaps as 1.6-4 ms rings of the snare head's dense modes and a 9 ms shiver of the strands. The
    collision loop runs at 4.8 kHz on the snare-side motion of the ten lowest batter modes plus the
    snare head's own (1,1) / (2,1) / (0,2) (T60 0.2-0.45 s by wire tension, out of reach of a wallet
    on the batter head). Result: crack first, a rattle 3-6 dB below it for 20-30 ms, then a decay
    with T60 0.22 s (tight) to 0.29 s (loose); the slam's weight is calibrated per kit (4.5 dB above
    the strongest later slap). Soft strokes leave most strands on the head, which then damps the
    low modes and the snare head (ghost notes: 40-80 ms taps at 0.35 a, little thump, 2-4 dB less
    wire against the body than an accent and a rattle of T60 0.11-0.19 s).
    Shell: air-cavity modes j'_mn c / (2 pi a) = 565 / 937 / 1176 Hz (14 in) and c / 2L, hoop and shell
    rings at hoop * (1, 2.83, 5.42, 8.77): quiet under a head stroke, loud under a rimshot.
    Stick: its own modes 430 / 1040 / 1720 / 2600 Hz, T60 9-18 ms (left stick 3 % sharp).
    rimshot = tip at 0.3 a and shaft on the hoop 0-0.4 ms apart (0.45 ms steel-on-wood pulse: hoop and
    shell partials 400-2000 Hz at -4 dB, 2 kHz+ crack); sidestick = shaft on the hoop with the butt on
    the head (stick modes lead, damped thump at -17 dB, a trace of wires).
Kick
    18-22 in; batter (0,1) pair f0 = 55-80 Hz and 1.28-1.32 f0: the upper (heads against the enclosed
    air, radiates as a monopole) dies 3-4 times faster, so the first cycle sits near 70-100 Hz and
    the note sinks to f0 within 30-50 ms (two-stage decay) on top of the tension glide. Felt beater
    25 mm at 0.07 a: thud = direct radiation of the 5-6 ms pulse (felt has next to no hard first
    touch: 4-6 % of the impulse), slap = 0.6 ms tick of 1.5-7 kHz noise at ``click`` dB that rings
    for 5-15 ms. Blanket / pillow / felt strip = patch damper at the bottom of the head (T60 of the
    fundamental 0.19 s rock70, 0.33 s funk, 0.9 s open jazz; (0,2) and (0,3), the knock at 2.3 and
    3.7 f0, 40-110 ms); shell "box" = cavity modes 396-824 Hz, 25-45 ms, swallowed by whatever
    lies inside the drum (-14 dB at damp = 1).
Toms as the snare without wires (f0 62-152 Hz, pair 1.4, T60 0.4-1.2 s, glide +1.1 semitones at ff).
Congas: skin on a 30 in stave tube: tube resonance 0.45 f0, (0,1) = f0 (156-262 Hz), (1,1) = 1.56 f0;
    open tone = four fingers at 0.66 a; slap (var % 3 == 2 and vel >= 0.45) = fingertips that stay on
    the skin (2 ms, damps what it excites); below vel 0.3 a muted touch.
Stroke: vel -> peak -3 dBFS + 30 log10(vel) (vel 0.5 = -9 dB) and everything coupled to it (contact
    time, first touch, glide, wire throw); var = which hand (odd = left: 3 cm further out, weaker,
    other stick) and, with seed, a new draw of position, strength (+-4.5 % of vel), wire rest state.
"""
from __future__ import annotations

import bisect
import math

import numpy as np

from .core import LN1000, SR, TAU, db2lin, fast_len, rng_for, to_f32, trim_tail

VERSION = 5

PIECES = ("kick", "snare", "rimshot", "sidestick", "hat_closed", "hat_half", "hat_open", "hat_pedal",
          "ride", "ride_bell", "crash", "tom_hi", "tom_lo", "tambourine", "shaker", "conga_hi", "conga_lo")

_MEMBRANES = ("kick", "snare", "rimshot", "sidestick", "tom_hi", "tom_lo", "conga_hi", "conga_lo")
_DRUM_OF = {"kick": "kick", "snare": "snare", "rimshot": "snare", "sidestick": "snare",
            "tom_hi": "tom_hi", "tom_lo": "tom_lo", "conga_hi": "conga_hi", "conga_lo": "conga_lo"}

_C_AIR = 343.0          # speed of sound, m/s
_SR_LO = SR // 3        # 16 kHz: rate at which the discrete modes (all below 3 kHz) are summed
_SR_CT = SR // 10       # 4.8 kHz: rate of the snare-wire collision model
_PEAK_DB = -3.0         # sample peak of every piece at vel = 1 (contract calibration)
_VEL_EXP = 1.5          # peak ~ vel^1.5: vel 0.5 is 9.0 dB below vel 1.0
_HARD = 0.27            # length of the first touch relative to the contact time
_SLAM_DB = 4.5          # snare wires: envelope peak of the first slam above the strongest later slap, dB
_GAP = 0.25             # mean gap of the hovering coil turns / (0,1) displacement of the nominal ff stroke


# ----------------------------------------------------------------------------- kits
# Per drum: diam / depth (inches), f0 (Hz, the (0,1) mode), pair + split (the second (0,1) and the
# shares of the two), r11 + air (overtone stretch), fmax / nkeep (discrete modes), ring + ring_p (open
# decay law), t01 (open T60 of the (0,1) pair), damp + dmax + damper (kind, radius, azimuth, width),
# glide (tension modulation), tc (ms) + hard (contact), hoop (Hz), mic (m, degrees), nl (k2, k3),
# hf (dB, dense upper modes), body (dB, shell / cavity partials).

def _snare(**kw):
    d = dict(diam=14.0, depth=5.0, shell="metal", f0=215.0, pair=1.80, split=(0.72, 0.22), r11=1.53, air=4.25,
             fmax=1500.0, nkeep=22, ring=0.40, ring_p=0.9, t01=(0.26, 0.20), damp=0.22, dmax=17.8,
             damper=("ring", 0.82, 0.0, 0.0), glide=0.13, tc=1.5, hard=0.20, hoop=150.0,
             mic=(0.30, 40.0), nl=(0.05, -0.04), hf=-7.0, tick=-3.0, body=-21.0,
             wires=dict(tight=0.7, level=1.5, color=4200.0, tilt=1.2, sustain=1.0, strands=20),
             stick=dict(f=430.0, level=-17.0))
    d.update(kw)
    return d


def _kick(**kw):
    d = dict(diam=20.0, depth=14.0, shell="wood", f0=66.0, pair=1.30, split=(0.75, 0.30), r11=1.57, air=0.6,
             fmax=640.0, nkeep=16, ring=0.55, ring_p=1.2, t01=(1.1, 0.11), damp=0.62, dmax=5.5,
             damper=("patch", 0.62, -1.5708, 0.30), glide=0.50, tc=5.0, hard=0.05, hoop=0.0,
             mic=(0.30, 75.0), nl=(0.07, -0.05), hf=-23.0, body=-14.0, click=-13.0, beater=0.025)
    d.update(kw)
    return d


def _tom(**kw):
    d = dict(diam=12.0, depth=8.0, shell="wood", f0=132.0, pair=1.40, split=(0.8, 0.2), r11=1.68, air=2.5,
             fmax=1400.0, nkeep=20, ring=0.65, ring_p=1.0, t01=(0.65, 0.22), damp=0.30, dmax=6.0,
             damper=("ring", 0.84, 0.0, 0.0), glide=0.14, tc=2.6, hard=0.16, hoop=165.0,
             mic=(0.30, 42.0), nl=(0.05, -0.04), hf=-14.0, tick=-8.0, body=-23.0, stick=dict(f=430.0, level=-22.0))
    d.update(kw)
    return d


def _conga(**kw):
    d = dict(diam=11.75, depth=30.0, shell="stave", f0=233.0, pair=0.45, split=(0.14, 0.86), r11=1.56,
             air=1.0, fmax=2600.0, nkeep=22, ring=0.42, ring_p=1.3, t01=(0.12, 0.42), damp=0.0, dmax=30.0,
             damper=("ring", 0.9, 0.0, 0.0), glide=0.05, tc=3.4, hard=0.25, hoop=0.0,
             mic=(0.30, 55.0), nl=(0.04, -0.03), hf=-14.0, body=-22.0)
    d.update(kw)
    return d


KITS: dict[str, dict] = {
    "funk": dict(
        desc="tight late-60s funk kit: 20 in kick with felt strips, 14x5 metal snare cranked, open toms",
        kick=_kick(),
        snare=_snare(),
        tom_hi=_tom(),
        tom_lo=_tom(diam=16.0, depth=16.0, f0=82.0, t01=(1.2, 0.35), fmax=900.0, glide=0.18, tc=3.3, hoop=120.0),
        conga_hi=_conga(),
        conga_lo=_conga(diam=12.5, f0=175.0),
    ),
    "soul": dict(
        desc="fat, dead soul kit: 22 in kick with a pillow, low wooden snare with a wallet on it",
        kick=_kick(diam=22.0, f0=58.0, damp=0.75, tc=6.0, hard=0.04, click=-17.0, glide=0.42),
        snare=_snare(depth=5.5, shell="wood", f0=180.0, pair=1.78, ring=0.36, t01=(0.22, 0.17), damp=0.62,
                     damper=("patch", 0.66, 2.2, 0.16), glide=0.11, tc=1.8, hard=0.15, hoop=140.0,
                     wires=dict(tight=0.4, level=4.0, color=3400.0, tilt=1.2, sustain=1.3, strands=20),
                     stick=dict(f=420.0, level=-19.0)),
        tom_hi=_tom(diam=13.0, depth=9.0, f0=112.0, damp=0.5, hoop=150.0),
        tom_lo=_tom(diam=16.0, depth=16.0, f0=72.0, t01=(1.2, 0.35), fmax=850.0, damp=0.5, glide=0.18, tc=3.5,
                    hoop=120.0),
        conga_hi=_conga(f0=220.0),
        conga_lo=_conga(diam=12.5, f0=165.0),
    ),
    "jazz": dict(
        desc="bop kit: 18 in open kick tuned high, ringing high snare, small singing toms",
        kick=_kick(diam=18.0, f0=80.0, pair=1.32, split=(0.75, 0.35), t01=(1.1, 0.16), damp=0.18, tc=5.5,
                   hard=0.04, click=-20.0, glide=0.30, fmax=760.0),
        snare=_snare(shell="brass", f0=248.0, pair=1.82, ring=0.46, damp=0.08, glide=0.10, tc=1.35, hoop=175.0,
                     wires=dict(tight=0.8, level=0.0, color=4600.0, tilt=1.2, sustain=0.9, strands=16),
                     stick=dict(f=470.0, level=-17.0)),
        tom_hi=_tom(f0=152.0, damp=0.1),
        tom_lo=_tom(diam=14.0, depth=14.0, f0=98.0, t01=(1.2, 0.35), fmax=1000.0, damp=0.1, glide=0.16, tc=3.0,
                    hoop=140.0),
        conga_hi=_conga(diam=11.0, f0=262.0),
        conga_lo=_conga(diam=11.75, f0=196.0),
    ),
    "rock70": dict(
        desc="big dead 70s kit: 22 in kick with a blanket and a hard beater, deep taped snare, low toms",
        kick=_kick(diam=22.0, f0=55.0, pair=1.28, damp=0.9, tc=5.5, hard=0.06, click=-13.0, glide=0.55),
        snare=_snare(depth=6.5, f0=168.0, pair=1.75, ring=0.38, t01=(0.22, 0.17), damp=0.75,
                     damper=("patch", 0.7, 2.4, 0.2),
                     tc=1.7, hoop=145.0,
                     wires=dict(tight=0.25, level=3.5, color=3100.0, tilt=1.2, sustain=1.6, strands=42),
                     stick=dict(f=400.0, level=-18.0)),
        tom_hi=_tom(diam=13.0, depth=9.0, f0=100.0, damp=0.6, glide=0.20, hoop=150.0),
        tom_lo=_tom(diam=16.0, depth=16.0, f0=62.0, t01=(1.2, 0.35), fmax=800.0, damp=0.6, glide=0.24, tc=3.6,
                    hoop=120.0),
        conga_hi=_conga(f0=208.0),
        conga_lo=_conga(diam=12.5, f0=156.0),
    ),
}

for _k in KITS.values():
    _k["tuning"] = {p: float(_k[_DRUM_OF[p]]["f0"]) for p in _MEMBRANES}
del _k


# ----------------------------------------------------------------------------- Bessel functions (no SciPy)

_QN = 160
_QT: np.ndarray | None = None
_ZEROS: list | None = None


def _jn(m, x) -> np.ndarray:
    """Bessel function J_m(x) for integer orders (arrays broadcast): the Bessel integral
    (1/pi) int_0^pi cos(m t - x sin t) dt by the midpoint rule, exact to ~1e-12 for x + m < 100."""
    global _QT
    if _QT is None:
        _QT = (np.arange(_QN) + 0.5) * (math.pi / _QN)
    m = np.asarray(m, dtype=np.float64)[..., None]
    x = np.asarray(x, dtype=np.float64)[..., None]
    return np.mean(np.cos(m * _QT - x * np.sin(_QT)), axis=-1)


def _zeros(m_max: int = 12, x_max: float = 34.0) -> list:
    """Positive zeros j_mn < x_max of J_m for m = 0..m_max (scan + bisection), cached."""
    global _ZEROS
    if _ZEROS is None:
        out = []
        for m in range(m_max + 1):
            xs = np.arange(m + 0.8, x_max + 0.1, 0.1)
            y = _jn(m, xs)
            idx = np.nonzero(y[:-1] * y[1:] < 0.0)[0]
            lo, hi, flo = xs[idx].copy(), xs[idx + 1].copy(), y[idx].copy()
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                fm = _jn(m, mid)
                left = flo * fm > 0.0
                lo = np.where(left, mid, lo)
                flo = np.where(left, fm, flo)
                hi = np.where(left, hi, mid)
            out.append(0.5 * (lo + hi))
        _ZEROS = out
    return _ZEROS


def _jinc(x: np.ndarray) -> np.ndarray:
    """2 J_1(x) / x: mean of a membrane mode over a contact disc (mean-value theorem)."""
    x = np.asarray(x, dtype=np.float64)
    xs = np.where(np.abs(x) < 1e-6, 1.0, x)
    return np.where(np.abs(x) < 1e-6, 1.0, 2.0 * _jn(np.ones_like(xs), xs) / xs)


# ----------------------------------------------------------------------------- contact-force pulse

def _hann_ft(f: np.ndarray, t: float) -> np.ndarray:
    """Fourier transform of the unit-area pulse (2/t) sin^2(pi u / t), 0 <= u <= t."""
    x = np.asarray(f, dtype=np.float64) * t
    den = 1.0 - x * x
    safe = np.abs(den) > 1e-7
    mag = np.where(safe, np.sinc(x) / np.where(safe, den, 1.0), 0.5)
    return mag * np.exp(-1j * math.pi * x)


def _pulse_ft(f: np.ndarray, tc: float, hard: float, ratio: float = 0.27) -> np.ndarray:
    """Spectrum of the contact force: a sin^2 pulse of ``tc`` seconds plus the hard first touch
    (a sin^2 pulse ``ratio`` times as long that carries the fraction ``hard`` of the impulse)."""
    return (1.0 - hard) * _hann_ft(f, tc) + hard * _hann_ft(f, tc * ratio)


# ----------------------------------------------------------------------------- mode tables (the drum's identity)

_TABLES: dict[tuple, dict] = {}
_SEL_RHO = {"kick": (0.05, 0.12, 0.25), "snare": (0.06, 0.14, 0.3, 0.45), "tom": (0.06, 0.15, 0.3, 0.45),
            "conga": (0.15, 0.4, 0.6, 0.75)}
_NOM_RHO = {"kick": 0.08, "snare": 0.14, "tom": 0.14, "conga": 0.66}


def _family(key: str) -> str:
    return key if key in ("kick", "snare") else key.split("_")[0]


def _table(kit: str, key: str) -> dict:
    """Modes of one drum as heard by the microphone; fixed per (kit, drum), built once and cached.

    Contains the head's partials (see the module docstring), their damper weights, the body's
    partial bank, the snare-wire units and the nominal stroke that all levels refer to.
    """
    tab = _TABLES.get((kit, key))
    if tab is not None:
        return tab
    d = KITS[kit][key]
    fam = _family(key)
    fp = rng_for("kit.table", kit, key)                 # the drum's fingerprint
    a = 0.0127 * float(d["diam"])                       # head radius, m
    f0 = float(d["f0"])
    zs = _zeros()
    x11 = float(zs[1][0])
    beta, r11 = float(d["air"]), float(d["r11"])
    cm, cx, cr = [], [], []
    for m, zz in enumerate(zs):
        for x in zz.tolist():
            ratio = 1.0 if (m == 0 and x < 3.0) else r11 * (x / x11) * math.sqrt((1.0 + beta / x11) / (1.0 + beta / x))
            if ratio * f0 <= d["fmax"]:
                cm.append(m); cx.append(x); cr.append(ratio)
    cm = np.array(cm, dtype=np.float64)
    cx = np.array(cx)
    cr = np.array(cr)
    is01 = (cm == 0) & (cx < 3.0)
    cr = cr * np.where(is01, 1.0, 1.0 + 0.006 * fp.standard_normal(len(cr)))
    # --- pickup: (1 / pi a^2) * integral of psi_mn(r, th) exp(-jk(R - R0)) / R over the head
    dist, elev = float(d["mic"][0]), math.radians(float(d["mic"][1]))
    nr, nt = 24, 64
    r = (np.arange(nr) + 0.5) / nr
    th = (np.arange(nt) + 0.5) * (TAU / nt)
    xm, zm = dist * math.cos(elev), dist * math.sin(elev)
    rr = np.sqrt((a * r[:, None] * np.cos(th)[None, :] - xm) ** 2 + (a * r[:, None] * np.sin(th)[None, :]) ** 2
                 + zm * zm)
    jr = _jn(cm[:, None], cx[:, None] * r[None, :])
    k = TAU * cr * f0 / _C_AIR
    ker = np.exp(-1j * k[:, None, None] * (rr[None] - dist)) / rr[None]
    cpk = (jr[:, :, None] * np.cos(cm[:, None] * th[None, :])[:, None, :] * ker * r[None, :, None]).sum(axis=(1, 2))
    cpk *= (1.0 / nr) * (TAU / nt) / math.pi
    nrm = _jn(cm + 1.0, cx) ** 2 * np.where(cm == 0, 1.0, 0.5)
    # --- open decay times
    f11 = r11 * f0
    topen = float(d["ring"]) * np.maximum(cr * f0 / f11, 0.3) ** (-float(d["ring_p"]))
    topen *= np.where((cm == 0) & ~is01, 0.5, 1.0)                # (0,n) modes pump the enclosed air
    topen *= np.exp(0.12 * fp.standard_normal(len(topen)))
    # --- keep the modes that matter for the strokes this drum sees
    pulse = (0.001 * float(d["tc"]), float(d["hard"]), _HARD)
    pn = np.abs(_pulse_ft(cr * f0, *pulse))
    score = np.zeros(len(cm))
    for rho in _SEL_RHO[fam]:
        amp = cr * np.abs(cpk) / nrm * np.abs(_jn(cm, cx * rho)) * pn
        score = np.maximum(score, amp * amp * topen)
    score[is01] = np.inf
    keep = np.sort(np.argsort(-score)[: int(d["nkeep"])])
    cm, cx, cr, cpk, nrm, topen = cm[keep], cx[keep], cr[keep], cpk[keep], nrm[keep], topen[keep]
    # --- expand into partials: kind 0 = axisymmetric, 1 / 2 = cos / sin twin, 3 = unsplit m >= 1
    pm, px, pr, pk, pth, pc, pn_, pt, pg = [], [], [], [], [], [], [], [], []
    gl, gu = d["split"]
    tl, tu = d["t01"]
    for i in range(len(cm)):
        m, x, ratio = float(cm[i]), float(cx[i]), float(cr[i])
        if m == 0 and x < 3.0:
            lo, hi = (1.0, float(d["pair"])) if d["pair"] >= 1.0 else (float(d["pair"]), 1.0)
            for rat, g, t in ((lo, gl, tl), (hi, gu, tu)):
                pm.append(0.0); px.append(x); pr.append(rat); pk.append(0); pth.append(0.0)
                pc.append(cpk[i]); pn_.append(nrm[i]); pt.append(t); pg.append(g)
        elif m == 0:
            pm.append(0.0); px.append(x); pr.append(ratio); pk.append(0); pth.append(0.0)
            pc.append(cpk[i]); pn_.append(nrm[i]); pt.append(topen[i]); pg.append(0.45)
        else:
            axis = float(fp.uniform(0.0, math.pi / m))
            split = float(fp.uniform(0.005, 0.015)) / math.sqrt(m)
            tw = float(np.exp(0.08 * fp.standard_normal()))
            if ratio * f0 < 0.72 * d["fmax"]:
                for kind, sgn in ((1, -0.5), (2, 0.5)):
                    pm.append(m); px.append(x); pr.append(ratio * (1.0 + sgn * split)); pk.append(kind)
                    pth.append(axis); pc.append(cpk[i]); pn_.append(nrm[i])
                    pt.append(topen[i] * (tw if kind == 1 else 1.0 / tw)); pg.append(1.0)
            else:
                pm.append(m); px.append(x); pr.append(ratio); pk.append(3); pth.append(axis)
                pc.append(cpk[i]); pn_.append(nrm[i]); pt.append(topen[i]); pg.append(1.0)
    tab = dict(a=a, m=np.array(pm), x=np.array(px), ratio=np.array(pr), kind=np.array(pk), th=np.array(pth),
               cpk=np.array(pc), nrm=np.array(pn_), topen=np.array(pt), gs=np.array(pg))
    tab["is01"] = (tab["m"] == 0) & (tab["x"] < 3.0)
    # --- damper weights: share of each mode's energy under the damper, (1,1) (kick: (0,1)) = 1
    kindd, rho_d, th_d, wid = d["damper"]
    m_, x_, kd = tab["m"], tab["x"], tab["kind"]
    if kindd == "ring":
        rs = np.linspace(rho_d, 0.985, 7)
        w = np.mean(_jn(m_[:, None], x_[:, None] * rs[None, :]) ** 2, axis=1) / tab["nrm"]
        w *= np.where(m_ == 0, 1.0, 0.5)
    else:
        # a soft absorber takes energy wherever it touches: mean of psi^2 over 15 points of the patch
        pr = wid * np.array([0.0] + [0.55] * 6 + [0.92] * 8)
        pa = np.concatenate([[0.0], np.arange(6) * (TAU / 6.0), (np.arange(8) + 0.5) * (TAU / 8.0)])
        px_, py_ = rho_d * math.cos(th_d) + pr * np.cos(pa), rho_d * math.sin(th_d) + pr * np.sin(pa)
        rp, tp = np.minimum(np.hypot(px_, py_), 0.98), np.arctan2(py_, px_)
        dm = m_[:, None] * (tp[None, :] - tab["th"][:, None])
        ang = np.where(kd[:, None] == 1, np.cos(dm), np.where(kd[:, None] == 2, np.sin(dm),
                                                              np.where(kd[:, None] == 3, math.sqrt(0.5), 1.0)))
        w = np.mean((_jn(m_[:, None], x_[:, None] * rp[None, :]) * ang) ** 2, axis=1) / tab["nrm"]
        # ... and a soft, heavy absorber rides along with the slow modes: its loss grows with frequency
        w = w * tab["ratio"] / (1.0 if fam == "kick" else r11)
    ref = w[m_ == 1][:2].mean() if (fam != "kick" and np.any(m_ == 1)) else w[0]
    tab["wd"] = w / max(float(ref), 1e-9)
    # --- nominal stroke: reference for levels, pitch glide and wire throw
    nom = _stroke(tab, f0, _NOM_RHO[fam], math.pi, 0.0, pulse, float(d["damp"]), float(d["dmax"]))
    tab["nom"], tab["nom_pulse"] = nom, pulse
    tab["s_nom"] = float(np.sqrt(np.sum((nom["amp"] * nom["p"]) ** 2)))
    tab["e_ref"] = float(np.sum(nom["en"]))
    i_main = 0 if d["pair"] >= 1.0 else 1
    tab["acc_ref"] = float(abs(nom["vel"][i_main]) * TAU * f0)
    tab["bank"] = _body_bank(d, a, fp)
    if "wires" in d:
        tab["wu"] = _wire_units(d, tab, fp)
        _wire_cal(kit, tab, d)
    _TABLES[(kit, key)] = tab
    return tab


def _body_bank(d: dict, a: float, fp: np.random.Generator) -> dict:
    """Resonances of the drum that are not head modes: air-cavity modes (kind 0), hoop and shell
    rings (kind 1). Levels in dB within the bank; the pieces set the bank's level."""
    f, lv, t6, kd = [], [], [], []
    length = 0.0254 * float(d["depth"])
    tcav = 0.035 + 0.14 * a
    for jp, lvl in ((1.8412, 0.0), (3.0542, -3.0), (3.8317, -5.0)):
        f.append(jp * _C_AIR / (TAU * a)); lv.append(lvl); t6.append(tcav); kd.append(0)
    f.append((0.75 if d["shell"] == "stave" else 0.5) * _C_AIR / length)
    lv.append(-4.0); t6.append(0.8 * tcav); kd.append(0)
    if d["hoop"] > 0.0:
        tring = {"metal": 0.26, "brass": 0.32, "wood": 0.15}.get(d["shell"], 0.15)
        for rt, lvl in ((1.0, -20.0), (2.83, 0.0), (5.42, -1.0), (8.77, -5.0), (12.9, -10.0), (3.9, -6.0), (6.9, -7.0)):
            f.append(float(d["hoop"]) * rt * (1.0 + 0.02 * float(fp.standard_normal())))
            lv.append(lvl + 1.5 * float(fp.standard_normal())); t6.append(tring * rt ** -0.35); kd.append(1)
    return dict(f=np.array(f), lv=np.array(lv), t60=np.array(t6), kind=np.array(kd))


def _wire_units(d: dict, tab: dict, fp: np.random.Generator) -> dict:
    """Snare wires as K segments of strand along the wire strip (a diameter of the snare head):
    position s, resonance, preload g (in units of the nominal ff stroke's head acceleration),
    restitution, plus the snare head's own ring modes that keep the rattle alive."""
    w = d["wires"]
    kk = min(24, 15 + int(w["strands"]) // 5)
    idx = np.argsort(tab["ratio"])[:10]
    m, x, kind, tht = tab["m"][idx], tab["x"][idx], tab["kind"][idx], tab["th"][idx]
    s = np.clip(np.linspace(-0.93, 0.93, kk) + (0.93 / kk) * fp.uniform(-0.6, 0.6, kk), -0.95, 0.95)
    th_k = np.where(s < 0.0, -0.5 * math.pi, 0.5 * math.pi)       # the strip lies across the mic axis
    a_s = np.abs(s)
    rad = _jn(m[None, :], x[None, :] * a_s[:, None])
    dm = m[None, :] * (th_k[:, None] - tht[None, :])
    ang = np.where(kind[None, :] == 1, np.cos(dm), np.where(kind[None, :] == 2, np.sin(dm),
                                                           np.where(kind[None, :] == 3, np.cos(dm), 1.0)))
    # how much of each batter mode arrives at the snare head (through the air and the shell); the two
    # (0,1) modes arrive in antiphase and cancel at t = 0: the snare head starts from rest
    trans = np.where(m == 0, 0.3, np.where(m == 1, 0.18, np.where(m == 2, 0.12, 0.08)))
    i01 = np.nonzero(tab["is01"][idx])[0]
    gl, gu = d["split"]
    trans[i01[0]] = 1.0
    trans[i01[1]] = -gl / gu
    tight = float(w["tight"])
    # a strand is a string fixed at both end plates: stiffer and held harder towards its ends
    fw = (34.0 + 44.0 * tight) * np.exp(0.12 * fp.standard_normal(kk))
    feff = np.minimum(fw / np.maximum(1.0 - a_s, 0.1), 420.0)
    g = (0.10 + 0.25 * tight) * 10.0 ** (-1.8 * fp.permutation(kk) / (kk - 1.0)) * (1.0 + 1.5 * a_s ** 2)
    rest = np.clip(0.5 + 0.07 * fp.standard_normal(kk), 0.2, 0.8)
    # the thin snare head's own (1,1), (2,1), (0,2): set going through the air, out of reach of a
    # damper on the batter head, T60 0.2 s (tight wires lie heavier on it) to 0.45 s; they carry the
    # rattle once the (0,1) pair has died (level re the batter's (0,1): the thin head moves easily)
    sn_ratio = float(d["pair"]) * 0.78 * np.array([1.53, 2.20, 2.40]) * (1.0 + 0.03 * fp.standard_normal(3))
    al = float(fp.uniform(0.0, math.pi))
    sn_shape = np.stack([_jn(1, 3.8317 * a_s) / 0.5819 * np.sign(s) * math.cos(al),
                         _jn(2, 5.1356 * a_s) / 0.4865 * math.cos(2.0 * al), _jn(0, 5.5201 * a_s)], axis=1)
    sn_t60 = (0.56 - 0.45 * tight) * np.array([1.0, 0.8, 0.6]) * np.exp(0.1 * fp.standard_normal(3))
    rip = (1.8 * float(fp.standard_normal()), float(fp.uniform(0.0, TAU)), 1.2 * float(fp.standard_normal()),
           float(fp.uniform(0.0, TAU)))                           # the wire set's own +-2.5 dB colour
    return dict(idx=idx, shape=rad * ang, trans=trans, ww=(TAU * feff) ** 2, g=g, rest=rest, rip=rip,
                sn_ratio=sn_ratio, sn_shape=sn_shape, sn_t60=sn_t60, sn_amp=np.array([0.56, 0.40, 0.32]),
                phi=1.0, gain=1.0)


def _stroke(tab: dict, f0: float, rho: float, th_s: float, patch: float, pulse: tuple, damp: float, dmax: float,
            jit: np.ndarray | None = None, extra: np.ndarray | float = 0.0, stay: float = 0.0) -> dict:
    """Partial amplitudes, phases and decay times of one stroke at (rho, th_s) on the head.

    Mode (m,n) is driven by its shape at the strike point, J_m(x_mn rho) cos m(th - axis), averaged
    over the contact patch (factor 2 J_1(k w) / (k w)), divided by its modal mass; its sound
    pressure is omega * pickup * that velocity (pressure ~ acceleration). ``extra`` adds loss (1/s)
    per partial; ``stay`` is the loss added by a hand that stays where it struck.
    """
    m, x, kind, tht = tab["m"], tab["x"], tab["kind"], tab["th"]
    rad = _jn(m, x * rho)
    if patch > 0.0:
        rad = rad * _jinc(x * patch)
    dm = m * (th_s - tht)
    exc = np.where(kind == 1, np.cos(dm), np.where(kind == 2, np.sin(dm), 1.0))
    dmm = -m * tht                                        # microphone at azimuth 0
    pick = np.where(kind == 1, np.cos(dmm), np.where(kind == 2, np.sin(dmm), np.where(kind == 3, np.cos(m * th_s), 1.0)))
    vel = rad * exc / tab["nrm"] * tab["gs"]              # modal velocity per unit impulse
    c = vel * pick * tab["cpk"]
    f = f0 * tab["ratio"]
    loss = 1.0 / tab["topen"] + dmax * damp * damp * tab["wd"] + extra
    if stay > 0.0:
        sh = (rad * exc) ** 2 / tab["nrm"]
        loss = loss + stay * np.minimum(sh / max(float(sh[tab["is01"]].max()), 1e-12), 3.0)
    t60 = 1.0 / loss
    if jit is not None:
        f = f * (1.0 + 0.0006 * jit[0])
        c = c * np.exp(0.10 * jit[1])
        t60 = t60 * np.exp(0.05 * jit[2])
    p = np.abs(_pulse_ft(f, *pulse))
    amp = np.where(f < 0.42 * _SR_LO, TAU * f * np.abs(c), 0.0)   # (extreme tune: nothing above 6.7 kHz)
    return dict(f=f, amp=amp, ph=np.angle(c), t60=t60, direct=float(np.sum(c.real)),
                en=(rad * exc * tab["gs"] * p) ** 2 / tab["nrm"], vel=vel * p, p=p)


# ----------------------------------------------------------------------------- synthesis helpers

def _partials(f: np.ndarray, amp: np.ndarray, ph: np.ndarray, t60: np.ndarray, n: int, sr: int,
              warp: np.ndarray | None = None, floor_db: float = 90.0) -> np.ndarray:
    """sum_i amp_i sin(2 pi f_i w(t) + ph_i) exp(-6.9 t / t60_i); each partial is only computed
    until it is ``floor_db`` below the strongest one's start. ``warp`` is the (common) warped time."""
    out = np.zeros(n)
    if len(f) == 0 or n <= 0:
        return out
    amp = np.asarray(amp, dtype=np.float64)
    amax = float(np.max(np.abs(amp)))
    if amax <= 0.0:
        return out
    dyn = floor_db + 20.0 * np.log10(np.abs(amp) / amax + 1e-12)
    ok = dyn > 0.0
    f, amp, ph, t60, dyn = f[ok], amp[ok], ph[ok], t60[ok], dyn[ok]
    ln = np.minimum(n, (t60 * dyn * (sr / 60.0)).astype(np.int64) + 2)
    order = np.argsort(ln)
    t = np.arange(n) / sr
    w = t if warp is None else warp
    for a in range(0, len(order), 6):
        idx = order[a:a + 6]
        mm = int(ln[idx].max())
        arg = np.outer(TAU * f[idx], w[:mm])
        arg += ph[idx, None]
        env = np.exp(np.outer(-LN1000 / t60[idx], t[:mm]))
        env *= np.sin(arg)
        out[:mm] += amp[idx] @ env
    return out


def _upsample3(spec_lo: np.ndarray, nfft_lo: int) -> np.ndarray:
    """Band-limited x3 interpolation of a low-rate spectrum (rfft bins) -> time signal at 48 kHz."""
    big = np.zeros(3 * nfft_lo // 2 + 1, dtype=np.complex128)
    k = len(spec_lo) - 1
    big[:k] = spec_lo[:k]
    k0 = int(0.72 * k)                                    # fade 5.8 -> 8 kHz: no spectral edge at the old Nyquist
    big[k0:k] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(k - k0) / (k - k0))
    return np.fft.irfft(big, 3 * nfft_lo) * 3.0


def _head(tab: dict, st: dict, pulse: tuple, glide: float, amp: float, nl: tuple, n: int,
          hp: float = 8.0, hp2: float = 0.0) -> np.ndarray:
    """Head sound of one stroke at 48 kHz, in units of the nominal stroke's modal level.

    head(t) = D F(t) - F * sum_i amp_i sin(2 pi f_i w(t) + ph_i) e^(-t/tau_i): the direct radiation of
    the struck patch (force pulse F, D = sum of the modal pickup coefficients, which makes the sum
    free of DC) and the modes it leaves ringing. w(t) is time warped by tension modulation:
    every mode is sharp by sqrt(1 + g A^2 E(t)), E = remaining vibration energy of the head.
    """
    n_lo = (n + 2) // 3
    t_lo = np.arange(n_lo) / _SR_LO
    en, t60 = st["en"], st["t60"]
    top = np.argsort(-en)[:6]
    e = (en[top, None] * np.exp(np.outer(-2.0 * LN1000 / t60[top], t_lo))).sum(axis=0) / tab["e_ref"]
    s = np.sqrt(1.0 + glide * amp * amp * e)
    warp = (np.cumsum(s) - s) / _SR_LO
    y = _partials(st["f"], st["amp"], st["ph"], t60, n_lo, _SR_LO, warp)
    nfft = fast_len(n_lo + 256)
    fl = np.fft.rfftfreq(nfft, 1.0 / _SR_LO)
    spec = (st["direct"] * _SR_LO - np.fft.rfft(y, nfft)) * _pulse_ft(fl, *pulse)
    k2, k3 = nl
    if k2 or k3:
        # the head is a slightly asymmetric, hardening spring: a few per cent of 2nd / 3rd harmonic
        # that grow with amplitude (strongest at the onset)
        u = np.fft.irfft(spec, nfft) / (2.0 * tab["s_nom"])
        u = u + (k2 * amp) * u * u + (k3 * amp * amp) * u * u * u
        spec = np.fft.rfft(u) * (2.0 * tab["s_nom"])
    # below its lowest mode a drum is a dipole (the back of the head radiates in antiphase): 6 dB/oct
    # below ``hp``; a hand or stick that stays on the head holds it, which radiates nothing (``hp2``)
    spec *= 1j * fl / (1j * fl + hp)
    if hp2 > 0.0:
        spec *= (1j * fl / (1j * fl + hp2)) ** 2
    return _upsample3(spec, nfft)[:n] / tab["s_nom"]


def _ring(f, amp, t60, n: int, pulse: tuple) -> np.ndarray:
    """Body partials (shell, hoop, cavity, stick) set ringing by a contact pulse: decaying sines at
    16 kHz convolved with the pulse (``amp`` is the level after the pulse; nulls of the pulse's
    spectrum stay nulls), x3. Returns at most ``n`` samples."""
    f = np.asarray(f, dtype=np.float64)
    amp = np.asarray(amp, dtype=np.float64)
    t60 = np.asarray(t60, dtype=np.float64)
    ok = (f > 20.0) & (f < 0.44 * _SR_LO) & (amp != 0.0)
    if n <= 0 or not np.any(ok):
        return np.zeros(max(n, 0))
    f, amp, t60 = f[ok], amp[ok], t60[ok]
    n_lo = min((n + 2) // 3, int(float(t60.max()) * 1.5 * _SR_LO) + 64)
    pm = np.maximum(np.abs(_pulse_ft(f, *pulse)), 0.03)
    y = _partials(f, amp / pm, np.zeros(len(f)), t60, n_lo, _SR_LO, None, 80.0)
    nfft = fast_len(n_lo + 128)
    fl = np.fft.rfftfreq(nfft, 1.0 / _SR_LO)
    spec = np.fft.rfft(y, nfft) * _pulse_ft(fl, *pulse)
    spec *= (1j * fl / (1j * fl + 0.4 * float(f.min()))) ** 2     # a vibrating body radiates no thump
    return _upsample3(spec, nfft)[: min(n, 3 * n_lo)]


def _dense(rng: np.random.Generator, pulse: tuple, f_lo: float, t60_lo: float, t60_hi: float,
           f_top: float = 11000.0) -> np.ndarray:
    """The modes above the discrete ones (hundreds, too dense to hear apart) struck by the pulse:
    Gaussian noise in three bands above ``f_lo`` whose T60 falls from ``t60_lo`` to ``t60_hi`` at
    8 kHz, convolved with the force pulse (smooth onset, the pulse's spectrum). Peak-normalised."""
    n = int(SR * (1.5 * t60_lo + 2.0 * pulse[0])) + 96
    nfft = fast_len(n + 480)                               # the last 10 ms hold the filters' pre-ringing
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    sp = np.fft.rfft(rng.standard_normal(nfft))
    lf = np.log2(np.maximum(f, 1.0) / f_lo)
    lt = math.log2(8000.0 / f_lo)
    t = np.arange(nfft) / SR
    acc = np.zeros(nfft)
    edges = (-0.5, 1.0, 2.1, 9.0)                          # octaves above f_lo
    for b in range(3):
        up = np.clip((lf - edges[b]) / 0.8 + 0.5, 0.0, 1.0)
        dn = np.clip((edges[b + 1] - lf) / 0.8 + 0.5, 0.0, 1.0)
        mask = np.sin(0.5 * np.pi * up) * np.sin(0.5 * np.pi * dn)
        oc = min(lt, (0.3, 1.5, 2.8)[b])
        t60 = t60_lo * (t60_hi / t60_lo) ** (oc / lt)
        acc += np.fft.irfft(sp * mask, nfft) * np.exp(-LN1000 / t60 * t)
    # (the low cut again: the envelopes' skirts must not be lifted by the pulse's low-pass shape)
    h = _pulse_ft(f, *pulse) / (1.0 + (f / f_top) ** 4) * np.sin(0.5 * np.pi * np.clip((lf - edges[0]) / 0.8 + 0.5, 0.0, 1.0)) ** 2
    y = np.fft.irfft(np.fft.rfft(acc) * h, nfft)[:n]
    y[-64:] *= np.linspace(1.0, 0.0, 64)
    return y / (float(np.max(np.abs(y))) + 1e-30)


def _add(y: np.ndarray, x: np.ndarray, gain: float = 1.0, at: int = 0) -> None:
    m = min(len(x), len(y) - at)
    if m > 0:
        y[at:at + m] += gain * x[:m]


# ----------------------------------------------------------------------------- snare wires

def _onepole(x: np.ndarray, a: float) -> np.ndarray:
    """y[n] = a y[n-1] + x[n] without a Python loop: a^n cumsum(x a^-n), in blocks (float range)."""
    n = len(x)
    y = np.empty(n)
    blk = max(16, int(300.0 / max(-math.log(a), 1e-9)))
    carry = 0.0
    for s0 in range(0, n, blk):
        seg = x[s0:s0 + blk]
        pw = a ** np.arange(1, len(seg) + 1)
        yy = pw * (carry + np.cumsum(seg / pw))
        y[s0:s0 + blk] = yy
        carry = float(yy[-1])
    return y


def _wires(tab: dict, w: dict, st: dict, amp: float, tc: float, n: int, rng: np.random.Generator,
           f0: float, slam: float = 1.0, stats: dict | None = None) -> np.ndarray | None:
    """Snare-wire sound of one stroke (before the kit's level): an ensemble of bouncing strands.

    Segment k lies on the snare head (displacement d_k(t): the ten lowest modes of the stroke as they
    arrive below, plus the snare head's own ring) with preload g_k and spring ww_k. Three things
    make noise: (1) the first outward swing of the head slams into the coil turns that hover just
    above it (exponential gap distribution: the further the head travels the more turns it meets,
    each at the head's speed of that moment); (2) a segment leaves when the head pulls away faster
    than it can follow (d'' + ww d < -g), flies (x'' = -g - ww x) and slaps back with relative speed
    v_r and restitution ~0.5; (3) segments pressed on are shaken by the head's acceleration.
    Every event radiates energy ~ v_r^2: the first slam as a click (1.1 ms) and the turns it struck
    bouncing to rest (4 ms), the later slaps mostly as the ring of the snare head's dense upper
    modes (1.6-4 ms by band) and a shiver of the strands themselves (9 ms). ``stats`` (calibration):
    only the peaks of the two envelopes are computed.
    """
    wu = tab["wu"]
    idx = wu["idx"]
    up = SR // _SR_CT
    nct = max(64, min(n // up, int(0.42 * _SR_CT)))
    dt = 1.0 / _SR_CT
    t = np.arange(nct) * dt
    tt = np.maximum(t - 0.5 * tc, 0.0)
    on = t >= 0.5 * tc
    om = TAU * st["f"][idx]
    env = np.exp(np.outer(-LN1000 / st["t60"][idx], tt)) * on
    ph = np.outer(om, tt)
    sn, cs = np.sin(ph) * env, np.cos(ph) * env
    wk = wu["shape"] * (st["vel"][idx] * wu["trans"] * (amp / tab["acc_ref"]))[None, :]
    pos, vel, acc = (wk / om) @ sn, wk @ cs, -(wk * om) @ sn
    # the snare head's own modes: driven through the air (velocity ~ sin), damped by the strands
    # that stay on the head when the stroke is soft
    i_lo = int(np.nonzero(tab["is01"])[0][0])
    om_ref = TAU * float(st["f"][i_lo])
    v_ref = abs(float(st["vel"][i_lo])) * amp / tab["acc_ref"]
    om_s = TAU * f0 * wu["sn_ratio"]
    lying = 1.0 + 1.5 * max(0.0, 1.0 - amp / 0.3)
    env_s = np.exp(np.outer(-LN1000 * lying / wu["sn_t60"], tt)) * on
    ph_s = np.outer(om_s, tt)
    ws = wu["sn_shape"] * (wu["sn_amp"] * v_ref * np.exp(0.25 * rng.standard_normal(3)))[None, :]
    pos += -(ws / om_s) @ (np.cos(ph_s) * env_s - env_s)
    vel += ws @ (np.sin(ph_s) * env_s)
    acc += (ws * om_s) @ (np.cos(ph_s) * env_s)
    kk = len(wu["g"])
    gk = wu["g"] * np.exp(0.12 * rng.standard_normal(kk))
    liftm = (acc + wu["ww"][:, None] * pos) < -gk[:, None]
    ev_i, ev_j, fl_k, fl_a, fl_b = [], [], [], [], []
    for k in range(kk):
        li = np.nonzero(liftm[k])[0].tolist()
        if not li:
            continue
        gdt, wdt, rest = float(gk[k]) * dt, float(wu["ww"][k]) * dt, float(wu["rest"][k])
        pk, vk, lk = pos[k].tolist(), vel[k].tolist(), liftm[k].tolist()
        q, nli, i = 0, len(li), li[0]
        while True:
            i0 = i
            x, v = pk[i], vk[i]
            i += 1
            while i < nct:
                v -= gdt + wdt * x
                x += v * dt
                p = pk[i]
                if x <= p:
                    vr = vk[i] - v
                    x = p
                    if vr > 0.0:
                        ev_i.append(i)
                        ev_j.append(vr)
                        v = vk[i] + rest * vr
                        if rest * vr < 1.5 * gdt and not lk[i]:
                            break
                    else:
                        v = vk[i]
                        if not lk[i]:
                            break
                i += 1
            fl_k.append(k)
            fl_a.append(i0)
            fl_b.append(min(i, nct))
            if i >= nct:
                break
            q = bisect.bisect_right(li, i, q)
            if q >= nli:
                break
            i = li[q]
    pw = np.zeros(nct)
    if ev_i:
        pw = np.bincount(np.asarray(ev_i), weights=(np.asarray(ev_j) * om_ref) ** 2, minlength=nct)[:nct] / kk
    # (3) segments in contact, pushed harder than half their preload
    contact = np.ones((kk, nct))
    if fl_k:
        dd = np.zeros((kk, nct + 1))
        np.add.at(dd, (np.asarray(fl_k), np.asarray(fl_a)), 1.0)
        np.add.at(dd, (np.asarray(fl_k), np.asarray(fl_b)), -1.0)
        contact = (np.cumsum(dd, axis=1)[:, :nct] < 0.5).astype(np.float64)
    pw += (0.10 / kk) * ((np.maximum(acc - 0.5 * gk[:, None], 0.0) * contact) ** 2).sum(axis=0)
    # (1) first slam: share of the hovering turns met so far = 1 - exp(-(largest excursion) / gap)
    met = 1.0 - np.exp(-np.maximum.accumulate(np.maximum(pos, 0.0), axis=1) * (om_ref ** 2 / _GAP))
    sl = (np.diff(met, axis=1, prepend=0.0) * (np.maximum(vel, 0.0) * om_ref) ** 2).sum(axis=0) * (slam * wu["phi"] / kk)
    sus = float(w["sustain"])
    a_k, a_b = math.exp(-dt / 0.0011), math.exp(-dt / (0.004 * sus))
    a_c, a9 = math.exp(-dt / 0.0007), math.exp(-dt / (0.009 * sus))
    e_sl = 0.4 * (1.0 - a_k) * _onepole(sl, a_k) + 0.6 * (1.0 - a_b) * _onepole(sl, a_b)
    e_pw = 0.10 * (1.0 - a_c) * _onepole(pw, a_c) + 0.4 * (1.0 - a9) * _onepole(pw, a9)
    if stats is not None:
        a = math.exp(-dt / (0.0025 * sus))
        stats["slam"] = float(e_sl.max())
        stats["rest"] = float((e_pw + 0.90 * (1.0 - a) * _onepole(pw, a)).max())
        return None
    n_w = nct * up
    t48 = np.arange(n_w) / float(up)
    grid = np.arange(nct)
    envs = []
    for tau in (0.0040, 0.0025, 0.0016):
        a = math.exp(-dt / (tau * sus))
        e2 = e_sl + e_pw + 0.90 * (1.0 - a) * _onepole(pw, a)
        envs.append(np.sqrt(np.interp(t48, grid, np.maximum(e2, 0.0))))
    # colour (the snare head set ringing by the slaps): third-octave level falling by ``tilt`` (1.2) dB per
    # octave below ``color`` (-4.5 dB at 500 Hz, -3 dB at 1 kHz, -1.5 dB at 2 kHz: the rattle is as broad as
    # the head's own mids), maximum at ``color``, -2 dB one octave above it, then 9 dB/oct; nothing below 300 Hz
    nfft = fast_len(n_w + 256)
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    col = float(w["color"])
    fn = np.maximum(f, 1.0)
    lg = np.log2(fn / col)
    rip = wu["rip"]
    lvl = np.where(lg < 0.0, float(w.get("tilt", 1.2)) * lg * (1.0 - 0.08 * lg), -1.6 * lg * lg)
    lvl += rip[0] * np.cos(2.1 * lg + rip[1]) + rip[2] * np.cos(4.7 * lg + rip[3])
    hc = 10.0 ** ((lvl - 10.0 * np.log10(fn / col)) / 20.0)
    hc *= (fn / 300.0) ** 2 / np.sqrt(1.0 + (fn / 300.0) ** 4)
    hc /= np.sqrt(1.0 + (fn / 9500.0) ** 3) * (1.0 + (fn / 17000.0) ** 6)
    sp = np.fft.rfft(rng.standard_normal(nfft)) * hc
    x1 = np.clip(np.log2(fn / 1500.0) + 0.5, 0.0, 1.0)
    x2 = np.clip(np.log2(fn / 4500.0) + 0.5, 0.0, 1.0)
    bands = (np.cos(0.5 * np.pi * x1), np.sin(0.5 * np.pi * x1) * np.cos(0.5 * np.pi * x2),
             np.sin(0.5 * np.pi * x1) * np.sin(0.5 * np.pi * x2))
    out = np.zeros(n_w)
    for band, e in zip(bands, envs):
        out += np.fft.irfft(sp * band, nfft)[:n_w] * e
    return out


def _wire_cal(kit: str, tab: dict, d: dict) -> None:
    """The two free constants of the wire model, fixed on the nominal ff stroke: the weight of the
    first slam (its envelope peaks 4.5 dB above the strongest later slap: mean of ff and mf draws) and the
    gain that puts the wires ``level`` dB (energy) above the head sound."""
    wu, nom = tab["wu"], tab["nom"]
    tc, nw, lg = tab["nom_pulse"][0], int(0.45 * SR), 0.0
    for i, amp in enumerate((1.0, 0.4, 1.0, 0.4)):
        stats: dict = {}
        _wires(tab, d["wires"], nom, amp, tc, nw, rng_for("kit.wirecal", kit, i), float(d["f0"]), 1.0, stats)
        lg += 0.25 * math.log(max(stats["rest"], 1e-30) / max(stats["slam"], 1e-30))
    wu["phi"] = float(db2lin(_SLAM_DB)) ** 2 * math.exp(lg)
    raw = _wires(tab, d["wires"], nom, 1.0, tc, nw, rng_for("kit.wirecal", kit), float(d["f0"]))
    e_w = float(np.sum(raw * raw))
    e_h = SR * float(np.sum((nom["amp"] * nom["p"]) ** 2 * nom["t60"])) / (4.0 * LN1000) / tab["s_nom"] ** 2
    wu["gain"] = math.sqrt(e_h / max(e_w, 1e-30)) * float(db2lin(d["wires"]["level"]))


# ----------------------------------------------------------------------------- the pieces

def _stick_modes(d: dict, hand: int, v: float, level_db: float, t60s=(0.018, 0.014, 0.011, 0.009),
                 lv=(0.0, -2.0, -5.0, -9.0)) -> tuple:
    """Free-free bending modes of a hickory stick held at its node: f * (1, 2.42, 4.0, 6.05)."""
    f = float(d["stick"]["f"]) * (1.03 if hand else 1.0) * np.array([1.0, 2.42, 4.0, 6.05])
    amp = db2lin(level_db + np.array(lv)) * v ** (0.15 * np.log2(f / f[0]))
    return f, amp, np.array(t60s)


def _snare_hit(kit: str, piece: str, d: dict, v: float, hand: int, r: np.random.Generator, f0: float,
               dmp: float) -> np.ndarray:
    tab = _table(kit, "snare")
    z = r.standard_normal(8)
    a = v ** _VEL_EXP
    ghost = min(1.0, max(0.0, (0.42 - v) / 0.2))          # 1 below vel 0.22, 0 above 0.42
    rim, cross = piece == "rimshot", piece == "sidestick"
    if cross:
        rho, dmp = 0.55 + 0.03 * z[0], max(dmp, 0.85)     # the butt of the stick and the palm rest on the head
    elif rim:
        rho = abs(0.30 + 0.06 * z[0])
    else:
        rho = abs(0.12 + 0.23 * ghost + (0.03 if hand else 0.0) + 0.05 * (1.0 + ghost) * z[0])
    rho = min(rho, 0.8)
    th_s = math.pi + (0.35 if hand else -0.35) + 0.4 * z[1]
    tc = 0.001 * d["tc"] * v ** -0.33 * (d["f0"] / f0) ** 0.7 * math.exp(0.05 * z[2])
    pulse = (tc, min(0.6, d["hard"] * (0.6 + 0.6 * v)), _HARD * v ** 0.21)
    jit = r.standard_normal((3, len(tab["m"])))
    # wires that are not thrown off stay on the snare head and damp the (0,1) pair
    extra = max(0.0, 1.0 - a / 0.3) * np.where(tab["is01"], 7.0, np.where(tab["ratio"] < 3.4, 4.0, 2.0))
    a_head = a * (0.14 if cross else 1.0)
    st = _stroke(tab, f0, rho, th_s, 0.02, pulse, dmp, d["dmax"], jit, extra)
    big = st["amp"] * st["p"]
    t_long = float(st["t60"][big > 0.05 * big.max()].max())
    n = int(SR * min(1.2, max(1.15 * t_long + 0.14, 0.44)))      # (the wires may outlast a dead head)
    y = a_head * _head(tab, st, pulse, d["glide"], a_head, d["nl"], n, 0.3 * f0, 0.6 * f0 if cross else 0.0)
    bank = tab["bank"]
    stick_lv = d["stick"]["level"]
    if not cross:
        _add(y, _dense(r, pulse, d["fmax"], 0.055, 0.012), a * v ** 0.4 * db2lin(d["hf"]))
        _add(y, _dense(r, (0.0003 * v ** -0.2, 0.3, _HARD), 2200.0, 0.010, 0.005), a * v ** 0.3 * db2lin(d["tick"]))
        tip = (pulse[0] * pulse[2], 0.0, _HARD)           # the stick answers the first touch
        _add(y, _ring(*_stick_modes(d, hand, v, stick_lv), n, tip), a ** 0.85)
        _add(y, _ring(bank["f"], db2lin(d["body"] + bank["lv"]), bank["t60"] * (1.0 - 0.5 * dmp), n, pulse), a)
    slam, wlev = 1.0, 1.0
    if rim or cross:
        # shaft on the hoop: a steel-on-wood contact of ~0.45 ms, 0-0.4 ms away from the tip
        at = int(SR * 0.0004 * abs(z[3])) if rim else 0
        rp = ((0.00045 if rim else 0.00055) * v ** -0.2 * math.exp(0.06 * z[4]), 0.3, _HARD)
        hoop = bank["kind"] == 1
        lvl = np.where(hoop, d["body"] + (19.0 if rim else 5.0), d["body"] + (7.0 if rim else 6.0)) + bank["lv"]
        t6 = bank["t60"] * np.where(hoop, (1.0 - 0.5 * dmp) if rim else 0.4, 1.0)
        _add(y, _ring(bank["f"], db2lin(lvl), t6, n, rp), a, at)
        if rim:
            _add(y, _ring(*_stick_modes(d, hand, v, stick_lv + 12.0), n, rp), a, at)
            _add(y, _dense(r, rp, 2000.0, 0.020, 0.009), a, at)
            slam = 2.2                                    # the hoop's shock reaches the snare side too
        else:
            f, am, t6 = _stick_modes(d, hand, v, 0.0, (0.050, 0.034, 0.022, 0.015), (-8.0, 0.0, -1.0, -5.0))
            _add(y, _ring(f, am, t6, n, rp), a)
            _add(y, _dense(r, rp, 2500.0, 0.016, 0.008), a * db2lin(-6.0))
            slam, wlev = 0.5, float(db2lin(-8.0))      # the hand lies on the head
    wr = _wires(tab, d["wires"], st, a_head, tc, n, r, f0, slam) * (wlev * tab["wu"]["gain"])
    _add(y, wr, 1.0, 40)                                  # 0.8 ms: through the drum and round the shell
    return y


def _kick_hit(kit: str, piece: str, d: dict, v: float, hand: int, r: np.random.Generator, f0: float,
              dmp: float) -> np.ndarray:
    tab = _table(kit, "kick")
    z = r.standard_normal(8)
    a = v ** _VEL_EXP
    rho = min(0.5, abs(0.07 + 0.035 * z[0]))
    th_s = 0.5 * math.pi + 0.6 * z[1]
    tc = 0.001 * d["tc"] * v ** -0.25 * (d["f0"] / f0) ** 0.5 * math.exp(0.04 * z[2])
    pulse = (tc, min(0.6, d["hard"] * (0.5 + 0.7 * v)), _HARD)
    jit = r.standard_normal((3, len(tab["m"])))
    st = _stroke(tab, f0, rho, th_s, d["beater"] / tab["a"], pulse, dmp, d["dmax"], jit)
    n = int(SR * min(2.2, 1.15 * float(st["t60"][tab["is01"]].max()) + 0.15))
    y = a * _head(tab, st, pulse, d["glide"], a, d["nl"], n, 0.3 * f0)
    # the batter's dense upper modes: the "knock" above the discrete ones, killed quickly by the damper
    _add(y, _dense(r, pulse, d["fmax"], 0.07 * (1.25 - dmp), 0.012), a * db2lin(d["hf"]))
    # felt on mylar: the first touch as a 0.6 ms tick of 1.5-6 kHz
    cp = (0.0006 * v ** -0.3 * math.exp(0.08 * z[3]), 0.5, _HARD)
    _add(y, _dense(r, cp, 1500.0, 0.030, 0.014, 7500.0), a * v ** 0.3 * 1.6 * db2lin(d["click"]))
    # the shell's "box": cavity modes, swallowed by whatever lies inside the drum
    bank = tab["bank"]
    _add(y, _ring(bank["f"], db2lin(d["body"] - 14.0 * dmp + bank["lv"]), bank["t60"] * (1.25 - dmp), n, pulse), a)
    return y


def _tom_hit(kit: str, piece: str, d: dict, v: float, hand: int, r: np.random.Generator, f0: float,
             dmp: float) -> np.ndarray:
    tab = _table(kit, piece)
    z = r.standard_normal(8)
    a = v ** _VEL_EXP
    rho = min(0.8, abs(0.13 + (0.03 if hand else 0.0) + 0.05 * z[0]))
    th_s = math.pi + (0.35 if hand else -0.35) + 0.4 * z[1]
    tc = 0.001 * d["tc"] * v ** -0.33 * (d["f0"] / f0) ** 0.7 * math.exp(0.05 * z[2])
    pulse = (tc, min(0.6, d["hard"] * (0.6 + 0.6 * v)), _HARD * v ** 0.21)
    jit = r.standard_normal((3, len(tab["m"])))
    st = _stroke(tab, f0, rho, th_s, 0.02, pulse, dmp, d["dmax"], jit)
    n = int(SR * min(2.6, 1.15 * float(st["t60"][tab["is01"]].max()) + 0.15))
    y = a * _head(tab, st, pulse, d["glide"], a, d["nl"], n, 0.3 * f0)
    _add(y, _dense(r, pulse, d["fmax"], 0.06, 0.012), a * v ** 0.4 * db2lin(d["hf"]))
    _add(y, _dense(r, (0.0003 * v ** -0.2, 0.3, _HARD), 2200.0, 0.010, 0.005), a * v ** 0.3 * db2lin(d["tick"]))
    tip = (pulse[0] * pulse[2], 0.0, _HARD)
    _add(y, _ring(*_stick_modes(d, hand, v, d["stick"]["level"]), n, tip), a ** 0.85)
    bank = tab["bank"]
    _add(y, _ring(bank["f"], db2lin(d["body"] + bank["lv"]), bank["t60"] * (1.0 - 0.5 * dmp), n, pulse), a)
    return y


def _conga_hit(kit: str, piece: str, d: dict, v: float, hand: int, r: np.random.Generator, f0: float,
               dmp: float, slap: bool) -> np.ndarray:
    tab = _table(kit, piece)
    z = r.standard_normal(8)
    a = v ** _VEL_EXP
    touch = min(1.0, max(0.0, (0.3 - v) / 0.08))          # below vel 0.3 the hand stays on the skin
    if slap:                                              # fingertips whip the skin and stay on it
        rho, patch, tc0, hard, stay, hf = 0.56 + 0.04 * z[0], 0.07, 1.9, 0.45, 30.0, d["hf"] + 9.0
    else:                                                 # open tone: four fingers bounce off near the edge
        rho, patch, tc0, hard = 0.66 + 0.035 * z[0] - 0.14 * touch, 0.15 + 0.12 * touch, d["tc"], d["hard"]
        stay, hf = 30.0 * touch, d["hf"]
    rho = min(0.85, max(0.1, rho))
    th_s = math.pi + (0.5 if hand else -0.5) + 0.3 * z[1]
    tc = 0.001 * tc0 * v ** -0.3 * (d["f0"] / f0) ** 0.5 * math.exp(0.05 * z[2])
    pulse = (tc, min(0.7, hard * (0.6 + 0.6 * v)), _HARD)
    jit = r.standard_normal((3, len(tab["m"])))
    st = _stroke(tab, f0, rho, th_s, patch, pulse, dmp, d["dmax"], jit, 0.0, stay)
    big = st["amp"] * st["p"]
    n = int(SR * min(1.6, 1.15 * float(st["t60"][big > 0.05 * big.max()].max()) + 0.12))
    y = a * _head(tab, st, pulse, d["glide"], a, d["nl"], n, 0.3 * f0, 0.4 * f0 * min(1.0, stay / 30.0))
    _add(y, _dense(r, pulse, d["fmax"], 0.03, 0.008), a * db2lin(hf))
    bank = tab["bank"]
    _add(y, _ring(bank["f"], db2lin(d["body"] + (6.0 if slap else 0.0) + bank["lv"]), bank["t60"], n, pulse), a)
    return y


# ----------------------------------------------------------------------------- public API

def _num(x, default: float, lo: float, hi: float) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return min(hi, max(lo, x))


def _metal(kit: str, piece: str, vel: float, var: int, seed: int, tune: float, damp) -> np.ndarray:
    """Metal and shaken pieces live in ``cymbals`` (imported on first use)."""
    try:
        from . import cymbals
        y = np.asarray(cymbals.hit(kit, piece, vel, var, seed, tune, damp))
        if y.ndim == 1 and y.size > 0 and bool(np.all(np.isfinite(y))):
            return to_f32(y)
    except Exception:                                     # noqa: BLE001 - a missing sibling must not break the kit
        pass
    return np.zeros(int(0.05 * SR), dtype=np.float32)


def hit(kit: str = "funk", piece: str = "snare", vel: float = 0.8, var: int = 0, seed: int = 0,
        tune: float = 0.0, damp: float | None = None) -> np.ndarray:
    """One drum hit: mono float32, dry, natural decay. ``tune`` in semitones, ``damp`` 0..1 overrides
    the kit's damping, ``var`` is the round-robin take (odd = left hand), ``seed`` a further redraw.
    Peak = -3 dBFS + 30 log10(vel) (+-0.6 dB take to take). Unknown names fall back to funk / snare."""
    kit = kit if isinstance(kit, str) and kit in KITS else "funk"
    piece = piece if isinstance(piece, str) and piece in PIECES else "snare"
    vel = _num(vel, 0.8, 0.02, 1.0)
    var = int(_num(var, 0.0, -1e9, 1e9))
    seed = int(_num(seed, 0.0, -1e15, 1e15))
    tune = _num(tune, 0.0, -24.0, 24.0)
    damp = None if damp is None else _num(damp, -1.0, 0.0, 1.0)
    if damp is not None and damp < 0.0:
        damp = None
    if piece not in _MEMBRANES:
        return _metal(kit, piece, vel, var, seed, tune, damp)
    key = _DRUM_OF[piece]
    d = KITS[kit][key]
    r = rng_for("kit.hit", kit, piece, var, seed)
    z = r.standard_normal(2)
    hand = var & 1
    # the stroke's strength wanders by +-4.5 % of vel (a left hand is the weaker one); level, contact
    # time, brightness and pitch glide all follow from it
    v = vel * (1.0 + 0.033 * float(np.clip(0.6 * z[0], -1.0, 1.0)) - (0.012 if hand else 0.0))
    f0 = float(d["f0"]) * 2.0 ** (tune / 12.0) * (1.0 + 0.0012 * float(np.clip(z[1], -2.0, 2.0)))
    dmp = float(d["damp"]) if damp is None else damp
    with np.errstate(under="ignore"):                     # decayed envelopes underflow by design
        if key == "snare":
            y = _snare_hit(kit, piece, d, v, hand, r, f0, dmp)
        elif key == "kick":
            y = _kick_hit(kit, piece, d, v, hand, r, f0, dmp)
        elif key.startswith("tom"):
            y = _tom_hit(kit, piece, d, v, hand, r, f0, dmp)
        else:
            y = _conga_hit(kit, piece, d, v, hand, r, f0, dmp, var % 3 == 2 and vel >= 0.45)
    pk = float(np.max(np.abs(y)))
    if not math.isfinite(pk) or pk <= 0.0:
        return np.zeros(int(0.05 * SR), dtype=np.float32)
    y = trim_tail(y * (float(db2lin(_PEAK_DB)) * v ** _VEL_EXP / pk), -70.0, 0.012)
    y[:8] *= np.sin(0.5 * np.pi * np.arange(8) / 8.0) ** 2        # the band-limited onset starts at exactly zero
    return to_f32(y)


# ----------------------------------------------------------------------------- sound sheet

def _sheet(outdir: str) -> None:
    """Render the labelled sound sheet: one WAV per membrane piece and velocity, and per kit one
    sheet with every piece at vel 0.25 / 0.6 / 1.0, eight round-robin backbeats and a ghost phrase."""
    import os
    import wave

    def write(name: str, x: np.ndarray) -> None:
        pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(os.path.join(outdir, name), "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(2)
            fh.setframerate(SR)
            fh.writeframes(pcm.tobytes())

    os.makedirs(outdir, exist_ok=True)
    index = [f"{'file':<18}{'t (s)':>8}  {'piece':<13}{'vel':>5} {'var':>3}  {'len s':>6} {'peak dB':>8}"]
    for kit in KITS:
        segs, pos = [], 0

        def put(piece: str, vel: float, var: int = 0, gap: float = 0.25, label: str = "") -> None:
            nonlocal pos
            y = hit(kit, piece, vel, var)
            pk = 20.0 * math.log10(float(np.max(np.abs(y))) + 1e-12)
            index.append(f"sheet_{kit + '.wav':<12}{pos / SR:8.2f}  {label or piece:<13}{vel:5.2f} {var:3d}  "
                         f"{len(y) / SR:6.2f} {pk:8.1f}")
            segs.append(np.concatenate([y, np.zeros(int(gap * SR), dtype=np.float32)]))
            pos += len(segs[-1])

        for piece in PIECES:
            for vel in (0.25, 0.6, 1.0):
                put(piece, vel)
                if piece in _MEMBRANES:
                    write(f"{kit}_{piece}_v{int(round(vel * 100)):03d}.wav", hit(kit, piece, vel))
        for var in range(8):
            put("snare", 0.9, var, 0.2, "snare rr")
        for i, vel in enumerate((0.2, 0.3, 0.16, 0.95, 0.22, 0.18, 0.28, 0.9)):
            put("snare", vel, i, 0.05, "snare ghosts")
        for var in range(6):
            put("conga_hi", 0.8, var, 0.1, "conga rr")
        write(f"sheet_{kit}.wav", np.concatenate(segs))
        print(f"sheet_{kit}.wav: {len(segs)} hits, {pos / SR:.1f} s - {KITS[kit]['desc']}")
    with open(os.path.join(outdir, "index.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(index) + "\n")
    print(f"wrote {len(KITS)} sheets, {3 * len(_MEMBRANES) * len(KITS)} single hits and index.txt to {outdir}")


if __name__ == "__main__":
    import sys

    _sheet(sys.argv[1] if len(sys.argv) > 1 else "kit_sheet")
