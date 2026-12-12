# SPDX-License-Identifier: AGPL-3.0-or-later
"""Wave Race 64-style 3D ocean heightfield, streaming marine course, and sculpted 3D meshes.

Provides:
  - `WaveField`: single-source-of-truth 4-component 2nd-order Stokes ocean swell field
    with precomputed 2048-entry float32 sin/cos LUTs (both scalar for buoys/jetskis and
    vectorized with exact analytic surface normals for the ocean ray-heightfield renderer).
  - `StreamingWaterCourse`: endless seeded forward-streaming marine slalom course with
    gently curving bay centerlines, red (pass-right) & yellow (pass-left) slalom buoys,
    floating chevron jump ramps, checkered pontoon start/finish gates, leaping dolphin pods,
    tropical palm islands, sunset harbor lighthouses & piers, and Twilight City skyscrapers.
  - Precomputed zero-allocation 3D triangle mesh templates for 4 signature girls' jetskis
    (Gemma, Neon, Kimi, Dipsy), slalom buoys, jump ramps, dolphins, gates, and landmarks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    MAT_TERRAIN,
    MAT_WATER,
    MAT_WOOD,
    hex_rgb,
)

# -----------------------------------------------------------------------------
# Precomputed 2048-entry float32 trig LUTs (< 16 KB total, ~5x faster than np.sin)
# -----------------------------------------------------------------------------
_LUT_N = 2048
_LUT_MASK = _LUT_N - 1
_LUT_SCALE = F32(_LUT_N / math.tau)
_LUT_ANG = np.linspace(0.0, math.tau, _LUT_N, endpoint=False, dtype=F32)
_SIN_LUT = np.sin(_LUT_ANG).astype(F32)
_COS_LUT = np.cos(_LUT_ANG).astype(F32)

# 4 non-commensurate directional ocean wave trains: (kx, kz, speed, base_amp, stokes_k)
# Notice: primary swells travel mostly along +Z / diagonal so jetskis slice cleanly across them!
_WAVE_TRAINS = (
    (0.056, 0.165, 2.45, 0.56, 0.26),   # bold Wave Race 64 rolling ocean swell!
    (-0.128, 0.104, 2.95, 0.30, 0.18),  # diagonal cross-swell (creates lively roll & peaks!)
    (0.215, 0.235, 3.80, 0.15, 0.12),   # medium marine chop
    (-0.340, 0.310, 4.90, 0.075, 0.08), # crisp sparkling surface ripple
)
_BASE_MAX_AMP = sum(a * (1.0 + 0.55 * sk) for _, _, _, a, sk in _WAVE_TRAINS)


class WaveField:
    """Single-source-of-truth 3D ocean wave heightfield with exact analytic gradients.

    Uses 2nd-order Stokes wave shaping `s + k*(s^2 - 0.5)` so wave crests are crisp
    and peaked while troughs stay wide and smooth like Wave Race 64 water physics.
    """

    __slots__ = ("t", "chop", "s_offset", "x_offset", "max_h", "_ph0", "_ph1", "_ph2", "_ph3")

    def __init__(self, t: float = 0.0, chop: float = 1.0, s_offset: float = 0.0, x_offset: float = 0.0):
        self.t = float(t)
        self.chop = float(chop)
        self.s_offset = float(s_offset)
        self.x_offset = float(x_offset)
        self.max_h = float(_BASE_MAX_AMP * max(0.25, self.chop))
        # Wrap world-(x, z) phase contributions cleanly mod 2*pi for infinite-distance precision!
        so = self.s_offset
        xo = self.x_offset
        t0 = self.t
        self._ph0 = float((xo * _WAVE_TRAINS[0][0] - so * _WAVE_TRAINS[0][1] + t0 * _WAVE_TRAINS[0][2]) % math.tau)
        self._ph1 = float((xo * _WAVE_TRAINS[1][0] - so * _WAVE_TRAINS[1][1] + t0 * _WAVE_TRAINS[1][2]) % math.tau)
        self._ph2 = float((xo * _WAVE_TRAINS[2][0] - so * _WAVE_TRAINS[2][1] + t0 * _WAVE_TRAINS[2][2]) % math.tau)
        self._ph3 = float((xo * _WAVE_TRAINS[3][0] - so * _WAVE_TRAINS[3][1] + t0 * _WAVE_TRAINS[3][2]) % math.tau)

    def sample_scalar(self, x: float, z_local: float) -> tuple[float, float, float]:
        """Exact scalar `(height_y, dh_dx, dh_dz)` at local `(x, z_local)`."""
        chop = self.chop
        h = 0.0
        dhx = 0.0
        dhz = 0.0
        phs = (self._ph0, self._ph1, self._ph2, self._ph3)
        for (kx, kz, _, amp_b, sk), ph_off in zip(_WAVE_TRAINS, phs):
            amp = amp_b * chop
            ph = kx * x + kz * z_local + ph_off
            s = math.sin(ph)
            c = math.cos(ph)
            h += amp * (s + sk * (s * s - 0.5))
            df = amp * c * (1.0 + 2.0 * sk * s)
            dhx += df * kx
            dhz += df * kz
        return h, dhx, dhz

    def eval_height_vec(self, x: np.ndarray, z_local: np.ndarray, atten: np.ndarray | float = 1.0) -> np.ndarray:
        """Ultra-fast vectorized ocean height evaluation via 2048-entry float32 LUT."""
        scale = _LUT_SCALE
        mask = I32(_LUT_MASK)
        sin_lut = _SIN_LUT
        chop = F32(self.chop)
        f_half = F32(0.5)

        kx0, kz0, _, a0, sk0 = _WAVE_TRAINS[0]
        i0 = ((x * F32(kx0) + z_local * F32(kz0) + F32(self._ph0)) * scale).astype(I32) & mask
        s0 = sin_lut[i0]
        h = F32(a0) * (s0 + F32(sk0) * (s0 * s0 - f_half))

        kx1, kz1, _, a1, sk1 = _WAVE_TRAINS[1]
        i1 = ((x * F32(kx1) + z_local * F32(kz1) + F32(self._ph1)) * scale).astype(I32) & mask
        s1 = sin_lut[i1]
        h += F32(a1) * (s1 + F32(sk1) * (s1 * s1 - f_half))

        kx2, kz2, _, a2, sk2 = _WAVE_TRAINS[2]
        i2 = ((x * F32(kx2) + z_local * F32(kz2) + F32(self._ph2)) * scale).astype(I32) & mask
        s2 = sin_lut[i2]
        h += F32(a2) * (s2 + F32(sk2) * (s2 * s2 - f_half))

        kx3, kz3, _, a3, sk3 = _WAVE_TRAINS[3]
        i3 = ((x * F32(kx3) + z_local * F32(kz3) + F32(self._ph3)) * scale).astype(I32) & mask
        s3 = sin_lut[i3]
        h += F32(a3) * (s3 + F32(sk3) * (s3 * s3 - f_half))

        if isinstance(atten, (int, float)):
            return h * F32(self.chop * float(atten))
        return h * (chop * atten)

    def eval_height_and_normals_vec(
        self,
        x: np.ndarray,
        z_local: np.ndarray,
        atten: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(height, nx, ny, nz, crest_foam_raw)` with exact analytic LUT derivatives."""
        scale = _LUT_SCALE
        mask = I32(_LUT_MASK)
        sin_lut = _SIN_LUT
        cos_lut = _COS_LUT
        f_half = F32(0.5)
        f_one = F32(1.0)
        amp_scale = F32(self.chop) * atten

        # Wave 0 (primary swell)
        kx0, kz0, _, a0, sk0 = _WAVE_TRAINS[0]
        i0 = ((x * F32(kx0) + z_local * F32(kz0) + F32(self._ph0)) * scale).astype(I32) & mask
        s0 = sin_lut[i0]
        c0 = cos_lut[i0]
        h = F32(a0) * (s0 + F32(sk0) * (s0 * s0 - f_half))
        df0 = F32(a0) * c0 * (f_one + F32(2.0 * sk0) * s0)
        dhx = df0 * F32(kx0)
        dhz = df0 * F32(kz0)

        # Wave 1 (cross swell)
        kx1, kz1, _, a1, sk1 = _WAVE_TRAINS[1]
        i1 = ((x * F32(kx1) + z_local * F32(kz1) + F32(self._ph1)) * scale).astype(I32) & mask
        s1 = sin_lut[i1]
        c1 = cos_lut[i1]
        h += F32(a1) * (s1 + F32(sk1) * (s1 * s1 - f_half))
        df1 = F32(a1) * c1 * (f_one + F32(2.0 * sk1) * s1)
        dhx += df1 * F32(kx1)
        dhz += df1 * F32(kz1)

        # Wave 2 (chop)
        kx2, kz2, _, a2, sk2 = _WAVE_TRAINS[2]
        i2 = ((x * F32(kx2) + z_local * F32(kz2) + F32(self._ph2)) * scale).astype(I32) & mask
        s2 = sin_lut[i2]
        c2 = cos_lut[i2]
        h += F32(a2) * (s2 + F32(sk2) * (s2 * s2 - f_half))
        df2 = F32(a2) * c2 * (f_one + F32(2.0 * sk2) * s2)
        dhx += df2 * F32(kx2)
        dhz += df2 * F32(kz2)

        # Wave 3 (crisp detail ripple)
        kx3, kz3, _, a3, sk3 = _WAVE_TRAINS[3]
        i3 = ((x * F32(kx3) + z_local * F32(kz3) + F32(self._ph3)) * scale).astype(I32) & mask
        s3 = sin_lut[i3]
        c3 = cos_lut[i3]
        h += F32(a3) * (s3 + F32(sk3) * (s3 * s3 - f_half))
        df3 = F32(a3) * c3 * (f_one + F32(2.0 * sk3) * s3)
        dhx += df3 * F32(kx3)
        dhz += df3 * F32(kz3)

        h_out = h * amp_scale
        # Keep normals crisp a bit farther than vertical displacement for vivid water shimmer!
        n_scale = F32(self.chop) * np.minimum(f_one, atten * F32(1.35) + F32(0.18))
        nx = -dhx * n_scale
        nz = -dhz * n_scale
        inv_l = f_one / np.sqrt(nx * nx + f_one + nz * nz)
        nx *= inv_l
        ny = inv_l
        nz *= inv_l

        # Normalized crest signal for frothy whitecap foam on high steep swell tops
        crest_raw = np.maximum(F32(0.0), (h / F32(max(_BASE_MAX_AMP, 0.25))) - F32(0.32)) * atten
        return h_out, nx, ny, nz, crest_raw


# -----------------------------------------------------------------------------
# Geometry Helpers (guaranteed CCW outward-facing triangles!)
# -----------------------------------------------------------------------------
def _orient_outward(verts: np.ndarray, tris: np.ndarray, center=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Flip any triangle whose cross-product normal points inward relative to `center`."""
    c = np.asarray(center, F32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    tri_c = (v0 + v1 + v2) * F32(1.0 / 3.0)
    dot = np.sum(n * (tri_c - c[None, :]), axis=1)
    out = tris.copy()
    flip = dot < F32(0.0)
    if flip.any():
        out[flip, 1], out[flip, 2] = tris[flip, 2], tris[flip, 1]
    return out


def _make_box_tris(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        F32,
    )
    t = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [3, 7, 6], [3, 6, 2],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        I32,
    )
    return v, _orient_outward(v, t, (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)))


def _make_loft_prism(
    ring0: list[tuple[float, float, float]],
    ring1: list[tuple[float, float, float]],
    cap0: bool = False,
    cap1: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Loft a closed convex polygon ring0 -> ring1 with guaranteed outward normals."""
    n = len(ring0)
    pts = list(ring0) + list(ring1)
    c0 = tuple(sum(p[k] for p in ring0) / n for k in range(3))
    c1 = tuple(sum(p[k] for p in ring1) / n for k in range(3))
    mid = tuple(0.5 * (c0[k] + c1[k]) for k in range(3))
    tris: list[list[int]] = []
    for i in range(n):
        j = (i + 1) % n
        tris.append([i, j, n + j])
        tris.append([i, n + j, n + i])
    if cap0:
        ci0 = len(pts)
        pts.append(c0)
        for i in range(n):
            j = (i + 1) % n
            tris.append([ci0, j, i])
    if cap1:
        ci1 = len(pts)
        pts.append(c1)
        for i in range(n):
            j = (i + 1) % n
            tris.append([ci1, n + i, n + j])
    va = np.array(pts, F32)
    ta = _orient_outward(va, np.array(tris, I32), mid)
    return va, ta


def _make_cone_ring(
    cx: float,
    cz: float,
    y0: float,
    y1: float,
    r0: float,
    r1: float,
    n_seg: int = 8,
    cap0: bool = False,
    cap1: bool = False,
    rx_scale: float = 1.0,
    rz_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    ring0 = []
    ring1 = []
    for k in range(n_seg):
        a = k * math.tau / n_seg
        ca, sa = math.cos(a), math.sin(a)
        ring0.append((cx + r0 * rx_scale * ca, y0, cz + r0 * rz_scale * sa))
        ring1.append((cx + r1 * rx_scale * ca, y1, cz + r1 * rz_scale * sa))
    if r1 <= 1e-4:
        pts = ring0 + [(cx, y1, cz)]
        apex = n_seg
        tris = [[i, (i + 1) % n_seg, apex] for i in range(n_seg)]
        if cap0:
            c0 = len(pts)
            pts.append((cx, y0, cz))
            for i in range(n_seg):
                tris.append([c0, (i + 1) % n_seg, i])
        va = np.array(pts, F32)
        ta = _orient_outward(va, np.array(tris, I32), (cx, y0 + 0.32 * (y1 - y0), cz))
        return va, ta
    return _make_loft_prism(ring0, ring1, cap0=cap0, cap1=cap1)


def _pack_mesh_parts(parts: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine `[(verts, tris, color3, mat_id, emissive_scalar_or_vec3), ...]` into flat arrays."""
    vl, tl, cl, ml, el = [], [], [], [], []
    vb = 0
    for lv, lt, col, mat, em in parts:
        vl.append(lv)
        tl.append(lt + vb)
        nt = len(lt)
        ca = np.asarray(col, F32)
        if ca.ndim == 1:
            c_arr = np.broadcast_to(ca.reshape(1, 3), (nt, 3)).copy()
        else:
            c_arr = ca.astype(F32, copy=False)
        cl.append(c_arr)
        ml.append(np.full(nt, U8(mat), U8))
        if isinstance(em, (int, float)):
            el.append(c_arr * F32(em))
        else:
            ea = np.asarray(em, F32)
            el.append(np.broadcast_to(ea.reshape(1, 3), (nt, 3)).copy() if ea.ndim == 1 else ea)
        vb += len(lv)
    return (
        np.concatenate(vl, axis=0),
        np.concatenate(tl, axis=0),
        np.concatenate(cl, axis=0),
        np.concatenate(ml, axis=0),
        np.concatenate(el, axis=0),
    )


# -----------------------------------------------------------------------------
# Sculpted 3D Wave Race 64 Jetski Hull Templates (Local +Z bow, +Y up, +X left)
# -----------------------------------------------------------------------------
_JETSKI_LIVERIES = {
    "gemma": {
        "hull_bot": hex_rgb("#f4f8ff"),     # crisp gleaming white V-hull
        "deck_main": hex_rgb("#f2324c"),    # vivid Wave Race Kawasaki coral-crimson!
        "deck_sec": hex_rgb("#54d0ff"),     # Gemma sky-cyan bow trim
        "stripe_l": hex_rgb("#fbbc05"),     # Google gold racing stripe
        "stripe_r": hex_rgb("#34a853"),     # Google emerald racing stripe
        "cowling": hex_rgb("#ffffff"),      # crisp white front hood
        "visor": hex_rgb("#1c2a44"),        # dark tinted mini-screen
        "seat": hex_rgb("#20263a"),         # deep navy racing saddle
        "seat_hi": hex_rgb("#3b4a6e"),
        "bar": hex_rgb("#2a3248"),
        "grip": hex_rgb("#ff7ea8"),         # hot sakura-pink grips
        "nozzle": hex_rgb("#1c2230"),
        "glow": hex_rgb("#68e4ff"),
    },
    "neon": {
        "hull_bot": hex_rgb("#161932"),     # sleek carbon midnight V-hull
        "deck_main": hex_rgb("#26225a"),    # midnight violet-indigo body
        "deck_sec": hex_rgb("#28f2ff"),     # electric cyan cowling accents
        "stripe_l": hex_rgb("#28f2ff"),     # cyan sponson streak
        "stripe_r": hex_rgb("#ff4ed8"),     # hot magenta sponson streak
        "cowling": hex_rgb("#1d1a46"),
        "visor": hex_rgb("#34f0ff"),        # glowing cyber visor!
        "seat": hex_rgb("#121226"),
        "seat_hi": hex_rgb("#ff4ed8"),
        "bar": hex_rgb("#24224a"),
        "grip": hex_rgb("#30f4ff"),
        "nozzle": hex_rgb("#181a2c"),
        "glow": hex_rgb("#ff4ed8"),
    },
    "kimi": {
        "hull_bot": hex_rgb("#1d222e"),     # obsidian lower V-hull
        "deck_main": hex_rgb("#f0f4fa"),    # pearl silver-white body
        "deck_sec": hex_rgb("#ffcf44"),     # champagne gold cowling
        "stripe_l": hex_rgb("#ffcf44"),     # gold side sponson stripe
        "stripe_r": hex_rgb("#262c3a"),     # monochrome obsidian trim
        "cowling": hex_rgb("#232836"),
        "visor": hex_rgb("#ffe278"),
        "seat": hex_rgb("#181c26"),
        "seat_hi": hex_rgb("#d6dce8"),
        "bar": hex_rgb("#323848"),
        "grip": hex_rgb("#ffcf44"),
        "nozzle": hex_rgb("#141820"),
        "glow": hex_rgb("#ffe278"),
    },
    "dipsy": {
        "hull_bot": hex_rgb("#f0f6ff"),     # crisp ocean-foam white hull
        "deck_main": hex_rgb("#1e62f0"),    # royal sapphire-cobalt body
        "deck_sec": hex_rgb("#ffd03c"),     # imperial gold cowling
        "stripe_l": hex_rgb("#ffd03c"),     # gold wave side trim
        "stripe_r": hex_rgb("#ffffff"),     # white ocean-crest accent
        "cowling": hex_rgb("#1648b8"),
        "visor": hex_rgb("#6ae2ff"),
        "seat": hex_rgb("#12244a"),
        "seat_hi": hex_rgb("#ffd03c"),
        "bar": hex_rgb("#1c3264"),
        "grip": hex_rgb("#ffd03c"),
        "nozzle": hex_rgb("#141c30"),
        "glow": hex_rgb("#58d6ff"),
    },
}


def build_jetski_template(racer_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build sleek Wave Race 64 sculpted 3D personal watercraft mesh (local +Z bow, +Y up).

    Waterline sits at `y = 0.0`. Rider saddle top sits at `y = 0.48`, handlebars at
    `(±0.27, 0.88, +0.32)` matching `_characters.py`'s seated `"steer"` hand coordinates!
    """
    liv = _JETSKI_LIVERIES.get(racer_key, _JETSKI_LIVERIES["gemma"])
    parts: list[tuple] = []
    em_neon = 0.34 if racer_key == "neon" else 0.08

    # Cross-section stations along Z: (z, half_w_chine, y_keel, y_chine, y_deck, half_w_deck)
    # 5 stations: stern (-1.16), rear-mid (-0.52), mid (+0.28), bow-mid (+0.96), prow tip (+1.50)
    def ring(z: float, hw_c: float, y_k: float, y_c: float, y_d: float, hw_d: float):
        return [
            (0.0, y_k, z),       # 0 bottom V-keel
            (hw_c, y_c, z),      # 1 left chine
            (hw_d, y_d, z),      # 2 left gunwale deck
            (-hw_d, y_d, z),     # 3 right gunwale deck
            (-hw_c, y_c, z),     # 4 right chine
        ]

    r_stern = ring(-1.16, 0.46, -0.10, 0.14, 0.32, 0.48)
    r_rear = ring(-0.48, 0.54, -0.15, 0.16, 0.38, 0.54)
    r_mid = ring(0.32, 0.54, -0.15, 0.18, 0.42, 0.52)
    r_bow = ring(0.98, 0.34, -0.04, 0.24, 0.40, 0.30)
    prow = (0.0, 0.28, 1.50)

    # 1. Lower V-hull (stern -> bow) + sharp pointed prow cone!
    for ra, rb, cap0 in ((r_stern, r_rear, True), (r_rear, r_mid, False), (r_mid, r_bow, False)):
        # Split lower V-hull (0,1,4) white fiberglass vs upper painted sides (1,2,3,4)
        lv_lo, lt_lo = _make_loft_prism([ra[0], ra[1], ra[4]], [rb[0], rb[1], rb[4]], cap0=cap0, cap1=False)
        parts.append((lv_lo, lt_lo, liv["hull_bot"], MAT_METAL, 0.05))
        lv_hi, lt_hi = _make_loft_prism([ra[1], ra[2], ra[3], ra[4]], [rb[1], rb[2], rb[3], rb[4]], cap0=cap0, cap1=False)
        parts.append((lv_hi, lt_hi, liv["deck_main"], MAT_METAL, em_neon * 0.4))

    # Sharp sculpted prow nose cone (r_bow -> prow)
    p_verts = np.array(list(r_bow) + [prow], F32)
    p_tris = np.array(
        [
            [0, 1, 5], [4, 0, 5],  # lower V-bow cutwater
            [1, 2, 5], [2, 3, 5], [3, 4, 5],  # upper painted bow prow
        ],
        I32,
    )
    p_tris = _orient_outward(p_verts, p_tris, (0.0, 0.20, 1.12))
    p_cols = np.array(
        [liv["hull_bot"], liv["hull_bot"], liv["deck_sec"], liv["cowling"], liv["deck_sec"]],
        F32,
    )
    parts.append((p_verts, p_tris, p_cols, MAT_METAL, em_neon * 0.45))

    # 2. Bold side racing stripes / sponsons along both flanks (instantly readable!)
    parts.append((*_make_box_tris(0.49, 0.58, 0.20, 0.34, -0.92, 0.72), liv["stripe_l"], MAT_GLOW if racer_key == "neon" else MAT_METAL, 0.45 if racer_key == "neon" else 0.14))
    parts.append((*_make_box_tris(-0.58, -0.49, 0.20, 0.34, -0.92, 0.72), liv["stripe_r"], MAT_GLOW if racer_key == "neon" else MAT_METAL, 0.45 if racer_key == "neon" else 0.14))

    # 3. Sculpted Swept-Up Front Hood Cowling + Tinted Mini-Visor Windscreen!
    cowl0 = [(-0.28, 0.40, 0.96), (0.28, 0.40, 0.96), (0.24, 0.50, 0.92), (-0.24, 0.50, 0.92)]
    cowl1 = [(-0.32, 0.42, 0.34), (0.32, 0.42, 0.34), (0.24, 0.78, 0.38), (-0.24, 0.78, 0.38)]
    parts.append((*_make_loft_prism(cowl0, cowl1, cap0=True, cap1=True), liv["cowling"], MAT_METAL, em_neon * 0.35))

    # Accent hood stripe & dark tinted mini-visor screen
    parts.append((*_make_box_tris(-0.10, 0.10, 0.48, 0.79, 0.40, 0.94), liv["deck_sec"], MAT_GLOW if racer_key == "neon" else MAT_METAL, 0.38 if racer_key == "neon" else 0.15))
    visor0 = [(-0.20, 0.66, 0.56), (0.20, 0.66, 0.56), (0.17, 0.72, 0.52), (-0.17, 0.72, 0.52)]
    visor1 = [(-0.21, 0.76, 0.36), (0.21, 0.76, 0.36), (0.16, 0.88, 0.38), (-0.16, 0.88, 0.38)]
    parts.append((*_make_loft_prism(visor0, visor1, cap0=True, cap1=True), liv["visor"], MAT_GLOW if racer_key == "neon" else MAT_METAL, 0.42 if racer_key == "neon" else 0.08))

    # 4. Sporty Handlebar Stem, Crossbar & Bright Grips!
    parts.append((*_make_box_tris(-0.06, 0.06, 0.74, 0.92, 0.28, 0.38), liv["bar"], MAT_METAL, 0.04))
    parts.append((*_make_box_tris(-0.34, 0.34, 0.84, 0.92, 0.25, 0.33), liv["bar"], MAT_METAL, 0.05))
    parts.append((*_make_box_tris(-0.42, -0.26, 0.83, 0.93, 0.24, 0.34), liv["grip"], MAT_GLOW if racer_key == "neon" else MAT_METAL, 0.40 if racer_key == "neon" else 0.18))
    parts.append((*_make_box_tris(0.26, 0.42, 0.83, 0.93, 0.24, 0.34), liv["grip"], MAT_GLOW if racer_key == "neon" else MAT_METAL, 0.40 if racer_key == "neon" else 0.18))

    # 5. Contoured Two-Tone Rider Saddle + Rear Grab-Rail Spoiler!
    parts.append((*_make_box_tris(-0.24, 0.24, 0.36, 0.54, -0.78, 0.26), liv["seat"], MAT_CHAR, 0.02))
    parts.append((*_make_box_tris(-0.20, 0.20, 0.50, 0.60, -0.82, -0.46), liv["seat_hi"], MAT_METAL, 0.12))
    parts.append((*_make_box_tris(-0.36, 0.36, 0.34, 0.44, -1.08, -0.96), liv["deck_sec"], MAT_METAL, 0.14))

    # 6. Stern Jet-Pump Thruster Nozzle & Glowing Bow/Stern Running Lights
    parts.append((*_make_box_tris(-0.16, 0.16, 0.04, 0.26, -1.26, -1.10), liv["nozzle"], MAT_METAL, 0.0))
    parts.append((*_make_box_tris(-0.08, 0.08, 0.26, 0.36, 1.36, 1.52), liv["glow"], MAT_GLOW, 0.72))
    parts.append((*_make_box_tris(-0.26, 0.26, 0.26, 0.34, -1.20, -1.12), liv["glow"], MAT_GLOW, 0.55))

    return _pack_mesh_parts(parts)


# -----------------------------------------------------------------------------
# Wave Race 64 Course Props: Slalom Buoys, Floating Chevron Ramps, Arch, Dolphins
# -----------------------------------------------------------------------------
def _build_buoy_template(is_red: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build iconic Wave Race 64 Red (pass RIGHT) or Yellow (pass LEFT) floating slalom buoy."""
    body_c = hex_rgb("#f42838") if is_red else hex_rgb("#ffd41c")
    band_c = hex_rgb("#ffffff") if is_red else hex_rgb("#1c2642")
    base_c = hex_rgb("#222a3a")
    glow_c = hex_rgb("#ff5268") if is_red else hex_rgb("#ffe852")

    parts = [
        # Wide dark floating rubber collar plunging below waterline (zero floating gap!)
        (*_make_cone_ring(0.0, 0.0, -0.55, 0.16, 0.68, 0.64, n_seg=8, cap0=False, cap1=True), base_c, MAT_METAL, 0.02),
        # Lower painted conical spar
        (*_make_cone_ring(0.0, 0.0, 0.14, 0.84, 0.58, 0.42, n_seg=8, cap0=False, cap1=False), body_c, MAT_METAL, 0.16),
        # High-contrast reflective Wave Race center stripe band
        (*_make_cone_ring(0.0, 0.0, 0.84, 1.22, 0.42, 0.32, n_seg=8, cap0=False, cap1=False), band_c, MAT_GLOW if is_red else MAT_METAL, 0.24 if is_red else 0.06),
        # Upper painted cone tip
        (*_make_cone_ring(0.0, 0.0, 1.22, 1.76, 0.32, 0.12, n_seg=8, cap0=False, cap1=True), body_c, MAT_METAL, 0.18),
        # Compact navigation beacon finial
        (*_make_cone_ring(0.0, 0.0, 1.74, 2.04, 0.15, 0.0, n_seg=6, cap0=True, cap1=False), glow_c, MAT_GLOW, 0.72),
    ]
    return _pack_mesh_parts(parts)


def _build_ramp_template() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build Wave Race 64 floating chevron jump ramp (`z` from +3.8 entry to -3.8 high lip, width 5.2m).

    Note: racers move along `-Z`, so entry edge is at `+Z = +3.8, y = -0.10` and launch lip is
    at `-Z = -3.8, y = +2.10`!
    """
    hw = 2.65
    z_in = 3.80
    z_lip = -3.80
    y_lip = 2.10

    pontoon_c = hex_rgb("#263044")
    deck_c = hex_rgb("#ff9c22")
    rail_c = hex_rgb("#f02c3e")
    chev_a = hex_rgb("#fff04a")
    chev_b = hex_rgb("#38f2ff")

    parts: list[tuple] = []

    # Twin submerged dark floating pontoons under left/right ramp flanks
    for sx in (-1.0, 1.0):
        px0 = sx * (hw + 0.05) - 0.35
        px1 = sx * (hw + 0.05) + 0.35
        parts.append((*_make_box_tris(px0, px1, -0.45, 0.24, z_lip - 0.15, z_in + 0.15), pontoon_c, MAT_METAL, 0.02))

    # Main sloped wedge ramp body
    v_w = np.array(
        [
            [-hw, -0.15, z_in], [hw, -0.15, z_in],        # 0, 1 bottom entry
            [-hw, 0.06, z_in], [hw, 0.06, z_in],          # 2, 3 top entry
            [-hw, -0.20, z_lip], [hw, -0.20, z_lip],      # 4, 5 bottom lip
            [-hw, y_lip, z_lip], [hw, y_lip, z_lip],      # 6, 7 top lip
        ],
        F32,
    )
    t_w = np.array(
        [
            [2, 3, 7], [2, 7, 6],  # sloped top launch deck
            [4, 5, 7], [4, 7, 6],  # vertical lip wall
            [0, 2, 6], [0, 6, 4],  # -X side
            [1, 5, 7], [1, 7, 3],  # +X side
        ],
        I32,
    )
    t_w = _orient_outward(v_w, t_w, (0.0, 0.55, -0.6))
    parts.append((v_w, t_w, deck_c, MAT_METAL, 0.16))

    # Red safety side rails rising along the ramp incline
    for sx in (-1.0, 1.0):
        rx0 = sx * hw - 0.16
        rx1 = sx * hw + 0.16
        rv = np.array(
            [
                [rx0, 0.04, z_in], [rx1, 0.04, z_in],
                [rx0, 0.30, z_in], [rx1, 0.30, z_in],
                [rx0, y_lip - 0.05, z_lip], [rx1, y_lip - 0.05, z_lip],
                [rx0, y_lip + 0.28, z_lip], [rx1, y_lip + 0.28, z_lip],
            ],
            F32,
        )
        rt = np.array(
            [
                [2, 3, 7], [2, 7, 6],
                [4, 5, 7], [4, 7, 6],
                [0, 2, 6], [0, 6, 4],
                [1, 5, 7], [1, 7, 3],
            ],
            I32,
        )
        rt = _orient_outward(rv, rt, (sx * hw, 0.7, 0.0))
        parts.append((rv, rt, rail_c, MAT_GLOW, 0.28))

    # 3 Bold glowing forward chevron arrows (`>>>`) flush just above the launch incline!
    def deck_y(zf: float) -> float:
        u = (z_in - zf) / (z_in - z_lip)
        return 0.06 + u * (y_lip - 0.06) + 0.08

    for k in range(3):
        z_back = 2.65 - k * 2.10
        z_front = z_back - 0.85
        z_tip = z_front - 0.92
        yb, yf, yt = deck_y(z_back), deck_y(z_front), deck_y(z_tip)
        ym = deck_y(z_back - 0.92)
        cv = np.array(
            [
                [-1.75, yb, z_back],
                [0.0, ym, z_back - 0.92],
                [1.75, yb, z_back],
                [1.75, yf, z_front],
                [0.0, yt, z_tip],
                [-1.75, yf, z_front],
            ],
            F32,
        )
        ct = np.array([[0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4]], I32)
        # Ensure normal points upward (+Y)
        ct = _orient_outward(cv, ct, (0.0, -2.0, z_front))
        col_c = chev_a if k != 1 else chev_b
        parts.append((cv, ct, col_c, MAT_GLOW, 0.78))

    return _pack_mesh_parts(parts)


def _build_dolphin_template() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build sleek sculpted 3D bottlenose dolphin (`+Z` snout, `-Z` tail flukes, `+Y` dorsal fin)."""
    back_c = hex_rgb("#5488b4")
    mid_c = hex_rgb("#82b6da")
    belly_c = hex_rgb("#e8f4fc")
    fin_c = hex_rgb("#3e6e98")

    parts: list[tuple] = []

    def body_ring(z: float, y_c: float, rx: float, ry: float):
        return [
            (0.0, y_c + ry, z),
            (rx * 0.85, y_c + ry * 0.35, z),
            (rx * 0.78, y_c - ry * 0.45, z),
            (0.0, y_c - ry, z),
            (-rx * 0.78, y_c - ry * 0.45, z),
            (-rx * 0.85, y_c + ry * 0.35, z),
        ]

    # Graceful arched dolphin spine from tail (-1.28) to forehead (+0.86) to snout (+1.32)
    r_tail = body_ring(-1.22, -0.14, 0.08, 0.09)
    r_rear = body_ring(-0.58, 0.06, 0.22, 0.24)
    r_mid = body_ring(0.10, 0.14, 0.30, 0.31)
    r_head = body_ring(0.76, 0.05, 0.22, 0.22)
    snout = (0.0, -0.02, 1.32)

    for ra, rb, col_seg in ((r_tail, r_rear, mid_c), (r_rear, r_mid, back_c), (r_mid, r_head, mid_c)):
        lv, lt = _make_loft_prism(ra, rb, cap0=False, cap1=False)
        # Color upper tris slate-blue & belly tris pearlescent white!
        v0, v1, v2 = lv[lt[:, 0]], lv[lt[:, 1]], lv[lt[:, 2]]
        ty = (v0[:, 1] + v1[:, 1] + v2[:, 1]) * F32(1.0 / 3.0)
        cols = np.where((ty < F32(0.02))[:, None], belly_c[None, :], col_seg[None, :])
        parts.append((lv, lt, cols, MAT_CHAR, 0.08))

    # Pointed bottlenose rostrum
    sv = np.array(list(r_head) + [snout], F32)
    st = _orient_outward(sv, np.array([[i, (i + 1) % 6, 6] for i in range(6)], I32), (0.0, 0.02, 0.90))
    parts.append((sv, st, mid_c, MAT_CHAR, 0.08))

    # Iconic swept dorsal fin
    dv = np.array(
        [
            [-0.05, 0.36, 0.18], [0.05, 0.36, 0.18],
            [-0.05, 0.34, -0.24], [0.05, 0.34, -0.24],
            [0.0, 0.78, -0.34],
        ],
        F32,
    )
    dt = _orient_outward(dv, np.array([[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]], I32), (0.0, 0.42, -0.06))
    parts.append((dv, dt, fin_c, MAT_CHAR, 0.04))

    # Horizontal tail flukes + pectoral side flippers
    for sx in (-1.0, 1.0):
        # Fluke wing
        fv = np.array(
            [
                [0.0, -0.10, -1.16], [0.0, -0.18, -1.16],
                [sx * 0.44, -0.14, -1.56], [sx * 0.12, -0.14, -1.42],
            ],
            F32,
        )
        ft = np.array([[0, 2, 3], [0, 3, 2], [1, 3, 2], [1, 2, 3]], I32)
        parts.append((fv, ft, fin_c, MAT_CHAR, 0.04))

        # Pectoral flipper
        pv = np.array(
            [
                [sx * 0.24, -0.04, 0.34], [sx * 0.24, -0.10, 0.08],
                [sx * 0.62, -0.26, -0.06],
            ],
            F32,
        )
        pt = np.array([[0, 1, 2], [0, 2, 1]], I32)
        parts.append((pv, pt, fin_c, MAT_CHAR, 0.04))

    return _pack_mesh_parts(parts)


def _build_arch_template(variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build floating pontoon checkered Start/Finish Wave Race 64 arch gate."""
    span_x = 12.2
    pil_h = 7.4
    is_night = variant == "twilight_city"
    pil_c = hex_rgb("#243058") if is_night else hex_rgb("#eef4fc")
    acc_c = hex_rgb("#2cf2ff") if is_night else (hex_rgb("#ff7a32") if variant == "sunset_bay" else hex_rgb("#ff3850"))
    acc_b = hex_rgb("#ff4ed6") if is_night else hex_rgb("#ffd632")
    pont_c = hex_rgb("#1c2438")
    chk_w = hex_rgb("#f6faff")
    chk_k = hex_rgb("#161a26")
    em_p = 0.24 if is_night else 0.06
    em_a = 0.82 if is_night else 0.42

    parts: list[tuple] = []
    for sx in (-1.0, 1.0):
        px = sx * span_x
        # Floating base pontoon
        parts.append((*_make_box_tris(px - 1.1, px + 1.1, -0.5, 0.55, -2.4, 2.4), pont_c, MAT_METAL, 0.02))
        # Vertical arch tower
        parts.append((*_make_box_tris(px - 0.55, px + 0.55, 0.50, pil_h, -0.60, 0.60), pil_c, MAT_METAL, em_p))
        # Glowing top beacon cap
        parts.append((*_make_box_tris(px - 0.72, px + 0.72, pil_h, pil_h + 0.85, -0.72, 0.72), acc_c, MAT_GLOW, em_a))

    # Checkered banner beam spanning across the ocean channel!
    n_chk = 12
    dx = (2.0 * span_x) / n_chk
    for i in range(n_chk):
        x0 = -span_x + i * dx
        x1 = x0 + dx
        for row in range(2):
            y0 = 5.55 + row * 0.72
            is_w = ((i + row) & 1) == 0
            parts.append((*_make_box_tris(x0, x1, y0, y0 + 0.72, -0.34, 0.34), chk_w if is_w else chk_k, MAT_METAL, 0.24 if is_w else 0.0))

    # Upper & lower vibrant trim rails
    parts.append((*_make_box_tris(-span_x, span_x, 7.00, 7.42, -0.40, 0.40), acc_c, MAT_GLOW, em_a))
    parts.append((*_make_box_tris(-span_x, span_x, 5.22, 5.55, -0.38, 0.38), acc_b, MAT_GLOW, em_a * 0.85))

    # Triangular racing pennants hanging beneath the arch!
    pen_cols = (acc_c, acc_b, chk_w, hex_rgb("#38ecff"))
    for k in range(8):
        px = -span_x + 2.2 + k * ((2.0 * span_x - 4.4) / 7.0)
        pv = np.array([[px - 0.55, 5.22, 0.0], [px + 0.55, 5.22, 0.0], [px, 4.10, 0.15]], F32)
        pt = np.array([[0, 1, 2], [0, 2, 1]], I32)
        parts.append((pv, pt, pen_cols[k & 3], MAT_GLOW, 0.52 if is_night else 0.28))

    return _pack_mesh_parts(parts)


# -----------------------------------------------------------------------------
# Variant-Specific Scenic Landmark Templates
# -----------------------------------------------------------------------------
def _build_palm_island_template(style: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dolphin Park tropical sandy palm island with stepped emerald hills & drooping palm trees!"""
    sand_a = hex_rgb("#f6dc92")
    sand_b = hex_rgb("#e4c274")
    grass_a = hex_rgb("#2eb854")
    grass_b = hex_rgb("#1e9042")
    trunk_c = hex_rgb("#885836")
    frond_hi = hex_rgb("#4cd454")
    frond_lo = hex_rgb("#268e3c")
    rock_c = hex_rgb("#847e78")

    parts: list[tuple] = []
    rad = 11.5 if style == 0 else (15.0 if style == 1 else 9.0)
    hill_h = 5.4 if style == 0 else (8.6 if style == 1 else 3.8)

    # Wide warm golden sand beach extending below y=0 so waves lap naturally onto the shore!
    parts.append((*_make_cone_ring(0.0, 0.0, -1.6, 1.05, rad * 1.18, rad * 0.82, n_seg=9, cap0=False, cap1=True, rz_scale=1.18), sand_a, MAT_TERRAIN, 0.04))
    parts.append((*_make_cone_ring(0.8, -0.6, 0.95, 1.75, rad * 0.80, rad * 0.62, n_seg=8, cap0=False, cap1=True, rz_scale=1.12), sand_b, MAT_TERRAIN, 0.03))
    # Lush stepped tropical green dome / coral hill
    parts.append((*_make_cone_ring(0.4, -0.4, 1.55, hill_h * 0.68, rad * 0.66, rad * 0.36, n_seg=8, cap0=False, cap1=True, rz_scale=1.08), grass_a, MAT_FOLIAGE, 0.04))
    parts.append((*_make_cone_ring(-0.6, 0.4, hill_h * 0.56, hill_h, rad * 0.40, 0.0, n_seg=7, cap0=False, cap1=False), grass_b, MAT_FOLIAGE, 0.03))

    if style == 1:
        # Extra coastal rock outcrop & secondary peak
        parts.append((*_make_cone_ring(rad * 0.48, 2.2, -1.2, 3.6, 3.8, 0.8, n_seg=6, cap0=False, cap1=True), rock_c, MAT_TERRAIN, 0.0))

    # 3 Curved Tropical Palm Trees with drooping faceted emerald fronds!
    palms = (
        (-rad * 0.38, 1.5, 1.25, 6.2, -1.4, 0.6),
        (rad * 0.32, -2.1, 1.40, 5.4, 1.2, -0.8),
        (0.3, 2.8, 1.75, 4.8, 0.5, 1.1),
    ) if style != 2 else (
        (-rad * 0.25, 0.8, 1.25, 5.6, -1.1, 0.5),
        (rad * 0.30, -1.4, 1.20, 4.6, 1.0, -0.7),
    )
    for bx, bz, by, th, lean_x, lean_z in palms:
        # 2-segment curved trunk
        mx, my, mz = bx + lean_x * 0.45, by + th * 0.52, bz + lean_z * 0.45
        tx, ty, tz = bx + lean_x, by + th, bz + lean_z
        r0 = [(bx + 0.32 * math.cos(a), by, bz + 0.32 * math.sin(a)) for a in (0.0, 1.57, 3.14, 4.71)]
        r1 = [(mx + 0.24 * math.cos(a), my, mz + 0.24 * math.sin(a)) for a in (0.0, 1.57, 3.14, 4.71)]
        r2 = [(tx + 0.16 * math.cos(a), ty, tz + 0.16 * math.sin(a)) for a in (0.0, 1.57, 3.14, 4.71)]
        parts.append((*_make_loft_prism(r0, r1, cap0=False, cap1=False), trunk_c, MAT_WOOD, 0.0))
        parts.append((*_make_loft_prism(r1, r2, cap0=False, cap1=True), trunk_c, MAT_WOOD, 0.0))

        # 6 Drooping tropical palm fronds radiating from crown (tx, ty, tz)
        for fi in range(6):
            ang = fi * (math.tau / 6.0) + lean_x * 0.4
            ca, sa = math.cos(ang), math.sin(ang)
            px, pz = -sa, ca
            p0 = (tx, ty + 0.15, tz)
            p1 = (tx + ca * 1.45 + px * 0.48, ty + 0.62, tz + sa * 1.45 + pz * 0.48)
            p2 = (tx + ca * 1.45 - px * 0.48, ty + 0.62, tz + sa * 1.45 - pz * 0.48)
            p3 = (tx + ca * 3.10, ty - 0.55, tz + sa * 3.10)
            fv = np.array([p0, p1, p2, p3], F32)
            ft = np.array([[0, 1, 2], [0, 2, 1], [1, 3, 2], [1, 2, 3]], I32)
            parts.append((fv, ft, frond_hi if (fi & 1) == 0 else frond_lo, MAT_FOLIAGE, 0.05))

    return _pack_mesh_parts(parts)


def _build_lighthouse_template() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sunset Bay iconic red-and-white striped coastal lighthouse on a rocky headland!"""
    rock_a = hex_rgb("#684852")
    rock_b = hex_rgb("#4e3644")
    white = hex_rgb("#fff4ea")
    red = hex_rgb("#e8303e")
    iron = hex_rgb("#242434")
    lantern = hex_rgb("#fff4a8")

    parts = [
        # Rocky coastal promontory plunging below waterline
        (*_make_cone_ring(0.0, 0.0, -2.0, 3.2, 10.5, 5.2, n_seg=8, cap0=False, cap1=True, rz_scale=1.12), rock_a, MAT_TERRAIN, 0.02),
        (*_make_cone_ring(-3.8, 2.4, -1.8, 2.6, 5.5, 1.4, n_seg=6, cap0=False, cap1=True), rock_b, MAT_TERRAIN, 0.0),
        # Alternating red & white striped lighthouse tower
        (*_make_cone_ring(0.0, 0.0, 3.0, 6.2, 2.55, 2.28, n_seg=8, cap0=False, cap1=False), white, MAT_METAL, 0.06),
        (*_make_cone_ring(0.0, 0.0, 6.2, 9.2, 2.28, 2.02, n_seg=8, cap0=False, cap1=False), red, MAT_METAL, 0.08),
        (*_make_cone_ring(0.0, 0.0, 9.2, 12.2, 2.02, 1.76, n_seg=8, cap0=False, cap1=False), white, MAT_METAL, 0.06),
        (*_make_cone_ring(0.0, 0.0, 12.2, 15.0, 1.76, 1.52, n_seg=8, cap0=False, cap1=False), red, MAT_METAL, 0.08),
        # Iron gallery balcony
        (*_make_cone_ring(0.0, 0.0, 15.0, 15.7, 2.15, 2.15, n_seg=8, cap0=True, cap1=True), iron, MAT_METAL, 0.0),
        # Bright glowing golden lantern glass room
        (*_make_cone_ring(0.0, 0.0, 15.7, 17.6, 1.38, 1.38, n_seg=8, cap0=False, cap1=False), lantern, MAT_GLOW, 0.95),
        # Crimson cupola roof spire
        (*_make_cone_ring(0.0, 0.0, 17.6, 20.2, 1.62, 0.0, n_seg=8, cap0=True, cap1=False), red, MAT_METAL, 0.12),
    ]
    return _pack_mesh_parts(parts)


def _build_pier_template() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sunset Bay weathered timber harbor pier deck on wooden pilings + warm glowing dock lanterns."""
    wood_d = hex_rgb("#6c4430")
    wood_l = hex_rgb("#8c5c42")
    piling = hex_rgb("#483024")
    lamp = hex_rgb("#ffd668")

    parts: list[tuple] = []
    # Main wooden deck stretching 20m along Z
    parts.append((*_make_box_tris(-2.8, 2.8, 1.45, 1.90, -10.0, 10.0), wood_l, MAT_WOOD, 0.02))
    parts.append((*_make_box_tris(-2.9, 2.9, 1.18, 1.48, -10.1, 10.1), wood_d, MAT_WOOD, 0.0))
    # Timber pilings plunging deep below wave troughs (-2.2m) + bollard posts
    for pz in (-8.5, -2.8, 2.8, 8.5):
        for sx in (-2.4, 2.4):
            parts.append((*_make_box_tris(sx - 0.34, sx + 0.34, -2.2, 2.65, pz - 0.34, pz + 0.34), piling, MAT_WOOD, 0.0))
        # Warm glowing harbor lantern on channel-facing posts
        parts.append((*_make_box_tris(-2.65, -2.15, 2.65, 3.22, pz - 0.25, pz + 0.25), lamp, MAT_GLOW, 0.88))
        parts.append((*_make_box_tris(2.15, 2.65, 2.65, 3.22, pz - 0.25, pz + 0.25), lamp, MAT_GLOW, 0.88))
    return _pack_mesh_parts(parts)


def _build_skyline_template(style: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Twilight City neon waterfront skyscraper cluster with glowing window ribbons & spires!"""
    wall_a = hex_rgb("#131a34")
    wall_b = hex_rgb("#1c2448")
    seawall = hex_rgb("#242e52")
    cyan = hex_rgb("#2ef4ff")
    pink = hex_rgb("#ff48d4")
    gold = hex_rgb("#ffd858")

    parts: list[tuple] = []
    # Deep concrete seawall apron extending well below wave troughs (zero water-gap!)
    parts.append((*_make_box_tris(-9.8, 9.8, -3.6, 1.9, -15.0, 15.0), seawall, MAT_METAL, 0.04))
    # Glowing waterline neon safety strip
    parts.append((*_make_box_tris(-10.0, 10.0, 1.45, 1.92, -15.1, 15.1), cyan if (style & 1) == 0 else pink, MAT_GLOW, 0.68))

    # 3 stepped harbor skyscrapers with architectural corner piers + inset glowing window panes
    specs = (
        (-1.8, -7.8, 5.4, 5.6, 25.0, wall_a, cyan, gold),
        (1.2, 0.6, 6.0, 6.4, 35.0, wall_b, pink, cyan),
        (-1.0, 8.6, 5.0, 5.2, 19.5, wall_a, gold, pink),
    ) if (style & 1) == 0 else (
        (0.6, -8.2, 5.6, 5.6, 31.0, wall_b, gold, cyan),
        (-1.2, 0.2, 5.4, 6.0, 22.0, wall_a, cyan, pink),
        (1.4, 8.4, 6.0, 5.8, 39.0, wall_b, pink, gold),
    )
    for bx, bz, bw, bd, bh, wc, acc1, acc2 in specs:
        hw, hd = bw * 0.5, bd * 0.5
        parts.append((*_make_box_tris(bx - hw, bx + hw, 1.8, bh, bz - hd, bz + hd), wc, MAT_METAL, 0.04))
        # Crisp segmented glowing window panes (dark vertical corner mullions frame every floor!)
        n_bands = max(3, int(bh / 4.8))
        for k in range(n_bands):
            wy = 4.6 + k * 4.2
            if wy + 1.0 >= bh - 1.2:
                break
            col_w = acc1 if (k % 2 == 0) else acc2
            # Two lit window bays per facade face -> unmistakable skyscraper windows!
            for off_z in (-hd * 0.44, hd * 0.44):
                parts.append((*_make_box_tris(bx - hw - 0.14, bx + hw + 0.14, wy, wy + 1.05, bz + off_z - 0.72, bz + off_z + 0.72), col_w, MAT_GLOW, 0.72))
            for off_x in (-hw * 0.44, hw * 0.44):
                parts.append((*_make_box_tris(bx + off_x - 0.72, bx + off_x + 0.72, wy, wy + 1.05, bz - hd - 0.14, bz + hd + 0.14), col_w, MAT_GLOW, 0.72))
        # Glowing neon rooftop crown & radio beacon spire
        parts.append((*_make_box_tris(bx - hw * 0.74, bx + hw * 0.74, bh, bh + 1.25, bz - hd * 0.74, bz + hd * 0.74), acc1, MAT_GLOW, 0.82))
        parts.append((*_make_cone_ring(bx, bz, bh + 1.25, bh + 6.8, 0.44, 0.0, n_seg=4, cap0=False, cap1=False), acc2, MAT_GLOW, 0.88))

    return _pack_mesh_parts(parts)


# Precomputed module-level template caches (built once at import, < 180 KB total!)
JETSKI_TEMPLATES = {k: build_jetski_template(k) for k in ("gemma", "neon", "kimi", "dipsy")}
BUOY_TEMPLATES = {
    True: _build_buoy_template(True),   # Red = pass RIGHT
    False: _build_buoy_template(False), # Yellow = pass LEFT
}
RAMP_TEMPLATE = _build_ramp_template()
DOLPHIN_TEMPLATE = _build_dolphin_template()
ARCH_TEMPLATES = {
    v: _build_arch_template(v) for v in ("dolphin_park", "sunset_bay", "twilight_city")
}
PALM_ISLAND_TEMPLATES = tuple(_build_palm_island_template(i) for i in range(3))
LIGHTHOUSE_TEMPLATE = _build_lighthouse_template()
PIER_TEMPLATE = _build_pier_template()
SKYLINE_TEMPLATES = tuple(_build_skyline_template(i) for i in range(2))


# -----------------------------------------------------------------------------
# Endless Seeded Forward-Streaming Wave Race 64 Marine Course
# -----------------------------------------------------------------------------
@dataclass
class BuoyItem:
    uid: int
    s: float
    x: float
    is_red: bool      # True = RED (pass right, +x); False = YELLOW (pass left, -x)
    flash: float = 0.0


@dataclass
class RampItem:
    uid: int
    s_lip: float      # forward lip coordinate (entry is at s_lip - length)
    x: float
    length: float = 7.6
    half_w: float = 2.65
    lip_h: float = 2.10


@dataclass
class LandmarkItem:
    uid: int
    s: float
    x: float
    kind: str         # "island", "lighthouse", "pier", "skyline"
    style: int
    scale: float
    yaw: float
    side: float


@dataclass
class DolphinPod:
    uid: int
    s: float
    x: float
    side: float
    phase: float
    period: float


_BUF_N = 256
_BUF_MASK = _BUF_N - 1


class StreamingWaterCourse:
    """Endless seeded forward-streaming Wave Race 64 ocean course with O(1) bounded memory."""

    def __init__(self, variant: str = "dolphin_park", seed: int | None = None):
        self.variant = variant
        salt = {"dolphin_park": 6401, "sunset_bay": 6402, "twilight_city": 6403}.get(variant, 6401)
        self._rng = np.random.default_rng((int(seed) * 131 + salt) if seed is not None else salt)

        # Ring buffer of 1m centerline nodes (`cx`, `cxd`, `curv`)
        self._cx = np.zeros(_BUF_N, dtype=np.float64)
        self._cxd = np.zeros(_BUF_N, dtype=np.float32)
        self._curv = np.zeros(_BUF_N, dtype=np.float32)

        self._head_s: int = -30
        self._head_x: float = 0.0
        self._head_dx: float = 0.0
        self._seg_rem: int = 0
        self._seg_curv: float = 0.0
        self._turn_sign: int = 1
        self._seg_idx: int = 0

        self._uid: int = 1
        self._next_buoy_s: float = 28.0
        self._next_buoy_red: bool = True
        self._next_ramp_s: float = 138.0
        self._next_gate_s: float = 48.0
        self._next_lm_s: float = 38.0
        self._next_lm_side: float = 1.0
        self._next_dolphin_s: float = 34.0

        self.buoys: list[BuoyItem] = []
        self.ramps: list[RampItem] = []
        self.gates: list[tuple[float, float]] = []     # (s, x_center)
        self.landmarks: list[LandmarkItem] = []
        self.dolphins: list[DolphinPod] = []

        # Seed flat lead-in from s = -30 .. +25
        for si in range(-30, 26):
            idx = si & _BUF_MASK
            self._cx[idx] = 0.0
            self._cxd[idx] = 0.0
            self._curv[idx] = 0.0
            self._head_s = si
        self.advance_to(240.0)

    def _pick_next_segment(self) -> None:
        idx = self._seg_idx
        self._seg_idx += 1
        if idx == 0:
            self._seg_rem = 55
            self._seg_curv = 0.0
            return
        if idx == 1:
            self._seg_rem = 75
            self._seg_curv = 0.0048
            self._turn_sign = 1
            return
        if idx == 2:
            self._seg_rem = 50
            self._seg_curv = 0.0
            return
        if idx == 3:
            self._seg_rem = 80
            self._seg_curv = -0.0052
            self._turn_sign = -1
            return

        if idx % 2 == 0:
            self._seg_rem = int(self._rng.integers(42, 76))
            self._seg_curv = 0.0
        else:
            # Keep heading bounded (`|dx| < 0.42`) so water horizon stays wide & sweeping
            if self._head_dx > 0.26:
                self._turn_sign = -1
            elif self._head_dx < -0.26:
                self._turn_sign = 1
            else:
                self._turn_sign = -self._turn_sign if float(self._rng.random()) < 0.78 else self._turn_sign
            self._seg_rem = int(self._rng.integers(58, 96))
            self._seg_curv = float(self._turn_sign) * float(self._rng.uniform(0.0036, 0.0068))

    def advance_to(self, target_s: float) -> None:
        t_i = int(math.ceil(target_s))
        while self._head_s < t_i:
            if self._seg_rem <= 0:
                self._pick_next_segment()
            self._seg_rem -= 1
            self._head_s += 1
            # Smooth curvature steering with gentle damping toward forward axis
            c = self._seg_curv
            if abs(self._head_dx) > 0.40 and c * self._head_dx > 0.0:
                c = 0.0
            self._head_dx = max(-0.44, min(0.44, self._head_dx + c - 0.0018 * self._head_dx))
            self._head_x += self._head_dx

            idx = self._head_s & _BUF_MASK
            self._cx[idx] = self._head_x
            self._cxd[idx] = F32(self._head_dx)
            self._curv[idx] = F32(c)
            self._spawn_at(float(self._head_s), self._head_x)

    def _spawn_at(self, s: float, cx: float) -> None:
        # 1. Start/Finish Pontoon Gate
        if s >= self._next_gate_s:
            self.gates.append((s, cx))
            self._next_gate_s = s + float(self._rng.uniform(210.0, 260.0))

        # 2. Floating Chevron Jump Ramps
        if s >= self._next_ramp_s:
            # Place ramp cleanly inside racing corridor, avoiding gate overlap
            if all(abs(s - gs) > 18.0 for gs, _ in self.gates[-2:]):
                rx = cx + float(self._rng.uniform(-2.6, 2.6))
                self.ramps.append(RampItem(uid=self._uid, s_lip=s, x=rx))
                self._uid += 1
                self._next_ramp_s = s + float(self._rng.uniform(118.0, 158.0))
            else:
                self._next_ramp_s = s + 22.0

        # 3. Red (pass right) & Yellow (pass left) Slalom Buoys
        if s >= self._next_buoy_s:
            near_ramp = any(abs(s - r.s_lip) < 13.0 for r in self.ramps[-2:])
            near_gate = any(abs(s - gs) < 8.0 for gs, _ in self.gates[-2:])
            if not near_ramp and not near_gate:
                is_red = self._next_buoy_red
                self._next_buoy_red = not is_red
                # Red buoy sits left of center so racers carve right around it; Yellow sits right!
                lat_off = (-float(self._rng.uniform(1.8, 3.8)) if is_red else float(self._rng.uniform(1.8, 3.8)))
                self.buoys.append(BuoyItem(uid=self._uid, s=s, x=cx + lat_off, is_red=is_red))
                self._uid += 1
                # Also drop an outer channel boundary marker buoy occasionally
                if float(self._rng.random()) < 0.35:
                    out_s = 1.0 if is_red else -1.0
                    self.buoys.append(BuoyItem(uid=self._uid, s=s + 1.5, x=cx + out_s * 10.6, is_red=not is_red))
                    self._uid += 1
            self._next_buoy_s = s + float(self._rng.uniform(17.5, 24.0))

        # 4. Variant-specific Flanking Landmarks (Palm Islands / Lighthouse & Piers / Neon Skyline)
        if s >= self._next_lm_s:
            side = self._next_lm_side
            self._next_lm_side = -side
            v = self.variant
            if v == "dolphin_park":
                off = float(self._rng.uniform(25.0, 38.0))
                style = int(self._rng.integers(0, len(PALM_ISLAND_TEMPLATES)))
                sc = float(self._rng.uniform(0.95, 1.38))
                self.landmarks.append(
                    LandmarkItem(self._uid, s, cx + side * off, "island", style, sc, float(self._rng.uniform(0.0, math.tau)), side)
                )
                self._uid += 1
                self._next_lm_s = s + float(self._rng.uniform(42.0, 66.0))
            elif v == "sunset_bay":
                # Guarantee iconic lighthouse & wooden lantern pier right in opening bay vista!
                lm_n = len(self.landmarks)
                is_lh = (lm_n == 1) or (lm_n > 1 and float(self._rng.random()) < 0.45)
                if is_lh:
                    off = float(self._rng.uniform(24.0, 33.0))
                    self.landmarks.append(
                        LandmarkItem(self._uid, s, cx + side * off, "lighthouse", 0, float(self._rng.uniform(1.00, 1.25)), 0.0, side)
                    )
                else:
                    off = float(self._rng.uniform(19.0, 25.0))
                    self.landmarks.append(
                        LandmarkItem(self._uid, s, cx + side * off, "pier", 0, 1.0, 0.0, side)
                    )
                self._uid += 1
                self._next_lm_s = s + float(self._rng.uniform(32.0, 48.0))
            else:
                # Twilight City: lush glowing waterfront skyline framing the bay flanks!
                off = float(self._rng.uniform(31.0, 41.0))
                style = int(self._rng.integers(0, len(SKYLINE_TEMPLATES)))
                sc = float(self._rng.uniform(0.95, 1.28))
                self.landmarks.append(
                    LandmarkItem(self._uid, s, cx + side * off, "skyline", style, sc, 0.0, side)
                )
                self._uid += 1
                self._next_lm_s = s + float(self._rng.uniform(28.0, 42.0))

        # 5. Dolphin Park Leaping Dolphins!
        if self.variant == "dolphin_park" and s >= self._next_dolphin_s:
            side = -1.0 if float(self._rng.random()) < 0.5 else 1.0
            off = float(self._rng.uniform(7.5, 12.2))
            self.dolphins.append(
                DolphinPod(
                    uid=self._uid,
                    s=s,
                    x=cx + side * off,
                    side=side,
                    phase=float(self._rng.uniform(0.0, math.tau)),
                    period=float(self._rng.uniform(2.3, 3.1)),
                )
            )
            self._uid += 1
            self._next_dolphin_s = s + float(self._rng.uniform(22.0, 32.0))

    def spawn_drop_ramp(self, s_lip: float) -> None:
        """Spawn an exciting floating chevron jump ramp ahead when a musical drop hits!"""
        if any(abs(r.s_lip - s_lip) < 42.0 for r in self.ramps):
            return
        self.advance_to(s_lip + 30.0)
        cx, _, _ = self.spine_at(s_lip)
        rx = cx + float(self._rng.uniform(-2.0, 2.0))
        self.ramps.append(RampItem(uid=self._uid, s_lip=s_lip, x=rx))
        self._uid += 1

    def prune_behind(self, min_s: float) -> None:
        if self.buoys and self.buoys[0].s < min_s:
            self.buoys = [b for b in self.buoys if b.s >= min_s]
        if self.ramps and self.ramps[0].s_lip < min_s - 12.0:
            self.ramps = [r for r in self.ramps if r.s_lip >= min_s - 12.0]
        if self.gates and self.gates[0][0] < min_s - 10.0:
            self.gates = [g for g in self.gates if g[0] >= min_s - 10.0]
        if self.landmarks and self.landmarks[0].s < min_s - 40.0:
            self.landmarks = [lm for lm in self.landmarks if lm.s >= min_s - 40.0]
        if self.dolphins and self.dolphins[0].s < min_s - 15.0:
            self.dolphins = [d for d in self.dolphins if d.s >= min_s - 15.0]

    def spine_at(self, s: float) -> tuple[float, float, float]:
        """Return `(cx, cxd, curv)` linearly interpolated at world progress `s`."""
        s_cl = min(float(s), float(self._head_s - 1))
        s_cl = max(s_cl, float(self._head_s - _BUF_N + 4))
        i0 = int(math.floor(s_cl))
        a = s_cl - i0
        k0 = i0 & _BUF_MASK
        k1 = (i0 + 1) & _BUF_MASK
        cx = float(self._cx[k0] + (self._cx[k1] - self._cx[k0]) * a)
        cxd = float(self._cxd[k0] + (self._cxd[k1] - self._cxd[k0]) * a)
        curv = float(self._curv[k0] + (self._curv[k1] - self._curv[k0]) * a)
        return cx, cxd, curv

    def ramp_surface_at(
        self, x: float, s: float, wf: WaveField, s_origin: float, x_origin: float = 0.0
    ) -> tuple[float | None, float, RampItem | None]:
        """If `(x, s)` is on a floating ramp deck, return `(y_surface, slope_dy_ds, ramp)`."""
        for r in self.ramps:
            ds = r.s_lip - s
            if -0.25 <= ds <= r.length + 0.35 and abs(x - r.x) <= r.half_w + 0.35:
                u = max(0.0, min(1.0, (r.length - ds) / max(r.length, 0.5)))
                z_r = -(r.s_lip - 0.5 * r.length - s_origin)
                wh, _, _ = wf.sample_scalar(r.x - x_origin, z_r)
                y_deck = wh * 0.55 + 0.08 + u * r.lip_h
                slope = r.lip_h / max(r.length, 0.5)
                return y_deck, slope, r
        return None, 0.0, None
