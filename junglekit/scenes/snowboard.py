# SPDX-License-Identifier: AGPL-3.0-or-later
"""1080° Alpine Shred — endless procedural N64 3D alpine snowboarding with Neon-chan & Gemma-chan.

Wave 2 architecture:
- Seeded forward-streaming procedural alpine mountain (`_AlpineStream`, inspired
  by StasisKit's `garden_world.py`): generates endless non-repeating alpine zones
  ahead from `self.rng` (wide sunlit powder bowls, relaxed glade straightaways,
  sweeping banked chutes, forested pine slaloms, dramatic asymmetric rocky cliff
  overlooks, timber chalet & ski-lift village passes, and rolling frozen ridges)
  and recycles behind the camera with strictly bounded RAM (< 1 MB).
- Exact single-source-of-truth heightfield LUT + guaranteed full-range 68-step
  stratified ray-heightfield casting (`0.5m .. 195m`) + 4 bisection steps, writing
  exact camera-forward `zc` into `fb.zbuf` so foreground snow crests 100% cleanly
  occlude distant trees, rocks, fences, and chalets behind them.
- Comfy, flowing N64 carving with rare, eventful big-air kickers (~every 16-32
  bars) spawned dynamically ahead on real musical transitions (build -> drop,
  `is_drop` edge, `section` / `track_index` shifts, or big fill surges).
- Full 3D Neon-chan & Gemma-chan carving on custom faceted snowboards with dual
  carved snow tracks, grounded drop shadows, sparkling powder roostertails,
  drifting cloud shadows, and evolving snowfall intensity.
"""

from __future__ import annotations

from collections import deque
import math

import numpy as np

from ..telemetry import Telemetry
from ..util import periodic_noise
from ._characters import GEMMA, NEON, draw_gemma_3d, draw_neon_3d
from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    MAT_SKY,
    MAT_SNOW,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WOOD,
    Camera3D,
    FrameBuffer3D,
    add_bloom,
    apply_vignette,
    blit_semantic,
    draw_line_3d,
    draw_volumetric_beam_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    tonemap_soft,
    v3,
)
from .base import Scene

# -----------------------------------------------------------------------------
# Streaming Mountain & Ray-Cast Constants
# -----------------------------------------------------------------------------
_BUF_N = 256                  # Power-of-two ring buffer of 1m alpine slices
_BUF_MASK = _BUF_N - 1
_WIN_BACK = 18                # Meters behind s_origin kept in frame window
_WIN_FWD = 205                # Meters ahead of s_origin kept in frame window
_WIN_LEN = _WIN_BACK + _WIN_FWD + 1  # 224 contiguous float32 entries

_KICKER_H = 1.90              # Sculpted tabletop snow kicker lip height (m)
_KICKER_HALF_W = 4.0          # Wide tabletop half-width (m)

_TRAIL_LEN = 76               # Carved track samples per rider
_MAX_SPRAY = 176              # Dense billowing powder roostertail particle pool
_NUM_FLAKES = 112             # Parallax 3D snowflakes (active count drifts with weather!)
_WIN_SLOTS_BASE = np.arange(_WIN_LEN, dtype=I32)
_WIN_DS_IDX = np.arange(_WIN_LEN, dtype=F32)

# Guaranteed full-range stratified depth schedule (zc in meters: 0.45m .. 195.0m)
_N_RAY_STEPS = 36
_RAY_T = (
    0.45 + 194.55 * (np.linspace(0.0, 1.0, _N_RAY_STEPS, dtype=F32) ** 2.04)
).astype(F32)
_RAY_MISS = np.int16(127)
_CLOUD_TEX = periodic_noise(128, 128, beta=2.6, seed=1080)


# -----------------------------------------------------------------------------
# Procedural Alpine Zone Archetypes (non-repeating endless mountain variety!)
# -----------------------------------------------------------------------------
_ZONE_DEFS = {
    "glade_straight": dict(
        len_range=(125.0, 185.0),
        hw=(9.2, 11.0),
        bank_l=(2.8, 4.4),
        bank_r=(2.8, 4.4),
        grade=(0.17, 0.28),
        curv_amp=0.0045,
        straight_p=0.68,
        pine_p=0.55,
        outer_pine_p=0.45,
        gate_step=28,
        rock_p=0.04,
        chalet_p=0.012,
        lift_p=0.0,
        mogul=0.08,
        asymmetric=False,
    ),
    "powder_bowl": dict(
        len_range=(135.0, 200.0),
        hw=(11.2, 13.8),
        bank_l=(2.0, 3.4),
        bank_r=(2.0, 3.4),
        grade=(0.18, 0.30),
        curv_amp=0.0085,
        straight_p=0.42,
        pine_p=0.28,
        outer_pine_p=0.30,
        gate_step=44,
        rock_p=0.03,
        chalet_p=0.008,
        lift_p=0.0,
        mogul=0.14,
        asymmetric=False,
    ),
    "pine_slalom": dict(
        len_range=(130.0, 190.0),
        hw=(7.6, 8.9),
        bank_l=(3.8, 5.4),
        bank_r=(3.8, 5.4),
        grade=(0.21, 0.31),
        curv_amp=0.0115,
        straight_p=0.28,
        pine_p=0.92,
        outer_pine_p=0.72,
        gate_step=18,
        rock_p=0.05,
        chalet_p=0.005,
        lift_p=0.0,
        mogul=0.09,
        asymmetric=False,
    ),
    "alpine_chute": dict(
        len_range=(125.0, 180.0),
        hw=(7.5, 9.0),
        bank_l=(5.8, 7.6),
        bank_r=(5.8, 7.6),
        grade=(0.24, 0.36),
        curv_amp=0.0145,
        straight_p=0.20,
        pine_p=0.60,
        outer_pine_p=0.45,
        gate_step=24,
        rock_p=0.10,
        chalet_p=0.0,
        lift_p=0.0,
        mogul=0.11,
        asymmetric=False,
    ),
    "cliff_overlook": dict(
        len_range=(130.0, 185.0),
        hw=(8.6, 10.2),
        bank_l=(9.5, 12.5),
        bank_r=(-2.8, -1.6),
        grade=(0.19, 0.30),
        curv_amp=0.0095,
        straight_p=0.40,
        pine_p=0.62,
        outer_pine_p=0.35,
        gate_step=34,
        rock_p=0.22,
        chalet_p=0.006,
        lift_p=0.0,
        mogul=0.10,
        asymmetric=True,
    ),
    "village_pass": dict(
        len_range=(135.0, 190.0),
        hw=(9.0, 10.8),
        bank_l=(3.4, 5.0),
        bank_r=(3.4, 5.0),
        grade=(0.18, 0.27),
        curv_amp=0.0070,
        straight_p=0.52,
        pine_p=0.48,
        outer_pine_p=0.42,
        gate_step=32,
        rock_p=0.04,
        chalet_p=0.055,
        lift_p=1.0,
        mogul=0.07,
        asymmetric=False,
    ),
    "frozen_ridge": dict(
        len_range=(130.0, 185.0),
        hw=(8.4, 10.2),
        bank_l=(2.6, 4.6),
        bank_r=(2.6, 4.6),
        grade=(0.07, 0.42),  # Dramatic alpine hill crests & steep plunges!
        curv_amp=0.0090,
        straight_p=0.44,
        pine_p=0.50,
        outer_pine_p=0.36,
        gate_step=28,
        rock_p=0.18,
        chalet_p=0.006,
        lift_p=0.0,
        mogul=0.17,
        asymmetric=False,
    ),
}
_ZONE_NAMES = tuple(_ZONE_DEFS.keys())


# -----------------------------------------------------------------------------
# Variant Visual Palettes (sculpted N64 alpine color harmony, never flat white!)
# -----------------------------------------------------------------------------
_LOOKS = {
    "bluebird": {
        "sky_zen": hex_rgb("#0a3498"),
        "sky_mid": hex_rgb("#1c6cd8"),
        "sky_hor": hex_rgb("#96d6fc"),
        "fog": hex_rgb("#9ad2f6"),
        "sun_dir": normalize3(v3(0.42, 0.44, -0.79)),
        "light_dir": normalize3(v3(0.62, 0.64, 0.45)),
        "light_col": hex_rgb("#fff6e0"),
        "sun_col": hex_rgb("#fff8df"),
        "sun_halo": hex_rgb("#8ad0ff"),
        "cloud_hi": hex_rgb("#ffffff"),
        "cloud_lo": hex_rgb("#88b2dc"),
        "snow_lit": hex_rgb("#e6f2ff"),
        "snow_sh": hex_rgb("#4874bc"),
        "bank_lit": hex_rgb("#d2e6fc"),
        "bank_sh": hex_rgb("#345ca4"),
        "cliff_rock": hex_rgb("#3d4d68"),
        "carve_col": hex_rgb("#224992"),
        "shadow_col": hex_rgb("#132e68"),
        "mtn_snow": hex_rgb("#eef6ff"),
        "mtn_rock": hex_rgb("#35486c"),
        "mtn_amb_sky": hex_rgb("#3c68b2"),
        "mtn_amb_gnd": hex_rgb("#1a2f5e"),
        "pine_dark": hex_rgb("#0d3626"),
        "pine_mid": hex_rgb("#1d5b3e"),
        "pine_snow": hex_rgb("#e4f2ff"),
        "wood": hex_rgb("#6e4426"),
        "chalet_win": hex_rgb("#ffba44"),
        "flag_r": hex_rgb("#f02c3d"),
        "flag_b": hex_rgb("#1a6aff"),
        "spray_col": hex_rgb("#f4faff"),
        "flake_col": hex_rgb("#ffffff"),
        "bloom_th": 0.80,
        "bloom_str": 0.24,
        "exposure": 0.98,
        "vignette": 0.13,
        "night": False,
        "hud_fg": (0.94, 0.98, 1.0),
        "hud_acc": (0.36, 0.92, 1.0),
        "hud_gold": (1.0, 0.86, 0.26),
    },
    "alpenglow": {
        "sky_zen": hex_rgb("#191e56"),
        "sky_mid": hex_rgb("#84407c"),
        "sky_hor": hex_rgb("#f79b5e"),
        "fog": hex_rgb("#e69774"),
        "sun_dir": normalize3(v3(-0.30, 0.23, -0.92)),
        "light_dir": normalize3(v3(-0.66, 0.42, 0.62)),
        "light_col": hex_rgb("#ffbe80"),
        "sun_col": hex_rgb("#ffe29e"),
        "sun_halo": hex_rgb("#ff8852"),
        "cloud_hi": hex_rgb("#ffd6a4"),
        "cloud_lo": hex_rgb("#6c487c"),
        "snow_lit": hex_rgb("#ffe2ce"),
        "snow_sh": hex_rgb("#4e4688"),
        "bank_lit": hex_rgb("#f2c4b0"),
        "bank_sh": hex_rgb("#3a346e"),
        "cliff_rock": hex_rgb("#4a3a5e"),
        "carve_col": hex_rgb("#32296a"),
        "shadow_col": hex_rgb("#1f184a"),
        "mtn_snow": hex_rgb("#ffc69c"),
        "mtn_rock": hex_rgb("#43365e"),
        "mtn_amb_sky": hex_rgb("#684a86"),
        "mtn_amb_gnd": hex_rgb("#261d46"),
        "pine_dark": hex_rgb("#12242d"),
        "pine_mid": hex_rgb("#24444a"),
        "pine_snow": hex_rgb("#f6c8b4"),
        "wood": hex_rgb("#643624"),
        "chalet_win": hex_rgb("#ffd25e"),
        "flag_r": hex_rgb("#ff3a4e"),
        "flag_b": hex_rgb("#3a8eff"),
        "spray_col": hex_rgb("#ffe8d8"),
        "flake_col": hex_rgb("#ffe2c8"),
        "bloom_th": 0.74,
        "bloom_str": 0.28,
        "exposure": 1.00,
        "vignette": 0.16,
        "night": False,
        "hud_fg": (1.0, 0.94, 0.88),
        "hud_acc": (1.0, 0.72, 0.44),
        "hud_gold": (1.0, 0.88, 0.38),
    },
    "night_powder": {
        "sky_zen": hex_rgb("#030718"),
        "sky_mid": hex_rgb("#071634"),
        "sky_hor": hex_rgb("#122a52"),
        "fog": hex_rgb("#0e2144"),
        "sun_dir": normalize3(v3(0.32, 0.40, -0.86)),
        "light_dir": normalize3(v3(0.48, 0.72, 0.50)),
        "light_col": hex_rgb("#78acff"),
        "sun_col": hex_rgb("#e0f2ff"),
        "sun_halo": hex_rgb("#3a74ba"),
        "cloud_hi": hex_rgb("#264470"),
        "cloud_lo": hex_rgb("#0d1a34"),
        "snow_lit": hex_rgb("#5482c4"),
        "snow_sh": hex_rgb("#12203e"),
        "bank_lit": hex_rgb("#385d96"),
        "bank_sh": hex_rgb("#0c162e"),
        "cliff_rock": hex_rgb("#151f38"),
        "carve_col": hex_rgb("#123468"),
        "shadow_col": hex_rgb("#060d20"),
        "mtn_snow": hex_rgb("#4872ae"),
        "mtn_rock": hex_rgb("#111b32"),
        "mtn_amb_sky": hex_rgb("#19315a"),
        "mtn_amb_gnd": hex_rgb("#070e20"),
        "pine_dark": hex_rgb("#06161c"),
        "pine_mid": hex_rgb("#0f2c34"),
        "pine_snow": hex_rgb("#4f7cb8"),
        "wood": hex_rgb("#34221a"),
        "chalet_win": hex_rgb("#ffc850"),
        "flag_r": hex_rgb("#ff3868"),
        "flag_b": hex_rgb("#32dcff"),
        "spray_col": hex_rgb("#a6e4ff"),
        "flake_col": hex_rgb("#cceeff"),
        "bloom_th": 0.56,
        "bloom_str": 0.34,
        "exposure": 1.02,
        "vignette": 0.18,
        "night": True,
        "hud_fg": (0.86, 0.96, 1.0),
        "hud_acc": (0.24, 0.95, 1.0),
        "hud_gold": (1.0, 0.48, 0.88),
    },
}


# -----------------------------------------------------------------------------
# Fast Helpers & Shared Low-Poly N64 Geometry Templates (< 45 KB RAM!)
# -----------------------------------------------------------------------------
def _hash_u(n: int, salt: int = 0) -> float:
    x = ((int(n) * 2654435761) ^ (int(salt) * 2246822519) ^ 0x9E3779B9) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    return (x & 0xFFFFFF) / 16777216.0


def _rot_ypr(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp],
            [cp * sr,                 cp * cr,               -sp],
            [-sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp],
        ],
        F32,
    )


def _build_mountain_ring() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build two concentric sculpted alpine massif rings with asymmetric ridge shoulders & snow couloirs."""
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    snow_mask: list[float] = []
    tri_dirs: list[list[float]] = []

    def add_peak(az: float, rad: float, base_y: float, peak_h: float, half_ang: float, twist: float, snow_frac: float):
        # Broad flaring alpine piedmont: narrow craggy summit -> flared snowline shoulder -> wide sloping base!
        a_ml = az - half_ang * 0.48
        a_mr = az + half_ang * 0.48
        a_bl = az - half_ang * 1.16
        a_br = az + half_ang * 1.16
        r_mid_in = rad * 0.935
        r_mid_out = rad * 1.065
        r_base_in = rad * 0.78
        r_base_out = rad * 1.22
        snow_y = base_y + peak_h * snow_frac

        v_idx = len(verts)
        ap_az = az + twist * half_ang * 0.30
        verts.append([math.sin(ap_az) * rad, base_y + peak_h, -math.cos(ap_az) * rad])
        # Asymmetric shoulder ridges at snowline (creates natural rugged Alpine peaks instead of boxy prisms!)
        sh_l = 0.05 * (1.0 + twist * 0.45)
        sh_r = 0.04 * (1.0 - twist * 0.45)
        mid_pts = [
            (a_ml, rad * 0.985, snow_y + peak_h * sh_l),
            (az - twist * 0.035, r_mid_in, snow_y - peak_h * 0.04),
            (a_mr, rad * 0.985, snow_y + peak_h * sh_r),
            (az + twist * 0.035, r_mid_out, snow_y),
        ]
        for pa, pr, py in mid_pts:
            verts.append([math.sin(pa) * pr, py, -math.cos(pa) * pr])
        # Wide outward-sloping piedmont foothills (positive nrm.y ~0.45..0.80, zero vertical slab walls!)
        base_pts = [
            (a_bl, rad * 0.95, base_y),
            (az, r_base_in, base_y - 6.0),
            (a_br, rad * 0.95, base_y),
            (az, r_base_out, base_y - 6.0),
        ]
        for pa, pr, py in base_pts:
            verts.append([math.sin(pa) * pr, py, -math.cos(pa) * pr])

        pdir = [math.sin(az), 0.0, -math.cos(az)]
        # Mix partial snow couloir on one front lower ridge facet for rich glacier variation!
        couloir = 0.62 if twist > 0.0 else 0.20
        couloir_r = 0.20 if twist > 0.0 else 0.62
        for f0, f1, f2, sm in (
            (0, 1, 2, 1.0), (0, 2, 3, 1.0), (0, 3, 4, 1.0), (0, 4, 1, 1.0),
            (1, 5, 6, couloir), (1, 6, 2, 0.44), (2, 6, 7, 0.36), (2, 7, 3, couloir_r),
            (3, 7, 8, 0.14), (3, 8, 4, 0.14), (4, 8, 5, 0.14), (4, 5, 1, 0.14),
        ):
            tris.append([v_idx + f0, v_idx + f1, v_idx + f2])
            snow_mask.append(sm)
            tri_dirs.append(pdir)

    n_far = 28
    for i in range(n_far):
        az = (i + 0.38 * (_hash_u(i, 11) - 0.5)) * (math.tau / n_far)
        rad = 320.0 + 38.0 * _hash_u(i, 12)
        h = 56.0 + 62.0 * (_hash_u(i, 13) ** 0.80)
        hw = (math.tau / n_far) * (0.86 + 0.36 * _hash_u(i, 14))
        tw = (_hash_u(i, 15) - 0.5) * 1.4
        add_peak(az, rad, -58.0, h + 36.0, hw, tw, 0.46 + 0.14 * _hash_u(i, 16))

    n_mid = 24
    for i in range(n_mid):
        az = (i + 0.5 + 0.34 * (_hash_u(i, 21) - 0.5)) * (math.tau / n_mid)
        rad = 225.0 + 26.0 * _hash_u(i, 22)
        h = 26.0 + 34.0 * _hash_u(i, 23)
        hw = (math.tau / n_mid) * (0.80 + 0.32 * _hash_u(i, 24))
        tw = (_hash_u(i, 25) - 0.5) * 1.2
        add_peak(az, rad, -52.0, h + 26.0, hw, tw, 0.52 + 0.14 * _hash_u(i, 26))

    v_arr = np.array(verts, F32)
    t_arr = np.array(tris, I32)
    sm_arr = np.array(snow_mask, F32)
    td_arr = np.array(tri_dirs, F32)
    v0, v1, v2 = v_arr[t_arr[:, 0]], v_arr[t_arr[:, 1]], v_arr[t_arr[:, 2]]
    nrm = normalize3(np.cross(v1 - v0, v2 - v0))
    # Camera sits at ring center (0, +8, 0): permanently strip outward-facing back triangles (~50% fewer tris!)
    ctr = (v0 + v1 + v2) * F32(1.0 / 3.0)
    inward = (nrm[:, 0] * ctr[:, 0] + nrm[:, 2] * ctr[:, 2]) < F32(12.0)
    t_arr = np.ascontiguousarray(t_arr[inward])
    sm_arr = np.ascontiguousarray(sm_arr[inward])
    nrm = np.ascontiguousarray(nrm[inward])
    td_arr = np.ascontiguousarray(td_arr[inward])
    return v_arr, t_arr, sm_arr, nrm, td_arr


def _build_pine_template() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crisp N64 faceted 3-tier snow-capped alpine evergreen pine (unit height = 1.0)."""
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    roles: list[int] = []

    # 4-sided tapered wood trunk extending slightly below y=0 (-0.06) to anchor cleanly on slopes
    r0, r1, yt = 0.068, 0.042, 0.25
    for k in range(4):
        a = k * (math.pi * 0.5) + 0.4
        verts.append([math.cos(a) * r0, -0.06, math.sin(a) * r0])
    for k in range(4):
        a = k * (math.pi * 0.5) + 0.4
        verts.append([math.cos(a) * r1, yt, math.sin(a) * r1])
    for k in range(4):
        kn = (k + 1) % 4
        tris.append([kn, k, 4 + k])
        tris.append([kn, 4 + k, 4 + kn])
        roles.extend((0, 0))

    n_sides = 5
    tiers = (
        (0.18, 0.35, 0.54, 0.36, 0.21),
        (0.42, 0.59, 0.78, 0.28, 0.16),
        (0.66, 0.80, 1.00, 0.20, 0.105),
    )
    for ti, (yb, ym, yt_c, rb, rm) in enumerate(tiers):
        base_v = len(verts)
        rot = ti * 0.62
        for k in range(n_sides):
            a = k * (math.tau / n_sides) + rot
            verts.append([math.cos(a) * rb, yb, math.sin(a) * rb])
        for k in range(n_sides):
            a = k * (math.tau / n_sides) + rot
            verts.append([math.cos(a) * rm, ym, math.sin(a) * rm])
        apex = len(verts)
        verts.append([0.0, yt_c, 0.0])

        for k in range(n_sides):
            kn = (k + 1) % n_sides
            b0, b1 = base_v + k, base_v + kn
            m0, m1 = base_v + n_sides + k, base_v + n_sides + kn
            tris.append([b1, b0, m0])
            tris.append([b1, m0, m1])
            roles.extend((1 if ti == 0 else 2, 2))
            tris.append([m1, m0, apex])
            roles.append(3)

    return np.array(verts, F32), np.array(tris, I32), np.array(roles, U8)


def _build_snowboard_mesh(
    deck_main: np.ndarray,
    deck_tip: np.ndarray,
    deck_stripe: np.ndarray,
    base_col: np.ndarray,
    emissive_mask: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Crisp 3D twin-tip snowboard mesh centered at `(0, 0, 0)` along local `-Z` nose / `+Z` tail."""
    secs = (
        (-1.04, 0.14, 0.16, 0.12),
        (-0.78, 0.27, 0.055, 0.02),
        (-0.36, 0.25, 0.035, 0.00),
        (0.36, 0.25, 0.035, 0.00),
        (0.78, 0.27, 0.055, 0.02),
        (1.04, 0.14, 0.16, 0.12),
    )
    verts: list[list[float]] = []
    for z, hw, yt, yb in secs:
        verts.extend(([-hw, yt, z], [hw, yt, z], [-hw, yb, z], [hw, yb, z]))

    tris: list[list[int]] = []
    cols: list[np.ndarray] = []
    ems: list[float] = []
    seg_cols = (deck_tip, deck_stripe, deck_main, deck_stripe, deck_tip)
    seg_em = (emissive_mask, emissive_mask * 1.15, emissive_mask * 0.4, emissive_mask * 1.15, emissive_mask)

    for s in range(len(secs) - 1):
        a, b = s * 4, (s + 1) * 4
        tris.extend(([a + 0, b + 0, b + 1], [a + 0, b + 1, a + 1]))
        cols.extend((seg_cols[s], seg_cols[s]))
        ems.extend((seg_em[s], seg_em[s]))
        tris.extend(([a + 2, b + 3, b + 2], [a + 2, a + 3, b + 3]))
        cols.extend((base_col, base_col))
        ems.extend((emissive_mask * 0.65, emissive_mask * 0.65))
        tris.extend(([a + 0, a + 2, b + 2], [a + 0, b + 2, b + 0]))
        cols.extend((deck_stripe, deck_stripe))
        ems.extend((emissive_mask, emissive_mask))
        tris.extend(([a + 1, b + 3, a + 3], [a + 1, b + 1, b + 3]))
        cols.extend((deck_stripe, deck_stripe))
        ems.extend((emissive_mask, emissive_mask))

    return np.array(verts, F32), np.array(tris, I32), np.array(cols, F32), np.array(ems, F32)


def _build_chalet_template() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cozy alpine A-frame timber chalet mesh with foundation skirt for sloped ridges."""
    hw, hd, ye, yr = 2.6, 3.0, 2.3, 5.2
    ov = 0.65
    verts = np.array(
        [
            [-hw, -1.2, -hd], [hw, -1.2, -hd], [hw, -1.2, hd], [-hw, -1.2, hd],
            [-hw, ye, -hd], [hw, ye, -hd], [hw, ye, hd], [-hw, ye, hd],
            [0.0, yr, -hd], [0.0, yr, hd],
            [-hw - ov, ye - 0.3, -hd - ov], [hw + ov, ye - 0.3, -hd - ov],
            [hw + ov, ye - 0.3, hd + ov], [-hw - ov, ye - 0.3, hd + ov],
            [0.0, yr + 0.25, -hd - ov], [0.0, yr + 0.25, hd + ov],
            [-1.50, 0.90, hd + 0.06], [-0.42, 0.90, hd + 0.06],
            [-0.42, 1.90, hd + 0.06], [-1.50, 1.90, hd + 0.06],
            [0.42, 0.90, hd + 0.06], [1.50, 0.90, hd + 0.06],
            [1.50, 1.90, hd + 0.06], [0.42, 1.90, hd + 0.06],
            [-hw - 0.06, 0.90, -0.7], [-hw - 0.06, 0.90, 0.7],
            [-hw - 0.06, 1.90, 0.7], [-hw - 0.06, 1.90, -0.7],
            [hw + 0.06, 0.90, 0.7], [hw + 0.06, 0.90, -0.7],
            [hw + 0.06, 1.90, -0.7], [hw + 0.06, 1.90, 0.7],
        ],
        F32,
    )
    tris_roles = [
        (3, 2, 6, 0), (3, 6, 7, 0), (7, 6, 9, 0),
        (1, 0, 4, 0), (1, 4, 5, 0), (5, 4, 8, 0),
        (0, 3, 7, 0), (0, 7, 4, 0),
        (2, 1, 5, 0), (2, 5, 6, 0),
        (10, 13, 15, 1), (10, 15, 14, 1),
        (12, 11, 14, 1), (12, 14, 15, 1),
        (16, 17, 18, 2), (16, 18, 19, 2),
        (20, 21, 22, 2), (20, 22, 23, 2),
        (24, 25, 26, 2), (24, 26, 27, 2),
        (28, 29, 30, 2), (28, 30, 31, 2),
    ]
    tris = np.array([[a, b, c] for a, b, c, _ in tris_roles], I32)
    roles = np.array([r for _, _, _, r in tris_roles], U8)
    return verts, tris, roles, np.array([MAT_WOOD, MAT_SNOW, MAT_GLOW], U8)


def _build_rock_template() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Low-poly faceted alpine rock outcrop with snow-dusted top facets."""
    verts = np.array(
        [
            [-1.3, -0.5, -0.9], [1.2, -0.5, -1.1], [1.4, -0.5, 0.8],
            [0.2, -0.5, 1.3], [-1.2, -0.5, 0.9],
            [-0.6, 1.05, -0.3], [0.55, 1.25, -0.2], [0.45, 0.92, 0.55],
            [-0.45, 0.88, 0.45], [0.05, 1.55, 0.10],
        ],
        F32,
    )
    tris_top = [
        (0, 5, 6, 0), (0, 6, 1, 0), (1, 6, 7, 0), (1, 7, 2, 0),
        (2, 7, 3, 0), (3, 7, 8, 0), (3, 8, 4, 0), (4, 8, 5, 0), (4, 5, 0, 0),
        (5, 9, 6, 1), (6, 9, 7, 1), (7, 9, 8, 1), (8, 9, 5, 1),
    ]
    tris = np.array([[a, b, c] for a, b, c, _ in tris_top], I32)
    is_snow = np.array([s for _, _, _, s in tris_top], bool)
    return verts, tris, is_snow


_MTN_VERTS, _MTN_TRIS, _MTN_SNOW, _MTN_NRMS, _MTN_DIRS = _build_mountain_ring()
_PINE_V, _PINE_T, _PINE_ROLES = _build_pine_template()
_PINE_MATS = np.array([MAT_WOOD, MAT_FOLIAGE, MAT_FOLIAGE, MAT_SNOW], U8)
_PINE_NV = len(_PINE_V)
_PINE_NT = len(_PINE_T)
_CHALET_V, _CHALET_T, _CHALET_ROLES, _CHALET_MATS = _build_chalet_template()
_ROCK_V, _ROCK_T, _ROCK_SNOW = _build_rock_template()

_GEMMA_BOARD = _build_snowboard_mesh(
    deck_main=GEMMA["accent"],
    deck_tip=GEMMA["accent2"],
    deck_stripe=GEMMA["white"],
    base_col=GEMMA["navy_dark"],
    emissive_mask=0.18,
)
_NEON_BOARD = _build_snowboard_mesh(
    deck_main=NEON["jacket"],
    deck_tip=NEON["cyan"],
    deck_stripe=NEON["pink"],
    base_col=NEON["cyan"],
    emissive_mask=0.36,
)


class _QuadBatch:
    """Fast flat-list accumulator for double-sided thin quads (poles, fences, flags, masts)."""

    __slots__ = ("verts", "tris", "cols", "mats", "ems", "n")

    def __init__(self):
        self.verts: list[tuple[float, float, float]] = []
        self.tris: list[tuple[int, int, int]] = []
        self.cols: list[np.ndarray] = []
        self.mats: list[int] = []
        self.ems: list[float] = []
        self.n = 0

    def add_bar(self, p0, p1, half_w: float, col, mat: int, em: float, up_vec=(0.0, 1.0, 0.0)):
        dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        if abs(dy) > max(abs(dx), abs(dz)):
            wx, wy, wz = half_w, 0.0, 0.0
        else:
            wx, wy, wz = up_vec[0] * half_w, up_vec[1] * half_w, up_vec[2] * half_w
        b = self.n
        self.verts.append((p0[0] - wx, p0[1] - wy, p0[2] - wz))
        self.verts.append((p0[0] + wx, p0[1] + wy, p0[2] + wz))
        self.verts.append((p1[0] + wx, p1[1] + wy, p1[2] + wz))
        self.verts.append((p1[0] - wx, p1[1] - wy, p1[2] - wz))
        self.tris.append((b, b + 1, b + 2))
        self.tris.append((b, b + 2, b + 3))
        self.tris.append((b, b + 2, b + 1))
        self.tris.append((b, b + 3, b + 2))
        self.cols.extend((col, col, col, col))
        self.mats.extend((mat, mat, mat, mat))
        self.ems.extend((em, em, em, em))
        self.n = b + 4

    def add_quad4(self, v0, v1, v2, v3_, col, mat: int, em: float):
        b = self.n
        self.verts.append(v0)
        self.verts.append(v1)
        self.verts.append(v2)
        self.verts.append(v3_)
        self.tris.append((b, b + 1, b + 2))
        self.tris.append((b, b + 2, b + 3))
        self.tris.append((b, b + 2, b + 1))
        self.tris.append((b, b + 3, b + 2))
        self.cols.extend((col, col, col, col))
        self.mats.extend((mat, mat, mat, mat))
        self.ems.extend((em, em, em, em))
        self.n = b + 4


# -----------------------------------------------------------------------------
# Seeded Forward-Streaming Procedural Alpine Mountain Generator
# -----------------------------------------------------------------------------
class _AlpineStream:
    """Endless non-repeating procedural alpine mountain generator (1m streaming slices).

    Generates evolving alpine zones ahead of the riders from `rng`, storing exact
    spine & cross-section fields in a 256m float32/float64 ring buffer and recycling
    scenery behind the camera so RAM stays tiny and no loop ever repeats.
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        # World spine arrays (float64 cx/cy for infinite-duration precision!)
        self.cx = np.zeros(_BUF_N, np.float64)
        self.cy = np.zeros(_BUF_N, np.float64)
        self.cx_d = np.zeros(_BUF_N, F32)
        self.cy_d = np.zeros(_BUF_N, F32)
        self.curv = np.zeros(_BUF_N, F32)
        self.hw = np.full(_BUF_N, 9.5, F32)
        self.bank_l = np.full(_BUF_N, 3.6, F32)
        self.bank_r = np.full(_BUF_N, 3.6, F32)
        self.mogul = np.full(_BUF_N, 0.09, F32)
        self.cloud_sh = np.zeros(_BUF_N, F32)
        # Dynamic music-spawned kicker overlay per slice
        self.kicker_h = np.zeros(_BUF_N, F32)
        self.kicker_u = np.zeros(_BUF_N, F32)
        self.kicker_dr = np.full(_BUF_N, -99.0, F32)

        # Active scenery objects kept in sliding deques (evicted behind s_cam - 12m!)
        self.pines: deque = deque()      # (s, x_w, y_w, height, width_sc, yaw)
        self.gates: deque = deque()      # (s, x_in, y_in, x_out, y_out, is_red)
        self.poles: deque = deque()      # (s, x_w, y_w, side)
        self.fences: deque = deque()     # (s, x0, y0, x1, y1)
        self.rocks: deque = deque()      # (s, x_w, y_w, scale, yaw)
        self.chalets: deque = deque()    # (s, x_w, y_w, yaw, scale, side)
        self.lifts: deque = deque()      # (s, x_w, y_w, h_pylon)
        self.floods: deque = deque()     # (s, x_w, y_w, side, x_aim, y_aim, warm)
        self.kickers: deque = deque()    # (k_id, s_lip, uk, mode_k)

        # Streaming state
        self._next_i = -24
        self._cur_cx = 0.0
        self._cur_cy = 0.0
        self._heading = 0.0
        self._curv = 0.0
        self._target_curv = 0.0
        self._turn_rem = 24.0
        self._last_turn_sign = 1.0

        self._grade = 0.23
        self._target_grade = 0.23
        self._grade_rem = 32.0
        self._crest_toggle = 1

        self._cur_hw = 9.8
        self._cur_bl = 3.5
        self._cur_br = 3.5
        self._cur_mog = 0.08
        self._cloud_val = 0.0
        self._cloud_tgt = 0.0
        self._cloud_rem = 25.0

        # Active procedural alpine zone state
        first_pool = ("glade_straight", "pine_slalom", "powder_bowl", "frozen_ridge")
        self.zone_name = str(first_pool[int(rng.integers(0, len(first_pool)))])
        self._zone_cfg = _ZONE_DEFS[self.zone_name]
        self._zone_rem = float(rng.uniform(135.0, 175.0))
        self._cliff_side = 1.0 if rng.random() < 0.5 else -1.0
        self._zone_hw = float(rng.uniform(*self._zone_cfg["hw"]))
        self._zone_bl, self._zone_br = self._pick_banks(self._zone_cfg)
        self._gate_counter = 0
        self._gate_side_toggle = 0
        self._lift_rem = 0.0
        self._kicker_seq = 0
        self._last_chalet_s = -100.0
        self._last_lift_s = -100.0

        # Pre-generate opening 225m window
        self.advance_to(220.0)

    def _pick_banks(self, cfg: dict) -> tuple[float, float]:
        bl = float(self.rng.uniform(*cfg["bank_l"]))
        br = float(self.rng.uniform(*cfg["bank_r"]))
        if cfg.get("asymmetric") and self._cliff_side > 0.0:
            return br, bl
        return bl, br

    def _pick_next_zone(self):
        choices = [z for z in _ZONE_NAMES if z != self.zone_name]
        self.zone_name = str(choices[int(self.rng.integers(0, len(choices)))])
        cfg = _ZONE_DEFS[self.zone_name]
        self._zone_cfg = cfg
        self._zone_rem = float(self.rng.uniform(*cfg["len_range"]))
        self._cliff_side = 1.0 if self.rng.random() < 0.5 else -1.0
        self._zone_hw = float(self.rng.uniform(*cfg["hw"]))
        self._zone_bl, self._zone_br = self._pick_banks(cfg)
        if cfg["lift_p"] > 0.5:
            self._lift_rem = float(self.rng.uniform(110.0, 150.0))

    def _cross_profile_scalar(self, u: float, hw: float, curv: float, bl: float, br: float, mog: float, s: float) -> float:
        au = abs(u)
        u_in = max(-hw, min(hw, u))
        bowl = 0.013 * u_in * u_in - 0.32 * curv * u_in
        if au <= hw:
            return bowl + mog * math.sin(u * 0.42 + s * 0.09)
        e = au - hw
        bt = bl if u < 0.0 else br
        bank = bt * (e / (e + 6.8)) + max(bt, 0.0) * 0.012 * min(e, 30.0)
        drift = 0.32 * math.sin(s * 0.11 + u * 0.24) * min(1.0, e * 0.25) * (1.0 if bt > 0.0 else 0.3)
        return bowl + bank + drift

    def _step_one_slice(self):
        i = self._next_i
        slot = i & _BUF_MASK
        rng = self.rng
        cfg = self._zone_cfg

        # Zone progression
        self._zone_rem -= 1.0
        if self._zone_rem <= 0.0 and i > 40:
            self._pick_next_zone()
            cfg = self._zone_cfg

        # Smoothly blend cross-section parameters into the new zone (~28m transition!)
        self._cur_hw += (self._zone_hw - self._cur_hw) * 0.045
        self._cur_bl += (self._zone_bl - self._cur_bl) * 0.045
        self._cur_br += (self._zone_br - self._cur_br) * 0.045
        self._cur_mog += (cfg["mogul"] - self._cur_mog) * 0.05

        # Piecewise non-repeating turn segments (straightaways + balanced left/right sweepers!)
        self._turn_rem -= 1.0
        if self._turn_rem <= 0.0:
            if rng.random() < cfg["straight_p"]:
                self._target_curv = float(rng.uniform(-0.0018, 0.0018))
                self._turn_rem = float(rng.uniform(36.0, 82.0))
            else:
                # Balance left vs right turns smoothly, steering back if heading nears bounds
                if self._heading > 0.34:
                    sgn = -1.0
                elif self._heading < -0.34:
                    sgn = 1.0
                else:
                    sgn = -self._last_turn_sign if rng.random() < 0.72 else self._last_turn_sign
                self._last_turn_sign = sgn
                self._target_curv = sgn * float(rng.uniform(cfg["curv_amp"] * 0.55, cfg["curv_amp"] * 1.15))
                self._turn_rem = float(rng.uniform(30.0, 68.0))

        # Gentle centering pull so heading stays cleanly in [-0.56, +0.56] rad (monotone in -Z!)
        center_pull = -0.022 * self._heading
        self._curv += ((self._target_curv + center_pull) - self._curv) * 0.08
        self._heading = max(-0.56, min(0.56, self._heading + self._curv))
        dx_ds = math.tan(self._heading)

        # Rolling alpine hills & dramatic ridge crests!
        self._grade_rem -= 1.0
        if self._grade_rem <= 0.0:
            g_lo, g_hi = cfg["grade"]
            self._crest_toggle = -self._crest_toggle
            if self._crest_toggle > 0:
                # Gentler sunlit ridge crest (so foreground slope rises across horizon!)
                self._target_grade = float(rng.uniform(g_lo, g_lo + (g_hi - g_lo) * 0.35))
                self._grade_rem = float(rng.uniform(18.0, 36.0))
            else:
                # Exhilarating steeper downhill plunge behind the crest!
                self._target_grade = float(rng.uniform(g_lo + (g_hi - g_lo) * 0.62, g_hi))
                self._grade_rem = float(rng.uniform(26.0, 56.0))
        self._grade += (self._target_grade - self._grade) * 0.075

        # Drifting atmospheric cloud shadows sweeping over the snow!
        self._cloud_rem -= 1.0
        if self._cloud_rem <= 0.0:
            self._cloud_tgt = float(rng.uniform(0.0, 0.32)) if rng.random() < 0.45 else 0.0
            self._cloud_rem = float(rng.uniform(22.0, 65.0))
        self._cloud_val += (self._cloud_tgt - self._cloud_val) * 0.045

        # Store slice at world s = float(i)
        self.cx[slot] = self._cur_cx
        self.cy[slot] = self._cur_cy
        self.cx_d[slot] = F32(dx_ds)
        self.cy_d[slot] = F32(-self._grade)
        self.curv[slot] = F32(self._curv)
        self.hw[slot] = F32(self._cur_hw)
        self.bank_l[slot] = F32(self._cur_bl)
        self.bank_r[slot] = F32(self._cur_br)
        self.mogul[slot] = F32(self._cur_mog)
        self.cloud_sh[slot] = F32(self._cloud_val)
        self.kicker_h[slot] = F32(0.0)
        self.kicker_u[slot] = F32(0.0)
        self.kicker_dr[slot] = F32(-99.0)

        # Spawn roadside procedural scenery firmly anchored to this exact slice!
        if i >= 0:
            self._spawn_slice_scenery(float(i), slot, cfg)

        # Advance spine position to i + 1
        self._cur_cx += dx_ds
        self._cur_cy -= self._grade
        self._next_i = i + 1

    def _spawn_slice_scenery(self, s: float, slot: int, cfg: dict):
        rng = self.rng
        cx = float(self.cx[slot])
        cy = float(self.cy[slot])
        cx_d = float(self.cx_d[slot])
        curv = float(self.curv[slot])
        hw = float(self.hw[slot])
        bl = float(self.bank_l[slot])
        br = float(self.bank_r[slot])
        mog = float(self.mogul[slot])
        si = int(s)

        def y_at(u_val: float) -> float:
            return cy + self._cross_profile_scalar(u_val, hw, curv, bl, br, mog, s)

        # 1. Layered snow-capped alpine pine trees (every ~4-5m, density & heights driven by zone!)
        if si % 4 == 0:
            for side in (-1.0, 1.0):
                b_side = bl if side < 0.0 else br
                # Keep panoramic valley overlook genuinely open on its drop-off side!
                if b_side < 0.0 and rng.random() > 0.14:
                    continue
                if rng.random() < cfg["pine_p"]:
                    u_p = side * (hw + float(rng.uniform(1.8, 5.2)))
                    h_p = float(rng.uniform(4.2, 8.2))
                    w_sc = float(rng.uniform(0.86, 1.18))
                    self.pines.append((s, cx + u_p, y_at(u_p) - 0.18, h_p, w_sc, float(rng.uniform(0.0, math.tau))))
                if b_side > 0.5 and rng.random() < cfg["outer_pine_p"]:
                    u_p2 = side * (hw + float(rng.uniform(6.0, 13.5)))
                    h_p2 = float(rng.uniform(5.0, 9.2))
                    w_sc2 = float(rng.uniform(0.92, 1.24))
                    self.pines.append((s, cx + u_p2, y_at(u_p2) - 0.22, h_p2, w_sc2, float(rng.uniform(0.0, math.tau))))

        # 2. Iconic N64 red & blue fluttering slalom gates
        self._gate_counter += 1
        if self._gate_counter >= cfg["gate_step"]:
            self._gate_counter = 0
            self._gate_side_toggle ^= 1
            side = -1.0 if self._gate_side_toggle == 0 else 1.0
            is_red = self._gate_side_toggle == 0
            u_in = side * (hw - 1.55)
            u_out = side * (hw - 0.20)
            self.gates.append((s, cx + u_in, y_at(u_in), cx + u_out, y_at(u_out), is_red))

        # 3. Trail edge boundary snow poles (every 9m)
        if si % 9 == 3:
            for side in (-1.0, 1.0):
                u_pl = side * (hw + 0.40)
                self.poles.append((s, cx + u_pl, y_at(u_pl), side))

        # 4. Wooden alpine safety fences along sharp outer banked turns & overlooks!
        if si % 5 == 0:
            need_fence = False
            f_side = 1.0
            if abs(curv) > 0.0085:
                need_fence = True
                f_side = 1.0 if curv < 0.0 else -1.0  # outer edge of turn!
            elif bl < 0.0 or br < 0.0:
                need_fence = True
                f_side = -1.0 if bl < 0.0 else 1.0   # scenic overlook railing!
            if need_fence:
                u_f = f_side * (hw + 0.65)
                x0, y0 = cx + u_f, y_at(u_f)
                # Approximate next anchor along slope tangent (5m ahead)
                x1 = x0 + cx_d * 5.0
                y1 = y0 - self._grade * 5.0
                self.fences.append((s, x0, y0, x1, y1))

        # 5. Faceted alpine rock outcrops (abundant in cliff_overlook & frozen_ridge!)
        if si % 3 == 1 and rng.random() < cfg["rock_p"]:
            if bl > 7.5:
                r_side = -1.0
            elif br > 7.5:
                r_side = 1.0
            else:
                r_side = 1.0 if rng.random() < 0.5 else -1.0
            u_r = r_side * (hw + float(rng.uniform(2.5, 8.2)))
            sc_r = float(rng.uniform(1.0, 2.2))
            self.rocks.append((s, cx + u_r, y_at(u_r) - 0.22, sc_r, float(rng.uniform(0.0, math.tau))))

        # 6. Cozy glowing A-frame timber chalets (clustered in village_pass, rare alpine huts elsewhere)
        if s - self._last_chalet_s > 24.0 and rng.random() < cfg["chalet_p"]:
            ch_side = 1.0 if rng.random() < 0.5 else -1.0
            b_side = bl if ch_side < 0.0 else br
            if b_side >= 0.0:
                self._last_chalet_s = s
                u_ch = ch_side * (hw + float(rng.uniform(6.8, 10.2)))
                ang = (-0.42 if ch_side > 0.0 else 0.42) + math.atan(cx_d)
                self.chalets.append((s, cx + u_ch, y_at(u_ch), ang, float(rng.uniform(0.95, 1.18)), ch_side))

        # 7. Ski-lift pylons & catenary cables (in village_pass or occasional lift crossing!)
        if self._lift_rem > 0.0:
            self._lift_rem -= 1.0
            if s - self._last_lift_s >= 48.0:
                self._last_lift_s = s
                u_lt = -(hw + 5.8) if bl >= 0.0 else (hw + 5.8)
                self.lifts.append((s, cx + u_lt, y_at(u_lt), 8.2))

        # 8. Night Slalom floodlight masts (spaced every 28m)
        if si % 28 == 6:
            fl_side = -1.0 if (si // 28) % 2 == 0 else 1.0
            u_fl = fl_side * (hw + 1.4)
            self.floods.append((s, cx + u_fl, y_at(u_fl), fl_side, cx, y_at(0.0), (si // 28) % 2 == 1))

    def advance_to(self, s_target: float):
        need_i = int(math.ceil(s_target)) + 2
        while self._next_i <= need_i:
            self._step_one_slice()

    def prune_behind(self, s_cutoff: float):
        for dq in (self.pines, self.gates, self.poles, self.fences, self.rocks, self.chalets, self.lifts, self.floods):
            while dq and dq[0][0] < s_cutoff:
                dq.popleft()
        while self.kickers and self.kickers[0][1] < s_cutoff - 12.0:
            self.kickers.popleft()

    def spawn_kicker_ahead(self, s_lip: float, mode_k: int) -> tuple[int, float, float]:
        """Carve a physical 3D tabletop snow kicker directly into the streaming mountain buffer!"""
        s_lip_i = int(round(s_lip))
        self.advance_to(float(s_lip_i + 12))
        uk = float(self.rng.uniform(-1.0, 1.0))
        self._kicker_seq += 1
        k_id = self._kicker_seq

        for j in range(s_lip_i - 9, s_lip_i + 4):
            dr = float(j - s_lip_i)
            if dr <= 0.6:
                q = max(0.0, (dr + 9.0) / 9.6)
                lon = q * q * (0.42 + 0.58 * q)
            else:
                q = max(0.0, 1.0 - (dr - 0.6) / 2.4)
                lon = q * q * (3.0 - 2.0 * q)
            slot = j & _BUF_MASK
            self.kicker_h[slot] = F32(_KICKER_H * lon)
            self.kicker_u[slot] = F32(uk)
            self.kicker_dr[slot] = F32(dr)

        self.kickers.append((k_id, float(s_lip_i) + 0.45, uk, mode_k))
        return k_id, float(s_lip_i) + 0.45, uk

    def spine_at(self, s: float) -> tuple[float, float, float, float, float, float, float, float, float]:
        """Interpolate `(cx, cy, cx_d, cy_d, curv, hw, bl, br, mog)` at world `s`."""
        self.advance_to(s + 4.0)
        i0 = int(math.floor(s))
        a = float(s - i0)
        s0, s1 = i0 & _BUF_MASK, (i0 + 1) & _BUF_MASK
        cx = float(self.cx[s0] + (self.cx[s1] - self.cx[s0]) * a)
        cy = float(self.cy[s0] + (self.cy[s1] - self.cy[s0]) * a)
        cx_d = float(self.cx_d[s0] + (self.cx_d[s1] - self.cx_d[s0]) * a)
        cy_d = float(self.cy_d[s0] + (self.cy_d[s1] - self.cy_d[s0]) * a)
        curv = float(self.curv[s0] + (self.curv[s1] - self.curv[s0]) * a)
        hw = float(self.hw[s0] + (self.hw[s1] - self.hw[s0]) * a)
        bl = float(self.bank_l[s0] + (self.bank_l[s1] - self.bank_l[s0]) * a)
        br = float(self.bank_r[s0] + (self.bank_r[s1] - self.bank_r[s0]) * a)
        mog = float(self.mogul[s0] + (self.mogul[s1] - self.mogul[s0]) * a)
        return cx, cy, cx_d, cy_d, curv, hw, bl, br, mog

    def snow_height_world(self, u: float, s: float) -> tuple[float, float, float, float]:
        """Exact `(y_world, dy_ds, kicker_h, hw)` using the exact same LUT as the ray-caster!"""
        _, cy, _, cy_d, curv, hw, bl, br, mog = self.spine_at(s)
        prof = self._cross_profile_scalar(u, hw, curv, bl, br, mog, s)

        # Kicker bump from exact slice LUT
        i0 = int(math.floor(s))
        a = float(s - i0)
        s0, s1 = i0 & _BUF_MASK, (i0 + 1) & _BUF_MASK
        kh0, kh1 = float(self.kicker_h[s0]), float(self.kicker_h[s1])
        kh = 0.0
        kh_ds = 0.0
        if kh0 > 1e-4 or kh1 > 1e-4:
            uk = float(self.kicker_u[s0] if kh0 >= kh1 else self.kicker_u[s1])
            du = abs(u - uk)
            if du < _KICKER_HALF_W + 0.65:
                if du <= _KICKER_HALF_W - 0.75:
                    lat = 1.0
                else:
                    qt = max(0.0, min(1.0, (_KICKER_HALF_W + 0.65 - du) / 1.40))
                    lat = qt * qt * (3.0 - 2.0 * qt)
                kh = (kh0 + (kh1 - kh0) * a) * lat
                kh_ds = (kh1 - kh0) * lat
        return cy + prof + kh, cy_d + kh_ds, kh, hw

    def extract_frame_window(self, s_origin: float):
        """Extract compact 224-element contiguous float32 camera-relative LUT + precomputed diffs."""
        self.advance_to(s_origin + _WIN_FWD + 4.0)
        cx_o, cy_o, *_ = self.spine_at(s_origin)
        i_floor = int(math.floor(s_origin))
        frac_o = float(s_origin - i_floor)
        i_start = i_floor - _WIN_BACK
        slots = (_WIN_SLOTS_BASE + i_start) & _BUF_MASK

        w_cx = (self.cx[slots] - cx_o).astype(F32)
        w_cy = (self.cy[slots] - cy_o).astype(F32)
        w_cxd = self.cx_d[slots].astype(F32, copy=False)
        w_cyd = self.cy_d[slots].astype(F32, copy=False)
        w_curv = self.curv[slots].astype(F32, copy=False)
        w_hw = self.hw[slots].astype(F32, copy=False)
        w_bl = self.bank_l[slots].astype(F32, copy=False)
        w_br = self.bank_r[slots].astype(F32, copy=False)
        w_mog = self.mogul[slots].astype(F32, copy=False)
        w_shd = self.cloud_sh[slots].astype(F32, copy=False)
        w_kh = self.kicker_h[slots].astype(F32, copy=False)
        w_ku = self.kicker_u[slots].astype(F32, copy=False)
        w_kdr = self.kicker_dr[slots].astype(F32, copy=False)
        has_k = bool(w_kh.max() > F32(1e-4))
        ph_m = F32((0.09 * s_origin) % math.tau)
        ph_d = F32((0.11 * s_origin) % math.tau)

        # Precompute 1-step forward differences -> halves gathers inside hot raymarch loop!
        d_cx = np.empty_like(w_cx); d_cx[:-1] = w_cx[1:] - w_cx[:-1]; d_cx[-1] = F32(0.0)
        d_cy = np.empty_like(w_cy); d_cy[:-1] = w_cy[1:] - w_cy[:-1]; d_cy[-1] = F32(0.0)
        d_curv = np.empty_like(w_curv); d_curv[:-1] = w_curv[1:] - w_curv[:-1]; d_curv[-1] = F32(0.0)
        d_hw = np.empty_like(w_hw); d_hw[:-1] = w_hw[1:] - w_hw[:-1]; d_hw[-1] = F32(0.0)
        d_bl = np.empty_like(w_bl); d_bl[:-1] = w_bl[1:] - w_bl[:-1]; d_bl[-1] = F32(0.0)
        d_br = np.empty_like(w_br); d_br[:-1] = w_br[1:] - w_br[:-1]; d_br[-1] = F32(0.0)
        d_mog = np.empty_like(w_mog); d_mog[:-1] = w_mog[1:] - w_mog[:-1]; d_mog[-1] = F32(0.0)
        d_shd = np.empty_like(w_shd); d_shd[:-1] = w_shd[1:] - w_shd[:-1]; d_shd[-1] = F32(0.0)
        d_kh = np.empty_like(w_kh); d_kh[:-1] = w_kh[1:] - w_kh[:-1]; d_kh[-1] = F32(0.0)
        d_kdr = np.empty_like(w_kdr); d_kdr[:-1] = w_kdr[1:] - w_kdr[:-1]; d_kdr[-1] = F32(0.0)
        return (
            cx_o, cy_o, F32(_WIN_BACK + frac_o),
            w_cx, w_cy, w_curv, w_hw, w_bl, w_br, w_mog, w_shd,
            w_kh, w_ku, w_kdr, has_k, ph_m, ph_d,
            d_cx, d_cy, d_curv, d_hw, d_bl, d_br, d_mog, d_shd, d_kh, d_kdr,
            w_cxd, w_cyd,
        )


# -----------------------------------------------------------------------------
# Rider State
# -----------------------------------------------------------------------------
class _Rider:
    __slots__ = (
        "name",
        "is_gemma",
        "stance_sign",
        "s",
        "u",
        "du",
        "y",
        "vy",
        "air_h",
        "airborne",
        "air_t",
        "air_dur",
        "trick_spins",
        "trick_kind",
        "trick_label",
        "last_kicker",
        "land_crouch",
        "carve_roll",
        "board_yaw",
        "board_pitch",
        "hair_sway",
        "trail_s",
        "trail_u",
        "trail_g",
        "trail_edge",
        "trail_head",
        "trail_count",
        "air_ribbon",
    )

    def __init__(self, name: str, is_gemma: bool, u_init: float):
        self.name = name
        self.is_gemma = is_gemma
        self.stance_sign = 1.0 if is_gemma else -1.0
        self.s = 0.0
        self.u = u_init
        self.du = 0.0
        self.y = 0.0
        self.vy = 0.0
        self.air_h = 0.0
        self.airborne = False
        self.air_t = 0.0
        self.air_dur = 1.25
        self.trick_spins = 1
        self.trick_kind = "indy"
        self.trick_label = ""
        self.last_kicker = -1
        self.land_crouch = 0.0
        self.carve_roll = 0.0
        self.board_yaw = 0.0
        self.board_pitch = -0.23
        self.hair_sway = 0.0
        self.trail_s = np.zeros(_TRAIL_LEN, np.float64)
        self.trail_u = np.full(_TRAIL_LEN, u_init, F32)
        self.trail_g = np.zeros(_TRAIL_LEN, F32)
        self.trail_edge = np.zeros(_TRAIL_LEN, F32)
        self.trail_head = 0
        self.trail_count = 0
        self.air_ribbon: deque = deque(maxlen=11)

    def reset(self, stream: _AlpineStream, s_start: float, u_init: float):
        self.s = s_start
        self.u = u_init
        self.du = 0.0
        y0, dy_ds, _, _ = stream.snow_height_world(u_init, s_start)
        self.y = y0
        self.vy = dy_ds * 22.0
        self.air_h = 0.0
        self.airborne = False
        self.air_t = 0.0
        self.last_kicker = -1
        self.land_crouch = 0.0
        self.carve_roll = 0.0
        self.board_yaw = 0.0
        self.board_pitch = math.atan(dy_ds)
        self.hair_sway = 0.0
        self.trail_head = 0
        self.trail_count = _TRAIL_LEN
        self.air_ribbon.clear()
        for i in range(_TRAIL_LEN):
            sb = s_start - (_TRAIL_LEN - 1 - i) * 0.56
            ub = u_init + 0.85 * math.sin(sb * 0.08 + (0.0 if self.is_gemma else 0.65))
            self.trail_s[i] = sb
            self.trail_u[i] = F32(ub)
            self.trail_g[i] = F32(1.0)
            self.trail_edge[i] = F32(0.75)

    def push_trail(self, s_val: float, u_val: float, grounded: float, edge: float):
        if self.trail_count > 0:
            prev_idx = (self.trail_head - 1) % _TRAIL_LEN
            if s_val - self.trail_s[prev_idx] < 0.42:
                return
        idx = self.trail_head
        self.trail_s[idx] = s_val
        self.trail_u[idx] = F32(u_val)
        self.trail_g[idx] = F32(grounded)
        self.trail_edge[idx] = F32(edge)
        self.trail_head = (idx + 1) % _TRAIL_LEN
        if self.trail_count < _TRAIL_LEN:
            self.trail_count += 1

    def ordered_trail(self, s_origin: float):
        n = self.trail_count
        if n < 2:
            return None
        if n < _TRAIL_LEN:
            sl = slice(0, n)
            return (self.trail_s[sl] - s_origin).astype(F32), self.trail_u[sl], self.trail_g[sl], self.trail_edge[sl]
        h = self.trail_head
        idx = (np.arange(_TRAIL_LEN, dtype=I32) + h) % _TRAIL_LEN
        return (self.trail_s[idx] - s_origin).astype(F32), self.trail_u[idx], self.trail_g[idx], self.trail_edge[idx]


# -----------------------------------------------------------------------------
# Main Scene Class: SnowboardScene
# -----------------------------------------------------------------------------
class SnowboardScene(Scene):
    key = "snowboard"
    title = "1080° Alpine Shred"
    subtitle = "Neon-chan & Gemma-chan carving infinite N64 slopes"
    default_genre = "jungle"
    kind = "pixels"
    variants = ("bluebird", "alpenglow", "night_powder")
    variant_labels = ("Crystal Lake Bluebird", "Golden Alpenglow", "Midnight Slalom")

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        self._fb: FrameBuffer3D | None = None
        self._cam: Camera3D | None = None
        self._held = None
        self._mtn_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._mtn_verts_buf = np.empty_like(_MTN_VERTS)

        self.stream = _AlpineStream(self.rng)
        self.s = 12.0
        self.speed = 22.5
        self.speed_kmh = 81.0
        self.carve_phase = 0.0
        self.cam_u = 0.0
        self.cam_roll = 0.0
        self.cam_air_lift = 0.0
        self.cam_shake = 0.0

        # Music-transition detector for rare, eventful kickers (~every 16-32 bars!)
        self._last_kick_hits = 0
        self._last_snare_hits = 0
        self._prev_section = ""
        self._prev_is_drop: bool | None = None
        self._prev_track_idx: int | None = None
        self._prev_fx = 0.0
        self._bars_since_kicker = 0.0
        self._next_kicker_min_bars = 14.0
        self._kicker_turn_mode = 0

        # Shifting procedural snowfall intensity & alpine breeze
        self._snowfall_dens = float(self.rng.uniform(0.55, 0.90))
        self._snowfall_tgt = self._snowfall_dens
        self._snowfall_rem = float(self.rng.uniform(10.0, 22.0))

        self.neon = _Rider("Neon-chan", is_gemma=False, u_init=-2.2)
        self.gemma = _Rider("Gemma-chan", is_gemma=True, u_init=2.2)
        self.neon.reset(self.stream, self.s + 0.9, -2.2)
        self.gemma.reset(self.stream, self.s + 1.5, 2.2)

        self.trick_banner = ""
        self.trick_banner_t = 0.0
        self.trick_landed_flash = 0.0

        # Volumetric powder spray particle pool (~6 KB)
        self._sp_pos = np.zeros((_MAX_SPRAY, 3), F32)
        self._sp_vel = np.zeros((_MAX_SPRAY, 3), F32)
        self._sp_age = np.ones(_MAX_SPRAY, F32)
        self._sp_life = np.ones(_MAX_SPRAY, F32)
        self._sp_rad = np.full(_MAX_SPRAY, 0.13, F32)
        self._sp_tint = np.zeros(_MAX_SPRAY, F32)
        self._sp_cursor = 0

        # Parallax 3D falling snowflakes
        rng = self.rng
        self._fl_x = rng.uniform(-11.0, 11.0, _NUM_FLAKES).astype(F32)
        self._fl_y = rng.uniform(-2.5, 8.5, _NUM_FLAKES).astype(F32)
        self._fl_z = rng.uniform(1.5, 25.0, _NUM_FLAKES).astype(F32)
        self._fl_ph = rng.uniform(0.0, math.tau, _NUM_FLAKES).astype(F32)
        self._fl_sz = rng.uniform(0.04, 0.10, _NUM_FLAKES).astype(F32)

        # Celestial starfield for Midnight Slalom
        ns = 320
        az = rng.uniform(0.0, math.tau, ns)
        el = np.arcsin(rng.uniform(-0.02, 0.72, ns))
        self._star_dir = np.stack(
            [np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)], axis=1
        ).astype(F32)
        self._star_mag = (0.38 + 0.62 * (rng.uniform(0.0, 1.0, ns) ** 1.7)).astype(F32)
        self._star_ph = rng.uniform(0.0, math.tau, ns).astype(F32)
        stint = rng.uniform(0.0, 1.0, (ns, 1)).astype(F32)
        self._star_col = (
            np.array([0.74, 0.88, 1.0], F32) * (1.0 - stint)
            + np.array([1.0, 0.90, 0.74], F32) * stint
        ).astype(F32)

    # -- lifecycle ---------------------------------------------------------
    def on_enter(self):
        self._held = None

    def on_variant(self):
        self._held = None

    def on_exit(self):
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._cam = None
        self._held = None

    def resize(self, w, h):
        self._held = None
        if self._fb is not None:
            self._fb.resize(max(2, h * 2), max(1, w))

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 44 or self.h < 16:
            return None
        x0 = int(self.w * 0.24)
        y0 = int(self.h * 0.42)
        return (x0, y0, max(16, int(self.w * 0.52)), max(8, int(self.h * 0.44)))

    # -- spray emission ----------------------------------------------------
    def _emit_spray(self, pos_local, vel_local, count: int, spread: float, tint_code: float = 0.0, r_base: float = 0.13):
        rng = self.rng
        for _ in range(count):
            idx = self._sp_cursor
            self._sp_cursor = (idx + 1) % _MAX_SPRAY
            self._sp_pos[idx, 0] = pos_local[0] + float(rng.uniform(-0.18, 0.18))
            self._sp_pos[idx, 1] = pos_local[1] + float(rng.uniform(0.02, 0.14))
            self._sp_pos[idx, 2] = pos_local[2] + float(rng.uniform(-0.18, 0.18))
            self._sp_vel[idx, 0] = vel_local[0] + float(rng.uniform(-spread, spread))
            self._sp_vel[idx, 1] = vel_local[1] + float(rng.uniform(0.35, 1.50 + spread * 0.5))
            self._sp_vel[idx, 2] = vel_local[2] + float(rng.uniform(-0.9, 1.8))
            self._sp_age[idx] = F32(0.0)
            self._sp_life[idx] = F32(rng.uniform(0.28, 0.56))
            self._sp_rad[idx] = F32(r_base * rng.uniform(0.75, 1.35))
            self._sp_tint[idx] = F32(tint_code)

    # -- rare music-transition kicker scheduler ----------------------------
    def _maybe_spawn_musical_kicker(self, dt_f: float, telem, bar_rate: float):
        """Spawn a snow kicker rarely (~every 16-32 bars) on real musical transitions!"""
        self._bars_since_kicker += dt_f * bar_rate
        if telem is None:
            return

        sec = str(getattr(telem, "section", "") or "").lower()
        is_drop = bool(getattr(telem, "is_drop", False))
        track_idx = int(getattr(telem, "track_index", 0))
        fx_env = float(np.clip(getattr(telem, "fx_env", 0.0), 0.0, 1.0))

        # Initialize trackers cleanly on first telemetry sample (never spawn on frame 0!)
        if self._prev_is_drop is None:
            self._prev_is_drop = is_drop
            self._prev_section = sec
            self._prev_track_idx = track_idx
            self._prev_fx = fx_env
            return

        # Real musical transitions:
        # 1) Entering a "build" bar (1 bar before drop -> ramp lip aligns right with the drop!)
        # 2) Rising edge of `is_drop` (manual [space] drop or drop entry without a build!)
        # 3) New track arriving (`track_index` changed!)
        # 4) Major FX fill throw surge (`fx_env` crossing 0.68 upward!)
        entered_build = (sec == "build" and self._prev_section != "build")
        drop_rising = (is_drop and not self._prev_is_drop and self._prev_section != "build")
        track_changed = (track_idx != self._prev_track_idx and abs(track_idx - self._prev_track_idx) < 100)
        fx_surge = (fx_env > 0.68 and self._prev_fx <= 0.68 and is_drop)

        self._prev_is_drop = is_drop
        self._prev_section = sec
        self._prev_track_idx = track_idx
        self._prev_fx = fx_env

        # Ensure no other kicker is already right ahead
        has_upcoming = any(s_lip > self.s - 2.0 for _, s_lip, _, _ in self.stream.kickers)
        if has_upcoming:
            return

        should_spawn = False
        if self._bars_since_kicker >= self._next_kicker_min_bars:
            if entered_build or drop_rising or track_changed or fx_surge:
                should_spawn = True
        # Safety musical cap: if a long unbroken groove runs >34 bars without a section tag change,
        # catch the next drop/fill moment cleanly
        if not should_spawn and self._bars_since_kicker >= 34.0 and (is_drop or fx_env > 0.45):
            should_spawn = True

        if should_spawn:
            # Time kicker lip right at the climax: 1 bar ahead if entering "build", else ~1.35s ahead!
            lead_s = (1.0 / max(bar_rate, 0.35)) if entered_build else 1.35
            s_lip = self.s + max(26.0, min(44.0, self.speed * lead_s))
            mode_k = self._kicker_turn_mode % 3
            self._kicker_turn_mode += 1
            self.stream.spawn_kicker_ahead(s_lip, mode_k)
            self._bars_since_kicker = 0.0
            # Next cooldown: 15..26 bars (~22..38 seconds of pure comfy carving between jumps!)
            self._next_kicker_min_bars = float(self.rng.uniform(15.0, 26.0))

    # -- simulation update -------------------------------------------------
    def update(self, dt: float, telem=None):
        dt_f = max(0.0, min(float(dt), 0.12))
        self.t += dt_f
        if dt_f <= 1e-6:
            return

        if telem is None:
            energy, kick, snare, is_drop, bpm = 0.50, 0.0, 0.0, False, 164.0
            kick_trig = snare_trig = False
        else:
            energy = float(np.clip(getattr(telem, "energy", 0.5), 0.0, 1.0))
            kick = float(np.clip(getattr(telem, "kick_env", 0.0), 0.0, 1.0))
            snare = float(np.clip(getattr(telem, "snare_env", 0.0), 0.0, 1.0))
            is_drop = bool(getattr(telem, "is_drop", False))
            bpm = float(np.clip(getattr(telem, "bpm", 164.0), 90.0, 220.0))
            kh = int(getattr(telem, "kick_hits", 0))
            sh = int(getattr(telem, "snare_hits", 0))
            kick_trig = kh > self._last_kick_hits and (kh - self._last_kick_hits) < 16
            snare_trig = sh > self._last_snare_hits and (sh - self._last_snare_hits) < 16
            self._last_kick_hits = kh
            self._last_snare_hits = sh

        # Stream mountain ahead & prune behind camera
        self.stream.advance_to(self.s + _WIN_FWD + 12.0)
        self.stream.prune_behind(self.s - 28.0)

        bar_rate = bpm / 240.0
        self._maybe_spawn_musical_kicker(dt_f, telem, bar_rate)

        cx_old, cy_old, _, cy_d0, _, _, _, _, _ = self.stream.spine_at(self.s)
        steep_boost = max(0.0, (-cy_d0 - 0.22) * 16.0)
        target_speed = 21.0 + 3.0 * energy + (1.8 if is_drop else 0.0) + steep_boost + 0.9 * kick
        self.speed += (target_speed - self.speed) * min(1.0, dt_f * 3.2)
        self.speed_kmh = self.speed * 3.6
        ds_step = self.speed * dt_f
        self.s += ds_step

        self.carve_phase = (self.carve_phase + dt_f * bar_rate * (math.tau * 0.22)) % math.tau

        # Shift existing local spray particles as world anchor moves downhill
        cx_new, cy_new, cx_d_new, _, curv_new, hw_new, _, _, _ = self.stream.spine_at(self.s)
        shift_x = F32(cx_old - cx_new)
        shift_y = F32(cy_old - cy_new)
        shift_z = F32(ds_step)

        alive = self._sp_age < self._sp_life
        if alive.any():
            self._sp_age[alive] += F32(dt_f)
            self._sp_pos[alive, 0] += self._sp_vel[alive, 0] * F32(dt_f) + shift_x
            self._sp_pos[alive, 1] += self._sp_vel[alive, 1] * F32(dt_f) + shift_y
            self._sp_pos[alive, 2] += self._sp_vel[alive, 2] * F32(dt_f) + shift_z
            self._sp_vel[alive, 1] -= F32(5.2 * dt_f)
            self._sp_vel[alive, 0] *= F32(max(0.0, 1.0 - 1.5 * dt_f))
            self._sp_vel[alive, 2] *= F32(max(0.0, 1.0 - 1.2 * dt_f))

        # Smooth sister lead-trading & side-by-side carving
        weave = math.sin(self.t * 0.44 + 0.4)
        lead_neon = 1.25 + 0.65 * weave
        lead_gemma = 1.25 - 0.65 * weave

        self._update_rider(
            self.neon, self.s + lead_neon, dt_f, phase_off=0.0, lane_center=-2.25,
            energy=energy, kick=kick, snare=snare, is_drop=is_drop,
            kick_trig=kick_trig, snare_trig=snare_trig,
            cx_new=cx_new, cy_new=cy_new,
        )
        self._update_rider(
            self.gemma, self.s + lead_gemma, dt_f, phase_off=0.45, lane_center=2.25,
            energy=energy, kick=kick, snare=snare, is_drop=is_drop,
            kick_trig=kick_trig, snare_trig=snare_trig,
            cx_new=cx_new, cy_new=cy_new,
        )

        # Clean visual separation so Neon-chan & Gemma-chan never overlap
        sep = self.gemma.u - self.neon.u
        if sep < 2.25:
            need = (2.25 - sep) * 0.5 * min(1.0, dt_f * 10.0)
            lim = max(4.8, hw_new - 1.6)
            self.gemma.u = min(lim, self.gemma.u + need)
            self.neon.u = max(-lim, self.neon.u - need)

        # Smooth chase camera lateral tracking, turn banking, and big-air framing
        mid_u = 0.5 * (self.neon.u + self.gemma.u)
        self.cam_u += (mid_u * 0.52 - self.cam_u) * min(1.0, dt_f * 4.0)
        target_roll = float(np.clip(-curv_new * 5.4 - (self.neon.carve_roll + self.gemma.carve_roll) * 0.06, -0.12, 0.12))
        self.cam_roll += (target_roll - self.cam_roll) * min(1.0, dt_f * 4.2)

        max_air = max(self.neon.air_h, self.gemma.air_h)
        target_lift = min(1.0, max_air / 3.0)
        self.cam_air_lift += (target_lift - self.cam_air_lift) * min(1.0, dt_f * 5.0)
        self.cam_shake = max(0.0, self.cam_shake - dt_f * 3.8)

        if self.trick_banner_t > 0.0:
            self.trick_banner_t = max(0.0, self.trick_banner_t - dt_f)
        if self.trick_landed_flash > 0.0:
            self.trick_landed_flash = max(0.0, self.trick_landed_flash - dt_f)

        # Evolving procedural snowfall intensity & alpine breeze
        self._snowfall_rem -= dt_f
        if self._snowfall_rem <= 0.0:
            self._snowfall_tgt = float(self.rng.uniform(0.32, 1.0))
            self._snowfall_rem = float(self.rng.uniform(9.0, 22.0))
        self._snowfall_dens += (self._snowfall_tgt - self._snowfall_dens) * min(1.0, dt_f * 0.45)

        wind_x = -cx_d_new * 2.2 + 1.3 * math.sin(self.t * 0.42)
        self._fl_z -= F32(self.speed * 0.48 * dt_f)
        self._fl_y -= F32(1.85 * dt_f)
        self._fl_x += F32(wind_x * dt_f) + np.sin(self._fl_ph + F32(self.t * 2.1)) * F32(0.75 * dt_f)
        wrap_z = self._fl_z < F32(1.2)
        if wrap_z.any():
            n_w = int(wrap_z.sum())
            self._fl_z[wrap_z] += F32(23.5)
            self._fl_x[wrap_z] = self.rng.uniform(-11.0, 11.0, n_w).astype(F32)
            self._fl_y[wrap_z] = self.rng.uniform(-1.5, 8.5, n_w).astype(F32)
        self._fl_y = np.where(self._fl_y < F32(-3.0), self._fl_y + F32(11.5), self._fl_y)
        self._fl_x = np.where(self._fl_x < F32(-11.5), self._fl_x + F32(23.0), self._fl_x)
        self._fl_x = np.where(self._fl_x > F32(11.5), self._fl_x - F32(23.0), self._fl_x)

    def _update_rider(
        self,
        r: _Rider,
        target_s: float,
        dt: float,
        phase_off: float,
        lane_center: float,
        energy: float,
        kick: float,
        snare: float,
        is_drop: bool,
        kick_trig: bool,
        snare_trig: bool,
        cx_new: float,
        cy_new: float,
    ):
        prev_s = r.s
        r.s = target_s
        ds_r = max(1e-4, r.s - prev_s)
        v_fwd = ds_r / max(dt, 1e-4)

        cx_r, _, cx_d_r, cy_d_base, _, hw_r, _, _, _ = self.stream.spine_at(r.s)
        u_lim = max(4.2, hw_r - 1.55)

        # Find nearest upcoming music-spawned kicker (if any!)
        up_k = None
        for k_item in self.stream.kickers:
            if k_item[1] >= prev_s - 1.5:
                up_k = k_item
                break

        carve_amp = min(u_lim * 0.56, 2.55 + 0.95 * energy)
        u_carve = (
            lane_center
            + carve_amp * math.sin(self.carve_phase + phase_off)
            + 0.45 * math.sin(self.carve_phase * 2.0 + phase_off * 1.7)
        )

        wants_jump = False
        is_tandem = False
        if up_k is not None:
            k_id, s_lip, uk, mode_k = up_k
            dist_to_lip = s_lip - r.s
            is_tandem = (mode_k == 2)
            wants_jump = is_tandem or (mode_k == 0 and r.is_gemma) or (mode_k == 1 and not r.is_gemma)
            if not r.airborne and -1.5 < dist_to_lip < 28.0:
                w_steer = max(0.0, min(1.0, (28.0 - dist_to_lip) / 17.0))
                w_steer = w_steer * w_steer * (3.0 - 2.0 * w_steer)
                if wants_jump:
                    lane_u = uk + (1.55 if r.is_gemma else -1.55) if is_tandem else (uk + (0.75 if r.is_gemma else -0.75))
                    u_goal = u_carve * (1.0 - w_steer) + lane_u * w_steer
                else:
                    side_clear = max(-u_lim, min(u_lim, uk + (4.9 if r.is_gemma else -4.9)))
                    u_goal = u_carve * (1.0 - w_steer * 0.8) + side_clear * (w_steer * 0.8)
            else:
                u_goal = u_carve
        else:
            k_id, s_lip, uk, mode_k = -1, -9999.0, 0.0, 0
            u_goal = u_carve

        if not r.airborne:
            du_target = max(-8.8, min(8.8, (u_goal - r.u) * 3.5))
            r.du += (du_target - r.du) * min(1.0, dt * 6.5)
        else:
            r.du *= max(0.0, 1.0 - 0.55 * dt)
        r.u = max(-u_lim, min(u_lim, r.u + r.du * dt))

        y_snow, dy_ds_snow, _, _ = self.stream.snow_height_world(r.u, r.s)

        # Ballistic launch off a music-spawned kicker lip!
        if (
            not r.airborne
            and up_k is not None
            and wants_jump
            and r.last_kicker != k_id
            and prev_s <= s_lip <= r.s + 0.8
            and abs(r.u - uk) < _KICKER_HALF_W + 0.75
        ):
            r.airborne = True
            r.last_kicker = k_id
            r.air_t = 0.0
            r.y = max(r.y, y_snow)
            v_slope = cy_d_base * v_fwd
            v_up_rel = 6.3 + 0.85 * energy + (0.45 if is_drop else 0.0)
            r.vy = v_slope + v_up_rel
            r.air_dur = 1.18 + 0.14 * energy
            if is_tandem:
                r.trick_spins = 3 if (energy > 0.45 or is_drop) else 2
                r.trick_kind = "method" if r.is_gemma else "indy"
                r.trick_label = "TANDEM 1080°!" if r.trick_spins == 3 else "TANDEM 720°!"
            else:
                pick = (k_id + (1 if r.is_gemma else 0)) % 3
                if pick == 0 or is_drop:
                    r.trick_spins = 3
                    r.trick_kind = "spin"
                    r.trick_label = f"{r.name.split('-')[0].upper()} 1080° SPIN!"
                elif pick == 1:
                    r.trick_spins = 2
                    r.trick_kind = "method"
                    r.trick_label = f"{r.name.split('-')[0].upper()} 720° METHOD!"
                else:
                    r.trick_spins = 1
                    r.trick_kind = "indy"
                    r.trick_label = f"{r.name.split('-')[0].upper()} 360° INDY!"
            self.trick_banner = r.trick_label
            self.trick_banner_t = r.air_dur + 1.0
            p_loc = (cx_r + r.u - cx_new, y_snow - cy_new + 0.14, -(r.s - self.s))
            self._emit_spray(p_loc, (r.du * 0.35, 1.8, 2.5), 8, 1.8, tint_code=1.0 if not r.is_gemma else 2.0, r_base=0.16)

        if r.airborne:
            r.air_t += dt
            r.vy -= 14.8 * dt
            r.y += r.vy * dt
            if r.y <= y_snow and r.air_t > 0.16:
                r.y = y_snow
                r.vy = dy_ds_snow * v_fwd
                r.air_h = 0.0
                r.airborne = False
                r.land_crouch = 1.0
                self.cam_shake = max(self.cam_shake, 0.36)
                self.trick_landed_flash = 0.90
                self.trick_banner_t = max(self.trick_banner_t, 1.00)
                p_loc = (cx_r + r.u - cx_new, y_snow - cy_new + 0.10, -(r.s - self.s))
                self._emit_spray(p_loc, (-r.du * 0.35, 2.2, 2.8), 12, 2.5, tint_code=0.0, r_base=0.19)
                self._emit_spray(p_loc, (r.du * 0.35, 1.6, 2.0), 5, 2.0, tint_code=1.0 if not r.is_gemma else 2.0, r_base=0.14)
            else:
                r.air_h = max(0.0, r.y - y_snow)
        else:
            r.y = y_snow
            r.vy = dy_ds_snow * v_fwd
            r.air_h = 0.0
            r.land_crouch = max(0.0, r.land_crouch - dt * 4.0)

        travel_yaw = math.atan2(cx_d_r + r.du / max(v_fwd, 5.0), 1.0)
        slope_pitch = math.atan(max(-0.62, min(0.50, dy_ds_snow)))

        if r.airborne:
            q = min(1.0, r.air_t / max(r.air_dur, 0.35))
            q_ease = q * q * (3.0 - 2.0 * q)
            spin_dir = 1.0 if r.is_gemma else -1.0
            r.board_yaw = -travel_yaw + spin_dir * (r.trick_spins * math.tau) * q_ease
            tweak = math.sin(q * math.pi)
            if r.trick_kind == "method":
                r.carve_roll = 0.74 * tweak * spin_dir
                r.board_pitch = 0.36 * tweak
            elif r.trick_kind == "indy":
                r.carve_roll = -0.52 * tweak * spin_dir
                r.board_pitch = 0.24 * tweak
            else:
                r.carve_roll = 0.36 * math.sin(q * math.tau)
                r.board_pitch = 0.26 * tweak
            r.hair_sway = 0.62 * spin_dir * tweak
            # Record world-space board nose & tail tips for sleek mid-air 3D trick ribbons!
            R_tr = _rot_ypr(r.board_yaw, r.board_pitch, r.carve_roll)
            nose_o = R_tr @ v3(0.0, 0.12, -0.98)
            tail_o = R_tr @ v3(0.0, 0.12,  0.98)
            r.air_ribbon.append((
                r.s,
                cx_r + r.u + float(nose_o[0]), r.y + float(nose_o[1]), float(nose_o[2]),
                cx_r + r.u + float(tail_o[0]), r.y + float(tail_o[1]), float(tail_o[2]),
            ))
        else:
            if r.air_ribbon:
                r.air_ribbon.popleft()
            r.board_yaw = -travel_yaw
            target_roll = float(np.clip(-r.du * 0.125, -0.78, 0.78))
            r.carve_roll += (target_roll - r.carve_roll) * min(1.0, dt * 9.0)
            r.board_pitch += (slope_pitch - r.board_pitch) * min(1.0, dt * 10.0)
            target_sway = float(np.clip(-r.du * 0.12 + 0.18 * math.sin(self.t * 4.5 + phase_off), -0.75, 0.75))
            r.hair_sway += (target_sway - r.hair_sway) * min(1.0, dt * 7.5)

        edge_mag = min(1.0, abs(r.carve_roll) / 0.36)
        r.push_trail(r.s, r.u, 0.0 if r.airborne else 1.0, max(0.35, edge_mag))

        if not r.airborne:
            spray_side = -math.copysign(1.0, r.du) if abs(r.du) > 0.35 else (-1.0 if r.is_gemma else 1.0)
            # Emit crisp directional alpine powder roostertail tightly along the carving edge!
            p_tail = (
                cx_r + r.u - cx_new + spray_side * 0.30,
                y_snow - cy_new + 0.05,
                -(r.s - self.s) + 0.52,
            )
            n_emit = 2 + int(edge_mag * 2.6) + (2 if (kick_trig or snare_trig) else 0)
            vel_sp = (
                spray_side * (2.6 + 3.4 * edge_mag),
                0.75 + 1.35 * edge_mag + 0.65 * snare,
                1.8 + 1.1 * edge_mag,
            )
            is_night = bool(_LOOKS[self.variants[self.variant % len(self.variants)]]["night"])
            tint = (1.0 if not r.is_gemma else 2.0) if (is_night and (snare > 0.42 or is_drop)) else 0.0
            self._emit_spray(p_tail, vel_sp, min(n_emit, 6), 0.55 + 0.55 * edge_mag, tint_code=tint, r_base=0.085 + 0.045 * edge_mag)

    # -- ultra-fast O(1) LUT vectorized heightfield evaluation -------------
    @staticmethod
    def _eval_snow_coarse(px: np.ndarray, pz: np.ndarray, fw) -> np.ndarray:
        """Ultra-fast conservative upper-bound heightfield eval (skips trig during coarse 2x2 march!)."""
        (
            _, _, ds_off,
            w_cx, w_cy, w_curv, w_hw, w_bl, w_br, w_mog, _,
            w_kh, w_ku, _, has_k, _, _,
            d_cx, d_cy, d_curv, d_hw, d_bl, d_br, _, _, d_kh, _,
            _, _,
        ) = fw
        f0 = F32(0.0)
        ds = -pz
        f = np.minimum(np.maximum(ds + ds_off, f0), F32(_WIN_LEN - 1.001))
        i0 = f.astype(I32)
        a = f - i0.astype(F32)

        cx = w_cx[i0] + d_cx[i0] * a
        cy = w_cy[i0] + d_cy[i0] * a
        curv = w_curv[i0] + d_curv[i0] * a
        hw = w_hw[i0] + d_hw[i0] * a
        bl = w_bl[i0] + d_bl[i0] * a
        br = w_br[i0] + d_br[i0] * a

        u = px - cx
        au = np.abs(u)
        u_in = np.minimum(np.maximum(u, -hw), hw)
        bowl = F32(0.013) * (u_in * u_in) - F32(0.32) * curv * u_in
        e = np.maximum(au - hw, f0)
        bt = np.where(u < f0, bl, br)
        bank = bt * (e / (e + F32(6.8))) + np.maximum(bt, f0) * F32(0.012) * np.minimum(e, F32(30.0))
        # Conservative +0.34m bound covers mogul & snow-drift wave peaks -> zero missed crests!
        h = cy + bowl + bank + F32(0.34)
        if has_k:
            kh_l = w_kh[i0] + d_kh[i0] * a
            on_k = kh_l > F32(1e-4)
            if on_k.any():
                ku = w_ku[i0]
                du_k = np.abs(u - ku)
                lat = np.minimum(np.maximum((F32(_KICKER_HALF_W + 0.65) - du_k) * F32(1.0 / 1.40), f0), F32(1.0))
                h = h + kh_l * (lat * lat * (F32(3.0) - F32(2.0) * lat))
        return h

    @staticmethod
    def _eval_snow_lut(px: np.ndarray, pz: np.ndarray, fw, return_extra: bool = False):
        """Evaluate exact snow height `H(px, pz)` (+ exact analytic normals when return_extra=True!)."""
        (
            _, _, ds_off,
            w_cx, w_cy, w_curv, w_hw, w_bl, w_br, w_mog, w_shd,
            w_kh, w_ku, w_kdr, has_k, ph_m, ph_d,
            d_cx, d_cy, d_curv, d_hw, d_bl, d_br, d_mog, d_shd, d_kh, d_kdr,
            w_cxd, w_cyd,
        ) = fw
        f0 = F32(0.0)
        f1 = F32(1.0)
        ds = -pz
        f = np.minimum(np.maximum(ds + ds_off, f0), F32(_WIN_LEN - 1.001))
        i0 = f.astype(I32)
        a = f - i0.astype(F32)

        cx = w_cx[i0] + d_cx[i0] * a
        cy = w_cy[i0] + d_cy[i0] * a
        curv = w_curv[i0] + d_curv[i0] * a
        hw = w_hw[i0] + d_hw[i0] * a
        bl = w_bl[i0] + d_bl[i0] * a
        br = w_br[i0] + d_br[i0] * a
        mog = w_mog[i0] + d_mog[i0] * a

        u = px - cx
        au = np.abs(u)
        on_piste = au <= hw
        u_in = np.minimum(np.maximum(u, -hw), hw)
        bowl = F32(0.013) * (u_in * u_in) - F32(0.32) * curv * u_in

        prof = bowl
        if not return_extra:
            # Fast conditional trig: only compute mogul sin on piste & drift sin off-piste!
            if on_piste.any():
                pi = np.flatnonzero(on_piste)
                prof[pi] += mog[pi] * np.sin(u[pi] * F32(0.42) + ds[pi] * F32(0.09) + ph_m)
            off_piste = ~on_piste
            if off_piste.any():
                oi = np.flatnonzero(off_piste)
                uo = u[oi]
                eo = au[oi] - hw[oi]
                bto = np.where(uo < f0, bl[oi], br[oi])
                bank = bto * (eo / (eo + F32(6.8))) + np.maximum(bto, f0) * F32(0.012) * np.minimum(eo, F32(30.0))
                drift = (
                    F32(0.32) * np.sin(ds[oi] * F32(0.11) + ph_d + uo * F32(0.24))
                    * np.minimum(f1, eo * F32(0.25))
                    * np.where(bto > f0, f1, F32(0.3))
                )
                prof[oi] += bank + drift

            if has_k:
                kh_l = w_kh[i0] + d_kh[i0] * a
                on_k = kh_l > F32(1e-4)
                if on_k.any():
                    ki = np.flatnonzero(on_k)
                    i0k = i0[ki]
                    i1k = i0k + I32(1)
                    ku = np.where(w_kh[i0k] >= w_kh[i1k], w_ku[i0k], w_ku[i1k])
                    du_k = np.abs(u[ki] - ku)
                    lat = np.minimum(np.maximum((F32(_KICKER_HALF_W + 0.65) - du_k) * F32(1.0 / 1.40), f0), f1)
                    prof[ki] += kh_l[ki] * (lat * lat * (F32(3.0) - F32(2.0) * lat))
            return cy + prof

        # --- return_extra=True: exact height + EXACT ANALYTIC NORMALS (saves 2 full evals!) ---
        bt = np.where(u < f0, bl, br)
        prof_u = np.zeros_like(ds)
        prof_ds = np.zeros_like(ds)

        if on_piste.any():
            pi = np.flatnonzero(on_piste)
            up = u[pi]
            ang_m = up * F32(0.42) + ds[pi] * F32(0.09) + ph_m
            mp = mog[pi]
            prof[pi] += mp * np.sin(ang_m)
            cm = mp * np.cos(ang_m)
            prof_u[pi] = F32(0.026) * up - F32(0.32) * curv[pi] + F32(0.42) * cm
            prof_ds[pi] = F32(0.09) * cm

        off_piste = ~on_piste
        if off_piste.any():
            oi = np.flatnonzero(off_piste)
            uo = u[oi]
            eo = au[oi] - hw[oi]
            bto = bt[oi]
            sgn = np.where(uo >= f0, f1, F32(-1.0))
            inv_e = f1 / (eo + F32(6.8))
            bank = bto * (eo * inv_e) + np.maximum(bto, f0) * F32(0.012) * np.minimum(eo, F32(30.0))
            dbank_de = bto * F32(6.8) * (inv_e * inv_e) + np.where(eo < F32(30.0), np.maximum(bto, f0) * F32(0.012), f0)
            amp_d = F32(0.32) * np.minimum(f1, eo * F32(0.25)) * np.where(bto > f0, f1, F32(0.3))
            ang_d = ds[oi] * F32(0.11) + ph_d + uo * F32(0.24)
            prof[oi] += bank + amp_d * np.sin(ang_d)
            cd = amp_d * np.cos(ang_d)
            prof_u[oi] = sgn * dbank_de + F32(0.24) * cd
            prof_ds[oi] = F32(0.11) * cd

        kh = None
        dr_k = None
        du_k = None
        if has_k:
            kh_l = w_kh[i0] + d_kh[i0] * a
            on_k = kh_l > F32(1e-4)
            if on_k.any():
                kh = np.zeros_like(ds)
                du_k = np.full_like(ds, F32(99.0))
                dr_k = np.full_like(ds, F32(-99.0))
                ki = np.flatnonzero(on_k)
                i0k = i0[ki]
                i1k = i0k + I32(1)
                ku = np.where(w_kh[i0k] >= w_kh[i1k], w_ku[i0k], w_ku[i1k])
                du_sub = u[ki] - ku
                adu_sub = np.abs(du_sub)
                qt = np.minimum(np.maximum((F32(_KICKER_HALF_W + 0.65) - adu_sub) * F32(1.0 / 1.40), f0), f1)
                lat = qt * qt * (F32(3.0) - F32(2.0) * qt)
                kh[ki] = kh_l[ki] * lat
                du_k[ki] = adu_sub
                dr_k[ki] = w_kdr[i0k] + d_kdr[i0k] * a[ki]
                # Analytic kicker normal contribution
                dlat_du = np.where(du_sub >= f0, F32(-1.0), f1) * (F32(6.0 / 1.40) * qt * (f1 - qt))
                prof_u[ki] += kh_l[ki] * dlat_du
                prof_ds[ki] += d_kh[i0k] * lat

        h = cy + prof if kh is None else (cy + prof + kh)
        # Exact analytic surface normal: nx = -dH/dx, ny = 1, nz = -dH/dz
        dh_dx = prof_u
        dh_dz = -(w_cyd[i0] + prof_ds) + dh_dx * w_cxd[i0]
        nx = -dh_dx
        nz = -dh_dz
        inv_nl = f1 / np.sqrt(nx * nx + f1 + nz * nz)
        nx = nx * inv_nl
        ny = inv_nl
        nz = nz * inv_nl
        shd = w_shd[i0] + d_shd[i0] * a
        return h, u, hw, ds, kh, dr_k, du_k, shd, bt, nx, ny, nz

    @staticmethod
    def _sample_cloud_bilinear(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Smooth 2x2 bilinear lookup in _CLOUD_TEX (128x128 periodic noise)."""
        uf = u + F32(4096.0)
        vf = v + F32(4096.0)
        iu0 = uf.astype(I32)
        iv0 = vf.astype(I32)
        fx = uf - iu0.astype(F32)
        fy = vf - iv0.astype(F32)
        x0 = iu0 & 127
        y0 = iv0 & 127
        x1 = (x0 + 1) & 127
        y1 = (y0 + 1) & 127
        tex = _CLOUD_TEX
        a0 = tex[y0, x0]
        a1 = tex[y0, x1]
        b0 = tex[y1, x0]
        b1 = tex[y1, x1]
        top = a0 + (a1 - a0) * fx
        bot = b0 + (b1 - b0) * fx
        return top + (bot - top) * fy

    # -- masked sky, sun/moon, fluffy volumetric cumulus & vivid aurora ----
    def _render_sky(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, telem,
                    sky_mask: np.ndarray | None = None):
        rx_full, ry_full, rz_full = cam.ray_dirs()
        H, W = fb.H, fb.W
        if sky_mask is not None:
            sy_i, sx_i = np.nonzero(sky_mask)
            if len(sy_i) == 0:
                return
            rx = rx_full[sy_i, sx_i]
            ry = ry_full[sy_i, sx_i]
            rz = rz_full[sy_i, sx_i]
        else:
            sy_i = sx_i = None
            rx = rx_full.ravel()
            ry = ry_full.ravel()
            rz = rz_full.ravel()

        f0, f1 = F32(0.0), F32(1.0)
        el = np.minimum(np.maximum(ry, F32(-0.15)), f1)
        t_up = np.minimum(np.maximum(el * F32(2.6), f0), f1)
        t_hi = np.minimum(np.maximum((el - F32(0.16)) * F32(2.2), f0), f1)
        sky = look["sky_hor"] + (look["sky_mid"] - look["sky_hor"]) * t_up[:, None]
        sky += (look["sky_zen"] - sky) * t_hi[:, None]

        sd = look["sun_dir"]
        cos_s = rx * F32(sd[0]) + ry * F32(sd[1]) + rz * F32(sd[2])
        cs_neg = np.minimum(cos_s - f1, f0)
        halo1 = np.exp(cs_neg * F32(8.5))
        halo2 = np.exp(cs_neg * F32(96.0))
        disc = np.minimum(np.maximum((cos_s - F32(0.9964)) * F32(550.0), f0), f1)
        sky += look["sun_halo"] * (halo1 * F32(0.24 if look["night"] else 0.36))[:, None]
        sky += look["sun_col"] * (halo2 * F32(0.46) + disc * F32(1.08))[:, None]

        if not look["night"]:
            # Subtle warm crepuscular alpine sunburst shafts fanning out from sun!
            ang_s = np.arctan2(ry - F32(sd[1]), rx - F32(sd[0]))
            rf = F32(0.5) + F32(0.5) * np.sin(ang_s * F32(8.0) + F32(self.t * 0.14))
            shafts = (rf * rf * rf) * np.exp(cs_neg * F32(4.2)) * np.minimum(np.maximum(ry * F32(6.0), f0), f1)
            sky += look["sun_col"] * (shafts * F32(0.18 if look["bloom_th"] < 0.78 else 0.11))[:, None]

            # Fluffy painterly bilinear cumulus clouds (zero harsh sine stripes!)
            above = ry > F32(0.020)
            if above.any():
                ai = np.flatnonzero(above)
                rxa, rya, rza = rx[ai], ry[ai], rz[ai]
                iy = f1 / np.maximum(rya, F32(0.055))
                cu = rxa * iy * F32(11.5) + F32(self.t * 0.42)
                cv = rza * iy * F32(11.5) - F32(self.t * 0.28)
                n1 = self._sample_cloud_bilinear(cu, cv)
                n2 = self._sample_cloud_bilinear(cu * F32(2.15) + F32(29.0), cv * F32(2.15) + F32(13.0))
                dens = np.minimum(np.maximum((n1 * F32(0.68) + n2 * F32(0.32) - F32(0.52)) * F32(2.85), f0), f1)
                fade = np.minimum((rya - F32(0.020)) * F32(7.5), f1) * np.minimum(np.maximum((F32(0.76) - rya) * F32(2.4), f0), f1)
                dens *= fade
                shade = np.minimum(np.maximum(F32(0.42) + F32(0.58) * n2 + halo1[ai] * F32(0.38), f0), f1)
                ccol = look["cloud_lo"] + (look["cloud_hi"] - look["cloud_lo"]) * shade[:, None]
                d_w = (dens * F32(0.84))[:, None]
                sky[ai] = sky[ai] * (f1 - d_w) + ccol * d_w
        else:
            # Dual-curtain shimmering Aurora Borealis with vertical magnetic rays!
            pad = float(getattr(telem, "pad_env", 0.45)) if telem is not None else 0.45
            lead = float(getattr(telem, "lead_env", 0.30)) if telem is not None else 0.30
            az = np.arctan2(rx, -rz)
            w1 = np.sin(az * F32(3.2) + F32(self.t * 0.45) + np.sin(az * F32(1.6) - F32(self.t * 0.25)) * F32(1.4))
            w2 = np.cos(az * F32(7.5) - F32(self.t * 0.68) + ry * F32(5.5))
            stripes = F32(0.50) + F32(0.50) * np.sin(az * F32(24.0) + w1 * F32(2.6) + F32(self.t * 1.4))
            band_y = F32(0.085) + F32(0.055) * w1
            up_d = ry - band_y
            curt_g = np.where(up_d >= f0, np.exp(-up_d * F32(8.8)), np.exp(up_d * F32(28.0)))
            curt_g *= (F32(0.38) + F32(0.62) * np.maximum(w2, f0)) * stripes
            dv = (ry - (band_y + F32(0.095))) * F32(10.0)
            curt_v = np.exp(-(dv * dv)) * np.minimum(np.maximum(F32(0.45) + F32(0.55) * w1, f0), f1)
            vis_a = np.minimum(np.maximum((ry + F32(0.02)) * F32(9.0), f0), f1)
            aur_gain = F32(0.64 + 0.40 * pad + 0.24 * lead) * vis_a
            sky += (curt_g * aur_gain)[:, None] * np.array([0.14, 0.98, 0.72], F32)
            sky += (curt_v * aur_gain * F32(0.76))[:, None] * np.array([0.64, 0.34, 1.00], F32)

        if sy_i is not None:
            fb.rgb[sy_i, sx_i] = sky
        else:
            fb.rgb[:] = sky.reshape(H, W, 3)

        if look["night"]:
            s_pts = cam.pos[None, :] + self._star_dir * F32(500.0)
            sx, sy, _, ok = cam.project(s_pts)
            vis = ok & (sx >= f0) & (sx < F32(W)) & (sy >= f0) & (sy < F32(H))
            if vis.any():
                vi = np.flatnonzero(vis)
                ix = sx[vi].astype(I32)
                iy = sy[vi].astype(I32)
                if sky_mask is not None:
                    on_s = sky_mask[iy, ix]
                    if not on_s.any():
                        return
                    sel = np.flatnonzero(on_s)
                    vi, ix, iy = vi[sel], ix[sel], iy[sel]
                tw = F32(0.66) + F32(0.34) * np.sin(self._star_ph[vi] + F32(self.t * 3.1))
                sc = self._star_col[vi] * (self._star_mag[vi] * tw)[:, None] * F32(1.18)
                fb.rgb[iy, ix] += sc
                fb.matbuf[iy, ix] = U8(MAT_STAR)

    # -- hierarchical 2x2 terrain cast + analytic normals snow shader ------
    def _render_terrain(self, fb: FrameBuffer3D, cam: Camera3D, fw, look: dict, telem):
        """2x2 hierarchical coarse-to-fine 3D terrain cast + exact analytic surface normals."""
        H, W = fb.H, fb.W
        f0, f1 = F32(0.0), F32(1.0)
        ux, uy, uz = cam.unnorm_rays()
        dx_f = ux.ravel()
        dy_f = uy.ravel()
        dz_f = uz.ravel()

        cam_x, cam_y, cam_z = F32(cam.pos[0]), F32(cam.pos[1]), F32(cam.pos[2])

        w_cy, w_bl, w_br = fw[4], fw[7], fw[8]
        ds_ahead = np.maximum(_WIN_DS_IDX - fw[2] - (-cam_z), F32(0.8))
        y_top = w_cy + np.maximum(np.maximum(w_bl, w_br), f0) * F32(1.15) + F32(3.6)
        dy_ceil = F32(min(0.45, max(0.06, float(np.max((y_top - cam_y) / ds_ahead)) + 0.04)))

        hit_idx_parts: list[np.ndarray] = []
        hit_lo_parts: list[np.ndarray] = []
        hit_hi_parts: list[np.ndarray] = []
        ray_t = _RAY_T

        if H >= 8 and W >= 8:
            # Stage 1: Coarse 2x2 batched active-compaction march (4 steps/iter -> 9 iters max!)
            ux_c = ux[0::2, 0::2]
            uy_c = uy[0::2, 0::2]
            uz_c = uz[0::2, 0::2]
            Hc, Wc = ux_c.shape
            c_act = np.flatnonzero(uy_c.ravel() < dy_ceil).astype(I32)
            k_coarse = np.full(Hc * Wc, _RAY_MISS, dtype=np.int16)

            if len(c_act):
                cdx = ux_c.ravel()[c_act]
                cdy = uy_c.ravel()[c_act]
                cdz = uz_c.ravel()[c_act]
                for k0 in range(0, _N_RAY_STEPS, 4):
                    if len(c_act) == 0:
                        break
                    k1 = min(_N_RAY_STEPS, k0 + 4)
                    tk = ray_t[k0:k1, None]
                    h_c = self._eval_snow_coarse(cam_x + tk * cdx[None, :], cam_z + tk * cdz[None, :], fw)
                    below = (cam_y + tk * cdy[None, :]) <= h_c
                    any_h = below.any(axis=0)
                    if any_h.any():
                        k_first = np.argmax(below[:, any_h], axis=0) + k0
                        k_coarse[c_act[any_h]] = k_first.astype(np.int16)
                        keep = ~any_h
                        if not keep.any():
                            break
                        c_act = c_act[keep]
                        cdx = cdx[keep]
                        cdy = cdy[keep]
                        cdz = cdz[keep]

            # Stage 2: 3x3 min dilation backed off by 2 coarse steps -> safe exact fine starting step
            kc2 = k_coarse.reshape(Hc, Wc)
            pm = np.pad(kc2, 1, mode="edge")
            k_min3 = np.minimum(
                np.minimum(np.minimum(pm[:-2, :-2], pm[:-2, 1:-1]), np.minimum(pm[:-2, 2:], pm[1:-1, :-2])),
                np.minimum(np.minimum(pm[1:-1, 1:-1], pm[1:-1, 2:]), np.minimum(pm[2:, :-2], np.minimum(pm[2:, 1:-1], pm[2:, 2:]))),
            )
            ks_val = np.where(k_min3 < _RAY_MISS, np.maximum(k_min3 - np.int16(1), np.int16(0)), _RAY_MISS)
            k_start2 = np.empty((H, W), dtype=np.int16)
            h2, w2 = Hc * 2, Wc * 2
            if h2 <= H and w2 <= W:
                k_start2[0:h2:2, 0:w2:2] = ks_val
                k_start2[1:h2:2, 0:w2:2] = ks_val
                k_start2[0:h2:2, 1:w2:2] = ks_val
                k_start2[1:h2:2, 1:w2:2] = ks_val
                if H > h2:
                    k_start2[h2:, :w2] = k_start2[h2 - 1 : h2, :w2]
                if W > w2:
                    k_start2[:, w2:] = k_start2[:, w2 - 1 : w2]
            else:
                k_start2[0::2, 0::2] = ks_val
                if H > 1:
                    k_start2[1::2, 0::2] = ks_val[: H // 2, :]
                if W > 1:
                    k_start2[0::2, 1::2] = ks_val[:, : W // 2]
                if H > 1 and W > 1:
                    k_start2[1::2, 1::2] = ks_val[: H // 2, : W // 2]

            ks_flat = k_start2.ravel()
            act = np.flatnonzero((ks_flat < _RAY_MISS) & (dy_f < dy_ceil)).astype(I32)
            if len(act):
                k_cur = ks_flat[act].astype(I32)
                dx_a, dy_a, dz_a = dx_f[act], dy_f[act], dz_f[act]
                # Peel 3 single steps (catches ~96% of all terrain hits with 1-step coarse back-off!)
                for _ in range(3):
                    if len(act) == 0:
                        break
                    tk = ray_t[k_cur]
                    h = self._eval_snow_lut(cam_x + tk * dx_a, cam_z + tk * dz_a, fw, return_extra=False)
                    hit = (cam_y + tk * dy_a) <= h
                    if hit.any():
                        kh = k_cur[hit]
                        hit_idx_parts.append(act[hit])
                        hit_hi_parts.append(ray_t[kh])
                        hit_lo_parts.append(np.where(kh > 0, ray_t[np.maximum(kh - 1, 0)], F32(0.20)))
                        keep = ~hit
                        if not keep.any():
                            act = act[:0]
                            break
                        act = act[keep]
                        k_cur = k_cur[keep]
                        dx_a = dx_a[keep]
                        dy_a = dy_a[keep]
                        dz_a = dz_a[keep]
                    k_cur += 1
                    in_r = k_cur < _N_RAY_STEPS
                    if not in_r.all():
                        if not in_r.any():
                            act = act[:0]
                            break
                        act = act[in_r]
                        k_cur = k_cur[in_r]
                        dx_a = dx_a[in_r]
                        dy_a = dy_a[in_r]
                        dz_a = dz_a[in_r]

                # Finish tiny remaining horizon silhouette rays in 8-step blocks (0 Python loop stalls!)
                while len(act) > 0:
                    rem_max = _N_RAY_STEPS - int(k_cur.min())
                    if rem_max <= 0:
                        break
                    blk = min(8, rem_max)
                    ks_blk = np.minimum(k_cur[None, :] + np.arange(blk, dtype=I32)[:, None], I32(_N_RAY_STEPS - 1))
                    tk = ray_t[ks_blk]
                    h = self._eval_snow_lut(
                        (cam_x + tk * dx_a[None, :]).ravel(),
                        (cam_z + tk * dz_a[None, :]).ravel(),
                        fw,
                        return_extra=False,
                    ).reshape(blk, -1)
                    below = (cam_y + tk * dy_a[None, :]) <= h
                    any_h = below.any(axis=0)
                    if any_h.any():
                        hi_loc = np.flatnonzero(any_h)
                        off_k = np.argmax(below[:, hi_loc], axis=0)
                        kh = np.minimum(k_cur[hi_loc] + off_k, I32(_N_RAY_STEPS - 1))
                        hit_idx_parts.append(act[hi_loc])
                        hit_hi_parts.append(ray_t[kh])
                        hit_lo_parts.append(np.where(kh > 0, ray_t[np.maximum(kh - 1, 0)], F32(0.20)))
                        keep = ~any_h
                        if not keep.any():
                            break
                        act = act[keep]
                        k_cur = k_cur[keep]
                        dx_a = dx_a[keep]
                        dy_a = dy_a[keep]
                        dz_a = dz_a[keep]
                    k_cur += blk
                    in_r = k_cur < _N_RAY_STEPS
                    if not in_r.all():
                        if not in_r.any():
                            break
                        act = act[in_r]
                        k_cur = k_cur[in_r]
                        dx_a = dx_a[in_r]
                        dy_a = dy_a[in_r]
                        dz_a = dz_a[in_r]
        else:
            act = np.flatnonzero(dy_f < dy_ceil).astype(I32)
            if len(act):
                dx_a, dy_a, dz_a = dx_f[act], dy_f[act], dz_f[act]
                t_prev = F32(0.20)
                for k in range(_N_RAY_STEPS):
                    if len(act) == 0:
                        break
                    tk = ray_t[k]
                    h = self._eval_snow_lut(cam_x + tk * dx_a, cam_z + tk * dz_a, fw, return_extra=False)
                    hit = (cam_y + tk * dy_a) <= h
                    if hit.any():
                        nh = int(hit.sum())
                        hit_idx_parts.append(act[hit])
                        hit_lo_parts.append(np.full(nh, t_prev, F32))
                        hit_hi_parts.append(np.full(nh, tk, F32))
                        keep = ~hit
                        if not keep.any():
                            break
                        act = act[keep]
                        dx_a, dy_a, dz_a = dx_a[keep], dy_a[keep], dz_a[keep]
                    t_prev = tk

        if not hit_idx_parts:
            return

        hidx = np.concatenate(hit_idx_parts) if len(hit_idx_parts) > 1 else hit_idx_parts[0]
        lo = np.concatenate(hit_lo_parts) if len(hit_lo_parts) > 1 else hit_lo_parts[0]
        hi = np.concatenate(hit_hi_parts) if len(hit_hi_parts) > 1 else hit_hi_parts[0]
        dx_h, dy_h, dz_h = dx_f[hidx], dy_f[hidx], dz_f[hidx]

        # 2 vectorized bisection steps -> crisp sub-decimeter snow crest depth (saves 1 full terrain pass!)
        for _ in range(2):
            mid = (lo + hi) * F32(0.5)
            hm = self._eval_snow_lut(cam_x + mid * dx_h, cam_z + mid * dz_h, fw, return_extra=False)
            below = (cam_y + mid * dy_h) <= hm
            hi = np.where(below, mid, hi)
            lo = np.where(below, lo, mid)

        th = (lo + hi) * F32(0.5)
        px = cam_x + th * dx_h
        pz = cam_z + th * dz_h
        # Single final eval returns exact height, terrain metadata AND exact analytic normals (0 finite-diff calls!)
        h0, u_h, hw_h, ds_h, kh_h, dr_k, du_k, shd_h, bt_h, nx, ny, nz = self._eval_snow_lut(
            px, pz, fw, return_extra=True
        )

        ld = look["light_dir"]
        ndl = np.minimum(np.maximum(nx * F32(ld[0]) + ny * F32(ld[1]) + nz * F32(ld[2]), f0), f1)
        # Fast ndl^1.25 via ndl * sqrt(sqrt(ndl)) (avoids slow np.power!)
        sun_k = (ndl * np.sqrt(np.sqrt(ndl))) * (f1 - shd_h)

        au_h = np.abs(u_h)
        edge_blend = np.minimum(np.maximum((au_h - (hw_h - f1)) * F32(0.52), f0), f1)

        # Groomed corduroy snow ribs along piste + clean piste boundary edge stripe
        cord_fade = np.exp(-th * F32(0.044)) * (f1 - edge_blend)
        cord = np.sin(u_h * F32(6.5)) * F32(0.044) * cord_fade
        d_lane = (au_h - (hw_h - F32(0.35))) * F32(2.8)
        lane_line = np.exp(-(d_lane * d_lane)) * F32(0.24) * np.exp(-th * F32(0.025))

        lit_base = look["snow_lit"] + (look["bank_lit"] - look["snow_lit"]) * edge_blend[:, None]
        sh_base = look["snow_sh"] + (look["bank_sh"] - look["snow_sh"]) * edge_blend[:, None]
        col = sh_base + (lit_base - sh_base) * sun_k[:, None]
        col *= (f1 + cord)[:, None]
        col += (look["carve_col"] - col) * lane_line[:, None]

        # Exposed alpine granite cliff face on steep rocky cliff walls (`cliff_overlook`!)
        steep_cliff = (bt_h > F32(7.0)) & (edge_blend > F32(0.35)) & (ny < F32(0.84))
        if steep_cliff.any():
            ci = np.flatnonzero(steep_cliff)
            rk = np.minimum(np.maximum((F32(0.84) - ny[ci]) * F32(3.6), f0), F32(0.82))
            rock_lit = look["cliff_rock"] * (F32(0.55) + F32(0.65) * sun_k[ci])[:, None]
            col[ci] += (rock_lit - col[ci]) * rk[:, None]

        # Crisp sunlit snow specular sheen (fast squaring instead of np.power(..., 28)!)
        inv_vd = f1 / np.sqrt(dx_h * dx_h + dy_h * dy_h + dz_h * dz_h)
        hx_v = -dx_h * inv_vd + F32(ld[0])
        hy_v = -dy_h * inv_vd + F32(ld[1])
        hz_v = -dz_h * inv_vd + F32(ld[2])
        inv_hl = f1 / np.maximum(np.sqrt(hx_v * hx_v + hy_v * hy_v + hz_v * hz_v), F32(1e-5))
        ndh = np.minimum(np.maximum((nx * hx_v + ny * hy_v + nz * hz_v) * inv_hl, f0), f1)
        n2 = ndh * ndh
        n4 = n2 * n2
        n8 = n4 * n4
        n16 = n8 * n8
        spec = (n16 * n8 * n4) * F32(0.24 if not look["night"] else 0.14) * (f1 - edge_blend * F32(0.5))
        col += look["light_col"] * spec[:, None]

        # Fine sunlit diamond-dust micro-glints (replaces blocky coarse horizontal rectangles!)
        near_sp = (th < F32(36.0)) & (sun_k > F32(0.28))
        if near_sp.any():
            hat = float(getattr(telem, "hat_env", 0.25)) if telem is not None else 0.25
            nsi = np.flatnonzero(near_sp)
            cu_s = np.floor(u_h[nsi] * F32(7.5)).astype(I32)
            cs_s = np.floor((ds_h[nsi] + F32(self.s % 256.0)) * F32(5.2)).astype(I32)
            h_sp = ((cu_s * I32(374761393)) ^ (cs_s * I32(668265263))) & I32(0x7FFFFFFF)
            h_sp = ((h_sp ^ (h_sp >> I32(13))) * I32(1274126177)) & I32(0xFF)
            sp_hit = h_sp > I32(251)
            if sp_hit.any():
                si = nsi[sp_hit]
                sp_tw = F32(0.50) + F32(0.50) * np.sin(F32(self.t * 9.0) + h_sp[sp_hit].astype(F32))
                sp_gain = F32(0.26 + 0.24 * hat) * np.exp(-th[si] * F32(0.055)) * sp_tw
                col[si] += look["light_col"] * sp_gain[:, None]

        # Kicker ramp launch stripes & chevron lip markings (zero work when no kicker!)
        if kh_h is not None:
            on_kicker = kh_h > F32(0.12)
            if on_kicker.any():
                ki = np.flatnonzero(on_kicker)
                dr_sub = dr_k[ki]
                du_sub = du_k[ki]
                d_lip = (dr_sub - F32(0.15)) * F32(1.6)
                lip_band = np.exp(-(d_lip * d_lip))
                d_rail = (du_sub - F32(_KICKER_HALF_W - 0.35)) * F32(2.4)
                side_rail = np.exp(-(d_rail * d_rail))
                chev = np.minimum(np.maximum(np.sin((dr_sub + du_sub * F32(0.75)) * F32(2.3)) - F32(0.55), f0), f1) * F32(1.5) * (dr_sub < F32(0.4))
                lip_c = look["flag_b"] if not look["night"] else NEON["cyan"]
                col[ki] = col[ki] * (f1 - lip_band * F32(0.62))[:, None] + lip_c * (lip_band * F32(0.78))[:, None]
                col[ki] = col[ki] * (f1 - side_rail * F32(0.65))[:, None] + look["flag_r"] * (side_rail * F32(0.78))[:, None]
                col[ki] += lip_c * (chev * F32(0.30))[:, None]

        # Crisp dual-edge S-carve snowboard trenches (localized to each rider's corridor!)
        for rider, accent_c in ((self.neon, NEON["cyan"]), (self.gemma, GEMMA["accent2"])):
            tr = rider.ordered_trail(self.s)
            if tr is None:
                continue
            tr_ds, tr_u, tr_g, tr_e = tr
            s_min, s_max = float(tr_ds[0]), float(tr_ds[-1])
            u_min, u_max = float(tr_u.min()) - 1.35, float(tr_u.max()) + 1.35
            in_tr = (ds_h >= F32(s_min)) & (ds_h <= F32(s_max)) & (u_h >= F32(u_min)) & (u_h <= F32(u_max)) & (th < F32(50.0))
            if not in_tr.any():
                continue
            ti = np.flatnonzero(in_tr)
            ds_t = ds_h[ti]
            u_tr = np.interp(ds_t, tr_ds, tr_u).astype(F32)
            g_tr = np.interp(ds_t, tr_ds, tr_g).astype(F32)
            e_tr = np.interp(ds_t, tr_ds, tr_e).astype(F32)
            dist_u = np.abs(u_h[ti] - u_tr)
            age_fade = np.minimum(np.maximum((ds_t - F32(s_min)) * F32(1.0 / max(s_max - s_min, 1.0)), f0), f1)
            # Tighter, sharper carved edge trench + bright sunlit displaced snow berm!
            dg = dist_u * F32(3.6)
            groove = np.exp(-(dg * dg)) * g_tr * (F32(0.68) + F32(0.32) * e_tr) * (F32(0.32) + F32(0.68) * age_fade)
            db = (dist_u - F32(0.36)) * F32(4.2)
            berm = np.exp(-(db * db)) * g_tr * e_tr * age_fade * F32(0.40)
            col[ti] += (look["carve_col"] - col[ti]) * (groove * F32(0.82))[:, None]
            if look["night"]:
                col[ti] += accent_c * (groove * F32(0.36))[:, None]
            col[ti] += look["snow_lit"] * berm[:, None]

        # Midnight Slalom floodlight snow pools + soft neon board bounce
        if look["night"]:
            fl_period = F32(28.0)
            fl_off = F32((self.s - 6.0) % 28.0)
            s_mod = (ds_h + fl_off) % fl_period
            fl_d = np.minimum(s_mod, fl_period - s_mod)
            pool = np.exp(-(fl_d * fl_d) * F32(0.0132) - (u_h * u_h) * F32(0.0121))
            col += np.array([0.30, 0.42, 0.62], F32) * (pool * F32(0.68))[:, None]
            for rider, gc in ((self.neon, NEON["cyan"]), (self.gemma, GEMMA["accent2"])):
                rds = F32(rider.s - self.s)
                near_gl = (np.abs(ds_h - rds) < F32(5.5)) & (np.abs(u_h - F32(rider.u)) < F32(5.5))
                if near_gl.any():
                    gi = np.flatnonzero(near_gl)
                    d2 = (ds_h[gi] - rds) ** 2 + (u_h[gi] - F32(rider.u)) ** 2
                    gl = np.exp(-d2 * F32(0.24)) * F32(0.28 / (1.0 + 0.25 * rider.air_h))
                    col[gi] += gc * gl[:, None]

        # Crisp dark-blue grounded drop shadows beneath Neon-chan & Gemma-chan!
        sh_dx = F32(-ld[0] * 0.42)
        sh_dz = F32(-ld[2] * 0.42)
        cx_o = fw[0]
        for rider in (self.neon, self.gemma):
            cx_r, *_ = self.stream.spine_at(rider.s)
            rx_l = F32(cx_r + rider.u - cx_o) + sh_dx * F32(rider.air_h)
            rz_l = F32(-(rider.s - self.s)) + sh_dz * F32(rider.air_h)
            rad_x = F32(0.78 + 0.14 * rider.air_h)
            rad_z = F32(1.22 + 0.16 * rider.air_h)
            in_box = (np.abs(px - rx_l) < rad_x * F32(1.75)) & (np.abs(pz - rz_l) < rad_z * F32(1.75))
            if in_box.any():
                bi = np.flatnonzero(in_box)
                el2 = ((px[bi] - rx_l) / rad_x) ** 2 + ((pz[bi] - rz_l) / rad_z) ** 2
                near_sh = el2 < F32(2.8)
                if near_sh.any():
                    si = bi[near_sh]
                    soft_sh = np.exp(-el2[near_sh] * F32(1.30)) * F32(0.78 / (1.0 + 0.12 * rider.air_h))
                    col[si] += (look["shadow_col"] - col[si]) * soft_sh[:, None]

        # Smooth atmospheric alpine distance haze (fast x^1.5 via x*sqrt(x), no np.power!)
        tn = th * F32(1.0 / 122.0)
        fog_t = f1 - np.exp(-(tn * np.sqrt(tn)))
        far_fade = np.minimum(np.maximum((th - F32(138.0)) * F32(1.0 / 56.0), f0), f1)
        fog_t = np.maximum(fog_t, far_fade * F32(0.90))
        col += (look["fog"] - col) * fog_t[:, None]

        fb.rgb.reshape(-1, 3)[hidx] = col
        fb.zbuf.reshape(-1)[hidx] = th
        fb.matbuf.reshape(-1)[hidx] = U8(MAT_SNOW)

    # -- frustum-culled sculpted alpine mountain panorama ------------------
    def _render_mountains(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, var_key: str):
        cached = self._mtn_cache.get(var_key)
        if cached is None:
            # Gently blend lower rocky foothills toward aerial fog so valleys melt naturally into horizon haze!
            rock_haze = look["mtn_rock"] * F32(0.76) + look["fog"] * F32(0.24)
            cols = (
                rock_haze[None, :] * (F32(1.0) - _MTN_SNOW)[:, None]
                + look["mtn_snow"][None, :] * _MTN_SNOW[:, None]
            ).astype(F32)
            mats = np.where(_MTN_SNOW > F32(0.5), U8(MAT_SNOW), U8(MAT_TERRAIN))
            cached = (cols, mats)
            self._mtn_cache[var_key] = cached
        cols_all, mats_all = cached

        # Cull mountains behind/outside camera forward cone (~72% of 360° ring skipped!)
        dots = _MTN_DIRS[:, 0] * F32(cam.fwd[0]) + _MTN_DIRS[:, 2] * F32(cam.fwd[2])
        vis_t = dots > F32(0.46)
        if not vis_t.any():
            return
        ti = np.flatnonzero(vis_t)

        verts = self._mtn_verts_buf
        verts[:, 0] = _MTN_VERTS[:, 0] + cam.pos[0]
        verts[:, 1] = _MTN_VERTS[:, 1] + (cam.pos[1] - F32(8.0))
        verts[:, 2] = _MTN_VERTS[:, 2] + cam.pos[2]

        rasterize_triangles(
            fb,
            cam,
            verts,
            _MTN_TRIS[ti],
            cols_all[ti],
            normals=_MTN_NRMS[ti],
            mat_ids=mats_all[ti],
            light_dir=look["light_dir"],
            light_col=look["light_col"],
            amb_sky=look["mtn_amb_sky"],
            amb_gnd=look["mtn_amb_gnd"],
            fog_col=look["fog"],
            fog_dist=285.0,
            cull_back=True,
            spec_strength=0.06,
        )

    # -- vectorized & frustum-culled streamed roadside 3D scenery ----------
    def _render_scenery(self, fb: FrameBuffer3D, cam: Camera3D, fw, look: dict, telem):
        s_o = self.s
        cx_o, cy_o = fw[0], fw[1]
        st = self.stream

        # Camera frustum culling parameters in local coordinates
        cam_x, cam_z = float(cam.pos[0]), float(cam.pos[2])
        fx_c, fz_c = float(cam.fwd[0]), float(cam.fwd[2])
        rx_c, rz_c = float(cam.right[0]), float(cam.right[2])
        half_tan_x = (float(cam.W) / max(1.0, 2.0 * float(cam.f))) * 1.18

        def in_frustum(xl: float, zl: float, margin: float) -> bool:
            dx = xl - cam_x
            dz = zl - cam_z
            zc = dx * fx_c + dz * fz_c
            if zc < -margin:
                return False
            xc = abs(dx * rx_c + dz * rz_c)
            return xc <= max(zc, 2.0) * half_tan_x + margin

        tri_verts: list[np.ndarray] = []
        tri_idx: list[np.ndarray] = []
        tri_cols: list[np.ndarray] = []
        tri_mats: list[np.ndarray] = []
        tri_ems: list[np.ndarray] = []
        v_off = 0

        qb = _QuadBatch()
        cable_p0: list[list[float]] = []
        cable_p1: list[list[float]] = []
        cable_col: list[np.ndarray] = []

        glow_pts: list[list[float]] = []
        glow_r: list[float] = []
        glow_col: list[np.ndarray] = []
        smoke_pts: list[list[float]] = []
        smoke_r: list[float] = []
        smoke_col: list[np.ndarray] = []
        flood_beams: list[tuple[list[float], list[float]]] = []

        lift_top_l: list[list[float]] = []
        lift_top_r: list[list[float]] = []

        beat_pulse = float(getattr(telem, "kick_env", 0.0)) if telem is not None else 0.0
        steel_c = hex_rgb("#4a5c78") if not look["night"] else hex_rgb("#2c3e5e")

        def add_mesh(v_m: np.ndarray, t_m: np.ndarray, c_m: np.ndarray, m_m: np.ndarray, e_m: np.ndarray):
            nonlocal v_off
            tri_verts.append(v_m)
            tri_idx.append(t_m + v_off)
            tri_cols.append(c_m)
            tri_mats.append(m_m)
            tri_ems.append(e_m)
            v_off += len(v_m)

        # 1. Vectorized & frustum-culled evergreen pines (with subtle natural foliage tint variety!)
        vis_pines = []
        for s_p, x_w, y_w, h_p, w_sc, yaw_p in st.pines:
            ds = s_p - s_o
            if ds < -2.0 or ds > 128.0:
                continue
            xl, zl = x_w - cx_o, -ds
            if not in_frustum(xl, zl, 4.5):
                continue
            vis_pines.append((xl, y_w - cy_o, zl, h_p, h_p * w_sc, yaw_p))

        if vis_pines:
            np_n = len(vis_pines)
            pa = np.asarray(vis_pines, dtype=F32)
            px_p, py_p, pz_p = pa[:, 0:1], pa[:, 1:2], pa[:, 2:3]
            sh_p, sw_p, yw_p = pa[:, 3:4], pa[:, 4:5], pa[:, 5:6]
            cy_p = np.cos(yw_p)
            sy_p = np.sin(yw_p)
            vx = (_PINE_V[None, :, 0] * cy_p + _PINE_V[None, :, 2] * sy_p) * sw_p + px_p
            vy = _PINE_V[None, :, 1] * sh_p + py_p
            vz = (-_PINE_V[None, :, 0] * sy_p + _PINE_V[None, :, 2] * cy_p) * sw_p + pz_p
            v_all = np.stack((vx, vy, vz), axis=2).reshape(-1, 3)

            offs = (np.arange(np_n, dtype=I32) * _PINE_NV)[:, None, None]
            t_all = (_PINE_T[None, :, :] + offs).reshape(-1, 3)

            pine_pal = np.stack((look["wood"], look["pine_dark"], look["pine_mid"], look["pine_snow"]), axis=0)
            pine_cols_tpl = pine_pal[_PINE_ROLES]
            # Subtle per-tree evergreen spruce hue variation (keeps snow caps crisp!)
            tint_var = (F32(0.88) + F32(0.24) * (F32(0.5) + F32(0.5) * np.sin(yw_p * F32(3.7))))[:, :, None]
            is_fol = ((_PINE_ROLES == 1) | (_PINE_ROLES == 2))[None, :, None]
            c_all = np.where(is_fol, pine_cols_tpl[None, :, :] * tint_var, pine_cols_tpl[None, :, :]).reshape(-1, 3)
            m_all = np.tile(_PINE_MATS[_PINE_ROLES], np_n)
            e_all = np.zeros(np_n * _PINE_NT, dtype=F32)
            add_mesh(v_all, t_all, c_all, m_all, e_all)

        # 2. Streamed fluttering N64 red & blue slalom gates
        em_f = 0.55 if look["night"] else 0.14
        mat_f = MAT_GLOW if look["night"] else MAT_METAL
        for s_g, x_in, y_in, x_out, y_out, is_red in st.gates:
            ds = s_g - s_o
            if ds < 0.0 or ds > 110.0:
                continue
            z_l = -ds
            xi, yi = x_in - cx_o, y_in - cy_o
            xo, yo = x_out - cx_o, y_out - cy_o
            if not in_frustum(0.5 * (xi + xo), z_l, 3.0):
                continue
            fcol = look["flag_r"] if is_red else look["flag_b"]
            qb.add_bar((xi, yi, z_l), (xi, yi + 2.35, z_l), 0.07, fcol, mat_f, em_f)
            qb.add_bar((xo, yo, z_l), (xo, yo + 2.35, z_l), 0.07, fcol, mat_f, em_f)
            flut = 0.22 * math.sin(self.t * 7.0 + s_g * 0.25)
            qb.add_quad4(
                (xi, yi + 1.35, z_l),
                (xo, yo + 1.35, z_l + flut),
                (xo, yo + 2.25, z_l + flut * 1.15),
                (xi, yi + 2.25, z_l),
                fcol, mat_f, em_f,
            )
            if look["night"]:
                glow_pts.append([xi, yi + 2.42, z_l])
                glow_r.append(0.34 + 0.12 * beat_pulse)
                glow_col.append(fcol * F32(1.18 + 0.4 * beat_pulse))

        # 3. Trail boundary snow poles
        for s_pl, x_w, y_w, side in st.poles:
            ds = s_pl - s_o
            if ds < 0.0 or ds > 88.0:
                continue
            xp, yp, z_l = x_w - cx_o, y_w - cy_o, -ds
            if not in_frustum(xp, z_l, 1.5):
                continue
            pcol = look["flag_r"] if side < 0.0 else look["flag_b"]
            qb.add_bar((xp, yp, z_l), (xp, yp + 1.25, z_l), 0.055, pcol, MAT_WOOD, 0.25 if look["night"] else 0.05)

        # 4. Rustic wooden alpine turn & overlook safety fences
        for s_f, x0, y0, x1, y1 in st.fences:
            ds = s_f - s_o
            if ds < -2.0 or ds > 85.0:
                continue
            pa = (x0 - cx_o, y0 - cy_o, -ds)
            if not in_frustum(pa[0], pa[2], 6.0):
                continue
            pb = (x1 - cx_o, y1 - cy_o, -ds - 5.0)
            qb.add_bar(pa, (pa[0], pa[1] + 1.18, pa[2]), 0.08, look["wood"], MAT_WOOD, 0.0)
            qb.add_bar((pa[0], pa[1] + 0.55, pa[2]), (pb[0], pb[1] + 0.55, pb[2]), 0.075, look["wood"], MAT_WOOD, 0.0)
            qb.add_bar((pa[0], pa[1] + 1.02, pa[2]), (pb[0], pb[1] + 1.02, pb[2]), 0.075, look["pine_snow"], MAT_SNOW, 0.0)

        # 5. Faceted alpine rock outcrops
        if st.rocks:
            cr_tpl = np.where(_ROCK_SNOW[:, None], look["pine_snow"], look["mtn_rock"]).astype(F32)
            mr_tpl = np.where(_ROCK_SNOW, U8(MAT_SNOW), U8(MAT_TERRAIN))
            er_tpl = np.zeros(len(_ROCK_T), F32)
            for s_r, x_w, y_w, sc_r, yaw_r in st.rocks:
                ds = s_r - s_o
                if ds < 0.0 or ds > 108.0:
                    continue
                xl, zl = x_w - cx_o, -ds
                if not in_frustum(xl, zl, 3.5):
                    continue
                rot_r = _rot_ypr(yaw_r, 0.0, 0.0)
                vr = (_ROCK_V * F32(sc_r)) @ rot_r.T + np.array([xl, y_w - cy_o, zl], F32)
                add_mesh(vr, _ROCK_T, cr_tpl, mr_tpl, er_tpl)

        # 6. Cozy glowing A-frame timber chalets + rising chimney smoke wisps!
        if st.chalets:
            pal_ch = np.stack((look["wood"], look["snow_lit"], look["chalet_win"]), axis=0)
            c_ch = pal_ch[_CHALET_ROLES]
            m_ch = _CHALET_MATS[_CHALET_ROLES]
            e_ch = np.where(_CHALET_ROLES == 2, F32(0.95 if look["night"] else 0.65), F32(0.0))
            smk_base = look["cloud_hi"] * F32(0.28) if not look["night"] else hex_rgb("#9ec6ec") * F32(0.26)
            for s_ch, x_w, y_w, ang_ch, sc_ch, ch_side in st.chalets:
                ds = s_ch - s_o
                if ds < 0.0 or ds > 125.0:
                    continue
                xl, yl, zl = x_w - cx_o, y_w - cy_o, -ds
                if not in_frustum(xl, zl, 6.0):
                    continue
                R_ch = _rot_ypr(ang_ch, 0.0, 0.0)
                v_ch = (_CHALET_V * F32(sc_ch)) @ R_ch.T + np.array([xl, yl, zl], F32)
                add_mesh(v_ch, _CHALET_T, c_ch, m_ch, e_ch)
                glow_pts.append([xl - ch_side * 1.3, yl + 1.8, zl + 1.4])
                glow_r.append(1.55 if look["night"] else 0.90)
                glow_col.append(look["chalet_win"] * F32(0.58 if look["night"] else 0.25))
                # Gentle luminous hearth chimney smoke wisps drifting softly skyward!
                for k_s in range(4):
                    u_s = ((k_s * 0.25) + self.t * 0.32 + s_ch * 0.03) % 1.0
                    smoke_pts.append([xl + 0.55 + u_s * 1.5, yl + 5.4 * sc_ch + u_s * 3.8, zl - u_s * 0.8])
                    smoke_r.append(0.30 + u_s * 0.58)
                    smoke_col.append(smk_base * F32((1.0 - u_s) * (1.0 - u_s)))

        # 7. Ski-lift pylons & overhead catenary cables
        for s_l, x_w, y_w, th_l in st.lifts:
            ds = s_l - s_o
            if ds < -4.0 or ds > 128.0:
                continue
            xl, yl, z_l = x_w - cx_o, y_w - cy_o, -ds
            qb.add_bar((xl, yl, z_l), (xl, yl + th_l, z_l), 0.16, steel_c, MAT_METAL, 0.0)
            qb.add_bar((xl - 2.3, yl + th_l, z_l), (xl + 2.3, yl + th_l, z_l), 0.14, steel_c, MAT_METAL, 0.0)
            lift_top_l.append([xl - 2.1, yl + th_l - 0.1, z_l])
            lift_top_r.append([xl + 2.1, yl + th_l - 0.1, z_l])

        cable_c = hex_rgb("#506888") if not look["night"] else hex_rgb("#263a58")
        for tops in (lift_top_l, lift_top_r):
            for p0, p1 in zip(tops[:-1], tops[1:]):
                if abs(p1[2] - p0[2]) > 75.0:
                    continue
                mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]) - 0.85, 0.5 * (p0[2] + p1[2])]
                cable_p0.extend((p0, mid))
                cable_p1.extend((mid, p1))
                cable_col.extend((cable_c, cable_c))
                # Swinging alpine ski-lift chair suspended along cable!
                sway_c = 0.25 * math.sin(self.t * 2.2 + mid[2] * 0.15)
                qb.add_bar(mid, (mid[0] + sway_c, mid[1] - 1.32, mid[2]), 0.13, look["flag_r"], MAT_METAL, 0.15)

        # 8. Midnight Slalom floodlight masts
        if look["night"]:
            for s_fl, x_w, y_w, fl_side, x_aim, y_aim, warm in st.floods:
                ds = s_fl - s_o
                if ds < 0.0 or ds > 106.0:
                    continue
                xf, yf, z_l = x_w - cx_o, y_w - cy_o, -ds
                if not in_frustum(xf, z_l, 4.0):
                    continue
                head = [xf - fl_side * 1.25, yf + 6.8, z_l]
                qb.add_bar((xf, yf, z_l), (xf, yf + 6.9, z_l), 0.11, steel_c, MAT_METAL, 0.0)
                qb.add_bar((xf, yf + 6.9, z_l), head, 0.09, steel_c, MAT_METAL, 0.0)
                l_col = hex_rgb("#ffe6b8") if warm else hex_rgb("#d6ecff")
                glow_pts.append(head)
                glow_r.append(0.84)
                glow_col.append(l_col * F32(1.18))
                if ds < 68.0:
                    flood_beams.append((head, [x_aim - cx_o, y_aim - cy_o + 0.2, z_l]))

        # 9. Active music-spawned kicker side chevron marker poles
        for _, s_lip, uk, _ in st.kickers:
            ds_k = s_lip - s_o
            if 0.0 < ds_k < 108.0:
                cx_k, *_ = st.spine_at(s_lip)
                for sgn in (-1.0, 1.0):
                    u_m = uk + sgn * (_KICKER_HALF_W + 0.25)
                    y_m, _, _, _ = st.snow_height_world(u_m, s_lip)
                    xm, ym, zm = cx_k + u_m - cx_o, y_m - cy_o, -ds_k
                    mc = NEON["cyan"] if sgn < 0 else NEON["pink"]
                    qb.add_bar((xm, ym, zm), (xm, ym + 1.85, zm), 0.11, mc, MAT_GLOW, 0.65 if look["night"] else 0.28)
                    glow_pts.append([xm, ym + 1.94, zm])
                    glow_r.append(0.38)
                    glow_col.append(mc * F32(0.88 if look["night"] else 0.44))

        if qb.n > 0:
            add_mesh(
                np.asarray(qb.verts, F32),
                np.asarray(qb.tris, I32),
                np.asarray(qb.cols, F32),
                np.asarray(qb.mats, U8),
                np.asarray(qb.ems, F32),
            )

        if tri_verts:
            rasterize_triangles(
                fb,
                cam,
                np.concatenate(tri_verts, axis=0),
                np.concatenate(tri_idx, axis=0),
                np.concatenate(tri_cols, axis=0),
                mat_ids=np.concatenate(tri_mats, axis=0),
                emissive=np.concatenate(tri_ems, axis=0),
                light_dir=look["light_dir"],
                light_col=look["light_col"],
                amb_sky=look["mtn_amb_sky"],
                amb_gnd=look["mtn_amb_gnd"],
                fog_col=look["fog"],
                fog_dist=118.0,
                cull_back=True,
                spec_strength=0.12,
            )

        if cable_p0:
            draw_line_3d(fb, cam, np.array(cable_p0, F32), np.array(cable_p1, F32), np.array(cable_col, F32), width_px=0.82, mat_id=MAT_METAL, alpha=0.72)

        for orig, targ in flood_beams:
            draw_volumetric_beam_3d(fb, cam, orig, targ, 0.32, 3.4, hex_rgb("#9ad2ff"), intensity=0.20, mat_id=MAT_GLOW)

        if smoke_pts:
            sp = np.asarray(smoke_pts, F32)
            sr = np.asarray(smoke_r, F32)
            sc = np.asarray(smoke_col, F32)
            sx, sy, dz, ok = cam.project(sp)
            if ok.any():
                vi = np.flatnonzero(ok)
                fb.get_stamper().soft_splat(
                    fb, sx[vi], sy[vi], dz[vi], cam.pixel_radius(sr[vi], dz[vi]), sc[vi], additive=True, mat_id=MAT_SKY
                )

        if glow_pts:
            gp = np.asarray(glow_pts, F32)
            gr = np.asarray(glow_r, F32)
            gc = np.asarray(glow_col, F32)
            sx, sy, dz, ok = cam.project(gp)
            if ok.any():
                vi = np.flatnonzero(ok)
                fb.get_stamper().soft_splat(
                    fb, sx[vi], sy[vi], dz[vi], cam.pixel_radius(gr[vi], dz[vi]), gc[vi], additive=True, mat_id=MAT_GLOW
                )

    # -- render Neon-chan & Gemma-chan + batched snowboards + trick ribbons + spray --
    def _render_riders_and_particles(self, fb: FrameBuffer3D, cam: Camera3D, fw, look: dict, telem):
        cx_o, cy_o = fw[0], fw[1]
        ld = look["light_dir"]
        energy = float(getattr(telem, "energy", 0.5)) if telem is not None else 0.5
        is_drop = bool(getattr(telem, "is_drop", False)) if telem is not None else False
        beat_ph = float(getattr(telem, "beat_phase", 0.0)) if telem is not None else 0.0

        r_lights = ()
        if look["night"]:
            r_lights = (
                (v3(0.0, 4.5, -2.0), hex_rgb("#d0e6ff") * F32(1.45), 14.0),
                (v3(-2.5, 0.9, -1.0), NEON["cyan"] * F32(0.85), 6.5),
                (v3(2.5, 0.9, -1.0), GEMMA["accent2"] * F32(0.85), 6.5),
            )

        # Batch BOTH twin-tip snowboards into ONE rasterize_triangles call!
        em_scale = F32(1.45 if look["night"] else 0.48)
        b_verts, b_tris, b_cols, b_ems = [], [], [], []
        b_voff = 0
        rider_frames = []
        for rider, board_mesh in ((self.neon, _NEON_BOARD), (self.gemma, _GEMMA_BOARD)):
            cx_r, *_ = self.stream.spine_at(rider.s)
            pos = v3(cx_r + rider.u - cx_o, rider.y - cy_o, -(rider.s - self.s))
            R_b = _rot_ypr(rider.board_yaw, rider.board_pitch, rider.carve_roll)
            bv, bt, bc, be = board_mesh
            b_verts.append(bv @ R_b.T + (pos + v3(0.0, 0.06, 0.0))[None, :])
            b_tris.append(bt + b_voff)
            b_cols.append(bc)
            b_ems.append(be * em_scale)
            b_voff += len(bv)
            rider_frames.append((rider, pos, R_b))

        rasterize_triangles(
            fb,
            cam,
            np.concatenate(b_verts, axis=0),
            np.concatenate(b_tris, axis=0),
            np.concatenate(b_cols, axis=0),
            mat_ids=MAT_CHAR,
            emissive=np.concatenate(b_ems, axis=0),
            light_dir=ld,
            light_col=look["light_col"],
            amb_sky=look["mtn_amb_sky"] * F32(1.18),
            amb_gnd=look["mtn_amb_gnd"] * F32(1.18),
            point_lights=r_lights,
            cull_back=False,
            spec_strength=0.44,
            spec_power=28.0,
        )

        # Mid-air glowing 3D trick ribbons tracing nose & tail spin arcs during 360/720/1080s!
        rib_p0, rib_p1, rib_c = [], [], []
        for rider, col_a, col_b in (
            (self.neon, NEON["cyan"], NEON["pink"]),
            (self.gemma, GEMMA["accent"], GEMMA["accent2"]),
        ):
            rb = rider.air_ribbon
            if len(rb) >= 2:
                pts_r = list(rb)
                nr = len(pts_r) - 1
                for k in range(nr):
                    s0, nx0, ny0, nz0, tx0, ty0, tz0 = pts_r[k]
                    s1, nx1, ny1, nz1, tx1, ty1, tz1 = pts_r[k + 1]
                    fade = F32(((k + 1) / float(nr)) * (0.95 if look["night"] else 0.72))
                    rib_p0.append([nx0 - cx_o, ny0 - cy_o, -(s0 - self.s) + nz0])
                    rib_p1.append([nx1 - cx_o, ny1 - cy_o, -(s1 - self.s) + nz1])
                    rib_c.append(col_a * fade)
                    rib_p0.append([tx0 - cx_o, ty0 - cy_o, -(s0 - self.s) + tz0])
                    rib_p1.append([tx1 - cx_o, ty1 - cy_o, -(s1 - self.s) + tz1])
                    rib_c.append(col_b * fade)
        if rib_p0:
            draw_line_3d(
                fb, cam, np.asarray(rib_p0, F32), np.asarray(rib_p1, F32), np.asarray(rib_c, F32),
                width_px=1.25, mat_id=MAT_GLOW, additive=True, alpha=0.85, glow=0.65,
            )

        # Use clean chase-cam LOD (lod=0 on <=160x48 terminals keeps 100% silhouette & anime face at 2x speed!)
        char_lod = 1 if fb.H >= 140 else 0
        pump = -0.055 * (0.5 + 0.5 * math.cos(beat_ph * math.tau))

        for rider, pos, R_b in rider_frames:
            # 3/4 alpine stance angle so both snowboard & expressive character profile read clearly!
            stance_yaw = rider.board_yaw + rider.stance_sign * (0.40 * math.pi) - rider.carve_roll * 0.24
            crouch = -0.15 * rider.land_crouch + (pump - 0.05 if not rider.airborne else -0.09)
            body_roll = rider.carve_roll * 0.85
            body_pitch = rider.board_pitch * 0.58 + (0.14 + 0.06 * abs(rider.carve_roll) if not rider.airborne else 0.16)

            if rider.airborne:
                expr = "hype" if rider.trick_spins >= 3 else ("wink" if rider.is_gemma else "happy")
                if rider.trick_kind in ("method", "indy"):
                    # Expressive board grab (down & forward toward edge) + high outstretched style arm!
                    grab_pose = (0.52, 0.24, 0.30)
                    style_pose = (2.22, 1.08, 0.26)
                    arm_l = grab_pose if rider.is_gemma else style_pose
                    arm_r = style_pose if rider.is_gemma else grab_pose
                else:
                    arm_l = (2.05, 1.18, 0.28)
                    arm_r = "wave" if rider.is_gemma else (1.92, 1.24, 0.26)
            else:
                # Expressive wide snowboarding counter-balance arms reacting smoothly to deep edge carves!
                cr = rider.carve_roll
                if rider.land_crouch > 0.35:
                    expr = "happy"
                    arm_l = (0.92, 1.28, 0.36)
                    arm_r = (1.65, 1.08, 0.28) if rider.is_gemma else (0.92, 1.28, 0.36)
                elif is_drop or energy > 0.72:
                    expr = "happy" if rider.is_gemma else "smug"
                    arm_l = (0.85 - cr * 0.58, 1.18 + abs(cr) * 0.16, 0.30)
                    arm_r = "wave" if rider.is_gemma else (0.72 + cr * 0.58, 1.22 + abs(cr) * 0.16, 0.28)
                else:
                    expr = "smug" if rider.is_gemma else "focused"
                    arm_l = (0.78 - cr * 0.62, 1.16 + abs(cr) * 0.18, 0.30)
                    arm_r = (0.68 + cr * 0.62, 1.20 + abs(cr) * 0.18, 0.28)

            feet_pos = pos + R_b @ v3(0.0, 0.06, 0.0)
            if rider.is_gemma:
                draw_gemma_3d(
                    fb, cam, feet_pos, yaw=stance_yaw, pitch=body_pitch, roll=body_roll,
                    scale=1.15, outfit="snow", expr=expr, arm_l=arm_l, arm_r=arm_r,
                    head_bob=crouch, hair_sway=rider.hair_sway, light_dir=ld,
                    point_lights=r_lights, goggles=True, t=self.t, lod=char_lod,
                )
            else:
                draw_neon_3d(
                    fb, cam, feet_pos, yaw=stance_yaw, pitch=body_pitch, roll=body_roll,
                    scale=1.15, outfit="snow", expr=expr, arm_l=arm_l, arm_r=arm_r,
                    head_bob=crouch, hair_sway=rider.hair_sway, light_dir=ld,
                    point_lights=r_lights, goggles=True, t=self.t, lod=char_lod,
                )

        # Authentic billowing alpine powder roostertails (crisp sunlit snow plumes, zero soap-bubble blobs!)
        stamper = fb.get_stamper()
        alive = self._sp_age < self._sp_life
        if alive.any():
            ai = np.flatnonzero(alive)
            frac = self._sp_age[ai] / np.maximum(self._sp_life[ai], F32(1e-4))
            pts = self._sp_pos[ai]
            sx, sy, dz, ok = cam.project(pts)
            if ok.any():
                vi = np.flatnonzero(ok)
                idx = ai[vi]
                f_v = frac[vi]
                rad_w = self._sp_rad[idx] * (F32(0.62) + F32(0.95) * f_v)
                rad_px = np.minimum(cam.pixel_radius(rad_w, dz[vi]), F32(4.2))
                alpha = np.minimum(np.maximum((F32(1.0) - f_v) * F32(0.84), F32(0.08)), F32(0.88))

                tint = self._sp_tint[idx]
                sp_lit = look["spray_col"] * F32(1.05 if not look["night"] else 1.25)
                base_sp = np.broadcast_to(sp_lit, (len(idx), 3)).copy()
                # Keep daytime & night powder plumes crisp sunlit snow-white (gentle 6% tail fade, never grey!)
                base_sp *= (F32(1.0) - f_v * F32(0.06))[:, None]
                c_cy = tint == F32(1.0)
                c_pk = tint == F32(2.0)
                if c_cy.any():
                    mix = F32(0.52 if look["night"] else 0.36)
                    base_sp[c_cy] = base_sp[c_cy] * (F32(1.0) - mix) + (NEON["cyan"] * F32(1.15)) * mix
                if c_pk.any():
                    mix = F32(0.52 if look["night"] else 0.34)
                    base_sp[c_pk] = base_sp[c_pk] * (F32(1.0) - mix) + (GEMMA["accent2"] * F32(1.18)) * mix

                stamper.stamp_discs(
                    fb, sx[vi], sy[vi], dz[vi], rad_px, base_sp, mat_id=MAT_SNOW, alpha=alpha, dome=0.10
                )
                # Fine ice-crystal sparkle strictly near board edge (tight crisp sunlit snow glint!)
                spark = f_v < F32(0.32)
                if spark.any():
                    si = np.flatnonzero(spark)
                    gl_k = F32(0.38 if look["night"] else 0.24)
                    stamper.soft_splat(
                        fb, sx[vi[si]], sy[vi[si]], dz[vi[si]], np.minimum(rad_px[si] * F32(0.82), F32(2.1)),
                        base_sp[si] * gl_k, additive=True, mat_id=MAT_GLOW,
                    )

        # Parallax falling 3D snowflakes
        n_fl = max(24, min(_NUM_FLAKES, int(_NUM_FLAKES * self._snowfall_dens)))
        fl_pts = (
            cam.pos[None, :]
            + self._fl_x[:n_fl, None] * cam.right[None, :]
            + self._fl_y[:n_fl, None] * cam.up[None, :]
            + self._fl_z[:n_fl, None] * cam.fwd[None, :]
        )
        sx, sy, dz, ok = cam.project(fl_pts)
        if ok.any():
            vi = np.flatnonzero(ok)
            rad_px = np.minimum(np.maximum(cam.pixel_radius(self._fl_sz[:n_fl][vi], dz[vi]), F32(0.42)), F32(1.55))
            fade = np.minimum(np.maximum(F32(1.0) - dz[vi] * F32(1.0 / 25.0), F32(0.15)), F32(0.88))
            fcols = look["flake_col"][None, :] * (fade * F32(0.72 if not look["night"] else 0.92))[:, None]
            stamper.soft_splat(
                fb, sx[vi], sy[vi], dz[vi], rad_px, fcols, additive=True, mat_id=MAT_SNOW, depth_test=True
            )

    # -- main render pipeline ----------------------------------------------
    def render(self, cv, mode="ascii", telem=None):
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)

        W = max(1, cv.w)
        H = max(2, cv.h * 2)
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.resize(H, W)
        fb = self._fb
        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        var_key = self.variants[self.variant % len(self.variants)]
        look = _LOOKS[var_key]
        fw = self.stream.extract_frame_window(self.s)
        cx_o, cy_o = fw[0], fw[1]

        # Trailing 3D chase camera anchored to exact streamed mountain surface
        s_cam = self.s - (5.6 - 0.55 * self.cam_air_lift)
        cx_c, *_ = self.stream.spine_at(s_cam)
        y_cam_g, _, _, _ = self.stream.snow_height_world(self.cam_u, s_cam)

        shake_y = self.cam_shake * 0.07 * math.sin(self.t * 48.0)
        cam_pos = v3(
            cx_c + self.cam_u - cx_o,
            y_cam_g - cy_o + 2.55 - 0.35 * self.cam_air_lift + shake_y,
            -(s_cam - self.s),
        )

        s_look = self.s + 13.5
        cx_l, *_ = self.stream.spine_at(s_look)
        mid_u = 0.5 * (self.neon.u + self.gemma.u)
        y_look_g, _, _, _ = self.stream.snow_height_world(mid_u * 0.45, s_look)
        max_air = max(self.neon.air_h, self.gemma.air_h)
        target = v3(
            cx_l + mid_u * 0.42 - cx_o,
            y_look_g - cy_o + 2.65 + max_air * 0.92,
            -(s_look - self.s),
        )

        energy = float(getattr(telem, "energy", 0.5))
        fov = 58.0 + 4.5 * energy + 4.0 * self.cam_air_lift
        if self._cam is None:
            self._cam = Camera3D(pos=cam_pos, target=target, fov_deg=fov, roll=self.cam_roll, W=W, H=H, near=0.2)
        else:
            self._cam.update(pos=cam_pos, target=target, fov_deg=fov, roll=self.cam_roll, W=W, H=H)
        cam = self._cam

        # 1. Hierarchical 2x2 terrain cast + exact analytic normals -> writes exact zc in fb.zbuf!
        self._render_terrain(fb, cam, fw, look, telem)
        # 2. Masked alpine sky, volumetric cumulus or dual aurora + stars (ONLY ~35% visible sky pixels!)
        sky_mask = fb.zbuf >= F32(1e5)
        self._render_sky(fb, cam, look, telem, sky_mask=sky_mask)
        # 3. Frustum-culled sculpted snow-capped alpine mountain panorama
        self._render_mountains(fb, cam, look, var_key)
        # 4. Vectorized frustum-culled roadside scenery + chimney smoke
        self._render_scenery(fb, cam, fw, look, telem)
        # 5. Neon-chan & Gemma-chan + batched snowboards + trick ribbons + billowing spray + snow
        self._render_riders_and_particles(fb, cam, fw, look, telem)

        # 6. Post-FX: crisp alpine bloom + soft filmic tonemap + subtle vignette
        rgb = add_bloom(fb.rgb, threshold=look["bloom_th"], strength=look["bloom_str"], radius=2)
        rgb = tonemap_soft(rgb, exposure=look["exposure"])
        rgb = apply_vignette(rgb, strength=look["vignette"])
        fb.rgb[:] = rgb

        # 7. Semantic StasisKit-grade ASCII / half-block blit with hysteresis
        self._held = blit_semantic(
            cv,
            fb,
            mode=mode,
            held=self._held,
            edge_strength=0.38,
            gamma=0.96,
            floor=0.05,
            bgfill=0.34,
        )

        # 8. Minimal N64 corner speed & trick callout overlay
        self.draw_overlay(cv, telem)

    def draw_overlay(self, cv, telem):
        if cv.w < 64 or cv.h < 16:
            return
        look = _LOOKS[self.variants[self.variant % len(self.variants)]]
        y_top = 2

        spd_txt = f" {int(round(self.speed_kmh)):3d} km/h "
        sx = cv.w - len(spd_txt) - 2
        if sx > 2:
            cv.shade(sx, y_top, len(spd_txt), 1, 0.24, tint=look["hud_acc"], tint_amt=0.05)
            cv.text(sx, y_top, spd_txt, fg=look["hud_fg"])

        any_air = self.neon.airborne or self.gemma.airborne
        if (any_air or self.trick_banner_t > 0.0) and self.trick_banner:
            if not any_air and self.trick_landed_flash > 0.0:
                tag = f" * {self.trick_banner} CLEAN! "
                fg = look["hud_gold"]
            else:
                tag = f" * {self.trick_banner} "
                fg = look["hud_gold"] if any_air else look["hud_acc"]
            tx = cv.w - len(tag) - 2
            if tx > 2 and y_top + 1 < cv.h - 3:
                cv.shade(tx, y_top + 1, len(tag), 1, 0.22, tint=fg, tint_amt=0.06)
                cv.text(tx, y_top + 1, tag, fg=fg)
