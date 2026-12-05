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
_MAX_SPRAY = 152              # Powder roostertail particle pool
_NUM_FLAKES = 112             # Parallax 3D snowflakes (active count drifts with weather!)

# Guaranteed full-range stratified depth schedule (zc in meters: 0.45m .. 195.0m)
# 38 quadratic slices catch every kicker & hill crest without stalling, at ~4x speed!
_N_RAY_STEPS = 38
_RAY_T = (
    0.45 + 194.55 * (np.linspace(0.0, 1.0, _N_RAY_STEPS, dtype=F32) ** 2.05)
).astype(F32)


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
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], F32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], F32)
    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], F32)
    return (Ry @ Rx @ Rz).astype(F32)


def _build_mountain_ring() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build two concentric faceted low-poly N64 snow-capped alpine mountain rings."""
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    snow_mask: list[float] = []

    def add_peak(az: float, rad: float, base_y: float, peak_h: float, half_ang: float, twist: float):
        a_l = az - half_ang
        a_r = az + half_ang
        r_in = rad * 0.84
        r_out = rad * 1.14
        snow_y = base_y + peak_h * 0.62

        v_idx = len(verts)
        ap_az = az + twist * half_ang * 0.35
        verts.append([math.sin(ap_az) * rad, base_y + peak_h, -math.cos(ap_az) * rad])
        mid_pts = [
            (a_l * 0.60 + az * 0.40, rad * 0.98, snow_y + peak_h * 0.05),
            (az - twist * 0.04, r_in * 0.95 + rad * 0.05, snow_y - peak_h * 0.04),
            (a_r * 0.60 + az * 0.40, rad * 0.98, snow_y + peak_h * 0.03),
            (az + twist * 0.04, r_out * 0.95 + rad * 0.05, snow_y),
        ]
        for pa, pr, py in mid_pts:
            verts.append([math.sin(pa) * pr, py, -math.cos(pa) * pr])
        base_pts = [
            (a_l, rad, base_y),
            (az, r_in, base_y - 14.0),
            (a_r, rad, base_y),
            (az, r_out, base_y - 14.0),
        ]
        for pa, pr, py in base_pts:
            verts.append([math.sin(pa) * pr, py, -math.cos(pa) * pr])

        for f0, f1, f2, sm in (
            (0, 1, 2, 1.0), (0, 2, 3, 1.0), (0, 3, 4, 1.0), (0, 4, 1, 1.0),
            (1, 5, 6, 0.0), (1, 6, 2, 0.0), (2, 6, 7, 0.0), (2, 7, 3, 0.0),
            (3, 7, 8, 0.0), (3, 8, 4, 0.0), (4, 8, 5, 0.0), (4, 5, 1, 0.0),
        ):
            tris.append([v_idx + f0, v_idx + f1, v_idx + f2])
            snow_mask.append(sm)

    n_far = 26
    for i in range(n_far):
        az = (i + 0.35 * (_hash_u(i, 11) - 0.5)) * (math.tau / n_far)
        rad = 320.0 + 38.0 * _hash_u(i, 12)
        h = 58.0 + 56.0 * (_hash_u(i, 13) ** 0.85)
        hw = (math.tau / n_far) * (0.82 + 0.32 * _hash_u(i, 14))
        tw = (_hash_u(i, 15) - 0.5) * 1.4
        add_peak(az, rad, -145.0, h + 106.0, hw, tw)

    n_mid = 22
    for i in range(n_mid):
        az = (i + 0.5 + 0.3 * (_hash_u(i, 21) - 0.5)) * (math.tau / n_mid)
        rad = 225.0 + 26.0 * _hash_u(i, 22)
        h = 26.0 + 30.0 * _hash_u(i, 23)
        hw = (math.tau / n_mid) * (0.76 + 0.30 * _hash_u(i, 24))
        tw = (_hash_u(i, 25) - 0.5) * 1.2
        add_peak(az, rad, -135.0, h + 92.0, hw, tw)

    v_arr = np.array(verts, F32)
    t_arr = np.array(tris, I32)
    sm_arr = np.array(snow_mask, F32)
    v0, v1, v2 = v_arr[t_arr[:, 0]], v_arr[t_arr[:, 1]], v_arr[t_arr[:, 2]]
    nrm = normalize3(np.cross(v1 - v0, v2 - v0))
    return v_arr, t_arr, sm_arr, nrm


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
        (-0.96, 0.11, 0.14, 0.11),
        (-0.74, 0.23, 0.05, 0.02),
        (-0.34, 0.21, 0.03, 0.00),
        (0.34, 0.21, 0.03, 0.00),
        (0.74, 0.23, 0.05, 0.02),
        (0.96, 0.11, 0.14, 0.11),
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


_MTN_VERTS, _MTN_TRIS, _MTN_SNOW, _MTN_NRMS = _build_mountain_ring()
_PINE_V, _PINE_T, _PINE_ROLES = _build_pine_template()
_PINE_MATS = np.array([MAT_WOOD, MAT_FOLIAGE, MAT_FOLIAGE, MAT_SNOW], U8)
_CHALET_V, _CHALET_T, _CHALET_ROLES, _CHALET_MATS = _build_chalet_template()
_ROCK_V, _ROCK_T, _ROCK_SNOW = _build_rock_template()

_GEMMA_BOARD = _build_snowboard_mesh(
    deck_main=GEMMA["accent"],
    deck_tip=GEMMA["accent2"],
    deck_stripe=GEMMA["white"],
    base_col=GEMMA["navy_dark"],
    emissive_mask=0.14,
)
_NEON_BOARD = _build_snowboard_mesh(
    deck_main=NEON["jacket"],
    deck_tip=NEON["cyan"],
    deck_stripe=NEON["pink"],
    base_col=NEON["cyan"],
    emissive_mask=0.34,
)


def _add_thin_quad(verts_out, tris_out, cols_out, mats_out, ems_out, v_off, p0, p1, half_w, col, mat, em, up_vec=(0.0, 1.0, 0.0)):
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    if abs(dy) > max(abs(dx), abs(dz)):
        wx, wy, wz = half_w, 0.0, 0.0
    else:
        wx, wy, wz = up_vec[0] * half_w, up_vec[1] * half_w, up_vec[2] * half_w
    vq = np.array(
        [
            [p0[0] - wx, p0[1] - wy, p0[2] - wz],
            [p0[0] + wx, p0[1] + wy, p0[2] + wz],
            [p1[0] + wx, p1[1] + wy, p1[2] + wz],
            [p1[0] - wx, p1[1] - wy, p1[2] - wz],
        ],
        F32,
    )
    tq = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], I32) + v_off
    verts_out.append(vq)
    tris_out.append(tq)
    cols_out.append(np.broadcast_to(col, (4, 3)).copy())
    mats_out.append(np.full(4, mat, U8))
    ems_out.append(np.full(4, em, F32))
    return v_off + 4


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
        """Extract compact 224-element contiguous float32 camera-relative LUT for this frame."""
        self.advance_to(s_origin + _WIN_FWD + 4.0)
        cx_o, cy_o, *_ = self.spine_at(s_origin)
        i_floor = int(math.floor(s_origin))
        frac_o = float(s_origin - i_floor)
        i_start = i_floor - _WIN_BACK
        slots = (np.arange(_WIN_LEN, dtype=I32) + i_start) & _BUF_MASK

        w_cx = (self.cx[slots] - cx_o).astype(F32)
        w_cy = (self.cy[slots] - cy_o).astype(F32)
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
        return (
            cx_o, cy_o, F32(_WIN_BACK + frac_o),
            w_cx, w_cy, w_curv, w_hw, w_bl, w_br, w_mog, w_shd,
            w_kh, w_ku, w_kdr, has_k, ph_m, ph_d,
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

        carve_amp = min(u_lim * 0.45, 2.0 + 0.75 * energy)
        u_carve = lane_center + carve_amp * math.sin(self.carve_phase + phase_off)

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
                r.carve_roll = 0.58 * tweak * spin_dir
                r.board_pitch = 0.32 * tweak
            elif r.trick_kind == "indy":
                r.carve_roll = -0.38 * tweak * spin_dir
                r.board_pitch = 0.20 * tweak
            else:
                r.carve_roll = 0.25 * math.sin(q * math.tau)
                r.board_pitch = 0.22 * tweak
            r.hair_sway = 0.52 * spin_dir * tweak
        else:
            r.board_yaw = -travel_yaw
            target_roll = float(np.clip(-r.du * 0.095, -0.66, 0.66))
            r.carve_roll += (target_roll - r.carve_roll) * min(1.0, dt * 8.5)
            r.board_pitch += (slope_pitch - r.board_pitch) * min(1.0, dt * 10.0)
            target_sway = float(np.clip(-r.du * 0.10 + 0.15 * math.sin(self.t * 4.5 + phase_off), -0.65, 0.65))
            r.hair_sway += (target_sway - r.hair_sway) * min(1.0, dt * 7.0)

        edge_mag = min(1.0, abs(r.carve_roll) / 0.38)
        r.push_trail(r.s, r.u, 0.0 if r.airborne else 1.0, max(0.35, edge_mag))

        if not r.airborne:
            spray_side = -math.copysign(1.0, r.du) if abs(r.du) > 0.35 else (-1.0 if r.is_gemma else 1.0)
            p_tail = (
                cx_r + r.u - cx_new + spray_side * 0.42,
                y_snow - cy_new + 0.06,
                -(r.s - self.s) + 0.72,
            )
            n_emit = 1 + int(edge_mag * 2.0) + (2 if (kick_trig or snare_trig) else 0) + (1 if kick > 0.55 else 0)
            vel_sp = (
                spray_side * (2.4 + 2.8 * edge_mag),
                0.85 + 1.25 * edge_mag + 0.9 * snare,
                2.2 + 1.2 * edge_mag,
            )
            tint = (1.0 if not r.is_gemma else 2.0) if (snare > 0.48 or is_drop) else 0.0
            self._emit_spray(p_tail, vel_sp, min(n_emit, 5), 0.65 + 0.65 * edge_mag, tint_code=tint, r_base=0.11 + 0.05 * edge_mag)

    # -- ultra-fast O(1) LUT vectorized heightfield evaluation -------------
    @staticmethod
    def _eval_snow_lut(px: np.ndarray, pz: np.ndarray, fw, return_extra: bool = False):
        """Evaluate exact snow height `H(px, pz)` in camera-anchor local space from 1D frame LUT."""
        (
            _, _, ds_off,
            w_cx, w_cy, w_curv, w_hw, w_bl, w_br, w_mog, w_shd,
            w_kh, w_ku, w_kdr, has_k, ph_m, ph_d,
        ) = fw
        ds = -pz
        f = np.clip(ds + ds_off, F32(0.0), F32(_WIN_LEN - 1.001))
        i0 = f.astype(I32)
        a = f - i0.astype(F32)
        i1 = i0 + I32(1)

        cx = w_cx[i0] + (w_cx[i1] - w_cx[i0]) * a
        cy = w_cy[i0] + (w_cy[i1] - w_cy[i0]) * a
        curv = w_curv[i0] + (w_curv[i1] - w_curv[i0]) * a
        hw = w_hw[i0] + (w_hw[i1] - w_hw[i0]) * a
        bl = w_bl[i0] + (w_bl[i1] - w_bl[i0]) * a
        br = w_br[i0] + (w_br[i1] - w_br[i0]) * a
        mog = w_mog[i0] + (w_mog[i1] - w_mog[i0]) * a

        u = px - cx
        au = np.abs(u)
        u_in = np.clip(u, -hw, hw)
        bowl = F32(0.013) * (u_in * u_in) - F32(0.32) * curv * u_in
        e = np.maximum(au - hw, F32(0.0))

        bt = np.where(u < F32(0.0), bl, br)
        bank = bt * (e / (e + F32(6.8))) + np.maximum(bt, F32(0.0)) * F32(0.012) * np.minimum(e, F32(30.0))
        mogul = mog * np.sin(u * F32(0.42) + ds * F32(0.09) + ph_m)
        drift = (
            F32(0.32) * np.sin(ds * F32(0.11) + ph_d + u * F32(0.24))
            * np.minimum(F32(1.0), e * F32(0.25))
            * np.where(bt > F32(0.0), F32(1.0), F32(0.3))
        )
        prof = np.where(au <= hw, bowl + mogul, bowl + bank + drift)

        if has_k:
            kh_l = w_kh[i0] + (w_kh[i1] - w_kh[i0]) * a
            on_k = kh_l > F32(1e-4)
            if on_k.any():
                ku = np.where(w_kh[i0] >= w_kh[i1], w_ku[i0], w_ku[i1])
                du_k = np.abs(u - ku)
                lat = np.clip((F32(_KICKER_HALF_W + 0.65) - du_k) * F32(1.0 / 1.40), F32(0.0), F32(1.0))
                lat = lat * lat * (F32(3.0) - F32(2.0) * lat)
                kh = kh_l * lat
                dr_k = w_kdr[i0] + (w_kdr[i1] - w_kdr[i0]) * a
            else:
                kh = np.zeros_like(ds)
                du_k = np.full_like(ds, F32(99.0))
                dr_k = np.full_like(ds, F32(-99.0))
        else:
            kh = np.zeros_like(ds)
            du_k = np.full_like(ds, F32(99.0))
            dr_k = np.full_like(ds, F32(-99.0))

        h = cy + prof + kh
        if return_extra:
            shd = w_shd[i0] + (w_shd[i1] - w_shd[i0]) * a
            return h, u, hw, ds, kh, dr_k, du_k, shd, bt
        return h

    # -- sky, sun/moon, puffy clouds & vivid northern lights ---------------
    def _render_sky(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, telem):
        rx, ry, rz = cam.ray_dirs()
        H, W = fb.H, fb.W
        el = np.clip(ry, F32(-0.15), F32(1.0))

        t_up = np.clip(el * F32(2.6), F32(0.0), F32(1.0))
        t_hi = np.clip((el - F32(0.16)) * F32(2.2), F32(0.0), F32(1.0))
        sky = look["sky_hor"] * (F32(1.0) - t_up)[..., None] + look["sky_mid"] * t_up[..., None]
        sky = sky * (F32(1.0) - t_hi)[..., None] + look["sky_zen"] * t_hi[..., None]

        sd = look["sun_dir"]
        cos_s = rx * sd[0] + ry * sd[1] + rz * sd[2]
        halo1 = np.exp(np.minimum(cos_s - F32(1.0), F32(0.0)) * F32(9.0))
        halo2 = np.exp(np.minimum(cos_s - F32(1.0), F32(0.0)) * F32(92.0))
        disc = np.clip((cos_s - F32(0.9960)) * F32(500.0), F32(0.0), F32(1.0))
        sky += look["sun_halo"] * (halo1 * F32(0.24 if look["night"] else 0.34))[..., None]
        sky += look["sun_col"] * (halo2 * F32(0.46) + disc * F32(1.12))[..., None]

        if not look["night"]:
            above = ry > F32(0.025)
            iy = F32(1.0) / np.maximum(ry, F32(0.045))
            cu = rx * iy * F32(0.58) + F32(self.t * 0.016)
            cv = rz * iy * F32(0.58) - F32(self.t * 0.011)
            c1 = (
                F32(0.55) * np.sin(cu * F32(1.4) + cv * F32(0.9))
                + F32(0.35) * np.cos(cu * F32(2.3) - cv * F32(1.8) + F32(0.8))
                + F32(0.25) * np.sin(cu * F32(4.0) + cv * F32(3.4))
            )
            c2 = np.cos(cu * F32(3.1) + cv * F32(2.6) + c1 * F32(0.8))
            dens = np.clip((c1 * F32(0.68) + c2 * F32(0.32) - F32(0.15)) * F32(1.65), F32(0.0), F32(1.0))
            dens *= np.clip((ry - F32(0.03)) * F32(7.0), F32(0.0), F32(1.0)) * np.clip((F32(0.68) - ry) * F32(2.6), F32(0.0), F32(1.0))
            dens *= above
            shade = np.clip(F32(0.48) + F32(0.52) * (c2 * F32(0.5) + F32(0.5)) + halo1 * F32(0.32), F32(0.0), F32(1.0))
            ccol = look["cloud_lo"] * (F32(1.0) - shade)[..., None] + look["cloud_hi"] * shade[..., None]
            sky = sky * (F32(1.0) - dens * F32(0.78))[..., None] + ccol * (dens * F32(0.78))[..., None]
        else:
            pad = float(getattr(telem, "pad_env", 0.45)) if telem is not None else 0.45
            lead = float(getattr(telem, "lead_env", 0.30)) if telem is not None else 0.30
            az = np.arctan2(rx, -rz)
            w1 = np.sin(az * F32(3.2) + F32(self.t * 0.45) + np.sin(az * F32(1.6) - F32(self.t * 0.25)) * F32(1.4))
            w2 = np.cos(az * F32(6.5) - F32(self.t * 0.62) + ry * F32(6.5))
            band_y = F32(0.09) + F32(0.055) * w1
            up_d = ry - band_y
            curt_g = np.where(up_d >= F32(0.0), np.exp(-up_d * F32(9.0)), np.exp(up_d * F32(28.0)))
            curt_g *= F32(0.45) + F32(0.55) * np.clip(w2, F32(0.0), F32(1.0))
            curt_v = np.exp(-np.square((ry - (band_y + F32(0.09))) * F32(10.0))) * np.clip(F32(0.45) + F32(0.55) * w1, F32(0.0), F32(1.0))
            vis_a = np.clip((ry + F32(0.02)) * F32(9.0), F32(0.0), F32(1.0))
            aur_gain = F32(0.62 + 0.38 * pad + 0.22 * lead) * vis_a
            sky += (curt_g * aur_gain)[..., None] * np.array([0.14, 0.98, 0.72], F32)
            sky += (curt_v * aur_gain * F32(0.72))[..., None] * np.array([0.62, 0.34, 1.00], F32)

        fb.rgb[:] = sky
        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        if look["night"]:
            s_pts = cam.pos[None, :] + self._star_dir * F32(500.0)
            sx, sy, _, ok = cam.project(s_pts)
            vis = ok & (sx >= F32(0.0)) & (sx < F32(W)) & (sy >= F32(0.0)) & (sy < F32(H))
            if vis.any():
                vi = np.flatnonzero(vis)
                ix = sx[vi].astype(I32)
                iy = sy[vi].astype(I32)
                tw = F32(0.66) + F32(0.34) * np.sin(self._star_ph[vi] + F32(self.t * 3.1))
                sc = self._star_col[vi] * (self._star_mag[vi] * tw)[:, None] * F32(1.18)
                fb.rgb[iy, ix] += sc
                fb.matbuf[iy, ix] = U8(MAT_STAR)

    # -- bulletproof 38-step stratified terrain cast + snow shader ---------
    def _render_terrain(self, fb: FrameBuffer3D, cam: Camera3D, fw, look: dict, telem):
        """Guaranteed full-range front-to-back stratified ray-heightfield cast.

        Every potentially-intersecting pixel marches across the full `0.45m .. 195m`
        zc depth schedule (zero raymarch stalling!), refines the FIRST hill crossing
        via 4 bisection steps, and writes exact camera-forward `zc` into `fb.zbuf`
        so foreground snow crests 100% cleanly occlude distant trees behind them!
        """
        ux, uy, uz = cam.unnorm_rays()
        dx_f = ux.ravel()
        dy_f = uy.ravel()
        dz_f = uz.ravel()

        cam_x, cam_y, cam_z = F32(cam.pos[0]), F32(cam.pos[1]), F32(cam.pos[2])

        # Exact mathematical upper elevation bound of terrain in this frame window:
        # skips pure sky pixels cleanly without ever missing a cliff or crest!
        w_cy, w_bl, w_br = fw[4], fw[7], fw[8]
        ds_ahead = np.maximum(np.arange(_WIN_LEN, dtype=F32) - fw[2] - (-cam_z), F32(0.8))
        y_top = w_cy + np.maximum(np.maximum(w_bl, w_br), F32(0.0)) * F32(1.15) + F32(3.6)
        dy_ceil = float(np.max((y_top - cam_y) / ds_ahead)) + 0.04
        cand = np.flatnonzero(dy_f < F32(min(0.45, max(0.06, dy_ceil))))
        if len(cand) == 0:
            return

        act = cand
        dx_a = dx_f[act]
        dy_a = dy_f[act]
        dz_a = dz_f[act]

        hit_idx_parts: list[np.ndarray] = []
        hit_lo_parts: list[np.ndarray] = []
        hit_hi_parts: list[np.ndarray] = []
        t_prev = F32(0.20)

        for k in range(_N_RAY_STEPS):
            if len(act) == 0:
                break
            tk = _RAY_T[k]
            px = cam_x + tk * dx_a
            py = cam_y + tk * dy_a
            pz = cam_z + tk * dz_a
            h = self._eval_snow_lut(px, pz, fw, return_extra=False)
            hit = py <= h
            if hit.any():
                nh = int(hit.sum())
                hit_idx_parts.append(act[hit])
                hit_lo_parts.append(np.full(nh, t_prev, F32))
                hit_hi_parts.append(np.full(nh, tk, F32))
                keep = ~hit
                if not keep.any():
                    break
                act = act[keep]
                dx_a = dx_a[keep]
                dy_a = dy_a[keep]
                dz_a = dz_a[keep]
            t_prev = tk

        if not hit_idx_parts:
            return

        hidx = np.concatenate(hit_idx_parts)
        lo = np.concatenate(hit_lo_parts)
        hi = np.concatenate(hit_hi_parts)
        dx_h, dy_h, dz_h = dx_f[hidx], dy_f[hidx], dz_f[hidx]

        # 4 vectorized bisection steps -> exact sub-centimeter snow crest & surface depth!
        for _ in range(4):
            mid = (lo + hi) * F32(0.5)
            hm = self._eval_snow_lut(cam_x + mid * dx_h, cam_z + mid * dz_h, fw, return_extra=False)
            below = (cam_y + mid * dy_h) <= hm
            hi = np.where(below, mid, hi)
            lo = np.where(below, lo, mid)

        th = (lo + hi) * F32(0.5)
        px = cam_x + th * dx_h
        pz = cam_z + th * dz_h
        h0, u_h, hw_h, ds_h, kh_h, dr_k, du_k, shd_h, bt_h = self._eval_snow_lut(px, pz, fw, return_extra=True)

        # Crisp finite-difference 3D surface normals
        eps = F32(0.30)
        hx = self._eval_snow_lut(px + eps, pz, fw, return_extra=False)
        hz = self._eval_snow_lut(px, pz + eps, fw, return_extra=False)
        nx = (h0 - hx) * F32(1.0 / 0.30)
        nz = (h0 - hz) * F32(1.0 / 0.30)
        ny = np.ones_like(nx)
        inv_nl = F32(1.0) / np.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx * inv_nl, ny * inv_nl, nz * inv_nl

        ld = look["light_dir"]
        ndl = np.clip(nx * ld[0] + ny * ld[1] + nz * ld[2], F32(0.0), F32(1.0))
        sun_k = np.power(ndl, F32(1.25)) * (F32(1.0) - shd_h)

        edge_blend = np.clip((np.abs(u_h) - (hw_h - F32(1.0))) * F32(0.52), F32(0.0), F32(1.0))

        # Groomed corduroy snow ribs along piste + clean piste boundary edge stripe
        cord_fade = np.exp(-th * F32(0.042)) * (F32(1.0) - edge_blend)
        cord = np.sin(u_h * F32(6.2)) * F32(0.048) * cord_fade
        lane_line = (
            np.exp(-np.square((np.abs(u_h) - (hw_h - F32(0.35))) * F32(2.8))) * F32(0.28) * np.exp(-th * F32(0.025))
        )

        lit_base = look["snow_lit"] * (F32(1.0) - edge_blend)[:, None] + look["bank_lit"] * edge_blend[:, None]
        sh_base = look["snow_sh"] * (F32(1.0) - edge_blend)[:, None] + look["bank_sh"] * edge_blend[:, None]
        col = sh_base * (F32(1.0) - sun_k)[:, None] + lit_base * sun_k[:, None]
        col = col * (F32(1.0) + cord)[:, None]
        col = col * (F32(1.0) - lane_line)[:, None] + look["carve_col"] * lane_line[:, None]

        # Exposed alpine granite cliff face on steep rocky cliff walls (`cliff_overlook`!)
        steep_cliff = (bt_h > F32(7.0)) & (edge_blend > F32(0.35)) & (ny < F32(0.84))
        if steep_cliff.any():
            rk = np.clip((F32(0.84) - ny[steep_cliff]) * F32(3.6), F32(0.0), F32(0.82))
            rock_lit = look["cliff_rock"] * (F32(0.55) + F32(0.65) * sun_k[steep_cliff])[:, None]
            col[steep_cliff] = col[steep_cliff] * (F32(1.0) - rk)[:, None] + rock_lit * rk[:, None]

        # Crisp sunlit snow specular sheen
        inv_vd = F32(1.0) / np.sqrt(dx_h * dx_h + dy_h * dy_h + dz_h * dz_h)
        hx_v, hy_v, hz_v = -dx_h * inv_vd + ld[0], -dy_h * inv_vd + ld[1], -dz_h * inv_vd + ld[2]
        inv_hl = F32(1.0) / np.maximum(np.sqrt(hx_v * hx_v + hy_v * hy_v + hz_v * hz_v), F32(1e-5))
        ndh = np.clip((nx * hx_v + ny * hy_v + nz * hz_v) * inv_hl, F32(0.0), F32(1.0))
        spec = np.power(ndh, F32(28.0)) * F32(0.22 if not look["night"] else 0.14) * (F32(1.0) - edge_blend * F32(0.5))
        col += look["light_col"] * spec[:, None]

        # World-anchored sunlit powder sparkle glints
        hat = float(getattr(telem, "hat_env", 0.25)) if telem is not None else 0.25
        cell_u = np.floor(u_h * F32(3.0)).astype(I32)
        cell_s = np.floor((ds_h + F32(self.s % 256.0)) * F32(1.7)).astype(I32)
        h_sp = ((cell_u * I32(374761393)) ^ (cell_s * I32(668265263))) & I32(0x7FFFFFFF)
        h_sp = ((h_sp ^ (h_sp >> I32(13))) * I32(1274126177)) & I32(0xFF)
        spark_mask = (h_sp > I32(246)) & (th < F32(42.0)) & (sun_k > F32(0.25))
        if spark_mask.any():
            sp_tw = F32(0.55) + F32(0.45) * np.sin(F32(self.t * 8.0) + h_sp[spark_mask].astype(F32))
            sp_gain = F32(0.24 + 0.26 * hat) * np.exp(-th[spark_mask] * F32(0.042)) * sp_tw
            col[spark_mask] += look["light_col"] * sp_gain[:, None]

        # Kicker ramp launch stripes & chevron lip markings (when an active musical kicker is in view!)
        on_kicker = kh_h > F32(0.12)
        if on_kicker.any():
            ki = np.flatnonzero(on_kicker)
            dr_sub = dr_k[ki]
            du_sub = du_k[ki]
            lip_band = np.exp(-np.square((dr_sub - F32(0.15)) * F32(1.6)))
            side_rail = np.exp(-np.square((du_sub - F32(_KICKER_HALF_W - 0.35)) * F32(2.4)))
            chev = np.clip(np.sin((dr_sub + du_sub * F32(0.75)) * F32(2.3)) - F32(0.55), F32(0.0), F32(1.0)) * F32(1.5) * (dr_sub < F32(0.4))
            lip_c = look["flag_b"] if not look["night"] else NEON["cyan"]
            col[ki] = col[ki] * (F32(1.0) - lip_band * F32(0.62))[:, None] + lip_c * (lip_band * F32(0.75))[:, None]
            col[ki] = col[ki] * (F32(1.0) - side_rail * F32(0.65))[:, None] + look["flag_r"] * (side_rail * F32(0.76))[:, None]
            col[ki] += lip_c * (chev * F32(0.26))[:, None]

        # Dual carved snowboard trails curving smoothly behind Neon-chan & Gemma-chan
        for rider, accent_c in ((self.neon, NEON["cyan"]), (self.gemma, GEMMA["accent2"])):
            tr = rider.ordered_trail(self.s)
            if tr is None:
                continue
            tr_ds, tr_u, tr_g, tr_e = tr
            s_min, s_max = float(tr_ds[0]), float(tr_ds[-1])
            in_tr = (ds_h >= F32(s_min)) & (ds_h <= F32(s_max)) & (th < F32(50.0))
            if not in_tr.any():
                continue
            ti = np.flatnonzero(in_tr)
            ds_t = ds_h[ti]
            u_tr = np.interp(ds_t, tr_ds, tr_u).astype(F32)
            g_tr = np.interp(ds_t, tr_ds, tr_g).astype(F32)
            e_tr = np.interp(ds_t, tr_ds, tr_e).astype(F32)
            dist_u = np.abs(u_h[ti] - u_tr)
            age_fade = np.clip((ds_t - F32(s_min)) / F32(max(s_max - s_min, 1.0)), F32(0.0), F32(1.0))
            groove = np.exp(-np.square(dist_u * F32(2.8))) * g_tr * (F32(0.65) + F32(0.35) * e_tr) * (F32(0.35) + F32(0.65) * age_fade)
            berm = np.exp(-np.square((dist_u - F32(0.45)) * F32(3.6))) * g_tr * e_tr * age_fade * F32(0.36)
            col[ti] = col[ti] * (F32(1.0) - groove * F32(0.80))[:, None] + look["carve_col"] * (groove * F32(0.80))[:, None]
            if look["night"]:
                col[ti] += accent_c * (groove * F32(0.32))[:, None]
            col[ti] += look["snow_lit"] * berm[:, None]

        # Midnight Slalom floodlight snow pools + soft neon board bounce
        if look["night"]:
            fl_period = F32(28.0)
            fl_off = F32((self.s - 6.0) % 28.0)
            s_mod = (ds_h + fl_off) % fl_period
            fl_d = np.minimum(s_mod, fl_period - s_mod)
            pool = np.exp(-np.square(fl_d * F32(0.115)) - np.square(u_h * F32(0.11)))
            col += np.array([0.30, 0.42, 0.62], F32) * (pool * F32(0.68))[:, None]
            for rider, gc in ((self.neon, NEON["cyan"]), (self.gemma, GEMMA["accent2"])):
                rds = F32(rider.s - self.s)
                d2 = np.square(ds_h - rds) + np.square(u_h - F32(rider.u))
                gl = np.exp(-d2 * F32(0.24)) * F32(0.26 / (1.0 + 0.25 * rider.air_h))
                col += gc * gl[:, None]

        # Crisp dark-blue grounded drop shadows directly on snow beneath Neon-chan & Gemma-chan!
        sh_dx = F32(-ld[0] * 0.42)
        sh_dz = F32(-ld[2] * 0.42)
        cx_o = fw[0]
        for rider in (self.neon, self.gemma):
            cx_r, *_ = self.stream.spine_at(rider.s)
            rx_l = F32(cx_r + rider.u - cx_o) + sh_dx * F32(rider.air_h)
            rz_l = F32(-(rider.s - self.s)) + sh_dz * F32(rider.air_h)
            ddx = px - rx_l
            ddz = pz - rz_l
            rad_x = F32(0.75 + 0.14 * rider.air_h)
            rad_z = F32(1.18 + 0.16 * rider.air_h)
            el2 = (ddx / rad_x) ** 2 + (ddz / rad_z) ** 2
            near_sh = el2 < F32(2.8)
            if near_sh.any():
                si = np.flatnonzero(near_sh)
                soft_sh = np.exp(-el2[si] * F32(1.30)) * F32(0.78 / (1.0 + 0.12 * rider.air_h))
                col[si] = col[si] * (F32(1.0) - soft_sh)[:, None] + look["shadow_col"] * soft_sh[:, None]

        # Smooth atmospheric alpine distance haze into horizon peaks
        fog_t = F32(1.0) - np.exp(-np.power(th * F32(1.0 / 122.0), F32(1.6)))
        far_fade = np.clip((th - F32(138.0)) * F32(1.0 / 56.0), F32(0.0), F32(1.0))
        fog_t = np.maximum(fog_t, far_fade * F32(0.90))
        col = col * (F32(1.0) - fog_t)[:, None] + look["fog"] * fog_t[:, None]

        # Write exact color, camera-forward zc depth, and semantic MAT_SNOW
        fb.rgb.reshape(-1, 3)[hidx] = col
        fb.zbuf.reshape(-1)[hidx] = th
        fb.matbuf.reshape(-1)[hidx] = U8(MAT_SNOW)

    # -- distant faceted low-poly N64 mountain panorama --------------------
    def _render_mountains(self, fb: FrameBuffer3D, cam: Camera3D, look: dict):
        verts = _MTN_VERTS.copy()
        verts[:, 0] += cam.pos[0]
        verts[:, 1] += cam.pos[1] - F32(8.0)
        verts[:, 2] += cam.pos[2]

        cols = (
            look["mtn_rock"][None, :] * (F32(1.0) - _MTN_SNOW)[:, None]
            + look["mtn_snow"][None, :] * _MTN_SNOW[:, None]
        )
        mats = np.where(_MTN_SNOW > F32(0.5), U8(MAT_SNOW), U8(MAT_TERRAIN))

        rasterize_triangles(
            fb,
            cam,
            verts,
            _MTN_TRIS,
            cols,
            normals=_MTN_NRMS,
            mat_ids=mats,
            light_dir=look["light_dir"],
            light_col=look["light_col"],
            amb_sky=look["mtn_amb_sky"],
            amb_gnd=look["mtn_amb_gnd"],
            fog_col=look["fog"],
            fog_dist=320.0,
            cull_back=True,
            spec_strength=0.06,
        )

    # -- streamed roadside 3D scenery (100% Z-occluded by snow hills!) -----
    def _render_scenery(self, fb: FrameBuffer3D, cam: Camera3D, fw, look: dict, telem):
        s_o = self.s
        cx_o, cy_o = fw[0], fw[1]
        st = self.stream

        tri_verts: list[np.ndarray] = []
        tri_idx: list[np.ndarray] = []
        tri_cols: list[np.ndarray] = []
        tri_mats: list[np.ndarray] = []
        tri_ems: list[np.ndarray] = []
        v_off = 0

        cable_p0: list[list[float]] = []
        cable_p1: list[list[float]] = []
        cable_col: list[np.ndarray] = []

        glow_pts: list[list[float]] = []
        glow_r: list[float] = []
        glow_col: list[np.ndarray] = []
        flood_beams: list[tuple[list[float], list[float]]] = []

        lift_top_l: list[list[float]] = []
        lift_top_r: list[list[float]] = []

        pine_pal = np.stack((look["wood"], look["pine_dark"], look["pine_mid"], look["pine_snow"]), axis=0)
        pine_cols_tpl = pine_pal[_PINE_ROLES]
        pine_mats_tpl = _PINE_MATS[_PINE_ROLES]
        pine_em_tpl = np.zeros(len(_PINE_T), F32)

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

        # 1. Streamed faceted snow-capped evergreen pine trees (capped at ds <= 132m, strictly inside 195m terrain!)
        for s_p, x_w, y_w, h_p, w_sc, yaw_p in st.pines:
            ds = s_p - s_o
            if ds < -2.0 or ds > 132.0:
                continue
            cy_p, sy_p = math.cos(yaw_p), math.sin(yaw_p)
            sw = F32(h_p * w_sc)
            sh = F32(h_p)
            vx = (_PINE_V[:, 0] * cy_p + _PINE_V[:, 2] * sy_p) * sw + F32(x_w - cx_o)
            vy = _PINE_V[:, 1] * sh + F32(y_w - cy_o)
            vz = (-_PINE_V[:, 0] * sy_p + _PINE_V[:, 2] * cy_p) * sw + F32(-ds)
            add_mesh(np.stack((vx, vy, vz), axis=1), _PINE_T, pine_cols_tpl, pine_mats_tpl, pine_em_tpl)

        # 2. Streamed fluttering N64 red & blue slalom gates
        em_f = 0.55 if look["night"] else 0.14
        mat_f = MAT_GLOW if look["night"] else MAT_METAL
        for s_g, x_in, y_in, x_out, y_out, is_red in st.gates:
            ds = s_g - s_o
            if ds < 0.0 or ds > 112.0:
                continue
            z_l = -ds
            xi, yi = x_in - cx_o, y_in - cy_o
            xo, yo = x_out - cx_o, y_out - cy_o
            fcol = look["flag_r"] if is_red else look["flag_b"]
            v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                   (xi, yi, z_l), (xi, yi + 2.35, z_l), 0.07, fcol, mat_f, em_f)
            v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                   (xo, yo, z_l), (xo, yo + 2.35, z_l), 0.07, fcol, mat_f, em_f)
            flut = 0.18 * math.sin(self.t * 6.5 + s_g * 0.25)
            v_fl = np.array(
                [
                    [xi, yi + 1.35, z_l],
                    [xo, yo + 1.35, z_l + flut],
                    [xo, yo + 2.25, z_l + flut * 1.15],
                    [xi, yi + 2.25, z_l],
                ],
                F32,
            )
            t_fl = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], I32)
            add_mesh(v_fl, t_fl, np.broadcast_to(fcol, (4, 3)).copy(), np.full(4, mat_f, U8), np.full(4, em_f, F32))
            if look["night"]:
                glow_pts.append([xi, yi + 2.42, z_l])
                glow_r.append(0.32 + 0.10 * beat_pulse)
                glow_col.append(fcol * F32(1.15 + 0.4 * beat_pulse))

        # 3. Trail boundary snow poles
        for s_pl, x_w, y_w, side in st.poles:
            ds = s_pl - s_o
            if ds < 0.0 or ds > 92.0:
                continue
            xp, yp, z_l = x_w - cx_o, y_w - cy_o, -ds
            pcol = look["flag_r"] if side < 0.0 else look["flag_b"]
            v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                   (xp, yp, z_l), (xp, yp + 1.25, z_l), 0.055, pcol, MAT_WOOD, 0.25 if look["night"] else 0.05)

        # 4. Rustic wooden alpine turn & overlook safety fences
        for s_f, x0, y0, x1, y1 in st.fences:
            ds = s_f - s_o
            if ds < -2.0 or ds > 88.0:
                continue
            pa = (x0 - cx_o, y0 - cy_o, -ds)
            pb = (x1 - cx_o, y1 - cy_o, -ds - 5.0)
            v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                   pa, (pa[0], pa[1] + 1.18, pa[2]), 0.08, look["wood"], MAT_WOOD, 0.0)
            v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                   (pa[0], pa[1] + 0.55, pa[2]), (pb[0], pb[1] + 0.55, pb[2]), 0.075, look["wood"], MAT_WOOD, 0.0)
            v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                   (pa[0], pa[1] + 1.02, pa[2]), (pb[0], pb[1] + 1.02, pb[2]), 0.075, look["pine_snow"], MAT_SNOW, 0.0)

        # 5. Faceted alpine rock outcrops
        for s_r, x_w, y_w, sc_r, yaw_r in st.rocks:
            ds = s_r - s_o
            if ds < 0.0 or ds > 112.0:
                continue
            rot_r = _rot_ypr(yaw_r, 0.0, 0.0)
            vr = (_ROCK_V * F32(sc_r)) @ rot_r.T + np.array([x_w - cx_o, y_w - cy_o, -ds], F32)
            cr = np.where(_ROCK_SNOW[:, None], look["pine_snow"], look["mtn_rock"]).astype(F32)
            mr = np.where(_ROCK_SNOW, U8(MAT_SNOW), U8(MAT_TERRAIN))
            add_mesh(vr, _ROCK_T, cr, mr, np.zeros(len(_ROCK_T), F32))

        # 6. Cozy glowing A-frame timber chalets
        pal_ch = np.stack((look["wood"], look["snow_lit"], look["chalet_win"]), axis=0)
        c_ch = pal_ch[_CHALET_ROLES]
        m_ch = _CHALET_MATS[_CHALET_ROLES]
        e_ch = np.where(_CHALET_ROLES == 2, F32(0.95 if look["night"] else 0.62), F32(0.0))
        for s_ch, x_w, y_w, ang_ch, sc_ch, ch_side in st.chalets:
            ds = s_ch - s_o
            if ds < 0.0 or ds > 125.0:
                continue
            R_ch = _rot_ypr(ang_ch, 0.0, 0.0)
            v_ch = (_CHALET_V * F32(sc_ch)) @ R_ch.T + np.array([x_w - cx_o, y_w - cy_o, -ds], F32)
            add_mesh(v_ch, _CHALET_T, c_ch, m_ch, e_ch)
            glow_pts.append([x_w - cx_o - ch_side * 1.3, y_w - cy_o + 1.8, -ds + 1.4])
            glow_r.append(1.45 if look["night"] else 0.85)
            glow_col.append(look["chalet_win"] * F32(0.55 if look["night"] else 0.24))

        # 7. Ski-lift pylons & overhead catenary cables
        for s_l, x_w, y_w, th_l in st.lifts:
            ds = s_l - s_o
            if ds < -4.0 or ds > 128.0:
                continue
            xl, yl, z_l = x_w - cx_o, y_w - cy_o, -ds
            v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                   (xl, yl, z_l), (xl, yl + th_l, z_l), 0.16, steel_c, MAT_METAL, 0.0)
            v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                   (xl - 2.3, yl + th_l, z_l), (xl + 2.3, yl + th_l, z_l), 0.14, steel_c, MAT_METAL, 0.0)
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
                v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                       mid, (mid[0], mid[1] - 1.30, mid[2]), 0.12, look["flag_r"], MAT_METAL, 0.15)

        # 8. Midnight Slalom floodlight masts
        if look["night"]:
            for s_fl, x_w, y_w, fl_side, x_aim, y_aim, warm in st.floods:
                ds = s_fl - s_o
                if ds < 0.0 or ds > 106.0:
                    continue
                xf, yf, z_l = x_w - cx_o, y_w - cy_o, -ds
                head = [xf - fl_side * 1.25, yf + 6.8, z_l]
                v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                       (xf, yf, z_l), (xf, yf + 6.9, z_l), 0.11, steel_c, MAT_METAL, 0.0)
                v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                       (xf, yf + 6.9, z_l), head, 0.09, steel_c, MAT_METAL, 0.0)
                l_col = hex_rgb("#ffe6b8") if warm else hex_rgb("#d6ecff")
                glow_pts.append(head)
                glow_r.append(0.82)
                glow_col.append(l_col * F32(1.15))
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
                    v_off = _add_thin_quad(tri_verts, tri_idx, tri_cols, tri_mats, tri_ems, v_off,
                                           (xm, ym, zm), (xm, ym + 1.80, zm), 0.10, mc, MAT_GLOW, 0.65 if look["night"] else 0.25)
                    glow_pts.append([xm, ym + 1.88, zm])
                    glow_r.append(0.36)
                    glow_col.append(mc * F32(0.85 if look["night"] else 0.40))

        # Execute batched Z-buffered scenery draws (strictly tested against exact terrain zc!)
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
            draw_volumetric_beam_3d(fb, cam, orig, targ, 0.32, 3.4, hex_rgb("#9ad2ff"), intensity=0.18, mat_id=MAT_GLOW)

        if glow_pts:
            gp = np.array(glow_pts, F32)
            gr = np.array(glow_r, F32)
            gc = np.array(glow_col, F32)
            sx, sy, dz, ok = cam.project(gp)
            if ok.any():
                vi = np.flatnonzero(ok)
                fb.get_stamper().soft_splat(
                    fb, sx[vi], sy[vi], dz[vi], cam.pixel_radius(gr[vi], dz[vi]), gc[vi], additive=True, mat_id=MAT_GLOW
                )

    # -- render Neon-chan & Gemma-chan + custom 3D snowboards + spray ------
    def _render_riders_and_particles(self, fb: FrameBuffer3D, cam: Camera3D, fw, look: dict, telem):
        cx_o, cy_o = fw[0], fw[1]
        ld = look["light_dir"]
        energy = float(getattr(telem, "energy", 0.5)) if telem is not None else 0.5
        is_drop = bool(getattr(telem, "is_drop", False)) if telem is not None else False

        r_lights = ()
        if look["night"]:
            r_lights = (
                (v3(0.0, 4.5, -2.0), hex_rgb("#d0e6ff") * F32(1.45), 14.0),
                (v3(-2.5, 0.9, -1.0), NEON["cyan"] * F32(0.85), 6.5),
                (v3(2.5, 0.9, -1.0), GEMMA["accent2"] * F32(0.85), 6.5),
            )

        for rider, board_mesh in ((self.neon, _NEON_BOARD), (self.gemma, _GEMMA_BOARD)):
            cx_r, *_ = self.stream.spine_at(rider.s)
            pos = v3(cx_r + rider.u - cx_o, rider.y - cy_o, -(rider.s - self.s))

            bv, bt, bc, be = board_mesh
            R_b = _rot_ypr(rider.board_yaw, rider.board_pitch, rider.carve_roll)
            v_world = bv @ R_b.T + (pos + v3(0.0, 0.06, 0.0))[None, :]
            em_scale = F32(1.40 if look["night"] else 0.45)
            rasterize_triangles(
                fb,
                cam,
                v_world,
                bt,
                bc,
                mat_ids=MAT_CHAR,
                emissive=be * em_scale,
                light_dir=ld,
                light_col=look["light_col"],
                amb_sky=look["mtn_amb_sky"] * F32(1.15),
                amb_gnd=look["mtn_amb_gnd"] * F32(1.15),
                point_lights=r_lights,
                cull_back=False,
                spec_strength=0.40,
                spec_power=28.0,
            )

            stance_yaw = rider.board_yaw + rider.stance_sign * (0.52 * math.pi)
            crouch = -0.14 * rider.land_crouch - (0.04 if not rider.airborne else 0.0)
            body_roll = rider.carve_roll * 0.72
            body_pitch = rider.board_pitch * 0.55 + (0.10 if not rider.airborne else 0.0)

            if rider.airborne:
                expr = "hype" if rider.trick_spins >= 3 else ("wink" if rider.is_gemma else "happy")
                if rider.trick_kind in ("method", "indy"):
                    arm_l = (-0.55, 0.35, 0.70) if rider.is_gemma else "up"
                    arm_r = "up" if rider.is_gemma else (-0.55, 0.35, 0.70)
                else:
                    arm_l = "up"
                    arm_r = "wave"
            else:
                if is_drop or energy > 0.75:
                    expr = "happy" if rider.is_gemma else "smug"
                    arm_l = "balance"
                    arm_r = "wave" if rider.is_gemma else "balance"
                else:
                    expr = "smug" if rider.is_gemma else "focused"
                    arm_l = "balance"
                    arm_r = "balance"

            feet_pos = pos + R_b @ v3(0.0, 0.06, 0.0)
            if rider.is_gemma:
                draw_gemma_3d(
                    fb, cam, feet_pos, yaw=stance_yaw, pitch=body_pitch, roll=body_roll,
                    scale=1.14, outfit="snow", expr=expr, arm_l=arm_l, arm_r=arm_r,
                    head_bob=crouch, hair_sway=rider.hair_sway, light_dir=ld,
                    point_lights=r_lights, goggles=True, t=self.t,
                )
            else:
                draw_neon_3d(
                    fb, cam, feet_pos, yaw=stance_yaw, pitch=body_pitch, roll=body_roll,
                    scale=1.14, outfit="snow", expr=expr, arm_l=arm_l, arm_r=arm_r,
                    head_bob=crouch, hair_sway=rider.hair_sway, light_dir=ld,
                    point_lights=r_lights, goggles=True, t=self.t,
                )

        # Outward-carving volumetric powder spray roostertails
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
                rad_w = self._sp_rad[idx] * (F32(0.75) + F32(1.30) * f_v)
                rad_px = cam.pixel_radius(rad_w, dz[vi])
                alpha = np.clip((F32(1.0) - f_v) * F32(0.84), F32(0.05), F32(0.88))

                tint = self._sp_tint[idx]
                base_sp = np.broadcast_to(look["spray_col"], (len(idx), 3)).copy()
                c_cy = tint == F32(1.0)
                c_pk = tint == F32(2.0)
                if c_cy.any():
                    base_sp[c_cy] = base_sp[c_cy] * F32(0.45) + NEON["cyan"] * F32(0.55)
                if c_pk.any():
                    base_sp[c_pk] = base_sp[c_pk] * F32(0.45) + GEMMA["accent2"] * F32(0.55)

                fb.get_stamper().stamp_discs(
                    fb, sx[vi], sy[vi], dz[vi], rad_px, base_sp, mat_id=MAT_SNOW, alpha=alpha, dome=0.22
                )
                spark = f_v < F32(0.40)
                if spark.any():
                    si = np.flatnonzero(spark)
                    fb.get_stamper().soft_splat(
                        fb, sx[vi[si]], sy[vi[si]], dz[vi[si]], rad_px[si] * F32(1.25),
                        base_sp[si] * F32(0.35), additive=True, mat_id=MAT_GLOW,
                    )

        # Parallax falling 3D snowflakes (count shifts organically with snowfall weather!)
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
            rad_px = np.clip(cam.pixel_radius(self._fl_sz[:n_fl][vi], dz[vi]), F32(0.42), F32(1.55))
            fade = np.clip(F32(1.0) - dz[vi] * F32(1.0 / 25.0), F32(0.15), F32(0.88))
            fcols = look["flake_col"][None, :] * (fade * F32(0.72 if not look["night"] else 0.92))[:, None]
            fb.get_stamper().soft_splat(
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

        look = _LOOKS[self.variants[self.variant % len(self.variants)]]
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

        # 1. Sky, sun/moon, clouds or northern lights + stars
        self._render_sky(fb, cam, look, telem)
        # 2. Bulletproof full-range stratified 3D terrain cast -> exact zc in fb.zbuf!
        self._render_terrain(fb, cam, fw, look, telem)
        # 3. Faceted N64 snow-capped mountain panorama (behind foreground snow!)
        self._render_mountains(fb, cam, look)
        # 4. Streamed roadside scenery (100% cleanly occluded behind nearer snow crests!)
        self._render_scenery(fb, cam, fw, look, telem)
        # 5. Neon-chan & Gemma-chan + custom 3D snowboards + powder spray + snowflakes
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
