# SPDX-License-Identifier: AGPL-3.0-or-later
"""Moonlit Campfire — procedural 3D summer night campfire party under the moon.

Reference-accurate Gemma-chan (flowing wavy sky-cyan hair, navy beret + white-rimmed
4-color G badge, sailor blouse + navy bow + pleated suspender skirt), sleek Neon-chan,
and expressive stick-body Claude gather around a crackling 3D campfire beneath a
StasisKit-grade cratered full moon, twinkling stars, drifting cloud veils, shooting
stars, the monumental landed StasisKit Space Ark resting on hydraulic struts across
the far moonlit shore/plateau, and a shimmering moonlit lake (or alpine Milky Way
spring pond / midnight ocean surf).

A seeded procedural party & weather director (driven by `self.rng`, `Drift`, and
real musical section/track/energy events) evolves camera framing, summer breeze
gusts, cloud veils over the moon, firefly flurries, and five distinct multi-activity
character vignettes — crafting handmade paper lanterns at a glowing workbench,
partying with fizzing golden sparklers & glowsticks, dancing beat-synced in the
firelit clearing, drinking steaming moonlit tea beside a celadon teapot & toasting
marshmallows, and swimming under the moonlight surrounded by concentric silver
ripples — so no two moments ever feel looped.
"""

from __future__ import annotations

import math
import numpy as np

from .base import Scene
from ..telemetry import Telemetry
from ..util import Drift, periodic_noise
from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_FLAME,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    MAT_SKY,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WATER,
    MAT_WOOD,
    Camera3D,
    FrameBuffer3D,
    add_bloom,
    apply_height_fog,
    apply_vignette,
    blit_semantic,
    draw_capsule_3d,
    draw_ellipsoid_3d,
    draw_line_3d,
    normalize3,
    rasterize_triangles,
    tonemap_soft,
    v3,
)
from ._characters import (
    CLAUDE,
    GEMMA,
    NEON,
    draw_claude_3d,
    draw_gemma_3d,
    draw_neon_3d,
)
from .campfire_props import (
    CraftStation,
    SplatCollector,
    StaticCampProps,
    TeaCorner,
    build_landed_arks,
    draw_sparkler_in_hand,
    draw_swim_ripples,
    draw_teacup_in_hand,
)

# -----------------------------------------------------------------------------
# Variant visual looks & lighting palettes
# -----------------------------------------------------------------------------
_LOOKS = {
    "lakeside": {
        "zenith": np.array([0.008, 0.017, 0.058], F32),
        "horizon": np.array([0.064, 0.095, 0.178], F32),
        "milky": np.array([0.052, 0.068, 0.130], F32),
        "moon_col": np.array([0.99, 0.96, 0.87], F32),
        "moon_halo": np.array([0.66, 0.80, 1.00], F32),
        "moon_dir": normalize3((0.12, 0.162, -0.979)),
        "moon_radius": 0.069,
        "moon_sun": normalize3((-0.22, 0.14, 0.96)),  # near-full gibbous
        "cloud_col": np.array([0.13, 0.19, 0.31], F32),
        "cloud_amt": 0.68,
        "far_ridge": np.array([0.017, 0.030, 0.068], F32),
        "near_ridge": np.array([0.012, 0.024, 0.046], F32),
        "water_deep": np.array([0.006, 0.019, 0.048], F32),
        "ground_outer": np.array([0.052, 0.104, 0.062], F32),
        "ground_inner": np.array([0.168, 0.116, 0.074], F32),
        "fog_col": np.array([0.026, 0.045, 0.092], F32),
        "fog_density": 0.010,
        "moon_light": np.array([0.38, 0.48, 0.78], F32),
        "amb_sky": np.array([0.094, 0.136, 0.248], F32),
        "amb_gnd": np.array([0.052, 0.042, 0.058], F32),
        "tent_col": np.array([0.26, 0.47, 0.50], F32),
        "tent_trim": np.array([0.86, 0.62, 0.32], F32),
        "firefly_col": np.array([0.88, 1.00, 0.38], F32),
        "firefly_n": 64,
        "has_lake": True,
        "has_ocean": False,
        "has_tent": True,
        "has_palms": False,
        "gemma_outfit": "sailor",
        "neon_outfit": "street",
        "fire_scale": 1.02,
        "star_boost": 1.55,
        "meteor_rate": 0.28,
    },
    "pine_meadow": {
        "zenith": np.array([0.005, 0.010, 0.044], F32),
        "horizon": np.array([0.044, 0.068, 0.152], F32),
        "milky": np.array([0.118, 0.130, 0.245], F32),
        "moon_col": np.array([0.98, 0.96, 0.90], F32),
        "moon_halo": np.array([0.60, 0.76, 1.00], F32),
        "moon_dir": normalize3((-0.14, 0.186, -0.972)),
        "moon_radius": 0.064,
        "moon_sun": normalize3((0.34, 0.16, 0.92)),   # luminous waxing gibbous
        "cloud_col": np.array([0.11, 0.16, 0.29], F32),
        "cloud_amt": 0.42,
        "far_ridge": np.array([0.019, 0.032, 0.074], F32),
        "near_ridge": np.array([0.011, 0.022, 0.042], F32),
        "water_deep": np.array([0.007, 0.015, 0.038], F32),
        "ground_outer": np.array([0.048, 0.104, 0.066], F32),
        "ground_inner": np.array([0.156, 0.110, 0.070], F32),
        "fog_col": np.array([0.024, 0.041, 0.090], F32),
        "fog_density": 0.009,
        "moon_light": np.array([0.36, 0.46, 0.82], F32),
        "amb_sky": np.array([0.088, 0.126, 0.258], F32),
        "amb_gnd": np.array([0.048, 0.040, 0.060], F32),
        "tent_col": np.array([0.52, 0.37, 0.23], F32),
        "tent_trim": np.array([0.90, 0.66, 0.32], F32),
        "firefly_col": np.array([0.80, 1.00, 0.44], F32),
        "firefly_n": 92,
        "has_lake": False,
        "has_ocean": False,
        "has_tent": True,
        "has_palms": False,
        "gemma_outfit": "campfire",
        "neon_outfit": "campfire",
        "fire_scale": 1.06,
        "star_boost": 1.95,
        "meteor_rate": 0.60,
    },
    "beach_bonfire": {
        "zenith": np.array([0.008, 0.022, 0.064], F32),
        "horizon": np.array([0.076, 0.116, 0.194], F32),
        "milky": np.array([0.044, 0.066, 0.122], F32),
        "moon_col": np.array([1.00, 0.96, 0.85], F32),
        "moon_halo": np.array([0.68, 0.84, 1.00], F32),
        "moon_dir": normalize3((0.10, 0.162, -0.982)),
        "moon_radius": 0.071,
        "moon_sun": normalize3((-0.12, 0.08, 0.99)),  # glowing full moon
        "cloud_col": np.array([0.14, 0.21, 0.33], F32),
        "cloud_amt": 0.56,
        "far_ridge": np.array([0.015, 0.030, 0.062], F32),
        "near_ridge": np.array([0.011, 0.024, 0.048], F32),
        "water_deep": np.array([0.006, 0.024, 0.056], F32),
        "ground_outer": np.array([0.232, 0.196, 0.154], F32),
        "ground_inner": np.array([0.295, 0.228, 0.158], F32),
        "fog_col": np.array([0.030, 0.058, 0.106], F32),
        "fog_density": 0.008,
        "moon_light": np.array([0.42, 0.52, 0.78], F32),
        "amb_sky": np.array([0.104, 0.158, 0.258], F32),
        "amb_gnd": np.array([0.076, 0.060, 0.062], F32),
        "tent_col": np.array([0.22, 0.52, 0.62], F32),
        "tent_trim": np.array([0.96, 0.68, 0.34], F32),
        "firefly_col": np.array([1.00, 0.86, 0.40], F32),
        "firefly_n": 48,
        "has_lake": False,
        "has_ocean": True,
        "has_tent": False,
        "has_palms": True,
        "gemma_outfit": "sailor",
        "neon_outfit": "street",
        "fire_scale": 1.16,
        "star_boost": 1.45,
        "meteor_rate": 0.34,
    },
}

# Procedural camera framing presets: (az, dist, cam_y_delta, tgt_x, tgt_y_delta, fov)
_CAM_FRAMINGS = {
    "hearth_wide":     ( 0.00, 5.75,  0.00,  0.00,  0.02, 50.0),
    "gemma_tent":      (-0.22, 5.42, -0.04, -0.44,  0.02, 49.5),
    "craft_focus":     (-0.18, 5.52, -0.02, -0.46,  0.02, 49.5),
    "neon_claude_jam": ( 0.24, 5.38, -0.04,  0.40,  0.02, 49.5),
    "stargaze_vista":  (-0.08, 6.08, -0.22,  0.04,  0.22, 52.0),
    "intimate_hearth": ( 0.08, 5.20, -0.06,  0.00,  0.04, 49.5),
    "dance_floor":     ( 0.02, 5.65,  0.08,  0.00,  0.04, 50.5),
    "lakeside_swim":   (-0.14, 5.25,  0.16, -0.45,  0.08, 51.0),
}

# All five procedural summer night campsite activity vignettes (cycled via shuffled bag)
_PARTY_MODES = (
    "tea_party",
    "craft_tea",
    "dance_floor",
    "party_sparklers",
    "moonlit_swim",
)

# Precomputed RGB / math constants (zero per-frame array allocations!)
_EARTHSHINE = np.array([0.022, 0.036, 0.072], F32)
_MOON_WATER_TINT = np.array([0.84, 0.91, 1.00], F32)
_ARK_WATER_COL = (
    np.array([0.24, 0.90, 0.60], F32) * F32(0.74)
    + np.array([0.98, 0.74, 0.32], F32) * F32(0.26)
).astype(F32)
_EMBER_BED_COL = np.array([1.18, 0.38, 0.06], F32)
_TENT_SPILL_COL = np.array([1.00, 0.60, 0.22], F32)
_TIKI_SPILL_COL = np.array([1.00, 0.56, 0.18], F32)
_TIKI_OUTER_COL = np.array([1.00, 0.44, 0.08], F32)
_TIKI_CORE_COL = np.array([1.00, 0.94, 0.68], F32)
_TENT_DOOR_GLOW = np.array([0.92, 0.52, 0.16], F32)
_WIRE_COL = np.array([0.08, 0.10, 0.14], F32)
_HANDLE_COL = np.array([0.62, 0.68, 0.76], F32)
_SPKR_CONE_COL = np.array([0.06, 0.07, 0.11], F32)
_STICK_WOOD_COL = np.array([0.48, 0.34, 0.19], F32)
_MALLOW_RAW = np.array([1.00, 0.97, 0.90], F32)
_MALLOW_GOLD = np.array([0.96, 0.72, 0.38], F32)
_MALLOW_CARAMEL = np.array([0.74, 0.44, 0.18], F32)
_MALLOW_EM = np.array([0.24, 0.15, 0.06], F32)
_GLOW_WHITE = np.array([0.95, 0.98, 1.00], F32)
_METEOR_COL = np.array([0.92, 0.96, 1.00], F32)
_FIRE_HALO_COL = np.array([1.00, 0.46, 0.09], F32)
_FLAME_CORE_C = np.array([1.30, 1.14, 0.80], F32)
_FLAME_MID_C = np.array([1.18, 0.56, 0.11], F32)
_FLAME_TIP_C = np.array([0.98, 0.21, 0.03], F32)
_FLAME_BLUE_C = np.array([0.26, 0.42, 1.00], F32)
_SMOKE_WARM_C = np.array([0.48, 0.29, 0.16], F32)
_SPARK_HOT_C = np.array([1.22, 1.00, 0.58], F32)
_SPARK_MID_C = np.array([1.12, 0.46, 0.08], F32)
_SPARK_COOL_C = np.array([0.82, 0.16, 0.03], F32)
_FF_CORE_TINT = np.array([0.45, 0.45, 0.32], F32)
_BULB_PAL = np.array(
    [
        [1.00, 0.84, 0.44],
        [1.00, 0.68, 0.32],
        [1.00, 0.92, 0.66],
        [1.00, 0.60, 0.54],
        [0.58, 0.94, 1.00],
    ],
    F32,
)

# Precomputed vectorized campfire flame tongue templates (7 sculptural tongues x 7 vertical nodes = 49!)
_TONGUE_SPECS = np.array(
    [
        [ 0.00,  0.00, 1.08, 0.36, 0.0, 1.00],
        [-0.19,  0.08, 0.88, 0.26, 1.1, 0.86],
        [ 0.20,  0.07, 0.90, 0.26, 2.4, 0.86],
        [-0.13, -0.16, 0.84, 0.25, 3.7, 0.78],
        [ 0.15, -0.15, 0.86, 0.25, 4.9, 0.78],
        [-0.27, -0.02, 0.66, 0.21, 0.6, 0.66],
        [ 0.27,  0.01, 0.68, 0.21, 3.1, 0.66],
    ],
    F32,
)
_FLAME_NSEG = 7
_FL_U = np.tile(np.linspace(0.0, 1.0, _FLAME_NSEG, dtype=F32), len(_TONGUE_SPECS))
_FL_BX = np.repeat(_TONGUE_SPECS[:, 0], _FLAME_NSEG)
_FL_BZ = np.repeat(_TONGUE_SPECS[:, 1], _FLAME_NSEG)
_FL_HMUL = np.repeat(_TONGUE_SPECS[:, 2], _FLAME_NSEG)
_FL_RBASE = np.repeat(_TONGUE_SPECS[:, 3], _FLAME_NSEG)
_FL_PH = np.repeat(_TONGUE_SPECS[:, 4], _FLAME_NSEG)
_FL_HOT = np.repeat(_TONGUE_SPECS[:, 5], _FLAME_NSEG)
_FL_INWARD = (F32(1.0) - F32(0.55) * _FL_U).astype(F32)
_FL_PROF = (np.sin(F32(math.pi) * np.power(_FL_U, F32(0.72))) * F32(0.86) + F32(0.24) * (F32(1.0) - _FL_U)).astype(F32)
_FL_RAD_BASE = np.maximum(F32(0.055), _FL_RBASE * _FL_PROF).astype(F32)

# Precompute base flame color LUT per node (hot cream core -> golden amber -> deep crimson tips + blue base!)
def _build_flame_colors() -> np.ndarray:
    n = len(_FL_U)
    cols = np.empty((n, 3), F32)
    for idx in range(n):
        u = float(_FL_U[idx])
        hot = float(_FL_HOT[idx])
        if u < 0.09 and hot > 0.8:
            c = _FLAME_MID_C * F32(0.68) + _FLAME_BLUE_C * F32(0.42)
        elif u < 0.40:
            w_core = (1.0 - u / 0.40) * hot
            c = _FLAME_MID_C * F32(1.0 - w_core) + _FLAME_CORE_C * F32(w_core)
        else:
            w_tip = min(1.0, (u - 0.40) / 0.60)
            c = _FLAME_MID_C * F32(1.0 - w_tip) + _FLAME_TIP_C * F32(w_tip)
        gain = (1.0 - 0.42 * (u ** 1.55)) * (0.86 + 0.26 * hot)
        cols[idx] = c * F32(gain)
    return cols


_FL_BASE_COL = _build_flame_colors()
_SMOKE_IDX = np.arange(12, dtype=F32)
_SMOKE_INV_N = F32(1.0 / 12.0)

# Static ground shadow LUT bounds: x in [-7, 7], z in [-6, 4]
_SH_X0, _SH_X1 = -7.0, 7.0
_SH_Z0, _SH_Z1 = -6.0, 4.0
_SH_N = 128


# -----------------------------------------------------------------------------
# Procedural textures & geometry builders (run once, ultra-lean RAM < 180 KB)
# -----------------------------------------------------------------------------
def _build_moon_albedo(n: int = 64) -> np.ndarray:
    """Near-side lunar surface map: dark maria + highland grain + bright ray craters."""
    v, u = np.mgrid[0:n, 0:n].astype(np.float64)
    u = (u + 0.5) / n * 2.0 - 1.0
    v = 1.0 - (v + 0.5) / n * 2.0
    warp1 = periodic_noise(n, n, beta=2.2, seed=11).astype(np.float64) - 0.5
    warp2 = periodic_noise(n, n, beta=2.2, seed=12).astype(np.float64) - 0.5
    uu = u + warp1 * 0.16
    vv = v + warp2 * 0.16
    alb = 0.86 + 0.11 * (periodic_noise(n, n, beta=1.6, seed=13).astype(np.float64) - 0.5)
    maria = (
        (-0.56, 0.16, 0.30, 0.50),
        (-0.24, 0.50, 0.29, 0.26),
        (0.22, 0.42, 0.19, 0.19),
        (0.38, 0.14, 0.23, 0.19),
        (0.68, 0.30, 0.11, 0.10),
        (0.60, -0.08, 0.14, 0.17),
        (0.42, -0.24, 0.10, 0.10),
        (-0.18, -0.36, 0.23, 0.19),
        (-0.48, -0.38, 0.12, 0.11),
        (0.02, 0.78, 0.46, 0.06),
        (-0.38, -0.08, 0.16, 0.20),
    )
    dark = np.zeros_like(alb)
    for cx, cy, rx, ry in maria:
        d = np.sqrt(((uu - cx) / rx) ** 2 + ((vv - cy) / ry) ** 2)
        dark = np.maximum(dark, 1.0 / (1.0 + np.exp((d - 1.0) * 8.5)))
    alb = alb * (1.0 - 0.34 * dark)
    craters = (
        (-0.10, -0.68, 0.06, 0.24),
        (-0.33, 0.13, 0.055, 0.20),
        (-0.60, 0.12, 0.04, 0.16),
        (-0.67, 0.38, 0.035, 0.24),
        (0.30, -0.55, 0.045, 0.12),
    )
    for cx, cy, r, gain in craters:
        d = np.hypot(u - cx, v - cy)
        ang = np.arctan2(v - cy, u - cx)
        rays = (0.5 + 0.5 * np.cos(ang * 9.0 + cx * 40.0)) ** 3 * np.exp(-d / (r * 8.5)) * 0.42
        alb = alb + gain * (np.exp(-(d / r) ** 2) + rays * (d > r))
    return np.clip(alb, 0.30, 1.10).astype(F32)


def _rot_y(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], F32)


def _build_tent_mesh(
    center: tuple[float, float, float],
    yaw: float,
    tent_col: np.ndarray,
    trim_col: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp 3D A-frame camping tent mesh with glowing open doorway."""
    hw, hd, h = 1.05, 1.25, 1.48
    dw, dh = 0.52, 1.04
    verts_l = np.array(
        [
            [-hw, 0.0, hd],
            [hw, 0.0, hd],
            [0.0, h, hd],
            [-hw, 0.0, -hd],
            [hw, 0.0, -hd],
            [0.0, h, -hd],
            [-dw, 0.0, hd + 0.02],
            [dw, 0.0, hd + 0.02],
            [0.0, dh, hd + 0.02],
            [-dw - 0.24, 0.0, hd + 0.26],
            [dw + 0.24, 0.0, hd + 0.26],
        ],
        F32,
    )
    R = _rot_y(yaw)
    verts = (verts_l @ R.T) + v3(center)

    tris = np.array(
        [
            [3, 0, 2], [3, 2, 5],
            [1, 4, 5], [1, 5, 2],
            [4, 3, 5],
            [0, 6, 8], [0, 8, 2],
            [7, 1, 2], [7, 2, 8],
            [6, 7, 8],
            [6, 9, 8], [10, 7, 8],
        ],
        I32,
    )

    roof_dark = tent_col * F32(0.84)
    front_col = tent_col * F32(0.95) + trim_col * F32(0.14)
    glow_door = np.array([1.00, 0.74, 0.32], F32)
    flap_col = trim_col * F32(0.88)

    colors = np.array(
        [
            tent_col, tent_col, tent_col, tent_col, roof_dark,
            front_col, front_col, front_col, front_col,
            glow_door, flap_col, flap_col,
        ],
        F32,
    )
    emissive = np.array(
        [
            [0.15, 0.08, 0.02], [0.15, 0.08, 0.02],
            [0.15, 0.08, 0.02], [0.15, 0.08, 0.02],
            [0.06, 0.03, 0.01],
            [0.24, 0.13, 0.03], [0.22, 0.12, 0.03],
            [0.24, 0.13, 0.03], [0.22, 0.12, 0.03],
            [1.00, 0.60, 0.20],
            [0.34, 0.19, 0.05], [0.34, 0.19, 0.05],
        ],
        F32,
    )
    mats = np.array(
        [
            MAT_TERRAIN, MAT_TERRAIN, MAT_TERRAIN, MAT_TERRAIN, MAT_TERRAIN,
            MAT_TERRAIN, MAT_TERRAIN, MAT_TERRAIN, MAT_TERRAIN,
            MAT_GLOW, MAT_TERRAIN, MAT_TERRAIN,
        ],
        U8,
    )
    return verts, tris, colors, emissive, mats


def _build_pine_forest(
    rng: np.random.Generator,
    specs: list[tuple[float, float, float, float]],
) -> tuple[list[tuple[np.ndarray, np.ndarray, float, float]], dict[str, np.ndarray]]:
    """Build 3D pine/cedar trunks + consolidated Z-buffered foliage disc cloud."""
    trunks = []
    pts_l, nrm_l, rad_l, col_l, sway_l, ph_l = [], [], [], [], [], []
    base_dark = np.array([0.050, 0.132, 0.082], F32)
    base_mid = np.array([0.078, 0.188, 0.108], F32)
    base_tip = np.array([0.110, 0.245, 0.142], F32)

    for tx, tz, h, rad in specs:
        lean_x = float(rng.uniform(-0.12, 0.12))
        lean_z = float(rng.uniform(-0.12, 0.12))
        p0 = np.array([tx, 0.0, tz], F32)
        p1 = np.array([tx + lean_x, h * 0.88, tz + lean_z], F32)
        trunks.append((p0, p1, rad * 0.16, rad * 0.045))

        n_tiers = 6 if h < 6.0 else 7
        tree_ph = float(rng.uniform(0.0, 2.0 * math.pi))
        for k in range(n_tiers):
            u = k / max(1, n_tiers - 1)
            ty = h * (0.24 + 0.72 * u)
            tier_r = rad * (1.0 - 0.78 * (u ** 0.92))
            n_bough = max(5, int(round(12 - 6 * u)))
            ang0 = tree_ph + k * 0.78
            cx = tx + lean_x * u
            cz = tz + lean_z * u
            pts_l.append([cx, ty + 0.12, cz])
            nrm_l.append([0.0, 0.85, 0.52])
            rad_l.append(max(0.24, tier_r * 0.42))
            col_l.append(base_dark * (0.85 + 0.3 * u))
            sway_l.append(0.05 + 0.18 * u * u)
            ph_l.append(tree_ph)

            for b in range(n_bough):
                ang = ang0 + (2.0 * math.pi * b) / n_bough + float(rng.uniform(-0.18, 0.18))
                ca, sa = math.cos(ang), math.sin(ang)
                for frac, c_mix in ((0.55, 0.45), (0.96, 1.0)):
                    rr = tier_r * frac * float(rng.uniform(0.86, 1.12))
                    droop = -0.18 * tier_r * (frac ** 1.4) * (1.0 - 0.5 * u)
                    px = cx + ca * rr
                    py = ty + droop + float(rng.uniform(-0.08, 0.12))
                    pz = cz + sa * rr
                    nx = ca * 0.72
                    ny = 0.55 + 0.25 * u
                    nz = sa * 0.72
                    nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                    pts_l.append([px, py, pz])
                    nrm_l.append([nx / nl, ny / nl, nz / nl])
                    rad_l.append(max(0.22, tier_r * (0.34 - 0.08 * frac) * float(rng.uniform(0.88, 1.16))))
                    jitter = float(rng.uniform(0.84, 1.18))
                    c = (base_mid * (1.0 - c_mix) + base_tip * c_mix) * jitter
                    col_l.append(c)
                    sway_l.append(0.04 + 0.22 * (u * u) + 0.08 * frac)
                    ph_l.append(tree_ph + b * 0.45)

        pts_l.append([tx + lean_x, h * 1.01, tz + lean_z])
        nrm_l.append([0.0, 0.95, 0.30])
        rad_l.append(max(0.20, rad * 0.22))
        col_l.append(base_tip)
        sway_l.append(0.26)
        ph_l.append(tree_ph)

    cloud = {
        "pos": np.asarray(pts_l, F32),
        "nrm": np.asarray(nrm_l, F32),
        "rad": np.asarray(rad_l, F32),
        "col": np.asarray(col_l, F32),
        "sway": np.asarray(sway_l, F32),
        "ph": np.asarray(ph_l, F32),
    }
    return trunks, cloud


def _build_palm_grove(
    rng: np.random.Generator,
    specs: list[tuple[float, float, float, float, float]],
) -> tuple[list[tuple[np.ndarray, np.ndarray, float, float]], dict[str, np.ndarray]]:
    """Build graceful curved 3D beach palms: segmented trunks + arching frond fans."""
    trunks = []
    pts_l, nrm_l, rad_l, col_l, sway_l, ph_l = [], [], [], [], [], []
    frond_dark = np.array([0.062, 0.165, 0.078], F32)
    frond_tip = np.array([0.132, 0.265, 0.118], F32)

    for tx, tz, h, lx, lz in specs:
        p0 = np.array([tx, 0.0, tz], F32)
        p1 = np.array([tx + lx * 0.28, h * 0.36, tz + lz * 0.28], F32)
        p2 = np.array([tx + lx * 0.68, h * 0.72, tz + lz * 0.68], F32)
        p3 = np.array([tx + lx, h, tz + lz], F32)
        trunks.append((p0, p1, 0.20, 0.16))
        trunks.append((p1, p2, 0.16, 0.125))
        trunks.append((p2, p3, 0.125, 0.095))

        tree_ph = float(rng.uniform(0.0, 2.0 * math.pi))
        n_fronds = 7
        for fi in range(n_fronds):
            az = tree_ph + (2.0 * math.pi * fi) / n_fronds + float(rng.uniform(-0.14, 0.14))
            ca, sa = math.cos(az), math.sin(az)
            flen = float(rng.uniform(1.75, 2.35))
            elev0 = float(rng.uniform(0.42, 0.72))
            n_steps = 7
            for s in range(1, n_steps + 1):
                u = s / n_steps
                dist = flen * u
                arc_y = math.sin(elev0) * dist - 0.56 * flen * (u ** 1.85)
                px = p3[0] + ca * dist
                py = p3[1] + arc_y
                pz = p3[2] + sa * dist
                # Keep the central moon vista crystal-clear (no stray frond pixel overlapping the moon!)
                if -1.05 < px < 3.15 and py > 1.95 and pz < -0.4:
                    continue
                nx = ca * 0.55
                ny = 0.78 - 0.35 * u
                nz = sa * 0.55
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                pts_l.append([px, py, pz])
                nrm_l.append([nx / nl, ny / nl, nz / nl])
                rad_l.append(0.30 * (1.0 - 0.50 * u) * (0.76 + 0.4 * math.sin(u * math.pi)))
                c = frond_dark * (1.0 - u) + frond_tip * u
                col_l.append(c * float(rng.uniform(0.88, 1.14)))
                sway_l.append(0.14 + 0.30 * (u ** 1.3))
                ph_l.append(tree_ph + fi * 0.7)

    cloud = {
        "pos": np.asarray(pts_l, F32),
        "nrm": np.asarray(nrm_l, F32),
        "rad": np.asarray(rad_l, F32),
        "col": np.asarray(col_l, F32),
        "sway": np.asarray(sway_l, F32),
        "ph": np.asarray(ph_l, F32),
    }
    return trunks, cloud


def _build_grass_tufts(rng: np.random.Generator, n: int = 165) -> dict[str, np.ndarray]:
    """Low wild grass & pebble tufts around the outer clearing ring."""
    pts, nrms, rads, cols, sways, phs = [], [], [], [], [], []
    c_a = np.array([0.058, 0.148, 0.072], F32)
    c_b = np.array([0.105, 0.205, 0.095], F32)
    for _ in range(n):
        ang = float(rng.uniform(-math.pi, math.pi))
        dist = float(rng.uniform(2.55, 6.2))
        x = math.cos(ang) * dist
        z = math.sin(ang) * dist
        if z < -3.6:
            continue
        if z > 2.2 and abs(x) < 1.8:
            continue
        h = float(rng.uniform(0.08, 0.24))
        pts.append([x, h, z])
        nrms.append([float(rng.uniform(-0.3, 0.3)), 0.92, float(rng.uniform(-0.3, 0.3))])
        rads.append(float(rng.uniform(0.08, 0.17)))
        mix = float(rng.uniform(0.0, 1.0))
        cols.append((c_a * (1.0 - mix) + c_b * mix) * float(rng.uniform(0.8, 1.2)))
        sways.append(0.04 + 0.05 * h)
        phs.append(float(rng.uniform(0.0, 6.28)))
    return {
        "pos": np.asarray(pts, F32),
        "nrm": normalize3(np.asarray(nrms, F32)),
        "rad": np.asarray(rads, F32),
        "col": np.asarray(cols, F32),
        "sway": np.asarray(sways, F32),
        "ph": np.asarray(phs, F32),
    }


def _precompute_foliage_lighting(cloud: dict[str, np.ndarray], look: dict) -> dict[str, np.ndarray]:
    """Precompute static moon/ambient, warm inner fire-bounce & cool moonlight rim per foliage disc!"""
    pos = cloud["pos"]
    nrm = cloud["nrm"]
    col = cloud["col"]
    if len(pos) == 0:
        return {}
    mdir = look["moon_dir"]
    ndl = np.maximum(nrm @ mdir, F32(0.0))
    hemi = F32(0.5) * (nrm[:, 1] + F32(1.0))
    amb = look["amb_gnd"] * (F32(1.0) - hemi[:, None]) + look["amb_sky"] * hemi[:, None]
    # Cool moonlight top-rim gives lush silver depth to dark outer pine/palm boughs!
    moon_rim = np.maximum(F32(0.0), nrm[:, 1] - F32(0.25)) * F32(0.32)
    moon_term = col * (look["moon_light"] * (ndl * F32(1.05))[:, None]) + look["moon_halo"] * (moon_rim * F32(0.16))[:, None]
    amb_term = col * amb

    # Static warm firelight bounce factor (trees sit 5-9m away; slight sway barely alters distance!)
    fire_ref = np.array([0.0, 0.78, 0.0], F32)
    dv = fire_ref[None, :] - pos
    d2 = np.sum(dv * dv, axis=-1)
    dist = np.sqrt(np.maximum(d2, F32(0.25)))
    ndf = np.maximum(np.sum(nrm * (dv / dist[:, None]), axis=-1), F32(0.0))
    att = (F32(1.0) / (F32(1.0) + d2 / F32(18.0))) * np.clip(F32(1.0) - dist / F32(16.5), F32(0.0), F32(1.0))
    # Boost warm amber bounce on clearing-facing boughs so surrounding forest feels warmly firelit!
    fire_w = col * ((F32(0.36) + F32(0.95) * ndf) * att * F32(1.25))[:, None]

    # Approximate Claude warm terracotta spill near right-back trees
    c_ref = np.array([0.96, 1.28, -0.92], F32)
    dvc = c_ref[None, :] - pos
    d2c = np.sum(dvc * dvc, axis=-1)
    claude_w = col * ((F32(1.0) / (F32(1.0) + d2c / F32(3.2))) * F32(0.34))[:, None]

    return {
        "amb": amb_term.astype(F32),
        "moon": moon_term.astype(F32),
        "fire_w": fire_w.astype(F32),
        "claude_w": claude_w.astype(F32),
    }


def _build_static_shadow_lut(has_tent: bool, tent_pos: tuple[float, float, float], craft_pos: tuple[float, float, float]) -> np.ndarray:
    """Precompute static ground contact shadows (sitting logs, benches, stumps, tent) into a 128x128 LUT."""
    xs = np.linspace(_SH_X0, _SH_X1, _SH_N, dtype=F32)[None, :]
    zs = np.linspace(_SH_Z0, _SH_Z1, _SH_N, dtype=F32)[:, None]
    sh = np.ones((_SH_N, _SH_N), F32)
    sh *= F32(1.0) - F32(0.48) * np.exp(-(((xs + F32(2.02)) / F32(0.86)) ** 2 + ((zs - F32(0.24)) / F32(0.56)) ** 2))
    sh *= F32(1.0) - F32(0.48) * np.exp(-(((xs - F32(2.04)) / F32(0.86)) ** 2 + ((zs - F32(0.28)) / F32(0.56)) ** 2))
    sh *= F32(1.0) - F32(0.44) * np.exp(-(((xs - F32(craft_pos[0])) / F32(0.58)) ** 2 + ((zs - F32(craft_pos[2])) / F32(0.40)) ** 2))
    sh *= F32(1.0) - F32(0.42) * np.exp(-(((xs - F32(2.74)) / F32(0.38)) ** 2 + ((zs - F32(0.24)) / F32(0.38)) ** 2))
    sh *= F32(1.0) - F32(0.48) * np.exp(-(((xs - F32(1.50)) / F32(0.44)) ** 2 + ((zs + F32(1.38)) / F32(0.44)) ** 2))
    if has_tent:
        sh *= F32(1.0) - F32(0.58) * np.exp(-(((xs - F32(tent_pos[0])) / F32(1.42)) ** 2 + ((zs - F32(tent_pos[2])) / F32(1.42)) ** 2))
    return sh.astype(F32)


def _build_stone_ray_lut(stones: list, n_bins: int = 256) -> np.ndarray:
    """Precompute angular boulder occlusion LUT (256 bins) for warm dancing firelight rays through stone gaps!"""
    angs = np.linspace(-math.pi, math.pi, n_bins, endpoint=False, dtype=F32)
    trans = np.ones(n_bins, F32)
    for cen, rad, _, _ in stones:
        sa = math.atan2(float(cen[2]), float(cen[0]))
        sr = math.hypot(float(cen[0]), float(cen[2]))
        half_ang = math.atan2(max(float(rad[0]), float(rad[2])) * 0.92, max(sr, 0.25))
        da = np.arctan2(np.sin(angs - F32(sa)), np.cos(angs - F32(sa)))
        occ = np.exp(-np.square(da / F32(max(half_ang, 0.08))) * F32(1.8))
        trans *= (F32(1.0) - F32(0.46) * occ)
    return trans.astype(F32)


def _catenary_points(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    sag: float,
    n_pts: int,
) -> np.ndarray:
    a = v3(p0)
    b = v3(p1)
    u = np.linspace(0.0, 1.0, n_pts, dtype=F32)
    pts = a[None, :] * (F32(1.0) - u[:, None]) + b[None, :] * u[:, None]
    pts[:, 1] -= F32(4.0 * sag) * u * (F32(1.0) - u)
    return pts.astype(F32)


# -----------------------------------------------------------------------------
# Main Scene
# -----------------------------------------------------------------------------
class CampfireScene(Scene):
    key = "campfire"
    title = "Moonlit Campfire"
    subtitle = "summer night campfire party under the moon"
    default_genre = "liquid"
    kind = "pixels"
    variants = ("lakeside", "pine_meadow", "beach_bonfire")
    variant_labels = ("Moonlit Lakeside", "Starlit Pine Ridge", "Midnight Beach")

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        rng = self.rng if self.rng is not None else np.random.default_rng(808)
        self.rng = rng

        # Framebuffer & semantic ASCII hysteresis state (released in on_exit)
        self._fb: FrameBuffer3D | None = None
        self._cam = Camera3D(pos=(0.0, 2.05, 5.75), target=(0.0, 1.08, -0.85), fov_deg=50.0, W=140, H=88)
        self._held = None
        self._splats = SplatCollector()

        # Precomputed lightweight textures (~85 KB total)
        self._moon_alb = _build_moon_albedo(64)
        self._cloud_tex = periodic_noise(128, 128, beta=2.7, seed=int(rng.integers(1 << 30)))
        self._gnd_tex = periodic_noise(128, 128, beta=1.8, seed=int(rng.integers(1 << 30)))

        # Celestial star catalog (580 multi-tinted stars, Milky Way boosted + crisp bright stars)
        n_stars = 580
        az = rng.uniform(0.0, 2.0 * math.pi, n_stars)
        el = np.arcsin(rng.uniform(0.03, 0.72, n_stars))
        sdir = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], axis=1).astype(F32)
        mwn = normalize3((0.66, 0.58, -0.48))
        self._mwn = mwn
        smag = (rng.uniform(0.0, 1.0, n_stars) ** 2.1 * 0.92 + 0.24).astype(F32)
        smag[:65] = rng.uniform(0.88, 1.50, 65).astype(F32)
        smag *= (1.0 + 1.35 * np.exp(-((sdir @ mwn) / 0.22) ** 2)).astype(F32)
        tint = rng.uniform(0.0, 1.0, (n_stars, 1)).astype(F32)
        scol = (
            np.array([0.74, 0.88, 1.00], F32) * (F32(1.0) - tint)
            + np.array([1.00, 0.90, 0.72], F32) * tint
        ).astype(F32)
        self._sdir = sdir
        self._smag = smag
        self._scol = scol
        self._sph = rng.uniform(0.0, 2.0 * math.pi, n_stars).astype(F32)
        self._sfreq = rng.uniform(0.7, 2.4, n_stars).astype(F32)

        # Distant mountain & pine treeline horizon profiles (512 azimuth samples)
        k_rid = 512
        r_far = periodic_noise(1, k_rid, beta=2.0, seed=int(rng.integers(1 << 30)))[0]
        r_mid = periodic_noise(1, k_rid, beta=1.35, seed=int(rng.integers(1 << 30)))[0]
        self._ridge_far = (0.042 + 0.095 * (r_far ** 1.25)).astype(F32)
        self._ridge_alp = (0.046 + 0.106 * (r_far ** 1.15) + 0.028 * np.abs(r_mid - 0.5)).astype(F32)
        self._ridge_near = (0.014 + 0.042 * r_mid + 0.018 * (r_mid > 0.45)).astype(F32)

        # Shooting stars: list of [dir0(3), vel(3), age, life]
        self._meteors: list[list] = []
        self._meteor_cd = float(rng.uniform(1.8, 3.8))

        # Static 3D campfire boulder ring (8 plump varied river stones)
        self._stones = []
        n_stones = 8
        for i in range(n_stones):
            ang = (2.0 * math.pi * i) / n_stones + float(rng.uniform(-0.10, 0.10))
            rr = float(rng.uniform(0.84, 0.96))
            sx = math.cos(ang) * rr
            sz = math.sin(ang) * rr
            rx = float(rng.uniform(0.24, 0.32))
            ry = float(rng.uniform(0.14, 0.20))
            rz = float(rng.uniform(0.20, 0.28))
            sh = float(rng.uniform(0.82, 1.22))
            col = np.array([0.32, 0.30, 0.33], F32) * sh
            self._stones.append((np.array([sx, ry * 0.65, sz], F32), (rx, ry, rz), _rot_y(ang), col))
        self._stone_ray_lut = _build_stone_ray_lut(self._stones, 256)

        # Crossed charred campfire logs (4 logs stacked in a cozy teepee/cradle)
        self._fire_logs = [
            (v3(-0.62, 0.08, 0.24), v3(0.18, 0.44, -0.06), 0.088, 0.068),
            (v3(0.58, 0.09, 0.26), v3(-0.16, 0.46, -0.08), 0.085, 0.066),
            (v3(-0.10, 0.08, -0.64), v3(0.06, 0.48, 0.14), 0.090, 0.068),
            (v3(-0.44, 0.10, -0.40), v3(0.26, 0.38, 0.22), 0.080, 0.065),
        ]
        self._fire_log_tips = np.stack([p1 for _, p1, _, _ in self._fire_logs], axis=0).astype(F32)

        # Glowing coal ember bed particles
        n_coals = 36
        c_ang = rng.uniform(0.0, 2.0 * math.pi, n_coals)
        c_r = np.sqrt(rng.uniform(0.0, 1.0, n_coals)) * 0.62
        self._coal_pos = np.stack(
            [np.cos(c_ang) * c_r, rng.uniform(0.04, 0.14, n_coals), np.sin(c_ang) * c_r], axis=1
        ).astype(F32)
        self._coal_rad = rng.uniform(0.08, 0.17, n_coals).astype(F32)
        self._coal_ph = rng.uniform(0.0, 6.28, n_coals).astype(F32)

        # 3D Pine forests & gracefully framing Beach Palms (moon vista 100% clear!)
        pine_specs_lake = [
            (-6.3, 0.7, 6.2, 1.60),
            (-7.0, -2.4, 7.0, 1.82),
            (-5.7, -4.6, 5.7, 1.48),
            (-8.2, -5.0, 7.4, 1.88),
            (5.6, 0.8, 6.1, 1.56),
            (6.8, -1.8, 7.2, 1.84),
            (5.4, -4.4, 5.6, 1.45),
            (7.8, -4.8, 7.0, 1.80),
        ]
        pine_specs_meadow = pine_specs_lake + [
            (-4.9, -10.5, 4.9, 1.45),
            (7.6, -10.2, 5.1, 1.46),
            (-7.0, -9.8, 6.4, 1.75),
            (9.4, -9.8, 6.2, 1.72),
            (-6.2, -14.8, 4.8, 1.38),
        ]
        palm_specs_beach = [
            (-5.4,  0.6, 3.85,  1.05, -0.22),
            (-6.5, -2.2, 4.45,  1.25,  0.32),
            (-5.5, -4.5, 3.70,  0.80,  0.48),
            ( 5.5,  0.8, 3.90, -1.05, -0.22),
            ( 6.6, -2.0, 4.40, -1.20,  0.38),
            ( 5.6, -4.4, 3.65, -0.82,  0.46),
        ]
        trunks_lake, cloud_lake = _build_pine_forest(rng, pine_specs_lake)
        trunks_meadow, cloud_meadow = _build_pine_forest(rng, pine_specs_meadow)
        trunks_beach, cloud_beach = _build_palm_grove(rng, palm_specs_beach)
        self._grass = _build_grass_tufts(rng, 165)

        self._foliage_clouds = {
            "lakeside": cloud_lake,
            "pine_meadow": cloud_meadow,
            "beach_bonfire": cloud_beach,
        }
        # Precompute static moon/ambient/fire-bounce lighting per foliage cloud & variant!
        self._foliage_lit = {
            k: _precompute_foliage_lighting(self._foliage_clouds[k], _LOOKS[k])
            for k in _LOOKS
        }
        self._grass_lit = {
            k: _precompute_foliage_lighting(self._grass, _LOOKS[k])
            for k in _LOOKS
            if not _LOOKS[k]["has_palms"]
        }

        # Wave 3: Landed StasisKit Space Ark + Craft Workbench + Tea Corner
        self._arks = build_landed_arks()
        self._craft_pos = (-3.22, 0.0, 0.56)
        self._craft_yaw = 0.42
        self._craft_station = CraftStation(center=self._craft_pos, yaw=self._craft_yaw)
        self._tea_pos = (2.74, 0.0, 0.24)
        self._tea_corner = TeaCorner(center=self._tea_pos)

        # Cozy glowing camping tent positioned cleanly left-behind craft bench (zero overlap!)
        self._tent_pos = (-4.68, 0.0, -2.25)
        self._tent_yaw = 0.66
        self._tent_meshes = {
            k: _build_tent_mesh(self._tent_pos, self._tent_yaw, look["tent_col"], look["tent_trim"])
            for k, look in _LOOKS.items()
            if look["has_tent"]
        }
        R_t = _rot_y(self._tent_yaw)
        self._tent_door_pos = v3(self._tent_pos) + (R_t @ v3(0.0, 0.52, 1.38))

        # Precomputed 128x128 static ground contact-shadow LUTs (replaces 6 per-pixel np.exp calls!)
        self._sh_lut_tent = _build_static_shadow_lut(True, self._tent_pos, self._craft_pos)
        self._sh_lut_beach = _build_static_shadow_lut(False, self._tent_pos, self._craft_pos)

        # Beach tiki torch positions
        self._tiki_posts = [
            v3(-3.55, 0.0, -0.88),
            v3( 3.55, 0.0, -0.92),
            v3(-4.65, 0.0, -3.35),
            v3( 4.55, 0.0, -3.35),
        ]
        self._tiki_tops = np.stack([tp + v3(0.0, 1.88, 0.0) for tp in self._tiki_posts], axis=0).astype(F32)
        self._tiki_idx = np.arange(len(self._tiki_posts), dtype=F32)

        # Retro portable boombox on tree stump slightly right-back of Claude, reachable by Neon!
        self._boom_stump_pos = v3(1.50, 0.0, -1.38)
        self._boom_yaw = -0.44
        self._boom_center = v3(1.50, 0.74, -1.38)
        self._boom_R = _rot_y(self._boom_yaw)
        # Precompute static boombox handle endpoints
        bcen = self._boom_center
        Rb = self._boom_R
        hl = bcen + Rb @ v3(-0.29, 0.29, 0.0)
        hr = bcen + Rb @ v3(0.29, 0.29, 0.0)
        self._boom_h_p0 = np.stack((bcen + Rb @ v3(-0.29, 0.19, 0.0), hl, hr), axis=0).astype(F32)
        self._boom_h_p1 = np.stack((hl, hr, bcen + Rb @ v3(0.29, 0.19, 0.0)), axis=0).astype(F32)
        # Precompute speaker glow base positions (baked dark speaker cones live in StaticCampProps!)
        self._spkr_glow_base = np.stack(
            (bcen + Rb @ v3(-0.27, -0.01, 0.175), bcen + Rb @ v3(0.27, -0.01, 0.175)),
            axis=0,
        ).astype(F32)
        self._spkr_fwd = (Rb @ v3(0.0, 0.0, 1.0)).astype(F32)
        self._spkr_cols = np.stack((NEON["cyan"], NEON["pink"]), axis=0).astype(F32)
        # Precompute boombox EQ bar colors & base offsets
        n_bars = 5
        self._eq_base = np.stack(
            [bcen + Rb @ v3(((bi / max(1, n_bars - 1)) - 0.5) * 0.21, -0.10, 0.165) for bi in range(n_bars)],
            axis=0,
        ).astype(F32)
        self._eq_up = (Rb @ v3(0.0, 1.0, 0.0)).astype(F32)
        self._eq_cols = np.stack(
            [NEON["cyan"] * F32(1.0 - bi / (n_bars - 1)) + NEON["pink"] * F32(bi / (n_bars - 1)) for bi in range(n_bars)],
            axis=0,
        ).astype(F32)

        # Bake ALL static 3D wooden/stone/metal campsite props per variant into ONE single mesh!
        trunks_by_var = {
            "lakeside": trunks_lake,
            "pine_meadow": trunks_meadow,
            "beach_bonfire": trunks_beach,
        }
        self._static_props = {
            k: StaticCampProps(
                trunks=trunks_by_var[k],
                is_beach=_LOOKS[k]["has_palms"],
                stones=self._stones,
                fire_logs=self._fire_logs,
                boom_stump_pos=self._boom_stump_pos,
                boom_center=self._boom_center,
                boom_yaw=self._boom_yaw,
                craft_center=self._craft_pos,
                craft_yaw=self._craft_yaw,
                tea_center=self._tea_pos,
                tiki_posts=self._tiki_posts if _LOOKS[k]["has_palms"] else None,
            )
            for k in _LOOKS
        }

        # Festive string fairy light catenaries (precomputed sine sway profiles & bulb palette colors!)
        strands_forest = [
            _catenary_points((-6.2, 3.65, 0.55), (-4.2, 2.95, -2.55), sag=0.46, n_pts=9),
            _catenary_points((-5.8, 3.05, -4.45), (-3.8, 2.75, -2.95), sag=0.32, n_pts=7),
            _catenary_points((5.4, 3.65, 0.55), (4.6, 2.95, -3.65), sag=0.52, n_pts=10),
            _catenary_points((4.6, 2.95, -3.65), (6.5, 3.45, -1.80), sag=0.30, n_pts=7),
        ]
        strands_beach = [
            _catenary_points((-5.1, 3.35, 0.45), (-3.55, 1.96, -0.88), sag=0.36, n_pts=8),
            _catenary_points((-3.55, 1.96, -0.88), (-4.65, 1.96, -3.35), sag=0.32, n_pts=7),
            _catenary_points((5.2, 3.35, 0.55), (3.55, 1.96, -0.92), sag=0.36, n_pts=8),
            _catenary_points((3.55, 1.96, -0.92), (4.55, 1.96, -3.35), sag=0.32, n_pts=7),
        ]
        self._strand_data_forest = self._pack_strands(strands_forest)
        self._strand_data_beach = self._pack_strands(strands_beach)

        # Stateful rising campfire embers / sparks (64 sparks for lush stoke bursts!)
        n_sparks = 64
        self._spark_pos = np.zeros((n_sparks, 3), F32)
        self._spark_vel = np.zeros((n_sparks, 3), F32)
        self._spark_age = rng.uniform(0.0, 2.6, n_sparks).astype(F32)
        self._spark_life = rng.uniform(1.6, 3.4, n_sparks).astype(F32)
        self._spark_swirl = rng.uniform(1.4, 3.4, n_sparks).astype(F32) * rng.choice([-1.0, 1.0], n_sparks).astype(F32)
        for i in range(n_sparks):
            self._respawn_spark(i, init_age=float(self._spark_age[i]))

        # Stateful summer fireflies (max 96, slice by variant firefly_n)
        n_ff = 96
        ff_ang = rng.uniform(-math.pi, math.pi, n_ff)
        ff_r = rng.uniform(1.5, 6.8, n_ff)
        self._ff_base = np.stack(
            [np.cos(ff_ang) * ff_r, rng.uniform(0.32, 3.55, n_ff), np.sin(ff_ang) * ff_r], axis=1
        ).astype(F32)
        self._ff_base[:, 2] = np.clip(self._ff_base[:, 2], -5.2, 3.4)
        self._ff_amp = rng.uniform(0.18, 0.65, (n_ff, 3)).astype(F32)
        self._ff_amp[:, 1] *= F32(0.55)
        self._ff_freq = rng.uniform(0.35, 1.15, (n_ff, 3)).astype(F32)
        self._ff_ph = rng.uniform(0.0, 6.28, (n_ff, 3)).astype(F32)
        self._ff_blink_ph = rng.uniform(0.0, 6.28, n_ff).astype(F32)
        self._ff_blink_fr = rng.uniform(0.65, 1.65, n_ff).astype(F32)
        self._ff_flurry_off = np.zeros((n_ff, 3), F32)

        # ---- Wave 2 Procedural Weather, Sky & Camera Director (NO fixed loops!) ----
        self._cloud_cover_drift = Drift(period=21.0, seed=int(rng.integers(1 << 30)))
        self._cloud_vx_drift = Drift(period=27.0, seed=int(rng.integers(1 << 30)))
        self._cloud_vz_drift = Drift(period=31.0, seed=int(rng.integers(1 << 30)))
        self._breeze_drift = Drift(period=11.5, seed=int(rng.integers(1 << 30)))
        self._cam_az_drift = Drift(period=16.0, seed=int(rng.integers(1 << 30)))
        self._cam_r_drift = Drift(period=19.0, seed=int(rng.integers(1 << 30)))
        self._cam_y_drift = Drift(period=14.5, seed=int(rng.integers(1 << 30)))

        self._cloud_u = float(rng.uniform(0.0, 128.0))
        self._cloud_v = float(rng.uniform(0.0, 128.0))
        self._cloud_veil = 0.55
        self._moon_cloud_dim = 1.0
        self._sky_rot = 0.0

        # Stochastic summer breeze gusts
        self._gust_timer = float(rng.uniform(5.5, 12.0))
        self._gust_active = 0.0
        self._gust_dur = 3.5
        self._gust_dir = 1.0
        self._gust_strength = 0.0
        self._wind_x = 0.15
        self._flurry_energy = 0.0

        # Procedural non-repeating camera framing director
        self._cam_mode = "hearth_wide"
        self._cam_mode_t = float(rng.uniform(9.0, 15.0))
        self._cam_az = 0.0
        self._cam_dist = 5.75
        self._cam_yd = 0.0
        self._cam_tx = 0.0
        self._cam_tyd = 0.0
        self._cam_fov = 50.0

        # ---- Wave 3 Coordinated 5-Activity Procedural Storytelling Director ----
        bag_init = list(_PARTY_MODES)
        rng.shuffle(bag_init)
        self._party_mode = bag_init.pop(0)
        self._party_bag = bag_init
        self._party_t = float(rng.uniform(11.0, 14.5))
        self._party_elapsed = 0.0
        self._swimmer = "gemma" if rng.random() < 0.55 else "neon"
        self._craft_count = 2

        # Gemma-chan: smooth world pose + cozy hearth micro-beats
        self._gemma_act = "roast"
        self._gemma_t = float(rng.uniform(7.5, 11.5))
        self._mallow_toast = float(rng.uniform(0.15, 0.45))
        self._stoke_boost = 0.0
        self._stoke_sparked = False
        self._gemma_pos = np.array([-2.02, 0.08, 0.24], F32)
        self._gemma_seated = True
        self._gemma_yaw_cur = 0.50
        self._gemma_pitch_cur = 0.0

        # Neon-chan: smooth world pose + boombox / stargaze micro-beats
        self._neon_act = "sway"
        self._neon_t = float(rng.uniform(8.0, 13.0))
        self._neon_pos = np.array([2.04, 0.08, 0.28], F32)
        self._neon_seated = True
        self._neon_yaw_cur = -0.52
        self._neon_pitch_cur = 0.0
        self._boom_tweak_glow = 0.0

        # Stick-body Claude
        self._claude_act = "dj_bop"
        self._claude_t = float(rng.uniform(7.0, 12.0))
        self._claude_xz = np.array([0.96, -1.00], F32)
        self._claude_yaw_cur = -0.22
        self._sync_initial_party_pose()

        # Musical transition trackers
        self._last_section = ""
        self._last_track_idx = -1
        self._was_drop = False
        self._was_breakdown = False
        self._last_kick_hits = 0
        self._last_snare_hits = 0

        # Smoothed audio envelopes
        self._kick_s = 0.0
        self._snare_s = 0.0
        self._bass_s = 0.0
        self._pad_s = 0.0
        self._lead_s = 0.0
        self._hat_s = 0.0
        self._energy_s = 0.4
        self._fire_flicker = 1.0

    @staticmethod
    def _pack_strands(strands: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Pre-pack catenary wire endpoints & bulb indices for 1 vectorized draw call."""
        all_pts = []
        all_sin_u = []
        all_sidx = []
        seg0 = []
        seg1 = []
        bulb_idx = []
        bulb_col = []
        bulb_ph = []
        off = 0
        for s_idx, pts in enumerate(strands):
            n_p = len(pts)
            u = np.linspace(0.0, 1.0, n_p, dtype=F32)
            all_pts.append(pts)
            all_sin_u.append(np.sin(u * F32(math.pi)))
            all_sidx.append(np.full(n_p, s_idx, F32))
            for k in range(0, n_p - 1, 2):
                seg0.append(off + k)
                seg1.append(off + min(k + 2, n_p - 1))
            for bi in range(1, n_p - 1):
                bulb_idx.append(off + bi)
                bulb_col.append(_BULB_PAL[(s_idx * 3 + bi) % len(_BULB_PAL)])
                bulb_ph.append(s_idx * 2.1 + bi * 1.3)
            off += n_p
        return {
            "pts": np.concatenate(all_pts, axis=0).astype(F32),
            "sin_u": np.concatenate(all_sin_u, axis=0).astype(F32),
            "sidx": np.concatenate(all_sidx, axis=0).astype(F32),
            "seg0": np.asarray(seg0, I32),
            "seg1": np.asarray(seg1, I32),
            "bidx": np.asarray(bulb_idx, I32),
            "bcol": np.asarray(bulb_col, F32),
            "bph": np.asarray(bulb_ph, F32),
        }

    def _respawn_spark(self, idx: int, init_age: float = 0.0, boost: float = 0.0) -> None:
        rng = self.rng
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        r = float(rng.uniform(0.03, 0.34))
        vy = float(rng.uniform(0.82, 1.78)) + boost * 0.65
        vx = math.cos(ang) * float(rng.uniform(0.05, 0.28))
        vz = math.sin(ang) * float(rng.uniform(0.05, 0.28))
        self._spark_pos[idx] = [
            math.cos(ang) * r + vx * init_age,
            0.28 + vy * init_age,
            math.sin(ang) * r + vz * init_age,
        ]
        self._spark_vel[idx] = [vx, vy, vz]
        self._spark_age[idx] = F32(init_age)
        self._spark_life[idx] = F32(rng.uniform(1.6, 3.4))

    def _spawn_spark_burst(self, count: int = 12, boost: float = 1.05) -> None:
        order = np.argsort(self._spark_age)[::-1]
        for idx in order[: min(count, len(order))]:
            self._respawn_spark(int(idx), init_age=0.0, boost=boost)

    def _spawn_meteor(self, twin: bool = False) -> None:
        rng = self.rng
        mx = float(rng.uniform(-0.48, 0.48))
        my = float(rng.uniform(0.24, 0.46))
        vx = float(rng.uniform(-0.55, 0.55))
        if abs(vx) < 0.20:
            vx = 0.30 if mx < 0.0 else -0.30
        vy = -float(rng.uniform(0.18, 0.32))
        life = float(rng.uniform(0.70, 1.15))
        self._meteors.append([v3(mx, my, -1.0), v3(vx, vy, 0.0), 0.0, life])
        if twin and len(self._meteors) < 3:
            self._meteors.append([
                v3(mx + float(rng.uniform(-0.12, 0.12)), my + float(rng.uniform(-0.05, 0.06)), -1.0),
                v3(vx * 0.92, vy * 1.05, 0.0),
                -0.16,
                life * 0.95,
            ])

    # -- lifecycle ---------------------------------------------------------
    def on_enter(self):
        self._held = None

    def on_variant(self):
        self._held = None

    def resize(self, w, h):
        self._held = None
        if self._fb is not None:
            self._fb.resize(max(2, h * 2), max(1, w))

    def on_exit(self):
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._held = None
        self._splats.clear()

    def _var_key(self) -> str:
        return self.variants[self.variant % len(self.variants)]

    def _look(self) -> dict:
        return _LOOKS[self._var_key()]

    def _water_depth_at(self, x: float, z: float, look: dict) -> float:
        """Return 0.0 on dry land -> 1.0 chest-deep in the moonlit lake/pond/surf."""
        if look["has_lake"]:
            z_sh = -3.65 + 0.55 * math.sin(x * 0.28) + 0.22 * math.cos(x * 0.64)
            return max(0.0, min(1.0, (z_sh - z) / 0.85))
        if look["has_ocean"]:
            z_sh = -4.45 + 0.48 * math.sin(x * 0.22) + 0.18 * math.cos(x * 0.55)
            return max(0.0, min(1.0, (z_sh - z) / 0.85))
        rx = 3.15 + 0.24 * math.sin(z * 1.1)
        rz = 1.90 + 0.18 * math.cos(x * 0.95)
        r = math.hypot((x + 1.65) / rx, (z + 5.15) / rz)
        dist_in = (1.0 - r) * 1.90
        return max(0.0, min(1.0, dist_in / 0.80))

    def _party_targets(self, t: float, look: dict):
        """Return target (g_pos3, g_yaw, g_pitch, g_seated, n_pos3, n_yaw, n_pitch, n_seated)."""
        pm = self._party_mode
        if pm == "craft_tea":
            g_p = (-3.44, 0.0, 0.08)
            g_yaw, g_pit, g_seat = 0.44, 0.08, False
            n_p = (2.04, 0.08, 0.28)
            n_yaw, n_pit, n_seat = -0.52, -0.02, True
        elif pm == "party_sparklers":
            g_p = (-1.72, 0.0, 0.84)
            g_yaw, g_pit, g_seat = 0.40, 0.0, False
            n_p = (1.72, 0.0, 0.82)
            n_yaw, n_pit, n_seat = -0.40, 0.0, False
        elif pm == "dance_floor":
            # Playful front/3-4 beat-synced hip-sway dance with crisp snappy pirouettes!
            sw = 0.18 * math.sin(t * 2.4)
            sz = 0.12 * math.cos(t * 2.4)
            hip_yaw = 0.26 * math.sin(t * 2.6)
            spin_phase = (t * 0.14) % 1.0
            twirl_g = (2.0 * math.pi * ((spin_phase - 0.90) / 0.10)) if spin_phase > 0.90 else 0.0
            spin_n = ((t * 0.14 + 0.5) % 1.0)
            twirl_n = (2.0 * math.pi * ((spin_n - 0.90) / 0.10)) if spin_n > 0.90 else 0.0
            g_p = (-1.70 + sw, 0.0, 1.08 + sz)
            g_yaw, g_pit, g_seat = 0.30 + hip_yaw + twirl_g, 0.0, False
            n_p = (1.72 - sw, 0.0, 1.06 - sz)
            n_yaw, n_pit, n_seat = -0.30 - hip_yaw - twirl_n, 0.0, False
        elif pm == "moonlit_swim":
            swim_z0 = -5.45 if look["has_ocean"] else (-4.85 if look["has_lake"] else -5.05)
            sx = -1.65 + 0.62 * math.sin(t * 0.62)
            sz = swim_z0 + 0.28 * math.cos(t * 0.52)
            svx = 0.62 * 0.62 * math.cos(t * 0.62)
            s_yaw = 0.48 * math.sin(math.atan2(svx, 0.45))
            if self._swimmer == "gemma":
                g_p = (sx, -0.95 * 1.26, sz)
                g_yaw, g_pit, g_seat = s_yaw, 0.04, False
                n_p = (1.92, 0.0, 0.78)
                n_yaw, n_pit, n_seat = -0.46, 0.0, False
            else:
                g_p = (1.92, 0.0, 0.78)
                g_yaw, g_pit, g_seat = -0.46, 0.0, False
                n_p = (sx, -0.95 * 1.26, sz)
                n_yaw, n_pit, n_seat = s_yaw, 0.04, False
        else:  # "tea_party"
            g_p = (-2.02, 0.08, 0.24)
            g_yaw = 0.64 if self._gemma_act == "tease" else (0.56 if self._gemma_act == "stoke" else 0.48)
            g_pit = 0.14 if self._gemma_act == "stoke" else (-0.06 if self._gemma_act == "admire" else 0.0)
            g_seat = True
            n_p = (2.04, 0.08, 0.28)
            n_yaw = -0.82 if self._neon_act == "boombox" else (-0.44 if self._neon_act == "stargaze" else -0.52)
            n_pit = -0.20 if self._neon_act == "stargaze" else (0.10 if self._neon_act == "boombox" else 0.0)
            n_seat = True
        return g_p, g_yaw, g_pit, g_seat, n_p, n_yaw, n_pit, n_seat

    def _sync_initial_party_pose(self) -> None:
        look = self._look()
        g_p, g_yaw, g_pit, g_seat, n_p, n_yaw, n_pit, n_seat = self._party_targets(0.0, look)
        self._gemma_pos[:] = v3(g_p)
        self._gemma_yaw_cur = g_yaw
        self._gemma_pitch_cur = g_pit
        self._gemma_seated = g_seat
        self._neon_pos[:] = v3(n_p)
        self._neon_yaw_cur = n_yaw
        self._neon_pitch_cur = n_pit
        self._neon_seated = n_seat
        cm_map = {
            "craft_tea": "craft_focus",
            "moonlit_swim": "lakeside_swim",
            "dance_floor": "dance_floor",
            "party_sparklers": "intimate_hearth",
            "tea_party": "hearth_wide",
        }
        self._cam_mode = cm_map.get(self._party_mode, "hearth_wide")
        t_az, t_dist, t_yd, t_tx, t_tyd, t_fov = _CAM_FRAMINGS[self._cam_mode]
        self._cam_az, self._cam_dist, self._cam_yd = t_az, t_dist, t_yd
        self._cam_tx, self._cam_tyd, self._cam_fov = t_tx, t_tyd, t_fov

    def _pick_next_party_mode(self, prefer: tuple[str, ...] | None = None) -> str:
        rng = self.rng
        if not self._party_bag:
            bag = list(_PARTY_MODES)
            rng.shuffle(bag)
            if bag[0] == self._party_mode and len(bag) > 1:
                bag[0], bag[-1] = bag[-1], bag[0]
            self._party_bag = bag
        if prefer:
            for p in prefer:
                if p in self._party_bag:
                    self._party_bag.remove(p)
                    return p
        return self._party_bag.pop(0)

    @staticmethod
    def _safe_f(val, lo: float = 0.0, hi: float = 1.5, default: float = 0.0) -> float:
        try:
            x = float(val)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(x):
            return default
        return lo if x < lo else hi if x > hi else x

    # -- simulation & procedural party director ----------------------------
    def _step_procedural_director(self, dt: float, telem: Telemetry, look: dict) -> None:
        rng = self.rng
        is_drop = bool(telem.is_drop)
        is_bd = bool(telem.is_breakdown)
        sec = str(getattr(telem, "section", "") or "")
        tr_idx = int(getattr(telem, "track_index", 0) or 0)

        drop_edge = is_drop and not self._was_drop
        bd_edge = is_bd and not self._was_breakdown
        sec_changed = bool(sec) and sec != self._last_section
        track_changed = self._last_track_idx >= 0 and tr_idx != self._last_track_idx

        self._was_drop = is_drop
        self._was_breakdown = is_bd
        if sec:
            self._last_section = sec
        self._last_track_idx = tr_idx

        # 1. Stochastic weather: drifting cloud veils & passing summer breeze gusts
        c_drift = self._cloud_cover_drift.step(dt)
        self._cloud_veil = float(np.clip(0.68 + 0.52 * c_drift, 0.14, 1.32))
        cvx = 0.42 + 0.36 * self._cloud_vx_drift.step(dt)
        cvz = 0.16 + 0.24 * self._cloud_vz_drift.step(dt)
        self._cloud_u = (self._cloud_u + cvx * dt) % 128.0
        self._cloud_v = (self._cloud_v + cvz * dt) % 128.0
        self._sky_rot = (self._sky_rot + 0.0022 * dt) % (2.0 * math.pi)

        base_wind = 0.22 * self._breeze_drift.step(dt)
        if self._gust_active > 0.0:
            self._gust_active = max(0.0, self._gust_active - dt)
            u_g = 1.0 - self._gust_active / max(self._gust_dur, 0.1)
            target_g = math.sin(math.pi * min(1.0, max(0.0, u_g)))
        else:
            target_g = 0.0
            self._gust_timer -= dt * (1.0 + 0.45 * self._pad_s)
            if self._gust_timer <= 0.0:
                self._gust_dur = float(rng.uniform(3.2, 5.8))
                self._gust_active = self._gust_dur
                self._gust_dir = float(rng.choice([-1.0, 1.0]))
                self._gust_timer = float(rng.uniform(9.5, 19.0))
                self._flurry_energy = min(1.4, self._flurry_energy + 1.05)

        self._gust_strength += (target_g - self._gust_strength) * min(1.0, dt * 2.8)
        self._wind_x = base_wind + self._gust_dir * 0.95 * self._gust_strength
        self._flurry_energy = max(0.0, self._flurry_energy - dt * 0.28)
        self._moon_cloud_dim = float(np.clip(1.06 - 0.22 * max(0.0, self._cloud_veil - 0.55), 0.76, 1.06))

        # 2. Wave 3 Coordinated 5-Activity Procedural Vignette Director!
        self._party_t -= dt
        self._party_elapsed += dt
        want_switch = self._party_t <= 0.0
        prefer_modes: tuple[str, ...] | None = None
        if not want_switch and self._party_elapsed >= 5.5:
            if drop_edge and self._party_mode in ("tea_party", "craft_tea"):
                want_switch = True
                prefer_modes = ("dance_floor", "party_sparklers")
            elif bd_edge and self._party_mode in ("dance_floor", "party_sparklers"):
                want_switch = True
                prefer_modes = ("moonlit_swim", "tea_party")

        if want_switch:
            if self._party_mode == "craft_tea":
                self._craft_count = min(4, self._craft_count + 1)
            self._party_mode = self._pick_next_party_mode(prefer=prefer_modes)
            self._party_t = float(rng.uniform(11.0, 15.0))
            self._party_elapsed = 0.0
            if self._party_mode == "moonlit_swim":
                self._swimmer = "neon" if self._swimmer == "gemma" else "gemma"
            elif self._party_mode == "party_sparklers":
                self._spawn_spark_burst(count=14, boost=1.20)
            cam_pools = {
                "craft_tea":       ("craft_focus", "gemma_tent"),
                "moonlit_swim":    ("lakeside_swim",),
                "dance_floor":     ("dance_floor", "hearth_wide"),
                "party_sparklers": ("intimate_hearth", "hearth_wide"),
                "tea_party":       ("hearth_wide", "stargaze_vista", "neon_claude_jam"),
            }
            cpool = cam_pools[self._party_mode]
            self._cam_mode = cpool[int(rng.integers(0, len(cpool)))]
            self._cam_mode_t = float(rng.uniform(9.5, 16.0))

        # 2B. Procedural Camera Framing Director
        self._cam_mode_t -= dt
        if self._cam_mode_t <= 0.0 or bd_edge or drop_edge or track_changed:
            if self._party_mode == "moonlit_swim":
                pool = ("lakeside_swim",)
            elif self._party_mode == "craft_tea":
                pool = ("craft_focus", "gemma_tent", "hearth_wide")
            elif bd_edge:
                pool = ("stargaze_vista", "gemma_tent", "hearth_wide")
            elif drop_edge:
                pool = ("dance_floor", "intimate_hearth", "neon_claude_jam")
            elif track_changed:
                pool = ("neon_claude_jam", "hearth_wide", "gemma_tent")
            else:
                pool = tuple(k for k in _CAM_FRAMINGS if k not in (self._cam_mode, "lakeside_swim"))
            self._cam_mode = pool[int(rng.integers(0, len(pool)))]
            self._cam_mode_t = float(rng.uniform(10.0, 17.5))

        t_az, t_dist, t_yd, t_tx, t_tyd, t_fov = _CAM_FRAMINGS[self._cam_mode]
        az_w = 0.08 * self._cam_az_drift.step(dt)
        r_w = 0.22 * self._cam_r_drift.step(dt)
        y_w = 0.08 * self._cam_y_drift.step(dt)
        ease = min(1.0, dt * 0.95)
        self._cam_az += ((t_az + az_w) - self._cam_az) * ease
        self._cam_dist += ((t_dist + r_w) - self._cam_dist) * ease
        self._cam_yd += ((t_yd + y_w) - self._cam_yd) * ease
        self._cam_tx += (t_tx - self._cam_tx) * ease
        self._cam_tyd += (t_tyd - self._cam_tyd) * ease
        self._cam_fov += (t_fov - self._cam_fov) * ease

        # 3. Gemma-chan Procedural Storytelling State Machine
        self._gemma_t -= dt
        self._stoke_boost = max(0.0, self._stoke_boost - dt * 0.55)
        if self._gemma_act == "roast":
            self._mallow_toast = min(1.0, self._mallow_toast + dt * 0.095)
            if self._mallow_toast >= 0.96:
                self._gemma_act = "admire"
                self._gemma_t = float(rng.uniform(2.6, 3.8))
        elif self._gemma_act == "stoke" and not self._stoke_sparked and self._gemma_t < 1.9:
            self._stoke_sparked = True
            self._stoke_boost = 0.72
            self._spawn_spark_burst(count=15, boost=1.25)

        if self._gemma_t <= 0.0 or (drop_edge and self._gemma_act in ("roast", "admire")):
            if drop_edge:
                self._gemma_act = "clap_vibe"
                self._gemma_t = float(rng.uniform(6.0, 10.5))
            elif self._gemma_act == "admire":
                self._mallow_toast = 0.05
                self._gemma_act = ("tease", "clap_vibe", "stoke")[int(rng.integers(0, 3))]
                self._gemma_t = 2.8 if self._gemma_act == "stoke" else float(rng.uniform(6.5, 11.0))
                self._stoke_sparked = False
            else:
                choices = ["roast", "tease", "clap_vibe", "stoke"]
                if self._gemma_act in choices:
                    choices.remove(self._gemma_act)
                if is_bd and "roast" in choices:
                    self._gemma_act = "roast" if rng.random() < 0.65 else "tease"
                else:
                    self._gemma_act = choices[int(rng.integers(0, len(choices)))]
                if self._gemma_act == "stoke":
                    self._gemma_t = 2.8
                    self._stoke_sparked = False
                elif self._gemma_act == "roast":
                    self._mallow_toast = float(rng.uniform(0.05, 0.25))
                    self._gemma_t = float(rng.uniform(8.5, 13.0))
                else:
                    self._gemma_t = float(rng.uniform(6.5, 11.0))

        # 4. Neon-chan Procedural Storytelling State Machine
        self._neon_t -= dt
        self._boom_tweak_glow = max(0.0, self._boom_tweak_glow - dt * 0.45)
        if track_changed:
            self._neon_act = "boombox"
            self._neon_t = float(rng.uniform(4.8, 7.2))
            self._boom_tweak_glow = 1.0
        elif bd_edge:
            self._neon_act = "stargaze"
            self._neon_t = float(rng.uniform(6.5, 10.5))
            if len(self._meteors) == 0:
                self._spawn_meteor(twin=(rng.random() < 0.45))
        elif self._neon_t <= 0.0 or (drop_edge and self._neon_act == "stargaze"):
            if drop_edge:
                self._neon_act = "cheer" if rng.random() < 0.7 else "sway"
            else:
                choices = [a for a in ("sway", "boombox", "stargaze", "cheer") if a != self._neon_act]
                self._neon_act = choices[int(rng.integers(0, len(choices)))]
            self._neon_t = float(rng.uniform(6.0, 12.0))
            if self._neon_act == "boombox":
                self._boom_tweak_glow = 0.95

        # 5. Stick-Body Claude Procedural Storytelling State Machine
        self._claude_t -= dt
        if bd_edge:
            self._claude_act = "hearth_drift"
            self._claude_t = float(rng.uniform(7.0, 11.0))
        elif drop_edge:
            self._claude_act = "jam_hype"
            self._claude_t = float(rng.uniform(6.5, 10.5))
        elif self._gemma_act == "tease" and self._claude_t < 2.5 and self._claude_act != "chat_gemma":
            self._claude_act = "chat_gemma"
            self._claude_t = float(rng.uniform(5.5, 8.5))
        elif self._claude_t <= 0.0 or sec_changed:
            choices = [a for a in ("dj_bop", "hearth_drift", "jam_hype", "chat_gemma") if a != self._claude_act]
            self._claude_act = choices[int(rng.integers(0, len(choices)))]
            self._claude_t = float(rng.uniform(6.5, 11.5))

        c_targets = {
            "dj_bop":       (0.96, -1.00, -0.22),
            "hearth_drift": (0.86, -0.68, -0.56),
            "jam_hype":     (1.00, -0.92, -0.14),
            "chat_gemma":   (0.90, -0.84, -0.78),
        }
        cx_t, cz_t, cyaw_t = c_targets[self._claude_act]
        ce = min(1.0, dt * 1.4)
        self._claude_xz[0] += F32((cx_t - float(self._claude_xz[0])) * ce)
        self._claude_xz[1] += F32((cz_t - float(self._claude_xz[1])) * ce)
        self._claude_yaw_cur += (cyaw_t - self._claude_yaw_cur) * ce

        # Smoothly glide Gemma & Neon world positions + natural water wading depth!
        g_p, g_yaw_t, g_pit_t, g_seat, n_p, n_yaw_t, n_pit_t, n_seat = self._party_targets(self.t, look)
        move_e = min(1.0, dt * 2.8)
        self._gemma_pos[0] += F32((g_p[0] - float(self._gemma_pos[0])) * move_e)
        self._gemma_pos[2] += F32((g_p[2] - float(self._gemma_pos[2])) * move_e)
        g_wd = self._water_depth_at(float(self._gemma_pos[0]), float(self._gemma_pos[2]), look)
        g_land_y = 0.08 if g_seat else 0.0
        g_y_t = g_land_y * (1.0 - g_wd) + (-0.95 * 1.26) * g_wd
        self._gemma_pos[1] += F32((g_y_t - float(self._gemma_pos[1])) * min(1.0, dt * 5.0))
        self._gemma_seated = g_seat and (math.hypot(float(self._gemma_pos[0]) - g_p[0], float(self._gemma_pos[2]) - g_p[2]) < 0.28)
        if self._party_mode == "dance_floor":
            self._gemma_yaw_cur = g_yaw_t
        else:
            self._gemma_yaw_cur += (g_yaw_t - self._gemma_yaw_cur) * min(1.0, dt * 2.8)
        self._gemma_pitch_cur += (g_pit_t - self._gemma_pitch_cur) * min(1.0, dt * 2.8)

        self._neon_pos[0] += F32((n_p[0] - float(self._neon_pos[0])) * move_e)
        self._neon_pos[2] += F32((n_p[2] - float(self._neon_pos[2])) * move_e)
        n_wd = self._water_depth_at(float(self._neon_pos[0]), float(self._neon_pos[2]), look)
        n_land_y = 0.08 if n_seat else 0.0
        n_y_t = n_land_y * (1.0 - n_wd) + (-0.95 * 1.26) * n_wd
        self._neon_pos[1] += F32((n_y_t - float(self._neon_pos[1])) * min(1.0, dt * 5.0))
        self._neon_seated = n_seat and (math.hypot(float(self._neon_pos[0]) - n_p[0], float(self._neon_pos[2]) - n_p[2]) < 0.28)
        if self._party_mode == "dance_floor":
            self._neon_yaw_cur = n_yaw_t
        else:
            self._neon_yaw_cur += (n_yaw_t - self._neon_yaw_cur) * min(1.0, dt * 2.8)
        self._neon_pitch_cur += (n_pit_t - self._neon_pitch_cur) * min(1.0, dt * 2.8)

    def update(self, dt: float, telem: Telemetry | None = None):
        dt = max(0.0, min(0.15, float(dt))) if math.isfinite(float(dt)) else 1.0 / 30.0
        super().update(dt, telem)
        t = self.t

        if telem is None:
            telem = Telemetry.synthetic(t, self.default_genre)

        kick = self._safe_f(telem.kick_env)
        snare = self._safe_f(telem.snare_env)
        bass = self._safe_f(telem.bass_env)
        pad = self._safe_f(telem.pad_env)
        lead = self._safe_f(telem.lead_env)
        hat = self._safe_f(telem.hat_env)
        energy = self._safe_f(telem.energy, 0.0, 1.5, 0.35)

        a_fast = min(1.0, dt * 15.0)
        a_med = min(1.0, dt * 7.5)
        a_slow = min(1.0, dt * 3.5)
        self._kick_s += (kick - self._kick_s) * a_fast
        self._snare_s += (snare - self._snare_s) * a_fast
        self._bass_s += (bass - self._bass_s) * a_med
        self._pad_s += (pad - self._pad_s) * a_slow
        self._lead_s += (lead - self._lead_s) * a_med
        self._hat_s += (hat - self._hat_s) * a_fast
        self._energy_s += (energy - self._energy_s) * a_slow

        look = self._look()
        if dt > 0.0:
            self._step_procedural_director(dt, telem, look)

        # Organic multi-sine campfire flicker + stoke flare + musical pulse
        wave = (
            0.055 * math.sin(t * 2.1 + 0.3)
            + 0.042 * math.sin(t * 5.7 + 1.4)
            + 0.026 * math.sin(t * 11.3 + 2.7)
            + 0.016 * math.sin(t * 17.9 + 0.8)
        )
        self._fire_flicker = (
            0.98 + wave + 0.24 * self._kick_s + 0.15 * self._bass_s
            + 0.11 * self._snare_s + 0.34 * self._stoke_boost
        )

        # Update spiraling campfire sparks (pushed downwind by passing summer breeze gusts!)
        if dt > 0.0:
            self._spark_age += F32(dt)
            ang_step = self._spark_swirl * F32(dt)
            cs = np.cos(ang_step)
            sn = np.sin(ang_step)
            px = self._spark_pos[:, 0]
            pz = self._spark_pos[:, 2]
            wind_push = F32(self._wind_x * 0.58)
            nx = px * cs - pz * sn + (self._spark_vel[:, 0] + wind_push) * F32(dt)
            nz = px * sn + pz * cs + self._spark_vel[:, 2] * F32(dt)
            ny = self._spark_pos[:, 1] + self._spark_vel[:, 1] * F32(dt * (1.0 + 0.25 * self._kick_s + 0.20 * self._stoke_boost))
            self._spark_pos[:, 0] = nx
            self._spark_pos[:, 1] = ny
            self._spark_pos[:, 2] = nz

            dead = np.flatnonzero(self._spark_age >= self._spark_life)
            for idx in dead:
                self._respawn_spark(int(idx), init_age=0.0, boost=self._kick_s + self._snare_s)

            if (telem.snare_hits != self._last_snare_hits or telem.kick_hits != self._last_kick_hits) and (
                snare > 0.55 or kick > 0.65
            ):
                oldest = int(np.argmax(self._spark_age))
                self._respawn_spark(oldest, init_age=0.0, boost=0.9)
            self._last_kick_hits = int(telem.kick_hits)
            self._last_snare_hits = int(telem.snare_hits)

            ff_target_x = F32(self._wind_x * 0.85 * self._flurry_energy)
            ff_target_y = F32(0.45 * self._flurry_energy)
            self._ff_flurry_off[:, 0] += (ff_target_x - self._ff_flurry_off[:, 0]) * F32(min(1.0, dt * 1.6))
            self._ff_flurry_off[:, 1] += (ff_target_y - self._ff_flurry_off[:, 1]) * F32(min(1.0, dt * 1.4))

        # Stochastic shooting stars & occasional twin meteors
        self._meteor_cd -= dt * (0.55 + look["meteor_rate"] * 1.45 + (0.4 if self._neon_act == "stargaze" else 0.0))
        if self._meteor_cd <= 0.0 and len(self._meteors) < 2:
            self._meteor_cd = float(self.rng.uniform(2.6, 6.4))
            self._spawn_meteor(twin=(self.rng.random() < 0.24))
        keep_m = []
        for m in self._meteors:
            m[2] += dt
            if m[2] < m[3]:
                keep_m.append(m)
        self._meteors = keep_m

    # -- sky, moon, clouds, stars, ridges, water & ground ------------------
    def _render_sky_and_ground(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        mode: str,
        fire_pos: np.ndarray,
        fire_col: np.ndarray,
        claude_pos: np.ndarray,
        claude_col: np.ndarray,
    ) -> None:
        H, W = fb.H, fb.W
        t = self.t
        soft = F32(0.78 if mode == "ascii" else 1.0)
        moon_vis = F32(self._moon_cloud_dim)

        rx, ry, rz = cam.ray_dirs()
        ux, uy, uz = cam.unnorm_rays()
        mdir = look["moon_dir"]
        mx, my, mz = float(mdir[0]), float(mdir[1]), float(mdir[2])

        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        # Horizon-row slicing: ONLY compute sky/Milky Way/clouds/ridges on rows above the horizon!
        sky_row_mask = (uy >= F32(-0.025)).any(axis=1)
        if sky_row_mask.any():
            y_sky_end = int(np.flatnonzero(sky_row_mask)[-1]) + 1
        else:
            y_sky_end = H

        rx_s = rx[:y_sky_end]
        ry_s = ry[:y_sky_end]
        rz_s = rz[:y_sky_end]

        # ---- 1. Sky gradient + moon halo + Milky Way + diagonal moonlight shafts + clouds ----
        cosm = np.clip(rx_s * F32(mx) + ry_s * F32(my) + rz_s * F32(mz), F32(-1.0), F32(1.0))
        cm1 = cosm - F32(1.0)
        g1 = np.exp(cm1 * F32(10.5))
        g2 = np.exp(cm1 * F32(120.0))

        el = np.maximum(ry_s, F32(0.0))
        hz_k = np.exp(-el * F32(4.4))
        sky = look["zenith"] + (look["horizon"] - look["zenith"]) * hz_k[..., None]
        sky += ((F32(0.115) * g1 + F32(0.36) * g2) * soft * moon_vis)[..., None] * look["moon_halo"]

        # Galactic Milky Way diagonal band (brighter when cloud veil clears!)
        dm = rx_s * self._mwn[0] + ry_s * self._mwn[1] + rz_s * self._mwn[2]
        band = np.exp(-np.square(dm * F32(5.4))) * (F32(0.74) + F32(0.26) * np.sin(rx_s * F32(8.5) + ry_s * F32(12.0)))
        mw_clear = F32(np.clip(1.25 - 0.40 * self._cloud_veil, 0.58, 1.28))
        band *= np.minimum(el * F32(5.5), F32(1.0)) * (F32(1.0) - F32(0.68) * np.minimum(F32(1.0), g1 * F32(1.8))) * mw_clear
        sky += (band * soft)[..., None] * look["milky"]

        # Ethereal diagonal silver moonlight shafts fanning gently from the moon (folded in sky pass!)
        beam_u = (rx_s - F32(mx)) * F32(0.84) + (ry_s - F32(my)) * F32(0.54)
        beam_v = -(rx_s - F32(mx)) * F32(0.54) + (ry_s - F32(my)) * F32(0.84)
        s_wave = F32(0.5) + F32(0.5) * np.sin(beam_u * F32(28.0) + F32(t * 0.14))
        shafts = (
            (s_wave * s_wave)
            * np.exp(-np.square(beam_u * F32(3.4)))
            * np.clip(F32(1.0) + beam_v * F32(2.5), F32(0.0), F32(1.0))
            * np.minimum(el * F32(6.0), F32(1.0))
        )
        sky += (shafts * F32(0.056) * soft * moon_vis)[..., None] * look["moon_halo"]

        # Drifting moonlit translucent clouds driven by procedural Drift cover & advection!
        iy = F32(1.0) / np.maximum(ry_s, F32(0.042))
        uc = rx_s * iy * F32(22.0) + F32(self._cloud_u)
        vc = rz_s * iy * F32(22.0) + F32(self._cloud_v)
        ctex = self._cloud_tex
        n1 = ctex[vc.astype(I32) & 127, uc.astype(I32) & 127]
        n2 = ctex[((vc * F32(2.3) + F32(37.0)).astype(I32)) & 127, ((uc * F32(2.3) + F32(71.0)).astype(I32)) & 127]
        c_thresh = F32(0.66 - 0.20 * self._cloud_veil)
        cdens = np.clip((n1 * F32(0.68) + n2 * F32(0.32) - c_thresh) * F32(2.6), F32(0.0), F32(1.0))
        cdens *= np.clip(ry_s * F32(7.5) - F32(0.18), F32(0.0), F32(1.0)) * F32(look["cloud_amt"] * min(1.25, 0.55 + 0.65 * self._cloud_veil))
        ccol = (
            look["cloud_col"]
            + (F32(0.28) * g1 + F32(0.50) * g2)[..., None] * look["moon_col"]
        ) * soft
        sky += (ccol - sky * F32(0.45)) * cdens[..., None]

        fb.rgb[:y_sky_end] = sky
        if y_sky_end < H:
            fb.rgb[y_sky_end:] = look["fog_col"]

        # ---- 2. Twinkling multi-tinted stars + delicate 4-point cross glints on brightest stars ----
        cs_r, sn_r = F32(math.cos(self._sky_rot)), F32(math.sin(self._sky_rot))
        s_x = self._sdir[:, 0] * cs_r - self._sdir[:, 2] * sn_r
        s_z = self._sdir[:, 0] * sn_r + self._sdir[:, 2] * cs_r
        st_pts = cam.pos[None, :] + np.stack((s_x, self._sdir[:, 1], s_z), axis=1) * F32(240.0)
        sx_s, sy_s, _, ok_s = cam.project(st_pts)
        ix_s = np.rint(sx_s - F32(0.5)).astype(I32)
        iy_s = np.rint(sy_s - F32(0.5)).astype(I32)
        vis_s = ok_s & (ix_s >= 0) & (ix_s < W) & (iy_s >= 0) & (iy_s < y_sky_end)
        if vis_s.any():
            si = np.flatnonzero(vis_s)
            px_s, py_s = ix_s[si], iy_s[si]
            above_hor = ry_s[py_s, px_s] > F32(0.015)
            si = si[above_hor]
            px_s, py_s = px_s[above_hor], py_s[above_hor]
            if len(si):
                tw = F32(0.68) + F32(0.32) * np.sin(F32(t) * self._sfreq[si] + self._sph[si])
                att = (F32(1.0) - F32(0.75) * cdens[py_s, px_s]) * np.clip(
                    F32(1.0) - F32(0.82) * g1[py_s, px_s], F32(0.14), F32(1.0)
                )
                mag = self._smag[si] * tw * att * F32(look["star_boost"])
                keep = mag > F32(0.05)
                if keep.any():
                    ki = np.flatnonzero(keep)
                    py_k, px_k = py_s[ki], px_s[ki]
                    sc = self._scol[si[ki]] * mag[ki, None]
                    np.add.at(fb.rgb, (py_k, px_k), sc)
                    bright_st = mag[ki] > F32(0.28)
                    if bright_st.any():
                        fb.matbuf[py_k[bright_st], px_k[bright_st]] = U8(MAT_STAR)
                    # Delicate 4-point twinkling starlight glints on hero stars!
                    hero = mag[ki] > F32(0.95)
                    if hero.any():
                        hi = np.flatnonzero(hero)
                        hy, hx = py_k[hi], px_k[hi]
                        hc = sc[hi] * F32(0.26)
                        m_l = hx > 0
                        if m_l.any():
                            np.add.at(fb.rgb, (hy[m_l], hx[m_l] - 1), hc[m_l])
                        m_r = hx + 1 < W
                        if m_r.any():
                            np.add.at(fb.rgb, (hy[m_r], hx[m_r] + 1), hc[m_r])
                        m_u = hy > 0
                        if m_u.any():
                            np.add.at(fb.rgb, (hy[m_u] - 1, hx[m_u]), hc[m_u])
                        m_d = hy + 1 < y_sky_end
                        if m_d.any():
                            np.add.at(fb.rgb, (hy[m_d] + 1, hx[m_d]), hc[m_d])

        # ---- 3. Shooting stars ----
        for m_dir0, m_vel, m_age, m_life in self._meteors:
            if m_age < 0.0:
                continue
            u0 = m_age / max(m_life, 1e-3)
            fade = math.sin(math.pi * min(1.0, u0))
            d_head = normalize3(m_dir0 + m_vel * F32(u0))
            d_tail = normalize3(m_dir0 + m_vel * F32(max(0.0, u0 - 0.14)))
            p_head = cam.pos + d_head * F32(220.0)
            p_tail = cam.pos + d_tail * F32(220.0)
            draw_line_3d(
                fb, cam, p_tail, p_head,
                _METEOR_COL * F32(0.95 * fade),
                width_px=1.05, mat_id=MAT_STAR, additive=True, glow=0.55,
            )

        # ---- 4. Cratered Full/Gibbous Moon (masked to disc pixels only!) ----
        m_world = cam.pos + mdir * F32(240.0)
        msx, msy, _, mok = cam.project(m_world)
        if bool(mok):
            msxf, msyf = float(msx), float(msy)
            R_px = max(3.2, float(look["moon_radius"]) * float(cam.f))
            x0 = max(0, int(math.floor(msxf - R_px - 1.5)))
            x1 = min(W, int(math.ceil(msxf + R_px + 1.5)))
            y0 = max(0, int(math.floor(msyf - R_px - 1.5)))
            y1 = min(y_sky_end, int(math.ceil(msyf + R_px + 1.5)))
            if x0 < x1 and y0 < y1:
                xs_m = (np.arange(x0, x1, dtype=F32) + F32(0.5) - F32(msxf)) / F32(R_px)
                ys_m = (F32(msyf) - (np.arange(y0, y1, dtype=F32) + F32(0.5))) / F32(R_px)
                mu2 = xs_m[None, :]
                mv2 = ys_m[:, None]
                r2 = mu2 * mu2 + mv2 * mv2
                in_m = r2 <= F32(1.18)
                if in_m.any():
                    my_i, mx_i = np.nonzero(in_m)
                    mu = xs_m[mx_i]
                    mv = ys_m[my_i]
                    r2_v = r2[my_i, mx_i]
                    cov = np.clip((F32(1.0) - np.sqrt(r2_v)) * F32(R_px) + F32(0.5), F32(0.0), F32(1.0))
                    mw = np.sqrt(np.maximum(F32(1.0) - r2_v, F32(0.0)))
                    ca, sa = F32(0.95), F32(0.31)
                    tu = mu * ca - mv * sa
                    tv = mu * sa + mv * ca
                    n_a = self._moon_alb.shape[0]
                    fu = np.clip((tu + F32(1.0)) * F32(0.5 * n_a) - F32(0.5), F32(0.0), F32(n_a - 1.001))
                    fv = np.clip((F32(1.0) - tv) * F32(0.5 * n_a) - F32(0.5), F32(0.0), F32(n_a - 1.001))
                    iu, iv = fu.astype(I32), fv.astype(I32)
                    fu, fv = fu - iu, fv - iv
                    tex = self._moon_alb
                    alb = (
                        (tex[iv, iu] * (F32(1.0) - fu) + tex[iv, iu + 1] * fu) * (F32(1.0) - fv)
                        + (tex[iv + 1, iu] * (F32(1.0) - fu) + tex[iv + 1, iu + 1] * fu) * fv
                    )
                    msun = look["moon_sun"]
                    lit = np.clip((mu * msun[0] + mv * msun[1] + mw * msun[2]) * F32(3.6) + F32(0.18), F32(0.0), F32(1.0))
                    shade = alb * (lit * (F32(0.76) + F32(0.24) * mw) + F32(0.05))
                    mcol = shade[:, None] * look["moon_col"] * F32(1.08) + ((F32(1.0) - lit) * alb)[:, None] * _EARTHSHINE
                    gy_m, gx_m = my_i + y0, mx_i + x0
                    veil = F32(1.0) - cdens[gy_m, gx_m] * F32(0.36)
                    fb.rgb[gy_m, gx_m] = fb.rgb[gy_m, gx_m] * (F32(1.0) - cov[:, None] * F32(0.92)) + mcol * (cov * veil)[:, None]
                    disc_m = cov > F32(0.45)
                    if disc_m.any():
                        fb.matbuf[gy_m[disc_m], gx_m[disc_m]] = U8(MAT_GLOW)

        # ---- 5. Layered Distant Mountain Ridges & Far Pine Treeline (horizon band only!) ----
        rid_rows = (ry_s < F32(0.20)) & (ry_s > F32(-0.025))
        rid_row_any = rid_rows.any(axis=1)
        if rid_row_any.any():
            r_idx_y = np.flatnonzero(rid_row_any)
            yr0, yr1 = int(r_idx_y[0]), int(r_idx_y[-1]) + 1
            rx_r, ry_r, rz_r = rx_s[yr0:yr1], ry_s[yr0:yr1], rz_s[yr0:yr1]
            az_ray = np.arctan2(rx_r, -rz_r)
            rid_idx = (az_ray * F32(512.0 / (2.0 * math.pi))).astype(I32) & 511
            if look["has_ocean"]:
                headland = np.clip((np.abs(az_ray) - F32(0.38)) * F32(1.8), F32(0.0), F32(1.0))
                far_h = self._ridge_far[rid_idx] * headland * F32(0.75)
                near_h = self._ridge_near[rid_idx] * headland * F32(0.55)
            elif look["has_lake"]:
                far_h = self._ridge_far[rid_idx]
                near_h = self._ridge_near[rid_idx]
            else:
                far_h = self._ridge_alp[rid_idx]
                near_h = self._ridge_near[rid_idx] * F32(1.45)

            px_step = F32(1.0 / max(float(cam.f), 1.0))
            far_cov = np.clip((far_h - ry_r) / (px_step * F32(1.3)) + F32(0.5), F32(0.0), F32(1.0)) * (ry_r > F32(-0.02))
            if far_cov.any():
                rim_f = np.exp(-np.square((ry_r - far_h) / (px_step * F32(2.6)))) * (far_h > F32(0.01))
                f_col = look["far_ridge"] + (rim_f * F32(0.055) * (F32(0.4) + g1[yr0:yr1]) * moon_vis)[..., None] * look["moon_halo"]
                fb.rgb[yr0:yr1] = fb.rgb[yr0:yr1] * (F32(1.0) - far_cov[..., None]) + f_col * far_cov[..., None]
                fb.matbuf[yr0:yr1][far_cov > F32(0.55)] = U8(MAT_TERRAIN)

            near_cov = np.clip((near_h - ry_r) / (px_step * F32(1.2)) + F32(0.5), F32(0.0), F32(1.0)) * (ry_r > F32(-0.02))
            if near_cov.any():
                fb.rgb[yr0:yr1] = fb.rgb[yr0:yr1] * (F32(1.0) - near_cov[..., None]) + look["near_ridge"] * near_cov[..., None]
                fb.matbuf[yr0:yr1][near_cov > F32(0.55)] = U8(MAT_FOLIAGE)

        # ---- 6. Analytic 3D Ground Clearing & Organic Moonlit Lake / Ocean Water ----
        g_mask = uy < F32(-1e-4)
        if not g_mask.any():
            return
        gy, gx = np.nonzero(g_mask)
        tg = -cam.pos[1] / uy[gy, gx]
        in_range = (tg > F32(cam.near)) & (tg < F32(180.0))
        if not in_range.any():
            return
        gy, gx, tg = gy[in_range], gx[in_range], tg[in_range]

        wx = cam.pos[0] + tg * ux[gy, gx]
        wz = cam.pos[2] + tg * uz[gy, gx]
        vx = rx[gy, gx]
        vy = ry[gy, gx]
        vz = rz[gy, gx]

        if look["has_lake"]:
            z_shore = F32(-3.65) + F32(0.55) * np.sin(wx * F32(0.28)) + F32(0.22) * np.cos(wx * F32(0.64))
            z_far = F32(-64.0) + F32(4.5) * np.sin(wx * F32(0.11))
            is_water = (wz < z_shore) & (wz > z_far)
        elif look["has_ocean"]:
            z_shore = F32(-4.45) + F32(0.48) * np.sin(wx * F32(0.22)) + F32(0.18) * np.cos(wx * F32(0.55))
            is_water = wz < z_shore
        else:
            pond_rx = F32(3.15) + F32(0.24) * np.sin(wz * F32(1.1))
            pond_rz = F32(1.90) + F32(0.18) * np.cos(wx * F32(0.95))
            pond_r = np.sqrt(((wx + F32(1.65)) / pond_rx) ** 2 + ((wz + F32(5.15)) / pond_rz) ** 2)
            is_water = pond_r < F32(1.0)
            z_shore = wz + np.maximum(F32(0.0), F32(1.0) - pond_r) * F32(1.90)

        out_rgb = np.empty((len(wx), 3), F32)
        out_mat = np.full(len(wx), U8(MAT_TERRAIN), U8)

        # ---- 6A. Organic Shimmering Moonlit Lake / Midnight Ocean Breakers ----
        if is_water.any():
            wi = np.flatnonzero(is_water)
            x_w, z_w, t_w = wx[wi], wz[wi], tg[wi]
            vx_w, vy_w, vz_w = vx[wi], vy[wi], vz[wi]

            lod = np.clip(F32(1.0) / (F32(1.0) + t_w * F32(0.055)), F32(0.16), F32(1.0))
            bass_rip = F32(1.0 + 0.18 * self._bass_s + 0.18 * self._gust_strength)
            # 3 cross-angled swell octaves -> organic 2D diamond wavelets (NO uniform zebra stripes!)
            if look["has_ocean"]:
                swells = (
                    (0.45,  0.10, 0.99, 0.115, 1.85),
                    (0.95, -0.42, 0.91, 0.068, 2.55),
                    (1.95,  0.58, 0.81, 0.042, 3.45),
                )
            else:
                swells = (
                    (0.88,  0.26, 0.96, 0.072, 1.35),
                    (1.75, -0.52, 0.85, 0.050, 2.05),
                    (3.15,  0.64, 0.77, 0.032, 2.85),
                )
            sx_n = np.zeros_like(x_w)
            sz_n = np.zeros_like(x_w)
            amp_scale = lod * bass_rip
            for k, dx_s, dz_s, amp, om in swells:
                ph = F32(k) * (F32(dx_s) * x_w + F32(dz_s) * z_w) + F32(om * t)
                s = np.sin(ph) * (F32(amp) * amp_scale)
                sx_n += s * F32(dx_s)
                sz_n += s * F32(dz_s)

            inv_nlen = F32(1.0) / np.sqrt(sx_n * sx_n + F32(1.0) + sz_n * sz_n)
            nx_w, ny_w, nz_w = sx_n * inv_nlen, inv_nlen, sz_n * inv_nlen

            vn = vx_w * nx_w + vy_w * ny_w + vz_w * nz_w
            two_vn = F32(2.0) * vn
            rx_w = vx_w - two_vn * nx_w
            ry_w = np.maximum(vy_w - two_vn * ny_w, F32(0.005))
            rz_w = vz_w - two_vn * nz_w

            # Fast Fresnel (4th power = 2 multiplies, zero pow() transcendental!)
            f1 = F32(1.0) - np.clip(-vn, F32(0.0), F32(1.0))
            f2 = f1 * f1
            fres = F32(0.08) + F32(0.92) * (f2 * f2)
            # Secluded forest spring pond (pine_meadow) sits under tall pines -> softer, deeper canopy reflection!
            sky_ref_scale = F32(0.42 if (not look["has_lake"] and not look["has_ocean"]) else 1.0)

            ref_sky = (
                look["zenith"] * F32(1.12)
                + (look["horizon"] * F32(1.24) - look["zenith"]) * np.exp(-ry_w * F32(4.0))[:, None]
            ) * sky_ref_scale
            rcosm = np.clip(rx_w * F32(mx) + ry_w * F32(my) + rz_w * F32(mz), F32(-1.0), F32(1.0))
            # Fast azimuth alignment without arctan2! Cross-z of horizontal reflected ray vs moon dir
            h_inv = F32(1.0) / np.sqrt(np.maximum(rx_w * rx_w + rz_w * rz_w, F32(1e-5)))
            m_h_inv = F32(1.0 / math.hypot(mx, mz))
            az_sin = (rx_w * F32(-mz * m_h_inv) - (-rz_w) * F32(mx * m_h_inv)) * h_inv

            # 2D broken organic sparkle facets (x-warped wavelets -> sparkling silver-moon glitter, NOT flat bars!)
            w_noise = self._gnd_tex[
                ((z_w * F32(3.8) + F32(t * 2.4)).astype(I32)) & 127,
                ((x_w * F32(4.4) + F32(t * 1.1)).astype(I32)) & 127,
            ]
            facet_w = np.clip(
                F32(0.5) + F32(0.5) * np.sin(z_w * F32(2.9) + np.sin(x_w * F32(1.35) + F32(t * 0.9)) * F32(1.7) + F32(t * 2.0) + sx_n * F32(12.0)),
                F32(0.0), F32(1.0),
            ) * (F32(0.45) + F32(0.75) * w_noise)
            ripple_gate = np.clip(facet_w * facet_w, F32(0.0), F32(1.0))

            col_shimmer = (
                np.exp(-np.square(az_sin / F32(0.088)))
                * ripple_gate
                * np.clip(F32(1.0) - np.abs(ry_w - F32(my)) * F32(2.4), F32(0.0), F32(1.0))
            )
            rm1 = rcosm - F32(1.0)
            moon_glint = (
                np.exp(rm1 * F32(32.0)) * F32(0.20)
                + np.exp(rm1 * F32(200.0)) * F32(0.70) * (F32(0.28) + F32(0.72) * ripple_gate)
                + col_shimmer * F32(0.52)
            ) * moon_vis
            moon_tint = look["moon_col"] * _MOON_WATER_TINT
            wcol = (
                look["water_deep"] * (F32(1.0) - fres[:, None])
                + ref_sky * fres[:, None]
                + moon_glint[:, None] * moon_tint * (F32(0.44) + F32(0.56) * fres[:, None])
            )

            # Warm dancing orange firelight reflection on the near lake / pond / ocean!
            f_dx = fire_pos[0] - x_w
            f_dy = F32(0.95)
            f_dz = fire_pos[2] - z_w
            f_dist = np.sqrt(f_dx * f_dx + f_dy * f_dy + f_dz * f_dz)
            f_cos = np.clip((rx_w * f_dx + ry_w * f_dy + rz_w * f_dz) / np.maximum(f_dist, F32(0.5)), F32(0.0), F32(1.0))
            # Fast integer powers for f_cos^8 and f_cos^32 (zero pow()!)
            fc2 = f_cos * f_cos
            fc4 = fc2 * fc2
            fc8 = fc4 * fc4
            fc32 = (fc8 * fc8) * (fc8 * fc8)

            fire_att = np.exp(-f_dist * F32(0.082))
            dist_shore = z_shore[wi] - z_w
            f_col_align = np.exp(-np.square((x_w - fire_pos[0]) / F32(2.65))) * np.exp(-np.maximum(dist_shore, F32(0.0)) * F32(0.090))
            rf_wave = np.clip(
                F32(0.5) + F32(0.5) * np.sin(z_w * F32(3.6) - F32(t * 4.0) + np.cos(x_w * F32(1.8)) * F32(1.3) + sx_n * F32(14.0)),
                F32(0.0), F32(1.0),
            )
            rip_flick = rf_wave * rf_wave * (F32(0.55) + F32(0.65) * w_noise)
            fire_ref = (fc8 * F32(0.36) + fc32 * F32(0.82) + f_col_align * (F32(0.22) + F32(0.78) * rip_flick) * F32(0.92)) * fire_att
            wcol += fire_ref[:, None] * fire_col * F32(0.82)

            # Shimmering emerald-gold Hydroponics Dome reflection of the Landed Space Ark!
            ark = self._arks[self._var_key()]
            ark_x = float(ark.dome_center[0])
            ark_z = float(ark.dome_center[2])
            ark_align = np.exp(-np.square((x_w - F32(ark_x)) / F32(3.4)))
            ark_zfade = np.exp(-np.maximum(F32(0.0), z_w - F32(ark_z)) * F32(0.052))
            ark_ref = ark_align * ark_zfade * (F32(0.32) + F32(0.68) * ripple_gate) * F32(0.38 + 0.14 * self._pad_s)
            wcol += ark_ref[:, None] * _ARK_WATER_COL

            if look["has_ocean"]:
                foam = np.zeros_like(x_w)
                lace = self._gnd_tex[
                    ((z_w * F32(6.5) - F32(t * 2.2)).astype(I32)) & 127,
                    ((x_w * F32(5.5)).astype(I32)) & 127,
                ]
                for b_i in range(3):
                    prog = ((t * 0.22 + b_i / 3.0) % 1.0)
                    z_b = F32(0.35 + (1.0 - prog) * 18.0)
                    d_b = dist_shore - z_b + F32(0.45) * np.sin(x_w * F32(0.35 + 0.1 * b_i) + F32(b_i * 2.1))
                    crest = np.exp(-np.square(d_b / F32(0.42))) * F32(0.45 + 0.55 * math.sin(math.pi * prog))
                    trail = (d_b > F32(0.0)) & (d_b < F32(2.6))
                    lacy = trail * np.exp(-np.maximum(d_b, F32(0.0)) * F32(0.9)) * np.clip(
                        (lace - F32(0.44)) * F32(3.2), F32(0.0), F32(1.0)
                    )
                    foam = np.maximum(foam, crest + lacy * F32(0.55))
                swash_z = F32(0.35) + F32(0.28) * np.sin(F32(t * 1.15)) + F32(0.14) * np.sin(x_w * F32(1.4))
                swash = np.exp(-np.square((dist_shore - swash_z) / F32(0.26))) * F32(0.68)
                foam = np.clip(np.maximum(foam, swash), F32(0.0), F32(1.0))
                foam_col = look["moon_col"] * F32(0.64) * moon_vis + fire_col * (fire_att * F32(0.40))[:, None]
                wcol = wcol * (F32(1.0) - foam[:, None] * F32(0.72)) + foam_col * foam[:, None] * F32(0.82)
            else:
                lap = np.exp(-np.square(dist_shore / F32(0.26))) * F32(0.24)
                wcol += lap[:, None] * (look["moon_halo"] * F32(0.30) * moon_vis + fire_col * (fire_att * F32(0.38))[:, None])
                # Soft grassy bank fade for pine_meadow's alpine spring pond!
                if not look["has_lake"]:
                    bank_blend = np.clip(dist_shore * F32(2.4), F32(0.0), F32(1.0))
                    wcol = look["ground_outer"] * F32(0.28) * (F32(1.0) - bank_blend[:, None]) + wcol * bank_blend[:, None]

            out_rgb[wi] = wcol
            out_mat[wi] = U8(MAT_WATER)

        # ---- 6B. Dual-Source Lit 3D Campsite Ground Clearing with Stone-Gap Firelight Rays! ----
        is_gnd = ~is_water
        if is_gnd.any():
            gi = np.flatnonzero(is_gnd)
            x_g, z_g = wx[gi], wz[gi]
            r2_fire = x_g * x_g + z_g * z_g
            r_fire = np.sqrt(r2_fire)

            gtex = self._gnd_tex[
                ((z_g * F32(14.0)).astype(I32)) & 127,
                ((x_g * F32(14.0)).astype(I32)) & 127,
            ]
            gtex2 = self._gnd_tex[
                ((z_g * F32(4.5) + F32(43.0)).astype(I32)) & 127,
                ((x_g * F32(4.5) + F32(19.0)).astype(I32)) & 127,
            ]
            inner_w = np.clip((F32(3.25) - r_fire + (gtex2 - F32(0.5)) * F32(0.95)) * F32(0.62), F32(0.0), F32(1.0))
            albedo = look["ground_outer"] * (F32(1.0) - inner_w[:, None]) + look["ground_inner"] * inner_w[:, None]
            albedo *= (F32(0.76) + F32(0.46) * gtex[:, None])

            if look["has_ocean"]:
                wet = np.clip((F32(1.35) - (z_g - z_shore[gi])) / F32(1.35), F32(0.0), F32(1.0))
                albedo *= (F32(1.0) - wet[:, None] * F32(0.42))

            g_lit = albedo * (look["amb_sky"] * F32(0.70) + look["moon_light"] * F32(max(my, 0.0) * 0.76) * moon_vis)

            # Primary warm flickering campfire point light + dancing radial stone-gap rays!
            dx_f = fire_pos[0] - x_g
            dy_f = fire_pos[1]
            dz_f = fire_pos[2] - z_g
            d2_f = dx_f * dx_f + dy_f * dy_f + dz_f * dz_f
            df = np.sqrt(np.maximum(d2_f, F32(0.15)))
            ndf = dy_f / df

            # Angular stone-gap firelight rays streaming outward past the boulder ring (0.95m .. 4.5m)!
            ang_f = np.arctan2(z_g, x_g)
            sway_ang = F32(0.045 * math.sin(t * 5.2) + 0.03 * self._wind_x)
            ray_bin = (((ang_f + F32(math.pi) + sway_ang) * F32(256.0 / (2.0 * math.pi))).astype(I32)) & 255
            stone_ray = self._stone_ray_lut[ray_bin]
            ray_fade = np.clip((r_fire - F32(0.88)) * F32(2.6), F32(0.0), F32(1.0)) * np.clip((F32(4.6) - r_fire) * F32(0.45), F32(0.0), F32(1.0))
            ring_sh = F32(1.0) - (F32(1.0) - stone_ray) * ray_fade

            att_f = (F32(1.0) / (F32(1.0) + d2_f / F32(11.0))) * np.clip(F32(1.0) - df / F32(14.5), F32(0.0), F32(1.0))
            g_lit += albedo * fire_col * ((F32(0.32) + F32(0.72) * ndf) * att_f * ring_sh * F32(1.38))[:, None]

            # Warm glowing ember ash bed inside the stone ring
            in_pit = np.clip((F32(0.86) - r_fire) / F32(0.22), F32(0.0), F32(1.0))
            if in_pit.any():
                coal_flick = F32(0.82 + 0.25 * self._bass_s + 0.28 * self._stoke_boost) * (F32(0.65) + F32(0.75) * gtex)
                ember_c = _EMBER_BED_COL * coal_flick[:, None]
                g_lit = g_lit * (F32(1.0) - in_pit[:, None] * F32(0.68)) + ember_c * (in_pit * F32(0.92))[:, None]

            # Claude's warm terracotta light pool beneath him
            d2_c = (x_g - claude_pos[0]) ** 2 + (z_g - claude_pos[2]) ** 2 + F32(1.4)
            g_lit += albedo * claude_col * (F32(0.52) / (F32(1.0) + d2_c * F32(1.0 / 2.4)))[:, None]

            # Warm tent lantern spill or beach wet-sand shimmer + tiki torch pools
            if look["has_tent"]:
                d2_t = (x_g - self._tent_door_pos[0]) ** 2 + (z_g - self._tent_door_pos[2]) ** 2 + F32(0.35)
                g_lit += albedo * _TENT_SPILL_COL * (F32(0.92) / (F32(1.0) + d2_t * F32(1.0 / 2.6)))[:, None]
            elif look["has_ocean"]:
                g_lit += (wet * F32(0.20))[:, None] * (look["moon_halo"] * F32(0.46) * moon_vis + fire_col * att_f[:, None] * F32(0.60))
                for tp in self._tiki_posts:
                    d2_tk = (x_g - tp[0]) ** 2 + (z_g - tp[2]) ** 2 + F32(2.2)
                    g_lit += albedo * _TIKI_SPILL_COL * (F32(0.54) / (F32(1.0) + d2_tk * F32(1.0 / 2.8)))[:, None]

            # Ultra-fast static prop contact shadows from 128x128 precomputed LUT!
            sh_lut = self._sh_lut_tent if look["has_tent"] else self._sh_lut_beach
            in_lut = (x_g >= F32(_SH_X0)) & (x_g < F32(_SH_X1)) & (z_g >= F32(_SH_Z0)) & (z_g < F32(_SH_Z1))
            sh = np.ones(len(x_g), F32)
            if in_lut.any():
                li = np.flatnonzero(in_lut)
                ix_l = ((x_g[li] - F32(_SH_X0)) * F32((_SH_N - 1) / (_SH_X1 - _SH_X0))).astype(I32)
                iz_l = ((z_g[li] - F32(_SH_Z0)) * F32((_SH_N - 1) / (_SH_Z1 - _SH_Z0))).astype(I32)
                sh[li] = sh_lut[iz_l, ix_l]

            # Tight-bbox dynamic contact shadows under moving Gemma, Neon & Claude (culls 97% of pixels!)
            dyn_sh = [
                (float(self._claude_xz[0]), float(self._claude_xz[1]), 0.36, 0.32, 0.42),
            ]
            if float(self._gemma_pos[1]) > -0.25:
                dyn_sh.append((float(self._gemma_pos[0]), float(self._gemma_pos[2]), 0.44, 0.40, 0.44))
            if float(self._neon_pos[1]) > -0.25:
                dyn_sh.append((float(self._neon_pos[0]), float(self._neon_pos[2]), 0.44, 0.40, 0.44))
            for cx_s, cz_s, rx_s, rz_s, amp_s in dyn_sh:
                m_s = (np.abs(x_g - F32(cx_s)) < F32(rx_s * 2.5)) & (np.abs(z_g - F32(cz_s)) < F32(rz_s * 2.5))
                if m_s.any():
                    mi = np.flatnonzero(m_s)
                    sh[mi] *= F32(1.0) - F32(amp_s) * np.exp(
                        -(((x_g[mi] - F32(cx_s)) * F32(1.0 / rx_s)) ** 2 + ((z_g[mi] - F32(cz_s)) * F32(1.0 / rz_s)) ** 2)
                    )

            g_lit *= sh[:, None]
            out_rgb[gi] = g_lit
            if not look["has_ocean"]:
                out_mat[gi] = np.where(inner_w < F32(0.35), U8(MAT_FOLIAGE), U8(MAT_TERRAIN))

        mist_t = F32(1.0) - np.exp(-np.square(tg * F32(0.0150)))
        out_rgb += (look["fog_col"] - out_rgb) * mist_t[:, None]

        fb.rgb[gy, gx] = out_rgb
        fb.zbuf[gy, gx] = tg
        fb.matbuf[gy, gx] = out_mat

    # -- 3D forest / palms / grass (precomputed static lighting -> 4x faster!) --
    def _draw_foliage_cloud(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        cloud: dict[str, np.ndarray],
        lit_cache: dict[str, np.ndarray],
        look: dict,
        fire_col: np.ndarray,
        claude_col: np.ndarray,
        wind: float,
        mat_id: int = MAT_FOLIAGE,
        dome: float = 0.30,
    ) -> None:
        pos = cloud["pos"]
        if len(pos) == 0:
            return
        t = self.t
        gust_lean = F32(self._wind_x * 0.65)
        sway = cloud["sway"] * (np.sin(F32(t * 1.25) + cloud["ph"]) * F32(wind) + gust_lean)
        p = pos.copy()
        p[:, 0] += sway
        p[:, 2] += sway * F32(0.42)

        sx, sy, depth, valid = cam.project(p)
        if not valid.any():
            return
        # Early screen-bounds cull BEFORE lighting math!
        rad_all = cam.pixel_radius(cloud["rad"], depth)
        W, H = fb.W, fb.H
        vis = valid & (sx + rad_all >= F32(0.0)) & (sx - rad_all < F32(W)) & (sy + rad_all >= F32(0.0)) & (sy - rad_all < F32(H))
        if not vis.any():
            return
        idx = np.flatnonzero(vis)
        d_v = depth[idx]

        # Ultra-fast linear blend of precomputed ambient, moon, warm fire-bounce & Claude spill!
        lit = (
            lit_cache["amb"][idx]
            + lit_cache["moon"][idx] * F32(self._moon_cloud_dim)
            + lit_cache["fire_w"][idx] * fire_col[None, :]
            + lit_cache["claude_w"][idx] * claude_col[None, :]
        )
        ft = F32(1.0) - np.exp(-np.square(d_v * F32(0.017)))
        lit += (look["fog_col"] - lit) * ft[:, None]

        fb.get_stamper().stamp_discs(fb, sx[idx], sy[idx], d_v, rad_all[idx], lit, mat_id=mat_id, dome=dome)

    # -- 3D props: Ark, unified static camp mesh, tent, boombox EQ, fairy lights --
    def _draw_props(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        telem: Telemetry,
        point_lights: list,
        fire_col: np.ndarray,
        claude_col: np.ndarray,
    ) -> None:
        t = self.t
        vkey = self._var_key()
        mdir = look["moon_dir"]
        lcol = look["moon_light"] * F32(self._moon_cloud_dim)
        asky = look["amb_sky"]
        agnd = look["amb_gnd"]
        fcol = look["fog_col"]
        fire_only = point_lights[:1]
        splats = self._splats

        # 0. Monumental Landed StasisKit Space Ark resting on far moonlit shore/plateau!
        self._arks[vkey].draw(fb, cam, look, t, self._pad_s, self._moon_cloud_dim, splats=splats)

        # 1. ALL static campsite geometry (trunks, boulders, fire logs, sitting logs, firewood,
        #    boombox stump/chassis, craft bench, tea stump/tray, surfboard, tiki posts) in ONE draw call!
        ember_gain = 0.90 + 0.24 * self._bass_s + 0.26 * self._stoke_boost + 0.14 * self._kick_s
        self._static_props[vkey].draw(fb, cam, look, fire_only, ember_gain, self._moon_cloud_dim)

        # 2. Foliage clouds (pines/grass or beach palms) with precomputed fire-bounce & moon-rim!
        if look["has_palms"]:
            self._draw_foliage_cloud(
                fb, cam, self._foliage_clouds[vkey], self._foliage_lit[vkey],
                look, fire_col, claude_col,
                wind=0.95 + 0.45 * self._gust_strength, mat_id=MAT_FOLIAGE, dome=0.26,
            )
            # Vectorized tiki torch flames queued straight into shared SplatCollector!
            tk_pts = self._tiki_tops + np.stack(
                (
                    F32(0.03) * np.sin(F32(t * 7.5) + self._tiki_idx * F32(1.9)) + F32(0.06 * self._wind_x),
                    F32(0.24) + F32(0.035) * np.sin(F32(t * 11.0) + self._tiki_idx),
                    np.zeros(len(self._tiki_idx), F32),
                ),
                axis=1,
            )
            tk_g = F32(0.92 + 0.18 * self._kick_s) + F32(0.16) * np.sin(F32(t * 9.5) + self._tiki_idx * F32(2.3))
            splats.add(tk_pts, 0.30, _TIKI_OUTER_COL[None, :] * (F32(0.50) * tk_g)[:, None], min_px=1.2, max_px=3.6, z_bias=0.0, mat_id=MAT_FLAME)
            splats.add(tk_pts, 0.13, _TIKI_CORE_COL[None, :] * (F32(1.12) * tk_g)[:, None], min_px=0.8, max_px=1.9, z_bias=0.05, mat_id=MAT_FLAME)
        else:
            self._draw_foliage_cloud(
                fb, cam, self._foliage_clouds[vkey], self._foliage_lit[vkey],
                look, fire_col, claude_col,
                wind=0.65 + 0.42 * self._gust_strength, mat_id=MAT_FOLIAGE, dome=0.32,
            )
            self._draw_foliage_cloud(
                fb, cam, self._grass, self._grass_lit[vkey],
                look, fire_col, claude_col,
                wind=0.75 + 0.35 * self._gust_strength, mat_id=MAT_FOLIAGE, dome=0.22,
            )

        # 3. Cozy Glowing Camping Tent (only on lakeside & pine_meadow)
        if look["has_tent"]:
            tv, tt, tc, tem, tm = self._tent_meshes[vkey]
            t_flick = F32(0.92 + 0.08 * math.sin(t * 3.4 + 0.8) + 0.08 * self._pad_s)
            rasterize_triangles(
                fb, cam, tv, tt, tc, mat_ids=tm, light_dir=mdir, light_col=lcol,
                amb_sky=asky, amb_gnd=agnd, point_lights=fire_only,
                fog_col=fcol, fog_dist=42.0, cull_back=False, emissive=tem * t_flick, spec_strength=0.05,
            )
            splats.add(
                self._tent_door_pos, 0.72, _TENT_DOOR_GLOW * F32(0.48 * float(t_flick)),
                min_px=1.8, max_px=7.0, z_bias=0.15, mat_id=MAT_GLOW,
            )

        # 4. Dynamic Boombox details (chrome handle, thumping glowing speaker rings & live VU equalizer bars!)
        draw_line_3d(fb, cam, self._boom_h_p0, self._boom_h_p1, _HANDLE_COL, width_px=1.1, mat_id=MAT_METAL)

        thump = 0.022 * self._kick_s + 0.012 * self._bass_s + 0.012 * self._boom_tweak_glow
        spkr_em = F32(0.95 + 0.55 * self._kick_s + 0.50 * self._boom_tweak_glow)
        sp_pts = self._spkr_glow_base + F32(thump) * self._spkr_fwd[None, :]
        splats.add(sp_pts, 0.085 + thump * 0.6, self._spkr_cols * spkr_em, min_px=0.95, max_px=2.2, z_bias=0.05, mat_id=MAT_GLOW)

        fft = np.asarray(telem.fft_bands, F32).ravel()
        n_fft = len(fft)
        bh = np.empty(5, F32)
        for bi in range(5):
            lv = self._safe_f(fft[min(bi * 3, n_fft - 1)] if n_fft else 0.4, 0.14, 1.0, 0.35)
            bh[bi] = F32(0.035 + 0.20 * lv)
        p1_bars = self._eq_base + bh[:, None] * self._eq_up[None, :]
        draw_line_3d(
            fb, cam, self._eq_base, p1_bars,
            self._eq_cols * F32(0.88 + 0.25 * self._boom_tweak_glow),
            width_px=1.1, mat_id=MAT_GLOW, additive=True, glow=0.14,
        )

        # 5. Festive Warm String Fairy Lights (ALL 4 strands batched in 1 draw_line_3d + SplatCollector!)
        sd = self._strand_data_beach if look["has_palms"] else self._strand_data_forest
        sway_amp = F32(0.09) * np.sin(F32(t * 1.45) + sd["sidx"] * F32(1.4)) + F32(0.16 * self._wind_x)
        sway_s = sway_amp * sd["sin_u"]
        pts = sd["pts"].copy()
        pts[:, 2] += sway_s
        pts[:, 0] += sway_s * F32(0.42)
        draw_line_3d(fb, cam, pts[sd["seg0"]], pts[sd["seg1"]], _WIRE_COL, width_px=0.80, mat_id=MAT_WOOD, alpha=0.62)

        b_pts = pts[sd["bidx"]]
        tw = F32(0.76 + 0.30 * self._hat_s + 0.20 * self._lead_s) + F32(0.28) * np.sin(F32(t * 3.8) + sd["bph"])
        b_cols = sd["bcol"] * tw[:, None]
        splats.add(b_pts, 0.18, b_cols * F32(0.36), min_px=1.1, max_px=3.2, z_bias=0.0, mat_id=MAT_GLOW)
        splats.add(b_pts, 0.075, b_cols * F32(1.10), min_px=0.60, max_px=1.35, z_bias=0.05, mat_id=MAT_GLOW)

        # 6. Cozy Craft Workbench dynamics (+ hanging paper lanterns) & Moonlit Tea Corner!
        self._craft_station.draw(
            fb, cam, look, fire_only, t,
            active=(self._party_mode == "craft_tea"),
            craft_count=self._craft_count,
            wind_x=self._wind_x,
            splats=splats,
        )
        self._tea_corner.draw(
            fb, cam, look, fire_only, t,
            active=(self._party_mode in ("tea_party", "craft_tea")),
            wind_x=self._wind_x,
            splats=splats,
        )

        # 7. Glowing Coal Ember Bed & Hot Timber Log Tips
        csx, csy, cdep, cok = cam.project(self._coal_pos)
        if cok.any():
            ci = np.flatnonzero(cok)
            pulse = F32(0.80 + 0.30 * self._bass_s + 0.25 * self._stoke_boost) + F32(0.24) * np.sin(F32(t * 4.2) + self._coal_ph[ci])
            c_rgb = np.stack(
                [F32(1.12) * pulse, F32(0.35 + 0.16 * self._kick_s) * pulse, F32(0.04) * pulse], axis=-1
            )
            fb.get_stamper().stamp_discs(
                fb, csx[ci], csy[ci], cdep[ci],
                cam.pixel_radius(self._coal_rad[ci], cdep[ci]),
                c_rgb, mat_id=MAT_FLAME, dome=0.25,
            )

        ember_tip_glow = np.array([1.05, 0.40, 0.06], F32) * F32(0.75 * ember_gain)
        splats.add(self._fire_log_tips, 0.15, ember_tip_glow, min_px=0.9, max_px=2.8, z_bias=0.05, mat_id=MAT_FLAME)

    # -- The 3 AI Companions (Reference Gemma-chan, Sleek Neon-chan, Stick-Body Claude!)
    def _draw_companions(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        telem: Telemetry,
        char_lights: list,
        fire_col: np.ndarray,
    ) -> None:
        t = self.t
        mdir = look["moon_dir"]
        pm = self._party_mode
        beat_ph = self._safe_f(telem.beat_phase, 0.0, 1.0, (t * 2.8) % 1.0)
        is_drop = bool(telem.is_drop) or self._energy_s > 0.68
        bob = 0.028 * self._kick_s + 0.015 * math.sin(beat_ph * 2.0 * math.pi)
        sway_h = 0.09 * math.sin(t * 2.1) + 0.12 * self._snare_s + 0.14 * self._wind_x
        splats = self._splats

        blink_g = (t % 4.3) > 4.14
        blink_n = ((t + 1.9) % 5.1) > 4.94

        # ---- 1. Reference-Accurate Gemma-chan (All 5 Procedural Activities!) ----
        g_wd = self._water_depth_at(float(self._gemma_pos[0]), float(self._gemma_pos[2]), look)
        g_swimming = g_wd > 0.35
        g_seated = bool(self._gemma_seated) and not g_swimming
        g_sc = 1.26 if g_swimming else 1.22
        g_hop = 0.0
        if pm == "dance_floor" and not g_swimming:
            g_hop = 0.068 * self._kick_s + 0.048 * abs(math.sin(beat_ph * math.pi))
        elif pm == "party_sparklers" and not g_swimming:
            g_hop = 0.032 * self._kick_s
        elif g_swimming:
            g_hop = 0.045 * math.sin(t * 3.1)

        g_pos = v3(float(self._gemma_pos[0]), float(self._gemma_pos[1]) + g_hop, float(self._gemma_pos[2]))
        g_yaw = self._gemma_yaw_cur + (0.0 if pm == "dance_floor" else 0.045 * math.sin(t * 0.72))
        g_pitch = self._gemma_pitch_cur
        g_roll = (
            0.11 * math.sin(beat_ph * 2.0 * math.pi)
            if pm == "dance_floor"
            else (0.07 * math.sin(t * 4.8) if g_swimming else 0.042 * math.sin(t * 2.3))
        )

        g_act = self._gemma_act
        if blink_g:
            g_expr = "blink"
        elif g_swimming:
            g_expr = "wink" if (int(t * 0.7) % 3) == 1 else "happy"
        elif pm == "craft_tea":
            g_expr = "happy" if (int(t * 0.6) % 2) == 0 else "smug"
        elif pm == "dance_floor":
            g_expr = "hype" if is_drop else "happy"
        elif pm == "party_sparklers":
            g_expr = "hype" if is_drop else "wink"
        elif pm == "moonlit_swim":
            g_expr = "happy"
        elif g_act == "admire":
            g_expr = "happy"
        elif g_act == "tease":
            g_expr = "wink" if (int(t * 0.8) % 3) == 1 else "smug"
        elif g_act == "clap_vibe":
            g_expr = "hype" if is_drop else "happy"
        elif g_act == "stoke":
            g_expr = "talk"
        else:
            g_expr = "happy" if self._lead_s > 0.60 else "smug"

        Rg = _rot_y(g_yaw)
        if g_seated:
            for sx in (-1.0, 1.0):
                knee = g_pos + F32(g_sc) * (Rg @ v3(sx * 0.11, 0.30, 0.28))
                ankle = g_pos + F32(g_sc) * (Rg @ v3(sx * 0.12, 0.04, 0.33))
                shoe = g_pos + F32(g_sc) * (Rg @ v3(sx * 0.12, 0.025, 0.40))
                draw_capsule_3d(
                    fb, cam, knee, ankle, 0.048 * g_sc, GEMMA["tights"], r1=0.040 * g_sc, color_b=GEMMA["tights_sh"],
                    mat_id=MAT_CHAR, light_dir=mdir, point_lights=char_lights, spec=0.08,
                )
                draw_ellipsoid_3d(
                    fb, cam, shoe, (0.054 * g_sc, 0.042 * g_sc, 0.088 * g_sc), GEMMA["shoe"], rot=Rg,
                    mat_id=MAT_CHAR, light_dir=mdir, point_lights=char_lights, spec=0.35,
                )

        show_stick = False
        show_teacup_g = False
        show_sparkler_g = False
        show_glowstick_g = False
        if g_swimming:
            g_arm_l, g_arm_r = "swim", "swim"
        elif pm == "craft_tea":
            g_arm_l, g_arm_r = "craft", "craft"
        elif pm == "dance_floor":
            g_arm_l, g_arm_r = "dance", "dance"
        elif pm == "party_sparklers":
            g_arm_l, g_arm_r = "wave", ("point" if (int(t * 0.8) % 2) == 0 else "cheer")
            show_sparkler_g = True
        elif pm == "moonlit_swim":
            g_arm_l, g_arm_r = "wave", "hip"
        else:
            show_teacup_g = g_seated
            g_arm_l = "tea" if g_seated else "hip"
            if g_act in ("roast", "admire", "stoke") and g_seated:
                show_stick = True
                g_arm_r = (1.15, 0.16, 0.42) if g_act == "admire" else "roast"
            elif g_act == "tease":
                g_arm_r = "point"
            elif g_act == "clap_vibe" and is_drop:
                g_arm_r = "wave"
                show_glowstick_g = True
            else:
                g_arm_r = "warm"

        draw_gemma_3d(
            fb, cam, g_pos, yaw=g_yaw, pitch=g_pitch, roll=g_roll, scale=g_sc,
            outfit=look["gemma_outfit"], expr=g_expr, arm_l=g_arm_l, arm_r=g_arm_r,
            head_bob=bob, hair_sway=sway_h, light_dir=mdir, point_lights=char_lights,
            glowstick=None, t=t, seated=g_seated, backpack=False,
            lod=0,
        )

        if g_swimming:
            draw_swim_ripples(fb, cam, float(g_pos[0]), float(g_pos[2]), t, look["moon_col"], fire_col, splats=splats)

        if show_teacup_g:
            y_off_g = -0.34 if g_seated else 0.0
            hnd_l = g_pos + F32(g_sc) * (Rg @ v3(-0.135, 1.13 + y_off_g + 0.04 * math.sin(t * 2.2), 0.29))
            draw_teacup_in_hand(fb, cam, hnd_l, mdir, char_lights, t, cup_col=(0.98, 0.95, 0.88), splats=splats)

        if show_sparkler_g:
            y_off_g = -0.34 if g_seated else 0.0
            sw_l = 0.10 * math.sin(t * 7.5 - 1.0)
            hnd_l = g_pos + F32(g_sc) * (Rg @ v3(-(0.405 + sw_l), 1.48 + y_off_g, 0.21))
            draw_sparkler_in_hand(fb, cam, hnd_l, Rg, g_sc, t, side=-1, splats=splats)

        if show_stick:
            sw_r = 0.025 * math.sin(t * 2.8)
            if g_act == "admire":
                hand_r = g_pos + F32(g_sc) * (Rg @ v3(0.21, 0.88, 0.34))
                stick_tip = g_pos + F32(g_sc) * (Rg @ v3(0.44, 1.12, 0.56))
            else:
                hand_r = g_pos + F32(g_sc) * (Rg @ v3(0.155, 0.70 + sw_r, 0.42))
                stoke_dip = -0.18 if g_act == "stoke" else 0.0
                m_bob = 0.04 * math.sin(t * 2.8) + 0.025 * self._kick_s
                stick_tip = v3(-0.62, 0.82 + m_bob + stoke_dip, 0.18)
            draw_line_3d(fb, cam, hand_r, stick_tip, _STICK_WOOD_COL, width_px=1.05, mat_id=MAT_WOOD)
            if g_act != "stoke":
                tc_w = float(self._mallow_toast)
                m_col = (
                    _MALLOW_RAW * F32(1.0 - tc_w * 2.0) + _MALLOW_GOLD * F32(tc_w * 2.0)
                    if tc_w < 0.5
                    else _MALLOW_GOLD * F32(2.0 - tc_w * 2.0) + _MALLOW_CARAMEL * F32(tc_w * 2.0 - 1.0)
                )
                draw_ellipsoid_3d(
                    fb, cam, stick_tip, (0.068, 0.058, 0.068), m_col,
                    mat_id=MAT_CHAR, light_dir=mdir, point_lights=char_lights,
                    emissive=_MALLOW_EM, spec=0.12,
                )

        if show_glowstick_g:
            sw_r = 0.10 * math.sin(t * 7.5 + 1.0)
            hand_r = g_pos + F32(g_sc) * (Rg @ v3(0.405 + sw_r, 1.14, 0.21))
            gtip = hand_r + F32(g_sc) * (Rg @ v3(0.08, 0.25, 0.06))
            draw_line_3d(fb, cam, hand_r, gtip, GEMMA["accent"], width_px=1.25, mat_id=MAT_GLOW, additive=True, glow=0.28)
            draw_line_3d(fb, cam, hand_r, gtip, _GLOW_WHITE, width_px=0.65, mat_id=MAT_GLOW, additive=True)

        # ---- 2. Sleek Upgraded Neon-chan (All 5 Procedural Activities!) ----
        n_wd = self._water_depth_at(float(self._neon_pos[0]), float(self._neon_pos[2]), look)
        n_swimming = n_wd > 0.35
        n_seated = bool(self._neon_seated) and not n_swimming
        n_sc = 1.26 if n_swimming else 1.20
        n_hop = 0.0
        if pm == "dance_floor" and not n_swimming:
            n_hop = 0.062 * self._kick_s + 0.044 * abs(math.cos(beat_ph * math.pi))
        elif pm == "party_sparklers" and not n_swimming:
            n_hop = 0.028 * self._kick_s
        elif n_swimming:
            n_hop = 0.045 * math.sin(t * 3.1 + 0.8)

        n_pos = v3(float(self._neon_pos[0]), float(self._neon_pos[1]) + n_hop, float(self._neon_pos[2]))
        n_yaw = self._neon_yaw_cur + (0.0 if pm == "dance_floor" else 0.045 * math.sin(t * 0.65 + 1.4))
        n_pitch = self._neon_pitch_cur
        n_roll = (
            -0.11 * math.sin(beat_ph * 2.0 * math.pi)
            if pm == "dance_floor"
            else (
                -0.07 * math.sin(t * 4.8)
                if n_swimming
                else ((-0.042 * math.sin(t * 2.1 + 0.6)) + (0.07 if self._neon_act == "boombox" and n_seated else 0.0))
            )
        )

        n_act = self._neon_act
        if blink_n:
            n_expr = "blink"
        elif n_swimming:
            n_expr = "happy"
        elif pm == "dance_floor":
            n_expr = "happy" if is_drop else "wink"
        elif pm == "party_sparklers":
            n_expr = "happy"
        elif pm in ("craft_tea", "tea_party"):
            n_expr = "focused" if (n_act == "boombox" and pm == "tea_party") else ("happy" if self._pad_s > 0.45 else "wink")
        elif pm == "moonlit_swim":
            n_expr = "happy"
        else:
            n_expr = "idle"

        Rn = _rot_y(n_yaw)
        if n_seated:
            for sx in (-1.0, 1.0):
                knee = n_pos + F32(n_sc) * (Rn @ v3(sx * 0.12, 0.30, 0.35))
                ankle = n_pos + F32(n_sc) * (Rn @ v3(sx * 0.13, 0.04, 0.42))
                toe = n_pos + F32(n_sc) * (Rn @ v3(sx * 0.13, 0.03, 0.50))
                draw_capsule_3d(
                    fb, cam, knee, ankle, 0.050 * n_sc, NEON["jacket"], r1=0.046 * n_sc, color_b=NEON["outline"],
                    mat_id=MAT_CHAR, light_dir=mdir, point_lights=char_lights, spec=0.25,
                )
                sole = NEON["cyan"] if sx < 0 else NEON["pink"]
                draw_ellipsoid_3d(
                    fb, cam, toe, (0.056 * n_sc, 0.042 * n_sc, 0.090 * n_sc), sole, rot=Rn,
                    mat_id=MAT_GLOW, light_dir=mdir, emissive=0.52, spec=0.0,
                )

        show_teacup_n = False
        show_sparkler_n = False
        show_glowstick_n = False
        if n_swimming:
            n_arm_l, n_arm_r = "swim", "swim"
        elif pm == "dance_floor":
            n_arm_l, n_arm_r = "dance", "dance"
        elif pm == "party_sparklers":
            n_arm_l, n_arm_r = "wave", "wave"
            show_sparkler_n = True
            show_glowstick_n = True
        elif pm == "moonlit_swim":
            n_arm_l, n_arm_r = "wave", "hip"
        elif pm == "craft_tea":
            n_arm_l, n_arm_r = "tea", "hip"
            show_teacup_n = n_seated
        else:
            if n_act == "boombox" and n_seated:
                n_arm_l, n_arm_r = "decks", "hip"
            elif n_act == "stargaze" and n_seated:
                n_arm_l, n_arm_r = "tea", "rest"
                show_teacup_n = True
            else:
                n_arm_l, n_arm_r = "tea", "warm"
                show_teacup_n = n_seated

        draw_neon_3d(
            fb, cam, n_pos, yaw=n_yaw, pitch=n_pitch, roll=n_roll, scale=n_sc,
            outfit=look["neon_outfit"], expr=n_expr, arm_l=n_arm_l, arm_r=n_arm_r,
            head_bob=bob * 0.85, hair_sway=-sway_h * 0.9, light_dir=mdir, point_lights=char_lights,
            glowstick=None,
            t=t, seated=n_seated,
            lod=0,
        )

        if n_swimming:
            draw_swim_ripples(fb, cam, float(n_pos[0]), float(n_pos[2]), t, look["moon_col"], fire_col, splats=splats)

        if show_teacup_n:
            y_off_n = -0.34 if n_seated else 0.0
            hnd_ln = n_pos + F32(n_sc) * (Rn @ v3(-0.135, 1.17 + y_off_n + 0.04 * math.sin(t * 2.2), 0.29))
            draw_teacup_in_hand(fb, cam, hnd_ln, mdir, char_lights, t, cup_col=(0.86, 0.97, 0.95), splats=splats)

        # Crisp balanced cyan glowstick in Neon's left hand & dazzling golden sparkler in her right hand!
        if show_glowstick_n:
            y_off_n = -0.34 if n_seated else 0.0
            sw_ln = 0.10 * math.sin(t * 7.5 - 1.0)
            hnd_ln = n_pos + F32(n_sc) * (Rn @ v3(-(0.405 + sw_ln), 1.52 + y_off_n, 0.21))
            gtip_n = hnd_ln + F32(n_sc) * (Rn @ v3(-0.08, 0.26, 0.06))
            draw_line_3d(fb, cam, hnd_ln, gtip_n, NEON["cyan"], width_px=1.2, mat_id=MAT_GLOW, additive=True, glow=0.25)
            draw_line_3d(fb, cam, hnd_ln, gtip_n, _GLOW_WHITE, width_px=0.60, mat_id=MAT_GLOW, additive=True)

        if show_sparkler_n:
            y_off_n = -0.34 if n_seated else 0.0
            sw_rn = 0.10 * math.sin(t * 7.5 + 1.0)
            hnd_rn = n_pos + F32(n_sc) * (Rn @ v3(0.405 + sw_rn, 1.52 + y_off_n, 0.21))
            draw_sparkler_in_hand(fb, cam, hnd_rn, Rn, n_sc, t, side=+1, splats=splats)

        # ---- 3. Expressive Stick-Body Claude Bopping by the Boombox & Fire! ----
        c_act = self._claude_act
        if pm in ("dance_floor", "party_sparklers"):
            c_act = "jam_hype"
        elif pm == "craft_tea":
            c_act = "chat_gemma"
        elif pm == "tea_party":
            c_act = "hearth_drift"
        hop = (0.075 * self._kick_s + 0.03 * abs(math.sin(beat_ph * math.pi))) if c_act in ("dj_bop", "jam_hype") else 0.02 * self._kick_s
        c_feet = v3(float(self._claude_xz[0]), hop, float(self._claude_xz[1]))
        c_yaw = self._claude_yaw_cur + 0.14 * math.sin(t * 0.9)
        c_roll = 0.08 * math.sin(beat_ph * 2.0 * math.pi) if c_act in ("dj_bop", "jam_hype") else 0.03 * math.sin(t * 1.4)
        c_pulse = min(1.2, 0.45 * self._lead_s + 0.38 * self._pad_s + 0.32 * self._kick_s)

        if c_act == "jam_hype":
            c_arm_l, c_arm_r, c_expr = "wave", "wave", "happy"
        elif c_act == "hearth_drift":
            c_arm_l, c_arm_r, c_expr = (0.95, 0.10, 0.55), (0.95, 0.10, 0.55), "happy"
        elif c_act == "chat_gemma":
            c_arm_l, c_arm_r, c_expr = "wave", "bob", "happy"
        else:
            c_arm_l = "wave" if int(t * 1.2) % 2 == 0 else "bob"
            c_arm_r = "bob" if int(t * 1.2) % 2 == 0 else "wave"
            c_expr = "happy" if (is_drop or self._lead_s > 0.45) else "idle"

        # Claude is self-luminous terracotta -> lod=0 & point_lights=() cuts 40% of his CPU cost cleanly!
        draw_claude_3d(
            fb, cam, c_feet, yaw=c_yaw, roll=c_roll, scale=0.92,
            pulse=c_pulse, energy=0.50 + 0.55 * self._energy_s,
            light_dir=mdir, t=t, visor=False, expr=c_expr,
            stick_body=True, seated=False, arm_l=c_arm_l, arm_r=c_arm_r,
            drumsticks=False, sweat=0.0, point_lights=(),
            lod=0,
        )

    # -- Volumetric 3D campfire flames, smoke, trailing sparks & summer fireflies ---
    def _draw_fire_and_particles(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        mode: str,
    ) -> None:
        t = self.t
        st = fb.get_stamper()
        splats = self._splats
        fsc = F32(look["fire_scale"])
        surge = F32(1.0 + 0.25 * self._kick_s + 0.16 * self._bass_s + 0.15 * self._snare_s + 0.30 * self._stoke_boost)
        flame_h = F32(1.42) * fsc * surge
        wind_lean = F32(self._wind_x * 0.28)

        # 1. Warm volumetric airlight campfire glow around the hearth
        f_mid = v3(float(wind_lean) * 0.35, 0.64 * float(fsc), 0.0)
        halo_gain = F32((0.26 if mode == "ascii" else 0.38) * self._fire_flicker)
        splats.add(f_mid, 1.75 * float(fsc), _FIRE_HALO_COL * halo_gain, min_px=3.0, max_px=15.0, z_bias=-0.35, mat_id=None)

        # 2. Vectorized Multi-Layered Sculptural 3D Flame Tongues (ZERO Python loops!)
        th = flame_h * _FL_HMUL * (F32(0.92) + F32(0.14) * np.sin(F32(t * 5.6) + _FL_PH))
        u = _FL_U
        u2 = u * u
        curl_x = (
            (F32(0.08) + F32(0.24) * u2) * np.sin(F32(t * 6.2) - u * F32(4.8) + _FL_PH)
            + F32(0.07) * u * np.sin(F32(t * 11.4) - u * F32(7.2) + _FL_PH * F32(1.7))
            + (F32(0.06) + wind_lean) * u2
        )
        curl_z = (F32(0.06) + F32(0.16) * u2) * np.cos(F32(t * 5.4) - u * F32(4.2) + _FL_PH * F32(1.3))
        f_pts = np.stack(
            (
                _FL_BX * _FL_INWARD * fsc + curl_x * fsc,
                F32(0.16) + u * th,
                _FL_BZ * _FL_INWARD * fsc + curl_z * fsc,
            ),
            axis=1,
        )
        f_rad = _FL_RAD_BASE * fsc
        mode_gain = F32(0.56 if mode == "ascii" else 0.64)
        f_col = _FL_BASE_COL * mode_gain

        # Crisp opaque/dome inner flame sculpture via fast DiscStamper + glowing additive aura via SplatCollector!
        sx, sy, dep, ok = cam.project(f_pts)
        if ok.any():
            vi = np.flatnonzero(ok)
            rad_px = cam.pixel_radius(f_rad[vi], dep[vi])
            st.stamp_discs(
                fb, sx[vi], sy[vi], dep[vi],
                rad_px * F32(0.86), f_col[vi] * F32(0.92),
                mat_id=MAT_FLAME, alpha=0.82, dome=0.26,
            )
        splats.add(f_pts, f_rad * F32(1.12), f_col * F32(0.76), min_px=1.0, max_px=8.5, z_bias=0.08, mat_id=MAT_FLAME)

        # 3. Vectorized silver-moonlit curling smoke wisps drifting downwind
        u_s = (F32(t * 0.24) + _SMOKE_IDX * _SMOKE_INV_N) % F32(1.0)
        sw_s = F32(0.22) * u_s + F32(0.34) * (u_s * u_s)
        sm_pts = np.stack(
            (
                F32(0.14 + 0.72 * self._wind_x) * u_s + sw_s * np.sin(F32(t * 1.1) - u_s * F32(4.5) + _SMOKE_IDX * F32(0.7)),
                F32(1.48 * float(fsc)) + u_s * F32(2.90),
                F32(-0.10) * u_s + sw_s * F32(0.6) * np.cos(F32(t * 0.9) - u_s * F32(3.8) + _SMOKE_IDX * F32(1.1)),
            ),
            axis=1,
        )
        sm_rad = F32(0.24) + F32(0.52) * u_s
        env_s = np.sin(F32(math.pi) * u_s) * (F32(1.0) - F32(0.5) * u_s)
        warm_s = np.maximum(F32(0.0), F32(1.0) - u_s * F32(2.2))[:, None]
        sm_col = (
            _SMOKE_WARM_C * warm_s
            + look["moon_halo"] * (F32(0.30 * self._moon_cloud_dim) * (F32(1.0) - warm_s))
        ) * (env_s * F32(0.09 if mode == "ascii" else 0.13))[:, None]
        splats.add(sm_pts, sm_rad, sm_col, min_px=1.5, max_px=8.5, z_bias=0.0, mat_id=None)

        # 4. Spiraling Glowing Rising Embers & Sparks WITH warm motion-streak tails!
        u_e = np.clip(self._spark_age / np.maximum(self._spark_life, F32(0.1)), F32(0.0), F32(1.0))
        tw_e = F32(0.72) + F32(0.28) * np.sin(F32(t * 16.0) + self._spark_swirl * F32(5.0))
        fade_e = (F32(1.0) - u_e) * np.sqrt(np.maximum(F32(1.0) - u_e, F32(0.0))) * tw_e
        w1 = np.clip(u_e * F32(2.0), F32(0.0), F32(1.0))[:, None]
        w2 = np.clip((u_e - F32(0.5)) * F32(2.0), F32(0.0), F32(1.0))[:, None]
        sc_e = np.where(u_e[:, None] < F32(0.5), _SPARK_HOT_C * (F32(1.0) - w1) + _SPARK_MID_C * w1, _SPARK_MID_C * (F32(1.0) - w2) + _SPARK_COOL_C * w2)
        sc_e *= fade_e[:, None]
        r_sp = F32(0.048) + F32(0.032) * (F32(1.0) - u_e)
        # Ember heads + glowing streak tails slightly behind upward velocity!
        tail_pos = self._spark_pos - self._spark_vel * F32(0.075)
        splats.add(self._spark_pos, r_sp, sc_e, min_px=0.60, max_px=1.55, z_bias=0.0, mat_id=MAT_GLOW)
        splats.add(tail_pos, r_sp * F32(0.72), sc_e * F32(0.45), min_px=0.45, max_px=1.05, z_bias=0.0, mat_id=MAT_GLOW)

        # 5. Depth-Sorted Golden-Green Summer Fireflies (with gust flurry lift!)
        n_ff = int(look["firefly_n"])
        fpos = self._ff_base[:n_ff] + self._ff_amp[:n_ff] * np.sin(F32(t) * self._ff_freq[:n_ff] + self._ff_ph[:n_ff]) + self._ff_flurry_off[:n_ff]
        fpos[:, 1] = np.maximum(fpos[:, 1], F32(0.22))

        blink_raw = np.maximum(F32(0.0), np.sin(F32(t) * self._ff_blink_fr[:n_ff] + self._ff_blink_ph[:n_ff]))
        blink = F32(0.14 + 0.14 * self._flurry_energy) + F32(0.86) * (blink_raw * blink_raw * blink_raw)
        blink *= F32(0.88 + 0.45 * self._pad_s + 0.35 * self._lead_s + 0.35 * self._flurry_energy)

        vis_ff = blink > F32(0.20)
        if vis_ff.any():
            fi = np.flatnonzero(vis_ff)
            fp_v = fpos[fi]
            bk_v = blink[fi, None]
            fcol = look["firefly_col"][None, :] * bk_v
            splats.add(fp_v, 0.12, fcol * F32(0.35), min_px=0.95, max_px=2.35, z_bias=0.0, mat_id=MAT_GLOW)
            splats.add(fp_v, 0.046, fcol * F32(0.72) + _FF_CORE_TINT * bk_v, min_px=0.50, max_px=1.05, z_bias=0.04, mat_id=MAT_GLOW)

        # 6. Flush ALL batched additive splats across the entire scene in 2-3 vectorized calls!
        splats.flush(fb, cam)

    # -- main render entry -------------------------------------------------
    def render(self, cv, mode: str = "ascii", telem: Telemetry | None = None):
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)
        H, W = max(2, cv.h * 2), max(1, cv.w)
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.resize(H, W)
        fb = self._fb
        look = self._look()
        t = self.t
        self._splats.clear()

        # Non-repeating procedural camera framing around the campfire circle
        base_cam_y = 1.92 if (not look["has_lake"] and not look["has_ocean"]) else 2.12
        base_tgt_y = 1.22 if (not look["has_lake"] and not look["has_ocean"]) else 1.08
        cam_pos = (
            math.sin(self._cam_az) * self._cam_dist,
            base_cam_y + self._cam_yd,
            math.cos(self._cam_az) * self._cam_dist,
        )
        cam = self._cam.update(
            pos=cam_pos,
            target=(self._cam_tx, base_tgt_y + self._cam_tyd, -0.85),
            fov_deg=self._cam_fov,
            roll=0.008 * math.sin(t * 0.42),
            W=W,
            H=H,
        )

        # Dynamic light sources (Warm Flickering Campfire + Claude Terracotta)
        flk = float(self._fire_flicker)
        fire_pos = v3(0.04 * math.sin(t * 6.5) + 0.08 * self._wind_x, 0.72 + 0.08 * self._kick_s, 0.04 * math.cos(t * 5.8))
        fire_col = np.array([1.88, 0.82, 0.24], F32) * F32(flk * look["fire_scale"])
        claude_head_pos = v3(float(self._claude_xz[0]), 1.28, float(self._claude_xz[1]))
        claude_col = np.array([0.88, 0.42, 0.22], F32) * F32(0.78 + 0.45 * self._lead_s + 0.30 * self._pad_s)

        prop_lights = [
            (fire_pos, fire_col, 4.5),
            (claude_head_pos, claude_col * F32(0.70), 2.5),
        ]
        # Warm, flattering campfire glow on Gemma-chan & Neon-chan!
        char_lights = [
            (fire_pos + v3(0.0, 0.22, 0.38), np.array([1.22, 0.58, 0.22], F32) * F32(flk), 4.0),
        ]

        # 1. Sky, cratered moon, clouds, twinkling stars, ridges, organic shimmering water & stone-ray lit ground
        self._render_sky_and_ground(fb, cam, look, mode, fire_pos, fire_col, claude_head_pos, claude_col)

        # 2. 3D Environment Props (Ark + 1-call static campsite mesh + prelit foliage + tent + boombox + fairy lights)
        self._draw_props(fb, cam, look, telem, prop_lights, fire_col, claude_col)

        # 3. Reference-Accurate Gemma-chan, Sleek Neon-chan & Stick-Body Claude!
        self._draw_companions(fb, cam, look, telem, char_lights, fire_col)

        # 4. Volumetric 3D Campfire Flames, Smoke, Trailing Embers, Fireflies + Single Batched Splat Flush!
        self._draw_fire_and_particles(fb, cam, look, mode)

        # 5. StasisKit-grade Post-Processing (distance mist already baked cleanly into ground, water, foliage & props!)
        rgb = add_bloom(
            fb.rgb,
            threshold=0.62,
            strength=0.40 if mode == "blocks" else 0.27,
            radius=2,
        )
        rgb = tonemap_soft(rgb, exposure=1.10)
        rgb = apply_vignette(rgb, strength=0.22)
        fb.rgb[:] = rgb

        # 6. Semantic StasisKit-grade ASCII / Half-Block Blit + Temporal Hysteresis
        self._held = blit_semantic(
            cv,
            fb,
            mode=mode,
            held=self._held,
            edge_strength=0.28,
            gamma=0.90,
            floor=0.055,
            bgfill=0.32,
        )
        self.draw_overlay(cv, telem)
