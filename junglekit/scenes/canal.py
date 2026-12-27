# SPDX-License-Identifier: AGPL-3.0-or-later
"""Neon Canal · 03:00 — audio-reactive 3D midnight canal in the rain.

Glides endlessly down a narrow, rain-slick canal lined with dark brick warehouses,
arched stone bridges with hanging amber lanterns, cantilevered cyan/magenta neon
signs pulsing to the 16-band FFT, a drifting lantern skiff ahead, and real-time
rippling reflections across the dark canal water.

Three atmospheric variants (press `v` / `V`):
  - midnight_canal : 03:00 Neon Canal  — indigo rain, cyan & magenta signs, amber lanterns
  - harbour_fog    : Jade Harbour Fog  — misty teal-slate night, jade & sodium pier lights
  - violet_arcade  : Violet Arcade     — deep plum-black rain, hot coral, violet & ice-blue neon
"""

from __future__ import annotations

import math

import numpy as np

from ..telemetry import Telemetry
from ..util import clamp
from ._gfx3d import (
    F32,
    I32,
    MAT_FLAME,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_SKY,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WATER,
    MAT_WOOD,
    U8,
    Camera3D,
    FrameBuffer3D,
    add_bloom,
    apply_height_fog,
    apply_vignette,
    blit_semantic,
    draw_line_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    tonemap_soft,
)
from .base import Scene

_SEG_LEN = 26.0
_NUM_SEGS = 4
_HALF_W = 5.4
_LIGHT_DIR = normalize3((0.18, 0.84, 0.51))


def _safe_f(val, default: float = 0.0, lo: float = -1e6, hi: float = 1e6) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return lo if x < lo else (hi if x > hi else x)


LOOKS = {
    "midnight_canal": {
        "sky_top": hex_rgb("#050816"),
        "sky_mid": hex_rgb("#0d1530"),
        "sky_hor": hex_rgb("#1c2246"),
        "moon_col": hex_rgb("#a8d8ff"),
        "city_col": hex_rgb("#0b1024"),
        "quay_col": hex_rgb("#182034"),
        "coping_col": hex_rgb("#2a3550"),
        "wall_a": hex_rgb("#161b2e"),
        "wall_b": hex_rgb("#1e2036"),
        "wall_c": hex_rgb("#141a28"),
        "roof_col": hex_rgb("#0f1322"),
        "bridge_col": hex_rgb("#242a40"),
        "rail_col": hex_rgb("#141928"),
        "win_warm": hex_rgb("#ffbe66"),
        "win_cool": hex_rgb("#54e4ff"),
        "lantern_col": hex_rgb("#ffaa44"),
        "neons": (
            hex_rgb("#24f0ff"),
            hex_rgb("#ff3cc8"),
            hex_rgb("#3dffb8"),
            hex_rgb("#ffb848"),
        ),
        "water_base": hex_rgb("#050a18"),
        "fog_col": hex_rgb("#121a36"),
        "fog_density": 0.018,
        "fog_far": 96.0,
        "rain_col": hex_rgb("#88c8ff"),
        "amb_sky": (0.20, 0.26, 0.42),
        "amb_gnd": (0.08, 0.10, 0.18),
        "light_col": (0.72, 0.80, 1.00),
        "exposure": 1.12,
        "vignette": 0.28,
        "bloom_thr": 0.66,
        "bloom_str": 0.34,
    },
    "harbour_fog": {
        "sky_top": hex_rgb("#041016"),
        "sky_mid": hex_rgb("#0b222a"),
        "sky_hor": hex_rgb("#183c42"),
        "moon_col": hex_rgb("#b8ffe4"),
        "city_col": hex_rgb("#0a1b22"),
        "quay_col": hex_rgb("#17282e"),
        "coping_col": hex_rgb("#284046"),
        "wall_a": hex_rgb("#14242b"),
        "wall_b": hex_rgb("#1a2b30"),
        "wall_c": hex_rgb("#111f26"),
        "roof_col": hex_rgb("#0c181d"),
        "bridge_col": hex_rgb("#21343a"),
        "rail_col": hex_rgb("#101e22"),
        "win_warm": hex_rgb("#ffcc70"),
        "win_cool": hex_rgb("#4affc8"),
        "lantern_col": hex_rgb("#ffbe55"),
        "neons": (
            hex_rgb("#36ffc4"),
            hex_rgb("#ffaa40"),
            hex_rgb("#44dcff"),
            hex_rgb("#a8ff60"),
        ),
        "water_base": hex_rgb("#041015"),
        "fog_col": hex_rgb("#143038"),
        "fog_density": 0.028,
        "fog_far": 82.0,
        "rain_col": hex_rgb("#8ef0dc"),
        "amb_sky": (0.18, 0.32, 0.36),
        "amb_gnd": (0.07, 0.13, 0.15),
        "light_col": (0.70, 0.96, 0.90),
        "exposure": 1.10,
        "vignette": 0.26,
        "bloom_thr": 0.64,
        "bloom_str": 0.36,
    },
    "violet_arcade": {
        "sky_top": hex_rgb("#0c0518"),
        "sky_mid": hex_rgb("#1c0d34"),
        "sky_hor": hex_rgb("#34184e"),
        "moon_col": hex_rgb("#f0b8ff"),
        "city_col": hex_rgb("#150b28"),
        "quay_col": hex_rgb("#221636"),
        "coping_col": hex_rgb("#382654"),
        "wall_a": hex_rgb("#1c1330"),
        "wall_b": hex_rgb("#26173a"),
        "wall_c": hex_rgb("#161028"),
        "roof_col": hex_rgb("#110a20"),
        "bridge_col": hex_rgb("#2e1e46"),
        "rail_col": hex_rgb("#180f28"),
        "win_warm": hex_rgb("#ff8a66"),
        "win_cool": hex_rgb("#9c78ff"),
        "lantern_col": hex_rgb("#ff7654"),
        "neons": (
            hex_rgb("#ff4498"),
            hex_rgb("#7864ff"),
            hex_rgb("#28ecff"),
            hex_rgb("#ff8c44"),
        ),
        "water_base": hex_rgb("#0a0516"),
        "fog_col": hex_rgb("#24123c"),
        "fog_density": 0.020,
        "fog_far": 92.0,
        "rain_col": hex_rgb("#cfa0ff"),
        "amb_sky": (0.28, 0.18, 0.42),
        "amb_gnd": (0.12, 0.08, 0.18),
        "light_col": (0.94, 0.72, 1.00),
        "exposure": 1.15,
        "vignette": 0.30,
        "bloom_thr": 0.62,
        "bloom_str": 0.38,
    },
}


class _MeshBuilder:
    """Lightweight collector for batched triangles with per-triangle attributes."""

    __slots__ = ("verts", "tris", "cols", "mats", "emis", "sign_ids", "_vcount")

    def __init__(self) -> None:
        self.verts: list[tuple[float, float, float]] = []
        self.tris: list[tuple[int, int, int]] = []
        self.cols: list[tuple[float, float, float]] = []
        self.mats: list[int] = []
        self.emis: list[float] = []
        self.sign_ids: list[int] = []  # -1 = static, >=0 = FFT band index
        self._vcount = 0

    def add_quad(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        col,
        mat: int = MAT_TERRAIN,
        emissive: float = 0.0,
        sign_id: int = -1,
    ) -> None:
        i0 = self._vcount
        self.verts.extend((p0, p1, p2, p3))
        self._vcount += 4
        c = (float(col[0]), float(col[1]), float(col[2]))
        self.tris.append((i0, i0 + 1, i0 + 2))
        self.tris.append((i0, i0 + 2, i0 + 3))
        self.cols.extend((c, c))
        self.mats.extend((mat, mat))
        self.emis.extend((emissive, emissive))
        self.sign_ids.extend((sign_id, sign_id))

    def add_box(
        self,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
        col,
        mat: int = MAT_TERRAIN,
        emissive: float = 0.0,
        sign_id: int = -1,
        faces: str = "front,back,left,right,top",
    ) -> None:
        # z0 is near (+Z), z1 is far (-Z) when z0 > z1; normalize
        xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
        ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
        za, zb = (z0, z1) if z0 <= z1 else (z1, z0)
        # Front (+Z = zb), Back (-Z = za), Left (-X = xa), Right (+X = xb), Top (+Y = yb)
        if "front" in faces:
            self.add_quad((xa, ya, zb), (xb, ya, zb), (xb, yb, zb), (xa, yb, zb), col, mat, emissive, sign_id)
        if "back" in faces:
            self.add_quad((xb, ya, za), (xa, ya, za), (xa, yb, za), (xb, yb, za), col, mat, emissive, sign_id)
        if "left" in faces:
            self.add_quad((xa, ya, za), (xa, ya, zb), (xa, yb, zb), (xa, yb, za), col, mat, emissive, sign_id)
        if "right" in faces:
            self.add_quad((xb, ya, zb), (xb, ya, za), (xb, yb, za), (xb, yb, zb), col, mat, emissive, sign_id)
        if "top" in faces:
            self.add_quad((xa, yb, zb), (xb, yb, zb), (xb, yb, za), (xa, yb, za), col, mat, emissive, sign_id)

    def build(self) -> dict[str, np.ndarray]:
        return {
            "verts": np.asarray(self.verts, F32),
            "tris": np.asarray(self.tris, I32),
            "cols": np.asarray(self.cols, F32),
            "mats": np.asarray(self.mats, U8),
            "emis": np.asarray(self.emis, F32),
            "sign_ids": np.asarray(self.sign_ids, I32),
        }


def _build_segment_template(look: dict, variant_idx: int) -> tuple[dict[str, np.ndarray], list[tuple[float, float, float, int]]]:
    """Build one repeating 26-unit canal segment covering z in [0, -_SEG_LEN].

    Returns (mesh_dict, lantern_and_sign_glows) where each glow is (x, y, z, color_slot).
    color_slot: -1 for bridge lantern, 0..3 for neon palette index.
    """
    mb = _MeshBuilder()
    glows: list[tuple[float, float, float, int]] = []
    neons = look["neons"]
    hw = _HALF_W

    # 1. Left & right stone quay walls + top coping ledge
    mb.add_box(-hw - 1.4, -0.2, 0.0, -hw, 1.55, -_SEG_LEN, look["quay_col"], MAT_ROAD, faces="right,top")
    mb.add_box(hw, -0.2, 0.0, hw + 1.4, 1.55, -_SEG_LEN, look["quay_col"], MAT_ROAD, faces="left,top")
    mb.add_box(-hw - 0.55, 1.55, 0.0, -hw + 0.08, 1.78, -_SEG_LEN, look["coping_col"], MAT_TERRAIN, faces="right,top")
    mb.add_box(hw - 0.08, 1.55, 0.0, hw + 0.55, 1.78, -_SEG_LEN, look["coping_col"], MAT_TERRAIN, faces="left,top")

    # Mooring bollards along both quays
    for bz in (-4.5, -13.0, -21.5):
        mb.add_box(-hw + 0.10, 1.78, bz + 0.22, -hw + 0.36, 2.38, bz - 0.22, look["rail_col"], MAT_METAL, faces="front,right,top")
        mb.add_box(hw - 0.36, 1.78, bz + 0.22, hw - 0.10, 2.38, bz - 0.22, look["rail_col"], MAT_METAL, faces="front,left,top")

    # 2. Canal-side warehouses & shophouses (3 bays per side)
    wall_cols = (look["wall_a"], look["wall_b"], look["wall_c"])
    left_specs = (
        (-0.4, -8.8, 8.2 + (variant_idx % 2) * 1.1, 0),
        (-9.1, -17.4, 10.4 - (variant_idx % 2) * 0.8, 1),
        (-17.7, -25.6, 7.6 + (variant_idx == 2) * 1.6, 2),
    )
    right_specs = (
        (-0.5, -8.5, 9.5 - (variant_idx == 1) * 1.0, 1),
        (-8.8, -17.6, 7.8 + (variant_idx == 2) * 1.5, 2),
        (-17.9, -25.5, 10.8 - (variant_idx == 0) * 0.7, 0),
    )

    for side, specs in ((-1, left_specs), (1, right_specs)):
        for bi, (z_near, z_far, bh, wi) in enumerate(specs):
            bx0 = side * (hw + 0.65)
            bx1 = side * (hw + 5.6)
            wcol = wall_cols[(wi + variant_idx) % 3]
            inner_face = "right,front,top" if side < 0 else "left,front,top"
            mb.add_box(bx0, 1.75, z_near, bx1, bh, z_far, wcol, MAT_TERRAIN, faces=inner_face)
            # Dark cornice trim near roof
            mb.add_box(bx0 - side * 0.12, bh - 0.32, z_near + 0.08, bx0 + side * 0.45, bh + 0.08, z_far - 0.08, look["roof_col"], MAT_METAL, faces=inner_face)

            # Lit canal-facing windows (2 rows x 2 cols per warehouse)
            wx = side * (hw + 0.59)
            z_span = z_near - z_far
            for row in range(2):
                wy0 = 3.0 + row * 2.35
                if wy0 + 1.15 > bh - 0.5:
                    continue
                for col_i in range(2):
                    wz0 = z_near - z_span * (0.22 + col_i * 0.44)
                    wz1 = wz0 - 1.35
                    # Deterministic pattern of warm, cool, or dark windows
                    h_key = (bi * 7 + row * 5 + col_i * 3 + (side + 2) + variant_idx) % 5
                    if h_key == 0:
                        continue
                    w_col = look["win_warm"] if h_key in (1, 2, 4) else look["win_cool"]
                    em = 0.68 if h_key in (1, 3) else 0.42
                    if side < 0:
                        mb.add_quad((wx, wy0, wz0), (wx, wy0, wz1), (wx, wy0 + 1.10, wz1), (wx, wy0 + 1.10, wz0), w_col, MAT_GLOW, emissive=em)
                    else:
                        mb.add_quad((wx, wy0, wz1), (wx, wy0, wz0), (wx, wy0 + 1.10, wz0), (wx, wy0 + 1.10, wz1), w_col, MAT_GLOW, emissive=em)

    # 3. Cantilevered Neon Signs jutting out over the canal (4 per segment)
    sign_defs = (
        # (side, z_center, y_bot, y_top, x_reach, z_half, neon_slot, band_idx)
        (-1, -5.8, 3.3, 6.9, 1.35, 0.24, (0 + variant_idx) % 4, 2),
        (1, -9.8, 4.0, 5.4, 1.75, 0.22, (1 + variant_idx) % 4, 5),
        (-1, -18.8, 3.6, 5.0, 1.65, 0.22, (2 + variant_idx) % 4, 9),
        (1, -21.8, 3.1, 6.7, 1.30, 0.24, (3 + variant_idx) % 4, 12),
    )
    for side, sz, sy0, sy1, reach, z_half, n_slot, band_idx in sign_defs:
        ncol = neons[n_slot]
        x_wall = side * (hw + 0.65)
        x_tip = side * (hw + 0.65 - reach)
        # Mounting bracket strut
        mb.add_box(x_wall, sy1 - 0.22, sz + 0.08, x_tip, sy1 - 0.06, sz - 0.08, look["rail_col"], MAT_METAL, faces="front,top")
        # Neon sign box (front face toward camera + inner face toward canal)
        x_inner = side * (hw + 0.45 - reach)
        x_outer = side * (hw + 0.45 - reach * 0.22)
        mb.add_box(
            x_inner, sy0, sz + z_half,
            x_outer, sy1, sz - z_half,
            ncol, MAT_GLOW, emissive=1.18, sign_id=band_idx,
            faces="front,left,right",
        )
        glows.append((0.5 * (x_inner + x_outer), 0.5 * (sy0 + sy1), sz + z_half + 0.15, n_slot))

    # 4. Arched Stone & Iron Canal Bridge at z = -14.5
    bz_n, bz_f = -13.2, -15.8
    arch_n = 7
    arch_xs = np.linspace(-hw - 0.2, hw + 0.2, arch_n + 1)
    for i in range(arch_n):
        xa, xb = float(arch_xs[i]), float(arch_xs[i + 1])
        # Parabolic arch underside rising from y=1.65 at banks to y=3.75 at center
        ya = 1.65 + 2.10 * (1.0 - (xa / (hw + 0.2)) ** 2)
        yb = 1.65 + 2.10 * (1.0 - (xb / (hw + 0.2)) ** 2)
        y_deck = 4.35
        # Front face (+Z) of arch spandrel
        mb.add_quad((xa, ya, bz_n), (xb, yb, bz_n), (xb, y_deck, bz_n), (xa, y_deck, bz_n), look["bridge_col"], MAT_ROAD)
        # Arch underside soffit (visible as camera approaches underneath!)
        mb.add_quad((xa, ya, bz_f), (xb, yb, bz_f), (xb, yb, bz_n), (xa, ya, bz_n), look["quay_col"], MAT_ROAD)
    # Bridge parapet railing & top rail
    mb.add_box(-hw - 0.4, 4.35, bz_n + 0.06, hw + 0.4, 4.72, bz_n - 0.22, look["coping_col"], MAT_TERRAIN, faces="front,top")
    mb.add_box(-hw - 0.4, 5.10, bz_n + 0.05, hw + 0.4, 5.24, bz_n - 0.12, look["rail_col"], MAT_METAL, faces="front,top")
    # Hanging amber bridge lantern at keystone (x = 0, y = 3.25)
    mb.add_box(-0.04, 3.45, bz_n + 0.12, 0.04, 3.85, bz_n + 0.04, look["rail_col"], MAT_METAL, faces="front")
    mb.add_box(-0.22, 3.00, bz_n + 0.28, 0.22, 3.48, bz_n - 0.12, look["lantern_col"], MAT_FLAME, emissive=1.45, faces="front,left,right")
    glows.append((0.0, 3.24, bz_n + 0.30, -1))

    return mb.build(), glows


def _build_boat_mesh(look: dict) -> dict[str, np.ndarray]:
    """Small wooden lantern skiff centred at local origin (bow at -Z, stern at +Z)."""
    mb = _MeshBuilder()
    wood_dark = hex_rgb("#2e1e18")
    wood_trim = hex_rgb("#4c3326")
    # Pointed bow (-Z) and tapered stern (+Z)
    # Hull sides
    mb.add_quad((-0.78, 0.05, 1.35), (-0.88, 0.56, 1.35), (-0.65, 0.62, -0.75), (-0.52, 0.08, -0.75), wood_dark, MAT_WOOD)
    mb.add_quad((0.52, 0.08, -0.75), (0.65, 0.62, -0.75), (0.88, 0.56, 1.35), (0.78, 0.05, 1.35), wood_dark, MAT_WOOD)
    # Bow wedge
    mb.add_quad((-0.52, 0.08, -0.75), (-0.65, 0.62, -0.75), (0.0, 0.72, -1.95), (0.0, 0.16, -1.80), wood_trim, MAT_WOOD)
    mb.add_quad((0.0, 0.16, -1.80), (0.0, 0.72, -1.95), (0.65, 0.62, -0.75), (0.52, 0.08, -0.75), wood_trim, MAT_WOOD)
    # Stern transom & seat plank
    mb.add_quad((-0.78, 0.05, 1.35), (0.78, 0.05, 1.35), (0.88, 0.56, 1.35), (-0.88, 0.56, 1.35), wood_trim, MAT_WOOD)
    mb.add_box(-0.76, 0.42, 0.55, 0.76, 0.50, 0.15, wood_trim, MAT_WOOD, faces="front,top")
    mb.add_box(-0.62, 0.44, -0.35, 0.62, 0.52, -0.70, wood_trim, MAT_WOOD, faces="front,top")
    # Bow lantern post + warm glowing lantern
    mb.add_box(-0.04, 0.65, -1.62, 0.04, 1.48, -1.70, look["rail_col"], MAT_METAL, faces="front,left,right")
    mb.add_box(-0.16, 1.24, -1.52, 0.16, 1.56, -1.82, look["lantern_col"], MAT_FLAME, emissive=1.55, faces="front,left,right,top")
    return mb.build()


class CanalScene(Scene):
    """Audio-reactive 3D midnight canal in the rain with neon reflections & lantern skiff."""

    key = "canal"
    title = "Neon Canal · 03:00"
    subtitle = "rain-slick midnight canal, pulsing neon signs & drifting lantern skiff"
    default_genre = "drill"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.24
    gamma = 0.92
    floor = 0.045
    edges = False
    variants = ("midnight_canal", "harbour_fog", "violet_arcade")
    variant_labels = (
        "03:00 Neon Canal",
        "Jade Harbour Fog",
        "Violet Arcade",
    )

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        if self.rng is None:
            self.rng = np.random.default_rng(300)
        rng = self.rng

        self._fb: FrameBuffer3D | None = None
        self._held = None
        self._cam = Camera3D(pos=(0.0, 2.05, 0.0), target=(0.0, 2.15, -18.0), fov_deg=56.0, W=140, H=88)

        # Smooth audio envelopes
        self._kick_s = 0.0
        self._snare_s = 0.0
        self._bass_s = 0.0
        self._energy_s = 0.35
        self._lead_s = 0.0
        self._grit_s = 0.25
        self._fft_s = np.zeros(16, F32)

        # Seamless infinite canal scroll
        self._scroll = 0.0
        self._scroll_total = 0.0

        # Pre-built segment & boat templates per variant (built lazily on first use)
        self._templates: dict[int, tuple[dict[str, np.ndarray], list[tuple[float, float, float, int]]]] = {}
        self._boat_meshes: dict[int, dict[str, np.ndarray]] = {}

        # Distant skyline silhouette towers (normalized x in [-1, 1], height, width, win_color_slot)
        n_towers = 14
        self._skyline = np.stack([
            np.linspace(-0.85, 0.85, n_towers, dtype=F32) + rng.uniform(-0.04, 0.04, n_towers).astype(F32),
            rng.uniform(0.08, 0.24, n_towers).astype(F32),
            rng.uniform(0.045, 0.085, n_towers).astype(F32),
        ], axis=1)

        # 3D rain particles in camera-relative box: x in [-7, 7], y in [0.1, 8.5], z in [-28, -2.0]
        n_rain = 115
        self._rain_pos = np.stack([
            rng.uniform(-6.8, 6.8, n_rain).astype(F32),
            rng.uniform(0.1, 8.5, n_rain).astype(F32),
            rng.uniform(-28.0, -2.2, n_rain).astype(F32),
        ], axis=1)
        self._rain_spd = rng.uniform(13.0, 19.5, n_rain).astype(F32)

        # Water raindrop splash rings: (x, z_rel, phase, speed)
        n_splash = 26
        self._splash = np.stack([
            rng.uniform(-4.6, 4.6, n_splash).astype(F32),
            rng.uniform(-24.0, -3.2, n_splash).astype(F32),
            rng.uniform(0.0, 1.0, n_splash).astype(F32),
            rng.uniform(0.85, 1.45, n_splash).astype(F32),
        ], axis=1)

        # Star/cloud sparkle seeds
        n_stars = 36
        self._star_u = rng.uniform(0.02, 0.98, n_stars).astype(F32)
        self._star_v = rng.uniform(0.02, 0.34, n_stars).astype(F32)
        self._star_ph = rng.uniform(0.0, 6.28, n_stars).astype(F32)

    def _look_key(self) -> str:
        return self.variants[self.variant % len(self.variants)]

    def _get_template(self) -> tuple[dict[str, np.ndarray], list[tuple[float, float, float, int]]]:
        v = self.variant % len(self.variants)
        if v not in self._templates:
            self._templates[v] = _build_segment_template(LOOKS[self._look_key()], v)
        return self._templates[v]

    def _get_boat_mesh(self) -> dict[str, np.ndarray]:
        v = self.variant % len(self.variants)
        if v not in self._boat_meshes:
            self._boat_meshes[v] = _build_boat_mesh(LOOKS[self._look_key()])
        return self._boat_meshes[v]

    def on_variant(self):
        self._held = None

    def on_exit(self):
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._held = None

    def update(self, dt: float, telem: Telemetry | None = None):
        dt = float(clamp(_safe_f(dt, 1.0 / 30.0, 0.0, 0.25), 0.0, 0.25))
        self.t += dt
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)

        kick = _safe_f(getattr(telem, "kick_env", 0.0), 0.0, 0.0, 2.0)
        snare = _safe_f(getattr(telem, "snare_env", 0.0), 0.0, 0.0, 2.0)
        bass = _safe_f(getattr(telem, "bass_env", 0.0), 0.0, 0.0, 2.0)
        energy = _safe_f(getattr(telem, "energy", 0.35), 0.35, 0.0, 2.0)
        lead = _safe_f(getattr(telem, "lead_env", 0.0), 0.0, 0.0, 2.0)
        grit = _safe_f(getattr(telem, "grit_env", 0.25), 0.25, 0.0, 2.0)
        is_drop = bool(getattr(telem, "is_drop", False))

        a_fast = 1.0 - math.exp(-dt * 14.0)
        a_med = 1.0 - math.exp(-dt * 6.5)
        self._kick_s += (kick - self._kick_s) * a_fast
        self._snare_s += (snare - self._snare_s) * a_fast
        self._bass_s += (bass - self._bass_s) * a_med
        self._energy_s += (energy - self._energy_s) * a_med
        self._lead_s += (lead - self._lead_s) * a_fast
        self._grit_s += (grit - self._grit_s) * a_med

        fft_raw = getattr(telem, "fft_bands", None)
        if fft_raw is not None:
            arr = np.asarray(fft_raw, F32).ravel()
            if arr.size >= 16:
                arr = np.where(np.isfinite(arr[:16]), np.clip(arr[:16], 0.0, 2.0), 0.0)
                self._fft_s += (arr - self._fft_s) * F32(a_fast)

        # Forward canal glide
        speed = 4.2 + 1.6 * clamp(self._energy_s, 0.0, 1.5) + (1.1 if is_drop else 0.0)
        dz = speed * dt
        self._scroll = (self._scroll + dz) % _SEG_LEN
        self._scroll_total += dz

        # Advance 3D rain streaks
        rain_boost = 1.0 + 0.35 * clamp(self._grit_s, 0.0, 1.5) + (0.25 if is_drop else 0.0)
        self._rain_pos[:, 1] -= self._rain_spd * F32(dt * rain_boost)
        self._rain_pos[:, 0] -= F32(1.4 * dt)
        self._rain_pos[:, 2] += F32(dz)
        hit = (self._rain_pos[:, 1] < F32(0.05)) | (self._rain_pos[:, 2] > F32(-1.8))
        if hit.any():
            n_hit = int(hit.sum())
            self._rain_pos[hit, 0] = self.rng.uniform(-6.8, 6.8, n_hit).astype(F32)
            self._rain_pos[hit, 1] = self.rng.uniform(6.2, 8.8, n_hit).astype(F32)
            self._rain_pos[hit, 2] = self.rng.uniform(-28.0, -2.4, n_hit).astype(F32)

        # Advance water splash rings
        self._splash[:, 2] += self._splash[:, 3] * F32(dt * (0.95 + 0.45 * clamp(self._grit_s, 0.0, 1.2)))
        self._splash[:, 1] += F32(dz)
        done = (self._splash[:, 2] >= F32(1.0)) | (self._splash[:, 1] > F32(-2.4))
        if done.any():
            n_d = int(done.sum())
            self._splash[done, 0] = self.rng.uniform(-4.6, 4.6, n_d).astype(F32)
            self._splash[done, 1] = self.rng.uniform(-24.0, -3.4, n_d).astype(F32)
            self._splash[done, 2] = F32(0.0)

    def _render_sky_and_city(self, fb: FrameBuffer3D, look: dict, is_drop: bool) -> None:
        H, W = fb.H, fb.W
        fb.clear(look["sky_top"], mat=MAT_SKY)

        yv = np.linspace(0.0, 1.0, H, dtype=F32)[:, None]
        # Smooth 3-stop midnight sky gradient
        mid = np.clip(yv / F32(0.50), F32(0.0), F32(1.0))
        low = np.clip((yv - F32(0.32)) / F32(0.28), F32(0.0), F32(1.0))
        sky = look["sky_top"][None, :] * (F32(1.0) - mid) + look["sky_mid"][None, :] * mid
        sky = sky * (F32(1.0) - low) + look["sky_hor"][None, :] * low

        # Subtle horizon neon wash pulsing with bass/pad
        pulse = F32(0.14 + 0.14 * clamp(self._bass_s, 0.0, 1.4) + (0.08 if is_drop else 0.0))
        hor_band = np.exp(-((yv - F32(0.49)) / F32(0.085)) ** 2) * pulse
        sky = sky + look["neons"][0][None, :] * hor_band * F32(0.55) + look["neons"][1][None, :] * hor_band * F32(0.45)

        fb.rgb[:, :, :] = sky[:, None, :]

        # Soft crescent/misty moon or harbour beacon high above the canal
        u_grid = np.linspace(0.0, 1.0, W, dtype=F32)[None, :]
        mx, my = F32(0.56), F32(0.16)
        dx = (u_grid - mx) * F32(W / max(H, 1))
        dy = yv - my
        r2 = dx * dx + dy * dy
        moon_halo = np.exp(-r2 / F32(0.018)) * F32(0.24) + np.exp(-r2 / F32(0.0014)) * F32(0.72)
        fb.rgb += moon_halo[:, :, None] * look["moon_col"][None, None, :]

        # Subtle stars peeking through high clouds
        sx = np.clip((self._star_u * W).astype(I32), 0, W - 1)
        sy = np.clip((self._star_v * H).astype(I32), 0, H - 1)
        tw = F32(0.28) + F32(0.32) * np.maximum(F32(0.0), np.sin(F32(self.t * 1.9) + self._star_ph))
        fb.rgb[sy, sx] += look["moon_col"][None, :] * tw[:, None]
        fb.matbuf[sy, sx] = U8(MAT_STAR)

        # Distant skyline silhouette centered on the canal vanishing point
        horiz_row = int(H * 0.50)
        for ti in range(len(self._skyline)):
            cx = float(self._skyline[ti, 0]) * 0.34 + 0.50
            th = float(self._skyline[ti, 1])
            tw_f = float(self._skyline[ti, 2]) * 0.55
            x0 = max(0, int((cx - tw_f * 0.5) * W))
            x1 = min(W, int((cx + tw_f * 0.5) * W))
            y0 = max(0, int((0.50 - th) * H))
            if x1 > x0 and horiz_row > y0:
                fb.rgb[y0:horiz_row, x0:x1] = look["city_col"]
                # Tiny rooftop beacon or lit window strip
                if (ti % 3) == 0 and y0 + 1 < horiz_row:
                    ncol = look["neons"][ti % 4]
                    fb.rgb[y0:y0 + 1, x0:x1] = ncol * F32(0.55 + 0.35 * self._fft_s[ti % 16])

    def _render_water_reflections(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        boat_x: float,
        boat_z: float,
        is_drop: bool,
    ) -> None:
        H, W = fb.H, fb.W
        rx, ry, rz = cam.ray_dirs()

        # Rays hitting the canal surface y = 0
        valid = ry < F32(-1e-4)
        if not valid.any():
            return

        t_w = np.where(valid, -F32(cam._py) / np.where(valid, ry, F32(-1.0)), F32(1e7))
        water_mask = valid & (t_w > F32(0.4)) & (t_w < F32(115.0)) & (t_w < fb.zbuf)
        if not water_mask.any():
            return

        wy_idx, wx_idx = np.nonzero(water_mask)
        tw_v = t_w[wy_idx, wx_idx]
        wx = F32(cam._px) + rx[wy_idx, wx_idx] * tw_v
        wz = F32(cam._pz) + rz[wy_idx, wx_idx] * tw_v - F32(self._scroll_total)

        # Travelling wave ripples boosted by kick & bass
        rip_amp = F32(1.0 + 0.85 * clamp(self._kick_s, 0.0, 1.5) + 0.55 * clamp(self._bass_s, 0.0, 1.5) + (0.45 if is_drop else 0.0))
        t_f = F32(self.t)
        w1 = np.sin(wz * F32(1.45) + t_f * F32(3.1) + wx * F32(0.45))
        w2 = np.sin(wx * F32(2.6) - wz * F32(0.95) + t_f * F32(4.2))
        w_comb = w1 * F32(0.65) + w2 * F32(0.35)

        # Horizon row from camera pitch (where ry == 0)
        horiz_y = F32(H * 0.50)
        dist_scale = np.clip(F32(14.0) / np.maximum(tw_v, F32(2.0)), F32(0.25), F32(2.4))
        dx_px = (w_comb * rip_amp * dist_scale * F32(1.65)).astype(I32)
        dy_px = (w1 * rip_amp * dist_scale * F32(0.90)).astype(I32)

        src_y = np.clip((F32(2.0) * horiz_y - wy_idx.astype(F32)).astype(I32) + dy_px, 0, H - 1)
        src_x = np.clip(wx_idx + dx_px, 0, W - 1)

        # Sample already-rendered canal walls, bridges, neon signs & boat as water reflection
        refl = fb.rgb[src_y, src_x]

        # Fresnel + dark canal tint + shimmering wave crests
        abs_ry = np.abs(ry[wy_idx, wx_idx])
        fresnel = F32(0.34) + F32(0.58) * np.power(np.clip(F32(1.0) - abs_ry, F32(0.0), F32(1.0)), F32(1.8))
        shimmer = F32(0.84) + F32(0.24) * np.maximum(F32(0.0), w_comb)
        water_col = look["water_base"][None, :] * (F32(1.0) - fresnel[:, None]) + refl * (fresnel * shimmer)[:, None]

        # V-wake foam & warm lantern reflection behind the drifting boat
        wz_cam = F32(cam._pz) + rz[wy_idx, wx_idx] * tw_v
        dz_boat = wz_cam - F32(boat_z)  # positive behind boat (toward camera)
        behind = (dz_boat > F32(1.2)) & (dz_boat < F32(9.5))
        if behind.any():
            dx_b = np.abs(wx[behind] - F32(boat_x))
            wake_w = F32(0.55) + dz_boat[behind] * F32(0.16)
            wake_arm = np.exp(-((dx_b - wake_w) / F32(0.24)) ** 2) * np.exp(-dz_boat[behind] * F32(0.26))
            wake_glow = np.exp(-(dx_b / F32(0.75)) ** 2) * np.exp(-dz_boat[behind] * F32(0.35))
            water_col[behind] += look["rain_col"][None, :] * wake_arm[:, None] * F32(0.28)
            water_col[behind] += look["lantern_col"][None, :] * wake_glow[:, None] * F32(0.24)

        fb.rgb[wy_idx, wx_idx] = water_col
        fb.zbuf[wy_idx, wx_idx] = tw_v
        fb.matbuf[wy_idx, wx_idx] = U8(MAT_WATER)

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

        look = LOOKS[self._look_key()]
        is_drop = bool(getattr(telem, "is_drop", False))
        t = self.t

        # 1. Camera smoothly gliding down the canal with gentle boat sway
        cam_x = 0.36 * math.sin(t * 0.42)
        cam_y = 2.02 + 0.07 * math.sin(t * 1.15) + 0.05 * clamp(self._kick_s, 0.0, 1.2)
        cam_roll = 0.014 * math.sin(t * 0.55)
        self._cam.update(
            pos=(cam_x, cam_y, 0.0),
            target=(0.14 * math.sin(t * 0.35), 2.05, -20.0),
            roll=cam_roll,
            W=W,
            H=H,
        )
        cam = self._cam

        # 2. Midnight sky, moon/beacon & distant skyline
        self._render_sky_and_city(fb, look, is_drop)

        # 3. Batched modular 3D canal segments (quays, warehouses, arched bridges, pulsing neon signs)
        tpl, tpl_glows = self._get_template()
        v_list = []
        t_list = []
        c_list = []
        m_list = []
        e_list = []
        v_off = 0
        nv = len(tpl["verts"])
        sign_ids = tpl["sign_ids"]
        has_sign = sign_ids >= 0

        # Audio-reactive neon emissive boost per triangle
        base_emis = tpl["emis"].copy()
        if has_sign.any():
            band_vals = self._fft_s[sign_ids[has_sign] % 16]
            beat_boost = F32(0.85 + 0.55 * clamp(self._snare_s, 0.0, 1.4) + 0.35 * clamp(self._lead_s, 0.0, 1.4) + (0.35 if is_drop else 0.0))
            base_emis[has_sign] = F32(0.78) + band_vals * F32(0.95) + F32(0.25) * beat_boost

        glow_pts = []
        glow_cols = []
        neons = look["neons"]

        for k in range(_NUM_SEGS):
            z_shift = F32(self._scroll - k * _SEG_LEN)
            v_seg = tpl["verts"].copy()
            v_seg[:, 2] += z_shift
            v_list.append(v_seg)
            t_list.append(tpl["tris"] + I32(v_off))
            c_list.append(tpl["cols"])
            m_list.append(tpl["mats"])
            e_list.append(base_emis)
            v_off += nv

            for gx, gy, gz, gslot in tpl_glows:
                gz_w = gz + float(z_shift)
                if -92.0 < gz_w < -1.5:
                    glow_pts.append((gx, gy, gz_w))
                    glow_cols.append(look["lantern_col"] if gslot < 0 else neons[gslot])

        # Add drifting lantern skiff ahead of the camera
        boat_x = 0.55 * math.sin(t * 0.58 + 0.7)
        boat_y = 0.03 * math.sin(t * 2.4) + 0.03 * clamp(self._kick_s, 0.0, 1.0)
        boat_z = -11.2 + 0.45 * math.sin(t * 0.33)
        boat = self._get_boat_mesh()
        bv = boat["verts"].copy()
        # Subtle boat roll & pitch
        roll_b = 0.055 * math.sin(t * 1.4)
        cr, sr = math.cos(roll_b), math.sin(roll_b)
        bx_rot = bv[:, 0] * F32(cr) - bv[:, 1] * F32(sr)
        by_rot = bv[:, 0] * F32(sr) + bv[:, 1] * F32(cr)
        bv[:, 0] = bx_rot + F32(boat_x)
        bv[:, 1] = by_rot + F32(boat_y)
        bv[:, 2] += F32(boat_z)
        v_list.append(bv)
        t_list.append(boat["tris"] + I32(v_off))
        c_list.append(boat["cols"])
        m_list.append(boat["mats"])
        e_list.append(boat["emis"])

        glow_pts.append((boat_x, boat_y + 1.40, boat_z - 1.65))
        glow_cols.append(look["lantern_col"])

        # Point lights from the boat lantern and nearest bridge lantern
        pt_lights = [
            ((boat_x, boat_y + 1.45, boat_z - 1.65), look["lantern_col"] * F32(1.4), 10.0),
        ]
        near_bridge_z = self._scroll - 14.5
        if near_bridge_z > -1.0:
            near_bridge_z -= _SEG_LEN
        pt_lights.append(((0.0, 3.25, near_bridge_z), look["lantern_col"] * F32(1.5), 14.0))

        rasterize_triangles(
            fb,
            cam,
            np.concatenate(v_list, axis=0),
            np.concatenate(t_list, axis=0),
            np.concatenate(c_list, axis=0),
            mat_ids=np.concatenate(m_list, axis=0),
            emissive=np.concatenate(e_list, axis=0),
            light_dir=_LIGHT_DIR,
            light_col=look["light_col"],
            amb_sky=look["amb_sky"],
            amb_gnd=look["amb_gnd"],
            point_lights=pt_lights,
            cull_back=False,
            spec_strength=0.22,
            spec_power=18.0,
        )

        # 4. Real-time rippling water reflections (samples rendered canal + neon signs + boat!)
        self._render_water_reflections(fb, cam, look, boat_x, boat_z, is_drop)

        # 5. Soft lantern & neon halo splats + water raindrop splash rings
        stamper = fb.get_stamper()
        if glow_pts:
            gp = np.asarray(glow_pts, F32)
            gc = np.asarray(glow_cols, F32)
            gx, gy, gd, gok = cam.project(gp)
            if gok.any():
                gi = np.flatnonzero(gok)
                r_px = np.clip(cam.pixel_radius(F32(0.85), gd[gi]), F32(1.4), F32(6.5))
                halo_gain = F32(0.32 + 0.14 * clamp(self._kick_s, 0.0, 1.4))
                stamper.soft_splat(
                    fb, gx[gi], gy[gi], gd[gi] - F32(0.25), r_px,
                    gc[gi] * halo_gain, additive=True, mat_id=MAT_GLOW,
                )

        # Raindrop splash rings on the dark water surface
        sp_pts = np.stack([self._splash[:, 0], np.full(len(self._splash), F32(0.04), F32), self._splash[:, 1]], axis=1)
        sx, sy, sd, sok = cam.project(sp_pts)
        if sok.any():
            si = np.flatnonzero(sok)
            ph = self._splash[si, 2]
            fade = (F32(1.0) - ph) * F32(0.42)
            rad = np.clip(cam.pixel_radius(F32(0.14) + ph * F32(0.38), sd[si]), F32(0.8), F32(3.2))
            stamper.soft_splat(
                fb, sx[si], sy[si], sd[si] - F32(0.05), rad,
                look["rain_col"][None, :] * fade[:, None], additive=True, mat_id=MAT_WATER,
            )

        # 6. Batched 3D slanting rain streaks (single draw_line_3d call)
        p0 = self._rain_pos
        p1 = p0.copy()
        p1[:, 0] -= F32(0.12)
        p1[:, 1] -= F32(0.95)
        draw_line_3d(
            fb,
            cam,
            p0,
            p1,
            look["rain_col"],
            width_px=0.85,
            mat_id=MAT_SKY,
            additive=True,
            alpha=0.38 if mode == "blocks" else 0.30,
        )

        # 7. Height-attenuated canal mist, silky neon bloom, filmic tonemap, vignette
        rgb = apply_height_fog(
            fb.rgb,
            fb.zbuf,
            cam,
            look["fog_col"],
            density=look["fog_density"],
            height_falloff=0.22,
            far_dist=look["fog_far"],
            skip_sky=True,
        )
        rgb = add_bloom(
            rgb,
            threshold=look["bloom_thr"],
            strength=look["bloom_str"] if mode == "blocks" else look["bloom_str"] * 0.62,
            radius=2,
        )
        rgb = tonemap_soft(rgb, exposure=look["exposure"])
        rgb = apply_vignette(rgb, strength=look["vignette"])
        fb.rgb[:] = rgb

        # 8. Semantic ASCII / half-block blit with temporal hysteresis
        self._held = blit_semantic(
            cv,
            fb,
            mode=mode,
            held=self._held,
            edge_strength=0.24,
            gamma=self.gamma,
            floor=self.floor,
            bgfill=self.bgfill,
        )
        self.draw_overlay(cv, telem)
