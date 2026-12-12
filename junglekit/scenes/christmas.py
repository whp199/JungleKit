# SPDX-License-Identifier: AGPL-3.0-or-later
"""LLM-tan Christmas — StasisKit-grade 3D holiday celebration featuring all 7 LLM-tans & Claude!

Cloud and Local friends celebrate friendship & Christ's birth together around a towering
Holy-Spirit-Dove-topped Christmas tree, crackling fireplace hearth with 8 stockings, and
an illuminated 3D Nativity Set / Crèche:
  - Cast (ALL 8 friends): Gemma-chan, Neon-chan, stick-body Claude, Mini-chan, Inky,
    Chonk, Kimi-chan, and Dipsy — each keeping their iconic look with cozy winter warmth!
  - Five procedural non-looping vignettes driven by music phrases & seeded variety:
      1. `celebration` — Grand cozy wide shot of all 8 friends, Dove tree, Nativity & hearth
      2. `decorate`    — Stick-body Claude wobbling tangled in fairy lights on the step-ladder
                         while Gemma smugly points directions & Chonk paw-bats the low bauble!
      3. `gifts`       — Randomized Cloud <-> Local pairs shaking & popping open wrapped boxes
                         revealing funny 3D surprises (VRAM plush, drumsticks, cat yarn, teapot,
                         headphones, star plush) with 3D hearts & Hack-native ASCII reactions!
      4. `toast`       — All 8 friends raising & clinking steaming cocoa mugs / golden goblets!
      5. `nativity`    — Serene, reverent candlelit gathering admiring Baby Jesus in the manger,
                         Mary, Joseph, the little lambs, and the radiant Star of Bethlehem!
  - Three distinct holiday variants:
      1. `cozy_lodge`       — "Fireside Lodge" (cedar cabin, woven rug, frosted pine windows)
      2. `starlight_chapel` — "Starlight Hall" (Gothic arched aurora windows, marble & candles)
      3. `snowy_courtyard`  — "Snowy Courtyard" (snowy village plaza, golden streetlamps, crèche)
  - Occasional `"Merry Christmas /lmg/!"` illuminated in glowing 3D & overlay Christmas lights
    with smooth fade-in/fade-out and generous off-cooldown so it feels magical and uncluttered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..telemetry import Telemetry
from ..util import Drift, clamp
from ._characters import (
    CHONK,
    CLAUDE,
    DIPSY,
    GEMMA,
    INKY,
    KIMI,
    MINI,
    NEON,
    draw_chonk_3d,
    draw_claude_3d,
    draw_dipsy_3d,
    draw_gemma_3d,
    draw_inky_3d,
    draw_kimi_3d,
    draw_mini_3d,
    draw_neon_3d,
)
from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_FLAME,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_SKY,
    MAT_SNOW,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WOOD,
    Camera3D,
    FrameBuffer3D,
    blit_semantic,
    draw_capsule_3d,
    draw_ellipsoid_3d,
    draw_line_3d,
    draw_volumetric_beam_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    v3,
)
from .base import Scene
from .christmas_props import (
    draw_christmas_tree_3d,
    draw_cocoa_mug_3d,
    draw_cocoa_mugs_batch_3d,
    draw_festive_garland_3d,
    draw_gift_box_3d,
    draw_hearth_and_stockings_3d,
    draw_hearts_batch_3d,
    draw_lmg_lights_3d,
    draw_lmg_lights_overlay,
    draw_nativity_set_3d,
    draw_step_ladder_3d,
    draw_tangled_lights_3d,
)

# -----------------------------------------------------------------------------
# Shared World Constants & Setpiece Anchors (Golden-Triangle Holiday Layout)
# -----------------------------------------------------------------------------
ROOM_BACK_Z = -5.25
ROOM_SIDE_X = 7.20
ROOM_CEIL_Y = 6.20

TREE_POS = np.array([0.00, 0.0, -2.65], F32)
TREE_SCALE = 0.88

HEARTH_POS = np.array([-4.55, 0.0, -3.50], F32)
HEARTH_YAW = 0.50
HEARTH_SCALE = 0.96

NATIVITY_POS = np.array([4.05, 0.0, -2.50], F32)
NATIVITY_YAW = -0.50
NATIVITY_SCALE = 0.96

LADDER_POS = np.array([-1.36, 0.0, -1.58], F32)
LADDER_YAW = 0.56
LADDER_SCALE = 0.86

# Pre-hoisted float32 color constants (zero per-frame hex_rgb allocations!)
_C_AURORA_A = hex_rgb("#2af2be")
_C_AURORA_B = hex_rgb("#9a62ff")
_C_STAR_BETH = hex_rgb("#ffea98")
_C_PINE_DK = hex_rgb("#0b1c2a")
_C_PINE_SN = hex_rgb("#a8cae6")
_C_HILL_SN = hex_rgb("#243958")
_C_HILL_RIM = hex_rgb("#8eb2d4")
_C_COT_ROOF = hex_rgb("#dceafa")
_C_COT_WALL = hex_rgb("#1c1a2a")
_C_COT_WIN = hex_rgb("#ffbe54")
_C_FROST = hex_rgb("#c8e2ff")
_C_MARBLE_SPEC = hex_rgb("#ffde9c")
_C_SNOW_SPARK = hex_rgb("#ffffff")
_C_WHITE = np.ones(3, F32)
_C_LAMP_GLOW = hex_rgb("#ffc85c")
_C_SCONCE_FLAME = hex_rgb("#ffcb62")
_C_CANDLE_HALO = hex_rgb("#ffd870")
_C_CLAUDE_ORN = hex_rgb("#ffd644")
_C_MANGER_GLOW = hex_rgb("#ffd678")
_C_EMBER_A = hex_rgb("#ff9830")
_C_EMBER_B = hex_rgb("#ffe066")
_C_EMBER_INIT = hex_rgb("#ffbc48")
_C_NAT_DUST_A = hex_rgb("#ffe688")
_C_NAT_DUST_B = hex_rgb("#fff8e4")
_C_RUG_HOLLY = hex_rgb("#1c6238")
_C_STAR_PAL = np.array([[1.00, 0.98, 0.90], [0.76, 0.90, 1.00], [1.00, 0.88, 0.72]], F32)
_C_BAUBLE_PAL = (hex_rgb("#ffd854"), hex_rgb("#ff5668"), _C_WHITE)
_C_GIFT_PAL = (hex_rgb("#ffe064"), hex_rgb("#ff76b8"), hex_rgb("#68ecff"), _C_WHITE)
_C_TOAST_PAL = (hex_rgb("#ffe470"), hex_rgb("#fff8dc"), hex_rgb("#ffae48"))
_C_HEART_PAL = (hex_rgb("#ff5ea2"), hex_rgb("#ff92c8"), hex_rgb("#ffd658"))
_CHAR_LIGHT_DIR = normalize3((0.18, 0.46, 0.87))
_PROP_LIGHT_DIR = normalize3((0.22, 0.78, 0.58))
_HEART_LIGHT_DIR = normalize3((0.25, 0.72, 0.65))
_LUMA3 = np.array([0.2126, 0.7152, 0.0722], F32)

ALL_FRIENDS: tuple[str, ...] = (
    "gemma",
    "neon",
    "claude",
    "mini",
    "inky",
    "chonk",
    "kimi",
    "dipsy",
)
CLOUD_SQUAD: tuple[str, ...] = ("gemma", "claude", "neon", "kimi")
LOCAL_SQUAD: tuple[str, ...] = ("dipsy", "chonk", "mini", "inky")

VIGNETTES: tuple[str, ...] = (
    "celebration",
    "decorate",
    "gifts",
    "toast",
    "nativity",
)

# Festive color-coded mug & scarf palettes for all 8 friends
_FRIEND_MUG_COL = {
    "gemma": hex_rgb("#42beff"),
    "neon": hex_rgb("#ff4ec8"),
    "claude": hex_rgb("#d97757"),
    "mini": hex_rgb("#24d8ce"),
    "inky": hex_rgb("#9a5eff"),
    "chonk": hex_rgb("#ff7c24"),
    "kimi": hex_rgb("#dce6f8"),
    "dipsy": hex_rgb("#2d66e0"),
}

_FRIEND_SCARF_COL = {
    "claude": (hex_rgb("#d62834"), hex_rgb("#ffd458")),
    "mini": (hex_rgb("#24d8ce"), hex_rgb("#f4f7ff")),
    "inky": (hex_rgb("#985aff"), hex_rgb("#d6d8e8")),
    "chonk": (hex_rgb("#d92626"), hex_rgb("#ffd23f")),
    "kimi": (hex_rgb("#c82838"), hex_rgb("#eef4ff")),
    "dipsy": (hex_rgb("#e8b842"), hex_rgb("#1e4cc2")),
}

_GIFT_BOX_STYLES: tuple[tuple[np.ndarray, np.ndarray], ...] = (
    (hex_rgb("#d82a3c"), hex_rgb("#ffd454")),  # crimson & gold
    (hex_rgb("#1f7e52"), hex_rgb("#ff5268")),  # pine green & berry
    (hex_rgb("#2c68dc"), hex_rgb("#f4f8ff")),  # royal blue & silver
    (hex_rgb("#d85ca8"), hex_rgb("#ffe276")),  # rose pink & gold
    (hex_rgb("#8848dc"), hex_rgb("#54ecff")),  # amethyst & ice cyan
    (hex_rgb("#e88c2c"), hex_rgb("#ffffff")),  # warm amber & snow white
)

_SURPRISE_BY_RECEIVER: dict[str, tuple[str, str]] = {
    "gemma": ("star_plush", "STAR PLUSH! <3"),
    "neon": ("headphones", "SWEET CANS!"),
    "claude": ("drumsticks", "NEW DRUMSTICKS!"),
    "mini": ("vram_plush", "A VRAM PLUSH?!"),
    "inky": ("teapot", "COZY TEAPOT! <3"),
    "chonk": ("cat_yarn", "NYA~ SHINY YARN!"),
    "kimi": ("vram_plush", "EXTRA VRAM?! <3"),
    "dipsy": ("teapot", "FINEST TEAPOT!"),
}

_GIFT_GENERAL_POPS: tuple[str, ...] = (
    "FOR ME?! <3",
    "CLOUD + LOCAL <3",
    "SO THOUGHTFUL!",
    "BEST XMAS EVER!",
)

_TOAST_POPS: tuple[str, ...] = (
    "CHEERS!",
    "MERRY XMAS!",
    "FRIENDS FOREVER!",
    "CLOUD + LOCAL!",
    "WARM COCOA! <3",
)

_DECORATE_POPS_CLAUDE: tuple[str, ...] = (
    "WHOA- WOBBLE!",
    "ALMOST THERE!",
    "I'M TANGLED!!",
)
_DECORATE_POPS_GEMMA: tuple[str, ...] = (
    "HIGHER, CLAUDE!",
    "A BIT LEFT~",
    "STEADY NOW!",
)
_DECORATE_POPS_CHONK: tuple[str, ...] = (
    "NYA~ SHINY!",
    "BAP BAP!",
    "SO BOUNCY!",
)

# -----------------------------------------------------------------------------
# Three Variant Visual Looks & Lighting Palettes
# -----------------------------------------------------------------------------
_LOOKS = {
    "cozy_lodge": {
        "name": "Fireside Lodge",
        "style": "lodge",
        "sky_top": hex_rgb("#071028"),
        "sky_mid": hex_rgb("#112146"),
        "sky_hor": hex_rgb("#213860"),
        "wall_a": hex_rgb("#3d2112"),
        "wall_b": hex_rgb("#2b150b"),
        "wall_groove": hex_rgb("#160a05"),
        "ceil_a": hex_rgb("#24130a"),
        "ceil_b": hex_rgb("#190c06"),
        "floor_a": hex_rgb("#482816"),
        "floor_b": hex_rgb("#381e10"),
        "rug_main": hex_rgb("#7e1d26"),
        "rug_trim": hex_rgb("#e8cfa0"),
        "rug_gold": hex_rgb("#d89c38"),
        "trim_col": hex_rgb("#5a321a"),
        "sconce_glow": hex_rgb("#ffb852"),
        "amb_sky": np.array([0.28, 0.22, 0.19], F32),
        "amb_gnd": np.array([0.16, 0.10, 0.08], F32),
        "key_col": np.array([1.08, 0.90, 0.70], F32),
        "fire_col": np.array([1.22, 0.64, 0.22], F32),
        "gold_col": np.array([1.05, 0.86, 0.48], F32),
        "snow_tint": hex_rgb("#eaf4ff"),
        "exposure": 1.10,
        "bloom_th": 0.72,
        "bloom_str": 0.30,
        "vignette": 0.22,
        "indoor": True,
        "has_aurora": False,
        "has_streetlamps": False,
        "outdoor_snow": False,
    },
    "starlight_chapel": {
        "name": "Starlight Hall",
        "style": "chapel",
        "sky_top": hex_rgb("#04091d"),
        "sky_mid": hex_rgb("#0b183a"),
        "sky_hor": hex_rgb("#1a2c5a"),
        "wall_a": hex_rgb("#23263a"),
        "wall_b": hex_rgb("#1b1e30"),
        "wall_groove": hex_rgb("#111322"),
        "ceil_a": hex_rgb("#141728"),
        "ceil_b": hex_rgb("#0e1020"),
        "floor_a": hex_rgb("#3e3a3e"),
        "floor_b": hex_rgb("#272532"),
        "rug_main": hex_rgb("#1e315c"),
        "rug_trim": hex_rgb("#e6d6a8"),
        "rug_gold": hex_rgb("#f0c452"),
        "trim_col": hex_rgb("#484c66"),
        "sconce_glow": hex_rgb("#ffd678"),
        "amb_sky": np.array([0.24, 0.25, 0.36], F32),
        "amb_gnd": np.array([0.14, 0.12, 0.15], F32),
        "key_col": np.array([1.00, 0.94, 0.84], F32),
        "fire_col": np.array([1.15, 0.74, 0.34], F32),
        "gold_col": np.array([1.12, 0.94, 0.56], F32),
        "snow_tint": hex_rgb("#dceeff"),
        "exposure": 1.12,
        "bloom_th": 0.68,
        "bloom_str": 0.35,
        "vignette": 0.21,
        "indoor": True,
        "has_aurora": True,
        "has_streetlamps": False,
        "outdoor_snow": False,
    },
    "snowy_courtyard": {
        "name": "Snowy Courtyard",
        "style": "courtyard",
        "sky_top": hex_rgb("#050c22"),
        "sky_mid": hex_rgb("#102148"),
        "sky_hor": hex_rgb("#263d66"),
        "wall_a": hex_rgb("#243046"),
        "wall_b": hex_rgb("#1a2336"),
        "wall_groove": hex_rgb("#121826"),
        "ceil_a": hex_rgb("#071026"),
        "ceil_b": hex_rgb("#071026"),
        "floor_a": hex_rgb("#343e52"),
        "floor_b": hex_rgb("#293244"),
        "rug_main": hex_rgb("#cadbf0"),
        "rug_trim": hex_rgb("#eff6ff"),
        "rug_gold": hex_rgb("#ffd26a"),
        "trim_col": hex_rgb("#222836"),
        "sconce_glow": hex_rgb("#ffc862"),
        "amb_sky": np.array([0.25, 0.30, 0.44], F32),
        "amb_gnd": np.array([0.18, 0.20, 0.28], F32),
        "key_col": np.array([0.98, 0.94, 0.88], F32),
        "fire_col": np.array([1.20, 0.70, 0.28], F32),
        "gold_col": np.array([1.14, 0.90, 0.48], F32),
        "snow_tint": hex_rgb("#f4f9ff"),
        "exposure": 1.11,
        "bloom_th": 0.70,
        "bloom_str": 0.34,
        "vignette": 0.19,
        "indoor": False,
        "has_aurora": True,
        "has_streetlamps": True,
        "outdoor_snow": True,
    },
}

# Streetlamp world positions in snowy_courtyard
_LAMP_POSITIONS: tuple[tuple[float, float], ...] = (
    (-5.45, -1.75),
    (5.55, -1.65),
    (-4.85, 2.35),
    (4.95, 2.35),
)

# Sanctuary candelabra world positions in starlight_chapel
_CANDLE_POSITIONS: tuple[tuple[float, float], ...] = (
    (-5.55, -2.20),
    (-2.95, -4.55),
    (2.95, -4.55),
    (5.55, -1.90),
)

# Warm glowing cabin sconces in cozy_lodge (back pillars + left/right side walls!)
_LODGE_SCONCE_POS = np.array(
    [
        [-3.15, 3.48, -4.80],
        [+3.15, 3.48, -4.80],
        [-6.95, 3.30, -1.45],
        [+6.95, 3.30, -1.45],
    ],
    dtype=F32,
)

# All 12 sanctuary candelabra flame tips in starlight_chapel
_CHAPEL_CANDLE_FLAMES = np.array(
    [
        [cx + ox, 2.24, cz]
        for (cx, cz) in _CANDLE_POSITIONS
        for ox in (-0.22, 0.0, 0.22)
    ],
    dtype=F32,
)

# All 4 Victorian streetlamp lantern centers in snowy_courtyard
_COURTYARD_LAMP_CENTERS = np.array(
    [[lx, 3.88, lz] for (lx, lz) in _LAMP_POSITIONS],
    dtype=F32,
)

# -----------------------------------------------------------------------------
# Small Math, Mesh Builder & 3D Helper Primitives (Zero Cross-Scene Coupling)
# -----------------------------------------------------------------------------
_BOX_V = np.array(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
    ],
    dtype=F32,
)
_BOX_T = np.array(
    [
        [4, 5, 6], [4, 6, 7],
        [1, 0, 3], [1, 3, 2],
        [7, 6, 2], [7, 2, 3],
        [0, 1, 5], [0, 5, 4],
        [5, 1, 2], [5, 2, 6],
        [0, 4, 7], [0, 7, 3],
    ],
    dtype=I32,
)


def _safe_f(val, default: float = 0.0, lo: float = -1e6, hi: float = 1e6) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return lo if x < lo else (hi if x > hi else x)


def _wrap_ang(a: float) -> float:
    return (a + math.pi) % math.tau - math.pi


def _rot_y(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], F32)


def _yaw_toward(src_x: float, src_z: float, dst_x: float, dst_z: float) -> float:
    return math.atan2(dst_x - src_x, dst_z - src_z)


def _smoothstep(u: float) -> float:
    c = clamp(u, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


class _StaticMeshPack:
    """Packs boxes & cylinders into 1 compact static float32 mesh per variant."""

    def __init__(self) -> None:
        self._v: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._c: list[np.ndarray] = []
        self._m: list[np.ndarray] = []
        self._e: list[np.ndarray] = []
        self._vc = 0

    def add_box(
        self,
        cx: float,
        cy: float,
        cz: float,
        hx: float,
        hy: float,
        hz: float,
        col,
        *,
        yaw: float = 0.0,
        mat: int = MAT_WOOD,
        emissive: float = 0.0,
    ) -> None:
        v = _BOX_V.copy()
        v[:, 0] *= F32(hx)
        v[:, 1] *= F32(hy)
        v[:, 2] *= F32(hz)
        if abs(yaw) > 1e-5:
            v = v @ _rot_y(yaw).T
        v += np.array([cx, cy, cz], F32)
        c3 = v3(col)
        cols = np.broadcast_to(c3.reshape(1, 3), (12, 3)).copy()
        cols[4:6] *= F32(1.12)
        cols[6:8] *= F32(0.74)
        self._v.append(v)
        self._t.append(_BOX_T + I32(self._vc))
        self._c.append(cols)
        self._m.append(np.full(12, mat, U8))
        self._e.append(np.full(12, emissive, F32))
        self._vc += 8

    def add_cyl(
        self,
        cx: float,
        cy: float,
        cz: float,
        r: float,
        h: float,
        col,
        *,
        n_seg: int = 8,
        mat: int = MAT_METAL,
        emissive: float = 0.0,
    ) -> None:
        ang = np.linspace(0.0, math.tau, n_seg, endpoint=False, dtype=F32)
        ca, sa = np.cos(ang), np.sin(ang)
        hy = F32(h * 0.5)
        verts = np.empty((2 * n_seg, 3), F32)
        verts[:n_seg, 0] = ca * F32(r) + F32(cx)
        verts[:n_seg, 1] = F32(cy) - hy
        verts[:n_seg, 2] = sa * F32(r) + F32(cz)
        verts[n_seg:, 0] = ca * F32(r) + F32(cx)
        verts[n_seg:, 1] = F32(cy) + hy
        verts[n_seg:, 2] = sa * F32(r) + F32(cz)
        tris = []
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append((i, n_seg + i, n_seg + j))
            tris.append((i, n_seg + j, j))
        nt = len(tris)
        self._v.append(verts)
        self._t.append(np.asarray(tris, I32) + I32(self._vc))
        self._c.append(np.broadcast_to(v3(col).reshape(1, 3), (nt, 3)).copy())
        self._m.append(np.full(nt, mat, U8))
        self._e.append(np.full(nt, emissive, F32))
        self._vc += 2 * n_seg

    def build(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v = np.concatenate(self._v, axis=0).astype(F32)
        t = np.concatenate(self._t, axis=0).astype(I32)
        c = np.concatenate(self._c, axis=0).astype(F32)
        m = np.concatenate(self._m, axis=0).astype(U8)
        e = np.concatenate(self._e, axis=0).astype(F32)
        nrm = normalize3(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]))
        return v, t, c, m, e, nrm


def _build_variant_architecture() -> dict[str, tuple]:
    """Precompute lean single-batch architectural accents for all 3 holiday variants."""
    meshes: dict[str, tuple] = {}

    # --- 1. Cozy Lodge: cedar ceiling rafters, timber pillars, window sills & glowing back + side sconces ---
    mp = _StaticMeshPack()
    beam = hex_rgb("#482613")
    beam_dk = hex_rgb("#2e160a")
    brass = hex_rgb("#dfa944")
    glow = hex_rgb("#ffd678")
    # Ceiling rafters
    for rz in (-4.4, -2.2, 0.2, 2.6):
        mp.add_box(0.0, 5.98, rz, 7.20, 0.16, 0.14, beam, mat=MAT_WOOD)
    # Corner & flank vertical cedar posts
    for px in (-6.85, -3.15, 3.15, 6.85):
        mp.add_box(px, 3.05, -5.08, 0.18, 3.05, 0.16, beam_dk, mat=MAT_WOOD)
    # Side-wall timber pilasters for rich cabin depth
    for sgn in (-1.0, 1.0):
        mp.add_box(sgn * 7.08, 3.05, -1.45, 0.14, 3.05, 0.18, beam_dk, mat=MAT_WOOD)
        mp.add_box(sgn * 7.08, 3.05,  1.65, 0.14, 3.05, 0.18, beam_dk, mat=MAT_WOOD)
    # Mullioned cabin window frames & sills (left & right flanking tree)
    for wx in (-2.05, 2.05):
        mp.add_box(wx, 1.66, -5.12, 0.86, 0.08, 0.13, beam, mat=MAT_WOOD)
        mp.add_box(wx, 4.38, -5.12, 0.86, 0.08, 0.11, beam, mat=MAT_WOOD)
        for sx in (-0.82, 0.82):
            mp.add_box(wx + sx, 3.02, -5.12, 0.07, 1.36, 0.10, beam, mat=MAT_WOOD)
        # Cross mullions
        mp.add_box(wx, 3.02, -5.14, 0.035, 1.32, 0.04, beam_dk, mat=MAT_WOOD)
        mp.add_box(wx, 2.58, -5.14, 0.78, 0.035, 0.04, beam_dk, mat=MAT_WOOD)
        mp.add_box(wx, 3.48, -5.14, 0.78, 0.035, 0.04, beam_dk, mat=MAT_WOOD)
    # Warm brass cabin sconces (back pillars + side walls!)
    for sx in (-3.15, 3.15):
        mp.add_box(sx, 3.25, -4.90, 0.08, 0.15, 0.06, brass, mat=MAT_METAL)
        mp.add_cyl(sx, 3.45, -4.84, 0.082, 0.24, glow, n_seg=6, mat=MAT_GLOW, emissive=1.15)
    for sgn in (-1.0, 1.0):
        mp.add_box(sgn * 7.00, 3.08, -1.45, 0.06, 0.15, 0.08, brass, mat=MAT_METAL)
        mp.add_cyl(sgn * 6.94, 3.28, -1.45, 0.082, 0.24, glow, n_seg=6, mat=MAT_GLOW, emissive=1.15)
    meshes["cozy_lodge"] = mp.build()

    # --- 2. Starlight Hall: Gothic stone pilasters, vault ribs & 4 golden candelabras ---
    mp = _StaticMeshPack()
    stone = hex_rgb("#3c4058")
    stone_hi = hex_rgb("#545974")
    gold = hex_rgb("#e4ba52")
    wax = hex_rgb("#fff4dc")
    flame = hex_rgb("#ffcf56")
    for px in (-6.85, -3.55, -1.25, 1.25, 3.55, 6.85):
        mp.add_box(px, 3.10, -5.06, 0.19, 3.10, 0.19, stone, mat=MAT_TERRAIN)
        mp.add_box(px, 5.72, -5.02, 0.26, 0.12, 0.24, stone_hi, mat=MAT_TERRAIN)
        mp.add_box(px, 0.16, -5.02, 0.26, 0.16, 0.24, stone_hi, mat=MAT_TERRAIN)
    for rz in (-4.4, -1.8, 1.0):
        mp.add_box(0.0, 6.08, rz, 7.20, 0.14, 0.15, stone_hi, mat=MAT_TERRAIN)
    # 4 tall sanctuary brass candelabras
    for cx, cz in _CANDLE_POSITIONS:
        mp.add_cyl(cx, 0.06, cz, 0.22, 0.12, gold, n_seg=8, mat=MAT_METAL)
        mp.add_cyl(cx, 0.96, cz, 0.042, 1.75, gold, n_seg=6, mat=MAT_METAL)
        mp.add_box(cx, 1.80, cz, 0.28, 0.032, 0.04, gold, mat=MAT_METAL)
        for ox in (-0.22, 0.0, 0.22):
            mp.add_cyl(cx + ox, 1.96, cz, 0.032, 0.28, wax, n_seg=6, mat=MAT_CHAR, emissive=0.16)
            mp.add_cyl(cx + ox, 2.16, cz, 0.028, 0.12, flame, n_seg=6, mat=MAT_FLAME, emissive=1.30)
    meshes["starlight_chapel"] = mp.build()

    # --- 3. Snowy Courtyard: 4 Victorian streetlamps, snow-capped plaza posts & crèche posts ---
    mp = _StaticMeshPack()
    iron = hex_rgb("#1c222e")
    iron_hi = hex_rgb("#343e52")
    lantern = hex_rgb("#ffe086")
    stone_w = hex_rgb("#485268")
    snow_cap = hex_rgb("#eef6ff")
    for lx, lz in _LAMP_POSITIONS:
        mp.add_cyl(lx, 0.24, lz, 0.14, 0.48, iron_hi, n_seg=8, mat=MAT_METAL)
        mp.add_cyl(lx, 1.95, lz, 0.055, 3.30, iron, n_seg=6, mat=MAT_METAL)
        mp.add_box(lx, 3.60, lz, 0.24, 0.04, 0.24, iron_hi, mat=MAT_METAL)
        mp.add_box(lx, 3.88, lz, 0.16, 0.24, 0.16, lantern, mat=MAT_GLOW, emissive=1.35)
        mp.add_box(lx, 4.16, lz, 0.25, 0.06, 0.25, iron, mat=MAT_METAL)
        mp.add_box(lx, 4.24, lz, 0.22, 0.04, 0.22, snow_cap, mat=MAT_SNOW, emissive=0.14)
    # Low snow-dusted stone plaza perimeter balustrade along back edge
    for bx in (-6.0, -2.5, 2.5, 6.0):
        mp.add_box(bx, 0.48, -5.65, 0.26, 0.48, 0.26, stone_w, mat=MAT_TERRAIN)
        mp.add_box(bx, 0.98, -5.65, 0.30, 0.08, 0.30, snow_cap, mat=MAT_SNOW, emissive=0.12)
    mp.add_box(-4.25, 0.36, -5.65, 1.55, 0.36, 0.16, stone_w, mat=MAT_TERRAIN)
    mp.add_box(-4.25, 0.75, -5.65, 1.58, 0.06, 0.19, snow_cap, mat=MAT_SNOW, emissive=0.12)
    mp.add_box(4.25, 0.36, -5.65, 1.55, 0.36, 0.16, stone_w, mat=MAT_TERRAIN)
    mp.add_box(4.25, 0.75, -5.65, 1.58, 0.06, 0.19, snow_cap, mat=MAT_SNOW, emissive=0.12)
    meshes["snowy_courtyard"] = mp.build()

    return meshes


_VARIANT_ARCH = _build_variant_architecture()


def _build_sky_backdrop_data():
    """Precomputed twinkling winter stars & distant village cottages/pines (lean float32)."""
    rng = np.random.default_rng(1225)
    n_st = 96
    az = rng.uniform(-1.45, 1.45, n_st).astype(F32)
    el = rng.uniform(0.06, 0.68, n_st).astype(F32)
    s_dirs = np.stack(
        (np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)),
        axis=-1,
    ).astype(F32)
    s_ph = rng.uniform(0.0, math.tau, n_st).astype(F32)
    s_br = rng.uniform(0.45, 1.0, n_st).astype(F32)
    s_ci = rng.integers(0, 3, n_st)

    # Distant winter village skyline (pine ridges + cozy gabled cottages for snowy_courtyard)
    n_cot = 10
    c_u = np.linspace(-1.12, 1.12, n_cot, dtype=F32) + rng.uniform(-0.04, 0.04, n_cot).astype(F32)
    c_w = rng.uniform(0.085, 0.135, n_cot).astype(F32)
    c_h = rng.uniform(0.085, 0.165, n_cot).astype(F32)
    return (s_dirs, s_ph, s_br, s_ci), (c_u, c_w, c_h)


_SKY_STARS, _VILLAGE_COTTAGES = _build_sky_backdrop_data()


# -----------------------------------------------------------------------------
# Fast Fused Holiday Post-Processing (Warm Bloom + Filmic Tonemap + Vignette)
# -----------------------------------------------------------------------------
_XMAS_VIG_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_BLOOM_WARM = np.array([1.06, 1.00, 0.90], F32)


def _soften3x3_fast(a: np.ndarray) -> np.ndarray:
    """Fast 3x3 box blur by shifted adds (edge-replicated)."""
    b = a.copy()
    b[1:] += a[:-1]
    b[:-1] += a[1:]
    b[0] += a[0]
    b[-1] += a[-1]
    c = b.copy()
    c[:, 1:] += b[:, :-1]
    c[:, :-1] += b[:, 1:]
    c[:, 0] += b[:, 0]
    c[:, -1] += b[:, -1]
    c *= F32(1.0 / 9.0)
    return c


def _postprocess_holiday_inplace(
    rgb: np.ndarray,
    bloom_th: float,
    bloom_str: float,
    exposure: float,
    vig_str: float,
) -> None:
    """Fused in-place warm holiday bloom + fast algebraic filmic shoulder + vignette (finite & in [0, 1])."""
    H, W = rgb.shape[:2]
    if not np.isfinite(rgb).all():
        np.nan_to_num(rgb, copy=False, nan=0.0, posinf=4.0, neginf=0.0)
    np.maximum(rgb, F32(0.0), out=rgb)

    # 1) Half-res silky warm bloom (2x2 downsample + 2x 3x3 half-res blur + fast upsample!)
    if bloom_str > 0.0 and H >= 4 and W >= 4:
        mx = rgb.max(axis=-1, keepdims=True)
        excess = np.maximum(mx - F32(bloom_th), F32(0.0))
        if excess.any():
            bright = rgb * (excess / np.maximum(mx, F32(1e-5)))
            h2, w2 = H // 2, W // 2
            sub = bright[: h2 * 2, : w2 * 2]
            small = (sub[0::2, 0::2] + sub[0::2, 1::2] + sub[1::2, 0::2] + sub[1::2, 1::2]) * F32(0.25)
            blurred = _soften3x3_fast(_soften3x3_fast(small)) * (_BLOOM_WARM * F32(bloom_str))
            rgb[: h2 * 2 : 2, : w2 * 2 : 2] += blurred
            rgb[1 : h2 * 2 : 2, : w2 * 2 : 2] += blurred
            rgb[: h2 * 2 : 2, 1 : w2 * 2 : 2] += blurred
            rgb[1 : h2 * 2 : 2, 1 : w2 * 2 : 2] += blurred
            if H > h2 * 2:
                rgb[-1, : w2 * 2 : 2] += blurred[-1]
                rgb[-1, 1 : w2 * 2 : 2] += blurred[-1]
            if W > w2 * 2:
                rgb[: h2 * 2 : 2, -1] += blurred[:, -1]
                rgb[1 : h2 * 2 : 2, -1] += blurred[:, -1]

    # 2) Exposure + fast C1-smooth algebraic filmic shoulder above knee 0.56 (no tanh / no fancy mask!)
    if exposure != 1.0:
        rgb *= F32(exposure)
    knee = F32(0.56)
    span = F32(0.44)
    d = np.maximum(rgb - knee, F32(0.0))
    np.minimum(rgb, knee, out=rgb)
    rgb += (span * d) / (span + d)

    # 3) Cached elliptical corner vignette
    if vig_str > 0.0:
        vkey = (H, W, int(round(vig_str * 1000)))
        vmask = _XMAS_VIG_CACHE.get(vkey)
        if vmask is None:
            if len(_XMAS_VIG_CACHE) >= 8:
                _XMAS_VIG_CACHE.clear()
            ny = np.linspace(-1.0, 1.0, H, dtype=F32)[:, None]
            nx = np.linspace(-1.0, 1.0, W, dtype=F32)[None, :]
            r2 = (nx * nx + ny * ny) * F32(0.5)
            vmask = np.clip(F32(1.0) - F32(vig_str) * r2, F32(0.25), F32(1.0))[..., None]
            _XMAS_VIG_CACHE[vkey] = vmask
        rgb *= vmask

    np.clip(rgb, F32(0.0), F32(1.0), out=rgb)


def _draw_mini_scarf_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos: np.ndarray,
    yaw: float,
    scale: float,
    neck_y: float,
    col_a: np.ndarray,
    col_b: np.ndarray,
    t: float,
    light_dir: np.ndarray,
    point_lights,
) -> None:
    """Cute tiny festive knit scarf collar + swaying tail (baked into character sprite!)."""
    R = _rot_y(yaw)
    sc = float(scale)
    sw = 0.04 * math.sin(t * 2.8 + float(pos[0]))
    c_l = pos + F32(sc) * (R @ np.array([-0.10, neck_y, 0.04], F32))
    c_r = pos + F32(sc) * (R @ np.array([0.10, neck_y, 0.04], F32))
    draw_capsule_3d(
        fb, cam, c_l, c_r, 0.048 * sc, col_a, color_b=col_b,
        mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.12,
    )
    tail0 = pos + F32(sc) * (R @ np.array([0.09, neck_y - 0.02, 0.07], F32))
    tail1 = pos + F32(sc) * (R @ np.array([0.13 + sw, neck_y - 0.24, 0.09], F32))
    draw_capsule_3d(
        fb, cam, tail0, tail1, 0.036 * sc, col_b, r1=0.028 * sc, color_b=col_a,
        mat_id=MAT_CHAR, light_dir=light_dir, point_lights=point_lights, spec=0.12,
    )


# -----------------------------------------------------------------------------
# Dynamic Pool & Exact 3D Character Depth-Sprite Cache Structures (Tiny O(1) RAM!)
# -----------------------------------------------------------------------------
@dataclass
class _CharSpriteEntry:
    rgb: np.ndarray
    dz: np.ndarray
    mat: np.ndarray
    solid: np.ndarray
    aura_mask: np.ndarray | None
    aura_rgb: np.ndarray | None
    ax: float
    ay: float
    rel_yaw: float
    cam_elev: float
    sc_px: float
    z_scale: float
    state_key: tuple
    render_frame: int
    render_t: float


@dataclass
class _HeartParticle:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    age: float
    life: float
    scale: float
    yaw: float
    col: np.ndarray


@dataclass
class _ComicPop:
    x: float
    y: float
    z: float
    text: str
    col: tuple[float, float, float]
    age: float = 0.0
    life: float = 2.6


# -----------------------------------------------------------------------------
# ChristmasScene — All 8 Friends, 5 Vignettes, 3 Variants, Zero-Whip Camera!
# -----------------------------------------------------------------------------
class ChristmasScene(Scene):
    """LLM-tan Christmas — all 7 LLM-tans + stick-body Claude celebrating together in 3D."""

    key = "christmas"
    title = "LLM-tan Christmas"
    subtitle = "LLM-tans & Claude decorating, gifting, toasting & celebrating"
    default_genre = "liquid"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.28
    gamma = 0.90
    floor = 0.048
    edges = False
    variants = ("cozy_lodge", "starlight_chapel", "snowy_courtyard")
    variant_labels = (
        "Fireside Lodge",
        "Starlight Hall",
        "Snowy Courtyard",
    )

    def __init__(self, app=None, seed=None):
        super().__init__(app, seed)
        if self.rng is None:
            self.rng = np.random.default_rng(1225)
        rng = self.rng

        self._fb: FrameBuffer3D | None = None
        self._held = None
        self._cam = Camera3D(pos=(0.0, 2.52, 7.10), target=(0.0, 2.08, -1.68), fov_deg=53.0, W=140, H=88)

        # Exact 3D character depth-sprite cache (100% public Camera3D/FrameBuffer3D API, <300 KB RAM!)
        self._char_sprites: dict[str, _CharSpriteEntry] = {}
        self._sprite_fb: FrameBuffer3D | None = None
        self._sprite_cam = Camera3D(W=48, H=64)
        self._tint_buf = np.ones(3, F32)
        self._frame_seq = 0

        # Static 3D world layer cache (backdrop + arch + static hearth/tree/nativity/garland; ~0.5 MB RAM!)
        # Automatically refreshes EVERY frame during camera pans and every ~4 frames (~7.5 Hz) during steady shots!
        self._static_rgb: np.ndarray | None = None
        self._static_zbuf: np.ndarray | None = None
        self._static_matbuf: np.ndarray | None = None
        self._static_look = ""
        self._static_t = -1e9
        self._static_cam_pos = np.zeros(3, F32)
        self._static_cam_tgt = np.zeros(3, F32)
        self._static_cam_fov = 0.0
        self._static_cam_roll = 0.0
        self._static_lmg_a = -1.0

        # Smooth velocity-capped camera state (ZERO darting / ZERO whip-pans!)
        self._cam_pos = np.array([0.0, 2.52, 7.10], F32)
        self._cam_tgt = np.array([0.0, 2.08, -1.68], F32)
        self._cam_fov = 53.0
        self._cam_roll = 0.0
        self._cam_snap = True

        # Non-repeating gentle organic camera & light drifts
        self._drift_x = Drift(period=11.2, seed=int(rng.integers(1 << 30)))
        self._drift_y = Drift(period=13.7, seed=int(rng.integers(1 << 30)))
        self._drift_z = Drift(period=15.4, seed=int(rng.integers(1 << 30)))

        # Smoothed telemetry envelopes
        self._kick_s = 0.0
        self._snare_s = 0.0
        self._lead_s = 0.25
        self._pad_s = 0.42
        self._energy_s = 0.46
        self._beat_pulse = 0.0
        self._last_bar = -1
        self._last_track = -1
        self._last_section = ""
        self._was_drop = False
        self._was_breakdown = False
        self._last_beat_idx = -1

        # Procedural Vignette Director (non-looping shuffled bag!)
        self._vig_idx = 0
        self._vig = "celebration"
        self._vig_t = 0.0
        self._vig_dur = 11.4
        self._vig_bars_left = 7
        self._vig_bag: list[str] = ["decorate", "gifts", "toast", "nativity"]
        self._vig_pan_dir = 1.0 if rng.random() < 0.5 else -1.0
        self._vig_side = 1.0 if rng.random() < 0.5 else -1.0
        self._vig_fov_off = 0.0
        self._vig_count = 0

        # Procedural Gift Exchange Pairings (Cloud <-> Local, reshuffled every `gifts` vignette!)
        self._gift_pairs: list[tuple[str, str, int, str]] = []
        self._gift_popped_flags: list[bool] = [False, False, False, False]
        self._roll_gift_pairs()

        # Occasional "Merry Christmas /lmg/!" Glowing Christmas Lights Marquee Timer
        # Starts OFF so opening frames stay airy & uncluttered; glows ~8.5s every ~26-34s!
        self._lmg_on = False
        self._lmg_t = 0.0
        self._lmg_hold = 8.5
        self._lmg_off_elapsed = 0.0
        self._lmg_next_off_dur = float(rng.uniform(19.0, 24.0))
        self._lmg_alpha = 0.0

        # Smoothly interpolated 3D poses for ALL 8 friends (no teleports between vignettes!)
        self._char_pos: dict[str, np.ndarray] = {}
        self._char_yaw: dict[str, float] = {}
        self._init_char_poses()
        self._blink_t = rng.uniform(1.5, 4.5, len(ALL_FRIENDS)).astype(F32)

        # Cached dynamic prop anchors returned from christmas_props each frame
        self._dove_world = np.array([0.0, 4.38, -2.65], F32)
        self._bauble_world = np.array([0.86, 1.04, -1.56], F32)
        self._manger_world = np.array([3.78, 0.85, -2.35], F32)
        self._fire_world = np.array([-4.15, 0.72, -3.35], F32)
        self._ladder_top = np.array([-1.36, 1.13, -1.58], F32)
        self._bauble_sway = 0.0
        self._clink_flash = 0.0
        self._pop_cd = 1.8

        # Lean fixed-size 3D Snowflake Pool (112 flakes -> ~3 KB RAM!)
        self._n_snow = 112
        self._snow_pos = np.column_stack(
            (
                rng.uniform(-7.2, 7.2, self._n_snow),
                rng.uniform(0.2, 6.4, self._n_snow),
                rng.uniform(-8.6, 5.2, self._n_snow),
            )
        ).astype(F32)
        self._snow_spd = rng.uniform(0.42, 0.92, self._n_snow).astype(F32)
        self._snow_ph = rng.uniform(0.0, math.tau, self._n_snow).astype(F32)
        self._snow_rad = rng.uniform(0.042, 0.078, self._n_snow).astype(F32)

        # Lean fixed-size Warm Golden Stardust / Hearth Embers / Gift Sparkles (48 slots)
        self._n_sp = 48
        self._sp_pos = np.zeros((self._n_sp, 3), F32)
        self._sp_vel = np.zeros((self._n_sp, 3), F32)
        self._sp_life = np.zeros(self._n_sp, F32)
        self._sp_max = np.ones(self._n_sp, F32)
        self._sp_col = np.ones((self._n_sp, 3), F32)
        self._sp_size = np.full(self._n_sp, F32(0.08), F32)
        self._sp_cur = 0

        # Ambient floating cozy golden motes (28 warm dust sparkles)
        self._mote_base = np.column_stack(
            (
                rng.uniform(-4.8, 4.8, 28),
                rng.uniform(0.65, 4.6, 28),
                rng.uniform(-3.6, 2.2, 28),
            )
        ).astype(F32)
        self._mote_ph = rng.uniform(0.0, math.tau, 28).astype(F32)

        # 3D Floating Pink & Gold Hearts (max 10) + Hack-native ASCII Comic Pops (max 2)
        self._hearts: list[_HeartParticle] = []
        self._pops: list[_ComicPop] = []

    # ------------------------------------------------------------------ lifecycle
    def _look_key(self) -> str:
        return self.variants[self.variant % len(self.variants)]

    def resize(self, w: int, h: int) -> None:
        self._held = None
        self._char_sprites.clear()
        self._static_t = -1e9
        if self._fb is not None:
            self._fb.resize(max(2, h * 2), max(1, w))

    def on_variant(self) -> None:
        self._held = None
        # Do NOT clear `_char_sprites`: `state_key` tracks `outdoor`, so lodge <-> chapel reuses sprites instantly!
        self._static_t = -1e9
        self._cam_snap = True

    def on_enter(self) -> None:
        self._held = None
        self._char_sprites.clear()
        self._static_t = -1e9
        self._cam_snap = True
        self._init_char_poses()
        # Seed a few gentle warm golden embers/sparkles so frame 0 glows warmly
        for _ in range(8):
            self._spawn_sparkle(
                self._fire_world + np.array([self.rng.uniform(-0.3, 0.3), self.rng.uniform(0.1, 0.5), 0.1], F32),
                np.array([self.rng.uniform(-0.18, 0.18), self.rng.uniform(0.35, 0.75), self.rng.uniform(-0.1, 0.18)], F32),
                _C_EMBER_INIT,
                life=float(self.rng.uniform(1.2, 2.2)),
                size=0.075,
            )

    def on_exit(self) -> None:
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        if self._sprite_fb is not None:
            self._sprite_fb.release()
            self._sprite_fb = None
        self._static_rgb = None
        self._static_zbuf = None
        self._static_matbuf = None
        self._static_t = -1e9
        self._char_sprites.clear()
        self._held = None

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 36 or self.h < 16:
            return None
        return (
            int(self.w * 0.14),
            int(self.h * 0.14),
            max(12, int(self.w * 0.72)),
            max(6, int(self.h * 0.60)),
        )

    # ------------------------------------------------------------------ pairings & vignette director
    def _roll_gift_pairs(self) -> None:
        """Create 4 randomized Cloud <-> Local gift-giving pairs with funny surprises."""
        rng = self.rng
        clouds = list(CLOUD_SQUAD)
        locals_ = list(LOCAL_SQUAD)
        rng.shuffle(clouds)
        rng.shuffle(locals_)
        styles = list(range(len(_GIFT_BOX_STYLES)))
        rng.shuffle(styles)
        pairs: list[tuple[str, str, int, str]] = []
        for i in range(4):
            # Alternate who is gifting to whom so both Cloud->Local and Local->Cloud shine!
            if (i + int(rng.integers(0, 2))) % 2 == 0:
                giver, recv = clouds[i], locals_[i]
            else:
                giver, recv = locals_[i], clouds[i]
            surp_kind, _ = _SURPRISE_BY_RECEIVER.get(recv, ("star_plush", "FOR ME?! <3"))
            pairs.append((giver, recv, styles[i % len(styles)], surp_kind))
        self._gift_pairs = pairs
        self._gift_popped_flags = [False, False, False, False]

    def _target_char_layout(self, vig: str) -> dict[str, tuple[np.ndarray, float]]:
        """Desired (pos3, yaw) for all 8 friends in the requested vignette."""
        out: dict[str, tuple[np.ndarray, float]] = {}

        if vig == "celebration":
            # Grand wide cozy semicircle: ALL 8 friends clearly separated + UNOBSTRUCTED crackling Fireplace & Nativity!
            out["dipsy"] = (np.array([-3.75, 0.0, 1.32], F32), 0.42)
            out["mini"] = (np.array([-2.05, 0.0, 1.05], F32), 0.24)
            out["claude"] = (np.array([-1.34, 0.0, -0.25], F32), 0.18)
            out["gemma"] = (np.array([-0.54, 0.0, 1.24], F32), 0.08)
            out["neon"] = (np.array([0.56, 0.0, 1.20], F32), -0.08)
            out["chonk"] = (np.array([1.36, 0.0, -0.35], F32), -0.28)
            out["kimi"] = (np.array([2.06, 0.0, 1.02], F32), -0.24)
            out["inky"] = (np.array([3.68, 0.0, 1.28], F32), -0.44)

        elif vig == "decorate":
            # Hilarious tree-decorating choreography with WIDE-OPEN sightline to fireplace, ladder, tree & Nativity:
            # Claude wobbling tangled on the step-ladder + Gemma smugly pointing + Chonk batting bauble!
            out["claude"] = (self._ladder_top.copy(), 0.32)
            out["gemma"] = (np.array([-2.04, 0.0, -0.54], F32), 0.56)
            # Chonk stands right beside the low dangling crimson-gold bauble, 100% unobstructed!
            bx, bz = float(self._bauble_world[0]), float(self._bauble_world[2])
            cx_ch, cz_ch = bx + 0.46, bz + 0.46
            out["chonk"] = (np.array([cx_ch, 0.0, cz_ch], F32), _yaw_toward(cx_ch, cz_ch, bx, bz))
            # Friends framing cleanly on left & right wings handing ornaments & cheering (ZERO overlap!)
            out["dipsy"] = (np.array([-3.68, 0.0, 1.28], F32), 0.50)
            out["mini"] = (np.array([-2.52, 0.0, 1.38], F32), 0.34)
            out["neon"] = (np.array([2.12, 0.0, 1.26], F32), -0.36)
            out["kimi"] = (np.array([2.96, 0.0, 0.52], F32), -0.50)
            out["inky"] = (np.array([3.78, 0.0, 1.10], F32), -0.62)

        elif vig == "gifts":
            # 4 facing Cloud <-> Local gift-exchange pairs cleanly framed across the cozy hearth rug!
            pair_centers = (
                (0.00, 1.08, 0.98),   # Hero front center duo!
                (-2.35, 0.32, 0.84),  # Cozy fireside left duo
                (2.35, 0.32, 0.84),   # Nativity-side right duo
                (0.00, -0.68, 0.88),  # Tree-side center-back duo
            )
            for idx, (giver, recv, _, _) in enumerate(self._gift_pairs):
                px, pz, sep = pair_centers[idx]
                gx, gz = px - sep * 0.52, pz + (0.06 if idx == 0 else 0.0)
                rx, rz = px + sep * 0.52, pz - (0.04 if idx == 0 else 0.0)
                out[giver] = (np.array([gx, 0.0, gz], F32), 1.06)
                out[recv] = (np.array([rx, 0.0, rz], F32), -1.06)

        elif vig == "toast":
            # All 8 friends in a graceful sweeping fellowship U-arc clinking mugs (hearth & Nativity still glow!)
            arc = (
                ("dipsy", -3.48, 0.98),
                ("mini", -2.32, 0.48),
                ("claude", -1.42, 0.90),
                ("gemma", -0.46, 1.18),
                ("neon", 0.46, 1.16),
                ("chonk", 1.42, 0.86),
                ("kimi", 2.32, 0.46),
                ("inky", 3.48, 0.94),
            )
            for name, ax, az in arc:
                yaw = _yaw_toward(ax, az, 0.0, 3.8)
                out[name] = (np.array([ax, 0.0, az], F32), yaw)

        else:  # "nativity"
            # Serene reverent Renaissance framing admiring the illuminated Nativity Set at NATIVITY_POS!
            mx, mz = float(self._manger_world[0]), float(self._manger_world[2])
            spots = (
                ("gemma", 2.22, -1.68),
                ("dipsy", 1.56, -0.58),
                ("claude", 5.32, -1.42),
                ("kimi", 5.18, -0.62),
                ("neon", 1.08, -1.58),
                ("mini", 1.02, 0.14),
                ("chonk", 2.48, -2.42),
                ("inky", 5.92, -1.78),
            )
            for name, sx, sz in spots:
                yaw = _yaw_toward(sx, sz, mx, mz)
                out[name] = (np.array([sx, 0.0, sz], F32), yaw)

        return out

    def _init_char_poses(self) -> None:
        layout = self._target_char_layout(self._vig)
        for name in ALL_FRIENDS:
            p, y = layout[name]
            self._char_pos[name] = p.copy()
            self._char_yaw[name] = float(y)

    def _pick_next_vignette(self, is_drop: bool, is_breakdown: bool, section: str) -> None:
        """Advance to a fresh procedural vignette using a shuffled non-repeating bag."""
        rng = self.rng
        prev = self._vig
        sec_l = section.lower()

        if not self._vig_bag:
            self._vig_bag = [v for v in VIGNETTES if v != prev]
            rng.shuffle(self._vig_bag)

        # Gentle musical affinity without breaking variety:
        # On serene breakdowns prefer `nativity` or `celebration` if in bag; on hype drops prefer `toast`/`gifts`/`decorate`
        chosen = None
        if is_breakdown or "breakdown" in sec_l or "ambient" in sec_l:
            for cand in ("nativity", "celebration"):
                if cand in self._vig_bag:
                    chosen = cand
                    break
        elif is_drop:
            for cand in ("gifts", "toast", "decorate"):
                if cand in self._vig_bag:
                    chosen = cand
                    break

        if chosen is None:
            chosen = self._vig_bag.pop(0)
        else:
            self._vig_bag.remove(chosen)

        self._vig = chosen
        self._vig_idx = VIGNETTES.index(chosen)
        self._vig_t = 0.0
        self._vig_count += 1
        self._vig_pan_dir = -self._vig_pan_dir if rng.random() < 0.72 else self._vig_pan_dir
        self._vig_side = -1.0 if rng.random() < 0.5 else 1.0
        self._vig_fov_off = float(rng.uniform(-1.6, 1.6))

        if chosen == "nativity":
            self._vig_dur = float(rng.uniform(11.5, 14.5))
            self._vig_bars_left = int(rng.integers(6, 9))
        elif chosen == "gifts":
            self._vig_dur = float(rng.uniform(12.5, 15.5))
            self._vig_bars_left = int(rng.integers(7, 10))
            self._roll_gift_pairs()
        else:
            self._vig_dur = float(rng.uniform(11.0, 14.5))
            self._vig_bars_left = int(rng.integers(6, 9))

        # Clear stale comic pops cleanly on every vignette transition!
        self._pops.clear()

    # ------------------------------------------------------------------ particles & pops
    def _spawn_sparkle(self, pos, vel, col, life: float = 1.4, size: float = 0.085) -> None:
        idx = self._sp_cur % self._n_sp
        self._sp_cur += 1
        self._sp_pos[idx] = v3(pos)
        self._sp_vel[idx] = v3(vel)
        self._sp_life[idx] = F32(life)
        self._sp_max[idx] = F32(max(life, 0.1))
        self._sp_col[idx] = v3(col)
        self._sp_size[idx] = F32(size)

    def _burst_sparkles(self, origin: np.ndarray, count: int, palette: tuple[np.ndarray, ...], speed: float = 1.1) -> None:
        rng = self.rng
        for _ in range(count):
            ang = float(rng.uniform(0.0, math.tau))
            rad = float(rng.uniform(0.25, 1.0)) * speed
            vel = np.array(
                [math.cos(ang) * rad, float(rng.uniform(0.45, 1.35)) * speed, math.sin(ang) * rad],
                F32,
            )
            col = palette[int(rng.integers(0, len(palette)))]
            self._spawn_sparkle(
                origin + np.array([rng.uniform(-0.12, 0.12), rng.uniform(-0.08, 0.14), rng.uniform(-0.12, 0.12)], F32),
                vel,
                col,
                life=float(rng.uniform(0.95, 1.85)),
                size=float(rng.uniform(0.065, 0.115)),
            )

    def _spawn_hearts(self, origin: np.ndarray, count: int = 3) -> None:
        rng = self.rng
        for _ in range(count):
            if len(self._hearts) >= 6:
                self._hearts.pop(0)
            self._hearts.append(
                _HeartParticle(
                    x=float(origin[0] + rng.uniform(-0.28, 0.28)),
                    y=float(origin[1] + rng.uniform(0.05, 0.25)),
                    z=float(origin[2] + rng.uniform(-0.18, 0.18)),
                    vx=float(rng.uniform(-0.22, 0.22)),
                    vy=float(rng.uniform(0.55, 0.92)),
                    vz=float(rng.uniform(-0.14, 0.16)),
                    age=0.0,
                    life=float(rng.uniform(2.0, 3.1)),
                    scale=float(rng.uniform(0.20, 0.30)),
                    yaw=float(rng.uniform(-0.5, 0.5)),
                    col=_C_HEART_PAL[int(rng.integers(0, len(_C_HEART_PAL)))],
                )
            )

    def _spawn_pop(self, pos: np.ndarray, text: str, col: tuple[float, float, float], life: float = 2.6) -> None:
        if len(self._pops) >= 2:
            self._pops.pop(0)
        self._pops.append(_ComicPop(float(pos[0]), float(pos[1]), float(pos[2]), text, col, 0.0, life))

    # ------------------------------------------------------------------ camera director
    def _desired_camera(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Compute serene desired (pos, tgt, fov, roll) for the active vignette."""
        u = clamp(self._vig_t / max(self._vig_dur, 1.0), 0.0, 1.0)
        su = _smoothstep(u)
        dx = float(self._drift_x.value())
        dy = float(self._drift_y.value())
        dz = float(self._drift_z.value())
        d = self._vig_pan_dir
        s = self._vig_side

        # Gentle camera headroom lift whenever the /lmg/ marquee glows so it sits cleanly ABOVE the Dove!
        lmg_lift = 0.28 * self._lmg_alpha
        lmg_back = 0.35 * self._lmg_alpha

        if self._vig == "celebration":
            # Grand Cozy Wide: frames Dove topper cleanly below HUD & /lmg/ + opens Fireplace & Nativity!
            pan = (su - 0.5) * 0.90 * d + dx * 0.20
            push = (su - 0.5) * 0.28
            pos = np.array([pan, 2.58 + dy * 0.10, 7.55 - push + dz * 0.14 + lmg_back], F32)
            tgt = np.array([pan * 0.20, 2.22 + dy * 0.04 + lmg_lift, -1.68], F32)
            fov = 54.0 + self._vig_fov_off * 0.4
            roll = 0.004 * math.sin(self.t * 0.35)

        elif self._vig == "decorate":
            # Medium-wide comedy framing: Claude wobbling tangled on ladder + Gemma pointing + Chonk batting bauble!
            pan = (su - 0.5) * 0.74 * d + dx * 0.14
            pos = np.array([-0.08 + pan, 2.38 + dy * 0.08, 6.28 - su * 0.22 + lmg_back], F32)
            tgt = np.array([-0.06 + pan * 0.16, 2.18 + dy * 0.04 + lmg_lift, -1.80], F32)
            fov = 53.0 + self._vig_fov_off * 0.4
            roll = 0.004 * math.sin(self.t * 0.42)

        elif self._vig == "gifts":
            # Cozy hero framing of ALL 4 gift-opening pairs (front hero pair close-up!) + full Dove tree behind!
            pan = (su - 0.5) * 0.68 * d + dx * 0.14
            pos = np.array([0.08 * s + pan, 2.02 + dy * 0.08, 5.72 - su * 0.22 + lmg_back], F32)
            tgt = np.array([pan * 0.16, 1.78 + dy * 0.03 + lmg_lift, -0.35], F32)
            fov = 51.5 + self._vig_fov_off * 0.5
            roll = 0.003 * math.sin(self.t * 0.40)

        elif self._vig == "toast":
            # Warm fellowship U-arc glide as all 8 friends raise & clink steaming cocoa mugs under the Dove tree!
            pan = (su - 0.5) * 1.05 * d + dx * 0.16
            pos = np.array([pan, 2.34 + dy * 0.08, 6.72 - su * 0.20 + lmg_back], F32)
            tgt = np.array([pan * 0.22, 2.14 + dy * 0.03 + lmg_lift, -0.95], F32)
            fov = 53.0 + self._vig_fov_off * 0.4
            roll = 0.004 * math.sin(self.t * 0.45)

        else:  # "nativity"
            # Reverent, serene candlelit glide framing Baby Jesus in the illuminated Nativity Set + admiring friends!
            pan = (su - 0.5) * 0.55 * d + dx * 0.08
            pos = np.array([2.65 + pan, 1.90 + dy * 0.06, 1.85 - su * 0.22], F32)
            tgt = np.array([3.72 + pan * 0.12, 1.26 + dy * 0.02, -2.42], F32)
            fov = 48.0 + self._vig_fov_off * 0.4
            roll = 0.0

        return pos, tgt, fov, roll

    def _step_camera(self, dt: float) -> None:
        """Velocity-capped exponential camera damping (ZERO darting, ZERO whip-pans!)."""
        want_pos, want_tgt, want_fov, want_roll = self._desired_camera()
        if self._cam_snap or dt <= 0.0:
            self._cam_pos[:] = want_pos
            self._cam_tgt[:] = want_tgt
            self._cam_fov = want_fov
            self._cam_roll = want_roll
            self._cam_snap = False
            return

        # Smooth exponential damping capped at <= 3.0 u/s (pos) and <= 2.4 u/s (tgt)
        a_pos = 1.0 - math.exp(-dt * 1.85)
        dp = (want_pos - self._cam_pos) * F32(a_pos)
        dp_len = float(np.linalg.norm(dp))
        max_p = 3.0 * dt
        if dp_len > max_p and dp_len > 1e-6:
            dp = dp * F32(max_p / dp_len)
        self._cam_pos = self._cam_pos + dp

        a_tgt = 1.0 - math.exp(-dt * 2.05)
        dtg = (want_tgt - self._cam_tgt) * F32(a_tgt)
        dtg_len = float(np.linalg.norm(dtg))
        max_t = 2.4 * dt
        if dtg_len > max_t and dtg_len > 1e-6:
            dtg = dtg * F32(max_t / dtg_len)
        self._cam_tgt = self._cam_tgt + dtg

        a_fov = 1.0 - math.exp(-dt * 1.8)
        dfov = (want_fov - self._cam_fov) * a_fov
        max_f = 7.5 * dt
        self._cam_fov += clamp(dfov, -max_f, max_f)
        self._cam_roll += (want_roll - self._cam_roll) * (1.0 - math.exp(-dt * 2.2))

    # ------------------------------------------------------------------ update
    def update(self, dt: float, telem: Telemetry | None = None):
        super().update(dt, telem)
        self._frame_seq += 1
        dt_c = min(0.08, max(0.0, float(dt)))
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)

        self._drift_x.step(dt_c)
        self._drift_y.step(dt_c)
        self._drift_z.step(dt_c)

        kick = _safe_f(getattr(telem, "kick_env", 0.0), 0.0, 0.0, 1.0)
        snare = _safe_f(getattr(telem, "snare_env", 0.0), 0.0, 0.0, 1.0)
        lead = _safe_f(getattr(telem, "lead_env", 0.25), 0.25, 0.0, 1.0)
        pad = _safe_f(getattr(telem, "pad_env", 0.42), 0.42, 0.0, 1.0)
        energy = _safe_f(getattr(telem, "energy", 0.46), 0.46, 0.0, 1.0)
        beat_ph = _safe_f(getattr(telem, "beat_phase", 0.0), 0.0, 0.0, 1.0)
        is_drop = bool(getattr(telem, "is_drop", False))
        is_breakdown = bool(getattr(telem, "is_breakdown", False))
        bar_idx = int(getattr(telem, "bar_index", 0) or 0)
        track_idx = int(getattr(telem, "track_index", 0) or 0)
        section = str(getattr(telem, "section", "") or "")

        a_fast = 1.0 - math.exp(-dt_c * 20.0)
        a_med = 1.0 - math.exp(-dt_c * 9.0)
        a_slow = 1.0 - math.exp(-dt_c * 4.0)
        self._kick_s += (kick - self._kick_s) * a_fast
        self._snare_s += (snare - self._snare_s) * a_fast
        self._lead_s += (lead - self._lead_s) * a_med
        self._pad_s += (pad - self._pad_s) * a_slow
        self._energy_s += (energy - self._energy_s) * a_slow
        self._beat_pulse = 0.5 + 0.5 * math.cos(beat_ph * math.tau)

        drop_entered = is_drop and not self._was_drop
        brk_entered = is_breakdown and not self._was_breakdown
        track_changed = (self._last_track >= 0) and (track_idx != self._last_track)
        sec_changed = bool(self._last_section) and (section != self._last_section)
        self._was_drop = is_drop
        self._was_breakdown = is_breakdown
        self._last_track = track_idx
        self._last_section = section

        bar_adv = (self._last_bar >= 0) and (bar_idx > self._last_bar)
        self._last_bar = bar_idx
        if bar_adv:
            self._vig_bars_left -= 1

        # 1) Vignette Director (minimum 9.0s hold so shots feel calm, rich & unhurried!)
        self._vig_t += dt_c
        need_next = False
        if self._vig_t >= self._vig_dur:
            need_next = True
        elif self._vig_t >= 9.0 and (drop_entered or brk_entered or track_changed or sec_changed):
            need_next = True
        elif self._vig_t >= 9.5 and self._vig_bars_left <= 0:
            need_next = True
        if need_next:
            self._pick_next_vignette(is_drop=is_drop, is_breakdown=is_breakdown, section=section)

        # 2) Occasional "Merry Christmas /lmg/!" Glowing Christmas Lights Marquee Timer
        # Smooth 1.2s fade-in, ~6.1s glow plateau, 1.2s fade-out (~8.5s total); OFF for ~24-32s between!
        if self._lmg_on:
            self._lmg_t += dt_c
            fade_dur = 1.2
            if self._lmg_t < fade_dur:
                self._lmg_alpha = _smoothstep(self._lmg_t / fade_dur)
            elif self._lmg_t < self._lmg_hold - fade_dur:
                self._lmg_alpha = 1.0
            elif self._lmg_t < self._lmg_hold:
                self._lmg_alpha = 1.0 - _smoothstep((self._lmg_t - (self._lmg_hold - fade_dur)) / fade_dur)
            else:
                self._lmg_on = False
                self._lmg_alpha = 0.0
                self._lmg_t = 0.0
                self._lmg_off_elapsed = 0.0
                self._lmg_next_off_dur = float(self.rng.uniform(25.0, 33.0))
        else:
            self._lmg_alpha = 0.0
            self._lmg_off_elapsed += dt_c
            trigger_lmg = (self._lmg_off_elapsed >= self._lmg_next_off_dur) or (
                drop_entered and self._lmg_off_elapsed >= 20.0
            )
            if trigger_lmg:
                self._lmg_on = True
                self._lmg_t = 0.0
                self._lmg_hold = float(self.rng.uniform(8.2, 9.2))

        # 3) Smoothly glide ALL 8 friends toward their current vignette slots
        target_layout = self._target_char_layout(self._vig)
        a_ch = 1.0 - math.exp(-dt_c * 3.6)
        for name in ALL_FRIENDS:
            tp, ty = target_layout[name]
            cur_p = self._char_pos[name]
            # Smooth XZ glide; Y tracks step-ladder cleanly
            dp = (tp - cur_p) * F32(a_ch)
            dlen = float(np.linalg.norm(dp))
            max_ch = 3.8 * dt_c
            if dlen > max_ch and dlen > 1e-6:
                dp = dp * F32(max_ch / dlen)
            self._char_pos[name] = cur_p + dp
            self._char_yaw[name] = _wrap_ang(self._char_yaw[name] + _wrap_ang(ty - self._char_yaw[name]) * a_ch)

        # 4) Step smooth velocity-capped camera
        self._step_camera(dt_c)

        # 5) Character blinks
        self._blink_t -= F32(dt_c)
        reset_b = self._blink_t < F32(-0.12)
        if reset_b.any():
            self._blink_t[reset_b] = self.rng.uniform(2.6, 5.4, int(reset_b.sum())).astype(F32)

        # 6) Vignette-specific interactive events (bauble bat, gift pop-open, toast clink, embers!)
        self._clink_flash = max(0.0, self._clink_flash - dt_c * 2.2)
        self._pop_cd = max(0.0, self._pop_cd - dt_c)

        if self._vig == "decorate":
            # Chonk vigorously bats the low shiny tree bauble!
            bat_cyc = math.sin(self.t * 5.8)
            self._bauble_sway = 0.42 * math.sin(self.t * 4.4) + 0.16 * math.sin(self.t * 8.8)
            if bat_cyc > 0.92 and self.rng.random() < dt_c * 8.0:
                self._burst_sparkles(
                    self._bauble_world,
                    4,
                    _C_BAUBLE_PAL,
                    speed=0.75,
                )
            if self._pop_cd <= 0.0 and self._vig_t > 1.4:
                pick = int(self.rng.integers(0, 3))
                if pick == 0:
                    txt = _DECORATE_POPS_CLAUDE[int(self.rng.integers(0, len(_DECORATE_POPS_CLAUDE)))]
                    self._spawn_pop(self._char_pos["claude"] + v3(0.0, 1.82, 0.0), txt, (1.00, 0.80, 0.62))
                elif pick == 1:
                    txt = _DECORATE_POPS_GEMMA[int(self.rng.integers(0, len(_DECORATE_POPS_GEMMA)))]
                    self._spawn_pop(self._char_pos["gemma"] + v3(0.0, 1.92, 0.0), txt, (0.58, 0.90, 1.00))
                else:
                    txt = _DECORATE_POPS_CHONK[int(self.rng.integers(0, len(_DECORATE_POPS_CHONK)))]
                    self._spawn_pop(self._char_pos["chonk"] + v3(0.0, 1.85, 0.0), txt, (1.00, 0.76, 0.36))
                self._pop_cd = float(self.rng.uniform(3.2, 4.6))
        elif self._vig == "celebration":
            self._bauble_sway = 0.24 * math.sin(self.t * 3.6)
        else:
            self._bauble_sway *= math.exp(-dt_c * 2.5)

        if self._vig == "gifts":
            u_g = self._vig_t / max(self._vig_dur, 1.0)
            # Hero front pair pops first around u=0.30, companion pairs pop staggered shortly after!
            thresholds = (0.30, 0.42, 0.48, 0.54)
            for idx, (giver, recv, _, surp_kind) in enumerate(self._gift_pairs):
                if not self._gift_popped_flags[idx] and u_g >= thresholds[idx]:
                    self._gift_popped_flags[idx] = True
                    mid = 0.5 * (self._char_pos[giver] + self._char_pos[recv]) + v3(0.0, 1.05, 0.0)
                    self._burst_sparkles(
                        mid,
                        10 if idx == 0 else 5,
                        _C_GIFT_PAL,
                        speed=1.15,
                    )
                    self._spawn_hearts(mid + v3(0.0, 0.28, 0.0), count=3 if idx == 0 else 1)
                    if idx == 0 or (idx == 1 and self._pop_cd <= 0.0):
                        _, specific_txt = _SURPRISE_BY_RECEIVER.get(recv, ("star_plush", "FOR ME?! <3"))
                        txt = specific_txt if (idx == 0 or self.rng.random() < 0.65) else _GIFT_GENERAL_POPS[int(self.rng.integers(0, len(_GIFT_GENERAL_POPS)))]
                        self._spawn_pop(
                            self._char_pos[recv] + v3(0.0, 1.92, 0.0),
                            txt,
                            (1.00, 0.88, 0.52) if idx == 0 else (1.00, 0.72, 0.90),
                            life=3.0,
                        )
                        self._pop_cd = 2.8

        if self._vig == "toast":
            beat_idx = int(math.floor(self.t * 1.45))
            if beat_idx != self._last_beat_idx:
                self._last_beat_idx = beat_idx
                if beat_idx % 2 == 0:
                    self._clink_flash = 1.0
                    # Sparkle burst at clinking mug height between front pairs!
                    for pair_a, pair_b in (("gemma", "neon"), ("claude", "mini"), ("chonk", "kimi")):
                        mid = 0.5 * (self._char_pos[pair_a] + self._char_pos[pair_b]) + v3(0.0, 1.38, 0.25)
                        self._burst_sparkles(mid, 3, _C_TOAST_PAL, speed=0.65)
                    if self.rng.random() < 0.45:
                        self._spawn_hearts(v3(0.0, 1.65, 0.85), count=1)
            if self._pop_cd <= 0.0 and self._vig_t > 1.2:
                speaker = ("gemma", "neon", "claude", "dipsy", "kimi")[int(self.rng.integers(0, 5))]
                txt = _TOAST_POPS[int(self.rng.integers(0, len(_TOAST_POPS)))]
                self._spawn_pop(self._char_pos[speaker] + v3(0.0, 1.96, 0.0), txt, (1.00, 0.92, 0.58), life=2.5)
                self._pop_cd = float(self.rng.uniform(3.4, 5.0))

        if self._vig == "nativity":
            # Gentle warm golden stardust drifting peacefully up around the manger & Star of Bethlehem!
            if self.rng.random() < dt_c * 7.5:
                self._spawn_sparkle(
                    self._manger_world + np.array([self.rng.uniform(-0.85, 0.85), self.rng.uniform(0.05, 0.75), self.rng.uniform(-0.45, 0.45)], F32),
                    np.array([self.rng.uniform(-0.08, 0.08), self.rng.uniform(0.22, 0.48), self.rng.uniform(-0.08, 0.08)], F32),
                    _C_NAT_DUST_A if self.rng.random() < 0.7 else _C_NAT_DUST_B,
                    life=float(self.rng.uniform(1.8, 3.0)),
                    size=0.072,
                )

        # Gentle crackling hearth embers drifting upward in every vignette!
        if self.rng.random() < dt_c * (5.5 + 4.0 * self._kick_s):
            self._spawn_sparkle(
                self._fire_world + np.array([self.rng.uniform(-0.35, 0.35), self.rng.uniform(0.05, 0.35), self.rng.uniform(-0.15, 0.20)], F32),
                np.array([self.rng.uniform(-0.16, 0.16), self.rng.uniform(0.45, 0.95), self.rng.uniform(-0.10, 0.16)], F32),
                _C_EMBER_A if self.rng.random() < 0.6 else _C_EMBER_B,
                life=float(self.rng.uniform(0.9, 1.7)),
                size=0.068,
            )

        # 7) Advance 3D falling snow (wraps seamlessly inside window exterior or full courtyard!)
        self._snow_pos[:, 1] -= self._snow_spd * F32(dt_c)
        self._snow_pos[:, 0] += F32(0.26 * dt_c) * np.sin(F32(self.t * 1.15) + self._snow_ph)
        wrapped = self._snow_pos[:, 1] < F32(0.05)
        if wrapped.any():
            cnt = int(wrapped.sum())
            self._snow_pos[wrapped, 1] = self.rng.uniform(5.8, 6.6, cnt).astype(F32)
            self._snow_pos[wrapped, 0] = self.rng.uniform(-7.2, 7.2, cnt).astype(F32)

        # 8) Advance sparkles, 3D hearts & comic pops
        alive_s = self._sp_life > F32(0.0)
        if alive_s.any():
            self._sp_life[alive_s] -= F32(dt_c)
            self._sp_pos[alive_s] += self._sp_vel[alive_s] * F32(dt_c)
            self._sp_vel[alive_s, 1] -= F32(0.22 * dt_c)  # soft floaty gravity

        if self._hearts:
            nxt_h: list[_HeartParticle] = []
            for h in self._hearts:
                h.age += dt_c
                if h.age < h.life:
                    h.x += (h.vx + 0.18 * math.sin(self.t * 3.4 + h.yaw)) * dt_c
                    h.y += h.vy * dt_c
                    h.z += h.vz * dt_c
                    h.yaw += 0.9 * dt_c
                    nxt_h.append(h)
            self._hearts = nxt_h

        if self._pops:
            nxt_p: list[_ComicPop] = []
            for p in self._pops:
                p.age += dt_c
                if p.age < p.life:
                    nxt_p.append(p)
            self._pops = nxt_p

    # ------------------------------------------------------------------ analytic room / hall / courtyard
    def _render_world_backdrop(self, fb: FrameBuffer3D, cam: Camera3D, look: dict) -> None:
        """Ultra-fast row/col-sliced walls, ornate rugs, floor light pools & window-culled winter night sky!"""
        style = look["style"]
        indoor = bool(look["indoor"])
        t = self.t
        ux, uy, uz = cam.unnorm_rays()
        H, W = fb.H, fb.W
        cx, cy, cz = float(cam.pos[0]), float(cam.pos[1]), float(cam.pos[2])
        fire_flk = F32(0.88 + 0.14 * math.sin(t * 7.8) + 0.18 * self._kick_s)

        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        win_frost_data = None

        # --- 1. Indoor Ceiling, Side Walls & Back Wall FIRST (sliced to active rows/cols!) ---
        if indoor:
            # Ceiling (y = ROOM_CEIL_Y): ONLY rows where uy.max > 1e-4 (~top 25% of frame!)
            c_rows = np.flatnonzero(uy.max(axis=1) > F32(1e-4))
            if len(c_rows) > 0:
                ry0, ry1 = int(c_rows[0]), int(c_rows[-1]) + 1
                uy_c = uy[ry0:ry1]
                hit_c = uy_c > F32(1e-4)
                tc = np.where(hit_c, F32(ROOM_CEIL_Y - cy) / np.maximum(uy_c, F32(1e-4)), F32(1e9))
                wx = F32(cx) + tc * ux[ry0:ry1]
                wz = F32(cz) + tc * uz[ry0:ry1]
                in_c = (
                    hit_c
                    & (tc > F32(cam.near))
                    & (np.abs(wx) <= F32(ROOM_SIDE_X + 0.05))
                    & (wz >= F32(ROOM_BACK_Z - 0.05))
                    & (wz <= F32(10.0))
                )
                if in_c.any():
                    iy, ix = np.nonzero(in_c)
                    px, pz, zc = wx[iy, ix], wz[iy, ix], tc[iy, ix]
                    rib = (np.floor(px * F32(1.6)).astype(I32) & 1) == 0
                    ccol = np.where(rib[:, None], look["ceil_a"][None, :], look["ceil_b"][None, :])
                    glow_c = F32(0.55) / (F32(1.0) + px * px * F32(0.08) + (pz + F32(2.0)) ** 2 * F32(0.12))
                    gy = iy + ry0
                    fb.rgb[gy, ix] = ccol * (F32(1.12) + look["gold_col"] * glow_c[:, None])
                    fb.zbuf[gy, ix] = zc
                    fb.matbuf[gy, ix] = U8(MAT_WOOD if style == "lodge" else MAT_TERRAIN)

            # Side walls (x = ±ROOM_SIDE_X): ONLY columns where ray points toward each wall!
            for sgn in (-1.0, 1.0):
                plane_x = F32(sgn * ROOM_SIDE_X)
                s_cols = np.flatnonzero((ux.min(axis=0) < F32(-1e-4)) if sgn < 0.0 else (ux.max(axis=0) > F32(1e-4)))
                if len(s_cols) == 0:
                    continue
                x0, x1 = int(s_cols[0]), int(s_cols[-1]) + 1
                ux_s = ux[:, x0:x1]
                hit_s = (ux_s * F32(sgn)) > F32(1e-4)
                if not hit_s.any():
                    continue
                ts = np.where(hit_s, (plane_x - F32(cx)) / np.where(np.abs(ux_s) > F32(1e-4), ux_s, F32(sgn * 1e-4)), F32(1e9))
                wy = F32(cy) + ts * uy[:, x0:x1]
                wz = F32(cz) + ts * uz[:, x0:x1]
                in_s = (
                    hit_s
                    & (ts > F32(cam.near))
                    & (ts < fb.zbuf[:, x0:x1])
                    & (wy >= F32(-0.02))
                    & (wy <= F32(ROOM_CEIL_Y + 0.05))
                    & (wz >= F32(ROOM_BACK_Z - 0.05))
                    & (wz <= F32(10.0))
                )
                if in_s.any():
                    iy, ix = np.nonzero(in_s)
                    spy, spz, zs = wy[iy, ix], wz[iy, ix], ts[iy, ix]
                    if style == "lodge":
                        lp = (spy * F32(2.2)) % F32(1.0)
                        pl = lp < F32(0.11)
                        rnd = np.sin(np.clip((lp - F32(0.11)) * F32(1.0 / 0.89), F32(0.0), F32(1.0)) * F32(math.pi))
                        alb = np.where(
                            pl[:, None],
                            look["wall_groove"][None, :],
                            look["wall_b"][None, :] * F32(0.75) + look["wall_a"][None, :] * (F32(0.68) * rnd[:, None]),
                        )
                    else:
                        pl = ((spy * F32(1.6)) % F32(1.0)) < F32(0.08)
                        alb = np.where(pl[:, None], look["wall_groove"][None, :], look["wall_b"][None, :])
                    d2_sw = (spz + F32(1.45)) ** 2 * F32(0.26) + (spy - F32(3.25)) ** 2 * F32(0.32)
                    g_sw = F32(0.95 if style == "lodge" else 0.72) / (F32(1.0) + d2_sw)
                    if sgn < 0.0:
                        d2_hf = (spz + F32(3.2)) ** 2 * F32(0.16) + (spy - F32(1.4)) ** 2 * F32(0.22)
                        bounce = look["fire_col"] * ((F32(0.92) * fire_flk) / (F32(1.0) + d2_hf))[:, None]
                    else:
                        d2_nf = (spz + F32(2.3)) ** 2 * F32(0.18) + (spy - F32(1.7)) ** 2 * F32(0.24)
                        bounce = look["gold_col"] * (F32(0.76) / (F32(1.0) + d2_nf))[:, None]
                    gx = ix + x0
                    fb.rgb[iy, gx] = alb * (look["amb_sky"] * F32(1.30) + look["gold_col"] * g_sw[:, None] + bounce)
                    fb.zbuf[iy, gx] = zs
                    fb.matbuf[iy, gx] = U8(MAT_WOOD if style == "lodge" else MAT_TERRAIN)

            # Back wall (z = ROOM_BACK_Z): ONLY pixels not already filled by ceiling/side walls!
            hit_b = (uz < F32(-1e-4)) & (fb.zbuf > F32(1e5))
            if hit_b.any():
                iy_b, ix_b = np.nonzero(hit_b)
                tb = F32(ROOM_BACK_Z - cz) / uz[iy_b, ix_b]
                px_b = F32(cx) + tb * ux[iy_b, ix_b]
                py_b = F32(cy) + tb * uy[iy_b, ix_b]
                ok_b = (tb > F32(cam.near)) & (py_b >= F32(-0.02)) & (py_b <= F32(ROOM_CEIL_Y + 0.05)) & (np.abs(px_b) <= F32(ROOM_SIDE_X + 0.05))
                if ok_b.any():
                    iy, ix = iy_b[ok_b], ix_b[ok_b]
                    px, py, zb = px_b[ok_b], py_b[ok_b], tb[ok_b]

                    if style == "lodge":
                        in_win = (
                            (py > F32(1.72))
                            & (py < F32(4.32))
                            & (((px > F32(-2.82)) & (px < F32(-1.28))) | ((px > F32(1.28)) & (px < F32(2.82))))
                        )
                    else:
                        in_win = np.zeros(len(px), dtype=bool)
                        for w_cx, w_hw, y_lo, y_spring, y_peak in (
                            (-2.40, 0.86, 1.38, 3.85, 5.18),
                            (2.40, 0.86, 1.38, 3.85, 5.18),
                            (0.00, 0.94, 3.65, 4.72, 5.76),
                        ):
                            du = np.abs(px - F32(w_cx)) / F32(w_hw)
                            arch_y = F32(y_spring) + F32(y_peak - y_spring) * np.sqrt(np.maximum(F32(0.0), F32(1.0) - du * du))
                            in_win |= (du < F32(1.0)) & (py > F32(y_lo)) & (py < arch_y)

                    if in_win.any():
                        win_frost_data = (iy[in_win], ix[in_win], px[in_win], py[in_win])

                    solid = ~in_win
                    if solid.any():
                        sy_i, sx_i = iy[solid], ix[solid]
                        spx, spy, szb = px[solid], py[solid], zb[solid]
                        if style == "lodge":
                            lp = (spy * F32(2.35)) % F32(1.0)
                            grv = (lp < F32(0.11)) | (lp > F32(0.92))
                            rnd = np.sin(np.clip((lp - F32(0.11)) * F32(1.0 / 0.81), F32(0.0), F32(1.0)) * F32(math.pi))
                            alb = np.where(
                                grv[:, None],
                                look["wall_groove"][None, :],
                                look["wall_b"][None, :] * F32(0.76) + look["wall_a"][None, :] * (F32(0.86) * rnd[:, None]),
                            )
                            w_mat = U8(MAT_WOOD)
                        else:
                            row_i = np.floor(spy * F32(1.5)).astype(I32)
                            stagger = (row_i & I32(1)).astype(F32) * F32(0.5)
                            gu = (spx * F32(0.95) + stagger) % F32(1.0)
                            gv = (spy * F32(1.5)) % F32(1.0)
                            seam = (gu < F32(0.045)) | (gv < F32(0.055))
                            tone = ((row_i + np.floor(spx * F32(0.95) + stagger).astype(I32)) & I32(1)) == 0
                            alb = np.where(
                                seam[:, None],
                                look["wall_groove"][None, :],
                                np.where(tone[:, None], look["wall_a"][None, :], look["wall_b"][None, :]),
                            )
                            w_mat = U8(MAT_TERRAIN)

                        d2_fire = (spx + F32(4.5)) ** 2 * F32(0.24) + (spy - F32(1.40)) ** 2 * F32(0.28)
                        g_fire = (F32(1.12) * fire_flk) / (F32(1.0) + d2_fire)
                        d2_tree = spx * spx * F32(0.16) + (spy - F32(2.60)) ** 2 * F32(0.22)
                        g_tree = F32(0.68 + 0.16 * self._beat_pulse) / (F32(1.0) + d2_tree)
                        d2_nat = (spx - F32(4.0)) ** 2 * F32(0.25) + (spy - F32(1.45)) ** 2 * F32(0.32)
                        g_nat = F32(0.86) / (F32(1.0) + d2_nat)
                        d2_sc = (np.abs(spx) - F32(3.15)) ** 2 * F32(0.95) + (spy - F32(3.45)) ** 2 * F32(0.85)
                        g_sc = F32(0.55) / (F32(1.0) + d2_sc)

                        lit = alb * (
                            look["amb_sky"] * F32(1.42)
                            + look["fire_col"] * g_fire[:, None]
                            + look["gold_col"] * (g_tree + g_nat + g_sc)[:, None]
                        )
                        fb.rgb[sy_i, sx_i] = lit
                        fb.zbuf[sy_i, sx_i] = szb
                        fb.matbuf[sy_i, sx_i] = w_mat

        # --- 2. Floor Plane (y = 0): Sliced strictly to rows with uy < -1e-4 (~bottom 50% of screen!) ---
        f_rows = np.flatnonzero(uy.min(axis=1) < F32(-1e-4))
        if len(f_rows) > 0:
            fy0, fy1 = int(f_rows[0]), int(f_rows[-1]) + 1
            uy_f = uy[fy0:fy1]
            hit_f = uy_f < F32(-1e-4)
            tf = np.where(hit_f, F32(-cy) / np.minimum(uy_f, F32(-1e-4)), F32(1e9))
            wx = F32(cx) + tf * ux[fy0:fy1]
            wz = F32(cz) + tf * uz[fy0:fy1]
            max_r = F32(22.0) if not indoor else F32(13.0)
            min_z = F32(-22.0) if not indoor else F32(ROOM_BACK_Z - 0.1)
            in_f = hit_f & (tf > F32(cam.near)) & (tf < fb.zbuf[fy0:fy1]) & (np.abs(wx) <= max_r) & (wz >= min_z) & (wz <= F32(14.0))
            if in_f.any():
                fy_l, fx = np.nonzero(in_f)
                fy = fy_l + fy0
                px, pz, zt = wx[fy_l, fx], wz[fy_l, fx], tf[fy_l, fx]

                if style == "lodge":
                    plank_i = np.floor(px * F32(2.2)).astype(I32)
                    seam_x = np.abs(((px * F32(2.2)) % F32(1.0)) - F32(0.5)) > F32(0.475)
                    fcol = np.where(((plank_i & 1) == 0)[:, None], look["floor_a"][None, :], look["floor_b"][None, :]).astype(F32)
                    fcol = np.where(seam_x[:, None], fcol * F32(0.62), fcol)

                    ru = px * F32(1.0 / 3.95)
                    rv = (pz - F32(0.55)) * F32(1.0 / 2.35)
                    rd2 = ru * ru + rv * rv
                    in_rug = rd2 < F32(1.0)
                    if in_rug.any():
                        rr = np.sqrt(rd2[in_rug])
                        rpx, rpz = px[in_rug], pz[in_rug]
                        pat = ((np.floor((rpx + rpz) * F32(2.8)).astype(I32) ^ np.floor((rpx - rpz) * F32(2.8)).astype(I32)) & 1) == 0
                        rcol = np.where(pat[:, None], look["rug_main"][None, :], look["rug_main"][None, :] * F32(0.82))
                        holly_ring = (rr > F32(0.86)) & (rr < F32(0.95))
                        cream_ring = (rr > F32(0.80)) & (rr <= F32(0.86))
                        gold_ring = ((rr >= F32(0.75)) & (rr <= F32(0.80))) | ((rr >= F32(0.95)) & (rr < F32(0.99)))
                        med_d = np.abs(ru[in_rug]) + np.abs(rv[in_rug])
                        medallion = (med_d > F32(0.24)) & (med_d < F32(0.31))
                        rcol = np.where(holly_ring[:, None], _C_RUG_HOLLY[None, :], rcol)
                        rcol = np.where(cream_ring[:, None], look["rug_trim"][None, :], rcol)
                        rcol = np.where((gold_ring | medallion)[:, None], look["rug_gold"][None, :], rcol)
                        fcol[in_rug] = rcol
                    f_mat = U8(MAT_WOOD)

                elif style == "chapel":
                    du = np.floor((px + pz) * F32(0.85)).astype(I32)
                    dv = np.floor((px - pz) * F32(0.85)).astype(I32)
                    chk = ((du + dv) & 1) == 0
                    fcol = np.where(chk[:, None], look["floor_a"][None, :], look["floor_b"][None, :]).astype(F32)
                    in_run = (np.abs(px) < F32(3.35)) & (pz > F32(-1.65)) & (pz < F32(2.45))
                    if in_run.any():
                        rpx, rpz = px[in_run], pz[in_run]
                        apx = np.abs(rpx)
                        edge = (apx > F32(3.04)) | (rpz < F32(-1.42)) | (rpz > F32(2.20))
                        inner_trim = ((apx > F32(2.74)) & (apx < F32(2.86))) | ((rpz > F32(-1.20)) & (rpz < F32(-1.10))) | ((rpz > F32(1.88)) & (rpz < F32(1.98)))
                        lat_u = np.abs(((rpx + rpz) * F32(0.75)) % F32(1.0) - F32(0.5))
                        lat_v = np.abs(((rpx - rpz) * F32(0.75)) % F32(1.0) - F32(0.5))
                        lattice = (lat_u < F32(0.055)) | (lat_v < F32(0.055))
                        star_d = np.abs(rpx * F32(0.55)) + np.abs((rpz - F32(0.45)) * F32(0.75))
                        c_star = (star_d > F32(0.32)) & (star_d < F32(0.42))
                        rcol = np.broadcast_to(look["rug_main"].reshape(1, 3), (len(rpx), 3)).copy()
                        rcol = np.where(lattice[:, None], look["rug_main"][None, :] * F32(1.32) + look["rug_gold"][None, :] * F32(0.14), rcol)
                        rcol = np.where((edge | inner_trim | c_star)[:, None], look["rug_gold"][None, :] * F32(0.78), rcol)
                        fcol[in_run] = rcol
                    f_ux, f_uy, f_uz = ux[fy, fx], uy[fy, fx], uz[fy, fx]
                    f_ry = f_uy / np.sqrt(f_ux * f_ux + f_uy * f_uy + f_uz * f_uz)
                    fres = np.power(np.clip(F32(1.0) + f_ry, F32(0.0), F32(1.0)), F32(2.6))[:, None]
                    aur_sh = F32(0.06) * (F32(0.5) + F32(0.5) * np.sin(px * F32(0.8) + F32(t * 0.55)))[:, None]
                    fcol = fcol + _C_MARBLE_SPEC * (fres * F32(0.18)) + _C_AURORA_A * (fres * aur_sh)
                    f_mat = U8(MAT_ROAD)

                else:
                    rz_i = np.floor(pz * F32(1.9)).astype(I32)
                    stg = (rz_i & 1).astype(F32) * F32(0.5)
                    cx_f = (px * F32(1.9) + stg) % F32(1.0)
                    cz_f = (pz * F32(1.9)) % F32(1.0)
                    grout = (cx_f < F32(0.08)) | (cz_f < F32(0.08))
                    cob = ((rz_i + np.floor(px * F32(1.9) + stg).astype(I32)) & 1) == 0
                    fcol = np.where(cob[:, None], look["floor_a"][None, :], look["floor_b"][None, :]).astype(F32)
                    fcol = np.where(grout[:, None], fcol * F32(0.68), fcol)
                    snow_w = (
                        F32(0.32)
                        + F32(0.28) * np.sin(px * F32(0.65) + F32(0.4)) * np.cos(pz * F32(0.55) - F32(0.3))
                        + F32(0.14) * np.sin(px * F32(1.7) - pz * F32(1.4))
                        + np.clip((np.hypot(px, pz) - F32(3.6)) * F32(0.14), F32(0.0), F32(0.55))
                    )
                    snow_m = np.clip((snow_w - F32(0.28)) * F32(2.6), F32(0.0), F32(0.90))
                    sp_raw = np.maximum(F32(0.0), np.sin(px * F32(19.0) + pz * F32(13.0)) * np.cos(px * F32(11.0) - pz * F32(17.0) + F32(t * 1.4)))
                    sp2 = sp_raw * sp_raw
                    sp4 = sp2 * sp2
                    spark = sp4 * sp4 * sp2
                    fcol = (
                        fcol * (F32(1.0) - snow_m[:, None])
                        + look["rug_trim"][None, :] * (snow_m[:, None] * F32(0.76))
                        + _C_SNOW_SPARK[None, :] * ((spark * snow_m * F32(0.48))[:, None])
                    )
                    f_mat = U8(MAT_SNOW)

                d2_fire = (px - F32(HEARTH_POS[0] + 0.65)) ** 2 + (pz - F32(HEARTH_POS[2] + 0.85)) ** 2
                d2_tree = (px - F32(TREE_POS[0])) ** 2 + (pz - F32(TREE_POS[2] + 0.45)) ** 2
                d2_nat = (px - F32(NATIVITY_POS[0])) ** 2 + (pz - F32(NATIVITY_POS[2] + 0.45)) ** 2
                light_sum = (
                    look["amb_gnd"] * F32(2.45)
                    + look["fire_col"] * ((F32(1.18) * fire_flk) / (F32(1.0) + d2_fire * F32(0.16)))[:, None]
                    + look["gold_col"] * (F32(0.74 + 0.16 * self._beat_pulse) / (F32(1.0) + d2_tree * F32(0.15)))[:, None]
                    + look["gold_col"] * (F32(0.96) / (F32(1.0) + d2_nat * F32(0.24)))[:, None]
                )
                if look["has_streetlamps"]:
                    for lx, lz in _LAMP_POSITIONS:
                        d2_l = (px - F32(lx)) ** 2 + (pz - F32(lz)) ** 2
                        light_sum += look["gold_col"] * (F32(0.58) / (F32(1.0) + d2_l * F32(0.22)))[:, None]
                elif style == "chapel":
                    for cx_c, cz_c in _CANDLE_POSITIONS:
                        d2_cd = (px - F32(cx_c)) ** 2 + (pz - F32(cz_c)) ** 2
                        light_sum += look["gold_col"] * (F32(0.54) / (F32(1.0) + d2_cd * F32(0.32)))[:, None]

                fcol *= light_sum

                d2_tsh = (px - F32(TREE_POS[0])) ** 2 + (pz - F32(TREE_POS[2])) ** 2
                fcol *= (F32(1.0) - F32(0.46) / (F32(1.0) + d2_tsh * F32(0.55)))[:, None]
                d2_nsh = (px - F32(NATIVITY_POS[0])) ** 2 + (pz - F32(NATIVITY_POS[2])) ** 2
                fcol *= (F32(1.0) - F32(0.36) / (F32(1.0) + d2_nsh * F32(0.85)))[:, None]
                sh_m = (px > F32(-4.5)) & (px < F32(6.4)) & (pz > F32(-3.6)) & (pz < F32(2.4))
                if sh_m.any():
                    si = np.flatnonzero(sh_m)
                    spx, spz = px[si], pz[si]
                    sh_acc = np.ones(len(si), F32)
                    for name in ALL_FRIENDS:
                        cp = self._char_pos[name]
                        if float(cp[1]) < 0.35:
                            d2_c = (spx - cp[0]) ** 2 + (spz - cp[2]) ** 2
                            s_w = np.maximum(F32(0.0), F32(1.0) - d2_c * F32(1.85))
                            sh_acc *= F32(1.0) - F32(0.42) * (s_w * s_w)
                    fcol[si] *= sh_acc[:, None]

                if not indoor:
                    fog_d = np.maximum(zt - F32(9.0), F32(0.0))
                    fog_t = fog_d / (fog_d + F32(12.5))
                    fcol = fcol * (F32(1.0) - fog_t[:, None]) + look["sky_hor"] * fog_t[:, None]

                fb.rgb[fy, fx] = fcol
                fb.zbuf[fy, fx] = zt
                fb.matbuf[fy, fx] = f_mat

        # --- 3. Deep Winter Night Sky, Aurora & Grounded Village ONLY on Uncovered Sky/Window Pixels! ---
        sky_mask = fb.zbuf > F32(1e5)
        if sky_mask.any():
            sy_i, sx_i = np.nonzero(sky_mask)
            sux, suy, suz = ux[sy_i, sx_i], uy[sy_i, sx_i], uz[sy_i, sx_i]
            inv_l = F32(1.0) / np.sqrt(sux * sux + suy * suy + suz * suz)
            srx, sry, srz = sux * inv_l, suy * inv_l, suz * inv_l

            up_t = np.clip((sry + F32(0.06)) * F32(1.0 / 0.72), F32(0.0), F32(1.0))
            lo_m = np.clip(up_t * F32(2.2), F32(0.0), F32(1.0))[:, None]
            hi_m = np.clip((up_t - F32(0.32)) * F32(1.0 / 0.68), F32(0.0), F32(1.0))[:, None]
            sky = look["sky_hor"][None, :] * (F32(1.0) - lo_m) + look["sky_mid"][None, :] * lo_m
            sky = sky * (F32(1.0) - hi_m) + look["sky_top"][None, :] * hi_m

            s_az = np.arctan2(srx, -srz)

            if look["has_aurora"]:
                wave = (
                    F32(0.18 if style == "chapel" else 0.25)
                    + F32(0.065) * np.sin(s_az * F32(3.2) + F32(t * 0.45))
                    + F32(0.035) * np.cos(s_az * F32(5.4) - F32(t * 0.30))
                )
                dy_a = (sry - wave) * F32(7.6)
                band = np.exp(-(dy_a * dy_a)) * np.clip((sry + F32(0.02)) * F32(5.0), F32(0.0), F32(1.0))
                curt = F32(0.56) + F32(0.44) * np.sin(s_az * F32(14.0) + F32(t * 0.90))
                mix_a = F32(0.50) + F32(0.50) * np.sin(s_az * F32(2.4) + F32(t * 0.35))
                a_col = _C_AURORA_A[None, :] * mix_a[:, None] + _C_AURORA_B[None, :] * (F32(1.0) - mix_a[:, None])
                if style == "chapel":
                    # Calm deep twilight behind center clerestory Dove so alabaster wings & gold sunburst pop sharply!
                    center_damp = F32(0.08) + F32(0.92) * np.clip((np.abs(s_az) - F32(0.11)) * F32(5.5), F32(0.0), F32(1.0))
                    a_gain = band * curt * center_damp * F32(0.76)
                else:
                    a_gain = band * curt * F32(0.48)
                sky = sky + a_col * a_gain[:, None]

            sdir = normalize3(v3(0.21 if style == "chapel" else 0.24, 0.21 if style == "chapel" else 0.30, -0.94))
            sdot = srx * sdir[0] + sry * sdir[1] + srz * sdir[2]
            omd = np.maximum(F32(1.0) - sdot, F32(0.0))
            star_halo = np.exp(-omd * F32(75.0))
            star_core = np.exp(-omd * F32(1400.0))
            sky = sky + _C_STAR_BETH[None, :] * (star_halo * F32(0.58) + star_core * F32(1.35))[:, None]

            fb.rgb[sy_i, sx_i] = sky

            hor_m = (srz < F32(-0.10)) & (sry < F32(0.24)) & (sry > F32(-0.16))
            if hor_m.any():
                hi = np.flatnonzero(hor_m)
                h_az = s_az[hi]
                h_ry = sry[hi]
                hy_i, hx_i = sy_i[hi], sx_i[hi]

                pine_h = (
                    F32(0.078)
                    + F32(0.050) * np.abs(np.sin(h_az * F32(19.0) + F32(0.6)))
                    + F32(0.030) * np.abs(np.cos(h_az * F32(37.0)))
                )
                hit_pine = h_ry < pine_h
                if hit_pine.any():
                    pi = np.flatnonzero(hit_pine)
                    tip = np.exp(-np.maximum(pine_h[pi] - h_ry[pi], F32(0.0)) * F32(55.0))
                    pcol = _C_PINE_DK[None, :] * (F32(1.0) - tip[:, None] * F32(0.45)) + _C_PINE_SN[None, :] * (tip[:, None] * F32(0.55))
                    fb.rgb[hy_i[pi], hx_i[pi]] = pcol
                    fb.zbuf[hy_i[pi], hx_i[pi]] = F32(28.0)
                    fb.matbuf[hy_i[pi], hx_i[pi]] = U8(MAT_FOLIAGE)

                if style == "courtyard":
                    # Draw cozy gabled winter village cottages FIRST, then overlap rolling snow hills on top so ZERO bottom notches!
                    c_u, c_w, c_h = _VILLAGE_COTTAGES
                    in_c = (h_az[:, None] >= (c_u - c_w * F32(0.5))[None, :]) & (h_az[:, None] <= (c_u + c_w * F32(0.5))[None, :])
                    rel_u = np.abs(h_az[:, None] - c_u[None, :]) / np.maximum(c_w[None, :] * F32(0.5), F32(1e-3))
                    roof_h = c_h[None, :] * (F32(1.0) - F32(0.32) * np.clip(rel_u, F32(0.0), F32(1.0)))
                    cot_h = np.max(np.where(in_c, roof_h, F32(-1.0)), axis=-1)
                    hit_c = h_ry < cot_h
                    if hit_c.any():
                        ci = np.flatnonzero(hit_c)
                        au_c, el_c, ch_c = h_az[ci], h_ry[ci], cot_h[ci]
                        is_roof = (ch_c - el_c) < F32(0.022)
                        ccol = np.where(is_roof[:, None], _C_COT_ROOF[None, :], _C_COT_WALL[None, :])
                        wx_f = (au_c * F32(72.0)) % F32(1.0)
                        wy_f = (el_c * F32(72.0)) % F32(1.0)
                        lit_w = (~is_roof) & (el_c > F32(0.012)) & (wx_f > F32(0.28)) & (wx_f < F32(0.72)) & (wy_f > F32(0.24)) & (wy_f < F32(0.74))
                        if lit_w.any():
                            ccol[lit_w] = _C_COT_WIN * F32(0.92 + 0.10 * math.sin(t * 2.1))
                        fb.rgb[hy_i[ci], hx_i[ci]] = ccol
                        fb.zbuf[hy_i[ci], hx_i[ci]] = F32(26.5)
                        fb.matbuf[hy_i[ci], hx_i[ci]] = np.where(lit_w, U8(MAT_GLOW), np.where(is_roof, U8(MAT_SNOW), U8(MAT_WOOD)))

                    # Rolling moonlit snowdrift hills seamlessly tucking in the cottage bases!
                    hill_h = F32(0.016) + F32(0.020) * np.sin(h_az * F32(3.6) + F32(0.5)) + F32(0.008) * np.cos(h_az * F32(7.5))
                    hit_hill = h_ry < hill_h
                    if hit_hill.any():
                        li = np.flatnonzero(hit_hill)
                        rim = np.exp(-np.maximum(hill_h[li] - h_ry[li], F32(0.0)) * F32(45.0))
                        hcol = _C_HILL_SN[None, :] * (F32(1.0) - rim[:, None] * F32(0.55)) + _C_HILL_RIM[None, :] * (rim[:, None] * F32(0.65))
                        fb.rgb[hy_i[li], hx_i[li]] = hcol
                        fb.zbuf[hy_i[li], hx_i[li]] = F32(26.0)
                        fb.matbuf[hy_i[li], hx_i[li]] = U8(MAT_SNOW)

        if win_frost_data is not None:
            wy_i, wx_i, wpx, wpy = win_frost_data
            if style == "lodge":
                cx_w = np.where(wpx < F32(0.0), F32(-2.05), F32(2.05))
                du = np.abs(wpx - cx_w) * F32(1.0 / 0.77)
                dv = np.abs(wpy - F32(3.02)) * F32(1.0 / 1.30)
                frost = np.clip((np.maximum(du, dv) - F32(0.76)) * F32(3.2), F32(0.0), F32(0.52))
            else:
                # Keep frost subtle & deepen twilight indigo behind center clerestory arch for crisp Dove silhouette!
                is_mid = np.abs(wpx) < F32(1.1)
                cx_w = np.where(wpx < F32(-1.1), F32(-2.40), np.where(wpx > F32(1.1), F32(2.40), F32(0.0)))
                du = np.abs(wpx - cx_w) * F32(1.0 / 0.90)
                dv = np.abs(wpy - F32(3.25)) * F32(1.0 / 1.85)
                frost = np.clip((np.maximum(du, dv) - F32(0.78)) * F32(3.0), F32(0.0), F32(0.46))
                frost = np.where(is_mid, frost * F32(0.16), frost)
                mid_hi = is_mid & (wpy > F32(4.15))
                if mid_hi.any():
                    fb.rgb[wy_i[mid_hi], wx_i[mid_hi]] *= F32(0.54)
            fb.rgb[wy_i, wx_i] = fb.rgb[wy_i, wx_i] * (F32(1.0) - frost[:, None]) + _C_FROST[None, :] * (frost[:, None] * F32(0.70))

        st = fb.get_stamper()
        s_dirs, s_ph, s_br, s_ci = _SKY_STARS
        sx, sy, sd, sok = cam.project(cam.pos[None, :] + s_dirs * F32(50.0))
        if sok.any():
            si = np.flatnonzero(sok)
            tw = F32(0.55) + F32(0.45) * np.sin(F32(t * 2.3) + s_ph[si])
            st.soft_splat(
                fb, sx[si], sy[si], np.full(len(si), F32(400.0), F32),
                np.full(len(si), F32(0.78), F32),
                _C_STAR_PAL[s_ci[si]] * (s_br[si] * tw * F32(0.92))[:, None],
                additive=True, mat_id=MAT_STAR, depth_test=True,
            )

    # ------------------------------------------------------------------ 8-character cast & exact 3D depth-sprite cache
    def _compute_vis_and_lods(self, cam: Camera3D, fb_w: int) -> dict[str, tuple[bool, int, float]]:
        """Frustum-cull off-screen friends and award full `lod=1` to close-up hero characters (`zf < 4.6`)!"""
        vis_depths: list[tuple[float, str]] = []
        result: dict[str, tuple[bool, int, float]] = {}
        for name in ALL_FRIENDS:
            pos = self._ladder_top if (self._vig == "decorate" and name == "claude") else self._char_pos[name]
            sx, _, zc, ok = cam.project(pos + v3(0.0, 1.02, 0.0))
            if not bool(ok):
                result[name] = (False, 0, 99.0)
                continue
            sxf, zf = float(sx), float(zc)
            if sxf < -fb_w * 0.22 or sxf > fb_w * 1.22 or zf > 28.0:
                result[name] = (False, 0, zf)
                continue
            result[name] = (True, 0, zf)
            vis_depths.append((zf, name))

        max_hero = 0 if self._vig in ("celebration", "toast") else 2
        if max_hero > 0 and vis_depths:
            vis_depths.sort(key=lambda item: item[0])
            for zf, name in vis_depths[:max_hero]:
                if zf < 4.65:
                    result[name] = (True, 1, zf)
        return result

    def _expr_for(self, idx: int, base: str, zf: float = 0.0) -> str:
        # Only render blinks on close/mid characters where eyes span >1px (saves invisible distant redraws!)
        return "blink" if (zf < 5.0 and float(self._blink_t[idx]) < 0.0) else base

    def _draw_single_friend_raw(
        self,
        target_fb: FrameBuffer3D,
        target_cam: Camera3D,
        name: str,
        pos: np.ndarray,
        yaw: float,
        pitch: float,
        roll: float,
        scale: float,
        ex: str,
        arm_l: str,
        arm_r: str,
        head_bob: float,
        hair_sway: float,
        sweat: float,
        outdoor: bool,
        lod: int,
        light_dir: np.ndarray,
        pls,
    ) -> None:
        t = self.t
        vig = self._vig
        if name == "gemma":
            draw_gemma_3d(
                target_fb, target_cam, pos, yaw=yaw, pitch=pitch, roll=roll, scale=scale,
                outfit="winter" if outdoor else "sailor",
                expr=ex, arm_l=arm_l, arm_r=arm_r,
                head_bob=head_bob, hair_sway=hair_sway,
                light_dir=light_dir, point_lights=pls, t=t, lod=lod,
            )
        elif name == "neon":
            draw_neon_3d(
                target_fb, target_cam, pos, yaw=yaw, pitch=pitch, roll=roll, scale=scale,
                outfit="winter" if outdoor else "street",
                expr=ex, arm_l=arm_l, arm_r=arm_r,
                head_bob=head_bob, hair_sway=hair_sway,
                light_dir=light_dir, point_lights=pls, t=t, lod=lod,
            )
        elif name == "claude":
            draw_claude_3d(
                target_fb, target_cam, pos, yaw=yaw, pitch=pitch, roll=roll, scale=scale,
                pulse=self._kick_s * 0.55 + (0.25 if vig == "toast" else 0.0),
                energy=self._energy_s,
                light_dir=light_dir, t=t, expr=ex,
                stick_body=True, seated=False,
                arm_l=arm_l, arm_r=arm_r,
                sweat=sweat, point_lights=pls, lod=lod,
            )
            sc_a, sc_b = _FRIEND_SCARF_COL["claude"]
            _draw_mini_scarf_3d(target_fb, target_cam, pos, yaw, scale, 1.12, sc_a, sc_b, t, light_dir, pls)
        elif name == "mini":
            draw_mini_3d(
                target_fb, target_cam, pos, yaw=yaw, pitch=pitch, roll=roll, scale=scale,
                expr=ex, arm_l=arm_l, arm_r=arm_r,
                head_bob=head_bob, hair_sway=hair_sway,
                light_dir=light_dir, point_lights=pls, t=t, lod=lod,
            )
        elif name == "inky":
            draw_inky_3d(
                target_fb, target_cam, pos, yaw=yaw, pitch=pitch, roll=roll, scale=scale,
                expr=ex, arm_l=arm_l, arm_r=arm_r,
                head_bob=head_bob, hair_sway=hair_sway,
                light_dir=light_dir, point_lights=pls, t=t, lod=lod,
            )
        elif name == "chonk":
            draw_chonk_3d(
                target_fb, target_cam, pos, yaw=yaw, pitch=pitch, roll=roll, scale=scale,
                expr=ex, arm_l=arm_l, arm_r=arm_r,
                head_bob=head_bob, hair_sway=hair_sway,
                light_dir=light_dir, point_lights=pls, t=t, lod=lod,
            )
        elif name == "kimi":
            draw_kimi_3d(
                target_fb, target_cam, pos, yaw=yaw, pitch=pitch, roll=roll, scale=scale,
                expr=ex, arm_l=arm_l, arm_r=arm_r,
                head_bob=head_bob, hair_sway=hair_sway,
                light_dir=light_dir, point_lights=pls, t=t, lod=lod,
            )
        elif name == "dipsy":
            draw_dipsy_3d(
                target_fb, target_cam, pos, yaw=yaw, pitch=pitch, roll=roll, scale=scale,
                expr=ex, arm_l=arm_l, arm_r=arm_r,
                head_bob=head_bob, hair_sway=hair_sway,
                light_dir=light_dir, point_lights=pls, t=t, lod=lod,
            )
        if outdoor and name in _FRIEND_SCARF_COL and name != "claude":
            sc_a, sc_b = _FRIEND_SCARF_COL[name]
            _draw_mini_scarf_3d(target_fb, target_cam, pos, yaw, scale, 1.23, sc_a, sc_b, t, light_dir, pls)

    def _draw_friend_cached(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        idx: int,
        name: str,
        pos: np.ndarray,
        yaw: float,
        pitch: float,
        roll: float,
        scale: float,
        ex: str,
        arm_l: str,
        arm_r: str,
        head_bob: float,
        hair_sway: float,
        sweat: float,
        outdoor: bool,
        lod: int,
        light_dir: np.ndarray,
        live_bounce: float,
        fire_flk: float,
        allow_soft_refresh: bool,
    ) -> None:
        """Render friend via exact 3D depth-sprite cache (100% public Camera3D API, live 30fps pos/bounce/firelight!)."""
        center = pos + v3(0.0, 0.96 * scale, 0.0)
        sx_c, sy_c, z_cam, ok = cam.project(center)
        if not bool(ok):
            return
        sx_f, sy_f, z_f = float(sx_c), float(sy_c), float(z_cam)

        if fb.W < 28 or fb.H < 28 or z_f < 1.35:
            self._draw_single_friend_raw(
                fb, cam, name, pos, yaw, pitch, roll, scale, ex, arm_l, arm_r,
                head_bob, hair_sway, sweat, outdoor, lod, light_dir, (),
            )
            return

        sc_px = scale * float(cam.f) / max(z_f, 0.5)
        wide_arms = arm_l in ("point", "wave", "cheer", "dance", "balance", "tangled", "bat_paw") or arm_r in (
            "point", "wave", "cheer", "dance", "balance", "tangled", "bat_paw"
        )
        w_mult = 0.96 if name == "claude" else (0.94 if wide_arms else 0.78)
        half_w = max(8, int(math.ceil(w_mult * sc_px)) + 4)
        half_h = max(12, int(math.ceil(1.24 * sc_px)) + 4)
        # Tight screen-box frustum cull before cache lookup or redraw!
        if sx_f + half_w < 0.0 or sx_f - half_w >= fb.W or sy_f + half_h < 0.0 or sy_f - half_h >= fb.H:
            return
        sw = 2 * half_w + 1
        sh = 2 * half_h + 1
        if sw > int(fb.W * 1.45) or sh > int(fb.H * 1.90):
            self._draw_single_friend_raw(
                fb, cam, name, pos, yaw, pitch, roll, scale, ex, arm_l, arm_r,
                head_bob, hair_sway, sweat, outdoor, lod, light_dir, (),
            )
            return

        dv = center - cam.pos
        d_lcam = max(float(np.linalg.norm(dv)), 1e-4)
        cos_th = clamp(z_f / d_lcam, 0.25, 1.0)
        view_az = math.atan2(float(cam.pos[0] - center[0]), float(cam.pos[2] - center[2]))
        rel_yaw = _wrap_ang(yaw - view_az)
        cam_elev = math.asin(clamp(float(cam.pos[1] - center[1]) / d_lcam, -0.98, 0.98))
        state_key = (fb.W, fb.H, outdoor, ex, arm_l, arm_r, lod, sweat > 0.35)

        entry = self._char_sprites.get(name)
        need_refresh = entry is None
        if not need_refresh:
            assert entry is not None
            if (
                entry.state_key[:3] != state_key[:3]
                or entry.state_key[6] != state_key[6]
                or abs(_wrap_ang(rel_yaw - entry.rel_yaw)) > 0.18
                or abs(cam_elev - entry.cam_elev) > 0.12
                or abs(sc_px - entry.sc_px) > max(1.6, entry.sc_px * 0.085)
                or self.t < entry.render_t
                or (self.t - entry.render_t) > 1.05
            ):
                need_refresh = True
            elif allow_soft_refresh:
                need_refresh = True

        if need_refresh:
            f_match = float(cam.f) / cos_th
            l_fov = math.degrees(2.0 * math.atan((0.5 * sh) / max(f_match, 1.0)))
            if not (8.0 <= l_fov <= 148.0):
                self._draw_single_friend_raw(
                    fb, cam, name, pos, yaw, pitch, roll, scale, ex, arm_l, arm_r,
                    head_bob, hair_sway, sweat, outdoor, lod, light_dir, (),
                )
                return
            if self._sprite_fb is None:
                self._sprite_fb = FrameBuffer3D(sh, sw)
            else:
                self._sprite_fb.resize(sh, sw)
            lfb = self._sprite_fb
            lfb.clear()
            lcam = self._sprite_cam.update(
                pos=cam.pos, target=center, up=cam.up, fov_deg=l_fov, roll=0.0, W=sw, H=sh,
            )
            self._draw_single_friend_raw(
                lfb, lcam, name, pos, yaw, pitch, roll, scale, ex, arm_l, arm_r,
                head_bob, hair_sway, sweat, outdoor, lod, light_dir, (),
            )
            solid = lfb.zbuf < F32(1e5)
            dz = np.where(solid, (lfb.zbuf - F32(d_lcam)) * F32(cos_th), F32(1e6)).astype(F32)
            aura_mask = None
            aura_rgb = None
            if name == "claude":
                am = (~solid) & (lfb.rgb.max(axis=-1) > F32(0.015))
                if am.any():
                    aura_mask = am.copy()
                    aura_rgb = lfb.rgb.copy()
            entry = _CharSpriteEntry(
                rgb=lfb.rgb.copy(),
                dz=dz,
                mat=lfb.matbuf.copy(),
                solid=solid.copy(),
                aura_mask=aura_mask,
                aura_rgb=aura_rgb,
                ax=0.5 * sw,
                ay=0.5 * sh,
                rel_yaw=rel_yaw,
                cam_elev=cam_elev,
                sc_px=sc_px,
                z_scale=cos_th,
                state_key=state_key,
                render_frame=self._frame_seq,
                render_t=self.t,
            )
            self._char_sprites[name] = entry

        sh_e, sw_e = entry.solid.shape
        bounce_px = live_bounce * sc_px
        dx0 = int(round(sx_f - entry.ax))
        dy0 = int(round(sy_f - entry.ay - bounce_px))
        sx0 = max(0, -dx0)
        sy0 = max(0, -dy0)
        tx0 = max(0, dx0)
        ty0 = max(0, dy0)
        cw = min(sw_e - sx0, fb.W - tx0)
        ch = min(sh_e - sy0, fb.H - ty0)
        if cw <= 0 or ch <= 0:
            return

        d2_f = (float(pos[0]) - float(HEARTH_POS[0])) ** 2 + (float(pos[2]) - float(HEARTH_POS[2])) ** 2
        d2_n = (float(pos[0]) - float(NATIVITY_POS[0])) ** 2 + (float(pos[2]) - float(NATIVITY_POS[2])) ** 2
        w_f = float(fire_flk) / (1.0 + 0.14 * d2_f)
        w_n = 1.0 / (1.0 + 0.16 * d2_n)
        w_t = 0.05 * self._beat_pulse
        tint = self._tint_buf
        tint[0] = F32(1.0 + 0.22 * w_f + 0.10 * w_n + w_t)
        tint[1] = F32(1.0 + 0.09 * w_f + 0.07 * w_n + w_t * 0.8)
        tint[2] = F32(1.0 - 0.04 * w_f + 0.01 * w_n + w_t * 0.4)

        sl_d = (slice(ty0, ty0 + ch), slice(tx0, tx0 + cw))
        sl_s = (slice(sy0, sy0 + ch), slice(sx0, sx0 + cw))
        z_sub = fb.zbuf[sl_d]

        if entry.aura_mask is not None and entry.aura_rgb is not None:
            am_s = entry.aura_mask[sl_s] & (F32(z_f + 0.18 * scale) < z_sub)
            if am_s.any():
                fb.rgb[sl_d][am_s] += entry.aura_rgb[sl_s][am_s]

        z_dst = entry.dz[sl_s] + F32(z_f)
        vis = entry.solid[sl_s] & (z_dst < z_sub)
        if vis.any():
            fb.rgb[sl_d][vis] = entry.rgb[sl_s][vis] * tint
            fb.zbuf[sl_d][vis] = z_dst[vis]
            fb.matbuf[sl_d][vis] = entry.mat[sl_s][vis]

    def _draw_all_friends_and_handhelds(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look_key: str,
        look: dict,
        light_dir: np.ndarray,
        fire_flk: float,
    ) -> None:
        """Render ALL 7 LLM-tans + stick-body Claude with budgeted 1-char/frame sprite refresh & handhelds!"""
        t = self.t
        vig = self._vig
        bop = math.sin(self._beat_pulse * math.pi)
        sway = math.sin(t * 2.0)
        outdoor = bool(look["outdoor_snow"])

        u_g = self._vig_t / max(self._vig_dur, 1.0)
        gift_role: dict[str, tuple[int, str, str, int, str]] = {}
        if vig == "gifts":
            for idx, (giver, recv, style_i, surp_kind) in enumerate(self._gift_pairs):
                gift_role[giver] = (idx, "giver", recv, style_i, surp_kind)
                gift_role[recv] = (idx, "recv", giver, style_i, surp_kind)

        ladder_wobble = 0.0
        if vig == "decorate":
            ladder_wobble = 0.11 * math.sin(t * 2.8) + 0.045 * math.sin(t * 6.2)
            self._ladder_top = draw_step_ladder_3d(
                fb, cam, LADDER_POS, yaw=LADDER_YAW, wobble=ladder_wobble,
                scale=LADDER_SCALE, light_dir=light_dir, point_lights=(),
            )

        vis_map = self._compute_vis_and_lods(cam, fb.W)
        steam_batch: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        mug_batch: list[tuple[np.ndarray, float, np.ndarray, float, bool]] = []
        phrase_step = int(t * 0.28)

        # Pass 1: Compute poses for visible friends & pick AT MOST 1 friend for periodic animation refresh!
        friend_specs = []
        best_refresh_name = None
        best_refresh_score = 0.99
        for idx, name in enumerate(ALL_FRIENDS):
            vis, lod, zf = vis_map[name]
            if not vis:
                continue
            pos = self._char_pos[name].copy()
            yaw = float(self._char_yaw[name])
            sc = 1.04 if name in ("gemma", "neon") else (0.98 if name == "claude" else 1.01)
            pitch = 0.0
            roll = 0.032 * math.sin(t * 2.2 + idx * 0.9)
            hb = 0.025 * bop + 0.015 * math.sin(t * 2.5 + idx)
            hs = 0.09 * math.sin(t * 2.7 + idx * 0.7)
            expr = "happy"
            arm_l = "rest"
            arm_r = "wave"
            sweat = 0.0
            hold_mug = False
            goblet = False
            live_bounce = 0.018 * bop + 0.025 * self._kick_s * (0.6 + 0.4 * ((idx + 1) % 2))
            prio_div = 11.0  # calm idle friend cadence (live beat-bounce & firelight run at 100% 30-60fps!)

            if vig == "celebration":
                yaw += 0.07 * math.sin(t * 1.4 + idx)
                ph_i = (phrase_step + idx) % 3
                if name == "gemma":
                    expr = "smug" if math.sin(t * 0.7) > 0.0 else "happy"
                    if ph_i == 0:
                        arm_l, arm_r = "fist", "point"
                    elif ph_i == 1:
                        arm_l, arm_r = "clap", "clap"
                    else:
                        arm_l, arm_r = "fist", "wave"
                    prio_div = 9.0
                elif name == "neon":
                    expr = "wink" if math.sin(t * 0.9 + 1.0) > 0.25 else "happy"
                    if ph_i == 1:
                        arm_l, arm_r = "dance", "dance"
                    else:
                        arm_l, arm_r = "hip", "toast"
                        hold_mug = True
                    prio_div = 9.0
                elif name == "claude":
                    expr = "happy"
                    arm_l, arm_r = ("reach_up", "wave") if ph_i != 2 else ("wave", "wave")
                elif name == "chonk":
                    expr = "hype"
                    arm_l, arm_r = "bat_paw", "bat_paw"
                    prio_div = 8.0
                elif name in ("mini", "kimi"):
                    expr = "happy"
                    arm_l, arm_r = "hold_gift", "hold_gift"
                elif name == "dipsy":
                    expr = "happy"
                    if ph_i == 0:
                        arm_l, arm_r = "warm", "warm"
                        yaw -= 0.28
                    else:
                        arm_l, arm_r = "rest", "toast"
                        hold_mug = True
                else:  # inky
                    expr = "happy" if self._pad_s > 0.38 else "awe"
                    arm_l, arm_r = ("clasp", "clasp") if ph_i != 2 else ("clasp", "wave")

            elif vig == "decorate":
                if name == "claude":
                    pos = self._ladder_top.copy()
                    roll = ladder_wobble * 0.95
                    live_bounce = 0.0
                    prio_div = 2.5
                    tangled_now = math.sin(t * 1.05) > -0.15
                    if tangled_now:
                        expr = "sweat"
                        arm_l, arm_r = "tangled", "tangled"
                        sweat = 0.95
                    else:
                        expr = "happy"
                        arm_l, arm_r = "reach_up", "reach_up"
                        sweat = 0.25
                elif name == "gemma":
                    expr = "smug"
                    arm_l, arm_r = "fist", "point"
                    pitch = -0.06
                    prio_div = 5.0
                elif name == "chonk":
                    expr = "hype"
                    arm_l, arm_r = "bat_paw", "bat_paw"
                    pitch = 0.08
                    hb = 0.04 * abs(math.sin(t * 5.8))
                    live_bounce = 0.032 * abs(math.sin(t * 5.8))
                    prio_div = 3.0
                elif name in ("dipsy", "mini"):
                    expr = "happy"
                    arm_l, arm_r = "hold_gift", "reach_up"
                elif name == "neon":
                    expr = "wink"
                    arm_l, arm_r = "wave", "reach_up"
                else:
                    expr = "happy"
                    arm_l, arm_r = "reach_up", "clasp"

            elif vig == "gifts":
                thresholds = (0.30, 0.42, 0.48, 0.54)
                p_idx, role, _, _, _ = gift_role.get(name, (0, "recv", "gemma", 0, "star_plush"))
                pop_t = thresholds[p_idx]
                opened = u_g >= pop_t
                prio_div = 3.0 if p_idx == 0 else 6.0
                if not opened:
                    shake = 0.032 * math.sin(t * 11.0 + idx)
                    hb = abs(shake)
                    roll = 0.05 * math.sin(t * 7.5 + idx)
                    live_bounce = 0.028 * abs(math.sin(t * 8.5 + idx))
                    expr = "awe" if role == "recv" else "happy"
                    arm_l, arm_r = "hold_gift", "hold_gift"
                else:
                    expr = "hype" if (role == "recv" and u_g < pop_t + 0.22) else ("wink" if name == "neon" else "happy")
                    arm_l = "cheer" if role == "recv" else "clasp"
                    arm_r = "cheer" if role == "recv" else "wave"
                    hb = 0.045 * abs(math.sin(t * 6.0 + idx))
                    live_bounce = 0.045 * abs(math.sin(t * 6.2 + idx))

            elif vig == "toast":
                clink_lean = 0.065 * self._clink_flash * (1.0 if idx % 2 == 0 else -1.0)
                roll = clink_lean + 0.025 * sway
                live_bounce = 0.028 * self._clink_flash + 0.018 * bop
                expr = "wink" if (name == "neon" and math.sin(t * 1.1) > 0.2) else (
                    "hype" if self._clink_flash > 0.55 and name in ("chonk", "gemma") else "happy"
                )
                arm_l = "wave" if name in ("gemma", "kimi", "claude") else ("clasp" if name in ("dipsy", "inky") else "hip")
                arm_r = "toast"
                hold_mug = True
                goblet = (look_key == "starlight_chapel") or (name in ("dipsy", "kimi"))

            else:  # "nativity"
                roll = 0.012 * math.sin(t * 1.1 + idx)
                hb = 0.010 * math.sin(t * 1.5 + idx)
                hs = 0.035 * math.sin(t * 1.3 + idx)
                pitch = 0.06
                live_bounce = 0.004 * math.sin(t * 1.4 + idx)
                expr = "awe" if name in ("gemma", "mini", "chonk", "claude") else "happy"
                arm_l, arm_r = "clasp", "clasp"
                prio_div = 14.0

            ex = self._expr_for(idx, expr, zf)
            entry = self._char_sprites.get(name)
            if entry is not None:
                age = self._frame_seq - entry.render_frame
                pose_chg = (entry.state_key[3:6] != (ex, arm_l, arm_r)) or (entry.state_key[7] != (sweat > 0.35))
                score = (age + (12.0 if pose_chg else 0.0)) / prio_div
                if score > best_refresh_score:
                    best_refresh_score = score
                    best_refresh_name = name

            friend_specs.append((idx, name, pos, yaw, pitch, roll, sc, ex, arm_l, arm_r, hb, hs, sweat, lod, live_bounce, hold_mug, goblet))

        # Pass 2: Draw friends (at most 1 periodic pose refresh per frame -> ultra-low steady CPU & zero jitter!)
        for idx, name, pos, yaw, pitch, roll, sc, ex, arm_l, arm_r, hb, hs, sweat, lod, live_bounce, hold_mug, goblet in friend_specs:
            self._draw_friend_cached(
                fb, cam, idx, name, pos, yaw, pitch, roll, sc, ex, arm_l, arm_r,
                hb, hs, sweat, outdoor, lod, light_dir, live_bounce, fire_flk,
                allow_soft_refresh=(name == best_refresh_name),
            )

            # --- Handheld Props synced right into each friend's world-space hands! ---
            R_c = _rot_y(yaw)

            # 1) Steaming Cocoa Mug / Golden Holiday Goblet locked precisely into raised `"toast"` hand (batched!)
            if hold_mug:
                toast_bob = 0.045 * math.sin(t * 5.6 + 0.6)
                sh_y_char = 1.10 if name == "claude" else (1.16 if name == "gemma" else (1.20 if name == "neon" else 1.18))
                hx = 0.19 if name == "claude" else 0.205
                hy = sh_y_char + (0.14 if name == "claude" else 0.12) + 1.4 * toast_bob + 0.06 + live_bounce
                hand_loc = np.array([hx, hy, 0.39], F32)
                mug_w = pos + F32(sc) * (R_c @ hand_loc)
                mug_batch.append((mug_w, yaw, _FRIEND_MUG_COL[name], t + idx * 0.4, goblet))

            # 2) Held wrapped presents during `celebration` (Mini & Kimi) locked to `"hold_gift"` hands!
            if vig == "celebration" and name in ("mini", "kimi"):
                gbob = 0.028 * math.sin(t * 6.2) + live_bounce
                g_pos = pos + F32(sc) * (R_c @ np.array([0.0, 0.87 + gbob, 0.34], F32))
                b_col, r_col = _GIFT_BOX_STYLES[0 if name == "kimi" else 2]
                draw_gift_box_3d(
                    fb, cam, g_pos, yaw=yaw, size=(0.38, 0.30, 0.38),
                    box_col=b_col, ribbon_col=r_col, lid_open=0.0, surprise_kind="",
                    t=t, light_dir=light_dir, point_lights=(),
                )

            # 3) Claude hilariously tangled in a bright glowing 3D spiral of Christmas fairy lights on the ladder!
            if vig == "decorate" and name == "claude":
                t_pts = np.empty((14, 3), F32)
                p_start = pos + F32(sc) * (R_c @ np.array([0.22, 1.34, 0.18], F32))
                for k in range(14):
                    frac = k / 13.0
                    if k < 10:
                        ang = frac * math.tau * 2.1 + t * 0.35
                        rad = 0.25 + 0.10 * math.sin(frac * math.pi)
                        ly = 0.62 + frac * 0.92
                        lx = math.cos(ang) * rad
                        lz = math.sin(ang) * rad + 0.10
                        t_pts[k] = pos + F32(sc) * (R_c @ np.array([lx, ly, lz], F32))
                    else:
                        uf = (k - 9) / 4.0
                        p_end = TREE_POS + np.array([-0.55, 2.35 - 0.15 * uf, 0.85], F32)
                        wp = p_start * F32(1.0 - uf) + p_end * F32(uf)
                        wp[1] -= F32(0.28 * uf * (1.0 - uf))
                        t_pts[k] = wp
                draw_tangled_lights_3d(
                    fb, cam, t_pts, t=t, beat=self._beat_pulse, bulb_scale=1.18, active=1.22,
                )
                sw_cl = 0.04 * math.sin(t * 3.8 + 1.0)
                orn_w = pos + F32(sc) * (R_c @ np.array([0.25 + sw_cl, 1.50, 0.30], F32))
                draw_ellipsoid_3d(
                    fb, cam, orn_w, 0.100, _C_CLAUDE_ORN,
                    mat_id=MAT_GLOW, light_dir=light_dir, emissive=0.52, spec=0.88,
                )

        # Flush ALL held cocoa mugs & golden goblets in ONE single batched rasterize_triangles call!
        if mug_batch:
            draw_cocoa_mugs_batch_3d(
                fb, cam, mug_batch, light_dir=light_dir, point_lights=(), steam_collector=steam_batch,
            )

        # Flush ALL steaming cocoa mug wisps in ONE single batched soft_splat call!
        if steam_batch:
            s_pts = np.concatenate([x[0] for x in steam_batch], axis=0)
            s_rad = np.concatenate([x[1] for x in steam_batch], axis=0)
            s_col = np.concatenate([x[2] for x in steam_batch], axis=0)
            sx, sy, sd, ok = cam.project(s_pts)
            if ok.any():
                vi = np.flatnonzero(ok)
                fb.get_stamper().soft_splat(
                    fb, sx[vi], sy[vi], sd[vi] - F32(0.05),
                    np.clip(cam.pixel_radius(s_rad[vi], sd[vi]), F32(0.75), F32(2.4)),
                    s_col[vi], additive=True, mat_id=None, depth_test=True,
                )

        # --- 4) Gift Boxes & Animated Opening Surprises for visible Cloud <-> Local pairs in `gifts`! ---
        if vig == "gifts":
            thresholds = (0.30, 0.42, 0.48, 0.54)
            for idx, (giver, recv, style_i, surp_kind) in enumerate(self._gift_pairs[:3]):
                pg = self._char_pos[giver]
                pr = self._char_pos[recv]
                mid = 0.5 * (pg + pr)
                pop_t = thresholds[idx]
                if u_g < pop_t:
                    sh = 0.045 * math.sin(t * 14.0 + idx * 1.3)
                    box_pos = np.array([float(mid[0]), 0.72 + abs(sh), float(mid[2]) + 0.18], F32)
                    lid = 0.0
                else:
                    open_u = clamp((u_g - pop_t) / 0.16, 0.0, 1.0)
                    lid = _smoothstep(open_u)
                    box_pos = np.array([float(mid[0]), 0.40 * (1.0 - lid * 0.75), float(mid[2]) + 0.20], F32)
                b_col, r_col = _GIFT_BOX_STYLES[style_i % len(_GIFT_BOX_STYLES)]
                bsz = (0.58, 0.46, 0.58) if idx == 0 else (0.48, 0.38, 0.48)
                draw_gift_box_3d(
                    fb, cam, box_pos, yaw=0.18 * math.sin(t * 0.8 + idx),
                    size=bsz, box_col=b_col, ribbon_col=r_col,
                    lid_open=lid, surprise_kind=surp_kind, t=t,
                    light_dir=light_dir, point_lights=(),
                )

    # ------------------------------------------------------------------ atmospheric snow, lights & VFX
    def _draw_atmosphere_and_vfx(self, fb: FrameBuffer3D, cam: Camera3D, look: dict) -> None:
        t = self.t
        style = look["style"]
        st = fb.get_stamper()

        # 1) Twinkling Scalloped Garland Fairy Lights (static pine/bows cached in static layer!) + Courtyard Lamp Cones!
        if look["indoor"]:
            draw_festive_garland_3d(
                fb, cam, -6.35, 6.35, 5.52, -4.15,
                sag=0.52, n_swags=3, with_pine=True,
                t=t, beat=self._beat_pulse, active=0.95, light_dir=_PROP_LIGHT_DIR,
                include_static=False, include_dynamic=True,
            )
        else:
            for lx, lz in _LAMP_POSITIONS[:2]:
                draw_volumetric_beam_3d(
                    fb, cam, v3(lx, 3.72, lz), v3(lx * 0.92, 0.05, lz + 0.35),
                    r_start=0.22, r_end=1.45, color=_C_LAMP_GLOW, intensity=0.16,
                    mat_id=MAT_GLOW, depth_fade=True,
                )
            draw_festive_garland_3d(
                fb, cam, -5.45, 5.55, 4.02, -1.70,
                sag=0.56, n_swags=3, with_pine=False,
                t=t, beat=self._beat_pulse, active=1.05, light_dir=_PROP_LIGHT_DIR,
                include_static=False, include_dynamic=True,
            )

        # 2) Occasional "Merry Christmas /lmg/!" 3D Festive Lights Catenary (ONLY when active!)
        if self._lmg_alpha > 0.02:
            lmg_anchor = v3(float(cam.target[0]) * 0.25, 5.95, -1.95)
            right_dir = normalize3(v3(float(cam.right[0]), 0.0, float(cam.right[2])))
            draw_lmg_lights_3d(
                fb, cam, lmg_anchor, right_dir, width=9.6,
                active_alpha=self._lmg_alpha, t=t, beat=self._beat_pulse,
            )

        # 3) Real 3D Drifting Snowflakes!
        spos = self._snow_pos.copy()
        if look["indoor"]:
            spos[:, 2] = F32(-5.65) - (np.abs(spos[:, 2]) % F32(3.2))
            spos[:, 0] *= F32(0.58)
        sx, sy, sd, sok = cam.project(spos)
        if sok.any():
            si = np.flatnonzero(sok)
            rpx = np.clip(cam.pixel_radius(self._snow_rad[si], sd[si]), F32(0.58), F32(1.75))
            if look["indoor"]:
                scol = np.broadcast_to(look["snow_tint"].reshape(1, 3), (len(si), 3))
            else:
                sp_v = spos[si]
                warm_g = np.zeros(len(si), F32)
                for lx, lz in _LAMP_POSITIONS[:2]:
                    d2 = (sp_v[:, 0] - F32(lx)) ** 2 + (sp_v[:, 2] - F32(lz)) ** 2
                    warm_g = np.maximum(warm_g, F32(0.65) / (F32(1.0) + d2 * F32(0.55)))
                scol = look["snow_tint"][None, :] * (F32(1.0) - warm_g[:, None] * F32(0.45)) + _C_LAMP_GLOW[None, :] * (warm_g[:, None] * F32(0.55))
            st.stamp_discs(fb, sx[si], sy[si], sd[si], rpx, scol, mat_id=MAT_SNOW, alpha=0.88, dome=0.25)

        # 4) ONE Single Batched soft_splat for ALL Glows: Sconces/Candles/Lamps + Golden Motes + Dynamic Sparkles!
        g_pts: list[np.ndarray] = []
        g_col: list[np.ndarray] = []
        g_rad: list[np.ndarray] = []
        g_rlo: list[np.ndarray] = []
        g_rhi: list[np.ndarray] = []
        g_dz: list[np.ndarray] = []
        g_fixed: list[bool] = []

        if look["indoor"]:
            if style == "lodge":
                fl = F32(0.86) + F32(0.14) * np.sin(F32(t * 8.4) + np.arange(4, dtype=F32) * F32(1.7))
                g_pts.append(_LODGE_SCONCE_POS)
                g_col.append(_C_SCONCE_FLAME[None, :] * (fl * F32(0.48))[:, None])
                g_rad.append(np.full(4, F32(0.54), F32))
                g_rlo.append(np.full(4, F32(1.6), F32))
                g_rhi.append(np.full(4, F32(5.4), F32))
                g_dz.append(np.full(4, F32(-0.08), F32))
                g_fixed.append(False)
            else:
                fl = F32(0.86) + F32(0.14) * np.sin(F32(t * 9.6) + np.arange(12, dtype=F32) * F32(1.3))
                g_pts.append(_CHAPEL_CANDLE_FLAMES)
                g_col.append(_C_CANDLE_HALO[None, :] * (fl * F32(0.60))[:, None])
                g_rad.append(np.full(12, F32(0.34), F32))
                g_rlo.append(np.full(12, F32(1.2), F32))
                g_rhi.append(np.full(12, F32(3.8), F32))
                g_dz.append(np.full(12, F32(-0.06), F32))
                g_fixed.append(False)
        else:
            fl = F32(0.58) + F32(0.08) * np.sin(F32(t * 3.0) + _COURTYARD_LAMP_CENTERS[:, 0])
            g_pts.append(_COURTYARD_LAMP_CENTERS)
            g_col.append(_C_LAMP_GLOW[None, :] * fl[:, None])
            g_rad.append(np.full(4, F32(1.05), F32))
            g_rlo.append(np.full(4, F32(2.0), F32))
            g_rhi.append(np.full(4, F32(7.5), F32))
            g_dz.append(np.full(4, F32(-0.08), F32))
            g_fixed.append(False)

        # Ambient floating cozy golden motes
        mpos = self._mote_base.copy()
        mpos[:, 0] += F32(0.22) * np.sin(F32(t * 0.55) + self._mote_ph)
        mpos[:, 1] += F32(0.18) * np.cos(F32(t * 0.48) + self._mote_ph * F32(1.2))
        nm = len(mpos)
        tw_m = F32(0.18) + F32(0.28) * np.maximum(F32(0.0), np.sin(F32(t * 2.1) + self._mote_ph))
        g_pts.append(mpos)
        g_col.append(look["gold_col"][None, :] * tw_m[:, None])
        g_rad.append(np.full(nm, F32(0.075), F32))
        g_rlo.append(np.full(nm, F32(0.95), F32))
        g_rhi.append(np.full(nm, F32(0.95), F32))
        g_dz.append(np.zeros(nm, F32))
        g_fixed.append(True)

        # Dynamic sparkles (gift bursts, bauble bats, toast clinks, hearth embers, nativity stardust)
        alive_s = self._sp_life > F32(0.0)
        if alive_s.any():
            si = np.flatnonzero(alive_s)
            ns = len(si)
            fade = np.clip(self._sp_life[si] / self._sp_max[si], F32(0.0), F32(1.0))
            g_pts.append(self._sp_pos[si])
            g_col.append(self._sp_col[si] * (fade * F32(1.18))[:, None])
            g_rad.append(self._sp_size[si])
            g_rlo.append(np.full(ns, F32(0.85), F32))
            g_rhi.append(np.full(ns, F32(2.40), F32))
            g_dz.append(np.zeros(ns, F32))
            g_fixed.append(False)

        all_g_pts = np.concatenate(g_pts, axis=0)
        gx, gy, gd, gok = cam.project(all_g_pts)
        if gok.any():
            vi = np.flatnonzero(gok)
            all_col = np.concatenate(g_col, axis=0)[vi]
            all_rad = np.concatenate(g_rad, axis=0)[vi]
            all_rlo = np.concatenate(g_rlo, axis=0)[vi]
            all_rhi = np.concatenate(g_rhi, axis=0)[vi]
            all_dz = np.concatenate(g_dz, axis=0)[vi]
            rpx = np.clip(cam.pixel_radius(all_rad, gd[vi]), all_rlo, all_rhi)
            st.soft_splat(fb, gx[vi], gy[vi], gd[vi] + all_dz, rpx, all_col, additive=True, mat_id=MAT_GLOW, depth_test=True)

        # 5) True 3D Glowing Floating Pink & Gold Hearts (ONE single batched mesh call — 13x faster!)
        if self._hearts:
            h_specs = []
            for h in self._hearts:
                fade = min(1.0, (1.0 - h.age / h.life) * 2.2)
                pop_in = min(1.0, h.age * 4.5)
                h_specs.append((v3(h.x, h.y, h.z), h.scale * pop_in * (0.75 + 0.25 * fade), h.yaw, h.col, 0.85 * fade))
            draw_hearts_batch_3d(fb, cam, h_specs, light_dir=_HEART_LIGHT_DIR)

    # ------------------------------------------------------------------ 3D render pipeline
    def _render_frame_3d(self, W: int, H: int, telem: Telemetry) -> FrameBuffer3D:
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.resize(H, W)
        fb = self._fb

        look_key = self._look_key()
        look = _LOOKS[look_key]
        cam = self._cam.update(
            pos=self._cam_pos,
            target=self._cam_tgt,
            fov_deg=self._cam_fov,
            roll=self._cam_roll,
            W=W,
            H=H,
        )

        fire_flk = 0.88 + 0.14 * math.sin(self.t * 7.8) + 0.18 * self._kick_s
        snow_dusted = bool(look["outdoor_snow"])

        # Tight frustum-culling for off-screen setpieces (e.g., hearth completely culled during Nativity close-up!)
        def _setpiece_vis(origin: np.ndarray, half_rad: float) -> bool:
            sx, _, zc, ok = cam.project(origin + v3(0.0, 1.5, 0.0))
            if not bool(ok):
                return False
            margin = float(cam.pixel_radius(half_rad, zc)) + 6.0
            return (-margin <= float(sx) <= W + margin) and (float(zc) < 35.0)

        hearth_vis = _setpiece_vis(HEARTH_POS, 1.85)
        tree_vis = _setpiece_vis(TREE_POS, 2.05)
        nat_vis = _setpiece_vis(NATIVITY_POS, 1.80)

        # 1-5a) Smart Static World Layer Cache (backdrop + arch + static hearth/tree/nativity/garland!)
        # Refreshes EVERY frame during camera pans (shift > 0.42 px) and every ~4 frames (~7.5 Hz) when steady!
        need_static = (
            self._static_rgb is None
            or self._static_rgb.shape != (H, W, 3)
            or self._static_look != look_key
            or self.t < self._static_t
            or (self.t - self._static_t) >= (0.065 if self._vig_t < 1.8 else 0.135)
            or abs(self._lmg_alpha - self._static_lmg_a) > 0.12
        )
        if not need_static:
            d_pos = float(np.linalg.norm(self._cam_pos - self._static_cam_pos))
            d_tgt = float(np.linalg.norm(self._cam_tgt - self._static_cam_tgt))
            cam_shift_px = (
                float(cam.f) * ((d_pos + d_tgt) * (1.0 / 6.0))
                + abs(self._cam_fov - self._static_cam_fov) * 1.4
                + abs(self._cam_roll - self._static_cam_roll) * 80.0
            )
            if cam_shift_px > 0.42:
                need_static = True

        if need_static:
            self._render_world_backdrop(fb, cam, look)
            av, at, ac, am, ae, an = _VARIANT_ARCH[look_key]
            rasterize_triangles(
                fb, cam, av, at, ac, normals=an, mat_ids=am, emissive=ae,
                light_dir=_PROP_LIGHT_DIR, light_col=look["key_col"],
                amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
                point_lights=(), spec_strength=0.25,
            )
            if hearth_vis:
                self._fire_world = draw_hearth_and_stockings_3d(
                    fb, cam, HEARTH_POS, yaw=HEARTH_YAW, scale=HEARTH_SCALE,
                    t=self.t, kick=self._kick_s, light_dir=_PROP_LIGHT_DIR, point_lights=(),
                    snow_dusted=snow_dusted, include_static=True, include_dynamic=False, front_cull=True,
                )
            if tree_vis:
                self._dove_world, self._bauble_world = draw_christmas_tree_3d(
                    fb, cam, TREE_POS, scale=TREE_SCALE,
                    t=self.t, beat=self._beat_pulse, energy=self._energy_s,
                    variant=look_key, light_dir=_PROP_LIGHT_DIR, point_lights=(),
                    sway_bauble=self._bauble_sway, include_static=True, include_dynamic=False, front_cull=True,
                )
            if nat_vis:
                self._manger_world = draw_nativity_set_3d(
                    fb, cam, NATIVITY_POS, yaw=NATIVITY_YAW, scale=NATIVITY_SCALE,
                    t=self.t, light_dir=_PROP_LIGHT_DIR, point_lights=(),
                    snow_dusted=snow_dusted, include_static=True, include_dynamic=False, front_cull=True,
                )
            if look["indoor"]:
                draw_festive_garland_3d(
                    fb, cam, -6.35, 6.35, 5.52, -4.15,
                    sag=0.52, n_swags=3, with_pine=True,
                    t=self.t, beat=self._beat_pulse, active=0.95, light_dir=_PROP_LIGHT_DIR,
                    include_static=True, include_dynamic=False,
                )
            else:
                draw_festive_garland_3d(
                    fb, cam, -5.45, 5.55, 4.02, -1.70,
                    sag=0.56, n_swags=3, with_pine=False,
                    t=self.t, beat=self._beat_pulse, active=1.05, light_dir=_PROP_LIGHT_DIR,
                    include_static=True, include_dynamic=False,
                )

            if self._static_rgb is None or self._static_rgb.shape != (H, W, 3):
                self._static_rgb = fb.rgb.copy()
                self._static_zbuf = fb.zbuf.copy()
                self._static_matbuf = fb.matbuf.copy()
            else:
                np.copyto(self._static_rgb, fb.rgb)
                np.copyto(self._static_zbuf, fb.zbuf)
                np.copyto(self._static_matbuf, fb.matbuf)
            self._static_look = look_key
            self._static_t = self.t
            self._static_cam_pos[:] = self._cam_pos
            self._static_cam_tgt[:] = self._cam_tgt
            self._static_cam_fov = self._cam_fov
            self._static_cam_roll = self._cam_roll
            self._static_lmg_a = self._lmg_alpha
        else:
            assert self._static_rgb is not None and self._static_zbuf is not None and self._static_matbuf is not None
            np.copyto(fb.rgb, self._static_rgb)
            np.copyto(fb.zbuf, self._static_zbuf)
            np.copyto(fb.matbuf, self._static_matbuf)

        # 5b) LIVE Dynamic Setpiece Animation EVERY Frame (flames, embers, Dove wings, 64 bulbs, Starlight Beam!)
        if hearth_vis:
            self._fire_world = draw_hearth_and_stockings_3d(
                fb, cam, HEARTH_POS, yaw=HEARTH_YAW, scale=HEARTH_SCALE,
                t=self.t, kick=self._kick_s, light_dir=_PROP_LIGHT_DIR, point_lights=(),
                snow_dusted=snow_dusted, include_static=False, include_dynamic=True, front_cull=True,
            )
        if tree_vis:
            self._dove_world, self._bauble_world = draw_christmas_tree_3d(
                fb, cam, TREE_POS, scale=TREE_SCALE,
                t=self.t, beat=self._beat_pulse, energy=self._energy_s,
                variant=look_key, light_dir=_PROP_LIGHT_DIR, point_lights=(),
                sway_bauble=self._bauble_sway, include_static=False, include_dynamic=True, front_cull=True,
            )
        if nat_vis:
            self._manger_world = draw_nativity_set_3d(
                fb, cam, NATIVITY_POS, yaw=NATIVITY_YAW, scale=NATIVITY_SCALE,
                t=self.t, light_dir=_PROP_LIGHT_DIR, point_lights=(),
                snow_dusted=snow_dusted, include_static=False, include_dynamic=True, front_cull=True,
            )

        # 6) ALL 8 Friends (7 LLM-tans + Stick-Body Claude) + Ladder, Tangled Lights, Gifts & Cocoa Mugs!
        self._draw_all_friends_and_handhelds(
            fb, cam, look_key, look, _CHAR_LIGHT_DIR, fire_flk,
        )

        # 7) Lush Draped Swag Garlands, Sconce/Candle Halos, /lmg/ 3D Lights, Snow, Sparkles & 3D Hearts!
        self._draw_atmosphere_and_vfx(fb, cam, look)

        # 8) Fast Fused In-Place Holiday Post-Processing: Warm Silky Bloom + Filmic Tonemap + Vignette!
        _postprocess_holiday_inplace(
            fb.rgb,
            bloom_th=look["bloom_th"],
            bloom_str=look["bloom_str"] + 0.06 * self._energy_s,
            exposure=look["exposure"],
            vig_str=look["vignette"],
        )
        return fb

    # ------------------------------------------------------------------ Scene entrypoints
    def draw_pixels(self, px: np.ndarray, telem: Telemetry | None = None) -> np.ndarray:
        H, W = px.shape[0], px.shape[1]
        if H < 2 or W < 1:
            return px
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)
        fb = self._render_frame_3d(W, H, telem)
        px[:] = fb.rgb
        return px

    def render(self, cv, mode: str = "ascii", telem: Telemetry | None = None):
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)
        H, W = max(2, cv.h * 2), max(1, cv.w)
        fb = self._render_frame_3d(W, H, telem)
        self._held = blit_semantic(
            cv,
            fb,
            mode=mode,
            held=self._held,
            edge_strength=0.28,
            gamma=self.gamma,
            floor=self.floor,
            bgfill=self.bgfill,
        )
        self.draw_overlay(cv, telem)

    # ------------------------------------------------------------------ Overlay (Zero Tofu!)
    def draw_overlay(self, cv, telem: Telemetry | None = None) -> None:
        w, h = cv.w, cv.h
        if w < 36 or h < 14:
            return

        # 1) Occasional "Merry Christmas /lmg/!" Glowing Christmas-Lights Banner (rows 4..6, below top HUD!)
        if self._lmg_alpha > 0.05:
            draw_lmg_lights_overlay(cv, self._lmg_alpha, self.t, self._beat_pulse)

        # 2) Cute Hack-native ASCII floating comic reactions (strictly rows 7..h-4 so ZERO HUD or banner overlap!)
        min_row = 7 if self._lmg_alpha > 0.05 else 4
        max_row = h - 4
        if self._pops and max_row >= min_row:
            for p in self._pops:
                rise = p.age * 0.35
                sx, sy, dz, ok = self._cam.project(v3(p.x, p.y + rise, p.z))
                if not bool(ok) or float(dz) > 20.0:
                    continue
                txt = f" {p.text} "
                cx = clamp(int(round(float(sx))) - len(txt) // 2, 1, max(1, w - len(txt) - 1))
                cy = int(round(float(sy) * 0.5))
                if min_row <= cy <= max_row and len(txt) < w - 2:
                    fade = min(1.0, min(p.age * 4.5, (1.0 - p.age / p.life) * 2.4))
                    if fade > 0.12:
                        cv.shade(int(cx), cy, len(txt), 1, 1.0 - 0.74 * fade)
                        cv.text(int(cx), cy, txt, p.col, alpha=fade)
