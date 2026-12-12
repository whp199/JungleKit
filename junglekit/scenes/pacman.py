# SPDX-License-Identifier: AGPL-3.0-or-later
"""Chibi Pac-Party — Pac-Man-ified Gemma, Neon & LLM-tan girls eating sweets, cakes & sharing hugs.

A StasisKit-grade 3D tilted-perspective procedural confectionery maze:
  - Endless seeded sector-streaming 3D bakery labyrinth (`_EndlessMaze`) with braided
    Pac-Man loops, central cake plazas, beveled glowing walls, baked corner finials/lanterns,
    and a glossy checkered floor with cached wall ambient occlusion, neon/pastel bounce
    reflections, and soft drop shadows under every Pac-girl and dessert.
  - 6 active Pac-Man-ified 3D chibi girls (always starring Pac-Gemma & Pac-Neon alongside
    Pac-Mini, Pac-Dipsy, Pac-Chonk, Pac-Kimi & Pac-Inky rotating seamlessly across sectors),
    each rendered with a real analytic CSG chomping 3D wedge mouth, expressive anime eyes,
    rosy blushes, batched sculpted 3D hair & signature accessories, and stubby hugging arms!
  - Glowing sugar-pellet trails & pastel macarons genuinely eaten as the girls chomp through
    corridors, plus sculpted Hero 3D Bakery Treats (tiered strawberry shortcakes with lit
    candles, real 3D torus glazed pink/chocolate donuts with rainbow sprinkles, swirl cupcakes,
    matcha Swiss rolls, and grand 3-tier celebration cakes on drops!).
  - Wholesome Hug Events: when two Pac-girls meet or celebrate a cake/breakdown, they squish
    warmly together with joyful `^ ^` eyes, rosy blushes, wrapping chibi arms, and a shower
    of sculpted glowing 3D floating pink & gold hearts!
  - Smooth procedural 3D camera director (unobstructed 3/4 arcade-diorama chase favoring
    front/profile chomping angles, cozy hug/cake close-ups, and elevated sweeping maze views).
  - Three distinct variants with custom atmospheric horizons:
      1. Pastel Bakery Maze (`pastel_bakery`) — dreamy berry-peach twilight clouds & frosted trim
      2. Midnight Arcade DX (`neon_arcade`) — glowing retro neon skyline & electric cyan/magenta rails
      3. Moonlit Patisserie (`tea_garden`) — full cratered moon, misty ridge & warm paper lanterns
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .base import Scene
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
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WOOD,
    Camera3D,
    FrameBuffer3D,
    add_bloom,
    apply_vignette,
    blit_semantic,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    tonemap_soft,
    v3,
)
from .pacman_chars import (
    MeshBatch,
    collect_heart_mesh,
    collect_treat_mesh,
    draw_pac_girl_3d,
    get_girl_accent,
)

# -----------------------------------------------------------------------------
# Grid constants, pre-cached RGB vectors & variant artistic palettes
# -----------------------------------------------------------------------------
CELL = 2.40
SECTOR = 8
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_ALL_GIRLS = ("gemma", "neon", "chonk", "dipsy", "mini", "kimi", "inky")
_GUEST_POOL = ("chonk", "dipsy", "mini", "kimi", "inky")

# Precomputed RGB constants (ZERO per-frame hex_rgb() calls!)
_COL_MOON_HALO = hex_rgb("#a8d4ff")
_COL_MOON_DISC = hex_rgb("#fff7dc")
_COL_MOON_MARIA = hex_rgb("#cfd5dc")
_COL_HUG_POOL = hex_rgb("#ff6ca8")
_COL_HUG_LIGHT = hex_rgb("#ff70b4")
_COL_NEON_LIGHT = hex_rgb("#38e8ff")
_COL_CAKE_GLOW = hex_rgb("#ffbe54")
_COL_CAKE_LIGHT = hex_rgb("#ffbe52")
_COL_CANDLE_FLAME = hex_rgb("#ffcf4c")
_COL_INK_DOT = hex_rgb("#100e1c")
_COL_MAC_PELLET = hex_rgb("#ffa8dc")
_COL_PETAL = hex_rgb("#ff9ac8")
_COL_HEART_PAL = (
    hex_rgb("#ff5c9e"),
    hex_rgb("#ff88c8"),
    hex_rgb("#ffd652"),
    hex_rgb("#ff4884"),
)
_COL_CONFETTI_PAL = (
    hex_rgb("#ff8cc4"),
    hex_rgb("#ffe268"),
    hex_rgb("#68f0ff"),
    hex_rgb("#b89aff"),
    hex_rgb("#78ffaa"),
)
_COL_CLOUD_PASTEL = hex_rgb("#ffb8d8")
_COL_ARCADE_TOWER = hex_rgb("#0a0824")
_COL_ARCADE_CYAN = hex_rgb("#34f0ff")
_COL_ARCADE_PINK = hex_rgb("#ff48c8")
_COL_GARDEN_RIDGE = hex_rgb("#10202e")

_THEMES = {
    "pastel_bakery": {
        "sky_top": hex_rgb("#26123d"),
        "sky_mid": hex_rgb("#623070"),
        "sky_hor": hex_rgb("#ffa4be"),
        "fog": hex_rgb("#7c466e"),
        "fog_dist": 42.0,
        "floor_a": hex_rgb("#653e5a"),
        "floor_b": hex_rgb("#4f2f47"),
        "grout": hex_rgb("#8f6482"),
        "floor_spec": hex_rgb("#dc94be"),
        "wall_side_a": hex_rgb("#e86ca6"),
        "wall_side_b": hex_rgb("#4cb6f2"),
        "wall_top": hex_rgb("#fff3f7"),
        "wall_rim_a": hex_rgb("#ff8ec4"),
        "wall_rim_b": hex_rgb("#7ce8ff"),
        "wall_em": 0.34,
        "wall_mat": MAT_WOOD,
        "wall_bounce": hex_rgb("#ff8ac4"),
        "pellet_col": hex_rgb("#ffea78"),
        "pellet_glow": hex_rgb("#ffd24c"),
        "finial_col": hex_rgb("#ff70b4"),
        "finial_glow": hex_rgb("#ffe888"),
        "light_dir": normalize3(v3(0.42, 0.82, 0.38)),
        "light_col": hex_rgb("#fff4e8"),
        "amb_sky": hex_rgb("#684e7c"),
        "amb_gnd": hex_rgb("#362038"),
        "bloom_th": 0.74,
        "bloom_str": 0.30,
        "vignette": 0.20,
        "hud_accent": (1.00, 0.74, 0.90),
        "treat_pool": ("shortcake", "donut_pink", "cupcake", "donut_choco", "matcha_roll"),
        "has_moon": False,
        "has_petals": False,
        "has_stars": True,
        "has_arcade_sky": False,
        "has_clouds": True,
        "star_gain": 0.90,
    },
    "neon_arcade": {
        "sky_top": hex_rgb("#030312"),
        "sky_mid": hex_rgb("#0d0930"),
        "sky_hor": hex_rgb("#3c1474"),
        "fog": hex_rgb("#130830"),
        "fog_dist": 45.0,
        "floor_a": hex_rgb("#10142e"),
        "floor_b": hex_rgb("#171c40"),
        "grout": hex_rgb("#2c3a7a"),
        "floor_spec": hex_rgb("#5270cc"),
        "wall_side_a": hex_rgb("#1632a6"),
        "wall_side_b": hex_rgb("#421592"),
        "wall_top": hex_rgb("#18225a"),
        "wall_rim_a": hex_rgb("#34f4ff"),
        "wall_rim_b": hex_rgb("#ff48cc"),
        "wall_em": 0.84,
        "wall_mat": MAT_METAL,
        "wall_bounce": hex_rgb("#2ee8ff"),
        "pellet_col": hex_rgb("#ffe85c"),
        "pellet_glow": hex_rgb("#ff9c38"),
        "finial_col": hex_rgb("#ff4ad0"),
        "finial_glow": hex_rgb("#48f6ff"),
        "light_dir": normalize3(v3(0.35, 0.84, 0.42)),
        "light_col": hex_rgb("#e8eeff"),
        "amb_sky": hex_rgb("#323c70"),
        "amb_gnd": hex_rgb("#161432"),
        "bloom_th": 0.66,
        "bloom_str": 0.42,
        "vignette": 0.24,
        "hud_accent": (0.32, 0.94, 1.00),
        "treat_pool": ("donut_pink", "shortcake", "donut_choco", "cupcake", "shortcake"),
        "has_moon": False,
        "has_petals": False,
        "has_stars": True,
        "has_arcade_sky": True,
        "has_clouds": False,
        "star_gain": 1.15,
    },
    "tea_garden": {
        "sky_top": hex_rgb("#070f26"),
        "sky_mid": hex_rgb("#16264c"),
        "sky_hor": hex_rgb("#3c5076"),
        "fog": hex_rgb("#1f2f48"),
        "fog_dist": 45.0,
        "floor_a": hex_rgb("#324244"),
        "floor_b": hex_rgb("#263438"),
        "grout": hex_rgb("#1a2428"),
        "floor_spec": hex_rgb("#6c8e98"),
        "wall_side_a": hex_rgb("#1e5e46"),
        "wall_side_b": hex_rgb("#286e50"),
        "wall_top": hex_rgb("#388e60"),
        "wall_rim_a": hex_rgb("#ffda7e"),
        "wall_rim_b": hex_rgb("#ffaccb"),
        "wall_em": 0.36,
        "wall_mat": MAT_FOLIAGE,
        "wall_bounce": hex_rgb("#ffd278"),
        "pellet_col": hex_rgb("#fff09c"),
        "pellet_glow": hex_rgb("#ffb852"),
        "finial_col": hex_rgb("#ffd470"),
        "finial_glow": hex_rgb("#ffae44"),
        "light_dir": normalize3(v3(-0.34, 0.78, 0.52)),
        "light_col": hex_rgb("#f0f5ff"),
        "amb_sky": hex_rgb("#344868"),
        "amb_gnd": hex_rgb("#1c2624"),
        "bloom_th": 0.72,
        "bloom_str": 0.34,
        "vignette": 0.22,
        "hud_accent": (0.68, 0.96, 0.72),
        "treat_pool": ("matcha_roll", "shortcake", "cupcake", "matcha_roll", "donut_pink"),
        "has_moon": True,
        "has_petals": True,
        "has_stars": True,
        "has_arcade_sky": False,
        "has_clouds": False,
        "star_gain": 1.38,
    },
}

# Pre-generated backdrop stars + arcade skyline silhouette + garden horizon ridge
_SRNG = np.random.default_rng(9090)
_STAR_DIRS = normalize3(
    np.column_stack(
        (
            _SRNG.uniform(-1.0, 1.0, 120),
            _SRNG.uniform(0.02, 0.75, 120),
            _SRNG.uniform(-1.0, 1.0, 120),
        )
    ).astype(F32)
)
_STAR_PH = _SRNG.uniform(0.0, math.tau, 120).astype(F32)
_STAR_COLS = np.array(
    [hex_rgb("#ffffff"), hex_rgb("#ffe6b8"), hex_rgb("#c6eeff"), hex_rgb("#ffd2f0")], F32
)[_SRNG.integers(0, 4, 120)]

# Stepped retro-arcade skyline heights (256 azimuth bins) & misty garden hills (128 bins)
_SKYLINE_H = np.zeros(256, F32)
_SKYLINE_TRIM = np.zeros(256, dtype=bool)
_i = 0
while _i < 256:
    _w = int(_SRNG.integers(3, 7))
    _h = float(_SRNG.uniform(0.014, 0.058)) if _SRNG.random() < 0.76 else 0.006
    _SKYLINE_H[_i : min(256, _i + _w)] = _h
    _SKYLINE_TRIM[_i : min(256, _i + _w)] = (_SRNG.random() < 0.5)
    _i += _w
_RIDGE_H = (
    0.018
    + 0.024 * np.sin(np.linspace(0.0, 6.0 * math.pi, 128, endpoint=False))
    + 0.014 * np.cos(np.linspace(0.0, 14.0 * math.pi, 128, endpoint=False) + 0.9)
).clip(0.008, 0.056).astype(F32)

# Quantization ladder for large soft_splat radii to collapse stencil tiers
_R_QCUTS = np.array([1.7, 2.4, 3.4, 4.8, 6.8], F32)
_R_QVALS = np.array([1.45, 2.05, 2.85, 4.05, 5.75, 8.0], F32)


# -----------------------------------------------------------------------------
# Data structures for Maze Sectors, Treats, Pac-Girls, Hearts & Particles
# -----------------------------------------------------------------------------
@dataclass
class _Treat:
    tid: int
    gx: int
    gz: int
    kind: str
    scale: float = 1.0
    bite_frac: float = 0.0
    eaten: bool = False
    respawn_t: float = 0.0
    is_celebration: bool = False


@dataclass
class _SectorData:
    sx: int
    sz: int
    walls: np.ndarray
    style_parity: int
    plaza: tuple[int, int]
    pellets: dict[tuple[int, int], int] = field(default_factory=dict)
    treats: list[_Treat] = field(default_factory=list)
    finials: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class _PacGirl:
    name: str
    gx: int
    gz: int
    nx: int
    nz: int
    frac: float = 0.0
    x: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    target_yaw: float = 0.0
    speed: float = 2.4
    mouth_open: float = 0.24
    chomp_phase: float = 0.0
    chomp_boost: float = 0.0
    expr: str = "idle"
    state: str = "roam"
    state_t: float = 0.0
    eat_treat_id: int = -1
    hug_partner: str = ""
    hug_cd: float = 0.0
    hug_amt: float = 0.0
    blink_t: float = 2.0
    sway_seed: float = 0.0
    prev_dir: tuple[int, int] = (1, 0)
    guest_slot: bool = False


@dataclass
class _Heart3D:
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
class _Sparkle:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    age: float
    life: float
    size: float
    col: np.ndarray


@dataclass
class _CharmPop:
    x: float
    y: float
    z: float
    text: str
    col: tuple[float, float, float]
    age: float = 0.0
    life: float = 1.9
    priority: int = 1


# -----------------------------------------------------------------------------
# Endless Procedural Sector-Streaming Confectionery Maze
# -----------------------------------------------------------------------------
class _EndlessMaze:
    """Seeded infinite sector-streaming Pac-Man confectionery labyrinth (O(1) bounded RAM)."""

    def __init__(self, base_seed: int, treat_pool: tuple[str, ...]):
        self.base_seed = int(base_seed) & 0x7FFFFFFF
        self.treat_pool = treat_pool
        self.sectors: dict[tuple[int, int], _SectorData] = {}
        self._next_tid = 1
        self._treat_index: dict[int, _Treat] = {}

    def _sector_rng(self, sx: int, sz: int) -> np.random.Generator:
        h = (self.base_seed ^ (sx * 73856093) ^ (sz * 19349663) ^ 0x5A17) & 0xFFFFFFFF
        return np.random.default_rng(h)

    def get_sector(self, sx: int, sz: int) -> _SectorData:
        key = (sx, sz)
        sec = self.sectors.get(key)
        if sec is not None:
            return sec
        sec = self._generate_sector(sx, sz)
        self.sectors[key] = sec
        return sec

    def _generate_sector(self, sx: int, sz: int) -> _SectorData:
        rng = self._sector_rng(sx, sz)
        walls = np.zeros((SECTOR, SECTOR), dtype=bool)

        doors = {1, 4, 6}
        for i in range(SECTOR):
            if i not in doors:
                walls[0, i] = True
                walls[SECTOR - 1, i] = True
                walls[i, 0] = True
                walls[i, SECTOR - 1] = True

        arch = int(rng.integers(0, 6))
        plaza_lx, plaza_lz = 3, 3
        if arch == 0:
            for lx, lz in ((2, 2), (2, 5), (5, 2), (5, 5)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 4, 4
        elif arch == 1:
            for lx, lz in ((2, 2), (3, 2), (5, 2), (2, 5), (4, 5), (5, 5)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 3, 4
        elif arch == 2:
            for lx, lz in ((2, 2), (2, 3), (2, 5), (5, 2), (5, 4), (5, 5)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 4, 3
        elif arch == 3:
            for lx, lz in ((2, 2), (3, 2), (2, 3), (5, 5), (4, 5), (5, 4)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 4, 3
        elif arch == 4:
            for lx, lz in ((2, 2), (5, 2), (2, 5), (5, 5), (3, 5), (4, 2)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 3, 3
        else:
            for lx, lz in ((2, 2), (2, 3), (5, 4), (5, 5), (4, 2), (3, 5)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 4, 4

        if rng.random() < 0.5:
            walls = walls[::-1, :].copy()
            plaza_lx = SECTOR - 1 - plaza_lx
        if rng.random() < 0.5:
            walls = walls[:, ::-1].copy()
            plaza_lz = SECTOR - 1 - plaza_lz

        for dx in (0, 1):
            for dz in (0, 1):
                px = max(1, min(SECTOR - 2, plaza_lx + dx - 1))
                pz = max(1, min(SECTOR - 2, plaza_lz + dz - 1))
                walls[px, pz] = False

        for i in doors:
            walls[0, i] = False
            walls[SECTOR - 1, i] = False
            walls[i, 0] = False
            walls[i, SECTOR - 1] = False

        visited = np.zeros((SECTOR, SECTOR), dtype=bool)
        q = [(1, 1)]
        walls[1, 1] = False
        visited[1, 1] = True
        while q:
            cx, cz = q.pop()
            for dx, dz in _DIRS:
                nx, nz = cx + dx, cz + dz
                if 0 <= nx < SECTOR and 0 <= nz < SECTOR and not walls[nx, nz] and not visited[nx, nz]:
                    visited[nx, nz] = True
                    q.append((nx, nz))
        for lx in range(1, SECTOR - 1):
            for lz in range(1, SECTOR - 1):
                if not walls[lx, lz] and not visited[lx, lz]:
                    walls[lx, lz] = True

        gx0, gz0 = sx * SECTOR, sz * SECTOR
        plaza_g = (gx0 + plaza_lx, gz0 + plaza_lz)
        sec = _SectorData(
            sx=sx, sz=sz, walls=walls,
            style_parity=(sx + sz) & 1, plaza=plaza_g,
        )

        treat_cells: set[tuple[int, int]] = set()
        is_celeb = ((sx * 3 + sz * 5) % 2 == 0) and not (sx == 0 and sz == 0)
        hero_kind = "giant_cake" if is_celeb else "shortcake"
        t_hero = _Treat(
            tid=self._next_tid, gx=plaza_g[0], gz=plaza_g[1],
            kind=hero_kind, scale=1.14 if is_celeb else 1.06, is_celebration=is_celeb,
        )
        self._next_tid += 1
        sec.treats.append(t_hero)
        self._treat_index[t_hero.tid] = t_hero
        treat_cells.add(plaza_g)

        candidates = []
        for lx in range(1, SECTOR - 1):
            for lz in range(1, SECTOR - 1):
                if not walls[lx, lz]:
                    gpos = (gx0 + lx, gz0 + lz)
                    if abs(gpos[0] - plaza_g[0]) + abs(gpos[1] - plaza_g[1]) >= 2:
                        candidates.append(gpos)
        if candidates:
            perm = rng.permutation(len(candidates))
            for idx in perm:
                if len(sec.treats) >= 6:
                    break
                gp = candidates[int(idx)]
                if all(abs(gp[0] - tc[0]) + abs(gp[1] - tc[1]) >= 2 for tc in treat_cells):
                    kind = str(self.treat_pool[len(sec.treats) % len(self.treat_pool)])
                    tr = _Treat(tid=self._next_tid, gx=gp[0], gz=gp[1], kind=kind, scale=1.04)
                    self._next_tid += 1
                    sec.treats.append(tr)
                    self._treat_index[tr.tid] = tr
                    treat_cells.add(gp)

        for lx in range(SECTOR):
            for lz in range(SECTOR):
                if walls[lx, lz]:
                    if 1 <= lx <= SECTOR - 2 and 1 <= lz <= SECTOR - 2:
                        n_adj = sum(1 for dx, dz in _DIRS if walls[lx + dx, lz + dz])
                        if n_adj <= 1 or (lx in (2, 5) and lz in (2, 5) and rng.random() < 0.65):
                            sec.finials.append((gx0 + lx, gz0 + lz))
                    continue
                gp = (gx0 + lx, gz0 + lz)
                if gp in treat_cells:
                    continue
                is_corner_bonus = (lx in (1, 6) and lz in (1, 6)) or (rng.random() < 0.14)
                sec.pellets[gp] = int(rng.integers(2, 6)) if is_corner_bonus else 1

        return sec

    def is_wall(self, gx: int, gz: int) -> bool:
        sx, lx = divmod(gx, SECTOR)
        sz, lz = divmod(gz, SECTOR)
        return bool(self.get_sector(sx, sz).walls[lx, lz])

    def eat_pellet(self, gx: int, gz: int) -> int:
        sx, lx = divmod(gx, SECTOR)
        sz, lz = divmod(gz, SECTOR)
        sec = self.get_sector(sx, sz)
        return sec.pellets.pop((gx, gz), 0)

    def has_pellet(self, gx: int, gz: int) -> bool:
        sx, sz = gx // SECTOR, gz // SECTOR
        sec = self.sectors.get((sx, sz))
        return sec is not None and ((gx, gz) in sec.pellets)

    def get_treat(self, tid: int) -> _Treat | None:
        return self._treat_index.get(tid)

    def find_treat_at(self, gx: int, gz: int) -> _Treat | None:
        sx, sz = gx // SECTOR, gz // SECTOR
        sec = self.get_sector(sx, sz)
        for tr in sec.treats:
            if not tr.eaten and tr.gx == gx and tr.gz == gz:
                return tr
        return None

    def ensure_around(self, center_sx: int, center_sz: int) -> None:
        for dsx in (-1, 0, 1):
            for dsz in (-1, 0, 1):
                self.get_sector(center_sx + dsx, center_sz + dsz)
        drop_keys = [
            k for k in self.sectors
            if max(abs(k[0] - center_sx), abs(k[1] - center_sz)) > 2
        ]
        for k in drop_keys:
            sec = self.sectors.pop(k)
            for tr in sec.treats:
                self._treat_index.pop(tr.tid, None)

    def tick_replenish(self, dt: float, rng: np.random.Generator) -> None:
        for sec in self.sectors.values():
            for tr in sec.treats:
                if tr.eaten:
                    tr.respawn_t -= dt
                    if tr.respawn_t <= 0.0:
                        tr.eaten = False
                        tr.bite_frac = 0.0
                        tr.is_celebration = False
                        tr.kind = str(self.treat_pool[int(rng.integers(0, len(self.treat_pool)))])
                        tr.scale = 1.05
            if len(sec.pellets) < 14:
                gx0, gz0 = sec.sx * SECTOR, sec.sz * SECTOR
                treat_pos = {(t.gx, t.gz) for t in sec.treats if not t.eaten}
                for lx in range(1, SECTOR - 1):
                    for lz in range(1, SECTOR - 1):
                        if not sec.walls[lx, lz]:
                            gp = (gx0 + lx, gz0 + lz)
                            if gp not in sec.pellets and gp not in treat_pos and rng.random() < 0.42:
                                sec.pellets[gp] = int(rng.integers(2, 6)) if rng.random() < 0.16 else 1

    def spawn_drop_cake(self, gx: int, gz: int) -> _Treat:
        sx, sz = gx // SECTOR, gz // SECTOR
        sec = self.get_sector(sx, sz)
        for tr in sec.treats:
            if not tr.eaten and abs(tr.gx - gx) + abs(tr.gz - gz) <= 1:
                tr.kind = "giant_cake"
                tr.scale = 1.18
                tr.bite_frac = 0.0
                tr.is_celebration = True
                return tr
        sec.pellets.pop((gx, gz), None)
        tr = _Treat(
            tid=self._next_tid, gx=gx, gz=gz,
            kind="giant_cake", scale=1.18, is_celebration=True,
        )
        self._next_tid += 1
        sec.treats.append(tr)
        self._treat_index[tr.tid] = tr
        return tr


# -----------------------------------------------------------------------------
# Cached 3D Beveled Confectionery Maze + Baked Finial Posts Mesh Builder
# -----------------------------------------------------------------------------
def _build_maze_mesh(
    maze: _EndlessMaze,
    cx_cell: int,
    cz_cell: int,
    radius: int,
    theme: dict,
):
    """Build merged beveled 3D maze walls + corner finial posts (cached per cell & variant!).

    Returns `(verts, tris, cols, base_em, mats, finial_orb_pts)`.
    """
    hw = CELL * 0.46
    h_body = 0.60
    h_top = 0.80
    in_b = hw - 0.11

    side_a = theme["wall_side_a"]
    side_b = theme["wall_side_b"]
    top_c = theme["wall_top"]
    rim_a = theme["wall_rim_a"]
    rim_b = theme["wall_rim_b"]
    em_base = float(theme["wall_em"])
    w_mat = int(theme["wall_mat"])
    fin_col = theme["finial_col"]
    zero_e = np.zeros(3, F32)

    verts_list: list[np.ndarray] = []
    tris_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    ems_list: list[np.ndarray] = []
    mats_list: list[np.ndarray] = []
    v_off = 0

    for gx in range(cx_cell - radius, cx_cell + radius + 1):
        for gz in range(cz_cell - radius, cz_cell + radius + 1):
            if not maze.is_wall(gx, gz):
                continue

            wx = gx * CELL
            wz = gz * CELL
            parity = ((gx >> 1) + (gz >> 1)) & 1
            s_col = side_a if parity == 0 else side_b
            r_col = rim_a if parity == 0 else rim_b

            n_px = maze.is_wall(gx + 1, gz)
            n_nx = maze.is_wall(gx - 1, gz)
            n_pz = maze.is_wall(gx, gz + 1)
            n_nz = maze.is_wall(gx, gz - 1)

            x0 = wx - (CELL * 0.50 if n_nx else hw)
            x1 = wx + (CELL * 0.50 if n_px else hw)
            z0 = wz - (CELL * 0.50 if n_nz else hw)
            z1 = wz + (CELL * 0.50 if n_pz else hw)

            ix0 = wx - (CELL * 0.50 if n_nx else in_b)
            ix1 = wx + (CELL * 0.50 if n_px else in_b)
            iz0 = wz - (CELL * 0.50 if n_nz else in_b)
            iz1 = wz + (CELL * 0.50 if n_pz else in_b)

            # Top cap: crisp outer frosting/neon border + recessed decorative inner panel (zero flat slabs!)
            m_in = in_b * 0.54
            mx0 = wx - (CELL * 0.42 if n_nx else m_in)
            mx1 = wx + (CELL * 0.42 if n_px else m_in)
            mz0 = wz - (CELL * 0.42 if n_nz else m_in)
            mz1 = wz + (CELL * 0.42 if n_pz else m_in)
            v = np.array(
                [
                    [x0, 0.0, z0], [x1, 0.0, z0], [x1, 0.0, z1], [x0, 0.0, z1],
                    [x0, h_body, z0], [x1, h_body, z0], [x1, h_body, z1], [x0, h_body, z1],
                    [ix0, h_top, iz0], [ix1, h_top, iz0], [ix1, h_top, iz1], [ix0, h_top, iz1],
                    [mx0, h_top + 0.015, mz0], [mx1, h_top + 0.015, mz0], [mx1, h_top + 0.015, mz1], [mx0, h_top + 0.015, mz1],
                ],
                F32,
            )

            # Outer top border ring + subtly tinted decorative center inlay
            t_loc = [
                (8, 11, 10), (8, 10, 9),
                (12, 15, 14), (12, 14, 13),
            ]
            inlay_c = top_c * F32(0.84) + s_col * F32(0.16)
            c_loc = [top_c, top_c, inlay_c, inlay_c]
            top_em = r_col * F32(em_base * 0.24)
            inlay_em = r_col * F32(em_base * 0.42)
            e_loc = [top_em, top_em, inlay_em, inlay_em]
            m_loc = [w_mat, w_mat, w_mat, w_mat]

            faces = (
                (not n_nz, (0, 4, 5, 1), (4, 8, 9, 5)),
                (not n_px, (1, 5, 6, 2), (5, 9, 10, 6)),
                (not n_pz, (2, 6, 7, 3), (6, 10, 11, 7)),
                (not n_nx, (3, 7, 4, 0), (7, 11, 8, 4)),
            )
            rim_em = r_col * F32(em_base)
            for exposed, (a, b, c, d), (e0, e1, e2, e3) in faces:
                if not exposed:
                    continue
                t_loc.extend(((a, b, c), (a, c, d)))
                c_loc.extend((s_col, s_col))
                e_loc.extend((zero_e, zero_e))
                m_loc.extend((w_mat, w_mat))
                t_loc.extend(((e0, e1, e2), (e0, e2, e3)))
                c_loc.extend((r_col, r_col))
                e_loc.extend((rim_em, rim_em))
                m_loc.extend((MAT_GLOW, MAT_GLOW))

            verts_list.append(v)
            tris_list.append(np.array(t_loc, I32) + v_off)
            cols_list.append(np.array(c_loc, F32))
            ems_list.append(np.array(e_loc, F32))
            mats_list.append(np.array(m_loc, U8))
            v_off += 16

    # Bake sleek corner finial / lantern posts right into the cached maze mesh!
    fin_orb_pts = []
    pr = F32(0.068)
    for sec in maze.sectors.values():
        for fx_g, fz_g in sec.finials:
            if abs(fx_g - cx_cell) <= 6 and abs(fz_g - cz_cell) <= 6:
                wx, wz = float(fx_g * CELL), float(fz_g * CELL)
                fin_orb_pts.append((wx, 1.32, wz))
                # 4-sided slender vertical post (8 tris)
                pv = np.array(
                    [
                        [wx - pr, 0.78, wz - pr], [wx + pr, 0.78, wz - pr],
                        [wx + pr, 0.78, wz + pr], [wx - pr, 0.78, wz + pr],
                        [wx - pr * 0.85, 1.20, wz - pr * 0.85], [wx + pr * 0.85, 1.20, wz - pr * 0.85],
                        [wx + pr * 0.85, 1.20, wz + pr * 0.85], [wx - pr * 0.85, 1.20, wz + pr * 0.85],
                    ],
                    F32,
                )
                pt = np.array(
                    [
                        [0, 4, 5], [0, 5, 1],
                        [1, 5, 6], [1, 6, 2],
                        [2, 6, 7], [2, 7, 3],
                        [3, 7, 4], [3, 4, 0],
                    ],
                    I32,
                ) + I32(v_off)
                verts_list.append(pv)
                tris_list.append(pt)
                cols_list.append(np.broadcast_to(fin_col.reshape(1, 3), (8, 3)).copy())
                ems_list.append(np.broadcast_to((fin_col * F32(0.18)).reshape(1, 3), (8, 3)).copy())
                mats_list.append(np.full(8, w_mat, U8))
                v_off += 8

    if not verts_list:
        return None
    fin_arr = np.asarray(fin_orb_pts, F32) if fin_orb_pts else np.zeros((0, 3), F32)
    return (
        np.concatenate(verts_list, axis=0),
        np.concatenate(tris_list, axis=0),
        np.concatenate(cols_list, axis=0),
        np.concatenate(ems_list, axis=0),
        np.concatenate(mats_list, axis=0),
        fin_arr,
    )


def _build_occ_grid(maze: _EndlessMaze, cx_c: int, cz_c: int, R_occ: int = 9) -> np.ndarray:
    """Build smoothed wall-occupancy AO & bounce grid (cached per cell!)."""
    N_occ = 2 * R_occ + 1
    occ = np.zeros((N_occ, N_occ), F32)
    for ox in range(N_occ):
        gx_i = cx_c - R_occ + ox
        for oz in range(N_occ):
            if maze.is_wall(gx_i, cz_c - R_occ + oz):
                occ[ox, oz] = F32(1.0)
    p_occ = np.pad(occ, 1, mode="edge")
    return (
        p_occ[1:-1, 1:-1] * F32(0.40)
        + (p_occ[:-2, 1:-1] + p_occ[2:, 1:-1] + p_occ[1:-1, :-2] + p_occ[1:-1, 2:]) * F32(0.11)
        + (p_occ[:-2, :-2] + p_occ[:-2, 2:] + p_occ[2:, :-2] + p_occ[2:, 2:]) * F32(0.04)
    ).astype(F32)


# -----------------------------------------------------------------------------
# Main Scene: PacmanScene ("Chibi Pac-Party")
# -----------------------------------------------------------------------------
class PacmanScene(Scene):
    key = "pacman"
    title = "Chibi Pac-Party"
    subtitle = "Pac-Man-ified girls eating sweets, cakes & sharing hugs"
    default_genre = "jungle"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.28
    gamma = 0.92
    floor = 0.05
    edges = False
    variants = ("pastel_bakery", "neon_arcade", "tea_garden")
    variant_labels = ("Pastel Bakery Maze", "Midnight Arcade DX", "Moonlit Patisserie")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fb: FrameBuffer3D | None = None
        self._cam: Camera3D | None = None
        self._held = None
        self._batch = MeshBatch()

        self._maze: _EndlessMaze | None = None
        self._girls: list[_PacGirl] = []
        self._hearts: list[_Heart3D] = []
        self._sparkles: list[_Sparkle] = []
        self._pops: list[_CharmPop] = []
        self._ink_trails: list[tuple[float, float, float]] = []
        self._petals: list[tuple[float, float, float, float]] = []

        # Party progression & camera director state
        self._party_sx = 0
        self._party_sz = 0
        self._sector_timer = 0.0
        self._guest_cursor = 4
        self._score = 0
        self._combo = 0
        self._combo_t = 0.0
        self._hug_count = 0
        self._global_hug_cd = 2.0
        self._was_drop = False
        self._was_breakdown = False
        self._drop_cake_cd = 0.0

        # Smooth cinema camera director state
        self._cam_mode = "diorama_chase"
        self._cam_mode_t = 0.0
        self._cam_az = 0.36
        self._cam_az_target = 0.36
        self._cam_closeup_az = 0.36
        self._cam_pos = np.array([6.0, 3.50, 15.0], F32)
        self._cam_tgt = np.array([7.5, 1.08, 7.5], F32)
        self._cam_fov = 50.5
        self._cam_init = False
        self._plaza_smooth = np.array([7.5, 7.5], F32)
        self._anchor_smooth = np.array([7.5, 7.5], F32)
        self._cam_lock_girl = ""
        self._cam_lock_partner = ""
        self._cam_lock_treat_id = -1
        self._cam_closeup_cd = 2.2
        self._cam_linger_t = 0.0
        self._cam_linger_pos = np.array([7.5, 0.90, 7.5], F32)
        self._cam_drop_hold_t = 0.0
        self._wall_lift = 0.0

        # Cached wall mesh & floor AO occupancy grid (keyed ONLY on cell & variant!)
        self._mesh_key = None
        self._mesh_cache = None
        self._occ_key = None
        self._occ_cache: np.ndarray | None = None

        self._reset_world()

    def _theme(self) -> dict:
        vname = self.variants[self.variant % len(self.variants)]
        return _THEMES[vname]

    def _reset_world(self) -> None:
        theme = self._theme()
        seed = int(self.rng.integers(0, 1_000_000_000))
        self._maze = _EndlessMaze(seed, theme["treat_pool"])
        self._party_sx = 0
        self._party_sz = 0
        self._maze.ensure_around(0, 0)
        self._sector_timer = 0.0
        self._score = 0
        self._combo = 0
        self._combo_t = 0.0
        self._hug_count = 0
        self._global_hug_cd = 1.6
        self._drop_cake_cd = 0.0
        self._was_drop = False
        self._was_breakdown = False
        self._hearts.clear()
        self._sparkles.clear()
        self._pops.clear()
        self._ink_trails.clear()
        self._mesh_key = None
        self._mesh_cache = None
        self._occ_key = None
        self._occ_cache = None

        sec0 = self._maze.get_sector(0, 0)
        px, pz = sec0.plaza
        open_cells: list[tuple[int, int]] = []
        for lx in range(1, SECTOR - 1):
            for lz in range(1, SECTOR - 1):
                if not sec0.walls[lx, lz]:
                    open_cells.append((lx, lz))
        open_cells.sort(key=lambda c: abs(c[0] - px) + abs(c[1] - pz))

        start_cast = ["gemma", "neon", "chonk", "dipsy", "mini", "inky"]
        self._guest_cursor = 3
        self._girls = []
        for idx, gname in enumerate(start_cast):
            gx, gz = open_cells[min(idx + 1, len(open_cells) - 1)]
            nx, nz = self._pick_next_cell(gx, gz, (1, 0), target=(px, pz))
            ang = math.atan2((nx - gx), (nz - gz))
            self._girls.append(
                _PacGirl(
                    name=gname,
                    gx=gx, gz=gz, nx=nx, nz=nz,
                    frac=float(self.rng.uniform(0.0, 0.35)),
                    x=gx * CELL, z=gz * CELL,
                    yaw=ang, target_yaw=ang,
                    speed=float(2.20 + 0.14 * (idx % 3)),
                    chomp_phase=float(idx * 1.15),
                    sway_seed=float(idx * 1.7),
                    blink_t=float(self.rng.uniform(1.5, 4.5)),
                    prev_dir=(nx - gx, nz - gz),
                    guest_slot=(idx >= 2),
                )
            )

        self._petals = [
            (
                float(px * CELL + self.rng.uniform(-12.0, 12.0)),
                float(self.rng.uniform(0.6, 6.2)),
                float(pz * CELL + self.rng.uniform(-12.0, 12.0)),
                float(self.rng.uniform(0.0, math.tau)),
            )
            for _ in range(36)
        ]

        cx, cz = px * CELL, pz * CELL
        self._plaza_smooth = np.array([cx, cz], F32)
        self._anchor_smooth = np.array([cx, cz], F32)
        self._cam_tgt = np.array([cx, 1.08, cz], F32)
        self._cam_az = 0.36
        self._cam_az_target = 0.36
        self._cam_closeup_az = 0.36
        self._cam_pos = np.array([cx + math.sin(0.36) * 7.65, 3.50, cz + math.cos(0.36) * 7.65], F32)
        self._cam_fov = 50.5
        self._cam_mode = "diorama_chase"
        self._cam_mode_t = 0.0
        self._cam_lock_girl = ""
        self._cam_lock_partner = ""
        self._cam_lock_treat_id = -1
        self._cam_closeup_cd = 2.2
        self._cam_linger_t = 0.0
        self._cam_linger_pos = np.array([cx, 0.88, cz], F32)
        self._cam_drop_hold_t = 0.0
        self._wall_lift = 0.0
        self._cam_init = True

    # -- lifecycle ---------------------------------------------------------
    def on_enter(self) -> None:
        self._held = None

    def on_variant(self) -> None:
        self._held = None
        if self._maze is not None:
            self._maze.treat_pool = self._theme()["treat_pool"]
        self._mesh_key = None
        self._mesh_cache = None
        self._occ_key = None
        self._occ_cache = None

    def resize(self, w: int, h: int) -> None:
        self._held = None

    def on_exit(self) -> None:
        self._held = None
        self._mesh_key = None
        self._mesh_cache = None
        self._occ_key = None
        self._occ_cache = None
        self._batch.clear()
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._cam = None
        self._hearts.clear()
        self._sparkles.clear()
        self._pops.clear()
        self._ink_trails.clear()

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 44 or self.h < 18:
            return None
        return (int(self.w * 0.22), int(self.h * 0.22), max(16, int(self.w * 0.56)), max(8, int(self.h * 0.56)))

    # -- pathfinding & event helpers --------------------------------------
    def _pick_next_cell(
        self,
        gx: int,
        gz: int,
        prev_dir: tuple[int, int],
        target: tuple[int, int],
    ) -> tuple[int, int]:
        assert self._maze is not None
        opts: list[tuple[float, int, int]] = []
        tx, tz = target
        for dx, dz in _DIRS:
            nx, nz = gx + dx, gz + dz
            if self._maze.is_wall(nx, nz):
                continue
            score = float(self.rng.uniform(0.0, 1.35))
            if (dx, dz) == (-prev_dir[0], -prev_dir[1]):
                score -= 2.2
            if self._maze.has_pellet(nx, nz):
                score += 1.65
            if self._maze.find_treat_at(nx, nz) is not None:
                score += 4.2
            d_cur = abs(gx - tx) + abs(gz - tz)
            d_nxt = abs(nx - tx) + abs(nz - tz)
            if d_cur > 4:
                score += (d_cur - d_nxt) * 1.15
            elif d_nxt <= 5:
                score += 0.35
            opts.append((score, nx, nz))
        if not opts:
            return gx, gz
        opts.sort(key=lambda item: item[0], reverse=True)
        return opts[0][1], opts[0][2]

    def _spawn_crumb_burst(
        self,
        x: float,
        y: float,
        z: float,
        col: np.ndarray,
        count: int = 6,
        speed: float = 2.6,
        ring_r: float = 0.35,
        confetti: bool = False,
    ) -> None:
        """Spawn outward fairy-confetti crumb sparkles (framing characters without washing out faces!)."""
        for i in range(count):
            ang = float(self.rng.uniform(0.0, math.tau))
            r0 = float(self.rng.uniform(ring_r * 0.65, ring_r * 1.35))
            spd = float(self.rng.uniform(0.7, speed))
            vy = float(self.rng.uniform(1.4, 3.2))
            scol = _COL_CONFETTI_PAL[i % len(_COL_CONFETTI_PAL)] if confetti else col
            self._sparkles.append(
                _Sparkle(
                    x=x + math.cos(ang) * r0,
                    y=y + float(self.rng.uniform(0.05, 0.35)),
                    z=z + math.sin(ang) * r0,
                    vx=math.cos(ang) * spd, vy=vy, vz=math.sin(ang) * spd,
                    age=0.0, life=float(self.rng.uniform(0.45, 0.90)),
                    size=float(self.rng.uniform(0.075, 0.135)),
                    col=scol,
                )
            )
        if len(self._sparkles) > 96:
            self._sparkles = self._sparkles[-96:]

    def _spawn_hug_hearts(self, x: float, z: float, count: int = 2) -> None:
        for _ in range(count):
            ang = float(self.rng.uniform(0.0, math.tau))
            rad = float(self.rng.uniform(0.28, 0.72))
            self._hearts.append(
                _Heart3D(
                    x=x + math.cos(ang) * rad,
                    y=float(self.rng.uniform(1.18, 1.58)),
                    z=z + math.sin(ang) * rad,
                    vx=math.cos(ang) * float(self.rng.uniform(0.18, 0.48)),
                    vy=float(self.rng.uniform(0.95, 1.55)),
                    vz=math.sin(ang) * float(self.rng.uniform(0.18, 0.48)),
                    age=0.0,
                    life=float(self.rng.uniform(1.45, 2.20)),
                    scale=float(self.rng.uniform(0.28, 0.42)),
                    yaw=float(self.rng.uniform(-0.6, 0.6)),
                    col=_COL_HEART_PAL[int(self.rng.integers(0, len(_COL_HEART_PAL)))],
                )
            )
        if len(self._hearts) > 28:
            self._hearts = self._hearts[-28:]

    def _add_pop(
        self,
        x: float,
        y: float,
        z: float,
        text: str,
        col: tuple[float, float, float],
        life: float = 1.85,
        priority: int = 1,
    ) -> None:
        """Keep at most 2 clean, non-cluttering floating charm pops at any moment!"""
        if len(self._pops) >= 2:
            # Replace lowest-priority / oldest pop only if new pop has >= priority
            self._pops.sort(key=lambda p: (p.priority, -p.age))
            if priority >= self._pops[0].priority:
                self._pops.pop(0)
            else:
                return
        self._pops.append(_CharmPop(x=x, y=y, z=z, text=text, col=col, age=0.0, life=life, priority=priority))

    def _start_hug(self, a: _PacGirl, b: _PacGirl) -> None:
        dur = 2.65
        a.state = "hug"
        b.state = "hug"
        a.state_t = dur
        b.state_t = dur
        a.hug_partner = b.name
        b.hug_partner = a.name
        a.hug_cd = 9.5
        b.hug_cd = 9.5
        a.expr = "hug"
        b.expr = "hug"
        self._global_hug_cd = 6.2
        self._hug_count += 1
        self._score += 250
        mx, mz = 0.5 * (a.x + b.x), 0.5 * (a.z + b.z)
        self._spawn_hug_hearts(mx, mz, count=4)
        self._spawn_crumb_burst(mx, 1.15, mz, _COL_HUG_POOL, count=8, speed=2.4, ring_r=0.58, confetti=True)
        self._add_pop(mx, 2.25, mz, "HUG! <3", (1.00, 0.66, 0.88), life=2.2, priority=3)

    def _advance_party_sector(self) -> None:
        assert self._maze is not None
        step_dx, step_dz = _DIRS[int(self.rng.integers(0, 4))]
        self._party_sx += step_dx
        self._party_sz += step_dz
        self._maze.ensure_around(self._party_sx, self._party_sz)
        self._sector_timer = 0.0

        active_names = {g.name for g in self._girls}
        missing = [n for n in _GUEST_POOL if n not in active_names]
        if missing:
            swap_in = missing[0]
            gemma = self._girls[0]
            candidates = [g for g in self._girls if g.guest_slot and g.state == "roam"]
            if candidates:
                candidates.sort(key=lambda g: (g.x - gemma.x) ** 2 + (g.z - gemma.z) ** 2, reverse=True)
                old = candidates[0]
                old.name = swap_in
                new_sec = self._maze.get_sector(self._party_sx, self._party_sz)
                px, pz = new_sec.plaza
                old.gx, old.gz = px, pz
                old.nx, old.nz = self._pick_next_cell(px, pz, old.prev_dir, target=(px, pz))
                old.frac = 0.0
                old.x, old.z = px * CELL, pz * CELL

    # -- simulation update -------------------------------------------------
    def update(self, dt: float, telem=None) -> None:
        dt = float(max(0.0, min(dt, 0.12))) if math.isfinite(float(dt)) else 1.0 / 30.0
        super().update(dt, telem)
        if self._maze is None:
            self._reset_world()
        assert self._maze is not None

        energy = float(getattr(telem, "energy", 0.5)) if telem else 0.5
        kick = float(getattr(telem, "kick_env", 0.0)) if telem else 0.0
        hat = float(getattr(telem, "hat_env", 0.0)) if telem else 0.0
        beat_phase = float(getattr(telem, "beat_phase", 0.0)) if telem else (self.t * 2.5) % 1.0
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        is_breakdown = bool(getattr(telem, "is_breakdown", False)) if telem else False
        if not math.isfinite(energy):
            energy = 0.5
        if not math.isfinite(kick):
            kick = 0.0
        if not math.isfinite(hat):
            hat = 0.0
        if not math.isfinite(beat_phase):
            beat_phase = 0.0

        self._sector_timer += dt
        self._global_hug_cd = max(0.0, self._global_hug_cd - dt)
        self._drop_cake_cd = max(0.0, self._drop_cake_cd - dt)
        if self._combo_t > 0.0:
            self._combo_t = max(0.0, self._combo_t - dt)
            if self._combo_t <= 0.0:
                self._combo = 0

        if self._sector_timer > 15.0:
            self._advance_party_sector()
        self._maze.tick_replenish(dt, self.rng)

        cur_sec = self._maze.get_sector(self._party_sx, self._party_sz)
        plaza_g = cur_sec.plaza

        if is_drop and not self._was_drop and self._drop_cake_cd <= 0.0:
            g0 = self._girls[0]
            tx, tz = (g0.nx, g0.nz) if not self._maze.is_wall(g0.nx, g0.nz) else plaza_g
            tr = self._maze.spawn_drop_cake(tx, tz)
            self._spawn_crumb_burst(tr.gx * CELL, 1.15, tr.gz * CELL, _COL_CONFETTI_PAL[1], count=10, speed=3.0, ring_r=0.55, confetti=True)
            self._add_pop(tr.gx * CELL, 2.35, tr.gz * CELL, "PARTY CAKE! *", (1.00, 0.90, 0.42), life=2.1, priority=3)
            self._drop_cake_cd = 10.0
        self._was_drop = is_drop

        girl_by_name = {g.name: g for g in self._girls}
        speed_mul = 0.86 + 0.42 * energy + (0.18 if is_drop else 0.0) - (0.18 if is_breakdown else 0.0)

        for g in self._girls:
            g.hug_cd = max(0.0, g.hug_cd - dt)
            g.chomp_boost = max(0.0, g.chomp_boost - dt * 2.4)
            g.blink_t -= dt
            if g.blink_t < -0.14:
                g.blink_t = float(self.rng.uniform(2.2, 5.2))

            if g.state == "hug":
                g.state_t -= dt
                g.hug_amt = min(1.0, g.hug_amt + dt * 5.0)
                g.mouth_open = max(0.0, g.mouth_open - dt * 2.4)
                g.expr = "hug"
                partner = girl_by_name.get(g.hug_partner)
                if partner is not None:
                    dx = partner.x - g.x
                    dz = partner.z - g.z
                    dist = math.hypot(dx, dz)
                    if dist > 0.05:
                        desired = 1.10
                        pull = (dist - desired) * min(1.0, dt * 4.5) * 0.5
                        g.x += (dx / dist) * pull
                        g.z += (dz / dist) * pull
                        face_p = math.atan2(dx, dz)
                        cam_ang = math.atan2(float(self._cam_pos[0]) - g.x, float(self._cam_pos[2]) - g.z)
                        diff_c = math.atan2(math.sin(cam_ang - face_p), math.cos(cam_ang - face_p))
                        g.target_yaw = face_p + max(-0.74, min(0.74, diff_c * 0.55))
                    if g.name < partner.name and int((g.state_t + dt) * 3.8) != int(g.state_t * 3.8):
                        self._spawn_hug_hearts(0.5 * (g.x + partner.x), 0.5 * (g.z + partner.z), count=2)
                if g.state_t <= 0.0:
                    g.state = "roam"
                    g.hug_partner = ""
                    cgx, cgz = int(round(g.x / CELL)), int(round(g.z / CELL))
                    if not self._maze.is_wall(cgx, cgz):
                        g.gx, g.gz = cgx, cgz
                    g.nx, g.nz = self._pick_next_cell(g.gx, g.gz, g.prev_dir, target=plaza_g)
                    g.frac = 0.0

            elif g.state == "eat":
                g.state_t -= dt
                g.hug_amt = max(0.0, g.hug_amt - dt * 5.0)
                tr = self._maze.get_treat(g.eat_treat_id)
                if tr is None or tr.eaten:
                    g.state = "roam"
                    continue
                tx_w, tz_w = tr.gx * CELL, tr.gz * CELL
                dx_t, dz_t = tx_w - g.x, tz_w - g.z
                d_t = math.hypot(dx_t, dz_t)
                if d_t < 0.15:
                    g.x -= math.sin(g.yaw) * 0.85
                    g.z -= math.cos(g.yaw) * 0.85
                    dx_t, dz_t = tx_w - g.x, tz_w - g.z
                    d_t = math.hypot(dx_t, dz_t)
                if d_t > 0.05:
                    desired_eat = 1.10 if tr.is_celebration else 0.98
                    step_e = (d_t - desired_eat) * min(1.0, dt * 6.0)
                    g.x += (dx_t / d_t) * step_e
                    g.z += (dz_t / d_t) * step_e
                    g.target_yaw = math.atan2(dx_t, dz_t)
                g.chomp_phase += dt * 18.0
                g.mouth_open = 0.10 + 0.35 * (0.5 + 0.5 * math.sin(g.chomp_phase))
                g.expr = "happy"
                tr.bite_frac = min(1.0, max(tr.bite_frac, 1.0 - g.state_t / 1.35))
                if int((g.state_t + dt) * 5.0) != int(g.state_t * 5.0):
                    self._spawn_crumb_burst(tx_w, 0.72, tz_w, _COL_CONFETTI_PAL[0], count=3, speed=2.1, ring_r=0.45)
                if g.state_t <= 0.0:
                    tr.eaten = True
                    tr.respawn_t = 10.5
                    pts = 1000 if tr.is_celebration else 500
                    self._score += pts
                    self._combo += 1
                    self._combo_t = 4.0
                    self._spawn_crumb_burst(tx_w, 0.85, tz_w, _COL_CONFETTI_PAL[1], count=9, speed=3.0, ring_r=0.52, confetti=True)
                    self._spawn_hug_hearts(tx_w, tz_w, count=2 if tr.is_celebration else 1)
                    label = "CAKE! +1000" if tr.is_celebration else f"YUM! +{pts}"
                    self._add_pop(tx_w, 2.05, tz_w, label, (1.00, 0.88, 0.38), life=1.8, priority=2 if tr.is_celebration else 1)
                    g.state = "roam"
                    g.eat_treat_id = -1
                    g.nx, g.nz = self._pick_next_cell(g.gx, g.gz, g.prev_dir, target=plaza_g)
                    g.frac = 0.0
                    if self._global_hug_cd <= 1.2:
                        for other in self._girls:
                            if other is not g and other.state == "roam" and math.hypot(other.x - g.x, other.z - g.z) < 2.9:
                                self._start_hug(g, other)
                                break

            else:
                g.hug_amt = max(0.0, g.hug_amt - dt * 5.0)
                g.frac += dt * g.speed * speed_mul / CELL
                while g.frac >= 1.0:
                    g.frac -= 1.0
                    old_gx, old_gz = g.gx, g.gz
                    g.gx, g.gz = g.nx, g.nz
                    g.prev_dir = (g.gx - old_gx, g.gz - old_gz)

                    pel = self._maze.eat_pellet(g.gx, g.gz)
                    if pel > 0:
                        g.chomp_boost = 1.0
                        self._score += 50 if pel >= 2 else 10
                        self._combo += 1
                        self._combo_t = 3.2
                        c_burst = _COL_MAC_PELLET if pel >= 2 else self._theme()["pellet_col"]
                        self._spawn_crumb_burst(g.gx * CELL, 0.50, g.gz * CELL, c_burst, count=5 if pel >= 2 else 3, speed=2.1, ring_r=0.32)

                    found_tr = self._maze.find_treat_at(g.gx, g.gz)
                    if found_tr is None:
                        for dx, dz in _DIRS:
                            cand = self._maze.find_treat_at(g.gx + dx, g.gz + dz)
                            if cand is not None and not any(o.eat_treat_id == cand.tid for o in self._girls):
                                found_tr = cand
                                break
                    if found_tr is not None and not any(o.eat_treat_id == found_tr.tid for o in self._girls):
                        g.state = "eat"
                        g.state_t = 1.35
                        g.eat_treat_id = found_tr.tid
                        g.frac = 0.0
                        break

                    if abs(g.gx - plaza_g[0]) + abs(g.gz - plaza_g[1]) > 14:
                        sec_c = self._maze.get_sector(self._party_sx, self._party_sz)
                        g.gx, g.gz = self._party_sx * SECTOR + 1, self._party_sz * SECTOR + 1
                        if sec_c.walls[1, 1]:
                            g.gx, g.gz = plaza_g
                    g.nx, g.nz = self._pick_next_cell(g.gx, g.gz, g.prev_dir, target=plaza_g)

                g.x = (g.gx + (g.nx - g.gx) * g.frac) * CELL
                g.z = (g.gz + (g.nz - g.gz) * g.frac) * CELL
                dx_m = g.nx - g.gx
                dz_m = g.nz - g.gz
                if dx_m != 0 or dz_m != 0:
                    g.target_yaw = math.atan2(dx_m, dz_m)

                # Expressive beat-synced Pac-Man chomp cycle!
                g.chomp_phase += dt * (10.0 + 4.8 * energy + 3.2 * hat)
                beat_chomp = 0.5 + 0.5 * math.sin(beat_phase * math.tau + g.sway_seed)
                wave = 0.5 + 0.5 * math.sin(g.chomp_phase)
                g.mouth_open = min(0.45, 0.08 + 0.28 * (0.65 * wave + 0.35 * beat_chomp) + 0.14 * g.chomp_boost)

                near_treat = self._maze.find_treat_at(g.nx, g.nz) is not None
                if g.blink_t < 0.0:
                    g.expr = "blink"
                elif near_treat:
                    g.expr = "sparkle"
                elif g.chomp_boost > 0.45:
                    g.expr = "happy"
                else:
                    g.expr = "smug" if g.name == "gemma" else "idle"

                if g.name == "inky" and int((self.t + dt) * 5.0) != int(self.t * 5.0):
                    self._ink_trails.append((g.x - math.sin(g.yaw) * 0.38, g.z - math.cos(g.yaw) * 0.38, 0.0))
                    if len(self._ink_trails) > 18:
                        self._ink_trails = self._ink_trails[-18:]

            dyaw = math.atan2(math.sin(g.target_yaw - g.yaw), math.cos(g.target_yaw - g.yaw))
            g.yaw += dyaw * min(1.0, dt * 11.0)

        if self._global_hug_cd <= 0.0 and not any(g.state == "hug" for g in self._girls):
            best_pair = None
            best_d = 1.85 if not is_breakdown else 2.65
            for i in range(len(self._girls)):
                ga = self._girls[i]
                if ga.state != "roam" or ga.hug_cd > 0.0:
                    continue
                for j in range(i + 1, len(self._girls)):
                    gb = self._girls[j]
                    if gb.state != "roam" or gb.hug_cd > 0.0:
                        continue
                    d = math.hypot(ga.x - gb.x, ga.z - gb.z)
                    if d < best_d:
                        best_d = d
                        best_pair = (ga, gb)
            if best_pair is not None:
                self._start_hug(best_pair[0], best_pair[1])
        self._was_breakdown = is_breakdown

        alive_h: list[_Heart3D] = []
        for h in self._hearts:
            h.age += dt
            if h.age < h.life:
                h.x += (h.vx + 0.25 * math.sin(h.age * 4.5 + h.yaw)) * dt
                h.y += h.vy * dt
                h.z += h.vz * dt
                h.yaw += 1.4 * dt
                alive_h.append(h)
        self._hearts = alive_h

        alive_s: list[_Sparkle] = []
        for sp in self._sparkles:
            sp.age += dt
            if sp.age < sp.life:
                sp.x += sp.vx * dt
                sp.y += sp.vy * dt
                sp.z += sp.vz * dt
                sp.vy -= 5.8 * dt
                if sp.y < 0.08:
                    sp.y = 0.08
                    sp.vy = abs(sp.vy) * 0.35
                alive_s.append(sp)
        self._sparkles = alive_s

        alive_p: list[_CharmPop] = []
        for p in self._pops:
            p.age += dt
            if p.age < p.life:
                alive_p.append(p)
        self._pops = alive_p

        self._ink_trails = [(ix, iz, age + dt) for (ix, iz, age) in self._ink_trails if age + dt < 3.6]

        if self._theme()["has_petals"]:
            ref_x, ref_z = float(self._cam_tgt[0]), float(self._cam_tgt[2])
            new_p = []
            for px, py, pz, ph in self._petals:
                px += (0.45 + 0.25 * math.sin(self.t * 1.3 + ph)) * dt
                py -= 0.42 * dt
                pz += (0.28 + 0.20 * math.cos(self.t * 1.1 + ph)) * dt
                if py < 0.15 or abs(px - ref_x) > 14.0 or abs(pz - ref_z) > 14.0:
                    px = ref_x + float(self.rng.uniform(-11.0, 11.0))
                    py = float(self.rng.uniform(4.2, 6.8))
                    pz = ref_z + float(self.rng.uniform(-11.0, 11.0))
                new_p.append((px, py, pz, ph))
            self._petals = new_p

        self._update_camera_director(dt, is_drop, is_breakdown, kick)

    @staticmethod
    def _wrap_ang(ang: float) -> float:
        return math.atan2(math.sin(ang), math.cos(ang))

    @classmethod
    def _nearest_clamped_az(cls, cur_az: float, candidates: tuple[float, ...], max_off: float = 0.65) -> float:
        best_d = None
        for cand in candidates:
            d = cls._wrap_ang(cand - cur_az)
            if best_d is None or abs(d) < abs(best_d):
                best_d = d
        d_clamped = max(-max_off, min(max_off, 0.0 if best_d is None else best_d))
        return cur_az + d_clamped

    def _update_camera_director(self, dt: float, is_drop: bool, is_breakdown: bool, kick: float) -> None:
        assert self._maze is not None
        self._cam_mode_t += dt

        gemma = self._girls[0]
        neon = self._girls[1]
        girl_by_name = {g.name: g for g in self._girls}

        plaza_gx, plaza_gz = self._maze.get_sector(self._party_sx, self._party_sz).plaza
        plaza_raw = np.array([plaza_gx * CELL, plaza_gz * CELL], F32)
        self._plaza_smooth = self._plaza_smooth + (plaza_raw - self._plaza_smooth) * F32(1.0 - math.exp(-dt * 0.45))

        party_cx = sum(g.x for g in self._girls) / max(1, len(self._girls))
        party_cz = sum(g.z for g in self._girls) / max(1, len(self._girls))
        anchor_raw = np.array(
            [
                0.44 * gemma.x + 0.16 * neon.x + 0.16 * party_cx + 0.24 * float(self._plaza_smooth[0]),
                0.44 * gemma.z + 0.16 * neon.z + 0.16 * party_cz + 0.24 * float(self._plaza_smooth[1]),
            ],
            F32,
        )
        self._anchor_smooth = self._anchor_smooth + (anchor_raw - self._anchor_smooth) * F32(1.0 - math.exp(-dt * 1.10))

        if self._cam_mode == "hug_closeup":
            ga = girl_by_name.get(self._cam_lock_girl)
            gb = girl_by_name.get(self._cam_lock_partner)
            if ga is not None and gb is not None and ga.state == "hug" and gb.state == "hug":
                mx, mz = 0.5 * (ga.x + gb.x), 0.5 * (ga.z + gb.z)
                self._cam_linger_pos = np.array([mx, 0.90, mz], F32)
                self._cam_linger_t = 0.55
            else:
                self._cam_linger_t -= dt
                if self._cam_linger_t <= 0.0:
                    self._cam_mode = "diorama_chase"
                    self._cam_mode_t = 0.0
                    self._cam_az_target = self._cam_az
                    self._cam_closeup_cd = 8.0
                    self._cam_lock_girl = ""
                    self._cam_lock_partner = ""
                    self._cam_lock_treat_id = -1

        elif self._cam_mode == "cake_closeup":
            eg = girl_by_name.get(self._cam_lock_girl)
            tr = self._maze.get_treat(self._cam_lock_treat_id)
            if eg is not None and eg.state == "eat" and eg.eat_treat_id == self._cam_lock_treat_id and tr is not None:
                tx = 0.5 * (eg.x + tr.gx * CELL)
                tz = 0.5 * (eg.z + tr.gz * CELL)
                self._cam_linger_pos = np.array([tx, 0.74, tz], F32)
                self._cam_linger_t = 0.55
            else:
                self._cam_linger_t -= dt
                if self._cam_linger_t <= 0.0:
                    self._cam_mode = "diorama_chase"
                    self._cam_mode_t = 0.0
                    self._cam_az_target = self._cam_az
                    self._cam_closeup_cd = 8.0
                    self._cam_lock_girl = ""
                    self._cam_lock_partner = ""
                    self._cam_lock_treat_id = -1

        elif self._cam_mode == "drop_sweep":
            self._cam_closeup_cd = max(0.0, self._cam_closeup_cd - dt)
            self._cam_drop_hold_t -= dt
            if self._cam_drop_hold_t <= 0.0 and (not is_drop or self._cam_mode_t >= 7.5):
                self._cam_mode = "diorama_chase"
                self._cam_mode_t = 0.0
                self._cam_az_target = self._cam_az

        else:
            self._cam_closeup_cd = max(0.0, self._cam_closeup_cd - dt)
            if self._cam_closeup_cd <= 0.0:
                best_hug = None
                best_hd = 7.5
                for i in range(len(self._girls)):
                    ga = self._girls[i]
                    if ga.state != "hug" or ga.state_t < 1.1:
                        continue
                    gb = girl_by_name.get(ga.hug_partner)
                    if gb is None or gb.state != "hug" or gb.name <= ga.name:
                        continue
                    mx, mz = 0.5 * (ga.x + gb.x), 0.5 * (ga.z + gb.z)
                    d = math.hypot(mx - float(self._cam_tgt[0]), mz - float(self._cam_tgt[2]))
                    if d <= best_hd:
                        best_hd = d
                        best_hug = (ga, gb, mx, mz)

                if best_hug is not None:
                    ga, gb, mx, mz = best_hug
                    perp_az = math.atan2(-(gb.z - ga.z), gb.x - ga.x)
                    self._cam_lock_girl = ga.name
                    self._cam_lock_partner = gb.name
                    self._cam_lock_treat_id = -1
                    self._cam_closeup_az = self._nearest_clamped_az(self._cam_az, (perp_az, perp_az + math.pi), 0.65)
                    self._cam_linger_pos = np.array([mx, 0.90, mz], F32)
                    self._cam_linger_t = 0.55
                    self._cam_mode = "hug_closeup"
                    self._cam_mode_t = 0.0
                else:
                    best_eat = None
                    best_score = -1e9
                    for eg in self._girls:
                        if eg.state != "eat" or eg.state_t < 0.90:
                            continue
                        tr = self._maze.get_treat(eg.eat_treat_id)
                        if tr is None or tr.eaten:
                            continue
                        tx = 0.5 * (eg.x + tr.gx * CELL)
                        tz = 0.5 * (eg.z + tr.gz * CELL)
                        d = math.hypot(tx - float(self._cam_tgt[0]), tz - float(self._cam_tgt[2]))
                        if d > 6.5:
                            continue
                        pri = (6.0 if tr.kind == "giant_cake" else 0.0) + (3.0 if eg.name == "gemma" else (2.0 if eg.name == "neon" else 0.0)) - d
                        if pri > best_score:
                            best_score = pri
                            best_eat = (eg, tr, tx, tz)

                    if best_eat is not None:
                        eg, tr, tx, tz = best_eat
                        self._cam_lock_girl = eg.name
                        self._cam_lock_partner = ""
                        self._cam_lock_treat_id = tr.tid
                        # Frame at a juicy 3/4 side-front angle so BOTH the Pac-Man chomp wedge & cake shine!
                        self._cam_closeup_az = self._nearest_clamped_az(
                            self._cam_az, (eg.yaw + 0.95, eg.yaw - 0.95), 0.70
                        )
                        self._cam_linger_pos = np.array([tx, 0.74, tz], F32)
                        self._cam_linger_t = 0.55
                        self._cam_mode = "cake_closeup"
                        self._cam_mode_t = 0.0
                    elif is_drop and self._cam_mode_t >= 9.0:
                        self._cam_mode = "drop_sweep"
                        self._cam_mode_t = 0.0
                        self._cam_drop_hold_t = 5.8
                        self._cam_az_target = self._cam_az

        if self._cam_mode == "hug_closeup":
            linger_pull = max(0.0, 1.0 - self._cam_linger_t / 0.55)
            want_tgt = self._cam_linger_pos
            want_az = self._cam_closeup_az
            want_dist = 4.95 + 1.15 * linger_pull
            want_h = 2.45 + 0.45 * linger_pull
            want_fov = 46.5 + 1.5 * linger_pull
        elif self._cam_mode == "cake_closeup":
            linger_pull = max(0.0, 1.0 - self._cam_linger_t / 0.55)
            want_tgt = self._cam_linger_pos
            want_az = self._cam_closeup_az
            want_dist = 5.05 + 1.15 * linger_pull
            want_h = 2.52 + 0.45 * linger_pull
            want_fov = 46.5 + 1.5 * linger_pull
        elif self._cam_mode == "drop_sweep":
            self._cam_az_target += dt * 0.16
            want_az = self._cam_az_target
            want_tgt = np.array([float(self._anchor_smooth[0]), 0.96, float(self._anchor_smooth[1])], F32)
            want_dist = 9.0
            want_h = 4.45
            want_fov = 52.0
        else:
            # Serene 3/4 diorama view with a clean ~18% sky vista & front-3/4 character bias!
            self._cam_az_target += dt * 0.075
            face_pull = self._wrap_ang((gemma.yaw + 0.55) - self._cam_az_target)
            self._cam_az_target += max(-0.18 * dt, min(0.18 * dt, face_pull * 0.25 * dt))
            want_az = self._cam_az_target
            want_tgt = np.array([float(self._anchor_smooth[0]), 1.08, float(self._anchor_smooth[1])], F32)
            want_dist = 7.65
            want_h = 3.50
            want_fov = 50.5

        if dt > 0.0:
            a_az = 1.0 - math.exp(-dt * 1.2)
            step_az = self._wrap_ang(want_az - self._cam_az) * a_az
            max_az = 0.50 * dt
            self._cam_az += max(-max_az, min(max_az, step_az))

            a_tgt = 1.0 - math.exp(-dt * 1.8)
            delta_t = (want_tgt - self._cam_tgt) * F32(a_tgt)
            t_len = float(np.linalg.norm(delta_t))
            max_t = 4.0 * dt
            if t_len > max_t and t_len > 1e-6:
                delta_t *= F32(max_t / t_len)
            self._cam_tgt = self._cam_tgt + delta_t

            # Gentle wall clearance lift (preserves the lush upper sky vista!)
            s_az, c_az = math.sin(self._cam_az), math.cos(self._cam_az)
            probe_x = float(self._cam_tgt[0]) + s_az * (want_dist * 0.40)
            probe_z = float(self._cam_tgt[2]) + c_az * (want_dist * 0.40)
            wall_hit = self._maze.is_wall(int(round(probe_x / CELL)), int(round(probe_z / CELL)))
            want_lift = max(0.0, 3.88 - want_h) if wall_hit else 0.0
            self._wall_lift += (want_lift - self._wall_lift) * (1.0 - math.exp(-dt * 2.2))

            want_pos = np.array(
                [
                    float(self._cam_tgt[0]) + s_az * want_dist,
                    want_h + self._wall_lift,
                    float(self._cam_tgt[2]) + c_az * want_dist,
                ],
                F32,
            )
            a_pos = 1.0 - math.exp(-dt * 1.7)
            delta_p = (want_pos - self._cam_pos) * F32(a_pos)
            p_len = float(np.linalg.norm(delta_p))
            max_p = 5.8 * dt
            if p_len > max_p and p_len > 1e-6:
                delta_p *= F32(max_p / p_len)
            self._cam_pos = self._cam_pos + delta_p

            a_fov = 1.0 - math.exp(-dt * 1.6)
            self._cam_fov = self._cam_fov + (want_fov - self._cam_fov) * a_fov

    # -- horizon-sliced backdrop sky + glossy checkered reflective bakery floor --
    def _render_sky_and_floor(self, fb: FrameBuffer3D, cam: Camera3D, theme: dict, beat_glow: float) -> None:
        assert self._maze is not None
        H, W = fb.H, fb.W
        rx, ry, rz = cam.ray_dirs()
        ux, uy, uz = cam.unnorm_rays()

        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        # 1) Horizon-sliced atmospheric sky (seamless horizon-to-fog blend + variant vistas!)
        hor_rows = (uy >= F32(0.0)).any(axis=1)
        y_hor = (int(np.flatnonzero(hor_rows)[-1]) + 1) if hor_rows.any() else min(H, max(4, H // 5))
        sky_rows = (uy >= F32(-0.055)).any(axis=1)
        y_sky_end = (int(np.flatnonzero(sky_rows)[-1]) + 1) if sky_rows.any() else min(H, y_hor + 2)
        rx_s, ry_s, rz_s = rx[:y_sky_end], ry[:y_sky_end], rz[:y_sky_end]

        sky_t = np.clip(ry_s * F32(5.2), F32(0.0), F32(1.0))
        lo_t = np.clip(sky_t * F32(2.0), F32(0.0), F32(1.0))[..., None]
        hi_t = np.clip((sky_t - F32(0.36)) * F32(1.6), F32(0.0), F32(1.0))[..., None]
        sky = theme["sky_hor"] * (F32(1.0) - lo_t) + theme["sky_mid"] * lo_t
        sky = sky * (F32(1.0) - hi_t) + theme["sky_top"] * hi_t
        # Smooth mist kiss right at ry=0 so the distant maze floor dissolves seamlessly into sky!
        hor_mist = np.exp(-np.maximum(ry_s, F32(0.0)) * F32(34.0))[..., None]
        sky = sky * (F32(1.0) - hor_mist * F32(0.62)) + theme["fog"] * (hor_mist * F32(0.62))

        # Variant-specific rich atmospheric horizons!
        if theme["has_clouds"]:
            # Dreamy pastel cotton-candy sunset cloud bands (integer az frequencies -> 360-deg seamless!)
            az_s = np.arctan2(rx_s, rz_s)
            cw = (
                np.sin(az_s * F32(4.0) + F32(self.t * 0.14)) * F32(0.55)
                + np.cos(az_s * F32(9.0) - F32(self.t * 0.22)) * F32(0.45)
            )
            band = np.exp(-np.square((ry_s - F32(0.068) - cw * F32(0.022)) * F32(28.0))) * np.clip(cw + F32(0.70), F32(0.0), F32(1.0))
            sky += _COL_CLOUD_PASTEL * (band * F32(0.36))[..., None]

        if theme["has_arcade_sky"]:
            # Distant sleek retro neon arcade skyline + cyan/magenta roof trim (extends seamlessly into floor!)
            az_s = np.arctan2(rx_s, rz_s)
            sbin = (((az_s + F32(math.pi)) * F32(256.0 / math.tau)).astype(I32)) & 255
            sh = _SKYLINE_H[sbin]
            in_bldg = ry_s < sh
            if in_bldg.any():
                # Fade tower base gently into horizon fog near ry=0 so floor meets city seamlessly
                b_fade = np.clip((ry_s + F32(0.012)) * F32(30.0), F32(0.0), F32(1.0))[..., None]
                bcol = theme["fog"] * (F32(1.0) - b_fade) + _COL_ARCADE_TOWER * b_fade
                sky = np.where(in_bldg[..., None], bcol, sky)
                trim = in_bldg & (ry_s > sh - F32(0.009)) & (sh > F32(0.010))
                if trim.any():
                    is_c = _SKYLINE_TRIM[sbin]
                    tcol = np.where(is_c[..., None], _COL_ARCADE_CYAN, _COL_ARCADE_PINK) * F32(0.58 + 0.30 * beat_glow)
                    sky = np.where(trim[..., None], tcol, sky)

        if theme["has_moon"]:
            # Full luminous cratered moon framed cleanly inside the visible upper sky (100% unclipped!)
            R_m = max(3.2, min(float(y_hor) * 0.36, float(H) * 0.068))
            m_sy = max(R_m + 1.8, float(y_hor) * 0.48)
            m_sx = float(W) * 0.68
            yy_s = np.arange(y_sky_end, dtype=F32)[:, None] + F32(0.5)
            xx_s = np.arange(W, dtype=F32)[None, :] + F32(0.5)
            d2_m = (xx_s - F32(m_sx)) ** 2 + (yy_s - F32(m_sy)) ** 2
            halo = np.exp(-d2_m * F32(1.0 / max(R_m * R_m * 10.0, 4.0))) * F32(0.56)
            sky += _COL_MOON_HALO * halo[..., None]
            disc_m = d2_m <= F32(R_m * R_m * 1.15)
            if disc_m.any():
                my_i, mx_i = np.nonzero(disc_m)
                du = (mx_i.astype(F32) + F32(0.5) - F32(m_sx)) / F32(R_m)
                dv = (F32(m_sy) - (my_i.astype(F32) + F32(0.5))) / F32(R_m)
                r2_v = du * du + dv * dv
                cov = np.clip((F32(1.0) - np.sqrt(r2_v)) * F32(R_m) + F32(0.5), F32(0.0), F32(1.0))
                maria = np.clip(
                    np.exp(-((du + F32(0.28)) ** 2 + (dv - F32(0.18)) ** 2) * F32(4.2))
                    + np.exp(-((du - F32(0.26)) ** 2 + (dv + F32(0.12)) ** 2) * F32(5.5)) * F32(0.85),
                    F32(0.0), F32(0.45),
                )
                mc = _COL_MOON_DISC * (F32(1.0) - maria[:, None]) + _COL_MOON_MARIA * maria[:, None]
                sky[my_i, mx_i] = sky[my_i, mx_i] * (F32(1.0) - cov[:, None]) + mc * cov[:, None]

            # Misty moonlit garden pine-ridge silhouette along the horizon (extends seamlessly into floor!)
            az_s = np.arctan2(rx_s, rz_s)
            rbin = (((az_s + F32(math.pi)) * F32(128.0 / math.tau)).astype(I32)) & 127
            rh = _RIDGE_H[rbin]
            in_r = ry_s < rh
            if in_r.any():
                r_fade = np.clip((ry_s + F32(0.012)) * F32(28.0), F32(0.0), F32(1.0))[..., None]
                rcol = theme["fog"] * (F32(1.0) - r_fade) + _COL_GARDEN_RIDGE * r_fade
                sky = np.where(in_r[..., None], rcol, sky)

        fb.rgb[:y_sky_end] = sky
        if y_sky_end < H:
            fb.rgb[y_sky_end:] = theme["fog"]

        # Twinkling stars / bakery fairy bokeh in upper sky
        if theme["has_stars"]:
            sx, sy, _, ok = cam.project(cam.pos[None, :] + _STAR_DIRS * F32(40.0))
            ok = ok & (sy < F32(y_sky_end)) & (sy >= F32(0.0)) & (sx >= F32(0.0)) & (sx < F32(W))
            if ok.any():
                si = np.flatnonzero(ok)
                tw = (F32(0.55) + F32(0.45) * np.sin(F32(self.t * 2.4) + _STAR_PH[si])) * F32(theme["star_gain"])
                fb.get_stamper().soft_splat(
                    fb, sx[si], sy[si], np.full(len(si), F32(500.0), F32),
                    np.full(len(si), F32(0.85), F32),
                    _STAR_COLS[si] * tw[:, None],
                    additive=True, mat_id=MAT_STAR, depth_test=False,
                )

        # 2) Analytic glossy checkered bakery floor (y = 0) with CACHED AO & tight-culled shadows!
        hit_f = uy < F32(-1e-4)
        if not hit_f.any():
            return

        fy, fx = np.nonzero(hit_f)
        t_f = -cam.pos[1] / uy[fy, fx]
        valid = (t_f > F32(cam.near)) & (t_f < F32(95.0))
        if not valid.any():
            return
        vi = np.flatnonzero(valid)
        fy, fx, t_f = fy[vi], fx[vi], t_f[vi]

        wx = cam.pos[0] + t_f * ux[fy, fx]
        wz = cam.pos[2] + t_f * uz[fy, fx]

        # 2x2 glossy bakery tiles per maze cell with crisp distance-faded grout seams
        inv_tile = F32(1.0 / (CELL * 0.5))
        tx_f = wx * inv_tile
        tz_f = wz * inv_tile
        ti_x = np.floor(tx_f).astype(I32)
        ti_z = np.floor(tz_f).astype(I32)
        checker = ((ti_x + ti_z) & 1) == 0

        frac_x = tx_f - ti_x.astype(F32)
        frac_z = tz_f - ti_z.astype(F32)
        edge_d = np.minimum(np.minimum(frac_x, F32(1.0) - frac_x), np.minimum(frac_z, F32(1.0) - frac_z))
        grout_w = np.clip((F32(0.055) - edge_d) * F32(28.0), F32(0.0), F32(1.0)) * np.exp(-t_f * F32(0.055))

        fcol = np.where(checker[:, None], theme["floor_a"], theme["floor_b"]).astype(F32)
        gw45 = (grout_w * F32(0.45))[:, None]
        fcol = fcol * (F32(1.0) - gw45) + theme["grout"] * gw45

        # Fast glossy Fresnel floor reflection shimmer (f^2.5 via f*f*sqrt(f) -> no pow()!)
        fr1 = np.clip(F32(1.0) + ry[fy, fx], F32(0.0), F32(1.0))
        fres = (fr1 * fr1 * np.sqrt(fr1))[:, None]
        fcol += theme["floor_spec"] * (fres * F32(0.19))

        # CACHED local wall-occupancy AO & colored neon/pastel wall bounce on the floor!
        cx_c = int(round(float(self._cam_tgt[0]) / CELL))
        cz_c = int(round(float(self._cam_tgt[2]) / CELL))
        R_occ = 9
        N_occ = 2 * R_occ + 1
        occ_key = (cx_c, cz_c, self.variant)
        if self._occ_key != occ_key or self._occ_cache is None:
            self._occ_cache = _build_occ_grid(self._maze, cx_c, cz_c, R_occ)
            self._occ_key = occ_key
        occ_s = self._occ_cache

        inv_cell = F32(1.0 / CELL)
        u_g = wx * inv_cell - F32(cx_c - R_occ)
        v_g = wz * inv_cell - F32(cz_c - R_occ)
        in_occ = (u_g >= F32(0.0)) & (u_g < F32(N_occ - 1)) & (v_g >= F32(0.0)) & (v_g < F32(N_occ - 1))
        if in_occ.any():
            oi = np.flatnonzero(in_occ)
            u0 = np.floor(u_g[oi]).astype(I32)
            v0 = np.floor(v_g[oi]).astype(I32)
            fu = u_g[oi] - u0.astype(F32)
            fv = v_g[oi] - v0.astype(F32)
            om_fu = F32(1.0) - fu
            om_fv = F32(1.0) - fv
            val = (
                occ_s[u0, v0] * om_fu * om_fv
                + occ_s[u0 + 1, v0] * fu * om_fv
                + occ_s[u0, v0 + 1] * om_fu * fv
                + occ_s[u0 + 1, v0 + 1] * fu * fv
            )
            ao = np.clip(val * F32(0.85), F32(0.0), F32(0.46))
            bounce = np.clip(val * (F32(1.0) - val * F32(0.6)) * F32(1.45), F32(0.0), F32(0.68)) * F32(0.30 + 0.16 * beat_glow)
            fcol[oi] = fcol[oi] * (F32(1.0) - ao[:, None]) + theme["wall_bounce"] * bounce[:, None]

        # Tight-culled soft drop shadows & warm love-glow pools under Pac-girls! (culls ~96% of pixels!)
        for g in self._girls:
            gx_f, gz_f = F32(g.x), F32(g.z)
            rcut = F32(2.6) if g.state == "hug" else F32(1.35)
            m = (np.abs(wx - gx_f) < rcut) & (np.abs(wz - gz_f) < rcut)
            if m.any():
                mi = np.flatnonzero(m)
                d2 = (wx[mi] - gx_f) ** 2 + (wz[mi] - gz_f) ** 2
                sh = np.exp(-d2 * F32(2.6)) * F32(0.46)
                fcol[mi] *= (F32(1.0) - sh[:, None])
                if g.state == "hug":
                    aura = np.exp(-d2 * F32(0.62)) * F32(0.36)
                    fcol[mi] += _COL_HUG_POOL * aura[:, None]

        # Tight-culled soft shadows & warm candlelight glow pools under Hero Cakes & Treats!
        cam_tx, cam_tz = float(self._cam_tgt[0]), float(self._cam_tgt[2])
        for sec in self._maze.sectors.values():
            for tr in sec.treats:
                if tr.eaten:
                    continue
                tx_w, tz_w = tr.gx * CELL, tr.gz * CELL
                if abs(tx_w - cam_tx) > 15.0 or abs(tz_w - cam_tz) > 15.0:
                    continue
                is_cake = tr.kind in ("shortcake", "giant_cake")
                rcut = F32(3.2 if tr.is_celebration else (2.4 if is_cake else 1.45))
                tx_f32, tz_f32 = F32(tx_w), F32(tz_w)
                m = (np.abs(wx - tx_f32) < rcut) & (np.abs(wz - tz_f32) < rcut)
                if m.any():
                    mi = np.flatnonzero(m)
                    d2 = (wx[mi] - tx_f32) ** 2 + (wz[mi] - tz_f32) ** 2
                    sh = np.exp(-d2 * F32(1.8)) * F32(0.34)
                    fcol[mi] *= (F32(1.0) - sh[:, None])
                    if is_cake:
                        glow_r = F32(0.34) if tr.is_celebration else F32(0.62)
                        fcol[mi] += _COL_CAKE_GLOW * (np.exp(-d2 * glow_r) * F32(0.26))[:, None]

        # Tight-culled glossy ink trail dots behind Pac-Inky!
        for ix, iz, age in self._ink_trails:
            fade = max(0.0, 1.0 - age / 3.6)
            ix_f, iz_f = F32(ix), F32(iz)
            m = (np.abs(wx - ix_f) < F32(0.55)) & (np.abs(wz - iz_f) < F32(0.55))
            if m.any():
                mi = np.flatnonzero(m)
                d2 = (wx[mi] - ix_f) ** 2 + (wz[mi] - iz_f) ** 2
                ink_m = (np.exp(-d2 * F32(16.0)) * F32(0.75 * fade))[:, None]
                fcol[mi] = fcol[mi] * (F32(1.0) - ink_m) + _COL_INK_DOT * ink_m

        # Fast atmospheric distance fog (x^1.5 = x*sqrt(x) -> zero pow()!)
        inv_fd = F32(1.0 / max(float(theme["fog_dist"]), 1.0))
        fd_u = t_f * inv_fd
        fog_t = F32(1.0) - np.exp(-(fd_u * np.sqrt(fd_u)))
        fcol += (theme["fog"] - fcol) * fog_t[:, None]

        fb.rgb[fy, fx] = fcol
        fb.zbuf[fy, fx] = t_f
        fb.matbuf[fy, fx] = U8(MAT_ROAD)

    # -- main 3D scene pass ------------------------------------------------
    def _render_frame_3d(self, W: int, H: int, telem=None) -> FrameBuffer3D:
        if self._maze is None:
            self._reset_world()
        assert self._maze is not None

        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.ensure(H, W)
        fb = self._fb

        if self._cam is None:
            self._cam = Camera3D(pos=self._cam_pos, target=self._cam_tgt, fov_deg=self._cam_fov, W=W, H=H, near=0.22)
        else:
            self._cam.update(pos=self._cam_pos, target=self._cam_tgt, fov_deg=self._cam_fov, W=W, H=H)
        cam = self._cam

        theme = self._theme()
        kick = float(getattr(telem, "kick_env", 0.0)) if telem else 0.0
        energy = float(getattr(telem, "energy", 0.5)) if telem else 0.5
        beat_phase = float(getattr(telem, "beat_phase", 0.0)) if telem else (self.t * 2.5) % 1.0
        if not math.isfinite(kick):
            kick = 0.0
        if not math.isfinite(energy):
            energy = 0.5
        if not math.isfinite(beat_phase):
            beat_phase = 0.0
        beat_glow = 0.5 + 0.5 * math.cos(beat_phase * math.tau)

        # 1) Sky + glossy reflective checkered floor + cached AO + culled drop shadows
        self._render_sky_and_floor(fb, cam, theme, beat_glow)

        # Dynamic warm point lights (at most 3 active lights)
        point_lights: list[tuple[np.ndarray, np.ndarray, float]] = []
        for g in self._girls:
            if g.state == "hug":
                point_lights.append((v3(g.x, 1.35, g.z), _COL_HUG_LIGHT * F32(0.88), 5.5))
                break
        if len(self._girls) > 1:
            n_g = self._girls[1]
            point_lights.append((v3(n_g.x, 0.9, n_g.z), _COL_NEON_LIGHT * F32(0.48), 4.2))
        cam_tx, cam_tz = float(self._cam_tgt[0]), float(self._cam_tgt[2])
        for sec in self._maze.sectors.values():
            for tr in sec.treats:
                if not tr.eaten and tr.kind in ("shortcake", "giant_cake") and len(point_lights) < 3:
                    tx_w, tz_w = tr.gx * CELL, tr.gz * CELL
                    if abs(tx_w - cam_tx) < 11.0 and abs(tz_w - cam_tz) < 11.0:
                        point_lights.append((v3(tx_w, 1.25, tz_w), _COL_CAKE_LIGHT * F32(0.68), 4.8))

        # 2) Cached beveled 3D glowing confectionery maze walls + baked corner finial posts!
        cx_c = int(round(cam_tx / CELL))
        cz_c = int(round(cam_tz / CELL))
        m_key = (cx_c, cz_c, self.variant)
        if self._mesh_key != m_key or self._mesh_cache is None:
            self._mesh_cache = _build_maze_mesh(self._maze, cx_c, cz_c, radius=7, theme=theme)
            self._mesh_key = m_key

        fin_orb_pts = None
        if self._mesh_cache is not None:
            mv, mt, mc, base_em, mm, fin_orb_pts = self._mesh_cache
            em_scaled = base_em * F32(0.84 + 0.38 * beat_glow)
            rasterize_triangles(
                fb, cam, mv, mt, mc, mat_ids=mm, emissive=em_scaled,
                light_dir=theme["light_dir"], light_col=theme["light_col"],
                amb_sky=theme["amb_sky"], amb_gnd=theme["amb_gnd"],
                point_lights=point_lights, fog_col=theme["fog"], fog_dist=theme["fog_dist"],
                cull_back=True, spec_strength=0.22, spec_power=22.0,
            )

        # 3) Collect ALL glowing discs (pellets + finial orbs) & additive halos/flames/sparkles!
        stamper = fb.get_stamper()
        pel_pos = []
        pel_cols = []
        pel_rads = []
        mac_items = []
        pel_c = theme["pellet_col"]
        mac_names = ("macaron_pink", "macaron_mint", "macaron_lemon", "macaron_sky")
        for sec in self._maze.sectors.values():
            for (pgx, pgz), ptype in sec.pellets.items():
                if abs(pgx - cx_c) > 7 or abs(pgz - cz_c) > 7:
                    continue
                wx, wz = pgx * CELL, pgz * CELL
                if ptype >= 2 and abs(pgx - cx_c) <= 4 and abs(pgz - cz_c) <= 4:
                    mac_items.append((wx, wz, mac_names[(ptype - 2) % 4]))
                else:
                    py = 0.24 + 0.04 * math.sin(self.t * 4.0 + pgx * 0.7 + pgz * 0.9)
                    pel_pos.append((wx, py, wz))
                    pel_cols.append(pel_c if ptype == 1 else _COL_MAC_PELLET)
                    pel_rads.append(0.18 if ptype == 1 else 0.26)

        # Add glowing finial candy orbs / warm gold paper lanterns into the SAME fast DiscStamper batch!
        fin_glow = theme["finial_glow"] * F32(1.05 + 0.22 * beat_glow)
        if fin_orb_pts is not None and len(fin_orb_pts):
            cpx, cpz = float(cam.pos[0]), float(cam.pos[2])
            for fi in range(len(fin_orb_pts)):
                fx_w, fy_w, fz_w = float(fin_orb_pts[fi, 0]), float(fin_orb_pts[fi, 1]), float(fin_orb_pts[fi, 2])
                if (fx_w - cpx) ** 2 + (fz_w - cpz) ** 2 < 11.5:
                    continue
                pel_pos.append((fx_w, fy_w, fz_w))
                pel_cols.append(fin_glow)
                pel_rads.append(0.175)

        halo_sx_l, halo_sy_l, halo_sd_l, halo_r_l, halo_c_l = [], [], [], [], []
        if pel_pos:
            pp = np.asarray(pel_pos, F32)
            pc = np.asarray(pel_cols, F32)
            pr = np.asarray(pel_rads, F32)
            sx, sy, sd, ok = cam.project(pp)
            if ok.any():
                oi = np.flatnonzero(ok)
                rpx = cam.pixel_radius(pr[oi], sd[oi])
                stamper.stamp_discs(fb, sx[oi], sy[oi], sd[oi], rpx, pc[oi], mat_id=MAT_GLOW, dome=0.36)
                halo_sx_l.append(sx[oi])
                halo_sy_l.append(sy[oi])
                halo_sd_l.append(sd[oi] - F32(0.05))
                halo_r_l.append(np.clip(rpx * F32(1.45), F32(0.8), F32(4.2)))
                halo_c_l.append(pc[oi] * F32(0.30 + 0.14 * beat_glow))

        # 4) ONE Unified MeshBatch for ALL Macarons, Hero Cakes/Treats, 3D Hearts & Pac-Girls' Hair/Accessories!
        batch = self._batch
        batch.clear()
        flame_pts: list[tuple[float, float, float]] = []
        flame_rads: list[float] = []

        for wx, wz, mkind in mac_items[:10]:
            collect_treat_mesh(batch, mkind, (wx, 0.0, wz), scale=0.90, t=self.t)

        for sec in self._maze.sectors.values():
            for tr in sec.treats:
                if tr.eaten or abs(tr.gx - cx_c) > 6 or abs(tr.gz - cz_c) > 6:
                    continue
                collect_treat_mesh(
                    batch, tr.kind, (tr.gx * CELL, 0.0, tr.gz * CELL),
                    scale=tr.scale, t=self.t, bite_frac=tr.bite_frac,
                    flame_pts=flame_pts, flame_rads=flame_rads,
                )

        # 5) Analytic CSG Chomping Pac-Girls (pushes all hair, berets, ribbons, ears, buns, feet & arms to batch!)
        orb_lights = point_lights[:2]
        light_kw = dict(
            light_dir=theme["light_dir"], light_col=theme["light_col"],
            amb_sky=theme["amb_sky"], amb_gnd=theme["amb_gnd"],
            point_lights=orb_lights,
        )
        for g in self._girls:
            hop = abs(math.sin(self.t * 7.8 + g.sway_seed)) * (0.14 + 0.08 * kick) * (1.0 - 0.75 * g.hug_amt)
            squash = -0.10 * math.cos(self.t * 7.8 + g.sway_seed) * (1.0 - g.hug_amt) + 0.10 * g.hug_amt * math.sin(self.t * 6.0)
            draw_pac_girl_3d(
                fb, cam, g.name, (g.x, 0.0, g.z),
                yaw=g.yaw, scale=1.08,
                mouth_open=g.mouth_open, expr=g.expr,
                squash=squash, hop_y=hop, hug_amt=g.hug_amt,
                sway=g.sway_seed, t=self.t,
                mesh_batch=batch,
                **light_kw,
            )

        # 6) Sculpted Glowing 3D Floating Pink & Gold Hearts!
        for h in self._hearts:
            fade = min(1.0, (1.0 - h.age / h.life) * 2.4)
            pop_in = min(1.0, h.age * 5.0)
            sc_h = h.scale * pop_in * (0.75 + 0.25 * fade)
            if sc_h > 0.05:
                collect_heart_mesh(batch, (h.x, h.y, h.z), scale=sc_h, yaw=h.yaw, color=h.col, emissive=0.85 * fade)

        # Flush ALL treats, macarons, hearts & Pac-girl accessories in ONE single rasterize_triangles call!
        batch.flush(
            fb, cam,
            light_dir=theme["light_dir"], light_col=theme["light_col"],
            amb_sky=theme["amb_sky"], amb_gnd=theme["amb_gnd"],
            point_lights=orb_lights, fog_col=theme["fog"], fog_dist=theme["fog_dist"],
            spec_strength=0.28, spec_power=26.0,
        )

        # 7) Batched Lit Cake Candle Flames + Confetti Sugar-Crumb Sparkles + Pellet/Finial Halos!
        if flame_pts:
            fp = np.asarray(flame_pts, F32)
            fr = np.asarray(flame_rads, F32)
            sx, sy, sd, ok = cam.project(fp)
            if ok.any():
                oi = np.flatnonzero(ok)
                rf = np.clip(cam.pixel_radius(fr[oi] * F32(1.5), sd[oi]), F32(0.85), F32(2.8))
                halo_sx_l.append(sx[oi])
                halo_sy_l.append(sy[oi])
                halo_sd_l.append(sd[oi] - F32(0.06))
                halo_r_l.append(rf)
                halo_c_l.append(np.broadcast_to((_COL_CANDLE_FLAME * F32(1.45)).reshape(1, 3), (len(oi), 3)))

        if self._sparkles:
            sp_p = np.array([(s.x, s.y, s.z) for s in self._sparkles], F32)
            sp_c = np.array([s.col * F32(0.76 * max(0.0, 1.0 - s.age / s.life)) for s in self._sparkles], F32)
            sp_r = np.array([s.size for s in self._sparkles], F32)
            sx, sy, sd, ok = cam.project(sp_p)
            if ok.any():
                oi = np.flatnonzero(ok)
                halo_sx_l.append(sx[oi])
                halo_sy_l.append(sy[oi])
                halo_sd_l.append(sd[oi] - F32(0.04))
                halo_r_l.append(np.clip(cam.pixel_radius(sp_r[oi], sd[oi]), F32(0.75), F32(2.2)))
                halo_c_l.append(sp_c[oi])

        if halo_sx_l:
            hsx = np.concatenate(halo_sx_l)
            hsy = np.concatenate(halo_sy_l)
            hsd = np.concatenate(halo_sd_l)
            hr = np.concatenate(halo_r_l)
            hc = np.concatenate(halo_c_l, axis=0)
            large = hr > F32(1.2)
            if large.any():
                hr = hr.copy()
                hr[large] = _R_QVALS[np.searchsorted(_R_QCUTS, hr[large])]
            stamper.soft_splat(fb, hsx, hsy, hsd, hr, hc, additive=True, mat_id=MAT_GLOW)

        if theme["has_petals"] and self._petals:
            pt_p = np.array([(p[0], p[1], p[2]) for p in self._petals], F32)
            sx, sy, sd, ok = cam.project(pt_p)
            if ok.any():
                oi = np.flatnonzero(ok)
                stamper.stamp_discs(
                    fb, sx[oi], sy[oi], sd[oi],
                    np.clip(cam.pixel_radius(np.full(len(oi), F32(0.095), F32), sd[oi]), F32(0.55), F32(1.4)),
                    np.broadcast_to(_COL_PETAL.reshape(1, 3), (len(oi), 3)),
                    mat_id=MAT_CHAR, alpha=0.88, dome=0.20,
                )

        # 8) StasisKit Post-Processing: Silky Bloom + Filmic Tonemap + Gentle Vignette!
        rgb = add_bloom(fb.rgb, threshold=theme["bloom_th"], strength=theme["bloom_str"] + 0.07 * energy, radius=2)
        rgb = tonemap_soft(rgb, exposure=1.05)
        rgb = apply_vignette(rgb, strength=theme["vignette"])
        fb.rgb[:] = np.clip(np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0), F32(0.0), F32(1.0))
        return fb

    # -- Scene Render Entrypoints ------------------------------------------
    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W = px.shape[0], px.shape[1]
        if H < 2 or W < 1:
            return px
        fb = self._render_frame_3d(W, H, telem)
        px[:] = np.clip(fb.rgb, F32(0.0), F32(1.0))
        return px

    def render(self, cv, mode: str = "ascii", telem=None) -> None:
        if telem is None:
            from ..telemetry import Telemetry
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)
        W, H = max(1, cv.w), max(2, cv.h * 2)
        fb = self._render_frame_3d(W, H, telem)
        self._held = blit_semantic(
            cv,
            fb,
            mode=mode,
            held=self._held,
            edge_strength=0.34,
            gamma=self.gamma,
            floor=self.floor,
            bgfill=self.bgfill,
        )
        self.draw_overlay(cv, telem)

    # -- Crisp Zero-Overlap Arcade Score Pill & Floating Charm Pops --------
    def draw_overlay(self, cv, telem=None) -> None:
        w, h = cv.w, cv.h
        if w < 44 or h < 14:
            return

        theme = self._theme()
        acc = theme["hud_accent"]

        # 1) Clean, collision-free floating world-space charm pops (max 2, zero stacking!)
        if self._cam is not None and self._pops:
            placed: list[tuple[int, int, int]] = []  # (x0, x1, y)
            for p in sorted(self._pops, key=lambda q: (-q.priority, q.age)):
                rise = p.age * 0.70
                sx, sy, dz, ok = self._cam.project(v3(p.x, p.y + rise, p.z))
                if not bool(ok) or float(dz) > 25.0:
                    continue
                txt = f" {p.text} "
                tlen = len(txt)
                cx = max(2, min(w - tlen - 2, int(round(float(sx))) - tlen // 2))
                cy = int(round(float(sy) * 0.5))
                # Nudge upward cleanly if overlapping another placed pop or top HUD
                for _ in range(3):
                    hit = any(abs(cy - py) <= 1 and not (cx + tlen + 1 < px0 or cx > px1 + 1) for px0, px1, py in placed)
                    if not hit:
                        break
                    cy -= 2
                if 4 <= cy <= h - 4 and not any(abs(cy - py) <= 1 and not (cx + tlen + 1 < px0 or cx > px1 + 1) for px0, px1, py in placed):
                    fade = min(1.0, (1.0 - p.age / p.life) * 2.4)
                    cv.shade(cx, cy, tlen, 1, 0.54)
                    cv.text(cx, cy, txt, p.col, alpha=fade)
                    placed.append((cx, cx + tlen, cy))

        # 2) Compact minimal top-left Pac-Party bakery arcade pill (sits cleanly at row 2 below --hud!)
        if w >= 68 and h >= 18:
            lx, ly = 2, 2
            pw = 25
            cv.shade(lx, ly, pw, 2, 0.34)
            cv.fill(lx, ly, pw, 2, " ")
            cv.text(lx + 1, ly, f"PAC-PARTY  {self._score:06d}", acc)
            if any(g.state == "hug" for g in self._girls):
                sub_txt = f"HUG TIME! <3  ({self._hug_count})"
                sub_col = (1.00, 0.66, 0.88)
            elif self._combo >= 3:
                sub_txt = f"SWEET COMBO x{self._combo:<2d} *"
                sub_col = (1.00, 0.90, 0.42)
            else:
                vshort = {
                    "pastel_bakery": "PASTEL BAKERY",
                    "neon_arcade": "MIDNIGHT ARCADE",
                    "tea_garden": "MOONLIT TEA",
                }[self.variants[self.variant % len(self.variants)]]
                sub_txt = f"{vshort} · HUGS {self._hug_count}"
                sub_col = (0.90, 0.93, 0.98)
            cv.text(lx + 1, ly + 1, sub_txt[: pw - 2], sub_col)
