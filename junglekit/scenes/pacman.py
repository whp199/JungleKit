# SPDX-License-Identifier: AGPL-3.0-or-later
"""Chibi Pac-Party — Pac-Man-ified Gemma, Neon & LLM-tan girls eating sweets, cakes & sharing hugs.

A StasisKit-grade 3D tilted-perspective procedural confectionery maze:
  - Endless seeded sector-streaming 3D bakery labyrinth (`EndlessBakeryMaze`) with braided
    Pac-Man loops, central cake plazas, beveled glowing walls, decorative corner finials/lanterns,
    and a glossy checkered floor with real wall ambient occlusion, neon/pastel bounce reflections,
    and soft drop shadows under every Pac-girl and dessert.
  - 6 active Pac-Man-ified 3D chibi girls (always starring Pac-Gemma & Pac-Neon alongside
    Pac-Mini, Pac-Dipsy, Pac-Chonk, Pac-Kimi & Pac-Inky rotating seamlessly across sectors),
    each rendered with a real analytic CSG chomping 3D wedge mouth, expressive anime eyes,
    rosy blushes, custom 3D hair & signature accessories, and stubby hugging arms!
  - Glowing sugar-pellet trails & pastel macarons genuinely eaten as the girls chomp through
    corridors, plus Hero 3D Bakery Treats (tiered strawberry shortcakes with lit candles,
    glazed pink/chocolate donuts with rainbow sprinkles, swirl cupcakes, matcha Swiss rolls,
    and grand 3-tier celebration cakes on drops!).
  - Wholesome Hug Events: when two Pac-girls meet or celebrate a cake/breakdown, they squish
    warmly together with joyful `^ ^` eyes, rosy blushes, wrapping chibi arms, and a shower
    of glowing 3D floating pink & gold hearts!
  - Smooth procedural 3D camera director (3/4 arcade-diorama chase, cozy low-angle hug/cake
    close-up, elevated sweeping maze view on drops, and corridor tracking shots).
  - Three delicious variants:
      1. Pastel Bakery Maze (`pastel_bakery`)
      2. Midnight Arcade DX (`neon_arcade`)
      3. Moonlit Patisserie (`tea_garden`)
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
    draw_capsule_3d,
    draw_ellipsoid_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    tonemap_soft,
    v3,
)
from .pacman_chars import (
    draw_heart_3d,
    draw_pac_girl_3d,
    draw_treat_3d,
    get_girl_accent,
)

# -----------------------------------------------------------------------------
# Grid constants & variant artistic palettes
# -----------------------------------------------------------------------------
CELL = 2.40
SECTOR = 8
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_ALL_GIRLS = ("gemma", "neon", "chonk", "dipsy", "mini", "kimi", "inky")
_GUEST_POOL = ("chonk", "dipsy", "mini", "kimi", "inky")

_THEMES = {
    "pastel_bakery": {
        "sky_top": hex_rgb("#2a1640"),
        "sky_mid": hex_rgb("#5e2e6c"),
        "sky_hor": hex_rgb("#f498bc"),
        "fog": hex_rgb("#884e76"),
        "fog_dist": 40.0,
        "floor_a": hex_rgb("#6c4560"),
        "floor_b": hex_rgb("#56354d"),
        "grout": hex_rgb("#966c86"),
        "floor_spec": hex_rgb("#d48cb6"),
        "wall_side_a": hex_rgb("#e86ea6"),
        "wall_side_b": hex_rgb("#4cb6f2"),
        "wall_top": hex_rgb("#fff2f6"),
        "wall_rim_a": hex_rgb("#ff8ac2"),
        "wall_rim_b": hex_rgb("#7ce4ff"),
        "wall_em": 0.30,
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
        "star_gain": 0.85,
    },
    "neon_arcade": {
        "sky_top": hex_rgb("#040414"),
        "sky_mid": hex_rgb("#0c082c"),
        "sky_hor": hex_rgb("#2c125c"),
        "fog": hex_rgb("#140932"),
        "fog_dist": 44.0,
        "floor_a": hex_rgb("#121530"),
        "floor_b": hex_rgb("#191d42"),
        "grout": hex_rgb("#2b3670"),
        "floor_spec": hex_rgb("#4864b8"),
        "wall_side_a": hex_rgb("#16309c"),
        "wall_side_b": hex_rgb("#3c1488"),
        "wall_top": hex_rgb("#182258"),
        "wall_rim_a": hex_rgb("#34f0ff"),
        "wall_rim_b": hex_rgb("#ff48c8"),
        "wall_em": 0.78,
        "wall_mat": MAT_METAL,
        "wall_bounce": hex_rgb("#2ee6ff"),
        "pellet_col": hex_rgb("#ffe658"),
        "pellet_glow": hex_rgb("#ff9838"),
        "finial_col": hex_rgb("#ff4ad0"),
        "finial_glow": hex_rgb("#48f4ff"),
        "light_dir": normalize3(v3(0.35, 0.84, 0.42)),
        "light_col": hex_rgb("#e6ecff"),
        "amb_sky": hex_rgb("#303868"),
        "amb_gnd": hex_rgb("#161430"),
        "bloom_th": 0.66,
        "bloom_str": 0.44,
        "vignette": 0.24,
        "hud_accent": (0.32, 0.94, 1.00),
        "treat_pool": ("donut_pink", "shortcake", "donut_choco", "cupcake", "shortcake"),
        "has_moon": False,
        "has_petals": False,
        "has_stars": True,
        "star_gain": 1.15,
    },
    "tea_garden": {
        "sky_top": hex_rgb("#081026"),
        "sky_mid": hex_rgb("#162448"),
        "sky_hor": hex_rgb("#384a6c"),
        "fog": hex_rgb("#22324c"),
        "fog_dist": 44.0,
        "floor_a": hex_rgb("#344446"),
        "floor_b": hex_rgb("#29373a"),
        "grout": hex_rgb("#1c262a"),
        "floor_spec": hex_rgb("#688890"),
        "wall_side_a": hex_rgb("#1f5a44"),
        "wall_side_b": hex_rgb("#286a4c"),
        "wall_top": hex_rgb("#36885c"),
        "wall_rim_a": hex_rgb("#ffd678"),
        "wall_rim_b": hex_rgb("#ffa8c8"),
        "wall_em": 0.34,
        "wall_mat": MAT_FOLIAGE,
        "wall_bounce": hex_rgb("#ffcf74"),
        "pellet_col": hex_rgb("#fff09c"),
        "pellet_glow": hex_rgb("#ffb852"),
        "finial_col": hex_rgb("#ffd470"),
        "finial_glow": hex_rgb("#ffae44"),
        "light_dir": normalize3(v3(-0.34, 0.78, 0.52)),
        "light_col": hex_rgb("#f0f4ff"),
        "amb_sky": hex_rgb("#324464"),
        "amb_gnd": hex_rgb("#1c2624"),
        "bloom_th": 0.72,
        "bloom_str": 0.34,
        "vignette": 0.22,
        "hud_accent": (0.68, 0.96, 0.72),
        "treat_pool": ("matcha_roll", "shortcake", "cupcake", "matcha_roll", "donut_pink"),
        "has_moon": True,
        "has_petals": True,
        "has_stars": True,
        "star_gain": 1.35,
    },
}

# Pre-generated backdrop stars (lean, ~120 stars)
_SRNG = np.random.default_rng(9090)
_STAR_DIRS = normalize3(
    np.column_stack(
        (
            _SRNG.uniform(-1.0, 1.0, 120),
            _SRNG.uniform(0.06, 0.85, 120),
            _SRNG.uniform(-1.0, 1.0, 120),
        )
    ).astype(F32)
)
_STAR_PH = _SRNG.uniform(0.0, math.tau, 120).astype(F32)
_STAR_COLS = np.array(
    [hex_rgb("#ffffff"), hex_rgb("#ffe6b8"), hex_rgb("#c6eeff"), hex_rgb("#ffd2f0")], F32
)[_SRNG.integers(0, 4, 120)]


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
    walls: np.ndarray              # (SECTOR, SECTOR) bool
    style_parity: int
    plaza: tuple[int, int]         # global (gx, gz) plaza center
    pellets: dict[tuple[int, int], int] = field(default_factory=dict)  # (gx,gz) -> 1=pellet, 2..5=macaron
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
    mouth_open: float = 0.22
    chomp_phase: float = 0.0
    chomp_boost: float = 0.0
    expr: str = "idle"
    state: str = "roam"            # "roam" | "eat" | "hug"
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
    life: float = 2.0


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

        # Outer perimeter ring with guaranteed 3-door openings on every side (seamless chunk linkage!)
        doors = {1, 4, 6}
        for i in range(SECTOR):
            if i not in doors:
                walls[0, i] = True
                walls[SECTOR - 1, i] = True
                walls[i, 0] = True
                walls[i, SECTOR - 1] = True

        # Procedurally choose one of 6 distinct Pac-Man bakery room architectures + random rotation/mirror
        arch = int(rng.integers(0, 6))
        plaza_lx, plaza_lz = 3, 3
        if arch == 0:
            # Classic twin frosted counter islands + corner pillars
            for lx, lz in ((2, 2), (2, 5), (5, 2), (5, 5)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 4, 4
        elif arch == 1:
            # Symmetric horizontal pastry bars framing central cake atrium
            for lx, lz in ((2, 2), (3, 2), (5, 2), (2, 5), (4, 5), (5, 5)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 3, 4
        elif arch == 2:
            # Vertical patisserie lanes with wide cake gallery
            for lx, lz in ((2, 2), (2, 3), (2, 5), (5, 2), (5, 4), (5, 5)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 4, 3
        elif arch == 3:
            # Cozy L-shaped bakery booths
            for lx, lz in ((2, 2), (3, 2), (2, 3), (5, 5), (4, 5), (5, 4)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 4, 3
        elif arch == 4:
            # Grand central donut plaza with outer alcoves
            for lx, lz in ((2, 2), (5, 2), (2, 5), (5, 5), (3, 5), (4, 2)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 3, 3
        else:
            # Staggered zigzag arcade islands
            for lx, lz in ((2, 2), (2, 3), (5, 4), (5, 5), (4, 2), (3, 5)):
                walls[lx, lz] = True
            plaza_lx, plaza_lz = 4, 4

        # Random flip so even matching archetypes look fresh!
        if rng.random() < 0.5:
            walls = walls[::-1, :].copy()
            plaza_lx = SECTOR - 1 - plaza_lx
        if rng.random() < 0.5:
            walls = walls[:, ::-1].copy()
            plaza_lz = SECTOR - 1 - plaza_lz

        # Ensure plaza clearing (2x2 around plaza center) is wide open & inviting
        for dx in (0, 1):
            for dz in (0, 1):
                px = max(1, min(SECTOR - 2, plaza_lx + dx - 1))
                pz = max(1, min(SECTOR - 2, plaza_lz + dz - 1))
                walls[px, pz] = False

        # Re-open boundary doors unconditionally so sectors ALWAYS connect cleanly
        for i in doors:
            walls[0, i] = False
            walls[SECTOR - 1, i] = False
            walls[i, 0] = False
            walls[i, SECTOR - 1] = False

        # BFS connectivity check + dead-end pruning so Pac-girls NEVER get stuck!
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
        # Punch any unreachable floor cell open to a visited neighbor
        for lx in range(1, SECTOR - 1):
            for lz in range(1, SECTOR - 1):
                if not walls[lx, lz] and not visited[lx, lz]:
                    walls[lx, lz] = True  # seal tiny pocket cleanly

        gx0, gz0 = sx * SECTOR, sz * SECTOR
        plaza_g = (gx0 + plaza_lx, gz0 + plaza_lz)
        sec = _SectorData(
            sx=sx,
            sz=sz,
            walls=walls,
            style_parity=(sx + sz) & 1,
            plaza=plaza_g,
        )

        # Spawn Hero 3D Bakery Treats (plaza centerpiece + 2-3 corridor treats!)
        treat_cells: set[tuple[int, int]] = set()
        # Plaza hero cake (shortcake or giant celebration cake on every 2nd sector!)
        is_celeb = ((sx * 3 + sz * 5) % 2 == 0) and not (sx == 0 and sz == 0)
        hero_kind = "giant_cake" if is_celeb else "shortcake"
        t_hero = _Treat(
            tid=self._next_tid,
            gx=plaza_g[0],
            gz=plaza_g[1],
            kind=hero_kind,
            scale=1.12 if is_celeb else 1.05,
            is_celebration=is_celeb,
        )
        self._next_tid += 1
        sec.treats.append(t_hero)
        self._treat_index[t_hero.tid] = t_hero
        treat_cells.add(plaza_g)

        # Pick 5 more spaced floor cells for abundant donuts, cupcakes, shortcakes & matcha rolls!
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
                    tr = _Treat(tid=self._next_tid, gx=gp[0], gz=gp[1], kind=kind, scale=1.02)
                    self._next_tid += 1
                    sec.treats.append(tr)
                    self._treat_index[tr.tid] = tr
                    treat_cells.add(gp)

        # Fill all remaining floor cells with glowing sugar pellets & corner pastel macarons!
        for lx in range(SECTOR):
            for lz in range(SECTOR):
                if walls[lx, lz]:
                    # Mark isolated/corner interior walls for cute vertical bakery finials / lanterns!
                    if 1 <= lx <= SECTOR - 2 and 1 <= lz <= SECTOR - 2:
                        n_adj = sum(
                            1 for dx, dz in _DIRS
                            if walls[lx + dx, lz + dz]
                        )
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
        # Prune distant sectors so RAM stays strictly bounded O(1)!
        drop_keys = [
            k for k in self.sectors
            if max(abs(k[0] - center_sx), abs(k[1] - center_sz)) > 2
        ]
        for k in drop_keys:
            sec = self.sectors.pop(k)
            for tr in sec.treats:
                self._treat_index.pop(tr.tid, None)

    def tick_replenish(self, dt: float, rng: np.random.Generator) -> None:
        """Respawn eaten desserts into fresh bakery flavors & gently restock sparse corridors."""
        for sec in self.sectors.values():
            for tr in sec.treats:
                if tr.eaten:
                    tr.respawn_t -= dt
                    if tr.respawn_t <= 0.0:
                        tr.eaten = False
                        tr.bite_frac = 0.0
                        tr.is_celebration = False
                        tr.kind = str(self.treat_pool[int(rng.integers(0, len(self.treat_pool)))])
                        tr.scale = 1.04
            # If a heavily visited sector has fewer than 14 pellets left, restock a handful!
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
        """Spawn a festive 3-tier Giant Celebration Cake right in front of the party on a drop!"""
        sx, sz = gx // SECTOR, gz // SECTOR
        sec = self.get_sector(sx, sz)
        # Avoid stacking on an existing live treat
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


def _build_maze_mesh(
    maze: _EndlessMaze,
    cx_cell: int,
    cz_cell: int,
    radius: int,
    theme: dict,
    beat_glow: float,
):
    """Build merged beveled 3D maze walls within `radius` cells of `(cx_cell, cz_cell)`."""
    hw = CELL * 0.46
    h_body = 0.64
    h_top = 0.84
    in_b = hw - 0.11

    side_a = theme["wall_side_a"]
    side_b = theme["wall_side_b"]
    top_c = theme["wall_top"]
    rim_a = theme["wall_rim_a"]
    rim_b = theme["wall_rim_b"]
    em_gain = float(theme["wall_em"]) * (0.85 + 0.35 * beat_glow)
    w_mat = int(theme["wall_mat"])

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

            # Check cardinal neighbors to hide interior walls & connect corridors seamlessly!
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

            # 12 vertices per wall cell: 4 bottom, 4 mid-shoulder, 4 top-bevel
            v = np.array(
                [
                    [x0, 0.0, z0], [x1, 0.0, z0], [x1, 0.0, z1], [x0, 0.0, z1],            # 0..3 bottom
                    [x0, h_body, z0], [x1, h_body, z0], [x1, h_body, z1], [x0, h_body, z1],  # 4..7 shoulder
                    [ix0, h_top, iz0], [ix1, h_top, iz0], [ix1, h_top, iz1], [ix0, h_top, iz1],  # 8..11 top
                ],
                F32,
            )

            t_loc = []
            c_loc = []
            e_loc = []
            m_loc = []

            # Top cap (2 tris, always visible from elevated/3-4 angles!)
            t_loc.extend(((8, 11, 10), (8, 10, 9)))
            c_loc.extend((top_c, top_c))
            top_em = r_col * F32(em_gain * 0.25)
            e_loc.extend((top_em, top_em))
            m_loc.extend((w_mat, w_mat))

            # Exposed side walls + glowing beveled upper neon/icing rail!
            faces = (
                (not n_nz, (0, 4, 5, 1), (4, 8, 9, 5)),    # -Z face
                (not n_px, (1, 5, 6, 2), (5, 9, 10, 6)),   # +X face
                (not n_pz, (2, 6, 7, 3), (6, 10, 11, 7)),  # +Z face
                (not n_nx, (3, 7, 4, 0), (7, 11, 8, 4)),   # -X face
            )
            rim_em = r_col * F32(em_gain)
            zero_e = np.zeros(3, F32)
            for exposed, (a, b, c, d), (e0, e1, e2, e3) in faces:
                if not exposed:
                    continue
                # Lower wall body (CCW outward)
                t_loc.extend(((a, b, c), (a, c, d)))
                c_loc.extend((s_col, s_col))
                e_loc.extend((zero_e, zero_e))
                m_loc.extend((w_mat, w_mat))
                # Upper glowing beveled rim rail!
                t_loc.extend(((e0, e1, e2), (e0, e2, e3)))
                c_loc.extend((r_col, r_col))
                e_loc.extend((rim_em, rim_em))
                m_loc.extend((MAT_GLOW, MAT_GLOW))

            verts_list.append(v)
            tris_list.append(np.array(t_loc, I32) + v_off)
            cols_list.append(np.array(c_loc, F32))
            ems_list.append(np.array(e_loc, F32))
            mats_list.append(np.array(m_loc, U8))
            v_off += 12

    if not verts_list:
        return None
    return (
        np.concatenate(verts_list, axis=0),
        np.concatenate(tris_list, axis=0),
        np.concatenate(cols_list, axis=0),
        np.concatenate(ems_list, axis=0),
        np.concatenate(mats_list, axis=0),
    )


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

        self._maze: _EndlessMaze | None = None
        self._girls: list[_PacGirl] = []
        self._hearts: list[_Heart3D] = []
        self._sparkles: list[_Sparkle] = []
        self._pops: list[_CharmPop] = []
        self._ink_trails: list[tuple[float, float, float]] = []  # (x, z, age)
        self._petals: list[tuple[float, float, float, float]] = []  # (x, y, z, phase)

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
        self._cam_pos = np.array([6.0, 3.9, 15.0], F32)
        self._cam_tgt = np.array([7.5, 0.90, 7.5], F32)
        self._cam_fov = 48.0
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

        # Cached wall mesh key so we only rebuild when party shifts cells
        self._mesh_key = None
        self._mesh_cache = None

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

        # Spawn 6 active Pac-girls right around Sector (0, 0)'s Bakery Plaza!
        # Always starring Pac-Gemma & Pac-Neon + 4 LLM-tans (with the 5th rotating in seamlessly!)
        sec0 = self._maze.get_sector(0, 0)
        px, pz = sec0.plaza
        open_cells: list[tuple[int, int]] = []
        for lx in range(1, SECTOR - 1):
            for lz in range(1, SECTOR - 1):
                if not sec0.walls[lx, lz]:
                    open_cells.append((lx, lz))
        # Sort by cozy distance from plaza so everyone starts visible right near the action!
        open_cells.sort(key=lambda c: abs(c[0] - px) + abs(c[1] - pz))

        start_cast = ["gemma", "neon", "chonk", "dipsy", "mini", "inky"]
        self._guest_cursor = 3  # next guest to rotate in is "kimi"!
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
                    speed=float(2.15 + 0.14 * (idx % 3)),
                    chomp_phase=float(idx * 1.15),
                    sway_seed=float(idx * 1.7),
                    blink_t=float(self.rng.uniform(1.5, 4.5)),
                    prev_dir=(nx - gx, nz - gz),
                    guest_slot=(idx >= 2),
                )
            )

        # Init drifting cherry blossom petals for tea_garden
        self._petals = [
            (
                float(px * CELL + self.rng.uniform(-12.0, 12.0)),
                float(self.rng.uniform(0.6, 6.2)),
                float(pz * CELL + self.rng.uniform(-12.0, 12.0)),
                float(self.rng.uniform(0.0, math.tau)),
            )
            for _ in range(36)
        ]

        # Seed initial camera position cleanly on the steady 3/4 diorama framing (zero opening snap!)
        cx, cz = px * CELL, pz * CELL
        self._plaza_smooth = np.array([cx, cz], F32)
        self._anchor_smooth = np.array([cx, cz], F32)
        self._cam_tgt = np.array([cx, 0.90, cz], F32)
        self._cam_az = 0.36
        self._cam_az_target = 0.36
        self._cam_closeup_az = 0.36
        self._cam_pos = np.array([cx + math.sin(0.36) * 7.8, 3.90, cz + math.cos(0.36) * 7.8], F32)
        self._cam_fov = 48.0
        self._cam_mode = "diorama_chase"
        self._cam_mode_t = 0.0
        self._cam_lock_girl = ""
        self._cam_lock_partner = ""
        self._cam_lock_treat_id = -1
        self._cam_closeup_cd = 2.2
        self._cam_linger_t = 0.0
        self._cam_linger_pos = np.array([cx, 0.90, cz], F32)
        self._cam_drop_hold_t = 0.0
        self._wall_lift = 0.0
        self._cam_init = True

    # -- lifecycle ---------------------------------------------------------
    def on_enter(self) -> None:
        self._held = None

    def on_variant(self) -> None:
        self._held = None
        # Keep continuous party motion while smoothly switching confectionery theme!
        if self._maze is not None:
            self._maze.treat_pool = self._theme()["treat_pool"]
        self._mesh_key = None
        self._mesh_cache = None

    def resize(self, w: int, h: int) -> None:
        self._held = None

    def on_exit(self) -> None:
        self._held = None
        self._mesh_key = None
        self._mesh_cache = None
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
            # Prefer forward momentum over immediate reversal
            if (dx, dz) == (-prev_dir[0], -prev_dir[1]):
                score -= 2.2
            # Strongly prefer uneaten pellets & hero treats!
            if self._maze.has_pellet(nx, nz):
                score += 1.65
            if self._maze.find_treat_at(nx, nz) is not None:
                score += 4.2
            # Gently pull toward current Party Sector Plaza so the squad stays lively near camera!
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

    def _spawn_crumb_burst(self, x: float, y: float, z: float, col: np.ndarray, count: int = 8, speed: float = 2.6) -> None:
        for _ in range(count):
            ang = float(self.rng.uniform(0.0, math.tau))
            spd = float(self.rng.uniform(0.5, speed))
            vy = float(self.rng.uniform(1.2, 3.2))
            self._sparkles.append(
                _Sparkle(
                    x=x, y=y, z=z,
                    vx=math.cos(ang) * spd, vy=vy, vz=math.sin(ang) * spd,
                    age=0.0, life=float(self.rng.uniform(0.45, 0.95)),
                    size=float(self.rng.uniform(0.08, 0.16)),
                    col=col,
                )
            )
        if len(self._sparkles) > 120:
            self._sparkles = self._sparkles[-120:]

    def _spawn_hug_hearts(self, x: float, z: float, count: int = 2) -> None:
        heart_cols = (
            hex_rgb("#ff5c9e"),
            hex_rgb("#ff88c8"),
            hex_rgb("#ffd652"),
            hex_rgb("#ff4884"),
        )
        for _ in range(count):
            ang = float(self.rng.uniform(0.0, math.tau))
            rad = float(self.rng.uniform(0.10, 0.55))
            self._hearts.append(
                _Heart3D(
                    x=x + math.cos(ang) * rad,
                    y=float(self.rng.uniform(1.05, 1.45)),
                    z=z + math.sin(ang) * rad,
                    vx=math.cos(ang) * float(self.rng.uniform(0.15, 0.48)),
                    vy=float(self.rng.uniform(0.95, 1.55)),
                    vz=math.sin(ang) * float(self.rng.uniform(0.15, 0.48)),
                    age=0.0,
                    life=float(self.rng.uniform(1.45, 2.25)),
                    scale=float(self.rng.uniform(0.28, 0.44)),
                    yaw=float(self.rng.uniform(-0.6, 0.6)),
                    col=heart_cols[int(self.rng.integers(0, len(heart_cols)))],
                )
            )
        if len(self._hearts) > 36:
            self._hearts = self._hearts[-36:]

    def _add_pop(self, x: float, y: float, z: float, text: str, col: tuple[float, float, float], life: float = 1.9) -> None:
        self._pops.append(_CharmPop(x=x, y=y, z=z, text=text, col=col, age=0.0, life=life))
        if len(self._pops) > 6:
            self._pops = self._pops[-6:]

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
        self._spawn_crumb_burst(mx, 0.9, mz, hex_rgb("#ff8cc4"), count=10, speed=2.2)
        self._add_pop(mx, 2.15, mz, "HUG! <3", (1.00, 0.62, 0.86), life=2.4)

    def _advance_party_sector(self) -> None:
        """Migrate the bakery party smoothly into a brand-new neighboring procedural sector!"""
        assert self._maze is not None
        step_dx, step_dz = _DIRS[int(self.rng.integers(0, 4))]
        # Favor advancing outward across varied sectors
        self._party_sx += step_dx
        self._party_sz += step_dz
        self._maze.ensure_around(self._party_sx, self._party_sz)
        self._sector_timer = 0.0

        # Seamlessly rotate one guest Pac-girl so all 7 LLM-tans get star screen time!
        active_names = {g.name for g in self._girls}
        missing = [n for n in _GUEST_POOL if n not in active_names]
        if missing:
            swap_in = missing[0]
            # Pick a roaming guest farthest from Gemma
            gemma = self._girls[0]
            candidates = [g for g in self._girls if g.guest_slot and g.state == "roam"]
            if candidates:
                candidates.sort(key=lambda g: (g.x - gemma.x) ** 2 + (g.z - gemma.z) ** 2, reverse=True)
                old = candidates[0]
                old.name = swap_in
                # Place her right inside the new sector's plaza entrance!
                new_sec = self._maze.get_sector(self._party_sx, self._party_sz)
                px, pz = new_sec.plaza
                old.gx, old.gz = px, pz
                old.nx, old.nz = self._pick_next_cell(px, pz, old.prev_dir, target=(px, pz))
                old.frac = 0.0
                old.x, old.z = px * CELL, pz * CELL

    # -- simulation update -------------------------------------------------
    def update(self, dt: float, telem=None) -> None:
        dt = float(max(0.0, min(dt, 0.12)))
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

        self._sector_timer += dt
        self._global_hug_cd = max(0.0, self._global_hug_cd - dt)
        self._drop_cake_cd = max(0.0, self._drop_cake_cd - dt)
        if self._combo_t > 0.0:
            self._combo_t = max(0.0, self._combo_t - dt)
            if self._combo_t <= 0.0:
                self._combo = 0

        # Migrate seamlessly to a fresh procedural sector every ~15s (non-looped endless adventure!)
        if self._sector_timer > 15.0:
            self._advance_party_sector()
        self._maze.tick_replenish(dt, self.rng)

        cur_sec = self._maze.get_sector(self._party_sx, self._party_sz)
        plaza_g = cur_sec.plaza

        # On a fresh musical DROP: spawn a gleaming 3-tier Giant Celebration Cake right in front of Gemma!
        if is_drop and not self._was_drop and self._drop_cake_cd <= 0.0:
            g0 = self._girls[0]
            tx, tz = (g0.nx, g0.nz) if not self._maze.is_wall(g0.nx, g0.nz) else plaza_g
            tr = self._maze.spawn_drop_cake(tx, tz)
            self._spawn_crumb_burst(tr.gx * CELL, 1.0, tr.gz * CELL, hex_rgb("#ffe066"), count=14, speed=3.2)
            self._add_pop(tr.gx * CELL, 2.2, tr.gz * CELL, "PARTY CAKE! *", (1.00, 0.90, 0.42), life=2.2)
            self._drop_cake_cd = 10.0
        self._was_drop = is_drop

        # Lookup map for hug partners
        girl_by_name = {g.name: g for g in self._girls}
        speed_mul = 0.86 + 0.42 * energy + (0.18 if is_drop else 0.0) - (0.18 if is_breakdown else 0.0)

        # Update each Pac-girl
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
                    # Gently squish cheek-to-cheek AND cheat yaw ~18 deg toward camera so BOTH faces shine!
                    dx = partner.x - g.x
                    dz = partner.z - g.z
                    dist = math.hypot(dx, dz)
                    if dist > 0.05:
                        desired = 1.08
                        pull = (dist - desired) * min(1.0, dt * 4.5) * 0.5
                        g.x += (dx / dist) * pull
                        g.z += (dz / dist) * pull
                        face_p = math.atan2(dx, dz)
                        # Open-angle cheat toward camera so BOTH happy ^ ^ faces & blushes read clearly!
                        cam_ang = math.atan2(float(self._cam_pos[0]) - g.x, float(self._cam_pos[2]) - g.z)
                        diff_c = math.atan2(math.sin(cam_ang - face_p), math.cos(cam_ang - face_p))
                        g.target_yaw = face_p + max(-0.68, min(0.68, diff_c * 0.48))
                    # Spawn rising glowing 3D hearts continuously during the hug!
                    if g.name < partner.name and int((g.state_t + dt) * 3.8) != int(g.state_t * 3.8):
                        self._spawn_hug_hearts(0.5 * (g.x + partner.x), 0.5 * (g.z + partner.z), count=2)
                if g.state_t <= 0.0:
                    g.state = "roam"
                    g.hug_partner = ""
                    # Snap back cleanly to nearest open grid cell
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
                # Stand cozily 1.05 units in front of the treat & chomp joyfully (never clipping inside the cake!)
                tx_w, tz_w = tr.gx * CELL, tr.gz * CELL
                dx_t, dz_t = tx_w - g.x, tz_w - g.z
                d_t = math.hypot(dx_t, dz_t)
                if d_t < 0.15:
                    # Step gently back along opposite facing direction so cake & face both shine!
                    g.x -= math.sin(g.yaw) * 0.85
                    g.z -= math.cos(g.yaw) * 0.85
                    dx_t, dz_t = tx_w - g.x, tz_w - g.z
                    d_t = math.hypot(dx_t, dz_t)
                if d_t > 0.05:
                    desired_eat = 1.08 if tr.is_celebration else 0.96
                    step_e = (d_t - desired_eat) * min(1.0, dt * 6.0)
                    g.x += (dx_t / d_t) * step_e
                    g.z += (dz_t / d_t) * step_e
                    g.target_yaw = math.atan2(dx_t, dz_t)
                g.chomp_phase += dt * 18.0
                g.mouth_open = 0.08 + 0.32 * (0.5 + 0.5 * math.sin(g.chomp_phase))
                g.expr = "happy"
                tr.bite_frac = min(1.0, max(tr.bite_frac, 1.0 - g.state_t / 1.35))
                if int((g.state_t + dt) * 6.0) != int(g.state_t * 6.0):
                    self._spawn_crumb_burst(tx_w, 0.55, tz_w, hex_rgb("#ff98c4"), count=4, speed=2.0)
                if g.state_t <= 0.0:
                    tr.eaten = True
                    tr.respawn_t = 10.5
                    pts = 1000 if tr.is_celebration else 500
                    self._score += pts
                    self._combo += 1
                    self._combo_t = 4.0
                    self._spawn_crumb_burst(tx_w, 0.70, tz_w, hex_rgb("#ffe268"), count=14, speed=3.4)
                    self._spawn_hug_hearts(tx_w, tz_w, count=2 if tr.is_celebration else 1)
                    label = "CAKE! +1000" if tr.is_celebration else f"YUM! +{pts}"
                    self._add_pop(tx_w, 1.95, tz_w, label, (1.00, 0.88, 0.36), life=2.0)
                    g.state = "roam"
                    g.eat_treat_id = -1
                    g.nx, g.nz = self._pick_next_cell(g.gx, g.gz, g.prev_dir, target=plaza_g)
                    g.frac = 0.0
                    # Celebratory hug if another roaming friend is right nearby!
                    if self._global_hug_cd <= 1.2:
                        for other in self._girls:
                            if other is not g and other.state == "roam" and math.hypot(other.x - g.x, other.z - g.z) < 2.9:
                                self._start_hug(g, other)
                                break

            else:
                # Roaming & chomping through corridors!
                g.hug_amt = max(0.0, g.hug_amt - dt * 5.0)
                g.frac += dt * g.speed * speed_mul / CELL
                while g.frac >= 1.0:
                    g.frac -= 1.0
                    old_gx, old_gz = g.gx, g.gz
                    g.gx, g.gz = g.nx, g.nz
                    g.prev_dir = (g.gx - old_gx, g.gz - old_gz)

                    # Chomp sugar pellet / macaron at arrived cell!
                    pel = self._maze.eat_pellet(g.gx, g.gz)
                    if pel > 0:
                        g.chomp_boost = 1.0
                        self._score += 50 if pel >= 2 else 10
                        self._combo += 1
                        self._combo_t = 3.2
                        c_burst = hex_rgb("#ff9ad2") if pel >= 2 else self._theme()["pellet_col"]
                        self._spawn_crumb_burst(g.gx * CELL, 0.42, g.gz * CELL, c_burst, count=7 if pel >= 2 else 4, speed=2.2)

                    # Check if a Hero Treat sits in an adjacent or current cell!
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

                    # If girl strayed far behind the current party sector, teleport-warp ahead cleanly via side door
                    if abs(g.gx - plaza_g[0]) + abs(g.gz - plaza_g[1]) > 14:
                        # Pick an open perimeter door of current sector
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

                # Beat-synced lively Pac-Man chomp cycle!
                g.chomp_phase += dt * (9.5 + 4.5 * energy + 3.0 * hat)
                beat_chomp = 0.5 + 0.5 * math.sin(beat_phase * math.tau + g.sway_seed)
                wave = 0.5 + 0.5 * math.sin(g.chomp_phase)
                g.mouth_open = min(0.40, 0.07 + 0.25 * (0.65 * wave + 0.35 * beat_chomp) + 0.14 * g.chomp_boost)

                # Expressive anime face: sparkle eyes near sweets, cute blink, smug Gemma default!
                near_treat = self._maze.find_treat_at(g.nx, g.nz) is not None
                if g.blink_t < 0.0:
                    g.expr = "blink"
                elif near_treat:
                    g.expr = "sparkle"
                elif g.chomp_boost > 0.45:
                    g.expr = "happy"
                else:
                    g.expr = "smug" if g.name == "gemma" else "idle"

                # Pac-Inky leaves cute fading glossy black-ink droplets behind her!
                if g.name == "inky" and int((self.t + dt) * 5.0) != int(self.t * 5.0):
                    self._ink_trails.append((g.x - math.sin(g.yaw) * 0.38, g.z - math.cos(g.yaw) * 0.38, 0.0))
                    if len(self._ink_trails) > 18:
                        self._ink_trails = self._ink_trails[-18:]

            # Smooth yaw interpolation
            dyaw = math.atan2(math.sin(g.target_yaw - g.yaw), math.cos(g.target_yaw - g.yaw))
            g.yaw += dyaw * min(1.0, dt * 11.0)

        # Organic & Breakdown Wholesome Hug Triggers!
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

        # Update 3D floating hearts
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

        # Update sugar-crumb sparkles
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

        # Update floating charm pops
        self._pops = [p for p in self._pops if (setattr(p, "age", p.age + dt) or True) and p.age < p.life]

        # Update Inky's fading ink trail dots
        self._ink_trails = [(ix, iz, age + dt) for (ix, iz, age) in self._ink_trails if age + dt < 3.6]

        # Drift cherry blossom petals in tea_garden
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

        # --- Smooth Procedural 3D Camera Director ---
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

        # Smoothly glide the sector plaza & diorama anchor so sector transitions NEVER jump!
        plaza_gx, plaza_gz = self._maze.get_sector(self._party_sx, self._party_sz).plaza
        plaza_raw = np.array([plaza_gx * CELL, plaza_gz * CELL], F32)
        self._plaza_smooth = self._plaza_smooth + (plaza_raw - self._plaza_smooth) * F32(1.0 - math.exp(-dt * 0.45))

        # Calm party centroid weighted toward Gemma, Neon & smoothly gliding plaza
        party_cx = float(np.mean([g.x for g in self._girls]))
        party_cz = float(np.mean([g.z for g in self._girls]))
        anchor_raw = np.array(
            [
                0.44 * gemma.x + 0.16 * neon.x + 0.16 * party_cx + 0.24 * float(self._plaza_smooth[0]),
                0.44 * gemma.z + 0.16 * neon.z + 0.16 * party_cz + 0.24 * float(self._plaza_smooth[1]),
            ],
            F32,
        )
        self._anchor_smooth = self._anchor_smooth + (anchor_raw - self._anchor_smooth) * F32(1.0 - math.exp(-dt * 1.10))

        # --- Deliberate, Locked-Focus Camera State Machine ---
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
            # Steady diorama_chase default (~80% of runtime): cool down before any deliberate close-up!
            self._cam_closeup_cd = max(0.0, self._cam_closeup_cd - dt)
            if self._cam_closeup_cd <= 0.0:
                # 1) Check for a nearby active hug within 7.5 world units of current camera target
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
                    # 2) Check for a nearby deliberate cake close-up within 6.5 world units (prefer giant_cake / Gemma / Neon)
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
                        self._cam_closeup_az = self._nearest_clamped_az(
                            self._cam_az, (eg.yaw + 1.05, eg.yaw - 1.05), 0.65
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

        # --- Desired Pose for Current Mode ---
        if self._cam_mode == "hug_closeup":
            linger_pull = max(0.0, 1.0 - self._cam_linger_t / 0.55)
            want_tgt = self._cam_linger_pos
            want_az = self._cam_closeup_az
            want_dist = 4.95 + 1.2 * linger_pull
            want_h = 2.60 + 0.55 * linger_pull
            want_fov = 44.5 + 1.5 * linger_pull
        elif self._cam_mode == "cake_closeup":
            linger_pull = max(0.0, 1.0 - self._cam_linger_t / 0.55)
            want_tgt = self._cam_linger_pos
            want_az = self._cam_closeup_az
            want_dist = 5.05 + 1.2 * linger_pull
            want_h = 2.68 + 0.55 * linger_pull
            want_fov = 44.5 + 1.5 * linger_pull
        elif self._cam_mode == "drop_sweep":
            self._cam_az_target += dt * 0.16
            want_az = self._cam_az_target
            want_tgt = np.array([float(self._anchor_smooth[0]), 0.70, float(self._anchor_smooth[1])], F32)
            want_dist = 9.4
            want_h = 5.10
            want_fov = 50.0
        else:
            # Steady, serene 3/4 diorama view with gentle continuous drift (zero random jumps!)
            self._cam_az_target += dt * 0.08
            want_az = self._cam_az_target
            want_tgt = np.array([float(self._anchor_smooth[0]), 0.90, float(self._anchor_smooth[1])], F32)
            want_dist = 7.8
            want_h = 3.90
            want_fov = 48.0

        # --- Velocity-Capped Exponential Damping + Smooth Wall Clearance ---
        if dt > 0.0:
            # Azimuth: smooth exponential damping capped at <= 0.50 rad/s (never whip-pans!)
            a_az = 1.0 - math.exp(-dt * 1.2)
            step_az = self._wrap_ang(want_az - self._cam_az) * a_az
            max_az = 0.50 * dt
            self._cam_az += max(-max_az, min(max_az, step_az))

            # Target: smooth exponential damping capped at <= 4.0 world units/s (never darts!)
            a_tgt = 1.0 - math.exp(-dt * 1.8)
            delta_t = (want_tgt - self._cam_tgt) * F32(a_tgt)
            t_len = float(np.linalg.norm(delta_t))
            max_t = 4.0 * dt
            if t_len > max_t and t_len > 1e-6:
                delta_t = delta_t * F32(max_t / t_len)
            self._cam_tgt = self._cam_tgt + delta_t

            # Smoothly filtered wall clearance lift (zero binary pop!)
            probe_x = float(self._cam_tgt[0]) + math.sin(self._cam_az) * (want_dist * 0.35)
            probe_z = float(self._cam_tgt[2]) + math.cos(self._cam_az) * (want_dist * 0.35)
            wall_hit = self._maze.is_wall(int(round(probe_x / CELL)), int(round(probe_z / CELL)))
            want_lift = max(0.0, 4.15 - want_h) if wall_hit else 0.0
            self._wall_lift += (want_lift - self._wall_lift) * (1.0 - math.exp(-dt * 2.0))

            want_pos = np.array(
                [
                    float(self._cam_tgt[0]) + math.sin(self._cam_az) * want_dist,
                    want_h + self._wall_lift,
                    float(self._cam_tgt[2]) + math.cos(self._cam_az) * want_dist,
                ],
                F32,
            )
            a_pos = 1.0 - math.exp(-dt * 1.7)
            delta_p = (want_pos - self._cam_pos) * F32(a_pos)
            p_len = float(np.linalg.norm(delta_p))
            max_p = 5.8 * dt
            if p_len > max_p and p_len > 1e-6:
                delta_p = delta_p * F32(max_p / p_len)
            self._cam_pos = self._cam_pos + delta_p

            a_fov = 1.0 - math.exp(-dt * 1.6)
            self._cam_fov = self._cam_fov + (want_fov - self._cam_fov) * a_fov

    # -- vectorized backdrop sky + glossy checkered reflective bakery floor --
    def _render_sky_and_floor(self, fb: FrameBuffer3D, cam: Camera3D, theme: dict, beat_glow: float) -> None:
        assert self._maze is not None
        H, W = fb.H, fb.W
        rx, ry, rz = cam.ray_dirs()
        ux, uy, uz = cam.unnorm_rays()

        # 1) Atmospheric sky gradient
        sky_t = np.clip(ry * F32(2.4), F32(0.0), F32(1.0))
        lo_t = np.clip(sky_t * F32(2.2), F32(0.0), F32(1.0))[..., None]
        hi_t = np.clip((sky_t - F32(0.32)) * F32(1.6), F32(0.0), F32(1.0))[..., None]
        sky = theme["sky_hor"] * (F32(1.0) - lo_t) + theme["sky_mid"] * lo_t
        sky = sky * (F32(1.0) - hi_t) + theme["sky_top"] * hi_t

        # Luminous full moon framed cleanly in upper sky for Moonlit Patisserie (`tea_garden`)
        if theme["has_moon"]:
            # Place moon gently above the horizon in camera's forward hemisphere so it always shines warmly!
            fwd_h = normalize3(v3(float(cam.fwd[0]), 0.0, float(cam.fwd[2])))
            right_h = normalize3(v3(-float(fwd_h[2]), 0.0, float(fwd_h[0])))
            mdir = normalize3(fwd_h * F32(0.96) + right_h * F32(0.24) + v3(0.0, 0.075, 0.0))
            mdot = rx * mdir[0] + ry * mdir[1] + rz * mdir[2]
            halo = np.exp(-np.maximum(F32(1.0) - mdot, F32(0.0)) * F32(55.0))[..., None]
            sky = sky + hex_rgb("#a8d0ff") * (halo * F32(0.58))
            disc = mdot > F32(0.9988)
            if disc.any():
                sky[disc] = hex_rgb("#fff8df")

        fb.rgb[:] = sky
        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        # Twinkling stars / bakery fairy bokeh in upper sky
        if theme["has_stars"]:
            sx, sy, sz, ok = cam.project(cam.pos[None, :] + _STAR_DIRS * F32(40.0))
            ok = ok & (sy < F32(H * 0.58))
            if ok.any():
                si = np.flatnonzero(ok)
                tw = (0.55 + 0.45 * np.sin(F32(self.t * 2.4) + _STAR_PH[si])) * F32(theme["star_gain"])
                fb.get_stamper().soft_splat(
                    fb, sx[si], sy[si], np.full(len(si), F32(500.0), F32),
                    np.full(len(si), F32(0.85), F32),
                    _STAR_COLS[si] * tw[:, None],
                    additive=True, mat_id=MAT_STAR, depth_test=False,
                )

        # 2) Analytic glossy checkered bakery floor (y = 0) with wall AO, bounce glow & contact shadows!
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

        # 2x2 glossy bakery tiles per maze cell with distance-faded crisp grout seams
        tile_s = F32(CELL * 0.5)
        tx_f = wx / tile_s
        tz_f = wz / tile_s
        ti_x = np.floor(tx_f).astype(I32)
        ti_z = np.floor(tz_f).astype(I32)
        checker = ((ti_x + ti_z) & 1) == 0

        frac_x = tx_f - ti_x.astype(F32)
        frac_z = tz_f - ti_z.astype(F32)
        edge_d = np.minimum(np.minimum(frac_x, F32(1.0) - frac_x), np.minimum(frac_z, F32(1.0) - frac_z))
        grout_w = np.clip((F32(0.055) - edge_d) * F32(28.0), F32(0.0), F32(1.0)) * np.exp(-t_f * F32(0.055))

        fcol = np.where(checker[:, None], theme["floor_a"], theme["floor_b"]).astype(F32)
        fcol = fcol * (F32(1.0) - grout_w[:, None] * F32(0.45)) + theme["grout"] * (grout_w[:, None] * F32(0.45))

        # Glossy Fresnel floor reflection shimmer
        fres = np.power(np.clip(F32(1.0) + ry[fy, fx], F32(0.0), F32(1.0)), F32(2.6))[:, None]
        fcol = fcol + theme["floor_spec"] * (fres * F32(0.18))

        # Fast local wall-occupancy AO & colored wall-glow bounce reflection on the floor!
        cx_c = int(round(float(self._cam_tgt[0]) / CELL))
        cz_c = int(round(float(self._cam_tgt[2]) / CELL))
        R_occ = 9
        N_occ = 2 * R_occ + 1
        occ = np.zeros((N_occ, N_occ), F32)
        for ox in range(N_occ):
            gx_i = cx_c - R_occ + ox
            for oz in range(N_occ):
                if self._maze.is_wall(gx_i, cz_c - R_occ + oz):
                    occ[ox, oz] = F32(1.0)
        # Smooth 3x3 average for soft AO + floor glow bleed around every wall base
        p_occ = np.pad(occ, 1, mode="edge")
        occ_s = (
            p_occ[1:-1, 1:-1] * F32(0.40)
            + (p_occ[:-2, 1:-1] + p_occ[2:, 1:-1] + p_occ[1:-1, :-2] + p_occ[1:-1, 2:]) * F32(0.11)
            + (p_occ[:-2, :-2] + p_occ[:-2, 2:] + p_occ[2:, :-2] + p_occ[2:, 2:]) * F32(0.04)
        )
        u_g = wx / F32(CELL) - F32(cx_c - R_occ)
        v_g = wz / F32(CELL) - F32(cz_c - R_occ)
        in_occ = (u_g >= F32(0.0)) & (u_g < F32(N_occ - 1)) & (v_g >= F32(0.0)) & (v_g < F32(N_occ - 1))
        if in_occ.any():
            oi = np.flatnonzero(in_occ)
            u0 = np.floor(u_g[oi]).astype(I32)
            v0 = np.floor(v_g[oi]).astype(I32)
            fu = u_g[oi] - u0.astype(F32)
            fv = v_g[oi] - v0.astype(F32)
            val = (
                occ_s[u0, v0] * (F32(1.0) - fu) * (F32(1.0) - fv)
                + occ_s[u0 + 1, v0] * fu * (F32(1.0) - fv)
                + occ_s[u0, v0 + 1] * (F32(1.0) - fu) * fv
                + occ_s[u0 + 1, v0 + 1] * fu * fv
            )
            ao = np.clip(val * F32(0.85), F32(0.0), F32(0.46))
            bounce = np.clip(val * (F32(1.0) - val * F32(0.6)) * F32(1.4), F32(0.0), F32(0.65)) * F32(0.28 + 0.14 * beat_glow)
            fcol[oi] = fcol[oi] * (F32(1.0) - ao[:, None]) + theme["wall_bounce"] * bounce[:, None]

        # Soft elliptical drop shadows & pastel/warm aura pools under every Pac-girl!
        for g in self._girls:
            d2 = (wx - F32(g.x)) ** 2 + (wz - F32(g.z)) ** 2
            sh = np.exp(-d2 * F32(2.6)) * F32(0.44)
            fcol *= (F32(1.0) - sh[:, None])
            if g.state == "hug":
                # Warm rosy love-glow pool beneath hugging Pac-girls!
                aura = np.exp(-d2 * F32(0.65)) * F32(0.32)
                fcol += hex_rgb("#ff6ca8") * aura[:, None]

        # Soft shadows & warm candlelight glow pools under Hero Cakes & Treats!
        for sec in self._maze.sectors.values():
            for tr in sec.treats:
                if tr.eaten:
                    continue
                tx_w, tz_w = tr.gx * CELL, tr.gz * CELL
                if abs(tx_w - float(self._cam_tgt[0])) > 16.0 or abs(tz_w - float(self._cam_tgt[2])) > 16.0:
                    continue
                d2 = (wx - F32(tx_w)) ** 2 + (wz - F32(tz_w)) ** 2
                sh = np.exp(-d2 * F32(1.8)) * F32(0.32)
                fcol *= (F32(1.0) - sh[:, None])
                if tr.kind in ("shortcake", "giant_cake"):
                    glow_r = F32(0.36) if tr.is_celebration else F32(0.65)
                    fcol += hex_rgb("#ffbe54") * (np.exp(-d2 * glow_r) * F32(0.22))[:, None]

        # Glossy ink trail dots behind Pac-Inky!
        for ix, iz, age in self._ink_trails:
            fade = max(0.0, 1.0 - age / 3.6)
            d2 = (wx - F32(ix)) ** 2 + (wz - F32(iz)) ** 2
            ink_m = np.exp(-d2 * F32(16.0)) * F32(0.75 * fade)
            fcol = fcol * (F32(1.0) - ink_m[:, None]) + hex_rgb("#100e1c") * ink_m[:, None]

        # Atmospheric distance fog blending smoothly into dreamy horizon
        inv_fd = F32(1.0 / max(float(theme["fog_dist"]), 1.0))
        fog_t = F32(1.0) - np.exp(-np.power(t_f * inv_fd, F32(1.55)))
        fcol = fcol + (theme["fog"] - fcol) * fog_t[:, None]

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
        beat_glow = 0.5 + 0.5 * math.cos(beat_phase * math.tau)

        # 1) Sky + glossy reflective checkered floor + AO + drop shadows
        self._render_sky_and_floor(fb, cam, theme, beat_glow)

        # Build dynamic warm point lights (hugging hearts + lit birthday cakes + Neon's glow!)
        point_lights: list[tuple[np.ndarray, np.ndarray, float]] = []
        for g in self._girls:
            if g.state == "hug":
                point_lights.append((v3(g.x, 1.35, g.z), hex_rgb("#ff70b4") * F32(0.85), 5.5))
                break
        if len(self._girls) > 1:
            n_g = self._girls[1]
            point_lights.append((v3(n_g.x, 0.9, n_g.z), hex_rgb("#38e8ff") * F32(0.45), 4.2))
        for sec in self._maze.sectors.values():
            for tr in sec.treats:
                if not tr.eaten and tr.kind in ("shortcake", "giant_cake") and len(point_lights) < 4:
                    tx_w, tz_w = tr.gx * CELL, tr.gz * CELL
                    if abs(tx_w - float(self._cam_tgt[0])) < 11.0 and abs(tz_w - float(self._cam_tgt[2])) < 11.0:
                        point_lights.append((v3(tx_w, 1.25, tz_w), hex_rgb("#ffbe52") * F32(0.65), 4.8))

        # 2) Crisp beveled 3D glowing confectionery maze walls!
        cx_c = int(round(float(self._cam_tgt[0]) / CELL))
        cz_c = int(round(float(self._cam_tgt[2]) / CELL))
        m_key = (cx_c, cz_c, self.variant, int(beat_glow * 4))
        if self._mesh_key != m_key or self._mesh_cache is None:
            self._mesh_cache = _build_maze_mesh(self._maze, cx_c, cz_c, radius=7, theme=theme, beat_glow=beat_glow)
            self._mesh_key = m_key
        if self._mesh_cache is not None:
            mv, mt, mc, me, mm = self._mesh_cache
            rasterize_triangles(
                fb, cam, mv, mt, mc, mat_ids=mm, emissive=me,
                light_dir=theme["light_dir"], light_col=theme["light_col"],
                amb_sky=theme["amb_sky"], amb_gnd=theme["amb_gnd"],
                point_lights=point_lights, fog_col=theme["fog"], fog_dist=theme["fog_dist"],
                cull_back=True, spec_strength=0.22, spec_power=22.0,
            )

        # 3) Decorative glowing corner finials / tea-garden lanterns on wall posts!
        fin_col = theme["finial_col"]
        fin_glow = theme["finial_glow"]
        fin_pts = []
        for sec in self._maze.sectors.values():
            for fx_g, fz_g in sec.finials:
                if abs(fx_g - cx_c) <= 6 and abs(fz_g - cz_c) <= 6:
                    fin_pts.append((fx_g * CELL, fz_g * CELL))
        if fin_pts:
            # Draw sleek posts + glowing pastel candy orbs / warm gold paper lanterns (skip right in front of close-up lens!)
            for wx, wz in fin_pts[:16]:
                if math.hypot(wx - float(cam.pos[0]), wz - float(cam.pos[2])) < 3.4:
                    continue
                p0 = v3(wx, 0.82, wz)
                p1 = v3(wx, 1.22, wz)
                draw_capsule_3d(
                    fb, cam, p0, p1, 0.068, fin_col,
                    light_dir=theme["light_dir"], light_col=theme["light_col"],
                    amb_sky=theme["amb_sky"], amb_gnd=theme["amb_gnd"],
                )
                draw_ellipsoid_3d(
                    fb, cam, v3(wx, 1.35, wz), (0.16, 0.18, 0.16), fin_glow,
                    mat_id=MAT_GLOW, emissive=0.65 + 0.22 * beat_glow,
                    light_dir=theme["light_dir"], light_col=theme["light_col"],
                    amb_sky=theme["amb_sky"], amb_gnd=theme["amb_gnd"],
                )

        # 4) Glowing Sugar-Pellet Trails & Pastel Macarons along corridors (fast DiscStamper!)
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
                    pel_cols.append(pel_c if ptype == 1 else hex_rgb("#ffa8dc"))
                    pel_rads.append(0.18 if ptype == 1 else 0.26)

        stamper = fb.get_stamper()
        if pel_pos:
            pp = np.array(pel_pos, F32)
            pc = np.array(pel_cols, F32)
            pr = np.array(pel_rads, F32)
            sx, sy, sd, ok = cam.project(pp)
            if ok.any():
                oi = np.flatnonzero(ok)
                rpx = cam.pixel_radius(pr[oi], sd[oi])
                stamper.stamp_discs(fb, sx[oi], sy[oi], sd[oi], rpx, pc[oi], mat_id=MAT_GLOW, dome=0.38)
                # Soft warm additive halo around glowing sugar pellets
                stamper.soft_splat(
                    fb, sx[oi], sy[oi], sd[oi] - F32(0.05), rpx * F32(1.45),
                    pc[oi] * F32(0.32 + 0.14 * beat_glow), additive=True, mat_id=MAT_GLOW,
                )

        # Render nearby close-up 3D macarons
        light_kw = dict(
            light_dir=theme["light_dir"], light_col=theme["light_col"],
            amb_sky=theme["amb_sky"], amb_gnd=theme["amb_gnd"],
            point_lights=point_lights,
        )
        for wx, wz, mkind in mac_items[:10]:
            draw_treat_3d(fb, cam, mkind, (wx, 0.0, wz), scale=0.88, t=self.t, **light_kw)

        # 5) Hero 3D Bakery Treats (Shortcakes, Giant Celebration Cakes, Glazed Donuts, Cupcakes, Matcha Rolls!)
        for sec in self._maze.sectors.values():
            for tr in sec.treats:
                if tr.eaten:
                    continue
                if abs(tr.gx - cx_c) > 6 or abs(tr.gz - cz_c) > 6:
                    continue
                draw_treat_3d(
                    fb, cam, tr.kind, (tr.gx * CELL, 0.0, tr.gz * CELL),
                    scale=tr.scale, t=self.t, bite_frac=tr.bite_frac, **light_kw,
                )

        # 6) The Irresistibly Cute Pac-Man-ified 3D Chibi Girls!
        for g in self._girls:
            hop = abs(math.sin(self.t * 7.8 + g.sway_seed)) * (0.14 + 0.08 * kick) * (1.0 - 0.75 * g.hug_amt)
            squash = -0.10 * math.cos(self.t * 7.8 + g.sway_seed) * (1.0 - g.hug_amt) + 0.10 * g.hug_amt * math.sin(self.t * 6.0)
            draw_pac_girl_3d(
                fb, cam, g.name, (g.x, 0.0, g.z),
                yaw=g.yaw, scale=1.06,
                mouth_open=g.mouth_open, expr=g.expr,
                squash=squash, hop_y=hop, hug_amt=g.hug_amt,
                sway=g.sway_seed, t=self.t,
                **light_kw,
            )

        # 7) True 3D Glowing Floating Pink & Gold Hearts!
        for h in self._hearts:
            fade = min(1.0, (1.0 - h.age / h.life) * 2.4)
            pop_in = min(1.0, h.age * 5.0)
            sc_h = h.scale * pop_in * (0.75 + 0.25 * fade)
            if sc_h > 0.05:
                draw_heart_3d(
                    fb, cam, (h.x, h.y, h.z),
                    scale=sc_h, yaw=h.yaw, color=h.col,
                    emissive=0.82 * fade, **light_kw,
                )

        # 8) Glowing Sugar-Crumb Sparkles & Drifting Cherry Blossom Petals!
        if self._sparkles:
            sp_p = np.array([(s.x, s.y, s.z) for s in self._sparkles], F32)
            sp_c = np.array([s.col * F32(max(0.0, 1.0 - s.age / s.life)) for s in self._sparkles], F32)
            sp_r = np.array([s.size for s in self._sparkles], F32)
            sx, sy, sd, ok = cam.project(sp_p)
            if ok.any():
                oi = np.flatnonzero(ok)
                stamper.soft_splat(
                    fb, sx[oi], sy[oi], sd[oi],
                    np.maximum(cam.pixel_radius(sp_r[oi], sd[oi]), F32(0.85)),
                    sp_c[oi] * F32(1.15), additive=True, mat_id=MAT_GLOW,
                )

        if theme["has_petals"] and self._petals:
            pt_p = np.array([(p[0], p[1], p[2]) for p in self._petals], F32)
            sx, sy, sd, ok = cam.project(pt_p)
            if ok.any():
                oi = np.flatnonzero(ok)
                stamper.stamp_discs(
                    fb, sx[oi], sy[oi], sd[oi],
                    np.clip(cam.pixel_radius(np.full(len(oi), F32(0.095), F32), sd[oi]), F32(0.55), F32(1.4)),
                    np.broadcast_to(hex_rgb("#ff9ac8").reshape(1, 3), (len(oi), 3)),
                    mat_id=MAT_CHAR, alpha=0.88, dome=0.20,
                )

        # 9) StasisKit Post-Processing: Silky Bloom + Filmic Tonemap + Gentle Vignette!
        rgb = add_bloom(fb.rgb, threshold=theme["bloom_th"], strength=theme["bloom_str"] + 0.08 * energy, radius=2)
        rgb = tonemap_soft(rgb, exposure=1.04)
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

    # -- Crisp Zero-Tofu Arcade Score Pill & Floating Charm Pops -----------
    def draw_overlay(self, cv, telem=None) -> None:
        w, h = cv.w, cv.h
        if w < 44 or h < 14:
            return

        theme = self._theme()
        acc = theme["hud_accent"]

        # 1) Floating world-space charm pops ("HUG! <3", "YUM! +500", "CAKE! *") using 100% Hack-native ASCII!
        if self._cam is not None and self._pops:
            for p in self._pops:
                rise = p.age * 0.65
                sx, sy, dz, ok = self._cam.project(v3(p.x, p.y + rise, p.z))
                if not bool(ok) or float(dz) > 26.0:
                    continue
                txt = f" {p.text} "
                cx = int(round(float(sx))) - len(txt) // 2
                cy = int(round(float(sy) * 0.5))
                if 3 <= cy <= h - 4 and 1 <= cx <= w - len(txt) - 1:
                    fade = min(1.0, (1.0 - p.age / p.life) * 2.2)
                    cv.shade(cx, cy, len(txt), 1, 0.36)
                    cv.text(cx, cy, txt, p.col, alpha=fade)

        # 2) Compact minimal top-left Pac-Party bakery arcade pill (sits cleanly at row 2 below --hud!)
        if w >= 68 and h >= 18:
            lx, ly = 2, 2
            pw = 25
            cv.shade(lx, ly, pw, 2, 0.30)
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
